"""Replace the two unreadable course PDFs with verified, exact-version downloads.

Save this as scripts/repair_pdfs.py. From the project root, run:
    uv run python scripts/repair_pdfs.py

Uses the already-installed pdfplumber and Python's standard library. Does not
contact a model, ingest papers, edit the lake, or rewrite any PDF's contents.
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import logging
import os
import shutil
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pdfplumber

TARGETS = {"2406.09246": "v3", "2410.24164": "v4"}


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def readable_pages(path: Path) -> int:
    """Exercise the same PDF parser and text extraction used by seeding."""
    with path.open("rb") as stream:
        if stream.read(5) != b"%PDF-":
            raise ValueError("Missing PDF header; this may be an error page")
        stream.seek(max(0, path.stat().st_size - 8192))
        if b"%%EOF" not in stream.read():
            raise ValueError("Missing PDF end marker; the file may be incomplete")
    with pdfplumber.open(path) as doc:
        count = len(doc.pages)
        if not count:
            raise ValueError("PDF has no readable pages")
        for page in doc.pages:
            page.extract_text()
            page.close()
    return count


def save_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    tmp = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2)
            stream.write("\n")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def fetch_pdf(source_url: str, staged: Path) -> dict:
    """Accept only a complete response that the PDF parser can read."""
    for attempt in range(3):
        # Query changes cache selection only; the pinned arXiv version stays fixed.
        request_url = source_url if attempt == 0 else source_url + "?download=1"
        request = urllib.request.Request(request_url, headers={
            "User-Agent": "NYU-kDB-PDF-repair/1.0",
            "Accept": "application/pdf",
            "Accept-Encoding": "identity",
            "Cache-Control": "no-cache",
        })
        try:
            print(f"  Download attempt {attempt + 1}/3: {request_url}", flush=True)
            with urllib.request.urlopen(request, timeout=60) as response:
                if response.status != 200 or response.headers.get("Content-Range"):
                    raise ValueError(f"Incomplete HTTP response: status={response.status}, "
                                     f"range={response.headers.get('Content-Range')}")
                encoding = response.headers.get("Content-Encoding", "identity").lower()
                if encoding != "identity":
                    raise ValueError(f"Unexpected HTTP content encoding: {encoding}")
                resolved = response.geturl()
                final = urllib.parse.urlsplit(resolved)
                wanted = urllib.parse.urlsplit(source_url).path
                if final.scheme != "https" or final.hostname not in {"arxiv.org", "export.arxiv.org"}:
                    raise ValueError("Unexpected redirect outside the arXiv PDF service")
                if final.path not in {wanted, wanted + ".pdf"}:
                    raise ValueError("Redirect changed the requested arXiv version")
                declared = response.headers.get("Content-Length")
                expected = int(declared) if declared is not None else None
                size = 0
                with staged.open("wb") as stream:
                    for chunk in iter(lambda: response.read(1024 * 1024), b""):
                        size += len(chunk)
                        stream.write(chunk)
                print(f"  Received {size:,} bytes; Content-Length={declared or 'not supplied'}", flush=True)
                if expected is not None and size != expected:
                    raise ValueError(f"Incomplete download: received {size}, expected {expected} bytes")
            try:
                count = readable_pages(staged)
            except Exception as exc:
                raise ValueError(f"Downloaded PDF is not readable: {type(exc).__name__}: {exc}") from exc
            return {"resolved_url": resolved, "bytes": size, "pages": count,
                    "sha256": sha256(staged), "http_content_length": expected}
        except urllib.error.HTTPError as exc:
            if exc.code in {401, 403, 429}:
                raise RuntimeError(f"arXiv returned HTTP {exc.code}; stop and retry later") from exc
            problem = exc
        except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError) as exc:
            problem = exc
        staged.unlink(missing_ok=True)
        print(f"  Attempt failed: {type(problem).__name__}: {problem}", flush=True)
        if attempt < 2:
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"All download attempts failed: {problem}")


def repair(root: Path) -> int:
    if not (root / "kdb.toml").is_file():
        raise ValueError("Run from the project folder containing kdb.toml")
    manifest = json.loads((root / "paper_manifest.json").read_text(encoding="utf-8-sig"))
    by_id = {p["arxiv_id"]: p for p in manifest["papers"]}
    selected = []
    for paper_id, version in TARGETS.items():
        paper = by_id[paper_id]
        if (paper["version"] != version
                or paper["pdf_url"] != f"https://arxiv.org/pdf/{paper_id}{version}"
                or paper["destination"] != f"kdb/papers/{paper_id}.pdf"):
            raise ValueError(f"Unexpected manifest entry for {paper_id}; no repair started")
        selected.append(paper)

    audit_path = root / "reports" / "download_log.json"
    audit_bytes = audit_path.read_bytes() if audit_path.exists() else None
    audit = json.loads(audit_bytes.decode("utf-8-sig")) if audit_bytes is not None else {}
    if not isinstance(audit, dict):
        raise ValueError("download_log.json must contain an object")
    backup = None
    passed = 0
    for paper in selected:
        paper_id = paper["arxiv_id"]
        path = root / paper["destination"]
        print(f"\nChecking {path.name}", flush=True)
        initial_hash = sha256(path) if path.exists() else None
        if path.exists():
            try:
                count = readable_pages(path)
            except Exception as exc:
                print(f"  Unreadable local copy ({path.stat().st_size:,} bytes): {exc}", flush=True)
            else:
                record = audit.get(paper_id, {})
                if record.get("source_url") != paper["pdf_url"] or record.get("sha256") != initial_hash:
                    raise ValueError(f"{path.name} is readable but its download record does not match; "
                                     "leaving it untouched for inspection")
                print(f"OK: {path.name} | {count} pages; already readable and recorded", flush=True)
                passed += 1
                continue
        else:
            print("  Local copy is missing", flush=True)

        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="pdf-repair-", dir=root / "reports") as work:
            staged = Path(work) / path.name
            received = fetch_pdf(paper["pdf_url"], staged)
            # Never overwrite a file or log that another command changed meanwhile.
            now_hash = sha256(path) if path.exists() else None
            if now_hash != initial_hash:
                raise RuntimeError(f"{path.name} changed during download; stopping without replacement")
            if (audit_path.read_bytes() if audit_path.exists() else None) != audit_bytes:
                raise RuntimeError("Download log changed during repair; stopping without replacement")

            if backup is None:
                backup = root / "reports" / "pdf-backups" / datetime.now(timezone.utc).strftime("repair-%Y%m%dT%H%M%S%fZ")
                backup.mkdir(parents=True, exist_ok=False)
                if audit_bytes is not None:
                    (backup / "download_log.json").write_bytes(audit_bytes)
                print(f"  Backup folder: {backup}", flush=True)
            old_copy = backup / path.name
            if path.exists():
                shutil.copy2(path, old_copy)
            now = datetime.now(timezone.utc).isoformat()
            updated = dict(audit)
            updated[paper_id] = {
                "name": paper["name"], "version": paper["version"],
                "source_url": paper["pdf_url"], "path": paper["destination"],
                "downloaded_at": now, "verified_readable_at": now,
                "ingest_last": paper["ingest_last"], **received,
            }
            os.replace(staged, path)
            try:
                save_json(audit_path, updated)
            except Exception:
                if old_copy.exists():
                    shutil.copy2(old_copy, path)
                else:
                    path.unlink(missing_ok=True)
                raise
            audit = updated
            audit_bytes = audit_path.read_bytes()
            print(f"REPAIRED: {path.name} | {received['pages']} pages | {received['bytes']:,} bytes", flush=True)
            passed += 1
        time.sleep(3)

    print(f"\nPreviously failing PDFs readable and recorded: {passed}/2")
    print("No model was called. No paper was ingested.")
    return 0 if passed == 2 else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    logging.getLogger("pdfminer").setLevel(logging.ERROR)
    try:
        (args.root / "reports").mkdir(parents=True, exist_ok=True)
        return repair(args.root.resolve())
    except Exception as exc:
        print(f"\nREPAIR STOPPED: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        print("Do not run seeding yet. Share this error and the preceding download output.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
