"""Download the course's exact PDF versions; this script never ingests a paper.

Run from your project root:
    uv run python scripts/download_papers.py --list
    uv run python scripts/download_papers.py --seed-only
    uv run python scripts/download_papers.py
    uv run python scripts/download_papers.py --verify-only
"""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def is_pdf(path: Path) -> bool:
    with path.open("rb") as stream:
        return stream.read(5) == b"%PDF-"

def save_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--manifest", type=Path, default=Path(__file__).resolve().parents[1] / "paper_manifest.json")
    parser.add_argument("--seed-only", action="store_true")
    parser.add_argument("--list", action="store_true", help="print planned downloads, no network or writes")
    parser.add_argument("--verify-only", action="store_true", help="check local bytes against this script's download log")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    papers = [p for p in manifest["papers"] if not args.seed_only or p["needed_for_seed"]]
    if args.list:
        for paper in papers:
            label = " [INGEST LAST]" if paper["ingest_last"] else ""
            print(f'{paper["name"]}: {paper["pdf_url"]} -> {paper["destination"]}{label}')
        print(f"{len(papers)} PDFs selected; nothing downloaded or ingested.")
        return 0
    root = args.root.resolve()
    audit_path = root / "reports" / "download_log.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.exists() else {}
    errors = []
    for paper in papers:
        destination = root / paper["destination"]
        key = paper["arxiv_id"]
        record = audit.get(key)
        try:
            if destination.exists():
                if not is_pdf(destination):
                    raise ValueError("existing file is not a PDF")
                if not record or record.get("source_url") != paper["pdf_url"]:
                    raise ValueError("existing PDF lacks a matching version download record; move it to a backup folder and rerun")
                if digest(destination) != record["sha256"]:
                    raise ValueError("existing bytes differ from the recorded download; inspect, do not overwrite originals")
                print(f'OK {key}{paper["version"]}')
                continue
            if args.verify_only:
                raise FileNotFoundError("PDF is missing")
            destination.parent.mkdir(parents=True, exist_ok=True)
            partial = destination.with_suffix(".pdf.part")
            request = urllib.request.Request(paper["pdf_url"], headers={"User-Agent": "NYU-kDB-course-download/1.0"})
            # Sequential requests, short bounded retries; no unversioned fallback.
            for attempt in range(3):
                try:
                    with urllib.request.urlopen(request, timeout=45) as response, partial.open("wb") as stream:
                        final_url = response.url
                        for chunk in iter(lambda: response.read(1024 * 1024), b""):
                            stream.write(chunk)
                    if not is_pdf(partial):
                        raise ValueError("response was not a PDF; possibly an error page")
                    break
                except (urllib.error.URLError, TimeoutError, OSError):
                    if attempt == 2:
                        raise
                    time.sleep(3 * (attempt + 1))
            if destination.exists():
                raise FileExistsError("destination appeared during download; refusing to overwrite")
            sha = digest(partial)
            partial.rename(destination)
            audit[key] = {
                "name": paper["name"], "version": paper["version"],
                "source_url": paper["pdf_url"], "resolved_url": final_url,
                "path": paper["destination"], "sha256": sha,
                "bytes": destination.stat().st_size,
                "downloaded_at": datetime.now(timezone.utc).isoformat(),
                "ingest_last": paper["ingest_last"],
            }
            save_json(audit_path, audit)
            print(f'DOWNLOADED {key}{paper["version"]}' + (" [INGEST LAST]" if paper["ingest_last"] else ""))
            time.sleep(3)
        except (OSError, ValueError, urllib.error.URLError, TimeoutError) as exc:
            message = f'{key}{paper["version"]}: {exc}'
            errors.append(message)
            print("ERROR " + message, file=sys.stderr)
    print(f"{len(papers) - len(errors)}/{len(papers)} selected PDFs verified. No paper was ingested.")
    print("Hashes detect later byte changes; they are not a comparison with the grader's private PDF copies.")
    return 1 if errors else 0

if __name__ == "__main__":
    raise SystemExit(main())

