"""Store a previously generated preview. No model/API calls; no guessed facts.

Without --commit, check the report and show candidate rows without writing them.
With --commit, invoke the project's write_rows and check the stored evidence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from kdbagent import ingest, lake as KL
from kdbagent.model_writer import prepare


def load_preview(report_path, project):
    report = json.loads(report_path.read_text(encoding="utf-8-sig"))
    if report.get("preview_version", 0) < 3 or report.get("quote_location_check") != "passed":
        raise ValueError("Choose a successful version-3 extraction preview report.")
    pdf = (project / report["pdf"]).resolve()
    if pdf.parent != (project / "kdb" / "papers").resolve() or pdf.suffix.lower() != ".pdf":
        raise ValueError("The report must name a PDF in this project's kdb/papers.")
    digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
    if digest != report.get("pdf_sha256"):
        raise ValueError("Report/PDF SHA-256 mismatch. Do not use a different PDF version.")
    facts = [ingest.Fact.model_validate(x) for x in report["facts"]]
    if not 1 <= len(facts) <= 3:
        raise ValueError("This first milestone accepts the preview's 1-3 facts.")
    if any(f.page not in report.get("pages", []) for f in facts):
        raise ValueError("A fact cites a page outside the preview's supplied pages.")
    return report, ingest.Paper(pdf, digest), facts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--config", type=Path, default=Path("kdb.toml"))
    parser.add_argument("--commit", action="store_true")
    args = parser.parse_args(argv)
    ctx = None
    try:
        project = args.config.resolve().parent
        report, paper, facts = load_preview(args.report, project)
        ctx = KL.open_context(args.config.resolve(), project / "kdb", model=report.get("model"))
        draft = prepare(ctx, paper, facts)
        print(f"Source: {paper.pdf.name}; extracted facts: {len(facts)}")
        print(f"Candidate rows: 1 paper, {len(draft.models)} model(s).")
        for row in draft.models:
            print(f"models/{row['iri']} | {len(row['evidence'])} evidence entries")
        print("Model requests: 0. Semantic support still needs human review.")
        if not args.commit:
            print("PREVIEW ONLY: no rows/media written. This is preparation, not an UpsertObjects action dry-run.")
            print("Add --commit to register media, dry-run the typed actions, submit and check.")
            return 0
        rows = ingest.write_rows(ctx, paper, facts)
        checked = ingest.check(ctx, rows)
        for p in checked.errors + checked.warnings:
            print(f"{p.level} {p.rule}: {p.message}")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        folder = project / "reports" / "ingestion"
        folder.mkdir(parents=True, exist_ok=True)
        receipt = folder / f"{paper.arxiv_id}-{stamp}.json"
        receipt.write_text(json.dumps({"source_report": str(args.report.resolve()),
            "source_report_sha256": hashlib.sha256(args.report.read_bytes()).hexdigest(),
            "source_pdf_sha256": paper.sha256, "rows": rows,
            "annotated_pdf": str(draft.annotated.resolve()), "facts_stored": len(facts),
            "whole_paper_ingested": False, "model_requests": 0,
            "errors": len(checked.errors), "warnings": len(checked.warnings)}, indent=2) + "\n", encoding="utf-8")
        print("Receipt:", receipt)
        print("Highlighted PDF:", draft.annotated)
        if checked.errors:
            print("CHECK FAILED: actions have committed; inspect findings before further ingestion.")
            return 1
        print(f"PASS: {len(rows)} paper/model rows present; {len(checked.errors)} errors, {len(checked.warnings)} warnings.")
        print("This stores the preview's facts only, not the entire paper.")
        return 0
    except Exception as exc:
        print(f"FAIL ({type(exc).__name__}): {exc}")
        if args.commit:
            print("Inspect the action log: an earlier action may have committed. Reruns are designed to be idempotent.")
        return 1
    finally:
        if ctx is not None:
            ctx.lake.close()


if __name__ == "__main__":
    raise SystemExit(main())
