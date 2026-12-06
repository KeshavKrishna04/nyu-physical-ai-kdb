"""Dry-run or commit records from an extraction preview or a reviewed paper-ingestion receipt."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from kdbagent import ingest, lake
from kdbagent.model_writer import normalized_name
from kdbagent.record_extraction import DatasetBatch
from kdbagent.record_writer import commit, prepare
from kdbagent import result_writer
from preview_records import input_pdf


def check_review_source(preview: DatasetBatch, reviewed: DatasetBatch) -> None:
    """Tie reviewed entities and links to the candidates produced by the extraction agent."""
    dataset_names = {normalized_name(record.name) for record in preview.datasets}
    for record in reviewed.datasets:
        if normalized_name(record.name) not in dataset_names:
            raise ValueError(f"The extraction preview must supply the reviewed dataset {record.name!r}.")
    links = {(normalized_name(record.model), normalized_name(record.dataset)) for record in preview.training_links}
    for record in reviewed.training_links:
        if (normalized_name(record.model), normalized_name(record.dataset)) not in links:
            raise ValueError(f"The extraction preview must supply the reviewed link {record.model!r} to {record.dataset!r}.")


def deferred_candidates(receipt: dict) -> dict:
    """Index the extraction agent's candidates by content, including their original evidence."""
    by_digest = {}
    for item in receipt["deferred"]:
        kind = item["kind"]
        if kind in {"datasets", "training_links"}:
            record = item["records"]
            payload = json.dumps([kind, record], sort_keys=True, ensure_ascii=False).encode("utf-8")
            by_digest[hashlib.sha256(payload).hexdigest()] = (kind, record)
    return by_digest


def draft_review(receipt: dict, path: Path) -> None:
    candidates = deferred_candidates(receipt)
    if not candidates:
        raise ValueError("This receipt has no deferred dataset or training-link candidates.")
    decisions = []
    for digest, (kind, record) in candidates.items():
        label = record["name"] if kind == "datasets" else f"{record['model']} -> {record['dataset']}"
        decisions.append({"candidate": label, "candidate_sha256": digest, "decision": "pending",
                          "reason": "", "record": record})
    draft = {"deferred_review_version": 1, "paper": receipt["paper"],
             "pdf_sha256": receipt["pdf_sha256"], "decisions": decisions}
    if path.exists():
        existing = json.loads(path.read_bytes())
        if ((existing.get("paper"), existing.get("pdf_sha256")) == (draft["paper"], draft["pdf_sha256"])
                and {d["candidate_sha256"] for d in existing["decisions"]} == set(candidates)):
            print(f"Existing review preserved: {path}")
            return
        raise ValueError("The output file exists and belongs to a different review. Choose a new path.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as out:
        json.dump(draft, out, indent=2, ensure_ascii=False)
        out.write("\n")
    print(f"Review draft: {path} | {len(decisions)} candidates, all pending.")
    print("Inspect the source PDF. Set each decision to accept, exclude, or pending. Explain each accept/exclude.")


def reviewed_candidates(receipt: dict, review: dict) -> DatasetBatch:
    """Bind each decision to a candidate, rejecting changed source records and duplicate decisions."""
    if review.get("deferred_review_version") != 1 or receipt.get("paper") != review.get("paper"):
        raise ValueError("Select a deferred review for this paper's ingestion receipt.")
    by_digest = deferred_candidates(receipt)
    selected = {"datasets": [], "training_links": []}
    for decision in review["decisions"]:
        match = by_digest.pop(decision["candidate_sha256"], None)
        if match is None:
            raise ValueError("A reviewed candidate differs from this receipt, is absent, or appears twice.")
        kind, original = match
        name = original["name"] if kind == "datasets" else f"{original['model']} -> {original['dataset']}"
        if decision["decision"] == "pending":
            print(f"PENDING {name}")
            continue
        reason = decision["reason"].strip()
        if not reason or decision["decision"] not in {"accept", "exclude"}:
            raise ValueError("Every review decision needs accept/exclude and a reason.")
        print(f"{decision['decision'].upper()} {name} | {reason}")
        if decision["decision"] == "accept":
            revised = decision.get("record", original)
            check_review_source(DatasetBatch.model_validate({kind: [original]}),
                                DatasetBatch.model_validate({kind: [revised]}))
            selected[kind].append(revised)
    return DatasetBatch.model_validate(selected)


def findings(checked) -> None:
    for finding in checked.errors + checked.warnings:
        print(f"{finding.level} {finding.rule} {finding.path}: {finding.message}")


def write_receipt(project, name, details):
    folder = project / "reports" / "ingestion"
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    receipt = folder / f"{name}-{stamp}.json"
    with receipt.open("x", encoding="utf-8") as out:
        json.dump(details, out, indent=2, ensure_ascii=False)
        out.write("\n")
    return receipt


def ingest_result(ctx, args, project, pdf, report, report_bytes):
    prepared = result_writer.prepare(ctx, pdf, report)
    print(f"Source: {pdf.name} | Model requests: 0 | Lake snapshot: {prepared.snapshot}")
    row = prepared.row
    operation = "KEEP" if prepared.previous_row else "INSERT"
    if prepared.plan and prepared.plan.row_edits:
        operation = prepared.plan.row_edits[0].op.upper()
    print(f"{operation} {prepared.row_path}")
    print(f"{row['title']}: {row['value']}% over {row['trials']} trials.")
    print("Embodiment: Franka Emika Panda in simulation.")
    names = {source.sha256: source.path.name for source in prepared.sources}
    print("Cited evidence:")
    for index, ref in enumerate(row["evidence"]):
        print(f"  {index}: {names.get(ref['sha256'], ref['sha256'])}, PDF p{ref['page']} | {ref.get('quote', ref.get('value'))}")
    if prepared.pending_media:
        print("PREFLIGHT OK: RegisterMedia planned for " + ", ".join(prepared.pending_media) + ".")
        print("UpsertObjects requires the original PDFs to be registered, so its dry run will occur during --commit.")
    else:
        print(f"DRY RUN OK: {len(prepared.plan.row_edits)} proposed result row edits.")
    if not args.commit:
        print("Review the cell, conditions and passages above. Add --commit to register highlights and store the result.")
        return 0

    actions = result_writer.commit(ctx, prepared)
    checked = ingest.check(ctx, [prepared.row_path])
    findings(checked)
    receipt = write_receipt(project, f"{pdf.stem}-results", {
        "source_report": str(args.report.resolve()), "source_report_sha256": hashlib.sha256(report_bytes).hexdigest(),
        "source_pdf_sha256": report["pdf_sha256"], "cell": report["table_cell"], "result": row,
        "model_requests": 0, "rows": [prepared.row_path], "actions": actions,
        "snapshot_before": prepared.snapshot, "snapshot_after": ctx.lake.snapshot(),
        "highlighted_pdfs": [str(source.annotated) for source in prepared.sources], "checks": asdict(checked),
    })
    for source in prepared.sources:
        print("Highlighted PDF:", source.annotated)
    print("Receipt:", receipt)
    if checked.errors:
        print("CHECK FAILED after submission. Review the findings and receipt.")
        return 1
    print(f"STORED: 1 result row present; 0 validation/grounding errors, {len(checked.warnings)} warnings.")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="Dataset/results preview or paper-ingestion receipt JSON")
    parser.add_argument("--review", type=Path, help="Reviewed dataset/training records with the source PDF's SHA-256")
    parser.add_argument("--draft-review", type=Path, help="Create a local review worksheet from the receipt's deferred candidates")
    parser.add_argument("--config", type=Path, default=Path("kdb.toml"))
    parser.add_argument("--commit", action="store_true", help="Submit the typed actions and verify the stored rows")
    args = parser.parse_args(argv)
    ctx = None
    writing = False
    try:
        project = args.config.resolve().parent
        report_bytes = args.report.read_bytes()
        report = json.loads(report_bytes)
        if args.draft_review:
            if args.review or args.commit:
                raise ValueError("Run --draft-review by itself, then use --review to validate decisions.")
            pdf = input_pdf(project, project / "kdb" / "papers" / (report["paper"] + ".pdf"))
            if hashlib.sha256(pdf.read_bytes()).hexdigest() != report.get("pdf_sha256"):
                raise ValueError("The PDF bytes do not match the paper-ingestion receipt.")
            draft_review(report, args.draft_review)
            return 0
        if report.get("focus") == "results":
            if args.review:
                raise ValueError("Use the positioned results preview directly. --review is for datasets and training links.")
            pdf = input_pdf(project, project / report["pdf"])
            ctx = lake.open_context(args.config.resolve(), project / "kdb")
            writing = args.commit
            return ingest_result(ctx, args, project, pdf, report, report_bytes)
        if args.review is None:
            raise ValueError("Dataset and training previews need --review with the reviewed records file.")
        review_bytes = args.review.read_bytes()
        review = json.loads(review_bytes)
        if "deferred_review_version" in review:
            records = reviewed_candidates(report, review)
            pdf = input_pdf(project, project / "kdb" / "papers" / (report["paper"] + ".pdf"))
        else:
            if (report.get("records_preview_version"), report.get("focus"), report.get("quote_location_check")) != (1, "datasets", "passed"):
                raise ValueError("Select a successful version 1 dataset preview report.")
            pdf = input_pdf(project, project / report["pdf"])
            preview = DatasetBatch.model_validate(report["records"])
            records = DatasetBatch.model_validate(review["records"])
            check_review_source(preview, records)
        digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
        if digest != report.get("pdf_sha256") or digest != review.get("pdf_sha256"):
            raise ValueError("The review, preview and local PDF must identify the same source bytes.")
        if "deferred_review_version" in review and not (records.datasets or records.training_links):
            if args.commit:
                if not any(item["decision"] == "exclude" for item in review["decisions"]):
                    raise ValueError("All decisions are pending. Nothing can be committed.")
                receipt = write_receipt(project, f"{pdf.stem}-decisions", {
                    "source_report": str(args.report.resolve()),
                    "source_report_sha256": hashlib.sha256(report_bytes).hexdigest(),
                    "source_pdf_sha256": digest, "decisions": review["decisions"], "rows": [],
                })
                print("Decision receipt:", receipt)
            print("No accepted records. Zero row edits.")
            return 0
        ctx = lake.open_context(args.config.resolve(), project / "kdb")
        prepared = prepare(ctx, ingest.Paper(pdf, digest), records)
        print(f"Source: {pdf.name} | Model requests: 0 | Lake snapshot: {prepared.snapshot}")
        edits = 0
        for batch in prepared.batches:
            operations = {edit.iri: edit.op.upper() for edit in batch.plan.row_edits}
            for row in batch.params["rows"]:
                op = operations.get(row["iri"], "KEEP")
                print(f"{op} {batch.table}/{row['iri']}")
                print(json.dumps({k: v for k, v in row.items() if k != "iri"}, ensure_ascii=False, indent=2))
            edits += len(batch.plan.row_edits)
        for link in records.training_links:
            print(f"Training scope: {link.scope}")
        print(f"DRY RUN OK: {edits} proposed row edits; {len(prepared.marks)} distinct source passages.")
        if not args.commit:
            print("Add --commit to register the highlights and submit the plan.")
            return 0

        writing = True
        actions = commit(ctx, prepared)
        checked = ingest.check(ctx, prepared.row_paths)
        findings(checked)
        receipt = write_receipt(project, f"{pdf.stem}-datasets", {
            "source_report": str(args.report.resolve()), "source_report_sha256": hashlib.sha256(report_bytes).hexdigest(),
            "review": str(args.review.resolve()), "review_sha256": hashlib.sha256(review_bytes).hexdigest(),
            "source_pdf_sha256": digest, "extraction_model": report.get("model"),
            "reviewed_by": ctx.actor, "model_requests": 0,
            **({"decisions": review["decisions"]} if "deferred_review_version" in review else {}),
            "reviewed_records": records.model_dump(mode="json"), "rows": prepared.row_paths,
            "actions": actions, "snapshot_before": prepared.snapshot, "snapshot_after": ctx.lake.snapshot(),
            "highlighted_pdf": str(prepared.annotated), "checks": asdict(checked),
        })
        print("Highlighted PDF:", prepared.annotated)
        print("Receipt:", receipt)
        if checked.errors:
            print("CHECK FAILED after submission. Review the findings and receipt.")
            return 1
        print(f"STORED: {len(prepared.row_paths)} reviewed rows present; "
              f"{len(checked.errors)} validation/grounding errors, {len(checked.warnings)} warnings.")
        return 0
    except Exception as exc:
        print(f"FAIL ({type(exc).__name__}): {exc}")
        if writing:
            print("Review the action log for completed actions. You can rerun the same command after fixing the failure.")
        return 1
    finally:
        if ctx is not None:
            ctx.lake.close()


if __name__ == "__main__":
    raise SystemExit(main())
