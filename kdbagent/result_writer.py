"""Store position-checked benchmark results with their PDF evidence."""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import pdfplumber
from kdb_tools import ground, media
from kdb_tools.actions import Context, Plan
from kdb_tools.actions.objects import RegisterMedia, UpsertObjects, read_row
from kdb_tools.annotate import highlight

from .model_writer import model_rows
from .oft_table import OFT_PDF, PANDA_QUOTE, extract_openvla_oft_result
from .record_extraction import ResultBatch, term_catalog
from .record_writer import evidence_key, resolve
from .table_results import OPENVLA_PDF, ROBOTICS, extract_openvla_result, one_box

RESULT = "https://kdb.aegean.ai/vla/classes/result"
PANDA = ROBOTICS + "embodiments/franka-panda"
ENVIRONMENT_QUOTE = "use the same initial environment configurations provided by the original LIBERO benchmark."
REPORT_FIELDS = ("pdf_sha256", "pages", "records", "located_evidence", "table_cell")


@dataclass
class Source:
    path: Path
    sha256: str
    origin: str
    marks: list[tuple]
    annotated: Path

    def registration(self) -> dict:
        return {"path": str(self.path), "origin": self.origin}


@dataclass
class PreparedResult:
    snapshot: int
    params: dict
    previous_rows: dict[str, dict | None]
    plan: Plan | None
    sources: list[Source]
    pending_media: list[str]
    annotation_origin: str = "Table 12 result evidence"

    @property
    def row(self) -> dict:
        return self.params["rows"][0]

    @property
    def previous_row(self) -> dict | None:
        return self.previous_rows[self.row["iri"]]

    @property
    def row_path(self) -> str:
        return f"results/{self.row['iri']}"

    @property
    def row_paths(self) -> list[str]:
        return [f"results/{row['iri']}" for row in self.params["rows"]]


def verify_preview(report: dict, extracted: dict) -> None:
    if (report.get("records_preview_version"), report.get("focus"), report.get("extraction_method")) != (
        1, "results", "positioned_pdf_cell",
    ):
        raise ValueError("Choose a position-checked results preview made by preview_records.py.")
    if any(report.get(field) != extracted[field] for field in REPORT_FIELDS):
        raise ValueError("The preview's values or evidence differ from the PDF. Regenerate the results preview.")


def verify_registered_source(ctx: Context, pdf: Path, sha256: str) -> None:
    registered = ctx.lake.con.execute("SELECT media FROM papers WHERE arxiv_id = ?", [pdf.stem]).fetchall()
    if registered != [(sha256,)]:
        raise ValueError(f"The result needs the existing Paper row for the exact PDF bytes of {pdf.name}.")


def prepare(ctx: Context, pdf: Path, report: dict) -> PreparedResult:
    """Verify the table cell and source papers, then plan the media and Result actions."""
    snapshot = ctx.lake.snapshot()
    pdf = pdf.resolve()
    is_oft = pdf == ctx.path(f"papers/{OFT_PDF}").resolve()
    if not is_oft and pdf != ctx.path(f"papers/{OPENVLA_PDF}").resolve():
        raise ValueError(f"Use a positioned results preview for {OPENVLA_PDF} or {OFT_PDF}.")
    catalog = term_catalog(ctx.root)
    extracted = extract_openvla_oft_result(pdf, catalog) if is_oft else extract_openvla_result(pdf, catalog)
    verify_preview(report, extracted)
    source_sha = extracted["pdf_sha256"]
    verify_registered_source(ctx, pdf, source_sha)
    known_panda = catalog.get(PANDA)
    if known_panda is None or known_panda["kind"] != "embodiments" or "robotics" not in known_panda["families"]:
        raise ValueError("The Franka Emika Panda Term is missing. Run the course's ontology seed.")

    candidate = ResultBatch.model_validate(extracted["records"]).results[0]
    conditions = {field: getattr(candidate, field) for field in ("task", "benchmark", "suite")}
    if any(term is None or term.term_iri is None for term in conditions.values()):
        raise ValueError("The local ontology must map the task, benchmark and suite for this result.")
    models = {row["iri"]: row for row in model_rows(ctx)}
    name = "OpenVLA-OFT" if is_oft else "OpenVLA"
    model_iri = resolve([name], models, "Model")
    if model_iri is None:
        raise ValueError(f"The result needs an existing Model row named {name!r} or carrying that alias.")

    refs = [{"sha256": source_sha, "page": ref["page"], "quote": ref["quote"], "bbox": ref["bboxes"][0]}
            for ref in extracted["located_evidence"]]
    if is_oft:
        documents = [(pdf, source_sha, "v2")]
        slug = "openvla-oft-libero-long-2502.19645-table-i-filtered-additional-inputs"
        title = "OpenVLA-OFT on LIBERO-Long (Table I, filtered demonstrations, additional inputs)"
    else:
        oft = ctx.path(f"papers/{OFT_PDF}")
        if not oft.is_file():
            raise ValueError(f"Place the pinned OpenVLA-OFT v2 PDF at kdb/papers/{OFT_PDF}.")
        oft_bytes = oft.read_bytes()
        oft_sha = media.sha256_of(oft_bytes)
        with pdfplumber.open(io.BytesIO(oft_bytes)) as document:
            if len(document.pages) < 5:
                raise ValueError("The OpenVLA-OFT source must be the complete v2 PDF.")
            panda_box = one_box(document.pages[4], PANDA_QUOTE)
        with pdfplumber.open(pdf) as document:
            setup_box = one_box(document.pages[36], ENVIRONMENT_QUOTE)
        refs += [
            {"sha256": source_sha, "page": 37, "quote": ENVIRONMENT_QUOTE, "bbox": setup_box},
            {"sha256": oft_sha, "page": 5, "quote": PANDA_QUOTE, "bbox": panda_box},
        ]
        documents = [(pdf, source_sha, "v3"), (oft, oft_sha, "v2")]
        slug = "openvla-libero-long-2406.09246-table-12"
        title = "OpenVLA fine-tuned with LoRA on LIBERO-Long (Table 12)"
    iri = ctx.iri_base + "results/" + slug
    row = {"iri": iri, "title": title,
           "model": model_iri, "value": float(candidate.numeric_value()), "metric": "success rate (%)",
           "trials": candidate.trials, "trials_reported": True, "embodiment": PANDA,
           **{field: term.term_iri for field, term in conditions.items()}}
    origin = "OpenVLA-OFT Table I result evidence" if is_oft else "Table 12 result evidence"
    return prepare_rows(ctx, snapshot, documents, [(row, refs)], origin)


def prepare_rows(ctx: Context, snapshot: int, documents: list[tuple[Path, str, str]],
                 records: list[tuple[dict, list[dict]]], annotation_origin: str) -> PreparedResult:
    """Preserve prior evidence indexes and plan all reviewed rows as one typed action."""
    if not records:
        raise ValueError("There are no mapped Result rows to prepare.")
    marks: dict[str, dict[tuple, tuple]] = {sha: {} for _, sha, _ in documents}
    rows, previous_rows = [], {}
    for candidate, refs in records:
        row = dict(candidate)
        iri = row["iri"]
        if iri in previous_rows:
            raise ValueError(f"The same Result IRI appears twice in the proposed action: {iri}")
        previous = read_row(ctx, "results", iri)
        previous_rows[iri] = previous
        if previous and any(previous[key] != row[key] for key in (
            "model", "task", "benchmark", "suite", "embodiment", "trials", "value", "metric",
        )):
            raise ValueError(f"The existing row {iri} has conflicting result fields. Inspect its evidence before editing it.")
        raw_evidence = previous["evidence"] if previous else None
        evidence = list(json.loads(raw_evidence) if isinstance(raw_evidence, str) else raw_evidence or [])
        indexes = {evidence_key(ref): i for i, ref in enumerate(evidence) if "quote" in ref and "bbox" in ref}
        for ref in refs:
            key = evidence_key(ref)
            if key not in indexes:
                indexes[key] = len(evidence)
                evidence.append(ref)
            marks[ref["sha256"]][iri, key] = (
                ref["page"], ref["quote"], f"{iri}#evidence/{indexes[key]}", ref["bbox"],
            )
        row["evidence"] = evidence
        rows.append(row)
    params = {"class_iri": RESULT, "rows": rows}

    sources, pending_media = [], []
    for path, sha, version in documents:
        ordered = sorted(marks[sha].values())
        digest = hashlib.sha256(json.dumps(ordered, ensure_ascii=False).encode()).hexdigest()[:16]
        marked = ctx.path(f"annotated/{path.stem}-{sha[:12]}-result-{digest}.pdf")
        source = Source(path, sha, f"https://arxiv.org/abs/{path.stem}{version}", ordered, marked)
        if RegisterMedia().dry_run(ctx, source.registration()).row_edits:
            pending_media.append(path.name)
        sources.append(source)

    # The action requires its referenced originals in kdb.media before it can plan the row.
    plan = None if pending_media else UpsertObjects().dry_run(ctx, params)
    if ctx.lake.snapshot() != snapshot:
        raise ValueError("The lake changed while preparing this result. Run the dry run again.")
    return PreparedResult(snapshot, params, previous_rows, plan, sources, pending_media, annotation_origin)


def make_highlights(source: Source) -> None:
    if not source.annotated.exists():
        source.annotated.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix="result-", dir=source.annotated.parent) as folder:
            staged = Path(folder) / source.annotated.name
            if not all(highlight(source.path, staged, source.marks)):
                raise ValueError(f"Could not highlight all cited text in {source.path.name}.")
            staged.replace(source.annotated)
    marked = ground.Paper(source.annotated)
    try:
        pages = {page: marked.highlights(page) for page in {mark[0] for mark in source.marks}}
        for page, _, _, bbox in source.marks:
            if not any(ground.iou(bbox, box) >= ground.MIN_IOU for box in pages[page]):
                raise ValueError(f"A required highlight is missing from {source.annotated.name}, PDF page {page}.")
    finally:
        marked.close()


def commit(ctx: Context, prepared: PreparedResult) -> list[str]:
    """Stage all highlighted PDFs before submitting any actions, then write the result last."""
    if ctx.lake.snapshot() != prepared.snapshot:
        raise ValueError("The lake changed after preparation. Run the dry run again.")
    for source in prepared.sources:
        if media.sha256_of(source.path.read_bytes()) != source.sha256:
            raise ValueError(f"The source PDF changed after preparation: {source.path.name}.")
        make_highlights(source)
    if ctx.lake.snapshot() != prepared.snapshot:
        raise ValueError("The lake changed while the highlights were being made. Run the dry run again.")

    register, actions = RegisterMedia(), []
    for source in prepared.sources:
        if media.sha256_of(source.path.read_bytes()) != source.sha256:
            raise ValueError(f"The source PDF changed while the highlights were being made: {source.path.name}.")
        original_id = register.submit(ctx, source.registration())
        marked_id = register.submit(ctx, {"path": str(source.annotated), "origin": prepared.annotation_origin,
                                          "annotates": source.sha256})
        actions.extend(action_id for action_id in (original_id, marked_id) if action_id)

    action = UpsertObjects()
    plan = action.dry_run(ctx, prepared.params)
    if any(read_row(ctx, "results", iri) != previous for iri, previous in prepared.previous_rows.items()) or (
        prepared.plan is not None and plan.row_edits != prepared.plan.row_edits
    ):
        raise ValueError("The proposed result row changed. Run the dry run again.")
    action_id = action.submit(ctx, prepared.params, plan)
    if action_id:
        actions.append(action_id)
    return actions
