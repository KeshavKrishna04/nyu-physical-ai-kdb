"""Store reviewed dataset and training records through the course's typed actions."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from kdb_tools import ground, media
from kdb_tools.actions import Plan
from kdb_tools.actions.objects import RegisterMedia, UpsertObjects, read_row
from kdb_tools.agent import Chunk
from kdb_tools.annotate import highlight
from kdb_tools.validate import normalize_name

from .model_writer import normalized_name
from .record_extraction import DatasetBatch, candidate_review, evidence_fields, locate_evidence, mapping_errors, term_catalog

DATASET = "https://kdb.aegean.ai/vla/classes/dataset"
TRAINED_ON = "https://kdb.aegean.ai/vla/classes/trained-on"
TERM_LISTS = ("collection", "embodiments", "tasks", "modalities")


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", normalized_name(name)).strip("-")[:96]


def names(row: dict) -> list[str]:
    return [row["title"], *(row.get("aliases") or [])]


def resolve(names_to_find: list[str], rows: dict[str, dict], kind: str) -> str | None:
    wanted = {normalized_name(name) for name in names_to_find}
    matches = [iri for iri, row in rows.items() if any(normalized_name(name) in wanted for name in names(row))]
    if len(matches) > 1:
        raise ValueError(f"{kind} names {names_to_find!r} identify more than one row: {', '.join(matches)}")
    return matches[0] if matches else None


def evidence_key(ref: dict) -> tuple:
    return ref["sha256"], ref["page"], ref["quote"], tuple(ref["bbox"])


@dataclass
class BatchPlan:
    table: str
    params: dict
    plan: Plan


@dataclass
class PreparedRecords:
    snapshot: int
    batches: list[BatchPlan]
    marks: list[tuple]
    annotated: Path
    source_pdf: Path
    source_sha256: str

    @property
    def row_paths(self) -> list[str]:
        return [f"{batch.table}/{row['iri']}" for batch in self.batches for row in batch.params["rows"]]


def prepare(ctx, paper, batch: DatasetBatch) -> PreparedRecords:
    """Resolve entities, locate citations and obtain real UpsertObjects plans."""
    snapshot = ctx.lake.snapshot()
    if not (batch.datasets or batch.training_links):
        raise ValueError("The review needs a dataset or training relationship.")
    if media.sha256_of(paper.pdf.read_bytes()) != paper.sha256:
        raise ValueError("The current PDF differs from the preview's SHA-256.")
    sources = ctx.lake.con.execute("SELECT media FROM papers WHERE arxiv_id = ?", [paper.arxiv_id]).fetchall()
    if sources != [(paper.sha256,)]:
        raise ValueError("This step needs one existing paper row for these PDF bytes. Ingest its model preview first.")
    original = media.lookup(ctx.lake, paper.sha256)
    if original is None:
        raise ValueError("The source paper needs to be registered in the lake before the dry run.")
    if isinstance(problem := media.fetch(ctx.store, original), str):
        raise ValueError(problem)

    errors = mapping_errors(batch, term_catalog(ctx.root))
    for entry in candidate_review(batch):
        errors.extend(f"{entry['record']}: {gap}" for gap in entry["missing_or_deferred"])
    if errors:
        raise ValueError("\n".join(errors))
    pages = sorted({ref.page for _, ref in evidence_fields(batch)})
    try:
        located = locate_evidence(batch, Chunk(paper.pdf, pages), paper.sha256)
    except IndexError as exc:
        raise ValueError("The review cites a page outside the PDF.") from exc
    refs = {}
    for item in located:
        if len(item["bboxes"]) != 1:
            raise ValueError(f"{item['field']} occurs more than once on page {item['page']}. Quote more surrounding text.")
        refs[item["page"], item["quote"]] = {
            "sha256": paper.sha256, "page": item["page"], "quote": item["quote"], "bbox": item["bboxes"][0],
        }

    models = {iri: {"title": title, "aliases": aliases} for iri, title, aliases in
              ctx.lake.con.execute("SELECT iri, title, aliases FROM models").fetchall()}
    datasets = {iri: {"title": title, "aliases": aliases} for iri, title, aliases in
                ctx.lake.con.execute("SELECT iri, title, aliases FROM datasets").fetchall()}
    owners: dict[str, set[str]] = {}
    for iri, title in ctx.lake.con.execute("SELECT iri, title FROM papers").fetchall():
        owners.setdefault(normalize_name(title), set()).add(iri)
    for entities in (models, datasets):
        for iri, row in entities.items():
            for name in names(row):
                owners.setdefault(normalize_name(name), set()).add(iri)

    marks = {}

    def row_evidence(iri, old, record):
        raw = old.get("evidence")
        merged = list(json.loads(raw) if isinstance(raw, str) else raw or [])
        for _, citation in evidence_fields(record):
            ref = refs[citation.page, citation.quote]
            if ref not in merged:
                merged.append(ref)
            index = merged.index(ref)
            marks.setdefault(evidence_key(ref), (ref["page"], ref["quote"], f"{iri}#evidence/{index}", ref["bbox"]))
        return merged

    dataset_rows = {}
    for record in batch.datasets:
        iri = resolve([record.name, *record.aliases], datasets, "Dataset")
        if iri is None:
            suffix = slug(record.name) or hashlib.sha256(record.name.encode()).hexdigest()[:16]
            iri = ctx.iri_base + "datasets/" + suffix
            if iri in datasets:
                raise ValueError(f"The dataset identifier {iri} belongs to another name. Resolve its aliases first.")
        if iri in dataset_rows:
            raise ValueError(f"The review contains two records for {iri}.")
        old = read_row(ctx, "datasets", iri) or {}
        title = old.get("title") or record.name
        aliases = list(dict.fromkeys([*(old.get("aliases") or []), record.name, *record.aliases]))
        aliases = [name for name in aliases if name != title]
        for name in [title, *aliases]:
            key = normalize_name(name)
            if key and owners.get(key, set()) - {iri}:
                raise ValueError(f"Dataset name {name!r} already belongs to another entity.")
            owners.setdefault(key, set()).add(iri)

        evidence = row_evidence(iri, old, record)
        first = record.evidence[0]
        index = evidence.index(refs[first.page, first.quote])
        description = " ".join(record.description.split())
        line = f"[evidence {index}] arXiv {paper.arxiv_id}, PDF page {first.page}, reports: {description}"
        lines = (old.get("description") or "").splitlines()
        if line not in lines:
            lines.append(line)
        row = {"iri": iri, "title": title, "aliases": aliases, "description": "\n".join(lines), "evidence": evidence}
        for field in TERM_LISTS:
            terms = [term.term_iri for term in getattr(record, field)]
            if terms:
                row[field] = list(dict.fromkeys([*(old.get(field) or []), *terms]))
        dataset_rows[iri] = row
        datasets[iri] = row

    link_rows = {}
    for record in batch.training_links:
        model_iri = resolve([record.model], models, "Model")
        dataset_iri = resolve([record.dataset], datasets, "Dataset")
        if not model_iri or not dataset_iri:
            raise ValueError(f"The training link needs existing or planned endpoints: {record.model} and {record.dataset}.")
        role = record.role.term_iri
        key = (model_iri, dataset_iri, role)
        matches = ctx.lake.con.execute("SELECT iri FROM trained_on WHERE model = ? AND dataset = ? AND role = ?", key).fetchall()
        if len(matches) > 1:
            raise ValueError(f"There is more than one stored training relationship for {key}.")
        digest = hashlib.sha256(json.dumps(key).encode()).hexdigest()[:16]
        iri = matches[0][0] if matches else f"{ctx.iri_base}trained_on/{slug(record.model)}-{digest}"
        if iri in link_rows:
            raise ValueError(f"The review contains two records for {iri}.")
        old = read_row(ctx, "trained_on", iri) or {}
        if old and (old["model"], old["dataset"], old["role"]) != key:
            raise ValueError(f"Training relationship identifier collision: {iri}")
        link_rows[iri] = {"iri": iri, "model": model_iri, "dataset": dataset_iri, "role": role,
                          "evidence": row_evidence(iri, old, record)}

    action = UpsertObjects()
    batches = []
    for table, class_iri, rows in (("datasets", DATASET, dataset_rows), ("trained_on", TRAINED_ON, link_rows)):
        if rows:
            params = {"class_iri": class_iri, "rows": list(rows.values())}
            batches.append(BatchPlan(table, params, action.dry_run(ctx, params)))
    if ctx.lake.snapshot() != snapshot:
        raise ValueError("The lake changed during preparation. Run the dry run again.")
    sorted_marks = sorted(marks.values())
    digest = hashlib.sha256(json.dumps(sorted_marks, ensure_ascii=False).encode()).hexdigest()[:16]
    annotated = ctx.path(f"annotated/{paper.arxiv_id}-{paper.sha256[:12]}-records-{digest}.pdf")
    return PreparedRecords(snapshot, batches, sorted_marks, annotated, paper.pdf, paper.sha256)


def commit(ctx, prepared: PreparedRecords) -> list[str]:
    """Register a highlighted copy, then apply dataset edits before link edits."""
    if ctx.lake.snapshot() != prepared.snapshot:
        raise ValueError("The lake changed after preparation. Run the dry run again.")
    if media.sha256_of(prepared.source_pdf.read_bytes()) != prepared.source_sha256:
        raise ValueError("The source PDF changed after preparation.")
    target = prepared.annotated
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix="records-", dir=target.parent) as staging:
            copy = Path(staging) / target.name
            if not all(highlight(prepared.source_pdf, copy, prepared.marks)):
                raise ValueError("A reviewed quote could not be highlighted.")
            copy.replace(target)
    annotated = ground.Paper(target)
    try:
        for page, _, _, bbox in prepared.marks:
            if page > annotated.pages or not any(
                ground.iou(bbox, box) >= ground.MIN_IOU for box in annotated.highlights(page)
            ):
                raise ValueError(f"The generated copy lacks a required highlight on page {page}: {target}")
    finally:
        annotated.close()
    if ctx.lake.snapshot() != prepared.snapshot:
        raise ValueError("The lake changed while the highlights were prepared. Run the dry run again.")
    register = RegisterMedia()
    params = {"path": str(target), "origin": "Reviewed dataset and training evidence",
              "annotates": prepared.source_sha256}
    ids = []
    media_plan = register.dry_run(ctx, params)
    if media_plan.snapshot != prepared.snapshot:
        raise ValueError("The lake changed before media registration. Run the dry run again.")
    action_id = register.submit(ctx, params, media_plan)
    if action_id:
        ids.append(action_id)

    action = UpsertObjects()
    for batch in prepared.batches:
        plan = action.dry_run(ctx, batch.params)
        if plan.row_edits != batch.plan.row_edits:
            raise ValueError(f"The proposed {batch.table} edits changed. Run the dry run again.")
        if batch.table == "trained_on":
            for row in batch.params["rows"]:
                if read_row(ctx, "models", row["model"]) is None or read_row(ctx, "datasets", row["dataset"]) is None:
                    raise ValueError(f"A training relationship endpoint disappeared for {row['iri']}.")
        action_id = action.submit(ctx, batch.params, plan)
        if action_id:
            ids.append(action_id)
    return ids
