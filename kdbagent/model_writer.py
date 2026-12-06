"""First ingestion milestone: grounded model descriptions, not numerical Result rows.

No model calls here. Facts must come from the project's extraction agent. This
module deliberately rejects dataset/benchmark facts until their richer schemas
are implemented. Evidence indexes are append-only so earlier citations survive.
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import pdfplumber
from kdb_tools import media
from kdb_tools.actions.objects import RegisterMedia, UpsertObjects
from kdb_tools.annotate import highlight
from kdb_tools.locate import find_quote
from kdb_tools.validate import normalize_name

MODEL = "https://kdb.aegean.ai/vla/classes/model"
PAPER = "https://kdb.aegean.ai/vla/classes/paper"


def normalized_name(name):
    # Case/whitespace variants are safe to compare. Do not merge RT-2 and RT-2-X.
    return " ".join(unicodedata.normalize("NFKC", name).casefold().split())


def model_identity(name):
    # Match the course's entity check while retaining the existing slug format.
    return normalize_name(name) or normalized_name(name)


def model_rows(ctx):
    cur = ctx.lake.con.execute("SELECT * FROM models ORDER BY iri")
    names = [d[0] for d in cur.description]
    rows = [dict(zip(names, row)) for row in cur.fetchall()]
    for row in rows:
        value = row.get("evidence") or []
        row["evidence"] = json.loads(value) if isinstance(value, str) else value
    return rows


@dataclass
class Prepared:
    paper_row: dict
    models: list[dict]
    marks: list[tuple]
    annotated: Path
    origin: str


def prepare(ctx, paper, facts) -> Prepared:
    """Read and validate; no file, media or row writes."""
    if not facts:
        raise ValueError("No facts to store.")
    if paper.arxiv_id.startswith("2510.13626"):
        raise ValueError("The held-out paper is reserved for Submission 2.")
    if any(f.kind != "model" for f in facts):
        raise ValueError("Stage 1 stores model facts only. Dataset/benchmark facts need the next schema stage.")
    if any(not f.entity.strip() or not f.sentence.strip() or not f.quote.strip() for f in facts):
        raise ValueError("Every fact needs a nonempty entity, claim and quote.")
    if media.sha256_of(paper.pdf.read_bytes()) != paper.sha256:
        raise ValueError("The PDF bytes no longer match the extraction's SHA-256.")

    metadata = {}
    manifest = ctx.root.parent / "paper_manifest.json"
    if manifest.is_file():
        candidates = json.loads(manifest.read_text(encoding="utf-8-sig")).get("papers", [])
        matches = [p for p in candidates if p.get("arxiv_id") == paper.arxiv_id]
        if len(matches) > 1:
            raise ValueError("Duplicate paper IDs in paper_manifest.json.")
        metadata = matches[0] if matches else {}
        if metadata.get("ingest_last"):
            raise ValueError("This paper is marked ingest_last in the course manifest.")

    paper_iri = ctx.iri_base + "papers/" + paper.arxiv_id
    old = ctx.lake.con.execute("SELECT media FROM papers WHERE iri = ?", [paper_iri]).fetchone()
    if old and old[0] != paper.sha256:
        raise ValueError("This paper row already names different PDF bytes. Resolve the version before replacing it.")
    # A manifest's short name often names the model/dataset, not the document.
    # The course checks names across these tables, so give the paper a distinct
    # document label. This is a display label, not an invented bibliographic title.
    short_name = str(metadata.get("name") or "").strip()
    paper_title = f"Paper {paper.arxiv_id}" + (f": {short_name}" if short_name else "")
    paper_row = {"iri": paper_iri, "title": paper_title,
                 "arxiv_id": paper.arxiv_id, "media": paper.sha256}
    if metadata.get("version"):
        paper_row["version"] = metadata["version"]
    origin = f"https://arxiv.org/abs/{paper.arxiv_id}{metadata.get('version', '')}"

    existing = model_rows(ctx)
    by_name = {}
    for row in existing:
        for name in [row.get("title") or "", *(row.get("aliases") or [])]:
            key = model_identity(name)
            if key:
                by_name.setdefault(key, set()).add(row["iri"])
    by_iri = {row["iri"]: row for row in existing}
    pending, marks = {}, {}
    with pdfplumber.open(paper.pdf) as doc:
        for fact in facts:
            if not 1 <= fact.page <= len(doc.pages):
                raise ValueError(f"Page {fact.page} does not exist.")
            boxes = find_quote(doc.pages[fact.page - 1], fact.quote)
            if not boxes:
                raise ValueError(f"Quote not found on page {fact.page}: {fact.quote[:90]}")
            # Each box is one entire occurrence. Choose one, never union repeats.
            ref = {"sha256": paper.sha256, "page": fact.page, "bbox": boxes[0], "quote": fact.quote}
            spelling = normalized_name(fact.entity)
            key = model_identity(fact.entity)
            matches = by_name.get(key, set())
            if len(matches) > 1:
                raise ValueError(f"Ambiguous existing name {fact.entity!r}; resolve aliases first.")
            if matches:
                iri = next(iter(matches))
            else:
                slug = re.sub(r"[^a-z0-9]+", "-", spelling).strip("-") or "model"
                iri = ctx.iri_base + "models/" + slug
                if iri in by_iri or iri in pending:
                    iri += "-" + hashlib.sha256(spelling.encode()).hexdigest()[:12]
                by_name[key] = {iri}
            if iri not in pending:
                previous = by_iri.get(iri, {})
                pending[iri] = {"iri": iri, "title": previous.get("title") or fact.entity.strip(),
                                "aliases": list(previous.get("aliases") or []),
                                "description": previous.get("description") or "",
                                "evidence": list(previous.get("evidence") or [])}
            row = pending[iri]
            if fact.entity.strip() != row["title"] and fact.entity.strip() not in row["aliases"]:
                row["aliases"].append(fact.entity.strip())
            refs = row["evidence"]
            identity = lambda r: (r.get("sha256"), r.get("page"), r.get("quote"))
            index = next((n for n, r in enumerate(refs) if identity(r) == identity(ref)), None)
            if index is None:
                index = len(refs)
                refs.append(ref)
            # Attribution avoids presenting every paper's claim as timeless truth.
            line = f"[evidence {index}] arXiv {paper.arxiv_id}, PDF page {fact.page}, reports: {fact.sentence.strip()}"
            lines = row["description"].splitlines()
            if line not in lines:
                row["description"] = "\n".join([*lines, line])
            marks[identity(ref)] = (fact.page, fact.quote, f"{iri}#evidence/{index}", boxes[0])
    marks = sorted(marks.values(), key=lambda m: (m[0], m[1], m[2]))
    digest = hashlib.sha256(json.dumps(marks, sort_keys=True).encode()).hexdigest()[:16]
    annotated = ctx.root / "annotated" / f"{paper.arxiv_id}-{paper.sha256[:12]}-{digest}.pdf"
    return Prepared(paper_row, list(pending.values()), marks, annotated, origin)


def write_rows(ctx, paper, facts) -> list[str]:
    """Register originals/highlights; dry-run then submit typed paper/model actions."""
    if not facts:
        return []
    prepared = prepare(ctx, paper, facts)
    # A deterministic output name makes identical retries reuse the same PDF.
    # Existing course seed highlights, usually <arxiv-id>.pdf, remain intact.
    if not prepared.annotated.exists():
        found = highlight(paper.pdf, prepared.annotated, prepared.marks)
        if not all(found):
            prepared.annotated.unlink(missing_ok=True)
            raise ValueError("A quote could not be highlighted. No rows were written.")
    RegisterMedia().submit(ctx, {"path": str(paper.pdf.resolve()), "origin": prepared.origin})
    RegisterMedia().submit(ctx, {"path": str(prepared.annotated.resolve()),
                                 "origin": "project model_writer: source quote highlights",
                                 "annotates": paper.sha256})
    batches = [("papers", PAPER, [prepared.paper_row]), ("models", MODEL, prepared.models)]
    # Validate both batches first. Plans are regenerated immediately before each
    # submit because each committed action changes the lake snapshot.
    action = UpsertObjects()
    for _, klass, rows in batches:
        action.dry_run(ctx, {"class_iri": klass, "rows": rows})
    written = []
    for table, klass, rows in batches:
        params = {"class_iri": klass, "rows": rows}
        plan = action.dry_run(ctx, params)
        action.submit(ctx, params, plan)
        written.extend(f"{table}/{row['iri']}" for row in rows)
    return written
