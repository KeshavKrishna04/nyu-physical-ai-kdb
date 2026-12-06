"""Regression: a manifest's short paper name may also name its model."""
import importlib.util
import json
import sys
from pathlib import Path

from kdb_tools.actions.objects import UpsertObjects
from kdb_tools.tools import KdbTools
from kdbagent import ingest
from kdbagent.model_writer import PAPER, model_rows, prepare, write_rows

from test_model_writer import action_count, fact, source
from test_starter import ctx, initialized, paper, project


def manifest(ctx, ids):
    (ctx.root.parent / "paper_manifest.json").write_text(json.dumps({"papers": [
        {"arxiv_id": identifier, "name": "OpenVLA", "version": "v3", "ingest_last": False}
        for identifier in ids]}), encoding="utf-8")


def test_manifest_name_is_document_label_not_model_identity(ctx, paper):
    manifest(ctx, [paper.stem])
    rows = write_rows(ctx, source(paper), [fact()])
    paper_row = KdbTools(ctx.root, ctx=ctx).get_object(ctx.iri_base + "papers/" + paper.stem)
    assert paper_row["title"] == "Paper 2406.09246: OpenVLA"
    assert paper_row["version"] == "v3" and model_rows(ctx)[0]["title"] == "OpenVLA"
    checked = ingest.check(ctx, rows)
    assert checked.errors == [] and checked.warnings == []
    count = action_count(ctx)
    assert write_rows(ctx, source(paper), [fact()]) == rows
    assert action_count(ctx) == count


def test_reingestion_repairs_committed_old_title_only(ctx, paper):
    manifest(ctx, [paper.stem])
    rows = write_rows(ctx, source(paper), [fact()])
    iri = ctx.iri_base + "papers/" + paper.stem
    # Reproduce the precise already-committed state created by the old writer.
    UpsertObjects().submit(ctx, {"class_iri": PAPER, "rows": [{"iri": iri, "title": "OpenVLA"}]})
    assert len([e for e in ingest.check(ctx, rows).errors if e.rule == "project.entity"]) == 2
    tools = KdbTools(ctx.root, ctx=ctx)
    before_paper = tools.get_object(iri)
    before_models = model_rows(ctx)
    before_media = ctx.lake.con.execute("SELECT * FROM kdb.media ORDER BY sha256").fetchall()
    before_files = {p: p.read_bytes() for p in (ctx.root / "annotated").glob("*.pdf")}
    count = action_count(ctx)
    write_rows(ctx, source(paper), [fact()])
    after_paper = tools.get_object(iri)
    assert {k for k in before_paper if before_paper[k] != after_paper[k]} == {"title"}
    assert action_count(ctx) == count + 1
    assert model_rows(ctx) == before_models
    assert ctx.lake.con.execute("SELECT * FROM kdb.media ORDER BY sha256").fetchall() == before_media
    assert all(p.read_bytes() == b for p, b in before_files.items())
    assert ingest.check(ctx, rows).errors == []


def test_two_documents_about_same_model_keep_distinct_labels(ctx, paper):
    other = paper.with_name("2406.09247.pdf")
    other.write_bytes(paper.read_bytes() + b"\n% distinct synthetic PDF bytes\n")
    manifest(ctx, [paper.stem, other.stem])
    rows1 = write_rows(ctx, source(paper), [fact()])
    rows2 = write_rows(ctx, source(other), [fact()])
    titles = ctx.lake.con.execute("SELECT title FROM papers ORDER BY arxiv_id").fetchall()
    assert titles == [("Paper 2406.09246: OpenVLA",), ("Paper 2406.09247: OpenVLA",)]
    models = model_rows(ctx)
    assert len(models) == 1 and len(models[0]["evidence"]) == 2
    assert ingest.check(ctx, sorted(set(rows1 + rows2))).errors == []
