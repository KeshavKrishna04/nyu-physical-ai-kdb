"""Regress the inspected role error, logged correction and old PDF navigation without an API."""

import hashlib
import json
from pathlib import Path

import pytest
from fpdf import FPDF
from kdb_tools.actions.objects import UpsertObjects, read_row
from kdb_tools.actions.types import RevertAction
from kdb_tools.report import Report
from kdb_tools.seed import seed_action
from kdb_tools.tools import KdbTools

from kdbagent import ingest, model_writer, paper_ingest, record_writer
from kdbagent.citation_viewer import BASE_URL, render_answer, render_row
from kdbagent.model_qa import citation
from kdbagent.record_extraction import DatasetBatch
from kdbagent.training_curation import (
    FINE_TUNING, INSPECTED_QUOTES, PRETRAINING, PRETRAINING_QUOTE, TRAINED_ON,
    normalized_quote, octo_link_iri, repair_octo, retracted_training_row,
)
from test_paper_ingest import ctx, project
from test_record_extraction import COLLECTION, TRAIN_QUOTE


@pytest.fixture
def octo(ctx):
    pdf = FPDF(unit="pt", format="letter")
    pdf.add_page()
    pdf.set_font("Helvetica", size=10)
    pdf.set_xy(40, 80)
    pdf.multi_cell(525, 14, PRETRAINING_QUOTE)
    collection = "Open X-Embodiment dataset contains human-collected demonstrations."
    pdf.set_xy(40, 160)
    pdf.multi_cell(525, 14, collection)
    pdf.add_page()
    pdf.add_page()
    for y, quote in zip((80, 220, 360), INSPECTED_QUOTES):
        pdf.set_xy(40, y)
        pdf.multi_cell(525, 14, normalized_quote(quote))
    source = ctx.root / "papers" / "2405.12213.pdf"
    pdf.output(str(source))
    paper = ingest.Paper(source, hashlib.sha256(source.read_bytes()).hexdigest())
    model_writer.write_rows(ctx, paper, [ingest.Fact(entity="Octo", kind="model", sentence=PRETRAINING_QUOTE,
                                                    quote=PRETRAINING_QUOTE, page=1)])
    specification = {
        "domain": "datasets", "base_iri": "https://kdb.aegean.ai/datasets/", "title": "Datasets",
        "description": "Synthetic test definitions", "papers": {"demo": "2406.09246"},
        "terms": [{"slug": "fine-tuning", "kind": "roles", "pref_label": "Fine-tuning",
                   "scope": [{"text": TRAIN_QUOTE, "quote": {"paper": "demo", "page": 1, "text": TRAIN_QUOTE}}]}],
    }
    report = Report("test", extra={"written": [], "terms": 0, "types": 0})
    seed_action(ctx, "datasets", specification, report)
    assert not report.findings

    def ref(quote, page=1):
        return {"quote": quote, "page": page}

    batch = DatasetBatch.model_validate({"datasets": [{
        "name": "Open X-Embodiment dataset", "description": collection, "evidence": [ref(collection)],
        "collection": [{"text": "Human-collected", "term_iri": COLLECTION, "evidence": [ref(collection)]}],
    }], "training_links": [{
        "model": "Octo", "dataset": "Open X-Embodiment dataset", "scope": "Pretraining on 800k episodes",
        "role": {"text": "Pretraining", "term_iri": PRETRAINING, "evidence": [ref(PRETRAINING_QUOTE)]},
        "evidence": [ref(PRETRAINING_QUOTE)],
    }, {
        "model": "Octo", "dataset": "Open X-Embodiment dataset", "scope": "Incorrect stage inferred from capability prose",
        "role": {"text": "Fine-tuning", "term_iri": FINE_TUNING,
                 "evidence": [ref(normalized_quote(INSPECTED_QUOTES[1]), 3)]},
        "evidence": [ref(normalized_quote(quote), 3) for quote in INSPECTED_QUOTES],
    }]})
    prepared = record_writer.prepare(ctx, paper, batch)
    record_writer.commit(ctx, prepared)
    assert not ingest.check(ctx, prepared.row_paths).errors
    return ctx, paper, batch


def test_logged_retraction_preserves_positive_row_and_old_pdf_link(octo):
    ctx, paper, batch = octo
    target = octo_link_iri(ctx)
    before = ctx.lake.snapshot()
    good, = ctx.lake.con.execute("SELECT iri FROM trained_on WHERE role = ?", [PRETRAINING]).fetchall()
    good_row = read_row(ctx, "trained_on", good[0])
    plan = repair_octo(ctx)
    assert plan["status"] == "planned" and ctx.lake.snapshot() == before
    assert not (ctx.root.parent / "reports" / "curation").exists()
    result = repair_octo(ctx, commit=True)
    assert result["status"] == "retracted" and read_row(ctx, "trained_on", target) is None
    assert read_row(ctx, "trained_on", good[0]) == good_row
    archived = json.loads(Path(result["receipt"]).read_text(encoding="utf-8"))
    assert archived["status"] == "retracted" and archived["before"]["role"] == FINE_TUNING
    assert retracted_training_row(ctx, target)["_retraction"]["action_id"] == result["action_id"]
    page = render_row(ctx, target, BASE_URL)
    assert b"RETRACTED relationship" in page and b"excluded from current database answers" in page
    assert b"Open highlighted PDF page" in page
    assert hashlib.sha256(paper.pdf.read_bytes()).hexdigest() == paper.sha256
    unchanged = ctx.lake.snapshot()
    assert repair_octo(ctx, commit=True)["status"] == "already_absent"
    assert ctx.lake.snapshot() == unchanged
    action = RevertAction()
    params = {"action_id": result["action_id"]}
    action.submit(ctx, params, action.dry_run(ctx, params))
    assert read_row(ctx, "trained_on", target) == plan["before"]
    assert retracted_training_row(ctx, target) is None


def test_changed_evidence_is_refused_before_a_deletion(octo):
    ctx, paper, batch = octo
    target = octo_link_iri(ctx)
    row = read_row(ctx, "trained_on", target)
    params = {"class_iri": TRAINED_ON, "rows": [{"iri": target,
        **{key: row[key] for key in ("model", "dataset", "role")}, "evidence": json.loads(row["evidence"])[:2]}]}
    action = UpsertObjects()
    action.submit(ctx, params, action.dry_run(ctx, params))
    before = ctx.lake.snapshot()
    with pytest.raises(ValueError, match="evidence has changed"):
        repair_octo(ctx, commit=True)
    assert ctx.lake.snapshot() == before and read_row(ctx, "trained_on", target) is not None


def test_saved_analysis_dependency_requires_review(octo):
    ctx, paper, batch = octo
    target = octo_link_iri(ctx)
    row = read_row(ctx, "trained_on", target)
    params = {"class_iri": "https://kdb.aegean.ai/vla/classes/analysis", "rows": [{
        "iri": ctx.iri_base + "analyses/review-needed", "title": "Question about fine-tuning", "question": "What data?",
        "answer": "Unreviewed answer", "drew_on": [target], "evidence": json.loads(row["evidence"]),
    }]}
    action = UpsertObjects()
    action.submit(ctx, params, action.dry_run(ctx, params))
    before = ctx.lake.snapshot()
    with pytest.raises(ValueError, match="Saved analysis"):
        repair_octo(ctx, commit=True)
    assert ctx.lake.snapshot() == before and read_row(ctx, "trained_on", target) is not None


def test_cached_fine_tuning_candidate_is_deferred_and_pretraining_still_works(octo):
    ctx, paper, batch = octo
    repair_octo(ctx, commit=True)
    before = ctx.lake.snapshot()
    deferred = []
    repeated = DatasetBatch(training_links=[batch.training_links[1]])
    rows = paper_ingest.store_records(ctx, paper, [repeated], deferred)
    assert rows == [] and len(deferred) == 1
    assert deferred[0]["records"]["role"]["term_iri"] == FINE_TUNING
    assert "explicit review" in deferred[0]["reasons"][0]
    assert read_row(ctx, "trained_on", octo_link_iri(ctx)) is None
    assert ctx.lake.snapshot() == before
    accepted = []
    rows = paper_ingest.store_records(ctx, paper, [DatasetBatch(training_links=[batch.training_links[0]])], accepted)
    assert len(rows) == 1 and accepted == []
    assert read_row(ctx, "trained_on", octo_link_iri(ctx)) is None


def test_retired_evidence_cannot_revalidate_a_stale_answer(octo):
    ctx, paper, batch = octo
    target = octo_link_iri(ctx)
    row = KdbTools(ctx.root, ctx=ctx).get_object(target)
    row["table"] = "trained_on"
    ref = citation(ctx, row, 0, ctx.root.parent / "reports" / "citation-media")
    folder = ctx.root.parent / "reports" / "answers"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "answer-20990101.json").write_text(json.dumps({
        "question": "An unreviewed old question", "answerable": True, "lake_snapshot": ctx.lake.snapshot(),
        "claims": [{"text": "Octo was fine-tuned on OpenX.", "citations": [ref]}], "note": "",
    }), encoding="utf-8")
    repair_octo(ctx, commit=True)
    with pytest.raises(KeyError):
        render_answer(ctx, BASE_URL)
