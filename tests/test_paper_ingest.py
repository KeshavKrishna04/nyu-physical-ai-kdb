"""Check the official ingestion command, retry cache, entity reuse and unsupported records."""

import json
import shutil

import pytest
from fpdf import FPDF
from kdb_tools import config
from kdb_tools.report import Report
from kdb_tools.seed import seed_action
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from kdbagent import cli, ingest, lake, paper_ingest
from test_record_extraction import DATA_QUOTE, TRAIN_QUOTE, data_payload, project


@pytest.fixture
def ctx(project):
    (project / "lake" / "catalog.ducklake").unlink()
    shutil.rmtree(project / "kdb" / "ontology")
    lake.init(project / "kdb.toml", project / "kdb", "team-test")
    context = lake.open_context(project / "kdb.toml", project / "kdb")
    terms = [{"slug": slug, "kind": kind, "pref_label": title, "scope": [{
        "text": quote, "quote": {"paper": "demo", "page": 1, "text": quote},
    }]} for slug, kind, title, quote in (
        ("human-collected", "collection", "Human-collected", DATA_QUOTE),
        ("pretraining", "roles", "Pretraining", TRAIN_QUOTE),
    )]
    specification = {"domain": "datasets", "base_iri": "https://kdb.aegean.ai/datasets/", "title": "Datasets",
                     "description": "Synthetic test definitions", "papers": {"demo": "2406.09246"}, "terms": terms}
    report = Report("test", extra={"written": [], "terms": 0, "types": 0})
    seed_action(context, "datasets", specification, report)
    assert not report.findings
    yield context
    context.lake.close()


def scripted_records(*, unsupported=False):
    calls = []

    def respond(messages, info):
        calls.append(1)
        tool = info.output_tools[0]
        if "facts" in tool.parameters_json_schema["properties"]:
            records = {"facts": [{"entity": "DemoVLA", "kind": "model", "sentence": TRAIN_QUOTE,
                                  "quote": TRAIN_QUOTE, "page": 1}]}
        else:
            records = data_payload()
            if unsupported:
                records["datasets"][0]["collection"] = []
        return ModelResponse([ToolCallPart(tool.name, records)])

    return FunctionModel(respond), calls


def test_two_papers_reuse_rows_and_cached_retry_makes_no_model_calls(ctx, monkeypatch):
    cfg = config.Config(base_url="http://localhost:8000/v1", model="scripted", context=32768)
    model, calls = scripted_records()
    first = ctx.root / "papers" / "2406.09246.pdf"
    assert paper_ingest.run(ctx, cfg, model, first, pages=[1]) == 0
    assert len(calls) == 2

    second = first.with_name("2405.12213.pdf")
    pdf = FPDF(unit="pt", format="letter")
    pdf.add_page()
    pdf.set_font("Helvetica", size=10)
    for index, quote in enumerate((DATA_QUOTE, TRAIN_QUOTE, "This is a second synthetic source.")):
        pdf.text(40, 100 + index * 30, quote)
    pdf.output(str(second))
    assert paper_ingest.run(ctx, cfg, model, second, pages=[1]) == 0
    assert len(calls) == 4
    assert ctx.lake.con.execute("SELECT COUNT(*) FROM papers").fetchone()[0] == 2
    for table in ("models", "datasets", "trained_on"):
        assert ctx.lake.con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 1
        refs = json.loads(ctx.lake.con.execute(f"SELECT evidence FROM {table}").fetchone()[0])
        assert len({ref["sha256"] for ref in refs}) == 2

    before = ctx.lake.snapshot()
    assert paper_ingest.run(ctx, cfg, model, second, pages=[1]) == 0
    assert len(calls) == 4 and ctx.lake.snapshot() == before
    rows = [f"{table}/{iri}" for table in ("models", "datasets", "trained_on")
            for (iri,) in ctx.lake.con.execute(f"SELECT iri FROM {table}").fetchall()]
    assert not ingest.check(ctx, rows).errors


def test_request_budget_leaves_extraction_cache_before_any_rows_are_written(ctx):
    cfg = config.Config(base_url="http://localhost:8000/v1", model="scripted", context=32768)
    model, calls = scripted_records()
    pdf = ctx.root / "papers" / "2406.09246.pdf"
    before = ctx.lake.snapshot()
    with pytest.raises(ValueError, match="request budget"):
        paper_ingest.run(ctx, cfg, model, pdf, pages=[1], max_requests=1)
    assert len(calls) == 1 and ctx.lake.snapshot() == before
    assert ctx.lake.con.execute("SELECT COUNT(*) FROM models").fetchone()[0] == 0
    assert paper_ingest.run(ctx, cfg, model, pdf, pages=[1], max_requests=1) == 0
    assert len(calls) == 2


def test_cli_reports_deferred_conditions_and_stores_supported_models(ctx, monkeypatch, capsys):
    cfg = config.Config(base_url="http://localhost:8000/v1", model="scripted", context=32768)
    model, calls = scripted_records(unsupported=True)
    root = ctx.root
    project = root.parent
    before = ctx.lake.snapshot()
    ctx.lake.close()
    monkeypatch.setattr(config, "load", lambda _: cfg)
    monkeypatch.setattr(config, "model_from", lambda _: model)
    try:
        assert cli.main(["--config", str(project / "kdb.toml"), "ingest", str(root / "papers" / "2406.09246.pdf"),
                         "--records", "--pages", "1"]) == 3
    finally:
        ctx.lake = lake.open_context(project / "kdb.toml", root).lake
    assert ctx.lake.snapshot() > before
    assert len(calls) == 2
    assert ctx.lake.con.execute("SELECT COUNT(*) FROM models").fetchone()[0] == 1
    assert ctx.lake.con.execute("SELECT COUNT(*) FROM datasets").fetchone()[0] == 0
    assert ctx.lake.con.execute("SELECT COUNT(*) FROM trained_on").fetchone()[0] == 0
    receipt, = (project / "reports" / "paper-ingestion").rglob("receipt-*.json")
    record = json.loads(receipt.read_text(encoding="utf-8"))
    assert len(record["deferred"]) == 2 and not record["checks"]["errors"]
    assert "DEFERRED datasets" in capsys.readouterr().out


def test_held_out_source_is_refused_before_extraction(ctx):
    cfg = config.Config(base_url="http://localhost:8000/v1", model="scripted", context=32768)
    model, calls = scripted_records()
    source = ctx.root / "papers" / "2406.09246.pdf"
    held_out = source.with_name("2510.13626.pdf")
    shutil.copyfile(source, held_out)
    before = ctx.lake.snapshot()
    with pytest.raises(ValueError, match="held-out"):
        paper_ingest.run(ctx, cfg, model, held_out, pages=[1])
    assert not calls and ctx.lake.snapshot() == before
