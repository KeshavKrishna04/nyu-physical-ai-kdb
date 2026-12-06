"""Exercise recovery on the normal extraction path with a local lake and scripted model."""

import json

import pytest
from fpdf import FPDF
from kdb_tools import config
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart, UserPromptPart
from pydantic_ai.models.function import FunctionModel

from kdbagent import paper_ingest
from test_paper_ingest import ctx, project


CFG = config.Config(base_url="http://localhost:8000/v1", model="scripted", context=32768)
QUOTES = ("Example policy uses a diffusion action decoder.", "Example policy accepts a camera image.")


@pytest.fixture
def paper(ctx):
    path = ctx.root / "papers" / "2501.00002.pdf"
    pdf = FPDF(unit="pt", format="letter")
    for quote in QUOTES:
        pdf.add_page()
        pdf.set_font("Helvetica", size=11)
        pdf.text(55, 120, quote)
    pdf.output(str(path))
    return path


@pytest.mark.parametrize("rejected_stage", ["models", "datasets"])
def test_split_resumes_within_budget_and_preserves_grounding(ctx, paper, rejected_stage):
    calls = []

    def respond(messages, info):
        tool = info.output_tools[0]
        stage = "models" if "facts" in tool.parameters_json_schema["properties"] else "datasets"
        prompt = next(part.content for message in messages for part in message.parts if isinstance(part, UserPromptPart))
        pages = [n for n in (1, 2) if f"=== PDF page {n} ===" in prompt]
        calls.append((stage, tuple(pages)))
        if stage == rejected_stage and len(pages) == 2:
            if stage == "models":
                return ModelResponse([TextPart("A reply without the required output tool.")])
            return ModelResponse([ToolCallPart(tool.name, {"datasets": "[]"})])
        records = {"notes": ["These pages do not name the training dataset."]}
        if stage == "models":
            records = {"facts": [{"kind": "model", "entity": "Example policy", "sentence": QUOTES[n - 1],
                                  "quote": QUOTES[n - 1], "page": n} for n in pages]}
        return ModelResponse([ToolCallPart(tool.name, records)])

    model = FunctionModel(respond)
    budget = 4 if rejected_stage == "models" else 5
    before = ctx.lake.snapshot()
    with pytest.raises(ValueError, match="request budget"):
        paper_ingest.run(ctx, CFG, model, paper, size=2, max_requests=budget)
    assert ctx.lake.snapshot() == before
    assert len(calls) == budget
    root = ctx.root.parent / "reports" / "paper-ingestion"
    marker, = root.rglob("split-*.json")
    split = json.loads(marker.read_text())
    assert split["pages"] == [1, 2] and split["stage"] == rejected_stage
    assert "VALIDATION FEEDBACK" in split["reason"]
    if rejected_stage == "datasets":
        assert "datasets" in split["reason"] and "list_type" in split["reason"]
    assert not list(root.rglob("receipt-*.json"))

    assert paper_ingest.run(ctx, CFG, model, paper, size=2, max_requests=budget) == 0
    assert calls.count((rejected_stage, (1, 2))) == 3
    assert calls.count((rejected_stage, (1,))) == calls.count((rejected_stage, (2,))) == 1
    receipt_file, = root.rglob("receipt-*.json")
    receipt = json.loads(receipt_file.read_text())
    assert receipt["selected_pages"] == [1, 2]
    assert receipt["requests_this_run"] == len(calls) - budget
    assert receipt["checks"]["errors"] == receipt["checks"]["warnings"] == []
    saved, = ctx.lake.con.execute("SELECT evidence FROM models").fetchone()
    assert {ref["page"] for ref in json.loads(saved)} == {1, 2}
    count, snapshot = len(calls), ctx.lake.snapshot()
    assert paper_ingest.run(ctx, CFG, model, paper, size=2, max_requests=1) == 0
    assert len(calls) == count and ctx.lake.snapshot() == snapshot


def test_unlocatable_quote_on_single_page_reports_the_reason_before_writing(ctx, paper):
    def hallucinate(messages, info):
        bad = {"entity": "Example policy", "kind": "model", "sentence": "An unsupported claim.",
               "quote": "This quote was invented.", "page": 1}
        return ModelResponse([ToolCallPart(info.output_tools[0].name, {"facts": [bad]})])

    before = ctx.lake.snapshot()
    with pytest.raises(paper_ingest.RejectedOutput) as error:
        paper_ingest.run(ctx, CFG, FunctionModel(hallucinate), paper, pages=[1], max_requests=3)
    assert "models output rejected on PDF pages 1" in str(error.value)
    assert "This quote was invented." in str(error.value) and "not on that page" in str(error.value)
    assert ctx.lake.snapshot() == before
    reports = ctx.root.parent / "reports" / "paper-ingestion"
    assert not list(reports.rglob("receipt-*.json")) and not list(reports.rglob("models-*.json"))


def test_provider_error_is_propagated_without_splitting(ctx, paper):
    def limited(messages, info):
        raise ModelHTTPError(429, "scripted", {"message": "busy"})

    before = ctx.lake.snapshot()
    with pytest.raises(ModelHTTPError) as error:
        paper_ingest.run(ctx, CFG, FunctionModel(limited), paper, max_requests=12)
    assert error.value.status_code == 429 and ctx.lake.snapshot() == before
    assert not list((ctx.root.parent / "reports" / "paper-ingestion").rglob("split-*.json"))
