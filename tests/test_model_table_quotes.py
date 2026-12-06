"""Resume an old model split without attempting to quote a row of separate cells."""

import json
import re

import pdfplumber
import pytest
from fpdf import FPDF
from kdb_tools import config, media
from kdb_tools.locate import find_quote
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart, UserPromptPart
from pydantic_ai.models.function import FunctionModel

from kdbagent import paper_ingest as ingest
from test_ingest_recovery import CFG, QUOTES, paper
from test_paper_ingest import ctx, project


CAPTION = "Table 7. Hyperparameters for CNN-based Example policy."
FIRST = "Example policy generates actions with a diffusion decoder."
LAST = "The Example policy runs on sequential visual observations."
MODEL_PREFIX = "Return model facts from these source pages.\n"
NEMOTRON = config.Config(base_url="https://openrouter.ai/api/v1", model="nvidia/nemotron-3.5-super-vl:free")


def fact(quote, page):
    return {"kind": "model", "entity": "Example policy", "quote": quote, "sentence": quote, "page": page}


def test_resume_legacy_split_with_caption_evidence(ctx):
    paper = ctx.root / "papers" / "2501.00017.pdf"
    pdf = FPDF(unit="pt", format="letter")
    for page, line in enumerate((FIRST, "Introduction to the experiments.", CAPTION, LAST), 1):
        pdf.add_page()
        pdf.set_font("Helvetica", size=10)
        if page == 3:
            for x, value in [(55, "Lift"), (155, "Pos"), (255, "16"), (355, "100")]:
                pdf.text(x, 80, value)
        pdf.text(55, 120, line)
    pdf.output(str(paper))
    with pdfplumber.open(paper) as doc:
        assert find_quote(doc.pages[2], CAPTION)
        assert find_quote(doc.pages[2], "Lift Pos 16 100", allow_gaps=True)
        assert not find_quote(doc.pages[2], "Lift Pos 16 100")

    digest = media.sha256_of(paper.read_bytes())
    cache = ctx.root.parent / "reports" / "paper-ingestion" / f"{paper.stem}-{digest[:12]}-v{ingest.VERSION}"
    settings = ingest.preview_settings(CFG)

    def old_key(prompt):
        return ingest.request_key("models", ingest.MODEL_INSTRUCTIONS, prompt, CFG, settings)

    def seed_cache(pages, prompt, output):
        key = old_key(prompt)
        ingest.write_json(cache / f"models-{key}.json", {"cache_key": key, "stage": "models", "pages": pages,
                          "model": CFG.model, "records": {"facts": [output]}, "usage": {}})

    (_, first_pages), (_, split_pages) = list(ingest.chunk_texts(paper, None, 2))
    seed_cache([1, 2], MODEL_PREFIX + first_pages, fact(FIRST, 1))
    ingest.write_json(cache / f"split-models-{old_key(MODEL_PREFIX + split_pages)}.json", {
        "stage": "models", "pages": [3, 4], "reason": "The assembled table row failed quote validation.",
    })
    _, fourth = next(ingest.chunk_texts(paper, [4], 1))
    old_guided = (
        MODEL_PREFIX + "For this single-page extraction, facts must be an array of objects with "
        "entity, kind=model, sentence, quote and page. Use JSON arrays directly. Cite PDF page 4. "
        "Copy short, complete sentences verbatim for prose. Omit any candidate you cannot support from this page.\n"
    )
    seed_cache([4], old_guided + fourth, fact(LAST, 4))
    calls = []

    def respond(messages, info):
        tool = info.output_tools[0]
        prompt = next(part.content for request in messages for part in request.parts if isinstance(part, UserPromptPart))
        pages = tuple(map(int, re.findall(r"=== PDF page (\d+) ===", prompt)))
        if "facts" in tool.parameters_json_schema["properties"]:
            calls.append(("models", pages))
            assert pages == (3,)
            assert ingest.MODEL_QUOTE_GUIDANCE in prompt and CAPTION in prompt and "Lift" in prompt
            output = {"facts": [fact(CAPTION, 3)]}
        else:
            calls.append(("datasets", pages))
            if 3 in pages:
                assert CAPTION in prompt and "Lift" in prompt
                assert ingest.MODEL_QUOTE_GUIDANCE not in prompt
            output = {"datasets": [], "training_links": [], "notes": ["No dataset descriptor on these pages."]}
        return ModelResponse([ToolCallPart(tool.name, output)])

    model = FunctionModel(respond)
    assert ingest.run(ctx, CFG, model, paper, max_requests=3) == 0
    assert calls == [("models", (3,)), ("datasets", (1, 2)), ("datasets", (3, 4))]
    receipt, = cache.glob("receipt-*.json")
    report = json.loads(receipt.read_bytes())
    assert report["selected_pages"] == [1, 2, 3, 4]
    assert report["checks"]["errors"] == report["checks"]["warnings"] == []
    refs, = ctx.lake.con.execute("SELECT evidence FROM models").fetchone()
    assert {ref["quote"] for ref in json.loads(refs)} == {FIRST, CAPTION, LAST}
    snapshot = ctx.lake.snapshot()
    assert ingest.run(ctx, CFG, model, paper, max_requests=1) == 0
    assert len(calls) == 3 and ctx.lake.snapshot() == snapshot


def test_token_limit_splits_paper_and_reuses_legacy_single_page(ctx, paper):
    digest = media.sha256_of(paper.read_bytes())
    cache = ctx.root.parent / "reports" / "paper-ingestion" / f"{paper.stem}-{digest[:12]}-v{ingest.VERSION}"
    settings = ingest.preview_settings(NEMOTRON)
    _, first_page = next(ingest.chunk_texts(paper, [1], 1))
    prompt = MODEL_PREFIX + ingest.MODEL_QUOTE_GUIDANCE + first_page
    key = ingest.request_key("models", ingest.MODEL_INSTRUCTIONS, prompt, NEMOTRON, settings)
    ingest.write_json(cache / f"models-{key}.json", {"cache_key": key, "stage": "models", "pages": [1],
                      "model": NEMOTRON.model, "records": {"facts": [fact(QUOTES[0], 1)]}, "usage": {}})
    calls = []

    def respond(messages, info):
        tool = info.output_tools[0]
        prompt = next(part.content for request in messages for part in request.parts if isinstance(part, UserPromptPart))
        pages = tuple(map(int, re.findall(r"=== PDF page (\d+) ===", prompt)))
        stage = "models" if "facts" in tool.parameters_json_schema["properties"] else "datasets"
        calls.append((stage, pages, info.model_settings["max_tokens"]))
        if stage == "models" and pages == (1, 2):
            return ModelResponse([], finish_reason="length")
        if stage == "models":
            assert pages == (2,) and ingest.SINGLE_MODEL_GUIDANCE in prompt
            return ModelResponse([ToolCallPart(tool.name, {"facts": [fact(QUOTES[1], 2)]})])
        return ModelResponse([ToolCallPart(tool.name, {"notes": ["No named dataset on these pages."]})])

    model = FunctionModel(respond)
    before = ctx.lake.snapshot()
    with pytest.raises(ValueError, match="request budget"):
        ingest.run(ctx, NEMOTRON, model, paper, max_requests=1)
    assert ctx.lake.snapshot() == before
    split, = cache.glob("split-models-*.json")
    assert "Model token limit (4096)" in json.loads(split.read_bytes())["reason"]

    assert ingest.run(ctx, NEMOTRON, model, paper, max_requests=2) == 0
    assert calls == [("models", (1, 2), 4096), ("models", (2,), 8192), ("datasets", (1, 2), 4096)]
    receipt, = cache.glob("receipt-*.json")
    report = json.loads(receipt.read_bytes())
    assert report["selected_pages"] == [1, 2] and report["checks"]["errors"] == []
    refs, = ctx.lake.con.execute("SELECT evidence FROM models").fetchone()
    assert {ref["quote"] for ref in json.loads(refs)} == set(QUOTES)
    assert ingest.run(ctx, NEMOTRON, model, paper, max_requests=1) == 0
    assert len(calls) == 3


def test_single_page_token_limit_is_reported_before_local_writes(ctx, paper):
    def respond(messages, info):
        assert info.model_settings["max_tokens"] == 8192
        return ModelResponse([], finish_reason="length")

    before = ctx.lake.snapshot()
    with pytest.raises(ingest.RejectedOutput, match="models output rejected on PDF pages 1") as error:
        ingest.run(ctx, NEMOTRON, FunctionModel(respond), paper, pages=[1], max_requests=2)
    assert "Model token limit (8192)" in str(error.value)
    assert ctx.lake.snapshot() == before
    reports = ctx.root.parent / "reports" / "paper-ingestion"
    assert not list(reports.rglob("receipt-*.json")) and not list(reports.rglob("models-*.json"))


def test_rejected_model_page_selects_grounded_passages_after_budget_resume(ctx, paper):
    calls = []

    def respond(messages, info):
        prompt = next(part.content for request in messages for part in request.parts if isinstance(part, UserPromptPart))
        if info.allow_text_output:
            calls.append("select")
            assert f"1 | {QUOTES[0]}" in prompt
            choice = "99 | Invented policy" if calls.count("select") == 1 else "1 | Example policy"
            return ModelResponse([TextPart(choice)])
        tool = info.output_tools[0]
        if "facts" in tool.parameters_json_schema["properties"]:
            calls.append("invalid JSON")
            return ModelResponse([ToolCallPart(tool.name, {"facts": "[]"})])
        calls.append("datasets")
        return ModelResponse([ToolCallPart(tool.name, {"notes": ["No named dataset on this page."]})])

    model = FunctionModel(respond)
    before = ctx.lake.snapshot()
    with pytest.raises(ValueError, match="request budget"):
        ingest.run(ctx, NEMOTRON, model, paper, pages=[1], max_requests=3)
    assert ctx.lake.snapshot() == before
    assert calls == ["invalid JSON"] * 3
    marker, = (ctx.root.parent / "reports" / "paper-ingestion").rglob("retry-models-*.json")
    assert json.loads(marker.read_bytes())["pages"] == [1]

    assert ingest.run(ctx, NEMOTRON, model, paper, pages=[1], max_requests=3) == 0
    assert calls == ["invalid JSON"] * 3 + ["select", "select", "datasets"]
    refs, = ctx.lake.con.execute("SELECT evidence FROM models").fetchone()
    assert {ref["quote"] for ref in json.loads(refs)} == {QUOTES[0]}
    assert ingest.run(ctx, NEMOTRON, model, paper, pages=[1], max_requests=1) == 0
    assert len(calls) == 6


def test_located_passages_filter_combined_table_cells(tmp_path):
    path = tmp_path / "separate-cells.pdf"
    pdf = FPDF(unit="pt", format="letter")
    pdf.add_page()
    pdf.set_font("Helvetica", size=10)
    pdf.text(45, 110, FIRST)
    pdf.text(45, 140, "Training parameters and scores")
    pdf.text(360, 140, "Another column of values")
    pdf.output(str(path))

    chunk, _ = next(ingest.chunk_texts(path, [1], 1))
    text = f"=== PDF page 1 ===\n{FIRST}\nTraining parameters and scores Another column of values"
    assert ingest.located_passages(chunk, text) == [FIRST]
