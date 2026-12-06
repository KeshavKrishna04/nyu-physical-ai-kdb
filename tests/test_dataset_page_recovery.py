"""Dataset recovery keeps valid evidence, the request budget, and a record of unresolved pages."""

import json
import re

import pytest
from fpdf import FPDF
from kdb_tools import media
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import ModelResponse, ToolCallPart, UserPromptPart
from pydantic_ai.models.function import FunctionModel

from kdbagent import cli, paper_ingest as ingest
from kdbagent.ingest import Fact, Paper
from kdbagent.model_writer import write_rows
from kdbagent.record_extraction import INSTRUCTIONS, make_record_agent, term_catalog
from scripts import inspect_model_evidence
from test_ingest_recovery import CFG
from test_paper_ingest import ctx, project
from test_record_extraction import COLLECTION


DECODER = "The Example policy uses a diffusion action decoder."
COLLECTION_QUOTE = "People used teleoperation to collect the ExampleData robot dataset."
EMPTY = {"datasets": [], "training_links": [], "notes": ["This page names no dataset used in training."]}


@pytest.fixture
def paper(ctx):
    path = ctx.root / "papers" / "2501.00009.pdf"
    pdf = FPDF(unit="pt", format="letter")
    for page in range(1, 4):
        pdf.add_page()
        pdf.set_font("Helvetica", size=10)
        if page == 2:
            for x, cell in [(40, "Baseline"), (130, "970K"), (260, "83.3±1.1"), (395, "51.7±3.1")]:
                pdf.text(x, 60, cell)
            pdf.text(40, 140, COLLECTION_QUOTE)
        else:
            pdf.text(40, 120, DECODER if page == 1 else "References and acknowledgments.")
    pdf.output(str(path))
    return path


def request(messages, info):
    prompt = next(part.content for message in messages for part in message.parts if isinstance(part, UserPromptPart))
    tool = info.output_tools[0]
    stage = "models" if "facts" in tool.parameters_json_schema["properties"] else "datasets"
    pages = tuple(map(int, re.findall(r"=== PDF page (\d+) ===", prompt)))
    return tool.name, stage, pages, prompt


def dataset(quote):
    ref = {"page": 2, "quote": quote}
    return {"datasets": [{"name": "ExampleData", "description": COLLECTION_QUOTE, "evidence": [ref],
                          "collection": [{"term_iri": COLLECTION, "text": "Human-collected", "evidence": [ref]}]}]}


def test_deferral_resumes_after_budget_stop_and_retries_in_strict_mode(ctx, paper, capsys, monkeypatch):
    calls = []
    repaired = False

    def respond(messages, info):
        name, stage, pages, prompt = request(messages, info)
        calls.append((stage, pages))
        if stage == "models":
            fact = {"entity": "Example policy", "kind": "model", "sentence": DECODER, "quote": DECODER, "page": 1}
            output = {"facts": [fact] if 1 in pages else []}
        elif pages == (1, 2):
            output = {"datasets": "[]"}
        elif pages == (2,):
            assert COLLECTION_QUOTE in prompt and "83.3±1.1 | 51.7±3.1" in prompt
            output = dataset(COLLECTION_QUOTE if repaired else "The baseline was trained on ExampleData.")
        else:
            output = EMPTY
        return ModelResponse([ToolCallPart(name, output)])

    model = FunctionModel(respond)
    before = ctx.lake.snapshot()
    cache = ctx.root.parent / "reports" / "paper-ingestion"
    with pytest.raises(ValueError, match="request budget"):
        ingest.run(ctx, CFG, model, paper, max_requests=9, defer_rejected_dataset_pages=True)
    assert len(calls) == 9 and ctx.lake.snapshot() == before
    assert not list(cache.rglob("receipt-*.json"))
    marker, = cache.rglob("review-datasets-*.json")
    review = json.loads(marker.read_text(encoding="utf-8"))
    assert review["pages"] == [2] and review["pdf_sha256"] == media.sha256_of(paper.read_bytes())
    assert "The baseline was trained on ExampleData." in review["feedback"]
    assert not (marker.parent / f"datasets-{review['cache_key']}.json").exists()

    assert ingest.run(ctx, CFG, model, paper, max_requests=1, defer_rejected_dataset_pages=True) == 3
    assert len(calls) == 10 and calls[-1] == ("datasets", (3,))
    receipt, = cache.rglob("receipt-*.json")
    saved = json.loads(receipt.read_text(encoding="utf-8"))
    assert saved["deferred"] == [review] and saved["requests_this_run"] == 1
    assert saved["checks"]["errors"] == saved["checks"]["warnings"] == []
    assert ctx.lake.con.execute("SELECT count(*) FROM datasets").fetchone() == (0,)
    assert ctx.lake.con.execute("SELECT count(*) FROM trained_on").fetchone() == (0,)
    assert inspect_model_evidence.inspect(ctx, "Example", paper.stem, "decoder") == 0
    output = capsys.readouterr().out
    assert DECODER in output and "#evidence/0" in output and f"{paper.name}, PDF page 1 | bbox [" in output
    assert inspect_model_evidence.inspect(ctx, "Example", paper.stem, "nonexistent") == 1
    assert inspect_model_evidence.inspect(ctx, "Example", "0000.00000", "") == 1

    repaired = True
    assert ingest.run(ctx, CFG, model, paper, max_requests=1) == 0
    assert len(calls) == 11 and calls[-1] == ("datasets", (2,))
    assert ctx.lake.con.execute("SELECT title FROM datasets").fetchall() == [("ExampleData",)]
    snapshot = ctx.lake.snapshot()
    assert ingest.run(ctx, CFG, model, paper, max_requests=1, defer_rejected_dataset_pages=True) == 0
    assert len(calls) == 11 and ctx.lake.snapshot() == snapshot
    monkeypatch.chdir(ctx.root.parent)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    ctx.lake.close()
    assert inspect_model_evidence.main(["Example", "--paper", paper.stem, "--contains", "decoder"]) == 0


def test_upgrade_reuses_dataset_cache_from_before_the_prompt_change(ctx, paper, tmp_path):
    cache = tmp_path / "cache"
    catalog = term_catalog(ctx.root)
    prefix = "Extract datasets.\n"
    settings = ingest.preview_settings(CFG)
    pair, text = next(ingest.chunk_texts(paper, [1, 2], 2))
    key = ingest.request_key("datasets", INSTRUCTIONS, prefix + text, CFG, settings)
    ingest.write_json(cache / f"split-datasets-{key}.json", {"stage": "datasets", "pages": [1, 2]})
    one, first_text = next(ingest.chunk_texts(paper, [1], 1))
    old_prompt = (prefix + "For this single-page extraction, datasets and training_links must each be an array of "
                  "objects. When both are empty, include a short note explaining the missing evidence. Use JSON "
                  "arrays directly. Cite PDF page 1. Copy short, complete sentences verbatim for prose. Omit any "
                  "candidate you cannot support from this page.\n" + first_text)
    old_key = ingest.request_key("datasets", INSTRUCTIONS, old_prompt, CFG, settings)
    ingest.write_json(cache / f"datasets-{old_key}.json", {"cache_key": old_key, "pages": one.pages,
                      "stage": "datasets", "model": CFG.model, "records": EMPTY, "usage": {}})

    def respond(messages, info):
        name, stage, pages, prompt = request(messages, info)
        assert stage == "datasets" and pages == (2,)
        assert COLLECTION_QUOTE in prompt and "970K" in prompt and "83.3±1.1 | 51.7±3.1" in prompt
        return ModelResponse([ToolCallPart(name, dataset(COLLECTION_QUOTE))])

    agent = make_record_agent(FunctionModel(respond), "datasets", catalog, settings)
    budget = {"requests": 0, "limit": 1}
    reviews = []
    batches = list(ingest.extract_batches(agent, "datasets", INSTRUCTIONS, prefix, pair, text, CFG,
                                          settings, catalog, cache, budget, dataset_reviews=reviews))
    assert budget["requests"] == 1 and not reviews
    assert batches[0].notes == EMPTY["notes"] and batches[1].datasets[0].evidence[0].quote == COLLECTION_QUOTE


def test_provider_failure_during_dataset_recovery_is_not_deferred(ctx, paper):
    def respond(messages, info):
        name, stage, _, _ = request(messages, info)
        if stage == "models":
            return ModelResponse([ToolCallPart(name, {"facts": []})])
        raise ModelHTTPError(429, "scripted", {"message": "busy"})

    before = ctx.lake.snapshot()
    with pytest.raises(ModelHTTPError) as error:
        ingest.run(ctx, CFG, FunctionModel(respond), paper, pages=[2], max_requests=4,
                   defer_rejected_dataset_pages=True)
    assert error.value.status_code == 429 and ctx.lake.snapshot() == before
    assert not list((ctx.root.parent / "reports").rglob("review-datasets-*.json"))


def test_cli_flag_is_limited_to_record_ingestion(ctx, paper, monkeypatch, capsys):
    args = ["--config", str(ctx.root.parent / "kdb.toml"), "ingest", str(paper), "--defer-rejected-dataset-pages"]
    assert cli.main(args) == 1
    assert "requires --records" in capsys.readouterr().err
    monkeypatch.setattr(cli.config, "load", lambda _: CFG)

    def respond(messages, info):
        name, stage, _, _ = request(messages, info)
        return ModelResponse([ToolCallPart(name, {"facts": []} if stage == "models" else {"datasets": "[]"})])

    monkeypatch.setattr(cli.config, "model_from", lambda _: FunctionModel(respond))
    ctx.lake.close()
    assert cli.main([*args, "--records", "--pages", "2"]) == 3
    output = capsys.readouterr().out
    assert "DEFERRED dataset_page" in output and "Receipt:" in output


def test_named_model_question_uses_stored_evidence_without_model_searches(ctx, paper, monkeypatch):
    source = Paper(paper, media.sha256_of(paper.read_bytes()))
    fact = Fact(entity="Example policy", kind="model", sentence=DECODER, quote=DECODER, page=1)
    write_rows(ctx, source, [fact])
    args = ["--config", str(ctx.root.parent / "kdb.toml"), "ask", "Which action decoder does this policy use?"]
    folder = ctx.root.parent / "reports" / "answers"
    ctx.lake.close()
    monkeypatch.setattr(cli.config, "load", lambda _: CFG)
    attempts = []

    def answer(messages, info):
        assert not info.function_tools
        prompt = next(part.content for message in messages for part in message.parts if isinstance(part, UserPromptPart))
        row, = json.loads(prompt.split("Stored model rows retrieved from the lake (source data):\n")[1])
        assert row["evidence"] == [{"index": 0, "page": 1, "quote": DECODER}]
        # The scoped command still rejects an invented evidence index.
        index = 99 if not attempts else 0
        attempts.append(index)
        output = {"answerable": True, "claims": [{"text": DECODER, "object": row["iri"], "evidence": [index]}]}
        return ModelResponse([ToolCallPart(info.output_tools[0].name, output)])

    monkeypatch.setattr(cli.config, "model_from", lambda _: FunctionModel(answer))
    assert cli.main([*args, "--model-row", "Example policy"]) == 0
    path, = folder.glob("*.json")
    report = json.loads(path.read_text(encoding="utf-8"))
    assert attempts == [99, 0] and report["model_row_filter"] == "Example policy"
    ref, = report["claims"][0]["citations"]
    assert ref["quote"] == DECODER and ref["page"] == 1 and ref["highlight_url"].endswith("#page=1")
    assert report["usage"]["tool_calls"] == 0

    def unexpected_model(_):
        pytest.fail("A missing named row should abstain without contacting the model.")

    monkeypatch.setattr(cli.config, "model_from", unexpected_model)
    assert cli.main([*args, "--model-row", "Unknown policy"]) == 0
    other, = set(folder.glob("*.json")) - {path}
    missing = json.loads(other.read_text(encoding="utf-8"))
    assert not missing["answerable"] and not missing["claims"] and missing["usage"]["requests"] == 0
