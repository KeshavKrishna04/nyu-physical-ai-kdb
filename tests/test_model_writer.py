"""Offline integration tests: real lake/PDF tools, synthetic facts, no API calls."""
import dataclasses
import hashlib
import json
from pathlib import Path

import pytest
from pydantic_ai.messages import ModelResponse, RetryPromptPart, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from kdb_tools.tools import KdbTools
from kdbagent import ingest
from kdbagent.model_qa import QAContext, citation, make_agent
from kdbagent.model_writer import model_rows, prepare, write_rows

from test_starter import QUOTE, RESULT_QUOTE, ctx, initialized, paper, project


def source(pdf):
    return ingest.Paper(pdf, hashlib.sha256(pdf.read_bytes()).hexdigest())


def fact(quote=QUOTE, **kwargs):
    return ingest.Fact(entity="OpenVLA", kind="model", sentence=quote, quote=quote, page=1, **kwargs)


def action_count(ctx):
    return ctx.lake.con.execute("SELECT count(*) FROM kdb.action_log").fetchone()[0]


def test_two_facts_are_one_model_with_two_grounded_highlights(ctx, paper):
    rows = write_rows(ctx, source(paper), [fact(), fact(RESULT_QUOTE)])
    stored = model_rows(ctx)
    assert len(rows) == 2 and len(stored) == 1
    assert [r["quote"] for r in stored[0]["evidence"]] == [QUOTE, RESULT_QUOTE]
    assert ctx.lake.con.execute("SELECT count(*) FROM papers").fetchone()[0] == 1
    assert ctx.lake.con.execute("SELECT count(*) FROM results").fetchone()[0] == 0
    assert ctx.lake.con.execute("SELECT count(*) FROM kdb.media").fetchone()[0] == 2
    checked = ingest.check(ctx, rows)
    assert checked.errors == [] and checked.warnings == []
    link = citation(ctx, stored[0], 1, ctx.root.parent / "reports" / "test-links")
    assert link["quote"] == RESULT_QUOTE and link["page"] == 1
    assert link["table"] == "models" and link["highlight_url"].endswith("#page=1")


def test_preparation_writes_nothing(ctx, paper):
    before = action_count(ctx)
    files = {p for p in ctx.root.rglob("*") if p.is_file()}
    plan = prepare(ctx, source(paper), [fact()])
    assert len(plan.models) == 1 and not plan.annotated.exists()
    assert action_count(ctx) == before
    assert {p for p in ctx.root.rglob("*") if p.is_file()} == files


def test_identical_rerun_is_idempotent(ctx, paper):
    rows = write_rows(ctx, source(paper), [fact()])
    count = action_count(ctx)
    originals = [(p, p.read_bytes()) for p in (ctx.root / "annotated").glob("*.pdf")]
    assert write_rows(ctx, source(paper), [fact(), fact()]) == rows
    assert action_count(ctx) == count
    assert all(p.read_bytes() == data for p, data in originals)
    assert len(model_rows(ctx)[0]["evidence"]) == 1


def test_new_evidence_preserves_previous_citation_index(ctx, paper):
    write_rows(ctx, source(paper), [fact()])
    first = model_rows(ctx)[0]
    rows = write_rows(ctx, source(paper), [fact(RESULT_QUOTE)])
    second = model_rows(ctx)[0]
    assert second["iri"] == first["iri"] and second["evidence"][0] == first["evidence"][0]
    assert second["evidence"][1]["quote"] == RESULT_QUOTE
    assert ingest.check(ctx, rows).errors == []


def test_case_variant_reuses_entity(ctx, paper):
    write_rows(ctx, source(paper), [fact()])
    rows = write_rows(ctx, source(paper), [fact(RESULT_QUOTE).model_copy(update={"entity": "openvla"})])
    assert len(model_rows(ctx)) == 1
    assert "openvla" in model_rows(ctx)[0]["aliases"]
    assert ingest.check(ctx, rows).errors == []


@pytest.mark.parametrize("change", [
    {"quote": "An invented passage."}, {"page": 20}, {"entity": ""}, {"sentence": ""},
    {"kind": "dataset"}, {"kind": "benchmark"},
])
def test_bad_or_unsupported_facts_fail_before_any_write(ctx, paper, change):
    before = action_count(ctx)
    with pytest.raises(ValueError):
        write_rows(ctx, source(paper), [fact().model_copy(update=change)])
    assert action_count(ctx) == before
    assert model_rows(ctx) == []
    assert not (ctx.root / "annotated").exists()


def test_changed_pdf_is_refused(ctx, paper):
    before = action_count(ctx)
    with pytest.raises(ValueError, match="SHA-256"):
        write_rows(ctx, dataclasses.replace(source(paper), sha256="0" * 64), [fact()])
    assert action_count(ctx) == before


def test_held_out_paper_is_refused(ctx, paper):
    other = paper.with_name("2510.13626.pdf")
    other.write_bytes(paper.read_bytes())
    before = action_count(ctx)
    with pytest.raises(ValueError, match="held-out"):
        write_rows(ctx, source(other), [fact()])
    assert action_count(ctx) == before


def test_empty_facts_do_not_write_paper_or_media(ctx, paper):
    count = action_count(ctx)
    assert write_rows(ctx, source(paper), []) == []
    assert action_count(ctx) == count


def test_question_agent_rejects_unretrieved_rows_and_bad_evidence(ctx, paper):
    write_rows(ctx, source(paper), [fact()])
    iri = model_rows(ctx)[0]["iri"]
    good = {"text": "The paper reports training on 970k episodes.", "object": iri, "evidence": [0]}
    outputs = [dict(good, object=iri + "-invented"), dict(good, evidence=[9]), good]
    calls, retries = [], []
    def respond(messages, info):
        retries.extend(p.content for m in messages for p in m.parts if isinstance(p, RetryPromptPart))
        calls.append(1)
        if len(calls) == 1:
            return ModelResponse([ToolCallPart("search_models", {"name": "OpenVLA"})])
        return ModelResponse([ToolCallPart(info.output_tools[0].name,
            {"answerable": True, "claims": [outputs[min(len(calls) - 2, 2)]]})])
    agent = make_agent(FunctionModel(respond))
    deps = QAContext(KdbTools(ctx.root, ctx=ctx))
    answer = agent.run_sync("What does the stored paper say?", deps=deps).output
    assert answer.claims[0].object == iri and answer.claims[0].evidence == [0]
    assert any("retrieved" in str(r) for r in retries) and any("indexes" in str(r) for r in retries)
    assert deps.searches == 1


def test_question_agent_abstains_after_search(ctx, paper):
    write_rows(ctx, source(paper), [fact()])
    calls = []
    def respond(messages, info):
        calls.append(1)
        if len(calls) == 1:
            return ModelResponse([ToolCallPart("search_models", {"name": "UnknownModel"})])
        return ModelResponse([ToolCallPart(info.output_tools[0].name,
            {"answerable": False, "claims": [], "note": "No matching stored model."})])
    deps = QAContext(KdbTools(ctx.root, ctx=ctx))
    out = make_agent(FunctionModel(respond)).run_sync("What is UnknownModel?", deps=deps).output
    assert not out.answerable and out.claims == [] and deps.searches == 1
