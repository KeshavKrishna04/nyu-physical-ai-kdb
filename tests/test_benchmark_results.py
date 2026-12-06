"""Check the result writer and cited retrieval with a temporary offline lake."""

from copy import deepcopy
from pathlib import Path

import pdfplumber
import pytest
from fpdf import FPDF
from kdb_tools import media
from kdb_tools.tools import KdbTools
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from kdbagent import ingest, result_writer
from kdbagent.model_qa import QAContext, citation, make_agent
from kdbagent.model_writer import write_rows
from test_starter import QUOTE, RESULT_QUOTE, ROBOTICS, TERM_QUOTES, ctx, initialized, paper, project, seed_robotics_terms


def pdf_with_text(path: Path, pages: dict[int, list[str]]) -> None:
    output = FPDF(unit="pt", format="letter")
    output.set_font("Helvetica", size=9)
    for page in range(1, max(pages) + 1):
        output.add_page()
        for n, sentence in enumerate(pages.get(page, [])):
            output.text(36, 90 + n * 18, sentence)
    output.output(str(path))


def test_result_uses_two_pdfs_and_round_trips(ctx, paper, monkeypatch, tmp_path):
    trial_quote = "We report 1500 total trials per statistic."
    pdf_with_text(paper, {1: [QUOTE, RESULT_QUOTE, *TERM_QUOTES.values()],
                          37: [result_writer.ENVIRONMENT_QUOTE, trial_quote]})
    oft = paper.with_name(result_writer.OFT_PDF)
    pdf_with_text(oft, {5: [result_writer.PANDA_QUOTE]})
    seed_robotics_terms(ctx)
    sha = media.sha256_of(paper.read_bytes())
    write_rows(ctx, ingest.Paper(paper, sha), [ingest.Fact(entity="OpenVLA", kind="model", sentence=QUOTE, quote=QUOTE, page=1)])

    with pdfplumber.open(paper) as original:
        box = result_writer.one_box(original.pages[0], RESULT_QUOTE)
    ref = {"page": 1, "quote": RESULT_QUOTE}
    trial_ref = {"page": 37, "quote": trial_quote}
    extracted = {
        "records_preview_version": 1, "focus": "results", "extraction_method": "positioned_pdf_cell",
        "pdf_sha256": sha, "pages": [36, 37], "table_cell": {"bbox": box},
        "located_evidence": [{**ref, "bboxes": [box]}],
        "records": {"results": [{
            "model": "OpenVLA fine-tuned (ours)", "metric": "success rate", "reported_value": "53.7",
            "unit": "percent", "quantity_kind": "absolute", "source_kind": "table",
            "value_evidence": ref, "context_evidence": [ref], "table_label": "Table 12",
            "task": {"text": "Pick and place", "term_iri": ROBOTICS + "tasks/pick-and-place", "evidence": [ref]},
            "benchmark": {"text": "LIBERO", "term_iri": ROBOTICS + "benchmarks/libero", "evidence": [ref]},
            "suite": {"text": "LIBERO-Long", "term_iri": ROBOTICS + "benchmarks/libero-long", "evidence": [ref]},
            "trials": 1500, "trials_status": "reported", "trial_evidence": trial_ref,
        }]},
    }
    monkeypatch.setattr(result_writer, "extract_openvla_result", lambda pdf, catalog: extracted)
    before = ctx.lake.snapshot()
    forged = deepcopy(extracted)
    forged["table_cell"]["bbox"] = [0, 0, 20, 20]
    with pytest.raises(ValueError, match="differ from the PDF"):
        result_writer.prepare(ctx, paper, forged)

    prepared = result_writer.prepare(ctx, paper, extracted)
    assert prepared.pending_media == [oft.name] and prepared.plan is None
    assert not any(source.annotated.exists() for source in prepared.sources)
    assert ctx.lake.snapshot() == before
    assert len(result_writer.commit(ctx, prepared)) == 4
    checked = ingest.check(ctx, [prepared.row_path])
    assert not checked.errors and not checked.warnings
    assert ctx.lake.con.execute("SELECT value, metric, trials, embodiment FROM results").fetchall() == [
        (53.7, "success rate (%)", 1500, result_writer.PANDA),
    ]

    def respond(messages, info):
        if not any(part.part_kind == "tool-return" for message in messages for part in message.parts):
            return ModelResponse([ToolCallPart("search_results", {"name": "OpenVLA", "suite": "LIBERO-Long"})])
        return ModelResponse([ToolCallPart(info.output_tools[0].name, {
            "answerable": True, "claims": [{"text": "Fine-tuned OpenVLA reached 53.7% on LIBERO-Long.",
                                          "object": prepared.row["iri"], "evidence": [0]}],
        })])

    deps = QAContext(KdbTools(ctx.root, ctx=ctx))
    claim = make_agent(FunctionModel(respond)).run_sync("What was the LIBERO-Long result?", deps=deps).output.claims[0]
    row = deps.seen[claim.object]
    assert row["table"] == "results" and row["conditions"]["suite"] == "LIBERO-Long"
    links = [citation(ctx, row, i, tmp_path / "view") for i in (0, len(row["evidence"]) - 1)]
    assert [(link["paper"], link["page"]) for link in links] == [(paper.name, 1), (oft.name, 5)]
    assert links[1]["highlight_url"].endswith("#page=5")

    after = ctx.lake.snapshot()
    repeated = result_writer.prepare(ctx, paper, extracted)
    assert repeated.plan is not None and not repeated.plan.row_edits
    assert result_writer.commit(ctx, repeated) == []
    assert ctx.lake.snapshot() == after
