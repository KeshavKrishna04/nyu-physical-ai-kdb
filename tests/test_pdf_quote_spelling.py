"""Regressions for mixed line-end hyphens and strict evidence on the records-ingestion path."""
import hashlib
import json

import pdfplumber
import pytest
from fpdf import FPDF
from kdb_tools import config
from kdb_tools.agent import Chunk, Quote, problems_with
from kdb_tools.locate import find_quote, find_quote_lines
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from kdbagent import paper_ingest
from kdbagent.pdf_quotes import source_spelling
from scripts.check_rejected_quote import main as replay
from test_paper_ingest import ctx, project


LINES = ("The vision-language-", "action policy im-", "proved its pre-training score by 5%.")
MODEL_QUOTE = "The vision-language-action policy improved its pre-training score by 5%."
PRINTED = MODEL_QUOTE.replace("improved", "im-proved")


def draw_paper(path, repeat=False):
    pdf = FPDF(unit="pt", format="letter")
    pdf.add_page()
    pdf.set_font("Helvetica", size=10)
    for y in ([100, 210] if repeat else [100]):
        for i, text in enumerate(LINES):
            pdf.text(52, y + 13 * i, text)
            pdf.text(345, y + 13 * i, "Other column.")
    pdf.add_page()
    pdf.text(52, 100, "A different page.")
    pdf.output(str(path))
    return path


def test_mixed_breaks_keep_every_word_and_highlight_line(tmp_path):
    path = draw_paper(tmp_path / "paper.pdf")
    with pdfplumber.open(path) as doc:
        page = doc.pages[0]
        assert not find_quote(page, MODEL_QUOTE)
        assert source_spelling(page, MODEL_QUOTE) == PRINTED
        assert source_spelling(page, PRINTED) == PRINTED
        assert len(find_quote_lines(page, PRINTED)[0]) == 3
        assert not source_spelling(doc.pages[1], MODEL_QUOTE)
        assert not source_spelling(page, "The vision-language- Other column.")
    assert not problems_with(Chunk(path, [1]), [Quote(quote=PRINTED, page=1)])


@pytest.mark.parametrize("changed", [
    MODEL_QUOTE.replace("improved", "did not improve"),
    MODEL_QUOTE.replace("5%", "50%"),
    MODEL_QUOTE.replace("pre-training", "pretraining"),
    MODEL_QUOTE.replace("improved", "im proved"),
])
def test_substantive_changes_still_fail(tmp_path, changed):
    with pdfplumber.open(draw_paper(tmp_path / "paper.pdf")) as doc:
        assert source_spelling(doc.pages[0], changed) is None


def test_ambiguous_repair_is_rejected(tmp_path):
    with pdfplumber.open(draw_paper(tmp_path / "repeat.pdf", repeat=True)) as doc:
        assert len(find_quote(doc.pages[0], PRINTED)) == 2
        assert source_spelling(doc.pages[0], MODEL_QUOTE) is None


def test_nested_evidence_keeps_ontology_checks(tmp_path):
    from test_record_extraction import COLLECTION, scripted

    path = draw_paper(tmp_path / "paper.pdf")
    entry = {"name": "Fixture", "description": "Synthetic data.", "evidence": [{"page": 1, "quote": MODEL_QUOTE}],
             "collection": [{"text": "Pooled", "term_iri": "invented",
                             "evidence": [{"page": 1, "quote": MODEL_QUOTE}]}]}
    accepted = {**entry, "collection": [{**entry["collection"][0], "term_iri": COLLECTION}]}
    model, feedback, calls = scripted({"datasets": [entry]}, {"datasets": [accepted]})
    catalog = {COLLECTION: {"kind": "collection", "families": ["datasets"]}}
    agent = paper_ingest.make_record_agent(model, "datasets", catalog, {})
    cfg = config.Config(base_url="http://localhost:8000/v1", model="scripted", context=32768)
    result = paper_ingest.run_chunk(agent, "datasets", "Synthetic fixture", Chunk(path, [1]), cfg,
                                    {"requests": 0, "limit": 2})
    dataset, = result.output.datasets
    assert len(calls) == 2 and any("invented" in str(item) for item in feedback)
    assert dataset.evidence[0].quote == dataset.collection[0].evidence[0].quote == PRINTED


def test_replay_uses_rejection_for_same_pdf_and_page(tmp_path, capsys):
    papers = tmp_path / "kdb" / "papers"
    papers.mkdir(parents=True)
    pdf = draw_paper(papers / "example.pdf")
    sha = hashlib.sha256(pdf.read_bytes()).hexdigest()
    cache = tmp_path / "reports" / "paper-ingestion" / f"example-{sha[:12]}-v1"
    cache.mkdir(parents=True)
    (cache / "split-models-example.json").write_text(json.dumps({
        "stage": "models", "pages": [1, 2], "reason": f"Grounding failure.\npage 1: {MODEL_QUOTE!r} is not on that page"
    }), encoding="utf-8")
    assert replay([str(pdf), "--page", "1"]) == 0
    assert PRINTED in capsys.readouterr().out
    assert replay([str(pdf), "--page", "2", "--quote", MODEL_QUOTE]) == 1


def test_normal_ingest_persists_paper_spelling_and_reuses_cache(ctx):
    path = draw_paper(ctx.root / "papers" / "2501.00006.pdf")
    calls = []

    def respond(messages, info):
        tool = info.output_tools[0]
        if "facts" in tool.parameters_json_schema["properties"]:
            result = {"facts": [{"entity": "Example policy", "kind": "model", "sentence": "The score improved by 5%.",
                                 "quote": MODEL_QUOTE, "page": 1}]}
        else:
            result = {"datasets": [], "training_links": [], "notes": ["The test page does not name a dataset."]}
        calls.append(1)
        return ModelResponse([ToolCallPart(tool.name, result)])

    model = FunctionModel(respond)
    cfg = config.Config(base_url="http://localhost:8000/v1", model="scripted", context=32768)
    assert paper_ingest.run(ctx, cfg, model, path, pages=[1], max_requests=2) == 0
    stored = ctx.lake.con.execute("SELECT evidence FROM models WHERE title='Example policy'").fetchone()
    ref, = json.loads(stored[0])
    assert ref["quote"] == PRINTED and ref["page"] == 1
    with pdfplumber.open(path) as doc:
        assert [ref["bbox"]] == find_quote(doc.pages[0], PRINTED)
    assert len(calls) == 2
    assert paper_ingest.run(ctx, cfg, model, path, pages=[1], max_requests=1) == 0
    assert len(calls) == 2
