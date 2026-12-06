import json
from pathlib import Path

import pytest
from kdb_tools import media
from PIL import Image

from kdbagent import ingest, lake, libero_plus, question, question_history
from kdbagent.model_writer import write_rows
from test_starter import QUOTE, initialized, kdb, paper, project


def test_reads_both_libero_plus_tables_from_the_pinned_pdf():
    source = Path(__file__).parents[1] / "kdb" / "papers" / "2510.13626.pdf"
    if not source.exists():
        pytest.skip("Pinned LIBERO-Plus PDF is required for the table test.")
    _, aggregate, detailed, prose, _, training = libero_plus.read_paper(source)
    assert (len(aggregate), len(detailed), prose.value) == (88, 440, 79.6)
    cells = {(cell.model, cell.suite, cell.column): cell for cell in detailed}
    baseline = cells["openvla-oft", "Long", "Total"]
    continued = cells["pi0", "Long", "Camera"]
    assert (baseline.value, baseline.evidence[0]["page"]) == (66.4, 31)
    assert (continued.value, continued.evidence[0]["page"]) == (3.8, 32)
    assert [ref["page"] for ref in training] == [8, 20, 8]


def test_history_filters_by_cited_paper(tmp_path, capsys):
    root = tmp_path / "kdb"
    base = {"asked_at": "now", "kdb_commit": "abc", "lake_snapshot": 1, "answerable": True}
    for number in ("2510.13626", "2406.09246"):
        question_history.append(root, {**base, "question": number, "claims": [
            {"text": f"Answer for {number}", "citations": [
                {"paper": f"{number}.pdf", "page": 1, "evidence_index": 0, "row_iri": "https://example.com/result"},
            ]},
        ]})
    question_history.show(root, paper="2510.13626")
    output = capsys.readouterr().out
    assert "Answer for 2510.13626" in output and "Answer for 2406.09246" not in output


def test_show_creates_a_cropped_png(paper, tmp_path):
    report = tmp_path / "answer.html"
    report.with_suffix(".json").write_text(json.dumps({
        "claims": [{"citations": [{"highlight_url": paper.resolve().as_uri(), "page": 1, "bbox": [75, 600, 175, 625]}]}],
    }), encoding="utf-8")
    question.show_highlights(report)
    with Image.open(tmp_path / "answer-claim-1-evidence-1.png") as image:
        assert image.size[0] == 300 and image.size[1] == 150


def test_failed_analysis_preview_leaves_no_saved_row(initialized, paper, monkeypatch):
    root = initialized / "kdb"
    ctx = lake.open_context(initialized / "kdb.toml", root)
    try:
        write_rows(ctx, ingest.Paper(paper, media.sha256_of(paper.read_bytes())), [
            ingest.Fact(entity="OpenVLA", kind="model", sentence=QUOTE, quote=QUOTE, page=1),
        ])
        model = ctx.iri_base + "models/openvla"
        (raw,) = ctx.lake.con.execute("SELECT evidence FROM models WHERE iri = ?", [model]).fetchone()
        refs = json.loads(raw) if isinstance(raw, str) else raw
        before = ctx.lake.snapshot()
        record = {"question": "Which model does this paper describe?", "lake_snapshot": before,
                  "claims": [{"text": QUOTE, "citations": [{"row_iri": model, "evidence_index": 0}]}]}

        def rejected(context, paths):
            assert context.lake.con.execute("SELECT count(*) FROM analyses").fetchone()[0] == 1
            raise ValueError("Rejected analysis preview")

        with monkeypatch.context() as patch:
            patch.setattr(question, "check_rows", rejected)
            with pytest.raises(ValueError, match="Rejected analysis preview"):
                question.save_analysis(ctx, record, refs)
        assert ctx.lake.snapshot() == before
        assert ctx.lake.con.execute("SELECT count(*) FROM analyses").fetchone()[0] == 0
        assert question.save_analysis(ctx, record, refs)
        assert ctx.lake.con.execute("SELECT count(*) FROM analyses").fetchone()[0] == 1
    finally:
        ctx.lake.close()
