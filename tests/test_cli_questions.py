"""Exercise the official question commands with real stored evidence and a scripted model."""

import json
import sqlite3
from contextlib import closing

from fpdf import FPDF
from kdb_tools import config, media
from kdb_tools.tools import KdbTools
from pydantic_ai.messages import ModelResponse, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import FunctionModel

from kdbagent import cli, ingest, lake
from kdbagent.model_writer import write_rows
from kdbagent.citation_viewer import row_url
from test_starter import QUOTE, initialized, kdb, paper, project


def test_kdb_ask_show_save_and_history(initialized, paper, monkeypatch, capsys):
    config_path = initialized / "kdb.toml"
    root = initialized / "kdb"
    second = paper.with_name("2502.19645.pdf")
    other_quote = "The benchmark also evaluates OpenVLA in simulation."
    document = FPDF(unit="pt", format="letter")
    document.add_page()
    document.set_font("Helvetica", size=10)
    document.text(72, 100, other_quote)
    document.output(str(second))

    ctx = lake.open_context(config_path, root)
    try:
        for path, quote in ((paper, QUOTE), (second, other_quote)):
            fact = ingest.Fact(entity="OpenVLA", kind="model", sentence=quote, quote=quote, page=1)
            write_rows(ctx, ingest.Paper(path, media.sha256_of(path.read_bytes())), [fact])
        model_iri = ctx.iri_base + "models/openvla"
        snapshot = ctx.lake.snapshot()
    finally:
        ctx.lake.close()

    def respond(messages, info):
        returned = [part.content for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
        if not returned:
            return ModelResponse([ToolCallPart("search_models", {"name": "OpenVLA"})])
        [row] = returned[0]
        assert row["iri"] == model_iri and len(row["evidence"]) == 2
        return ModelResponse([ToolCallPart(info.output_tools[0].name, {"answerable": True, "claims": [
            {"object": model_iri, "evidence": [0], "text": QUOTE},
            {"object": model_iri, "evidence": [1], "text": other_quote},
        ]})])

    monkeypatch.setattr(config, "model_from", lambda _: FunctionModel(respond))
    opened = []
    monkeypatch.setattr(cli.webbrowser, "open", opened.append)
    capsys.readouterr()
    question = "What do the two stored papers tell us about OpenVLA?"
    assert kdb(initialized, "ask", question, "--show", "--save") == 0
    assert "Analysis row:" in capsys.readouterr().out
    assert len(opened) == 1 and opened[0].endswith(".html")
    report_path, = (initialized / "reports" / "answers").glob("*.json")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["lake_snapshot"] == snapshot and "kdb_commit" in report
    citations = [claim["citations"][0] for claim in report["claims"]]
    assert [citation["paper"] for citation in citations] == [paper.name, second.name]
    assert all(citation["highlight_url"].endswith("#page=1") for citation in citations)

    analysis_iri = report["analysis_iri"]
    ctx = lake.open_context(config_path, root)
    try:
        tools = KdbTools(root, ctx=ctx)
        saved = tools.get_object(analysis_iri)
        assert saved["question"] == question and saved["drew_on"] == [model_iri]
        assert saved["evidence"] == tools.get_object(model_iri)["evidence"]
        assert not ingest.check(ctx, [f"analyses/{analysis_iri}"]).errors
        saved_snapshot = ctx.lake.snapshot()
    finally:
        ctx.lake.close()

    # Repeating the same saved answer logs another question and reuses its row.
    assert kdb(initialized, "ask", question, "--save") == 0

    def abstain(messages, info):
        if not any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
            return ModelResponse([ToolCallPart("search_models", {"name": "UnknownModel"})])
        return ModelResponse([ToolCallPart(info.output_tools[0].name, {"answerable": False, "claims": [],
                             "note": "The lake has no record of that model."})])

    monkeypatch.setattr(config, "model_from", lambda _: FunctionModel(abstain))
    assert kdb(initialized, "ask", "What is UnknownModel?", "--save") == 0
    assert "ABSTAIN" in capsys.readouterr().out

    ctx = lake.open_context(config_path, root)
    try:
        assert ctx.lake.snapshot() == saved_snapshot
        assert ctx.lake.con.execute("SELECT COUNT(*) FROM analyses").fetchone()[0] == 1
    finally:
        ctx.lake.close()

    with closing(sqlite3.connect(initialized / "history.sqlite3")) as database:
        entries = [json.loads(record) for (record,) in database.execute("SELECT record FROM questions ORDER BY id")]
    assert entries[0] == report
    assert entries[1]["analysis_iri"] == analysis_iri
    assert entries[2]["answerable"] is False and entries[2]["analysis_iri"] is None

    def unexpected_config_access(*args):
        raise AssertionError("history loaded the model config")

    monkeypatch.setattr(config, "load", unexpected_config_access)
    assert kdb(initialized, "history") == 0
    text = capsys.readouterr().out
    assert "UnknownModel" in text and row_url(analysis_iri) in text and second.name in text and f"lake snapshot {snapshot}" in text
