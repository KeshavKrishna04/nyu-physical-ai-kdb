import json
from types import SimpleNamespace

import pytest
from pydantic_ai import ModelRetry

from kdbagent import cli, model_qa, question
from kdbagent.ask import Answer


def test_ask_preloads_exact_training_rows_when_dataset_matches_too_many(tmp_path, monkeypatch):
    rows = [{
        "iri": f"https://data.example/trained_on/{i}",
        "model_title": f"Model {i}",
        "model_aliases": [],
        "dataset_title": "Shared dataset",
        "dataset_aliases": [],
        "table": "trained_on",
        "evidence": [{"sha256": f"pdf-{i}", "page": i + 1, "quote": f"Quote {i}"}],
    } for i in range(7)]
    monkeypatch.setattr(model_qa, "read_rows", lambda *_: rows)
    deps = model_qa.QAContext(None)
    with pytest.raises(ModelRetry, match="Too many matching rows"):
        model_qa.training_for(deps, "Shared dataset")
    assert not deps.seen

    scope = [rows[1]["iri"], rows[6]["iri"]]
    paper_media = [(f"pdf-{i}", f"paper-{i}") for i in range(len(rows))]
    con = SimpleNamespace(execute=lambda _: SimpleNamespace(fetchall=lambda: paper_media))
    ctx = SimpleNamespace(root=tmp_path / "kdb",
                          lake=SimpleNamespace(con=con, snapshot=lambda: 12, close=lambda: None))
    cfg = SimpleNamespace(api_key="", model="scope-test", context=32768)
    monkeypatch.setattr(cli.config, "load", lambda _: cfg)
    monkeypatch.setattr(question.lake, "open_context", lambda *args, **kwargs: ctx)
    monkeypatch.setattr(question, "KdbTools", lambda *args, **kwargs: None)
    monkeypatch.setattr(question.config, "model_from", lambda _: None)
    monkeypatch.setattr(question, "preview_settings", lambda _: None)
    monkeypatch.setattr(question, "check_rows", lambda *_: None)
    monkeypatch.setattr(question.question_history, "append", lambda *_: None)
    monkeypatch.setattr(question, "citation", lambda ctx, row, index, cache: {
        "row_iri": row["iri"], "evidence_index": index, **row["evidence"][index],
    })

    class Agent:
        def run_sync(self, prompt, *, deps, capabilities, **kwargs):
            sources = json.loads(prompt.split("(source data):\n", 1)[1])
            assert [row["iri"] for row in sources] == scope
            assert list(deps.seen) == scope
            assert [row["evidence"][0]["paper"] for row in sources] == ["paper-1", "paper-6"]
            assert capabilities[0] is not None
            return SimpleNamespace(output=Answer.model_validate({"answerable": True, "claims": [
                {"object": row["iri"], "text": row["evidence"][0]["quote"], "evidence": [0]}
                for row in sources
            ]}), all_messages_json=lambda: b"[]")

    monkeypatch.setattr(question, "make_agent", lambda *args: Agent())
    reports = []

    def write_report(folder, record, stamp):
        reports.append(record)
        return folder / "answer.html"

    monkeypatch.setattr(question, "write_report", write_report)
    argv = ["--config", str(tmp_path / "kdb.toml"), "ask", "Compare the two papers.",
            "--training-row", scope[0], "--training-row", scope[1]]
    assert cli.main(argv) == 0
    [report] = reports
    assert report["training_row_filters"] == scope
    assert [claim["citations"][0]["row_iri"] for claim in report["claims"]] == scope
    assert report["lake_snapshot"] == 12 and report["analysis_iri"] is None
