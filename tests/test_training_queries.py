"""Check that dataset and training citations point to their actual lake tables."""

import hashlib
import json
import shutil

from kdb_tools.report import Report
from kdb_tools.seed import seed_action
from kdbagent import ingest, lake
from kdbagent.model_writer import write_rows
from kdbagent.record_extraction import DatasetBatch
from kdbagent.record_writer import commit, prepare
from pydantic_ai.messages import ModelResponse, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import FunctionModel

from test_phase2_commands import script
from test_record_extraction import DATA_QUOTE, TRAIN_QUOTE, data_payload, project


def test_dataset_and_training_answers_cite_verified_rows(project, monkeypatch):
    config = project / "kdb.toml"
    root = project / "kdb"
    (project / "lake" / "catalog.ducklake").unlink()
    shutil.rmtree(root / "ontology")
    lake.init(config, root, "team-test")
    pdf = root / "papers" / "2406.09246.pdf"
    paper = ingest.Paper(pdf, hashlib.sha256(pdf.read_bytes()).hexdigest())
    ctx = lake.open_context(config, root)
    try:
        terms = [
            {"slug": slug, "kind": kind, "pref_label": title, "scope": [
                {"text": quote, "quote": {"paper": "demo", "page": 1, "text": quote}}]}
            for slug, kind, title, quote in (
                ("human-collected", "collection", "Human-collected", DATA_QUOTE),
                ("pretraining", "roles", "Pretraining", TRAIN_QUOTE),
            )
        ]
        spec = {"domain": "datasets", "base_iri": "https://kdb.aegean.ai/datasets/", "title": "Datasets",
                "description": "Terms for the synthetic PDF.", "papers": {"demo": pdf.stem}, "terms": terms}
        report = Report("test", extra={"written": [], "terms": 0, "types": 0})
        seed_action(ctx, "datasets", spec, report)
        assert not report.findings
        fact = ingest.Fact(entity="DemoVLA", kind="model", sentence=TRAIN_QUOTE, quote=TRAIN_QUOTE, page=1)
        write_rows(ctx, paper, [fact])
        draft = prepare(ctx, paper, DatasetBatch.model_validate(data_payload()))
        commit(ctx, draft)
        snapshot = ctx.lake.snapshot()
        paths = draft.row_paths
    finally:
        ctx.lake.close()

    def respond(messages, info):
        returns = {part.tool_name: part.content for message in messages for part in message.parts
                   if isinstance(part, ToolReturnPart)}
        if not returns:
            return ModelResponse([
                ToolCallPart("search_training", {"name": "demovla"}),
                ToolCallPart("search_datasets", {"name": "demodata"}),
            ])
        [link] = returns["search_training"]
        [dataset] = returns["search_datasets"]
        assert link["model_title"] == "DemoVLA" and link["dataset"] == dataset["iri"]
        return ModelResponse([ToolCallPart(info.output_tools[0].name, {
            "answerable": True,
            "claims": [
                {"text": TRAIN_QUOTE, "object": link["iri"], "evidence": [0]},
                {"text": DATA_QUOTE, "object": dataset["iri"], "evidence": [0]},
            ],
        })])

    asker = script("ask_models")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-only")
    monkeypatch.setattr(asker.config, "model_from", lambda config: FunctionModel(respond))
    checked_paths = []
    check = ingest.check

    def check_paths(ctx, paths):
        checked_paths.extend(paths)
        return check(ctx, paths)

    monkeypatch.setattr(ingest, "check", check_paths)
    opened = []
    monkeypatch.setattr(asker.webbrowser, "open", opened.append)
    assert asker.main(["How did DemoVLA train, and how was DemoData collected?", "--config", str(config), "--run", "--show"]) == 0

    assert sorted(checked_paths) == sorted(paths)
    answer_dir = project / "reports" / "answers"
    answer = json.loads(next(answer_dir.glob("*.json")).read_text(encoding="utf-8"))
    citations = [claim["citations"][0] for claim in answer["claims"]]
    assert [c["table"] for c in citations] == ["trained_on", "datasets"]
    assert [c["quote"] for c in citations] == [TRAIN_QUOTE, DATA_QUOTE]
    assert all(c["highlight_url"].endswith("#page=1") for c in citations)
    assert len(opened) == 1 and opened[0].endswith(".html")

    ctx = lake.open_context(config, root)
    try:
        assert ctx.lake.snapshot() == snapshot
    finally:
        ctx.lake.close()
