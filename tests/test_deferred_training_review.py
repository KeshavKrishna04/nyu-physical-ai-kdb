import hashlib
import json

import pytest
from kdb_tools import media
from pydantic_ai.messages import ModelResponse, ToolCallPart, UserPromptPart
from pydantic_ai.models.function import FunctionModel

from kdbagent import cli, ingest, lake
from kdbagent.model_writer import write_rows
from test_paper_ingest import ctx, project
from test_phase2_commands import script
from test_record_extraction import TRAIN_QUOTE, data_payload


def sample_review():
    records = data_payload()
    original = records["datasets"][0]
    unsupported = {**original, "name": "Another dataset"}
    items = [("datasets", original), ("datasets", unsupported), ("training_links", records["training_links"][0])]
    decisions = []
    for i, (kind, record) in enumerate(items):
        raw = json.dumps([kind, record], sort_keys=True, ensure_ascii=False).encode("utf-8")
        decisions.append({"candidate_sha256": hashlib.sha256(raw).hexdigest(),
                          "decision": "exclude" if i == 1 else "accept", "reason": "Reviewed against test PDF."})
    decisions[0]["record"] = {**original, "aliases": []}
    receipt = {"paper": "2406.09246", "deferred": [{"kind": kind, "records": record} for kind, record in items]}
    return receipt, {"deferred_review_version": 1, "paper": receipt["paper"], "decisions": decisions}


def test_review_matches_evidence_and_entity():
    command = script("ingest_records")
    source, review = sample_review()
    review["decisions"][0]["record"]["name"] = "Wrong target"
    with pytest.raises(ValueError, match="must supply"):
        command.reviewed_candidates(source, review)
    source, review = sample_review()
    source["deferred"][2]["records"]["evidence"][0]["quote"] += " Changed."
    with pytest.raises(ValueError, match="differs"):
        command.reviewed_candidates(source, review)


def test_new_worksheet_requires_local_decisions_and_preserves_edits(tmp_path):
    command = script("ingest_records")
    source, _ = sample_review()
    source["pdf_sha256"] = "example-digest"
    path = tmp_path / "review.json"
    command.draft_review(source, path)
    draft = json.loads(path.read_bytes())
    assert [item["decision"] for item in draft["decisions"]] == ["pending"] * 3
    assert not command.reviewed_candidates(source, draft).training_links
    draft["decisions"][1].update(decision="exclude", reason="Different entity.")
    draft["decisions"][2].update(decision="accept", reason="Training stage and endpoints supported.")
    path.write_text(json.dumps(draft), encoding="utf-8")
    command.draft_review(source, path)
    assert json.loads(path.read_bytes()) == draft
    records = command.reviewed_candidates(source, draft)
    assert len(records.training_links) == 1 and not records.datasets


def test_review_commit_and_answer_from_actual_training_link(ctx, monkeypatch, capsys):
    root = ctx.root
    config = root.parent / "kdb.toml"
    pdf = root / "papers" / "2406.09246.pdf"
    sha = media.sha256_of(pdf.read_bytes())
    write_rows(ctx, ingest.Paper(pdf, sha), [ingest.Fact(
        entity="DemoVLA", kind="model", sentence=TRAIN_QUOTE, quote=TRAIN_QUOTE, page=1)])
    before = ctx.lake.snapshot()
    ctx.lake.close()
    command = script("ingest_records")
    source, review = sample_review()
    source_file, review_file = root.parent / "receipt.json", root.parent / "review.json"
    source_file.write_text(json.dumps({**source, "pdf_sha256": sha}), encoding="utf-8")
    review_file.write_text(json.dumps({**review, "pdf_sha256": sha}), encoding="utf-8")
    args = [str(source_file), "--review", str(review_file), "--config", str(config)]
    assert command.main(args) == 0
    fresh = lake.open_context(config, root)
    try:
        assert fresh.lake.snapshot() == before
    finally:
        fresh.lake.close()
    assert command.main([*args, "--commit"]) == 0
    assert "EXCLUDE Another dataset" in capsys.readouterr().out
    receipt, = (root.parent / "reports" / "ingestion").glob("*.json")
    saved = json.loads(receipt.read_text(encoding="utf-8"))
    assert saved["decisions"] == review["decisions"] and saved["checks"]["errors"] == []
    assert len(saved["rows"]) == 2

    attempts = []
    def respond(messages, info):
        assert not info.function_tools
        prompt = next(p.content for m in messages for p in m.parts if isinstance(p, UserPromptPart))
        rows = json.loads(prompt.split("(source data):\n")[1])
        [row] = rows
        assert row["model_title"] == "DemoVLA" and row["dataset_title"] == "DemoData"
        assert row["evidence"][0]["paper"] == pdf.stem
        index = 99 if not attempts else 0
        attempts.append(index)
        return ModelResponse([ToolCallPart(info.output_tools[0].name, {"answerable": True, "claims": [
            {"object": row["iri"], "text": TRAIN_QUOTE, "evidence": [index]},
        ]})])

    monkeypatch.setenv("OPENROUTER_API_KEY", "local-test-only")
    monkeypatch.setattr(cli.config, "model_from", lambda _: FunctionModel(respond))
    assert cli.main(["--config", str(config), "ask", "Which dataset?", "--training-row", "DemoVLA"]) == 0
    assert attempts == [99, 0]
    report, = (root.parent / "reports" / "answers").glob("*.json")
    answer = json.loads(report.read_text(encoding="utf-8"))
    assert answer["training_row_filter"] == "DemoVLA" and answer["usage"]["tool_calls"] == 0
    citation = answer["claims"][0]["citations"][0]
    assert citation["table"] == "trained_on" and citation["paper"] == pdf.name
