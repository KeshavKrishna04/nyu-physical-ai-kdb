"""Exercise saved-preview import and the bounded answer/report command offline."""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from test_starter import QUOTE, initialized, paper, project


def script(name):
    folder = Path(__file__).resolve().parents[1] / "scripts"
    spec = importlib.util.spec_from_file_location(name, folder / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    # ask_models imports the existing preview helper for endpoint/model settings.
    sys.path.insert(0, str(folder))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(folder))
    return module


def report(project, paper):
    path = project / "preview.json"
    path.write_text(json.dumps({"preview_version": 3, "quote_location_check": "passed",
        "pdf": "kdb/papers/2406.09246.pdf", "pdf_sha256": hashlib.sha256(paper.read_bytes()).hexdigest(),
        "pages": [1], "model": "scripted", "facts": [{"entity": "OpenVLA", "kind": "model",
        "page": 1, "quote": QUOTE, "sentence": QUOTE}]}), encoding="utf-8")
    return path


def test_saved_preview_to_cited_html_without_a_live_model(initialized, paper, monkeypatch):
    importer, asker = script("ingest_preview"), script("ask_models")
    path = report(initialized, paper)
    args = [str(path), "--config", str(initialized / "kdb.toml")]
    assert importer.main(args) == 0
    assert not (initialized / "reports" / "ingestion").exists()
    assert importer.main([*args, "--commit"]) == 0
    receipt = json.loads(next((initialized / "reports" / "ingestion").glob("*.json")).read_text())
    assert receipt["whole_paper_ingested"] is False and receipt["model_requests"] == 0
    count = []
    def respond(messages, info):
        count.append(1)
        if len(count) == 1:
            return ModelResponse([ToolCallPart("search_models", {"name": "OpenVLA"})])
        return ModelResponse([ToolCallPart(info.output_tools[0].name, {"answerable": True, "claims": [
            {"text": "The paper reports training on 970k robot episodes.",
             "object": "https://data.aegean.ai/vla/team-7/models/openvla", "evidence": [0]}]})])
    monkeypatch.setattr(asker.config, "model_from", lambda cfg: FunctionModel(respond))
    question_args = ["What does the paper report?", "--config", str(initialized / "kdb.toml"), "--run"]
    assert asker.main(question_args) == 0
    folder = initialized / "reports" / "answers"
    data = json.loads(next(folder.glob("*.json")).read_text())
    assert data["claims"][0]["citations"][0]["quote"] == QUOTE
    assert data["claims"][0]["citations"][0]["table"] == "models"
    html = next(folder.glob("*.html")).read_text()
    assert "Open highlighted PDF page" in html and "#page=1" in html
    assert data["usage"]["requests"] == 2


def test_preview_report_with_wrong_pdf_hash_is_refused(initialized, paper):
    importer = script("ingest_preview")
    path = report(initialized, paper)
    data = json.loads(path.read_text())
    data["pdf_sha256"] = "0" * 64
    path.write_text(json.dumps(data))
    assert importer.main([str(path), "--config", str(initialized / "kdb.toml"), "--commit"]) == 1
    assert not (initialized / "reports" / "ingestion").exists()


def test_question_without_run_does_not_create_a_model(monkeypatch):
    asker = script("ask_models")
    def no_model(*args):
        raise AssertionError("No model should be constructed without --run")
    monkeypatch.setattr(asker.config, "model_from", no_model)
    assert asker.main(["Question?"]) == 0
