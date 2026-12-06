"""Offline tests for candidates, quote grounding and a report-only CLI.

All scientific content here is synthetic. No live API calls or lake needed.
"""
import copy
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest
from fpdf import FPDF
from kdb_tools.agent import Chunk
from pydantic import ValidationError
from pydantic_ai.messages import ModelResponse, RetryPromptPart, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from kdbagent.record_extraction import (DatasetBatch, ResultBatch, ResultCandidate, candidate_review,
    locate_evidence, make_chunk, make_record_agent, mapping_errors, term_catalog)

COLLECTION = "https://kdb.aegean.ai/datasets/collection/human-collected"
ROLE = "https://kdb.aegean.ai/datasets/roles/pretraining"
TASK = "https://kdb.aegean.ai/robotics/tasks/pick-and-place"
DATA_QUOTE = "DemoData consists of human-collected robot demonstrations."
TRAIN_QUOTE = "DemoVLA is pretrained on DemoData."
VALUE_QUOTE = "DemoVLA achieves 75.0 percent success in the DemoBench evaluation."
TRIAL_QUOTE = "The evaluation uses 50 trials."
CONDITION_QUOTE = "DemoBench uses pick-and-place tasks on a DemoBot robot."


def ev(text, page=1):
    return {"quote": text, "page": page}


def term(iri, text="human-collected", quote=DATA_QUOTE):
    return {"text": text, "term_iri": iri, "evidence": [ev(quote)]}


def data_payload():
    return {"datasets": [{"name": "DemoData", "description": DATA_QUOTE,
                          "evidence": [ev(DATA_QUOTE)], "collection": [term(COLLECTION)]}],
            "training_links": [{"model": "DemoVLA", "dataset": "DemoData", "scope": "Pretraining",
                                "role": term(ROLE, "pretraining", TRAIN_QUOTE), "evidence": [ev(TRAIN_QUOTE)]}],
            "notes": []}


def result_payload(**changes):
    raw = {"model": "DemoVLA", "metric": "success rate", "reported_value": "75.0", "unit": "percent",
           "quantity_kind": "absolute", "source_kind": "prose", "value_evidence": ev(VALUE_QUOTE),
           "context_evidence": [ev(CONDITION_QUOTE)], "trials_status": "reported", "trials": 50,
           "trial_evidence": ev(TRIAL_QUOTE)}
    raw.update(changes)
    return raw


def scripted(*outputs):
    seen, calls = [], []
    def respond(messages, info):
        seen.extend(p.content for m in messages for p in m.parts if isinstance(p, RetryPromptPart))
        index = min(len(calls), len(outputs) - 1)
        calls.append(1)
        return ModelResponse([ToolCallPart(info.output_tools[0].name, outputs[index])])
    return FunctionModel(respond), seen, calls


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "project"
    pdf_dir = root / "kdb" / "papers"
    pdf_dir.mkdir(parents=True)
    pdf = FPDF(unit="pt", format="letter")
    pdf.add_page()
    pdf.set_font("Helvetica", size=10)
    for n, text in enumerate((DATA_QUOTE, TRAIN_QUOTE, VALUE_QUOTE, TRIAL_QUOTE, CONDITION_QUOTE)):
        pdf.text(40, 100 + n * 30, text)
    pdf.output(str(pdf_dir / "2406.09246.pdf"))
    for domain in ("datasets", "robotics"):
        folder = root / "kdb" / "ontology" / domain
        folder.mkdir(parents=True)
        (folder / "ontology.md").write_text(f"---\ntype: Ontology\nbase_iri: https://kdb.aegean.ai/{domain}/\n---\n# {domain}\n", encoding="utf-8")
    for iri, label in ((COLLECTION, "Human-collected"), (ROLE, "Pretraining"), (TASK, "Pick and place")):
        domain, kind, slug = iri.removeprefix("https://kdb.aegean.ai/").split("/")
        page = root / "kdb" / "ontology" / domain / kind / (slug + ".md")
        page.parent.mkdir(parents=True, exist_ok=True)
        page.write_text(f"---\ntype: Term\niri: {iri}\npref_label: {label}\n---\n# {label}\n", encoding="utf-8")
    (root / "kdb.toml").write_text('base_url = "https://openrouter.ai/api/v1"\nmodel = "vendor/example:free"\napi_key_env = "OPENROUTER_API_KEY"\ncontext = 32768\n', encoding="utf-8")
    # A sentinel proves this command never tries to open a lake.
    (root / "lake").mkdir()
    (root / "lake" / "catalog.ducklake").write_bytes(b"synthetic sentinel, not a database")
    return root


@pytest.fixture
def pdf(project):
    return project / "kdb" / "papers" / "2406.09246.pdf"


@pytest.fixture
def catalog(project):
    return term_catalog(project / "kdb")


def test_grounded_dataset_and_training_records_with_catalog(pdf, catalog):
    model, _, calls = scripted(data_payload())
    out = make_record_agent(model, "datasets", catalog).run_sync("Synthetic extraction", deps=Chunk(pdf, [1])).output
    assert len(calls) == 1 and len(out.datasets) == len(out.training_links) == 1
    assert mapping_errors(out, catalog) == []
    assert all(not r["missing_or_deferred"] and not r["database_written"] for r in candidate_review(out))
    located = locate_evidence(out, Chunk(pdf, [1]), hashlib.sha256(pdf.read_bytes()).hexdigest())
    assert len(located) == 4 and all(e["occurrences"] >= 1 and len(e["bboxes"][0]) == 4 for e in located)


@pytest.mark.parametrize("fault", ["invented_quote", "wrong_page", "invented_iri", "wrong_category"])
def test_model_repairs_bad_evidence_or_mapping(pdf, catalog, fault):
    bad = data_payload()
    if fault == "invented_quote":
        bad["datasets"][0]["evidence"][0]["quote"] = "This sentence was invented."
    elif fault == "wrong_page":
        bad["datasets"][0]["evidence"][0]["page"] = 2
    elif fault == "invented_iri":
        bad["datasets"][0]["collection"][0]["term_iri"] = COLLECTION + "-invented"
    else:
        bad["training_links"][0]["role"]["term_iri"] = COLLECTION
    model, feedback, calls = scripted(bad, data_payload())
    out = make_record_agent(model, "datasets", catalog).run_sync("Synthetic extraction", deps=Chunk(pdf, [1])).output
    assert len(calls) == 2 and feedback and out.datasets[0].name == "DemoData"


def test_null_mapping_is_retained_as_gap(catalog):
    raw = data_payload()
    raw["datasets"][0]["collection"][0]["term_iri"] = None
    raw["training_links"][0]["role"] = None
    out = DatasetBatch.model_validate(raw)
    assert mapping_errors(out, catalog) == []
    assert all(item["missing_or_deferred"] for item in candidate_review(out))


def test_missing_collection_method_is_not_guessed():
    raw = data_payload()
    raw["datasets"][0]["collection"] = []
    assert "collection" in candidate_review(DatasetBatch.model_validate(raw))[0]["missing_or_deferred"][0]


def test_empty_extraction_needs_explanation(pdf, catalog):
    model, feedback, calls = scripted({}, {"notes": ["The supplied pages contain no supported dataset records."]})
    out = make_record_agent(model, "datasets", catalog).run_sync("Synthetic extraction", deps=Chunk(pdf, [1])).output
    assert len(calls) == 2 and feedback and out.datasets == [] and candidate_review(out) == []


def test_numerical_result_grounding_and_required_conditions(pdf, catalog):
    model, _, _ = scripted({"results": [result_payload()]})
    out = make_record_agent(model, "results", catalog).run_sync("Synthetic extraction", deps=Chunk(pdf, [1])).output
    review = candidate_review(out)[0]
    assert review["numeric_value"] == 75.0
    assert all(any(field in gap for gap in review["missing_or_deferred"]) for field in ("task", "benchmark", "suite", "embodiment"))


@pytest.mark.parametrize("changes", [
    {"reported_value": "0.75"},
    {"reported_value": "75"},
    {"reported_value": "75.0%"},
    {"reported_value": "75.0 +/- 1.2"},
    {"reported_value": "75%", "unit": "fraction"},
    {"reported_value": "175", "value_evidence": ev("The value is 175.")},
    {"reported_value": "75.0", "value_evidence": ev("The value is 175.0 percent.")},
    {"trials": 5},
    {"trials": 0},
    {"trials_status": "not_in_supplied_pages"},
])
def test_inconsistent_number_or_trial_fields_are_rejected(changes):
    with pytest.raises(ValidationError):
        ResultCandidate.model_validate(result_payload(**changes))


def test_number_at_sentence_end_is_found():
    result = ResultCandidate.model_validate(result_payload(value_evidence=ev("The value is 75.0.")))
    assert float(result.numeric_value()) == 75.0


def test_literal_percent_value_is_preserved():
    result = ResultCandidate.model_validate(result_payload(reported_value="75.0%", value_evidence=ev("The success rate is 75.0%.")))
    assert result.reported_value == "75.0%" and float(result.numeric_value()) == 75.0


def test_difference_is_preserved_and_not_ready_as_absolute_result():
    raw = result_payload(reported_value="16.5", quantity_kind="difference", comparison_model="OtherDemo",
                         value_evidence=ev("DemoVLA improves over OtherDemo by 16.5 percentage points."))
    out = ResultBatch.model_validate({"results": [raw]})
    assert any("absolute Result" in s for s in candidate_review(out)[0]["missing_or_deferred"])


def test_chunk_missing_trials_does_not_become_paper_omits_trials():
    raw = result_payload(trials=None, trials_status="not_in_supplied_pages", trial_evidence=None)
    review = candidate_review(ResultBatch.model_validate({"results": [raw]}))[0]
    assert any("full experimental protocol" in s for s in review["missing_or_deferred"])
    assert "trials_reported" not in raw


def test_table_cell_requires_headers_and_label_for_later_review():
    review = candidate_review(ResultBatch.model_validate({"results": [result_payload(source_kind="table")]}))[0]
    assert all(any(field in gap for gap in review["missing_or_deferred"]) for field in ("table_label", "row_header", "column_header"))


@pytest.mark.parametrize("pages", [[], [0], [2], [1, 1], [2, 1], [1, 2, 3, 4]])
def test_invalid_page_selection_is_rejected(pdf, catalog, pages):
    with pytest.raises(ValueError):
        make_chunk(pdf, pages, "datasets", catalog)


def load_cli():
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    sys.path.insert(0, str(scripts))
    try:
        spec = importlib.util.spec_from_file_location("phase3_preview_cli", scripts / "preview_records.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.pop(0)


def file_state(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}


def test_plan_needs_no_api_key_and_writes_nothing(project, pdf, monkeypatch, capsys):
    cli = load_cli()
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr(cli.config, "model_from", lambda cfg: pytest.fail("A plan must not create a live model"))
    before = file_state(project)
    assert cli.main([str(pdf), "--config", str(project / "kdb.toml"), "--pages", "1"]) == 0
    assert file_state(project) == before and "PLAN OK" in capsys.readouterr().out


def test_cli_creates_only_report_and_never_opens_lake(project, pdf, monkeypatch, capsys):
    cli = load_cli()
    monkeypatch.setenv("OPENROUTER_API_KEY", "synthetic-not-a-real-key")
    monkeypatch.setattr(cli.config, "model_from", lambda cfg: scripted(data_payload())[0])
    before = file_state(project)
    assert cli.main([str(pdf), "--config", str(project / "kdb.toml"), "--pages", "1", "--run"]) == 0
    after = file_state(project)
    assert all(after[name] == digest for name, digest in before.items())
    added = set(after) - set(before)
    assert len(added) == 1 and all(Path(name).parts[:2] == ("reports", "records-preview") for name in added)
    record = json.loads((project / added.pop()).read_text(encoding="utf-8"))
    assert record["quote_location_check"] == "passed" and record["ingested"] is False
    assert record["action_dry_run"] is False and record["semantic_support_review"] == "pending human review"
    assert "synthetic-not-a-real-key" not in json.dumps(record)
    assert "PREVIEW VALIDATED" in capsys.readouterr().out


@pytest.mark.parametrize("case", ["held_out", "paid_model", "outside_project", "manifest_held_out"])
def test_cli_refuses_invalid_input_before_model_call(project, pdf, monkeypatch, case):
    cli = load_cli()
    monkeypatch.setattr(cli.config, "model_from", lambda cfg: pytest.fail("No model should be created"))
    if case == "held_out":
        pdf = pdf.with_name("2510.13626.pdf")
    elif case == "paid_model":
        path = project / "kdb.toml"
        path.write_text(path.read_text(encoding="utf-8").replace("vendor/example:free", "vendor/paid"), encoding="utf-8")
    elif case == "outside_project":
        pdf = project / "outside.pdf"
    else:
        (project / "paper_manifest.json").write_text(json.dumps({"papers": [{"arxiv_id": pdf.stem, "ingest_last": True}]}), encoding="utf-8")
    before = file_state(project)
    assert cli.main([str(pdf), "--config", str(project / "kdb.toml"), "--pages", "1", "--run"]) == 1
    assert file_state(project) == before
