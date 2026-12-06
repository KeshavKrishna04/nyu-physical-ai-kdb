"""Exercise the reviewed-record CLI on a temporary lake and synthetic PDF."""

import hashlib
import importlib.util
import json
import shutil
from pathlib import Path

from kdb_tools.report import Report
from kdb_tools.seed import seed_action
from kdb_tools.tools import KdbTools
from kdbagent import ingest, lake
from kdbagent.model_writer import write_rows
from test_record_extraction import DATA_QUOTE, TRAIN_QUOTE, data_payload, project


def test_dry_run_commit_and_repeat(project, monkeypatch, capsys):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    spec = importlib.util.spec_from_file_location("ingest_records_cli", scripts / "ingest_records.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)

    # Replace the preview test's sentinel and hand-written term pages with a
    # genuine initialized lake and logged ontology seed actions.
    (project / "lake" / "catalog.ducklake").unlink()
    config = project / "kdb.toml"
    root = project / "kdb"
    shutil.rmtree(root / "ontology")
    lake.init(config, root, "team-test")
    pdf = root / "papers" / "2406.09246.pdf"
    sha = hashlib.sha256(pdf.read_bytes()).hexdigest()
    ctx = lake.open_context(config, root)
    try:
        spec = {
            "domain": "datasets", "base_iri": "https://kdb.aegean.ai/datasets/", "title": "Datasets",
            "description": "Synthetic test terms.", "papers": {"demo": pdf.stem},
            "terms": [
                {"slug": slug, "kind": kind, "pref_label": title, "scope": [
                    {"text": quote, "quote": {"paper": "demo", "page": 1, "text": quote}}]}
                for slug, kind, title, quote in (
                    ("human-collected", "collection", "Human-collected", DATA_QUOTE),
                    ("pretraining", "roles", "Pretraining", TRAIN_QUOTE),
                )
            ],
        }
        report = Report("test", extra={"written": [], "terms": 0, "types": 0})
        seed_action(ctx, "datasets", spec, report)
        assert not report.findings
        write_rows(ctx, ingest.Paper(pdf, sha), [ingest.Fact(entity="DemoVLA", kind="model", sentence=TRAIN_QUOTE, quote=TRAIN_QUOTE, page=1)])
        before = ctx.lake.snapshot()
        iri_base = ctx.iri_base
    finally:
        ctx.lake.close()

    records = data_payload()
    preview = project / "preview.json"
    review = project / "review.json"
    preview.write_text(json.dumps({"records_preview_version": 1, "focus": "datasets", "quote_location_check": "passed",
                                   "pdf": f"kdb/papers/{pdf.name}", "pdf_sha256": sha, "records": records}), encoding="utf-8")
    review.write_text(json.dumps({"pdf_sha256": sha, "records": records}), encoding="utf-8")
    args = [str(preview), "--review", str(review), "--config", str(config)]
    capsys.readouterr()
    assert cli.main(args) == 0
    assert "DRY RUN OK: 2 proposed row edits" in capsys.readouterr().out
    ctx = lake.open_context(config, root)
    try:
        assert ctx.lake.snapshot() == before
        assert ctx.lake.con.execute("SELECT count(*) FROM datasets").fetchone()[0] == 0
    finally:
        ctx.lake.close()

    assert cli.main([*args, "--commit"]) == 0
    assert "2 reviewed rows present; 0 validation/grounding errors, 0 warnings" in capsys.readouterr().out
    ctx = lake.open_context(config, root)
    try:
        after = ctx.lake.snapshot()
        assert after > before
        row = KdbTools(root, ctx=ctx).get_object(iri_base + "datasets/demodata")
        assert row["evidence"][0]["quote"] == DATA_QUOTE
        assert len(row["evidence"]) == 1
        assert ctx.lake.con.execute("SELECT model, dataset, role FROM trained_on").fetchall() == [
            (iri_base + "models/demovla", row["iri"], "https://kdb.aegean.ai/datasets/roles/pretraining"),
        ]
    finally:
        ctx.lake.close()

    assert cli.main([*args, "--commit"]) == 0
    assert "DRY RUN OK: 0 proposed row edits" in capsys.readouterr().out
    ctx = lake.open_context(config, root)
    try:
        assert ctx.lake.snapshot() == after
    finally:
        ctx.lake.close()
