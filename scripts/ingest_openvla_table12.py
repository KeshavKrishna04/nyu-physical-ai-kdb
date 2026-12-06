"""Verify and store the suite-level success rates in OpenVLA Table 12."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from dataclasses import asdict
from pathlib import Path

import pdfplumber
from kdb_tools.actions.objects import read_row
from kdb_tools.locate import find_quote
from kdbagent import ingest, lake, result_writer, table_results
from kdbagent.libero_results import BENCHMARK_PDF, evidence, suite_context, suite_terms
from kdbagent.model_writer import model_rows
from kdbagent.record_extraction import term_catalog
from kdbagent.record_writer import resolve

from ingest_records import findings, input_pdf, write_receipt

CAMERA = "we only utilize the static third-person camera images"
TRAINING_DATA = "All policies are trained with the same set of demonstrations"
BASELINE_SLUG = "openvla-libero-long-2406.09246-table-12"


def passage(sha256: str, pages: tuple, text: str) -> dict:
    matches = [evidence(sha256, page, text, box) for page in pages for box in find_quote(page, text)]
    if len(matches) != 1:
        raise ValueError(f"Expected one passage for {text!r} in the indicated PDF pages, found {len(matches)}.")
    return matches[0]


def verify_existing_baseline(ctx, row: dict, numeric_ref: dict) -> bool:
    """Reuse the original Table 12 Long row if it already stores this exact result."""
    previous = read_row(ctx, "results", row["iri"])
    if previous is None:
        return False
    fields = ("model", "task", "benchmark", "suite", "embodiment", "trials", "trials_reported", "value", "metric")
    refs = previous.get("evidence")
    if isinstance(refs, str):
        refs = json.loads(refs)
    if (any(previous.get(key) != row[key] for key in fields)
            or not any(all(ref.get(key) == value for key, value in numeric_ref.items()) for ref in refs or [])):
        raise ValueError("The prior OpenVLA LIBERO-Long row differs from the verified Table 12 result. Inspect that row.")
    return True


def prepare(ctx, openvla_pdf: Path, libero_pdf: Path, oft_pdf: Path):
    snapshot = ctx.lake.snapshot()
    catalog = term_catalog(ctx.root)
    labels = [suite.removeprefix("LIBERO-") for suite in table_results.SUITES[:-1]]
    conditions = {label: suite_terms(catalog, label) for label in labels}
    missing = [label for label, terms in conditions.items() if not all(terms)]
    if missing:
        raise ValueError(f"Missing task or suite Terms for {', '.join(missing)} in the local ontology.")
    benchmark = table_results.ROBOTICS + "benchmarks/libero"
    panda = result_writer.PANDA
    for iri, kind in ((benchmark, "benchmarks"), (panda, "embodiments")):
        term = catalog.get(iri, {})
        if term.get("kind") != kind or "robotics" not in term.get("families", []):
            raise ValueError(f"The ontology needs the existing robotics term {iri}.")

    model_catalog = {row["iri"]: row for row in model_rows(ctx)}
    models = {name: resolve([name], model_catalog, "Model") for name, _ in table_results.TABLE_12_ROWS.values()}
    if missing_models := [name for name, iri in models.items() if not iri]:
        raise ValueError(f"Missing Model rows for {', '.join(missing_models)}.")

    documents, sources = [], {}
    for path, version in ((openvla_pdf, "v3"), (libero_pdf, "v2"), (oft_pdf, "v2")):
        content = path.read_bytes()
        digest = hashlib.sha256(content).hexdigest()
        result_writer.verify_registered_source(ctx, path, digest)
        documents.append((path, digest, version))
        sources[path] = (content, digest)

    content, source_sha = sources[openvla_pdf]
    libero_content, libero_sha = sources[libero_pdf]
    contexts = suite_context(libero_content, libero_sha, [label for label in labels if label != "Long"])
    oft_content, oft_sha = sources[oft_pdf]
    with pdfplumber.open(io.BytesIO(oft_content)) as oft:
        embodiment = passage(oft_sha, (oft.pages[4],), result_writer.PANDA_QUOTE)

    records, preserved = [], []
    with pdfplumber.open(io.BytesIO(content)) as document:
        setup, page = (document.pages[index - 1] for index in table_results.PAGES)
        cells = table_results.read_table_12_suites(page)
        seeds, per_seed, trials, seed_quote, total_quote = table_results.trial_protocol(page)
        if (seeds, per_seed, trials) != (3, 500, 1500):
            raise ValueError("Table 12 must document three seeds with 500 trials each for this import.")
        contexts["Long"] = passage(source_sha, (setup,), table_results.SUITE_CONTEXT)
        common = [passage(source_sha, (setup, page), quote) for quote in (
            table_results.CAPTION, CAMERA, TRAINING_DATA, seed_quote, total_quote, result_writer.ENVIRONMENT_QUOTE,
        )]
        adaptation = passage(source_sha, (page,), table_results.ADAPTATION)

        for cell in cells:
            model, suite = cell["model"], cell["column"]
            label = suite.removeprefix("LIBERO-")
            task_iri, suite_iri = conditions[label]
            model_slug = model.lower().replace(" ", "-")
            slug = f"{model_slug}-{suite.lower()}-2406.09246-table-12"
            title = f"{cell['row']} on {suite} (Table 12)"
            if model == "OpenVLA":
                title = f"OpenVLA fine-tuned with LoRA on {suite} (Table 12)"
            row = {
                "iri": ctx.iri_base + "results/" + slug, "title": title, "model": models[model],
                "task": task_iri, "benchmark": benchmark, "suite": suite_iri, "embodiment": panda,
                "value": float(cell["reported_value"]), "metric": "success rate (%)",
                "trials": trials, "trials_reported": True,
            }
            numeric = evidence(source_sha, page, cell["text"], cell["bbox"])
            if slug == BASELINE_SLUG and verify_existing_baseline(ctx, row, numeric):
                preserved.append(f"results/{row['iri']}")
                continue
            refs = [
                numeric,
                evidence(source_sha, page, cell["row"], cell["row_bbox"]),
                evidence(source_sha, page, cell["column"], cell["suite_bbox"]),
                evidence(source_sha, page, cell["metric_header"], cell["metric_bbox"]),
                *common, contexts[label], embodiment,
            ]
            if model == "OpenVLA":
                refs.append(adaptation)
            records.append((row, refs))
    prepared = result_writer.prepare_rows(ctx, snapshot, documents, records, "OpenVLA Table 12 suite evidence")
    return prepared, cells, preserved, trials


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("kdb.toml"))
    parser.add_argument("--commit", action="store_true", help="Register highlighted PDFs and apply the verified Result plan.")
    args = parser.parse_args(argv)
    config = args.config.resolve()
    project = config.parent
    kdb = project / "kdb"
    ctx = None
    try:
        pdfs = [input_pdf(project, kdb / "papers" / name)
                for name in (table_results.OPENVLA_PDF, BENCHMARK_PDF, result_writer.OFT_PDF)]
        ctx = lake.open_context(config, kdb)
        prepared, cells, preserved, trials = prepare(ctx, *pdfs)
        print(f"Source: {pdfs[0].name}, PDF page 37 | Table 12 | Model requests: 0")
        for cell in cells:
            print(f"{cell['row']} | {cell['column']} | {cell['text']} | {trials} trials | {cell['bbox']}")
        for row in preserved:
            print(f"KEEP {row}")
        if prepared.plan is None:
            print("PREFLIGHT OK. Original media registration is pending.")
        else:
            print(f"DRY RUN OK: {len(prepared.plan.row_edits)} proposed Result edits.")
        if not args.commit:
            return 0
        actions = result_writer.commit(ctx, prepared)
        checked_paths = prepared.row_paths + preserved
        checked = ingest.check(ctx, checked_paths)
        findings(checked)
        receipt = write_receipt(project, "2406.09246-table-12-suites", {
            "snapshot_before": prepared.snapshot, "snapshot_after": ctx.lake.snapshot(),
            "source_pdfs": {source.path.name: source.sha256 for source in prepared.sources},
            "model_requests": 0, "table_cells": cells, "rows": checked_paths, "reused_rows": preserved,
            "results": prepared.params["rows"], "actions": actions, "trials_per_cell": trials,
            "highlighted_pdfs": [str(source.annotated) for source in prepared.sources], "checks": asdict(checked),
        })
        print(f"Receipt: {receipt}")
        total = ctx.lake.con.execute("SELECT count(*) FROM results").fetchone()[0]
        print(f"Result rows checked: {len(checked_paths)}. Total Result rows: {total}. Lake snapshot: {ctx.lake.snapshot()}.")
        print(f"Errors: {len(checked.errors)}. Warnings: {len(checked.warnings)}.")
        return int(bool(checked.errors))
    except Exception as error:
        print(f"FAIL ({type(error).__name__}): {error}")
        return 1
    finally:
        if ctx is not None:
            ctx.lake.close()


if __name__ == "__main__":
    raise SystemExit(main())
