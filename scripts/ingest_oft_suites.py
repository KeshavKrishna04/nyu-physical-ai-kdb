"""Dry-run or store the other three suites from the reviewed OpenVLA-OFT Table I row."""

from __future__ import annotations

import argparse
import hashlib
import io
from dataclasses import asdict
from pathlib import Path

import pdfplumber
from kdbagent import ingest, lake, oft_table, result_writer
from kdbagent.libero_results import BENCHMARK_PDF, evidence, suite_context, suite_terms
from kdbagent.model_writer import model_rows
from kdbagent.record_extraction import term_catalog
from kdbagent.record_writer import resolve
from kdbagent.table_results import ROBOTICS, one_box

from ingest_records import findings, input_pdf, write_receipt

def prepare(ctx, oft_pdf: Path, benchmark_pdf: Path):
    snapshot = ctx.lake.snapshot()
    catalog = term_catalog(ctx.root)
    models = {row["iri"]: row for row in model_rows(ctx)}
    model = resolve([oft_table.METHOD], models, "Model")
    if not model:
        raise ValueError("The lake needs the OpenVLA-OFT model row.")
    benchmark = ROBOTICS + "benchmarks/libero"
    panda = result_writer.PANDA
    for iri, kind in ((benchmark, "benchmarks"), (panda, "embodiments")):
        term = catalog.get(iri, {})
        if term.get("kind") != kind or "robotics" not in term.get("families", []):
            raise ValueError(f"The ontology needs the existing robotics term {iri}.")

    approved, deferred = {}, {}
    for label, expected in oft_table.ADDITIONAL_SUITES.items():
        task, suite = suite_terms(catalog, label)
        if task and suite:
            approved[label] = (task, suite)
        else:
            missing = "a matching task term" if not task else ""
            if not suite:
                missing = f"{missing} and a matching suite term" if missing else "a matching suite term"
            deferred[f"LIBERO-{label}"] = f"{expected}% needs {missing} in the local ontology."

    oft_bytes = oft_pdf.read_bytes()
    benchmark_bytes = benchmark_pdf.read_bytes()
    oft_sha = hashlib.sha256(oft_bytes).hexdigest()
    benchmark_sha = hashlib.sha256(benchmark_bytes).hexdigest()
    for path, digest in ((oft_pdf, oft_sha), (benchmark_pdf, benchmark_sha)):
        result_writer.verify_registered_source(ctx, path, digest)

    records = []
    with pdfplumber.open(io.BytesIO(oft_bytes)) as document:
        setup, table = (document.pages[index - 1] for index in oft_table.OFT_PAGES)
        cells = oft_table.read_additional_cells(table)
        if not approved:
            return None, cells, deferred
        contexts = suite_context(benchmark_bytes, benchmark_sha, list(approved))
        caption = evidence(oft_sha, table, oft_table.CAPTION, one_box(table, oft_table.CAPTION))
        trials = evidence(oft_sha, table, oft_table.TRIALS, one_box(table, oft_table.TRIALS))
        embodiment = evidence(oft_sha, setup, oft_table.PANDA_QUOTE, one_box(setup, oft_table.PANDA_QUOTE))
        for label, (task, suite) in approved.items():
            cell = cells[label]
            refs = [
                evidence(oft_sha, table, cell["text"], cell["bbox"]),
                caption,
                evidence(oft_sha, table, oft_table.INPUTS, cell["policy_inputs_bbox"]),
                evidence(oft_sha, table, oft_table.FILTERED, cell["filtered_dataset_bbox"]),
                evidence(oft_sha, table, oft_table.METHOD, cell["row_bbox"]),
                evidence(oft_sha, table, label, cell["suite_bbox"]),
                evidence(oft_sha, table, cell["metric_header"], cell["metric_bbox"]),
                embodiment, trials, contexts[label],
            ]
            iri = (ctx.iri_base + f"results/openvla-oft-libero-{label.lower()}"
                   + "-2502.19645-table-i-filtered-additional-inputs")
            title = f"OpenVLA-OFT on LIBERO-{label} (Table I, filtered demonstrations, additional inputs)"
            row = {"iri": iri, "title": title, "model": model, "task": task, "benchmark": benchmark,
                   "suite": suite, "embodiment": panda, "value": float(cell["text"]), "metric": "success rate (%)",
                   "trials": cell["trials_per_suite"], "trials_reported": True}
            records.append((row, refs))
    prepared = result_writer.prepare_rows(ctx, snapshot,
        [(oft_pdf, oft_sha, "v2"), (benchmark_pdf, benchmark_sha, "v2")], records,
        "OpenVLA-OFT Table I additional suite evidence")
    return prepared, cells, deferred


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("kdb.toml"))
    parser.add_argument("--commit", action="store_true", help="Register highlights and store the mapped Results.")
    args = parser.parse_args(argv)
    config = args.config.resolve()
    project = config.parent
    kdb = project / "kdb"
    ctx = None
    try:
        oft = input_pdf(project, kdb / "papers" / oft_table.OFT_PDF)
        benchmark = input_pdf(project, kdb / "papers" / BENCHMARK_PDF)
        ctx = lake.open_context(config, kdb)
        prepared, cells, deferred = prepare(ctx, oft, benchmark)
        print(f"Source: {oft.name}, PDF page 6 | Table I | Model requests: 0")
        for cell in cells.values():
            print(f"{cell['column']}: {cell['text']}%, {cell['trials_per_suite']} trials, bbox {cell['bbox']}")
        for suite, reason in deferred.items():
            print(f"DEFERRED {suite} | {reason}")
        if prepared is None:
            print("No mapped Results to write.")
            return 1
        if prepared.plan is None:
            print("PREFLIGHT OK. Original media registration is pending.")
        else:
            print(f"DRY RUN OK: {len(prepared.plan.row_edits)} proposed Result edits.")
        if not args.commit:
            return 0
        actions = result_writer.commit(ctx, prepared)
        checked = ingest.check(ctx, prepared.row_paths)
        findings(checked)
        receipt = write_receipt(project, f"{oft.stem}-table-i-suites", {
            "snapshot_before": prepared.snapshot, "snapshot_after": ctx.lake.snapshot(),
            "source_pdfs": {source.path.name: source.sha256 for source in prepared.sources},
            "model_requests": 0, "table_cells": cells, "deferred": deferred,
            "rows": prepared.row_paths, "results": prepared.params["rows"], "actions": actions,
            "highlighted_pdfs": [str(source.annotated) for source in prepared.sources], "checks": asdict(checked),
        })
        print(f"Receipt: {receipt}")
        print(f"Result rows checked: {len(prepared.row_paths)}. Lake snapshot: {ctx.lake.snapshot()}. "
              f"Errors: {len(checked.errors)}. Warnings: {len(checked.warnings)}.")
        return int(bool(checked.errors))
    except Exception as error:
        print(f"FAIL ({type(error).__name__}): {error}")
        return 1
    finally:
        if ctx is not None:
            ctx.lake.close()


if __name__ == "__main__":
    raise SystemExit(main())
