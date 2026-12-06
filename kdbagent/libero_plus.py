"""Incrementally import LIBERO-Plus v3 using positioned PDF cells and logged actions."""

from __future__ import annotations

import hashlib
import io
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import pdfplumber
from kdb_tools import media
from kdb_tools.actions.objects import RegisterMedia, UpsertObjects, read_row
from kdb_tools.locate import find_quote

from . import lake, result_writer
from .model_writer import model_rows
from .record_extraction import term_catalog
from .record_writer import resolve

PAPER = "2510.13626"
TITLE = "LIBERO-Plus: In-depth Robustness Analysis of Vision-Language-Action Models"
ORIGIN = f"https://arxiv.org/abs/{PAPER}v3"
ROBOTICS = "https://kdb.aegean.ai/robotics/"
DATASETS = "https://kdb.aegean.ai/datasets/"
CLASS = "https://kdb.aegean.ai/vla/classes/"
BENCHMARK = ROBOTICS + "benchmarks/libero-plus"
PANDA = ROBOTICS + "embodiments/franka-panda"
SUITES = ("Spatial", "Object", "Goal", "Long", "Avg")
COLUMNS = ("Camera", "Robot", "Language", "Light", "Background", "Noise", "Layout", "Total")
PERTURBATIONS = dict(zip(COLUMNS, (
    "camera-viewpoint", "robot-initial-state", "language-instruction", "light-conditions",
    "background-texture", "sensor-noise", "object-layout", "perturbation",
), strict=True))
MODELS = {
    "openvla": ("OpenVLA", ()),
    "openvla-oft": ("OpenVLA-OFT", ()),
    "openvla-oft-w": ("OpenVLA-OFT third-view only", ("OpenVLA-OFT_w",)),
    "openvla-oft-m": ("OpenVLA-OFT mix-SFT", ("OpenVLA-OFT_m",)),
    "nora": ("NORA", ()),
    "worldvla": ("WorldVLA", ()),
    "univla": ("UniVLA", ()),
    "pi0": ("pi0", ("π0", "π₀", "pi-zero")),
    "pi0-fast": ("pi0-FAST", ("π0-Fast", "FAST (pi0-FAST)", "π₀-FAST")),
    "ript-vla": ("RIPT-VLA", ("RIPT VLA",)),
    "openvla-oft-libero-plus-pt": ("OpenVLA-OFT post-trained on LIBERO-Plus", ()),
}
TABLE_2 = "Table 2: Robustness evaluation across perturbation dimensions"
TABLE_10 = "Table 10: Detailed generalization performance comparison"
METHOD = "Using this dataset, we conducted mixed fine-tuning starting from the official OpenVLA-OFT weights."
TRAINING_DATA = "over 20,000 successful trajectories"
COLLECTION = "After filtering, over 20,000 high-quality trajectories were retained for training."
PROSE_SCORE = re.compile(r"our method achieves the highest overall success rate \((\d+\.\d+)%\)")
NUMBER = re.compile(r"\d{1,3}\.\d")


@dataclass
class Measurement:
    model: str
    suite: str
    column: str
    value: float
    evidence: list[dict]


def label_key(text: str) -> str | None:
    key = re.sub(r"[^a-z0-9]", "", text.casefold().replace("π", "pi").replace("₀", "0"))
    if key == "ours":
        return "openvla-oft-libero-plus-pt"
    if key in {"pi", "pi0", "pifast", "pi0fast"}:
        return "pi0-fast" if key.endswith("fast") else "pi0"
    return next((slug for slug in MODELS if slug.replace("-", "") == key), None)


def reference(page, sha: str, quote: str, top: float | None = None, x: float | None = None) -> dict:
    boxes = find_quote(page, quote)
    if top is not None:
        boxes = [box for box in boxes if abs(page.height - box[3] - top) <= 3.0]
    if x is not None:
        boxes = [box for box in boxes if abs(box[0] - x) <= 2.0]
    if len(boxes) != 1:
        raise ValueError(f"Expected one positioned occurrence of {quote!r} on PDF page {page.page_number}, found {len(boxes)}.")
    return {"sha256": sha, "page": page.page_number, "quote": quote, "bbox": boxes[0]}


def layout(page):
    return page.extract_text_lines(layout=True, return_chars=False, x_tolerance=1, y_tolerance=2)


def table_inputs(page, lines, sha):
    header = next((line for line in lines if tuple(line["text"].split()) == COLUMNS), None)
    if header is None:
        raise ValueError(f"Missing Table 2 or Table 10 headers on PDF page {page.page_number}.")
    headings = {name: reference(page, sha, name, header["top"]) for name in COLUMNS}
    centers = [(data["bbox"][0] + data["bbox"][2]) / 2 for data in headings.values()]
    words = page.extract_words(x_tolerance=1, y_tolerance=2)
    return header["top"], headings, centers, words


def measure(page, line, words, centers, headings, sha, model, suite, context):
    cells = [word for word in words if NUMBER.fullmatch(word["text"])
             and abs(word["top"] - line["top"]) <= 3.0 and word["x0"] > centers[0] - 20]
    cells.sort(key=lambda word: word["x0"])
    if len(cells) != len(COLUMNS):
        raise ValueError(f"Expected eight score cells on PDF page {page.page_number}: {line['text']}")
    measurements = []
    for column, word, center in zip(COLUMNS, cells, centers, strict=True):
        value = float(word["text"])
        if abs((word["x0"] + word["x1"]) / 2 - center) > 15 or not 0 <= value <= 100:
            raise ValueError(f"Score outside its column on PDF page {page.page_number}: {line['text']}")
        ref = reference(page, sha, word["text"], word["top"], word["x0"])
        measurements.append(Measurement(model, suite, column, value, [ref, headings[column], *context]))
    return measurements


def table2(page, sha):
    lines = layout(page)
    header, headings, centers, words = table_inputs(page, lines, sha)
    caption = reference(page, sha, TABLE_2)
    rows, labels = [], {}
    for line in lines:
        prefix = NUMBER.split(line["text"], maxsplit=1)[0].strip()
        model = label_key(prefix)
        if line["top"] <= header or model is None or not NUMBER.search(line["text"]):
            continue
        if model in labels:
            raise ValueError(f"Duplicate model row in Table 2: {prefix}")
        quote = {"pi0": "π0", "pi0-fast": "π0-Fast"}.get(model, prefix)
        labels[model] = reference(page, sha, quote, line["top"], line["x0"])
        rows.extend(measure(page, line, words, centers, headings, sha, model, "Avg", [labels[model], caption]))
    if set(labels) != set(MODELS):
        raise ValueError("Table 2 model labels differ from the pinned LIBERO-Plus v3 PDF.")
    return rows, labels


def table10(pages, sha):
    caption = reference(pages[0], sha, TABLE_10)
    rows, counts = [], defaultdict(list)
    model = None
    for page in pages:
        lines = layout(page)
        header, headings, centers, words = table_inputs(page, lines, sha)
        for line in lines:
            if line["top"] <= header:
                continue
            text = line["text"].strip()
            if new_model := label_key(text):
                model = new_model
                quote = {"pi0": "π0", "pi0-fast": "π0 _Fast"}.get(model, text)
                method_ref = reference(page, sha, quote, line["top"], line["x0"])
                continue
            if not text:
                continue
            suite = text.split(maxsplit=1)[0]
            if suite not in SUITES:
                continue
            if model is None:
                raise ValueError(f"Cannot identify the Table 10 model for {suite} on PDF page {page.page_number}.")
            counts[model].append(suite)
            suite_ref = reference(page, sha, suite, line["top"], line["x0"])
            rows.extend(measure(page, line, words, centers, headings, sha, model, suite,
                                [method_ref, suite_ref, caption]))
    if set(counts) != set(MODELS) or any(tuple(v) != SUITES for v in counts.values()):
        raise ValueError("Expected all four suites and Avg for every Table 10 model.")
    return rows


def read_paper(pdf: Path):
    data = pdf.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    with pdfplumber.open(io.BytesIO(data)) as doc:
        if len(doc.pages) != 32 or doc.metadata.get("Title") != TITLE:
            raise ValueError("Use the 32-page LIBERO-Plus arXiv v3 PDF.")
        aggregate, labels = table2(doc.pages[8], sha)
        detailed = table10(doc.pages[30:32], sha)
        page8 = doc.pages[7]
        score = PROSE_SCORE.search(page8.extract_text(x_tolerance=1))
        if score is None:
            raise ValueError("Missing the Section 6.2 aggregate score.")
        method = reference(page8, sha, METHOD)
        prose = Measurement("openvla-oft-libero-plus-pt", "Avg", "Total", float(score[1]),
                            [reference(page8, sha, score[0]), method])
        training = [reference(page8, sha, TRAINING_DATA), reference(doc.pages[19], sha, COLLECTION), method]
    return sha, aggregate, detailed, prose, labels, training


def panda_evidence(ctx) -> dict:
    """Reuse a grounded prior LIBERO reading of the simulated robot embodiment."""
    rows = ctx.lake.con.execute(
        "SELECT evidence FROM results WHERE benchmark = ? AND embodiment = ? ORDER BY iri",
        [ROBOTICS + "benchmarks/libero", PANDA],
    ).fetchall()
    for (raw,) in rows:
        refs = json.loads(raw) if isinstance(raw, str) else raw
        for ref in refs or ():
            if "Franka Emika Panda arm in simulation" in ref.get("quote", ""):
                return ref
    raise ValueError("The existing LIBERO results need their cited Franka Emika Panda setup evidence.")


def prepare(ctx, pdf: Path):
    sha, aggregate, detailed, prose, labels, training = read_paper(pdf)
    panda = panda_evidence(ctx)
    catalog = term_catalog(ctx.root)
    manipulation = ROBOTICS + "tasks/manipulation"
    long = ROBOTICS + "tasks/long-horizon-manipulation"
    pick = ROBOTICS + "tasks/pick-and-place"
    role = DATASETS + "roles/fine-tuning"
    collection = DATASETS + "collection/simulated"
    required = {BENCHMARK, PANDA, manipulation, long, pick, role, collection,
                *(ROBOTICS + "benchmarks/libero-" + name.lower() for name in SUITES[:-1]),
                *(ROBOTICS + "perturbations/" + name for name in PERTURBATIONS.values())}
    if missing := required - catalog.keys():
        raise ValueError(f"Missing course ontology terms: {', '.join(sorted(missing))}")
    base = ctx.iri_base
    paper_iri = base + "papers/" + PAPER
    if old := read_row(ctx, "papers", paper_iri):
        if old["media"] != sha:
            raise ValueError("The existing LIBERO-Plus Paper row names different PDF bytes.")
    known = {row["iri"]: row for row in model_rows(ctx)}
    iris, new_models = {}, []
    post = prose.model
    for model, (name, aliases) in MODELS.items():
        iri = resolve([name, *aliases], known, "Model")
        if not iri:
            iri = base + "models/" + model
            if iri in known:
                raise ValueError(f"The proposed Model IRI is already used by another entity: {iri}")
            refs = [labels[model]]
            if model == post:
                refs.extend(training)
            new_models.append({"iri": iri, "title": name, "aliases": list(aliases),
                               "description": "Policy variant evaluated in LIBERO-Plus Table 2.", "evidence": refs})
        iris[model] = iri

    data_iri = base + "datasets/libero-plus-generalized-training"
    dataset = {"iri": data_iri, "title": "LIBERO-Plus generalized training trajectories",
               "description": "More than 20,000 successful simulated trajectories retained after filtering.",
               "collection": [collection], "embodiments": [PANDA], "tasks": [manipulation],
               "evidence": [*training, panda]}
    link = {"iri": base + "trained_on/openvla-oft-libero-plus-pt-generalized",
            "model": iris[post], "dataset": data_iri, "role": role, "evidence": training}

    results, disputes, conflicts = [], [], []
    primary = {(cell.model, cell.column): cell for cell in aggregate}

    def result(cell, source):
        suite = BENCHMARK if cell.suite == "Avg" else ROBOTICS + "benchmarks/libero-" + cell.suite.lower()
        task = {"Long": long, "Spatial": pick, "Object": pick}.get(cell.suite, manipulation)
        scope = "all suites" if cell.suite == "Avg" else "LIBERO-" + cell.suite
        label = "all perturbations" if cell.column == "Total" else cell.column
        iri = base + f"results/{PAPER}-{source}-{cell.model}-{cell.suite.lower()}-{cell.column.lower()}"
        refs = [*cell.evidence, panda]
        if cell.model == post and training[-1] not in refs:
            refs.append(training[-1])
        row = {"iri": iri, "title": f"{MODELS[cell.model][0]} on LIBERO-Plus, {scope}, {label} ({source})",
               "model": iris[cell.model], "task": task, "benchmark": BENCHMARK, "suite": suite,
               "perturbation": ROBOTICS + "perturbations/" + PERTURBATIONS[cell.column],
               "embodiment": PANDA, "trials_reported": False, "value": cell.value,
               "metric": "success rate (%)", "evidence": refs}
        results.append(row)
        return row

    main = {(cell.model, cell.column): result(cell, "table-2") for cell in aggregate}

    def dispute(first, second, slug):
        iri = base + "contested/libero-plus-" + slug
        disputes.append({"iri": iri, "claim": first["iri"] + "#evidence/0",
                         "disputed_by": [second["iri"] + "#evidence/0"],
                         "evidence": [first["evidence"][0], second["evidence"][0]]})
        conflicts.append({"iri": iri, "first": first, "second": second})

    for cell in detailed:
        key = cell.model, cell.column
        if cell.suite != "Avg":
            result(cell, "table-10")
        elif cell.value == primary[key].value:
            row = main[key]
            row["evidence"].extend(ref for ref in cell.evidence if ref not in row["evidence"])
        else:
            dispute(main[key], result(cell, "table-10"), f"{cell.model}-{cell.column.lower()}-discrepancy")
    if prose.value != primary[post, "Total"].value:
        dispute(result(prose, "section-6-2"), main[post, "Total"], "post-trained-total")
    return sha, [
        ("papers", "paper", [{"iri": paper_iri, "title": TITLE, "arxiv_id": PAPER, "version": "v3", "media": sha}]),
        ("models", "model", new_models), ("datasets", "dataset", [dataset]),
        ("trained_on", "trained-on", [link]), ("results", "result", results),
        ("contested", "contested", disputes),
    ], conflicts


def ingest(ctx, pdf: Path) -> dict:
    pdf = pdf.resolve()
    if pdf != ctx.path(f"papers/{PAPER}.pdf").resolve():
        raise ValueError(f"Put the pinned PDF at kdb/papers/{PAPER}.pdf.")
    start = ctx.lake.snapshot()
    sha, batches, conflicts = prepare(ctx, pdf)
    marks = {}
    for _, _, rows in batches:
        for row in rows:
            for index, ref in enumerate(row.get("evidence", ())):
                if ref["sha256"] == sha:
                    key = ref["page"], ref["quote"], tuple(ref["bbox"])
                    marks.setdefault(key, (ref["page"], ref["quote"], f"{row['iri']}#evidence/{index}", ref["bbox"]))
    annotated = ctx.path(f"annotated/{PAPER}-{sha[:12]}-libero-plus-results.pdf")
    source = result_writer.Source(pdf, sha, ORIGIN, list(marks.values()), annotated)
    result_writer.make_highlights(source)
    if ctx.lake.snapshot() != start or media.sha256_of(pdf.read_bytes()) != sha:
        raise ValueError("The lake or original PDF changed during preparation.")
    actions = []
    register = RegisterMedia()
    for params in (source.registration(), {"path": str(annotated), "origin": "LIBERO-Plus v3 result evidence",
                                          "annotates": sha}):
        if action := register.submit(ctx, params):
            actions.append(action)
    writer = UpsertObjects()
    counts = {}
    for table, kind, rows in batches:
        if not rows:
            continue
        params = {"class_iri": CLASS + kind, "rows": rows}
        plan = writer.dry_run(ctx, params)
        if any(edit.op != "insert" for edit in plan.row_edits):
            raise ValueError(f"The existing {table} differ from the reviewed results. No conflicting row was overwritten.")
        counts[table] = len(plan.row_edits)
        if action := writer.submit(ctx, params, plan):
            actions.append(action)
    return {"paper": PAPER, "sha256": sha, "snapshot_before": start, "snapshot_after": ctx.lake.snapshot(),
            "actions": actions, "inserted": counts, "annotation": annotated.relative_to(ctx.root).as_posix(),
            "conflicts": conflicts}


def run(config: Path, root: Path, pdf: Path) -> int:
    ctx = lake.open_context(config, root)
    try:
        receipt = ingest(ctx, pdf)
    finally:
        ctx.lake.close()
    folder = root.parent / "reports" / "submission-2"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"libero-plus-ingest-{receipt['snapshot_after']}.json"
    if not path.exists():
        staged = path.with_suffix(".tmp")
        staged.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        staged.replace(path)
    print(f"LIBERO-Plus | snapshot {receipt['snapshot_before']} -> {receipt['snapshot_after']} | {receipt['inserted']}")
    print(f"Ingest receipt: {path}")
    return 0
