"""Read the OpenVLA LIBERO-Long result from its positioned PDF table cell."""

from __future__ import annotations

import hashlib
import io
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import pdfplumber
from kdb_tools.locate import find_quote

from .record_extraction import (
    Evidence, ResultBatch, ResultCandidate, TermUse, candidate_review, evidence_fields, mapping_errors,
)

OPENVLA_PDF = "2406.09246.pdf"
PAGES = (36, 37)
CAPTION = "Table 12: LIBERO simulation benchmark results."
METHOD = "OpenVLA fine-tuned (ours)"
SUITE = "LIBERO-Long"
SUITES = ("LIBERO-Spatial", "LIBERO-Object", "LIBERO-Goal", SUITE, "Average")
SUITE_CONTEXT = "LIBERO-Long (also called LIBERO-10) consists of long-horizon tasks"
ADAPTATION = "OpenVLA fine-tuned on the target dataset via LoRA (r = 32) as described in Section 5.3."
ROBOTICS = "https://kdb.aegean.ai/robotics/"
RATE_CELL = re.compile(r"(?P<mean>\d{1,3}(?:\.\d+)?)\s*±\s*(?P<se>\d{1,3}(?:\.\d+)?)\s*%")
TABLE_12_ROWS = {
    "Diffusion Policy from scratch": ("Diffusion Policy", ("78.3", "92.5", "68.3", "50.5")),
    "Octo fine-tuned": ("Octo", ("78.9", "85.7", "84.6", "51.1")),
    METHOD: ("OpenVLA", ("84.7", "88.4", "79.2", "53.7")),
}


def one_box(page, text: str, *, y_range: tuple[float, float] | None = None) -> list[float]:
    boxes = find_quote(page, text)
    if y_range:
        boxes = [box for box in boxes if y_range[0] <= box[1] and box[3] <= y_range[1]]
    if len(boxes) != 1:
        raise ValueError(f"Expected one occurrence of {text!r} in the selected region. Found {len(boxes)}.")
    return boxes[0]


def center(box: list[float], axis: int) -> float:
    return (box[axis] + box[axis + 2]) / 2


def cell_text(page, region: tuple[float, float, float, float]) -> tuple[str, str, str, list[float]]:
    """Read exactly one mean/standard-error cell within a PDF-coordinate box."""
    x0, y0, x1, y1 = region
    # pdfplumber crops in top-origin coordinates, while MediaRefs use the bottom origin.
    clipped = page.within_bbox((x0, page.height - y1, x1, page.height - y0))
    text = " ".join((clipped.extract_text(x_tolerance=1) or "").split())
    match = RATE_CELL.fullmatch(text)
    if match is None or float(match["mean"]) > 100 or float(match["se"]) > 100:
        raise ValueError(f"Expected one percentage and standard error inside the selected cell. Found {text!r}.")
    boxes = [b for b in find_quote(page, text) if x0 <= b[0] and y0 <= b[1] and b[2] <= x1 and b[3] <= y1]
    if len(boxes) != 1:
        raise ValueError(f"Could not verify one occurrence of {text!r} in the selected cell.")
    return text, match["mean"], match["se"], boxes[0]


def table_12_headings(page, method: list[float]) -> tuple[list, list, list]:
    """Locate the success-rate and rank columns under the Table 12 suite labels."""
    caption = one_box(page, CAPTION)
    heading_window = (method[3], caption[1])
    suites = [one_box(page, label, y_range=heading_window) for label in SUITES]
    heading = suites[SUITES.index(SUITE)]

    def metric_boxes(label: str) -> list[list[float]]:
        return sorted(b for b in find_quote(page, label) if heading_window[0] < b[1] and b[3] < heading[1])

    scores, ranks = metric_boxes("SR (↑)"), metric_boxes("Rank (↓)")
    if len(scores) != len(SUITES) or len(ranks) != len(SUITES):
        raise ValueError("Table 12 should have a success-rate and rank column for each heading group.")
    for i, (group, score, rank) in enumerate(zip(suites, scores, ranks, strict=True)):
        if not center(score, 0) < center(group, 0) < center(rank, 0):
            raise ValueError(f"The metric headers do not align with {SUITES[i]}.")
        if i and center(ranks[i - 1], 0) >= center(score, 0):
            raise ValueError("Adjacent metric groups overlap.")
    return suites, scores, ranks


def read_table_12(page) -> dict:
    """Use the caption, grouped headings, and method rows to locate the cell."""
    method = one_box(page, METHOD)
    suites, scores, ranks = table_12_headings(page, method)

    i = SUITES.index(SUITE)
    heading = suites[i]
    score = scores[i]
    left = (center(ranks[i - 1], 0) + center(score, 0)) / 2
    right = (center(score, 0) + center(ranks[i], 0)) / 2
    previous_row = one_box(page, "Octo fine-tuned", y_range=(method[3], score[1]))
    middle = center(method, 1)
    half_row_spacing = (center(previous_row, 1) - middle) / 2
    if half_row_spacing <= 0:
        raise ValueError("The method rows do not follow the expected order.")
    region = (left, middle - half_row_spacing, right, middle + half_row_spacing)
    text, mean, se, bbox = cell_text(page, region)
    return {
        "table": "Table 12", "row": METHOD, "column": SUITE, "metric": "success rate",
        "text": text, "reported_value": mean, "standard_error_pp": se,
        "cell_region_pdf_points": list(region), "bbox": bbox, "row_bbox": method,
        "suite_bbox": heading, "metric_header": "SR (↑)", "metric_bbox": score,
    }


def read_table_12_suites(page) -> list[dict]:
    """Verify the three methods' four suite-level scores and standard errors."""
    last_method = one_box(page, METHOD)
    headings, scores, ranks = table_12_headings(page, last_method)
    methods = [last_method if label == METHOD else one_box(
        page, label, y_range=(last_method[3], min(score[1] for score in scores)),
    ) for label in TABLE_12_ROWS]
    centers = [center(box, 1) for box in methods]
    if any(upper <= lower for upper, lower in zip(centers, centers[1:])):
        raise ValueError("The Table 12 method rows are not in their expected order.")
    y_edges = [centers[0] + (centers[0] - centers[1]) / 2]
    y_edges.extend((upper + lower) / 2 for upper, lower in zip(centers, centers[1:]))
    y_edges.append(centers[-1] - (centers[-2] - centers[-1]) / 2)
    first_column_left = max(box[2] for box in methods)

    cells = []
    for row_index, (label, (model, means)) in enumerate(TABLE_12_ROWS.items()):
        top, bottom = y_edges[row_index:row_index + 2]
        for i, mean_expected in enumerate(means):
            score, rank = scores[i], ranks[i]
            column = SUITES[i]
            left = (center(ranks[i - 1], 0) + center(score, 0)) / 2 if i else first_column_left
            right = (center(score, 0) + center(rank, 0)) / 2
            region = (left, bottom, right, top)
            text, mean, se, bbox = cell_text(page, region)
            if mean != mean_expected:
                raise ValueError(f"Table 12 {label}, {column} should read {mean_expected}%. Found {text!r}.")
            cells.append({
                "table": "Table 12", "row": label, "model": model, "column": column, "metric": "success rate",
                "text": text, "reported_value": mean, "standard_error_pp": se,
                "cell_region_pdf_points": list(region), "bbox": bbox, "row_bbox": methods[row_index],
                "suite_bbox": headings[i], "metric_header": "SR (↑)", "metric_bbox": score,
            })
    return cells


def trial_protocol(page) -> tuple[int, int, int, str, str]:
    text = " ".join((page.extract_text(x_tolerance=1) or "").split())
    caption_start = text.index(CAPTION)
    seed_phrase = re.search(r"averaged over (three|[1-9]\d*) random seeds with ([\d,]+) trials each", text[caption_start:])
    total_phrase = re.search(r"([\d,]+) total trials per statistic", text[:caption_start])
    if seed_phrase is None or total_phrase is None:
        raise ValueError("Could not locate the trial protocol for Table 12.")
    seeds = 3 if seed_phrase[1] == "three" else int(seed_phrase[1])
    per_seed = int(seed_phrase[2].replace(",", ""))
    total = int(total_phrase[1].replace(",", ""))
    if seeds * per_seed != total:
        raise ValueError("The trial total differs from the reported seeds times trials per seed.")
    return seeds, per_seed, total, seed_phrase[0], total_phrase[0]


def extract_openvla_result(pdf: Path, catalog: dict[str, dict]) -> dict:
    source = pdf.read_bytes()
    sha256 = hashlib.sha256(source).hexdigest()
    with pdfplumber.open(io.BytesIO(source)) as document:
        if len(document.pages) < PAGES[-1]:
            raise ValueError("Use the OpenVLA v3 PDF with Table 12 on PDF page 37.")
        page = document.pages[36]
        cell = read_table_12(page)
        seeds, per_seed, total, seed_quote, total_quote = trial_protocol(page)

        def term(text: str, slug: str, evidence: Evidence) -> TermUse:
            iri = ROBOTICS + slug
            return TermUse(text=text, term_iri=iri if iri in catalog else None, evidence=[evidence])

        caption = Evidence(quote=CAPTION, page=37)
        suite_context = Evidence(quote=SUITE_CONTEXT, page=36)
        result = ResultCandidate(
            model=METHOD, metric="success rate", reported_value=cell["reported_value"], unit="percent",
            quantity_kind="absolute", source_kind="table", value_evidence=Evidence(quote=cell["text"], page=37),
            context_evidence=[caption, Evidence(quote=seed_quote, page=37), Evidence(quote=ADAPTATION, page=37)],
            table_label=cell["table"], row_header=Evidence(quote=METHOD, page=37),
            column_header=Evidence(quote=SUITE, page=37),
            task=term("Long-horizon manipulation", "tasks/long-horizon-manipulation", suite_context),
            benchmark=term("LIBERO", "benchmarks/libero", caption),
            suite=term(SUITE, "benchmarks/libero-long", suite_context),
            trials=total, trials_status="reported", trial_evidence=Evidence(quote=total_quote, page=37),
        )
        batch = ResultBatch(results=[result])
        if errors := mapping_errors(batch, catalog):
            raise ValueError("\n".join(errors))

        positioned_boxes = {
            "results[0].value_evidence": cell["bbox"],
            "results[0].row_header": cell["row_bbox"],
            "results[0].column_header": cell["suite_bbox"],
            "results[0].metric_header": cell["metric_bbox"],
        }
        located = []
        citations = list(evidence_fields(batch))
        citations.append(("results[0].metric_header", Evidence(quote=cell["metric_header"], page=37)))
        for field, citation in citations:
            source_page = document.pages[citation.page - 1]
            if field in positioned_boxes:
                box = positioned_boxes[field]
                if box not in find_quote(source_page, citation.quote):
                    raise ValueError(f"{field} could not be verified at its selected position.")
            else:
                box = one_box(source_page, citation.quote)
            located.append({"field": field, "sha256": sha256, "page": citation.page, "quote": citation.quote,
                            "bboxes": [box], "occurrences": 1})

    return {
        "records_preview_version": 1, "focus": "results", "extraction_method": "positioned_pdf_cell",
        "pdf_sha256": sha256, "pages": list(PAGES), "model_requests": 0,
        "records": batch.model_dump(mode="json"), "located_evidence": located,
        "table_cell": {**cell, "pdf_page": 37, "random_seeds": seeds, "trials_per_seed": per_seed},
        "review": candidate_review(batch), "quote_location_check": "passed", "table_position_check": "passed",
        "semantic_support_review": "pending human review", "entity_resolution": "not performed",
        "action_dry_run": False, "ingested": False,
    }


def preview_openvla_table(project: Path, pdf: Path, catalog: dict[str, dict], *, save: bool) -> int:
    report = extract_openvla_result(pdf, catalog)
    cell = report["table_cell"]
    result = report["records"]["results"][0]
    print(f"Paper: {pdf.name} | PDF pages 36, 37 | {cell['table']}")
    print(f"Selected cell: {cell['row']} / {cell['column']} / {cell['metric']}")
    print(f"Value: {cell['reported_value']}% | Standard error: {cell['standard_error_pp']} percentage points")
    print(f"Trials: {cell['trials_per_seed']} per seed x {cell['random_seeds']} seeds = {result['trials']}")
    print(f"Cell bbox: {cell['bbox']}")
    print("Model requests: 0. The preview reads the PDF and ontology locally.")
    if not save:
        print("PLAN OK. Add --run to save the result preview.")
        return 0

    return save_positioned_preview(project, pdf, report)


def save_positioned_preview(project: Path, pdf: Path, report: dict) -> int:
    stamp = datetime.now(timezone.utc)
    report.update(created_utc=stamp.isoformat(), pdf=pdf.relative_to(project).as_posix())
    folder = project / "reports" / "records-preview"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{pdf.stem}-results-{stamp.strftime('%Y%m%dT%H%M%S%fZ')}.json"
    with path.open("x", encoding="utf-8") as target:
        json.dump(report, target, indent=2, ensure_ascii=False, allow_nan=False)
        target.write("\n")
    print("PREVIEW VALIDATED: 1 candidate with a position-checked table cell.")
    for item in report["review"]:
        print("REVIEW:", item["record"], "|", item["name"])
        for gap in item["missing_or_deferred"]:
            print("  MISSING/DEFERRED:", gap)
    print("Report:", path)
    return 0
