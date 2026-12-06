"""Locate the filtered, additional-input OpenVLA-OFT result in Table I."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import pdfplumber
from kdb_tools.locate import find_quote

from .record_extraction import (
    Evidence, ResultBatch, ResultCandidate, TermUse, candidate_review, evidence_fields, mapping_errors,
)
from .table_results import ROBOTICS, SUITE, center, one_box, save_positioned_preview

OFT_PDF = "2502.19645.pdf"
OFT_PAGES = (5, 6)
TABLE_PAGE = OFT_PAGES[1]
METHOD = "OpenVLA-OFT"
CAPTION = "LIBERO task performance results."
INPUTS = "third-person image, wrist camera image, robot proprioceptive state (optional), language instruction"
UNFILTERED = "Original unfiltered training dataset"
FILTERED = "unsuccessful demonstrations filtered out"
LONG_TASKS = "different spatial layouts, objects, goals, and long-horizon tasks"
TRIALS = "averaged over 500 trials for each task suite"
ADDITIONAL_SUITES = {"Spatial": "97.6", "Object": "98.4", "Goal": "97.9"}
PANDA_QUOTE = ("We evaluate on the LIBERO simulation benchmark [26], "
               "which features a Franka Emika Panda arm in simulation")


def same_line(first: list[float], second: list[float]) -> bool:
    return abs(center(first, 1) - center(second, 1)) <= 2


def long_column(page, row: list[float]) -> tuple[list[float], list[float], float, float]:
    """Locate the Long column using its neighboring headers and percentage unit."""
    goals = find_quote(page, "Goal")
    averages = find_quote(page, "Average")
    units = find_quote(page, "SR (%)")
    for label in sorted(find_quote(page, "Long"), key=lambda box: center(box, 1)):
        if label[1] <= row[3]:
            continue
        goal = [box for box in goals if same_line(label, box) and box[2] < label[0]]
        average = [box for box in averages if same_line(label, box) and label[2] < box[0]]
        if len(goal) != 1 or len(average) != 1:
            continue
        left = (center(goal[0], 0) + center(label, 0)) / 2
        right = (center(label, 0) + center(average[0], 0)) / 2
        metrics = [box for box in units if left < center(box, 0) < right
                   and row[3] < box[1] and -2 <= center(label, 1) - center(box, 1) <= 20]
        if len(metrics) != 1:
            raise ValueError("Could not identify one success-rate percent header in the Long column.")
        return label, metrics[0], left, right
    raise ValueError("Could not find the Long column between Goal and Average in Table I.")


def read_table_i(page) -> dict:
    """Select the authors' row below the filtered multi-input heading and read its Long cell."""
    unfiltered = one_box(page, UNFILTERED)
    inputs = one_box(page, INPUTS, y_range=(0, unfiltered[1]))
    filtered = one_box(page, FILTERED, y_range=(0, inputs[3] + 2))
    recipes = find_quote(page, "Cont-L1")
    author_rows = find_quote(page, "(ours)")
    rows = [box for box in find_quote(page, METHOD)
            if box[3] < filtered[1]
            and any(same_line(box, label) and box[2] <= label[0] for label in recipes)
            and any(same_line(box, label) and box[2] <= label[0] for label in author_rows)]
    if len(rows) != 1:
        raise ValueError(f"Expected one authors' OpenVLA-OFT row in the filtered multi-input group. Found {len(rows)}.")
    method = rows[0]
    suite, metric, left, right = long_column(page, method)
    bottom, top = method[1] - 2, method[3] + 2
    region = (left, bottom, right, top)
    cropped = page.within_bbox((left, page.height - top, right, page.height - bottom))
    value = " ".join((cropped.extract_text(x_tolerance=1) or "").split())
    if value != "94.5":
        raise ValueError(f"The selected Table I Long cell should read 94.5. Found {value!r}.")
    boxes = [box for box in find_quote(page, value)
             if left <= box[0] and right >= box[2] and bottom <= box[1] and top >= box[3]]
    if len(boxes) != 1:
        raise ValueError("Could not verify a single occurrence of the value inside the selected table cell.")
    return {
        "table": "Table I", "row": METHOD, "column": SUITE, "metric": "success rate",
        "text": value, "reported_value": value, "bbox": boxes[0], "row_bbox": method,
        "suite_bbox": suite, "metric_header": "SR (%)", "metric_bbox": metric,
        "policy_inputs_bbox": inputs, "filtered_dataset_bbox": filtered,
        "cell_region_pdf_points": list(region), "pdf_page": TABLE_PAGE, "trials_per_suite": 500,
    }


def extract_openvla_oft_result(pdf: Path, catalog: dict[str, dict]) -> dict:
    source = pdf.read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    with pdfplumber.open(io.BytesIO(source)) as document:
        if len(document.pages) < TABLE_PAGE:
            raise ValueError(f"Use the OpenVLA-OFT v2 PDF with Table I on PDF page {TABLE_PAGE}.")
        cell = read_table_i(document.pages[TABLE_PAGE - 1])

        def term(text: str, slug: str, evidence: Evidence) -> TermUse:
            iri = ROBOTICS + slug
            return TermUse(text=text, term_iri=iri if iri in catalog else None, evidence=[evidence])

        caption = Evidence(quote=CAPTION, page=TABLE_PAGE)
        tasks = Evidence(quote=LONG_TASKS, page=OFT_PAGES[0])
        batch = ResultBatch(results=[ResultCandidate(
            model=METHOD, metric=cell["metric"], reported_value=cell["text"], unit="percent",
            quantity_kind="absolute", source_kind="table", table_label=cell["table"],
            value_evidence=Evidence(quote=cell["text"], page=TABLE_PAGE),
            context_evidence=[caption, Evidence(quote=INPUTS, page=TABLE_PAGE),
                              Evidence(quote=FILTERED, page=TABLE_PAGE)],
            row_header=Evidence(quote=METHOD, page=TABLE_PAGE),
            column_header=Evidence(quote="Long", page=TABLE_PAGE),
            task=term("Long-horizon manipulation", "tasks/long-horizon-manipulation", tasks),
            benchmark=term("LIBERO", "benchmarks/libero", caption),
            suite=term(SUITE, "benchmarks/libero-long", tasks),
            embodiment=term("Franka Emika Panda", "embodiments/franka-panda",
                            Evidence(quote=PANDA_QUOTE, page=OFT_PAGES[0])),
            trials=cell["trials_per_suite"], trials_status="reported",
            trial_evidence=Evidence(quote=TRIALS, page=TABLE_PAGE),
        )])
        if errors := mapping_errors(batch, catalog):
            raise ValueError("\n".join(errors))

        boxes = {
            cell["text"]: cell["bbox"], METHOD: cell["row_bbox"], "Long": cell["suite_bbox"],
            cell["metric_header"]: cell["metric_bbox"], INPUTS: cell["policy_inputs_bbox"],
            FILTERED: cell["filtered_dataset_bbox"],
        }
        citations = list(evidence_fields(batch))
        citations.append(("results[0].metric_header", Evidence(quote=cell["metric_header"], page=TABLE_PAGE)))
        located = []
        for field, citation in citations:
            box = boxes.get(citation.quote) if citation.page == TABLE_PAGE else None
            if box is None:
                box = one_box(document.pages[citation.page - 1], citation.quote)
            located.append({"field": field, "sha256": digest, "page": citation.page, "quote": citation.quote,
                            "bboxes": [box], "occurrences": 1})

    return {
        "records_preview_version": 1, "focus": "results", "extraction_method": "positioned_pdf_cell",
        "pdf_sha256": digest, "pages": list(OFT_PAGES), "model_requests": 0,
        "records": batch.model_dump(mode="json"), "located_evidence": located, "table_cell": cell,
        "review": candidate_review(batch), "quote_location_check": "passed", "table_position_check": "passed",
        "semantic_support_review": "pending human review", "entity_resolution": "not performed",
        "action_dry_run": False, "ingested": False,
    }


def read_additional_cells(page) -> dict[str, dict]:
    """Read the Spatial, Object, and Goal cells that share the verified Long row."""
    long_cell = read_table_i(page)
    long_header = long_cell["suite_bbox"]
    header_y = (long_header[1] - 2, long_header[3] + 2)
    labels = (*ADDITIONAL_SUITES, "Long", "Average")
    headings = [long_header if label == "Long" else one_box(page, label, y_range=header_y)
                for label in labels]
    centers = [center(box, 0) for box in headings]
    if any(left >= right for left, right in zip(centers, centers[1:])):
        raise ValueError("Table I suite headers are not in their expected left-to-right order.")
    edges = [centers[0] - (centers[1] - centers[0]) / 2]
    edges += [(left + right) / 2 for left, right in zip(centers, centers[1:])]
    _, bottom, _, top = long_cell["cell_region_pdf_points"]
    units = find_quote(page, long_cell["metric_header"])

    cells = {}
    for i, (label, expected) in enumerate(ADDITIONAL_SUITES.items()):
        left, right = edges[i:i + 2]
        heading = headings[i]
        metrics = [box for box in units if left < center(box, 0) < right and top < box[1]
                   and -2 <= center(heading, 1) - center(box, 1) <= 20]
        if len(metrics) != 1:
            raise ValueError(f"Could not identify one percentage metric below the {label} header.")
        cropped = page.within_bbox((left, page.height - top, right, page.height - bottom))
        value = " ".join((cropped.extract_text(x_tolerance=1) or "").split())
        if value != expected:
            raise ValueError(f"The selected Table I {label} cell should read {expected}. Found {value!r}.")
        boxes = [box for box in find_quote(page, value)
                 if left <= box[0] and box[2] <= right and bottom <= box[1] and box[3] <= top]
        if len(boxes) != 1:
            raise ValueError(f"Could not verify one occurrence of {value} in the selected {label} cell.")
        cells[label] = {
            **long_cell, "column": f"LIBERO-{label}", "text": value, "reported_value": value,
            "bbox": boxes[0], "suite_bbox": heading, "metric_bbox": metrics[0],
            "cell_region_pdf_points": [left, bottom, right, top],
        }
    return cells


def preview_openvla_oft_table(project: Path, pdf: Path, catalog: dict[str, dict], *, save: bool) -> int:
    report = extract_openvla_oft_result(pdf, catalog)
    print(f"Paper: {pdf.name} | PDF pages 5, 6 | Table I")
    print("OpenVLA-OFT | LIBERO-Long | filtered demonstrations | additional inputs")
    print(f"Value: {report['table_cell']['text']}% | Trials: {report['table_cell']['trials_per_suite']}")
    print(f"Cell bbox: {report['table_cell']['bbox']}")
    print("Model requests: 0. The preview reads the PDF and ontology locally.")
    if save:
        return save_positioned_preview(project, pdf, report)
    print("PLAN OK. Add --run to save the result preview.")
    return 0
