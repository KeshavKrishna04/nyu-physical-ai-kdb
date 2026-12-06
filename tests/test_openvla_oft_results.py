"""Regressions for the repeated 94.5 cells and their PDF evidence."""

from copy import deepcopy
from pathlib import Path

import pdfplumber
import pytest
from fpdf import FPDF

from kdbagent import oft_table, result_writer


def write_pdf(path: Path, long_rate: str) -> None:
    pdf = FPDF(unit="pt", format="letter")
    pdf.set_font("Helvetica", size=9)
    for _ in range(5):
        pdf.add_page()
    pdf.text(36, 40, oft_table.PANDA_QUOTE)
    pdf.text(36, 58, oft_table.LONG_TASKS)
    pdf.add_page()
    pdf.text(36, 40, f"TABLE I: {oft_table.CAPTION}")
    pdf.text(36, 55, f"Rates are {oft_table.TRIALS}.")
    for origin, inputs, dataset, long, average in (
        (85, "third-person image, language instruction", oft_table.FILTERED, "90.7", "95.3"),
        (155, oft_table.INPUTS, oft_table.UNFILTERED, "93.2", "94.5"),
        (225, oft_table.INPUTS, oft_table.FILTERED, long_rate, "97.1"),
    ):
        pdf.text(36, origin, inputs)
        pdf.text(36, origin + 13, dataset)
        spatial, obj, goal = ("97.6", "98.4", "97.9") if origin == 225 else ("95.2", "94.2", "95.2")
        for x, label, score in zip((315, 352, 390, 430, 495), ("Spatial", "Object", "Goal", "Long", "Average"),
                                   (spatial, obj, goal, long, average), strict=True):
            pdf.text(x, origin + 27, label)
            pdf.text(x, origin + 38, "SR (%)")
            pdf.text(x, origin + 51, score)
        pdf.text(36, origin + 51, "OpenVLA-OFT (OpenVLA (fine-tuned) + PD&AC, Cont-L1) (ours)")
    pdf.text(430, 315, "94.5")
    pdf.output(str(path))


def terms() -> dict[str, dict]:
    return {oft_table.ROBOTICS + slug: {"kind": slug.split("/")[0], "families": ["robotics"]}
            for slug in ("tasks/long-horizon-manipulation", "benchmarks/libero", "benchmarks/libero-long",
                         "embodiments/franka-panda")}


def test_picks_long_cell_in_filtered_additional_input_group(tmp_path):
    path = tmp_path / oft_table.OFT_PDF
    write_pdf(path, "94.5")
    report = oft_table.extract_openvla_oft_result(path, terms())
    cell = report["table_cell"]
    row = report["records"]["results"][0]
    assert (cell["text"], cell["column"], row["trials"]) == ("94.5", "LIBERO-Long", 500)
    assert cell["pdf_page"] == 6
    assert 429 < cell["bbox"][0] < 460
    assert 510 < cell["bbox"][1] < 535
    assert {item["page"] for item in report["located_evidence"]} == {5, 6}
    assert report["review"][0]["missing_or_deferred"] == []

    forged = deepcopy(report)
    forged["table_cell"]["bbox"][0] += 1
    with pytest.raises(ValueError, match="differ from the PDF"):
        result_writer.verify_preview(forged, report)


def test_keeps_other_occurrences_out_when_selected_cell_changes(tmp_path):
    path = tmp_path / oft_table.OFT_PDF
    write_pdf(path, "93.2")
    with pdfplumber.open(path) as document:
        with pytest.raises(ValueError, match="selected Table I Long cell"):
            oft_table.read_table_i(document.pages[5])


def test_additional_suite_cells_stay_in_the_verified_row(tmp_path):
    path = tmp_path / oft_table.OFT_PDF
    write_pdf(path, "94.5")
    with pdfplumber.open(path) as document:
        page = document.pages[5]
        original = oft_table.read_table_i(page)
        cells = oft_table.read_additional_cells(page)
    assert {name: cell["text"] for name, cell in cells.items()} == {
        "Spatial": "97.6", "Object": "98.4", "Goal": "97.9",
    }
    assert all(cell["row_bbox"] == original["row_bbox"] for cell in cells.values())
    assert all(cell["bbox"][2] < original["bbox"][0] for cell in cells.values())
    assert len({tuple(cell["bbox"]) for cell in cells.values()}) == 3
