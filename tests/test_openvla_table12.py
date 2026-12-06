"""Check that Table 12 scores are associated with the correct method and suite."""

import pdfplumber
import pytest
from fpdf import FPDF

from kdbagent import table_results


def write_table_12(pdf, *, spatial_openvla="84.7"):
    """Place rates next to ranks with a second copy of a rate outside the table."""
    pdf.set_font("Helvetica", size=6)
    pdf.text(35, 28, "1500 total trials per statistic")
    pdf.text(35, 60, table_results.CAPTION)
    pdf.text(35, 73, "averaged over three random seeds with 500 trials each")

    def centered(x, y, text):
        pdf.text(x - pdf.get_string_width(text) / 2, y, text)

    for x, suite in zip((200, 275, 350, 425, 500), table_results.SUITES, strict=True):
        centered(x + 21, 98, suite)
        centered(x, 114, "SR (U)")
        centered(x + 42, 114, "Rank (D)")
    scores = (
        [("78.3", "1.1"), ("92.5", "0.7"), ("68.3", "1.2"), ("50.5", "1.3"), ("72.4", "0.7")],
        [("78.9", "1.0"), ("85.7", "0.9"), ("84.6", "0.9"), ("51.1", "1.3"), ("75.1", "0.6")],
        [(spatial_openvla, "0.9"), ("88.4", "0.8"), ("79.2", "1.0"), ("53.7", "1.3"), ("76.5", "0.6")],
    )
    for i, (method, row) in enumerate(zip(table_results.TABLE_12_ROWS, scores, strict=True)):
        y = 132 + 14 * i
        pdf.text(35, y, method)
        for x, (mean, se) in zip((200, 275, 350, 425, 500), row, strict=True):
            centered(x, y, f"{mean} ± {se}%")
            centered(x + 42, y, str(i + 1))
    pdf.text(419, 218, "53.7 ± 1.3%")


@pytest.fixture
def source_pdf(tmp_path, monkeypatch):
    original = table_results.find_quote

    def locate(page, quote):
        return original(page, quote.replace("↑", "U").replace("↓", "D"))

    monkeypatch.setattr(table_results, "find_quote", locate)

    def make(**options):
        path = tmp_path / "table-12.pdf"
        pdf = FPDF(unit="pt", format="letter")
        pdf.add_page()
        write_table_12(pdf, **options)
        pdf.output(str(path))
        return path

    return make


def test_table_12_suite_positions_and_protocol(source_pdf):
    with pdfplumber.open(source_pdf()) as pdf:
        page = pdf.pages[0]
        cells = table_results.read_table_12_suites(page)
        baseline = table_results.read_table_12(page)
        assert table_results.trial_protocol(page)[:3] == (3, 500, 1500)
    assert len(cells) == len({tuple(cell["bbox"]) for cell in cells}) == 12
    amounts = {(cell["model"], cell["column"]): (cell["reported_value"], cell["standard_error_pp"])
               for cell in cells}
    assert amounts[("Diffusion Policy", "LIBERO-Object")] == ("92.5", "0.7")
    assert amounts[("Octo", "LIBERO-Goal")] == ("84.6", "0.9")
    assert amounts[("OpenVLA", "LIBERO-Spatial")] == ("84.7", "0.9")
    assert amounts[("OpenVLA", "LIBERO-Long")] == ("53.7", "1.3")
    assert cells[-1]["bbox"] == baseline["bbox"]
    assert all(cell["column"] != "Average" for cell in cells)


def test_table_12_rejects_the_wrong_printed_value(source_pdf):
    with pdfplumber.open(source_pdf(spatial_openvla="84.6")) as pdf:
        with pytest.raises(ValueError, match="LIBERO-Spatial should read 84.7%"):
            table_results.read_table_12_suites(pdf.pages[0])
