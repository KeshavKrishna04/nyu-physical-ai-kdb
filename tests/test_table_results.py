"""Check that adjacent and repeated values are distinguished by PDF position."""

import pdfplumber
import pytest
from fpdf import FPDF

from kdbagent.table_results import cell_text


def test_cell_evidence_uses_the_selected_occurrence(tmp_path):
    source = tmp_path / "table.pdf"
    pdf = FPDF(unit="pt", format=(300, 200))
    pdf.add_page()
    pdf.set_font("Helvetica", size=10)
    pdf.text(30, 50, "53.7 ± 1.3%")
    pdf.text(150, 50, "62.3 ± 2.5%")
    pdf.text(150, 85, "53.7 ± 1.3%")
    pdf.text(235, 85, "1")
    pdf.output(str(source))

    with pdfplumber.open(source) as document:
        page = document.pages[0]
        text, mean, error, bbox = cell_text(page, (145, 110, 220, 130))
        assert (text, mean, error) == ("53.7 ± 1.3%", "53.7", "1.3")
        assert 145 < bbox[0] < bbox[2] < 220 and 110 < bbox[1] < bbox[3] < 130
        with pytest.raises(ValueError, match="one percentage and standard error"):
            cell_text(page, (145, 110, 245, 130))
