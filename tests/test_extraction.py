"""Check representative source locations and structure without model downloads."""

import json
from pathlib import Path
import unittest

import fitz

from extraction.office import spreadsheet, word
from extraction.pdf import recover_table, visual_regions


ROOT = Path("data/documents")
DOCS = {d["document_id"]: d for d in json.loads((ROOT / "manifest.json").read_bytes())["documents"]}


class ExtractionTests(unittest.TestCase):
    def test_word_preserves_order_and_page(self):
        source = ROOT / DOCS["OPS-A-INC-20261122-v01"]["path"]
        elements = list(word(source, []))
        self.assertEqual(sorted(e["source_location"]["block"] for e in elements),
                         [e["source_location"]["block"] for e in elements])
        self.assertTrue(any(e["content_type"] == "table" for e in elements))
        self.assertTrue(any(e["source_location"]["authored_page"] == 2 and "eight" in e.get("text", "")
                            for e in elements))

    def test_excel_keeps_merged_headers_and_cached_formula(self):
        source = ROOT / DOCS["OPS-A-SPR-20261122-v01"]["path"]
        elements = list(spreadsheet(source))
        table = next(e["table"] for e in elements if e["content_type"] == "table" and e["section"] == "Site KPIs")
        self.assertTrue(any(c["column_span"] > 1 and c["column_header"] for c in table["cells"]))
        self.assertTrue(any(c.get("formula") and isinstance(c["value"], (int, float)) for c in table["cells"]))
        self.assertTrue(any(c["value"] == 48.997 for c in table["cells"]))

    def test_pdf_routes_chart_workflow_and_embedded_images(self):
        record = DOCS["OPS-A-LPR-20261122-v01"]
        with fitz.open(ROOT / record["path"]) as pdf:
            self.assertEqual({"chart", "diagram", "image"}, {kind for _, kind in visual_regions(pdf[-2], record)})
            self.assertEqual(["chart"], [kind for _, kind in visual_regions(pdf[-1], record)])

    def test_pdf_recovers_table_that_docling_called_a_picture(self):
        record = DOCS["OPS-A-LAB-v03"]
        with fitz.open(ROOT / record["path"]) as pdf:
            table = recover_table(pdf[6], fitz.Rect(46.93, 246.05, 564.55, 361.64))
        self.assertEqual(5, table["rows"])
        self.assertTrue(any(c["text"] == "Serum separator" for c in table["cells"]))

    def test_courier_pdfs_have_selectable_text(self):
        record = DOCS["OPS-A-CUR-20260331-v01"]
        self.assertTrue(all(not d["scan"] for d in DOCS.values()))
        with fitz.open(ROOT / record["path"]) as pdf:
            self.assertEqual(record["page_count"], len(pdf))
            self.assertTrue(all(record["document_id"] in page.get_text() for page in pdf))
