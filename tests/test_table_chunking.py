"""Exercise table chunking with the three saved extraction schemas."""

from dataclasses import replace
import unittest

from chunking.config import ChunkingConfig
from chunking.schema import DocumentMetadata
from chunking.table import OversizedTableRow, chunk_table
from chunking.tokenizer import ChunkTokenizer


LOCATIONS = {
    "pdf": {"page": 4, "bbox": [30, 60, 530, 710], "coordinate_system": "top_left_points"},
    "docx": {"authored_page": 2, "block": 10},
    "xlsx": {"sheet": "Budget", "range": "C4:D6"},
}


def cell(row, column, text=None, **fields):
    return {"row": row, "column": column, "row_span": 1, "column_span": 1,
            "column_header": False, **({"text": text} if text is not None else {}), **fields}


def table(rows, columns, cells, fmt="pdf", **fields):
    return {"order": 10, "content_type": "table", "section": "Operations",
            "source_location": LOCATIONS[fmt], "table": {"rows": rows, "columns": columns, "cells": cells, **fields}}


class TableChunkingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = ChunkingConfig()
        cls.tokenizer = ChunkTokenizer(cls.config)

    def chunk(self, element, fmt="pdf", *, tokenizer=None, ordinal=0):
        document = DocumentMetadata("OPS-A-DOC-v01", "OPS-A-DOC", "OPS-A", 1, "a" * 64, "2026-01-01",
                                    "OPS-A/operations", {"format": fmt, "path": f"OPS-A/file.{fmt}", "sha256": "b" * 64})
        return chunk_table(document, tokenizer or self.tokenizer, element, ordinal=ordinal)

    def test_small_pdf_table_preserves_source_and_escapes_delimiters(self):
        cells = [cell(1, 1, "Specimen", column_header=True), cell(1, 2, "Range (mg/L)", column_header=True),
                 cell(2, 1, "Type A | Type B"), cell(2, 2, "x < 2.5\nReview")]
        continuation = {**LOCATIONS["pdf"], "page": 3}
        element = table(2, 2, cells, continued_from=continuation)
        [chunk] = self.chunk(element, ordinal=5)
        self.assertEqual(chunk.text, "Operations\n\n| **Specimen** | **Range (mg/L)** |\n| --- | --- |\n"
                                     "| Type A \\| Type B | x &lt; 2.5<br>Review |")
        self.assertEqual(chunk.provenance["table_rows"], [1, 2])
        self.assertEqual(chunk.provenance["table_header_rows"], [1])
        self.assertEqual(chunk.provenance["table_cells"], cells)
        self.assertEqual(chunk.provenance["source_locations"], [{"element_order": 10, **LOCATIONS["pdf"]}])
        self.assertEqual(chunk.provenance["table_continued_from"], continuation)
        self.assertEqual(chunk.provenance["ordinal"], 5)

    def test_large_table_covers_every_row_once_and_repeats_only_headers(self):
        header = [cell(1, 1, "Site", column_header=True), cell(1, 2, "Status", column_header=True)]
        body = [c for row in range(2, 142) for c in
                (cell(row, 1, f"Site {row:03d}"), cell(row, 2, "Courier received the assigned specimen and signed."))]
        element = table(141, 2, header + body)
        chunks = self.chunk(element)
        self.assertGreater(len(chunks), 2)
        self.assertEqual(chunks, self.chunk(table(141, 2, list(reversed(header + body)))))
        covered, actual_cells = [], []
        for chunk in chunks:
            first, last = chunk.provenance["table_rows"]
            covered.extend(range(first, last + 1))
            actual_cells.extend(c for c in chunk.provenance["table_cells"] if c["row"] != 1)
            self.assertTrue(chunk.text.startswith("Operations\n\n| **Site** | **Status** |"))
            self.assertEqual(chunk.provenance["table_header_rows"], [1])
            self.assertEqual(chunk.provenance["token_count"], self.tokenizer.validate_input(chunk.text))
            self.assertEqual(len(chunk.text.splitlines()), 4 + last - first + 1)
        self.assertEqual(covered, list(range(2, 142)))
        self.assertEqual(actual_cells, body)
        self.assertTrue(all(abs(c.provenance["token_count"] - 768) < 40 for c in chunks[:-1]))

    def test_word_merge_carries_its_label_to_the_next_chunk(self):
        tokenizer = ChunkTokenizer(replace(self.config, target_tokens=45, max_tokens=64, overlap_tokens=0))
        label = cell(2, 1, "Cold chain", row_span=8)
        cells = [cell(1, 1, "Process", column_header=True), cell(1, 2, "Action", column_header=True), label]
        cells.extend(cell(row, 2, f"Check {row} and record the result.") for row in range(2, 10))
        chunks = self.chunk(table(9, 2, cells, "docx"), "docx", tokenizer=tokenizer)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertIn("| Cold chain | Check", chunk.text)
            self.assertIn(label, chunk.provenance["table_cells"])
            self.assertEqual(chunk.provenance["source_locations"], [{"element_order": 10, **LOCATIONS["docx"]}])

    def test_multilevel_headers_repeat_in_source_order(self):
        tokenizer = ChunkTokenizer(replace(self.config, target_tokens=64, max_tokens=84, overlap_tokens=0))
        header = [cell(1, 1, "Site", column_header=True, row_span=2),
                  cell(1, 2, "Permitted band (C)", column_header=True, column_span=2),
                  cell(2, 2, "Minimum", column_header=True), cell(2, 3, "Maximum", column_header=True)]
        cells = header + [c for row in range(3, 14) for c in
                          (cell(row, 1, f"Site {row}"), cell(row, 2, "2.0"), cell(row, 3, "8.0"))]
        chunks = self.chunk(table(13, 3, cells), tokenizer=tokenizer)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertEqual(chunk.provenance["table_header_rows"], [1, 2])
            self.assertEqual(chunk.provenance["table_cells"][:4], header)
            self.assertEqual(chunk.text.splitlines()[2:5],
                             ["| **Site** | **Permitted band (C)** | **Permitted band (C)** |",
                              "| --- | --- | --- |", "| **Site** | **Minimum** | **Maximum** |"])

    def test_missing_headers_and_cells_remain_blank(self):
        cells = [cell(1, 1, "Unlabelled"), cell(2, 2, "2.0")]
        [chunk] = self.chunk(table(2, 2, cells))
        self.assertEqual(chunk.text.splitlines()[2:], ["|  |  |", "| --- | --- |", "| Unlabelled |  |", "|  | 2.0 |"])
        self.assertEqual(chunk.provenance["table_header_rows"], [])
        self.assertEqual(chunk.provenance["table_cells"], cells)

    def test_excel_keeps_cached_values_formulas_formats_and_group_ranges(self):
        tokenizer = ChunkTokenizer(replace(self.config, target_tokens=60, max_tokens=85, overlap_tokens=0))
        cells = [cell(1, 1, value="Rate (USD)", cell="C4", number_format="General", column_header=True),
                 cell(1, 2, value="Quantity", cell="D4", number_format="General", column_header=True),
                 cell(2, 1, value=0, cell="C5", number_format='"$"#,##0.00', formula="=SUM(D5:D6)"),
                 cell(2, 2, value=0, cell="D5", number_format="0.00"),
                 cell(3, 1, value=None, cell="C6", number_format='"$"#,##0.00', formula="=D6*2"),
                 cell(3, 2, value=4, cell="D6", number_format="0.00", comment="Check saved units before approval.")]
        first, second = self.chunk(table(3, 2, cells, "xlsx"), "xlsx", tokenizer=tokenizer)
        self.assertIn('0<br>Formula: =SUM(D5:D6)<br>Format: "$"#,##0.00', first.text)
        self.assertIn("Formula: =D6\\*2", second.text)
        self.assertIn("Note: Check saved units before approval.", second.text)
        self.assertIn(cells[-2], second.provenance["table_cells"])
        self.assertEqual(first.provenance["worksheet_ranges"], {"rows": "C5:D5", "headers": ["C4:D4"]})
        self.assertEqual(second.provenance["worksheet_ranges"], {"rows": "C6:D6", "headers": ["C4:D4"]})

    def test_oversized_row_reports_its_number_and_full_context_count(self):
        cells = [cell(1, 1, "Instructions", column_header=True), cell(2, 1, "Normal."),
                 cell(3, 1, "Record and reconcile each specimen. " * 200)]
        with self.assertRaises(OversizedTableRow) as caught:
            self.chunk(table(3, 1, cells))
        error = caught.exception
        self.assertEqual((error.element_order, error.row, error.max_tokens), (10, 3, 1024))
        expected = f"Operations\n\n| **Instructions** |\n| --- |\n| {cells[2]['text']} |"
        self.assertEqual(error.token_count, self.tokenizer.count(expected, add_special_tokens=True))
        self.assertGreater(error.token_count, error.max_tokens)

    def test_overlapping_cells_are_reported_instead_of_overwriting_content(self):
        cells = [cell(1, 1, "Merged", column_span=2), cell(1, 2, "Conflicting cell")]
        with self.assertRaisesRegex(ValueError, "Overlapping extracted cells at row 1, column 2"):
            self.chunk(table(1, 2, cells))
