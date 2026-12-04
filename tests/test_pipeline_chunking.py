"""Test artifact routing, coverage, context, and resumable local output."""

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from chunking.__main__ import _document
from chunking.config import ChunkingConfig
from chunking.pipeline import chunk_document
from chunking.schema import DocumentMetadata, occurrence_id
from chunking.tokenizer import ChunkTokenizer
from chunking.validate import validate_chunks


def element(order, kind, text="", *, section="Cold chain", y=None, **fields):
    y = y if y is not None else 20 * order
    return {"order": order, "content_type": kind, "section": section, "text": text,
            "source_location": {"page": 1, "bbox": [20, y, 200, y + 10], "coordinate_system": "top_left_points"},
            **fields}


def cell(row, text, **fields):
    return {"row": row, "column": 1, "row_span": 1, "column_span": 1, "column_header": row == 1,
            "text": text, **fields}


def fixture(elements, fmt="pdf"):
    record = {"document_id": "A-DOC-v01", "family_id": "A-DOC", "study_id": "A", "version": 1,
              "effective_date": "2026-01-01", "effective_until": "2027-01-01", "access_scope": "A/ops",
              "title": "Transport guide", "kind": "protocol", "path": f"A/DOC.{fmt}", "format": fmt,
              "sha256": "a" * 64}
    extracted = {key: record[key] for key in ("document_id", "study_id", "version", "effective_date",
                                              "access_scope", "title")}
    extracted.update(schema_version=1, status="complete", issues=[], pending_visuals=0, document_type=record["kind"],
                     source={key: record[key] for key in ("path", "format", "sha256")}, elements=elements)
    return extracted, record


class PipelineChunkingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = ChunkTokenizer(ChunkingConfig())

    def test_routing_and_resolved_context_preserve_reading_order(self):
        elements = [element(1, "title", "Transport guide"), element(2, "heading", "Cold chain"),
                    element(3, "text", "Inspect the manifest."),
                    element(4, "caption", "Table 1. Dispatch checks", target_order=5),
                    element(5, "table", table={"rows": 2, "columns": 1,
                                               "cells": [cell(1, "Action"), cell(2, "Log handoff [1]")]}),
                    element(6, "footnote", "Record the local clock time.", list_marker="[1]"),
                    element(7, "caption", "Archive temperature plate."),
                    element(8, "text", "Record the seal ID.")]
        extracted, record = fixture(elements)
        result = chunk_document(extracted, record, self.tokenizer, revision_fingerprint="c" * 64)
        self.assertEqual(result["validation"]["errors"], [])
        chunks = result["chunks"]
        self.assertEqual([c["provenance"]["content_type"] for c in chunks], ["text", "table", "caption", "text"])
        self.assertEqual([c["provenance"]["ordinal"] for c in chunks], list(range(4)))
        self.assertEqual(chunks[0]["provenance"]["source_element_orders"], [1, 2, 3])
        self.assertEqual(chunks[0]["text"].count("Cold chain"), 1)
        self.assertEqual(chunks[1]["provenance"]["source_element_orders"], [1, 2, 4, 5, 6])
        self.assertIn("Record the local clock time.", chunks[1]["text"])
        self.assertEqual(chunks[1]["provenance"]["revision_fingerprint"], "c" * 64)
        self.assertEqual(chunks[1]["provenance"]["effective_until"], "2027-01-01")
        self.assertEqual(chunks[2]["provenance"]["primary_element_orders"], [7])

    def test_oversized_visual_preserves_description_and_deduplicates_native_labels(self):
        description = "Origin 104\n\n" + "Store at 2.5 degrees C and record the observed label. " * 200
        info = {"status": "unverified", "model": "gemini-fixture", "text": description,
                "native_text": "Origin 104\nContainer 3"}
        extracted, record = fixture([element(1, "chart", visual=info),
                                     element(2, "image", visual={"status": "skipped", "reason": "No actual image"}),
                                     element(3, "scanned_page", visual={"status": "pending"})])
        result = chunk_document(extracted, record, self.tokenizer)
        self.assertEqual(result["validation"]["errors"], [])
        self.assertEqual([item["status"] for item in result["exclusions"]], ["skipped", "unsupported"])
        self.assertEqual(result["validation"]["coverage"]["native_label"], {"required": 2, "covered": 2})
        self.assertEqual(sum(w["code"] == "unverified_visual" for w in result["validation"]["warnings"]), 1)
        self.assertGreater(len(result["chunks"]), 1)
        joined = ""
        for chunk in result["chunks"]:
            p = chunk["provenance"]
            if p["content_type"] == "chart":
                self.assertEqual(p["visual_verification"], {"status": "unverified", "model": "gemini-fixture"})
                self.assertIn("Unverified visual description", chunk["text"])
                self.assertEqual(p["source_locations"][0]["page"], 1)
                joined += chunk["text"][len(p["embedding_prefix"]):]
        self.assertEqual(joined, description)
        self.assertEqual(sum(c["text"].count("Origin 104") for c in result["chunks"]), 1)

    def test_failed_visual_and_oversized_table_fail_whole_document(self):
        extracted, record = fixture([element(1, "text", "Keep this source."),
                                     element(2, "chart", visual={"status": "truncated"}),
                                     element(3, "table", table={"rows": 1, "columns": 1, "cells": [cell(1, "x " * 2000)]})])
        result = chunk_document(extracted, record, self.tokenizer)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["chunks"], [])
        self.assertEqual({error["code"] for error in result["validation"]["errors"]},
                         {"incomplete_visual", "oversized_table_row"})
        self.assertEqual(result["validation"]["errors"][1]["row"], 1)

    def test_ids_change_with_configuration_but_equal_content_hashes_do_not(self):
        extracted, record = fixture([element(1, "text", "Check each seal.")])
        first = chunk_document(extracted, record, self.tokenizer)
        self.assertEqual(first, chunk_document(extracted, record, self.tokenizer))
        changed = ChunkTokenizer(replace(self.tokenizer.config, target_tokens=760))
        second = chunk_document(extracted, record, changed)
        [a], [b] = first["chunks"], second["chunks"]
        self.assertNotEqual(a["occurrence_id"], b["occurrence_id"])
        self.assertEqual(a["content_sha256"], b["content_sha256"])

    def test_long_heading_remains_available_and_overlap_validates(self):
        heading = "Transport " * 1200
        narrative = "Record the temperature of the kit. " * 400
        extracted, record = fixture([element(1, "heading", heading, section=heading),
                                     element(2, "text", narrative, section=heading)])
        result = chunk_document(extracted, record, self.tokenizer)
        self.assertEqual(result["validation"]["errors"], [])
        headings = [c["text"] for c in result["chunks"] if c["provenance"]["content_type"] == "heading"]
        self.assertEqual("".join(headings), heading)
        narrative_chunks = [c for c in result["chunks"] if c["provenance"]["content_type"] == "text"]
        self.assertGreater(len(narrative_chunks), 1)
        self.assertTrue(any(c["provenance"]["overlap_chars"] for c in narrative_chunks))

    def test_validator_reports_dropped_text_and_invalid_excel_ranges(self):
        worksheet = {"sheet": "Budget", "range": "C5:C6"}
        grid = {"rows": 2, "columns": 1, "cells": [cell(1, "Cost", cell="C5"), cell(2, "12", cell="C6")]}
        extracted, record = fixture([element(1, "table", table=grid), element(2, "text", "Approved.")], "xlsx")
        extracted["elements"][0]["source_location"] = worksheet
        extracted["elements"][1]["source_location"] = {"sheet": "Budget", "cell": "C7"}
        result = chunk_document(extracted, record, self.tokenizer)
        self.assertEqual(result["validation"]["errors"], [])
        altered = deepcopy(result)
        altered["chunks"][0]["provenance"]["worksheet_ranges"]["rows"] = "C5:C7"
        altered["chunks"].pop()
        document = DocumentMetadata.from_extraction(extracted, record)
        messages = [issue["message"] for issue in validate_chunks(altered, extracted, document, self.tokenizer)["errors"]]
        self.assertIn("Invalid worksheet chunk ranges", messages)
        self.assertIn("Source narrative span missing", messages)

    def test_validator_rejects_reordered_chunks_even_after_reassigning_ids(self):
        cells = [cell(1, "Release")] + [cell(row, "Check signed handoff. " * 15) for row in range(2, 32)]
        extracted, record = fixture([
            element(1, "text", "Verify each seal. " * 300),
            element(2, "table", table={"rows": len(cells), "columns": 1, "cells": cells}),
            element(3, "chart", visual={"status": "unverified", "model": "fixture", "text": "Record the value. " * 300}),
        ])
        tokenizer = ChunkTokenizer(replace(self.tokenizer.config, overlap_tokens=0))
        result = chunk_document(extracted, record, tokenizer)
        self.assertEqual(result["validation"]["errors"], [])
        document = DocumentMetadata.from_extraction(extracted, record)
        for kind, message in (("text", "Narrative source spans do not advance"),
                              ("table", "Original table row groups are out of order"),
                              ("chart", "Artifact source spans are out of order")):
            with self.subTest(kind=kind):
                altered = deepcopy(result)
                chunks = altered["chunks"]
                indices = [i for i, chunk in enumerate(chunks) if chunk["provenance"]["content_type"] == kind]
                left, right = indices[:2]
                chunks[left], chunks[right] = chunks[right], chunks[left]
                for index in (left, right):
                    chunk = chunks[index]
                    p = chunk["provenance"]
                    p["ordinal"] = index
                    chunk["occurrence_id"] = occurrence_id(document, tokenizer.config.fingerprint,
                                                           p["source_locations"], p.get("table_rows"), index)
                errors = validate_chunks(altered, extracted, document, tokenizer)["errors"]
                self.assertTrue(any(message in issue["message"] for issue in errors), errors)

    def test_resume_and_validate_guard_atomic_output(self):
        extracted, record = fixture([element(1, "text", "Inspect each specimen.")])
        with TemporaryDirectory() as directory:
            source = Path(directory, "source.json")
            target = Path(directory, "chunks.json")
            source.write_text(json.dumps(extracted), encoding="utf-8")
            def run(validate=False, overwrite=False):
                return _document(record, self.tokenizer, source, target, validate_only=validate, overwrite=overwrite)[0]
            self.assertEqual(run(), "processed")
            before = target.read_bytes(), target.stat().st_mtime_ns
            self.assertEqual(run(), "reused")
            self.assertEqual(run(validate=True), "validated")
            self.assertEqual((target.read_bytes(), target.stat().st_mtime_ns), before)
            extracted["elements"][0]["text"] = "Track each shipment."
            source.write_text(json.dumps(extracted), encoding="utf-8")
            self.assertEqual(run(validate=True), "failed")
            self.assertEqual(run(), "processed")
            self.assertEqual(run(overwrite=True), "processed")
            complete = target.read_bytes()
            extracted["elements"].append(element(2, "image", visual={"status": "failed"}))
            source.write_text(json.dumps(extracted), encoding="utf-8")
            self.assertEqual(run(), "failed")
            self.assertEqual(target.read_bytes(), complete)
