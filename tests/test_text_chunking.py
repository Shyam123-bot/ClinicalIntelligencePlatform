"""Exercise section-aware text chunking against the cached BGE-M3 tokenizer."""

from dataclasses import replace
import unittest

from chunking.config import ChunkingConfig
from chunking.schema import DocumentMetadata
from chunking.text import chunk_text
from chunking.tokenizer import ChunkTokenizer


def element(order, text="", *, section="Transport", kind="text"):
    return {"order": order, "section": section, "content_type": kind, "text": text,
            "source_location": {"authored_page": 1, "block": order}}


def body(chunk):
    section = chunk.provenance["section"]
    return chunk.text[len(section) + 2:] if section else chunk.text


def new_text(chunk):
    return body(chunk)[chunk.provenance["overlap_chars"]:]


class TextChunkingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = ChunkingConfig()
        cls.tokenizer = ChunkTokenizer(cls.config)
        record = {"study_id": "OPS-A", "family_id": "OPS-A-OSD", "document_id": "OPS-A-OSD-v01",
                  "version": 1, "effective_date": "2026-01-01", "access_scope": "OPS-A/operations",
                  "kind": "osd", "path": "OPS-A/osds/example.docx", "format": "docx", "sha256": "a" * 64}
        bundle = {**record, "document_type": record["kind"],
                  "source": {key: record[key] for key in ("path", "format", "sha256")}}
        cls.document = DocumentMetadata.from_extraction(bundle, record)

    def chunk(self, elements, tokenizer=None):
        return chunk_text(self.document, tokenizer or self.tokenizer, elements)

    def assert_coverage(self, elements, chunks):
        self.assertEqual("".join(map(new_text, chunks)), "\n\n".join(e["text"] for e in elements))
        for chunk in chunks:
            count = self.tokenizer.count(chunk.text, add_special_tokens=True)
            self.assertEqual(count, chunk.provenance["token_count"])
            self.assertLessEqual(count, self.config.max_tokens)

    def test_short_paragraphs_include_list_items_and_existing_section_heading(self):
        elements = [element(2, "Site 104 packs the specimens."),
                    element(3, "Record the seal ID.", kind="list_item")]
        [chunk] = self.chunk(elements)
        self.assertEqual(chunk.text, "Transport\n\nSite 104 packs the specimens.\n\nRecord the seal ID.")
        self.assertEqual(chunk.provenance["source_element_orders"], [2, 3])
        self.assert_coverage(elements, [chunk])

    def test_section_changes_and_intervening_artifacts_reset_overlap(self):
        elements = [element(1, "Before the table."), element(2, kind="table"),
                    element(3, "After the table."), element(4, kind="chart"),
                    element(5, "After the chart."), element(6, "Different section.", section="Receipt"),
                    element(7, kind="heading", section="Receipt"), element(8, "Repeated heading.", section="Receipt"),
                    element(9, "Unsectioned.", section=None)]
        chunks = self.chunk(elements)
        self.assertEqual([chunk.provenance["source_element_orders"] for chunk in chunks],
                         [[1], [3], [5], [6], [8], [9]])
        self.assertEqual([chunk.provenance["overlap_chars"] for chunk in chunks], [0] * 6)
        self.assertEqual(chunks[-1].text, "Unsectioned.")

    def test_long_section_preserves_whole_paragraphs_and_overlap_provenance(self):
        elements = [element(order, f"Site {order}. " + "Specimen received and logged. " * 45)
                    for order in range(1, 6)]
        chunks = self.chunk(elements)
        self.assertGreater(len(chunks), 1)
        self.assert_coverage(elements, chunks)
        self.assertEqual(chunks, self.chunk(iter(elements)))
        for previous, chunk in zip(chunks, chunks[1:]):
            overlap = chunk.provenance["overlap_chars"]
            self.assertGreater(overlap, 0)
            tail = body(previous)
            offsets = self.tokenizer.token_offsets(tail)
            self.assertEqual(body(chunk)[:overlap], tail[offsets[-self.config.overlap_tokens][0]:])
            self.assertEqual(chunk.provenance["source_element_orders"][0],
                             previous.provenance["source_element_orders"][-1])
            self.assertEqual(chunk.provenance["source_locations"][0]["block"],
                             previous.provenance["source_element_orders"][-1])
            for span in chunk.provenance["source_text_spans"]:
                text = elements[span["element_order"] - 1]["text"]
                self.assertIn(text[span["start"]:span["end"]], body(chunk))
        boundaries = {0}
        for item in elements:
            boundaries.add(max(boundaries) + len(item["text"]) + 2)
        boundaries.add(max(boundaries) - 2)
        cursor = 0
        for chunk in chunks:
            cursor += len(new_text(chunk))
            self.assertIn(cursor, boundaries)

    def test_complete_paragraph_can_exceed_target(self):
        paragraph = "Specimen received and logged. " * 120
        [chunk] = self.chunk([element(1, paragraph)])
        self.assertGreater(chunk.provenance["token_count"], self.config.target_tokens)
        self.assertLessEqual(chunk.provenance["token_count"], self.config.max_tokens)
        self.assertEqual(body(chunk), paragraph)

    def test_oversized_paragraph_splits_on_sentences(self):
        sentence = "Dr. Rao recorded 2.5 mg/L and " + "checked the specimen " * 90 + "once. "
        items = [element(1, sentence * 5)]
        chunks = self.chunk(items)
        self.assertGreater(len(chunks), 1)
        self.assert_coverage(items, chunks)
        for chunk in chunks:
            fresh = new_text(chunk)
            self.assertEqual(fresh, sentence * (len(fresh) // len(sentence)))
            self.assertEqual(chunk.provenance["source_element_orders"], [1])

    def test_oversized_sentence_falls_back_to_offsets_without_normalizing_unicode(self):
        text = "  Store at \u2264 2.5 \u00b0C\twith \u00b5g/mL recorded\u00a0and \u4fdd\u5b58 labels " * 180 + "safely."
        items = [element(1, text)]
        chunks = self.chunk(items)
        self.assertGreater(len(chunks), 2)
        self.assert_coverage(items, chunks)
        for chunk in chunks:
            [span] = chunk.provenance["source_text_spans"]
            self.assertEqual(body(chunk), text[span["start"]:span["end"]])

    def test_overlap_shrinks_when_required_by_the_hard_limit(self):
        tokenizer = ChunkTokenizer(replace(self.config, target_tokens=20, max_tokens=28, overlap_tokens=8))
        items = [element(1, "Reference. "), element(2, " ".join(["hello"] * 12))]
        chunks = self.chunk(items, tokenizer)
        self.assertEqual(len(chunks), 2)
        self.assertEqual("".join(map(new_text, chunks)), "\n\n".join(e["text"] for e in items))
        self.assertLess(chunks[1].provenance["overlap_chars"], len(body(chunks[0])))
        self.assertTrue(all(tokenizer.validate_input(chunk.text) <= 28 for chunk in chunks))
        [with_long_heading] = self.chunk([element(1, "Specimen.", section="hello " * 40)], tokenizer)
        self.assertEqual(with_long_heading.text, "Specimen.")
