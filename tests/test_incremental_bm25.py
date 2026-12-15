"""Check stable sparse IDs and frozen length normalization."""

import json
import unittest

from indexing.bm25 import BM25
from indexing.incremental_bm25 import FrozenVocabulary


class FrozenVocabularyTests(unittest.TestCase):
    def test_extension_preserves_old_vectors_and_roundtrips(self):
        initial = BM25.fit(["specimen specimen 5 mg", "courier delay"])
        frozen = FrozenVocabulary.from_snapshot(initial)
        expanded = frozen.extend(["aspirin specimen", "amoxicillin courier"])
        self.assertEqual(expanded.terms[:len(frozen.terms)], frozen.terms)
        self.assertEqual(expanded.terms[len(frozen.terms):], ("amoxicillin", "aspirin"))
        self.assertEqual(expanded.document_vector("specimen specimen 5 mg"),
                         initial.document_vector("specimen specimen 5 mg"))
        self.assertEqual(FrozenVocabulary.from_metadata(json.loads(json.dumps(expanded.metadata()))), expanded)
        self.assertEqual(expanded.extend(["aspirin"]), expanded)

    def test_unknown_terms_rejected_and_bad_metadata_rejected(self):
        frozen = FrozenVocabulary.from_snapshot(BM25.fit(["specimen"]))
        with self.assertRaisesRegex(ValueError, "Vocabulary"):
            frozen.document_vector("specimen aspirin")
        with self.assertRaises(ValueError):
            FrozenVocabulary(("duplicate", "duplicate"), 1.0, 1.2, 0.75)
        with self.assertRaises(ValueError):
            FrozenVocabulary(("specimen",), 0, 1.2, 0.75)
