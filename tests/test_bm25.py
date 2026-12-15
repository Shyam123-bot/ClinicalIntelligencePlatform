"""Exercise the BM25 math, saved-chunk scope and optional live Qdrant scoring."""

from collections import Counter
from contextlib import closing
from dataclasses import replace
from hashlib import sha256
import json
from math import log
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from uuid import uuid4

from chunking.saved import iter_validated_plans
from indexing.bm25 import BM25, tokenize
from indexing.sparse import Candidate, build_snapshot, candidate_plans


CHUNKS = Path("data/chunks")
SAMPLE_IDS = {"OPS-A-CUR-20260331-v01", "OPS-A-OSD-v04", "OPS-A-BUD-v03"}
HANDWRITTEN = ("aspirin aspirin 5 mg", "aspirin", "metformin 10 mg")


def sample_plans():
    return list(iter_validated_plans(CHUNKS, SAMPLE_IDS))


def sample_text(plan):
    kind = "table" if plan["document"]["source"]["format"] == "xlsx" else "text"
    return next(chunk["text"] for chunk in plan["chunks"] if chunk["provenance"]["content_type"] == kind)


def fixture_candidates(plans):
    candidates = {}
    for job_id, plan in enumerate(plans, 1):
        doc = plan["document"]
        pieces = [f"{i}:{chunk['occurrence_id']}:{chunk['content_sha256']}" for i, chunk in enumerate(plan["chunks"])]
        candidates[doc["document_id"]] = Candidate(
            document_id=doc["document_id"], study_id=doc["study_id"], family_id=doc["family_id"],
            version_id=job_id, job_id=job_id, revision_fingerprint=doc["revision_fingerprint"],
            profile_sha256="f" * 64, saved_plan_sha256=plan["output_sha256"], occurrence_count=len(pieces),
            occurrence_digest=sha256(",".join(pieces).encode()).hexdigest())
    return candidates


class BM25Tests(unittest.TestCase):
    def setUp(self):
        self.model = BM25.fit(HANDWRITTEN)

    def test_clinical_ids_drugs_and_units(self):
        self.assertEqual(tokenize("OPS‑A‑PRO‑v03 NCT01234567 CT_104 SARS-CoV-2 5-FU N-acetylcysteine SpO₂ CD4+ HbA1c"),
                         ["ops-a-pro-v03", "nct01234567", "ct_104", "sars-cov-2", "5-fu", "n-acetylcysteine",
                          "spo2", "cd4+", "hba1c"])
        self.assertEqual(tokenize("2.5mg/kg −80°C 0.5 µg/mL 1,250mg/dL 92% -7. ABC-123.01"),
                         ["2.5", "mg/kg", "-80", "°c", "0.5", "μg/ml", "1,250", "mg/dl", "92", "%", "-7", "abc-123.01"])
        self.assertEqual(tokenize("2.5 mg/kg −80 °C 92 %"), tokenize("2.5mg/kg -80°C 92%"))

    def test_term_frequencies_document_frequency_and_sorted_ids(self):
        self.assertEqual(Counter(tokenize(HANDWRITTEN[0])), {"aspirin": 2, "5": 1, "mg": 1})
        self.assertEqual(self.model.vocabulary, {"10": 0, "5": 1, "aspirin": 2, "metformin": 3, "mg": 4})
        self.assertEqual(self.model.document_frequency, {"10": 1, "5": 1, "aspirin": 2, "metformin": 1, "mg": 2})
        self.assertAlmostEqual(self.model.average_length, 8 / 3)

    def test_manual_tf_saturation_and_length_normalization(self):
        vector = self.model.document_vector(HANDWRITTEN[0])
        self.assertEqual(vector["indices"], [1, 2, 4])
        self.assertAlmostEqual(vector["values"][0], 2.2 / 2.65)
        self.assertAlmostEqual(vector["values"][1], 4.4 / 3.65)
        self.assertAlmostEqual(vector["values"][2], 2.2 / 2.65)
        self.assertGreater(self.model.document_vector("aspirin")["values"][0], vector["values"][1])

    def test_empty_text_repeated_query_and_unknown_terms(self):
        empty = {"indices": [], "values": []}
        self.assertEqual(self.model.document_vector(" --- "), empty)
        self.assertEqual(BM25.fit([""]).average_length, 0)
        self.assertEqual(self.model.query_vector("physostigmine"), empty)
        self.assertEqual(self.model.query_vector(""), empty)
        self.assertEqual(self.model.query_vector("ASPIRIN aspirin unknown mg"), {"indices": [2, 4], "values": [1.0, 1.0]})
        with self.assertRaisesRegex(ValueError, "outside"):
            self.model.document_vector("aspirin unknown")

    def test_metadata_roundtrip_and_order_independence(self):
        saved = json.loads(json.dumps(self.model.metadata()))
        self.assertEqual(BM25.from_metadata(saved).metadata(), self.model.metadata())
        self.assertEqual(BM25.fit(reversed(HANDWRITTEN)).metadata(), self.model.metadata())
        self.assertEqual(BM25.from_metadata(saved).query_vector("ASPIRIN mg"), self.model.query_vector("aspirin mg"))
        with self.assertRaises(ValueError):
            BM25.fit(HANDWRITTEN, k1=0)
        with self.assertRaises(ValueError):
            BM25.fit(HANDWRITTEN, b=1.01)

    def test_registered_occurrence_digest_guards_corpus(self):
        candidates = fixture_candidates(sample_plans())
        key = next(iter(candidates))
        candidates[key] = replace(candidates[key], occurrence_digest="0" * 64)
        with self.assertRaisesRegex(ValueError, "differ from registry candidate"):
            list(candidate_plans(CHUNKS, candidates))

    def test_pdf_word_excel_rebuild_determinism(self):
        candidates = fixture_candidates(sample_plans())
        with TemporaryDirectory() as directory:
            first, second = (Path(directory) / name for name in ("first", "second"))
            report = build_snapshot(CHUNKS, first, candidates)
            build_snapshot(CHUNKS, second, dict(reversed(list(candidates.items()))))
            self.assertEqual(set(report["occurrences_by_format"]), {"pdf", "docx", "xlsx"})
            for name in ("corpus.json", "vectors.jsonl"):
                self.assertEqual((first / name).read_bytes(), (second / name).read_bytes())


@unittest.skipUnless(os.getenv("INDEXING_TEST_CLOUD") == "1", "Requires the disposable Qdrant Cloud test")
class BM25CloudTests(unittest.TestCase):
    def test_qdrant_scores_match_manual_bm25(self):
        from qdrant_client import models

        from indexing.collection import COLLECTION, SPARSE, ensure_collection
        from indexing.config import QdrantSettings

        texts = HANDWRITTEN + tuple(sample_text(plan) for plan in sample_plans())
        counts = [Counter(tokenize(text)) for text in texts]
        lengths = [sum(counter.values()) for counter in counts]
        n = len(texts)
        average = sum(lengths) / n
        fitted = BM25.fit(texts)
        name = f"clinical_bm25_test_{uuid4().hex}"
        queries = ("aspirin mg mg metformin", "OPS-A", "courier chemistry")
        max_difference = 0.0
        match_count = 0
        with closing(QdrantSettings.from_dotenv().client()) as client:
            self.assertFalse(client.collection_exists(name))
            production_count = client.count(COLLECTION, exact=True).count
            try:
                self.assertTrue(ensure_collection(client, name)["created"])
                points = [models.PointStruct(id=i, vector={SPARSE: models.SparseVector(**fitted.document_vector(text))})
                          for i, text in enumerate(texts, 1)]
                client.upsert(name, points, wait=True)
                for query in queries:
                    terms = set(tokenize(query))
                    df = {term: sum(term in counter for counter in counts) for term in terms}
                    expected = {}
                    for i, counter in enumerate(counts, 1):
                        norm = 1.2 * (0.25 + 0.75 * lengths[i - 1] / average)
                        score = sum(log((n - df[term] + 0.5) / (df[term] + 0.5) + 1)
                                    * (2.2 * counter[term]) / (counter[term] + norm)
                                    for term in terms if counter[term])
                        if score:
                            expected[i] = score
                    self.assertTrue(expected, query)
                    hits = client.query_points(name, using=SPARSE, query=models.SparseVector(**fitted.query_vector(query)),
                                               limit=n).points
                    self.assertEqual({hit.id for hit in hits}, expected.keys(), query)
                    for hit in hits:
                        match_count += 1
                        max_difference = max(max_difference, abs(hit.score - expected[hit.id]))
                        self.assertAlmostEqual(hit.score, expected[hit.id], delta=1e-6)
            finally:
                client.delete_collection(name)
            self.assertFalse(client.collection_exists(name))
            self.assertEqual(client.count(COLLECTION, exact=True).count, production_count)
        print(f"Qdrant IDF: {match_count} scores across {len(queries)} queries; maximum absolute error {max_difference:.8g}")
        print(f"Production collection point count unchanged at {production_count}")
