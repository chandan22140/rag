from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from chunking import FixedTokenChunker, StructuralChunker
from common.models import Answer, Chunk, Citation, Document
from evaluation.answer_metrics import numeric_metrics
from evaluation.retrieval_metrics import retrieval_metrics
from generation import GroundedExtractiveGenerator, validate_citations
from indexing import IndexManager
from observability.cost import estimate_cost
from reranking import LexicalCrossEncoderReranker
from retrieval import BM25Retriever, DenseRetriever, HybridRetriever
from retrieval.fusion import reciprocal_rank_fusion


def corpus():
    document = Document("doc-1", "Example Corp 2025 Annual Report", company="Example Corp", reporting_period="2025",
                        pages=["FINANCIAL HIGHLIGHTS\n\nRevenue was $125 million in fiscal 2025. Operating margin was 18.4%.",
                               "RISK FACTORS\n\nSupply-chain disruption may delay product deliveries."])
    return StructuralChunker(64, 8).chunk(document)


class ChunkingTests(unittest.TestCase):
    def test_ids_are_deterministic_and_metadata_preserved(self):
        document = Document("d", "Title", company="ACME", pages=["HEADING\n\nSome useful body text."])
        first = StructuralChunker(20, 2).chunk(document); second = StructuralChunker(20, 2).chunk(document)
        self.assertEqual([x.chunk_id for x in first], [x.chunk_id for x in second])
        self.assertEqual(first[0].metadata["company"], "ACME")
        self.assertEqual(first[0].page_start, 1)

    def test_fixed_validation(self):
        with self.assertRaises(ValueError): FixedTokenChunker(10, 10)


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.chunks = corpus(); self.manager = IndexManager(self.chunks)

    def test_sparse_dense_hybrid_and_filter(self):
        sparse, dense = BM25Retriever(self.manager.sparse), DenseRetriever(self.manager.dense)
        self.assertIn("Revenue", sparse.retrieve("fiscal revenue", 2)[0].text)
        self.assertTrue(dense.retrieve("delivery disruption risk", 2))
        self.assertEqual([], sparse.retrieve("revenue", 2, {"company": "Other"}))
        result = HybridRetriever(sparse, dense).retrieve("operating margin", 2)
        self.assertEqual(len({x.chunk_id for x in result}), len(result))
        self.assertEqual(result[0].retriever, "hybrid")

    def test_rrf_exact_score_and_deduplication(self):
        a = self.manager.sparse.search("revenue", 2); b = self.manager.dense.search("revenue", 2)
        fused = reciprocal_rank_fusion([a, b], [.5, .5], 60, 5)
        expected = .5 / (60 + a[0].rank)
        if any(x.chunk_id == a[0].chunk_id for x in b): expected += .5 / (60 + next(x.rank for x in b if x.chunk_id == a[0].chunk_id))
        self.assertAlmostEqual(next(x.score for x in fused if x.chunk_id == a[0].chunk_id), expected)

    def test_persistence(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.manager.save(tmp); loaded = IndexManager.load(tmp)
            self.assertEqual(self.manager.version, loaded.version)
            self.assertEqual(self.manager.dense.search("margin", 1)[0].chunk_id, loaded.dense.search("margin", 1)[0].chunk_id)


class GenerationTests(unittest.TestCase):
    def test_valid_and_invalid_citations(self):
        manager = IndexManager(corpus()); evidence = manager.sparse.search("operating margin", 2)
        answer = GroundedExtractiveGenerator().generate("What was operating margin?", evidence)
        self.assertFalse(answer.abstained); self.assertEqual([], validate_citations(answer, evidence))
        answer.citations[0].page_start = 999
        self.assertTrue(validate_citations(answer, evidence))

    def test_unknown_label(self):
        answer = Answer("Claim [C9]", [Citation("C9", "x", "y", 1, 1, "claim")])
        self.assertTrue(validate_citations(answer, []))

    def test_reranking_preserves_retrieval_values(self):
        manager = IndexManager(corpus()); candidates = manager.sparse.search("supply disruption", 2)
        reranked = LexicalCrossEncoderReranker().rerank("supply disruption", candidates, 1)
        self.assertIsNotNone(reranked[0].retrieval_rank); self.assertEqual(1, reranked[0].rerank_rank)


class MetricTests(unittest.TestCase):
    def test_retrieval_metrics(self):
        result = retrieval_metrics(["a", "gold", "c"], {"gold"}, (1, 5))
        self.assertEqual(.5, result["mrr"]); self.assertEqual(1.0, result["recall@5"])

    def test_numeric_and_cost(self):
        self.assertEqual(0.0, numeric_metrics("$18.4 million", "18.4")["absolute_error"])
        cost = estimate_cost(1_000_000, 500_000, 0, {"input_per_million": 2, "output_per_million": 4})
        self.assertEqual(4.0, cost["cost_per_query"])


if __name__ == "__main__": unittest.main()

