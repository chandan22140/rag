from __future__ import annotations
import json, tempfile, unittest
from pathlib import Path
from common.utils import write_jsonl
from evaluation.runner import BenchmarkRunner
from indexing import IndexManager
from ingestion import ingest_directory


class EndToEndTests(unittest.TestCase):
    def test_document_to_seven_configuration_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); raw = root / "raw"; raw.mkdir()
            (raw / "report.json").write_text(json.dumps({"document_id": "doc", "title": "Report", "company": "ACME",
                "pages": ["RESULTS\n\nACME revenue was $42 million in 2025."]}), encoding="utf-8")
            chunks_path = root / "chunks.jsonl"; chunks = ingest_directory(raw, chunks_path, max_tokens=64, overlap_tokens=4)
            index = root / "index"; IndexManager(chunks).save(index)
            dataset = root / "questions.jsonl"; chunk = chunks[0]
            write_jsonl(dataset, [{"question_id": "q1", "question": "What was ACME revenue?", "answer": "$42 million",
                "answer_aliases": [], "answer_type": "numeric", "document_ids": ["doc"], "evidence": [{"document_id": "doc",
                "page": 1, "chunk_id": chunk.chunk_id, "supporting_text": chunk.text}], "metadata": {"category": "numeric_lookup"}}])
            configs = [{"id": f"B{i}", "retriever": retriever, "rerank": rerank} for i, retriever, rerank in
                       [(1,"bm25",False),(2,"dense",False),(3,"hybrid",False),(4,"bm25",True),(5,"dense",True),(6,"hybrid",True),(7,"oracle",False)]]
            result = BenchmarkRunner({"dataset": str(dataset), "chunks": str(chunks_path), "index": str(index), "configurations": configs}).run("test")
            self.assertEqual(7, len(result["configurations"])); self.assertTrue(all(x["metrics"]["citation_validity"] == 1 for x in result["configurations"]))


if __name__ == "__main__": unittest.main()

