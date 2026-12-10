from __future__ import annotations

import json
import os
import platform
import random
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import Any

from common.models import RetrievedChunk, chunk_from_dict
from common.utils import checksum_bytes, read_jsonl, tokens
from generation import GroundedExtractiveGenerator, validate_citations
from indexing import IndexManager
from observability.cost import estimate_cost
from reranking import LexicalCrossEncoderReranker
from retrieval import BM25Retriever, DenseRetriever, HybridRetriever
from .answer_metrics import exact_or_alias, numeric_metrics, token_f1
from .citation_metrics import citation_metrics
from .performance_metrics import latency_summary
from .retrieval_metrics import relaxed_relevant, retrieval_metrics


class BenchmarkRunner:
    def __init__(self, experiment_config: dict[str, Any], model_config: dict[str, Any] | None = None) -> None:
        self.config, self.model_config = experiment_config, model_config or {}
        random.seed(int(experiment_config.get("seed", 42)))
        chunks = [chunk_from_dict(x) for x in read_jsonl(experiment_config["chunks"])]
        index_path = Path(experiment_config["index"])
        self.manager = IndexManager.load(index_path) if (index_path / "index.json").exists() else IndexManager(chunks, model_config)
        fusion = (model_config or {}).get("fusion", {})
        sparse, dense = BM25Retriever(self.manager.sparse), DenseRetriever(self.manager.dense)
        self.retrievers = {"bm25": sparse, "dense": dense,
            "hybrid": HybridRetriever(sparse, dense, sparse_weight=float(fusion.get("sparse_weight", .5)),
                dense_weight=float(fusion.get("dense_weight", .5)), rrf_k=int(fusion.get("rrf_k", 60)),
                candidate_count=int(fusion.get("candidate_count", 50)))}
        self.reranker = LexicalCrossEncoderReranker(int((model_config or {}).get("reranker", {}).get("max_length", 512)))
        self.generator = GroundedExtractiveGenerator()
        self.by_id = {chunk.chunk_id: chunk for chunk in self.manager.chunks}

    def run(self, experiment_id: str) -> dict[str, Any]:
        started = datetime.now(timezone.utc).isoformat()
        questions = list(read_jsonl(self.config["dataset"]))
        all_configs, raw_rows = [], []
        for configuration in self.config["configurations"]:
            rows = [self._question(configuration, question) for question in questions]
            raw_rows.extend(rows)
            all_configs.append(self._aggregate(configuration, rows))
        result = {"experiment_id": experiment_id, "dataset_version": self.config.get("dataset_version"),
            "corpus_version": self.config.get("corpus_version"), "started_at": started,
            "completed_at": datetime.now(timezone.utc).isoformat(), "reproducibility": self._metadata(),
            "configurations": all_configs, "rows": raw_rows}
        return result

    def _question(self, configuration: dict, question: dict) -> dict[str, Any]:
        timings: dict[str, float] = {}; start = perf_counter()
        if configuration["retriever"] == "oracle":
            retrieved = self._oracle(question)
            timings["retrieval_ms"] = 0.0
        else:
            then = perf_counter()
            retrieved = self.retrievers[configuration["retriever"]].retrieve(question["question"], int(self.config.get("top_k", 20)))
            timings["retrieval_ms"] = (perf_counter() - then) * 1000
        retrieval_ids = [x.chunk_id for x in retrieved]
        gold = {x["chunk_id"] for x in question.get("evidence", []) if x.get("chunk_id")}
        metrics = retrieval_metrics(retrieval_ids, gold)
        for k in (1, 5, 10, 20):
            metrics[f"relaxed_recall@{k}"] = float(any(relaxed_relevant(x, question.get("evidence", [])) for x in retrieved[:k]))
        if configuration.get("rerank"):
            then = perf_counter(); retrieved = self.reranker.rerank(question["question"], retrieved, int(self.config.get("generation_k", 6)))
            timings["reranking_ms"] = (perf_counter() - then) * 1000
        else:
            retrieved = retrieved[:int(self.config.get("generation_k", 6))]
            timings["reranking_ms"] = 0.0
        then = perf_counter(); answer = self.generator.generate(question["question"], retrieved)
        timings["generation_ms"] = (perf_counter() - then) * 1000
        citation_errors = validate_citations(answer, retrieved)
        timings["total_ms"] = (perf_counter() - start) * 1000
        metrics.update({"exact_match": exact_or_alias(answer.answer, question.get("answer", ""), question.get("answer_aliases")),
                        "token_f1": token_f1(answer.answer, question.get("answer", "")), **citation_metrics(answer, retrieved)})
        if question.get("answer_type") == "numeric": metrics.update(numeric_metrics(answer.answer, question.get("answer", "")))
        answerable = bool(question.get("answer", "").strip()) and not question.get("metadata", {}).get("unanswerable", False)
        metrics.update({"true_abstention": float(answer.abstained and not answerable), "false_answer": float(not answer.abstained and not answerable),
                        "answered_when_answerable": float(not answer.abstained and answerable)})
        usage = {"input_tokens": len(tokens(question["question"])) + sum(len(tokens(x.text)) for x in retrieved),
                 "output_tokens": len(tokens(answer.answer)), "embedding_tokens": len(tokens(question["question"]))}
        costs = estimate_cost(**usage, pricing=(self.model_config or {}).get("pricing", {}))
        return {"configuration": configuration["id"], "question_id": question["question_id"],
            "category": question.get("metadata", {}).get("category", "unknown"), "answer": answer.to_dict(),
            "retrieved_chunk_ids": retrieval_ids, "citation_errors": citation_errors, "metrics": metrics,
            "timings": timings, "usage": usage, "cost": costs}

    def _oracle(self, question: dict) -> list[RetrievedChunk]:
        result = []
        for rank, gold in enumerate(question.get("evidence", []), 1):
            chunk = self.by_id.get(gold.get("chunk_id"))
            if not chunk: continue
            result.append(RetrievedChunk(chunk.chunk_id, chunk.document_id, chunk.text, 1.0, rank, "oracle",
                                         chunk.page_start, chunk.page_end, chunk.title, chunk.section, chunk.metadata))
        return result

    def _aggregate(self, configuration: dict, rows: list[dict]) -> dict[str, Any]:
        keys = sorted({key for row in rows for key, value in row["metrics"].items() if value != float("inf")})
        metrics = {key: mean(row["metrics"].get(key, 0.0) for row in rows if row["metrics"].get(key) != float("inf")) for key in keys}
        unanswerable = [r for r in rows if r["metrics"]["true_abstention"] or r["metrics"]["false_answer"]]
        answerable = [r for r in rows if not (r["metrics"]["true_abstention"] or r["metrics"]["false_answer"])]
        tp = sum(r["metrics"]["true_abstention"] for r in rows); fp = sum(r["answer"]["abstained"] for r in answerable)
        fn = sum(r["metrics"]["false_answer"] for r in rows)
        precision, recall = tp / max(1, tp + fp), tp / max(1, tp + fn)
        metrics.update({"abstention_precision": precision, "abstention_recall": recall,
                        "abstention_f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0})
        grouped = {}
        for category in sorted({r["category"] for r in rows}):
            group = [r for r in rows if r["category"] == category]
            grouped[category] = {k: mean(r["metrics"].get(k, 0) for r in group) for k in ("recall@10", "mrr", "exact_match", "citation_validity")}
        return {"id": configuration["id"], **configuration, "metrics": metrics,
                "latency": latency_summary([r["timings"]["total_ms"] for r in rows]),
                "cost_per_query": mean(r["cost"]["cost_per_query"] for r in rows), "by_category": grouped}

    def _metadata(self) -> dict[str, Any]:
        try: commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
        except Exception: commit = "unavailable"
        dataset_bytes = Path(self.config["dataset"]).read_bytes(); chunks_bytes = Path(self.config["chunks"]).read_bytes()
        return {"git_commit": commit, "random_seed": self.config.get("seed", 42), "python": platform.python_version(),
            "platform": platform.platform(), "processor": platform.processor(), "dataset_checksum": checksum_bytes(dataset_bytes),
            "corpus_checksum": checksum_bytes(chunks_bytes), "model_config": self.model_config}

