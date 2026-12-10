from __future__ import annotations

import math
from common.models import RetrievedChunk
from common.utils import tokens
from .base import Reranker


class LexicalCrossEncoderReranker(Reranker):
    """Transparent local baseline; replaceable by a model adapter via the interface."""
    def __init__(self, max_length: int = 512, batch_size: int = 16) -> None:
        self.max_length, self.batch_size = max_length, batch_size

    def rerank(self, query: str, candidates: list[RetrievedChunk], top_k: int = 6) -> list[RetrievedChunk]:
        query_terms = tokens(query)[:self.max_length // 2]
        query_set = set(query_terms)
        scored = []
        for candidate in candidates:
            passage = tokens(f"{candidate.title} {candidate.section} {candidate.text}")[:self.max_length - len(query_terms)]
            passage_set = set(passage)
            overlap = len(query_set & passage_set) / max(1, len(query_set))
            phrase = sum(1 for a, b in zip(query_terms, query_terms[1:]) if f"{a} {b}" in " ".join(passage))
            score = overlap + .15 * phrase + .01 / max(1, candidate.rank)
            scored.append((score, candidate))
        scored.sort(key=lambda pair: (-pair[0], pair[1].chunk_id))
        result = []
        for rank, (score, candidate) in enumerate(scored[:top_k], 1):
            candidate.retrieval_rank, candidate.retrieval_score = candidate.rank, candidate.score
            candidate.rerank_rank, candidate.rerank_score = rank, float(score)
            candidate.rank, candidate.score, candidate.retriever = rank, float(score), candidate.retriever + "+rerank"
            result.append(candidate)
        return result

