from __future__ import annotations
from typing import Any
from common.models import RetrievedChunk
from .base import Retriever
from .fusion import reciprocal_rank_fusion


class HybridRetriever(Retriever):
    def __init__(self, sparse: Retriever, dense: Retriever, *, sparse_weight: float = .5,
                 dense_weight: float = .5, rrf_k: int = 60, candidate_count: int = 50) -> None:
        self.sparse, self.dense = sparse, dense
        self.weights, self.rrf_k, self.candidate_count = [sparse_weight, dense_weight], rrf_k, candidate_count

    def retrieve(self, query: str, top_k: int = 20, filters: dict[str, Any] | None = None) -> list[RetrievedChunk]:
        pools = [self.sparse.retrieve(query, self.candidate_count, filters), self.dense.retrieve(query, self.candidate_count, filters)]
        return reciprocal_rank_fusion(pools, self.weights, self.rrf_k, top_k)

