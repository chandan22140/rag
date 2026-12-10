from __future__ import annotations
from typing import Any
from common.models import RetrievedChunk
from indexing.sparse_index import SparseIndex
from .base import Retriever


class BM25Retriever(Retriever):
    def __init__(self, index: SparseIndex) -> None: self.index = index
    def retrieve(self, query: str, top_k: int = 10, filters: dict[str, Any] | None = None) -> list[RetrievedChunk]:
        return self.index.search(query, top_k, filters)

