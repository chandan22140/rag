from __future__ import annotations
from typing import Any
from common.models import RetrievedChunk
from indexing.dense_index import DenseIndex
from .base import Retriever


class DenseRetriever(Retriever):
    def __init__(self, index: DenseIndex) -> None: self.index = index
    def retrieve(self, query: str, top_k: int = 10, filters: dict[str, Any] | None = None) -> list[RetrievedChunk]:
        return self.index.search(query, top_k, filters)

