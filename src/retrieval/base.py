from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Any
from common.models import RetrievedChunk


class Retriever(ABC):
    @abstractmethod
    def retrieve(self, query: str, top_k: int, filters: dict[str, Any] | None = None) -> list[RetrievedChunk]: ...

