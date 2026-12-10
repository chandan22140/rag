from __future__ import annotations

from abc import ABC, abstractmethod
from common.models import Chunk, Document


class Chunker(ABC):
    @abstractmethod
    def chunk(self, document: Document) -> list[Chunk]: ...

