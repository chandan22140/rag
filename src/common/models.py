from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class Document:
    document_id: str
    title: str
    domain: str = "finance"
    company: str = ""
    document_type: str = ""
    filing_date: str = ""
    reporting_period: str = ""
    source_url: str = ""
    local_path: str = ""
    checksum: str = ""
    page_count: int = 0
    pages: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class Chunk:
    chunk_id: str
    document_id: str
    text: str
    raw_text: str
    title: str
    section: str = ""
    subsection: str = ""
    page_start: int = 1
    page_end: int = 1
    token_count: int = 0
    chunk_index: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class RetrievedChunk:
    chunk_id: str
    document_id: str
    text: str
    score: float
    rank: int
    retriever: str
    page_start: int
    page_end: int
    title: str = ""
    section: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    retrieval_rank: int | None = None
    retrieval_score: float | None = None
    rerank_rank: int | None = None
    rerank_score: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class Citation:
    citation_id: str
    document_id: str
    chunk_id: str
    page_start: int
    page_end: int
    quoted_evidence: str


@dataclass(slots=True)
class Answer:
    answer: str
    citations: list[Citation] = field(default_factory=list)
    abstained: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {"answer": self.answer, "citations": [asdict(c) for c in self.citations], "abstained": self.abstained}


def chunk_from_dict(value: dict[str, Any]) -> Chunk:
    fields = Chunk.__dataclass_fields__
    return Chunk(**{k: v for k, v in value.items() if k in fields})

