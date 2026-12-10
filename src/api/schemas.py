from __future__ import annotations
from typing import Any, Literal

try:
    from pydantic import BaseModel, Field
except ImportError:
    class BaseModel: pass
    def Field(default=None, **kwargs): return default


class RetrieveRequest(BaseModel):
    query: str
    retriever: Literal["bm25", "dense", "hybrid"] = "hybrid"
    top_k: int = Field(default=10, ge=1, le=100)
    rerank: bool = False
    filters: dict[str, Any] | None = None


class AnswerRequest(RetrieveRequest): pass

class IngestRequest(BaseModel):
    raw_dir: str = "data/raw"
    output_path: str = "data/processed/chunks.jsonl"
    config_path: str = "configs/finance.yaml"

class IndexRequest(BaseModel):
    chunks_path: str = "data/processed/chunks.jsonl"
    index_dir: str = "indexes/finance"
    config_path: str = "configs/finance.yaml"

class EvaluationRequest(BaseModel):
    experiment_id: str
    config_path: str = "configs/experiments.yaml"

