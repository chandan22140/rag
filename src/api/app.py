from __future__ import annotations
import json, os
from pathlib import Path

try:
    from fastapi import FastAPI, HTTPException
except ImportError as exc:
    raise RuntimeError("API dependencies missing; install with: pip install -e '.[api]'") from exc

from common.config import load_config
from common.models import chunk_from_dict
from common.utils import read_jsonl
from evaluation.report import generate_reports
from evaluation.runner import BenchmarkRunner
from generation import GroundedExtractiveGenerator, validate_citations
from indexing import IndexManager
from ingestion import ingest_directory
from reranking import LexicalCrossEncoderReranker
from retrieval import BM25Retriever, DenseRetriever, HybridRetriever
from .schemas import AnswerRequest, EvaluationRequest, IndexRequest, IngestRequest, RetrieveRequest

app = FastAPI(title="Domain RAG Benchmark", version="0.1.0")
_state: dict = {}


def _manager() -> IndexManager:
    if "manager" not in _state:
        config = load_config()
        try: _state["manager"] = IndexManager.load(config["paths"]["index"])
        except FileNotFoundError: raise HTTPException(409, detail={"code": "index_not_built", "message": "Build an index first"})
    return _state["manager"]


def _retrieve(request: RetrieveRequest):
    manager = _manager(); sparse, dense = BM25Retriever(manager.sparse), DenseRetriever(manager.dense)
    retrievers = {"bm25": sparse, "dense": dense, "hybrid": HybridRetriever(sparse, dense)}
    result = retrievers[request.retriever].retrieve(request.query, request.top_k, request.filters)
    return LexicalCrossEncoderReranker().rerank(request.query, result, min(6, request.top_k)) if request.rerank else result


@app.post("/v1/documents/ingest")
def ingest(request: IngestRequest):
    config = load_config(request.config_path); chunking = config.get("chunking", {})
    chunks = ingest_directory(request.raw_dir, request.output_path, domain=config.get("domain", "finance"),
        strategy=chunking.get("strategy", "structural"), max_tokens=chunking.get("max_tokens", 512), overlap_tokens=chunking.get("overlap_tokens", 64))
    return {"chunk_count": len(chunks), "output_path": request.output_path}


@app.post("/v1/indexes/build")
def build(request: IndexRequest):
    config = load_config(request.config_path); manager = IndexManager([chunk_from_dict(x) for x in read_jsonl(request.chunks_path)], config)
    manager.save(request.index_dir); _state["manager"] = manager
    return {"index_version": manager.version, "chunk_count": len(manager.chunks)}


@app.post("/v1/retrieve")
def retrieve(request: RetrieveRequest): return {"results": [x.to_dict() for x in _retrieve(request)]}

@app.post("/v1/answer")
def answer(request: AnswerRequest):
    evidence = _retrieve(request); value = GroundedExtractiveGenerator().generate(request.query, evidence)
    return {**value.to_dict(), "citation_validation_errors": validate_citations(value, evidence)}

@app.post("/v1/evaluations/run")
def evaluate(request: EvaluationRequest):
    experiment = load_config(request.config_path); result = BenchmarkRunner(experiment, load_config()).run(request.experiment_id)
    generate_reports(result, "reports/results"); return {"experiment_id": request.experiment_id, "status": "complete"}

@app.get("/v1/evaluations/{experiment_id}")
def evaluation(experiment_id: str):
    path = Path("reports/results") / f"{experiment_id}.json"
    if not path.exists(): raise HTTPException(404, detail={"code": "not_found", "message": "Unknown experiment"})
    return json.loads(path.read_text(encoding="utf-8"))

