# Domain RAG Benchmark

A production-shaped, local-first benchmark for evidence-grounded question answering over financial or legal documents. It implements BM25, deterministic dense retrieval, weighted reciprocal-rank fusion, reranking, grounded answer generation, page citations, B1–B7 controlled evaluation, latency/cost tracking, persistence, reports, and a typed HTTP API.

The default components deliberately run without a GPU, model download, database, or API key. `HashEmbedder`, `LexicalCrossEncoderReranker`, and `GroundedExtractiveGenerator` are transparent baselines behind replaceable interfaces—not claims of state-of-the-art quality. Model names and pricing live in configuration.

## Architecture

```text
PDF / HTML / TXT / JSON
  -> deterministic parsing and page preservation
  -> fixed-token or structure-aware chunks
  -> BM25 index + dense vector index
  -> BM25 / dense / weighted RRF hybrid
  -> optional reranker
  -> evidence-only generator
  -> mechanical citation validation
  -> retrieval, answer, citation, abstention, latency and cost metrics
```

Indexes persist with a version derived from the corpus, model revision, and configuration. Document text is treated as untrusted data, HTML scripts/styles are removed, file type and size are checked, generated citations can only point to retrieved chunks, secrets are read from the environment, and document content is not logged by default.

## Quick start

Python 3.11+ is required. The full local demo creates a synthetic 5-document finance fixture, a 50-question smoke dataset spanning all required category labels, builds indexes, runs B1–B7, and writes Markdown/JSON/CSV reports:

```bash
make demo
make test
```

The experiment process has the descriptive name `experiments_finance_mvp.py`, making its purpose visible in process monitors such as `nvtop`.

For a virtual environment and the optional API/PDF/test dependencies:

```bash
python -m venv .venv
. .venv/bin/activate
make setup
```

## Bring your own documents

Place `.pdf`, `.html`, `.htm`, `.txt`, or `.json` documents under `data/raw`. JSON supports document metadata and page text:

```json
{"document_id":"stable-id","title":"Company 2025 Annual Report","domain":"finance","company":"Company","document_type":"10-K","filing_date":"2026-02-15","reporting_period":"2025","source_url":"https://example","pages":["page one text","page two text"]}
```

Then run:

```bash
make ingest CONFIG=configs/finance.yaml
make index CONFIG=configs/finance.yaml
```

To download a controlled document list, add `data/manifests/downloads.jsonl` records such as `{"url":"https://...","filename":"report.pdf"}`, set a truthful `SEC_USER_AGENT`, and run `make download DOMAIN=finance`. Review the source site's terms and rate limits. The downloader intentionally does not guess a corpus.

## Benchmark data and experiments

Author JSONL using the schema in `implementation_plan.txt`, validate it, then run every controlled configuration with one command:

```bash
python scripts/create_benchmark.py questions.jsonl --output data/benchmark/finance_mvp.jsonl
make benchmark EXPERIMENT_CONFIG=configs/experiments.yaml EXPERIMENT_ID=finance-v1
make report EXPERIMENT_ID=finance-v1
```

Configurations B1–B6 compare sparse/dense/hybrid retrieval with reranking off/on; B7 supplies gold chunks to estimate the generation upper bound. Dataset, prompt/generator settings, and evaluation code remain shared. Reports are written to `reports/results` and contain measured values only. Experiment JSON stores checksums, seed, timestamps, platform, model configuration, and Git commit when available.

For proper latency studies, run warm-up and cold/warm-cache trials on fixed hardware at concurrency 1, 4, and 8 with at least 100 measured requests. The runner records stage timings, but the small demo is a functional smoke benchmark rather than a statistically valid performance study.

## HTTP API

```bash
make serve
# or: docker compose up --build
```

Endpoints:

- `POST /v1/documents/ingest`
- `POST /v1/indexes/build`
- `POST /v1/retrieve`
- `POST /v1/answer`
- `POST /v1/evaluations/run`
- `GET /v1/evaluations/{experiment_id}`

Example:

```bash
curl -s localhost:8000/v1/retrieve -H 'content-type: application/json' -d '{"query":"What was operating margin?","retriever":"hybrid","top_k":10,"rerank":true,"filters":{"company":"Example Corp","reporting_period":"2025"}}'
```

FastAPI provides typed OpenAPI schemas and structured HTTP errors. Deploy behind an ingress that enforces request-body limits and timeouts; the loader independently defaults to a 50 MB file limit.

## Swapping models or storage

Retrievers implement `Retriever.retrieve(query, top_k, filters)`. Reranking and generation likewise use small interfaces. Replace the local baselines with pinned Sentence Transformers/cross-encoder/API adapters while retaining result models and configs. The persisted JSON vector index is intended for local evaluation; large corpora should use FAISS/Qdrant and OpenSearch through those same boundaries.

## Reproducibility and limitations

- PDF extraction needs `pypdf`; scanned PDFs require an OCR adapter.
- Table text is preserved, but the baseline does not reconstruct complex merged cells.
- Long-form correctness and citation entailment need a fixed judge plus human review; mechanical validity alone does not establish semantic support.
- The included demo is synthetic and some advanced categories are smoke coverage rather than genuinely multi-hop annotations. A publication-quality result requires 200+ human-verified questions, document-separated splits, 50–100 human-reviewed answers, and manual classification of at least 50 failures.
- Local cost defaults to zero. Enter dated API or GPU pricing in config before cost comparisons.
- Parsing failures are recorded in `data/manifests/parsing_failures.json` and are never silently discarded.

Run `make test` for deterministic chunk IDs, metadata, filtering, RRF, persistence, citation failure handling, numeric/cost metrics, and a full document-to-B1–B7 integration test.
