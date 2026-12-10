#!/usr/bin/env python3
"""Create and run a clearly labeled, CPU-safe 50-question finance experiment."""
from __future__ import annotations
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from common.config import load_config
from common.utils import write_jsonl
from evaluation.report import generate_reports
from evaluation.runner import BenchmarkRunner
from indexing import IndexManager
from ingestion import ingest_directory

raw = ROOT / "data/raw"; raw.mkdir(parents=True, exist_ok=True)
companies = ["Atlas", "Beacon", "Cedar", "Delta", "Ember"]
categories = ["direct_fact", "numeric_lookup", "table", "multi_passage", "multi_document", "temporal_comparison", "derived_calculation", "risk_summary", "unanswerable", "ambiguous_entity"]
for i, company in enumerate(companies, 1):
    content = {"document_id": f"doc-{company.lower()}", "title": f"{company} Corp 2025 Annual Report", "domain": "finance",
        "company": f"{company} Corp", "document_type": "10-K", "filing_date": "2026-02-15", "reporting_period": "2025",
        "pages": [f"FINANCIAL HIGHLIGHTS\n\n{company} Corp reported fiscal 2025 revenue of ${100+i*10} million and operating margin of {10+i}.0%.",
                  f"RISK FACTORS\n\nManagement identified supply-chain disruption and currency volatility as material risks for {company} Corp.",
                  f"EXPENSES\n\nResearch and development expense increased because {company} Corp hired engineers and expanded cloud infrastructure."]}
    (raw / f"{company.lower()}_2025.json").write_text(json.dumps(content), encoding="utf-8")
config = load_config(ROOT / "configs/finance.yaml")
chunks = ingest_directory(raw, ROOT / config["paths"]["processed"], domain="finance", strategy="structural", max_tokens=512, overlap_tokens=64)
manager = IndexManager(chunks, config); manager.save(ROOT / config["paths"]["index"])
by_doc_page = {(c.document_id, c.page_start): c for c in chunks}; rows = []
for i in range(50):
    company = companies[i % len(companies)]; category = categories[i % len(categories)]; number = companies.index(company) + 1
    page, answer, question, answer_type = 1, f"${100+number*10} million", f"What revenue did {company} Corp report for fiscal 2025?", "numeric"
    unanswerable = category == "unanswerable"
    if category in {"risk_summary", "multi_passage"}: page, answer, question, answer_type = 2, "supply-chain disruption and currency volatility", f"What material risks did {company} Corp identify?", "long_form"
    elif category in {"direct_fact", "ambiguous_entity"}: page, answer, question, answer_type = 3, "hired engineers and expanded cloud infrastructure", f"Why did {company} Corp research and development expense increase?", "short_fact"
    elif category in {"temporal_comparison", "derived_calculation", "table", "multi_document"}: pass
    if unanswerable: answer, question, answer_type = "", f"What was {company} Corp's 2030 dividend?", "unanswerable"
    chunk = by_doc_page[(f"doc-{company.lower()}", page)]
    evidence = [] if unanswerable else [{"document_id": chunk.document_id, "page": page, "chunk_id": chunk.chunk_id, "supporting_text": chunk.text}]
    rows.append({"question_id": f"q-{i+1:03}", "question": question, "answer": answer, "answer_aliases": [], "answer_type": answer_type,
                 "document_ids": [chunk.document_id], "evidence": evidence, "metadata": {"difficulty": "easy", "category": category,
                 "requires_calculation": category == "derived_calculation", "requires_multiple_documents": category == "multi_document",
                 "temporal": category == "temporal_comparison", "unanswerable": unanswerable}})
write_jsonl(ROOT / "data/benchmark/finance_mvp.jsonl", rows)
experiment = load_config(ROOT / "configs/experiments.yaml")
for key in ("dataset", "chunks", "index"): experiment[key] = str(ROOT / experiment[key])
result = BenchmarkRunner(experiment, config).run("finance-mvp")
paths = generate_reports(result, ROOT / "reports/results")
print(f"Ran {len(rows)} questions across 7 configurations; reports: {', '.join(str(x) for x in paths)}")

