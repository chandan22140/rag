from __future__ import annotations
import csv, io, json
from pathlib import Path


def generate_reports(result: dict, output_dir: str | Path) -> tuple[Path, Path, Path]:
    target = Path(output_dir); target.mkdir(parents=True, exist_ok=True)
    stem = result["experiment_id"]
    json_path, csv_path, markdown_path = target / f"{stem}.json", target / f"{stem}.csv", target / f"{stem}.md"
    json_path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    columns = ["configuration", "recall@10", "mrr", "answer_score", "citation_precision", "unsupported_claims", "p95_latency_ms", "cost_per_query"]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns); writer.writeheader()
        for c in result["configurations"]: writer.writerow(_row(c))
    lines = [f"# Benchmark report: {stem}", "", "No performance claim in this report is unverified; values below are measured by the local benchmark.", "",
             "| Configuration | Recall@10 | MRR | Answer score | Citation precision | Unsupported claims | p95 latency (ms) | Cost/query |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for c in result["configurations"]:
        row = _row(c); lines.append("| " + " | ".join(str(row[x]) for x in columns) + " |")
    lines += ["", "## Controlled comparisons", ""]
    by_id = {c["id"]: c for c in result["configurations"]}
    for baseline, reranked in (("B1", "B4"), ("B2", "B5"), ("B3", "B6")):
        if baseline in by_id and reranked in by_id:
            base, new = by_id[baseline], by_id[reranked]
            lines.append(f"- {reranked} vs {baseline}: Recall@10 {_delta(new, base, 'recall@10')}; answer score {_delta(new, base, 'exact_match')}; citation validity {_delta(new, base, 'citation_validity')}; p95 latency {new['latency'].get('p95_ms', 0) - base['latency'].get('p95_ms', 0):+.3f} ms.")
    pareto = _pareto([c for c in result["configurations"] if c["id"] != "B7"])
    lines += ["", "The measured quality/latency Pareto front (using answer score, then lower p95 latency) is: " + ", ".join(c["id"] for c in pareto) + ". B7 is excluded because oracle evidence is not a deployable retriever.",
              "", "## Results by question category", ""]
    categories = sorted({category for c in result["configurations"] for category in c.get("by_category", {})})
    lines += ["| Configuration | Category | Recall@10 | MRR | Answer score | Citation validity |", "|---|---|---:|---:|---:|---:|"]
    for c in result["configurations"]:
        for category in categories:
            value = c.get("by_category", {}).get(category, {})
            lines.append(f"| {c['id']} | {category} | {value.get('recall@10', 0):.3f} | {value.get('mrr', 0):.3f} | {value.get('exact_match', 0):.3f} | {value.get('citation_validity', 0):.3f} |")
    failures = _failure_candidates(result.get("rows", []))
    lines += ["", "## Automated failure candidates", "", f"The deterministic checks flagged {len(failures)} configuration/question pairs. These are triage candidates, not a substitute for the required human review.", ""]
    for failure in failures[:20]:
        lines.append(f"- `{failure['configuration']}/{failure['question_id']}` ({failure['category']}): {', '.join(failure['reasons'])}")
    lines += ["", "## Reproducibility", "", "```json", json.dumps(result["reproducibility"], indent=2), "```", "",
              "## Error-analysis rubric", "", "Sample failures must be manually classified as parsing, chunking, filtering, retrieval, reranking, table interpretation, multi-hop reasoning, numeric/unit, hallucination, missing/incorrect citation, correct-evidence/wrong-answer, or annotation errors.", "",
              "## Limitations", "", "The default local embedding, reranker, and generator are transparent baselines. Human citation review and a public filing corpus are required before drawing domain-level conclusions."]
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return markdown_path, json_path, csv_path


def _row(c: dict) -> dict:
    m = c["metrics"]
    return {"configuration": c["id"], "recall@10": round(m.get("recall@10", 0), 4), "mrr": round(m.get("mrr", 0), 4),
            "answer_score": round(m.get("exact_match", 0), 4), "citation_precision": round(m.get("citation_validity", 0), 4),
            "unsupported_claims": round(m.get("missing_citation_rate", 0), 4), "p95_latency_ms": round(c["latency"].get("p95_ms", 0), 3),
            "cost_per_query": round(c.get("cost_per_query", 0), 6)}


def _delta(new: dict, old: dict, metric: str) -> str:
    return f"{new['metrics'].get(metric, 0) - old['metrics'].get(metric, 0):+.4f}"


def _pareto(configurations: list[dict]) -> list[dict]:
    result = []
    for candidate in configurations:
        quality, latency = candidate["metrics"].get("exact_match", 0), candidate["latency"].get("p95_ms", 0)
        dominated = any(other["metrics"].get("exact_match", 0) >= quality and other["latency"].get("p95_ms", 0) <= latency
                        and (other["metrics"].get("exact_match", 0) > quality or other["latency"].get("p95_ms", 0) < latency)
                        for other in configurations if other is not candidate)
        if not dominated: result.append(candidate)
    return result


def _failure_candidates(rows: list[dict]) -> list[dict]:
    failures = []
    for row in rows:
        metrics, reasons = row["metrics"], []
        if metrics.get("recall@10", 0) == 0 and not metrics.get("true_abstention", 0): reasons.append("retrieval failure")
        if metrics.get("exact_match", 0) == 0 and not metrics.get("true_abstention", 0): reasons.append("answer mismatch")
        if row.get("citation_errors"): reasons.append("invalid citation")
        if metrics.get("false_answer", 0): reasons.append("false answer on unanswerable question")
        if reasons: failures.append({"configuration": row["configuration"], "question_id": row["question_id"], "category": row["category"], "reasons": reasons})
    return failures
