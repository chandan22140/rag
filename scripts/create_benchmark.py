#!/usr/bin/env python3
from __future__ import annotations
import argparse, json
from pathlib import Path

parser = argparse.ArgumentParser(description="Validate and version a human-authored benchmark JSONL")
parser.add_argument("input"); parser.add_argument("--output", default="data/benchmark/finance_mvp.jsonl")
args = parser.parse_args(); rows = []
required = {"question_id", "question", "answer", "answer_type", "document_ids", "evidence", "metadata"}
for number, line in enumerate(Path(args.input).read_text(encoding="utf-8").splitlines(), 1):
    if not line.strip(): continue
    row = json.loads(line); missing = required - row.keys()
    if missing: raise ValueError(f"Line {number} missing {sorted(missing)}")
    rows.append(row)
if len({r["question_id"] for r in rows}) != len(rows): raise ValueError("question_id values must be unique")
target = Path(args.output); target.parent.mkdir(parents=True, exist_ok=True)
target.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8")
print(f"Validated and wrote {len(rows)} questions to {target}")

