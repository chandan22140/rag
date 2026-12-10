#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, os, sys, urllib.request
from pathlib import Path

parser = argparse.ArgumentParser(description="Download a URL manifest with a regulator-friendly User-Agent")
parser.add_argument("--domain", default="finance")
parser.add_argument("--manifest", default="data/manifests/downloads.jsonl")
parser.add_argument("--output", default="data/raw")
parser.add_argument("--user-agent", default=os.getenv("SEC_USER_AGENT", "domain-rag-benchmark contact@example.com"))
args = parser.parse_args(); manifest = Path(args.manifest)
if not manifest.exists():
    print(f"No {manifest}. Add JSONL rows with url and filename; no documents downloaded."); raise SystemExit(0)
output = Path(args.output); output.mkdir(parents=True, exist_ok=True)
for line in manifest.read_text(encoding="utf-8").splitlines():
    if not line.strip(): continue
    item = json.loads(line); target = output / item["filename"]
    request = urllib.request.Request(item["url"], headers={"User-Agent": args.user_agent})
    with urllib.request.urlopen(request, timeout=30) as response: target.write_bytes(response.read())
    print(f"Downloaded {target}")

