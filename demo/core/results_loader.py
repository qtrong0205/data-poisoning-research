from __future__ import annotations
from pathlib import Path
import json
import pandas as pd
from demo.config import RESULTS_ROOTS


def discover_result_files(roots=None):
    found = []
    for root in roots or RESULTS_ROOTS:
        root = Path(root)
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if path.is_file() and path.suffix.lower() in {".csv", ".json"}:
                # Ignore large manifests / raw sample dumps; they are not summary metric tables.
                if path.name in {
                    "manifest_train.csv",
                    "manifest_test.csv",
                    "asr_test_manifest.csv",
                    "poison_manifest.json",
                }:
                    continue
                found.append(path)
    return sorted(set(found), key=lambda p: str(p).lower())


def read_result(path: Path):
    path = Path(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def flatten_json(value, prefix=""):
    rows = []
    if isinstance(value, dict):
        for key, child in value.items():
            name = f"{prefix}.{key}" if prefix else str(key)
            rows.extend(flatten_json(child, name))
    elif isinstance(value, list):
        rows.append((prefix, f"[list; {len(value)} items]"))
    else:
        rows.append((prefix, value))
    return rows
