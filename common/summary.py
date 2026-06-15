"""Read logs/*.jsonl and print a combined before/after comparison table.

Usage:  python -m common.summary
"""
from __future__ import annotations

import json

from tabulate import tabulate

from common import config

COLS = [
    ("dataset", "dataset"),
    ("method", "method"),
    ("dim", "dim"),
    ("compression_ratio", "cr"),
    ("ndcg_at_10", "nDCG@10"),
    ("recall_at_10", "R@10"),
    ("recall_at_100", "R@100"),
    ("ann_recall_at_100", "annR@100"),
    ("quantization_time_s", "quant_s"),
    ("index_build_time_s", "build_s"),
    ("search_time_s", "search_s"),
    ("device_memory_mb", "dev_MB"),
    ("vectordb_memory_mb", "db_MB"),
]


def load_records():
    rows = []
    for path in sorted(config.LOG_DIR.glob("*.jsonl")):
        for line in path.read_text().splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main():
    rows = load_records()
    if not rows:
        print("No log records found in", config.LOG_DIR)
        return

    # keep only scored runs (skip error/skip notes for the table)
    scored = [r for r in rows if "method" in r and "ndcg_at_10" in r]
    table = []
    for r in scored:
        table.append([r.get(k, "") for k, _ in COLS])
    # sort by dataset then descending compression so full_precision floats up
    table.sort(key=lambda x: (str(x[0]), -(x[3] if isinstance(x[3], (int, float)) else 1)))

    print("\n=== Vector-search quantization: before vs after (qrels metrics + ANN recall) ===")
    print(tabulate(table, headers=[h for _, h in COLS], floatfmt=".4f", tablefmt="github"))

    notes = [r for r in rows if "error" in r or "note" in r]
    if notes:
        print("\nNotes / skips / errors:")
        for n in notes:
            print(f"  - [{n.get('experiment','?')}/{n.get('method','?')}] "
                  f"{n.get('error') or n.get('note')}")


if __name__ == "__main__":
    main()
