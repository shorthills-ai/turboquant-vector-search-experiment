"""BEIR corpus loading.

Loads a BEIR dataset into the three plain-dict structures everything
downstream expects:

    corpus  = {doc_id: {"title": str, "text": str}}
    queries = {query_id: str}            # only queries that have qrels (test set)
    qrels   = {query_id: {doc_id: relevance_int}}

Primary route is the HuggingFace `datasets` Hub (BeIR/<name> + BeIR/<name>-qrels),
which is reachable here. The TU-Darmstadt direct-zip route is SSL-blocked on
this network, so it's only a secondary fallback.

Usage:
    python -m common.corpus --dataset nfcorpus
"""
from __future__ import annotations

import argparse

from common import config

BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{}.zip"


def _load_hf(dataset: str, split: str):
    from datasets import load_dataset

    corpus_ds = load_dataset(f"BeIR/{dataset}", "corpus", split="corpus")
    queries_ds = load_dataset(f"BeIR/{dataset}", "queries", split="queries")
    qrels_ds = load_dataset(f"BeIR/{dataset}-qrels", split=split)

    corpus = {
        str(r["_id"]): {"title": r.get("title") or "", "text": r.get("text") or ""}
        for r in corpus_ds
    }
    qrels: dict[str, dict[str, int]] = {}
    for r in qrels_ds:
        qid, cid, score = str(r["query-id"]), str(r["corpus-id"]), int(r["score"])
        qrels.setdefault(qid, {})[cid] = score

    # keep only queries that appear in the (test) qrels
    all_queries = {str(r["_id"]): (r.get("text") or "") for r in queries_ds}
    queries = {qid: all_queries[qid] for qid in qrels if qid in all_queries}
    return corpus, queries, qrels


def _load_beir_zip(dataset: str, split: str):
    from beir import util
    from beir.datasets.data_loader import GenericDataLoader

    data_path = config.DATA_DIR / dataset
    if not data_path.exists():
        util.download_and_unzip(BEIR_URL.format(dataset), str(config.DATA_DIR))
    return GenericDataLoader(data_folder=str(data_path)).load(split=split)


def load(dataset: str, split: str = config.BEIR_SPLIT):
    """Load a BEIR dataset. Tries HuggingFace first, then the BEIR zip."""
    try:
        return _load_hf(dataset, split)
    except Exception as e:  # noqa: BLE001
        print(f"[corpus] HF route failed ({e}); trying BEIR zip ...")
        return _load_beir_zip(dataset, split)


def doc_text(doc: dict) -> str:
    """Flatten a BEIR corpus entry to a single passage string."""
    title = (doc.get("title") or "").strip()
    text = (doc.get("text") or "").strip()
    return f"{title}\n{text}".strip() if title else text


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=config.PRIMARY_DATASET)
    args = ap.parse_args()
    corpus, queries, qrels = load(args.dataset)
    n_judgements = sum(len(v) for v in qrels.values())
    print(
        f"[{args.dataset}] #docs={len(corpus)} #queries={len(queries)} "
        f"#qrels_queries={len(qrels)} #judgements={n_judgements}"
    )
