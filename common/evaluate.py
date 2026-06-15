"""Retrieval evaluation: qrels-based metrics + ANN recall vs exact search.

Two complementary measures:
  1. qrels-based (vs human judgments): Recall@k, nDCG@k via BEIR/pytrec_eval.
  2. ANN recall (vs exact full-precision top-k): the direct "did quantization
     change which docs we retrieve" number.
"""
from __future__ import annotations

import numpy as np
from beir.retrieval.evaluation import EvaluateRetrieval

from common import config


def qrels_metrics(qrels: dict, results: dict, k_values=None) -> dict:
    """results = {query_id: {doc_id: score}}. Returns flat dict of metrics."""
    k_values = k_values or config.K_VALUES
    ndcg, _map, recall, precision = EvaluateRetrieval.evaluate(qrels, results, k_values)
    out = {}
    out.update(ndcg)       # NDCG@1.. etc
    out.update(recall)     # Recall@1..
    out.update(_map)       # MAP@1..
    out.update(precision)  # P@1..
    return out


def exact_search(doc_vecs: np.ndarray, query_vecs: np.ndarray, top_k: int):
    """Brute-force inner-product search. Returns (idx, scores) of shape
    (n_queries, top_k). Vectors are assumed L2-normalized so IP == cosine."""
    sims = query_vecs @ doc_vecs.T  # (nq, nd)
    top_k = min(top_k, doc_vecs.shape[0])
    idx = np.argpartition(-sims, top_k - 1, axis=1)[:, :top_k]
    # sort the partitioned top-k by score descending
    row = np.arange(sims.shape[0])[:, None]
    order = np.argsort(-sims[row, idx], axis=1)
    idx = idx[row, order]
    scores = sims[row, idx]
    return idx, scores


def topk_to_results(query_ids, doc_ids, idx, scores) -> dict:
    """Convert (n_queries, k) index/score arrays to the {qid: {docid: score}}
    structure that qrels_metrics expects."""
    results = {}
    for qi, qid in enumerate(query_ids):
        # d < 0 marks a missing hit (Milvus returned fewer than top_k); skip it
        # rather than letting doc_ids[-1] silently alias the last document.
        results[qid] = {
            doc_ids[int(d)]: float(s) for d, s in zip(idx[qi], scores[qi]) if d >= 0
        }
    return results


def ann_recall(exact_idx: np.ndarray, approx_idx: np.ndarray, k: int) -> float:
    """Mean fraction of the exact top-k recovered by the approximate top-k."""
    n = exact_idx.shape[0]
    total = 0.0
    for i in range(n):
        gt = set(exact_idx[i, :k].tolist())
        got = set(approx_idx[i, :k].tolist())
        total += len(gt & got) / max(len(gt), 1)
    return total / max(n, 1)
