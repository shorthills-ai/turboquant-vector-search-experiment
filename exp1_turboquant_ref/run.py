"""Experiment 1 (Thread 1): reference TurboQuant + Milvus native baselines.

For each dataset:
  - full-precision exact search  -> baseline (and ground truth for ANN recall)
  - reference TurboQuant          -> bit-width sweep, mse + prod variants
  - Milvus native quantizers      -> FLAT / IVF_RABITQ / IVF_PQ / IVF_SQ8 / HNSW
                                     (skipped gracefully if Milvus is unreachable)

Every run appends one record to logs/exp1.jsonl.

Usage:  python -m exp1_turboquant_ref.run [--datasets nfcorpus,scifact]
"""
from __future__ import annotations

import argparse

import numpy as np

from common import config, corpus as corpus_mod, embed, evaluate
from common import metrics_logger as mlog
from exp1_turboquant_ref import turboquant as tq

EXP = "exp1"


def _metrics_subset(m: dict) -> dict:
    """Pull the headline metrics into stable keys."""
    return {
        "ndcg_at_10": round(m.get("NDCG@10", 0.0), 4),
        "recall_at_10": round(m.get("Recall@10", 0.0), 4),
        "recall_at_100": round(m.get("Recall@100", 0.0), 4),
        "map_at_10": round(m.get("MAP@10", 0.0), 4),
    }


def run_dataset(dataset: str, model: str, dim: int, milvus_ok: bool):
    print(f"\n{'='*70}\n[{EXP}] dataset={dataset} model={model} dim={dim}\n{'='*70}")
    corpus, queries, qrels = corpus_mod.load(dataset)
    emb = embed.embed_dataset(dataset, corpus, queries, model)
    doc_ids, doc_vecs = emb["doc_ids"], emb["doc_vecs"]
    q_ids, q_vecs = emb["query_ids"], emb["query_vecs"]
    embed_time = emb["passage_embed_time_s"]
    print(f"[{EXP}] docs={doc_vecs.shape} queries={q_vecs.shape}")

    # --- full-precision exact baseline (ground truth for ANN recall) -------
    mem0 = mlog.device_rss_mb()
    with mlog.Timer() as t:
        exact_idx, exact_scores = evaluate.exact_search(doc_vecs, q_vecs, config.TOP_K)
    fp_results = evaluate.topk_to_results(q_ids, doc_ids, exact_idx, exact_scores)
    fp_metrics = evaluate.qrels_metrics(qrels, fp_results)
    mlog.log_run(EXP, {
        "dataset": dataset, "method": "full_precision", "embed_model": model,
        "dim": dim, "n_docs": len(doc_ids), "n_queries": len(q_ids),
        "indexing_time_s": embed_time, "search_time_s": t.elapsed,
        "quantization_time_s": 0.0, "compression_ratio": 1.0,
        "bytes_per_vector": dim * 4,
        "device_memory_mb": mlog.device_rss_mb(), "device_memory_delta_mb": round(mlog.device_rss_mb() - mem0, 1),
        "ann_recall_at_10": 1.0, "ann_recall_at_100": 1.0,
        **_metrics_subset(fp_metrics),
    })
    print(f"[{EXP}] full_precision: nDCG@10={fp_metrics.get('NDCG@10'):.4f} "
          f"R@10={fp_metrics.get('Recall@10'):.4f} R@100={fp_metrics.get('Recall@100'):.4f}")

    # --- reference TurboQuant sweep ---------------------------------------
    for bits in config.TURBOQUANT_BITS:
        for residual in (False, True):
            quant = tq.TurboQuantizer(dim, bits=bits, seed=config.RANDOM_SEED, residual=residual)
            mem0 = mlog.device_rss_mb()
            with mlog.Timer() as tq_t:
                encoded = quant.encode(doc_vecs)
            with mlog.Timer() as s_t:
                idx, scores = tq.search(quant, q_vecs, encoded, config.TOP_K)
            results = evaluate.topk_to_results(q_ids, doc_ids, idx, scores)
            m = evaluate.qrels_metrics(qrels, results)
            rec = {
                "dataset": dataset, "method": quant.variant(), "embed_model": model,
                "dim": dim, "rotated_dim": quant.D, "bits_per_coord": bits, "residual_1bit": residual,
                "n_docs": len(doc_ids), "n_queries": len(q_ids),
                "indexing_time_s": embed_time, "quantization_time_s": tq_t.elapsed,
                # NB: whole-query-batch wall time (brute-force decoded scan), NOT
                # per-query — Milvus rows log per-query latency instead.
                "search_time_s": s_t.elapsed,
                "compression_ratio": round(quant.compression_ratio(), 2),
                "bytes_per_vector": round(quant.bytes_per_vector(), 1),
                "device_memory_mb": mlog.device_rss_mb(),
                "device_memory_delta_mb": round(mlog.device_rss_mb() - mem0, 1),
                "ann_recall_at_10": round(evaluate.ann_recall(exact_idx, idx, 10), 4),
                "ann_recall_at_100": round(evaluate.ann_recall(exact_idx, idx, 100), 4),
                **_metrics_subset(m),
            }
            mlog.log_run(EXP, rec)
            print(f"[{EXP}] {quant.variant():<22} cr={rec['compression_ratio']:>5}x "
                  f"nDCG@10={rec['ndcg_at_10']:.4f} R@100={rec['recall_at_100']:.4f} "
                  f"annR@100={rec['ann_recall_at_100']:.4f} qtime={tq_t.elapsed:.2f}s")

    # --- Milvus native baselines ------------------------------------------
    if not milvus_ok:
        mlog.log_run(EXP, {"dataset": dataset, "method": "milvus_skipped",
                           "note": "Milvus unreachable; native-quantizer baselines not run."})
        print(f"[{EXP}] Milvus unreachable -> native baselines skipped.")
        return

    from common import milvus_utils as mv
    for index_name in ["FLAT", "IVF_RABITQ", "IVF_PQ", "IVF_PQ_M320", "IVF_SQ8", "HNSW"]:
        try:
            cname = f"exp1_{dataset}_{index_name.lower()}"
            col = mv.recreate_collection(cname, dim)
            ins_t = mv.insert_vectors(col, doc_ids, doc_vecs)
            build_t = mv.build_index(col, index_name)
            idx, scores, latency = mv.search(col, q_vecs, index_name, config.TOP_K)
            results = evaluate.topk_to_results(q_ids, doc_ids, idx, scores)
            m = evaluate.qrels_metrics(qrels, results)
            rec = {
                "dataset": dataset, "method": index_name.lower(), "embed_model": model, "dim": dim,
                "vector_db": "milvus:v2.6.13",
                "n_docs": len(doc_ids), "n_queries": len(q_ids),
                "indexing_time_s": round(ins_t + build_t, 3), "insert_time_s": ins_t,
                "index_build_time_s": build_t, "search_time_s": latency, "quantization_time_s": build_t,
                "vectordb_memory_mb": mlog.container_mem_mb(),
                "device_memory_mb": mlog.device_rss_mb(),
                "ann_recall_at_10": round(evaluate.ann_recall(exact_idx, idx, 10), 4),
                "ann_recall_at_100": round(evaluate.ann_recall(exact_idx, idx, 100), 4),
                **_metrics_subset(m),
            }
            mlog.log_run(EXP, rec)
            print(f"[{EXP}] milvus/{index_name:<11} nDCG@10={rec['ndcg_at_10']:.4f} "
                  f"R@100={rec['recall_at_100']:.4f} annR@100={rec['ann_recall_at_100']:.4f} "
                  f"build={build_t:.2f}s dbmem={rec['vectordb_memory_mb']}MB")
            col.release()
        except Exception as e:  # noqa: BLE001 - one index failing shouldn't kill the run
            mlog.log_run(EXP, {"dataset": dataset, "method": index_name.lower(),
                               "error": str(e)})
            print(f"[{EXP}] milvus/{index_name} FAILED: {e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=",".join(config.DATASETS))
    args = ap.parse_args()

    model, dim = embed.smoke_test()

    milvus_ok = False
    try:
        from common import milvus_utils as mv
        mv.wait_until_ready(timeout=20)
        milvus_ok = True
        print(f"[{EXP}] Milvus reachable.")
    except Exception as e:  # noqa: BLE001
        print(f"[{EXP}] Milvus not reachable ({e}). TurboQuant core will still run.")

    for dataset in [d.strip() for d in args.datasets.split(",") if d.strip()]:
        run_dataset(dataset, model, dim, milvus_ok)


if __name__ == "__main__":
    main()
