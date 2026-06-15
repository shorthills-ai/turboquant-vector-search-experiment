"""Ollama embedding client with on-disk caching.

Embeds BEIR passages and queries via a local Ollama model. Embeddings are
computed once and cached to .npy under embeddings_cache/ so both experiment
threads reuse them (avoids hammering Ollama twice and keeps the two threads
comparable).

Key detail: Qwen3-Embedding needs a query-instruction prefix on queries but
no prefix on passages. bge-m3 needs no prefix at all. See common/config.py.
"""
from __future__ import annotations

import json
import time

import numpy as np
import ollama

from common import config

# Qwen3-embedding's Ollama backend crashes intermittently (EOF / status 400),
# then reloads on the next request. We retry batches, then fall back to
# per-item embedding so one bad request can't sink a long indexing run.
MAX_CHARS = 16000  # defensive truncation; longest BEIR doc is ~10k chars
_RETRIES = 4


def _client() -> ollama.Client:
    return ollama.Client(host=config.OLLAMA_HOST)


def _sanitize(texts: list[str]) -> list[str]:
    return [(t[:MAX_CHARS] if t and t.strip() else " ") for t in texts]


def _embed_with_retry(client: ollama.Client, model: str, chunk: list[str]) -> list[list[float]]:
    """Embed a batch; on failure retry, then fall back to per-item."""
    for attempt in range(_RETRIES):
        try:
            return client.embed(model=model, input=chunk)["embeddings"]
        except Exception as e:  # noqa: BLE001
            if attempt < _RETRIES - 1:
                time.sleep(1.5 * (attempt + 1))  # let the model server reload
                continue
            # last resort: per-item so a single poison input can't drop the batch
            print(f"[embed] batch failed after {_RETRIES} tries ({str(e)[:60]}); per-item fallback")
            out = []
            for t in chunk:
                for a2 in range(_RETRIES):
                    try:
                        out.append(client.embed(model=model, input=[t])["embeddings"][0])
                        break
                    except Exception as e2:  # noqa: BLE001
                        if a2 < _RETRIES - 1:
                            time.sleep(1.5 * (a2 + 1))
                        else:
                            raise RuntimeError(f"embed failed for one item: {e2}") from e2
            return out
    return []


def smoke_test(model: str | None = None) -> tuple[str, int]:
    """Verify a model returns embeddings; fall back to bge-m3 on failure.

    Returns (working_model, dim).
    """
    candidates = [model or config.EMBED_MODEL]
    if "bge-m3" not in candidates:
        candidates.append("bge-m3")
    client = _client()
    last_err = None
    for m in candidates:
        try:
            resp = client.embed(model=m, input="hello world")
            vec = np.asarray(resp["embeddings"][0], dtype=np.float32)
            print(f"[embed] smoke test ok: model={m} dim={vec.shape[0]}")
            return m, int(vec.shape[0])
        except Exception as e:  # noqa: BLE001 - report and try fallback
            last_err = e
            print(f"[embed] smoke test FAILED for {m}: {e}")
    raise RuntimeError(f"No working embedding model. Last error: {last_err}")


def embed_texts(texts: list[str], model: str, is_query: bool, batch: int | None = None) -> np.ndarray:
    """Embed a list of texts. Applies the query prefix when is_query and the
    model requires it. Returns an (n, dim) float32 array (already L2-normalized
    by Ollama, but we re-normalize defensively)."""
    batch = batch or config.EMBED_BATCH
    prefix = config.query_prefix(model) if is_query else ""
    texts = _sanitize(texts)
    prepared = [f"{prefix}{t}" for t in texts] if prefix else texts
    client = _client()
    out: list[list[float]] = []
    for i in range(0, len(prepared), batch):
        chunk = prepared[i : i + batch]
        out.extend(_embed_with_retry(client, model, chunk))
    arr = np.asarray(out, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return arr / norms


def _cache_paths(dataset: str, model: str, kind: str):
    safe = model.replace(":", "_").replace("/", "_")
    base = config.CACHE_DIR / f"{dataset}__{safe}__{kind}"
    return base.with_suffix(".npy"), base.with_suffix(".ids.json")


def embed_collection(dataset: str, items: dict[str, str], model: str, kind: str, is_query: bool):
    """Embed an ordered dict-like {id: text}; cache to disk. Returns (ids, vecs).

    kind is 'passages' or 'queries' (used only for the cache filename).
    """
    vec_path, ids_path = _cache_paths(dataset, model, kind)
    ids = list(items.keys())
    if vec_path.exists() and ids_path.exists():
        cached_ids = json.loads(ids_path.read_text())
        if cached_ids == ids:
            vecs = np.load(vec_path)
            print(f"[embed] cache hit {dataset}/{kind}: {vecs.shape}")
            return ids, vecs

    texts = [items[i] for i in ids]
    t0 = time.perf_counter()
    vecs = embed_texts(texts, model=model, is_query=is_query)
    dt = time.perf_counter() - t0
    print(f"[embed] {dataset}/{kind}: {vecs.shape} in {dt:.1f}s ({len(ids)/dt:.1f}/s)")
    np.save(vec_path, vecs)
    ids_path.write_text(json.dumps(ids))
    return ids, vecs


def embed_dataset(dataset: str, corpus: dict, queries: dict, model: str):
    """Embed both passages and queries for a dataset. Returns dict with
    doc_ids, doc_vecs, query_ids, query_vecs and embedding timings."""
    from common.corpus import doc_text

    passages = {doc_id: doc_text(d) for doc_id, d in corpus.items()}

    t0 = time.perf_counter()
    doc_ids, doc_vecs = embed_collection(dataset, passages, model, "passages", is_query=False)
    passage_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    q_ids, q_vecs = embed_collection(dataset, queries, model, "queries", is_query=True)
    query_time = time.perf_counter() - t0

    return {
        "doc_ids": doc_ids,
        "doc_vecs": doc_vecs,
        "query_ids": q_ids,
        "query_vecs": q_vecs,
        "passage_embed_time_s": round(passage_time, 3),
        "query_embed_time_s": round(query_time, 3),
    }


if __name__ == "__main__":
    import argparse

    from common import corpus as corpus_mod

    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=config.PRIMARY_DATASET)
    ap.add_argument("--model", default=None)
    args = ap.parse_args()

    model, dim = smoke_test(args.model)
    c, q, _ = corpus_mod.load(args.dataset)
    res = embed_dataset(args.dataset, c, q, model)
    print(
        f"[embed] done: docs={res['doc_vecs'].shape} queries={res['query_vecs'].shape} "
        f"model={model} dim={dim}"
    )
