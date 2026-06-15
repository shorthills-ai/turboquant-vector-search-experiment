"""Milvus helpers: connect, (re)create collection, insert, build index, search.

We store the corpus position (0..n-1) as the integer primary key so search
results map directly back to the numpy row index used for exact-search / ANN
recall. The original BEIR doc_id is kept as a scalar field for qrels scoring.
"""
from __future__ import annotations

import time

import numpy as np
from pymilvus import (
    Collection,
    CollectionSchema,
    DataType,
    FieldSchema,
    connections,
    utility,
)

from common import config

# Index-type -> (build params, default search params). nlist/M tuned for the
# few-thousand-doc BEIR subsets.
INDEX_SPECS = {
    # nprobe is set high (half of nlist) so the IVF coarse quantizer scans most
    # of the corpus -> the recall delta vs FLAT reflects the *quantizer*, not
    # the IVF partitioning. HNSW search ef must be >= top_k (TOP_K=100).
    "FLAT": {"index_type": "FLAT", "params": {}, "search": {}},
    "IVF_FLAT": {"index_type": "IVF_FLAT", "params": {"nlist": 128}, "search": {"nprobe": 64}},
    "IVF_SQ8": {"index_type": "IVF_SQ8", "params": {"nlist": 128}, "search": {"nprobe": 64}},
    "IVF_PQ": {"index_type": "IVF_PQ", "params": {"nlist": 128, "m": 16, "nbits": 8}, "search": {"nprobe": 64}},
    # m=16 gives PQ only 16 code bytes/vec (~640x) — far harsher than TurboQuant's
    # budget. m=320 (8 dims/sub-quantizer, 320 bytes/vec) is the byte-comparable config.
    "IVF_PQ_M320": {"index_type": "IVF_PQ", "params": {"nlist": 128, "m": 320, "nbits": 8}, "search": {"nprobe": 64}},
    "IVF_RABITQ": {"index_type": "IVF_RABITQ", "params": {"nlist": 128}, "search": {"nprobe": 64, "rbq_query_bits": 0}},
    "HNSW": {"index_type": "HNSW", "params": {"M": 16, "efConstruction": 200}, "search": {"ef": 256}},
}


def connect():
    connections.connect(alias="default", host=config.MILVUS_HOST, port=config.MILVUS_PORT)


def wait_until_ready(timeout: int = 180):
    """Block until Milvus answers, retrying. Raises on timeout."""
    t0 = time.time()
    last = None
    while time.time() - t0 < timeout:
        try:
            connect()
            utility.get_server_version()
            return True
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(3)
    raise RuntimeError(f"Milvus not ready after {timeout}s: {last}")


def recreate_collection(name: str, dim: int) -> Collection:
    if utility.has_collection(name):
        utility.drop_collection(name)
    fields = [
        FieldSchema(name="pk", dtype=DataType.INT64, is_primary=True, auto_id=False),
        FieldSchema(name="doc_id", dtype=DataType.VARCHAR, max_length=128),
        FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=dim),
    ]
    schema = CollectionSchema(fields, description="vector-exp corpus")
    return Collection(name=name, schema=schema)


def insert_vectors(col: Collection, doc_ids: list[str], vecs: np.ndarray, batch: int = 2000) -> float:
    """Insert vectors with pk = row position. Returns insert wall-time (s)."""
    n = len(doc_ids)
    t0 = time.perf_counter()
    for i in range(0, n, batch):
        pks = list(range(i, min(i + batch, n)))
        col.insert([
            pks,
            [doc_ids[j] for j in pks],
            vecs[i : i + batch].tolist(),
        ])
    col.flush()
    return round(time.perf_counter() - t0, 3)


def build_index(col: Collection, index_name: str) -> float:
    """Build the named index and load the collection. Returns build time (s)."""
    spec = INDEX_SPECS[index_name]
    params = {"index_type": spec["index_type"], "metric_type": config.METRIC_TYPE, "params": spec["params"]}
    t0 = time.perf_counter()
    col.create_index(field_name="vector", index_params=params)
    utility.wait_for_index_building_complete(col.name)
    col.load()
    return round(time.perf_counter() - t0, 3)


def search(col: Collection, query_vecs: np.ndarray, index_name: str, top_k: int):
    """Search. Returns (idx, scores) arrays of shape (nq, top_k) where idx is
    the integer pk (== corpus row position) and mean search latency (s)."""
    spec = INDEX_SPECS[index_name]
    search_params = {"metric_type": config.METRIC_TYPE, "params": spec["search"]}
    t0 = time.perf_counter()
    res = col.search(
        data=query_vecs.tolist(),
        anns_field="vector",
        param=search_params,
        limit=top_k,
        output_fields=[],
    )
    latency = (time.perf_counter() - t0) / max(len(query_vecs), 1)

    nq = len(res)
    idx = np.full((nq, top_k), -1, dtype=np.int64)
    scores = np.zeros((nq, top_k), dtype=np.float32)
    for qi, hits in enumerate(res):
        for r, hit in enumerate(hits[:top_k]):
            idx[qi, r] = hit.id
            scores[qi, r] = hit.distance
    return idx, scores, round(latency, 5)


def row_count(col: Collection) -> int:
    return col.num_entities
