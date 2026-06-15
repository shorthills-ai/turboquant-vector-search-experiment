"""Central configuration for the vector-search quantization experiment.

Everything that the experiment threads share — paths, the embedding model,
dimensions, datasets, and the k-values for recall — lives here so the two
experiment threads stay apples-to-apples.
"""
from __future__ import annotations

import os
from pathlib import Path

# --- Paths -----------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "datasets"
CACHE_DIR = ROOT / "embeddings_cache"
LOG_DIR = ROOT / "logs"
for _d in (DATA_DIR, CACHE_DIR, LOG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --- Embedding model -------------------------------------------------------
# Primary: qwen3-embedding:4b -> 2560 dims (clearly >1000, the interesting
# regime for quantization). Fallback (set EMBED_MODEL=bge-m3) -> 1024 dims,
# stable on Ollama. The smoke test in common/embed.py picks the working one.
EMBED_MODEL = os.environ.get("EMBED_MODEL", "qwen3-embedding:4b")

# Native output dimensions per model (used to size Milvus collections).
MODEL_DIMS = {
    "qwen3-embedding:4b": 2560,
    "qwen3-embedding:8b": 4096,
    "qwen3-embedding:0.6b": 1024,
    "bge-m3": 1024,
    "snowflake-arctic-embed2": 1024,
    "nomic-embed-text": 768,
}


def embed_dim(model: str | None = None) -> int:
    return MODEL_DIMS.get(model or EMBED_MODEL, 2560)


# Qwen3-Embedding wants a query instruction prefix; passages get none.
# bge-m3 needs no prefix. See research notes in the plan file.
# NB: the official Qwen3 template ends "\nQuery: " (with a trailing space);
# this prefix omits the space and all cached query embeddings were computed
# with it. Do NOT change it without clearing embeddings_cache/ — the cache is
# keyed only on (dataset, model, kind), not on the prefix text. The deviation
# is applied identically to every method, so comparisons are unaffected.
QUERY_INSTRUCTION = (
    "Instruct: Given a search query, retrieve relevant passages that answer "
    "the query\nQuery:"
)

# Models that use the query instruction prefix.
MODELS_USING_QUERY_PREFIX = {"qwen3-embedding:4b", "qwen3-embedding:8b", "qwen3-embedding:0.6b"}


def query_prefix(model: str | None = None) -> str:
    return QUERY_INSTRUCTION if (model or EMBED_MODEL) in MODELS_USING_QUERY_PREFIX else ""


OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
EMBED_BATCH = int(os.environ.get("EMBED_BATCH", "32"))

# --- Datasets (BEIR) -------------------------------------------------------
# NFCorpus: 3,633 docs / 323 queries, densely judged -> stable metrics.
# SciFact:  5,183 docs / 300 queries, canonical sanity check.
DATASETS = os.environ.get("DATASETS", "nfcorpus,scifact").split(",")
PRIMARY_DATASET = "nfcorpus"
BEIR_SPLIT = "test"

# --- Evaluation ------------------------------------------------------------
K_VALUES = [1, 3, 5, 10, 100]
TOP_K = 100  # depth retrieved per query

# --- Milvus ----------------------------------------------------------------
MILVUS_HOST = os.environ.get("MILVUS_HOST", "localhost")
MILVUS_PORT = os.environ.get("MILVUS_PORT", "19530")
MILVUS_CONTAINER = os.environ.get("MILVUS_CONTAINER", "vexp-milvus")
# Cosine similarity on L2-normalized vectors == inner product. Ollama returns
# normalized vectors, so IP is the natural metric.
METRIC_TYPE = "IP"

# --- TurboQuant reference sweep -------------------------------------------
TURBOQUANT_BITS = [1, 2, 3, 4]  # bits per coordinate for the scalar stage
RANDOM_SEED = 42
