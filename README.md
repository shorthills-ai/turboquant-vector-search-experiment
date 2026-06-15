# Local Vector-Search Quantization Experiment — TurboQuant

Measures retrieval **recall before vs. after quantization**, fully locally, on
an Apple-silicon Mac, using:

- **Milvus** (Docker) as the vector DB
- **Ollama** + `qwen3-embedding:4b` (**2560-dim** vectors) for embeddings
- **BEIR** (NFCorpus + SciFact) as the corpus + ground-truth relevance judgments
- **markitdown** for the document-reading / chunking axis (demo)

A full PDF write-up with all charts and numbers is in
[`report/TurboQuant_Experiment_Report.pdf`](report/TurboQuant_Experiment_Report.pdf).

## What "TurboQuant" is — and the honest caveat

TurboQuant ([arXiv:2504.19874](https://arxiv.org/abs/2504.19874), Google, ICLR 2026)
is a **data-oblivious** vector quantizer: random rotation → per-coordinate
scalar quantization → 1-bit residual sketch. It needs no training/codebooks.

- There is **no official implementation**, and **Milvus does not support it natively**.
- Most community repos target LLM KV-cache, not vector search.
- Milvus's closest **native** analogue is `IVF_RABITQ` (also rotation + 1-bit).
- There is an active **TurboQuant ↔ RaBitQ priority dispute**, and TurboQuant's
  *vector-search* superiority (vs. PQ/RaBitQ) is **contested** — its strongest,
  uncontested results are for KV-cache. So here we treat it as a **hypothesis to
  test**, with `IVF_RABITQ` as the fair native comparison.

## What's in the experiment

`exp1_turboquant_ref/` — a **reference TurboQuant** implementation built from the
paper (randomized fast Walsh–Hadamard rotation → Lloyd–Max scalar quantizer →
optional 1-bit residual), swept over **1–4 bits/coord** in both MSE and
inner-product ("prod") variants, **plus Milvus native baselines**: `FLAT`,
`IVF_RABITQ`, `IVF_PQ` (at m=16 and a byte-comparable m=320), `IVF_SQ8`, `HNSW`.

`markitdown_demo/` — a separate, qualitative axis (BEIR ships plain text, so it
can't exercise markitdown): real HTML/DOCX/PDF → markdown → chunk → embed → retrieve.

### Two recall measures reported
1. **qrels-based** (vs. human judgments): `nDCG@10`, `Recall@10/100` via BEIR/pytrec_eval.
2. **ANN recall** (vs. exact full-precision top-k): the direct "did quantization
   change which docs we retrieve" number.

## Setup

```bash
# 1. Python env (uv, pinned to 3.12 — beir/pymilvus don't target 3.14 yet)
uv venv --python 3.12
uv pip install pymilvus numpy scipy psutil pyyaml tabulate ollama "beir>=2.0" "markitdown[all]"

# 2. Ollama model (>1000 dims as required)
ollama pull qwen3-embedding:4b   # 2560-dim; falls back to bge-m3 (1024) if it errors

# 3. Start Milvus (needs Docker Desktop running)
docker compose up -d
```

## Run everything

```bash
./run_all.sh
# or step by step:
.venv/bin/python -m common.embed   --dataset nfcorpus      # precompute + cache embeddings
.venv/bin/python -m exp1_turboquant_ref.run --datasets nfcorpus,scifact
.venv/bin/python -m markitdown_demo.run
.venv/bin/python -m common.summary          # combined before/after table
.venv/bin/python -m report.generate_report  # regenerate the PDF report
```

`run_all.sh` starts Milvus, precomputes embeddings once, runs exp1, then
markitdown, then prints the summary. If Docker isn't running, the TurboQuant
reference results still run; only the Milvus native baselines are skipped.

## Logged metrics (`logs/*.jsonl`, one record per run)

`dataset · method · vector_db · embed_model · dim · rotated_dim · compression_ratio
· bytes_per_vector · indexing_time_s · quantization_time_s · index_build_time_s ·
search_time_s · device_memory_mb · vectordb_memory_mb (Milvus container) ·
ndcg_at_10 · recall_at_10/100 · ann_recall_at_10/100`

## Configuration

Edit `common/config.py` or use env vars:
`EMBED_MODEL` (default `qwen3-embedding:4b`), `DATASETS` (default `nfcorpus,scifact`),
`MILVUS_HOST/PORT`, `TURBOQUANT_BITS`.

## System this was built for
Apple M5 Pro · 15 cores · 48 GB unified memory · Metal 4 · Docker 28.2 · Ollama 0.30.5.

## License
MIT — see [LICENSE](LICENSE).
