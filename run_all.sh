#!/usr/bin/env bash
# End-to-end orchestration:
#   1. start Milvus (docker compose) and wait for health
#   2. ensure Ollama is up + model present + smoke test
#   3. precompute embeddings ONCE (cached on disk)
#   4. run exp1 (reference TurboQuant + Milvus native baselines)
#   5. run the markitdown demo
#   6. print the combined before/after summary table
set -uo pipefail
cd "$(dirname "$0")"

PY=".venv/bin/python"
DATASETS="${DATASETS:-nfcorpus,scifact}"

echo "==> [1/6] Starting Milvus (docker compose up -d)"
if docker info >/dev/null 2>&1; then
  docker compose up -d
  echo "    waiting for Milvus health on :9091 ..."
  for i in $(seq 1 40); do
    if curl -sf http://localhost:9091/healthz >/dev/null 2>&1; then echo "    Milvus healthy"; break; fi
    sleep 5
  done
else
  echo "    WARNING: Docker daemon not running. Milvus baselines will be skipped."
  echo "    Start Docker Desktop, then re-run for the Milvus comparison."
fi

echo "==> [2/6] Ollama + embedding model smoke test"
$PY -m common.embed --dataset nfcorpus >/dev/null 2>&1 || true
$PY - <<'PYEOF'
from common import embed
m, d = embed.smoke_test()
print(f"    model={m} dim={d}")
PYEOF

echo "==> [3/6] Precomputing embeddings (shared cache) for: $DATASETS"
IFS=',' read -ra DS <<< "$DATASETS"
for ds in "${DS[@]}"; do
  $PY -m common.embed --dataset "$ds"
done

echo "==> [4/6] Running exp1 (reference TurboQuant + Milvus native baselines)"
$PY -m exp1_turboquant_ref.run --datasets "$DATASETS" 2>&1 | tee logs/exp1.console.log
echo "    exp1 finished"

echo "==> [5/6] markitdown demo"
$PY -m markitdown_demo.run >logs/markitdown.console.log 2>&1
echo "    markitdown finished (tail logs/markitdown.console.log)"

echo "==> [6/6] Combined summary"
$PY -m common.summary
