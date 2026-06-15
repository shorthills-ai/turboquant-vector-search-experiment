"""JSONL run logger + device/container memory probes.

One JSON object is appended per (experiment, dataset, method, config) run.
The schema captures everything the experiment asked to log: timings, device
and vector-DB memory, dimensions, compression, and recall.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from datetime import datetime, timezone

import psutil

from common import config

_PROC = psutil.Process(os.getpid())


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def device_rss_mb() -> float:
    """Resident set size of this process in MB."""
    return round(_PROC.memory_info().rss / (1024 * 1024), 1)


def container_mem_mb(container: str | None = None) -> float | None:
    """Memory used by the Milvus container via `docker stats --no-stream`.
    Returns None if docker/container is unavailable."""
    container = container or config.MILVUS_CONTAINER
    try:
        out = subprocess.run(
            ["docker", "stats", "--no-stream", "--format", "{{.MemUsage}}", container],
            capture_output=True, text=True, timeout=20,
        )
        if out.returncode != 0:
            return None
        # e.g. "523.4MiB / 47.05GiB"
        used = out.stdout.strip().split("/")[0].strip()
        return _parse_mem(used)
    except Exception:  # noqa: BLE001
        return None


def _parse_mem(s: str) -> float | None:
    s = s.strip()
    units = {"B": 1 / (1024 * 1024), "KiB": 1 / 1024, "MiB": 1.0,
             "GiB": 1024.0, "kB": 1 / 1024, "MB": 1.0, "GB": 1024.0}
    # check longest suffixes first so "MiB" isn't swallowed by "B"
    for u in sorted(units, key=len, reverse=True):
        mult = units[u]
        if s.endswith(u):
            try:
                return round(float(s[: -len(u)]) * mult, 1)
            except ValueError:
                return None
    return None


class Timer:
    """with Timer() as t: ...  -> t.elapsed (seconds)."""

    def __enter__(self):
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.elapsed = round(time.perf_counter() - self._t0, 4)
        return False


def log_run(experiment: str, record: dict):
    """Append a record to logs/<experiment>.jsonl, stamping defaults."""
    # vector_db is NOT stamped here: only runs that actually go through Milvus
    # should carry it (the pure-NumPy TurboQuant rows never touch it).
    full = {
        "timestamp": now_iso(),
        "experiment": experiment,
        "embed_model": config.EMBED_MODEL,
    }
    full.update(record)
    path = config.LOG_DIR / f"{experiment}.jsonl"
    with path.open("a") as f:
        f.write(json.dumps(full) + "\n")
    return full
