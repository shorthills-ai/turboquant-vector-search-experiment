"""Reference TurboQuant implementation (vector-search variant).

Faithful-in-spirit reference of the data-oblivious quantizer from
"TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate"
(arXiv:2504.19874). Correctness-first, not SIMD-optimized.

Pipeline (per the paper):
  1. Random rotation via a randomized fast Walsh-Hadamard transform
     (sign-flip + FWHT, repeated rounds) -> O(d log d), data-oblivious.
     Padding d -> next power of two.
  2. The rotation makes coordinates near-Gaussian and near-independent, so a
     single precomputed Lloyd-Max-optimal *scalar* quantizer per coordinate is
     near distortion-optimal -> the MSE variant ("TurboQuant_mse").
  3. A 1-bit residual sign sketch refines the reconstruction -> the
     inner-product variant ("TurboQuant_prod"). Note: the paper's prod variant
     uses a 1-bit QJL transform on the residual to make the inner-product
     estimator *unbiased*; this reference stores the residual sign + mean
     magnitude and estimates inner products from the decoded reconstruction,
     which is a (slightly biased) plug-in estimate, not the paper's estimator.

Because the same orthonormal rotation R is applied to both queries and
documents, <R q, R x_hat> == <q, x_hat> ~ <q, x>, so ranking is preserved.
"""
from __future__ import annotations

import numpy as np


def _next_pow2(n: int) -> int:
    return 1 << (n - 1).bit_length()


def _fwht_2d(a: np.ndarray) -> np.ndarray:
    """Orthonormal fast Walsh-Hadamard transform along axis 1.

    a: (N, D) with D a power of two. Returns the transform divided by sqrt(D)
    so the operator is orthonormal (norm-preserving)."""
    n, d = a.shape
    a = a.astype(np.float32, copy=True)
    h = 1
    while h < d:
        a = a.reshape(n, d // (2 * h), 2, h)
        top = a[:, :, 0, :] + a[:, :, 1, :]
        bot = a[:, :, 0, :] - a[:, :, 1, :]
        a = np.stack([top, bot], axis=2).reshape(n, d)
        h *= 2
    return a / np.sqrt(d)


def _lloyd_max_gaussian(n_levels: int, seed: int = 0, iters: int = 60, n_samples: int = 400_000) -> np.ndarray:
    """Lloyd-Max optimal quantizer levels for a standard-normal source."""
    rng = np.random.default_rng(seed)
    s = rng.standard_normal(n_samples)
    qs = (np.arange(n_levels) + 0.5) / n_levels
    levels = np.quantile(s, qs)
    for _ in range(iters):
        bounds = (levels[:-1] + levels[1:]) / 2
        idx = np.digitize(s, bounds)
        for k in range(n_levels):
            m = s[idx == k]
            if m.size:
                levels[k] = m.mean()
        levels.sort()
    return levels.astype(np.float32)


class Rotator:
    """Randomized fast Hadamard rotation (orthonormal, norm-preserving)."""

    def __init__(self, dim: int, rounds: int = 3, seed: int = 42):
        self.dim = dim
        self.D = _next_pow2(dim)
        rng = np.random.default_rng(seed)
        self.signs = [
            rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=self.D)
            for _ in range(rounds)
        ]

    def rotate(self, X: np.ndarray) -> np.ndarray:
        """X: (N, dim) -> (N, D), orthonormal so norms are preserved."""
        n = X.shape[0]
        a = np.zeros((n, self.D), dtype=np.float32)
        a[:, : self.dim] = X
        for s in self.signs:
            a = a * s
            a = _fwht_2d(a)
        return a


class TurboQuantizer:
    """Data-oblivious quantizer. `residual=True` adds the 1-bit prod stage."""

    def __init__(self, dim: int, bits: int, seed: int = 42, rounds: int = 3, residual: bool = True):
        self.dim = dim
        self.bits = bits
        self.residual = residual
        self.rotator = Rotator(dim, rounds=rounds, seed=seed)
        self.D = self.rotator.D
        self.n_levels = 1 << bits
        self.levels = _lloyd_max_gaussian(self.n_levels, seed=seed)
        self.bounds = (self.levels[:-1] + self.levels[1:]) / 2

    # --- encode / decode ---------------------------------------------------
    def encode(self, X: np.ndarray) -> dict:
        """X: (N, dim) L2-normalized -> code dict."""
        R = self.rotator.rotate(X)
        scale = R.std(axis=1, keepdims=True).astype(np.float32)
        scale[scale == 0] = 1.0
        Z = R / scale
        codes = np.digitize(Z, self.bounds).astype(np.uint8)  # in [0, n_levels)
        out = {"codes": codes, "scale": scale}
        if self.residual:
            R_hat = scale * self.levels[codes]
            E = R - R_hat
            out["sign"] = E >= 0
            out["resid_scale"] = np.mean(np.abs(E), axis=1, keepdims=True).astype(np.float32)
        return out

    def decode(self, code: dict) -> np.ndarray:
        R_hat = code["scale"] * self.levels[code["codes"]]
        if self.residual and "sign" in code:
            s = np.where(code["sign"], 1.0, -1.0).astype(np.float32)
            R_hat = R_hat + code["resid_scale"] * s
        return R_hat

    def rotate_queries(self, Q: np.ndarray) -> np.ndarray:
        return self.rotator.rotate(Q)

    # --- size accounting ---------------------------------------------------
    def bytes_per_vector(self) -> float:
        b = self.D * self.bits / 8 + 4  # scalar codes + per-vector scale
        if self.residual:
            b += self.D / 8 + 4  # 1-bit residual signs + residual scale
        return b

    def compression_ratio(self) -> float:
        """Vs storing the original dim-dimensional float32 vector."""
        return (self.dim * 4) / self.bytes_per_vector()

    def variant(self) -> str:
        return f"turboquant_b{self.bits}" + ("_prod" if self.residual else "_mse")


def search(quantizer: TurboQuantizer, query_vecs: np.ndarray, encoded_docs: dict, top_k: int):
    """Rank docs for each query using estimated inner product.

    Returns (idx, scores) of shape (n_queries, top_k), idx = corpus row position.
    """
    Rq = quantizer.rotate_queries(query_vecs)      # (nq, D)
    R_hat = quantizer.decode(encoded_docs)         # (ndoc, D)
    sims = Rq @ R_hat.T                            # (nq, ndoc)
    top_k = min(top_k, R_hat.shape[0])
    idx = np.argpartition(-sims, top_k - 1, axis=1)[:, :top_k]
    row = np.arange(sims.shape[0])[:, None]
    order = np.argsort(-sims[row, idx], axis=1)
    idx = idx[row, order]
    scores = sims[row, idx]
    return idx, scores
