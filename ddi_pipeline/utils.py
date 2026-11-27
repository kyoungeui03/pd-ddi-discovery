"""
utils.py — small shared, dependency-light helpers. Side-effect free on import.
"""
from __future__ import annotations

import hashlib
import os
import random
from typing import Iterable, Tuple

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Seed python/numpy/torch GLOBALLY. Call ONCE at an entry point. Per-stage
    sampling should prefer local generators (see make_generators) over re-seeding."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # NOTE: PYTHONHASHSEED only matters at interpreter launch; setting it here is a
    # no-op, so we deliberately do NOT touch os.environ. The offline hash uses
    # blake2b (below), which is salt-independent regardless of PYTHONHASHSEED.


def make_generators(seed: int) -> Tuple[np.random.Generator, torch.Generator]:
    """Local RNGs so stages don't mutate global state mid-pipeline."""
    g_np = np.random.default_rng(seed)
    g_torch = torch.Generator()
    g_torch.manual_seed(int(seed))
    return g_np, g_torch


def resolve_device(name: str) -> torch.device:
    name = (name or "cpu").lower()
    if name == "cuda" and torch.cuda.is_available():
        # Return the CURRENT device, not a bare "cuda". Under torchrun, distributed.setup() has
        # already called torch.cuda.set_device(local_rank), so this yields cuda:1 on rank 1 --
        # a bare "cuda" would resolve to cuda:0 on every rank and stack all of them on card 0.
        # Single-process behaviour is unchanged (current_device() == 0 == "cuda").
        return torch.device("cuda", torch.cuda.current_device())
    if name == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def torch_dtype(name: str) -> torch.dtype:
    return {"float32": torch.float32, "float16": torch.float16,
            "bfloat16": torch.bfloat16, "float64": torch.float64}[name]


def stable_hash_u64(s: str) -> int:
    """Deterministic 64-bit hash, independent of PYTHONHASHSEED (blake2b)."""
    h = hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(h, "big", signed=False)


def hashed_random_projection(text: str, dim: int, n_active: int = 16) -> np.ndarray:
    """Deterministic dense embedding of a string (e.g. SMILES) via sparse hashed
    random projection. Offline featurizer core: no model, stable across processes."""
    vec = np.zeros(dim, dtype=np.float32)
    if not text:
        return vec
    for k in range(n_active):
        hv = stable_hash_u64(f"{k}:{text}")
        idx = hv % dim
        sign = 1.0 if (hv >> 63) & 1 else -1.0
        vec[idx] += sign
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec /= norm
    return vec


def multihot(indices: Iterable[int], width: int) -> torch.Tensor:
    v = torch.zeros(width, dtype=torch.float32)
    for i in indices:
        v[int(i)] = 1.0
    return v


def canonical_pair(a: int, b: int) -> Tuple[int, int]:
    """Canonicalize an undirected pair on the INTEGER node index: (min, max).
    DDI is undirected; canonicalizing on the integer index (not the string id, whose
    lexical order differs) keeps every stage's pair filters/asserts consistent."""
    a, b = int(a), int(b)
    return (a, b) if a < b else (b, a)


def average_precision(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Area under the precision-recall curve (pure numpy; no sklearn). Returns NaN
    if there are no positives. Matches sklearn.average_precision_score convention
    (step integration: sum over thresholds of (R_n - R_{n-1}) * P_n)."""
    y_true = np.asarray(y_true).astype(np.float64).ravel()
    y_score = np.asarray(y_score).astype(np.float64).ravel()
    n_pos = float(y_true.sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-y_score, kind="mergesort")
    yt = y_true[order]
    ys = y_score[order]
    tp = np.cumsum(yt)
    fp = np.cumsum(1.0 - yt)
    # Collapse TIED scores: only evaluate precision/recall at each equal-score group's LAST index.
    # Without this, argsort's stable order (positives listed first in per_axis_metrics) makes a
    # constant/saturated model score AP=1.0 instead of the true prevalence — the AUPR=1.0 artifact
    # that would otherwise select a degenerate model as best.pt. distinct[i] = True iff i is the
    # last element of its tied run. A constant model -> one group -> AP = prevalence. (n_pos/(n_pos+n_neg))
    distinct = np.r_[np.diff(ys) != 0, True]
    tp_d = tp[distinct]
    fp_d = fp[distinct]
    precision = tp_d / np.maximum(tp_d + fp_d, 1e-12)
    recall = tp_d / n_pos
    ap = float(np.sum(precision * np.diff(recall, prepend=0.0)))
    return ap


def atomic_write_parquet(df, path) -> None:
    """Write a DataFrame to parquet atomically (tmp + rename)."""
    from pathlib import Path
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)
