#!/usr/bin/env python3
"""P10: how deep does the subgraph actually go, and does the A-B path survive the caps?

WHY THIS RUNS FIRST. Our MANUSCRIPT_FACTS.md recorded `subgraph_extract=False` as "exact
extraction, not sampling". That reads the wrong flag -- it governs stage2_encoder's own
full-graph/subgraph switch, which the deployed encoder does not go through. The deployed encoder
is SumGNNEncoder, and baselines_subgraph.py:143-144 give it `fanout = 10` and `max_nodes = 64`
whenever the config leaves baseline_subgraph_* unset, which the frozen config does. So the model
samples, and every "four-hop mechanism corridor" sentence in the Methods is currently unverified.
P1 and P2 ablate this receptive field, so its size has to be known before they are interpretable
(docs/P_EXPERIMENTS.md).

THE PRODUCTION FUNCTION IS CALLED, NOT REIMPLEMENTED. `extract_batch_subgraph` is invoked with
exactly the arguments `SumGNNEncoder._extract_block` passes -- fanout_cap=10, max_nodes=64,
seed=0 -- so what is measured is what the model saw. seed=0 is not a simplification: with
`sumgnn_resample=False` (the frozen setting) `_extract_block` passes `sd = 0` for every pair of
every batch of every epoch, so there is exactly one realization to measure.

FOUR NUMBERS PER PAIR.
  n_nodes[L]      subgraph size at n_layers = 0..L. BFS is incremental and the generator is
                  seeded, so the first k hops of an L=4 extraction are bit-identical to an L=k
                  extraction; n_nodes is therefore monotone and realized depth is well defined.
  realized_depth  the largest L at which n_nodes grew. If this is 2, the Methods cannot say 4.
  d_sub           A-B hop distance INSIDE the extracted subgraph (-1 if none).
  d_full          A-B hop distance in the full graph, exact, capped at 4 (-1 if further).

GRAPH LIMIT AND BUDGET LOSS ARE DIFFERENT THINGS and are reported separately. `d_full = -1` is a
property of the graph and no budget fixes it; `d_full >= 1 and d_sub = -1` is the sampling cost,
and only that difference is a sampling problem. Collapsing them produces a number that cannot be
acted on.

IT ALSO SETTLES A DOCUMENTATION MISMATCH. REPORT.md and the technical report both define the
connectivity stratum as "a path of at most 4 hops joins the two drugs". The IMPLEMENTED stratum
(propagation_kg.connectivity_strata_masks, behind the published 35.9/36.7/38.3%) is "both drugs
have biomedical degree > 0", which is weaker. Both are computed here on the same sample so the
gap is a measured number rather than an argument.

    python scripts/p10_subgraph_depth.py --config results/<tag>/best.config.json --n 300
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ddi_pipeline.config import PipelineConfig                                # noqa: E402
from ddi_pipeline.eval_strata import build_csr, shortest_path_within          # noqa: E402
from ddi_pipeline.propagation_kg import (biomed_degree, extract_batch_subgraph)  # noqa: E402
from ddi_pipeline.registry import autoload                                    # noqa: E402
from ddi_pipeline.stage0_data import load_stage0                              # noqa: E402
from ddi_pipeline.stage1_split import make_splitter                           # noqa: E402
from ddi_pipeline.stage2_encoder import _as_prop_kg                           # noqa: E402
from ddi_pipeline.utils import make_generators                                # noqa: E402

# The deployed defaults, from baselines_subgraph.py:143-144 when baseline_subgraph_* are unset.
DEFAULT_FANOUT, DEFAULT_MAX_NODES = 10, 64


def load_cfg(path: Path) -> PipelineConfig:
    raw = json.loads(path.read_text())
    old = raw.get("project_root")
    if old and str(old) != str(ROOT):
        def remap(d):
            for k, v in list(d.items()):
                if isinstance(v, dict):
                    remap(v)
                elif isinstance(v, str) and v.startswith(str(old)):
                    d[k] = str(ROOT) + v[len(str(old)):]
        remap(raw)
    cfg = PipelineConfig.from_dict(raw)
    cfg.device = "cpu"
    cfg.train.progress = False
    return cfg


def effective_budget(cfg):
    """What SumGNNEncoder would use, resolved the same way it resolves it."""
    f = getattr(cfg, "baseline_subgraph_fanout", None)
    m = getattr(cfg, "baseline_subgraph_max_nodes", None)
    return (int(f) if f is not None else DEFAULT_FANOUT,
            int(m) if m is not None else DEFAULT_MAX_NODES)


def main(argv=None):
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="a run's best.config.json")
    ap.add_argument("--n", type=int, default=300, help="test positives to sample")
    ap.add_argument("--layers", type=int, default=None, help="default: cfg.n_layers")
    ap.add_argument("--sample-seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="write the per-pair table as npz")
    a = ap.parse_args(argv)

    autoload()
    cfg = load_cfg(Path(a.config))
    L = int(a.layers if a.layers is not None else cfg.n_layers)
    fanout, max_nodes = effective_budget(cfg)
    bundle = load_stage0(cfg)
    g = bundle.graph
    kg = _as_prop_kg(g)
    N = int(g.num_nodes)
    indptr, indices = build_csr(kg.edge_src.cpu().numpy(), kg.edge_dst.cpu().numpy(), N)

    g_np, _ = make_generators(cfg.seed)
    split = make_splitter(cfg).split(bundle.labels.pairs.numpy(), bundle.drug_dates, g_np)
    idx = np.asarray(split.test_idx)
    rng = np.random.default_rng(a.sample_seed)
    pick = rng.choice(idx, size=min(a.n, len(idx)), replace=False)
    pairs = bundle.labels.pairs.numpy()[pick]
    H, T = pairs[:, 0].astype(np.int64), pairs[:, 1].astype(np.int64)
    n = len(H)

    print(f"[p10] split={cfg.split_kind} seed={cfg.seed}  L={L}  "
          f"fanout={fanout} max_nodes={max_nodes}  (resample="
          f"{bool(getattr(cfg, 'sumgnn_resample', False))}, so seed=0 for every pair)")
    print(f"[p10] graph nodes={N:,} directed edges={int(kg.edge_src.numel()):,}  "
          f"sampling {n} of {len(idx):,} test positives")

    sizes = np.zeros((n, L + 1), dtype=np.int64)
    d_sub = np.full(n, -1, dtype=np.int64)
    d_full = np.full(n, -1, dtype=np.int64)
    for i in range(n):
        h = torch.tensor([int(H[i])]); t = torch.tensor([int(T[i])])
        for Lk in range(L + 1):
            ls = extract_batch_subgraph(kg, h, t, Lk, fanout_cap=fanout,
                                        max_nodes=max_nodes, seed=0)
            sizes[i, Lk] = int(ls.kg.num_nodes)
            if Lk == L:
                sub = ls.kg
                si = sub.edge_src.cpu().numpy()
                sj = sub.edge_dst.cpu().numpy()
                ns = int(sub.num_nodes)
                lh = int(ls.local_heads[0]); lt = int(ls.local_tails[0])
                if si.size:
                    sip, sid = build_csr(si, sj, ns)
                    d_sub[i] = shortest_path_within(sip, sid, lh, lt, L, ns)
                else:
                    d_sub[i] = 0 if lh == lt else -1
        d_full[i] = shortest_path_within(indptr, indices, int(H[i]), int(T[i]), L, N)

    grew = np.diff(sizes, axis=1) > 0
    realized = np.where(grew.any(axis=1), grew.shape[1] - np.argmax(grew[:, ::-1], axis=1), 0)
    capped = sizes[:, -1] >= max_nodes

    print(f"\n[1] REALIZED DEPTH  (largest L at which the subgraph still grew)")
    for d in range(L + 1):
        c = int((realized == d).sum())
        print(f"    depth {d}: {c:>5} ({100.0 * c / n:5.1f}%)")
    print(f"    median realized depth = {int(np.median(realized))}   "
          f"mean nodes at L={L}: {sizes[:, -1].mean():.1f}   "
          f"hit the {max_nodes}-node cap: {int(capped.sum())}/{n} "
          f"({100.0 * capped.mean():.1f}%)")

    reach_full = d_full >= 1
    reach_sub = d_sub >= 1
    lost = reach_full & ~reach_sub
    print(f"\n[2] GRAPH LIMIT vs BUDGET LOSS")
    print(f"    connected in the FULL graph within {L} hops: {int(reach_full.sum())}/{n} "
          f"({100.0 * reach_full.mean():.1f}%)")
    print(f"    still connected inside the SAMPLED subgraph: {int(reach_sub.sum())}/{n} "
          f"({100.0 * reach_sub.mean():.1f}%)")
    print(f"    lost to the budget: {int(lost.sum())}/{max(1, int(reach_full.sum()))} of the "
          f"connected pairs ({100.0 * lost.sum() / max(1, reach_full.sum()):.1f}%)")
    print(f"    unreachable in the graph itself: {int((~reach_full).sum())}/{n} "
          f"-- a graph limit, which no budget fixes")

    deg = biomed_degree(g)
    deg_conn = (deg[H] > 0) & (deg[T] > 0)
    print(f"\n[3] THE TWO DEFINITIONS OF 'CONNECTED'")
    print(f"    implemented & published (both drugs biomed-degree > 0): "
          f"{int(deg_conn.sum())}/{n} ({100.0 * deg_conn.mean():.1f}%)")
    print(f"    as DOCUMENTED (a path of at most {L} hops):            "
          f"{int(reach_full.sum())}/{n} ({100.0 * reach_full.mean():.1f}%)")
    dis = int((deg_conn != reach_full).sum())
    print(f"    rows where the two disagree: {dis}/{n} ({100.0 * dis / n:.1f}%)"
          + ("   <- the manuscript's two sentences describe one set" if dis == 0 else
             "   <- the manuscript's two sentences describe DIFFERENT sets"))

    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            a.out, head=H, tail=T, sizes=sizes, realized=realized, capped=capped,
            d_sub=d_sub, d_full=d_full, deg_connected=deg_conn,
            meta=json.dumps(dict(split=cfg.split_kind, cfg_seed=int(cfg.seed), layers=L,
                                 fanout=fanout, max_nodes=max_nodes, n=int(n),
                                 sample_seed=int(a.sample_seed))))
        print(f"\n[p10] -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
