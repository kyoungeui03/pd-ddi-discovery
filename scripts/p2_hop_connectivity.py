#!/usr/bin/env python3
"""P2's co-measurement, done at the definition that matters: 4-HOP PATH EXISTENCE.

`connectivity_strata_masks` calls a pair "connected" when both drugs have biomed-degree > 0.
A Maslov-Sneppen swap preserves both degree sequences exactly, so that statistic is preserved
BY CONSTRUCTION and a +0 reading from it is a tautology, not evidence. docs/P_EXPERIMENTS.md
section 8 asks whether rewiring changed how many test pairs are 4-hop connected, which is a
different question: a swap moves tails, so two drugs that shared a gene may no longer share one.

Computes d(a,b) <= 4 exactly, by meet-in-the-middle: d(a,b) <= 4 iff the 2-hop neighbourhoods
intersect. Edges are traversed UNDIRECTED, matching the encoder (it propagates head->tail and
tail->head, and rel_layout carries an inverse for every base relation) and matching
scripts/pair_mechanism_reach.py.
"""
from __future__ import annotations
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
import importlib.util, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("gs", ROOT / "scripts" / "graph_stats.py")
GS = importlib.util.module_from_spec(spec); spec.loader.exec_module(GS)

DEPLOYED = GS.EDGE_VARIANTS["deployed"]
VARIANTS = {"deployed": DEPLOYED, "p2_rewired": DEPLOYED + " --rewire-drug-gene both"}
SAMPLE = 4000          # test pairs per split; fixed draw so the two graphs see the same pairs
RNG_SEED = 20261031

R = GS._load()
from ddi_pipeline.propagation_kg import biomed_degree
from ddi_pipeline.stage1_split import make_splitter
from ddi_pipeline.utils import make_generators


def csr_undirected(src, dst, n):
    s = np.concatenate([src, dst]); d = np.concatenate([dst, src])
    o = np.argsort(s, kind="stable"); s, d = s[o], d[o]
    indptr = np.zeros(n + 1, dtype=np.int64)
    np.add.at(indptr, s + 1, 1); np.cumsum(indptr, out=indptr)
    return indptr, d


def nbrs2(indptr, indices, start):
    """nodes within 2 hops of `start`, inclusive"""
    h1 = indices[indptr[start]:indptr[start + 1]]
    if h1.size == 0:
        return np.array([start], dtype=np.int64)
    parts = [np.array([start], dtype=np.int64), h1]
    for u in h1:
        parts.append(indices[indptr[u]:indptr[u + 1]])
    return np.unique(np.concatenate(parts))


out = {"definition": "d(a,b) <= 4, undirected, meet-in-the-middle on 2-hop neighbourhoods",
       "sample_per_split": SAMPLE, "rng_seed": RNG_SEED, "splits": {}}

for sp in ("random", "s1", "s2"):
    # the sampled test pairs come from the DEPLOYED build; the rewire does not touch labels or
    # the splitter, so both graphs are asked about the identical pair list.
    idx_pairs = None
    out["splits"][sp] = {}
    for name, extra in VARIANTS.items():
        b, cfg = GS.build(R, extra, sp, f"p2h_{name}_{sp}")
        g = b.graph
        if idx_pairs is None:
            g_np, _ = make_generators(cfg.seed)
            split = make_splitter(cfg).split(b.labels.pairs.numpy(), b.drug_dates, g_np)
            idx = np.asarray(split.test_idx)
            allp = b.labels.pairs.numpy()[idx]
            rng = np.random.default_rng(RNG_SEED)
            take = rng.choice(len(allp), size=min(SAMPLE, len(allp)), replace=False)
            idx_pairs = allp[np.sort(take)]
        deg = biomed_degree(g)
        indptr, indices = csr_undirected(g.edge_src.numpy(), g.edge_dst.numpy(), int(g.num_nodes))
        cache, reach = {}, np.zeros(len(idx_pairs), dtype=bool)
        for i, (a, bb) in enumerate(idx_pairs):
            a, bb = int(a), int(bb)
            if deg[a] == 0 or deg[bb] == 0:
                continue
            for x in (a, bb):
                if x not in cache: cache[x] = nbrs2(indptr, indices, x)
            reach[i] = np.intersect1d(cache[a], cache[bb], assume_unique=True).size > 0
        degok = int(((deg[idx_pairs[:, 0]] > 0) & (deg[idx_pairs[:, 1]] > 0)).sum())
        out["splits"][sp][name] = {"n_sampled": int(len(idx_pairs)),
                                   "both_degree_gt0": degok,
                                   "within_4_hops": int(reach.sum()),
                                   "frac_within_4_hops": float(reach.mean())}
        out["splits"][sp].setdefault("_reach", {})[name] = reach.copy()
        print(f"  {sp:<7} {name:<12} sampled {len(idx_pairs):>5,}  deg>0 both {degok:>5,}"
              f"  <=4 hops {int(reach.sum()):>5,} ({100*reach.mean():.2f}%)", flush=True)
    ra, rb = out["splits"][sp]["_reach"]["deployed"], out["splits"][sp]["_reach"]["p2_rewired"]
    d = out["splits"][sp]
    d["lost_by_rewire"] = int((ra & ~rb).sum())
    d["gained_by_rewire"] = int((~ra & rb).sum())
    d["delta_pp"] = 100.0 * (rb.mean() - ra.mean())
    del d["_reach"]
    print(f"  {sp:<7} {'Δ':<12} 재배선으로 끊긴 쌍 {d['lost_by_rewire']:>5,} / "
          f"새로 이어진 쌍 {d['gained_by_rewire']:>5,}  -> {d['delta_pp']:+.3f} pp", flush=True)

for sp, v in out["splits"].items():
    if len(v) < 2 + 3:
        raise SystemExit(f"INCOMPLETE for split {sp}: {sorted(v)}")

dest = ROOT / "results_local"; dest.mkdir(exist_ok=True)
(dest / "p2_hop_connectivity.json").write_text(json.dumps(out, indent=1))
print("\n->", dest / "p2_hop_connectivity.json")
