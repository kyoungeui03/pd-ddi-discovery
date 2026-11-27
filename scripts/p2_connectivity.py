#!/usr/bin/env python3
"""P2's mandatory co-measurement: the rewired graph's test-pair connectivity.

docs/P_EXPERIMENTS.md section 8 requires this and it was never written: `results/graph_stats.json`
carries `deployed`, `b3`, `e1`, `e2`, `e3` and no rewired variant. Without it the P2 contrast is
confounded -- a drop could be a connectivity drop rather than a content drop.

Reuses scripts/graph_stats.py's builder so the graph is constructed through the same path the
trained arms used, and the rewire seed is the one the runs recorded (20261030).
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
P2 = DEPLOYED + " --rewire-drug-gene both"
VARIANTS = {"deployed": DEPLOYED, "p2_rewired": P2}

R = GS._load()
from ddi_pipeline.propagation_kg import connectivity_strata_masks
from ddi_pipeline.stage1_split import make_splitter
from ddi_pipeline.utils import make_generators

out = {"variants": {}, "splits": {}}
for name, extra in VARIANTS.items():
    b, _ = GS.build(R, extra, "s1", f"p2c_{name}")
    g = b.graph
    deg = GS.drug_deg(g)
    p = b.labels.pairs.numpy()
    iso = (deg[p[:, 0]] == 0) | (deg[p[:, 1]] == 0)
    out["variants"][name] = {"edges": int(len(g.edge_src)), "nodes": int(g.num_nodes),
                             "drugs": int(g.num_drugs),
                             "drugs_degree0": int((deg == 0).sum()),
                             "labelled_pairs": int(len(p)),
                             "pairs_unreachable": int(iso.sum())}
    print(f"  {name:<12} edges {len(g.edge_src):>10,}  deg0 drugs {int((deg==0).sum()):>7,}"
          f"  unreachable pairs {int(iso.sum()):>8,}", flush=True)

for sp in ("random", "s1", "s2"):
    out["splits"][sp] = {}
    for name, extra in VARIANTS.items():
        b, cfg = GS.build(R, extra, sp, f"p2c_sp_{name}_{sp}")
        g_np, _ = make_generators(cfg.seed)
        split = make_splitter(cfg).split(b.labels.pairs.numpy(), b.drug_dates, g_np)
        idx = np.asarray(split.test_idx)
        m = connectivity_strata_masks(b.graph, b.labels, idx)
        c = int(np.asarray(m["connected"], bool).sum())
        out["splits"][sp][name] = {"test_rows": int(len(idx)), "connected": c,
                                   "isolated": int(len(idx) - c)}
        print(f"  {sp:<7} {name:<12} test {len(idx):>7,}  connected {c:>7,}"
              f"  ({100*c/len(idx):.2f}%)", flush=True)
    d = out["splits"][sp]
    a, bb = d["deployed"], d["p2_rewired"]
    d["delta_connected"] = bb["connected"] - a["connected"]
    d["delta_connected_pct"] = 100.0 * (bb["connected"] - a["connected"]) / a["test_rows"]
    print(f"  {sp:<7} {'Δconnected':<12} {d['delta_connected']:+7,} "
          f"({d['delta_connected_pct']:+.3f} pp of test)", flush=True)

missing = [k for k in VARIANTS if k not in out["variants"]]
missing += [f"{sp}/{k}" for sp, v in out["splits"].items() for k in VARIANTS if k not in v]
if missing:
    raise SystemExit("INCOMPLETE: a build was skipped -- argparse or stage0 exited "
                     f"silently. missing: {missing}")

dest = ROOT / "results_local"
dest.mkdir(exist_ok=True)
(dest / "p2_connectivity.json").write_text(json.dumps(out, indent=1))
print("\n->", dest / "p2_connectivity.json")
