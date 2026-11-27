#!/usr/bin/env python3
"""Experiment A: build the degree-matched evaluation negatives, once, to a file.

WHY A FILE AND NOT A SAMPLER CALL. Every model in Table 1 has to be scored on the IDENTICAL
negatives or the comparison is between negative draws, not between models. The sampler is seeded,
but it is also called from inside each run, so a change anywhere upstream silently re-draws. This
writes the pairs once, stamps what produced them, and every scorer loads the same rows.

WHAT IS MATCHED. The replacement drug must be
  * a drug (never a non-drug node),
  * in the same seen/held-out class as the drug it replaces (unchanged from
    NegativeSampler.sample_corrupted_matched -- dropping it re-opens the audit-r7 A2 confound
    where #held-out endpoints alone separates positives from negatives),
  * in the same TRAIN-DEGREE DECILE, which is the new constraint,
  * not the other endpoint, and not a known pair.

Degree is `bincount(train_pairs.reshape(-1))`, byte-identical to the definition
eval_suite.propensity_baseline uses, so the degree baseline and the matching agree by
construction rather than by coincidence.

MEASURED CONSEQUENCE, reported per file. Under S1/S2 every held-out drug has train degree 0 --
they are held out of the train pairs by construction -- so for a corruption that must stay in
the held-out class the decile constraint is vacuous. It binds only on seen-endpoint corruptions
(about half the rows in S1) and on transductive, where every drug is seen. The script counts the
binding rows so the table can say how much of the eval the new constraint actually touched,
instead of implying it reshaped all of it.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ddi_pipeline.config import PipelineConfig
from ddi_pipeline.registry import autoload
from ddi_pipeline.stage0_data import load_stage0
from ddi_pipeline.stage1_split import NegativeSampler, make_splitter
from ddi_pipeline.utils import make_generators

DEGREE_NEG_SEED = 20261016          # new, fixed, and distinct from EVAL_NEG_SEED (20260801)


def load_cfg(path: Path):
    raw = json.loads(path.read_text())
    old = raw.get("project_root")
    if old and str(old) != str(ROOT):                      # a config saved on the cluster
        def remap(d):
            for k, v in list(d.items()):
                if isinstance(v, dict): remap(v)
                elif isinstance(v, str) and v.startswith(str(old)):
                    d[k] = str(ROOT) + v[len(str(old)):]
        remap(raw)
    cfg = PipelineConfig.from_dict(raw)
    cfg.device = "cpu"; cfg.train.progress = False
    return cfg


def build(cfg, n_bins: int, seed: int):
    bundle = load_stage0(cfg)
    g, lab = bundle.graph, bundle.labels
    g_np, _ = make_generators(cfg.seed)
    split = make_splitter(cfg).split(lab.pairs.numpy(), bundle.drug_dates, g_np)
    nd = int(g.num_drugs)

    pairs = lab.pairs.numpy()
    deg = np.bincount(pairs[np.asarray(split.train_idx)].reshape(-1),
                      minlength=nd).astype(np.int64)      # == propensity_baseline's deg

    train_pool = np.array(sorted(int(d) for d in split.train_drugs), dtype=np.int64)
    held_pool = np.array(sorted(int(d) for d in split.heldout_drugs), dtype=np.int64)
    held = set(int(x) for x in held_pool)

    # Deciles over the TRAIN pool's degrees. Held-out drugs are all degree 0 by construction, so
    # binning them against the train distribution would put every one of them in bin 0 and call
    # that a match; they are binned among themselves instead, which is honest about the fact that
    # the constraint cannot separate them.
    def bins_for(pool):
        if len(pool) == 0: return {}
        d = deg[pool]
        if len(np.unique(d)) < 2:                           # degenerate (e.g. all zero)
            return {int(x): 0 for x in pool}
        edges = np.unique(np.quantile(d, np.linspace(0, 1, n_bins + 1)))
        b = np.clip(np.searchsorted(edges, d, side="right") - 1, 0, len(edges) - 2)
        return {int(x): int(bi) for x, bi in zip(pool, b)}

    bin_tr, bin_he = bins_for(train_pool), bins_for(held_pool)
    members = {}
    for pool, bmap, tag in ((train_pool, bin_tr, "train"), (held_pool, bin_he, "held")):
        for d in pool:
            members.setdefault((tag, bmap[int(d)]), []).append(int(d))
    members = {k: np.array(v, dtype=np.int64) for k, v in members.items()}
    n_degenerate = sum(1 for k, v in members.items() if len(v) < 2)

    idx = np.asarray(split.test_idx)
    ph = pairs[idx][:, 0].astype(np.int64)
    pt = pairs[idx][:, 1].astype(np.int64)
    pos_y = lab.labels.numpy()[idx].astype(np.float32)

    rng = np.random.default_rng(seed)
    known = bundle.known_pairs
    nh = np.empty(len(ph), np.int64); nt = np.empty(len(ph), np.int64)
    n_fb = n_binding = n_victim_held = 0
    narrow = []
    for i in range(len(ph)):
        a0, b0 = int(ph[i]), int(pt[i])
        corrupt_head = rng.random() < 0.5                   # same coin as sample_corrupted_matched
        victim = a0 if corrupt_head else b0
        tag = "held" if victim in held else "train"
        bi = (bin_he if tag == "held" else bin_tr).get(victim, 0)
        cand = members.get((tag, bi), np.empty(0, np.int64))
        full = held_pool if tag == "held" else train_pool
        # "binding" means the decile actually NARROWED the admissible pool. Counting len(cand)>1
        # instead reports 100% even when the bin IS the whole pool, which is what happens for
        # held-out drugs: all 596 sit at degree 0, so their single bin contains all of them.
        if len(cand) < len(full):
            n_binding += 1
        n_victim_held += (tag == "held")
        narrow.append(len(cand) / max(1, len(full)))
        pair = None
        for _ in range(256):
            if len(cand) == 0: break
            r = int(rng.choice(cand))
            a, b = (r, b0) if corrupt_head else (a0, r)
            if a == b: continue
            key = (a, b) if a < b else (b, a)
            if key in known: continue
            pair = key; break
        if pair is None:                                    # relax the decile, keep the class
            pool = held_pool if tag == "held" else train_pool
            for _ in range(256):
                r = int(rng.choice(pool))
                a, b = (r, b0) if corrupt_head else (a0, r)
                if a == b: continue
                key = (a, b) if a < b else (b, a)
                if key in known: continue
                pair = key; break
            n_fb += 1
        if pair is None:
            raise RuntimeError(f"row {i}: no admissible negative even after relaxing the decile")
        nh[i], nt[i] = pair

    meta = dict(split=cfg.split_kind, cfg_seed=int(cfg.seed), neg_seed=int(seed), n_bins=n_bins,
                n_rows=int(len(ph)), n_binding=int(n_binding), n_decile_fallback=int(n_fb),
                n_victim_heldout=int(n_victim_held),
                mean_pool_narrowing=round(float(np.mean(narrow)), 4),
                n_degenerate_bins=int(n_degenerate),
                n_train_drugs=int(len(train_pool)), n_heldout_drugs=int(len(held_pool)),
                heldout_degree_all_zero=bool(len(held_pool) and deg[held_pool].max() == 0),
                degree_def="bincount(train_pairs.reshape(-1))  == eval_suite.propensity_baseline")
    return dict(ph=ph, pt=pt, pos_y=pos_y, nh=nh, nt=nt, deg=deg), meta


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="a run's best.config.json (gives split+seed)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--bins", type=int, default=10)
    ap.add_argument("--neg-seed", type=int, default=DEGREE_NEG_SEED)
    a = ap.parse_args(argv)
    autoload()
    cfg = load_cfg(Path(a.config))
    arr, meta = build(cfg, a.bins, a.neg_seed)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **arr, meta=json.dumps(meta))
    print(json.dumps(meta, indent=1))
    print(f"[degneg] -> {a.out}")
    pct = 100.0 * meta["n_binding"] / max(1, meta["n_rows"])
    vh = 100.0 * meta["n_victim_heldout"] / max(1, meta["n_rows"])
    print(f"[degneg] 디사일이 후보 풀을 실제로 좁힌 행: {meta['n_binding']:,}/{meta['n_rows']:,} ({pct:.1f}%)")
    print(f"[degneg] 치환 대상이 held-out 인 행: {meta['n_victim_heldout']:,} ({vh:.1f}%)"
          + ("   <- 이 행들은 held-out 이 전부 degree 0 이라 제약이 걸리지 않습니다"
             if meta["heldout_degree_all_zero"] else ""))
    print(f"[degneg] 평균 풀 축소율: {meta['mean_pool_narrowing']}  (1.0 = 전혀 안 좁힘)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
