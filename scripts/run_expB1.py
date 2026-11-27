#!/usr/bin/env python3
"""Experiment B1: the shortcut-only logistic regression, scored on the models' own eval set.

The question is how far you get on this test set WITHOUT any graph reasoning -- using only what
is directly observable about each endpoint and each axis. If this lands near the GNN, the graph
bought little.

Features per (pair, axis k), all computed from the TRAIN split only:
    solo_a, solo_b      does SIDER document axis k for that drug ALONE (0/1) -- SliceOracle.solo,
                        the same array the de-obvious slicing uses, not a second definition
    kdeg_a, kdeg_b      that drug's count of axis-k interactions among TRAIN labels
    deg_a,  deg_b       log1p of that drug's total TRAIN degree -- identical definition to
                        eval_suite.propensity_baseline
    base_k              axis k's prevalence among TRAIN positives

Pairs are unordered, so each paired feature enters as (min, max) rather than (a, b): indexing by
canonical order would make the model's answer depend on which drug happens to have the smaller
node id, which is not a property of the pair.

TWO THINGS A READER OF THESE NUMBERS NEEDS.

Train/test feature shift is real and is not a bug. Under S1/S2 a held-out drug has train degree
0 and zero axis-k counts by construction, so for the test pairs that touch one, four of the
seven features are identically zero -- information the training rows always had. The shortcut
baseline is SUPPOSED to be blind there; that is what makes it the right comparison under an
inductive split. It also means the strong separation on train (mean 0.91 vs 0.08) says nothing
about the test number and must not be quoted as if it did.

The fit is plain gradient descent, not sklearn, because the cluster venv has no scipy/sklearn.
300 steps on standardised features with L2; the printed train means are the convergence check.

Trained on train-split positives against one matched negative each, then scored on the test set
under BOTH negative regimes, emitting the same columns as score_expA.py so the rows concatenate.
No GPU.
"""
from __future__ import annotations
import argparse, csv, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from ddi_pipeline.config import PipelineConfig
from ddi_pipeline.eval_suite import per_axis_metrics, ranking_metrics
from ddi_pipeline.registry import autoload
from ddi_pipeline.slices import SliceOracle
from ddi_pipeline.stage0_data import load_stage0
from ddi_pipeline.stage1_split import NegativeSampler, eval_neg_rng, make_splitter
from ddi_pipeline.utils import make_generators
from score_expA import COLS, remap_root


def featurize(ph, pt, solo, kdeg, lgdeg, base, K):
    """-> [n, K, F]. Symmetric in (a, b) by construction."""
    n = len(ph)
    sa, sb = solo[ph].astype(np.float32), solo[pt].astype(np.float32)        # [n, K]
    ka, kb = kdeg[ph].astype(np.float32), kdeg[pt].astype(np.float32)        # [n, K]
    da, db = lgdeg[ph].astype(np.float32), lgdeg[pt].astype(np.float32)      # [n]
    f = [np.minimum(sa, sb), np.maximum(sa, sb),
         np.minimum(ka, kb), np.maximum(ka, kb),
         np.repeat(np.minimum(da, db)[:, None], K, 1),
         np.repeat(np.maximum(da, db)[:, None], K, 1),
         np.repeat(base[None, :], n, 0)]
    return np.stack(f, axis=-1)


def fit_lr(X, y, iters=300, lr=0.5, l2=1e-4):
    """Plain logistic regression by gradient descent -- scipy is not on the cluster venv."""
    mu, sd = X.mean(0), X.std(0); sd[sd == 0] = 1.0
    Xs = (X - mu) / sd
    Xs = np.hstack([Xs, np.ones((len(Xs), 1), np.float32)])
    w = np.zeros(Xs.shape[1], np.float64)
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-np.clip(Xs @ w, -30, 30)))
        g = Xs.T @ (p - y) / len(y) + l2 * np.r_[w[:-1], 0.0]
        w -= lr * g
    return w, mu, sd


def apply_lr(X, w, mu, sd):
    Xs = np.hstack([(X - mu) / sd, np.ones((len(X), 1), np.float32)])
    return 1.0 / (1.0 + np.exp(-np.clip(Xs @ w, -30, 30)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--degneg")
    ap.add_argument("--out", required=True)
    ap.add_argument("--slice-source", default="sider")
    a = ap.parse_args(argv)

    autoload()
    cfg = PipelineConfig.from_dict(remap_root(json.loads(Path(a.config).read_text())))
    cfg.device = "cpu"; cfg.train.progress = False
    bundle = load_stage0(cfg)
    g, lab = bundle.graph, bundle.labels
    g_np, _ = make_generators(cfg.seed)
    split = make_splitter(cfg).split(lab.pairs.numpy(), bundle.drug_dates, g_np)
    sampler = NegativeSampler(cfg, bundle.known_pairs, split.train_drugs, bundle.drug_axis_profile)
    sampler.attach_heldout_pool(split.heldout_drugs)

    pairs, labels = lab.pairs.numpy(), lab.labels.numpy()
    nd, K = int(g.num_drugs), int(lab.n_axes)
    tr = np.asarray(split.train_idx)

    lgdeg = np.log1p(np.bincount(pairs[tr].reshape(-1), minlength=nd).astype(np.float64))
    kdeg = np.zeros((nd, K), np.float64)
    for col in range(2):
        np.add.at(kdeg, pairs[tr][:, col], labels[tr] > 0)
    base = (labels[tr] > 0).mean(0).astype(np.float64)
    oracle = SliceOracle.from_parquet(bundle, a.slice_source, root=str(ROOT), scheme="3way")
    solo = np.asarray(oracle.solo).astype(np.float64)                       # [num_drugs, K]

    # ---- train on the train split, one matched negative per positive ----------------
    rng_tr = np.random.default_rng(int(cfg.seed) + 991)
    tph, tpt = pairs[tr][:, 0], pairs[tr][:, 1]
    tnh, tnt = sampler.sample_corrupted(tph, tpt, rng_tr)
    tpy = (labels[tr] > 0)
    Xp = featurize(tph, tpt, solo, kdeg, lgdeg, base, K)
    Xn = featurize(tnh, tnt, solo, kdeg, lgdeg, base, K)
    # one row per (pair, TRUE axis) for positives; the paired negative at those same axes
    rr, kk = np.nonzero(tpy)
    X = np.vstack([Xp[rr, kk], Xn[rr, kk]]).astype(np.float64)
    y = np.r_[np.ones(len(rr)), np.zeros(len(rr))]
    w, mu, sd = fit_lr(X, y)
    # A silent NaN here reaches per_axis_metrics, trips its non-finite guard, and every metric
    # comes back NaN with no sign of why. Fail where the problem is instead.
    assert np.isfinite(X).all(), "features non-finite"
    assert np.isfinite(w).all(), f"logistic weights diverged: {w}"
    _p = apply_lr(X, w, mu, sd)
    print(f"[B1] trained on {len(y):,} rows, {X.shape[1]} features; "
          f"mean(pos)={_p[y==1].mean():.4f} mean(neg)={_p[y==0].mean():.4f}")

    # ---- score the test set under both regimes --------------------------------------
    idx = np.asarray(split.test_idx)
    ph, pt = pairs[idx][:, 0], pairs[idx][:, 1]
    pos_y = labels[idx].astype(np.float32)
    regimes = {"random_matched": sampler.sample_corrupted_matched(ph, pt, eval_neg_rng("test"))}
    if a.degneg:
        z = np.load(a.degneg, allow_pickle=True)
        m = json.loads(str(z["meta"]))
        if m["split"] != cfg.split_kind or int(m["cfg_seed"]) != int(cfg.seed):
            raise SystemExit(f"negatives file is {m['split']}/seed{m['cfg_seed']}, config is "
                             f"{cfg.split_kind}/seed{cfg.seed}")
        if not (np.array_equal(z["ph"], ph) and np.array_equal(z["pt"], pt)):
            raise SystemExit("negatives file positives do not match this split's test rows")
        regimes["degree_matched"] = (z["nh"], z["nt"])

    Xpos = featurize(ph, pt, solo, kdeg, lgdeg, base, K)
    pos_s = apply_lr(Xpos.reshape(-1, Xpos.shape[-1]), w, mu, sd).reshape(len(ph), K)
    n_ax = int((pos_y > 0).any(0).sum())
    print(f"[B1] test {len(ph):,} rows | pos cells {int((pos_y>0).sum()):,} | "
          f"axes with a positive {n_ax}/{K} | pos_s finite "
          f"{int(np.isfinite(pos_s).sum()):,}/{pos_s.size:,}")
    assert n_ax > 0, "no axis has a positive -- the macro would be over an empty set"
    assert np.isfinite(pos_s).all(), "pos_s has non-finite entries"
    row_slice, mixed = oracle.row_slices(ph, pt, pos_y)
    mixed = np.asarray(mixed, dtype=bool)
    strata = {"all": np.ones(len(ph), bool)}
    for s in sorted(set(str(x) for x in row_slice[~mixed])):
        strata[s] = (~mixed) & np.array([str(x) == s for x in row_slice])
    if mixed.any(): strata["mixed"] = mixed

    rows = []
    for neg_type, (nh, nt) in regimes.items():
        Xneg = featurize(nh, nt, solo, kdeg, lgdeg, base, K)
        neg_s = apply_lr(Xneg.reshape(-1, Xneg.shape[-1]), w, mu, sd).reshape(len(nh), K)
        for st, mask in strata.items():
            n = int(mask.sum())
            if n == 0: continue
            _m = per_axis_metrics(pos_s, neg_s, pos_y, row_mask=mask)
            # per_axis_metrics returns the macro FLAT, not under "overall" -- falling back
            # to {} silently produced an all-NaN table that looked like a modelling result.
            ov = _m.get("overall", _m)
            # hits@K is an AXIS ranking within each positive row and lives in
            # ranking_metrics, not per_axis_metrics; without this the requested
            # hits_at_10 column is NaN for every row.
            rk = ranking_metrics(pos_s, pos_y, row_mask=mask)
            rows.append({"experiment": "B1", "model": "shortcut_logreg", "variant": "b1",
                         "split": cfg.split_kind, "seed": int(cfg.seed), "neg_type": neg_type,
                         "stratum": st,
                         "roc_auc": round(float(ov.get("auroc", float("nan"))), 6),
                         "pr_auc": round(float(ov.get("aupr", float("nan"))), 6),
                         "p_at_50": round(float(ov.get("ap50", float("nan"))), 6),
                         "hits_at_10": round(float(rk.get("hits@10", float("nan"))), 6),
                         "n_pos": n, "n_neg": n, "best_epoch": "",
                         "config_path": str(a.config), "checkpoint_path": ""})
        print(f"[B1] {neg_type:<16}" + "  ".join(
            f"{r['stratum']}={r['roc_auc']:.4f}" for r in rows if r["neg_type"] == neg_type))

    # ---- the degree-only baseline: the request's OWN check on the matched negatives --------
    # "degree 기준선의 ROC-AUC가 0.5 근처로 떨어지면 매칭 제대로 된 것." Same predictor as
    # eval_suite.propensity_baseline -- log1p(train degree) summed over the pair -- broadcast
    # across axes because it carries no axis term. Read the S2 row with care: there BOTH
    # endpoints are held out, so every pair AND every negative scores log1p(0)+log1p(0)=0.
    # The 0.5 it prints is DEGENERATE (all ties), not evidence about the matching.
    dpos = np.repeat((lgdeg[ph] + lgdeg[pt])[:, None], K, axis=1)
    for neg_type, (nh, nt) in regimes.items():
        dneg = np.repeat((lgdeg[nh] + lgdeg[nt])[:, None], K, axis=1)
        tie = bool(np.ptp(np.r_[dpos.ravel(), dneg.ravel()]) == 0)
        for st, mask in strata.items():
            n = int(mask.sum())
            if n == 0: continue
            _m = per_axis_metrics(dpos, dneg, pos_y, row_mask=mask)
            ov = _m.get("overall", _m)
            rk = ranking_metrics(dpos, pos_y, row_mask=mask)
            rows.append({"experiment": "A", "model": "degree_baseline",
                         "variant": "degree_degenerate" if tie else "degree",
                         "split": cfg.split_kind, "seed": int(cfg.seed), "neg_type": neg_type,
                         "stratum": st,
                         "roc_auc": round(float(ov.get("auroc", float("nan"))), 6),
                         "pr_auc": round(float(ov.get("aupr", float("nan"))), 6),
                         "p_at_50": round(float(ov.get("ap50", float("nan"))), 6),
                         "hits_at_10": round(float(rk.get("hits@10", float("nan"))), 6),
                         "n_pos": n, "n_neg": n, "best_epoch": "",
                         "config_path": str(a.config), "checkpoint_path": ""})
        print(f"[deg] {neg_type:<16}all={rows[-len(strata)]['roc_auc']:.4f}"
              + ("  (ALL TIES -- degenerate, not a matching check)" if tie else ""))

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    new = not Path(a.out).exists()
    with open(a.out, "a", newline="") as f:
        wtr = csv.DictWriter(f, fieldnames=COLS)
        if new: wtr.writeheader()
        wtr.writerows(rows)
    print(f"[B1] {len(rows)} rows -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
