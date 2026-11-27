#!/usr/bin/env python3
"""deobvious_bootstrap.py -- paired bootstrap CIs for the per-slice de-obviousness tables.

WHY. eval_deobvious.py reports point estimates only. On the emergent slice those rest on 1,021
rows (S1) and 160 rows (S2), and the observed OURS-vs-knowddi gaps there are +0.0094 (matched)
and -0.0070 (default) macro AUROC. Two readings fit that equally well -- "the regimes disagree"
and "both numbers are zero" -- and a point estimate cannot separate them. This supplies the
variance that can.

FOUR THINGS IT REFUSES TO DO SILENTLY
  1. Pair unpaired runs. Every tag must have been scored on the identical test rows in the
     identical order; evaluate_tag rebuilds the split from the seed inside each tag's OWN
     best.config.json, so a stray seed yields a different test set and differencing across it
     would understate the variance and manufacture significance. Checked on (ph, pt, test_idx).
  2. Compare models against DIFFERENT negatives. Within one regime every tag must also share
     (nh, nt): the corrupted negative is half of every score pair, so two models scored against
     different negatives are not comparable at all, bootstrap or no bootstrap. This is a fairness
     check that happens to also be a pairing precondition, and nothing else in the pipeline makes
     it. Checked, and fatal.
  3. Trust its own metric code. The point estimate recomputed here must reproduce the value
     eval_deobvious.py wrote to json to 1e-9 or it exits. AUROC/AUPR are IMPORTED from
     ddi_pipeline, so only the macro-over-axes loop is re-implemented -- and that loop is exactly
     what the self-check pins. A bootstrap that quietly measures a different quantity than the
     table it annotates is the failure this prevents.
  4. Compare the two regimes on different rows. `matched` drops rows whose negative could not be
     resampled into the slice within --tries draws; `default` drops none. The cross-regime test
     therefore runs on the INTERSECTION and prints what that costs.

The sampling unit is the ROW (a positive and its one axis-matched negative travel together),
matching eval_suite._auroc_boot. A pair's axes are correlated -- same two drugs, same subgraph,
same embedding -- so resampling (row, axis) cells would treat one pair's 3 axes as 3 independent
observations and understate the variance. CIs are percentile; the two-sided p carries the +1
correction so it is floored at 2/(B+1) rather than reported as zero.

USAGE
    python scripts/eval_deobvious.py --tags ... --sider sider \
        --out results/deobvious_s1/deobvious_sider.json --dump-scores dumps/s1
    python scripts/deobvious_bootstrap.py --dump-dir dumps/s1 \
        --json results/deobvious_s1/deobvious_sider.json --ref <OURS_TAG> \
        [--slices emergent obvious] [-B 2000] [--out boot_s1.json]
    python scripts/deobvious_bootstrap.py --selftest        # no data needed

COST is O(B * n_axes * n_tags * m log m); the big slices are ~30x the emergent one, so --slices
defaults to the two that carry the argument. Widen it deliberately.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

try:
    from ddi_pipeline.eval_suite import roc_auc_score_np, ap_at_k  # noqa: E402
    from ddi_pipeline.utils import average_precision              # noqa: E402
except ImportError as _e:                                          # pragma: no cover
    raise SystemExit(
        f"cannot import the pipeline metrics ({_e}).\n"
        "This script deliberately IMPORTS roc_auc_score_np / average_precision / ap_at_k\n"        "instead of reimplementing them, so it must run in the pipeline env.\n"
        "reimplementing them, so it must run in the pipeline env. It needs no GPU.")

# Known slice names across both schemes. `--slices all` resolves against what the DUMP actually
# contains rather than this tuple, so a 3way run does not spend a bootstrap on an empty
# obvious_partial and a 4way run does not quietly omit it.
SLICES = ("emergent", "obvious", "obvious_partial", "unknown", "non_obvious")

# THE TWO-WAY CONTRAST, AND WHY IT NEEDS NO RE-SAMPLING.
#
# The reporting question is obvious vs NOT-obvious, where obvious = at least one endpoint is in
# SIDER and documents this axis, and non-obvious is everything else = emergent + unknown. That is
# a strict collapse of the existing 3-way labels, so it can be produced by relabelling rows rather
# than by re-running the matched-negative sampler.
#
# The matching survives the collapse. A matched negative for an `emergent` positive was drawn to
# be `emergent`, and one for an `unknown` positive to be `unknown`; both are non-obvious, so the
# union of the two matched sets is a valid matched set for the union of the slices. Re-sampling
# would only redraw the same population with a different RNG stream and would make the two-way
# numbers gratuitously incomparable to the three-way ones they are collapsed from.
MERGE_NONOBVIOUS = ("emergent", "unknown")
REGIMES = ("matched", "default")


# --------------------------------------------------------------------------- #
# ------------------------------------------------------------------ the agreed metric set
# ROC-AUC / PR-AUC / AP@K / Hits@N / MRR. F1, accuracy and kappa are deliberately absent: they
# need a decision threshold, and on a 1:1 matched slice the threshold that maximises them is an
# artefact of the matching ratio rather than a property of the model. h2h_report.py still carries
# them and should be brought in line.
#
# The slice is PAIRED -- m positives against m matched negatives -- so the ranking metrics are
# computed over the 2m combined scores, which is the only ranking that exists here. Hits@N is
# reported at N = m/10 (top decile) rather than a fixed 10, because a fixed N means something
# different on a 108-row slice than on a 30,000-row one and the slices differ by 300x.
# MRR IS DELIBERATELY ABSENT. Measured on this slice structure: a PERFECT ranking scores 0.052
# and a random one 0.040, because with m positives among 2m items the mean reciprocal rank is
# bounded by ~ln(m)/m regardless of how good the ordering is. MRR answers "how far down is the one
# right answer", which is not the question a 1:1 matched slice poses. Reporting a metric that
# cannot separate perfect from random would be padding the table.
#
# AUROC already IS the paired win rate here (1:1 matching makes them the same quantity), so ap50
# and hits10pct are the two that add information: both describe the TOP of the list, which AUROC
# averages over.
RANKING_METRICS = ("ap50", "hits10pct")


def _metric_value(metric, label, score, m):
    if metric == "auroc":
        return roc_auc_score_np(label, score)
    if metric == "aupr":
        return average_precision(label, score)
    order = np.argsort(-score, kind="mergesort")
    ranked = label[order]
    if metric == "hits10pct":
        k = max(1, int(round(0.10 * len(ranked))))
        return float(ranked[:k].sum() / min(m, k))
    if metric == "ap50":
        # IMPORTED, NOT REIMPLEMENTED -- and this is why the module has that rule. A hand-written
        # version scored 0.7898 where eval_suite scored 0.7255 on the same rows, and self_check
        # caught it exactly as designed. The canonical definition is EmerGNN's AP@k: labels in the
        # top k over k, with k = n//2, and a tie group straddling position k contributing its
        # PREVALENCE rather than being ordered positives-first. Reproducing that from the
        # description is precisely the kind of thing that silently drifts.
        # Note the argument order: ap_at_k takes (scores, labels).
        return float(ap_at_k(score, label))
    raise ValueError(f"unknown metric {metric!r}")


def macro(pos_s, neg_s, pos_y, rows, metric):
    """Macro over axes with >=1 positive -- a faithful copy of per_axis_metrics' macro.

    Mirrors it exactly: axes with no positive are skipped; an axis carrying ANY non-finite score
    contributes nothing (never a fabricated 1.0 -- see the NON-FINITE GUARD there); the mean is
    unweighted over the axes that survived, so a thin axis counts as much as the head. The
    --json self-check in main() is what proves this copy has not drifted.
    """
    P, N, Y = pos_s[rows], neg_s[rows], pos_y[rows]
    vals = []
    for r in range(Y.shape[1]):
        idx = Y[:, r] > 0
        m = int(idx.sum())
        if m == 0:
            continue
        score = np.concatenate([P[idx, r], N[idx, r]])
        if not np.isfinite(score).all():
            continue
        label = np.concatenate([np.ones(m), np.zeros(m)])
        v = _metric_value(metric, label, score, m)
        if np.isfinite(v):
            vals.append(v)
    return float(np.mean(vals)) if vals else float("nan")


def make_resampler(kind: str, ph: np.ndarray, pt: np.ndarray, rng):
    """Return draw(rows) -> resampled row indices, for the requested sampling unit.

    "row"   the historical unit: a positive and its one axis-matched negative travel together
            (eval_suite._auroc_boot does the same). Rows are treated as independent, which they
            are not: every pair that contains amiodarone shares that drug's embedding, its
            subgraph and whatever its degree buys, so a row bootstrap understates the variance
            of any statistic read over drugs.

    "drug"  the VERTEX (pigeonhole) bootstrap for dyadic data -- Owen (2007) "The pigeonhole
            bootstrap", and Aronow, Samii & Assenova (2015) for dyadic regression. Resample the
            DRUG set once with replacement; a pair (i,j) then enters the replicate with
            multiplicity cnt[i] * cnt[j]. This is the right unit here because the clusters
            OVERLAP: a pair belongs to two drugs at once, so it cannot be partitioned into
            clusters and an ordinary one-way cluster bootstrap is not defined for it. Because
            E[cnt_i] = 1 and the counts of two distinct drugs are very nearly independent, the
            replicate's expected size is len(rows) -- the unit changes, the sample size does not.
    """
    if kind == "row":
        def draw(rows):
            return rows[rng.integers(0, len(rows), len(rows))]
        return draw
    if kind != "drug":
        raise ValueError(f"--cluster must be row|drug, got {kind!r}")
    n_nodes = int(max(ph.max(), pt.max())) + 1

    def draw(rows):
        h, t = ph[rows], pt[rows]
        drugs = np.unique(np.concatenate([h, t]))
        cnt = np.bincount(rng.choice(drugs, size=drugs.size, replace=True),
                          minlength=n_nodes)
        w = cnt[h].astype(np.int64) * cnt[t].astype(np.int64)
        if not w.any():            # every drug missed; degenerate draw, fall back to the rows
            return rows
        return np.repeat(rows, w)
    return draw


def bh(p):
    """Benjamini-Hochberg q-values, input order preserved."""
    p = np.asarray(p, float)
    q = np.full(p.shape, np.nan)
    idx = np.nonzero(np.isfinite(p))[0]
    if idx.size == 0:
        return q
    o = idx[np.argsort(p[idx], kind="mergesort")]
    n = len(o)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        prev = min(prev, p[o[i]] * n / (i + 1))
        q[o[i]] = prev
    return q


def two_sided(d):
    """Two-sided bootstrap p for H0: delta = 0, with the +1 correction (floored at 2/(B+1))."""
    d = np.asarray(d)
    d = d[np.isfinite(d)]
    B = len(d)
    if B == 0:
        return float("nan")
    return float(min(1.0, 2 * min((1 + (d <= 0).sum()) / (B + 1),
                                  (1 + (d >= 0).sum()) / (B + 1))))


# --------------------------------------------------------------------------- #
def load_and_verify(dump_dir: Path, ref: str, only: list = None,
                    merge_nonobvious: bool = False):
    """Load every dump and establish the preconditions a paired bootstrap needs. Fatal on failure.

    `only` restricts the glob to an explicit tag list. Without it the DIRECTORY is the tag list,
    and a previous run's npz files re-enter the comparison silently -- measured: emergnn and the
    bf16 twin, both deliberately removed from the job's TAGS, were still read from Aug-15 dumps and
    aborted the bootstrap with "UNFAIR COMPARISON ... nh differs on 4,320 of 6,241 rows".
    """
    tags = sorted({f.name.split("__")[0] for f in dump_dir.glob("*__matched.npz")})
    if only:
        want = set(only)
        missing = want - set(tags)
        if missing:
            raise SystemExit(f"--tags names {sorted(missing)} but {dump_dir} has no dump for them; "
                             f"present: {tags}")
        dropped = [t for t in tags if t not in want]
        if dropped:
            print(f"[boot] --tags: ignoring {len(dropped)} dump(s) not in this run: {dropped}",
                  flush=True)
        tags = [t for t in tags if t in want]
    if not tags:
        raise SystemExit(f"no *__matched.npz dumps in {dump_dir}")
    if ref not in tags:
        raise SystemExit(f"--ref {ref!r} not among dumped tags: {tags}")
    tags = [ref] + [t for t in tags if t != ref]

    Z = {}
    for t in tags:
        for rg in REGIMES:
            p = dump_dir / f"{t}__{rg}.npz"
            if not p.exists():
                raise SystemExit(f"missing dump {p} -- re-run eval_deobvious with --dump-scores")
            Z[(t, rg)] = np.load(p, allow_pickle=False)

    # FIELD CONTRACT, CHECKED BEFORE USE. A dump written by an eval_deobvious older than the
    # nh/nt addition raised `KeyError: nh is not a file in the archive` from inside a comparison,
    # 14 minutes into a job, with no hint of the cause. Name the missing fields and the remedy.
    REQUIRED = ("pos_s", "neg_s", "pos_y", "row_slice", "mixed", "extra_ok",
                "ph", "pt", "nh", "nt", "test_idx", "seed", "slice_source")
    for (t_, rg), z in Z.items():
        miss = [k for k in REQUIRED if k not in z.files]
        if miss:
            raise SystemExit(
                f"{t_}/{rg} dump is missing {miss}. It was written by an eval_deobvious.py that "
                f"predates those fields -- nh/nt carry the corrupted negatives, which is what the "
                f"fairness check compares. Re-run the scoring step with the current "
                f"scripts/eval_deobvious.py; the dumps cannot be repaired after the fact.")

    base = Z[(ref, "matched")]
    if merge_nonobvious:
        # `base` and every Z entry are NpzFile handles -- lazy, and READ-ONLY. Assigning into one
        # raises TypeError, which is what killed all three jobs. Only `base["row_slice"]` is ever
        # read for slicing (the two call sites below), so nothing needs to be written back into Z
        # at all: shadowing `base` with a plain dict is enough, and it materialises exactly one
        # dump's arrays rather than every tag's.
        rs = np.asarray(base["row_slice"]).astype(object).copy()
        n_before = {s_: int((rs == s_).sum()) for s_ in SLICES if (rs == s_).any()}
        rs[np.isin(rs, MERGE_NONOBVIOUS)] = "non_obvious"
        base = {k: base[k] for k in base.files}
        base["row_slice"] = rs
        print(f"[slices] 2-way: {n_before} -> "
              f"{{'obvious': {int((rs=='obvious').sum())}, "
              f"'non_obvious': {int((rs=='non_obvious').sum())}}}")
    # (1) same rows, everywhere
    for t in tags:
        for rg in REGIMES:
            z = Z[(t, rg)]
            for k in ("ph", "pt", "test_idx"):
                if not np.array_equal(z[k], base[k]):
                    raise SystemExit(
                        f"NOT PAIRED: {t}/{rg} has a different `{k}` than {ref}/matched "
                        f"(n={len(z[k])} vs {len(base[k])}, seed {int(z['seed'])} vs "
                        f"{int(base['seed'])}). These runs used different splits or seeds; a "
                        f"paired bootstrap over them is invalid. Re-run them on one seed.")
    # (2) same negatives WITHIN a regime -- otherwise the models were not even scored against
    #     the same problem, and no amount of resampling repairs that
    for rg in REGIMES:
        ref_z = Z[(ref, rg)]
        for t in tags[1:]:
            z = Z[(t, rg)]
            for k in ("nh", "nt"):
                if not np.array_equal(z[k], ref_z[k]):
                    n_diff = int((z[k] != ref_z[k]).sum())
                    raise SystemExit(
                        f"UNFAIR COMPARISON: {t}/{rg} was scored against different negatives "
                        f"than {ref}/{rg} ({k} differs on {n_diff:,} of {len(z[k]):,} rows). "
                        f"The corrupted negative is half of every score pair, so these tables "
                        f"are not comparable. Most likely the tags were trained with different "
                        f"negative-sampling config; re-run the eval under one.")
            if not np.array_equal(z["extra_ok"], ref_z["extra_ok"]):
                raise SystemExit(
                    f"{t}/{rg} kept a different row set than {ref}/{rg} (extra_ok differs on "
                    f"{int((z['extra_ok'] != ref_z['extra_ok']).sum()):,} rows). Slice-matched "
                    f"resampling is seeded from cfg.seed and must be identical across tags.")
    # (3) one slice definition per table
    srcs = {str(Z[(t, rg)]["slice_source"]) for t in tags for rg in REGIMES}
    if len(srcs) > 1:
        raise SystemExit(f"dumps mix slice sources {srcs} -- the slice definition itself differs, "
                         f"so these rows cannot go in one table.")
    print(f"[verify] OK -- {len(tags)} tags share {len(base['ph']):,} test rows, identical "
          f"negatives in both regimes")
    print(f"[verify] seed={int(base['seed'])}  split={str(base['split_kind'])}  "
          f"source={srcs.pop()}")
    return Z, tags, base


def self_check(Z, tags, base, jpath, slices, metrics):
    """Recomputed point estimates must equal the published ones to 1e-9, or exit."""
    jrows = {r["tag"]: r for r in json.load(open(jpath)) if "error" not in r}
    row_slice, mixed = base["row_slice"], base["mixed"]
    worst, n = 0.0, 0
    for t in tags:
        if t not in jrows:
            raise SystemExit(f"tag {t} is dumped but absent from {jpath}")
        for rg in REGIMES:
            z = Z[(t, rg)]
            for s in slices:
                m = (row_slice == s) & ~mixed & z["extra_ok"]
                if not m.any():
                    continue
                rows = np.nonzero(m)[0]
                for met in metrics:
                    got = macro(z["pos_s"], z["neg_s"], z["pos_y"], rows, met)
                    want = (jrows[t]["regimes"][rg].get(s) or {}).get(met, np.nan)
                    if not np.isfinite(want):
                        continue
                    n += 1
                    worst = max(worst, abs(got - want))
                    if abs(got - want) > 1e-9:
                        raise SystemExit(
                            f"SELF-CHECK FAILED {t}/{rg}/{s}/{met}: recomputed {got:.12f} != "
                            f"published {want:.12f}. The macro re-implementation has drifted from "
                            f"per_axis_metrics; fix it before trusting any CI below.")
    print(f"[self-check] OK -- {n} published point estimates reproduced, max |delta| = {worst:.2e}")


# --------------------------------------------------------------------------- #
def run(a):
    D = Path(a.dump_dir)
    Z, tags, base = load_and_verify(D, a.ref, only=getattr(a, 'tags', None),
                                    merge_nonobvious=a.merge_nonobvious)
    row_slice, mixed = base["row_slice"], base["mixed"]
    present = [s for s in SLICES if (row_slice == s).any()]
    print(f"[verify] slices present in the dump: {present}")
    if a.slices == ["all"]:
        slices = present
    else:
        slices = [s for s in a.slices if s in present]
        if missing := [s for s in a.slices if s not in present]:
            print(f"[verify] requested slice(s) absent from this dump, skipped: {missing} "
                  f"(a 3way run has no `obvious_partial`)")
        if not slices:
            raise SystemExit(f"none of --slices {a.slices} exist in this dump ({present})")
    self_check(Z, tags, base, a.json, slices, a.metrics)

    rng = np.random.default_rng(a.seed)
    cluster = str(getattr(a, "cluster", "row") or "row")
    draw = make_resampler(cluster, base["ph"], base["pt"], rng)
    if cluster == "drug":
        print(f"[boot] sampling unit = DRUG (vertex/pigeonhole bootstrap over "
              f"{len(np.unique(np.concatenate([base['ph'], base['pt']]))):,} drugs). "
              f"Row-level CIs are NOT comparable to these.")
    out = {"ref": a.ref, "n_boot": a.n_boot, "seed": a.seed, "cluster": cluster,
           "dump_dir": str(D), "json": str(a.json), "cells": [], "cross_regime": []}

    for met in a.metrics:
        for rg in REGIMES:
            for s in slices:
                m = (row_slice == s) & ~mixed & Z[(a.ref, rg)]["extra_ok"]
                rows = np.nonzero(m)[0]
                if len(rows) < 8:
                    continue
                point = {t: macro(Z[(t, rg)]["pos_s"], Z[(t, rg)]["neg_s"],
                                  Z[(t, rg)]["pos_y"], rows, met) for t in tags}
                boot = {t: np.empty(a.n_boot) for t in tags}
                for b in range(a.n_boot):
                    sel = draw(rows)
                    for t in tags:                     # SAME sel for every tag -> paired
                        z = Z[(t, rg)]
                        boot[t][b] = macro(z["pos_s"], z["neg_s"], z["pos_y"], sel, met)

                print(f"\n=== {met.upper()}  slice={s}  regime={rg}  rows={len(rows):,}  "
                      f"B={a.n_boot}")
                print(f"  {'tag':<14}{'point':>9}{'95% CI':>20}   "
                      f"{'d(ref-tag)':>11}{'95% CI':>20}{'p':>9}{'q':>8}")
                comps = []
                for t in tags[1:]:
                    d = boot[a.ref] - boot[t]
                    comps.append((t, point[a.ref] - point[t], float(np.percentile(d, 2.5)),
                                  float(np.percentile(d, 97.5)), two_sided(d)))
                qs = bh([c[4] for c in comps])
                lo, hi = np.percentile(boot[a.ref], [2.5, 97.5])
                print(f"  {'OURS':<14}{point[a.ref]:>9.4f}{f'[{lo:.4f},{hi:.4f}]':>20}"
                      f"{'--':>11}{'--':>20}{'--':>9}{'--':>8}")
                for (t, d0, dlo, dhi, p), q in zip(comps, qs):
                    blo, bhi = np.percentile(boot[t], [2.5, 97.5])
                    print(f"  {t[:14]:<14}{point[t]:>9.4f}{f'[{blo:.4f},{bhi:.4f}]':>20}"
                          f"{d0:>+11.4f}{f'[{dlo:+.4f},{dhi:+.4f}]':>20}{p:>9.4f}{q:>8.4f}"
                          f"{'  *' if q < 0.05 else ''}")
                    out["cells"].append(dict(metric=met, regime=rg, slice=s, n_rows=int(len(rows)),
                                             tag=t, point_ref=point[a.ref], point_tag=point[t],
                                             delta=d0, ci_lo=dlo, ci_hi=dhi, p=p, q=float(q)))
                print(f"  d > 0 means OURS is higher.  * = BH q<0.05 over the {len(comps)} "
                      f"baseline comparisons in this cell.")
                if any(lo > 0 and p >= 0.05 for _, _, lo, _, p in comps):
                    # Reading trap: the percentile CI and the +1-corrected p disagree only within
                    # about one replicate of the boundary -- the 2.5th percentile can interpolate
                    # just above 0 while slightly more than 2.5% of draws are <= 0. The p is the
                    # conservative one and governs; a CI that clears 0 by 1e-3 is not a result.
                    print("  NOTE: a CI excluding 0 alongside p>=0.05 is a boundary case, not a "
                          "contradiction. The p governs; raise -B if you need to resolve it.")

    # ---- do the two regimes ACTUALLY disagree? -------------------------------------------
    print(f"\n{'='*100}\nCROSS-REGIME TEST   H0: delta_matched == delta_default")
    print("  The matched/default flip is only a finding if this rejects. If the CI covers 0 the")
    print("  two point estimates are two draws from one distribution, not a disagreement.")
    ok_all = Z[(a.ref, "matched")]["extra_ok"] & Z[(a.ref, "default")]["extra_ok"]
    for met in a.metrics:
        for s in slices:
            m = (row_slice == s) & ~mixed & ok_all
            rows = np.nonzero(m)[0]
            n_def = int(((row_slice == s) & ~mixed & Z[(a.ref, "default")]["extra_ok"]).sum())
            if len(rows) < 8:
                continue
            print(f"\n  {met.upper()}  slice={s}  common rows={len(rows):,} "
                  f"(default alone had {n_def:,}; intersection costs {n_def - len(rows):,})")
            bm = {t: np.empty(a.n_boot) for t in tags}
            bd = {t: np.empty(a.n_boot) for t in tags}
            for b in range(a.n_boot):
                sel = draw(rows)
                for t in tags:
                    zm, zd = Z[(t, "matched")], Z[(t, "default")]
                    bm[t][b] = macro(zm["pos_s"], zm["neg_s"], zm["pos_y"], sel, met)
                    bd[t][b] = macro(zd["pos_s"], zd["neg_s"], zd["pos_y"], sel, met)
            print(f"    {'tag':<14}{'d_matched':>11}{'d_default':>11}{'diff':>10}"
                  f"{'95% CI':>20}{'p':>9}")
            _cell = []
            for t in tags[1:]:
                g = (bm[a.ref] - bm[t]) - (bd[a.ref] - bd[t])
                glo, ghi = np.percentile(g, [2.5, 97.5])
                pv = two_sided(g)
                _cell.append((t, float(g.mean()), float(glo), float(ghi), pv,
                              float((bm[a.ref] - bm[t]).mean()), float((bd[a.ref] - bd[t]).mean())))
            for (t, gm, glo, ghi, pv, dm, dd) in _cell:
                print(f"    {t[:14]:<14}{dm:>+11.4f}{dd:>+11.4f}{gm:>+10.4f}"
                      f"{f'[{glo:+.4f},{ghi:+.4f}]':>20}{pv:>9.4f}")
                out["cross_regime"].append(dict(metric=met, slice=s, tag=t, n_rows=int(len(rows)),
                                                did=gm, ci_lo=glo, ci_hi=ghi, p=pv))
            print("    CI covering 0 => the regimes do NOT disagree; the apparent flip is noise.")

    # BH OVER THE CROSS-REGIME FAMILY TOO. The per-cell comparisons were corrected and these were
    # not, so a DiD reported at p=0.044 was being read beside q-corrected numbers as though the two
    # were on the same footing. The family is every (metric, slice, opponent) difference-in-
    # differences this run produced -- the same declaration the main table uses.
    if out["cross_regime"]:
        _q = bh([c["p"] for c in out["cross_regime"]])
        for c, q in zip(out["cross_regime"], _q):
            c["q"] = float(q)
        _n_p = sum(1 for c in out["cross_regime"] if (c["p"] or 1) < 0.05)
        _n_q = sum(1 for c in out["cross_regime"] if (c["q"] or 1) < 0.05)
        print(f"\n  CROSS-REGIME multiplicity: {len(out['cross_regime'])} difference-in-differences, "
              f"{_n_p} with p<0.05, {_n_q} surviving BH q<0.05")
        for c in sorted(out["cross_regime"], key=lambda x: x["p"])[:6]:
            mark = " *" if c["q"] < 0.05 else ""
            print(f"    {c['metric']:<6}{c['slice']:<10}{c['tag'][:22]:<24}"
                  f"diff={c['did']:+.4f}  p={c['p']:.4f}  q={c['q']:.4f}{mark}")
        print("  A regime disagreement that does not survive BH is not a finding about the design;")
        print("  it is one of {n} tests.".format(n=len(out["cross_regime"])))

    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1, default=str))
        print(f"\n[boot] wrote {a.out}")
    return 0


# --------------------------------------------------------------------------- #
def _mkdump(d: Path, tag, regime, *, pos_s, neg_s, pos_y, row_slice, ph, pt, nh, nt,
            extra_ok=None, seed=1, src="sider"):
    n = len(ph)
    np.savez_compressed(
        d / f"{tag}__{regime}.npz",
        pos_s=pos_s.astype(np.float32), neg_s=neg_s.astype(np.float32),
        pos_y=pos_y.astype(np.int8), row_slice=np.array([str(x) for x in row_slice]),
        mixed=np.zeros(n, bool),
        extra_ok=np.ones(n, bool) if extra_ok is None else extra_ok,
        ph=ph, pt=pt, nh=nh, nt=nt, test_idx=np.arange(n, dtype=np.int64),
        seed=np.int64(seed), axis_names=np.array(["a0", "a1"]),
        slice_source=np.array(src), split_kind=np.array("s1"))


def _selftest_three_slices() -> None:
    """The UNMERGED three-slice path, which nothing covered until usc_deobvious_ci started
    running the bootstrap twice off one dump set.

    The main selftest below builds only `emergent` and `obvious`, so `unknown` never appeared in
    a dump and `--slices all` was only ever resolved AFTER a merge. The job now resolves it both
    ways from the same archive, and the two resolutions must partition the same rows: obvious is
    untouched, and non_obvious is exactly emergent + unknown. If that ever stops holding, the
    3-way and 2-way tables stop being collapsible into each other and may not be printed side by
    side -- which is the whole reason both are produced.
    """
    rng = np.random.default_rng(7)
    N, K = 600, 2
    ph, pt = np.arange(N) % 50, (np.arange(N) % 37) + 50
    pos_y = np.zeros((N, K), np.int8)
    pos_y[np.arange(N), rng.integers(0, K, N)] = 1
    row_slice = np.array(["emergent"] * 100 + ["obvious"] * 200 + ["unknown"] * 300)
    negs = rng.normal(0, 1, (N, K))
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        for rg in REGIMES:
            _mkdump(d, "A", rg, pos_s=negs + 1.0, neg_s=negs, pos_y=pos_y, row_slice=row_slice,
                    ph=ph, pt=pt, nh=ph.copy(), nt=(pt + 1).copy())
        _, _, b3 = load_and_verify(d, "A")
        _, _, b2 = load_and_verify(d, "A", merge_nonobvious=True)
        p3 = [x for x in SLICES if (b3["row_slice"] == x).any()]
        p2 = [x for x in SLICES if (b2["row_slice"] == x).any()]
        assert p3 == ["emergent", "obvious", "unknown"], p3
        assert p2 == ["obvious", "non_obvious"], p2
        assert int((b2["row_slice"] == "obvious").sum()) == int((row_slice == "obvious").sum())
        assert int((b2["row_slice"] == "non_obvious").sum()) == \
               int(np.isin(row_slice, MERGE_NONOBVIOUS).sum()) == 400
    print(f"[selftest] 3-way/2-way partition OK -- {p3} collapses to {p2}, rows conserved")


def _selftest() -> int:
    """End-to-end on synthetic dumps with known answers. Needs no data and no GPU."""
    rng = np.random.default_rng(0)
    N, K = 400, 2
    ph, pt = np.arange(N) % 50, (np.arange(N) % 37) + 50
    nh, nt = ph.copy(), (pt + 1).copy()
    pos_y = np.zeros((N, K), np.int8)
    pos_y[np.arange(N), rng.integers(0, K, N)] = 1
    row_slice = np.where(np.arange(N) < 200, "emergent", "obvious")

    # A is genuinely better; B is a copy of A (delta must be exactly 0)
    negs = rng.normal(0, 1, (N, K))
    posA = negs + 1.4 + rng.normal(0, 1, (N, K))
    posC = negs + 0.2 + rng.normal(0, 1, (N, K))          # much weaker

    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        for rg in REGIMES:
            _mkdump(d, "A", rg, pos_s=posA, neg_s=negs, pos_y=pos_y, row_slice=row_slice,
                    ph=ph, pt=pt, nh=nh, nt=nt)
            _mkdump(d, "B", rg, pos_s=posA, neg_s=negs, pos_y=pos_y, row_slice=row_slice,
                    ph=ph, pt=pt, nh=nh, nt=nt)
            _mkdump(d, "C", rg, pos_s=posC, neg_s=negs, pos_y=pos_y, row_slice=row_slice,
                    ph=ph, pt=pt, nh=nh, nt=nt)
        Z, tags, base = load_and_verify(d, "A")
        assert tags[0] == "A" and set(tags) == {"A", "B", "C"}

        # THE MERGE PATH, because it shipped untested and failed in production on the first real
        # run: the dumps are NpzFile handles and the first implementation assigned into them,
        # which raises TypeError. The selftest passed because it never set the flag. Exercising
        # every branch a job can take is the point of having one.
        _Zm, _tm, _bm = load_and_verify(d, "A", merge_nonobvious=True)
        _rs = _bm["row_slice"]
        assert set(np.unique(_rs)) <= {"obvious", "non_obvious"}, \
            f"merged slices leaked a 3-way label: {set(np.unique(_rs))}"
        # the collapse must conserve rows, and must not touch `obvious`
        assert int((_rs == "obvious").sum()) == int((row_slice == "obvious").sum())
        assert int((_rs == "non_obvious").sum()) == int(np.isin(
            row_slice, MERGE_NONOBVIOUS).sum())
        # and the underlying dumps must be untouched -- the merge shadows `base`, it does not
        # rewrite the archive
        assert set(np.unique(_Zm[("A", "matched")]["row_slice"])) == set(np.unique(row_slice))
        print(f"[selftest] merge_nonobvious OK -- "
              f"{int((_rs=='obvious').sum())} obvious / "
              f"{int((_rs=='non_obvious').sum())} non_obvious, dumps unmodified")

        _selftest_three_slices()

        rows = np.nonzero(row_slice == "emergent")[0]
        pA = macro(Z[("A", "matched")]["pos_s"], Z[("A", "matched")]["neg_s"],
                   Z[("A", "matched")]["pos_y"], rows, "auroc")
        pC = macro(Z[("C", "matched")]["pos_s"], Z[("C", "matched")]["neg_s"],
                   Z[("C", "matched")]["pos_y"], rows, "auroc")
        assert 0.5 < pC < pA < 1.0, (pA, pC)

        # a published json that AGREES -> self_check passes; perturbed -> must exit
        jr = [{"tag": t, "regimes": {rg: {s: {
                  met: macro(Z[(t, rg)]["pos_s"], Z[(t, rg)]["neg_s"], Z[(t, rg)]["pos_y"],
                             np.nonzero(row_slice == s)[0], met)
                  for met in ("auroc", "aupr")}
              for s in ("emergent", "obvious")} for rg in REGIMES}} for t in tags]
        jp = d / "j.json"
        jp.write_text(json.dumps(jr))
        self_check(Z, tags, base, jp, ["emergent", "obvious"], ["auroc", "aupr"])
        jr[0]["regimes"]["matched"]["emergent"]["auroc"] += 1e-6
        jp.write_text(json.dumps(jr))
        try:
            self_check(Z, tags, base, jp, ["emergent"], ["auroc"])
        except SystemExit as e:
            assert "SELF-CHECK FAILED" in str(e)
        else:
            raise AssertionError("self-check did not fire on a perturbed json")

        # identical models -> delta exactly 0 on every replicate, p at its ceiling
        r2 = np.random.default_rng(1)
        dAB = np.array([macro(Z[("A", "matched")]["pos_s"], Z[("A", "matched")]["neg_s"],
                              Z[("A", "matched")]["pos_y"], sel, "auroc")
                        - macro(Z[("B", "matched")]["pos_s"], Z[("B", "matched")]["neg_s"],
                                Z[("B", "matched")]["pos_y"], sel, "auroc")
                        for sel in (rows[r2.integers(0, len(rows), len(rows))]
                                    for _ in range(60))])
        assert np.allclose(dAB, 0), dAB[:5]
        assert two_sided(dAB) == 1.0, two_sided(dAB)
        # a real gap -> p at the floor
        dAC = np.array([macro(Z[("A", "matched")]["pos_s"], Z[("A", "matched")]["neg_s"],
                              Z[("A", "matched")]["pos_y"], sel, "auroc")
                        - macro(Z[("C", "matched")]["pos_s"], Z[("C", "matched")]["neg_s"],
                                Z[("C", "matched")]["pos_y"], sel, "auroc")
                        for sel in (rows[r2.integers(0, len(rows), len(rows))]
                                    for _ in range(60))])
        assert (dAC > 0).all() and two_sided(dAC) == 2 / 61, two_sided(dAC)

    # misaligned rows must be fatal
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        for rg in REGIMES:
            _mkdump(d, "A", rg, pos_s=posA, neg_s=negs, pos_y=pos_y, row_slice=row_slice,
                    ph=ph, pt=pt, nh=nh, nt=nt)
            _mkdump(d, "B", rg, pos_s=posA, neg_s=negs, pos_y=pos_y, row_slice=row_slice,
                    ph=ph[::-1].copy(), pt=pt, nh=nh, nt=nt, seed=99)
        try:
            load_and_verify(d, "A")
        except SystemExit as e:
            assert "NOT PAIRED" in str(e), e
        else:
            raise AssertionError("pairing check did not fire on misaligned rows")

    # different negatives must be fatal
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        for rg in REGIMES:
            _mkdump(d, "A", rg, pos_s=posA, neg_s=negs, pos_y=pos_y, row_slice=row_slice,
                    ph=ph, pt=pt, nh=nh, nt=nt)
            _mkdump(d, "B", rg, pos_s=posA, neg_s=negs, pos_y=pos_y, row_slice=row_slice,
                    ph=ph, pt=pt, nh=nh, nt=(nt + 3))
        try:
            load_and_verify(d, "A")
        except SystemExit as e:
            assert "UNFAIR COMPARISON" in str(e), e
        else:
            raise AssertionError("negative-identity check did not fire")

    # mixed slice sources must be fatal
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        for rg in REGIMES:
            _mkdump(d, "A", rg, pos_s=posA, neg_s=negs, pos_y=pos_y, row_slice=row_slice,
                    ph=ph, pt=pt, nh=nh, nt=nt, src="sider")
            _mkdump(d, "B", rg, pos_s=posA, neg_s=negs, pos_y=pos_y, row_slice=row_slice,
                    ph=ph, pt=pt, nh=nh, nt=nt, src="onsides")
        try:
            load_and_verify(d, "A")
        except SystemExit as e:
            assert "mix slice sources" in str(e), e
        else:
            raise AssertionError("slice-source check did not fire")

    # BH: monotone, order-preserving, q >= p
    p = np.array([0.001, 0.02, 0.04, 0.5, np.nan])
    q = bh(p)
    assert np.all(q[:4] >= p[:4] - 1e-12) and np.isnan(q[4])
    assert np.all(np.diff(q[np.argsort(p[:4])][:4]) >= -1e-12), q
    # two_sided is bounded and symmetric
    assert two_sided(np.zeros(100)) == 1.0
    assert 0 < two_sided(np.r_[np.ones(99), -1.0]) <= 1.0
    assert two_sided(np.ones(99)) == two_sided(-np.ones(99))
    # macro ignores an all-NaN axis instead of scoring it 1.0
    yy = np.ones((10, 2), np.int8)
    ps = np.c_[np.linspace(1, 2, 10), np.full(10, np.nan)]
    ns = np.c_[np.zeros(10), np.full(10, np.nan)]
    assert macro(ps, ns, yy, np.arange(10), "auroc") == 1.0      # only axis 0 counted
    assert np.isnan(macro(ps[:, 1:], ns[:, 1:], yy[:, 1:], np.arange(10), "auroc"))

    # THE CONTRACT WITH THE WRITER, not just with _mkdump. The fixture below is ours; the fields
    # that matter are the ones scripts/eval_deobvious.py actually calls np.savez_compressed with.
    # Parse them out of that file and require every one this module reads to be present. Had this
    # existed, the missing nh/nt would have failed here in a second instead of 14 minutes into a
    # GPU job.
    import ast as _ast
    _ev = Path(__file__).with_name("eval_deobvious.py")
    if _ev.exists():
        _written = set()
        for _n in _ast.walk(_ast.parse(_ev.read_text())):
            if (isinstance(_n, _ast.Call) and isinstance(_n.func, _ast.Attribute)
                    and _n.func.attr == "savez_compressed"):
                _written |= {kw.arg for kw in _n.keywords if kw.arg}
        _need = {"pos_s", "neg_s", "pos_y", "row_slice", "mixed", "extra_ok",
                 "ph", "pt", "nh", "nt", "test_idx", "seed", "slice_source"}
        _gap = sorted(_need - _written)
        assert not _gap, (f"eval_deobvious.py does not write {_gap}, which this module requires. "
                          f"The two files disagree about the dump format.")
    else:
        print("   (eval_deobvious.py not next to this file -- writer contract NOT checked)")

    # ---- the drug-level (vertex/pigeonhole) resampler ------------------------------------
    # 50 heads x 37 tails over 600 rows, exactly the fixture shape used above.
    _N = 600
    _ph = (np.arange(_N) % 50).astype(np.int64)
    _pt = ((np.arange(_N) % 37) + 50).astype(np.int64)
    _rows = np.arange(_N)
    _r1 = np.random.default_rng(7)
    _drw = make_resampler("drug", _ph, _pt, _r1)
    _sizes = np.array([len(_drw(_rows)) for _ in range(400)])
    # E[cnt_i] = 1 and two distinct drugs' counts are all but independent, so the replicate's
    # expected size is n. Anything far off means the multiplicity formula is wrong.
    assert 0.9 * _N <= _sizes.mean() <= 1.1 * _N, f"drug draw mean size {_sizes.mean():.1f} vs {_N}"
    assert _sizes.std() > 0, "drug draw is deterministic"
    # same seed -> same draws (a resumed or re-run bootstrap must be reproducible)
    assert np.array_equal(make_resampler("drug", _ph, _pt, np.random.default_rng(7))(_rows),
                          make_resampler("drug", _ph, _pt, np.random.default_rng(7))(_rows))
    # every returned index is a row we asked about
    assert set(np.unique(_drw(_rows)).tolist()) <= set(_rows.tolist())
    # AND IT MUST BE WIDER. Build scores whose signal is carried by the DRUG, so rows sharing a
    # drug are correlated -- the exact dependence a row bootstrap ignores. On data like this the
    # drug-clustered interval has to be the wider one, or the new unit is doing nothing.
    _r2 = np.random.default_rng(11)
    _eff = _r2.normal(0, 1.0, 50 + 37 + 50)          # per-drug effect
    _y = np.ones((_N, 1), np.int8)
    _pos = (_eff[_ph] + _eff[_pt])[:, None] + _r2.normal(0, 0.25, (_N, 1))
    _neg = _r2.normal(0, 0.25, (_N, 1))
    _w = {}
    for _kind in ("row", "drug"):
        _d = make_resampler(_kind, _ph, _pt, np.random.default_rng(3))
        _b = np.array([macro(_pos, _neg, _y, _d(_rows), "auroc") for _ in range(600)])
        _lo, _hi = np.percentile(_b, [2.5, 97.5])
        _w[_kind] = _hi - _lo
    assert _w["drug"] > _w["row"], (f"drug-clustered CI ({_w['drug']:.4f}) is not wider than the "
                                    f"row CI ({_w['row']:.4f}); the cluster unit is inert")
    print(f"   [cluster] drug-unit CI width {_w['drug']:.4f} vs row-unit {_w['row']:.4f} "
          f"({_w['drug'] / max(_w['row'], 1e-9):.2f}x), mean replicate size "
          f"{_sizes.mean():.0f}/{_N}")

    print("deobvious_bootstrap selftest OK")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--dump-dir")
    ap.add_argument("--tags", nargs="*", default=None,
                    help="restrict the dump-dir glob to these tags. Without it the directory\n                         IS the tag list, so a previous run's npz files silently re-enter\n                         the comparison -- which is how emergnn and the bf16 twin came back\n                         after being removed from the job's TAGS.")
    ap.add_argument("--json", help="the deobvious_*.json the dump came from")
    ap.add_argument("--ref", help="tag treated as OURS; deltas are ref - other")
    ap.add_argument("--merge-nonobvious", action="store_true",
                    help="collapse emergent+unknown into `non_obvious` and report the two-way "
                         "obvious / non-obvious contrast. Pure relabelling -- the matched "
                         "negatives of both sub-slices are valid matched negatives for the union, "
                         "so nothing is re-sampled and the numbers stay comparable to the 3-way.")
    ap.add_argument("--slices", nargs="+", default=["emergent", "obvious"],
                    help="default is the load-bearing contrast; 'all' for every slice")
    ap.add_argument("--metrics", nargs="+", default=["auroc", "aupr"])
    ap.add_argument("--cluster", choices=["row", "drug"], default="row",
                    help="resampling unit. 'row' is the historical default. 'drug' is the "
                         "vertex/pigeonhole bootstrap for dyadic data: test pairs sharing a "
                         "drug are not independent, and section 10 of the technical report "
                         "asks for a drug-level cluster bootstrap for exactly that reason.")
    ap.add_argument("-B", "--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20260815)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.selftest:
        return _selftest()
    missing = [f"--{k}" for k in ("dump_dir", "json", "ref") if not getattr(a, k)]
    if missing:
        ap.error(f"{', '.join(missing)} are required (or pass --selftest)")
    return run(a)


if __name__ == "__main__":
    raise SystemExit(main())
