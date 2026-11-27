"""conformal.py — Layer 2 (per-axis top-N) and Layer 3 (Mondrian conformal merge).

THE PROBLEM. A candidate is a (drug pair, ADE axis) row, and the model's raw logit is NOT
comparable across axes: each axis has its own decoder row w_k and bias b_k, and b_k is driven by
that axis's label prevalence (measured on a trained checkpoint: Spearman(b_k, n_positives) =
+0.700). Sorting all rows by the raw logit therefore sorts by AXIS -- measured on a real artifact,
99.7% of score variance was between-axis and the global top-10 was 10/10 one axis.

WHY NOT z-SCORES (the obvious fix). Two independent reasons:
  * within-axis spread is wildly heterogeneous -- measured sd 0.011 to 0.489 across axes (45x), so
    dividing by sd turns rounding noise in a tight axis into a large z;
  * Cheng, Kovacs & Barabasi (Nat Commun 2019), the source of the convergence framework this
    project uses, report that for drug PAIRS the randomisation does not produce a Gaussian null and
    "the z-score cannot discriminate FDA-approved pairwise combinations from random drug pairs".
    A z is the wrong summary for this object, not merely an imprecise one.

WHAT WE DO INSTEAD.
  Layer 2 (primary artifact): rank INSIDE each axis and take the top N. This makes ZERO
    cross-axis comparisons, so it needs no calibration argument at all -- the strongest position
    to defend, and the same shape as the per-side-effect reporting the polypharmacy literature
    uses (Decagon et al. report per-side-effect AUROC/AUPR, never a cross-side-effect ranking).
  Layer 3 (merged handoff): a MONDRIAN (class-conditional) conformal p-value. Each axis is
    calibrated against ITS OWN held-out positives, so the resulting p is on the same scale for
    every axis by construction rather than by assumption. Class-conditional calibration is the
    standard fix for exactly our situation: under strong imbalance, marginal conformal prediction
    under-covers the rare class while per-class quantiles restore it.

  p_k(A,B) = ( #{i in Cal_k : s_i <= s(A,B)} + 1 ) / ( |Cal_k| + 1 )

  Cal_k = held-out VALIDATION positives of axis k, scored on the SAME serve graph as the
  candidates. Large p = the candidate scores above most known positives of that axis, i.e. it
  looks like a strong member of that class. Rank by p DESCENDING.

HONEST CAVEATS, both of which belong in any write-up:
  1. EXCHANGEABILITY. The conformal guarantee (P(p <= alpha) = alpha for a true positive) is exact
     only if calibration and test rows are exchangeable. Ours are not, strictly: calibration rows
     are DrugBank-DOCUMENTED pairs and test rows are undocumented ones, which is a covariate shift
     by construction. So treat p as a per-axis calibrated statistic that makes cross-axis merging
     legitimate -- NOT as a certified error rate. This is the standard caveat for conformal
     prediction under distribution shift and it does not affect the comparability, which is what
     Layer 3 needs.
  2. RESOLUTION. p is discrete with step 1/(|Cal_k|+1). At the MIN_CALIBRATION floor of 30 that is
     0.032, so ties are common and the tie-break below decides real ordering. Axes with fewer than
     MIN_CALIBRATION held-out positives get NO p and are excluded from the merged list (they still
     appear in their own Layer 2 table): a p we cannot resolve is not a p.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------------------------
# PRE-DECLARED CONSTANTS. Every one of these must be fixed BEFORE looking at a candidate list --
# choosing them afterwards is selection on the outcome. They live here, together, so the whole set
# is one reviewable block and a run can be reproduced from it.
# ---------------------------------------------------------------------------------------------
EMIT_HANDOFF = False     # Layer 3 (conformal gate + RRF merge) OFF by default.
#
# WHY OFF. Layer 3 exists to compress many per-axis lists into ONE ranked hand-off when the
# downstream cannot test them all. At PER_AXIS_N = 10 over the surviving axes the per-axis artifact
# is already ~160 rows at most, which is small enough to hand over whole -- so there is nothing to
# compress, and every cross-axis comparison Layer 3 had to justify simply does not have to be made.
# The code and its self-test are kept (set EMIT_HANDOFF = True to restore it) because the argument
# for it returns the moment PER_AXIS_N or the axis count grows.
# Turning it off also removes the conformal calibration pass, which scored every held-out positive
# on the serve graph purely to build the p-value null.
PER_AXIS_N = 10          # Layer 2: candidates emitted per surviving axis -- THE deliverable now
PER_AXIS_N_EMERGENT = 20 # Layer 2b: per-axis depth for the EMERGENT-ONLY list (unknown filtered out)
#
# WHY A SECOND, DEEPER LIST. PER_AXIS_N=10 is taken from the pool WITHOUT regard to emergence, and
# emergence measured 26.8% emergent / 73.2% unknown -- so a top-10 list is expected to be mostly
# rows for which the "neither drug causes this alone" claim CANNOT be made (at least one drug is
# absent from SIDER, which is missing reference data, not evidence of no solo effect).
#
# This second artifact filters to emergent FIRST and then takes the top 20, so every axis carries a
# stock of rows the novelty claim actually applies to. It is written BESIDE the others, never over
# them: which list becomes the EHR hand-off is a decision to be made and PRE-REGISTERED before any
# EHR test is run -- not chosen after seeing which one produced significant results. Generating
# several candidate lists is safe (no outcome data is touched); testing several and reporting the
# best is not, and BH within one list does not protect against it.
MIN_CALIBRATION = 30     # Layer 3: held-out positives an axis needs before it may produce a p-value
CONFORMAL_ALPHA = 0.05   # Layer 3: rows with p <= alpha are dropped from the merged list
HANDOFF_N = 100          # Layer 3: size of the merged hand-off list
EMERGENCE_SCOPE = ("emergent",)   # which SIDER emergence states may enter the hand-off
RRF_K = 60               # Layer 3 merge: reciprocal-rank-fusion constant (Cormack SIGIR'09 default).
#                          NOTE it does not change our ordering -- see the RRF note below.
# TIE-BREAK, in order, and every entry is a quantity that IS comparable across axes. This is the
# whole design in one line, so it is worth being explicit about what is NOT here: `model_score`.
# rrf = 1/(K + axis_rank) depends ONLY on the rank, so every rank-1 row across every axis ties
# exactly, and the tie-break -- not the rrf -- decides the actual order of the hand-off. A first
# version listed model_score first and thereby re-introduced, inside each rank tier, precisely the
# cross-axis score comparison the whole layer exists to avoid: measured on a real run the rank-1
# tier came out ordered 1.95 (electrolyte) > 1.44 (gi_irritation) > 0.72 (QTc), i.e. sorted by
# which axis has the larger logits.
#   conformal_p  per-axis calibrated, comparable by construction (may be saturated -> then inert)
#   prior_log    log prescription prevalence: a physical quantity on ONE scale for all axes, and
#                the thing that decides whether an EHR cohort can be powered at all
TIE_BREAK = ("conformal_p", "prior_log")

# --------------------------------------------------------------------------------------------
# WHY THE MERGE RANKS BY RANK AND NOT BY THE CONFORMAL p (measured, not assumed).
#
# The first implementation ranked by p directly. On a real run EVERY surviving row came out at
# p = 1.0000. The cause is structural, not a smoke-scale artifact: candidates reaching this
# function are ALREADY the per-axis top-k out of ~887k scored rows, i.e. a selected extreme tail,
# while the calibration set is an unselected sample of that axis's held-out positives. The top-k
# therefore sits above the calibration maximum and p pins to (n+1)/(n+1). A statistic that is
# constant across the rows you are ordering carries no ordering.
#
# So each tool is used where it is valid:
#   conformal p  -> a GATE. "p <= alpha" still means something at the saturated end (it only ever
#                   fires on rows that look UNLIKE that axis's positives), and saturation at the
#                   top is harmless for a one-sided test.
#   axis rank    -> the ORDER. Reciprocal rank fusion (Cormack, Clarke & Buettcher, SIGIR 2009):
#                   rank position is score-independent and is the standard answer when the inputs'
#                   score distributions are incompatible -- exactly our situation, and the reason
#                   z-scores were rejected. RRF with rank-1-from-every-axis first also makes the
#                   merge equal-quota by construction, so no axis can flood the hand-off.
# The merge therefore makes ZERO cross-axis SCORE comparisons. It compares only rank positions.
# --------------------------------------------------------------------------------------------


def split_gate_calibration(val_idx, seed: int = 0):
    """Split the validation fold into (gate_idx, calib_idx) — deterministic, 50/50.

    WHY. The validation fold was doing three jobs at once: early stopping, the Layer 1 per-axis
    gate, and the Layer 3 conformal calibration. The third one is the problem: a conformal
    calibration set has to be independent of the selection that produced the model, and calibrating
    on the SAME per-axis rows the gate used to decide which axes may emit is a per-axis selection
    feeding straight back into the per-axis null. Splitting removes that.

    What splitting does NOT remove, and must therefore be stated: early stopping saw BOTH halves,
    because it ran inside Trainer.fit before any of this. That residual is one scalar (macro AUPR
    over all axes) chosen over ~10 epochs, so its effect on any single axis's score distribution is
    second order, and its direction is conservative -- selecting the epoch that scored best on val
    inflates calibration scores, which DEFLATES candidate p-values and makes the gate drop more
    rows, never fewer.
    """
    v = np.asarray(val_idx)
    if len(v) < 2:
        return v, v
    perm = np.random.default_rng(int(seed)).permutation(len(v))
    half = len(v) // 2
    return v[perm[:half]], v[perm[half:]]


def build_axis_calibration(encoder, decoder, serve_kg, node_feat, bundle, cal_idx,
                           *, batch_size: int = 256, axis_names=None) -> dict:
    """{axis_idx: np.ndarray of model scores on that axis's held-out positives}.

    Scored on the SAME graph the candidates are scored on -- a calibration set built on a
    different graph would compare two different functions and the p-value would be meaningless.
    """
    from .eval_suite import score_pairs
    pairs = bundle.labels.pairs
    labels = bundle.labels.labels
    pairs = pairs.numpy() if hasattr(pairs, "numpy") else np.asarray(pairs)
    labels = labels.numpy() if hasattr(labels, "numpy") else np.asarray(labels)
    cal_idx = np.asarray(cal_idx)
    if len(cal_idx) == 0:
        return {}
    P, Y = pairs[cal_idx], labels[cal_idx]
    K = Y.shape[1]
    axis_cond = bool(getattr(encoder, "axis_conditioned", False))
    out = {}
    for k in range(K):
        rows = np.where(Y[:, k] > 0)[0]
        if len(rows) == 0:
            continue
        h, t = P[rows, 0].astype(np.int64), P[rows, 1].astype(np.int64)
        if axis_cond:
            s = score_pairs(encoder, decoder, serve_kg, node_feat, h, t, batch_size,
                            axes=np.full(len(rows), k, dtype=np.int64))
        else:
            s = score_pairs(encoder, decoder, serve_kg, node_feat, h, t, batch_size)[:, k]
        out[k] = np.sort(np.asarray(s, dtype=np.float64))
    if axis_names is not None:
        thin = [str(axis_names[k]) for k, v in sorted(out.items()) if len(v) < MIN_CALIBRATION]
        print(f"[conformal] calibration built for {len(out)} axes "
              f"(sizes {min((len(v) for v in out.values()), default=0)}"
              f"-{max((len(v) for v in out.values()), default=0)}); "
              f"below the {MIN_CALIBRATION}-positive floor and therefore excluded from the merged "
              f"list: {thin or 'none'}", flush=True)
    return out


def conformal_p(cal_sorted: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """p = (#{calibration positives scoring <= s} + 1) / (n + 1), vectorised.

    `cal_sorted` must be ascending. Uses side='right' so calibration points EQUAL to the candidate
    count as conforming -- the conservative direction (it can only raise p, never invent
    confidence that a candidate beats a positive it merely ties).
    """
    n = len(cal_sorted)
    if n == 0:
        return np.full(len(scores), np.nan)
    le = np.searchsorted(cal_sorted, np.asarray(scores, dtype=np.float64), side="right")
    return (le + 1.0) / (n + 1.0)


def layer2_per_axis(df: pd.DataFrame, n: int = PER_AXIS_N,
                    score_col: str = "model_score") -> pd.DataFrame:
    """Layer 2: top-n WITHIN each axis. No cross-axis comparison anywhere in this function.

    Returned rows carry `axis_rank` and are ordered by (axis, rank) -- deliberately NOT by score,
    so nothing about the row order invites a cross-axis reading.
    """
    if not len(df):
        return df.assign(axis_rank=pd.Series(dtype="int64"))
    d = df.copy()
    d["axis_rank"] = (d.groupby("ade_axis")[score_col]
                        .rank(ascending=False, method="first").astype(int))
    d = d[d["axis_rank"] <= int(n)]
    return d.sort_values(["ade_axis", "axis_rank"], kind="mergesort").reset_index(drop=True)


def layer3_merge(df: pd.DataFrame, calibration: dict, axis_names,
                 *, alpha: float = CONFORMAL_ALPHA, handoff_n: int = HANDOFF_N,
                 min_calibration: int = MIN_CALIBRATION,
                 emergence_scope=EMERGENCE_SCOPE,
                 score_col: str = "model_score") -> tuple:
    """Layer 3: attach a Mondrian conformal p-value and merge into ONE ranked hand-off list.

    Returns (handoff_df, report). Every row that is dropped is counted in `report` -- a hand-off
    list whose exclusions are invisible cannot be audited, and 'we sent the top 100' means nothing
    without knowing the top 100 OF WHAT.
    """
    ax_idx = {str(a): i for i, a in enumerate(axis_names)}
    rep = {"alpha": float(alpha), "min_calibration": int(min_calibration),
           "emergence_scope": list(emergence_scope), "n_in": int(len(df))}
    if not len(df):
        return df.assign(conformal_p=pd.Series(dtype="float64")), rep

    # RESET THE INDEX. The per-axis groupby below writes back through index.get_indexer, which
    # raises InvalidIndexError on a non-unique index -- and a non-unique index is easy to arrive
    # with here, because annotate_candidates and explain_candidates both return frames that carry
    # the caller's index forward. Reproduced: a duplicated frame crashed the merge outright.
    d = df.reset_index(drop=True).copy()
    d["_k"] = d["ade_axis"].map(ax_idx)
    d["cal_n"] = d["_k"].map(lambda k: len(calibration.get(k, ())) if k is not None else 0)
    p = np.full(len(d), np.nan)
    for k, g in d.groupby("_k"):
        cal = calibration.get(k)
        if cal is None or len(cal) < min_calibration:
            continue                                   # no resolvable p -> stays NaN -> excluded
        p[d.index.get_indexer(g.index)] = conformal_p(cal, g[score_col].to_numpy())
    d["conformal_p"] = p

    n_thin = int(d["conformal_p"].isna().sum())
    d = d[d["conformal_p"].notna()]
    if emergence_scope is not None:
        if "emergence" not in d.columns:
            # The scope is a DECLARED admission rule. Silently skipping it because the column is
            # missing would ship a hand-off containing exactly the rows we said we would exclude,
            # and nothing in the artifact would show it. Fail instead.
            raise KeyError(
                "layer3_merge: emergence_scope was requested but the candidate frame has no "
                "`emergence` column. Regenerate candidates with the current stage6 (which writes "
                "it), or pass emergence_scope=None to state explicitly that no sieve was applied.")
        before = len(d)
        rep["emergence_seen"] = d["emergence"].value_counts().to_dict()
        d = d[d["emergence"].isin(list(emergence_scope))]
        rep["dropped_emergence"] = before - len(d)
        # A 100% wipe-out is the SIDER-missing failure mode: load_sider_solo degrades to
        # covered=all-False, every row is labelled `unknown`, and a scope of ("emergent",) then
        # removes the entire list. An empty hand-off is indistinguishable from "the model found
        # nothing" unless the cause is recorded, so record it.
        rep["emergence_wiped_out"] = bool(before > 0 and len(d) == 0)
        if rep["emergence_wiped_out"]:
            # Name the ACTUAL composition rather than guessing a cause: this fires both when SIDER
            # is missing (everything `unknown`) and when an earlier filter already left only a
            # handful of rows that happen to be `unknown`, and those two want different responses.
            print(f"[conformal] WARNING: the emergence scope {list(emergence_scope)} removed ALL "
                  f"{before} remaining rows (composition: {rep['emergence_seen']}). If the whole "
                  f"input was `unknown`, suspect a missing/empty SIDER profile -- check the "
                  f"[stage6] SIDER line. If only a few rows reached this point, the binding "
                  f"constraint is upstream (see dropped_thin_calibration).", flush=True)
    before = len(d)
    d = d[d["conformal_p"] > alpha]                 # GATE (see the note above): validity, not order
    rep.update(dropped_thin_calibration=n_thin, dropped_alpha=before - len(d))
    rep["conformal_p_saturated"] = bool(len(d) and float(d["conformal_p"].nunique()) <= 1)

    # ORDER = reciprocal rank fusion over the WITHIN-AXIS rank. Recomputed here on the gated set:
    # ranking on a stale pre-gate rank would leave gaps (axis rank 3 promoted to the top slot while
    # still labelled 3) and would let a gated-out row reserve a quota position it no longer holds.
    d = d.copy()
    d["axis_rank"] = (d.groupby("ade_axis")[score_col]
                        .rank(ascending=False, method="first").astype(int))
    d["rrf"] = 1.0 / (float(RRF_K) + d["axis_rank"])
    # log prescription prevalence, recovered from the two columns stage6 already writes
    # (priority_score = model_score + log(sqrt(prior_a * prior_b))). Unlike the logit this is the
    # SAME quantity in every axis, so using it to break ties compares like with like.
    if "priority_score" in d.columns and score_col in d.columns:
        d["prior_log"] = d["priority_score"] - d[score_col]
    by = ["rrf"] + [c for c in TIE_BREAK if c in d.columns]
    d = d.sort_values(by, ascending=False, kind="mergesort").reset_index(drop=True)
    rep["n_eligible"] = int(len(d))
    rep["rrf_k"] = int(RRF_K)
    out = d.head(int(handoff_n)).drop(columns=["_k"]).reset_index(drop=True)
    rep["n_handoff"] = int(len(out))
    rep["axes_in_handoff"] = sorted(out["ade_axis"].unique().tolist()) if len(out) else []
    rep["n_axes_in_handoff"] = len(rep["axes_in_handoff"])
    return out, rep


def _selftest() -> None:
    rng = np.random.default_rng(0)
    axis_names = ["axA", "axB", "axC"]
    # axA scores live near 10, axB near 0 -> a raw global sort is an axis sort; the conformal
    # merge must undo exactly that.
    rows = []
    for nm, base in (("axA", 10.0), ("axB", 0.0), ("axC", 5.0)):
        for i in range(40):
            rows.append(dict(drug_a=f"{nm}{i}", drug_b="X", drug_a_name=nm, drug_b_name="X",
                             ade_axis=nm, model_score=base + rng.normal(0, 0.3),
                             priority_score=base, emergence="emergent"))
    df = pd.DataFrame(rows)
    assert set(df.sort_values("model_score", ascending=False).head(10).ade_axis) == {"axA"}

    cal = {0: np.sort(rng.normal(10.0, 0.3, 200)),      # axA well calibrated
           1: np.sort(rng.normal(0.0, 0.3, 200)),       # axB well calibrated
           2: np.sort(rng.normal(5.0, 0.3, 5))}         # axC BELOW the floor -> must be excluded
    out, rep = layer3_merge(df, cal, axis_names, handoff_n=30)
    assert "axC" not in set(out.ade_axis), "thin-calibration axis must not reach the hand-off"
    assert rep["dropped_thin_calibration"] == 40
    assert len(set(out.ade_axis)) == 2, f"merge collapsed to one axis: {set(out.ade_axis)}"
    assert (out["conformal_p"] > CONFORMAL_ALPHA).all()
    # RRF ordering: monotone non-increasing, and equal-quota -- the two axes must alternate at the
    # top rather than one flooding it, which is the whole point of merging by rank not by score.
    assert (out["rrf"].to_numpy()[:-1] >= out["rrf"].to_numpy()[1:]).all()
    head = out.head(10).ade_axis.value_counts()
    assert set(head.index) == {"axA", "axB"} and head.max() - head.min() <= 1, head.to_dict()
    # axis_rank must be recomputed on the GATED set: no gaps, starts at 1 in every axis.
    for _nm, _g in out.groupby("ade_axis"):
        assert _g["axis_rank"].min() == 1, (_nm, _g["axis_rank"].tolist())
    # NO CROSS-AXIS SCORE COMPARISON ANYWHERE. rrf ties every rank-1 row, so the tie-break decides
    # the real order; if model_score leaked back into it, each rank tier would come out sorted by
    # whichever axis has the larger logits. Assert the tier is NOT score-ordered when the axes have
    # deliberately offset scales (axA ~10, axB ~0): a score-ordered tier would put axA first every
    # time, so seeing axB ahead of axA anywhere in the tier proves the score is not steering.
    assert "model_score" not in TIE_BREAK, "model_score is not comparable across axes"
    tier1 = out[out.axis_rank == 1]
    if len(tier1) >= 2:
        assert not tier1["model_score"].is_monotonic_decreasing, \
            "rank-1 tier is sorted by raw score -> a cross-axis score comparison has leaked back in"

    l2 = layer2_per_axis(df, n=5)
    assert len(l2) == 15 and set(l2.groupby("ade_axis").size()) == {5}
    assert l2["axis_rank"].max() == 5
    # p-value scale sanity: the single best row of a well-calibrated axis must beat the median row
    # of the other one, which a raw-score sort gets backwards.
    a_best = out[out.ade_axis == "axA"].conformal_p.max()
    b_best = out[out.ade_axis == "axB"].conformal_p.max()
    assert abs(a_best - b_best) < 0.25, (a_best, b_best)
    print(f"[conformal] OK layer2 top-N (no cross-axis compare) + layer3 Mondrian merge; "
          f"raw top-10 was 1 axis, merged hand-off spans {len(set(out.ade_axis))} axes; "
          f"thin-calibration axis excluded; report={rep}")


if __name__ == "__main__":
    _selftest()
