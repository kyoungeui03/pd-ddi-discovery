"""
eval_suite.py — evaluation metrics (pure numpy/torch; NO sklearn/scipy).

Faithful to EmerGNN base_model.evaluate (per-axis AUROC/AUPR/AP@50 macro over axes with
positives, using axis-matched PAIRED corrupted negatives) PLUS extensions:
  - Hits@K and MRR (within-row, filtered) — EXTENSION beyond EmerGNN (which has no
    ranking metric); ranks a positive's 34 axis logits, relevant = its true axes.
  - connectivity-stratified reporting (S2 isolated-drug degenerate case).
  - temporal novelty report.

AUROC is Mann-Whitney U (average ranks for ties), validated in _selftest against a
hand-computed reference (sklearn is absent from this venv).
"""
from __future__ import annotations

from typing import Optional

import warnings

import numpy as np
import torch

from .utils import average_precision
from .stage1_split import build_eval_pairs
from .propagation_kg import PropagationKG, connectivity_strata_masks


# ----------------------------- core metrics ----------------------------- #
def _avg_ranks(x: np.ndarray) -> np.ndarray:
    """Ranks (1-based) with ties averaged — like scipy.stats.rankdata('average')."""
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=np.float64)
    sx = x[order]
    i = 0
    n = len(x)
    while i < n:
        j = i
        while j + 1 < n and sx[j + 1] == sx[i]:
            j += 1
        avg = (i + j) / 2.0 + 1.0           # average of 1-based ranks i+1..j+1
        ranks[order[i:j + 1]] = avg
        i = j + 1
    return ranks


def roc_auc_score_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true).astype(np.float64).ravel()
    y_score = np.asarray(y_score).astype(np.float64).ravel()
    n_pos = float((y_true > 0).sum())
    n_neg = float((y_true <= 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = _avg_ranks(y_score)
    sum_pos = ranks[y_true > 0].sum()
    return float((sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def ap_at_k(scores: np.ndarray, labels: np.ndarray, k: Optional[int] = None) -> float:
    """EmerGNN 'AP'/AP@50: sort by score desc (stable), sum labels in top-k / k; k=len//2."""
    scores = np.asarray(scores); labels = np.asarray(labels).astype(np.float64)
    n = len(labels)
    if n == 0:
        return float("nan")
    k = k if k is not None else max(1, n // 2)
    if k >= n:
        return float(labels.sum() / k)
    order = np.argsort(-scores, kind="mergesort")
    ss = scores[order]; ys = labels[order]
    # Tie-safe top-k: items strictly above the k-th score are definitely in; the tie group straddling
    # position k contributes its PREVALENCE times the remaining slots (not stable-order positives-first,
    # which made a constant/saturated model report AP@k=1.0 instead of prevalence).
    thr = ss[k - 1]
    above = ss > thr
    n_above = int(above.sum())
    grp = ss == thr
    grp_n = int(grp.sum())
    grp_prev = float(ys[grp].sum()) / grp_n if grp_n else 0.0
    return float((float(ys[above].sum()) + grp_prev * (k - n_above)) / k)


AXIS_GATE_Q = 0.05             # THE handoff gate: BH q-value over the ADE-axis family, from the
#                                paired bootstrap of H0: AUROC = 0.5. An axis may emit candidates
#                                only if its held-out discrimination is distinguishable from chance
#                                after multiple-testing correction. Declared HERE, once, and read
#                                by gen_candidates -- never chosen after seeing the numbers.
#
# ONE CONDITION, NOT TWO. An earlier version also required val AUPR >= 0.60. That bar was dropped
# because it is a point estimate with no notion of how much data produced it, so it is passed by
# luck on a thin axis and adds nothing on a well-measured one: measured on a real run,
# hepatotoxicity reached AUPR 1.0000 from SEVEN training positives while its AUROC could not even
# be bootstrapped, and gi_irritation reached 0.6317 with a CI of [0.297, 0.875] straddling 0.5.
# The q-test subsumes what the AUPR bar was trying to express -- it fails exactly the axes whose
# apparent performance is not separable from noise -- and it does so with an explicit error rate
# instead of an arbitrary cut. AUPR is still reported for every axis, it just no longer decides.
# An axis with NO q (too few held-out rows to bootstrap) fails: absence of evidence is not evidence.
AXIS_GATE_AUPR = 0.60          # REPORTING ONLY -- retained so the old bar stays visible in the
#                                artifact for comparison. It does NOT enter the gate decision.


def axis_health_report(*, decoder, encoder=None, axis_names, train_counts=None,
                       val_per_axis=None, gate_aupr: float = AXIS_GATE_AUPR,
                       gate_q: float = AXIS_GATE_Q) -> dict:
    """Per-axis learning diagnostics + the handoff gate decision.

    WHY THIS EXISTS. The ADE axes are long-tailed (17 axes, 64,990 : 542 = 120:1 head-to-tail).
    [Kang et al., ICLR 2020] measured exactly the sampling exponents we considered (p_j ~ n_j^q,
    q in {1, 0.5, 0}) and found instance-balanced sampling (q=1, i.e. what this trainer already
    does) gives the BEST representations -- rebalancing the sampler HURTS them -- and that the
    imbalance should be handled at the classifier instead. Our decoder is already per-axis
    (independent w_k, b_k) and our ranking is already within-axis normalised, which makes the
    standard classifier fixes (tau-normalisation, logit adjustment) exact no-ops here: both are
    monotone rescalings INSIDE one axis and cannot reorder it.

    What that leaves is not a calibration question but a QUALITY one -- is a rare axis's w_k
    pointing anywhere useful at all? -- and the only honest answer is its held-out per-axis AUPR.
    Hence: measure, report, and gate the handoff on it. Nothing about training changes.

    Two failure modes are checked directly rather than inferred:
      dead      w_k collapsed to (numerically) zero -> the axis produces a constant score, and a
                within-axis z-score is 0/0. Observed on 2 axes in a 900-drug slice.
      e1_weak   the E1 axis embedding is still ~ its initialisation. Kang's "imbalance does not
                hurt representations" covers a SHARED encoder; E1 adds a PER-AXIS representation
                parameter, which is exactly the kind of thing frequency starves (a tail axis gets
                542 updates per epoch against the head's 64,990). That case is ours, not theirs,
                so it gets its own measurement.
    """
    import torch
    names = [str(a) for a in axis_names]
    K = len(names)
    # NO VALIDATION MEASUREMENT -> NO GATE. On --split all there is no held-out fold, so every axis
    # would score aupr=nan, fail `aupr >= gate`, and the gate would silently reject ALL 17 axes and
    # emit an EMPTY candidate list. A gate with no input must abstain, not condemn: return the
    # diagnostics with allowed_axis_indices = every axis and say so, so an ungated run is visible in
    # the artifact rather than looking like a model that learned nothing.
    _gate_live = bool(val_per_axis)
    # decoder row per axis: LinearDecoder(Wr.weight)[K,d] / Bilinear(W)[K,d,d] / any [K,...] param
    wrow = None
    for p in decoder.parameters():
        if p.dim() >= 2 and p.shape[0] == K:
            wrow = p.detach().reshape(K, -1).float()
            break
    brow = None
    for nm, p in decoder.named_parameters():
        if p.dim() == 1 and p.shape[0] == K and ("bias" in nm):
            brow = p.detach().float()
            break
    wn = (torch.linalg.norm(wrow, dim=1).cpu().numpy() if wrow is not None else np.full(K, np.nan))
    bv = (brow.cpu().numpy() if brow is not None else np.full(K, np.nan))
    base = getattr(encoder, "base", encoder)
    emb = getattr(base, "axis_emb", None) if base is not None else None
    en = (torch.linalg.norm(emb.weight.detach().float(), dim=1).cpu().numpy()
          if emb is not None else np.full(K, np.nan))
    # "dead" is relative to the run's own scale: an absolute epsilon would mis-fire at a different
    # hidden width. A row under 1% of the median row is not a small weight, it is an untrained one.
    wmed = float(np.nanmedian(wn)) if np.isfinite(wn).any() else float("nan")
    # BENJAMINI-HOCHBERG over the per-axis "beats chance" claims. The family is the axes that were
    # actually measured (a p-value exists), NOT all K -- padding the family with unmeasurable axes
    # would inflate the denominator and bury the real ones. One family, declared here, reported as
    # `auroc_q` beside every axis's own p.
    _pv = np.array([float(((val_per_axis or {}).get(nm, {})).get("auroc_p", np.nan))
                    for nm in names], dtype=np.float64)
    _qv = bh_fdr(_pv)
    out, emitting, gated = {}, [], []
    for k, nm in enumerate(names):
        va = (val_per_axis or {}).get(nm, {})
        aupr = float(va.get("aupr", float("nan")))
        dead = bool(np.isfinite(wmed) and wmed > 0 and np.isfinite(wn[k]) and wn[k] < 0.01 * wmed)
        e1_weak = bool(np.isfinite(en[k]) and np.isfinite(np.nanmedian(en))
                       and np.nanmedian(en) > 0 and en[k] < 0.10 * float(np.nanmedian(en)))
        # An axis with NO val positives has no measurement -> it is gated OUT. Absence of evidence
        # is not evidence of learning, and shipping its candidates would be an unbacked claim.
        # (Unless there is no validation fold AT ALL -- see _gate_live: then nothing was measured for
        # any axis and the gate abstains rather than rejecting the whole vocabulary. A dead decoder
        # row is still a hard reject there: that one is measured from the weights, not from a split.)
        beats = bool(np.isfinite(_qv[k]) and _qv[k] < gate_q)
        if _gate_live:
            ok = bool(beats and not dead)
            # name the FAILING condition; "GATED-OUT" with no reason is unauditable
            # "failed the test" and "could not run the test" are different facts and get different
            # names. An axis with a healthy AUROC but no q was not refuted -- there were simply too
            # few held-out rows to bootstrap (the _auroc_boot m<8 floor). Both still fail the gate,
            # because a claim needs evidence either way, but only one of them is a negative result.
            why = ("dead_decoder_row" if dead else
                   "no_val_measurement" if not np.isfinite(aupr) else
                   "too_few_val_rows_to_test" if not np.isfinite(_qv[k]) else
                   "not_distinguishable_from_chance" if not beats else "")
        else:
            ok = not dead
            why = "dead_decoder_row" if dead else ""
        out[nm] = {"axis_index": k, "n_train_pos": int((train_counts or {}).get(nm, 0)),
                   "w_norm": float(wn[k]), "bias": float(bv[k]), "axis_emb_norm": float(en[k]),
                   "val_auroc": float(va.get("auroc", float("nan"))), "val_aupr": aupr,
                   # bootstrap CI + p for H0: AUROC=0.5, and the BH q over the 17-axis family
                   "val_auroc_ci_lo": float(va.get("auroc_ci_lo", float("nan"))),
                   "val_auroc_ci_hi": float(va.get("auroc_ci_hi", float("nan"))),
                   "val_auroc_p": float(_pv[k]), "val_auroc_q": float(_qv[k]),
                   "beats_chance_q05": bool(np.isfinite(_qv[k]) and _qv[k] < 0.05),
                   "val_n_pos": int(va.get("n_pos", 0)), "dead_decoder_row": dead,
                   "e1_embedding_weak": e1_weak, "passes_handoff_gate": ok,
                   "gate_fail_reason": why}
        (emitting if ok else gated).append(nm)
    _nq = int(np.isfinite(_qv).sum())
    return {"gate_q": float(gate_q), "gate_aupr_reporting_only": float(gate_aupr), "n_axes": K,
            # the BH family and its outcome, so the multiple-testing account is in the artifact
            "bh_family_size": _nq,
            "n_axes_beating_chance_q05": int(sum(1 for v in out.values() if v["beats_chance_q05"])),
            # `gate_live=False` means no validation fold existed, so the AUPR bar was NOT applied and
            # only dead decoder rows were rejected. Any downstream claim of "these axes passed a
            # held-out bar" is false for such a run; the flag is what makes that checkable.
            "gate_live": _gate_live,
            "axes_emitting": emitting, "axes_gated_out": gated,
            "allowed_axis_indices": sorted(out[n]["axis_index"] for n in emitting),
            "per_axis": out}


def propensity_baseline(bundle, split, sampler, rng, *, batch_size: int = 64) -> dict:
    """Degree-only baseline on the SAME eval set the model is scored on.

    WHY THIS IS MANDATORY UNDER A TRANSDUCTIVE SPLIT. With --split random every drug appears in
    training, so a model can score a pair well by remembering WHICH DRUGS interact a lot rather
    than anything about the pair. That failure mode is not hypothetical -- it is the standing
    critique of transductive link-prediction evaluation, and it inflates AUROC to near-SOTA with
    no interaction modelling at all. The only honest way to report a transductive number is beside
    the number a degree-only predictor gets on the identical set, so a reader can see how much of
    the headline is interaction and how much is popularity.

    The predictor is deliberately the crudest possible: score(a,b) = log(1+deg(a)) + log(1+deg(b)),
    where deg is the drug's TRAIN-set DDI degree. No features, no graph, no learning. It is
    evaluated through the same build_eval_pairs negatives and the same per-axis machinery, so the
    comparison is like-for-like.

    Reported as `auroc`/`aupr` (macro over axes) plus `n_pos`. A model whose AUROC is close to
    this one has not been shown to model interaction, whatever its absolute value.
    """
    pairs = bundle.labels.pairs
    pairs = pairs.numpy() if hasattr(pairs, "numpy") else np.asarray(pairs)
    tr = np.asarray(split.train_idx)
    deg = np.bincount(pairs[tr].reshape(-1), minlength=bundle.graph.num_drugs).astype(np.float64)
    lg = np.log1p(deg)
    idx = np.asarray(split.test_idx if len(split.test_idx) else split.val_idx)
    if len(idx) == 0:
        return {"auroc": float("nan"), "aupr": float("nan"), "n_pos": 0}
    ph, pt, pos_y, nh, nt = build_eval_pairs(bundle.labels, idx, sampler, rng)
    K = pos_y.shape[1]
    # broadcast the SAME scalar to every axis: the baseline is axis-blind by construction, which is
    # exactly the point -- if it matches the model, the model's axis resolution bought nothing.
    ps = np.repeat((lg[ph] + lg[pt])[:, None], K, axis=1)
    ns = np.repeat((lg[nh] + lg[nt])[:, None], K, axis=1)
    m = per_axis_metrics(ps, ns, pos_y,
                         axis_names=list(getattr(bundle.labels, "axis_names", []) or []) or None)
    return {"auroc": m["auroc"], "aupr": m["aupr"], "n_pos": int(len(idx)),
            "predictor": "log1p(train_ddi_degree(a)) + log1p(train_ddi_degree(b))"}


def bh_fdr(pvals) -> np.ndarray:
    """Benjamini-Hochberg q-values, same order as the input. NaN p-values return NaN q.

    Used for ONE family only: the per-axis "this axis discriminates better than chance" claims.
    Making that claim 17 times is multiple testing and is reported as such. It is deliberately NOT
    applied to the candidate list -- a candidate is a hypothesis, not a tested result, and the
    multiplicity there is handled where the tests actually happen (the EHR confirmation stage,
    calibrate_reri._bh_fdr, over the adequately-powered family).
    """
    p = np.asarray(pvals, dtype=np.float64)
    q = np.full(p.shape, np.nan)
    ok = np.where(np.isfinite(p))[0]
    if len(ok) == 0:
        return q
    pv = p[ok]
    order = np.argsort(pv, kind="mergesort")
    n = len(pv)
    prev = 1.0
    qq = np.empty(n)
    for rank in range(n - 1, -1, -1):
        i = order[rank]
        prev = min(prev, pv[i] * n / (rank + 1))
        qq[i] = prev
    q[ok] = qq
    return q


def _auroc_boot(pos: np.ndarray, neg: np.ndarray, B: int, seed: int = 0):
    """Paired bootstrap of AUROC -> (lo, hi, p) for H0: AUROC = 0.5.

    RESAMPLES ROWS, NOT SCORES. Each evaluation row contributes one positive and its ONE
    axis-matched corrupted negative (build_eval_pairs), so positives and negatives are PAIRED and
    are not two independent samples. A Mann-Whitney/DeLong standard error would assume independence
    and understate the variance; resampling the row index carries the pair along and needs no
    distributional assumption at all.

    p is the two-sided bootstrap p-value with the +1 correction, so it can never be exactly 0 and
    is bounded below by 1/(B+1) -- an honest floor rather than a fabricated certainty.
    """
    m = len(pos)
    if m < 8:                       # too few rows for a resample to mean anything
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    lab = np.concatenate([np.ones(m), np.zeros(m)])
    aucs = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, m, size=m)
        aucs[b] = roc_auc_score_np(lab, np.concatenate([pos[idx], neg[idx]]))
    aucs = aucs[np.isfinite(aucs)]
    if len(aucs) < B // 2:
        return float("nan"), float("nan"), float("nan")
    lo, hi = np.percentile(aucs, [2.5, 97.5])
    n = len(aucs)
    p = 2.0 * min((np.sum(aucs <= 0.5) + 1) / (n + 1), (np.sum(aucs >= 0.5) + 1) / (n + 1))
    return float(lo), float(hi), float(min(p, 1.0))


def per_axis_metrics(pos_scores, neg_scores, pos_y, row_mask: Optional[np.ndarray] = None,
                     threshold: float = 0.5, axis_names: Optional[list] = None,
                     bootstrap: int = 0, seed: int = 0) -> dict:
    """Macro AUROC/AUPR/AP@50 over axes with >=1 positive, EmerGNN protocol:
    per axis r, score = pos pairs' score on r ++ paired negs' score on r; label 1/0.

    ALSO threshold-based classification metrics on the SAME balanced pos/neg set (the field's
    F1/Accuracy/Kappa; e.g. SumGNN/KnowDDI report these). score_pairs() returns sigmoid
    PROBABILITIES, so the decision boundary is prob>0.5 (== logit>0); threshold defaults to 0.5.
    (Passing threshold=0.0 here is the historical BUG that classified every prob>0 as positive ->
    acc 0.5, kappa 0.) macro-F1 = mean per-axis F1; accuracy + Cohen's kappa are pooled (micro).
    Meaningful HERE because the set is balanced 1:1 — do NOT reuse on the imbalanced 1:R set."""
    pos_scores = np.asarray(pos_scores); neg_scores = np.asarray(neg_scores)
    pos_y = np.asarray(pos_y)
    if row_mask is not None:
        pos_scores, neg_scores, pos_y = pos_scores[row_mask], neg_scores[row_mask], pos_y[row_mask]
    n, K = pos_y.shape
    aurocs, auprs, ap50s, f1s, per_axis = [], [], [], [], {}
    _NONFINITE_AXES = []
    TP = FP = FN = TN = 0                                  # pooled for accuracy + kappa
    for r in range(K):
        idx = pos_y[:, r] > 0
        m = int(idx.sum())
        if m == 0:
            continue
        score = np.concatenate([pos_scores[idx, r], neg_scores[idx, r]])
        label = np.concatenate([np.ones(m), np.zeros(m)])
        # NON-FINITE GUARD (2026-08-09). average_precision() returns 1.0 -- not NaN -- when every
        # score is NaN, because its precision array degenerates; roc_auc_score_np() returns 0.0 on
        # the same input. Measured on the real run: ourmodel_s2_v2fullneg diverged to loss=NaN at
        # epoch 3 and the evaluator reported val_aupr=1.0000 / val_auroc=0.0000 for nine straight
        # epochs. `improved = (not isnan(val_aupr)) and val_aupr > best_val` accepted 1.0 as a new
        # best, wrote best.pt from diverged weights, and the run then "converged" by early stop.
        # A NaN score is missing information, so the metric must be missing too -- never a perfect
        # one. Reported as NaN, which the macro skips and `improved` rejects, so a diverged run
        # stops instead of banking a fake 1.0.
        if not np.isfinite(score).all():
            n_bad = int((~np.isfinite(score)).sum())
            _NONFINITE_AXES.append((r, n_bad, len(score)))
            au = pr = ap = f1 = float("nan")
            per_axis[r] = {"auroc": au, "aupr": pr, "ap50": ap, "f1": f1, "n_pos": m,
                           "nonfinite_scores": n_bad}
            continue
        au = roc_auc_score_np(label, score)
        pr = average_precision(label, score)
        ap = ap_at_k(score, label)
        # --- binary classification at the trained boundary (logit>threshold) ---
        pred = score > threshold
        lab = label > 0
        tp = int(np.sum(pred & lab)); fp = int(np.sum(pred & ~lab))
        fn = int(np.sum(~pred & lab)); tn = int(np.sum(~pred & ~lab))
        TP += tp; FP += fp; FN += fn; TN += tn
        f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else float("nan")
        rec = {"auroc": au, "aupr": pr, "ap50": ap, "f1": f1, "n_pos": m}
        if bootstrap:
            # H0: this axis does not discriminate (AUROC = 0.5). The bar the Layer 1 gate applies
            # is an AUPR threshold, which says nothing about whether the estimate is distinguishable
            # from chance on a thin axis -- this is what says that.
            lo, hi, pv = _auroc_boot(pos_scores[idx, r], neg_scores[idx, r], int(bootstrap),
                                     seed=int(seed) + r)
            rec.update(auroc_ci_lo=lo, auroc_ci_hi=hi, auroc_p=pv)
        per_axis[r] = rec
        if not np.isnan(au):
            aurocs.append(au)
        if not np.isnan(pr):
            auprs.append(pr)
        ap50s.append(ap)
        if not np.isnan(f1):
            f1s.append(f1)
    macro = lambda xs: float(np.mean(xs)) if xs else float("nan")
    tot = TP + FP + FN + TN
    accuracy = (TP + TN) / tot if tot else float("nan")
    if tot:                                                # Cohen's kappa (2-class, chance-corrected)
        p_pred1 = (TP + FP) / tot
        p_true1 = (TP + FN) / tot
        p_e = p_pred1 * p_true1 + (1 - p_pred1) * (1 - p_true1)
        kappa = (accuracy - p_e) / (1 - p_e) if (1 - p_e) > 0 else float("nan")
    else:
        kappa = float("nan")
    # PERSIST the per-axis breakdown, keyed by NAME when we have one. It was computed here and then
    # discarded (only its length escaped, as n_axes_scored), so nothing downstream could ever see
    # whether a rare axis had learned anything -- the single measurement the axis-imbalance decision
    # rests on. Keying by name rather than index also survives any future change to the axis order.
    named = {(axis_names[r] if axis_names is not None and r < len(axis_names) else str(r)): v
             for r, v in per_axis.items()}
    if _NONFINITE_AXES:
        tot = sum(b for _, b, _ in _NONFINITE_AXES)
        warnings.warn(
            f"[eval] NON-FINITE SCORES on {len(_NONFINITE_AXES)} axis/axes "
            f"({tot} cells): the model produced NaN/inf, so those axes report NaN instead of a\n"
            f"        spurious AUPR 1.0. If this fires during training the run has DIVERGED -- do\n"
            f"        not trust any checkpoint written after it. axes={[r for r, _, _ in _NONFINITE_AXES]}",
            RuntimeWarning, stacklevel=2)
    return {"auroc": macro(aurocs), "aupr": macro(auprs), "ap50": macro(ap50s),
            "f1_macro": macro(f1s), "accuracy": accuracy, "kappa": kappa,
            "n_axes_scored": len(per_axis), "per_axis": named}


def ranking_metrics(pos_scores, pos_y, ks=(1, 3, 5, 10),
                    row_mask: Optional[np.ndarray] = None) -> dict:
    """Within-row filtered ranking over a positive's 34 axis logits.
    Hits@K = fraction of rows with >=1 true axis in top-K. MRR (filtered): for each true
    axis a, rank a among {a} ∪ negatives (other true axes removed); reciprocal rank."""
    pos_scores = np.asarray(pos_scores); pos_y = np.asarray(pos_y)
    if row_mask is not None:
        pos_scores, pos_y = pos_scores[row_mask], pos_y[row_mask]
    n, K = pos_y.shape
    hits = {k: [] for k in ks}
    rr = []
    n_q = 0
    for i in range(n):
        rel = np.where(pos_y[i] > 0)[0]
        if len(rel) == 0:
            continue
        n_q += 1
        sc = pos_scores[i]
        relset = set(rel.tolist())
        neg_j = [j for j in range(K) if j not in relset]
        neg_sc = sc[neg_j] if neg_j else np.empty(0)
        # AVERAGE-TIE rank of each true axis among the non-relevant negatives (∪ itself). Strict '>'
        # alone resolved every tie in the true axis's favour, so a constant/saturated model scored
        # MRR/Hits ~1.0 (same artifact family as the AUPR tie bug). ties/2 splits tied ranks fairly.
        best_rank = np.inf
        for a in rel:
            higher = int((neg_sc > sc[a]).sum())
            ties = int((neg_sc == sc[a]).sum())
            rank_a = higher + ties / 2.0 + 1.0
            rr.append(1.0 / rank_a)
            if rank_a < best_rank:
                best_rank = rank_a
        for k in ks:
            hits[k].append(1.0 if best_rank <= k else 0.0)
    out = {"mrr": float(np.mean(rr)) if rr else float("nan"), "n_queries": n_q}
    for k in ks:
        out[f"hits@{k}"] = float(np.mean(hits[k])) if hits[k] else float("nan")
    return out


# ----------------------------- scoring ----------------------------- #
@torch.no_grad()
def score_pairs(encoder, decoder, kg, node_feat, head: np.ndarray, tail: np.ndarray,
                batch_size: int = 256, axes: Optional[np.ndarray] = None) -> np.ndarray:
    """axes=None  -> [n, n_axes] : one forward per pair, all axis logits (faithful path).
    axes given -> [n]        : one forward per (pair, axis), the logit of THAT axis only.

    The second form exists for the axis-conditioned encoder (E1), whose propagation depends on
    the axis: a single forward is then valid for one axis only, and reading the other 33 columns
    would report numbers produced by a flow that was asked a different question."""
    encoder.eval(); decoder.eval()
    n = len(head)
    per_axis = axes is not None
    out = (np.zeros(n, dtype=np.float64) if per_axis
           else np.zeros((n, decoder.out_features), dtype=np.float64))
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        h = torch.as_tensor(head[s:e], dtype=torch.long)
        t = torch.as_tensor(tail[s:e], dtype=torch.long)
        if per_axis:
            ax = torch.as_tensor(axes[s:e], dtype=torch.long)
            eo = encoder.encode_pairs(kg, h, t, node_feat, axes=ax)
            lg = torch.sigmoid(decoder(eo.pair_repr))
            out[s:e] = lg.gather(1, ax.to(lg.device).view(-1, 1)).squeeze(1).cpu().numpy()
        else:
            eo = encoder.encode_pairs(kg, h, t, node_feat)
            out[s:e] = torch.sigmoid(decoder(eo.pair_repr)).cpu().numpy()
    return out


def eval_split(encoder, decoder, eval_kg, node_feat, labels, idx, sampler, rng,
               *, batch_size: int = 64, row_strata: Optional[dict] = None,
               bootstrap: int = 0, return_raw: bool = False) -> dict:
    # return_raw is ADDITIVE and defaults off: the training-time call path is byte-identical
    # without it. It exists so scripts/eval_final.py can resample the SAME (row -> positive,
    # matched negative) pairs this function built and recompute every metric on the resample,
    # instead of re-deriving the scoring loop and risking a silent divergence from the numbers
    # the early-stopping monitor saw.
    idx = np.asarray(idx)
    if len(idx) == 0:
        return {"overall": {}, "n_pos": 0}
    axnames = list(getattr(labels, "axis_names", []) or []) or None
    ph, pt, pos_y, nh, nt = build_eval_pairs(labels, idx, sampler, rng)
    if isinstance(eval_kg, PropagationKG):
        eval_kg.assert_no_query_leak(torch.as_tensor(ph), torch.as_tensor(pt))  # HARD gate
    # audit-r7 A4: score positives and negatives in ONE INTERLEAVED pass, not two separate calls.
    # A subgraph encoder extracts a BATCH-UNION neighbourhood under a single node budget, so a
    # pair's receptive field depends on which other pairs share its batch (measured on the real
    # graph: the same pair keeps 100% / 33.9% / 31.1% / 17.7% of its solo neighbourhood when batched
    # with 1 / 2 / 4 / 8 pairs). Scoring the two arrays separately therefore put each positive and
    # its paired negative under DIFFERENT truncation regimes, and the effect hits only the
    # union-subgraph model (a per-pair baseline like KnowDDI is immune) -- an asymmetry in the very
    # 1:1 comparison the paper reports. Interleaving row i's positive and negative into the same
    # segment makes the comparison within-batch and identical for both arms.
    if bool(getattr(encoder, "axis_conditioned", False)):
        # E1: the flow depends on the axis, so score exactly the cells the metrics read -- the
        # (row, TRUE axis) pairs. per_axis_metrics only ever touches pos_scores[idx, r] where
        # pos_y[idx, r] > 0, so every cell it reads is filled. Cost is the mean number of true
        # axes per pair (measured 1.04 of 34), i.e. essentially the same as the faithful path;
        # materialising all 34 columns would be 34 forwards per row.
        rr, aa = np.nonzero(pos_y > 0)
        m = len(rr)
        ih = np.empty(2 * m, dtype=np.int64); it = np.empty(2 * m, dtype=np.int64)
        ih[0::2] = ph[rr]; ih[1::2] = nh[rr]
        it[0::2] = pt[rr]; it[1::2] = nt[rr]
        iax = np.repeat(aa, 2)
        flat = score_pairs(encoder, decoder, eval_kg, node_feat, ih, it, batch_size, axes=iax)
        pos_scores = np.full(pos_y.shape, np.nan); neg_scores = np.full(pos_y.shape, np.nan)
        pos_scores[rr, aa] = flat[0::2]; neg_scores[rr, aa] = flat[1::2]
        # ranking_metrics ranks a positive's axis against the OTHER 33, which would need 34
        # forwards per row. Deliberately not computed here: the early-stop signal is macro AUPR,
        # and silently reporting an MRR computed on NaNs would be worse than reporting none.
        overall = {**per_axis_metrics(pos_scores, neg_scores, pos_y, axis_names=axnames,
                                      bootstrap=bootstrap),
                   "mrr": float("nan"), "n_queries": 0,
                   **{f"hits@{k}": float("nan") for k in (1, 3, 5, 10)}}
    else:
        inter_h = np.empty(2 * len(ph), dtype=np.int64); inter_t = np.empty(2 * len(ph), dtype=np.int64)
        inter_h[0::2] = ph; inter_h[1::2] = nh
        inter_t[0::2] = pt; inter_t[1::2] = nt
        all_scores = score_pairs(encoder, decoder, eval_kg, node_feat, inter_h, inter_t, batch_size)
        pos_scores, neg_scores = all_scores[0::2], all_scores[1::2]
        overall = {**per_axis_metrics(pos_scores, neg_scores, pos_y, axis_names=axnames,
                                      bootstrap=bootstrap),
                   **ranking_metrics(pos_scores, pos_y)}
    res = {"overall": overall, "n_pos": int(len(idx))}
    if return_raw:
        res["raw"] = {"pos_scores": pos_scores, "neg_scores": neg_scores, "pos_y": pos_y,
                      "axis_names": axnames, "head": ph, "tail": pt}
    if row_strata:
        strata = {}
        for name, mask in row_strata.items():
            if name == "counts":
                continue
            mask = np.asarray(mask)
            cnt = int(mask.sum())
            if cnt == 0:
                strata[name] = {"n": 0, "auroc": float("nan"), "aupr": float("nan"),
                                "ap50": float("nan")}
                continue
            pm = {**per_axis_metrics(pos_scores, neg_scores, pos_y, row_mask=mask),
                  **ranking_metrics(pos_scores, pos_y, row_mask=mask), "n": cnt}
            # strata are a connectivity breakdown, not an axis one; keeping a 17-axis dict per
            # stratum would multiply summary.json by the stratum count for no decision it informs.
            pm.pop("per_axis", None)
            strata[name] = pm
        res["strata"] = strata
    return res


def discovery_eval(encoder, decoder, eval_kg, node_feat, bundle, idx, rng, *,
                   neg_ratio: int = 100, ks=(10, 50, 100), max_pos: int = 300,
                   batch_size: int = 256) -> dict:
    """DISCOVERY-REALISTIC evaluation (the protocol the final audit asked for).

    For each held-out positive (pair, axis), rank the true pair against `neg_ratio`
    axis-SHARING UNOBSERVED negatives (corrupt one endpoint to another drug that ALSO
    carries that axis, not a known pair) — the hard, confusable distribution stage6
    actually proposes from, at a realistic ~1:R base rate. Reports MRR/Hits@k/precision@k
    and AUPR at 1:R, plus LIFT over the shared-axis prior (random ranking among sharers).

    eval_kg should be the transductive TEST KG (facts = train+valid positives, NOT test),
    so the true pair's own edge is absent (leak-safe; asserted)."""
    idx = np.asarray(idx)
    if len(idx) == 0:
        return {"n_queries": 0}
    # E1 SUPPORT (was NotImplementedError). The guard was correct to refuse rather than score at a
    # flow conditioned on the wrong axis, but its premise -- "unreachable on the deployed path" --
    # stopped holding: the deployed training run passes --axis-conditioned AND has a non-empty test
    # split, so run_experiment raised here AFTER training finished. best.pt survived but summary.json
    # never got written, which is also where axis_health (the handoff gate's only input) lives.
    # Wiring is exact, not approximate: this metric already ranks each true (pair, axis) against its
    # negatives AT THAT AXIS, so every scoring slot has exactly one axis, and score_pairs already
    # accepts a per-row `axes` array returning that axis's logit alone.
    _axis_cond = bool(getattr(encoder, "axis_conditioned", False))
    profile = bundle.drug_axis_profile
    known = bundle.known_pairs
    pairs = bundle.labels.pairs.numpy()[idx]
    labels = bundle.labels.labels.numpy()[idx]
    axis_drugs = {k: np.where(profile[:, k] > 0)[0] for k in range(labels.shape[1])}

    score_list, queries = [], []   # score_list: (a,b); queries: (true_slot,[neg_slots],k)
    slot_axis = []                 # E1: axis each slot must be scored AT (one per score_list entry)
    n_done = 0
    for r in range(len(pairs)):
        if n_done >= max_pos:
            break
        a, b = int(pairs[r, 0]), int(pairs[r, 1])
        true_key = (a, b) if a < b else (b, a)
        for k in np.where(labels[r] > 0)[0]:
            pool = axis_drugs[int(k)]
            if len(pool) < 3:
                continue
            negs, tries, chosen = [], 0, set()
            while len(negs) < neg_ratio and tries < neg_ratio * 10:
                tries += 1
                d = int(rng.choice(pool))
                pa, pb = (a, d) if rng.random() < 0.5 else (d, b)
                if pa == pb:
                    continue
                key = (pa, pb) if pa < pb else (pb, pa)
                if key in known or key == true_key or key in chosen:  # dedup: no repeated negative
                    continue
                chosen.add(key); negs.append(key)
            if not negs:
                continue
            ts = len(score_list); score_list.append((a, b)); slot_axis.append(int(k))
            ns = []
            for (na, nb) in negs:
                ns.append(len(score_list)); score_list.append((na, nb)); slot_axis.append(int(k))
            queries.append((ts, ns, int(k)))
            n_done += 1
            if n_done >= max_pos:
                break
    if not queries:
        return {"n_queries": 0}
    arr = np.array(score_list, dtype=np.int64)
    if isinstance(eval_kg, PropagationKG):
        eval_kg.assert_no_query_leak(torch.as_tensor(pairs[:, 0]), torch.as_tensor(pairs[:, 1]))
    if _axis_cond:
        # [n_slots] -- already the requested axis's logit, so no second index below.
        probs = score_pairs(encoder, decoder, eval_kg, node_feat, arr[:, 0], arr[:, 1], batch_size,
                            axes=np.asarray(slot_axis, dtype=np.int64))
    else:
        probs = score_pairs(encoder, decoder, eval_kg, node_feat, arr[:, 0], arr[:, 1], batch_size)
    rr, hits = [], {k: [] for k in ks}
    ap_s, ap_l = [], []
    for (ts, ns, k) in queries:
        tscore = probs[ts] if _axis_cond else probs[ts, k]
        nscores = probs[ns] if _axis_cond else probs[ns, k]
        # AVERAGE-TIE rank (matches ranking_metrics above + tie-safe average_precision). Strict '>'
        # alone resolved every positive-vs-negative tie in the positive's favour, so a saturated model
        # (many exact-tie scores) got rank 1 -> MRR/Hits/lift inflated. ties/2 splits tied ranks fairly.
        higher = int((nscores > tscore).sum())
        ties = int((nscores == tscore).sum())
        rank = higher + ties / 2.0 + 1.0
        rr.append(1.0 / rank)
        for kk in ks:
            hits[kk].append(1.0 if rank <= kk else 0.0)
        ap_s.append(tscore); ap_l.append(1.0)
        ap_s.extend(nscores.tolist()); ap_l.extend([0.0] * len(ns))
    R = neg_ratio
    # baselines from the ACTUAL per-query negative counts, not a hard-coded R: queries can have < R
    # negatives (small axis-sharer pool / tries cap), so 1/(R+1) would understate the random base rate
    # and INFLATE the reported lift. neg_counts[q] = # negatives that query actually got.
    neg_counts = [len(ns) for (_, ns, _) in queries]
    n_q = len(queries); total_negs = int(sum(neg_counts))
    mrr = float(np.mean(rr))
    aupr = average_precision(np.array(ap_l), np.array(ap_s))
    base_mrr = float(np.mean([float(np.sum(1.0 / np.arange(1, m + 2)) / (m + 1)) for m in neg_counts]))
    base_aupr = n_q / (n_q + total_negs) if (n_q + total_negs) else float("nan")   # pooled 1:R base rate
    out = {"n_queries": n_q, "neg_ratio": R, "mrr": mrr,
           "mrr_baseline": base_mrr, "mrr_lift": mrr / base_mrr if base_mrr else float("nan"),
           "aupr": float(aupr), "aupr_baseline": base_aupr,
           "aupr_lift": float(aupr) / base_aupr if base_aupr else float("nan")}
    for kk in ks:
        out[f"hits@{kk}"] = float(np.mean(hits[kk]))
        out[f"hits@{kk}_baseline"] = float(np.mean([min(1.0, kk / (m + 1)) for m in neg_counts]))
    return out


def connectivity_report(graph, labels, idx) -> dict:
    return connectivity_strata_masks(graph, labels, idx)


def temporal_novelty_report(encoder, decoder, eval_kg, node_feat, bundle, split,
                            sampler, rng, *, batch_size: int = 64) -> dict:
    if split.meta.get("temporal_stub"):
        return {"temporal_stub": True, "reason": split.meta.get("reason", "")}
    r = eval_split(encoder, decoder, eval_kg, node_feat, bundle.labels, split.test_idx,
                   sampler, rng, batch_size=batch_size)
    r["temporal_stub"] = False
    r["meta"] = split.meta
    return r


def run_eval_suite(config, encoder, decoder, eval_kg, node_feat, bundle, split, sampler,
                   rng, *, log_path: Optional[str] = None, epoch: Optional[int] = None,
                   strata: bool = False) -> dict:
    row_strata = (connectivity_report(bundle.graph, bundle.labels, split.test_idx)
                  if strata else None)
    val = eval_split(encoder, decoder, eval_kg, node_feat, bundle.labels, split.val_idx,
                     sampler, rng, batch_size=config.infer.batch_size)
    test = eval_split(encoder, decoder, eval_kg, node_feat, bundle.labels, split.test_idx,
                      sampler, rng, batch_size=config.infer.batch_size,
                      row_strata=row_strata)
    rec = {"epoch": epoch, "val": val, "test": test}
    if log_path:
        import json
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
    return rec


def _selftest() -> None:
    import sys
    # AUROC vs hand Mann-Whitney (incl ties). Known case: scores with a tie.
    y = np.array([1, 0, 1, 0]); s = np.array([0.9, 0.1, 0.8, 0.2])
    assert abs(roc_auc_score_np(y, s) - 1.0) < 1e-9
    # tie case: pos and neg tie at same score -> AUC 0.5 contribution
    y2 = np.array([1, 0]); s2 = np.array([0.5, 0.5])
    assert abs(roc_auc_score_np(y2, s2) - 0.5) < 1e-9
    # a 3-pos/3-neg hand case: ranks of pos = ?, compute closed form
    y3 = np.array([1, 1, 0, 1, 0, 0]); s3 = np.array([0.6, 0.55, 0.5, 0.45, 0.4, 0.3])
    # pos scores .6,.55,.45 ; neg .5,.4,.3 ; pairs pos>neg: (.6>all3)=3,(.55>all3)=3,(.45>.4,.3)=2 ->8/9
    assert abs(roc_auc_score_np(y3, s3) - 8.0 / 9.0) < 1e-9
    # ap_at_k: balanced 2n, k=n
    assert abs(ap_at_k(np.array([.9, .8, .2, .1]), np.array([1, 0, 1, 0])) - 0.5) < 1e-9
    # per_axis on a tiny synthetic
    ps = np.array([[0.9, 0.1], [0.8, 0.2]]); ns = np.array([[0.2, 0.3], [0.3, 0.1]])
    py = np.array([[1, 0], [1, 1]])
    pm = per_axis_metrics(ps, ns, py)
    assert 0 <= pm["auroc"] <= 1 and 0 <= pm["aupr"] <= 1 and 0 <= pm["ap50"] <= 1
    # ranking monotonic hits@1<=hits@2 and mrr in (0,1]
    rk = ranking_metrics(np.array([[0.9, 0.1, 0.5], [0.2, 0.8, 0.3]]),
                         np.array([[1, 0, 0], [0, 1, 0]]), ks=(1, 2, 3))
    assert rk["hits@1"] <= rk["hits@2"] <= rk["hits@3"] and 0 < rk["mrr"] <= 1
    assert "sklearn" not in sys.modules and "scipy" not in sys.modules
    print("[eval_suite] OK roc_auc(Mann-Whitney) + ap50 + per_axis + ranking; no sklearn/scipy")


if __name__ == "__main__":
    _selftest()
