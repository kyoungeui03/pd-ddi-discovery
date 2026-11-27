"""
filter_candidates.py — POST-generation candidate funnel for the project's target:
"two ALREADY-WIDELY-USED drugs, a PD DDI+ADE NOT recorded in DrugBank, verifiable in EHR."

Applies three cheap/static sieves to a candidates.parquet (from gen_candidates), in order:
  1. Novelty — applied at GENERATION, at the (pair, ADE-axis) TRIPLE level, NOT at the pair level.
     gen_candidates removes any triple DrugBank already documents (and any pair it documents only
     generically), so the input contains no documented (pair, axis) triple. It does NOT contain only
     unrecorded PAIRS: a pair DrugBank records for one axis stays eligible for a DIFFERENT axis --
     that is the intended discovery mode ("this combination is known to raise QTc; the model
     predicts it also causes CNS depression, which nobody has reported"). Measured on the existing
     500-row artifacts: 52.6% (ourmodel) / 61.0% (knowddi) of emitted candidates are DrugBank-
     RECORDED pairs, 78/100 and 86/100 within the top-100 (under --split all every one of those is
     also a training positive, which is why they concentrate at the top). Report novelty as
     TRIPLE-level and state that fraction; do not write "DrugBank-absent pairs" (audit-r7 C1).
  2. widely-used (BOTH drugs) — drug.parquet proxy (approved & not-withdrawn & marketed breadth:
     number_of_formulations / trade_names). ADAPTER: if optimuskg/derived/drug_rx_prevalence.csv
     exists (drug_id,rx_count) it overrides the proxy. NB: this is a cheap PRE-PRUNE; the real
     widely-used/power test is EHR co-prescription downstream (NC-CSF).
  3. DIPULSE (neither drug ALONE causes the ADE) — SIDER single-drug profile
     (optimuskg/derived/sider_drug_axis.parquet from build_sider_axis.py; preferred over
     OnSIDES). A pair (A,B) for axis k is kept only if neither A nor B is documented to cause k on
     its own; a `dipulse_conf` column records how much reference coverage backs that (high=both
     covered, medium=one, low=neither). --neither-alone-source is SIDER-only by choice (see
     the argparse comment); the loader implements onsides/both but the CLI does not offer them.

The GNN training is untouched — these are downstream selection filters only.

Run: .venv/bin/python scripts/filter_candidates.py --candidates results/<tag>/candidates.parquet
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HOME = Path(__file__).resolve().parent.parent
DRUG_PARQUET = HOME / "optimuskg" / "nodes" / "drug.parquet"
DRUG_GENE_PARQUET = HOME / "optimuskg" / "edges" / "drug_gene.parquet"
SIDER_PROFILE = HOME / "optimuskg" / "derived" / "sider_drug_axis.parquet"     # preferred
ONSIDES_PROFILE = HOME / "optimuskg" / "derived" / "onsides_drug_axis.parquet"  # broad fallback
RX_ADAPTER = HOME / "optimuskg" / "derived" / "drug_rx_prevalence.csv"   # optional real Rx counts

# PK (disposition) drug->gene relations; everything ELSE is a PD therapeutic-target action.
_PK_DRUG_GENE_RELATIONS = frozenset({"ENZYME", "TRANSPORTER", "CARRIER", "SUBSTRATE"})


def _load_props(v):
    return v if isinstance(v, dict) else (json.loads(v) if isinstance(v, str) else {})


def _as_bool(v) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return bool(v)
    if isinstance(v, str):
        return v.strip().lower() in ("true", "1", "yes", "t")
    return False


def _as_count(v) -> int:
    """len() of a list, or a parsed number, else 0 — for number_of_formulations / trade_names."""
    if isinstance(v, (list, tuple, np.ndarray)):
        return int(len(v))
    if isinstance(v, bool):
        return 0
    if isinstance(v, (int, float)):
        return int(v) if v == v else 0        # NaN -> 0
    if isinstance(v, str):
        s = v.strip()
        if not s:
            return 0
        try:
            return int(float(s))
        except ValueError:
            return 1                            # a single non-empty string = 1 name
    return 0


def build_widely_used(min_formulations: int, min_trade: int, rx_min: float) -> tuple[dict, dict]:
    """Return (widely_used[drug_id]->bool, score[drug_id]->float).
    Base = drug.parquet marketed proxy for EVERY drug. ADAPTER: if drug_rx_prevalence.csv exists it
    OVERLAYS (overrides only the drugs it lists; the proxy still covers every drug it omits), so a
    partial Rx table can't silently drop the rest of the candidate universe."""
    dp = pd.read_parquet(DRUG_PARQUET)
    wu, score = {}, {}
    for did, props in zip(dp["id"].tolist(), dp["properties"].map(_load_props).tolist()):
        approved = _as_bool(props.get("is_approved", props.get("approved")))
        withdrawn = _as_bool(props.get("has_been_withdrawn", props.get("withdrawn")))
        n_form = _as_count(props.get("number_of_formulations"))
        n_trade = _as_count(props.get("trade_names"))
        marketed = approved and not withdrawn
        widely = marketed and (n_form >= min_formulations or n_trade >= min_trade)
        wu[str(did)] = bool(widely)
        score[str(did)] = float(n_form + n_trade) if marketed else 0.0
    src = (f"proxy(approved & !withdrawn & formulations>={min_formulations} or "
           f"trade_names>={min_trade})")
    if RX_ADAPTER.exists():
        rx = pd.read_csv(RX_ADAPTER)
        cnt = pd.to_numeric(rx["rx_count"], errors="coerce").fillna(0.0)   # non-numeric/NaN -> 0
        n_ov = 0
        for d, c in zip(rx["drug_id"].astype(str), cnt):
            score[d] = float(c)
            wu[d] = bool(c > rx_min)                                       # real count overrides proxy
            n_ov += 1
        src = f"proxy + REAL Rx overlay ({RX_ADAPTER.name}, {n_ov} overridden, rx_min={rx_min})"
    print(f"[filter] widely-used [{src}]: {sum(wu.values()):,}/{len(wu):,} drugs", flush=True)
    return wu, score


def build_pd_targets() -> dict:
    """drug_id -> set of PD-TARGET gene ids: drug->gene edges whose relation is a therapeutic-target
    ACTION (TARGET/INHIBITOR/AGONIST/ANTAGONIST/BLOCKER/MODULATOR/...), i.e. NOT the PK disposition
    relations (ENZYME/TRANSPORTER/CARRIER/SUBSTRATE). Two drugs that share NO PD target hit DIFFERENT
    mechanisms, so a resulting ADE is a genuine CROSS-mechanism interaction, not a same-class additive
    effect (e.g. two NSAIDs both inhibiting COX). Empty if the edge file is absent (sieve then no-ops)."""
    if not DRUG_GENE_PARQUET.exists():
        print(f"[filter] {DRUG_GENE_PARQUET} missing -> cross-class sieve disabled", flush=True)
        return {}
    dg = pd.read_parquet(DRUG_GENE_PARQUET, columns=["from", "to", "relation"])
    tgt: dict = {}
    for d, g, r in zip(dg["from"].astype(str), dg["to"].astype(str), dg["relation"].astype(str)):
        if r not in _PK_DRUG_GENE_RELATIONS:
            tgt.setdefault(d, set()).add(g)
    print(f"[filter] PD targets: {len(tgt):,} drugs have >=1 PD-target gene", flush=True)
    return tgt


def _parse_axes(axes) -> set:
    """SIDER stores `axes` as a list/ndarray; OnSIDES as a pipe-delimited string. Handle both."""
    if axes is None:
        return set()
    if isinstance(axes, str):
        return {x for x in axes.split("|") if x}
    try:
        return {str(x) for x in axes if str(x)}        # list / ndarray / tuple
    except TypeError:
        return set()


def load_single_drug_profile(source: str = "sider") -> dict:
    """{drug_id -> (covered: bool, axes: set[str])} single-drug ADE reference for the neither-alone
    (DIPULSE) sieve. source: 'sider' (preferred, curated, ~1,013 drugs) | 'onsides' (broad,
    ~16,766) | 'both' (union: a drug is 'covered' if EITHER reference covers it; axes merged — max
    coverage, so the emergent sieve rejects the most single-drug ADEs). Keys are ChEMBL ids, which
    match the candidate drug_a/drug_b ids (no mapping needed)."""
    paths = {"sider": [SIDER_PROFILE], "onsides": [ONSIDES_PROFILE],
             "both": [SIDER_PROFILE, ONSIDES_PROFILE]}[source]
    prof: dict = {}
    for p in paths:
        if not p.exists():
            raise FileNotFoundError(
                f"{p} missing — build it (build_sider_axis.py / precompute_onsides.py) first")
        df = pd.read_parquet(p)
        for did, cov, axes in zip(df["drug_id"], df["covered"], df["axes"]):
            k = str(did)
            cur_cov, cur_ax = prof.get(k, (False, set()))
            prof[k] = (bool(cov) or cur_cov, cur_ax | _parse_axes(axes))
    print(f"[filter] neither-alone reference [{source}]: {len(prof):,} drugs "
          f"({sum(1 for c, _ in prof.values() if c):,} covered)", flush=True)
    return prof


def main() -> None:
    ap = argparse.ArgumentParser(description="widely-used + DIPULSE + DrugBank candidate funnel")
    ap.add_argument("--candidates", required=True, help="path to a candidates.parquet")
    ap.add_argument("--min-formulations", type=int, default=2)
    ap.add_argument("--min-trade-names", type=int, default=2)
    ap.add_argument("--rx-min", type=float, default=0.0,
                    help="if a real Rx table exists, widely-used = rx_count > rx_min (adapter only)")
    ap.add_argument("--min-score", dest="min_score", type=float, default=None,
                    help="drop candidates whose model_score is <= this (default OFF). Use 0 for the "
                         "confirmation handoff: a non-positive logit means the model leans AGAINST an "
                         "interaction on that axis, so it should not consume an EHR cohort. Leave OFF "
                         "for the paper list -- precision@K needs the full ranked curve. The threshold "
                         "is NOT calibrated (PU training), so only the SIGN is interpretable.")
    ap.add_argument("--exclude-saturated", dest="exclude_saturated", action="store_true",
                    help="drop rows on axes with zero within-axis score variance (axis_saturated). "
                         "Those axes emit a constant logit, so their internal ranking carries no "
                         "information; measured ~30%% of every rank band. Use for the handoff.")
    ap.add_argument("--rank-mode", dest="rank_mode",
                    choices=["tier", "model", "round_robin"], default="tier",
                    help="how the OUTPUT list is ordered (the sieves are identical either way). "
                         "'tier' (default) = reference-coverage tier first, then score -- the "
                         "confirmation-priority list for the EHR handoff; NOT the model's ranking. "
                         "'model' = pure model score, cross-axis miscalibration included. "
                         "'round_robin' = axis-fair rank merge (every axis's #1 before any axis's "
                         "#2), which makes no cross-axis score comparison -- use this for a "
                         "precision@K claim. Run twice with different --rank-mode/--out to emit "
                         "both the paper list and the handoff list from one candidate set.")
    ap.add_argument("--dipulse-policy", choices=["all", "strict"], default="all",
                    help="all = keep if neither KNOWN drug carries the axis (uncovered=unknown, kept); "
                         "strict = additionally require BOTH drugs reference-covered (high-confidence novel)")
    # choices IS narrower than the implementation, deliberately left that way here.
    # load_single_drug_profile() accepts sider | onsides | both, and this help text used to offer
    # all three -- so `--neither-alone-source both` parsed as a documented option and died with
    # "invalid choice", after the GPU stage had already finished. The help now states what the
    # parser actually takes. Re-opening the other two is a scientific call about which single-drug
    # reference defines "neither alone", not a code cleanup: SIDER is the curated, preferred
    # source the de-obviousness slices are already built on, and mixing references between the
    # sieve and the slices would make the two disagree about the same word.
    ap.add_argument("--neither-alone-source", dest="neither_alone_source",
                    choices=["sider"], default="sider",
                    help="single-drug ADE reference for the neither-alone (DIPULSE) sieve. "
                         "sider = preferred curated (~1,013 drugs). load_single_drug_profile "
                         "also implements 'onsides' and 'both'; they are not offered here on "
                         "purpose -- see the comment above.")
    # cross-class GATE removed — the project definition is mechanism-AGNOSTIC (same OR different
    # mechanism both OK). pd_target_overlap is still emitted as a reference column but never filters
    # or ranks.
    ap.add_argument("--out", default=None, help="output parquet (default: <candidates>_filtered.parquet)")
    ap.add_argument("--top", type=int, default=15, help="rows to PRINT in the preview (not an output cap)")
    ap.add_argument("--limit", type=int, default=0,
                    help="cap the OUTPUT parquet to the top-N ranked survivors (0 = no cap, write all). "
                         "Set to the VUMC confirmation budget, e.g. 1000, so precision@K (K<=N) is computed "
                         "over the exact handed-off set.")
    ap.add_argument("--max-per-drug", dest="max_per_drug", type=int, default=0,
                    help="DIVERSITY CAP: keep at most N candidates per (axis, drug), greedily over the "
                         "ranked order, to break one-drug dominance (e.g. a whole bleeding shortlist of "
                         "clobetasol+X). 0 = off. Applied BEFORE --limit so the top-N holds distinct "
                         "interaction hypotheses, not one drug + anything.")
    args = ap.parse_args()

    cpath = Path(args.candidates)
    if not cpath.exists():
        raise FileNotFoundError(cpath)
    df = pd.read_parquet(cpath)
    n0 = len(df)
    df["drug_a"] = df["drug_a"].astype(str)
    df["drug_b"] = df["drug_b"].astype(str)

    wu, _ = build_widely_used(args.min_formulations, args.min_trade_names, args.rx_min)
    prof = load_single_drug_profile(args.neither_alone_source)
    # normalize axis strings (defensive): a case/space drift between the SIDER axis vocabulary and the
    # candidate ade_axis vocabulary would silently make the DIPULSE intersection always empty, turning
    # the central novelty sieve into a no-op with no error. Lowercase/strip BOTH sides so the match is
    # robust; idempotent when the vocabularies already agree.
    prof = {k: (cov, {s.strip().lower() for s in ax if s.strip()}) for k, (cov, ax) in prof.items()}

    # ---- Sieve 2: widely-used (BOTH drugs). (Sieve 1 DrugBank already applied at generation.)
    a_wu = df["drug_a"].map(lambda d: wu.get(d, False))
    b_wu = df["drug_b"].map(lambda d: wu.get(d, False))
    d1 = df[a_wu & b_wu].copy()

    # ---- Sieve 3: DIPULSE — neither drug alone causes the pair's ADE axis.
    #
    # ABSENCE OF RECORD != RECORD OF ABSENCE (audit-r7 C3). A drug MISSING from the reference gets
    # `prof.get(...) -> (False, set())`, i.e. an empty axis set, so `carries` is False and the row
    # SURVIVES exactly as if the drug had been screened and found clean. Those two situations are
    # epistemically opposite:
    #     both drugs covered  -> we have a RECORD showing neither causes axis k    (claim verified)
    #     >=1 drug uncovered  -> we have NO RECORD either way                      (claim untested)
    # The sieve keeps both (deliberately -- SIDER covers only 1,047 drugs, so dropping uncovered
    # drugs would gut the candidate space), but the distinction must be visible on every row and in
    # the funnel, never silently folded into "neither drug alone causes it".
    def eval_row(a, b, ax):
        ca, sa = prof.get(a, (False, set()))
        cb, sb = prof.get(b, (False, set()))
        axset = {x.strip().lower() for x in str(ax).split("|") if x.strip()}  # normalized (see prof norm above)
        carries = bool(axset & sa) or bool(axset & sb)   # a KNOWN single-drug cause of this axis
        if carries:
            return None, None, None                      # drop: not a novel *interaction* effect
        conf = "high" if (ca and cb) else ("medium" if (ca or cb) else "low")
        # explicit epistemic status + WHICH drug is unscreened, so a reader never has to infer it
        status = "record_of_absence" if (ca and cb) else "no_record"
        unscreened = "|".join(n for n, cov in ((str(a), ca), (str(b), cb)) if not cov)
        return conf, status, unscreened

    _ev = [eval_row(a, b, ax) for a, b, ax in
           zip(d1["drug_a"], d1["drug_b"], d1["ade_axis"])]
    d1["dipulse_conf"] = [e[0] for e in _ev]
    # alone_evidence: 'record_of_absence' = BOTH drugs are in the reference and neither is documented
    #                 to cause this axis alone -> the neither-alone claim is VERIFIED for this row.
    #                 'no_record' = at least one drug is absent from the reference -> the claim is
    #                 UNTESTED for this row. It is NOT evidence that the drug is clean.
    d1["alone_evidence"] = [e[1] for e in _ev]
    d1["unscreened_drugs"] = [e[2] for e in _ev]     # drug ids with no reference entry ('' if none)
    d2 = d1[d1["dipulse_conf"].notna()].copy()
    # CROSS-CHECK, NOT A SECOND FILTER. stage6 now applies this same SIDER sieve BEFORE ranking (a
    # (pair,axis) whose ADE SIDER records for either drug alone never enters a heap), so by the time
    # a candidates.parquet reaches this script the sieve must already be satisfied and this pass
    # must drop ZERO rows. A non-zero drop means the two implementations disagree -- different
    # reference, different axis normalisation, or a candidate file generated before the sieve
    # existed -- and that is worth a loud line rather than a silently smaller funnel.
    _dropped_here = len(d1) - len(d2)
    if _dropped_here:
        print(f"[filter] WARNING: the DIPULSE cross-check dropped {_dropped_here} rows. stage6's "
              f"emergence sieve should already have removed every one of them, so this run's "
              f"candidates.parquet and this script are NOT using the same single-drug reference "
              f"(expected SIDER on both sides). Investigate before trusting the funnel.", flush=True)
    if args.dipulse_policy == "strict":
        d2 = d2[d2["dipulse_conf"] == "high"].copy()
    n_dipulse = len(d2)

    # ---- pd_target_overlap: REFERENCE COLUMN ONLY (no longer a sieve). Mechanism-AGNOSTIC —
    # same-mechanism (shared-target) pairs are kept exactly like cross-mechanism ones. We still emit
    # the overlap (0 = disjoint, >0 = shared targets, -1 = unknown) for post-hoc inspection, but it
    # never filters or ranks.
    tgt = build_pd_targets()
    def _pd_overlap(a, b):
        ta, tb = tgt.get(a, set()), tgt.get(b, set())
        if not ta or not tb:
            return -1
        return len(ta & tb)
    d2["pd_target_overlap"] = [_pd_overlap(a, b) for a, b in zip(d2["drug_a"], d2["drug_b"])]
    d3 = d2

    # (interaction-residual rerank tried in iter6 — INEFFECTIVE at medium scale: within-axis scores are
    # only partially de-saturated so per-drug residuals are noise-level; the diversity cap in
    # build_confirm_list is what actually breaks the one-drug-dominance. Reverted to keep ranking honest.)
    d3 = d3.copy()
    _score_col = "priority_score" if "priority_score" in d3 else "model_score"

    # ---- per-axis diagnostics (audit-r7 C2b) -------------------------------------------------
    # The 34 axis logits are NEVER calibrated against each other, so a global sort on the raw score
    # is a cross-axis comparison the model was never trained to support. Measured on the existing
    # artifacts: per-axis MEAN score spans -0.573..+0.950 (ourmodel) and -1.303..+9.655 (knowddi),
    # so high-scale axes simply occupy the top of any global list (knowddi top-100: hypertension 20,
    # serotonin_syndrome 20, fluid_retention 16, arrhythmia 12).
    #
    # z-scoring per axis does NOT fix this and makes it worse. The WITHIN-axis spread is wildly
    # heterogeneous and several axes are fully SATURATED: measured within-axis sd = 0.0000 (range
    # 0.0000) for constipation in both artifacts and for cardiotoxicity in knowddi, 0.0115 for QTc
    # (ourmodel) vs 0.2370 for CNS_depression. Dividing by ~0 turns rounding noise into z~2 and puts
    # an axis whose candidates are indistinguishable on the same footing as one with real separation.
    # (filter's own iter6 note already recorded this failure mode for a different reranker.)
    #
    # So rank WITHIN an axis and merge by rank -- never compare scores across axes. A saturated axis
    # then contributes an admittedly arbitrary internal order, which we FLAG rather than launder
    # through a standardization that would hide it.
    d3["axis_rank"] = (d3.groupby("ade_axis")[_score_col]
                         .rank(method="min", ascending=False).astype(int))
    _stats = d3.groupby("ade_axis")[_score_col].agg(["std", "min", "max", "size"])
    _stats["range"] = _stats["max"] - _stats["min"]
    _sat = {ax: bool(r["size"] > 1 and (not np.isfinite(r["std"]) or r["range"] < 1e-9))
            for ax, r in _stats.iterrows()}
    # axis_saturated: every surviving candidate on this axis has (numerically) the same score, so
    # its internal ordering carries NO information. Do not report per-axis top-K for these.
    d3["axis_saturated"] = d3["ade_axis"].map(_sat).fillna(False)

    # ---- SUBSTANCE gates (audit-r7): cut by what the model actually asserts, not by rank ---------
    # Truncating at a rank alone fills the quota with rows the model does not believe in. Measured on
    # a 312-row filtered set: only 84 rows carry a POSITIVE logit, and every rank band is ~30%
    # saturated-axis rows whose score is identically 0.0 (the decoder output for that axis is constant,
    # i.e. no information at all). Even at K=100, 58% of the list was a non-positive or a
    # no-information row. round_robin causes this by construction -- it takes each axis's #1 even when
    # that #1 is negative -- which is the price of axis coverage, so it must be priced explicitly.
    #   --min-score S        drop rows with model_score <= S. NOTE the threshold is NOT calibrated:
    #                        training is PU (faithful_bce + changed-drug mask), so 0 is not a 0.5
    #                        probability. What IS interpretable: score < 0 means the model leans
    #                        AGAINST an interaction on that axis, and score == 0 on a saturated axis
    #                        means it has no opinion.
    #   --exclude-saturated  drop rows on axes with zero within-axis variance.
    # Both default OFF so the paper list keeps the full ranked set (precision@K needs a curve, and a
    # gate would truncate it); turn them on for the confirmation handoff, where each row costs a
    # cohort build. Better to hand over 40 rows the model asserts than 100 padded to a round number.
    n_pre_gate = len(d3)
    n_gate_score = n_gate_sat = 0
    if args.min_score is not None:
        _keep = d3[_score_col] > float(args.min_score)
        n_gate_score = int((~_keep).sum()); d3 = d3[_keep].copy()
    if args.exclude_saturated:
        _keep = ~d3["axis_saturated"].astype(bool)
        n_gate_sat = int((~_keep).sum()); d3 = d3[_keep].copy()
    if (n_gate_score or n_gate_sat) and not len(d3):
        print("  [WARN] substance gates removed EVERY candidate — relax --min-score / "
              "--exclude-saturated, or the model asserted nothing on this run.")

    # ---- ranking ------------------------------------------------------------------------------
    conf_rank = {"high": 0, "medium": 1, "low": 2}
    d3["_cr"] = d3["dipulse_conf"].map(conf_rank).fillna(3)
    if args.rank_mode == "tier":
        # EVIDENCE-FIRST (the confirmation-priority list). Reference coverage before score, so the
        # rows whose neither-alone claim is actually verified are handed off first. This is a
        # deliberate design choice for the EHR budget -- but it is NOT the model's ranking: measured
        # on ov_ourmodel_matched the single highest model_score (0.9562) sits at row 158, right
        # behind all 157 'high'-tier rows. Never quote precision@K off this list without also
        # reporting the tier mix (it differs between arms: ourmodel 157/43/0, knowddi 95/92/13, so
        # part of any A-vs-B gap would be reference coverage, not candidate quality).
        d3 = d3.sort_values(["_cr", _score_col], ascending=[True, False], kind="mergesort")
    elif args.rank_mode == "model":
        # PURE MODEL RANKING -- the model's own ordering, untouched. Cross-axis miscalibration is
        # still present here by construction; use it only for a within-axis or single-axis claim.
        d3 = d3.sort_values([_score_col], ascending=[False], kind="mergesort")
    else:  # round_robin
        # AXIS-FAIR RANK MERGE: every axis's #1 before any axis's #2. Makes zero cross-axis score
        # comparisons, so it is immune to both the scale gap and the saturation. Ties inside a rank
        # level are broken by a FIXED pseudo-random axis order (not alphabetical, which would put
        # 'arrhythmia' ahead of 'QTc' at every level forever); the choice only matters at the
        # --limit truncation boundary.
        _axes = sorted(d3["ade_axis"].astype(str).unique())
        _rng = np.random.default_rng(20260801)
        _order = {ax: i for i, ax in enumerate(_rng.permutation(_axes))}
        d3["_ax"] = d3["ade_axis"].astype(str).map(_order)
        d3 = d3.sort_values(["axis_rank", "_ax"], ascending=[True, True],
                            kind="mergesort").drop(columns=["_ax"])
    d3 = d3.drop(columns=["_cr"])

    # ---- dedup: a DDI is UNORDERED, so (A,B,axis) and (B,A,axis) are the SAME interaction; exact
    # dupes can also slip through gen. Canonicalize the pair (order-independent key) and keep the
    # best-ranked representative — rows are already conf-first / score-desc, so keep='first' keeps the
    # best. Without this, mirror pairs double-count: --limit N hands off <N UNIQUE interactions and
    # any precision@K is computed over double-counted rows. (Sieves above are symmetric in a/b, so
    # both orientations pass identically — this is the only place mirrors get collapsed.)
    _canon = [tuple(sorted((str(a), str(b)))) + (str(ax),) for a, b, ax in
              zip(d3["drug_a"], d3["drug_b"], d3["ade_axis"])]
    d3 = d3.assign(_dedup_key=_canon)
    n_pre_dedup = len(d3)
    d3 = d3.drop_duplicates("_dedup_key", keep="first").drop(columns=["_dedup_key"])
    n_dup = n_pre_dedup - len(d3)

    n_survivors = len(d3)
    # ---- diversity cap (one-drug dominance): greedily keep <= max_per_drug per (axis, drug) over the
    # conf-first/score-desc order, so the shortlist holds DISTINCT hypotheses (mirrors build_confirm_list).
    n_capped = 0
    if args.max_per_drug and args.max_per_drug > 0 and n_survivors:
        cap_top = args.limit if (args.limit and args.limit > 0) else n_survivors
        kept, cnt = [], {}
        for _, r in d3.iterrows():
            ax, a, b = r["ade_axis"], r["drug_a"], r["drug_b"]
            if cnt.get((ax, a), 0) >= args.max_per_drug or cnt.get((ax, b), 0) >= args.max_per_drug:
                continue
            kept.append(r); cnt[(ax, a)] = cnt.get((ax, a), 0) + 1; cnt[(ax, b)] = cnt.get((ax, b), 0) + 1
            if len(kept) >= cap_top:
                break
        n_capped = n_survivors - len(kept)
        d3 = pd.DataFrame(kept) if kept else d3.head(0)
    elif args.limit and args.limit > 0 and n_survivors > args.limit:
        d3 = d3.head(args.limit)                       # top-N ranked = VUMC confirmation budget
    out = Path(args.out) if args.out else cpath.with_name(cpath.stem + "_filtered.parquet")
    d3.to_parquet(out, index=False)
    d2 = d3   # keep the report/return below referring to the final filtered set

    # ---- funnel report
    print(f"\n===== FUNNEL ({cpath.parent.name}) =====")
    print(f"  0) 생성된 후보 (DrugBank 미기록 (쌍,ADE축) TRIPLE — 쌍 자체는 기록돼 있을 수 있음) : {n0}")
    print(f"  2) widely-used (두 약 다 시판·범용)               : {len(d1)}   (−{n0-len(d1)})")
    print(f"  3) DIPULSE (단일약 단독으로는 그 ADE 안 냄)        : {n_dipulse}   (−{len(d1)-n_dipulse})")
    n_xc = int((d2["pd_target_overlap"] == 0).sum())
    print(f"  4) 기전(참고용, 필터 아님): disjoint={n_xc} / shared={int((d2['pd_target_overlap']>0).sum())} "
          f"/ unknown={int((d2['pd_target_overlap']==-1).sum())}  — 같은 기전도 유지")
    if len(d2):
        cc = d2["dipulse_conf"].value_counts().to_dict()
        print(f"     DIPULSE 신뢰도[{args.neither_alone_source}]: high(둘 다 수록)={cc.get('high',0)} "
              f"medium={cc.get('medium',0)} low(둘 다 미수록)={cc.get('low',0)}")
        ae = d2["alone_evidence"].value_counts().to_dict()
        n_ro, n_nr = ae.get("record_of_absence", 0), ae.get("no_record", 0)
        print(f"     '어느 약도 단독으로는 안 냄' 근거 상태:")
        print(f"       record_of_absence (둘 다 조사됨 → 주장 검증됨) = {n_ro}"
              f"  ({100*n_ro/len(d2):.0f}%)")
        print(f"       no_record        (한쪽 이상 미조사 → 주장 미검증) = {n_nr}"
              f"  ({100*n_nr/len(d2):.0f}%)")
        if n_nr:
            print(f"       ※ '기록 없음'은 '없다는 기록'이 아닙니다. 위 {n_nr}행은 참조 DB에 해당 약물이 "
                  f"없어 판정 불가이며, 후보에서 제외하지 않되 미검증으로 표시합니다 "
                  f"(행별 unscreened_drugs 컬럼 참조).")
        # ---- ranking provenance (audit-r7 C2). Whatever is quoted downstream, these three lines
        # say what the list actually IS, so precision@K is never read as a pure quality measure.
        _head = d2.head(args.limit) if (args.limit and args.limit > 0) else d2
        print(f"  6) 랭킹[--rank-mode {args.rank_mode}]:")
        if args.rank_mode == "tier":
            print(f"       ※ 등급 우선 정렬 = 모델 순위가 아님. 최고 model_score 행의 위치 = "
                  f"{int(np.argmax(d2['model_score'].values)) + 1}번째")
        _ax = _head["ade_axis"].value_counts()
        print(f"       상위{len(_head)} 축 구성(상위4): "
              f"{dict(list(_ax.items())[:4])}  (총 {_ax.size}개 축)")
        # saturation is a property of the CANDIDATE POOL (all survivors), not of the truncated
        # output -- report the pool, then how much of the output sits on such an axis.
        _satax = sorted(_stats.index[[_sat.get(a, False) for a in _stats.index]])
        if _satax:
            _n_out = int(_head["axis_saturated"].sum())
            print(f"       포화 축(축내 점수 분산 0 → 내부 순위 무의미) — 후보 풀 전체 기준: "
                  f"{len(_satax)}/{_stats.shape[0]}개 축 "
                  f"{_satax[:6]}{' ...' if len(_satax) > 6 else ''}")
            print(f"       → 출력된 상위{len(_head)}행 중 포화 축 소속: {_n_out}행 "
                  f"({100 * _n_out / max(len(_head), 1):.0f}%)")
            print(f"       ※ 이 축들은 z-score 표준화가 불가능(0으로 나눔)하며, round_robin 은 축 간 "
                  f"점수를 비교하지 않으므로 영향을 받지 않습니다. 행별 axis_saturated 컬럼 참조.")
    # substance gates: report them explicitly so a short list is self-documenting rather than
    # looking like something failed.
    if n_gate_score or n_gate_sat:
        print(f"  4b) 실질 게이트 (등수가 아니라 모델 주장 기준): {n_pre_gate} -> {n_pre_gate - n_gate_score - n_gate_sat}")
        if n_gate_score:
            print(f"        model_score <= {args.min_score} 제외 : -{n_gate_score}"
                  f"   (모델이 그 축에서 상호작용을 부정/무판단)")
        if n_gate_sat:
            print(f"        포화 축 제외                 : -{n_gate_sat}"
                  f"   (축 출력이 상수 → 정보 없음)")
        print(f"        ※ 목록이 짧은 것은 실패가 아니라 모델이 실제로 주장한 만큼만 넘긴 결과입니다.")
    if n_dup:
        print(f"  3b) dedup (unordered (A,B)==(B,A) 미러/중복 병합)   : {n_survivors}   (−{n_dup})")
    if n_capped:
        print(f"  3c) diversity cap (축별 약물당 max {args.max_per_drug})               : {len(d2)}   (−{n_capped} one-drug 쏠림 제거)")
    if args.limit and n_survivors > len(d2):
        print(f"  5) top-{args.limit} cap (VUMC confirmation budget)     : {len(d2)}   "
              f"(−{n_survivors-len(d2)} tail dropped; {n_survivors} survived filters)")
    print(f"  -> saved {len(d2)} filtered candidates -> {out}")
    if len(d2):
        print(f"\n  top {min(args.top, len(d2))} (widely-used + novel + PD, conf-first):")
        for _, r in d2.head(args.top).iterrows():
            sc = r.get("model_score")
            sc = f"{sc:.2f}" if isinstance(sc, (int, float)) else str(sc)
            print(f"    [{r['dipulse_conf']:>6}] {str(r.get('drug_a_name','?'))[:22]:<22} + "
                  f"{str(r.get('drug_b_name','?'))[:22]:<22} -> {r.get('ade_axis','?'):<18} ({sc})")


if __name__ == "__main__":
    main()
