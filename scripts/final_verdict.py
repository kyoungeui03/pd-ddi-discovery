#!/usr/bin/env python3
"""final_verdict.py -- read every server-side output of the GATE-0 / follow-up programme and print
ONE verdict, so the last job of the chain says what happened instead of merely exiting 0.

Written after a day in which three separate steps skipped silently and still reported
COMPLETED 0:0 (docs: the wave0 known-defects memory). So this counts artifacts against the number
expected, and every section fails SOFT: a missing input prints "UNAVAILABLE: <why>" and the next
section still runs. A crash that hid the sections after it would be the same failure again.

SECTIONS
  1  cluster-CI coverage, and the endpoint cell of every cluster_ci.json
  2  P11 pre-registered endpoint, dev vs fresh, recomputed from the merged CSV, against the
     published section 18.1 numbers -- plus old -> new for every re-scored P11 tag
  3  WITHIN-ROW AXIS RANKING REFERENCES. ranking_metrics' MRR is FILTERED: each true axis is
     ranked among {itself} U the row's non-true axes. Under scores that carry no information the
     expected reciprocal rank of a true axis in a row with k true axes out of K is
     H(K-k+1)/(K-k+1), and hits@1 is k/K -- so 1/16 and H_16/16 are the chance levels of
     SINGLE-axis rows only. And a model that knows nothing but the axis MARGINALS beats that
     floor, so the fair reference for "the model names the right ADE" is a ranker that scores
     every row by the TRAIN prevalence of each axis (axis_health.per_axis.n_train_pos, which every
     summary.json records). Reported: model, uniform null, train-prevalence ranker, and a
     test-prevalence ranker (an oracle -- it has seen the test marginals -- shown as a ceiling
     for what marginals alone can buy).
  4  GATE-0 shuffle-label controls (wave3), read against section 3's references
  5  scoring reproducibility probe (the `reprod` job)
  6  de-obvious bootstrap coverage
  7  config + provenance diff, deployed vs P11 (why did one re-score and not the other?)

    python scripts/final_verdict.py [--root .] [--reprod-dir ~/reprod] [--out verdict.json]
    python scripts/final_verdict.py --selftest
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import re
import sys
import traceback
from pathlib import Path

import numpy as np

# Published numbers this run is checked against (docs/P_RESULTS.md 18.1 and 19.1).
PUB_ENDPOINT = {"s1": {"dev": 0.9045, "fresh": 0.9204, "delta": 0.0159},
                "s2": {"dev": 0.8463, "fresh": 0.8469, "delta": 0.0006},
                "joint_delta": 0.0082}
PUB_RANK = {"random": {"mrr": 0.9374, "hits@1": 0.8590},
            "s1": {"mrr": 0.7423, "hits@1": 0.6087},
            "s2": {"mrr": 0.5289, "hits@1": 0.3621}}

REPORT: dict = {}


def section(name):
    def deco(fn):
        def run(*a, **k):
            print(f"\n{'=' * 100}\n{name}\n{'=' * 100}")
            try:
                REPORT[name] = fn(*a, **k)
            except Exception as e:                       # fail soft, keep going
                print(f"UNAVAILABLE: {type(e).__name__}: {e}")
                traceback.print_exc(limit=2)
                REPORT[name] = {"unavailable": f"{type(e).__name__}: {e}"}
        return run
    return deco


def mse(xs):
    xs = [float(x) for x in xs if x is not None and np.isfinite(x)]
    if not xs:
        return float("nan"), float("nan"), 0
    m = float(np.mean(xs))
    se = float(np.std(xs, ddof=1) / math.sqrt(len(xs))) if len(xs) > 1 else float("nan")
    return m, se, len(xs)


def deployed_tag(sp, sd):
    # Seed 0 is unsuffixed on s1/s2 and `_seed0` on random (run_p_followup.sh tag_for).
    if sp != "random" and int(sd) == 0:
        return f"sumgnn_{sp}_v2_sg3nomlp_abl"
    return f"sumgnn_{sp}_v2_sg3nomlp_abl_seed{sd}"


def load_summary(root, tag):
    p = Path(root) / "results" / tag / "summary.json"
    return json.loads(p.read_text()) if p.exists() else None


# --------------------------------------------------------------------------------------------- 1
@section("1. CLUSTER-CI COVERAGE  (expect 23 dirs, 46 .npz, 23 cluster_ci.json)")
def s1_cluster(root):
    dirs = sorted(d for d in (Path(root) / "results/wave0/rowdump").glob("*/") if d.is_dir())
    n_npz = sum(len(list(d.glob("*.npz"))) for d in dirs)
    have = [d for d in dirs if (d / "cluster_ci.json").exists()]
    miss = [d.name for d in dirs if not (d / "cluster_ci.json").exists()]
    print(f"dirs={len(dirs)}  npz={n_npz}  cluster_ci.json={len(have)}"
          + (f"   MISSING: {' '.join(miss)}" if miss else "   (complete)"))
    print(f"\nendpoint cell (auroc / degree_matched / mech_evaluable):")
    print(f"  {'dir':<15}{'tag':<34}{'point':>8}{'row 95% CI':>20}{'drug 95% CI':>20}{'infl':>6}")
    rows = []
    for d in have:
        j = json.loads((d / "cluster_ci.json").read_text())
        for c in j.get("cells", []):
            if (c["metric"], c["regime"], c["stratum"]) == ("auroc", "degree_matched", "mech_evaluable"):
                t = c["tags"][0]
                rows.append({"dir": d.name, **t})
                print(f"  {d.name:<15}{t['tag']:<34}{t['point']:>8.4f}"
                      f"  [{t['row_ci'][0]:.4f},{t['row_ci'][1]:.4f}]"
                      f"  [{t['drug_ci'][0]:.4f},{t['drug_ci'][1]:.4f}]{t['inflation']:>6.2f}")
    return {"dirs": len(dirs), "npz": n_npz, "cluster_ci": len(have), "missing": miss,
            "endpoint_cells": rows}


# --------------------------------------------------------------------------------------------- 2
@section("2. P11 PRE-REGISTERED ENDPOINT  (mech_evaluable ROC-AUC, degree-matched; dev 0-4 vs fresh 5-9)")
def s2_endpoint(root, archive):
    f = Path(root) / "results/wave0/followup_mechanism.csv"
    want = {}
    with open(f, newline="") as fh:
        for r in csv.DictReader(fh):
            if r["neg_type"] == "degree_matched" and r["stratum"] == "mech_evaluable":
                want[r["variant"]] = float(r["roc_auc"])
    out = {}
    deltas = []
    print(f"  {'split':<6}{'dev mean+/-SE (n)':>24}{'fresh mean+/-SE (n)':>26}{'D':>9}{'Welch t':>9}"
          f"{'published D':>13}")
    for sp in ("s1", "s2"):
        dev = [want.get(deployed_tag(sp, s)) for s in range(5)]
        fr = [want.get(f"sumgnn_{sp}_v2_p11_seed{s}") for s in range(5, 10)]
        md, sd_, nd = mse(dev)
        mf, sf, nf = mse(fr)
        d = mf - md
        t = d / math.sqrt(sd_ ** 2 + sf ** 2) if nd > 1 and nf > 1 else float("nan")
        deltas.append(d)
        out[sp] = {"dev": md, "dev_se": sd_, "n_dev": nd, "fresh": mf, "fresh_se": sf,
                   "n_fresh": nf, "delta": d, "t": t}
        print(f"  {sp:<6}{md:>10.4f} +/-{sd_:.4f} ({nd}){mf:>12.4f} +/-{sf:.4f} ({nf})"
              f"{d:>+9.4f}{t:>+9.2f}{PUB_ENDPOINT[sp]['delta']:>+13.4f}"
              + ("   <-- SIGN DIFFERS from published" if np.sign(d) != np.sign(PUB_ENDPOINT[sp]['delta']) else ""))
    j = float(np.mean(deltas))
    out["joint_delta"] = j
    print(f"  joint (mean of split D) = {j:+.4f}   published {PUB_ENDPOINT['joint_delta']:+.4f}")

    print(f"\n  re-scored P11 tags, old (superseded) -> new (live), degree_matched:")
    print(f"  {'tag':<28}{'all old':>10}{'all new':>10}{'D':>11}{'mech old':>10}{'mech new':>10}{'D':>11}")
    moves = []
    arc = Path(root) / archive
    for sp in ("s1", "s2"):
        for s in range(5, 10):
            tag = f"sumgnn_{sp}_v2_p11_seed{s}"
            old, new = {}, {}
            for src, dst in ((arc / f"fu_mechanism__{tag}.csv", old),
                             (Path(root) / f"results/wave0/fu_mechanism__{tag}.csv", new)):
                if src.exists():
                    with open(src, newline="") as fh:
                        for r in csv.DictReader(fh):
                            if r["neg_type"] == "degree_matched":
                                dst[r["stratum"]] = float(r["roc_auc"])
            if not old:
                print(f"  {tag:<28}  (no superseded copy -- not re-scored, or gate held)")
                continue
            a0, a1 = old.get("all", np.nan), new.get("all", np.nan)
            m0, m1 = old.get("mech_evaluable", np.nan), new.get("mech_evaluable", np.nan)
            moves.append({"tag": tag, "all_old": a0, "all_new": a1, "mech_old": m0, "mech_new": m1})
            print(f"  {tag:<28}{a0:>10.6f}{a1:>10.6f}{a1 - a0:>+11.2e}{m0:>10.6f}{m1:>10.6f}{m1 - m0:>+11.2e}")
    if moves:
        dm = [abs(m["mech_new"] - m["mech_old"]) for m in moves]
        print(f"  |D| on mech_evaluable: max {max(dm):.2e}, mean {np.mean(dm):.2e} over {len(dm)} tags")
    out["rescored"] = moves
    return out


# --------------------------------------------------------------------------------------------- 3
def uniform_null(pos_y):
    """Exact expectation of ranking_metrics' MRR / hits@1 under uninformative scores."""
    K = pos_y.shape[1]
    k = pos_y.sum(1).astype(np.int64)
    k = k[k > 0]
    rr = np.array([sum(1.0 / i for i in range(1, K - kk + 2)) / (K - kk + 1) for kk in k])
    return {"mrr": float((k * rr).sum() / k.sum()), "hits@1": float((k / K).mean()),
            "k_mean": float(k.mean()), "k_eq1_share": float((k == 1).mean()), "K": int(K)}


def prevalence_ranker(prev, pos_y, rank_fn):
    sc = np.tile(np.asarray(prev, dtype=np.float64)[None, :], (pos_y.shape[0], 1))
    return rank_fn(sc, pos_y)


def train_counts_for(root, sp, sd, axis_names):
    """n_train_pos per axis, in the dump's axis order. Deployed summary first; the P12 runs of the
    same split/seed carry the IDENTICAL marginals (both shuffle modes preserve the per-axis counts
    exactly), so they are a valid fallback for seeds 0-2."""
    cands = [deployed_tag(sp, sd)] + [f"sumgnn_{sp}_v2_p12{m}_seed{sd}" for m in ("pair", "axis")]
    for t in cands:
        s = load_summary(root, t)
        pa = ((s or {}).get("axis_health") or {}).get("per_axis") or {}
        if pa and all(a in pa for a in axis_names):
            return np.array([pa[a]["n_train_pos"] for a in axis_names], float), t
    return None, None


@section("3. WITHIN-ROW AXIS RANKING: model vs the CORRECT chance and marginal references (section 19.1)")
def s3_rank(root, rank_fn):
    per = {}
    for d in sorted((Path(root) / "results/wave0/rowdump").glob("*_seed*")):
        m = re.match(r"(random|s1|s2)_seed(\d+)$", d.name)
        if not m:
            continue
        sp, sd = m.group(1), int(m.group(2))
        if sd > 4:
            continue                                     # P11 dirs: the section is about the deployed arm
        f = d / f"{deployed_tag(sp, sd)}__degree_matched.npz"
        if not f.exists():
            continue
        z = np.load(f, allow_pickle=True)
        pos_s, pos_y = np.asarray(z["pos_s"], float), np.asarray(z["pos_y"])
        axn = [str(a) for a in z["axis_names"]]
        rec = {"model": rank_fn(pos_s, pos_y), "uniform": uniform_null(pos_y),
               "test_prev": prevalence_ranker(pos_y.mean(0), pos_y, rank_fn)}
        tc, src = train_counts_for(root, sp, sd, axn)
        rec["train_prev"] = prevalence_ranker(tc, pos_y, rank_fn) if tc is not None else None
        rec["train_prev_src"] = src
        s = load_summary(root, deployed_tag(sp, sd))
        fo = (s or {}).get("faithful_test_1to1") or {}
        rec["summary_model"] = {"mrr": fo.get("mrr"), "hits@1": fo.get("hits@1"), "auroc": fo.get("auroc")}
        per[(sp, sd)] = rec

    def agg(sp, key, met):
        xs = [r[key][met] for (s_, _), r in per.items() if s_ == sp and r.get(key)]
        return mse(xs)

    out = {}
    print(f"  {'split':<7}{'metric':<8}{'model(dump)':>13}{'summary':>9}{'uniform':>9}{'train-prev':>12}"
          f"{'test-prev*':>12}{'xUnif':>7}{'xTrPrev':>8}{'pub':>8}")
    for sp in ("random", "s1", "s2"):
        n = sum(1 for (s_, _) in per if s_ == sp)
        if not n:
            continue
        out[sp] = {"n_seeds": n}
        for met in ("mrr", "hits@1"):
            mm, ms, _ = agg(sp, "model", met)
            su = mse([r["summary_model"][met] for (s_, _), r in per.items() if s_ == sp])[0]
            um = agg(sp, "uniform", met)[0]
            tp = agg(sp, "train_prev", met)[0]
            ep = agg(sp, "test_prev", met)[0]
            out[sp][met] = {"model": mm, "model_se": ms, "summary_model": su, "uniform": um,
                            "train_prev": tp, "test_prev": ep,
                            "x_uniform": mm / um if um else float("nan"),
                            "x_train_prev": mm / tp if tp and np.isfinite(tp) else float("nan")}
            print(f"  {sp:<7}{met:<8}{mm:>8.4f}+/-{ms:.3f}{su:>9.4f}{um:>9.4f}{tp:>12.4f}{ep:>12.4f}"
                  f"{mm / um:>7.2f}{(mm / tp if tp and np.isfinite(tp) else float('nan')):>8.2f}"
                  f"{PUB_RANK[sp][met]:>8.4f}")
        ks = [r["uniform"]["k_mean"] for (s_, _), r in per.items() if s_ == sp]
        k1 = [r["uniform"]["k_eq1_share"] for (s_, _), r in per.items() if s_ == sp]
        srcs = sorted({r["train_prev_src"] for (s_, _), r in per.items() if s_ == sp and r["train_prev_src"]})
        print(f"  {'':<7}mean true axes per row {np.mean(ks):.2f}; single-axis rows {100 * np.mean(k1):.1f}%;"
              f" K={next(iter(per.values()))['uniform']['K']}; train-prev from {srcs or 'NONE'}")
    print("\n  * test-prev is an ORACLE (it has seen the test marginals): a ceiling on what knowing the")
    print("    marginals alone can buy, not a baseline. The published 'x chance' used 1/16 and H_16/16,")
    print("    which are the chance levels of single-axis rows only; 'xUnif' is the exact replacement and")
    print("    'xTrPrev' is the comparison that answers 'does the model know more than the marginals'.")
    REPORT["_rank_per_seed"] = {f"{k[0]}_seed{k[1]}": v for k, v in per.items()}
    return out


# --------------------------------------------------------------------------------------------- 4
@section("4. GATE-0 SHUFFLE-LABEL CONTROLS (wave3)")
def s4_wave3(root):
    per = REPORT.get("_rank_per_seed", {})
    rows = []
    print(f"  {'tag':<28}{'mode':<6}{'ep':>3}{'AUROC':>8}{'prop':>7}{'dep':>7}"
          f"{'MRR':>8}{'unif':>7}{'trPrev':>8}{'dep':>7}{'h@1':>8}{'trPrev':>8}{'dep':>7}  reading")
    for sp in ("s1", "s2"):
        for sd in (0, 1, 2):
            ref = per.get(f"{sp}_seed{sd}", {})
            dep = (ref.get("summary_model") or {})
            tp = ref.get("train_prev") or {}
            un = ref.get("uniform") or {}
            for mode in ("pair", "axis"):
                tag = f"sumgnn_{sp}_v2_p12{mode}_seed{sd}"
                s = load_summary(root, tag)
                if s is None:
                    print(f"  {tag:<28}{mode:<6}  NO summary.json -- did not finish")
                    rows.append({"tag": tag, "missing": True})
                    continue
                fo = s.get("faithful_test_1to1") or {}
                au, mr, h1 = fo.get("auroc", np.nan), fo.get("mrr", np.nan), fo.get("hits@1", np.nan)
                pa = (s.get("propensity_baseline") or {}).get("auroc", np.nan)
                ep = (s.get("train") or {}).get("best_epoch", "?")
                ctl = (s.get("shuffle_label_control") or {}).get("mode", "?")
                if mode == "pair":
                    rd = "AUROC at floor" if abs(au - 0.5) <= 0.05 else (
                         "AUROC ~ propensity" if np.isfinite(pa) and abs(au - pa) <= 0.02 else "AUROC ABOVE floor -- inspect")
                else:
                    tpm, dm = tp.get("mrr", np.nan), dep.get("mrr") or np.nan
                    if np.isfinite(tpm) and mr <= tpm + 0.02:
                        rd = "MRR at marginal floor"
                    elif np.isfinite(dm) and mr >= dm - 0.02:
                        rd = "MRR ~ deployed: LEAK?"
                    else:
                        rd = "MRR between floor and deployed -- inspect"
                if ctl != mode:
                    rd += f"  [control block says mode={ctl}!]"
                rows.append({"tag": tag, "mode": mode, "best_epoch": ep, "auroc": au, "prop": pa,
                             "mrr": mr, "hits@1": h1, "reading": rd})
                f = lambda v: f"{v:.4f}" if isinstance(v, (int, float)) and np.isfinite(v) else "  -   "
                print(f"  {tag:<28}{mode:<6}{str(ep):>3}{f(au):>8}{f(pa)[:6]:>7}{f(dep.get('auroc') or np.nan)[:6]:>7}"
                      f"{f(mr):>8}{f(un.get('mrr', np.nan))[:6]:>7}{f(tp.get('mrr', np.nan)):>8}"
                      f"{f(dep.get('mrr') or np.nan)[:6]:>7}{f(h1):>8}{f(tp.get('hits@1', np.nan)):>8}"
                      f"{f(dep.get('hits@1') or np.nan)[:6]:>7}  {rd}")
    print("\n  pair: train pairs re-drawn => pair-level DDI-ness unlearnable => AUROC should fall to ~0.5")
    print("        (to the degree-only propensity line if drug degree survived the re-draw).")
    print("  axis: the axis matrix is permuted, its MULTISET preserved => AUROC should stay near deployed,")
    print("        and MRR/hits@1 should fall to the TRAIN-PREVALENCE ranker -- not to the uniform null,")
    print("        because the marginals survive the permutation exactly and a model may learn them.")
    return rows


# --------------------------------------------------------------------------------------------- 5
@section("5. SCORING REPRODUCIBILITY PROBE (job `reprod`)")
def s5_reprod(root, rdir):
    rdir = Path(rdir).expanduser()
    vals = {}
    for lab in ("c1_p11_csvflags", "c2_p11_dumpflags", "c3_dep_csvflags"):
        p = rdir / f"{lab}.csv"
        v = None
        if p.exists():
            with open(p, newline="") as fh:
                for r in csv.DictReader(fh):
                    if r["neg_type"] == "degree_matched" and r["stratum"] == "all":
                        v = float(r["roc_auc"])
        vals[lab] = v
    pub_dep = None
    with open(Path(root) / "results/wave0/fu_mechanism__sumgnn_s1_v2_sg3nomlp_abl.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["neg_type"] == "degree_matched" and r["stratum"] == "all":
                pub_dep = float(r["roc_auc"])
    print(f"  p11 seed5  published (10-31)     0.888504")
    print(f"  p11 seed5  dump      (11-01)     0.888105")
    print(f"  p11 seed5  C1 csv flags  (now)   {vals['c1_p11_csvflags']}")
    print(f"  p11 seed5  C2 dump flags (now)   {vals['c2_p11_dumpflags']}")
    print(f"  deployed   published (10-31)     {pub_dep}")
    print(f"  deployed   C3 csv flags  (now)   {vals['c3_dep_csvflags']}")
    c1, c2, c3 = vals["c1_p11_csvflags"], vals["c2_p11_dumpflags"], vals["c3_dep_csvflags"]
    if None in (c1, c2, c3):
        verdict = "probe incomplete"
    elif c3 != pub_dep:
        verdict = "DEPLOYED DOES NOT REPRODUCE -- scoring unstable globally"
    elif c1 == c2:
        verdict = (f"deterministic within a process; P11 seed5 now scores {c1} "
                   + ("(= the 11-01 dump: the 10-31 CSV was the outlier)" if abs(c1 - 0.888105) < 2e-6 else
                      "(= the 10-31 CSV: the 11-01 dump was the outlier)" if abs(c1 - 0.888504) < 2e-6 else
                      "(a THIRD value: scoring of this checkpoint varies between processes)"))
    else:
        verdict = f"C1 != C2 ({c1} vs {c2}): scoring of this checkpoint varies run to run"
    print(f"\n  => {verdict}")
    return {**vals, "deployed_published": pub_dep, "verdict": verdict}


# --------------------------------------------------------------------------------------------- 6
@section("6. DE-OBVIOUS BOOTSTRAP COVERAGE  (expect 4 json per combo: {3way,2way} x {row,drug})")
def s6_deobv(root):
    combos = sorted(d for d in (Path(root) / "results/deobv3").glob("*/") if d.is_dir())
    res = {}
    for d in combos:
        have = [n for n in ("boot_3way_row", "boot_3way_drug", "boot_2way_row", "boot_2way_drug")
                if (d / f"{n}.json").exists()]
        res[d.name] = have
        print(f"  {d.name:<40}{len(have)}/4  {'' if len(have) == 4 else 'MISSING ' + str(sorted(set(['boot_3way_row','boot_3way_drug','boot_2way_row','boot_2way_drug']) - set(have)))}")
    print(f"  combos complete: {sum(len(v) == 4 for v in res.values())}/{len(res)}")
    return res


# --------------------------------------------------------------------------------------------- 7
def flat(d, pre=""):
    out = {}
    for k, v in (d or {}).items():
        kk = f"{pre}{k}"
        if isinstance(v, dict):
            out.update(flat(v, kk + "."))
        else:
            out[kk] = v
    return out


@section("7. CONFIG + PROVENANCE DIFF: deployed s1 seed0 vs P11 s1 seed5")
def s7_cfg(root):
    a_t, b_t = deployed_tag("s1", 0), "sumgnn_s1_v2_p11_seed5"
    ign = re.compile(r"(^|\.)(seed|tag|run_dir|out_dir|results_dir|timestamp)$")
    diffs = {}
    for label, fa, fb in (("best.config.json", Path(root) / f"results/{a_t}/best.config.json",
                           Path(root) / f"results/{b_t}/best.config.json"),):
        A, B = flat(json.loads(fa.read_text())), flat(json.loads(fb.read_text()))
        for k in sorted(set(A) | set(B)):
            if ign.search(k):
                continue
            if A.get(k, "<absent>") != B.get(k, "<absent>"):
                diffs[f"{label}:{k}"] = (A.get(k, "<absent>"), B.get(k, "<absent>"))
    sa, sb = load_summary(root, a_t) or {}, load_summary(root, b_t) or {}
    for k in sorted(set(flat(sa.get("provenance"))) | set(flat(sb.get("provenance")))):
        va, vb = flat(sa.get("provenance")).get(k, "<absent>"), flat(sb.get("provenance")).get(k, "<absent>")
        if va != vb:
            diffs[f"provenance:{k}"] = (va, vb)
    if not diffs:
        print("  no differences outside seed/tag/paths")
    for k, (va, vb) in diffs.items():
        print(f"  {k:<60} deployed={va!r:<22} p11={vb!r}")
    return {k: [repr(a), repr(b)] for k, (a, b) in diffs.items()}


# --------------------------------------------------------------------------------------------- main
def get_rank_fn():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from ddi_pipeline.eval_suite import ranking_metrics          # the real one, never a copy
    return lambda s, y: {k: v for k, v in ranking_metrics(s, y).items() if k in ("mrr", "hits@1", "hits@3")}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--reprod-dir", default="~/reprod")
    ap.add_argument("--archive", default="results/wave0/_superseded_p11_20261101")
    ap.add_argument("--out", default=None)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return _selftest()
    rank_fn = get_rank_fn()
    s1_cluster(a.root)
    s2_endpoint(a.root, a.archive)
    s3_rank(a.root, rank_fn)
    s4_wave3(a.root)
    s5_reprod(a.root, a.reprod_dir)
    s6_deobv(a.root)
    s7_cfg(a.root)
    if a.out:
        Path(a.out).expanduser().write_text(json.dumps(REPORT, indent=1, default=lambda o: (
            float(o) if isinstance(o, (np.floating, np.integer)) else str(o))))
        print(f"\n[verdict] -> {a.out}")
    return 0


def _selftest() -> int:
    """The closed-form uniform null against Monte Carlo through the REAL ranking_metrics, and the
    prevalence ranker against a hand-built case where its answer is known."""
    rank_fn = get_rank_fn()
    rng = np.random.default_rng(0)
    K, N = 16, 4000
    pos_y = np.zeros((N, K), np.int8)
    ks = rng.choice([1, 1, 1, 2, 3, 5], N)
    for i, k in enumerate(ks):
        pos_y[i, rng.choice(K, k, replace=False)] = 1
    un = uniform_null(pos_y)
    mc = [rank_fn(rng.random((N, K)), pos_y) for _ in range(20)]
    mc_mrr, mc_h1 = np.mean([m["mrr"] for m in mc]), np.mean([m["hits@1"] for m in mc])
    assert abs(un["mrr"] - mc_mrr) < 0.004, (un["mrr"], mc_mrr)
    assert abs(un["hits@1"] - mc_h1) < 0.006, (un["hits@1"], mc_h1)
    # the single-axis case reproduces the textbook numbers
    one = np.zeros((10, 16), np.int8); one[np.arange(10), np.arange(10) % 16] = 1
    u1 = uniform_null(one)
    assert abs(u1["mrr"] - sum(1 / i for i in range(1, 17)) / 16) < 1e-12 and abs(u1["hits@1"] - 1 / 16) < 1e-12
    # a dominant axis: the prevalence ranker must beat the uniform null by a wide margin
    dom = np.zeros((N, K), np.int8); dom[:, 0] = (rng.random(N) < 0.8); dom[dom.sum(1) == 0, 1] = 1
    tp = prevalence_ranker(dom.mean(0), dom, rank_fn)
    ud = uniform_null(dom)
    assert tp["hits@1"] > 0.75 and ud["hits@1"] < 0.07, (tp, ud)
    print(f"[selftest] uniform null closed form {un['mrr']:.4f}/{un['hits@1']:.4f} vs Monte Carlo "
          f"{mc_mrr:.4f}/{mc_h1:.4f} through eval_suite.ranking_metrics (k mean {un['k_mean']:.2f})")
    print(f"[selftest] single-axis rows reproduce H_16/16 = {u1['mrr']:.4f}, 1/16 = {u1['hits@1']:.4f}")
    print(f"[selftest] dominant-axis data: prevalence ranker hits@1 {tp['hits@1']:.3f} vs uniform "
          f"{ud['hits@1']:.3f} -- a marginal-only model clears 'chance' by {tp['hits@1'] / ud['hits@1']:.1f}x")
    print("[selftest] OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
