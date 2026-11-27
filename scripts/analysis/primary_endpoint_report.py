#!/usr/bin/env python3
"""Primary endpoint decided 2026-11-02: ROC-AUC on mechanism-evaluable pairs under degree-matched negatives,
S1 and S2 jointly (per seed, the mean of the S1 and S2 values; seeds 0-4). Final model vs the five baselines,
paired by seed, two-sided t at df = 4; the same table for all pairs (key secondary) and for PR-AUC.
Inputs: docs/p_results/followup/followup_mechanism.csv (final model) and p4_baselines_mechanism.csv (baselines).

    python scripts/analysis/primary_endpoint_report.py > docs/p_results/primary_endpoint_report.txt
"""
import csv, math, statistics as st
from pathlib import Path
from scipy import stats

D = Path(__file__).resolve().parents[2] / "docs/p_results/followup"
v = {}
for f, keep in (("followup_mechanism.csv", lambda r: "_v2_sg3nomlp_abl" in r["variant"] and r["split"] in ("s1", "s2")),
                ("p4_baselines_mechanism.csv", lambda r: True)):
    for r in csv.DictReader(open(D / f)):
        if keep(r):
            m = "final model" if "sg3nomlp" in r["variant"] else r["model"]
            for met in ("roc_auc", "pr_auc"):
                v[(m, r["split"], int(r["seed"]), r["neg_type"], r["stratum"], met)] = float(r[met])
MODELS = ["final model", "sumgnn", "knowddi", "ssiddi", "dsnddi", "emergnn"]
def joint(m, neg, stratum, met):
    return [(v[(m, "s1", s, neg, stratum, met)] + v[(m, "s2", s, neg, stratum, met)]) / 2 for s in range(5)]
for title, neg, stratum, met in (("PRIMARY", "degree_matched", "mech_evaluable", "roc_auc"),
                                 ("key secondary: all pairs", "degree_matched", "all", "roc_auc"),
                                 ("secondary: PR-AUC", "degree_matched", "mech_evaluable", "pr_auc")):
    print(f"\n== {title} | {stratum} | {neg} | {met} | S1 and S2 jointly, seeds 0-4")
    o = joint("final model", neg, stratum, met)
    for m in MODELS:
        x = joint(m, neg, stratum, met)
        if m == "final model":
            print(f"  {m:12} {st.mean(x):.4f}"); continue
        d = [a - b for a, b in zip(o, x)]; mm = st.mean(d); t = mm / (st.stdev(d) / math.sqrt(5))
        print(f"  {m:12} {st.mean(x):.4f}   final - it {mm:+.4f}  t = {t:+.2f}  p = {2 * stats.t.sf(abs(t), 4):.4f}")
