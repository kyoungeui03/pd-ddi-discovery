#!/usr/bin/env python3
"""Section 10's recommended statistical plan, items 5 and 6, computed locally (2026-11-02).

Item 5 -- multiplicity. Every seed-paired test behind a claim is grouped into five families fixed here,
before any correction is looked at; within each family Benjamini-Hochberg (FDR) and Holm (FWER) are applied
to the two-sided paired-t p values (df = n - 1, the report's rule). A pooled BH over all families is also
reported. Marks: raw p < .05, BH q < .05, Holm p < .05.
  F1 main comparison   final model vs SumGNN base, KnowDDI, EmerGNN, SSI-DDI, DSN-DDI; S1, S2; ROC-AUC,
                       PR-AUC, AP@50 (n = 5)                                                      30 tests
  F2 components        final vs final-minus-Q, -TK, -OBJ and vs all four off; S1, S2; ROC-AUC, PR-AUC (n = 5)
  F3 graph controls    final vs P1a, P1b, P2, B2, and P2 vs P1a; S1, S2; ROC-AUC (n = 5)
  F4 other arms        B3, C2, D2, E1, E2, E3 vs final and D3 vs D2; known-known, S1, S2; ROC-AUC (n = 3)
  F5 negative controls P3 (PK-only - random), P8 (connectivity - random), P4 (mech - not, degree-matched),
                       per split, paired by deployed tag (n = 3 / 5 / 5)
Item 6 -- equivalence. Two one-sided tests (TOST) at alpha = .05 for the "no effect" claims, i.e. the 90% CI
of the mean paired difference must lie inside (-delta, +delta); delta = 0.005 ROC-AUC (the margin proposed in
docs/P_EXPERIMENTS.md 11, to be confirmed by the authors) and 0.01 as a sensitivity margin. For each claim, the
seeds that would be needed to show equivalence at the observed mean and SD are also given.

    python scripts/analysis/stats_plan_report.py > docs/p_results/stats_plan_report.txt
"""
import csv, math, statistics as st
from pathlib import Path
from scipy import stats

D = Path(__file__).resolve().parents[2] / "docs/p_results"
A = list(csv.DictReader(open(D / "arms.csv")))
def arm(model, family, split, metric="auroc"):
    return {int(r["seed"]): float(r[metric]) for r in A if r["model"] == model and r["family"] == family and r["split"] == split}
FINAL = ("sumgnn", "sg3nomlp_abl")
def pair(x, y):
    s = sorted(set(x) & set(y)); return [x[k] - y[k] for k in s]
def ttest(d):
    n = len(d); m = st.mean(d); se = st.stdev(d) / math.sqrt(n); t = m / se
    return m, se, t, n, 2 * stats.t.sf(abs(t), n - 1)

fams = {}
def add(fam, label, d): fams.setdefault(fam, []).append((label, *ttest(d)))
# F1
for b in ("sumgnn", "knowddi", "emergnn", "ssiddi", "dsnddi"):
    for sp in ("s1", "s2"):
        for met in ("auroc", "aupr", "ap50"):
            add("F1 main comparison", f"final - {'SumGNN base' if b == 'sumgnn' else b} | {sp} | {met}",
                pair(arm(*FINAL, sp, met), arm(b, "abl", sp, met)))
# F2
for name, fam in (("-Q", "tkobj_abl"), ("-TK", "qobj_abl"), ("-OBJ", "qtgtknn_abl"), ("all four off", "abl")):
    for sp in ("s1", "s2"):
        for met in ("auroc", "aupr"):
            add("F2 components", f"final - ({name}) | {sp} | {met}", pair(arm(*FINAL, sp, met), arm("sumgnn", fam, sp, met)))
# F3
for sp in ("s1", "s2"):
    f = arm(*FINAL, sp)
    for name, fam in (("P1a no graph", "p1a"), ("P1b no propagation", "p1b"), ("P2 rewired", "p2"), ("B2 shortcut-only", "expb2")):
        add("F3 graph controls", f"final - {name} | {sp}", pair(f, arm("sumgnn", fam, sp)))
    add("F3 graph controls", f"P1a - P2 (none vs false) | {sp}", pair(arm("sumgnn", "p1a", sp), arm("sumgnn", "p2", sp)))
# F4
for sp in ("random", "s1", "s2"):
    f = arm(*FINAL, sp)
    for name, fam in (("B3", "expb3"), ("C2", "expc2"), ("D2", "expd2"), ("E1", "expe1"), ("E2", "expe2"), ("E3", "expe3")):
        add("F4 other arms", f"{name} - final | {sp}", pair(arm("sumgnn", fam, sp), f))
    add("F4 other arms", f"D3 - D2 | {sp}", pair(arm("sumgnn", "expd3", sp), arm("sumgnn", "expd2", sp)))
# F5
neg = {}
for p in sorted((D / "wave0").glob("negscore_*_seed*.csv")):
    for r in csv.DictReader(open(p)):
        if r["stratum"] == "all":
            neg[(r["variant"], r["split"], r["neg_type"])] = float(r["roc_auc"])
for sp in ("random", "s1", "s2"):
    for rule, name in (("pk_only", "P3 PK-only - random"), ("connectivity", "P8 connectivity - random")):
        tags = sorted({v for (v, s, n) in neg if s == sp and n == rule})
        add("F5 negative controls", f"{name} | {sp}", [neg[(t, sp, rule)] - neg[(t, sp, "random_matched")] for t in tags])
fm = {(r["variant"], r["split"], r["neg_type"], r["stratum"]): float(r["roc_auc"])
      for r in csv.DictReader(open(D / "followup/followup_mechanism.csv")) if "sg3nomlp" in r["variant"]}
for sp in ("random", "s1", "s2"):
    tags = sorted({v for (v, s, n, k) in fm if s == sp})
    add("F5 negative controls", f"P4 mech - not_mech (degree-matched) | {sp}",
        [fm[(t, sp, "degree_matched", "mech_evaluable")] - fm[(t, sp, "degree_matched", "not_mech_evaluable")] for t in tags])

def bh(ps):
    m = len(ps); order = sorted(range(m), key=lambda i: ps[i]); q = [0.0] * m; prev = 1.0
    for rank, i in reversed(list(enumerate(order, 1))):
        prev = min(prev, ps[i] * m / rank); q[i] = prev
    return q
def holm(ps):
    m = len(ps); order = sorted(range(m), key=lambda i: ps[i]); out = [0.0] * m; prev = 0.0
    for rank, i in enumerate(order):
        prev = max(prev, min(1.0, ps[i] * (m - rank))); out[i] = prev
    return out

allp = [(f, i) for f in fams for i in range(len(fams[f]))]
pooled = bh([fams[f][i][5] for f, i in allp]); pooled_q = {k: q for k, q in zip(allp, pooled)}
print("ITEM 5 -- MULTIPLICITY (two-sided paired t, df = n-1; BH and Holm within family; pooled BH over all "
      f"{len(allp)} tests)")
for f, rows in fams.items():
    ps = [r[5] for r in rows]; q = bh(ps); h = holm(ps)
    print(f"\n== {f}  ({len(rows)} tests)")
    print(f"  {'contrast':52} {'mean':>8} {'t':>7} {'n':>2} {'p':>8} {'BH q':>8} {'Holm':>8} {'pooled q':>8}  raw/BH/Holm")
    for j, (lab, m, se, t, n, p) in enumerate(rows):
        flags = "".join("*" if c else "." for c in (p < .05, q[j] < .05, h[j] < .05))
        print(f"  {lab:52} {m:+8.4f} {t:+7.2f} {n:2d} {p:8.4f} {q[j]:8.4f} {h[j]:8.4f} {pooled_q[(f, j)]:8.4f}  {flags}")
    print(f"  significant: raw {sum(p < .05 for p in ps)}, BH {sum(x < .05 for x in q)}, Holm {sum(x < .05 for x in h)}")

print("\n\nITEM 6 -- EQUIVALENCE (TOST, alpha .05: 90% CI inside +/- delta)")
claims = [("B3 - final", "expb3", None), ("C2 - final", "expc2", None), ("E1 - final", "expe1", None),
          ("P1b - final (propagation)", "p1b", None), ("(-TK) - final", "qobj_abl", None), ("(-Q) - final", "tkobj_abl", None),
          ("SumGNN base - final", "abl", None), ("KnowDDI - final", "abl", "knowddi"), ("SSI-DDI - final", "abl", "ssiddi"),
          ("DSN-DDI - final", "abl", "dsnddi")]
for lab, fam, model in claims:
    for sp in ("random", "s1", "s2"):
        x = arm(model or "sumgnn", fam, sp); f = arm(*FINAL, sp); d = pair(x, f)
        if len(d) < 3 or (sp == "random" and fam == "abl"):   # baselines' random seeds are mixed spellings: not paired
            continue
        n = len(d); m = st.mean(d); sd = st.stdev(d); se = sd / math.sqrt(n); tc = stats.t.ppf(0.95, n - 1)
        lo, hi = m - tc * se, m + tc * se
        verdict = "  ".join(f"d={dl}: {'EQUIVALENT' if (lo > -dl and hi < dl) else 'not shown'}" for dl in (0.005, 0.01))
        need = "impossible (|mean| >= 0.005)"
        if abs(m) < 0.005:
            for k in range(3, 201):
                if stats.t.ppf(0.95, k - 1) * sd / math.sqrt(k) < 0.005 - abs(m): need = f"~{k} seeds"; break
            else: need = ">200 seeds"
        print(f"  {lab:28} {sp:6} n={n} mean {m:+.4f} 90% CI [{lo:+.4f}, {hi:+.4f}]  {verdict}   seeds needed at d=0.005: {need}")
