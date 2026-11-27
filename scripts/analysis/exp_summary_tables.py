#!/usr/bin/env python3
"""Every original experiment (A-E) and control (P1-P11) on three metrics, for manuscript Table 3 and
Supplementary Tables S13 and S15.

Effects are manipulation - deployed model (sumgnn sg3nomlp_abl), paired by seed, 95% CI from the t distribution
(df = n - 1). ROC-AUC q values are the Benjamini-Hochberg values of the pre-specified families of
docs/p_results/stats_plan_report.txt (F3 graph controls, F4 other arms, F5 negative controls) and are recomputed
here and asserted equal; PR-AUC and AP@50 q values use the same family membership within each metric (secondary).
Sources: docs/p_results/arms.csv (training arms), docs/p_results/wave0/negscore_*.csv (P3, P8),
docs/p_results/followup/followup_mechanism.csv (A, P4, P11), docs/p_results/p_battery_report.txt (P6, P8 axis
rank, P9, P10), docs/p_results/report_p11_end_checks.txt (B1, Experiment A degree rule).

    python scripts/analysis/exp_summary_tables.py > docs/p_results/exp_summary_tables.txt
      (also writes docs/manuscript/table3_EN.md, table3_KO.md, supp_s13_controls.md, supp_s15_original.md)
"""
import glob, re, statistics as st
from collections import defaultdict
import pandas as pd
from scipy import stats

MET = ("auroc", "aupr", "ap50"); MNAME = {"auroc": "ROC-AUC", "aupr": "PR-AUC", "ap50": "AP@50"}
SPL = ("random", "s1", "s2"); SNAME = {"random": "Known–known", "s1": "S1", "s2": "S2"}


def bh(p):
    o = sorted(range(len(p)), key=lambda i: p[i]); q = [0.0] * len(p); run = 1.0
    for r in range(len(p), 0, -1):
        i = o[r - 1]; run = min(run, p[i] * len(p) / r); q[i] = run
    return q


def paired(d):
    n = len(d); m = st.mean(d)
    if n < 2:
        return dict(n=n, m=m, lo=None, hi=None, p=None)
    se = st.stdev(d) / n ** .5; h = stats.t.ppf(.975, n - 1) * se
    t = m / se if se > 0 else float("inf")
    return dict(n=n, m=m, lo=m - h, hi=m + h, p=2 * stats.t.sf(abs(t), n - 1))


def welch(a, b):
    ma, mb = st.mean(a), st.mean(b); va, vb = st.variance(a) / len(a), st.variance(b) / len(b)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)); h = stats.t.ppf(.975, df) * (va + vb) ** .5
    t = (mb - ma) / (va + vb) ** .5
    return dict(n=f"{len(a)}+{len(b)}", m=mb - ma, lo=mb - ma - h, hi=mb - ma + h, p=2 * stats.t.sf(abs(t), df))


R = {}   # (exp, split, metric) -> dict
# ------------------------------------------------------------ training arms (arms.csv)
A = pd.read_csv("docs/p_results/arms.csv"); A = A[A.model == "sumgnn"]
arm = {(r.family, r.split, int(r.seed)): {m: getattr(r, m) for m in MET} for r in A.itertuples()}


def armdiff(fam, ref, split, met):
    s = sorted(k[2] for k in arm if k[0] == fam and k[1] == split and (ref, split, k[2]) in arm)
    return [arm[(fam, split, x)][met] - arm[(ref, split, x)][met] for x in s]


for exp, fam, ref, splits in (("P1 no graph", "p1a", "sg3nomlp_abl", SPL), ("P1 no propagation", "p1b", "sg3nomlp_abl", ("s1", "s2")),
                              ("P2 rewired graph", "p2", "sg3nomlp_abl", ("s1", "s2")), ("P2 vs P1", "p2", "p1a", ("s1", "s2")),
                              ("B2 shortcut-only graph", "expb2", "sg3nomlp_abl", SPL), ("B3 single-drug ADE edges restored", "expb3", "sg3nomlp_abl", SPL),
                              ("C2 pre-training, fine-tuned", "expc2", "sg3nomlp_abl", SPL), ("C3 pre-training, frozen", "expc3", "sg3nomlp_abl", ("s1",)),
                              ("D2 text features, all node types", "expd2", "sg3nomlp_abl", SPL), ("D3 − D2 identity embedding removed", "expd3", "expd2", SPL),
                              ("E1 disease–gene edges restored", "expe1", "sg3nomlp_abl", SPL), ("E2 PK and disposition edges restored", "expe2", "sg3nomlp_abl", SPL),
                              ("E3 indication edges restored", "expe3", "sg3nomlp_abl", SPL)):
    for sp in splits:
        for met in MET:
            d = armdiff(fam, ref, sp, met)
            if d:
                R[(exp, sp, met)] = paired(d)

# ------------------------------------------------------------ negative-sample controls (P3, P8)
N = pd.concat([pd.read_csv(f) for f in glob.glob("docs/p_results/wave0/negscore_*.csv")])
N = N[N.stratum == "all"]
for exp, e, hard in (("P3 PK-only negatives", "P3_P8_pk_only", "pk_only"), ("P8 target-status-matched negatives", "P3_P8_connectivity", "connectivity")):
    sub = N[N.experiment == e]
    for sp in SPL:
        for met, col in zip(MET, ("roc_auc", "pr_auc", "p_at_50")):
            v = {(r.neg_type, r.seed): getattr(r, col) for r in sub[sub.split == sp].itertuples()}
            seeds = sorted(s for (nt, s) in v if nt == hard and ("random_matched", s) in v)
            R[(exp, sp, met)] = paired([v[(hard, s)] - v[("random_matched", s)] for s in seeds])

# ------------------------------------------------------------ A, P4, P11 (follow-up scorer)
F = pd.read_csv("docs/p_results/followup/followup_mechanism.csv")
F["seed"] = F.variant.str.extract(r"_seed(\d+)$")[0].fillna(0).astype(int)
dep = F[F.variant.str.contains("sg3nomlp_abl")]
for met, col in zip(MET, ("roc_auc", "pr_auc", "p_at_50")):
    v = {(r.split, r.seed, r.neg_type, r.stratum): getattr(r, col) for r in dep.itertuples()}
    for sp in SPL:
        seeds = sorted({k[1] for k in v if k[0] == sp})
        R[("A degree-matched negatives", sp, met)] = paired([v[(sp, s, "degree_matched", "all")] - v[(sp, s, "random_matched", "all")] for s in seeds])
        R[("P4 mechanism-evaluable cohort", sp, met)] = paired([v[(sp, s, "degree_matched", "mech_evaluable")] - v[(sp, s, "degree_matched", "not_mech_evaluable")] for s in seeds])
    fr = F[F.variant.str.contains("_p11_")]
    w = {(r.split, r.seed): getattr(r, col) for r in fr[(fr.neg_type == "degree_matched") & (fr.stratum == "mech_evaluable")].itertuples()}
    dv = {(sp, s): v[(sp, s, "degree_matched", "mech_evaluable")] for sp in ("s1", "s2") for s in range(5)}
    for sp in ("s1", "s2"):
        R[("P11 fresh held-out drugs", sp, met)] = welch([dv[(sp, s)] for s in range(5)], [w[(sp, s)] for s in range(5, 10)])

# ------------------------------------------------------------ q values within the pre-specified families
FAM = {"F3": [(e, sp) for e in ("P1 no graph", "P1 no propagation", "P2 rewired graph", "B2 shortcut-only graph", "P2 vs P1") for sp in ("s1", "s2")],
       "F4": [(e, sp) for e in ("B3 single-drug ADE edges restored", "C2 pre-training, fine-tuned", "D2 text features, all node types",
                                "E1 disease–gene edges restored", "E2 PK and disposition edges restored", "E3 indication edges restored",
                                "D3 − D2 identity embedding removed") for sp in SPL],
       "F5": [(e, sp) for e in ("P3 PK-only negatives", "P8 target-status-matched negatives", "P4 mechanism-evaluable cohort") for sp in SPL]}
for f, mem in FAM.items():
    for met in MET:
        q = bh([R[(e, sp, met)]["p"] for e, sp in mem])
        for (e, sp), qq in zip(mem, q):
            R[(e, sp, met)]["q"] = qq
# check against stats_plan_report (ROC-AUC): mean and q
SP = open("docs/p_results/stats_plan_report.txt").read()
chk = {("P1 no graph", "s1"): "final - P1a no graph | s1", ("P1 no graph", "s2"): "final - P1a no graph | s2",
       ("P1 no propagation", "s1"): "final - P1b no propagation | s1", ("P2 rewired graph", "s2"): "final - P2 rewired | s2",
       ("B2 shortcut-only graph", "s1"): "final - B2 shortcut-only | s1", ("P2 vs P1", "s2"): "P1a - P2 (none vs false) | s2",
       ("E3 indication edges restored", "s1"): "E3 - final | s1", ("D3 − D2 identity embedding removed", "s2"): "D3 - D2 | s2",
       ("B3 single-drug ADE edges restored", "random"): "B3 - final | random", ("P3 PK-only negatives", "s1"): "P3 PK-only - random | s1",
       ("P8 target-status-matched negatives", "s2"): "P8 connectivity - random | s2", ("P4 mechanism-evaluable cohort", "s2"): "P4 mech - not_mech (degree-matched) | s2"}
n_chk = 0
for k, lab in chk.items():
    m = re.search(re.escape(lab) + r"\s+([+-][\d.]+)\s+[+-][\d.]+\s+\d\s+[\d.]+\s+([\d.]+)", SP)
    mean, q = float(m.group(1)), float(m.group(2)); sign = -1 if lab.startswith(("final", "P1a - P2")) else 1
    r = R[(k[0], k[1], "auroc")]
    assert abs(sign * r["m"] - mean) < 6e-5 and abs(r["q"] - q) < 6e-4, (k, r["m"], mean, r["q"], q)
    n_chk += 1
print(f"check: {n_chk} ROC-AUC effects and q values reproduce stats_plan_report families F3-F5\n")

# ------------------------------------------------------------ descriptive controls
pb = open("docs/p_results/p_battery_report.txt").read(); rc = open("docs/p_results/report_p11_end_checks.txt").read()
P6 = {sp: tuple(map(float, re.search(rf"{sp}\s+mean model ([\d.]+)\s+mean linked ([\d.]+)", pb).groups())) for sp in SPL}
P9 = {sp: (re.search(rf"{sp}\s+sim_lt0.9\s+n=\s*[\d,]+\s+ROC-AUC ([\d.]+)", pb).group(1),
           re.search(rf"{sp}\s+sim_ge0.999\s+n=\s*[\d,]+\s+ROC-AUC ([\d.]+)", pb).group(1)) for sp in ("s1", "s2")}
deg = re.search(r"random random_matched .*degree_baseline ([\d.]+)", rc).group(1), re.search(r"random degree_matched .*degree_baseline ([\d.]+)", rc).group(1)
B1 = {"random": ("0.9599", "0.9524", "0.9341"), "s1": ("0.7044", "0.6660", "0.6433"), "s2": ("0.5617", "0.5460", "0.5483")}

# ------------------------------------------------------------ report
def f4(x): return f"{x:+.4f}".replace("-", "−")
def fq(q, lab="q"): return f"{lab} < 0.001" if q < 0.001 else f"{lab} = {q:.3f}"
def cellfull(r):
    if r["lo"] is None:
        return f"{f4(r['m'])} (one seed)"
    s = f"{f4(r['m'])} ({f4(r['lo'])} to {f4(r['hi'])})"
    return s + (f"; {fq(r['q'])}" if "q" in r else f"; {fq(r['p'], 'P')}")

order = ["A degree-matched negatives", "B2 shortcut-only graph", "B3 single-drug ADE edges restored", "C2 pre-training, fine-tuned",
         "C3 pre-training, frozen", "D2 text features, all node types", "D3 − D2 identity embedding removed", "E1 disease–gene edges restored",
         "E2 PK and disposition edges restored", "E3 indication edges restored", "P1 no graph", "P1 no propagation", "P2 rewired graph",
         "P2 vs P1", "P3 PK-only negatives", "P4 mechanism-evaluable cohort", "P8 target-status-matched negatives", "P11 fresh held-out drugs"]
for e in order:
    for met in MET:
        row = [f"{SNAME[sp]}: n={R[(e, sp, met)]['n']} {cellfull(R[(e, sp, met)])}" for sp in SPL if (e, sp, met) in R]
        print(f"{e:40} {MNAME[met]:8} " + " | ".join(row))
print(f"\nB1 graph-free regression (seeds 0-2): {B1}")
print(f"A degree rule known-known: random-matched {deg[0]} -> degree-matched {deg[1]}")
print(f"P6 model vs best rule, mechanism-evaluable: {P6}")
print(f"P9 ROC-AUC by similarity, <0.9 -> >=0.999: {P9}")

# ------------------------------------------------------------ tables
WHAT_EN = {"A degree-matched negatives": "Negatives matched on training interaction degree",
           "B2 shortcut-only graph": "Graph replaced by single-drug adverse-event edges only",
           "B3 single-drug ADE edges restored": "Single-drug adverse-event edges added back",
           "C2 pre-training, fine-tuned": "Knowledge-graph pre-training (DistMult), fine-tuned",
           "C3 pre-training, frozen": "Pre-trained embeddings frozen",
           "D2 text features, all node types": "SapBERT text features for every node type",
           "D3 − D2 identity embedding removed": "Drug identity embedding removed (D2 features)",
           "E1 disease–gene edges restored": "Disease–gene edges added back (50 genes per disease)",
           "E2 PK and disposition edges restored": "Pharmacokinetic and drug-disposition edges added back",
           "E3 indication edges restored": "Indication, off-label and contraindication edges added back",
           "P1 no graph": "All graph information removed", "P1 no propagation": "Message passing removed, target features kept",
           "P2 rewired graph": "Drug–gene edges rewired, every node degree kept", "P2 vs P1": "Rewired graph − no graph",
           "P3 PK-only negatives": "Negatives whose only record is pharmacokinetic",
           "P4 mechanism-evaluable cohort": "Pairs with both drugs targeted − other pairs",
           "P8 target-status-matched negatives": "Negatives matched on target status",
           "P11 fresh held-out drugs": "Frozen pipeline on new held-out drugs (seeds 5–9) − development"}


WHAT_KO = {"A degree-matched negatives": "학습 상호작용 차수를 맞춘 음성",
           "B2 shortcut-only graph": "그래프를 단일 약물 부작용 엣지만으로 교체",
           "B3 single-drug ADE edges restored": "단일 약물 부작용 엣지 복원",
           "C2 pre-training, fine-tuned": "지식그래프 사전학습(DistMult) 후 미세조정",
           "C3 pre-training, frozen": "사전학습 임베딩 고정",
           "D2 text features, all node types": "모든 노드 유형에 SapBERT 텍스트 특성",
           "D3 − D2 identity embedding removed": "약물 정체성 임베딩 제거(D2 특성)",
           "E1 disease–gene edges restored": "질병–유전자 엣지 복원(질병당 유전자 50개)",
           "E2 PK and disposition edges restored": "PK·약물 처리 엣지 복원",
           "E3 indication edges restored": "적응증·오프라벨·금기 엣지 복원",
           "P1 no graph": "그래프 정보 전체 제거", "P1 no propagation": "메시지 전달 제거, 표적 특성 유지",
           "P2 rewired graph": "모든 노드 차수를 유지한 약물–유전자 엣지 재배선", "P2 vs P1": "재배선 그래프 − 그래프 없음",
           "P3 PK-only negatives": "PK 기록만 있는 쌍을 음성으로",
           "P4 mechanism-evaluable cohort": "두 약물 모두 표적이 있는 쌍 − 나머지 쌍",
           "P8 target-status-matched negatives": "표적 유무를 맞춘 음성",
           "P11 fresh held-out drugs": "동결한 파이프라인을 새 평가 약물(seed 5–9)에 적용 − 개발 seed"}
EXTRA = {"EN": ("Degree rule under degree-matched negatives", "Logistic regression on seven endpoint features, no graph (value)",
                "Best parameter-free target-overlap rule vs model, mechanism-evaluable pairs (values)",
                "True axis ranked first among 16: model vs frequency rule",
                "ROC-AUC by similarity of held-out to training drugs, < 0.9 → ≥ 0.999",
                "Realized subgraph depth 4; paths lost to sampling"),
         "KO": ("차수 매칭 음성에서 차수 규칙", "그래프 없이 엔드포인트 특성 7개로 로지스틱 회귀(값)",
                "매개변수 없는 최선의 표적 겹침 규칙 대 모델, 기전 평가 가능 쌍(값)",
                "16개 축 중 정답 축이 1위인 비율: 모델 대 빈도 규칙",
                "평가 약물과 학습 약물의 유사도별 ROC-AUC, < 0.9 → ≥ 0.999",
                "실제 부분그래프 깊이 4 도달; 샘플링으로 잃은 경로")}


SHORT = {"P1 no graph": "P1a", "P1 no propagation": "P1b", "P2 rewired graph": "P2", "P2 vs P1": "P2 − P1a",
         "D3 − D2 identity embedding removed": "D3 − D2"}


def short(e):
    return SHORT.get(e, e.split(" ")[0])


def t3_cell(e, sp):
    if (e, sp, "auroc") not in R:
        return "—"
    r = R[(e, sp, "auroc")]
    if r["lo"] is None:
        return f"{f4(r['m'])} (one seed)"
    tail = fq(r["q"]) if "q" in r else (fq(r["p"], "P") if not e.startswith("P11") else "Welch")
    return f"{f4(r['m'])} ({f4(r['lo'])} to {f4(r['hi'])}); {tail}"


CAP = {"EN": ("**Table 3 | Original experiments (A–E) and pre-specified controls (P1–P11).** ROC-AUC change caused by each "
              "manipulation (manipulation − deployed model), random-matched negatives unless stated, all test pairs.",
              "Values are mean differences paired by seed with 95% confidence intervals over seeds. q, Benjamini–Hochberg "
              "within the pre-specified family (graph controls: P1, P2, B2; original experiments: B3–E3 and D3 − D2; "
              "negative-sample controls: P3, P4, P8); P, two-sided paired t-test outside a family; P11, Welch's "
              "comparison of fresh (seeds 5–9) with development seeds (0–4) on the primary endpoint. A and P4 use "
              "degree-matched negatives. Five seeds for S1 and S2 and three for known–known, except three seeds for "
              "B3–E3 and D3 − D2. Precision–recall AUC and AP@50 are given in Supplementary Tables S13 and S15."),
       "KO": ("**표 3 | 원래 실험(A–E)과 사전 지정 대조 실험(P1–P11).** 각 조작이 만든 ROC-AUC 변화(조작 − 배포 모델), "
              "따로 적지 않으면 무작위 매칭 음성, 전체 평가 쌍.",
              "값은 seed로 짝지은 평균 차이와 seed에 대한 95% 신뢰구간이다. q는 사전 지정 묶음(그래프 대조: P1, P2, B2; "
              "원래 실험: B3–E3, D3 − D2; 음성 표본 대조: P3, P4, P8) 안의 Benjamini–Hochberg 값이고, P는 묶음 밖 비교의 "
              "양측 쌍체 t 검정, P11은 주 평가지표에서 새 seed(5–9)와 개발 seed(0–4)를 비교한 Welch 검정이다. A와 P4는 "
              "차수 매칭 음성을 쓴다. S1과 S2는 다섯 seed, known–known은 세 seed이며, B3–E3과 D3 − D2는 세 seed다. "
              "PR-AUC와 AP@50은 보충표 S13과 S15에 있다.")}


def table3(lang):
    hdr = {"EN": "| Experiment | Manipulation | Known–known | S1 | S2 |", "KO": "| 실험 | 조작 | Known–known | S1 | S2 |"}[lang]
    out = [CAP[lang][0], "", "{{small}}", hdr, "|---|---|---|---|---|"]
    for e in order:
        W = WHAT_EN if lang == "EN" else WHAT_KO; X = EXTRA[lang]
        out.append(f"| {short(e)} | {W[e]} | {t3_cell(e, 'random')} | {t3_cell(e, 's1')} | {t3_cell(e, 's2')} |")
        if e == "A degree-matched negatives":
            out.append(f"| A | {X[0]} | {deg[0]} → {deg[1]} | | |")
            out.append(f"| B1 | {X[1]} | {B1['random'][0]} | {B1['s1'][0]} | {B1['s2'][0]} |")
        if e == "P4 mechanism-evaluable cohort":
            out.append(f"| P6 | {X[2]} | "
                       f"{P6['random'][1]:.4f} vs {P6['random'][0]:.4f} | {P6['s1'][1]:.4f} vs {P6['s1'][0]:.4f} | {P6['s2'][1]:.4f} vs {P6['s2'][0]:.4f} |")
        if e == "P8 target-status-matched negatives":
            out.append(f"| P8 | {X[3]} | — | 60.9% vs 20.2% | 36.2% vs 20.1% |")
            out.append(f"| P9 | {X[4]} | — | {P9['s1'][0]} → {P9['s1'][1]} | {P9['s2'][0]} → {P9['s2'][1]} |")
            out.append(f"| P10 | {X[5]} | 0%; 0 | 0%; 0 | 0%; 0 |")
    return "\n".join(out) + "\n\n" + CAP[lang][1] + "\n"


for lang in ("EN", "KO"):
    open(f"docs/manuscript/table3_{lang}.md", "w").write(table3(lang))


def supp(exps):
    out = ["{{small}}", "| Experiment | Metric | Known–known | S1 | S2 |", "|---|---|---|---|---|"]
    for e in exps:
        for met in MET:
            cells = [cellfull(R[(e, sp, met)]) if (e, sp, met) in R else "—" for sp in SPL]
            out.append(f"| {short(e) if met == 'auroc' else ''} | {MNAME[met]} | " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


open("docs/manuscript/supp_s13_controls.md", "w").write(supp([e for e in order if e.startswith("P")]))
open("docs/manuscript/supp_s15_original.md", "w").write(supp([e for e in order if e[0] in "ABCDE"]))
print("\nwrote table3_EN.md, table3_KO.md, supp_s13_controls.md, supp_s15_original.md")
