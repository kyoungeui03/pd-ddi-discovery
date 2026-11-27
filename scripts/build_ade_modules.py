"""(b) ADE-axis -> gene MODULE mapping, built from OptimusKG.
For each of the 34 ADE axes, find HPO(phenotype)/DOID(disease)/GO(biological_process) nodes whose
name matches curated terms, then collect their associated genes (phenotype_gene ASSOCIATED_WITH,
disease_gene, biological_process_gene INTERACTS_WITH). That gene set = the ADE module M_axis, the
anchor for the Complementary-Exposure convergence score (Cheng 2019; Guney 2016; Menche 2015).

Writes optimuskg/derived/ade_modules.parquet  (columns: ade_axis, gene_id, source).
Honest by design: prints per-axis module size so weak/empty modules are visible.
"""
import re, pandas as pd, numpy as np
from pathlib import Path
HOME = Path(__file__).resolve().parents[1]
N = HOME / "optimuskg" / "nodes"
E = HOME / "optimuskg" / "edges"
OUT = HOME / "optimuskg" / "derived" / "ade_modules.parquet"

# WEAK-LINK FIX: OpenTargets evidence_score is 100% populated (median 0.007 = mostly weak); keeping
# only evidence>=EVIDENCE_MIN shrinks promiscuous phenotype modules to their high-confidence core.
# IDF/promiscuity: a gene tied to >PROMISCUITY_MAX phenotypes is non-specific -> drop from modules.
EVIDENCE_MIN = 0.3
PROMISCUITY_MAX = 150

# ---- curated axis -> search terms (lowercased substring match on node names) ----
# Only anchor to ADE-SPECIFIC physiology. Broad axes union their sub-phenotypes.
#
# KEYED ON THE 16 CANONICAL AXES (label_ddi_v0.FINAL_AXES), asserted at the bottom of this file.
# It previously carried its OWN 35-name vocabulary, which drifted from the labeler's: the module for
# QT prolongation was filed under "qt_prolongation" while the label axis is "QTc", so our 3rd-largest
# axis (43,693 positives) silently had NO module and could never be evaluated by the gate-3
# Complementary-Exposure test. Any name here that is not a canonical axis is now a hard error.
TERMS = {
 "hyperkalemia":        ["hyperkalemia", "hyperkalaemia"],
 # merged axis: the generic "electrolyte imbalance" bucket UNION the specific ions that were folded
 # into it (hypokalemia / hyponatremia / hypo- & hypercalcemia). hyperkalemia stays separate above.
 "electrolyte_disturbance":["hypokalemia","hypokalaemia","hyponatremia","hyponatraemia","hypocalcemia",
                          "hypocalcaemia","hypercalcemia","hypercalcaemia","hypomagnesemia",
                          "hypermagnesemia","hyperphosphatemia","electrolyte","water-electrolyte imbalance"],
 "hyperglycemia":       ["hyperglycemia", "hyperglycaemia"],
 "hypoglycemia":        ["hypoglycemia", "hypoglycaemia"],
 "bleeding":            ["bleeding","hemorrhage","haemorrhage","bruising","coagulopathy","prolonged prothrombin"],
 "myelosuppression":    ["myelosuppression","neutropenia","agranulocytosis","pancytopenia","aplastic anemia",
                         "thrombocytopenia","leukopenia","bone marrow"],
 "nephrotoxicity":      ["nephrotoxicity","acute kidney","renal failure","renal insufficiency",
                         "nephritis","tubular necrosis","kidney injury"],
 "hypertension":        ["hypertension","high blood pressure","elevated blood pressure"],
 "hypotension":         ["hypotension","low blood pressure"],
 "arrhythmia":          ["arrhythmia","torsade","long qt","qt prolong","ventricular tachycardia",
                         "ventricular fibrillation","atrial fibrillation","bradycardia","tachycardia"],
 # renamed from "qt_prolongation" to match the label vocabulary. Deliberately NARROWER than
 # arrhythmia (which unions every named rhythm disturbance): QTc is the repolarisation surrogate.
 "QTc":                 ["long qt","qt prolong","torsade"],
 # serotonin syndrome absorbed hyperthermia. Only the two named toxic-hyperthermia SYNDROMES are
 # added -- bare "fever"/"pyrexia" are promiscuous enough to swamp a 17-gene module with noise.
 "serotonin_syndrome":  ["serotonin syndrome","neuroleptic malignant","malignant hyperthermia"],
 "gi_irritation":       ["peptic ulcer","gastric ulcer","gastritis","gastrointestinal ulcer","duodenal ulcer","gastrointestinal hemorrhage"],
 # CNS_depression absorbed respiratory_depression; its terms were already present here.
 "CNS_depression":      ["sedation","somnolence","cns depression","central nervous system depression",
                         "respiratory depression","respiratory failure","hypoventilation","apnea",
                         "coma","drowsiness","stupor"],
 # merged axis: skeletal + cardiac muscle injury. Their separately-built modules overlapped at
 # Jaccard 0.845 (highest of all 595 axis pairs), i.e. the module could not tell them apart anyway.
 "myotoxicity":         ["rhabdomyolysis","myopathy","myositis","muscle breakdown",
                         "cardiotoxicity","cardiomyopathy","heart failure","cardiac failure"],
 "thrombosis":          ["thrombosis","thromboembolism","embolism","hypercoagulab"],
}

# HARD BINDING to the label vocabulary. This is the check that would have caught the QTc /
# qt_prolongation drift the day it was introduced instead of ~20 runs later.
import sys as _sys                                                             # noqa: E402
_sys.path.insert(0, str(Path(__file__).resolve().parent))
from label_ddi_v0 import FINAL_AXES                                            # noqa: E402
_missing = set(FINAL_AXES) - set(TERMS)
_extra = set(TERMS) - set(FINAL_AXES)
assert not _missing and not _extra, (
    f"TERMS must key EXACTLY on the {len(FINAL_AXES)} canonical axes.\n"
    f"  missing (axis has no module -> gate 3 can never fire): {sorted(_missing)}\n"
    f"  extra   (module nothing will ever look up): {sorted(_extra)}")

def node_names(nt):
    d = pd.read_parquet(N / f"{nt}.parquet", columns=["id", "properties"])
    return {i: str((p or {}).get("name") or "").lower() for i, p in zip(d["id"], d["properties"])}

def gene_edges(f, ev_min=0.0):
    """DataFrame with 'gene' (ENSG*), 'node' (non-gene endpoint), filtered to evidence_score >= ev_min
    (OpenTargets confidence). BP edges (GO INTERACTS_WITH) have no evidence_score -> ev_min ignored."""
    d = pd.read_parquet(E / f, columns=["from", "to", "properties"])
    fr = d["from"].astype(str); to = d["to"].astype(str)
    gene_is_to = to.str.startswith("ENSG")
    gene = to.where(gene_is_to, fr); node = fr.where(gene_is_to, to)
    ev = np.array([float((p or {}).get("evidence_score") or 0.0) for p in d["properties"]])
    out = pd.DataFrame({"gene": gene.values, "node": node.values, "ev": ev})
    if ev_min > 0 and ev.max() > 0:
        out = out[out["ev"] >= ev_min]
    return out

def main():
    axes = None
    lab = HOME / "optimuskg" / "derived" / "ddi_labeled.parquet"
    if lab.exists():
        a = pd.read_parquet(lab, columns=["ade_axis"])
        axes = sorted(set(x for x in a["ade_axis"].dropna() if x))
    print(f"[ade_modules] 라벨 축 {len(axes) if axes else 0}개; TERMS 정의 축 {len(TERMS)}개")

    names = {"phenotype": node_names("phenotype"),
             "disease":   node_names("disease"),
             "biological_process": node_names("biological_process")}
    # gene promiscuity from UNFILTERED phenotype_gene (a gene tied to many phenotypes is non-specific)
    ph_all = gene_edges("phenotype_gene.parquet")
    promis = ph_all.groupby("gene")["node"].nunique()
    promiscuous = set(promis[promis > PROMISCUITY_MAX].index)
    print(f"[ade_modules] promiscuous genes(> {PROMISCUITY_MAX} phenotypes) dropped from all modules: {len(promiscuous)}")
    edge = {"phenotype": gene_edges("phenotype_gene.parquet"),   # keep all + evidence, for RANKING
            "disease":   gene_edges("disease_gene.parquet")}
    def node_geneev(e):                                          # node -> {gene: max evidence_score}
        e = e[~e["gene"].isin(promiscuous)]
        m = {}
        for node, gene, ev in zip(e["node"].values, e["gene"].values, e["ev"].values):
            d = m.setdefault(node, {})
            if ev > d.get(gene, -1.0):
                d[gene] = ev
        return m
    n2ge = {t: node_geneev(e) for t, e in edge.items()}

    # Per axis: aggregate gene->max evidence over matched nodes (phenotype primary; disease fallback
    # only if <MIN_GENES), then RANK by OpenTargets evidence and keep top MODULE_TARGET -> a specific,
    # high-confidence core. Ranking (not a hard threshold) keeps small axes alive AND truncates broad ones.
    MODULE_TARGET = 250; MIN_GENES = 8
    def collect(t, rx):
        g = {}
        for nid, nm in names[t].items():
            if nm and rx.search(nm):
                for gene, ev in n2ge[t].get(nid, {}).items():
                    if ev > g.get(gene, -1.0):
                        g[gene] = ev
        return g
    rows = []
    print(f"\n{'axis':24} {'#genes':>7} {'src':>6}  note")
    for axis, terms in TERMS.items():
        rx = re.compile("|".join(re.escape(t) for t in terms))
        g = collect("phenotype", rx); src = "HPO"
        if len(g) < MIN_GENES:
            for gene, ev in collect("disease", rx).items():
                if ev > g.get(gene, -1.0):
                    g[gene] = ev
            src = "HPO+DOID"
        top = sorted(g.items(), key=lambda kv: -kv[1])[:MODULE_TARGET]
        ok = len(top) >= MIN_GENES
        for gene, ev in top:
            rows.append((axis, gene, ok))
        print(f"{axis:24} {len(top):>7} {src:>6}  {'' if ok else '<-- TINY/EMPTY'}")

    df = pd.DataFrame(rows, columns=["ade_axis", "gene_id", "specific"]).drop_duplicates()
    df.to_parquet(OUT, index=False)
    spec = df[df["specific"]].groupby("ade_axis").size()
    print(f"\n[ade_modules] {df['ade_axis'].nunique()} axes, {len(df)} (axis,gene) rows -> {OUT}")
    print(f"[ade_modules] USABLE modules (>= {MIN_GENES} genes, capped {MODULE_TARGET}): {len(spec)}/{len(TERMS)} axes")
    print(f"[ade_modules]   usable: {sorted(spec.index)}")
    print(f"[ade_modules]   tiny/empty: {sorted(set(TERMS)-set(spec.index))}")

if __name__ == "__main__":
    main()
