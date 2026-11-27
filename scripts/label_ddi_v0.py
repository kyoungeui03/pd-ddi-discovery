"""
label_ddi_v0.py — turn OptimusKG drug_drug.interaction_description (DrugBank text)
into structured training labels:  (mechanism)  +  (specific ADE axis).

OptimusKG drug_drug edges carry NO explicit ADE column; the signal lives in the
templated DrugBank text. DrugBank uses a small set of sentence templates, so a
rule-based parser recovers mechanism + specific ADE at scale (no LLM needed for v0).

Output: optimuskg/derived/ddi_labeled.parquet  (one row per edge, + parsed fields)
Run:    python scripts/label_ddi_v0.py
"""
from __future__ import annotations
import re, duckdb, pandas as pd
from pathlib import Path

HOME = Path(__file__).resolve().parent.parent
EDGES = HOME / "optimuskg/edges/drug_drug.parquet"
OUT_DIR = HOME / "optimuskg/derived"
OUT_DIR.mkdir(exist_ok=True)
OUT = OUT_DIR / "ddi_labeled.parquet"
ONSIDES = OUT_DIR / "onsides_drug_axis.parquet"   # single-drug ADE oracle (precompute_onsides.py)

# ---------------------------------------------------------------- mechanism
# applied top-down; first match wins
def classify_mechanism(t: str) -> str:
    tl = t.lower()
    if "metabolism" in tl:
        return "PK_metabolism"
    if ("serum concentration" in tl or "serum level" in tl
            or "excretion rate" in tl or "absorption" in tl):
        return "PK_disposition"
    if "therapeutic efficacy" in tl:
        return "EFFICACY"
    if "risk or severity of adverse effects" in tl:
        return "GENERIC"          # PD but unspecified ADE
    if "risk or severity of" in tl:
        return "PD_specific"      # PD with a named ADE
    if "activities of" in tl:
        return "PD_activities"    # e.g. "increase the CNS depressant activities of"
    return "OTHER"

# ---------------------------------------------------------------- specific ADE axis
# ordered (specific before broad); matched against full text, lower-cased
ADE_AXES = [
    ("QTc",                  r"qtc|qt prolong|qt-interval|qt interval"),
    ("serotonin_syndrome",   r"serotonin syndrome|serotonergic"),
    ("rhabdomyolysis",       r"rhabdomyolysis|myopath"),
    ("bleeding",             r"bleed|h[ae]morrhage|antiplatelet|anticoagul"),
    ("hyperkalemia",         r"hyperkal"),
    ("hypoglycemia",         r"hypoglyc"),
    ("hyperglycemia",        r"hyperglyc"),
    ("nephrotoxicity",       r"nephrotox|renal failure|renal impair|acute kidney|kidney injur"),
    ("hepatotoxicity",       r"hepatotox|liver (?:injur|damage|failure)|liver enzyme"),
    ("myelosuppression",     r"neutropenia|myelosuppress|leukopenia|agranulocyt|thrombocytopenia|pancytopenia"),
    ("respiratory_depression", r"respiratory depress"),
    ("CNS_depression",       r"cns depress|central nervous system depress|sedat|somnolen"),
    ("hypertension",         r"hypertension"),
    ("hypotension",          r"hypotensi"),
    ("arrhythmia",           r"arrhythmia|tachycardia|bradycardia|torsade"),
    ("hyperthermia",         r"hyperthermia|neuroleptic malignant"),
    ("seizure",              r"seizure|convuls|lower(?:ing)? .*seizure threshold"),
    ("hyponatremia",        r"hyponatr"),
    ("methemoglobinemia",    r"methemoglobin|methaemoglobin"),
    ("constipation",         r"constipation"),
    # audit-r6 C2: bare `edema` substring-matched `angioedema` (1,718 pairs, ~47% of this axis) — a
    # bradykinin/allergic mechanism wrongly labeled as hemodynamic fluid retention. `\bo?edema` requires
    # a word boundary, so standalone edema/oedema (peripheral, generalized) still match but angioedema/
    # lymphedema/papilledema (no internal word boundary) do not.
    ("fluid_retention",      r"fluid retention|\bo?edema"),
    # --- v0.1 extensions (recover top unmapped PD_specific phrases) ---
    ("gi_irritation",        r"gastrointestinal irritation|gastrointestinal ulcer|gi (?:irritation|ulcer)|ulceration"),
    ("hypokalemia",          r"hypokal"),
    ("hypercalcemia",        r"hypercalc"),
    ("hypocalcemia",         r"hypocalc"),
    ("thrombosis",           r"thrombosis|thromboembolism|thrombotic"),
    ("tendinopathy",         r"tendinopath|tendon"),
    ("neuromuscular_blockade", r"neuromuscular block"),
    ("extrapyramidal",       r"extrapyramidal"),
    ("peripheral_neuropathy", r"peripheral neuropath|neuropath"),
    ("urinary_retention",    r"urinary retention"),
    ("cardiotoxicity",       r"cardiotox"),
    ("electrolyte_imbalance", r"electrolyte imbalance"),
    ("infection",            r"\binfection\b|immunosuppress"),
]
# DELIBERATELY THE RAW PATTERNS, NOT precompute_onsides._MERGED. Those two now differ and the
# difference is intentional -- do not "fix" it by pointing this at _MERGED.
#
# The 2026-08-17 audit found r"...h[ae]morrhage..." in `bleeding` above: a character class matches
# ONE character, so British "haemorrhage" never matched. MedDRA is British, so SIDER's whole
# bleeding vocabulary vanished (81 -> 663 drugs once fixed) and aspirin/warfarin/heparin carried no
# bleeding axis. precompute_onsides overlays _SYNONYMS to repair that for the SIDER/OnSIDES
# single-drug profiles.
#
# THIS module labels DRUGBANK interaction prose, and it was MEASURED not to be affected:
#     "haemorrhage" in DrugBank descriptions ..... 0 of 1,345,376
#     "hemorrhage" ................................ 14,000   (already matched)
#     applying the repaired patterns changes ...... 0.854% of a 200k sample, +93 (row, axis) cells
# DrugBank curators write American English, so the spelling trap never fired here.
#
# Changing ADE_AXES would rewrite ddi_labeled.parquet -> change the training positives -> invalidate
# the trained checkpoint and require a full retrain. Days of GPU for 93 cells is not a trade worth
# making, so the raw patterns stay and the divergence is recorded here instead of discovered later.
ADE_PATTERNS = [(name, re.compile(rx)) for name, rx in ADE_AXES]

# ---------------------------------------------------------------- axis canonicalisation (34 -> 16)
# The 34 patterns above stay as the DETECTION vocabulary (each one is separately audited against the
# raw text). What the pipeline TRAINS and RANKS on is the reduced 17-axis vocabulary below. Keeping
# the two apart means the reduction is one reviewable block rather than 34 edited regexes, and the
# raw detection can always be recovered by re-running with canon_axes() disabled.
#
# Every entry is justified by a MEASUREMENT on optimuskg/derived/ddi_labeled.parquet (345,789
# plausibility-filtered positive (row,axis) cells) — see the four criteria:
#   C1 power        : plausible n >= ~1,500 (two axes were observed with an all-zero decoder row)
#   C2 mechanism    : has a CE gene module (no module -> gate 3 can never be evaluated)
#   C3 distinctness : label co-occurrence < 70% into one other axis AND module Jaccard < 0.5
#   C4 ascertainment: measurable in structured EHR (each axis costs one phenotype algorithm at VUMC)
AXIS_MERGE = {
    # 78.0% of respiratory_depression co-occurs with CNS_depression+hypotension (C3). The severity is
    # kept in the name; CNS_depression's gene module already includes "respiratory depression".
    "respiratory_depression": "CNS_depression",
    # serotonin syndrome and NMS are the same toxic-hyperthermia presentation; the hyperthermia regex
    # already carries "neuroleptic malignant". n=121 alone (C1).
    "hyperthermia": "serotonin_syndrome",
    # cardiac and skeletal muscle injury share their gene module almost exactly: Jaccard 0.845, the
    # highest of all 595 axis pairs (C3). cardiotoxicity alone is n=383 (C1).
    "cardiotoxicity": "myotoxicity",
    "rhabdomyolysis": "myotoxicity",
    # electrolyte_imbalance is the SUPERSET concept (869 rows, never co-labelled with a specific
    # electrolyte -> it is the bucket used when the text names no ion), and hypocalcemia is 88.6%
    # nephrotoxicity-dependent with module Jaccard 0.572 against it (C3). hyperkalemia is deliberately
    # NOT merged: n=23,534, its own 132-gene module, and it is the single most important PD-DDI
    # electrolyte outcome (ACEi/ARB + K-sparing diuretic + NSAID).
    "electrolyte_imbalance": "electrolyte_disturbance",
    "hypokalemia": "electrolyte_disturbance",
    "hyponatremia": "electrolyte_disturbance",
    "hypocalcemia": "electrolyte_disturbance",
    "hypercalcemia": "electrolyte_disturbance",
}
AXIS_DROP = frozenset({
    "infection",               # C2 no module + 35% of its rows carry no "infection" word at all: they
                               # match `immunosuppress` ("may increase the immunosuppressive activities
                               # of"), which transcribes a MECHANISM as an OUTCOME — the only axis in
                               # the set that does so, so it is inconsistent rather than merely noisy.
    "neuromuscular_blockade",  # C4 not ascertainable without anaesthesia records
    "fluid_retention",         # C4 oedema is poorly coded in structured EHR
    "tendinopathy",            # C4 passes, but the drug space is essentially fluoroquinolone+steroid
                               # -> no room for a NOVEL pair, which is this project's whole output
    "extrapyramidal",          # C1 (859) + the known label-quality case (anticholinergic-side EPS is
                               # the canonical OnSIDES-contradicted example)
    "constipation",            # C1 + C2
    "seizure",                 # C1 (391)
    "methemoglobinemia",       # C1 + C2
    "urinary_retention",       # C1 + C2
    "peripheral_neuropathy",   # C1 + C2, and the axis whose decoder row was measured at exactly 0
    # hepatotoxicity (n=542) was initially kept despite failing the power criterion, on the argument
    # that DILI matters clinically and that the per-axis gate should make the call on measured
    # performance rather than on a row count. The measurements then made the call: at 5% of positives
    # its held-out fold holds ~27 rows -- below the MIN_CALIBRATION floor Layer 3 needs, AND too few
    # for the paired bootstrap to return a q at all, so under the q-only gate it can never pass and
    # under Layer 3 it can never be calibrated. Carrying an axis the pipeline is structurally unable
    # to emit from only inflates the BH family and the per-axis E1 inference cost. Dropped.
    "hepatotoxicity",
})
FINAL_AXES = sorted({AXIS_MERGE.get(n, n) for n, _ in ADE_AXES} - AXIS_DROP)


def canon_axes(names) -> list[str]:
    """Detection names -> the 16-axis training/ranking vocabulary. Order-preserving, deduped.

    MUST be applied identically everywhere a detection name is produced, or the vocabularies
    silently diverge: the OnSIDES oracle (precompute_onsides) supplies the per-drug axis sets that
    ade_axis_plausible is computed against, and SIDER (build_sider_axis) supplies the neither-alone
    filter. A name that is merged here but not there would compare 'myotoxicity' against
    'rhabdomyolysis' and never match.
    """
    out = [AXIS_MERGE.get(n, n) for n in names if n not in AXIS_DROP]
    return list(dict.fromkeys(out))


assert len(FINAL_AXES) == 16, f"expected 16 canonical axes, got {len(FINAL_AXES)}: {FINAL_AXES}"

# "<A> may decrease the <adjective> activities of <B>" -> the named effect is LOST, not caused.
# Bounded gap so it cannot span across sentences into an unrelated increase-direction clause.
_LOST_ACTIVITY = re.compile(r"decrease the [^.]{0,60}?activit(?:y|ies)")

def extract_ade_axes(t: str) -> str:
    tl = t.lower()
    # DIRECTION gate (audit-r6 M1): the DrugBank template says the risk/severity "can be increased"
    # (a real ADE) or "can be decreased" (a PROTECTIVE interaction). Only the increased direction is a
    # causal ADE; labeling a protective pair as CAUSING the ADE injects sign-flipped positives on
    # exactly the axes (QTc, bleeding, ...) the model is meant to rank. ("lower" is NOT protective — e.g.
    # "lower the seizure threshold" INCREASES risk — so we gate only on the explicit "can be decreased".)
    if "can be decreased" in tl and "can be increased" not in tl:
        return ""
    # DIRECTION gate 2 (audit-r7): the OTHER protective template family, "<A> may decrease the
    # <adjective> activities of <B>" — reduced pharmacologic ACTIVITY, i.e. loss of effect. The axis
    # keyword in that sentence names the effect being LOST, so transcribing it as an ADE is a SIGN
    # FLIP: "may decrease the sedative activities" -> CNS_depression (a stimulant scored as sedating),
    # "may decrease the anticoagulant activities" -> bleeding (loss of anticoagulation risks
    # THROMBOSIS, the opposite axis), likewise hypoglycemic/cardiotoxic/neuromuscular-blocking.
    # We VOID the axis rather than invent the opposite one: the true ADE of a lost effect is not
    # recoverable from the template, and fabricating it would be a second, harder-to-audit error.
    # Verified on the full parquet: this pattern matches 10,707/10,707 axis-carrying "decrease" rows
    # (every one protective-direction) and 0 increase-direction rows.
    if _LOST_ACTIVITY.search(tl):
        return ""
    hits = [name for name, pat in ADE_PATTERNS if pat.search(tl)]
    return "|".join(canon_axes(hits))  # 34 detection names -> 17 canonical axes, deduped

# capture the raw ADE phrase after "risk or severity of ... can be"
_RISK = re.compile(r"risk or severity of (.+?) can be", re.IGNORECASE)
def extract_ade_raw(t: str) -> str:
    m = _RISK.search(t)
    return m.group(1).strip() if m else ""

# ---------------------------------------------------------------- plausibility (single-drug oracle)
# ROOT CAUSE of implausible pair labels (e.g. two anticholinergics -> "extrapyramidal"): DrugBank
# auto-propagates ONE ingredient's monograph ADE across EVERY co-prescribed partner, non-directionally.
# The parser faithfully transcribes that, so the partner endpoint (an anticholinergic, which TREATS EPS)
# inherits the axis. We do NOT delete labels (OnSIDES coverage is modern-label-biased -> deletion would
# wrongly drop legitimate old-drug/phenothiazine rows). Instead we emit a 3-valued confidence flag that
# the trainer can respect, keeping the raw ade_axis intact.
def load_onsides_oracle(con) -> tuple[dict, set]:
    """Return (axes_of: drug_id -> set(axes it independently carries), labeled: set of FDA-labeled
    drug_ids). Only covered==True drugs count as 'labeled' (a parsed FDA single-drug ADE profile)."""
    if not ONSIDES.exists():
        return {}, set()
    o = con.execute(
        f"SELECT drug_id, covered, axes FROM read_parquet('{ONSIDES.as_posix()}')").fetch_df()
    axes_of, labeled = {}, set()
    for did, cov, ax in zip(o["drug_id"].astype(str), o["covered"], o["axes"].fillna("")):
        if bool(cov):
            labeled.add(did)
            axes_of[did] = {a for a in str(ax).split("|") if a}
    return axes_of, labeled

def classify_pair_axes(src: str, dst: str, ade_axis: str,
                       axes_of: dict, labeled: set) -> tuple[str, str, str]:
    """For one pair's pipe-joined ade_axis, return (supported, plausible, confidence) using the single-
    drug oracle. Per axis: 'supported' if >=1 endpoint independently carries it; 'contradicted' if BOTH
    endpoints are FDA-labeled yet NEITHER carries it (implausible — the backwards case); 'unlabeled' if
    >=1 endpoint has no parsed label (coverage gap, cannot judge).
      - supported  = the 'supported' axes only (strict/high-precision view, for analysis).
      - plausible  = axes that are NOT 'contradicted' (supported + unlabeled) — this is the TRAINING
                     subset: drop only the demonstrably-backwards labels, KEEP coverage-gap labels so we
                     do not re-introduce the modern-label bias (old drugs/phenothiazines have no parsed
                     single-drug label -> 'unlabeled', which must be kept, not deleted).
    Order mirrors ade_axis in each string."""
    if not ade_axis:
        return "", "", ""
    a_src, a_dst = axes_of.get(src, set()), axes_of.get(dst, set())
    both_labeled = (src in labeled) and (dst in labeled)
    sup, plaus, conf = [], [], []
    for ax in ade_axis.split("|"):
        if ax in a_src or ax in a_dst:
            sup.append(ax); plaus.append(ax); conf.append("supported")
        elif both_labeled:
            conf.append("contradicted")            # demonstrably backwards -> dropped from `plausible`
        else:
            plaus.append(ax); conf.append("unlabeled")   # coverage gap -> KEEP in `plausible`
    return "|".join(sup), "|".join(plaus), "|".join(conf)

# ---------------------------------------------------------------- run
def main():
    con = duckdb.connect()
    con.execute("PRAGMA threads=8")
    print("reading edges …")
    df = con.execute(f"""
        select
          "from" as src, "to" as dst,
          relation,
          undirected,
          properties.interaction_description as descr
        from read_parquet('{EDGES.as_posix()}')
    """).fetch_df()
    n = len(df)
    print(f"  {n:,} edges")

    df["descr"] = df["descr"].fillna("")
    has = df["descr"].str.len() > 0
    print(f"  description populated: {has.sum():,} ({has.mean():.1%})")

    df["mechanism"] = df["descr"].map(classify_mechanism)
    df["ade_raw"]   = df["descr"].map(extract_ade_raw)
    df["ade_axis"]  = df["descr"].map(extract_ade_axes)
    df["is_PD"]     = df["mechanism"].isin(["PD_specific", "PD_activities"])
    df["has_specific_ade"] = df["ade_axis"].str.len() > 0

    # plausibility flag vs the single-drug OnSIDES oracle — keeps raw ade_axis untouched, adds two cols
    axes_of, labeled = load_onsides_oracle(con)
    if axes_of:
        sc = [classify_pair_axes(s, d, ax, axes_of, labeled)
              for s, d, ax in zip(df["src"].astype(str), df["dst"].astype(str), df["ade_axis"])]
        df["ade_axis_supported"]  = [x[0] for x in sc]   # strict view (analysis)
        df["ade_axis_plausible"]  = [x[1] for x in sc]   # TRAINING subset: raw minus 'contradicted'
        df["ade_axis_confidence"] = [x[2] for x in sc]
        print(f"  onsides oracle: {len(labeled):,} FDA-labeled drugs (plausibility columns emitted)")
    else:
        # oracle absent -> DO NOT emit ade_axis_plausible: stage0 keys on its existence and must fall
        # back to raw ade_axis (a '_nocontra' run then loudly reports the column is missing) rather than
        # silently running unfiltered while claiming to be filtered.
        print("  onsides oracle MISSING -> ade_axis_plausible NOT emitted (run precompute_onsides.py "
              "first to enable the plausibility gate)")
        df["ade_axis_supported"]  = ""
        df["ade_axis_confidence"] = ""

    df.to_parquet(OUT, index=False)
    print(f"\nwrote {OUT}  ({n:,} rows)")

    # ---- report
    print("\n=== mechanism distribution ===")
    mc = df["mechanism"].value_counts()
    for k, v in mc.items():
        print(f"  {k:16s} {v:>10,}  {v/n:6.1%}")

    pd_specific = df[df["mechanism"] == "PD_specific"]
    print(f"\n=== PD_specific edges with a mapped ADE axis: "
          f"{(pd_specific['ade_axis'].str.len()>0).sum():,} / {len(pd_specific):,} ===")

    print("\n=== top ADE axes among PD_specific (single-axis rows) ===")
    single = pd_specific[pd_specific["ade_axis"].str.len() > 0]
    ax = single["ade_axis"].str.split("|").explode().value_counts().head(25)
    for k, v in ax.items():
        print(f"  {k:22s} {v:>9,}")

    # unmapped PD_specific ADE phrases (to grow the axis map later)
    unmapped = pd_specific[(pd_specific["ade_axis"].str.len() == 0)
                           & (pd_specific["ade_raw"].str.len() > 0)]
    print(f"\n=== top UNMAPPED PD_specific ADE phrases ({len(unmapped):,}) — extend ADE_AXES ===")
    for k, v in unmapped["ade_raw"].str.lower().value_counts().head(20).items():
        print(f"  {v:>8,}  {k}")

    # ---- plausibility report (per-axis supported / contradicted / unlabeled vs single-drug oracle)
    labeled_rows = df[df["ade_axis"].str.len() > 0]
    if labeled_rows["ade_axis_confidence"].str.len().sum() > 0:
        tags = labeled_rows["ade_axis_confidence"].str.split("|").explode()
        print("\n=== pair-ADE plausibility (per-axis tag, all axis occurrences) vs OnSIDES oracle ===")
        for k, v in tags.value_counts().items():
            print(f"  {k:14s} {v:>10,}")
        contr = labeled_rows[labeled_rows["ade_axis_confidence"].str.contains("contradicted")]
        print(f"\n=== sample CONTRADICTED pairs (both FDA-labeled, NEITHER carries the axis) — "
              f"{len(contr):,} rows ===")
        for _, r in contr.head(10).iterrows():
            print(f"  {r['src']} + {r['dst']} -> [{r['ade_axis']}]  conf=[{r['ade_axis_confidence']}]")

if __name__ == "__main__":
    main()
