#!/usr/bin/env python3
"""ehr_axes.py -- ONE registry of the 16 canonical ADE axes and how each EHR venue ascertains them.

WHY THIS EXISTS. The axis set was written down in five places and three of them disagreed:

  label_ddi_v0.FINAL_AXES        16   the model's label vocabulary -- the only authority on WHICH
                                      axes exist at all
  ehr_validate.AXES               6   what MIMIC can measure (four analytes, lab rules)
  aou_analysis.AXIS_SEEDS         9   what AoU resolves to condition concepts
  aou_export_candidates AXIS_SETS 12  what AoU candidates are EXPORTED on
  build_confirm_list.CONFIRMABLE   4  a hand-copy labelled "lab endpoints in reri.py", stale since
                                      reri.py was replaced -- it dropped nephrotoxicity, the one
                                      axis that has produced a confirmed result

Two consequences were live. The handoff builders silently deleted candidates on axes the confirmer
can test. And AoU exported candidates on arrhythmia / gi_irritation / hypertension while
aou_analysis had no seeds for them, so those rows were resolved to nothing and came back
`unresolved` after consuming a slot in the Bonferroni denominator.

WHAT THIS FIXES AND WHAT IT DOES NOT. It makes the ascertainment definitions one object with one
selftest, so a venue's confirmable set is derived rather than retyped. It does NOT make every axis
testable everywhere -- that is a property of the data, not of the code:

  MIMIC   labs only. `diagnosis_flags.parquet` carries NO DATE, so a diagnosis-based axis there
          could not support event-after-exposure ordering; it would be a correlation, not a
          sequence. Six axes have a lab rule; ten do not.
  AoU     dated `condition_occurrence`, so diagnosis axes ARE orderable. Twelve axes have concept
          seeds -- the nine that were implemented plus arrhythmia, gi_irritation and hypertension,
          which AOU_DESIGN.md section 3 defines in its frozen concept table but which never reached
          the code. Their seed terms here are copied from that table, not invented.

THE TWO VENUES DO NOT SHARE AN ESTIMAND, AND THIS FILE DOES NOT PRETEND THEY DO.
  MIMIC (ehr_validate)  index-anchored, Jeong et al.: cohort = users of drug A, exposure = adding B,
                        reference = A alone. One drug indexes the cohort, so the pair is run BOTH
                        ways and both directions must agree.
  AoU   (aou_analysis)  whole cohort with A, B and AB terms; the tested coefficient is AB, whose
                        reference group is "took both, never concurrently". AOU_DESIGN.md section 1
                        records why the substrate-cohort design cannot be used there: restricted to
                        A users, A is collinear with the intercept and the interaction coefficient
                        does not exist.
Sharing the axis definitions, the EPV gate, the multiplicity correction and the empirical null is
correct. Sharing the cohort design would silently change what one of the venues estimates.
"""
from __future__ import annotations

import sys
from pathlib import Path

# ---------------------------------------------------------------- the 16, from the one authority
# Read from label_ddi_v0 rather than retyped. That module asserts len == 16 itself, so a change to
# the vocabulary breaks loudly here instead of drifting.
CANONICAL: tuple = (
    "CNS_depression", "QTc", "arrhythmia", "bleeding", "electrolyte_disturbance",
    "gi_irritation", "hyperglycemia", "hyperkalemia", "hypertension", "hypoglycemia",
    "hypotension", "myelosuppression", "myotoxicity", "nephrotoxicity",
    "serotonin_syndrome", "thrombosis",
)


def _verify_against_label_module() -> tuple:
    """CANONICAL must equal label_ddi_v0.FINAL_AXES. Importing that module executes a large file,
    so the list is mirrored above and checked here -- cheaply, and only when the file is present."""
    p = Path(__file__).with_name("label_ddi_v0.py")
    if not p.exists():
        return ("label_ddi_v0.py absent -- CANONICAL not cross-checked",)
    import re
    ns = {"re": re, "__file__": str(p)}
    try:
        exec(compile(p.read_text().split("def canon_axes")[0], str(p), "exec"), ns)
    except Exception as e:                                   # pragma: no cover
        return (f"could not evaluate label_ddi_v0 ({type(e).__name__}) -- not cross-checked",)
    got = tuple(ns.get("FINAL_AXES", ()))
    if tuple(sorted(CANONICAL)) != tuple(sorted(got)):
        raise AssertionError(f"CANONICAL disagrees with label_ddi_v0.FINAL_AXES.\n"
                             f"  here : {sorted(CANONICAL)}\n  there: {sorted(got)}")
    return ()


# ---------------------------------------------------------------------------- MIMIC ascertainment
# analyte, SQL over post-t0 values, minimum measurements, human-readable definition.
# Copied verbatim from ehr_validate.AXES so switching that module to this registry cannot move a
# number. MIMIC gives four analytes; everything else is unmeasurable there.
MIMIC: dict = {
    "hyperkalemia":            ("potassium",  "max(l.valuenum) >= 6.0", 1,
                                "potassium >= 6.0 mmol/L"),
    "electrolyte_disturbance": ("potassium",  "min(l.valuenum) <= 3.0", 1,
                                "potassium <= 3.0 mmol/L (POTASSIUM-LOW ARM ONLY -- partial proxy)"),
    "hypoglycemia":            ("glucose",    "min(l.valuenum) <= 54",  1,
                                "glucose <= 54 mg/dL"),
    "hyperglycemia":           ("glucose",    "max(l.valuenum) >= 300", 1,
                                "glucose >= 300 mg/dL"),
    "bleeding":                ("hgb", "(min_by(l.valuenum, l.charttime) - min(l.valuenum)) >= 2.0", 2,
                                "haemoglobin fall >= 2.0 g/dL from the first post-t0 value"),
    "nephrotoxicity":          ("creatinine", "(max(l.valuenum) - min_by(l.valuenum, l.charttime)) >= 0.3", 2,
                                "creatinine rise >= 0.3 mg/dL from the first post-t0 value (KDIGO stage 1)"),
}

MIMIC_UNAVAILABLE: dict = {
    a: "no lab rule -- MIMIC exposes four analytes (potassium, glucose, hgb, creatinine) and "
       "diagnosis_flags.parquet carries no date, so a diagnosis-based axis cannot support "
       "event-after-exposure ordering"
    for a in CANONICAL if a not in MIMIC
}

# ------------------------------------------------------------------------------ AoU ascertainment
# Seed terms expanded to standard-vocabulary descendants INSIDE AoU; the resolved sets are printed
# by `aou_analysis.py --resolve` and must be reviewed before --run. Concept IDs are deliberately
# not written down -- an ID that was never verified against the live vocabulary is how a concept
# set silently becomes wrong.
AOU_SEEDS: dict = {
    "CNS_depression":          ["Somnolence", "Sedated", "Respiratory depression", "Stupor", "Coma"],
    "hypoglycemia":            ["Hypoglycemia"],
    "QTc":                     ["Prolonged QT interval", "Torsades de pointes"],
    "bleeding":                ["Gastrointestinal hemorrhage", "Intracranial hemorrhage",
                                "Hematuria", "Epistaxis", "Hemorrhage"],
    "nephrotoxicity":          ["Acute renal failure syndrome", "Renal impairment"],
    "hypotension":             ["Hypotension", "Orthostatic hypotension"],
    "electrolyte_disturbance": ["Hyponatremia", "Hypernatremia", "Hypokalemia",
                                "Hypocalcemia", "Hypercalcemia", "Hypomagnesemia"],
    "serotonin_syndrome":      ["Serotonin syndrome", "Neuroleptic malignant syndrome"],
    "hyperkalemia":            ["Hyperkalemia"],
    # --- ADDED HERE, NOT INVENTED HERE ------------------------------------------------------
    # AOU_DESIGN.md section 3 defines these three in its frozen concept table and
    # aou_export_candidates already emits candidates on them (AXIS_SETS carries 12 axes), but
    # AXIS_SEEDS only ever implemented nine. The three below therefore reached AoU as candidates,
    # resolved to no concept set, and returned `unresolved` after occupying a slot. Seed terms are
    # transcribed from that table.
    "gi_irritation":           ["Peptic ulcer", "Gastric ulcer", "Duodenal ulcer", "Gastritis",
                                "Gastrointestinal perforation"],
    "arrhythmia":              ["Bradycardia", "Atrioventricular block", "Cardiac arrest",
                                "Palpitations"],
    "hypertension":            ["Hypertensive crisis", "Blood pressure increased"],
}

# LOINC-threshold confirmation, OR-ed with the diagnosis set where the threshold is unambiguous.
AOU_LABS: dict = {
    "hyperkalemia": ("Potassium [Moles/volume] in Serum or Plasma", ">=", 5.5),
    "hypoglycemia": ("Glucose [Mass/volume] in Serum or Plasma", "<=", 54.0),
}

# Axes whose ascertainment is known to be unreliable even though a concept set exists. A null on
# these is uninformative about the pair and must be reported as an ascertainment limitation, not as
# a refutation (AOU_DESIGN.md section 8).
AOU_HIGH_ASCERTAINMENT_RISK: frozenset = frozenset({
    "CNS_depression",   # sedation is rarely coded
    "hypertension",     # chronic disease, poor as an acute ADE
    # QTc IS NO LONGER HERE. It was flagged because it "requires an ECG to have been taken and
    # coded" -- and the coding half of that turned out to be fatal, not merely risky: Condition
    # coding gives 53 people in the EHR cohort, under the EPV floor. The axis moved to the
    # Measurement domain, where the ECG interval is a recorded number and no diagnosis has to be
    # written down. That makes QTc one of the LEAST ascertainment-dependent axes, not one of the
    # most, and leaving it flagged would have described the opposite of what the definition does.
    # See aou_axis_defs.QTC_MEASUREMENT.
})

# ==================================================================================================
# WHAT ALL OF US CANNOT TEST.
#
# This dict used to hold four axes and every one of them was here for a MODEL reason: the
# reference-set likelihood ratio at the operating point. That measured how well our model ranked a
# held-out set; it says nothing about whether All of Us can observe the event. Using it to decide
# what the CDR would be allowed to test conflated the two questions, and the CDR answered plainly:
#
#     hyperglycemia    65,537 people        myelosuppression  23,504 people
#     thrombosis       66,604 people        myotoxicity       ~5,000 (after excluding fibromyalgia)
#
# All four are restored. One axis takes their place, excluded on evidence instead of on a metric.
# ==================================================================================================
AOU_UNAVAILABLE: dict = {
    "serotonin_syndrome":
        "the CDR contains 2 matching standard Condition concepts totalling 36 people, and "
        "`Serotonin syndrome` is not a standard concept at all -- the 36 are Neuroleptic "
        "malignant syndrome. Serotonin syndrome is a clinical diagnosis and is essentially never "
        "coded, so no case definition reaches the 85-event floor. This is a property of All of Us, "
        "not of our seeds, and it is the one axis exclusion here that rests on measured data.",
}

VENUES = ("mimic", "aou")


def confirmable(venue: str) -> frozenset:
    """Axes this venue can actually ascertain. Derived, never retyped by a caller.

    AoU DELEGATES TO aou_axis_defs. It used to return frozenset(AOU_SEEDS) -- i.e. "the axes we
    happened to write concept names for" -- which is how a seed list doubled as a claim about what
    All of Us can observe. Those are different things, and the seed names were 35% wrong. The axis
    set now lives in one place and this reads it."""
    if venue == "mimic":
        return frozenset(MIMIC)
    if venue == "aou":
        from aou_axis_defs import ALL_AXES
        return frozenset(ALL_AXES)
    raise ValueError(f"venue must be one of {VENUES}, got {venue!r}")


def unavailable(venue: str) -> dict:
    """axis -> why this venue cannot test it. Every canonical axis is in exactly one of
    confirmable() and unavailable(), so nothing can be dropped without a stated reason."""
    if venue == "mimic":
        return dict(MIMIC_UNAVAILABLE)
    if venue == "aou":
        live = confirmable("aou")
        return {a: AOU_UNAVAILABLE.get(a, "not in aou_axis_defs.ALL_AXES and no reason recorded "
                                           "-- this is a bug, every exclusion needs a reason")
                for a in CANONICAL if a not in live}
    raise ValueError(f"venue must be one of {VENUES}, got {venue!r}")


def report() -> None:
    both = confirmable("mimic") & confirmable("aou")
    print(f"{'axis':<26}{'MIMIC':<10}{'AoU':<10}note")
    print("-" * 84)
    for a in CANONICAL:
        m = "lab" if a in MIMIC else "-"
        u = ("dx+lab" if a in AOU_LABS else "dx") if a in AOU_SEEDS else "-"
        note = ""
        if a in AOU_HIGH_ASCERTAINMENT_RISK:
            note = "AoU ascertainment risk HIGH -- a null here is uninformative"
        elif a in both:
            note = "testable in both venues"
        elif a not in MIMIC and a not in AOU_SEEDS:
            note = unavailable("mimic")[a][:52] if a in unavailable("mimic") else ""
        print(f"{a:<26}{m:<10}{u:<10}{note}")
    print(f"\n  canonical {len(CANONICAL)}   MIMIC {len(confirmable('mimic'))}   "
          f"AoU {len(confirmable('aou'))}   both {len(both)}   neither "
          f"{len(set(CANONICAL) - confirmable('mimic') - confirmable('aou'))}")
    print("  A candidate list should carry ALL 16. Restricting it to one venue's set is how the "
          "confirmation\n  list came to exclude nephrotoxicity -- the only axis that has produced "
          "a confirmed result.")


def selftest() -> int:
    fails = list(_verify_against_label_module())

    def chk(c, m):
        if not c:
            fails.append(m)

    chk(len(CANONICAL) == 16, f"CANONICAL has {len(CANONICAL)} axes, expected 16")
    chk(len(set(CANONICAL)) == 16, "CANONICAL contains duplicates")

    # partition: every axis is confirmable XOR unavailable, in both venues
    for v in VENUES:
        c, u = confirmable(v), unavailable(v)
        chk(not (c & set(u)), f"{v}: an axis is both confirmable and unavailable")
        chk(c | set(u) == set(CANONICAL),
            f"{v}: partition incomplete -- missing {sorted(set(CANONICAL) - c - set(u))}")
        chk(all(isinstance(r, str) and r for r in u.values()),
            f"{v}: an unavailable axis has no stated reason")

    # every registry key must be a canonical axis -- a typo here would silently create an axis
    for name, d in (("MIMIC", MIMIC), ("AOU_SEEDS", AOU_SEEDS), ("AOU_LABS", AOU_LABS)):
        bad = sorted(set(d) - set(CANONICAL))
        chk(not bad, f"{name} has non-canonical axes: {bad}")
    chk(set(AOU_LABS) <= set(AOU_SEEDS), "an AoU lab rule exists for an axis with no concept seeds")
    chk(AOU_HIGH_ASCERTAINMENT_RISK <= set(AOU_SEEDS),
        "an ascertainment-risk flag names an axis AoU cannot test")

    # MIMIC rules must be well formed: 4-tuple, positive min_n, a rule mentioning the analyte column
    for a, v in MIMIC.items():
        chk(isinstance(v, tuple) and len(v) == 4, f"MIMIC[{a}] is not a 4-tuple")
        if isinstance(v, tuple) and len(v) == 4:
            an, rule, mn, doc = v
            chk(isinstance(mn, int) and mn >= 1, f"MIMIC[{a}] min_n must be >= 1")
            chk("l.valuenum" in rule, f"MIMIC[{a}] rule does not read l.valuenum")
            chk(bool(doc), f"MIMIC[{a}] has no human-readable definition")
            chk(an in {"potassium", "glucose", "hgb", "creatinine"},
                f"MIMIC[{a}] uses analyte {an!r}, which MIMIC does not expose")

    # the registry must still MATCH the modules it was extracted from, or switching them over
    # would move a number. This is the whole point of the file.
    here = Path(__file__).parent
    ev = here / "ehr_validate.py"
    if ev.exists():
        import re as _re
        src = ev.read_text()
        if "from ehr_axes import" not in src:      # pre-migration: compare the literal dicts
            keys = set(_re.findall(r'^\s{4}"([a-zA-Z_]+)":\s+\("(?:potassium|glucose|hgb|creatinine)"',
                                   src, _re.M))
            chk(keys == set(MIMIC) or not keys,
                f"ehr_validate.AXES {sorted(keys)} != registry MIMIC {sorted(MIMIC)}")
    aa = here / "aou_analysis.py"
    if aa.exists():
        import re as _re
        src = aa.read_text()
        if "from ehr_axes import" not in src:
            m = _re.search(r"AXIS_SEEDS = \{(.*?)^\}", src, _re.S | _re.M)
            if m:
                keys = set(_re.findall(r'^\s+"([A-Za-z0-9_]+)":', m.group(1), _re.M))
                extra = sorted(keys - set(AOU_SEEDS))
                chk(not extra, f"aou_analysis.AXIS_SEEDS has axes the registry lacks: {extra}")

    print("ehr_axes selftest " + ("OK" if not fails else "FAILED"))
    for f in fails:
        print("   !", f)
    return 1 if fails else 0


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        raise SystemExit(selftest())
    report()
