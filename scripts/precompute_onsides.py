"""
precompute_onsides.py — build a per-drug SINGLE-DRUG ADE profile from OnSIDES v3.1.1 for DIPULSE.

DIPULSE novelty criterion: a pair (A,B) is a candidate NOVEL interaction for ADE-axis k only if
NEITHER A nor B, ON ITS OWN, is documented to cause axis k. OnSIDES (FDA/EU/UK/JP label-derived,
confidence-thresholded on export) is the reliable single-drug ADE source.

Correctness points (from the adversarial review):
  * MONO-INGREDIENT ONLY — a fixed-dose combination label lists the ADEs of ALL its ingredients, so
    attributing a combo label's ADEs to each single ingredient would spuriously mark a drug as a
    single-drug "cause" and make DIPULSE over-drop valid novel pairs. We restrict the profile to
    products with exactly ONE ingredient.
  * `covered` = "the drug has ANY OnSIDES single-drug data" (independent of whether one of our 34
    axes fired). A documented drug that simply does not cause axis k must count as high-confidence
    evidence that it does NOT — so `covered` is computed from the full mono-ingredient name set, not
    from the axis map.
  * ADE-axis mapping is OnSIDES-specific (ONSIDES_AXES): the DDI labeler's regexes are tuned for a
    handful of templated DrugBank phrases and OVER-match the far larger/varied MedDRA PT-name space
    (e.g. bare `neuropath`/`infection`/`tachycardia`/`myopath`). We keep the SAME 34 axis NAMES (so
    they line up with the candidates' `ade_axis`) but tighten the offending patterns, and print a
    per-axis attribution rate so runaway axes are visible.

Output: optimuskg/derived/onsides_drug_axis.parquet  (drug_id, name, covered, axes[pipe-joined]).
Run: .venv/bin/python scripts/precompute_onsides.py
"""
from __future__ import annotations

import re
import sys
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

HOME = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HOME / "scripts"))
from label_ddi_v0 import ADE_AXES, canon_axes              # noqa: E402  34 detection (name, regex) + 34->17 map

ONS = HOME / "optimuskg" / "derived" / "onsides"
DRUG_PARQUET = HOME / "optimuskg" / "nodes" / "drug.parquet"
OUT = HOME / "optimuskg" / "derived" / "onsides_drug_axis.parquet"

# ---- OnSIDES-specific axis regexes: keep the 34 NAMES, tighten the ones that over-match MedDRA PTs.
_TIGHTEN = {
    # bare 'infection' hits every '<site> infection' PT -> require systemic/serious/immunosuppression
    "infection":             r"sepsis|septic|opportunistic infection|immunosuppress|neutropenic",
    # bare 'neuropath' hits optic/autonomic/diabetic neuropathy -> require peripheral / poly
    "peripheral_neuropathy": r"peripheral neuropath|polyneuropath",
    # 'myopath' also matches cardiomyopathy -> word-boundary myopathy + rhabdo
    "rhabdomyolysis":        r"rhabdomyolys|\bmyopathy\b",
    # 'tendon' matches 'tendon reflex' -> require an actual tendon disorder
    "tendinopathy":          r"tendinopath|tendon rupture|tendonitis|tendon disorder",
    # bare 'tachycardia' matches benign sinus tachycardia -> named/malignant arrhythmias
    "arrhythmia":            r"arrhythmia|torsade|ventricular (?:tachy|fibrill)|atrial fibrill|\bbradycardia\b|heart block",
    # 'edema' matches angio/ocular/cerebral edema -> peripheral/generalized or explicit fluid retention
    "fluid_retention":       r"fluid retention|peripheral o?edema|generali[sz]ed o?edema",
}
# ---- MEDDRA SYNONYM RECOVERY (audit 2026-08-17) --------------------------------------------------
# AUDIT FINDING. Run every SIDER PT term through this mapper and only 131 of 4,251 distinct terms
# (3.1%) match anything -- 9,672 drug-term cells out of 145,321. A term-by-term review found 398
# further terms, 15,466 cells, that plainly belong to one of the 16 final axes. The mapper was
# missing MORE than it caught.
#
# THE ROOT CAUSE IS ONE CHARACTER. `bleeding` reads r"...h[ae]morrhage..." -- a character class
# matches exactly ONE character, so it accepts "hemorrhage" and "hamorrhage" but NOT the British
# "haemorrhage" (h + a + e). MedDRA is British throughout, so SIDER's ENTIRE bleeding vocabulary
# fell through: Haemorrhage(384 drugs), Gastrointestinal haemorrhage(220), Rectal haemorrhage(139)
# and 123 more. That is why aspirin, warfarin and heparin carried no `bleeding` axis and their
# pairs were labelled `emergent` -- the sieve was not lenient, it was blind.
#
# WHAT IS ADDED BELOW is limited to terms a clinician would call a manifestation of that axis. It
# is NOT a general widening: the deliberate narrowings in _TIGHTEN stay exactly as they are (bare
# "Tachycardia"/"Palpitations" remain excluded from `arrhythmia` -- benign sinus tachycardia is not
# a drug arrhythmia, and that exclusion is documented above). Every entry here is a synonym of
# something the axis already claims to cover, not a new claim.
#
# DIRECTION OF THE ERROR. These terms feed the neither-alone sieve, so ADDING them makes the sieve
# STRICTER: more (pair, axis) cells become `additive` and are dropped. Missing them inflated the
# emergent count with pairs whose drugs are documented solo causes.
_SYNONYMS = {
    # British spelling + the standard bleeding manifestations. `ha?emorrh` covers haemorrhage,
    # hemorrhage, haemorrhagic, hemorrhagic in one token.
    "bleeding": (r"ha?emorrh|epistaxis|mela?ena|ha?ematemesis|ha?ematuria|ha?emoptysis|"
                 r"ha?ematoma|ecchymos|petechia|purpura|coagulopath"),
    # `ulceration` does not match the word "ulcer", so every named GI ulcer was missed. Site-
    # qualified only -- bare `ulcer` would take Skin/Mouth/Corneal ulcer, which are not this axis.
    "gi_irritation": (r"(?:peptic|gastric|duodenal|o?esophageal|gastrointestinal|stomach)\s+ulcer|"
                      r"gastritis|dyspepsia|epigastric|gastric erosion"),
    # magnesium and phosphate had no token at all; the axis already merges Na/K/Ca.
    "electrolyte_imbalance": r"hypo?magnesa?emia|hypermagnesa?emia|hypophosphata?emia|hyperphosphata?emia",
    # marrow failure as such, alongside the named cytopenias already present.
    "myelosuppression": r"aplastic ana?emia|bone marrow (?:failure|depression|suppression)",
    # output failure and retained nitrogen are the classic drug-nephrotoxicity presentations.
    # `nephropathy` is qualified -- bare it would take diabetic/IgA nephropathy.
    "nephrotoxicity": (r"oliguria|anuria|azota?emia|(?:toxic nephropathy|nephropathy toxic)|"
                       r"renal tubular necrosis|renal necrosis"),
    # embolism is the clinical presentation of the thrombus the axis is about.
    "thrombosis": r"embolis[mu]|thrombophlebitis",
    # syncope/presyncope are the symptomatic end of a hypotensive episode.
    "hypotension": r"syncope",
    # coma, not `coma` -- bare would match Glaucoma and Sarcoma (measured: 111 and 4 drugs).
    "CNS_depression": r"lethargy|stupor|\bcoma\b|obtundation",
}
# ---- OUTCOME-VOCABULARY ALIGNMENT (audit 2026-08-21) -------------------------------------------
# THE INVARIANT THIS ENFORCES, AND WHY ITS VIOLATION IS NOT A ROUNDING ERROR.
#
# Two rules in this project answer two different questions about the SAME axis:
#
#   aou_axis_defs.INCLUDE[k]   "did this patient have a k event?"      -> the OUTCOME
#   this module's pattern[k]   "is this drug a documented solo cause?" -> the NEITHER-ALONE SIEVE
#
# If the outcome rule is BROADER than the sieve on some term, the pipeline manufactures its own
# counter-example: drug A alone produces the event, the sieve does not know it, the pair is emitted
# as `emergent` ("neither drug causes this alone"), and then the event fires. The novelty claim is
# then refuted by our own outcome definition. So the sieve must be a SUPERSET of the outcome:
#
#       for every term t and axis k:   AoU_outcome(t) = k   =>   sieve(t) contains k
#
# The other direction is safe and is left alone: a sieve broader than the outcome only removes
# candidates (nephrotoxicity is the live example -- SIDER records bare `renal failure` for 456 drugs
# while the outcome requires ACUTE renal failure, and that asymmetry is conservative).
#
# MEASURED BEFORE THIS BLOCK EXISTED, over all 4,251 SIDER PT terms: the invariant failed on five
# axes in the dangerous direction --
#     hypotension       anaphylactic shock (851 drugs), shock (764)
#     arrhythmia        cardiac arrest (254), atrioventricular block (174)
#     CNS_depression    depressed level of consciousness (186), respiratory depression (98)
#     gi_irritation     oesophagitis (183), gastrointestinal perforation (30)
#     hypertension      blood pressure increased (158), hypertensive crisis (34)  -- intersection 0
# -- covering 2,584 pool rows of which 456 were labelled emergent.
#
# QTc is the same defect found separately and is fixed here too: `torsade de pointes` (95 drugs) was
# routed to `arrhythmia` ONLY, so azithromycin, fluconazole, fluphenazine, trifluoperazine,
# dofetilide, quinidine, droperidol and 35 others were not documented QTc causes. Torsade is the
# defining clinical manifestation of QT prolongation; it now fires BOTH axes, which is what it is.
#
# THE MEDDRA `Investigations` FAMILY. MedDRA states many drug effects as a laboratory value rather
# than as a diagnosis, and not one of those PTs was mapped: `Blood creatinine increased` (344),
# `Blood creatine phosphokinase increased` (113), `Blood potassium increased` (39). These are the
# axis, written the way a label writes it.
#
# Names below are DETECTION axes (the 34-name vocabulary); canon_axes maps them to the final 16.
# Adding here can only make the sieve stricter -- see the direction argument above.
_ALIGN = {
    # -- QTc: torsade and the congenital-free long-QT forms ------------------------------------
    "QTc":                   r"torsade|long qt",
    # -- arrhythmia: the named conduction/arrest events aou_axis_defs counts as events ----------
    # `cardiac arrest` 는 결과 규칙에서 제거되었다(비특이적). 나머지는 명명된 부정맥이므로 유지.
    "arrhythmia":            r"atrioventricular block|atrial flutter|"
                             r"cardiac fibrillation|sick sinus",
    # -- CNS depression: the PT MedDRA actually uses, plus the lab-free descriptor --------------
    "CNS_depression":        r"depressed level of consciousness|unresponsive to stimuli",
    # `respiratory depression` already has its own detection axis; canon_axes folds it into
    # CNS_depression, so it needs no entry here.
    # -- hypotension: `shock` is in the outcome rule (aou_axis_defs.INCLUDE) -------------------
    # This is deliberately literal rather than clinically ideal. Anaphylactic shock is an immune
    # event, not a pharmacodynamic hypotension interaction, and it should arguably not be in the
    # outcome axis at all -- but changing the OUTCOME means rebuilding axis_concepts.json inside
    # All of Us and refitting. Until then the sieve must cover what the outcome counts, and the
    # cost of covering it (fewer emergent hypotension pairs) is the safe direction.
    # 결과 규칙이 `\bshock\b` 에서 혈역학적 쇼크로 좁혀졌으므로(aou_axis_defs, P6 감사) 시브도
    # 같이 좁힌다. 넓은 채로 두면 아나필락시스만 기록된 약물 때문에 후보를 버리게 되는데, 그것은
    # 더 이상 이 축의 사건이 아니다. 불변식은 여전히 성립한다.
    "hypotension":           r"circulatory collapse|"
                             r"(?:cardiogenic|hypovolaemic|hypovolemic|distributive) shock",
    # -- gi_irritation: oesophagitis and perforation are in the outcome rule --------------------
    "gi_irritation":         r"(?:o)?esophagitis|gastrointestinal perforation|gastroduodenitis",
    # -- hypertension: the outcome rule is `hypertensive crisis|blood pressure increased`, and the
    #    sieve pattern is bare `hypertension`. Measured intersection over SIDER: ZERO terms.
    "hypertension":          r"hypertensive (?:crisis|urgency|emergency)|blood pressure increased",
    # -- the Investigations family, per axis ----------------------------------------------------
    "nephrotoxicity":        r"blood creatinine increased|blood urea increased",
    "hyperkalemia":          r"blood potassium increased",
    # NOT `blood potassium increased`: aou_axis_defs.INCLUDE["electrolyte_disturbance"] lists
    # hypo{natr,kal,calc,magnes,phosphat} and hyper{natr,calc,magnes,phosphat} -- `hyperkal` is
    # deliberately absent because hyperkalemia is its own axis. The lab forms mirror that exactly.
    # `hypernatr` has no token anywhere in the 34-axis vocabulary -- `hyponatremia` covers only the
    # low side -- so 78 drugs documented for hypernatraemia were not electrolyte causes.
    "electrolyte_imbalance": r"hypernatr|blood potassium decreased|"
                             r"blood (?:sodium|calcium|magnesium|phosphorus|phosphate) "
                             r"(?:decreased|increased|abnormal)",
    "hypoglycemia":          r"blood glucose decreased",
    # `diabetic ketoacidosis` and `hyperosmolar` are both in the outcome rule. Without the second,
    # `Diabetic hyperosmolar coma` reached only CNS_depression (through \bcoma\b) and the drug was
    # not a documented hyperglycaemia cause.
    "hyperglycemia":         r"blood glucose increased|diabetic ketoacidosis|hyperosmolar",
    # rhabdomyolysis -> myotoxicity. CK rise is how a label states muscle toxicity.
    # `myalgia` is in the outcome rule and is by far the largest single term here (609 drugs). It
    # is a weak, non-specific outcome and a reviewer may fairly say the OUTCOME should not carry it
    # -- but while it does, a drug documented to cause myalgia does produce the event on its own,
    # and leaving it out of the sieve is what inflated the emergent myotoxicity list.
    # `myalgia` 는 결과 규칙에서 제거되었으므로 시브에서도 뺀다. CK 상승은 남는다.
    "rhabdomyolysis":        r"blood creatine phosphokinase increased|myositis|muscle necrosis",
}

# Terms where the outcome rule fires and the sieve deliberately does NOT, with the reason. This is
# the allowlist the invariant test checks against; anything not listed here is a failure.
ALIGN_ACCEPTED: dict = {
    # 비어 있는 것이 정상 상태다. 한때 (hypotension, "electric shock") 이 등록돼 있었는데,
    # 결과 규칙의 bare `\bshock\b` 가 감전을 끌어왔기 때문이었다. P6 감사에서 그 토큰을
    # 혈역학적 쇼크로 좁히면서 원인이 사라졌으므로 예외도 지운다. 남겨두면 죽은 면제가 되어
    # 나중에 생길 진짜 불일치를 가려 준다.
}


def _join(*parts) -> str:
    return "|".join(p for p in parts if p)


_MERGED = {name: _join(_TIGHTEN.get(name, rx), _SYNONYMS.get(name), _ALIGN.get(name))
           for name, rx in ADE_AXES}
ONSIDES_PATTERNS = [(name, re.compile(_MERGED[name])) for name, rx in ADE_AXES]
# Post-hoc axis exclusions, applied AFTER the include patterns. `hypertension` is the original
# entry and its behaviour is unchanged; `hypotension` is new and exists only because _ALIGN added
# a bare `shock` token -- MedDRA's `Electric shock` is an injury/sensation PT, not a haemodynamic
# event, and it is the one term the alignment must not drag in.
_POST_EXCLUDE = {
    # 'hypertension' PT family also covers intracranial/pulmonary/ocular/portal/venous forms
    "hypertension": re.compile(r"intracranial|pulmonary|ocular|portal|venous|labile"),
    "hypotension":  re.compile(r"electric"),
}
_HTN_EXCLUDE = _POST_EXCLUDE["hypertension"]        # kept: imported by name elsewhere


def _effect_to_axes(effect: str) -> list[str]:
    tl = effect.lower()
    hits = [name for name, pat in ONSIDES_PATTERNS if pat.search(tl)]
    drop = {a for a, rx in _POST_EXCLUDE.items() if a in hits and rx.search(tl)}
    if drop:
        hits = [h for h in hits if h not in drop]
    # SAME 34->17 canonicalisation the labeler applies. This oracle supplies the per-drug axis sets
    # that ade_axis_plausible is computed against (and, via build_sider_axis, the neither-alone
    # filter); if it stayed on the detection vocabulary it would test 'rhabdomyolysis' membership
    # against a label that now reads 'myotoxicity' and never match, silently voiding both gates.
    return canon_axes(hits)


def _rd(name: str) -> str:  # all_varchar: some ids are 'OMOP...' strings, never auto-cast to INT
    return f"read_csv_auto('{ONS / (name + '.csv')}', all_varchar=true)"


_MONO_CTE = f"""
  SELECT i2p.product_id
  FROM {_rd('vocab_rxnorm_ingredient_to_product')} i2p
  JOIN {_rd('vocab_rxnorm_ingredient')} g ON i2p.ingredient_id = g.rxnorm_id
  WHERE g.rxnorm_term_type = 'Ingredient'
  GROUP BY i2p.product_id
  HAVING count(DISTINCT i2p.ingredient_id) = 1
"""


def build_onsides_ingredient_axes() -> tuple[dict[str, set[str]], set[str]]:
    """Returns (ing_axes: {mono-ingredient name -> set of OUR axis names it causes alone},
    covered_names: {all mono-ingredient names with ANY OnSIDES ADE data})."""
    con = duckdb.connect()
    base_from = f"""
      FROM {_rd('product_adverse_effect')} pae
      JOIN {_rd('product_to_rxnorm')} ptr ON pae.product_label_id = ptr.label_id
      JOIN {_rd('vocab_rxnorm_ingredient_to_product')} i2p ON ptr.rxnorm_product_id = i2p.product_id
      JOIN mono ON i2p.product_id = mono.product_id
      JOIN {_rd('vocab_rxnorm_ingredient')} ing ON i2p.ingredient_id = ing.rxnorm_id
    """
    # covered = mono-ingredient drug has ANY OnSIDES adverse effect (independent of axis mapping)
    covered_names = set(con.execute(
        f"WITH mono AS ({_MONO_CTE}) SELECT DISTINCT lower(ing.rxnorm_name) AS ingredient {base_from}"
    ).df()["ingredient"].tolist())
    # ingredient -> distinct MedDRA effect names (mono-ingredient only)
    df = con.execute(
        f"WITH mono AS ({_MONO_CTE}) "
        f"SELECT DISTINCT lower(ing.rxnorm_name) AS ingredient, med.meddra_name AS effect "
        f"{base_from} JOIN {_rd('vocab_meddra_adverse_effect')} med ON pae.effect_meddra_id = med.meddra_id"
    ).df()
    con.close()
    ing_axes: dict[str, set[str]] = {}
    for ingredient, effect in zip(df["ingredient"].tolist(), df["effect"].tolist()):
        if not ingredient or effect is None:
            continue
        axes = _effect_to_axes(str(effect))
        if axes:
            ing_axes.setdefault(ingredient, set()).update(axes)
    return ing_axes, covered_names


def _drug_name_keys(props: dict) -> list[str]:
    """Lower-cased name + synonyms + trade names for matching a drug to an OnSIDES ingredient."""
    keys = []
    v = props.get("name")
    if isinstance(v, str) and v.strip():
        keys.append(v.strip().lower())
    for k in ("synonyms", "trade_names"):
        v = props.get(k)
        if isinstance(v, (list, tuple, np.ndarray)):
            keys += [str(s).strip().lower() for s in v if str(s).strip()]
        elif isinstance(v, str) and v.strip():
            keys.append(v.strip().lower())
    return list(dict.fromkeys([k for k in keys if k]))


def _load_props(v):
    return v if isinstance(v, dict) else (json.loads(v) if isinstance(v, str) else {})


def main() -> None:
    print(f"[onsides] joining OnSIDES (mono-ingredient products only) from {ONS} ...", flush=True)
    ing_axes, covered_names = build_onsides_ingredient_axes()
    print(f"[onsides] {len(covered_names):,} mono-ingredient drugs with OnSIDES data; "
          f"{len(ing_axes):,} carry >=1 mapped axis", flush=True)

    dp = pd.read_parquet(DRUG_PARQUET)
    rows = []
    covered_n = 0
    for did, props in zip(dp["id"].tolist(), dp["properties"].map(_load_props).tolist()):
        keys = _drug_name_keys(props)
        covered = any(k in covered_names for k in keys)      # in OnSIDES (independent of axis)
        axes: set[str] = set()
        for k in keys:
            if k in ing_axes:
                axes |= ing_axes[k]
        covered_n += int(covered)
        rows.append((did, props.get("name", ""), covered, "|".join(sorted(axes))))

    out = pd.DataFrame(rows, columns=["drug_id", "name", "covered", "axes"])
    out.to_parquet(OUT, index=False)
    n = len(out)
    print(f"[onsides] {n:,} drugs; covered(in OnSIDES)={covered_n:,} ({100*covered_n/n:.1f}%); "
          f"with >=1 single-drug axis={(out['axes'].str.len() > 0).sum():,}", flush=True)

    # per-axis attribution rate among COVERED drugs — flag runaway axes (over-broad matching)
    cov = out[out["covered"]]
    if len(cov):
        from collections import Counter
        c = Counter()
        for a in cov["axes"]:
            for ax in (a.split("|") if a else []):
                c[ax] += 1
        print("[onsides] per-axis single-drug attribution rate (of covered drugs), high->low:")
        for ax, cnt in c.most_common():
            flag = "  <-- HIGH (check over-match)" if cnt / len(cov) > 0.35 else ""
            print(f"    {ax:<22} {cnt:>5} ({100*cnt/len(cov):4.1f}%){flag}")
    print(f"[onsides] wrote {OUT}", flush=True)
    for probe in ("aspirin", "warfarin", "amiodarone", "metformin", "amlodipine"):
        r = out[out["name"].str.lower() == probe]
        if len(r):
            print(f"   {probe}: covered={bool(r.iloc[0]['covered'])} axes=[{r.iloc[0]['axes']}]")


if __name__ == "__main__":
    main()
