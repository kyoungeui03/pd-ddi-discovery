#!/usr/bin/env python3
"""build_systemic_filter.py -- which CMS Part D drugs can plausibly cause a SYSTEMIC PD interaction?

THE PROBLEM. The candidate pool is defined by CMS Part D prescription volume, which counts every
dispensed product including ones that never reach the bloodstream. The measured consequence: in the
16,158-row filtered list, the most frequent drugs were GLYCINE (6.7% of rows), ACETYLCYSTEINE,
LINACLOTIDE, BRINZOLAMIDE (eye drops), PIMECROLIMUS (skin cream), CICLOPIROX (nail lacquer) and
PRAMOXINE (topical anaesthetic). A nail lacquer cannot pharmacodynamically interact with an oral
drug, and testing it in the EHR spends multiplicity budget on a hypothesis that is false a priori.

WHY NOT ROUTE FROM THE KG. There is none. optimuskg/nodes/drug.parquet carries 43 property keys --
all chemistry (tpsa, logP, SMILES), regulatory (is_approved, fda_labels) or identifiers -- and no
ATC code, no route, no dosage form. The `description`/`mrdef` text was checked directly on the
seven drugs above and contains no route word for any of them. Physicochemistry cannot substitute:
ciclopirox passes Lipinski comfortably (MW 207, logP ~2.3) and is still a nail lacquer. Route is a
product fact, not a molecular one, so no molecular descriptor recovers it.

WHAT IS USED INSTEAD. MIMIC-IV `hosp/prescriptions.csv.gz` carries a `route` column on 20M orders.
That is a better source than ATC for this purpose, not merely an available one: the question is not
"does this molecule have a topical formulation somewhere" but "is this drug given systemically in
the venue where we will test the interaction". MIMIC answers exactly that question, in the data the
confirmation step will use.

WHY THE ROUTE RULE IS NOT THE DECISION. A first version excluded on MIMIC route alone and it was
WRONG on 16 of the 42 drugs it removed. The clearest failure is ophthalmic TIMOLOL: an eye drop
drains through the nasolacrimal duct and is absorbed across nasal mucosa, BYPASSING hepatic first
pass, so plasma levels approach low-dose oral beta-blockade -- bradycardia, AV block, and real
interactions with oral verapamil/diltiazem. Route is a bad proxy for systemic exposure precisely
where it looked most convincing, and dropping timolol would delete exactly the kind of non-obvious
systemic interaction this project exists to find. Same for brimonidine (alpha-2), dorzolamide and
brinzolamide (carbonic anhydrase inhibitors -> systemic electrolyte shift), the super-potent
topical steroids (HPA suppression), and diclofenac/ofloxacin, which simply also have oral forms.

So the decision is a CURATED per-drug list, reviewed one drug at a time, and the MIMIC route
numbers ride along as reported evidence instead of as the verdict. Curation errs toward KEEPING:
a drug is excluded only where the marketed route gives negligible systemic exposure AND no
systemic formulation exists AND the class has no systemic activity at topical doses. Every entry
carries its reason in the table below, so any exclusion can be argued with individually.

    python scripts/build_systemic_filter.py --out optimuskg/derived/drug_systemic.csv
    python scripts/build_systemic_filter.py --dry-run          # report, write nothing
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HOME = Path(__file__).resolve().parent.parent
RAW_DEFAULT = "data/mimiciv/3.1/hosp/prescriptions.csv.gz"   # MIMIC-IV hosp module (PhysioNet)

# Routes that put the drug in the systemic circulation. TD (transdermal) is systemic BY DESIGN --
# a fentanyl or estradiol patch is a systemic delivery system that happens to cross skin -- so it
# belongs here and not with TP (topical, acting where it is applied).
SYSTEMIC = {
    "PO", "PO/NG", "ORAL", "NG", "PO/OG", "OG", "PO/PR", "FEEDING TUBE", "NU",
    "IV", "IV DRIP", "IV BOLUS", "IVPCA", "IV/SC", "INTRAVENOUS", "PB",
    "IM", "SC", "SUBCUT", "SUBCUTANEOUS", "SL", "BU", "PR", "TD", "EX-VIVO",
    "INTRAPERITONEAL", "IP", "INTRATHECAL", "IT", "EPIDURAL", "ED", "IA", "PA",
}
# Acts where applied. Systemic absorption exists but is not the therapeutic route, and a PD
# interaction hypothesis about the bloodstream is not supported by it.
LOCAL = {
    "TP", "BOTH EYES", "LEFT EYE", "RIGHT EYE", "OU", "OS", "OD",
    "BOTH EARS", "LEFT EAR", "RIGHT EAR", "AU", "AS", "AD",
    "NAS", "NASAL", "VG", "VAGINAL", "REPLACE", "DIALYS", "DWELL", "IRR",
    "BLADDER IRRIGATION", "TOPICAL", "BUCCAL", "DENTAL", "OPHTHALMIC",
}
# Deliberately in NEITHER set: IH / NEB (inhaled). Inhaled corticosteroids and beta-agonists do
# reach the circulation enough to matter clinically, but the fraction varies by device and drug.
# Counting them as systemic would wave through every nebulised product; counting them as local
# would drop inhaled beta-agonists, which genuinely do cause systemic effects. They are scored as
# ambiguous and never decide a verdict on their own.
CURATED_EXCLUDE = {
 # --- OPHTHALMIC: acts in the eye, plasma levels negligible, no systemic formulation ----------
 "latanoprost": "ophthalmic PGF2a analog; latanoprost acid plasma t1/2 ~17 min, no systemic DDI",
 "latanoprostene bunod": "ophthalmic PGF2a analog + NO donor; same negligible systemic exposure",
 "travoprost": "ophthalmic PGF2a analog",
 "bimatoprost": "ophthalmic PGF2a analog",
 "tafluprost": "ophthalmic PGF2a analog",
 "netarsudil mesylate": "ophthalmic Rho-kinase inhibitor; eye only",
 "lifitegrast": "ophthalmic LFA-1 antagonist; dry eye, minimal plasma",
 "loteprednol etabonate": "ester corticosteroid DESIGNED to de-esterify on absorption -> no systemic steroid load",
 "fluorometholone": "low-penetration ophthalmic steroid",
 "bromfenac sodium": "ophthalmic NSAID; plasma below quantification",
 "nepafenac": "ophthalmic NSAID prodrug",
 "olopatadine hcl": "ophthalmic antihistamine",
 "gatifloxacin": "ophthalmic only in current US use (oral withdrawn for dysglycemia)",
 "besifloxacin hcl": "ophthalmic-only fluoroquinolone, no systemic formulation",
 "epinastine hcl": "ophthalmic antihistamine",
 "bepotastine besilate": "ophthalmic antihistamine",
 "cenegermin-bkbj": "ophthalmic recombinant NGF drop",
 "perfluorohexyloctane": "ophthalmic tear-evaporation barrier; inert, not absorbed",
 "lotilaner": "ophthalmic anti-Demodex drop",
 "sulfacetamide sodium": "topical/ophthalmic sulfonamide",
 # --- DERMATOLOGIC: acts in skin/nail, no systemic formulation ---------------------------------
 "ciclopirox": "nail lacquer / skin antifungal",
 "ciclopirox olamine": "nail lacquer / skin antifungal",
 "efinaconazole": "nail lacquer antifungal",
 "tavaborole": "nail lacquer antifungal",
 "econazole": "topical antifungal",
 "oxiconazole": "topical antifungal",
 "naftifine hcl": "topical antifungal",
 "permethrin": "topical scabicide",
 "selenium sulfide": "medicated shampoo",
 "ammonium lactate": "keratolytic lotion",
 "azelaic acid": "topical",
 "imiquimod": "topical immune response modifier; acts locally",
 "silver sulfadiazine": "burn cream",
 "pimecrolimus": "topical calcineurin inhibitor; blood levels mostly undetectable",
 "crisaborole": "topical PDE4 inhibitor",
 "tapinarof": "topical AhR agonist",
 "desonide": "LOW-potency topical steroid",
 "alclometasone": "LOW-potency topical steroid",
 "tazarotene": "topical retinoid",
 # --- DENTAL / OTIC / VAGINAL / LOCAL ANAESTHETIC ----------------------------------------------
 "fluoride": "dental",
 "sodium fluoride": "dental",
 "acetic acid": "otic solution",
 "terconazole": "vaginal antifungal",
 "pramoxine": "topical anaesthetic",
 "prilocaine": "topical/dental anaesthetic (methaemoglobinaemia is systemic but is not one of our 16 axes)",
}
CURATED_KEEP = {
 "timolol": "OPHTHALMIC BETA-BLOCKER. Nasolacrimal drainage absorbs it through nasal mucosa, BYPASSING hepatic first pass; plasma levels approach low-dose oral beta-blockade. Documented bradycardia/AV block, and interactions with oral verapamil/diltiazem. This is exactly the non-obvious systemic interaction the project exists to find.",
 "timolol maleate": "see timolol",
 "carteolol hcl": "ophthalmic beta-blocker, same nasolacrimal route",
 "levobunolol hcl": "ophthalmic beta-blocker, same nasolacrimal route",
 "betaxolol hcl": "ophthalmic beta-blocker (cardioselective, but systemic)",
 "brimonidine tartrate": "ophthalmic alpha-2 agonist; systemic hypotension, bradycardia, somnolence",
 "dorzolamide": "carbonic anhydrase inhibitor; systemic acid-base / electrolyte shift -> electrolyte_disturbance axis",
 "dorzolamide hcl": "see dorzolamide",
 "brinzolamide": "carbonic anhydrase inhibitor; same systemic electrolyte mechanism",
 "clobetasol": "SUPER-potent topical steroid; HPA-axis suppression -> hyperglycemia / hypertension axes",
 "halobetasol": "super-potent topical steroid; HPA suppression",
 "fluocinonide": "high-potency topical steroid",
 "diflorasone diacetate": "high-potency topical steroid",
 "desoximetasone": "high-potency topical steroid",
 "difluprednate": "potent ophthalmic steroid; measurable systemic effect",
 "fluocinolone acetonide": "also an intravitreal implant with sustained release",
 "diclofenac sodium": "ALSO A SYSTEMIC ORAL NSAID. MIMIC's inpatient orders are mostly the gel, which is a usage pattern, not a property of the molecule.",
 "diclofenac potassium": "oral NSAID formulation",
 "ofloxacin": "ALSO ORAL/IV fluoroquinolone (QTc)",
 "calcipotriene": "topical vitamin D analog; extensive use causes HYPERCALCAEMIA -> electrolyte_disturbance",
 "cyclopentolate hcl": "ophthalmic anticholinergic; systemic CNS anticholinergic effects reported",
 "trifluridine": "name collides with oral trifluridine/tipiracil chemotherapy",
 "aflibercept": "intravitreal anti-VEGF suppresses FREE PLASMA VEGF; thromboembolic signal -> thrombosis axis",
 "betamethasone": "systemic (oral/injectable) formulations exist",
 "flurbiprofen": "oral NSAID exists", "flurbiprofen sodium": "oral NSAID exists",
}


_SALT = re.compile(r"\b(sodium|calcium|hydrochloride|hcl|sulfate|succinate|tartrate|besylate|"
                   r"maleate|mesylate|citrate|acetate|phosphate|potassium|fumarate|bitartrate|"
                   r"dihydrate|monohydrate|olamine|base|er|xr|sr|cr|la)\b", re.I)


def norm(s: str) -> str:
    s = re.sub(r"[^a-z0-9 ]+", " ", str(s).lower())
    s = _SALT.sub(" ", s)
    return re.sub(r"\s+", " ", s).strip()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prescriptions", default=RAW_DEFAULT)
    ap.add_argument("--cms", default=str(HOME / "optimuskg/derived/drug_cms_partd.csv"))
    ap.add_argument("--out", default=str(HOME / "optimuskg/derived/drug_systemic.csv"))
    ap.add_argument("--min-orders", type=int, default=50,
                    help="orders a drug needs before it may be EXCLUDED. Below this the verdict is "
                         "'unknown' and the drug is kept.")
    ap.add_argument("--max-systemic-frac", type=float, default=0.05,
                    help="a drug is excluded only if fewer than this fraction of its orders use a "
                         "systemic route.")
    ap.add_argument("--rule", choices=["curated", "route"], default="curated",
                    help="curated (default) = the reviewed per-drug list decides, route data is "
                         "reported only. route = the old MIMIC-fraction rule, kept so the two can "
                         "be diffed; it is NOT trustworthy on its own (see the module docstring).")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    if not Path(a.prescriptions).exists():
        raise SystemExit(f"no MIMIC prescriptions at {a.prescriptions} -- this script must run "
                         f"where the raw MIMIC lives (the laptop), not on the cluster.")
    import duckdb
    con = duckdb.connect()
    con.execute("PRAGMA threads=6")
    con.execute("PRAGMA memory_limit='6GB'")
    print(f"[systemic] reading routes from {a.prescriptions} ...", flush=True)
    rx = con.execute(f"""
        SELECT upper(trim(drug)) AS drug, upper(trim(coalesce(route,'?'))) AS route, count(*) AS n
        FROM read_csv_auto('{a.prescriptions}')
        WHERE drug IS NOT NULL GROUP BY 1, 2
    """).df()
    print(f"[systemic] {rx['n'].sum():,} orders over {rx['drug'].nunique():,} distinct drug strings")

    rx["kind"] = rx["route"].map(lambda r: "sys" if r in SYSTEMIC
                                 else ("loc" if r in LOCAL else "amb"))
    rx["key"] = rx["drug"].map(norm)
    agg = rx.pivot_table(index="key", columns="kind", values="n", aggfunc="sum",
                         fill_value=0).reset_index()
    for c in ("sys", "loc", "amb"):
        if c not in agg:
            agg[c] = 0
    agg["n_orders"] = agg["sys"] + agg["loc"] + agg["amb"]
    # The denominator EXCLUDES ambiguous orders: with inhaled products unscored, dividing by a
    # total that contains them would push a purely inhaled drug's systemic fraction to 0 and
    # exclude it -- the exact case the ambiguous bucket exists to avoid deciding.
    # np.nan, not pd.NA: pandas 1.x cannot .astype(float) an object column holding
    # NAType, and the venv here is 3.9/pandas 1.x.
    denom = (agg["sys"] + agg["loc"]).replace(0, np.nan)
    agg["systemic_frac"] = agg["sys"] / denom

    cms = pd.read_csv(a.cms)
    cms["key"] = cms["name"].map(norm)
    m = cms.merge(agg[["key", "sys", "loc", "amb", "n_orders", "systemic_frac"]],
                  on="key", how="left")
    # exact normalised key first; for the rest, the CMS ingredient as a whole word inside a MIMIC
    # drug string ("Ciclopirox" inside "CICLOPIROX 8% NAIL LACQUER").
    unmatched = m["n_orders"].isna()
    if unmatched.any():
        idx = {k: i for i, k in enumerate(agg["key"])}
        for i in m.index[unmatched]:
            k = m.at[i, "key"]
            if not k or len(k) < 4:
                continue
            pat = re.compile(rf"\b{re.escape(k.split()[0])}\b")
            hits = [j for kk, j in idx.items() if pat.search(kk)]
            if hits:
                sub = agg.iloc[hits]
                s, l, am = sub["sys"].sum(), sub["loc"].sum(), sub["amb"].sum()
                m.at[i, "sys"], m.at[i, "loc"], m.at[i, "amb"] = s, l, am
                m.at[i, "n_orders"] = s + l + am
                m.at[i, "systemic_frac"] = (s / (s + l)) if (s + l) else np.nan

    m[["sys", "loc", "amb", "n_orders"]] = m[["sys", "loc", "amb", "n_orders"]].fillna(0).astype(int)

    def verdict(r):
        nm = str(r["name"]).strip().lower()
        if nm in CURATED_KEEP:
            return "keep_systemically_active"
        if nm in CURATED_EXCLUDE:
            return "local_only"
        if a.rule == "curated":
            return "systemic"          # not curated out -> kept, whatever the route data says
        if r["n_orders"] < a.min_orders or pd.isna(r["systemic_frac"]):
            return "unknown"
        return "local_only" if r["systemic_frac"] < a.max_systemic_frac else "systemic"

    m["verdict"] = m.apply(verdict, axis=1)
    m["keep"] = m["verdict"] != "local_only"
    m["reason"] = m["name"].map(lambda n: CURATED_EXCLUDE.get(str(n).strip().lower())
                                or CURATED_KEEP.get(str(n).strip().lower()) or "")

    vc = m["verdict"].value_counts().to_dict()
    print(f"[systemic] verdicts over {len(m):,} CMS drugs: {vc}")
    print(f"[systemic] KEEP {int(m['keep'].sum()):,}   EXCLUDE {int((~m['keep']).sum()):,}")
    ex = m[~m["keep"]].sort_values("rx_count", ascending=False)
    print(f"\n  excluded, by prescription volume (top 25 of {len(ex)}):")
    print(f"  {'drug':<26}{'rx_count':>14}  reason")
    for _, r in ex.iterrows():
        print(f"  {str(r['name'])[:25]:<26}{r['rx_count']:>14,.0f}  {str(r['reason'])[:78]}")
    kept_active = m[m["verdict"] == "keep_systemically_active"]
    print(f"\n  KEPT on review despite a topical route ({len(kept_active)}) -- these would have been "
          f"lost to a route-only rule:")
    for _, r in kept_active.iterrows():
        print(f"  {str(r['name'])[:25]:<26}{r['rx_count']:>14,.0f}  {str(r['reason'])[:78]}")
    unk = m[m["verdict"] == "unknown"]
    print(f"\n  kept as 'unknown' (too few MIMIC orders to judge): {len(unk):,} drugs "
          f"-- kept on purpose; absence of evidence is not evidence of topical-only use")

    if a.dry_run:
        print("\n[systemic] --dry-run: nothing written")
        return 0
    cols = ["drug_id", "name", "rx_count", "n_orders", "sys", "loc", "amb",
            "systemic_frac", "verdict", "keep", "reason"]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    m[cols].to_csv(a.out, index=False)
    print(f"\n[systemic] wrote {a.out}  ({len(m):,} rows, {int(m['keep'].sum()):,} keep)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
