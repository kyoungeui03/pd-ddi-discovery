#!/usr/bin/env python3
"""build_cms_partd_prevalence.py — real prescription volume for the "widely used" sieve, from CMS.

WHY THIS REPLACES THE ClinCalc ADAPTER. build_rx_prevalence.py embeds ClinCalc DrugStats "Top 200
Drugs of 2023"; ClinCalc publishes only a top-200/250/300, so every ingredient outside that cut is
indistinguishable from "never prescribed". Measured on our graph that silently deleted exactly the
drugs a DDI study cares most about -- amiodarone, digoxin, clozapine and tacrolimus were all absent.

SOURCE: CMS "Medicare Part D Spending by Drug" (data.cms.gov), a free public-use file, no
registration. Ingredient-level (Gnrc_Name) totals for 2020-2024:
  Tot_Clms_YYYY  = total prescription fills
  Tot_Benes_YYYY = beneficiaries
It lists 1,982 ingredients with 2024 fills -- 1,014 of them above 10,000 -- and ranks the four drugs
above at 127 / 192 / 223 / 288.

2024 IS A COMPLETE YEAR, verified rather than assumed: total fills grow 2020->2024 as
1.454B / 1.483B / 1.539B / 1.617B / 1.712B, i.e. +2.0/+3.8/+5.0/+5.9% -- a partial year would show a
sharp DROP. The same holds per drug (atorvastatin 68.5M -> 73.4M = 1.07x).

CAVEATS to state wherever this is used:
  * MEDICARE population (65+ and disabled). Paediatric and obstetric drugs are under-represented.
    For a DDI study this skews the right way -- polypharmacy is concentrated in exactly this group --
    but it is not "all US prescribing".
  * CMS names carry salt forms ("ATORVASTATIN CALCIUM", "AMIODARONE HCL") and combination products
    are slash-joined ("EFAVIRENZ/LAMIVU/TENOFOV DISOP"), sometimes with truncated ingredient names.
    The crosswalk below is name-based and therefore imperfect; the match rate is REPORTED, never
    assumed, and unmatched high-volume ingredients are printed so the loss is visible.
  * Non-drug rows exist (devices, test strips, vaccines). They simply fail to match and are dropped.

Writes optimuskg/derived/drug_cms_partd.csv (drug_id, name, rx_count, rx_patients, cms_name).

Usage:  python scripts/build_cms_partd_prevalence.py [--year 2024] [--min-claims 10000]
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
HOME = HERE.parent
DERIVED = HOME / "optimuskg" / "derived"
CMS_URL = ("https://data.cms.gov/sites/default/files/2026-06/"
           "98218f98-166c-4723-8438-c344a4ef96a6/DSD_PTD_RY26_P04_V10_DY24_BGM.csv")

from build_rx_prevalence import build_drug_indexes, match_ingredient, _norm   # noqa: E402
from build_rx_prevalence import _SALT_SUFFIX as _BASE_SALT   # noqa: E402
# CMS-only salt spellings the shared regex does not carry.
_EXTRA_SALT = re.compile(r"\b(di-?hcl|dihydrochloride|hydroiodide|pamoate|xinafoate|"
                         r"propionate|valerate|furoate|dipropionate|nitrate|gluconate)\b", re.I)

# CMS abbreviates ingredients inside combination products; expand the ones that actually occur in
# the >=10k slice so a combo is not silently dropped. Kept explicit (not fuzzy) so a wrong expansion
# can never be introduced silently.
_CMS_ABBREV = {
    "lamivu": "lamivudine", "tenofov disop": "tenofovir disoproxil",
    "tenofov alafen": "tenofovir alafenamide", "emtricit": "emtricitabine",
    "hydrochlorothiaz": "hydrochlorothiazide", "amlodipine besy": "amlodipine",
    "metformin": "metformin", "sitagliptin phos": "sitagliptin",
    "trimethoprim": "trimethoprim", "sulfamethoxazole": "sulfamethoxazole",
}
# split tokens for combination products. The comma is included because CMS uses it BOTH as a
# combination separator ("Sodium, Potassium,Mag Sulfates") and as a qualifier separator
# ("Insulin Glargine,Hum.Rec.Anlog"); splitting on it and letting each piece try to match handles
# both -- a qualifier fragment simply fails to match and is discarded.
_SPLIT = re.compile(r"[/;+,]| and | with ", re.I)
# parenthetical noise, dosage forms, and the FORMULATION/SOURCE qualifiers CMS appends. Without
# these, real drugs are lost as unmatched: measured on the >=10k slice, insulins
# ("Hum.Rec.Anlog", "Isophane", "Regular"), "Nitrofurantoin Monohyd/M-Cryst", "Fenofibrate
# Nanocrystallized/Micronized", "Erythromycin Base" and "Pramipexole Di-HCl" all failed on these
# suffixes alone.
_NOISE = re.compile(
    r"\(.*?\)"
    r"|\b(er|xr|sr|cr|dr|la|xl|hfa|pf|inj|soln|susp|tab|cap|brm|tr)\b"
    r"|\b(hum\.?\s*rec\.?\s*anlog|human|isophane|regular|base|pork|bovine|porcine)\b"
    r"|\b(monohyd(rate)?|m-cryst|micro-?cryst|nanocrystallized|micronized|anhydrous)\b",
    re.I)


def load_cms(path_or_url: str, year: str) -> pd.DataFrame:
    df = pd.read_csv(path_or_url, low_memory=False)
    # Mftr_Name == "Overall" is the manufacturer-aggregated row; the per-manufacturer rows repeat it.
    df = df[df["Mftr_Name"] == "Overall"].copy()
    col_c, col_b = f"Tot_Clms_{year}", f"Tot_Benes_{year}"
    if col_c not in df.columns:
        raise SystemExit(f"{col_c} not in file; available: "
                         f"{[c for c in df.columns if c.startswith('Tot_Clms')]}")
    df["clms"] = pd.to_numeric(df[col_c], errors="coerce")
    df["benes"] = pd.to_numeric(df.get(col_b), errors="coerce")
    df = df.dropna(subset=["clms"])
    g = (df.assign(g=df["Gnrc_Name"].astype(str).str.strip())
           .groupby("g", as_index=False)
           .agg(rx_count=("clms", "sum"), rx_patients=("benes", "max")))
    return g.sort_values("rx_count", ascending=False).reset_index(drop=True)


def tokens(cms_name: str) -> list[str]:
    """Ingredient tokens of a CMS generic name (a combination yields several)."""
    s = _NOISE.sub(" ", str(cms_name))
    out = []
    for tok in _SPLIT.split(s):
        tok = _norm(_EXTRA_SALT.sub("", tok))
        tok = _norm(tok)
        if not tok or len(tok) < 3:
            continue
        out.append(_CMS_ABBREV.get(tok, tok))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", default="2024")
    ap.add_argument("--min-claims", type=float, default=10000.0)
    ap.add_argument("--source", default=CMS_URL, help="CMS csv url or local path")
    ap.add_argument("--out", default=str(DERIVED / "drug_cms_partd.csv"))
    a = ap.parse_args()

    cms = load_cms(a.source, a.year)
    print(f"[cms] {len(cms):,} ingredients with {a.year} fills; "
          f"{int((cms.rx_count >= a.min_claims).sum()):,} at >= {a.min_claims:,.0f}", flush=True)
    keep = cms[cms.rx_count >= a.min_claims].reset_index(drop=True)

    name2ids, syn2id, id2name = build_drug_indexes()
    rows, unmatched = [], []
    for r in keep.itertuples(index=False):
        toks = tokens(r.g)
        hit_any = False
        for tok in toks:
            ids = match_ingredient(tok, name2ids, syn2id, id2name)
            if not ids:
                continue
            hit_any = True
            # a combination credits EACH ingredient with the product's volume, and an ingredient is
            # credited to EVERY id-variant sharing its primary name (drug.parquet stores some drugs
            # under both a CHEMBL and a DRUGBANK id and the graph may key on either).
            for did in ids:
                rows.append((str(did), tok, float(r.rx_count),
                             float(r.rx_patients) if r.rx_patients == r.rx_patients else 0.0, r.g))
        if not hit_any:
            unmatched.append((r.g, float(r.rx_count)))

    out = pd.DataFrame(rows, columns=["drug_id", "name", "rx_count", "rx_patients", "cms_name"])
    # fills are additive across products; patients are NOT (one person can take a mono drug and its
    # fixed-dose combo), so take the max as a conservative unique-patient floor.
    agg = (out.groupby("drug_id", as_index=False)
              .agg(name=("name", "first"), rx_count=("rx_count", "sum"),
                   rx_patients=("rx_patients", "max"), cms_name=("cms_name", "first"))
              .sort_values("rx_count", ascending=False))
    DERIVED.mkdir(parents=True, exist_ok=True)
    agg.to_csv(a.out, index=False)

    n_in = len(keep)
    n_hit = n_in - len(unmatched)
    print(f"[cms] matched {n_hit:,}/{n_in:,} CMS ingredients ({100*n_hit/max(n_in,1):.1f}%) "
          f"-> {len(agg):,} drug_ids", flush=True)
    lost = sum(v for _, v in unmatched)
    tot = float(keep.rx_count.sum())
    print(f"[cms] unmatched volume: {lost:,.0f} / {tot:,.0f} fills ({100*lost/tot:.1f}%)", flush=True)
    if unmatched:
        print("[cms] largest UNMATCHED ingredients (inspect before trusting the sieve):")
        for nm, v in sorted(unmatched, key=lambda x: -x[1])[:20]:
            print(f"        {v:>14,.0f}  {nm}")
    print(f"[cms] wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
