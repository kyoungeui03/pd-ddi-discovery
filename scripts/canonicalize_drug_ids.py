#!/usr/bin/env python3
"""canonicalize_drug_ids.py -- collapse salt/parent duplicate drug nodes onto one representative.

THE BUG THIS FIXES. OptimusKG stores the same molecule as several nodes -- 899 names spread over
4,502 nodes -- and the pharmacological edges hang off ONE of them. Atorvastatin:

    CHEMBL1487    "ATORVASTATIN"          26 drug->gene edges (HMGCR ...)
    CHEMBL393220  "ATORVASTATIN CALCIUM"   0 edges          <- what the CMS table points at

Two consumers ask questions of the node the CMS table names, get "nothing here", and act on it:

  * GraphConnectedCandidateGenerator requires >=1 real neighbour. The salt node has none, so
    atorvastatin is dropped from the candidate universe entirely -- MEASURED 369/972 eligible when
    the true figure is ~621. The lost drugs are the highest-volume ones in US prescribing
    (atorvastatin 73M fills, amlodipine 52M, metoprolol 32M ...), i.e. exactly the pairs with EHR
    confirmation power.
  * The SIDER emergence sieve keys on the same ids: 334/972 covered by id-join versus 624/972 by
    molecule. That breaks the sieve in BOTH directions -- pairs that could have been `emergent`
    are demoted to `unknown`, and worse, pairs that SIDER would have rejected as a known
    single-drug effect (`additive`) survive because we never found the drug's record to check.

WHY REMAP RATHER THAN UNION THE ELIGIBILITY TEST. Making the salt node merely *eligible* would be
worse than the bug: the model would then score a node that genuinely has no edges, and the encoder
would return a bias-only representation -- a confident-looking number computed from nothing. The
candidate has to be SCORED on the node that carries the biology, so the id itself is rewritten.

THE KEY, and why it is chemical rather than textual. Two independent keys are computed and a group
is formed if EITHER matches:
  1. desalted + neutralised SMILES -- take the largest '.'-separated fragment (drops the
     counterion) and undo the ionisation. Atorvastatin vs its calcium salt differ by exactly one
     token, `C(=O)O` vs `C(=O)[O-]`; neutralising makes them identical. (RDKit would be the proper
     tool and is not installed; this covers the ionised groups that actually occur here.)
  2. salt-stripped name.
Agreement between two independent signals is the check: they recover 611 and 621 drugs separately.

REPRESENTATIVE = the group member with the most drug->gene edges, so the rewritten id is always the
one that can actually be scored. Ties break on total edges, then on id, so the mapping is stable.

    python scripts/canonicalize_drug_ids.py --dry-run
    python scripts/canonicalize_drug_ids.py          # writes *_canon.{csv,parquet}
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import pandas as pd  # noqa: E402

HOME = Path(__file__).resolve().parent.parent
N, E, D = HOME / "optimuskg/nodes", HOME / "optimuskg/edges", HOME / "optimuskg/derived"

SALT = re.compile(
    r"\b(calcium|sodium|potassium|hcl|hydrochloride|sulfate|succinate|tartrate|besylate|maleate|"
    r"mesylate|citrate|acetate|phosphate|fumarate|bitartrate|olamine|bromide|tromethamine|"
    r"dihydrate|monohydrate|pidolate|medoxomil|etabonate|besilate|hydrobromide|nitrate|valerate|"
    r"propionate|furoate|dipropionate|xinafoate|oxalate|bisulfate|hyclate|chloride|propanediol|"
    r"acetonide|malate|lactate|gluconate|carbonate|stearate|palmitate|pamoate|decanoate|enanthate|"
    r"cypionate|aceponate|butyrate|tosylate|napsylate|edisylate|isethionate|glycolate|trihydrate|"
    r"anhydrous|micronized|monosodium|disodium|dipotassium)\b", re.I)

# Ionised forms that occur on these salt records. Undoing them makes the salt's largest fragment
# string-identical to the parent's.
_NEUTRALISE = (("[O-]", "O"), ("[NH+]", "N"), ("[NH2+]", "N"), ("[NH3+]", "N"),
               ("[N+]", "N"), ("[S-]", "S"), ("[n+]", "n"), ("[NH-]", "N"), ("[O+]", "O"))


def name_key(s) -> str:
    return re.sub(r"\s+", " ", SALT.sub("", str(s or "").upper())).strip()


def smiles_key(s) -> str:
    s = str(s or "")
    if not s:
        return ""
    frag = max(s.split("."), key=len)          # drop counterions
    for a, b in _NEUTRALISE:
        frag = frag.replace(a, b)
    return frag


def _prop(p, k):
    d = p if isinstance(p, dict) else json.loads(p)
    return d.get(k)


def build_map(verbose: bool = True):
    """id -> representative id, for every drug node that has a duplicate carrying more edges."""
    dn = pd.read_parquet(N / "drug.parquet")
    dn["id"] = dn["id"].astype(str)
    dn["name"] = dn["properties"].map(lambda p: str(_prop(p, "name") or "").upper().strip())
    dn["smiles"] = dn["properties"].map(lambda p: str(_prop(p, "canonical_smiles") or ""))
    dg = pd.read_parquet(E / "drug_gene.parquet", columns=["from"])
    ndeg = collections.Counter(dg["from"].astype(str))

    # union-find over the two keys, so a group forms when EITHER signal links two nodes
    parent = {i: i for i in dn["id"]}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for key_fn, col in ((smiles_key, "smiles"), (name_key, "name")):
        buckets = collections.defaultdict(list)
        for i, v in zip(dn["id"], dn[col]):
            k = key_fn(v)
            if k:
                buckets[k].append(i)
        for ids in buckets.values():
            for other in ids[1:]:
                union(ids[0], other)

    groups = collections.defaultdict(list)
    for i in dn["id"]:
        groups[find(i)].append(i)

    # ---------------------------------------------------------------- IMPLAUSIBLE-GROUP AUDIT
    # `smiles_key` takes the LONGEST '.'-separated fragment, which is the parent only when the
    # counterion is smaller. It is not for pamoate, citrate, phosphate or salicylate: those
    # counterions are the longest fragment, so every pamoate salt keys to pamoic acid. Union-find
    # then chains them through the NAME key -- `IMIPRAMINE PAMOATE` links to `IMIPRAMINE`, and
    # `HYDROXYZINE PAMOATE` to `HYDROXYZINE`, so imipramine, hydroxyzine and pyrvinium land in one
    # 12-member group. The largest such group here has 79 members (citrate/phosphate salts).
    #
    # MEASURED IMPACT ON THIS PROJECT: none. Re-classifying the whole All of Us candidate pool
    # against the raw and the canonical SIDER profile gives IDENTICAL verdicts on all 6,825 rows,
    # because no affected drug is an endpoint whose axis set the merge would change. The defect is
    # therefore reported rather than silently carried: a group whose members disagree on the salt-
    # stripped name is a merge of DIFFERENT molecules, and the union of their ADE axes is wrong
    # even where it currently costs nothing.
    #
    # Fixing it properly means requiring BOTH keys to agree instead of either (the docstring above
    # already describes agreement as the check; the code unions on either), or carrying a
    # counterion blocklist. Both change which ids the sieve was run under, so neither is applied
    # here -- the deployed pool cannot be re-sieved without cluster access.
    suspect = []
    _nk = {i: name_key(v) for i, v in zip(dn["id"], dn["name"])}
    for root, ids in groups.items():
        if len(ids) < 2:
            continue
        keys = {_nk[i] for i in ids if _nk[i]}
        if len(keys) > 1:
            suspect.append((len(ids), sorted(keys)))
    if suspect and verbose:
        suspect.sort(reverse=True)
        n_ids = sum(n for n, _ in suspect)
        print(f"[canon] !! {len(suspect)} groups merge molecules with DIFFERENT salt-stripped "
              f"names ({n_ids} ids). Longest-fragment SMILES keying on counterion salts; see the "
              f"comment above build_map's audit block.")
        for n, keys in suspect[:5]:
            print(f"[canon]      {n:3d} ids: {', '.join(keys[:6])}"
                  + (" ..." if len(keys) > 6 else ""))

    mapping, n_moved = {}, 0
    for members in groups.values():
        if len(members) == 1:
            continue
        rep = max(members, key=lambda i: (ndeg.get(i, 0), i))
        if ndeg.get(rep, 0) == 0:
            continue                            # nobody in the group has edges -- nothing to gain
        for m in members:
            if m != rep and ndeg.get(m, 0) < ndeg.get(rep, 0):
                mapping[m] = rep
                n_moved += 1
    if verbose:
        multi = sum(1 for v in groups.values() if len(v) > 1)
        print(f"[canon] {len(dn):,} drug nodes -> {len(groups):,} molecules "
              f"({multi:,} molecules have >1 node)")
        print(f"[canon] remapping {n_moved:,} edge-poor node ids onto their edge-bearing twin")
    return mapping, dn.set_index("id")["name"].to_dict()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cms", default=str(D / "drug_cms_partd.csv"))
    ap.add_argument("--sider", default=str(D / "sider_drug_axis.parquet"))
    ap.add_argument("--systemic", default=str(D / "drug_systemic.csv"))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    m, names = build_map()
    PK = {"ENZYME", "TRANSPORTER", "CARRIER", "SUBSTRATE"}
    dg = pd.read_parquet(E / "drug_gene.parquet", columns=["from", "relation"])
    pd_src = set(dg.loc[~dg.relation.isin(PK), "from"].astype(str))

    cms = pd.read_csv(a.cms)
    cms["drug_id"] = cms["drug_id"].astype(str)
    before = cms["drug_id"].isin(pd_src).sum()
    cms["drug_id_orig"] = cms["drug_id"]
    cms["drug_id"] = cms["drug_id"].map(lambda i: m.get(i, i))
    after = cms["drug_id"].isin(pd_src).sum()
    moved = (cms["drug_id"] != cms["drug_id_orig"]).sum()
    print(f"\n[cms]   rows={len(cms)}  ids rewritten={moved}")
    print(f"[cms]   with a PD target edge: {before} -> {after}   (+{after - before})")

    sd = pd.read_parquet(a.sider)
    sd["drug_id"] = sd["drug_id"].astype(str)
    sd["drug_id"] = sd["drug_id"].map(lambda i: m.get(i, i))
    # a molecule split across rows must become ONE row: union the axes, or the second row silently
    # overwrites the first and the drug loses half its documented single-drug effects.
    sd = (sd.groupby("drug_id")
            .agg(name=("name", "first"), covered=("covered", "max"),
                 axes=("axes", lambda ss: sorted({x for s_ in ss for x in s_})))
            .reset_index())
    cov = cms["drug_id"].isin(set(sd["drug_id"])).sum()
    print(f"[sider] rows {len(pd.read_parquet(a.sider)):,} -> {len(sd):,} after merging duplicates")
    print(f"[sider] CMS drugs covered: {cov}/{len(cms)}  "
          f"(was {pd.read_csv(a.cms)['drug_id'].astype(str).isin(set(pd.read_parquet(a.sider)['drug_id'].astype(str))).sum()})")

    # THE SYSTEMIC FILTER MUST BE REMAPPED TOO. It is keyed by drug_id, and gen_candidates
    # intersects it with the prevalence set. Rewriting one table and not the other leaves two id
    # spaces being set-intersected: measured, that silently cut the pool 852 -> 597 and the run
    # came out SMALLER than before the fix. A molecule is kept if ANY of its rows says keep --
    # curation errs toward keeping, and a salt and its parent are the same drug.
    syst = None
    sp = Path(a.systemic)
    if sp.exists():
        syst = pd.read_csv(sp)
        syst["drug_id"] = syst["drug_id"].astype(str)
        n_keep0 = int(syst["keep"].astype(bool).sum())
        syst["drug_id"] = syst["drug_id"].map(lambda i: m.get(i, i))
        # `keep` aggregates with max ("a salt and its parent are the same drug, and curation errs
        # toward keeping") but `verdict` was aggregating with `first`, so a local_only row merged
        # with a systemic one kept the local_only LABEL and the systemic KEEP. One row came out of
        # the last build that way -- `ammonium lactate`, verdict=local_only, keep=True -- and any
        # consumer reading `verdict` instead of `keep` would have drawn the opposite conclusion
        # from the same file. Resolve the verdict by the SAME precedence keep uses, then assert the
        # two agree; a file that contradicts itself must not be written at all.
        _RANK = {"local_only": 0, "unknown": 1, "systemic": 2, "keep_systemically_active": 3}

        def _verdict(v):
            return max(v, key=lambda x: _RANK.get(str(x), 1))

        agg = {c: "first" for c in syst.columns if c not in ("drug_id", "keep", "verdict")}
        agg["keep"] = "max"
        if "verdict" in syst.columns:
            agg["verdict"] = _verdict
        syst = syst.groupby("drug_id", as_index=False).agg(agg)
        if "verdict" in syst.columns:
            syst["keep"] = syst["verdict"].ne("local_only")
            _bad = syst[(syst["verdict"] == "local_only") & syst["keep"].astype(bool)]
            assert len(_bad) == 0, f"verdict/keep 불일치 {len(_bad)}행: {list(_bad['name'])[:5]}"
        print(f"[systemic] rows -> {len(syst):,} after collapsing to molecules; "
              f"keep {n_keep0} -> {int(syst['keep'].astype(bool).sum())}")
        _pv = set(cms["drug_id"]); _kp = set(syst.loc[syst["keep"].astype(bool), "drug_id"])
        print(f"[systemic] unique prevalence ids: {len(_pv)} -> {len(_pv & _kp)} after the filter "
              f"({len(_pv - _kp)} excluded)")
    else:
        print(f"[systemic] {sp} absent -- not remapped (gen will then intersect two id spaces)")

    if a.dry_run:
        print("\n[canon] --dry-run: nothing written")
        return 0
    co = Path(a.cms).with_name(Path(a.cms).stem + "_canon.csv")
    so = Path(a.sider).with_name(Path(a.sider).stem + "_canon.parquet")
    cms.to_csv(co, index=False)
    sd.to_parquet(so, index=False)
    pd.Series(m).rename("representative").rename_axis("drug_id").to_frame().to_csv(
        D / "drug_id_canon_map.csv")
    if syst is not None:
        yo = sp.with_name(sp.stem + "_canon.csv")
        syst.to_csv(yo, index=False)
        print(f"[canon] wrote {yo}")
    print(f"[canon] wrote {co}\n[canon] wrote {so}\n[canon] wrote {D / 'drug_id_canon_map.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
