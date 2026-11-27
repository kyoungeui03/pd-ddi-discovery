"""Build sider_drug_axis.parquet from SIDER (the curated drug-ADE reference used by the emergence sieve; replaces ONSIDES).
SIDER meddra_all_se.tsv: flat_CID, stereo_CID, umls_label, meddra_type(LLT/PT), umls_meddra, se_name.
Map: SIDER CID -> drug name (drug_names.tsv) -> our ChEMBL id; SIDER side-effect name -> our 34 ADE axes.

AXIS VOCABULARY (audit-r5 CRITICAL fix): the side-effect -> axis mapping MUST use the SAME 34-axis
taxonomy the candidate labeler emits (label_ddi_v0.ADE_AXES + the tightened patterns), NOT the older
build_ade_modules.TERMS dict. TERMS lacks tokens for 7 candidate axes (QTc, constipation, hypercalcemia,
infection, methemoglobinemia, peripheral_neuropathy, urinary_retention), so a SIDER build keyed off TERMS
NEVER emits those labels -> the DIPULSE novelty sieve no-ops on them -> known single-drug ADEs (e.g.
amiodarone/sotalol -> QTc) pass as "novel". We reuse precompute_onsides._effect_to_axes as the single
source of truth so SIDER and OnSIDES share one vocabulary.

`covered` (audit-r5 fix): a drug is 'covered' iff it appears in SIDER with ANY PT side-effect, INDEPENDENT
of whether one of our canonical axes fired — so a well-documented drug that simply does not cause axis k counts
as high-confidence evidence it does NOT (matches precompute_onsides + the filter_candidates contract).

Output schema matches onsides_drug_axis (drop-in): drug_id, name, covered, axes[list].
"""
import gzip, collections, pandas as pd
from pathlib import Path
import sys; sys.path.insert(0, str(Path(__file__).resolve().parent))
from precompute_onsides import _effect_to_axes            # ADE_AXES + _TIGHTEN (candidate vocabulary)
HOME = Path(__file__).resolve().parent.parent; SID = HOME / "external" / "sider"; N = HOME / "optimuskg" / "nodes"
OUT = HOME / "optimuskg" / "derived" / "sider_drug_axis.parquet"


def main():
    # our drug name -> ChEMBL id
    dn = pd.read_parquet(N / "drug.parquet", columns=["id", "properties"])
    name2id = {}
    for i, p in zip(dn["id"], dn["properties"]):
        nm = str((p or {}).get("name") or "").lower()
        if nm:
            name2id[nm] = i
    # SIDER CID -> drug name
    cid2name = {}
    with open(SID / "drug_names.tsv") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                cid2name[parts[0]] = parts[1].lower()
    # SIDER: CID -> set of OUR axes (from PT side-effect names, candidate ADE_AXES vocabulary); every CID
    # with ANY PT row is 'covered' (has data), independent of whether an axis fired.
    drug_axes = collections.defaultdict(set); covered_cids = set(); n_se = 0
    with gzip.open(SID / "meddra_all_se.tsv.gz", "rt") as f:
        for line in f:
            c = line.rstrip("\n").split("\t")
            if len(c) < 6 or c[3] != "PT":                 # Preferred Term rows only
                continue
            cid, se = c[0], c[5].lower(); n_se += 1
            covered_cids.add(cid)
            for ax in _effect_to_axes(se):
                drug_axes[cid].add(ax)
    print(f"[sider] PT side-effect rows: {n_se:,}; CIDs with data: {len(covered_cids):,}; "
          f"CIDs with >=1 axis-mapped SE: {len(drug_axes):,}")
    # map CID -> ChEMBL and aggregate by drug_id (UNION axes across stereo/duplicate CIDs -> one drug)
    by_id = {}                                             # drug_id -> (name, axes set)
    for cid in covered_cids:
        nm = cid2name.get(cid)
        did = name2id.get(nm) if nm else None
        if not did:
            continue
        name, axset = by_id.get(did, (nm, set()))
        by_id[did] = (name, axset | drug_axes.get(cid, set()))
    rows = [dict(drug_id=did, name=nm, covered=True, axes=sorted(ax)) for did, (nm, ax) in by_id.items()]
    df = pd.DataFrame(rows)
    df.to_parquet(OUT, index=False)
    n_axis = int((df["axes"].map(len) > 0).sum()) if len(df) else 0
    print(f"[sider] unique ChEMBL drugs covered: {len(df):,} (with >=1 single-drug axis: {n_axis:,}) -> {OUT}")
    # coverage per axis
    ax_cnt = collections.Counter()
    for a in df["axes"]:
        for x in a:
            ax_cnt[x] += 1
    print("[sider] 축별 라벨-보유 약물 수(상위):", dict(ax_cnt.most_common(12)))
    # FULL per-axis coverage against the canonical vocabulary. This probe used to name 7 axes
    # literally; after the 34->17 reduction six of those names no longer exist, so it printed
    # "0 drugs" for axes that had been REMOVED and said nothing about the ones that remain --
    # a report that looks like a coverage failure but is only a stale constant. Derive it.
    import sys as _sys
    from pathlib import Path as _P
    _sys.path.insert(0, str(_P(__file__).resolve().parent))
    from label_ddi_v0 import FINAL_AXES
    seen = set(ax_cnt)
    assert not (seen - set(FINAL_AXES)), f"SIDER emitted non-canonical axes: {sorted(seen - set(FINAL_AXES))}"
    print("[sider] 전체 축 커버리지 (SIDER가 단독-ADE로 문서화한 약물 수):")
    for ax in FINAL_AXES:
        n = ax_cnt.get(ax, 0)
        print(f"   {ax:26} {n:>5} drugs{'   <-- NONE (neither-alone filter is inert here)' if n == 0 else ''}")


if __name__ == "__main__":
    main()
