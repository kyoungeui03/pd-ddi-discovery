"""aou_relabel_emergence.py -- recompute `emergence` for the deployed pool after the SIDER fixes.

    python scripts/aou_relabel_emergence.py            # write the relabel table
    python scripts/aou_relabel_emergence.py --check    # compare only, write nothing
    python scripts/aou_relabel_emergence.py --allow-promote   # see below; OFF by default

WHY A SEPARATE TABLE AND NOT AN EDIT TO pool.csv.

`results/aou_sweep/pool.csv` is the file All of Us actually consumed. It is the provenance of every
fitted coefficient in the run and it must not change: rewriting it would make the committed inputs
disagree with the committed results and there would be no way to show which is which. So the
corrected labels go in their own artifact and `aou_rescan.py` applies them on top.

WHAT CHANGED UPSTREAM (all inside SIDER -- no second reference was added):
  * `torsade de pointes` (95 drugs) and `long qt syndrome` now reach QTc, not arrhythmia alone.
  * the neither-alone sieve is now a SUPERSET of the All of Us outcome rule on every axis but one
    (precompute_onsides._ALIGN; the exception is listed in ALIGN_ACCEPTED with its reason).
  * the MedDRA `Investigations` PT family (`Blood creatinine increased`, `Blood potassium
    increased`, `Blood creatine phosphokinase increased`, ...) is mapped.
  * drug names are resolved to the profile through a salt/ester/prodrug cascade, so
    `candesartan cilexetil` reaches `candesartan` instead of being recorded as undocumented.

THE ONE-WAY RULE, AND WHY IT IS NOT OPTIONAL.

Every fix above makes the sieve stricter, so the expected motion is emergent -> obvious: a drug we
now know documents the effect alone. That direction only WITHDRAWS claims and shrinks the
Bonferroni family, and needs no defence.

The name cascade can also move a row the other way -- a drug that was `unknown` because its name
did not resolve becomes covered, and if neither endpoint lists the axis the pair becomes
`emergent`. That would ADD tests to the emergent family after the results are known. Whatever the
merits of the correction, choosing to enlarge a tested set post hoc is not distinguishable from
selection, so it is refused by default: such rows are held at `unknown` and counted separately.
`--allow-promote` exists so the number can be inspected, never so a paper can quietly use it.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

HOME = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HOME / "scripts"))

POOL = HOME / "results" / "aou_sweep" / "pool.csv"
OUT = HOME / "results" / "aou_sweep" / "emergence_relabel.csv"
PROFILES = [HOME / "optimuskg" / "derived" / "sider_drug_axis_canon.parquet",
            HOME / "optimuskg" / "derived" / "sider_drug_axis.parquet"]

# Same closed list build_sider_axis / aou_analysis.ingredients use. A token is stripped only if the
# REMAINDER resolves, so no name is invented.
SALT = ("anhydrous", "hydrate", "monohydrate", "dihydrate", "sodium", "potassium", "calcium",
        "hcl", "hydrochloride", "sulfate", "sulphate", "maleate", "tartrate", "bitartrate",
        "besylate", "besilate", "mesylate", "fumarate", "hemifumarate", "succinate", "citrate",
        "acetate", "phosphate", "nitrate", "bromide", "chloride", "iodide", "gluconate", "lactate",
        "oxide", "xinafoate", "cilexetil", "medoxomil", "dipropionate", "propionate", "furoate",
        "acetonide", "valerate", "etexilate", "mofetil", "enacarbil", "lauroxil", "axetil",
        "proxetil", "pivoxil", "disoproxil")


EXCLUDE = HOME / "results" / "aou_sweep" / "excluded_pairs.csv"
RELABEL = OUT


def apply_corrections(t, *, quiet: bool = False):
    """Apply the emergence relabel and the exclusion list to a finished run's result table.

    THE ONE DEFINITION. This was written twice -- once in aou_sweep.py and once in aou_rescan.py --
    and two copies of a rule that decides which rows are reported is how the ledger and the hit
    list come to disagree about the same run. Both import it from here.

    Corrections are applied to the OUTPUT of a finished run rather than by editing pool.csv,
    because that file is the provenance of every fitted coefficient and must keep saying what All
    of Us actually consumed. The relabel is one-way by construction (see this module's docstring);
    the assertion below is the second place that is enforced, on the applied side, so a
    hand-edited relabel file cannot enlarge a tested family either.
    """
    say = (lambda *a: None) if quiet else print
    # ABSENCE IS ANNOUNCED. Both files are committed (see the .gitignore exception), so a missing
    # one means this checkout is stale or the workbench pull did not complete -- and a silent skip
    # would report the UNCORRECTED emergent set with nothing in the log to say so.
    for _f, _what in ((RELABEL, "emergence 재라벨"), (EXCLUDE, "제외 목록")):
        if not _f.exists():
            say(f"[correct] !! {_what} 파일 없음: {_f}  -- 보정 없이 진행합니다. "
                f"커밋된 파일이므로 없다면 체크아웃이 최신이 아닙니다.")
    if RELABEL.exists() and "emergence" in getattr(t, "columns", []):
        rl = pd.read_csv(RELABEL)
        # MEMBERSHIP, NOT COUNT. The first version of this asserted `post <= pre`, which a relabel
        # that moves one row out of `emergent` and one row in passes with the total unchanged --
        # and the tested family has still changed after the results were seen. Caught by
        # test_aou_corrections.py case 4. Compare the SETS.
        before = set(t.loc[t.emergence == "emergent", "candidate_id"])
        mp = dict(zip(rl.candidate_id, rl.emergence_new))
        hit = t.candidate_id.isin(mp)
        t = t.copy()
        t.loc[hit, "emergence"] = t.loc[hit, "candidate_id"].map(mp)
        after = set(t.loc[t.emergence == "emergent", "candidate_id"])
        say(f"[correct] emergence 재라벨 {RELABEL.name}: {int(hit.sum()):,}행 적용, "
            f"emergent {len(before):,} -> {len(after):,}")
        added = after - before
        assert not added, (f"재라벨이 {len(added)}행을 emergent 로 새로 넣었습니다 "
                           f"({sorted(added)[:5]}) -- 단방향 규칙 위반")
    if EXCLUDE.exists():
        ex = pd.read_csv(EXCLUDE)
        key = ["drug_a", "drug_b", "axis"]
        if all(c in t.columns for c in key):
            before = len(t)
            t = t.merge(ex[key].drop_duplicates().assign(_x=1), on=key, how="left")
            drop = t._x.eq(1)
            say(f"[correct] 제외 목록 {EXCLUDE.name}: {int(drop.sum()):,}행 제거 "
                f"({len(ex):,}개 쌍 규칙)")
            t = t[~drop].drop(columns=["_x"]).reset_index(drop=True)
            assert len(t) <= before
    return t


def load_profile() -> dict:
    """name -> (covered, axes). Canonical (salt-merged) file preferred, raw as fallback."""
    for p in PROFILES:
        if p.exists():
            d = pd.read_parquet(p)
            prof = {}
            for _, r in d.iterrows():
                nm = str(r["name"]).lower().strip()
                ax = r["axes"]
                ax = set(ax) if not isinstance(ax, str) else (set() if not ax else set(ax.split("|")))
                cov = bool(r["covered"]) if "covered" in d.columns else True
                c0, a0 = prof.get(nm, (False, set()))
                prof[nm] = (cov or c0, a0 | {str(x) for x in ax})
            print(f"[relabel] profile {p.name}: {len(prof):,} drugs")
            return prof
    raise SystemExit(f"SIDER 프로필이 없습니다: {[str(p) for p in PROFILES]}")


def resolve(nm: str, prof: dict) -> tuple:
    """(key, how). Exact match always wins; the cascade never overrides it."""
    nm = str(nm).lower().strip()
    if nm in prof:
        return nm, "exact"
    cur = nm
    for _ in range(3):
        parts = cur.rsplit(" ", 1)
        if len(parts) != 2 or parts[1] not in SALT:
            break
        cur = parts[0].strip()
        if cur in prof:
            return cur, f"salt-strip:{nm}->{cur}"
    return None, "unresolved"


def classify(a_key, b_key, axis, prof) -> str:
    if a_key is None or b_key is None:
        return "unknown"
    ca, aa = prof[a_key]
    cb, ab = prof[b_key]
    if not (ca and cb):
        return "unknown"
    return "obvious" if (axis in aa or axis in ab) else "emergent"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="비교만, 파일 쓰지 않음")
    ap.add_argument("--allow-promote", action="store_true",
                    help="emergent 로 승격되는 행을 허용 (기본 거부 -- docstring 참조)")
    a = ap.parse_args()

    pool = pd.read_csv(POOL)
    prof = load_profile()
    rows, promo = [], 0
    for r in pool.itertuples(index=False):
        ka, ha = resolve(r.drug_a, prof)
        kb, hb = resolve(r.drug_b, prof)
        new = classify(ka, kb, str(r.axis), prof)
        old = str(r.emergence)
        if new == "emergent" and old != "emergent":
            promo += 1
            if not a.allow_promote:
                new = old               # held; never enlarge a tested family after the fact
                ha = hb = "held(no-promote)"
        if new != old:
            rows.append(dict(candidate_id=r.candidate_id, drug_a=r.drug_a, drug_b=r.drug_b,
                             axis=r.axis, emergence_old=old, emergence_new=new,
                             resolve_a=ha, resolve_b=hb))
    d = pd.DataFrame(rows)

    print(f"\n[relabel] 풀 {len(pool):,}행 · 라벨 변경 {len(d):,}행")
    if len(d):
        print(d.groupby(["emergence_old", "emergence_new"]).size().to_string())
    n_e_old = int((pool.emergence == "emergent").sum())
    lost = int(((d.emergence_old == "emergent")).sum()) if len(d) else 0
    print(f"\n[relabel] emergent {n_e_old:,} -> {n_e_old - lost:,}  (-{lost:,}, "
          f"{100*lost/max(n_e_old,1):.1f}%)")
    if len(d):
        e = d[d.emergence_old == "emergent"]
        if len(e):
            print("[relabel] 축별 emergent 감소:")
            print(e.axis.value_counts().to_string())
    print(f"[relabel] 승격 후보(거부됨): {promo:,}행" if not a.allow_promote
          else f"[relabel] 승격 허용됨: {promo:,}행")

    # THE INVARIANT. Without --allow-promote nothing may enter `emergent`; the family can only
    # shrink. An assertion rather than a print, because this is the property that makes applying a
    # post-hoc relabel to an already-run analysis defensible at all.
    if not a.allow_promote and len(d):
        bad = d[d.emergence_new == "emergent"]
        assert len(bad) == 0, f"단방향 규칙 위반: {len(bad)}행이 emergent 로 승격됨"
    print("[relabel] 단방향 불변식 OK (emergent 는 줄어들기만 함)")

    if not a.check:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        d.to_csv(OUT, index=False)
        print(f"[relabel] -> {OUT}  ({len(d):,}행)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
