"""Find candidate pairs that come from a single fixed-dose product and remove them.

aou_fdc_detect.py -- 한 제품에서 나오는 쌍을 찾아 후보에서 뺀다.

    python scripts/aou_fdc_detect.py --report          # 찾기만, 아무것도 쓰지 않음
    python scripts/aou_fdc_detect.py                   # 찾고 exclusions 에 추가
    python scripts/aou_fdc_detect.py --min-share 0.05  # 문턱 조정
    python scripts/aou_fdc_detect.py --selftest        # BigQuery 없이 도는 스모크

무엇을 잡는가, 그리고 왜 이것이 교란이 아니라 대조의 붕괴인가.

이 실행에서 나온 히트 하나:

    betamethasone + clotrimazole -> myotoxicity   OR 1.68   p = 3.8e-10

betamethasone 과 clotrimazole 은 함께 처방된 두 약이 아니다. `betamethasone 0.5 MG/ML /
clotrimazole 10 MG/ML Topical Cream` -- 연고 한 통이다. AoU 에서 clotrimazole 조제행의 16.3%,
betamethasone 조제행의 12.5% 가 이 한 제품이다.

이것이 교란과 다른 이유는 대조군이 없어지기 때문이다. AB 계수의 참조군은 "둘 다 복용했으나 동시에는
아님" 이고, 복합제를 받은 사람은 정의상 100% 동시노출이다. 그래서 노출군은 "연고를 받은 사람",
참조군은 "두 성분을 따로따로 받은 사람" 이 된다 -- 임상적으로 전혀 다른 두 집단이고, 그 차이는
어떤 공변량으로도 조정되지 않는다. 게다가 복합제는 규제기관이 함께 쓰도록 승인한 조합이므로
"미발견 상호작용" 이라는 이 연구의 대상 자체가 아니다.

어떻게 찾는가. OMOP 에서 복합제는 성분마다 concept_ancestor 간선을 갖는다. 그래서 후보 성분 두 개
이상을 조상으로 갖는 descendant 를 찾으면 그것이 복합제다. 이름 매칭('/' 가 들어간 제품명 등)은
쓰지 않는다 -- 어휘가 대신 답해 주는 것을 문자열로 다시 추측할 이유가 없다.

문턱. 복합제가 존재한다는 것만으로는 부족하다. AoU 에 실제 조제가 있어야 오염이다. 그래서 두 성분
중 조제행이 적은 쪽 대비 복합제 조제행의 비율을 계산하고, 그 비율이 --min-share 이상인 쌍만 뺀다.
비율은 전부 출력하므로 문턱 아래의 쌍도 보인다.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

HOME = HERE.parent
SWEEP = HOME / "results" / "aou_sweep"
POOL = SWEEP / "pool.csv"
EXCL = SWEEP / "excluded_pairs.csv"
OUT = SWEEP / "fdc_products.csv"
KEY = ["drug_a", "drug_b", "axis"]
REASON = "fixed_dose_combination_detected"


def resolve(be, names: list[str]) -> dict[str, int]:
    """약물 이름 -> RxNorm Ingredient concept_id. 후보를 푸는 것과 같은 경로."""
    m = be.ingredients(names)
    if isinstance(m, pd.DataFrame):
        c = {c.lower(): c for c in m.columns}
        nm = c.get("nm") or c.get("name") or c.get("drug")
        cid = c.get("concept_id") or c.get("ingredient_id")
        return {str(r[nm]).lower(): int(r[cid]) for _, r in m.iterrows()}
    return {str(k).lower(): int(v) for k, v in dict(m).items()}


def find(be, ing: dict[str, int]) -> pd.DataFrame:
    """후보 성분을 2개 이상 갖는 제품과, 그 제품의 AoU 조제행 수."""
    back = {v: k for k, v in ing.items()}
    lit = ", ".join(str(int(v)) for v in sorted(set(ing.values())))
    if not lit:
        return pd.DataFrame(columns=["product_id", "product", "ing_ids", "n_rows"])
    # 1. 후보 성분 2개 이상을 조상으로 갖는 descendant = 복합제
    prod = be.q(f"""
        SELECT ca.descendant_concept_id AS product_id,
               ANY_VALUE(c.concept_name) AS product,
               ARRAY_AGG(DISTINCT ca.ancestor_concept_id) AS ing_ids
        FROM `{be.cdr}.concept_ancestor` ca
        JOIN `{be.cdr}.concept` c ON c.concept_id = ca.descendant_concept_id
        WHERE ca.ancestor_concept_id IN ({lit})
        GROUP BY ca.descendant_concept_id
        HAVING COUNT(DISTINCT ca.ancestor_concept_id) >= 2""")
    if not len(prod):
        return pd.DataFrame(columns=["product_id", "product", "ing_ids", "n_rows"])
    # 2. 그 제품들이 AoU 에 실제로 조제되었는가. 있어야 오염이다.
    plit = ", ".join(str(int(x)) for x in prod.product_id)
    used = be.q(f"""
        SELECT drug_concept_id AS product_id, COUNT(*) AS n_rows
        FROM `{be.cdr}.drug_exposure`
        WHERE drug_concept_id IN ({plit})
        GROUP BY 1""")
    prod = prod.merge(used, on="product_id", how="left")
    prod["n_rows"] = prod.n_rows.fillna(0).astype(int)
    prod["ings"] = [sorted(back[int(i)] for i in v if int(i) in back) for v in prod.ing_ids]
    return prod


def pair_shares(prod: pd.DataFrame, ing: dict[str, int], totals: dict[str, int]) -> pd.DataFrame:
    """성분쌍마다 복합제 조제행 수와, 적은 쪽 성분 대비 비율."""
    from itertools import combinations
    acc: dict[tuple, dict] = {}
    for _, r in prod.iterrows():
        if r.n_rows <= 0:
            continue
        for a, b in combinations(sorted(r.ings), 2):
            e = acc.setdefault((a, b), {"n_rows": 0, "products": []})
            e["n_rows"] += int(r.n_rows)
            e["products"].append(f"{r['product']} ({int(r.n_rows):,})")
    rows = []
    for (a, b), e in acc.items():
        denom = min(totals.get(a, 0), totals.get(b, 0))
        rows.append({"ing_a": a, "ing_b": b, "combo_rows": e["n_rows"],
                     "rows_a": totals.get(a, 0), "rows_b": totals.get(b, 0),
                     "share": (e["n_rows"] / denom) if denom else float("nan"),
                     "products": " | ".join(sorted(e["products"])[:3])})
    return pd.DataFrame(rows).sort_values("share", ascending=False) if rows else pd.DataFrame(
        columns=["ing_a", "ing_b", "combo_rows", "rows_a", "rows_b", "share", "products"])


def to_exclusions(pool: pd.DataFrame, bad: set[frozenset]) -> pd.DataFrame:
    """제외할 후보 행. 축과 무관하게 그 성분쌍 전체를 뺀다 -- 대조가 무너진 것은 축이 아니라 쌍이다."""
    hit = pool[[frozenset({str(r.drug_a).lower(), str(r.drug_b).lower()}) in bad
                for _, r in pool.iterrows()]]
    return hit[KEY].assign(reason=REASON)


def write_exclusions(new: pd.DataFrame) -> int:
    """기존 excluded_pairs.csv 에 더한다. 같은 행은 다시 넣지 않는다."""
    if EXCL.exists() and EXCL.stat().st_size:
        old = pd.read_csv(EXCL)
    else:
        old = pd.DataFrame(columns=KEY + ["reason"])
    for c in KEY + ["reason"]:
        if c not in old.columns:
            old[c] = pd.NA
    merged = pd.concat([old, new], ignore_index=True).drop_duplicates(subset=KEY, keep="first")
    added = len(merged) - len(old)
    EXCL.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(EXCL, index=False)
    return added


def selftest() -> int:
    """BigQuery 없이 -- 검출 논리와 제외 병합이 맞는가."""
    import tempfile
    fails = []

    def chk(n, c, d=""):
        print(f"  {'PASS' if c else 'FAIL'}  {n}")
        if not c:
            fails.append(f"{n}{': ' + d if d else ''}")

    print("=" * 88 + "\n aou_fdc_detect 스모크\n" + "=" * 88)

    print("\n[1] 제품 -> 성분쌍 전개")
    prod = pd.DataFrame([
        # Lotrisone: 두 후보 성분, 조제 있음 -> 잡혀야 한다
        {"product_id": 1, "product": "betamethasone/clotrimazole cream", "n_rows": 30_000,
         "ings": ["betamethasone", "clotrimazole"]},
        # 세 성분 복합제 -> 쌍 3개로 전개돼야 한다
        {"product_id": 2, "product": "a/b/c tablet", "n_rows": 500,
         "ings": ["a", "b", "c"]},
        # 복합제이지만 AoU 에 조제 0건 -> 오염이 아니다
        {"product_id": 3, "product": "ghost combo", "n_rows": 0,
         "ings": ["x", "y"]},
    ])
    tot = {"betamethasone": 246_061, "clotrimazole": 188_127,
           "a": 1_000, "b": 1_000, "c": 10_000, "x": 5, "y": 5}
    ps = pair_shares(prod, {}, tot)
    got = {frozenset({r.ing_a, r.ing_b}) for _, r in ps.iterrows()}
    chk(f"쌍 {len(ps)}개", len(ps) == 4, str(sorted(map(sorted, got))))
    chk("Lotrisone 잡힘", frozenset({"betamethasone", "clotrimazole"}) in got)
    chk("3성분 -> 3쌍", {frozenset({"a","b"}), frozenset({"a","c"}), frozenset({"b","c"})} <= got)
    chk("조제 0건 제품은 무시", frozenset({"x", "y"}) not in got)
    lot = ps[(ps.ing_a == "betamethasone") & (ps.ing_b == "clotrimazole")].iloc[0]
    chk(f"비율 = 적은 쪽 기준 {lot.share:.3f}", abs(lot.share - 30_000/188_127) < 1e-9,
        f"{lot.share} vs {30_000/188_127}")

    print("\n[2] 문턱 -- 개수가 아니라 판별을 검사한다")
    # 실제 비율: Lotrisone 30,000/188,127 = 0.159, a/b·a/c·b/c 는 500/1,000 = 0.50.
    # 개수를 손으로 적으면 또 틀린다 (0.10 에서 4개인데 2개로 적었다). 문턱이 두 무리를
    # 갈라내는지를 본다.
    def take(thr):
        return {frozenset({r.ing_a, r.ing_b}) for _, r in ps.iterrows() if r.share >= thr}
    LOT, AB = frozenset({"betamethasone", "clotrimazole"}), frozenset({"a", "b"})
    chk("0.01 -> 둘 다 포함", LOT in take(0.01) and AB in take(0.01))
    chk("0.20 -> Lotrisone(0.159) 만 탈락", LOT not in take(0.20) and AB in take(0.20),
        f"{sorted(map(sorted, take(0.20)))}")
    chk("0.60 -> 전부 탈락", take(0.60) == set())
    # 문턱을 정확히 그 쌍의 비율로 두면 >= 이므로 포함돼야 한다. round() 를 쓰면 반올림이
    # 위로 갈 때 경계가 밀려서 검사 자체가 틀린다 -- 정확한 float 을 그대로 쓴다.
    _lot = float(ps[(ps.ing_a == "betamethasone")].share.iloc[0])
    chk(f"경계 포함 (share == 문턱 {_lot:.6f})", LOT in take(_lot))
    chk("경계 바로 위는 배제", LOT not in take(_lot * (1 + 1e-12)))

    print("\n[3] 풀에서 제외행 만들기 -- 축 무관, 순서 무관")
    pool = pd.DataFrame({
        "drug_a": ["Betamethasone", "clotrimazole", "aspirin", "a"],
        "drug_b": ["Clotrimazole", "betamethasone", "warfarin", "b"],
        "axis":   ["myotoxicity", "QTc", "bleeding", "QTc"]})
    bad = {frozenset({"betamethasone", "clotrimazole"})}
    ex = to_exclusions(pool, bad)
    chk(f"{len(ex)}행 제외 (대소문자·순서 무관, 모든 축)", len(ex) == 2
        and set(ex.axis) == {"myotoxicity", "QTc"})
    chk("무관한 쌍은 남는다", not (ex.drug_a.str.lower() == "aspirin").any()
        and not (ex.drug_a.str.lower() == "a").any())
    chk("사유 기록", set(ex.reason) == {REASON})

    print("\n[4] 기존 제외 목록과 병합")
    with tempfile.TemporaryDirectory() as td:
        global EXCL
        keep, EXCL = EXCL, Path(td) / "excluded_pairs.csv"
        try:
            pd.DataFrame({"drug_a": ["x"], "drug_b": ["y"], "axis": ["QTc"],
                          "reason": ["skeleton_duplicate"]}).to_csv(EXCL, index=False)
            n1 = write_exclusions(ex)
            m = pd.read_csv(EXCL)
            chk(f"{n1}행 추가, 총 {len(m)}행", n1 == 2 and len(m) == 3)
            chk("기존 사유 보존", "skeleton_duplicate" in set(m.reason))
            n2 = write_exclusions(ex)
            chk("재실행이 중복을 만들지 않음", n2 == 0 and len(pd.read_csv(EXCL)) == 3)
        finally:
            EXCL = keep

    print("\n" + "=" * 88)
    if fails:
        print(f" 실패 {len(fails)}건")
        for f in fails:
            print("   - " + f)
        return 1
    print(" 전부 통과")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--report", action="store_true", help="찾기만 하고 쓰지 않음")
    ap.add_argument("--min-share", type=float, default=0.01,
                    help="적은 쪽 성분 조제행 대비 복합제 조제행 비율이 이 값 이상이면 제외 "
                         "(기본 0.01 = 1%%)")
    ap.add_argument("--pool", default=str(POOL))
    a = ap.parse_args()
    if a.selftest:
        return selftest()

    import aou_analysis as A                                             # noqa: PLC0415
    pool = pd.read_csv(a.pool)
    names = sorted({str(x).lower() for c in ("drug_a", "drug_b") for x in pool[c]})
    print("=" * 96)
    print(f" 복합제 검출   후보 {len(pool):,}행 · 고유 성분 {len(names):,}개   <- {Path(a.pool).name}")
    print("=" * 96)
    be = A.Backend()
    ing = resolve(be, names)
    print(f"  성분 해석 {len(ing)}/{len(names)}")

    prod = find(be, ing)
    live = prod[prod.n_rows > 0]
    print(f"  후보 성분 2개 이상을 갖는 제품 {len(prod)}개 중 AoU 조제가 있는 것 {len(live)}개")

    lit = ", ".join(str(int(v)) for v in sorted(set(ing.values())))
    tot_df = be.q(f"""
        SELECT ca.ancestor_concept_id AS ing_id, COUNT(*) AS n_rows
        FROM `{be.cdr}.drug_exposure` de
        JOIN `{be.cdr}.concept_ancestor` ca ON ca.descendant_concept_id = de.drug_concept_id
        WHERE ca.ancestor_concept_id IN ({lit})
        GROUP BY 1""")
    back = {v: k for k, v in ing.items()}
    totals = {back[int(r.ing_id)]: int(r.n_rows) for _, r in tot_df.iterrows()
              if int(r.ing_id) in back}

    ps = pair_shares(prod, ing, totals)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    ps.to_csv(OUT, index=False)
    print(f"  성분쌍 {len(ps)}개 -> {OUT.relative_to(HOME)}\n")
    if len(ps):
        print(f"  {'성분 A':<26}{'성분 B':<26}{'복합제행':>10}{'비율':>8}   대표 제품")
        print("  " + "-" * 110)
        for _, r in ps.iterrows():
            mark = "  <-- 제외" if r.share >= a.min_share else ""
            print(f"  {r.ing_a[:25]:<26}{r.ing_b[:25]:<26}{r.combo_rows:>10,}"
                  f"{r.share:>7.1%}   {r['products'][:52]}{mark}")

    bad = {frozenset({r.ing_a, r.ing_b}) for _, r in ps.iterrows() if r.share >= a.min_share}
    print(f"\n  문턱 {a.min_share:.1%} 이상 성분쌍 {len(bad)}개")
    if not bad:
        print("  뺄 것이 없습니다.")
        return 0
    new = to_exclusions(pool, bad)
    print(f"  후보 풀에서 해당하는 행 {len(new)}개 (축 포함)")
    for _, r in new.iterrows():
        print(f"      {r.drug_a} + {r.drug_b}  /  {r.axis}")
    if a.report:
        print("\n  --report 이므로 쓰지 않았습니다.")
        return 0
    n = write_exclusions(new)
    print(f"\n  {EXCL.relative_to(HOME)} 에 {n}행 추가 (중복 제외)")
    print("  다음 --run 부터 apply_corrections 가 이 행들을 뺍니다.")
    print("=" * 96)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
