#!/usr/bin/env python3
"""aou_axis_discover.py -- resolve the ADE axes against the CDR, audit them, and freeze them.

THE PROBLEM THIS REPLACES. Axis case definitions were exact concept-NAME lookups written from
memory. 13 of 37 names did not exist in the CDR: `Hematuria` is not a concept, `Hematuria syndrome`
(34,883 people) is; `Epistaxis` is not, `Bleeding from nose` (15,109) is. A name that misses raises
nothing and yields no events, so an axis dies silently and reads as merely rare -- which is exactly
what happened to QTc (53 people, below the EPV floor).

WHAT THIS DOES INSTEAD, in one pass over the CDR:

  1. RESOLVE   every standard Condition concept against each axis's include pattern
  2. AUDIT     apply the exclusion rules from aou_axis_defs and record, for EVERY concept, whether
               it was kept and WHICH RULE decided it
  3. COUNT     distinct people per concept and per axis, before and after exclusion
  4. PROBE     the Measurement domain for the QTc interval, which is where that axis now lives
  5. FREEZE    axis_concepts.json -- the concept-id sets the analysis actually uses

Step 2 is the point. The artifact is `axis_audit.csv`: a reviewer does not have to trust the case
definition, they can read which concepts it admitted, which it discarded, and the stated reason for
each. Definitions written as prose cannot be checked that way.

WHY FREEZE. Same reason washout_frozen.json exists: resolution needs the CDR, the analysis should
not re-resolve on every run, and a resolution that silently changes between runs is a result that
cannot be reproduced.

    python scripts/aou_axis_discover.py --build     # resolve + audit + freeze  (inside AoU)
    python scripts/aou_axis_discover.py --dry       # rules only, no CDR, runs anywhere
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from aou_axis_defs import (INCLUDE, ALL_AXES, CONDITION_AXES, DROPPED,      # noqa: E402
                           classify_descendant,
                           QTC_MEASUREMENT, LAB_AXES, compile_rules, classify)

OUT = HERE.parent / "results" / "aou"
MIN_EVENTS = 85          # EPV 5 x 17 covariates; the co-exposed gate, shown here only for scale


def sql_condition_concepts(cdr: str) -> str:
    """Every standard Condition concept, with multi-axis membership -- one row per (concept, axis).

    A CASE would assign each concept to the FIRST matching axis and hide that `Torsade de pointes`
    is both QTc and arrhythmia, or that a haemorrhagic ulcer is both bleeding and gi_irritation.

    WHY UNION ALL AND NOT UNNEST. The first version fanned the axes out with
    `FROM c, UNNEST([IF(REGEXP_CONTAINS(...), 'axis', NULL), ...]) WHERE axis IS NOT NULL`, which is
    BigQuery-only and so could never run at a replication site -- VUMC hit it on the first command
    it typed. UNION ALL is the same set: the UNNEST form emitted a 14-slot array per concept and
    discarded the NULLs, this emits only the matching rows per axis. Nothing downstream depends on
    row order (build() takes `sorted(set(...))` and per-axis `sorted(...)`), and it is the idiom
    sql_axis_people already uses two functions below.

    The `(?i)` flag is gone with it, and that is a no-op rather than a loosening: `nm` is
    LOWER(concept_name) and every include-pattern is lowercase. The assertion below is what keeps
    that true -- add an upper-case pattern later and this raises instead of silently under-matching.
    """
    upper = {ax: rx for ax, rx in INCLUDE.items() if any(c.isupper() for c in rx)}
    if upper:
        raise RuntimeError(
            f"include 패턴에 대문자가 있습니다: {sorted(upper)} -- 이 질의는 nm=LOWER(concept_name) "
            "에 대소문자 구분 매치를 하므로 대문자가 든 패턴은 영영 매치되지 않습니다. 패턴을 "
            "소문자로 바꾸거나, _regex_match 를 대소문자 무시 모드로 확장하세요.")
    from aou_analysis import _regex_match          # 지연 임포트: 순환 방지 (aou_routes 와 동일)
    arms = "\n    UNION ALL\n".join(
        f"    SELECT concept_id, concept_name, vocabulary_id, '{ax}' AS axis\n"
        f"      FROM c WHERE {_regex_match('nm', rx)}"
        for ax, rx in INCLUDE.items())
    return f"""
    WITH c AS (
      SELECT concept_id, concept_name, vocabulary_id, LOWER(concept_name) AS nm
      FROM `{cdr}.concept`
      WHERE domain_id = 'Condition' AND standard_concept = 'S'
    )
{arms}
    """


def sql_people(cdr: str, ids) -> str:
    lit = ", ".join(str(int(i)) for i in ids)
    return f"""
    SELECT condition_concept_id AS concept_id, COUNT(DISTINCT person_id) AS n_people
    FROM `{cdr}.condition_occurrence`
    WHERE condition_concept_id IN ({lit})
    GROUP BY 1"""


def sql_axis_people(cdr: str, axis_ids: dict) -> str:
    """Distinct people per axis. NOT the sum of per-concept counts -- one person with three
    bleeding concepts is one person, and summing would treble-count them."""
    arms = " UNION ALL ".join(
        f"SELECT '{ax}' AS axis, COUNT(DISTINCT person_id) AS n_people "
        f"FROM `{cdr}.condition_occurrence` "
        f"WHERE condition_concept_id IN ({', '.join(str(int(i)) for i in ids)})"
        for ax, ids in axis_ids.items() if ids)
    return arms


def sql_qtc(cdr: str) -> str:
    """The CORRECTED QT concepts, selected by LOINC code.

    The first version matched on the string "qt interval" and swept the UNCORRECTED QT in with the
    corrected one -- 38,899 of 82,874 measured rows, 47%. Rate correction is the whole content of
    "QTc": a raw QT of 500 ms is normal at 50 bpm and dangerous at 100, so thresholding the
    uncorrected interval partly measures heart rate, which several drugs under test also change.
    Selecting by code cannot drift the way a name match can."""
    lit = ", ".join("'" + c + "'" for c in QTC_MEASUREMENT["loinc_codes"])
    return f"""
    SELECT concept_id, concept_name, vocabulary_id, concept_code, standard_concept
    FROM `{cdr}.concept`
    WHERE domain_id = 'Measurement' AND vocabulary_id = 'LOINC'
      AND concept_code IN ({lit})
    ORDER BY concept_name"""


def sql_qtc_people(cdr: str, ids) -> str:
    """DISTINCT people above threshold across ALL QTc concepts.

    Summing the per-concept counts was wrong and inflated the figure: a patient whose ECG is
    reported with both a Bazett and a Fridericia correction appears under both concepts and was
    counted twice. Every Condition axis here already uses COUNT(DISTINCT person_id) for exactly
    this reason -- QTc was the one place the sum survived."""
    lit = ", ".join(str(int(i)) for i in ids)
    t = QTC_MEASUREMENT["threshold_ms"]
    op = QTC_MEASUREMENT["operator"]
    return f"""
    SELECT COUNT(DISTINCT person_id) AS n_people
    FROM `{cdr}.measurement`
    WHERE measurement_concept_id IN ({lit})
      AND value_as_number IS NOT NULL AND value_as_number {op} {t}"""


def sql_qtc_counts(cdr: str, ids) -> str:
    """Per-concept QTc counts and the two percentiles the unit gate reads.

    `median_ms` decides whether a concept is kept: the first probe found two concepts with median 0
    and p99 0--1, which store something other than milliseconds and can only ever contribute a
    denominator. So the percentile has to be real in every dialect, not merely parseable.

    The BigQuery-only spellings that were here (`APPROX_QUANTILES(...)[OFFSET(n)]` and
    `IF(cond, x, NULL)`) are now emitted by the dialect helpers. VUMC hit the first of them on the
    last step of `--build`, after the fourteen Condition axes had already resolved.
    """
    import aou_analysis as _A                                   # 지연 임포트: 순환 방지
    lit = ", ".join(str(int(i)) for i in ids)
    t = QTC_MEASUREMENT["threshold_ms"]
    prolonged = _A._count_distinct_if(f"value_as_number > {t}", "person_id")

    if _A._DIALECT == "bigquery":
        # All of Us 실행이 이 형태로 동결되었으므로 건드리지 않는다. 아래 창 함수 판과 값이
        # 완전히 같지는 않다 (APPROX_QUANTILES 는 근사, 아래는 정확) -- 단위 게이트의 판정은
        # 0.5 ms 냐 400 ms 냐를 가르는 것이라 그 차이에 좌우되지 않지만, 이미 발표된 동결
        # 집합을 재생성할 때 숫자가 흔들리지 않는 편이 낫다.
        return f"""
    SELECT measurement_concept_id AS concept_id,
           COUNT(DISTINCT person_id)                          AS n_measured,
           {prolonged}                                        AS n_prolonged,
           APPROX_QUANTILES(value_as_number, 100)[OFFSET(50)] AS median_ms,
           APPROX_QUANTILES(value_as_number, 100)[OFFSET(99)] AS p99_ms
    FROM `{cdr}.measurement`
    WHERE measurement_concept_id IN ({lit}) AND value_as_number IS NOT NULL
    GROUP BY 1 ORDER BY n_measured DESC"""

    # 그 외 전부. 창 함수는 sqlite(3.25+)·Postgres·Spark 가 모두 지원하고 근사가 아니라
    # 정확한 순서통계량을 준다. 상관 부질의를 쓰지 않는 이유는 sqlite 가 GROUP BY 아래
    # 두 단계 위의 외부 별칭까지 상관을 넓히지 못하기 때문이다 (실제로 그렇게 짰다가 걸렸다).
    return f"""
    WITH v AS (
      SELECT measurement_concept_id AS cid, person_id, value_as_number,
             ROW_NUMBER() OVER (PARTITION BY measurement_concept_id
                                ORDER BY value_as_number)      AS rn,
             COUNT(*)     OVER (PARTITION BY measurement_concept_id) AS n
      FROM `{cdr}.measurement`
      WHERE measurement_concept_id IN ({lit}) AND value_as_number IS NOT NULL
    )
    SELECT cid AS concept_id,
           COUNT(DISTINCT person_id)                           AS n_measured,
           {prolonged}                                         AS n_prolonged,
           MAX(CASE WHEN rn = CAST(n * 50 / 100 AS INTEGER) + 1
                    THEN value_as_number END)                  AS median_ms,
           MAX(CASE WHEN rn = CAST(n * 99 / 100 AS INTEGER) + 1
                    THEN value_as_number END)                  AS p99_ms
    FROM v GROUP BY 1 ORDER BY n_measured DESC"""


def sql_descendants(cdr: str, ids) -> str:
    """포함된 개념의 표준 Condition 자손. 계층 확장의 입력이다.

    build() 안에 인라인으로 있던 질의다. 구문 자체는 이식 가능하지만, 인라인이면
    vumc_replicate 의 SQL 감사가 닿지 못한다 -- 감사 밖에 남아 있던 질의가 두 번 연속
    VUMC 를 막았으므로 경로 위의 질의는 예외 없이 함수로 둔다.
    """
    lit = ", ".join(str(int(i)) for i in ids) or "0"
    return f"""
        SELECT ca.ancestor_concept_id AS anc, ca.descendant_concept_id AS concept_id,
               c.concept_name, c.vocabulary_id
        FROM `{cdr}.concept_ancestor` ca
        JOIN `{cdr}.concept` c ON c.concept_id = ca.descendant_concept_id
        WHERE ca.ancestor_concept_id IN ({lit})
          AND ca.descendant_concept_id != ca.ancestor_concept_id
          AND c.domain_id = 'Condition' AND c.standard_concept = 'S'"""


def dry() -> int:
    """Rules only. No CDR, so this runs on a laptop."""
    rules = compile_rules()
    print("=" * 100)
    print(f" AXIS DEFINITIONS -- {len(ALL_AXES)} axes "
          f"({len(CONDITION_AXES)} Condition + 1 Measurement)")
    print("=" * 100)
    for ax in CONDITION_AXES:
        from aou_axis_defs import EXCLUDE
        n_ex = len([1 for _, why in EXCLUDE.get(ax, []) if why])
        lab = "  +LAB" if ax in LAB_AXES else ""
        print(f"  {ax:<26} {n_ex} exclusion rule(s){lab}")
    q = QTC_MEASUREMENT
    print(f"  {'QTc':<26} Measurement domain: value {q['operator']} {q['threshold_ms']} ms")
    print(f"\n  DROPPED:")
    for ax, why in DROPPED.items():
        print(f"    {ax}: {why}")
    print("\n  (--build resolves these against the CDR and writes the audit)")
    return 0


def build() -> int:
    # SITE-AWARE. This used to call read_gbq directly, which meant the frozen axis sets could
    # only ever be built inside All of Us -- and a replication site that skipped this step got
    # aou_analysis's silent name-seed fallback instead, with different outcome definitions.
    # Routing through aou_analysis.Backend gives the same dialect handling as the analysis.
    import sys as _sys
    _sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    from aou_analysis import Backend as _BE
    try:
        _be = _BE()
    except SystemExit as e:
        print(str(e)); return 2
    cdr = _be.cdr
    OUT.mkdir(parents=True, exist_ok=True)
    rules = compile_rules()
    q = _be.q
    print(f"CDR = {cdr}\n")

    # ------------------------------------------------------------------ 1. resolve  2. audit
    con = q(sql_condition_concepts(cdr))
    verdicts = [classify(n, a, rules) for n, a in zip(con.concept_name, con.axis)]
    con["included"] = [v[0] for v in verdicts]
    con["reason"] = [v[1] for v in verdicts]

    # ------------------------------------------------------------------ 3. count
    ids = sorted(set(con.concept_id))
    print(f"[cdr] {len(ids):,} distinct concepts matched at least one axis; counting people...",
          flush=True)
    cnt = q(sql_people(cdr, ids)).set_index("concept_id").n_people
    con["n_people"] = con.concept_id.map(cnt).fillna(0).astype(int)

    seed_ids = {ax: sorted(con.loc[con.included & (con.axis == ax), "concept_id"])
                for ax in CONDITION_AXES}

    # ------------------------------------------------- 3b. descendant expansion, exclusion-filtered
    #
    # Name matching alone misses child concepts whose names do not repeat the axis word -- a
    # reviewer will ask about hierarchy expansion because it is standard OMOP phenotyping, and
    # "we matched strings" is not an answer.
    #
    # Descendants are why the old definition broke, though, so they are not trusted blindly: the
    # old seed `Renal impairment` dragged the whole CKD subtree in and made nephrotoxicity broader
    # than a bare name sweep. The fix is not to avoid the hierarchy, it is to run the SAME
    # exclusion rules over what the hierarchy adds. A child named `Chronic kidney disease stage 4`
    # is removed by the same `chronic` rule, with the same recorded reason, as if it had been found
    # by name. Include-matching is skipped for descendants -- being a child of an included concept
    # IS the inclusion argument -- but every exclusion still applies.
    desc = q(sql_descendants(cdr, [i for v in seed_ids.values() for i in v]))
    anc2axis = {}
    for ax, v in seed_ids.items():
        for i in v:
            anc2axis.setdefault(i, []).append(ax)
    add = []
    for _, r in desc.iterrows():
        for ax in anc2axis.get(r.anc, []):
            keep, why = classify_descendant(r.concept_name, ax, rules)
            add.append(dict(concept_id=int(r.concept_id), concept_name=r.concept_name,
                            vocabulary_id=r.vocabulary_id, axis=ax, included=keep, reason=why))
    if add:
        exp = pd.DataFrame(add).drop_duplicates(["concept_id", "axis"])
        exp = exp[~exp.set_index(["concept_id", "axis"]).index.isin(
            con.set_index(["concept_id", "axis"]).index)]          # name-matched rows already there
        if len(exp):
            newc = q(sql_people(cdr, sorted(set(exp.concept_id)))).set_index("concept_id").n_people
            exp["n_people"] = exp.concept_id.map(newc).fillna(0).astype(int)
            con = pd.concat([con, exp], ignore_index=True)
            print(f"[cdr] hierarchy added {len(exp):,} concept-axis rows not found by name "
                  f"({int(exp.included.sum()):,} kept, {int((~exp.included).sum()):,} excluded "
                  f"by the same rules)")

            # AUDIT THE EXPANSION ITSELF, not only what it produced.
            #
            # An earlier version of this block reported how many hierarchy rows failed their axis's
            # own include pattern. That number was always 100% and meant nothing: `exp` holds
            # precisely the concept-axis pairs NOT found by name, so failing the name test is what
            # put them here. The ratio was a tautology dressed as a check.
            #
            # What is actually worth showing is the LIST, ranked by people, because the hierarchy
            # does two opposite things at once and only inspection separates them. It rescued
            # `Hematochezia` (12,656) -- unmistakably a bleed whose name contains none of the
            # bleeding words, and the reason expansion exists. It also imported `Ulcerative
            # colitis` into gi_irritation and ~45,000 people of benign ectopy and bundle branch
            # block into arrhythmia. Both arrive by the same mechanism with the same silence.
            kept = exp[exp.included].sort_values("n_people", ascending=False)
            if len(kept):
                print(f"[cdr] largest concepts admitted ONLY by the hierarchy -- read these, they "
                      f"are the\n      rows where an ancestor link is the sole evidence:")
                for _, r in kept.head(12).iterrows():
                    print(f"        {r.n_people:>8,}  {r.axis:<24} {r.concept_name}")
                print(f"      ({len(kept):,} kept in total; full list in axis_audit.csv where "
                      f"reason starts 'included (descendant')")

    axis_ids = {ax: sorted(con.loc[con.included & (con.axis == ax), "concept_id"].unique())
                for ax in CONDITION_AXES}
    ap = q(sql_axis_people(cdr, axis_ids)).set_index("axis").n_people

    print("\n" + "=" * 104)
    print(" PER AXIS -- what the exclusion rules removed, and what is left")
    print("=" * 104)
    print(f"  {'axis':<26} {'concepts':>9} {'kept':>7} {'people(raw)':>12} {'people(kept)':>13}"
          f"  verdict")
    print("  " + "-" * 100)
    rows = []
    for ax in CONDITION_AXES:
        g = con[con.axis == ax]
        kept = g[g.included]
        raw_people = int(cnt.reindex(g.concept_id).fillna(0).sum())     # upper bound, double-counts
        n = int(ap.get(ax, 0))
        v = ("NO CONCEPTS" if kept.empty else
             f"below {MIN_EVENTS} -- dead for every pair" if n < MIN_EVENTS else
             "ceiling cleared -- may be testable for some pairs")
        print(f"  {ax:<26} {len(g):>9,} {len(kept):>7,} {raw_people:>12,} {n:>13,}  {v}")
        rows.append(dict(axis=ax, domain="Condition", n_concepts_matched=len(g),
                         n_concepts_kept=len(kept), n_people=n,
                         clears_ceiling=bool(n >= MIN_EVENTS)))
    print("  " + "-" * 100)

    print("\n" + "=" * 104)
    print(" WHAT THE EXCLUSIONS REMOVED -- top discarded concepts by people, per rule")
    print("=" * 104)
    dropped = con[~con.included & (con.n_people > 0)]
    for why, g in dropped.groupby("reason"):
        g = g.sort_values("n_people", ascending=False)
        print(f"\n  [{g.axis.iloc[0]}] {why[:88]}")
        print(f"      removes {len(g)} concept(s), largest:")
        for _, r in g.head(4).iterrows():
            print(f"        {r.n_people:>9,}  {r.concept_id:>9}  {r.concept_name}")

    # ------------------------------------------------------------------ 4. QTc probe
    print("\n" + "=" * 104)
    print(" QTc -- Measurement domain probe (Condition coding gave 53 people, below the floor)")
    print("=" * 104)
    qc = q(sql_qtc(cdr))
    print(f"  CORRECTED QT only, selected by LOINC code "
          f"{QTC_MEASUREMENT['loinc_codes']} -- {len(qc)} concept(s):")
    for _, r in qc.iterrows():
        print(f"    {r.concept_id:>9}  std={str(r.standard_concept):<4} {r.vocabulary_id:<8} "
              f"{r.concept_code:<12} {r.concept_name}")
    qtc_ids = sorted(qc[qc.standard_concept == "S"].concept_id)
    if qtc_ids:
        qv = q(sql_qtc_counts(cdr, qtc_ids))
        lo, hi = QTC_MEASUREMENT["plausible_median_ms"]
        print(f"\n  value distribution ({QTC_MEASUREMENT['operator']} "
              f"{QTC_MEASUREMENT['threshold_ms']} ms = event):")
        print(f"    {'concept':>9} {'measured':>10} {'prolonged':>10} {'median':>8} {'p99':>8}"
              f"  units")
        for _, r in qv.iterrows():
            ok = lo <= float(r.median_ms) <= hi
            print(f"    {r.concept_id:>9} {int(r.n_measured):>10,} {int(r.n_prolonged):>10,} "
                  f"{r.median_ms:>8.0f} {r.p99_ms:>8.0f}  {'ms' if ok else 'NOT ms -- DROPPED'}")

        # UNIT GATE. The first probe found two concepts with median 0 and p99 0-1: whatever they
        # store, it is not milliseconds, and a 500 ms threshold against them can only ever return
        # zero events while still contributing rows. A concept that cannot produce an event but
        # can produce a denominator is worse than an absent one.
        bad = qv[(qv.median_ms < lo) | (qv.median_ms > hi)]
        if len(bad):
            print(f"\n  DROPPED {len(bad)} concept(s) whose median is outside {lo:.0f}-{hi:.0f} ms "
                  f"-- not a millisecond scale:")
            for _, r in bad.iterrows():
                print(f"      {r.concept_id:>9}  median {r.median_ms:.1f}  "
                      f"({int(r.n_measured):,} measured, {int(r.n_prolonged):,} above threshold)")
        qtc_ids = sorted(set(qtc_ids) - set(int(i) for i in bad.concept_id))

        # DISTINCT, not the sum of the per-concept counts. One ECG reported with both a Bazett and
        # a Fridericia correction is one patient, and summing counted them twice.
        tot = int(q(sql_qtc_people(cdr, qtc_ids)).n_people.iloc[0]) if qtc_ids else 0
        naive = int(qv[qv.concept_id.isin(qtc_ids)].n_prolonged.sum())
        v = (f"below {MIN_EVENTS} -- dead for every pair" if tot < MIN_EVENTS
             else "ceiling cleared -- may be testable for some pairs")
        print(f"\n  QTc as a measurement: {tot:,} DISTINCT people ever above threshold  -> {v}")
        if naive != tot:
            print(f"  (summing the per-concept counts would have said {naive:,} -- "
                  f"{naive - tot:,} people are measured under more than one correction formula)")
        print(f"  (Condition coding gave 53. The gain is the whole reason this axis moved domain.)")
        rows.append(dict(axis="QTc", domain="Measurement", n_concepts_matched=len(qc),
                         n_concepts_kept=len(qtc_ids), n_people=tot,
                         clears_ceiling=bool(tot >= MIN_EVENTS)))
    else:
        print("\n  no STANDARD Measurement concept found -- QTc cannot be built here either")

    # ------------------------------------------------------------------ 5. freeze
    con.to_csv(OUT / "axis_audit.csv", index=False)
    frozen = dict(cdr=cdr, min_events=MIN_EVENTS,
                  dropped=DROPPED,
                  qtc=dict(QTC_MEASUREMENT, concept_ids=[int(i) for i in qtc_ids]),
                  labs=LAB_AXES,
                  condition=dict(sorted((a, [int(i) for i in v]) for a, v in axis_ids.items())),
                  summary=rows)
    (OUT / "axis_concepts.json").write_text(json.dumps(frozen, indent=1))
    alive = sum(r["clears_ceiling"] for r in rows)
    print("\n" + "=" * 104)
    print(f"  {alive} of {len(ALL_AXES)} axes clear the cohort ceiling "
          f"(serotonin_syndrome already dropped: {len(ALL_AXES)} = 16 - 1).")
    print(f"  The ceiling is cohort-wide. The gate that decides each test is {MIN_EVENTS} events "
          f"among the CO-EXPOSED,\n  which is smaller by orders of magnitude -- above the ceiling "
          f"is permission to try, not power.")
    print(f"\n  audit  -> {OUT / 'axis_audit.csv'}   (every concept, kept or not, with the rule)")
    print(f"  frozen -> {OUT / 'axis_concepts.json'}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--build", action="store_true", help="resolve + audit + freeze (needs the CDR)")
    g.add_argument("--dry", action="store_true", help="rules only, no CDR")
    a = ap.parse_args()
    return build() if a.build else dry()


if __name__ == "__main__":
    raise SystemExit(main())
