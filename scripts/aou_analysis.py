"""EHR association analysis, run identically at All of Us and VUMC (site set by DDI_SITE,
DDI_SQL_DIALECT and DDI_CDR). The paper uses the time-varying Cox model, `--model cox`,
implemented in aou_cox_tv.py; `--model logistic` is the earlier whole-cohort Firth model.

Executable side of AOU_DESIGN.md — runs inside the All of Us Researcher Workbench.

    python aou_analysis.py --resolve                        # step 1: resolve concepts, review, stop
    python aou_analysis.py --run --scenario S1_strict       # step 2: primary analysis
    python aou_analysis.py --run --scenario S2_broad        #         pre-specified secondary
    python aou_analysis.py --run --scenario S3_deep         #         pre-specified secondary

Read `results/aou/AOU_DESIGN.md` first. Everything here executes a plan that was frozen before any
All of Us result was seen; nothing in this file may change a threshold, an axis, or a window.

STRUCTURE, AND WHY IT IS SPLIT THIS WAY. All BigQuery access is behind `Backend`. The statistics --
building the design matrix, the EPV gate, Firth, Bonferroni -- are pure numpy on a plain DataFrame
and never touch the network. `--selftest` runs that half against synthetic data with a known answer,
so the analysis logic can be validated OUTSIDE the enclave, where iterating is cheap and no PHI is
involved. What cannot be checked outside is concept resolution, which is why `--resolve` is a
separate step whose output must be read by a human before `--run`.

CONCEPT IDS ARE NOT HARD-CODED. They are resolved from the live vocabulary at run time and printed.
Pasting IDs into a script is how a concept set silently becomes wrong when the vocabulary version
changes underneath it.
"""
from __future__ import annotations
import argparse, gc, json, math, os, resource, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from firth import firth_logit                                          # noqa: E402
from washout import washout_days, coverage                            # noqa: E402
# One calibration implementation for both venues. Verified byte-identical to the MIMIC functions
# it was lifted from, so `--calibration on` here reproduces ehr_validate's arithmetic exactly.
from empirical_null import calibrate as _calibrate, fit_null as _fit_null, mde as _mde  # noqa: E402

def _rss_gb() -> float:
    """Resident memory. Linux reports kB, macOS bytes -- the run target is Linux."""
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / (1024 ** 2) if sys.platform.startswith("linux") else r / (1024 ** 3)


HERE = Path(__file__).resolve().parents[1]
AOU = HERE / "results" / "aou"

EPV_MIN = 5
# MODEL SIZE: 11 parameters = intercept + A + B + AB + age + sex + 5 comorbidity flags.
#
# A 7-parameter form (the five flags collapsed to a 0-5 count) was implemented and REJECTED on
# measurement, not on taste. Simulation, 14 replicates, n=20,000, true beta_AB = 0.7:
#     comorbidities with no effect on the outcome   count +0.004   flags +0.004   (identical)
#     comorbidities with UNEQUAL effects            count -0.106   flags +0.030
# Collapsing to a count asserts that renal disease, diabetes, heart failure, liver disease and
# hypertension carry the same weight. Clinically they do not -- renal impairment dominates
# hyperkalemia while hypertension is near-irrelevant to it -- and the cost of asserting it anyway
# was a 15% attenuation of the true effect, plus worse precision (SD 0.054 vs 0.049). Note the
# comorbidities were INDEPENDENT of exposure in that simulation, so this is not confounding: it is
# the non-collapsibility of the odds ratio, which attenuates whenever a prognostic covariate is
# misspecified. Attenuation is conservative -- it cannot manufacture a finding -- but power is the
# binding constraint of this whole study, so paying 15% of the effect to save 20 events is a bad
# trade. Fixed at 11.
# TWO MORE TERMS, ADDED ON MEASUREMENT. `n_drugs` (distinct ingredients dispensed in the window)
# and `followup` (length of the observation window) both predict the EXPOSURE -- a patient on many
# drugs over a long window is mechanically more likely to have two intervals overlap -- and both
# predict the OUTCOME. That is the definition of a confounder, and for this estimand it is the
# dangerous kind. Simulation, 12 replicates, n=20,000, true beta_AB = 0.7:
#     polypharmacy unrelated to either            unadjusted 0.675   adjusted 0.675
#     predicts the outcome only                   unadjusted 0.595   adjusted 0.679
#     predicts BOTH exposure and outcome          unadjusted 1.064   adjusted 0.694
#     strong                                      unadjusted 1.293   adjusted 0.691
# Omitting it inflates the effect by 52-85% -- ANTI-conservative, i.e. it manufactures harm that
# is not there, unlike the comorbidity-count attenuation which merely hides it. Jeong et al. (2025)
# carry both ("total number of different drugs used", "total duration"); we had neither. Follow-up
# length works through the identical mechanism and is added on the same argument.
# intercept + A + B + AB + age + male + sex_other + race_black + race_other + n_drugs + followup
# + n_competing + 5 comorbidities.  Was 13 before race (2), sex_other (1) and n_competing (1).
# The bar rises with the parameter count BY DESIGN -- EPV is events-per-variable, so adjusting for
# more confounders costs power and that cost has to be paid, not hidden. 85 sits just above the
# MIMIC arm's 75 because AoU carries two more covariates (MIMIC has 15), which is arithmetic, not
# calibration -- the two venues were never tuned to agree.
N_PARAMS = 17
# THE GATE IS AN EVENTS-PER-VARIABLE RATIO, AND THE MODEL SIZE IS NOT A KNOB.
#
# An earlier sweep varied "N_PARAMS" to move the gate. That was mislabelled and a reviewer would
# have said so immediately: build_design emits 17 columns unconditionally, so running at
# "N_PARAMS = 11" did not fit an 11-parameter model -- it fitted the SAME 17-parameter model on 55
# events, i.e. at EPV 3.2. The parameter count is a fact about the design, not a setting.
#
# What can legitimately be varied is the ratio. Peduzzi et al. (1996) proposed 10; Vittinghoff &
# McCulloch (2007) relaxed it, finding 5-9 generally acceptable, with interval coverage -- not
# point-estimate bias -- degrading below 5. So EPV < 5 is a real sensitivity with a citation, and
# it is a WEAKER read rather than an equal one: a hit that appears only at EPV 3 rests on a fit
# whose confidence interval is known to under-cover.
MIN_EVENTS = math.ceil(EPV_MIN * N_PARAMS)     # 5 x 17 = 85
_DEF_N_PARAMS, _DEF_EPV_MIN = N_PARAMS, EPV_MIN   # frozen; see _DEF_COHORT below

# ==================================================================================================
# COHORT -- "full" (all five cells) or "both-exposed" (cells 4 and 5 only). AOU_DESIGN.md D6.
#
# WHY THE OPTION EXISTS. The full-cohort fit identifies b3 from cells 4 and 5 alone, but it reaches
# them through a constraint: log-odds(4) = b0 + b1 + b2, fitted from the never/A-only/B-only cells.
# Cell 4 is "took both, never together", which is enriched for deliberate physician avoidance and
# for sequences in which the event ENDED one drug -- exactly the population for which that
# log-additivity constraint is least likely to hold. AOU_DESIGN.md D6 simulated the cost at this
# design's cell sizes (200 replicates, true OR 2.0): with cell 4 half a log-odds off the constraint,
# the full-cohort b3 carries +0.23 log-OR of bias while the restricted fit stays at -0.005, for
# ~20% wider standard deviation.
#
# Restricting to A=1 & B=1 drops the constraint entirely -- b3 becomes log-odds(5) - log-odds(4)
# read directly off the two occupied cells. The A and B columns become constant and MUST be
# dropped: with the intercept they are collinear, which is a singular design, not a fit failure.
#
# THIS IS A SPECIFICATION, NOT A FILTER ON THE OUTCOME. Membership in cells 4 and 5 is decided by
# exposure alone; no event is consulted.
COHORT = "full"

# QTc-specific sensitivities. AOU_DESIGN.md D2. Both default to the primary analysis.
#
# QTC_COHORT = "measured" restricts the cohort, FOR QTc ROWS ONLY, to participants carrying at
# least one interpretable QTc value. The QTc event is `value > 500 ms`, so a participant who never
# had an ECG cannot have the event at any true risk -- and being co-exposed to two drugs is itself
# a marker of the care intensity that produces ECGs. Restricting to the measured makes the
# denominator people who were all eligible to be detected.
#
# QTC_FORMULA selects which rate-correction the value came from. The frozen set pools three LOINC
# concepts, and Bazett over-corrects at high heart rate (~+53 ms at 120 bpm relative to
# Fridericia) against a fixed 500 ms threshold -- so a pair whose co-exposed arm runs faster can
# clear the threshold on the correction alone.
QTC_COHORT = "all"
QTC_FORMULA = "pooled"

# ==================================================================================================
# THE ARGPARSE DEFAULTS ARE FROZEN COPIES, NOT THE LIVE GLOBALS.
#
# main() assigns COHORT/QTC_COHORT/QTC_FORMULA (and INDEX_DATE, ROUTE_POLICY) from the parsed
# arguments, so after one call the module global no longer holds the default -- it holds whatever
# that call chose. Writing `default=COHORT` therefore makes the SECOND main() in a process inherit
# the FIRST one's setting for any flag the caller omitted.
#
# Measured, not hypothesised: the smoke calls main() in-process, and a `--cohort both-exposed` run
# followed by a plain `--census` produced `census_..._bothexp.csv` -- the second run silently kept
# the restricted cohort and the reduced gate, and said so only in a filename. A single enclave
# invocation would never show this, which is exactly why it has to be closed here rather than
# noticed there.
_DEF_COHORT, _DEF_QTC_COHORT, _DEF_QTC_FORMULA = COHORT, QTC_COHORT, QTC_FORMULA
# LOINC codes as frozen in aou_axis_defs.QTC_MEASUREMENT: 8636-3 unspecified, 76635-2 Bazett,
# 76634-5 Fridericia.
QTC_FORMULA_LOINC = {"fridericia": ["76634-5"], "bazett": ["76635-2"]}


def design_width(n_params: int | None = None) -> int:
    """Columns build_design will actually emit under the current COHORT.

    THE GATE READS THIS, NOT N_PARAMS. EPV is events-per-VARIABLE, so a design that emits two
    fewer columns must be gated at two fewer variables or the two arms are held to different
    ratios -- which would make the restricted arm look better-powered than it is, in the one
    comparison whose whole purpose is that the two be read side by side."""
    n = N_PARAMS if n_params is None else n_params
    return n - 2 if COHORT == "both-exposed" else n


INDEX_YEAR = 2024                   # age reference; AoU person table carries year_of_birth only
BUFFER_DAYS = 14                    # DEFINED BUT NOT APPLIED -- see intervals(). Kept only
                                    # because the candidate CSV carries it as metadata.
ALPHA = 0.05

# Seed terms per axis. Expanded to standard-vocabulary descendants inside AoU; the resolved sets
# are printed by --resolve and must be reviewed before --run.
# SEEDS AND LAB RULES COME FROM THE REGISTRY (scripts/ehr_axes.py), which carries all 16
# canonical axes and both venues' ascertainment in one object. This module defined NINE while
# aou_export_candidates emitted candidates on TWELVE, so arrhythmia / gi_irritation /
# hypertension were exported, resolved to no concept set, and returned `unresolved` after
# occupying a slot in the Bonferroni denominator. AOU_DESIGN.md section 3 defines all three;
# the registry implements them from that frozen table.
from ehr_axes import AOU_SEEDS as AXIS_SEEDS, AOU_LABS as AXIS_LABS  # noqa: E402
from ehr_axes import AOU_HIGH_ASCERTAINMENT_RISK                     # noqa: E402
# THE `liver` SEED WAS A MEASUREMENT ANSWER, NOT A DIAGNOSIS, AND IT COST A WHOLE RUN.
#
# "Liver disease" exists in the CDR exactly once, as concept 21499348 in the `Meas Value` domain
# with class `Answer` -- a value someone can select on a questionnaire, not a condition anyone is
# ever diagnosed with. condition_seeds filters to `domain_id = 'Condition'`, so the name resolved
# to NOTHING, `ids_` was empty, and the code took its silent branch: `cm_dates["liver"] = set()`.
# Every participant then got cm_liver = 0, which is a CONSTANT COLUMN, which makes X'WX singular,
# which makes Firth's penalty log|X'WX| = -inf, which makes the very first Newton step
# unacceptable -- so beta came back exactly 0.0 with p = NaN on all 1,079 fitted pairs, in all
# four rungs, after eight hours. Nothing raised. Verified by reproduction: a design with one
# all-zero column gives slogdet sign 0, _loglik_pen = -inf, beta 0.0, p nan, converged False --
# the same signature the run produced.
#
# `Chronic liver disease` (4212540) is the analogue of the other four: a standard SNOMED Disorder
# at the same level of generality, 121 descendants, 29,798 participants (7.4%) in this CDR.
# `Disorder of liver and/or biliary tract` (1244824) reaches 101,025 but includes gallbladder
# disease, which is not hepatic impairment and not what this covariate is adjusting for.
COMORBID = {
    "renal":        ["Chronic kidney disease"],
    "diabetes":     ["Diabetes mellitus"],
    "heart_failure": ["Heart failure"],
    "liver":        ["Chronic liver disease"],
    "hypertension": ["Hypertensive disorder"],
}


# --------------------------------------------------------------------------- BigQuery access
# SITE / DIALECT. All of Us and VUMC are both OMOP, so every query below is OMOP-standard and
# the analysis needs no per-site branch. Exactly THREE things are engine-specific, and each has one
# helper here so that not one line of the statistics differs between sites -- a replication that ran
# different code would not be a replication:
#
#   backticks       table names are written `{cdr}.name`; _translate strips them
#   date + N days   BigQuery INTERVAL, sqlite date(), Spark date_add(), ANSI date + int  -> _dateadd
#   regex match     BigQuery REGEXP_CONTAINS, Spark RLIKE, Postgres ~, sqlite REGEXP     -> _regex_match
#
# WHY spark IS A DIALECT OF ITS OWN AND NOT "ansi". VUMC reads its OMOP through Databricks, and site
# policy there blocks the access-token issuance that DDI_DB_URL (SQLAlchemy) needs -- so the query
# has to go through spark.sql. Spark is NOT ANSI for either construct above: it has no `~` operator
# for regex, and Postgres in turn spells the word boundary `\y` where Spark (Java regex) spells it
# `\b`. Two of the axis include-patterns use `\b`. Folding Spark into "ansi" would therefore not
# fail loudly -- it would silently change the case definition of CNS_depression and myotoxicity,
# which is the one class of error this whole module is built to prevent.
_SITE = os.environ.get("DDI_SITE", "aou").strip().lower()
_DIALECT = os.environ.get("DDI_SQL_DIALECT", "bigquery" if _SITE == "aou" else "ansi").strip().lower()
_DB_URL = os.environ.get("DDI_DB_URL", "")
_DIALECTS = ("bigquery", "ansi", "sqlite", "spark")
# THE ONE NON-STANDARD COLUMN. All of Us records sex at birth in `person.sex_at_birth_concept_id`,
# which is an AoU extension; OMOP CDM v5.4 has only `gender_concept_id`. Every other column this
# module reads is standard, so this is the single place a replication site has to be told about.
# The two are not the same construct, and that difference belongs in the paper rather than in a
# silent fallback -- so the column in use is printed on every run.
_SEX_COL = os.environ.get(
    "DDI_SEX_COLUMN", "sex_at_birth_concept_id" if _SITE == "aou" else "gender_concept_id")


def _dateadd(col: str, days_expr: str) -> str:
    """`col` + `days_expr` days, in the configured dialect. One call site (drug end dates)."""
    if _DIALECT == "bigquery":
        return f"DATE_ADD({col}, INTERVAL CAST({days_expr} AS INT64) DAY)"
    if _DIALECT == "sqlite":
        return f"date({col}, '+' || CAST({days_expr} AS INTEGER) || ' days')"
    if _DIALECT == "spark":
        # Spark accepts `date + int` in permissive mode but rejects it under spark.sql.ansi.enabled,
        # which Databricks turns on by default on newer runtimes. date_add() is accepted in both.
        return f"date_add({col}, CAST({days_expr} AS INT))"
    return f"CAST({col} AS DATE) + CAST({days_expr} AS INTEGER)"       # ANSI / Postgres


def _are(pat: str) -> str:
    """A BigQuery/Java regex rewritten for Postgres AREs.

    Postgres spells the word boundary `\\y`; `\\b` inside an ARE means backspace, so leaving it
    alone does not raise -- it just stops matching, and an axis quietly loses the concepts that
    needed the boundary. Only two include-patterns use it (CNS_depression's `\\bcoma\\b` and
    myotoxicity's `\\bmyopath`), which is exactly why this has to be mechanical rather than
    remembered.
    """
    return pat.replace(r"\b", r"\y")


def _datediff(end: str, start: str) -> str:
    """`end` 에서 `start` 를 뺀 일수. DATE_DIFF 는 BigQuery 문법이다."""
    if _DIALECT == "bigquery":
        return f"DATE_DIFF({end}, {start}, DAY)"
    if _DIALECT == "spark":
        return f"datediff({end}, {start})"
    if _DIALECT == "sqlite":
        return f"CAST(julianday({end}) - julianday({start}) AS INTEGER)"
    return f"(CAST({end} AS DATE) - CAST({start} AS DATE))"            # ANSI / Postgres


def _pct_scalar(expr: str, p: int, frm: str, where: str) -> str:
    """GROUP BY 가 없는 질의에서 쓰는 `expr` 의 `p` 분위 스칼라 부질의.

    창 함수 두 개로 순서통계량을 직접 집어 오므로 방언 분기가 필요 없다. bigquery 에서도
    APPROX_QUANTILES 대신 이것을 쓴다 -- 진단 출력이라 동결된 산출물이 걸려 있지 않고,
    한 가지 형태만 두는 편이 낫다. (동결 집합의 단위 게이트는 aou_axis_discover 쪽이며
    그쪽은 BigQuery 형태를 그대로 유지한다.)
    """
    return (f"(SELECT _v FROM (SELECT {expr} AS _v, "
            f"ROW_NUMBER() OVER (ORDER BY {expr}) AS _rn, COUNT(*) OVER () AS _n "
            f"FROM {frm} WHERE {where}) WHERE _rn = CAST(_n * {p} / 100 AS INTEGER) + 1)")


def _countif(cond: str) -> str:
    """COUNT of rows where `cond` holds. BigQuery's COUNTIF has no portable spelling.

    Spark writes it `count_if`, Postgres and sqlite have neither. SUM(CASE ...) is the form every
    engine here accepts and returns the same integer. Kept as a helper rather than spelled out at
    each call site because the NULL branch matters: SUM over an empty group is NULL, not 0, so the
    ELSE 0 is load-bearing wherever a zero count must stay a number.
    """
    return f"SUM(CASE WHEN {cond} THEN 1 ELSE 0 END)"


def _count_distinct_if(cond: str, col: str) -> str:
    """COUNT(DISTINCT col) restricted to rows where `cond` holds.

    `IF(cond, col, NULL)` is BigQuery and Spark only. CASE without ELSE yields NULL, and COUNT
    DISTINCT ignores NULLs in every dialect here, so this is the portable equivalent.
    """
    return f"COUNT(DISTINCT CASE WHEN {cond} THEN {col} END)"


def _percentile(expr: str, p: int, sqlite_ctx: tuple | None = None) -> str:
    """The `p`-th percentile (0-100) of `expr` within the current GROUP BY group.

    THIS IS NOT A DIAGNOSTIC COLUMN. aou_axis_discover uses the median it returns as a UNIT GATE:
    a QTc concept whose median falls outside the plausible millisecond range is dropped from the
    frozen set, because a concept storing something other than milliseconds cannot produce an event
    at a 500 ms threshold but can still contribute a denominator. A dialect that quietly returned
    NULL here would fail that comparison, drop every concept, and read as "this CDR has no QTc".

    sqlite has no percentile function at all, so `sqlite_ctx` supplies (table, key_column, where)
    and the helper builds the ordered-offset correlated subquery instead. Passing no context on
    sqlite raises rather than emitting something that parses and means nothing.
    """
    if _DIALECT == "bigquery":
        return f"APPROX_QUANTILES({expr}, 100)[OFFSET({p})]"
    if _DIALECT == "spark":
        return f"percentile_approx({expr}, {p / 100})"
    if _DIALECT == "sqlite":
        if not sqlite_ctx:
            raise RuntimeError(
                f"_percentile({expr!r}, {p}) 에 sqlite 대체 경로가 없습니다. sqlite 에는 백분위수 "
                "함수가 없으므로 (table, key_column, where) 를 넘겨 주세요.")
        tbl, key, where = sqlite_ctx
        return (f"(SELECT _q.{expr} FROM {tbl} _q "
                f"WHERE _q.{key} = _m.{key} AND {where.replace('value_as_number', '_q.' + expr)} "
                f"ORDER BY _q.{expr} "
                f"LIMIT 1 OFFSET (SELECT CAST(COUNT(*) * {p} / 100 AS INTEGER) FROM {tbl} _r "
                f"WHERE _r.{key} = _m.{key} AND "
                f"{where.replace('value_as_number', '_r.' + expr)}))")
    return f"percentile_cont({p / 100}) WITHIN GROUP (ORDER BY {expr})"   # ANSI / Postgres


def _regex_match(col: str, pat: str, negate: bool = False) -> str:
    """`col` matches `pat`, in the configured dialect. Returns a parenthesised boolean expression.

    THE PATTERN IS NEVER REWRITTEN except for the Postgres boundary above -- the case definitions
    are the study's outcome definitions, so a dialect helper that "helpfully" normalised them would
    be changing results, not porting them.

    NULL HANDLING IS THE CALLER'S JOB. `NOT (NULL ~ p)` is NULL, not TRUE, so a negated match drops
    rows with a NULL column in every dialect here. Both call sites COALESCE to '' before calling;
    see aou_routes.sql_filter, which documents why that mattered.
    """
    p = pat.replace("'", "''")
    if _DIALECT == "bigquery":
        e = f"REGEXP_CONTAINS({col}, r'{p}')"
    elif _DIALECT == "spark":
        e = f"{col} RLIKE '{p}'"
    elif _DIALECT == "sqlite":
        # sqlite has no built-in REGEXP; Backend._connect registers one backed by Python's `re`,
        # which is what lets the offline smoke test exercise these queries for real.
        e = f"{col} REGEXP '{p}'"
    else:
        e = f"{col} ~ '{_are(p)}'"                                      # ANSI / Postgres
    return f"(NOT ({e}))" if negate else f"({e})"


class Backend:
    """Every query the analysis makes. Isolated so the statistics can be tested without it."""

    def __init__(self):
        if _DIALECT not in _DIALECTS:
            raise SystemExit(f"DDI_SQL_DIALECT={_DIALECT!r} -- 허용값 {_DIALECTS}")
        self.cdr = os.environ.get("DDI_CDR") or os.environ.get("WORKSPACE_CDR")
        if not self.cdr:
            raise SystemExit(
                "CDR 스키마가 설정되지 않았습니다. All of Us 안에서는 WORKSPACE_CDR 이, 다른\n"
                "사이트(VUMC 등)에서는 DDI_CDR 이 OMOP 스키마 이름을 담아야 합니다.\n"
                "통계 로직만 검증하려면 --selftest 를 쓰세요.")
        self._conn = None

    # ---------------------------------------------------------------- 방언 변환
    # 다시 쓰는 것: BigQuery 의 명시적 DISTINCT 집합 연산자. ANSI 는 기본이 DISTINCT 라
    # 수식어를 붙이면 문법 오류다.
    _REWRITE = (("INTERSECT DISTINCT", "INTERSECT"),
                ("UNION DISTINCT", "UNION"),
                ("EXCEPT DISTINCT", "EXCEPT"))
    # 다시 쓰지 않고 거부하는 것: 의미가 방언마다 갈려 기계적으로 옮길 수 없다.
    # COUNTIF / DATE_DIFF / [OFFSET( 는 나중에 추가되었다. 셋 다 Spark 에도 Postgres 에도
    # 없는데 목록에 없어서 조용히 통과했고, APPROX_QUANTILES 만 걸리는 바람에 VUMC 가
    # --build 의 마지막 단계에서 멈췄다. 목록은 아는 것만 잡는다는 위 주석이 그대로 실증되었다.
    _BQ_ONLY = ("QUALIFY ", "_TABLE_SUFFIX", "ARRAY_AGG(", "SAFE_CAST(", "SAFE_DIVIDE(",
                "UNNEST(", "PARSE_DATE(", "FORMAT_DATE(", "REGEXP_CONTAINS(", "INT64",
                "APPROX_", "GENERATE_", "STRUCT<", "COUNTIF(", "DATE_DIFF(", "[OFFSET(")

    def _translate(self, sql: str) -> str:
        """BigQuery 로 쓰인 SQL 을 대상 방언으로 옮긴다. 실패하면 조용히 넘기지 않고 멈춘다.

        표 참조가 전부 `{cdr}.name` 형태의 백틱 인용이라 기계적으로 벗길 수 있다. 벗긴 뒤에도
        백틱이 남아 있거나 옮길 수 없는 구문이 보이면, 그대로 보내는 대신 예외를 던진다 --
        잘못된 SQL 이 원격에서 나는 오류는 원인을 짚기 어렵다.

        _BQ_ONLY 목록만 믿지 말 것. 첫 판에는 INTERSECT DISTINCT 가 목록에 없어서 정적 감사가
        통과했는데 sqlite 에서 실제로 돌리자 문법 오류가 났다. 목록은 아는 것만 잡는다 --
        vumc_replicate.py --smoke 가 합성 OMOP 에 실제로 질의를 던지는 이유가 그것이다.
        """
        if _DIALECT == "bigquery":
            return sql
        out = sql.replace("`", "")
        if "`" in out:
            raise RuntimeError("백틱이 남았습니다 -- 방언 변환 불완전")
        import re as _re
        for a_, b_ in self._REWRITE:
            out = _re.sub(_re.escape(a_), b_, out, flags=_re.IGNORECASE)
        up = out.upper()
        bad = [k for k in self._BQ_ONLY if k in up]
        if bad:
            raise RuntimeError(f"옮길 수 없는 BigQuery 구문이 남았습니다: {bad}")
        return out

    def _connect(self):
        if self._conn is not None:
            return self._conn
        if _DIALECT == "sqlite":
            import re as _re
            import sqlite3
            self._conn = sqlite3.connect(_DB_URL or ":memory:")
            # sqlite ships the REGEXP *operator* but no implementation, so `x REGEXP p` raises
            # "no such function" until one is registered. Registering it is what turns the offline
            # smoke test from a check that a file exists into a check that the query runs.
            self._conn.create_function(
                "regexp", 2,
                lambda p, s: 0 if s is None else int(_re.search(p, str(s)) is not None))
        else:
            if not _DB_URL:
                raise SystemExit("DDI_DB_URL 이 필요합니다 (SQLAlchemy 접속 문자열).")
            from sqlalchemy import create_engine
            self._conn = create_engine(_DB_URL)
        return self._conn

    def _spark(self):
        """The active SparkSession. Databricks/EMR provide one; otherwise we ask for it.

        VUMC reaches its OMOP tables this way because site policy blocks the access-token issuance
        that a SQLAlchemy DDI_DB_URL would need. This is a transport, not an analysis branch: the
        SQL handed to spark.sql is the same string every other dialect gets from _translate.
        """
        if self._conn is not None:
            return self._conn
        try:
            from pyspark.sql import SparkSession
        except ImportError:
            raise SystemExit(
                "DDI_SQL_DIALECT=spark 인데 pyspark 를 임포트할 수 없습니다.\n"
                "Databricks 노트북/클러스터 안에서 실행하거나, 다른 방언을 지정하세요.")
        self._conn = SparkSession.builder.getOrCreate()
        return self._conn

    def q(self, sql: str) -> pd.DataFrame:
        sql = self._translate(sql)
        if _DIALECT == "bigquery":
            return pd.read_gbq(sql, dialect="standard", progress_bar_type=None)
        if _DIALECT == "spark":
            return self._spark().sql(sql).toPandas()
        return pd.read_sql(sql, self._connect())

    def _ing_exact(self, names, classes, standard_only=True) -> pd.DataFrame:
        lit = ", ".join("'" + str(n).replace("'", "''").lower() + "'" for n in sorted(set(names)))
        cls = ", ".join("'" + c + "'" for c in classes)
        std = "AND standard_concept = 'S'" if standard_only else ""
        return self.q(f"""
            SELECT LOWER(concept_name) AS nm, concept_id, concept_name
            FROM `{self.cdr}.concept`
            WHERE vocabulary_id = 'RxNorm' AND concept_class_id IN ({cls})
              {std} AND LOWER(concept_name) IN ({lit})""")

    def descendant_counts(self, concept_ids) -> dict:
        """concept_id -> how many OTHER concepts roll up to it in concept_ancestor.

        THE GUARD THAT WAS MISSING, AND THE REASON 19.3% OF THE POOL VANISHED. A name can resolve
        to a concept that exists and is still useless. exposure_intervals_batch joins
        drug_exposure to concept_ancestor on `descendant_concept_id = de.drug_concept_id` and
        labels by `ancestor_concept_id`, so an ingredient with no descendants retrieves nothing.
        `Precise Ingredient` (RxNorm PIN -- `alendronic acid`, `fluticasone propionate`) is not an
        ancestor of clinical drug concepts, so all 22 of 22 ingredients the old Precise-Ingredient
        pass "rescued" produced zero exposures and every candidate touching them was recorded
        `unresolved`. The resolution counter said 29 -> 3; the data said otherwise.

        Self is excluded because concept_ancestor contains every concept as its own descendant at
        level 0, so a count that includes it is 1 for a dead concept and cannot separate the cases.
        """
        ids = sorted({int(c) for c in concept_ids})
        if not ids:
            return {}
        lit = ", ".join(str(c) for c in ids)
        r = self.q(f"""
            SELECT ancestor_concept_id AS cid, COUNT(*) AS n
            FROM `{self.cdr}.concept_ancestor`
            WHERE ancestor_concept_id IN ({lit})
              AND descendant_concept_id != ancestor_concept_id
            GROUP BY 1""")
        return {int(a): int(b) for a, b in zip(r.cid, r.n)}

    def precise_to_ingredient(self, names) -> pd.DataFrame:
        """`Precise Ingredient` name -> the standard `Ingredient` it is a form of.

        VOCABULARY-DRIVEN RATHER THAN NAME SURGERY. `fluticasone propionate` has no `-ic acid` to
        rewrite and no hydration state to strip; the only thing connecting it to `fluticasone` is
        concept_relationship. Reading the relationship also makes the substitution auditable --
        the log names both concepts, so a reader can check that the molecule was not swapped.

        No relationship_id filter: RxNorm files this as 'Form of' in some releases and
        'Precise ingredient of' in others, and constraining the TARGET to a standard Ingredient is
        the property that matters. Names with more than one candidate are reported, not guessed.
        """
        want = sorted({str(n).strip().lower() for n in names})
        if not want:
            return pd.DataFrame(columns=["nm", "concept_id", "concept_name"])
        lit = ", ".join("'" + n.replace("'", "''") + "'" for n in want)
        return self.q(f"""
            SELECT DISTINCT LOWER(pin.concept_name) AS nm,
                   ing.concept_id, ing.concept_name
            FROM `{self.cdr}.concept` pin
            JOIN `{self.cdr}.concept_relationship` cr ON cr.concept_id_1 = pin.concept_id
            JOIN `{self.cdr}.concept` ing ON ing.concept_id = cr.concept_id_2
            WHERE pin.vocabulary_id = 'RxNorm'
              AND pin.concept_class_id = 'Precise Ingredient'
              AND LOWER(pin.concept_name) IN ({lit})
              AND ing.vocabulary_id = 'RxNorm'
              AND ing.concept_class_id = 'Ingredient'
              AND ing.standard_concept = 'S'
              AND cr.invalid_reason IS NULL""")

    def ingredients(self, names) -> pd.DataFrame:
        """name -> RxNorm concept_id, resolved by strategies tried in order and VALIDATED.

        PASS 1 IS THE OLD BEHAVIOUR AND IS NEVER OVERRIDDEN: exact name against standard RxNorm
        `Ingredient`. Later strategies run only on what is still unresolved.

        WHAT CHANGED, AND WHY. The previous version tried `Precise Ingredient` SECOND and accepted
        whatever it matched. That was wrong twice over. It is wrong on the merits -- a PIN has no
        descendants in concept_ancestor, so exposure_intervals_batch retrieves nothing for it --
        and it is wrong in ORDER, because matching `alendronic acid` as a PIN consumed the name
        before the `-ic acid -> -ate` strategy could turn it into `alendronate`, which is a real
        Ingredient with real exposures. Measured on the AoU census: all 22 non-trivially-missing
        ingredients it "rescued" returned zero exposures, and the 1,320 candidate rows touching
        them (19.3% of the pool) were recorded `unresolved` -- including 56 of the 57 hypertension
        rows and 27 of the 28 myelosuppression rows, which is why those axes looked dead.

        So: name-rewriting strategies that target `Ingredient` come FIRST, the PIN is mapped to
        its Ingredient through concept_relationship rather than used directly, and EVERY match is
        checked for descendants before it is accepted. A match with no descendants is not a
        resolution; it is a silent hole, and it now falls through to the next strategy instead.

          * SALT AND ESTER FORMS are `Precise Ingredient`: fluticasone propionate,
            medroxyprogesterone acetate, clobetasol propionate, beclomethasone dipropionate,
            testosterone enanthate, fluocinolone acetonide.  -> mapped via concept_relationship.
          * OUR NAMES CARRY A HYDRATION STATE the vocabulary does not: `saxagliptin anhydrous`,
            `lisinopril anhydrous`, `mercaptopurine anhydrous`, `canagliflozin anhydrous`.
          * ACID/SALT NAMING DIFFERS: `alendronic acid` is `alendronate`, `ibandronic acid` is
            `ibandronate`, `clorazepic acid` is `clorazepate`, `ethacrynic acid` is `ethacrynate`.
        """
        import re as _re
        want = {str(n).strip().lower() for n in names}
        rows_out, left = [], set(want)

        def _accept(label, cand):
            """cand: {original_name: (concept_id, concept_name)}. Keep only what has descendants."""
            nonlocal left
            cand = {k: v for k, v in cand.items() if k in left}
            if not cand:
                return
            try:
                counts = self.descendant_counts([c for c, _ in cand.values()])
            except Exception as e:
                print(f"[resolve] '{label}' 후손 검증 실패 ({type(e).__name__}: {e}); "
                      f"검증 없이 채택하지 않고 건너뜁니다", flush=True)
                return
            good = {k: v for k, v in cand.items() if counts.get(int(v[0]), 0) > 0}
            dead = {k: v for k, v in cand.items() if counts.get(int(v[0]), 0) == 0}
            if good:
                for nm, (cid, cn) in good.items():
                    rows_out.append({"nm": nm, "concept_id": int(cid), "concept_name": cn,
                                     "how": label})
                left -= set(good)
                # EVERY SUBSTITUTION IS NAMED, with its descendant count, because a pass that
                # rewrites a drug name is only defensible if a reader can see which name became
                # which -- and because the count is the evidence the match is not another hole.
                print(f"[resolve] +{len(good)} via '{label}':", flush=True)
                for nm, (cid, cn) in sorted(good.items()):
                    arrow = "" if str(cn).lower() == nm else f" -> {cn}"
                    print(f"    {nm:<30}{arrow} [{cid}]  후손 {counts[int(cid)]:,}", flush=True)
            if dead:
                print(f"[resolve] '{label}': {len(dead)}건은 개념은 있으나 후손 0 "
                      f"-> 채택하지 않고 다음 전략으로 넘깁니다: "
                      f"{sorted(dead)[:8]}{' ...' if len(dead) > 8 else ''}", flush=True)

        def _by_name(label, mapping, classes, standard_only=True):
            """mapping: original name -> name to look up."""
            mapping = {k: v for k, v in mapping.items() if k in left}
            if not mapping:
                return
            try:
                r = self._ing_exact(set(mapping.values()), classes, standard_only)
            except Exception as e:
                print(f"[resolve] pass '{label}' failed ({type(e).__name__}: {e}); skipped",
                      flush=True)
                return
            by = dict(zip(r.nm, zip(r.concept_id, r.concept_name)))
            _accept(label, {orig: by[alt] for orig, alt in mapping.items() if alt in by})

        # 1. exact name, standard Ingredient -- the original behaviour
        _by_name("ingredient", {n: n for n in left}, ["Ingredient"])
        # 2. our name carries a hydration state the vocabulary does not -- Ingredient ONLY, so a
        #    PIN cannot pre-empt a later strategy the way it used to
        _HYD = r"\s+(anhydrous|monohydrate|dihydrate|trihydrate|hydrate|hydrochloride)$"
        _by_name("drop hydration state",
                 {n: _re.sub(_HYD, "", n) for n in left if _re.search(_HYD, n)},
                 ["Ingredient"])
        # 3. "-ic acid" named as the conjugate base (alendronic acid -> alendronate)
        _by_name("acid -> conjugate base",
                 {n: _re.sub(r"ic acid$", "ate", n) for n in left if n.endswith("ic acid")},
                 ["Ingredient"])
        # 3b. both at once: `zoledronic acid anhydrous` -> `zoledronate`
        _by_name("drop hydration + acid -> base",
                 {n: _re.sub(r"ic acid$", "ate", _re.sub(_HYD, "", n))
                  for n in left if _re.search(_HYD, n)
                  and _re.sub(_HYD, "", n).endswith("ic acid")},
                 ["Ingredient"])
        # 4. the vocabulary's own PIN -> IN link, for esters with no name rule
        if left:
            try:
                r = self.precise_to_ingredient(left)
                multi = r.nm.value_counts()
                if (multi > 1).any():
                    print(f"[resolve] PIN->IN 다중 후보 (첫 항목 사용): "
                          f"{multi[multi > 1].to_dict()}", flush=True)
                r = r.drop_duplicates("nm")
                _accept("precise ingredient -> ingredient",
                        dict(zip(r.nm, zip(r.concept_id, r.concept_name))))
            except Exception as e:
                print(f"[resolve] pass 'precise ingredient -> ingredient' failed "
                      f"({type(e).__name__}: {e}); skipped", flush=True)
        # 5. LAST RESORT: the PIN itself. Kept so the strategy list is exhaustive, but it is now
        #    validated like everything else, so in practice it resolves nothing -- which is the
        #    correct outcome and the reason this pass used to be a bug.
        _by_name("precise ingredient (직접)", {n: n for n in left},
                 ["Precise Ingredient"], False)

        if not rows_out:
            return pd.DataFrame(columns=["nm", "concept_id", "concept_name", "how"])
        return pd.DataFrame(rows_out).drop_duplicates("nm")

    def descendants(self, concept_ids) -> pd.DataFrame:
        lit = ", ".join(str(int(c)) for c in concept_ids)
        return self.q(f"""
            SELECT ancestor_concept_id, descendant_concept_id
            FROM `{self.cdr}.concept_ancestor`
            WHERE ancestor_concept_id IN ({lit})""")

    def competing_counts(self, competing_ids, exclude_ids=()) -> pd.DataFrame:
        """person_id -> distinct OTHER documented solo causes of this axis they were dispensed.

        THE AoU HALF OF JEONG'S EXCLUSION, and it was missing. Jeong et al. (2025) exclude patients
        taking another drug acting through the same PK route; the PD analogue -- used by the MIMIC
        arm of this study as `n_comp_z` -- is "another drug already known to produce this outcome by
        itself". Without it a third agent's effect is attributed to the partner under test, and
        sicker participants both arrive on more of these AND are likelier to receive the partner,
        which is a confounder rather than noise.

        The index and partner ingredients are excluded so a drug never counts as its own competitor
        -- the MIMIC implementation records that leaving them in was a real bug there.
        """
        keep = [int(c) for c in competing_ids if int(c) not in {int(x) for x in exclude_ids}]
        if not keep:
            return pd.DataFrame(columns=["person_id", "n_comp"])
        lit = ", ".join(str(c) for c in keep)
        return self.q(f"""
            SELECT de.person_id, COUNT(DISTINCT ca.ancestor_concept_id) AS n_comp
            FROM `{self.cdr}.drug_exposure` de
            JOIN `{self.cdr}.concept_ancestor` ca
              ON ca.descendant_concept_id = de.drug_concept_id
            WHERE ca.ancestor_concept_id IN ({lit})
            GROUP BY de.person_id""")

    def condition_seeds(self, terms) -> pd.DataFrame:
        lit = ", ".join("'" + str(t).replace("'", "''").lower() + "'" for t in sorted(set(terms)))
        return self.q(f"""
            SELECT LOWER(concept_name) AS nm, concept_id, concept_name, domain_id
            FROM `{self.cdr}.concept`
            WHERE domain_id = 'Condition' AND standard_concept = 'S'
              AND LOWER(concept_name) IN ({lit})""")

    def exposure_intervals_batch(self, ingredient_ids, route_filter: str | None = None
                                 ) -> pd.DataFrame:
        """ALL candidate ingredients in ONE pass over drug_exposure, labelled by ingredient.

        The obvious implementation issues one query per ingredient. With 124 ingredients against a
        drug_exposure table of ~10^9 rows that is 124 full scans -- the single largest item in the
        runtime budget, and entirely avoidable: join once to concept_ancestor and carry the
        ancestor id through as the label."""
        lit = ", ".join(str(int(c)) for c in ingredient_ids)
        # ROUTE. `route_filter` 는 aou_routes.sql_filter 가 만든 WHERE 조각이다. None 이면 모든
        # 조제를 센다 -- 경로를 보지 않던 예전 동작이고, --route-policy all 로 재현된다.
        _route = f"\n              AND {route_filter}" if route_filter else ""
        # 둘 다 LEFT 여야 한다. INNER 로 두면 concept 에 없는 drug_concept_id 를 가진 조제가
        # 무제한 성분에서도 통째로 사라진다 -- 경로를 제한하려던 것이 행을 삭제하는 것으로
        # 번진다. 이름이 NULL 인 경우는 sql_filter 가 COALESCE 로 처리한다.
        _rjoin = ("""
            LEFT JOIN `%s.concept` r ON r.concept_id = de.route_concept_id
            LEFT JOIN `%s.concept` dc ON dc.concept_id = de.drug_concept_id"""
                  % (self.cdr, self.cdr) if route_filter else "")
        # P2. END DATE, RECONSTRUCTED FROM days_supply WHEN IT IS MISSING.
        #
        # The old form was COALESCE(end_date, start_date), which turns a missing end date into a
        # ONE-DAY interval. For an outpatient record that is not a rounding error. A 90-day fill of
        # a chronic drug becomes a single day; after the washout is added the person holds a short
        # island instead of a continuous span, consecutive fills no longer touch so they do not
        # coalesce, and a year of continuous therapy is represented by four brief windows. The
        # other drug then has to land inside one of those windows to be called concurrent, so
        # co-exposure is systematically under-counted and genuine concurrent users leak into the
        # `took both, never together` reference cell -- bias toward the null.
        #
        # days_supply is the OMOP field for exactly this and was unused. It is bounded before use:
        # 0 and negative values are data errors, and values beyond a year are almost always a unit
        # or entry error, so both fall through to the previous behaviour rather than inventing a
        # long exposure. The order of the COALESCE is the order of trust.
        #
        # MEASURED IN THE WORKBENCH (aou_diag.py --only 2, 74,113,280 exposure rows over the 412
        # resolved candidate ingredients), which settles how far this reaches:
        #
        #   end_date NULL            10,694,980  14.4%   <- the defect
        #     recovered by this      5,930,236    8.0%      55% of the NULLs
        #     not recoverable        4,764,744    6.4%      no usable days_supply; still one day
        #   end_date == start_date  20,099,713   27.1%   <- NOT the defect
        #     with days_supply >= 2     84,162    0.4%      median days_supply among them is 1
        #   median span across all rows: 29 days
        #
        # The 27.1% is the number that could have sent this the wrong way. It looks like the same
        # failure but it is not: those rows carry days_supply 1, so they are genuine single-day
        # records -- a PRN dose, an injection, a single administration -- and rewriting them from
        # days_supply would have invented exposure that is not there. Only the NULL path is
        # touched. The residual defect is 6.4% of rows and is reported as a limitation, not fixed.
        return self.q(f"""
            SELECT ca.ancestor_concept_id AS ingredient_id,
                   de.person_id,
                   de.drug_exposure_start_date AS start_date,
                   COALESCE(
                     de.drug_exposure_end_date,
                     CASE WHEN de.days_supply BETWEEN 1 AND 365
                          THEN {_dateadd("de.drug_exposure_start_date", "de.days_supply")}
                     END,
                     de.drug_exposure_start_date) AS end_date
            FROM `{self.cdr}.drug_exposure` de
            JOIN `{self.cdr}.concept_ancestor` ca
              ON ca.descendant_concept_id = de.drug_concept_id{_rjoin}
            WHERE ca.ancestor_concept_id IN ({lit}){_route}""")

    def condition_dates(self, concept_ids) -> pd.DataFrame:
        """EVERY distinct event date per person, not just the first.

        P1. This used to be MIN(...) GROUP BY person_id, which returns the first occurrence over
        the whole record. That is the wrong object once the analysis requires the event to FOLLOW
        an index date: a person whose first event predates the index but who has a second event
        after it would be read as having no qualifying event. The caller needs the first date on
        or after a per-pair index, so it needs all of them.

        DISTINCT collapses the repeat coding of one episode; the volume that matters is people,
        not rows, and an axis concept set is far smaller than drug_exposure."""
        lit = ", ".join(str(int(c)) for c in concept_ids)
        return self.q(f"""
            SELECT DISTINCT person_id, condition_start_date AS dt
            FROM `{self.cdr}.condition_occurrence`
            WHERE condition_concept_id IN ({lit})""")

    def measurement_dates(self, concept_ids, op: str, threshold: float,
                          plausible_hi: float | None = None) -> pd.DataFrame:
        """First date a measured value crossed a threshold -- the Measurement-domain analogue of
        condition_dates, and the mechanism by which QTc becomes testable at all.

        The comparison is pushed into the SQL rather than applied in pandas: the AoU measurement
        table is ~10^9 rows and pulling every QT value back to filter locally is the difference
        between one scan and an out-of-memory error.

        `value_as_number IS NOT NULL` is load-bearing. A measurement row can carry only a
        categorical value_as_concept_id; those rows compare as NULL rather than false, and without
        the guard the reader cannot tell "no value recorded" from "value below threshold"."""
        if op not in (">", ">=", "<", "<="):
            raise ValueError(f"unsupported comparison {op!r}")
        lit = ", ".join(str(int(c)) for c in concept_ids)
        # P6. AN UPPER BOUND ON THE VALUE, NOT ONLY A LOWER ONE.
        #
        # The rule was `value > 500`, open-ended. A QT interval of 5,000 ms is not a long QT, it is
        # a unit or entry error, and with no ceiling it counts as an event. `plausible_median_ms`
        # already carried the admissible range (200-700 ms) but was consulted only when the CONCEPT
        # set was chosen, never when an EVENT was defined. The longest QT intervals reported
        # clinically sit in the 700 ms range, so a value above that is not a more extreme case of
        # the phenomenon -- it is a different kind of record.
        #
        # P1. Every qualifying date, not just the first: the caller needs the first date on or
        # after a per-pair index, which MIN over the whole record cannot supply.
        _hi = float(plausible_hi) if plausible_hi is not None else None
        _bound = f"AND value_as_number <= {_hi}" if _hi is not None else ""
        return self.q(f"""
            SELECT DISTINCT person_id, measurement_date AS dt
            FROM `{self.cdr}.measurement`
            WHERE measurement_concept_id IN ({lit})
              AND value_as_number IS NOT NULL
              AND value_as_number {op} {float(threshold)}
              {_bound}""")

    def measurement_persons(self, concept_ids, lo: float | None = None,
                            hi: float | None = None) -> pd.DataFrame:
        """Everyone carrying at least one INTERPRETABLE numeric value on these concepts.

        This is the denominator for the ascertainment sensitivity (AOU_DESIGN.md D2). The QTc
        event is `value > 500 ms`, so a participant who never had an ECG cannot have the event at
        any true risk -- and co-exposure to two drugs is itself a marker of the care intensity
        that produces ECGs. Restricting to the measured makes everyone in the denominator eligible
        to be detected.

        THE PLAUSIBILITY BAND IS THE SAME ONE THE EVENT RULE USES, and that is deliberate. A
        participant whose only recorded value is 5,000 ms has a row in `measurement` but no
        interpretable QTc; counting them as "measured" would put a person who can never meet the
        event rule into the denominator, which is the very dilution this restriction exists to
        remove. Bounds come from `plausible_median_ms`, so the two rules cannot drift apart.

        No threshold and no date: eligibility is "was this ever measured", not "was it ever high".
        Returning person_id only keeps this a cheap DISTINCT over an index scan."""
        lit = ", ".join(str(int(c)) for c in concept_ids)
        band = ""
        if lo is not None:
            band += f" AND value_as_number >= {float(lo)}"
        if hi is not None:
            band += f" AND value_as_number <= {float(hi)}"
        return self.q(f"""
            SELECT DISTINCT person_id
            FROM `{self.cdr}.measurement`
            WHERE measurement_concept_id IN ({lit})
              AND value_as_number IS NOT NULL{band}""")

    def concepts_by_loinc(self, codes) -> pd.DataFrame:
        """Measurement-domain LOINC concepts carrying these codes.

        Used only by --qtc-formula, to name the subset of the frozen QTc concept set that came
        from one rate-correction formula. The frozen artifact stores `concept_ids` as a flat list
        and `loinc_codes` separately, with no mapping between them, so the correspondence has to
        be re-established -- and it is re-established the same way `aou_axis_discover.sql_qtc`
        established it in the first place, by code rather than by name.

        THE CALLER MUST INTERSECT THE RESULT WITH THE FROZEN SET. This query knows nothing about
        the unit audit the builder performed, so on its own it can re-admit a concept whose values
        are not in milliseconds -- two such concepts were found and dropped when the set was
        frozen."""
        lit = ", ".join("'" + str(c) + "'" for c in codes)
        return self.q(f"""
            SELECT concept_id, concept_name, concept_code
            FROM `{self.cdr}.concept`
            WHERE domain_id = 'Measurement' AND vocabulary_id = 'LOINC'
              AND concept_code IN ({lit})""")

    def demographics(self) -> pd.DataFrame:
        """person_id, year_of_birth, sex (3 levels) and race (3 levels).

        RACE IS FETCHED, AND IT WAS NOT BEFORE. The MIMIC arm of this same study adjusts for
        race_black/race_other and Jeong et al. (2025), whose design this follows, adjusts for race.
        AoU did not fetch the column at all -- in the cohort that was BUILT to over-represent
        populations under-served by the rest of US research. Race predicts both prescribing and
        outcome ascertainment in US data, so leaving it out of the diversity venue while adjusting
        for it in the ICU venue is the asymmetry a reviewer will find first.

        SEX IS NO LONGER A SUBSTRING TEST. The old expression was
            LIKE '%male%' AND NOT LIKE '%female%'
        which silently folded intersex, "None of these", "Prefer not to answer" and "Skip" into the
        SAME cell as female. AoU collects sex and gender deliberately and carefully; collapsing its
        non-binary answers into "female" is not a defensible simplification. The three levels are
        returned raw and encoded downstream against a FEMALE reference, with everything else in an
        explicit `sex_other` indicator rather than hidden in the baseline.
        """
        return self.q(f"""
            SELECT p.person_id, p.year_of_birth,
                   LOWER(COALESCE(cs.concept_name, 'unknown')) AS sex_raw,
                   LOWER(COALESCE(cr.concept_name, 'unknown')) AS race_raw
            FROM `{self.cdr}.person` p
            LEFT JOIN `{self.cdr}.concept` cs ON cs.concept_id = p.{_SEX_COL}
            LEFT JOIN `{self.cdr}.concept` cr ON cr.concept_id = p.race_concept_id""")

    @staticmethod
    def encode_demographics(d: pd.DataFrame) -> pd.DataFrame:
        """sex_raw/race_raw -> the indicator columns build_design consumes.

        Same reference categories as the MIMIC arm so the two are describing the same contrast:
        WHITE is the race reference and UNKNOWN is folded into `race_other`, never into the
        reference -- AoU, like MIMIC, records a large unknown/skipped group and silently calling
        those people white would put a real population into the baseline.
        """
        sx = d["sex_raw"].astype(str)
        d["male"] = (sx.str.contains("male", na=False)
                     & ~sx.str.contains("female", na=False)).astype(float)
        d["sex_other"] = (~sx.str.contains("male", na=False)
                          & ~sx.str.contains("female", na=False)).astype(float)
        rc = d["race_raw"].astype(str)
        d["race_black"] = rc.str.contains("black|african", na=False, regex=True).astype(float)
        d["race_other"] = (~rc.str.contains("white", na=False)
                           & ~rc.str.contains("black|african", na=False, regex=True)).astype(float)
        return d

    def observation_periods(self) -> pd.DataFrame:
        """Cohort entry and exit for EVERY participant, exposed or not.

        This is what makes the event window symmetric. Without a common entry date, an exposed
        participant's events are counted from their first exposure while an unexposed
        participant's are counted from birth of the record -- the unexposed accumulate events over
        a longer window purely by construction, which is immortal-time bias pointed at the null."""
        return self.q(f"""
            SELECT person_id,
                   MIN(observation_period_start_date) AS entry,
                   MAX(observation_period_end_date)   AS exit
            FROM `{self.cdr}.observation_period` GROUP BY person_id""")

    def drug_burden(self) -> pd.DataFrame:
        """Distinct RxNorm ingredients dispensed per participant -- the polypharmacy confounder."""
        return self.q(f"""
            SELECT de.person_id, COUNT(DISTINCT ca.ancestor_concept_id) AS n_drugs
            FROM `{self.cdr}.drug_exposure` de
            JOIN `{self.cdr}.concept_ancestor` ca
              ON ca.descendant_concept_id = de.drug_concept_id
            JOIN `{self.cdr}.concept` c
              ON c.concept_id = ca.ancestor_concept_id
             AND c.vocabulary_id = 'RxNorm' AND c.concept_class_id = 'Ingredient'
            GROUP BY de.person_id""")

    def death_dates(self) -> pd.DataFrame:
        """person_id -> 사망일. P5.

        관찰 종료를 사망으로 절단하지 않으면 두 가지가 어긋난다. `followup` 이 실제 관찰 가능
        기간보다 길어지고, 사망 이후로 기록된 사건(데이터 품질 문제)이 집계될 수 있다. 치명적
        이상반응은 관찰을 끝내므로 이것은 경쟁위험이기도 하다 -- 이진 결과 설계라 생존분석만큼
        치명적이지는 않으나, 절단은 비용이 거의 없고 하지 않을 이유가 없다."""
        return self.q(f"""
            SELECT person_id, MIN(death_date) AS death_date
            FROM `{self.cdr}.death` GROUP BY person_id""")

    def has_ehr(self) -> pd.DataFrame:
        """Participants with both drug and condition records -- the cohort of AOU_DESIGN.md §1."""
        return self.q(f"""
            SELECT person_id FROM `{self.cdr}.drug_exposure` GROUP BY person_id
            INTERSECT DISTINCT
            SELECT person_id FROM `{self.cdr}.condition_occurrence` GROUP BY person_id""")


# --------------------------------------------------------------------------- statistics (offline)
# The SAME profile the MIMIC arm reads: canonical (salt/parent merged) when present, raw
# otherwise. Two venues must not disagree about which drugs SIDER documents.
# HERE is ALREADY the repo root (parents[1] of scripts/), so HERE.parent walked one level too far
# and pointed at ~/Desktop/optimuskg -- which does not exist, so SIDER_PROFILE silently resolved to
# a missing file and n_competing would have found zero solo causes for every axis. Same env var
# name as ehr_validate so both venues can be redirected together.
_KGDER = Path(os.environ.get("DDI_KG_DERIVED", HERE / "optimuskg" / "derived"))
_SIDER_CANON = _KGDER / "sider_drug_axis_canon.parquet"
SIDER_PROFILE = _SIDER_CANON if _SIDER_CANON.exists() else _KGDER / "sider_drug_axis.parquet"

_COMPETING_CACHE: dict = {}


def _competing_counts_for(be, axis: str, a_id=None, b_id=None,
                          exposed_a=None, exposed_b=None) -> pd.Series:
    """person_id -> n_comp for `axis`, cached per axis (the BigQuery scan is the expensive part).

    The SIDER solo-cause list is the SAME object the MIMIC arm uses, so "competing cause" means one
    thing across both venues. Names are resolved to RxNorm Ingredient concepts through the backend
    that already resolves the candidates, so no second name-matching path is introduced.
    """
    key = str(axis)
    if key not in _COMPETING_CACHE:
        import pandas as _pd
        sd = _pd.read_parquet(SIDER_PROFILE)
        names = sorted({str(r["name"]).lower() for _, r in sd.iterrows()
                        if axis in _axset(r["axes"])})
        if not names:
            _COMPETING_CACHE[key] = (_pd.Series(dtype=float), {})
        else:
            # ON-DISK CACHE, NOT JUST THE PROCESS DICT. _COMPETING_CACHE alone made every run pay
            # this again: the four axes of one negative-control run cost 55 minutes before the pair
            # loop could start, and --census skips this stage entirely so the cost was invisible
            # until the first --run. The scan is `drug_exposure` joined to `concept_ancestor` over
            # hundreds of ingredients -- the same shape as the comorbidity queries, which have been
            # cached to parquet all along.
            #
            # TWO KEYS, BOTH CONTENT-ADDRESSED. The ingredient resolution is keyed on the SIDER
            # name set, so editing the profile invalidates it; the counts are keyed on the resolved
            # concept ids, so a vocabulary change invalidates them even if the names did not move.
            # _QUERY_SCHEMA rides in both, so changing the SQL invalidates everything.
            _nk = _ckey(_QUERY_SCHEMA, "ncomp-ing", axis, len(names), *names)
            ing = _cached(f"ncomp_ing_{axis}", _nk, lambda: be.ingredients(names))
            ids = sorted(int(c) for c in ing.concept_id) if len(ing) else []
            if not ids:
                cnt = _pd.DataFrame({"person_id": _pd.Series(dtype="int64"),
                                     "n_comp": _pd.Series(dtype="int64")})
            else:
                _ck = _ckey(_QUERY_SCHEMA, "ncomp-cnt", axis, len(ids), *ids)
                cnt = _cached(f"ncomp_{axis}", _ck, lambda: be.competing_counts(ids))
            ser = (cnt.set_index("person_id")["n_comp"].astype(float)
                   if len(cnt) else _pd.Series(dtype=float))
            _COMPETING_CACHE[key] = (ser, {int(c): 1 for c in ids})
            print(f"[n_comp] {axis}: {len(names)} SIDER solo causes -> {len(ids)} RxNorm "
                  f"ingredients -> {len(ser):,} participants with >=1", flush=True)
    ser, ids = _COMPETING_CACHE[key]
    # THE EXCLUSION WAS DEAD CODE. a_id and b_id were accepted, documented ("so a drug never counts
    # as its own competitor -- the MIMIC implementation records that leaving them in was a real bug
    # there") and then never used: this returned the cached total. When one of the pair IS a
    # documented solo cause of the axis, every person exposed to it gained n_comp +1, which makes
    # n_comp_z a near-copy of the A (or B) column -- collinear with the very term being adjusted
    # around, and adjusting the exposure away.
    #
    # Subtracting is exact and needs no second query. n_comp counts DISTINCT competing ingredients,
    # so a person exposed to `a_id` contributes exactly 1 to their own total through it. The caller
    # passes the exposed sets because it already has them (`a_first`/`b_first`).
    drop = [int(x) for x in (a_id, b_id) if x is not None and int(x) in ids]
    if not drop:
        return ser
    out = ser.copy()
    for cid, exposed in zip(drop, (exposed_a, exposed_b)):
        if exposed is None:
            continue
        hit = out.index.intersection(pd.Index(exposed))
        out.loc[hit] = (out.loc[hit] - 1.0).clip(lower=0.0)
    return out


def build_design(df: pd.DataFrame) -> tuple:
    """df: one row per person with A, B, AB, event, age_z, male, and the five comorbidity flags.
    Returns (X, y, index of the AB column, column names).

    AB IS A SEPARATE COLUMN, NOT THE PRODUCT A*B. `A` and `B` mark ever-exposure inside the window;
    `AB` marks exposure intervals that actually OVERLAP. Since AB is a strict subset of A&B, the
    reference group for the AB coefficient becomes people who took both drugs but never at the same
    time. That is a far better comparator than never-users: it holds the indications, the
    prescribing physician's judgement, and the underlying disease roughly constant, and isolates
    what concurrency adds. Using A*B instead would silently pool 'took both, never together' with
    'took both together' and destroy exactly the contrast being tested."""
    # THE LADDER IS NESTED AND EVERY RUNG IS A REAL MODEL.
    #
    # An earlier version moved the EPV gate by changing a number called N_PARAMS while emitting 17
    # columns regardless, so "11 parameters" named something that did not happen. Here 11/13/15/17
    # are the actual column counts, and what each rung drops is ordered by how hard the covariate
    # is to defend -- most questionable first, so the ladder reads as a sensitivity and not as a
    # search for a specification that works:
    #
    #   17 FULL        everything below.
    #   15  -2  n_drugs_z, n_comp_z     TIMING. Both count over the whole record, so both can
    #                                   include drugs given BECAUSE the outcome happened, and MIMIC
    #                                   measured whole-record n_drugs moving a null pair 25% toward
    #                                   protective. Neither can be made baseline in this design.
    #   13  -2  race_black, race_other  Race is a social classification, not a biological one. It
    #                                   is carried as a proxy for differential access and treatment
    #                                   -- defensible, and increasingly required to be argued for
    #                                   rather than assumed. Dropping it is the sensitivity that
    #                                   shows whether any conclusion rests on it.
    #   11  -2  followup_z, sex_other   followup is a possible COLLIDER: a fatal ADE shortens the
    #                                   observation window, so conditioning on window length can
    #                                   open a path the other covariates close. sex_other is a very
    #                                   small cell and unstable in the co-exposed arm.
    #
    # A, B and AB are never dropped -- AB is the estimand and A/B define its reference group.
    # COHORT == "both-exposed": A and B are identically 1 (AOU_DESIGN.md D6). Keeping them would
    # make X singular against the intercept -- analyse_one would report `singular_design` and no
    # estimate. Dropping them costs nothing: b3's reference group is cell 4, which is what remains
    # when AB = 0 inside this cohort, so the estimand is unchanged. What is lost is RERI, which is
    # defined against the never-exposed cell; _reri already returns NaN when it cannot find the
    # names, and that is the correct answer here rather than a number computed from absent cells.
    _restricted = COHORT == "both-exposed"
    if _restricted:
        _bad = [nm for nm in ("A", "B") if not (df[nm].to_numpy(float) == 1.0).all()]
        if _bad:
            # A caller that restricts the cohort and then hands over rows outside it would get a
            # silently DIFFERENT estimand -- the A/B columns are gone, so those rows would be
            # absorbed into the intercept as if they were cell 4. Refuse instead.
            raise RuntimeError(
                f"COHORT='both-exposed' but {_bad} is not identically 1 in the frame handed to "
                f"build_design; restrict the frame to (A==1)&(B==1) before fitting")
    cols = [np.ones(len(df))]
    if not _restricted:
        cols += [df["A"].to_numpy(float), df["B"].to_numpy(float)]
    cols += [df["AB"].to_numpy(float), df["age_z"].to_numpy(float), df["male"].to_numpy(float)]
    if N_PARAMS >= 13:
        cols += [df["race_black"].to_numpy(float), df["race_other"].to_numpy(float)]
    if N_PARAMS >= 15:
        cols += [df["sex_other"].to_numpy(float), df["followup_z"].to_numpy(float)]
    # THE ADJUSTMENT SET IS A PRE-SPECIFIED SENSITIVITY, not a fixed fact.
    #
    # n_drugs_z and n_comp_z are the two covariates whose TIMING cannot be made clean in this
    # design: both count over the whole record, so both may include drugs given because the
    # outcome happened. Adjusting for a consequence of the outcome is over-adjustment, and MIMIC
    # measured it moving a null pair 25% toward protective. The honest response to a covariate you
    # cannot time correctly is to report the analysis with and without it, so `--adjust
    # no-nuisance` drops exactly those two and nothing else. Everything else -- age, sex, race,
    # follow-up, the comorbidity flags -- is a baseline characteristic and stays in both.
    if N_PARAMS >= 17:
        cols += [df["n_drugs_z"].to_numpy(float), df["n_comp_z"].to_numpy(float)]
    for k in COMORBID:
        cols.append(df[f"cm_{k}"].to_numpy(float))
    # NAMES, BUILT FROM THE SAME CONDITIONS AS THE COLUMNS AND CHECKED AGAINST THEM.
    # A caller that reports a bad column must not be able to drift out of step with the matrix it
    # is describing -- an all-zero cm_liver stayed anonymous for eight hours, surfacing only as
    # "not_converged" on 1,079 pairs.
    names = ["intercept"] + ([] if _restricted else ["A", "B"]) + ["AB", "age_z", "male"]
    if N_PARAMS >= 13:
        names += ["race_black", "race_other"]
    if N_PARAMS >= 15:
        names += ["sex_other", "followup_z"]
    if N_PARAMS >= 17:
        names += ["n_drugs_z", "n_comp_z"]
    names += [f"cm_{k}" for k in COMORBID]
    X = np.column_stack(cols)
    _want = design_width()
    if X.shape[1] != _want or len(names) != X.shape[1]:
        # A ladder whose rungs do not match their own labels is the defect this replaced.
        raise RuntimeError(f"design has {X.shape[1]} columns, {len(names)} names, "
                           f"expected {_want} (N_PARAMS={N_PARAMS}, COHORT={COHORT})")
    # THE AB INDEX IS LOOKED UP, NOT HARD-CODED. It was 3 while A and B were always present; under
    # COHORT='both-exposed' it is 1. Returning a stale 3 would silently test `age_z`.
    return X, df["event"].to_numpy(float), names.index("AB"), names


# ==================================================================================================
# A DISK CACHE FOR THE BIGQUERY PULLS, AND IT MUST NEVER BE ABLE TO BREAK A RUN.
#
# WHY. The four rungs of the parameter ladder are four separate processes, and each one re-pulls
# the same ~90M exposure-interval rows: 55 minutes of BigQuery, four times, for identical data.
# The cohort tables and the per-axis event dates repeat the same way. Nothing in any of it depends
# on N_PARAMS.
#
# THE SAFETY RULE. This is a pure optimisation, so a cache miss, a corrupt file, a full disk, a
# read error or a schema surprise must all end in the same place: run the query. Every read is
# wrapped, every failure is reported and swallowed, and the writer never leaves a partial file
# under the real name -- it writes .tmp and renames, which is atomic on POSIX, so a process killed
# mid-write leaves the old cache or no cache, never a truncated one.
#
# THE KEY. Each entry is keyed on what determines its content -- the ingredient ids, the concept
# ids, the threshold -- so a different pool or a re-frozen axis set simply misses instead of
# silently returning the previous run's data.
#
#   DDI_NO_CACHE=1   disables it entirely
#   DDI_CACHE_DIR    where it lives (default results/aou/_cache)
# ==================================================================================================
_CACHE_DIR = Path(os.environ.get("DDI_CACHE_DIR", AOU / "_cache"))
_CACHE_OFF = os.environ.get("DDI_NO_CACHE", "") not in ("", "0")


# ==================================================================================================
# QUERY SCHEMA VERSION -- bump when a cached query's CONTENT changes, not just its arguments.
#
# `_cached` keys on (name, args). The 2026-08-23 audit changed what three queries RETURN while
# leaving their arguments identical: drug exposure now reconstructs a missing end date from
# days_supply (P2), and the two event queries return every date rather than the first (P1). A run
# against an existing cache would have replayed the old shape and silently produced the old
# behaviour -- the most expensive kind of silent failure, because everything downstream looks
# normal. The version travels in every cache key so a stale file simply misses.
# v3: 노출 질의에 투여경로 제한이 들어갔다 (aou_routes). v2 캐시는 경로를 보지 않고
# 모은 것이라 재사용할 수 없다 -- 같은 이름으로 다른 내용이 되는 것이 캐시의 최악이다.
_QUERY_SCHEMA = "v3"


def _ckey(*parts) -> str:
    import hashlib
    return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:20]


def _cached(name: str, key: str, produce):
    """Return produce() and remember it, or replay a remembered value. Never raises for the cache."""
    if _CACHE_OFF:
        return produce()
    f = _CACHE_DIR / f"{name}_{key}.parquet"
    try:
        if f.exists():
            d = pd.read_parquet(f)
            print(f"[cache] hit  {name} ({len(d):,} rows) <- {f.name}", flush=True)
            return d
    except Exception as e:                      # corrupt, truncated, unreadable -- just re-query
        print(f"[cache] unreadable {f.name} ({type(e).__name__}: {e}); re-querying", flush=True)
    d = produce()
    try:
        _CACHE_DIR.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".parquet.tmp")
        d.to_parquet(tmp, index=False)
        tmp.replace(f)                          # atomic: never a half-written file under the name
        print(f"[cache] wrote {name} ({len(d):,} rows) -> {f.name}", flush=True)
    except Exception as e:
        print(f"[cache] could not write {name} ({type(e).__name__}: {e}); continuing", flush=True)
    return d


def _axset(v) -> set:
    """Axis list -> set, tolerating BOTH schemas the reference parquets use.

    INLINED FROM ddi_pipeline.slices ON PURPOSE. This module runs inside the All of Us enclave as
    a bare script, so sys.path[0] is scripts/ and the repository root is not importable. The
    import lived inside _competing_counts_for, which only executes on the --run path -- the census
    reaches `continue` before it -- so it passed every offline test and every census, then killed
    all four rungs of --run two minutes in, after the 27-minute census had already been paid for.
    A twelve-line pure function is not worth a package dependency the enclave cannot satisfy.

    WHY THE FUNCTION EXISTS AT ALL (kept verbatim from the original, because the trap is subtle):
    build_sider_axis.py writes `axes` as a LIST; precompute_onsides.py writes it as a
    PIPE-DELIMITED STRING. `set(r.axes)` on the string iterates CHARACTERS and yields
    {'C','N','S','_','d',...}, which matches no axis name -- so every OnSIDES drug reads as
    "causes nothing on its own" and every pair it covers is classified `emergent`. It raises
    nothing; it silently produces a wrong slice table.
    """
    if v is None:
        return set()
    if isinstance(v, str):
        return {x for x in v.split("|") if x}
    try:
        return {str(x) for x in v if str(x)}
    except TypeError:
        return set()


class _EventIndex:
    """person_id -> 정렬된 사건일. 인덱스 날짜 이후의 첫 사건을 벡터로 찾는다.

    P1 을 위해 존재한다. 이전에는 사람마다 사건일이 하나(평생 첫 발생)뿐이라 Series 하나로
    충분했지만, "인덱스 날짜 이후의 첫 사건"은 그것으로 답할 수 없다.

    구현이 복합 키인 이유. 사람별로 잘라서 searchsorted 를 부르면 파이썬 루프가 되고, 코호트
    40만 명에 후보 6,825행이면 끝나지 않는다. (person_id, 날짜)를 하나의 정렬 가능한 정수로
    접으면 전체 배열에 대한 단 한 번의 searchsorted 로 모든 질의가 처리된다. 찾은 위치가 그
    사람의 구간을 벗어났는지만 확인하면 된다 -- 벗어났다면 그 사람에게는 인덱스 이후의 사건이
    없다는 뜻이다.

    _SCALE 은 날짜를 담을 자리다. 일 단위 정수는 1970 기준 3만을 넘지 않으므로 10^5 면 충분하고,
    person_id 가 10^9 수준이어도 곱이 int64 안에 들어간다.
    """

    _SCALE = 100_000

    __slots__ = ("_key", "_dt", "_pid_sorted", "_seg_lo", "_seg_hi", "_off")

    @staticmethod
    def _days(v):
        return (v.astype("datetime64[D]").astype(np.int64)
                if getattr(v, "dtype", None) is not None
                else np.int64(np.datetime64(v, "D").astype(np.int64)))

    def __init__(self, df: pd.DataFrame):
        d = df.dropna(subset=["dt"]).copy()
        d["dt"] = pd.to_datetime(d["dt"])
        d = d.sort_values(["person_id", "dt"], kind="mergesort")
        pid = d.person_id.to_numpy(np.int64)
        self._dt = d.dt.to_numpy("datetime64[ns]")
        # 접기의 진짜 불변식은 부호가 아니라 **폭**이다.
        #
        # 처음에 이 가드를 "일수 >= 0" 으로 썼고, AoU 에서 바로 오발동했다: 관찰기간은 1985,
        # 노출은 1981 부터인데 **사건일은 1960 까지** 내려간다. 질의 쪽(tau)만 확인하고 색인
        # 쪽(사건일)은 확인하지 않은 채 "1970 이전 없음" 이라고 판단한 것이 틀렸다.
        #
        # 올바른 조건: 모든 일수를 최솟값 기준으로 옮겼을 때 그 폭이 _SCALE 미만이면 된다.
        # 그러면 사람 p 의 키는 [p*S, p*S + 폭] 에 들어가고 사람 p+1 은 (p+1)*S 에서 시작하므로
        # 구간이 겹치지 않는다. 1960~2025 는 23,741일이라 100,000 안에 넉넉히 들어간다.
        # 오프셋을 쓰면 음수 일수 자체가 사라지므로 질의 쪽도 같은 오프셋만 쓰면 된다.
        _dy = self._days(self._dt)
        self._off = int(_dy.min()) if len(_dy) else 0
        _rel = _dy - self._off
        if len(_rel) and int(_rel.max()) >= self._SCALE:
            raise ValueError(
                f"_EventIndex: 사건일의 폭이 접기 범위를 넘습니다 "
                f"[{self._dt.min()} .. {self._dt.max()}] = {int(_rel.max()):,}일. "
                f"_SCALE={self._SCALE:,} 미만이어야 합니다.")
        self._key = pid * self._SCALE + _rel
        if len(self._key) > 1 and not bool((np.diff(self._key) >= 0).all()):
            raise ValueError("_EventIndex: 접은 키가 정렬돼 있지 않습니다 -- searchsorted 무효")
        self._pid_sorted, first = np.unique(pid, return_index=True)
        self._seg_lo = first
        self._seg_hi = np.append(first[1:], len(pid))

    def first_on_or_after(self, persons, index_dates) -> pd.Series:
        """persons[i] 의 사건 중 index_dates[i] 이상인 첫 날짜. 없으면 NaT."""
        pers = np.asarray(persons, dtype=np.int64)
        idx = pd.to_datetime(pd.Series(index_dates)).to_numpy("datetime64[ns]")
        out = np.full(len(pers), np.datetime64("NaT"), dtype="datetime64[ns]")
        ok = ~pd.isna(idx)
        if not ok.any():
            return pd.Series(out, index=list(persons))
        # 이 사람이 사건 목록에 있기는 한가
        slot = np.searchsorted(self._pid_sorted, pers)
        inb = ok & (slot < len(self._pid_sorted))
        slot = np.clip(slot, 0, max(len(self._pid_sorted) - 1, 0))
        inb &= (self._pid_sorted[slot] == pers) if len(self._pid_sorted) else False
        if not np.any(inb):
            return pd.Series(out, index=list(persons))
        # 색인과 **같은 오프셋**을 써야 한다. 오프셋보다 이른 tau 는 음수가 되어 그 사람 구간
        # 아래로 떨어지는데, 아래 클램프가 "그 사람의 첫 사건" 으로 올려주므로 정답이 나온다.
        q = pers[inb] * self._SCALE + (self._days(idx[inb]) - self._off)
        pos = np.searchsorted(self._key, q, side="left")
        lo_seg, hi = self._seg_lo[slot[inb]], self._seg_hi[slot[inb]]
        # 상한만 검사하면 부족하다. 인덱스 날짜가 그 사람의 모든 사건보다 이르면 pos 가 구간
        # 아래로 떨어질 수 있고 (접기 범위를 벗어난 날짜에서만 가능), 그때 반환되는 것은 앞
        # 사람의 사건일이다. 올바른 답은 "그 사람의 첫 사건" 이므로 잘라 올린다.
        pos = np.maximum(pos, lo_seg)
        good = pos < hi                      # 그 사람 구간 안에 남아 있는가
        sel = np.where(inb)[0][good]
        out[sel] = self._dt[pos[good]]
        return pd.Series(out, index=list(persons))

    def first_ever(self) -> pd.Series:
        """person_id -> 평생 첫 사건일. 유병 사례 제외에 쓴다."""
        return pd.Series(self._dt[self._seg_lo], index=self._pid_sorted)


def _event_index(df):
    return _EventIndex(df) if df is not None and len(df) else None


def coalesce_intervals(e: pd.DataFrame) -> pd.DataFrame:
    """Merge overlapping/touching exposure intervals within each person. Semantics-preserving.

    WHY THIS EXISTS. The co-exposure join is many-to-many on person_id, and in All of Us a chronic
    drug carries YEARS of refills -- hundreds of rows per person. Two chronic drugs therefore
    produce hundreds x hundreds of pair rows for a single participant, and across tens of thousands
    of co-exposed people the intermediate frame reaches hundreds of millions of rows. Measured: the
    census died twice at the same place, pair ~600 of 6,825, with RSS jumping 5.7 -> 23.5 GB over
    200 pairs. MIMIC never hit it because an admission holds few fills; the outpatient record does.

    Coalescing first collapses those refills into the handful of continuous spans they actually
    represent, which is what the analysis means by "exposed" anyway.

    IT DOES NOT CHANGE ANY ANSWER. Merging intervals that overlap or touch leaves the indicator
    "is this person exposed at time t" bit-identical, so both quantities the caller takes from the
    join are unchanged: whether any A interval meets any B interval, and the earliest moment both
    are active. For A = [1,5],[3,9] against B = [4,6], the raw join gives max(1,4)=4 and
    max(3,4)=4, minimum 4; the coalesced A = [1,9] gives max(1,4)=4. Same.
    """
    if e is None or len(e) < 2:
        return e
    e = e.sort_values(["person_id", "start_date"], kind="mergesort")
    # VECTORISED, because a Python loop over ~90M exposure rows is not a fix for a memory problem.
    # A row opens a NEW span when it starts after every end seen so far for that person; the
    # running maximum is a per-person cummax, and a cumulative sum over those flags labels the
    # spans so one groupby collapses them.
    grp = e.person_id.to_numpy()
    prev_max_end = e.groupby("person_id", sort=False).end_date.cummax().shift(1)
    new_person = np.r_[True, grp[1:] != grp[:-1]]
    starts_new = new_person | (e.start_date.to_numpy() > prev_max_end.to_numpy())
    e = e.assign(_span=np.cumsum(starts_new))
    out = (e.groupby("_span", sort=False)
             .agg(person_id=("person_id", "first"), start_date=("start_date", "min"),
                  end_date=("end_date", "max"))
             .reset_index(drop=True))
    return out


def epv_counts(df: pd.DataFrame) -> dict:
    """The gate quantities. `events_coexposed` is what EPV >= 5 is checked against.

    `events_coexposed_after_t0` counts the subset whose event date is on or after the day the two
    exposure intervals began to overlap. The primary contrast does NOT require that ordering, so
    this column changes nothing -- it reports how much of the co-exposed signal is time-ordered,
    which is the one quantity that decides whether the ever/ever design's timing limitation is
    cosmetic or load-bearing for a given pair."""
    co = df["AB"] == 1
    out = dict(n_person=int(len(df)), n_coexposed=int(co.sum()),
               n_both_ever=int(((df.A == 1) & (df.B == 1)).sum()),
               events_total=int(df.event.sum()), events_coexposed=int(df.loc[co, "event"].sum()))
    # 다섯 칸. RERI 는 2x2 네 칸 위에 정의되지만 이 설계는 "둘 다" 를 동시/순차로 쪼개므로
    # 상태가 다섯이다. 인원과 사건을 둘 다 내보내야 리뷰어가 RERI 를 손으로 검산할 수 있고,
    # 어느 칸이 비어서 추정이 불안정한지도 보인다.
    _a, _b = df.A == 1, df.B == 1
    for _nm, _m in (("neither", ~_a & ~_b), ("a_only", _a & ~_b), ("b_only", ~_a & _b),
                    ("both_seq", _a & _b & ~co), ("both_conc", co)):
        out[f"n_{_nm}"] = int(_m.sum())
        out[f"ev_{_nm}"] = int(df.loc[_m, "event"].sum())
    if "ev_after_t0" in df.columns:
        out["events_coexposed_after_t0"] = int(
            df.loc[co & (df.event == 1), "ev_after_t0"].sum())
    return out


def variant_tag() -> str:
    """Filename suffix naming every non-default specification, empty for the primary analysis.

    THIS IS THE ONLY THING STANDING BETWEEN A SENSITIVITY RUN AND THE PUBLISHED RESULT FILE.
    main() writes `aou_results_raw_{scenario}_p{N_PARAMS}.csv` unconditionally, and a sensitivity
    differs from the primary run in a FLAG, not in the scenario or the parameter count -- so
    without a tag the two arms collide on the same path and the second one silently replaces the
    first. That has already happened once in this project, to a 7,467-row artifact overwritten by
    a six-row instrumentation run.

    Empty for the primary analysis, so nothing about existing filenames changes."""
    bits = []
    if COHORT != "full":
        bits.append("bothexp")
    if QTC_COHORT != "all":
        bits.append("qtcmeas")
    if QTC_FORMULA != "pooled":
        bits.append("qtc" + QTC_FORMULA[:4])
    return ("_" + "_".join(bits)) if bits else ""


def _cohort_cols(fitted: pd.DataFrame, full: pd.DataFrame) -> dict:
    """Provenance columns naming the specification each row was produced under.

    WHY EVERY ROW CARRIES THEM RATHER THAN THE FILENAME ALONE. Two result files that differ only
    in a specification get concatenated sooner or later -- for a supplementary table, for a diff,
    for a reviewer's request. A row that cannot say which arm produced it is a row that will be
    read as the primary analysis. `n_person_full` is kept beside the restricted `n_person` so the
    two files remain diffable line by line."""
    return {"cohort": COHORT, "qtc_cohort": QTC_COHORT, "qtc_formula": QTC_FORMULA,
            "design_width": int(design_width()), "gate_events": int(MIN_EVENTS),
            "n_person_full": int(len(full)),
            "events_total_full": int(full["event"].sum()) if "event" in full.columns else -1}


# 위험시작을 어디에 둘 것인가. 기본은 "both" -- 두 약이 모두 시작된 날이다.
#
# 기본값을 바꾼 이유는 측정이다. "either"(둘 중 먼저 시작한 약)로 돌린 첫 AoU 실행에서 동시노출
# 사건의 41.4% 가 두 약이 겹치기 전에 일어났다. 2015년에 A 를 받고 2019년에 사건이 나고 2021년에
# B 를 시작해 겹친 사람이 "동시노출 + 사건 있음" 으로 집계됐다는 뜻이다. 그 사건은 두 약의 조합이
# 원인일 수 없다. 이것은 튜닝 손잡이가 아니라 결함이었으므로 기본값이 그 결함이어서는 안 된다.
#
# "either" 는 그 실행을 재현하기 위해 남겨 둔다 -- 지우면 이전 결과를 다시 만들 수 없다.
INDEX_DATE = "both"

# 조제를 전신 노출로 셀 것인지 정하는 정책. "systemic" = aou_routes 의 분자별 규칙 적용,
# "all" = 경로를 보지 않던 예전 동작. 근거는 aou_routes 의 모듈 문서에 있다.
ROUTE_POLICY = "systemic"
_ROUTE_SQL: str | None = None

CI_SCREEN = 0.01     # compute the profile interval only for tests this significant or better
_SINGULAR_REPORTED: list = []   # print the singular-design diagnosis once, not 7,467 times


_RERI_NAN = {"reri": np.nan, "reri_se": np.nan, "reri_p": np.nan,
             "reri_lo": np.nan, "reri_hi": np.nan,
             "or_a_only": np.nan, "or_b_only": np.nan, "or_both_conc": np.nan}


def _reri(f: dict, names: list) -> dict:
    """가법 척도의 상호작용. Rothman 의 RERI 를 Hosmer-Lemeshow(1992) 델타법으로.

    왜 필요한가. 이 설계의 주 추정치 exp(beta_AB) 는 승법 척도이고, 참조군이 "둘 다 썼으나
    순차" 다 -- 교란 통제에는 그쪽이 낫지만(능동 대조군), 약물역학에서 "상승작용" 은 관례적으로
    가법 척도에서 정의된다(Rothman KJ, Greenland S, Lash TL. Modern Epidemiology 3rd ed.,
    Ch.5; VanderWeele TJ, Knol MJ. Epidemiol Methods 2014;3:33-72). 승법으로 유의해도 가법으로는
    미달일 수 있고 그 반대도 가능하므로, 둘 중 하나만 보고하는 것은 선택적 보고다.

    네 칸이 아니라 다섯 칸인 점. 고전적 RERI 는 2x2 위에 정의되는데 이 설계는 "둘 다" 를
    동시/순차로 쪼갠다. RERI 의 "11" 칸으로는 동시노출을 쓴다 -- 검정하는 노출이 그것이므로.

        OR10 = exp(b_A)                  A 만        vs 둘 다 안 씀
        OR01 = exp(b_B)                  B 만        vs 둘 다 안 씀
        OR11 = exp(b_A + b_B + b_AB)     동시노출     vs 둘 다 안 씀
        RERI = OR11 - OR10 - OR01 + 1    > 0 이면 가법 초과

    델타법. RERI 는 세 계수의 비선형 함수이므로 3x3 공분산 블록이 필요하다(대각만으로는 안 된다).
        d/db_A  = OR11 - OR10,  d/db_B = OR11 - OR01,  d/db_AB = OR11
        Var     = g' Sigma g,   z = RERI / SE,   양측 정규
    한계는 명시해 둔다: 델타법 RERI 구간은 작은 표본에서 반보수적인 것으로 알려져 있고
    (Assmann SF et al. Epidemiology 1996;7:286-290), 부트스트랩이나 MOVER 가 더 낫다. 여기서는
    EPV >= 5 게이트를 통과한 적합에만 계산하므로 그 영역에서 크게 벗어나지는 않으나, RERI 는
    보조 지표로 보고하고 주 판정은 exp(beta_AB) 로 한다.

    "둘 다 안 씀" 참조 칸은 --index-date both 에서 위험시작이 코호트 진입일이라 관찰창이 더 길다.
    그래서 RERI 는 주 추정치와 달리 위험시간이 대칭이 아니다 -- 보조 지표로만 두는 두 번째 이유다.
    """
    cov = f.get("cov")
    ball = f.get("beta_all")
    if cov is None or ball is None:
        return dict(_RERI_NAN)
    try:
        ia, ib, iab = names.index("A"), names.index("B"), names.index("AB")
    except ValueError:
        return dict(_RERI_NAN)
    ba, bb, bab = float(ball[ia]), float(ball[ib]), float(ball[iab])
    or10, or01 = math.exp(ba), math.exp(bb)
    or11 = math.exp(ba + bb + bab)
    if not all(map(math.isfinite, (or10, or01, or11))):
        return dict(_RERI_NAN)
    reri = or11 - or10 - or01 + 1.0
    g = np.array([or11 - or10, or11 - or01, or11], float)
    S = np.asarray(cov, float)[np.ix_([ia, ib, iab], [ia, ib, iab])]
    var = float(g @ S @ g)
    out = {"reri": float(reri), "or_a_only": float(or10), "or_b_only": float(or01),
           "or_both_conc": float(or11)}
    if not np.isfinite(var) or var <= 0:
        return {**dict(_RERI_NAN), **out, "reri": float(reri)}
    se = math.sqrt(var)
    out["reri_se"] = float(se)
    out["reri_p"] = float(math.erfc(abs(reri / se) / math.sqrt(2.0)))   # 양측 정규
    out["reri_lo"] = float(reri - 1.96 * se)
    out["reri_hi"] = float(reri + 1.96 * se)
    return out


def analyse_one(df: pd.DataFrame, ci_screen: float | None = None) -> dict:
    """EPV gate, then Firth. Returns a row whether or not the test was run -- a pair that was not
    testable must remain visible in the funnel.

    THE INTERVAL IS COMPUTED LAZILY, AND THAT IS A COST DECISION, NOT A STATISTICAL ONE. The
    penalized-LR p-value needs two fits. The profile interval needs roughly 120, because each
    bisection probe is itself a constrained refit -- measured at 2.5 s vs >80 s per test on a
    250k-row cohort, which over ~1,500 tests is the difference between an hour and a week. Nothing
    downstream depends on the interval: the verification rule is `OR > 1 AND Bonferroni p < 0.05`,
    both of which come from the p-value. So the interval is computed only where it will actually be
    reported -- tests already at p < `ci_screen`, comfortably looser than any threshold that
    survives Bonferroni over this many tests. Tests above the screen carry NaN intervals, never
    Wald intervals: a symmetric Wald interval around a Firth estimate does not correspond to the
    test being reported, and printing one would be quietly wrong rather than merely absent."""
    # LATE-BOUND, because main() may lower CI_SCREEN after this module is imported and a default
    # captured at def-time would keep the old value.
    ci_screen = CI_SCREEN if ci_screen is None else ci_screen
    c = epv_counts(df)
    # `se` IS PART OF THE CONTRACT, NOT AN EXTRA. Schuemie's null is fitted on (estimate, standard
    # error) pairs, so a results frame without `se` cannot be calibrated at all -- and the way this
    # failed was silent: the panel comprehension guarded with `np.isfinite(r.get("se", np.nan))`,
    # which is False for a column that does not exist, so every control was filtered out and the
    # run died on "음성대조 중 검정 가능한 것이 0건" AFTER the three-hour pair loop, telling the
    # user that All of Us has no power when in fact the number had never been computed. Three
    # rungs were lost that way. firth_logit has always returned it; analyse_one simply dropped it.
    if c["events_coexposed"] < MIN_EVENTS:
        return {**c, **_RERI_NAN, "status": "below_epv", "beta": np.nan, "se": np.nan,
                "p": np.nan, "or": np.nan, "ci_lo": np.nan, "ci_hi": np.nan}
    X, y, j, names = build_design(df)
    # A CONSTANT COLUMN IS NOT A CONVERGENCE PROBLEM AND MUST NOT BE REPORTED AS ONE. It makes
    # X'WX singular, so Firth's penalty 0.5*log|X'WX| is -inf and the first Newton step is
    # rejected -- beta comes back exactly 0.0 with p = NaN and status "not_converged", which reads
    # like a hard pair rather than a broken design. Two cheap tests catch it before the fit: zero
    # variance on any non-intercept column, and a non-positive determinant of X'X (11x11, free).
    _sd = X.std(axis=0)
    _flat = [names[i] for i in range(1, X.shape[1]) if _sd[i] == 0.0]
    if not _flat:
        _sign, _ = np.linalg.slogdet(X.T @ X)
        if _sign <= 0:
            # 이름을 대지 못하는 진단은 진단이 아니다. 이 자리가 "<선형종속 -- 상수 열은 아님>"
            # 한 줄만 찍던 동안 스모크는 91쌍 중 90쌍을 이 상태로 버리면서 통과하고 있었고,
            # 원인(동반질환 두 개가 같은 개념으로 해석되어 열이 동일)은 몇 시간 뒤에야 손으로
            # 찾았다. 종속의 압도적 다수는 "두 열이 똑같음" 이고 그건 O(p^2) 비교로 바로 잡힌다.
            _dup = []
            for _i in range(1, X.shape[1]):
                for _k in range(_i + 1, X.shape[1]):
                    if np.array_equal(X[:, _i], X[:, _k]):
                        _dup.append(f"{names[_i]} == {names[_k]}")
            if not _dup:
                # 똑같지는 않지만 종속인 경우. QR 로 어느 열이 앞선 열들에 흡수되는지 찾는다.
                _R = np.linalg.qr(X, mode="r")
                _d = np.abs(np.diag(_R))
                _tol = max(X.shape) * np.finfo(float).eps * (_d.max() if _d.size else 1.0)
                _dup = [f"{names[_i]} (앞선 열들의 선형결합)"
                        for _i in range(1, len(_d)) if _d[_i] <= _tol] or \
                       ["<선형종속 -- 동일 열도 아니고 QR 로도 특정 실패>"]
            _flat = _dup
    if _flat:
        if not _SINGULAR_REPORTED:
            _SINGULAR_REPORTED.append(1)
            print(f"[design] *** 설계행렬이 특이합니다: {_flat} *** 이 상태로는 모든 적합이 "
                  f"beta=0, p=NaN 으로 실패합니다. 원인 열을 고치기 전에는 결과가 없습니다.",
                  flush=True)
        return {**c, **_RERI_NAN, "status": "singular_design", "beta": np.nan, "se": np.nan,
                "p": np.nan, "or": np.nan, "ci_lo": np.nan, "ci_hi": np.nan}
    if y.sum() < 1 or y.sum() == len(y):
        return {**c, **_RERI_NAN, "status": "no_variation", "beta": np.nan, "se": np.nan,
                "p": np.nan, "or": np.nan, "ci_lo": np.nan, "ci_hi": np.nan}
    f = firth_logit(X, y, j, ci=False, want_cov=True)
    if f["p"] < ci_screen:
        f = {**f, **firth_logit(X, y, j, ci=True)}
    return {**c, **_reri(f, names), "status": "ok" if f["converged"] else "not_converged",
            "beta": f["beta"], "se": float(f["se"]), "p": f["p"],
            "or": float(np.exp(f["beta"])),
            "ci_lo": float(np.exp(f["ci_lo"])) if "ci_lo" in f else np.nan,
            "ci_hi": float(np.exp(f["ci_hi"])) if "ci_hi" in f else np.nan}


def null_panel(res: pd.DataFrame) -> list:
    """Rows of `res` usable as empirical-null observations: fitted negative controls.

    A FUNCTION, SO THE TEST AND THE RUN CANNOT DISAGREE. The previous smoke test built its own
    results frame with an `se` column and exercised a copy of this expression, so it passed while
    the real path -- fed by analyse_one, which had no `se` -- produced an empty panel every time.
    Whatever selects the panel must be the thing the test calls.
    """
    if "se" not in res.columns:
        raise RuntimeError(
            "결과 프레임에 `se` 열이 없습니다. 경험적 널은 (추정치, 표준오차) 쌍으로만 적합할 수 "
            "있으므로 이 상태로는 보정이 불가능합니다. analyse_one 이 se 를 반환하는지 "
            "확인하세요 (셀프테스트 8번).")
    # `bool(np.nan)` IS TRUE, so a truthiness test on is_control admits any row whose flag is
    # missing. The failure mode is the dangerous direction: a CANDIDATE would enter the panel that
    # defines the null, and a candidate with a real effect drags exp(mu) toward its own estimate,
    # which is calibration absorbing the very signal it exists to judge. Tested: three real
    # controls, two candidates and one NaN returned a panel of four. Compare to True explicitly.
    ctl = res.get("is_control")
    ctl = (pd.Series(False, index=res.index) if ctl is None
           else ctl.map(lambda v: v is True or v == 1).fillna(False).astype(bool))
    ok = (res["status"] == "ok") & np.isfinite(res["beta"]) & np.isfinite(res["se"])
    sub = res[ctl & ok]
    return [(float(b), float(e)) for b, e in zip(sub["beta"], sub["se"])]


# MULTIPLICITY COMES FROM THE SHARED MODULE, NOT FROM A LOCAL COPY.
# This file used to define its own `bonferroni` and `bh`. They were verified numerically identical
# to empirical_null's over 400 random panels including ties and NaN (max |diff| = 0.0), so nothing
# changes today -- but two implementations of a multiple-testing correction inside one study is a
# divergence waiting to happen, and ehr_validate's docstring already claimed there was only one.
# The rationale that lived on the local `bh` now lives on the shared one, so it is not lost.
from empirical_null import bh, bonferroni                                # noqa: E402


def report(res: pd.DataFrame, alpha: float = ALPHA, *, mu=None, tau2=None) -> pd.DataFrame:
    """Funnel + Bonferroni + the negative-control false-positive rate.

    When a null was fitted, the CALIBRATED p is what gets corrected and reported. Correcting the
    raw p and printing the calibrated one beside it would be two different tests in one table."""
    tested = res[res.status == "ok"].copy()
    m = len(tested)
    _use = "cal_p" if (mu is not None and "cal_p" in tested.columns) else "p"
    if _use == "cal_p":
        print(f"[null] 다중검정은 보정된 p 에 적용합니다 (exp(mu)={np.exp(mu):.3f}, "
              f"tau={np.sqrt(tau2):.3f}). 원 p 는 p 열에 그대로 남습니다.")
    tested["p_bonf"] = bonferroni(tested[_use], max(m, 1))
    tested["q_bh"] = bh(tested[_use].values)
    # RERI 는 같은 가족(같은 m)에서 나온 두 번째 검정이므로 같은 분모로 보정한다. 별도의 더 작은
    # 분모를 쓰면 같은 자료에서 두 번째 기회를 싸게 얻는 것이 된다. 척도가 다를 뿐 검정 대상 쌍은
    # 동일하다.
    if "reri_p" in tested.columns:
        tested["reri_bonf"] = bonferroni(tested.reri_p, max(m, 1))
        tested["reri_q"] = bh(tested.reri_p.values)

    print("=" * 92)
    print("퍼널 (AOU_DESIGN.md 8절 — 어떤 단계도 요약해서 없애지 않는다)")
    print("=" * 92)
    print(f"\n  {'제출한 후보':<28}{len(res):>8}")
    print(f"  {'약물 개념 해석됨':<28}{int((res.status != 'unresolved').sum()):>8}")
    print(f"  {'공동노출 > 0':<28}{int((res.n_coexposed > 0).sum()):>8}")
    print(f"  {f'EPV>=5 통과 (사건>={MIN_EVENTS})':<28}{int((res.events_coexposed >= MIN_EVENTS).sum()):>8}")
    print(f"  {'검정 완료':<28}{m:>8}")
    if m == 0:
        print("\n  검정된 쌍이 없다. AOU_DESIGN.md 8절에 따라 이것은 All of Us 의 검정력에 대한")
        print("  결과이지 모델에 대한 반증이 아니며, 사후에 기준을 바꾸지 않는다.")
        return tested

    print("\n" + "=" * 92)
    print(f"다중검정 보정 — 두 방법을 나란히 계산 (m = 실제 검정 수 = {m})")
    print("=" * 92)
    hb = (tested.p_bonf < alpha) & (tested["or"] > 1)
    hq = (tested.q_bh < alpha) & (tested["or"] > 1)
    print(f"\n  {'원 p < 0.05 (보정 없음)':<44}{int(((tested.p < alpha) & (tested['or'] > 1)).sum()):>5}건")
    print(f"  {'Bonferroni p < 0.05  [Duke 2012 / Jeong 2025]':<44}{int(hb.sum()):>5}건")
    if "reri_bonf" in tested.columns and tested.reri_p.notna().any():
        _rb = (tested.reri_bonf < alpha) & (tested.reri > 0)
        _rq = (tested.reri_q < alpha) & (tested.reri > 0)
        _both = _rb & hb
        print(f"\n  가법 척도 (RERI > 0, 같은 분모 m={m})")
        print(f"  {'  RERI Bonferroni < 0.05':<44}{int(_rb.sum()):>5}건")
        print(f"  {'  RERI BH q < 0.05':<44}{int(_rq.sum()):>5}건")
        print(f"  {'  승법·가법 양쪽 Bonferroni 통과':<44}{int(_both.sum()):>5}건"
              "   <- 두 척도가 일치하는 쌍")
    print(f"  {'BH FDR q < 0.05':<44}{int(hq.sum()):>5}건")
    print(f"\n  Bonferroni 는 '거짓이 하나라도 있을 확률' 을 통제하고,")
    print(f"  BH 는 '선언한 것 중 거짓의 비율' 을 통제한다. BH 가 더 관대하며 결코 더 적게 뽑지 않는다.")
    print(f"  어느 쪽으로 확정할지는 결과를 보기 전에 문서로 정한다 (AOU_DESIGN.md 6절).")

    print("\n" + "=" * 92)
    print("검정 결과 전체 (원 p 순)")
    print("=" * 92)
    print(f"\n{'쌍':<38}{'축':<22}{'OR':>8}{'원 p':>10}{'Bonf':>10}{'BH q':>10}  판정")
    for _, r in tested.sort_values("p").iterrows():
        mark = ("Bonf+BH" if (r.p_bonf < alpha and r.q_bh < alpha and r["or"] > 1)
                else "BH만" if (r.q_bh < alpha and r["or"] > 1) else "")
        print(f"{(r.drug_a + ' + ' + r.drug_b)[:37]:<38}{r.axis[:21]:<22}{r['or']:>8.2f}"
              f"{r.p:>10.2e}{r.p_bonf:>10.2e}{r.q_bh:>10.2e}  {mark}")
    return tested


# --------------------------------------------------------------------------- selftest (offline)
def selftest() -> int:
    """Validate the statistics half against synthetic data with a KNOWN answer. No network, no PHI.

    Three checks: the EPV gate fires exactly at 55 events, a planted interaction is recovered with
    the right sign, and a true null is not called significant."""
    rng = np.random.default_rng(20260806)
    fails = []

    # ---------------------------------------------------------------- _EventIndex
    #
    # 이 접기 가정은 두 번 틀렸다. 처음에는 하한 검사가 아예 없었고, 고치면서 넣은 가드는
    # "일수 >= 0" 이라 실제 AoU 에서 오발동했다 -- 관찰기간은 1985, 노출은 1981 부터인데
    # **사건일은 1960 까지** 내려간다. 질의 쪽만 확인하고 색인 쪽을 확인하지 않은 대가였다.
    # 세 번째는 없도록 실제 범위를 여기에 박아 둔다.
    print("[selftest] _EventIndex 접기 -- 실제 AoU 날짜 범위(1960~2025)")
    _df = pd.DataFrame({"person_id": [1, 1, 2, 2, 3],
                        "dt": pd.to_datetime(["1960-01-01", "2005-06-01", "1965-03-03",
                                              "2010-01-01", "2025-01-01"])})
    _e = _EventIndex(_df)
    _got = [str(x)[:10] if pd.notna(x) else "NaT" for x in _e.first_on_or_after(
        np.array([1, 1, 2, 3]),
        pd.to_datetime(["1981-01-01", "1960-01-01", "2011-01-01", "1981-01-01"]))]
    _want = ["2005-06-01", "1960-01-01", "NaT", "2025-01-01"]
    if _got != _want:
        fails.append(f"_EventIndex 1960~2025: {_got} != {_want}")
    if not bool((np.diff(_e._key) >= 0).all()):
        fails.append("_EventIndex: 1960 사건에서 키 정렬이 깨졌습니다")
    # tau 가 그 사람의 모든 사건보다 이르면 첫 사건이 나와야 한다 (앞 사람의 것이 아니라)
    if str(_e.first_on_or_after(np.array([2]), pd.to_datetime(["1900-01-01"])).iloc[0])[:10] \
            != "1965-03-03":
        fails.append("_EventIndex: 하한 클램프가 앞 사람의 사건일을 돌려줍니다")
    # 폭이 실제로 넘칠 때는 조용한 오답이 아니라 예외
    try:
        _EventIndex(pd.DataFrame({"person_id": [1, 2],
                                  "dt": pd.to_datetime(["1800-01-01", "2100-01-01"])}))
        fails.append("_EventIndex: 폭 109,573일을 통과시켰습니다")
    except ValueError:
        pass

    # EACH CASE GETS ITS OWN STREAM. `seed_rng=rng` shared ONE generator across every call, so the
    # dataset a case received depended on how many draws the earlier cases had consumed. Adding
    # three columns to the DGP (sex_other, race_black, race_other) therefore reshuffled every
    # downstream case and flipped the b=0.7 assertion -- a change in the estimator's INPUTS
    # masquerading as a change in the estimator. Deriving the stream from the case makes each
    # assertion independent of the others and of the column count.
    def synth(n, beta_ab, event_rate=0.15, seed_rng=None, case=0):
        seed_rng = seed_rng if seed_rng is not None else np.random.default_rng(
            20260817 + case + int(round(beta_ab * 1000)))
        A = seed_rng.integers(0, 2, n).astype(float)
        B = seed_rng.integers(0, 2, n).astype(float)
        age_z = seed_rng.normal(0, 1, n)
        male = seed_rng.integers(0, 2, n).astype(float)
        # 70% of dual users actually overlap; the rest are the 'took both, never together' arm
        AB = A * B * (seed_rng.random(n) < 0.7)
        d = pd.DataFrame(dict(A=A, B=B, AB=AB.astype(float), age_z=age_z, male=male,
                              sex_other=(seed_rng.random(n) < 0.02).astype(float),
                              race_black=(seed_rng.random(n) < 0.20).astype(float),
                              race_other=(seed_rng.random(n) < 0.25).astype(float),
                              n_drugs_z=seed_rng.normal(0, 1, n),
                              followup_z=seed_rng.normal(0, 1, n),
                              n_comp_z=seed_rng.normal(0, 1, n)))
        for k in COMORBID:
            d[f"cm_{k}"] = seed_rng.integers(0, 2, n).astype(float)
        eta = np.log(event_rate / (1 - event_rate)) + 0.3 * A + 0.2 * B + beta_ab * AB \
            + 0.1 * age_z
        d["event"] = (seed_rng.random(n) < 1 / (1 + np.exp(-eta))).astype(float)
        return d

    print("=" * 88)
    print(f"1. EPV 게이트가 정확히 {MIN_EVENTS} 사건에서 열리는가 "
          f"(모수 {N_PARAMS} x EPV {EPV_MIN})")
    print("=" * 88)
    for n, expect in ((300, "below_epv"), (20000, "ok")):
        d = synth(n, 0.0)
        r = analyse_one(d)
        ok = (r["status"] == expect) or (expect == "ok" and r["events_coexposed"] < MIN_EVENTS)
        print(f"  n={n:<7} 병용사건 {r['events_coexposed']:>5}  status={r['status']:<11}"
              f"  {'PASS' if ok else 'FAIL'}")
        if not ok:
            fails.append(f"epv_gate_n{n}")
    # Boundary, derived from MIN_EVENTS rather than hard-coded: one event short must be refused,
    # exactly MIN_EVENTS must be accepted. A literal goes stale the moment the parameter count
    # changes, and a stale gate test is worse than none -- it fails for the wrong reason.
    d = synth(40000, 0.0)
    below = d[~((d.AB == 1) & (d.event == 1))]
    hits = d[(d.AB == 1) & (d.event == 1)]
    for k, expect in ((MIN_EVENTS - 1, "below_epv"), (MIN_EVENTS, "ok")):
        if len(hits) < k:
            print(f"  합성 데이터에 병용사건이 {len(hits)}건뿐 -> 경계 {k} 검증 불가")
            continue
        r = analyse_one(pd.concat([below, hits.head(k)]))
        ok = r["status"] == expect
        print(f"  병용사건 {k}건 -> status={r['status']:<11} (기대 {expect})  "
              f"{'PASS' if ok else 'FAIL'}")
        if not ok:
            fails.append(f"epv_gate_boundary_{k}")

    print("\n" + "=" * 88)
    print("2. 심어놓은 교호작용을 올바른 부호로 복원하는가")
    print("=" * 88)
    print(f"\n{'참 beta_AB':>12}{'추정 OR':>10}{'95% CI':>20}{'p':>12}")
    for b in (0.0, 0.7, 1.2):
        d = synth(40000, b)
        r = analyse_one(d)
        if r["status"] != "ok":
            print(f"{b:>12.1f}  게이트 미통과 (병용사건 {r['events_coexposed']})")
            fails.append(f"recover_gate_{b}")
            continue
        ci = ("[{:.2f}, {:.2f}]".format(r["ci_lo"], r["ci_hi"])
              if r["ci_lo"] == r["ci_lo"] else "(p>screen)")
        print(f"{b:>12.1f}{r['or']:>10.2f}{ci:>20}{r['p']:>12.2e}")
        if b == 0.0 and r["p"] < 0.05:
            fails.append("null_called_significant")
        if b > 0 and not (r["p"] < 0.05 and r["or"] > 1):
            fails.append(f"missed_effect_{b}")
        # COVERAGE IS NOT ASSERTABLE ON ONE DRAW. `ci_lo <= exp(b) <= ci_hi` is a 95% statement, so
        # checking it against a single simulated dataset fails ~5% of the time BY CONSTRUCTION --
        # it passed here only by seed luck, and reshuffling the stream exposed that. The interval is
        # still printed; what is ASSERTED is what a simulation can actually establish, in 2b below.

    print("\n" + "=" * 88)
    print("2b. 반복 추출에서 점추정이 참값 근처인가 (단일 추출 CI 커버리지를 대체)")
    print("=" * 88)
    print(f"{'참 beta_AB':>12}{'평균 추정':>12}{'편향':>10}{'복제':>7}   판정")
    for b in (0.0, 0.7, 1.2):
        est = []
        for r_ in range(6):
            dd = synth(20000, b, case=500 + r_)
            X_, y_, j_, _nm_ = build_design(dd)
            if dd.event.sum() < 1:
                continue
            est.append(firth_logit(X_, y_, j_, ci=False)["beta"])
        mb = float(np.mean(est)); bias = mb - b
        # 0.12 on the log-OR scale is ~13% on the OR scale: loose enough that 6 replicates of
        # n=20,000 will not trip it on noise, tight enough that a real estimator fault shows.
        ok = abs(bias) < 0.12
        print(f"{b:>12.1f}{mb:>12.4f}{bias:>+10.4f}{len(est):>7}   {'PASS' if ok else 'FAIL'}")
        if not ok:
            fails.append(f"bias_{b}")

    print("\n" + "=" * 88)
    print("3. Bonferroni / BH 가 정의대로 계산되는가")
    print("=" * 88)
    p = np.array([0.001, 0.01, 0.04])
    got = bonferroni(p, 17)
    exp = np.array([0.017, 0.17, 0.68])
    ok = np.allclose(got, exp, atol=1e-9)
    print(f"  m=17:  {p} -> {np.round(got,4)}   {'PASS' if ok else 'FAIL'}")
    if not ok:
        fails.append("bonferroni")
    ok2 = bonferroni([0.9], 17)[0] == 1.0
    print(f"  1.0 상한 유지: {'PASS' if ok2 else 'FAIL'}")
    if not ok2:
        fails.append("bonferroni_clip")
    # BH: q(i) = min over j>=i of p(j)*m/j -- monotone, and never above Bonferroni.
    pv = np.array([0.001, 0.008, 0.02, 0.04, 0.9])
    q = bh(pv)
    okq = np.allclose(q, [0.005, 0.02, 0.03333333, 0.05, 0.9], atol=1e-6)
    print(f"  BH q: {pv} -> {np.round(q, 4)}   {'PASS' if okq else 'FAIL'}")
    if not okq:
        fails.append("bh_values")
    mono = bool(np.all(np.diff(q) >= -1e-12))
    le_b = bool(np.all(q <= bonferroni(pv, len(pv)) + 1e-12))
    print(f"  BH 단조: {'PASS' if mono else 'FAIL'}    BH <= Bonferroni: {'PASS' if le_b else 'FAIL'}")
    if not mono:
        fails.append("bh_monotone")
    if not le_b:
        fails.append("bh_le_bonferroni")
    nq = bh(np.array([0.01, np.nan, 0.02]))
    okn = bool(np.isnan(nq[1]) and np.allclose(nq[[0, 2]], [0.02, 0.02], atol=1e-9))
    print(f"  NaN 은 m 에서 제외: {'PASS' if okn else 'FAIL'}")
    if not okn:
        fails.append("bh_nan")

    # ------------------------------------------------------------------ 4. namespace integrity
    #
    # STATIC, because the failure it catches is not reachable from synthetic data. `a` is the
    # argparse namespace for every branch of main(), and main() is 600 lines with a per-pair loop
    # full of one-letter locals. `b, a = _COALESCE_STATS` rebound it to an int and the census died
    # one row into the loop -- AFTER the 98.5M-row exposure pull, ~40 minutes in, on the only path
    # (--census inside the enclave) that selftest cannot exercise. A parse is free and catches the
    # whole class rather than the one instance.
    # ------------------------------------------------------- 5. resolution cascade (fake vocab)
    #
    # THE CASCADE HAD NO TEST, WHICH IS WHY IT SHIPPED BROKEN. It reported 29 unresolved -> 3 and
    # was believed, while every one of the 22 it "rescued" retrieved zero exposures because a
    # `Precise Ingredient` is not an ancestor of any clinical drug concept. The offline check is a
    # fake vocabulary with exactly that shape: PIN concepts that exist and have no descendants,
    # alongside the Ingredient each one should have reached. The assertion that matters is the
    # last one -- no concept without descendants may ever be accepted, whatever pass found it.
    print("\n" + "=" * 88)
    print("5. 성분 해석 캐스케이드 -- 후손 0 개념을 거부하고 다음 전략으로 넘기는가")
    print("=" * 88)
    _C = pd.DataFrame([
        ("warfarin", 1001, "Ingredient", "S"),
        ("alendronate", 1002, "Ingredient", "S"),
        ("saxagliptin", 1003, "Ingredient", "S"),
        ("fluticasone", 1004, "Ingredient", "S"),
        ("zoledronate", 1005, "Ingredient", "S"),
        ("alendronic acid", 2001, "Precise Ingredient", None),
        ("saxagliptin anhydrous", 2002, "Precise Ingredient", None),
        ("fluticasone propionate", 2003, "Precise Ingredient", None),
        ("zoledronic acid anhydrous", 2004, "Precise Ingredient", None),
        ("orphanium besylate", 2005, "Precise Ingredient", None),   # PIN with no Ingredient at all
    ], columns=["nm", "concept_id", "cls", "std"])
    _DESC = {1001: 40, 1002: 33, 1003: 12, 1004: 51, 1005: 21}      # PINs: none
    _REL = {"fluticasone propionate": (1004, "fluticasone")}

    class _FakeVocab(Backend):
        def __init__(self):
            self.cdr = "fake"

        def _ing_exact(self, names, classes, standard_only=True):
            d = _C[_C.nm.isin({str(n).lower() for n in names}) & _C.cls.isin(classes)]
            if standard_only:
                d = d[d["std"] == "S"]
            return pd.DataFrame({"nm": d.nm, "concept_id": d.concept_id, "concept_name": d.nm})

        def descendant_counts(self, concept_ids):
            return {int(c): _DESC[int(c)] for c in concept_ids if int(c) in _DESC}

        def precise_to_ingredient(self, names):
            r = [(n, _REL[n][0], _REL[n][1]) for n in names if n in _REL]
            return pd.DataFrame(r, columns=["nm", "concept_id", "concept_name"])

    _want = ["warfarin", "alendronic acid", "saxagliptin anhydrous", "fluticasone propionate",
             "zoledronic acid anhydrous", "orphanium besylate", "unobtainium"]
    _expect = {"warfarin": 1001, "alendronic acid": 1002, "saxagliptin anhydrous": 1003,
               "fluticasone propionate": 1004, "zoledronic acid anhydrous": 1005}
    import io as _io
    import contextlib as _ctx
    with _ctx.redirect_stdout(_io.StringIO()):          # the cascade is chatty; only judge it here
        _res = _FakeVocab().ingredients(_want)
    _got = dict(zip(_res.nm, _res.concept_id))
    _bad = []
    for _k in _want:
        _w = _expect.get(_k)
        _g = _got.get(_k)
        _ok = (_g == _w) if _w else (_k not in _got)
        _tail = "" if _ok else f"   (기대 {_w if _w else '미해석'})"
        print(f"  {'PASS' if _ok else 'FAIL'}  {_k:<28} -> {_g if _g else '미해석'}{_tail}")
        if not _ok:
            _bad.append(_k)
    _pin = [k for k, v in _got.items() if int(v) >= 2000]
    if _pin:
        print(f"  FAIL  후손 0 인 Precise Ingredient 가 채택됨: {_pin}")
        _bad += _pin
    else:
        print("  PASS  후손 0 개념은 하나도 채택되지 않음")
    if _bad:
        fails.append("resolve_cascade")

    # ------------------------------------------------- 8. the calibration panel is reachable
    #
    # THE TEST THAT WAS MISSING, AND THE SHAPE OF THE MISS. A previous smoke built a results frame
    # by hand -- with an `se` column -- and checked calibration against it. It passed. The real
    # path builds the frame from analyse_one, which did not return `se`, so null_panel filtered
    # every control out and --run died after three hours of pair loop claiming All of Us had no
    # power. This section goes through analyse_one and null_panel, the same functions main() uses.
    print("\n" + "=" * 88)
    print("8. 경험적 널 패널이 실제 추정 경로에서 만들어지는가")
    print("=" * 88)
    _rows8 = []
    for _i in range(8):
        _d8 = synth(6000, 0.0, event_rate=0.30, case=900 + _i)
        _rows8.append({"is_control": True, **analyse_one(_d8)})
    _res8 = pd.DataFrame(_rows8)
    _has_se = "se" in _res8.columns
    print(f"  {'PASS' if _has_se else 'FAIL'}  analyse_one 이 `se` 를 반환: {_has_se}")
    if not _has_se:
        fails.append("no_se")
    _fit8 = int((_res8.status == "ok").sum())
    try:
        _panel8 = null_panel(_res8)
    except RuntimeError as _e:
        print(f"  FAIL  null_panel: {_e}")
        _panel8 = []
        fails.append("null_panel")
    print(f"  적합된 대조 {_fit8}/8 -> 패널 {len(_panel8)}건")
    _ok8 = len(_panel8) == _fit8 and _fit8 >= 5
    print(f"  {'PASS' if _ok8 else 'FAIL'}  적합된 대조가 모두 패널에 들어감 (>=5)")
    if not _ok8:
        fails.append("panel_empty")
    else:
        _mu8, _t8 = _fit_null(_panel8)
        print(f"  PASS  널 적합됨: exp(mu)={np.exp(_mu8):.3f}  tau={np.sqrt(max(_t8,0)):.3f}")

    # ------------------------------------------------- 7. gate-before-covariates equivalence
    #
    # The optimisation above is only legitimate if analyse_one returns the same thing before and
    # after the covariates exist. That is an argument about which branch runs, so it is checked
    # rather than asserted: a below-gate frame is analysed bare and again with every covariate
    # attached, and the two dicts must be identical.
    print("\n" + "=" * 88)
    print("7. 게이트를 공변량 앞으로 당겨도 결과가 같은가")
    print("=" * 88)
    _rg = np.random.default_rng(20260819)
    _n = 4000
    _bare = pd.DataFrame({
        "A": _rg.integers(0, 2, _n).astype(float),
        "B": _rg.integers(0, 2, _n).astype(float),
        "AB": (_rg.random(_n) < 0.02).astype(float),
        "event": (_rg.random(_n) < 0.004).astype(float),
    })
    _full = _bare.copy()
    for _c in ("age_z", "male", "sex_other", "race_black", "race_other",
               "n_drugs_z", "followup_z", "n_comp_z"):
        _full[_c] = _rg.normal(0, 1, _n)
    for _k in COMORBID:
        _full[f"cm_{_k}"] = _rg.integers(0, 2, _n).astype(float)
    _r1, _r2 = analyse_one(_bare), analyse_one(_full)
    _ev = int(_bare.loc[_bare.AB == 1, "event"].sum())
    _same = _r1 == _r2 and _r1["status"] == "below_epv"
    print(f"  병용팔 사건 {_ev} < 게이트 {MIN_EVENTS}: "
          f"{'below_epv' if _r1['status'] == 'below_epv' else _r1['status']}")
    print(f"  {'PASS' if _same else 'FAIL'}  공변량 없이 / 있이 결과 동일: {_same}")
    if not _same:
        print(f"     bare={_r1}\n     full={_r2}")
        fails.append("gate_early")

    # ------------------------------------------------- 6. enclave import self-containment
    #
    # STATIC, AND FOR THE SAME REASON AS SECTION 4: the failure is unreachable from synthetic data.
    # Inside the All of Us workbench this file runs as `python scripts/aou_analysis.py`, so
    # sys.path[0] is scripts/ and the repository root is NOT importable. A `from ddi_pipeline...`
    # buried in a --run-only function therefore passes every offline test, passes the census, and
    # then kills all four rungs of --run -- which is exactly what it did, two minutes in, after a
    # 27-minute census. Imports are cheap to enumerate; a parse costs nothing and covers the
    # function-local ones a reader scanning the header would miss.
    print("\n" + "=" * 88)
    print("6. 엔클레이브에서 임포트 가능한 것만 쓰는가 (정적 검사)")
    print("=" * 88)
    import ast as _ast2
    import sys as _sys2
    _ok_top = set(_sys2.stdlib_module_names) | {"numpy", "pandas", "scipy", "pyarrow",
                                                "pandas_gbq", "google", "psutil"}
    # sqlalchemy 는 엔클레이브에 없고, 있을 필요도 없다. Backend._connect() 안에서만 임포트되고
    # _connect() 는 _DIALECT != "bigquery" 일 때만 호출된다 -- 즉 All of Us 밖에서만이다. 정적
    # 검사는 지연 임포트를 구분하지 못하므로 여기서 면제하되, 면제가 실제로 성립하는지는
    # 아래 7절이 실행 시점에 확인한다. 면제를 주장으로 두지 않고 검사로 만든다.
    _ok_top |= {"sqlalchemy"}
    # pyspark is exempt for the same reason and on the same terms: it is imported only inside
    # Backend._spark(), which only q() reaches and only when _DIALECT == "spark" -- i.e. at VUMC,
    # never inside All of Us. Section 7 below checks that claim at run time rather than trusting it.
    _ok_top |= {"pyspark"}
    _ok_top |= {q.stem for q in Path(__file__).parent.glob("*.py")}   # siblings in scripts/
    _found = []
    for _n in _ast2.walk(_ast2.parse(Path(__file__).read_text())):
        if isinstance(_n, _ast2.Import):
            _found += [(_n.lineno, al.name) for al in _n.names]
        elif isinstance(_n, _ast2.ImportFrom) and _n.module and _n.level == 0:
            _found.append((_n.lineno, _n.module))
    _out = sorted({(ln, m) for ln, m in _found if m.split(".")[0] not in _ok_top})
    if _out:
        for ln, m in _out:
            print(f"  FAIL  줄 {ln}: `{m}` 은 엔클레이브에서 임포트할 수 없습니다")
        print("        stdlib / numpy,pandas,scipy / scripts 의 형제 모듈만 허용됩니다.")
        fails.append("enclave_imports")
    else:
        print(f"  PASS  임포트 {len({m for _, m in _found})}종 모두 엔클레이브에서 해결 가능")

    print("\n" + "=" * 88)
    print("7. bigquery 방언에서 _connect() 가 호출되지 않는가 (sqlalchemy 면제의 근거)")
    print("=" * 88)
    _be7 = Backend.__new__(Backend)
    _be7.cdr, _be7._conn = "x", None
    _touched = []
    _be7._connect = lambda: (_touched.append(1), (_ for _ in ()).throw(
        AssertionError("bigquery 인데 _connect() 가 불렸습니다")))[0]
    _sql7 = "SELECT 1 FROM `x.person`"
    if _DIALECT == "bigquery":
        _t7 = _be7._translate(_sql7)
        if _t7 != _sql7:
            print("  FAIL  bigquery 인데 SQL 이 변환되었습니다"); fails.append("bq_untouched")
        elif _touched:
            print("  FAIL  _connect() 가 호출되었습니다"); fails.append("bq_untouched")
        else:
            print("  PASS  SQL 무변환 · _connect() 미호출 -- sqlalchemy 는 도달 불가")
    else:
        print(f"  SKIP  현재 방언이 {_DIALECT} 입니다 (이 검사는 bigquery 에서만 의미가 있습니다)")

    print("\n" + "=" * 88)
    print("4. main() 안에서 argparse 네임스페이스 `a` 가 다른 것으로 덮이지 않는가 (정적 검사)")
    print("=" * 88)
    import ast as _ast
    _src = Path(__file__).read_text()
    _bad = []
    for _fn in _ast.walk(_ast.parse(_src)):
        if not (isinstance(_fn, _ast.FunctionDef) and _fn.name == "main"):
            continue
        for _n in _ast.walk(_fn):
            _t = []
            if isinstance(_n, _ast.Assign):
                _t = _n.targets
            elif isinstance(_n, (_ast.For, _ast.AsyncFor)):
                _t = [_n.target]
            elif isinstance(_n, _ast.withitem) and _n.optional_vars:
                _t = [_n.optional_vars]
            elif isinstance(_n, (_ast.AugAssign, _ast.AnnAssign)):
                _t = [_n.target]
            for _tg in _t:
                for _sub in _ast.walk(_tg):
                    # comprehension targets are NOT walked here on purpose: they have their own
                    # scope in Python 3 and cannot leak into the enclosing function.
                    if isinstance(_sub, _ast.Name) and _sub.id == "a":
                        _bad.append(_sub.lineno)
    _bad = sorted(set(_bad))
    _expected = [_i for _i, _l in enumerate(_src.splitlines(), 1)
                 if _l.strip().startswith("a = ap.parse_args()")]
    _viol = [_l for _l in _bad if _l not in _expected]
    if _viol:
        print(f"  FAIL -- `a` 재바인딩 {len(_viol)}곳: 줄 {_viol}")
        print("         main() 안에서 `a` 는 argparse 네임스페이스 전용입니다. 밑줄 이름을 쓰세요.")
        fails.append("namespace_a")
    else:
        print(f"  PASS -- `a` 는 줄 {_expected} 의 parse_args() 한 곳에서만 바인딩됩니다")

    # ==============================================================================================
    # D6 -- COHORT='both-exposed'. Every claim the restricted arm rests on, tested.
    # ==============================================================================================
    global COHORT, QTC_COHORT, QTC_FORMULA
    _save = (COHORT, QTC_COHORT, QTC_FORMULA)
    try:
        _n = 4000
        _rs = np.random.default_rng(20260831)

        def _frame(n, b3, cell4_shift=0.0):
            """Five-cell synthetic data. `cell4_shift` breaks log-additivity in cell 4 ONLY --
            which is the exact departure AOU_DESIGN.md D6 simulated."""
            g = _rs.integers(0, 5, n)              # 0 neither 1 a_only 2 b_only 3 seq 4 conc
            A = np.isin(g, [1, 3, 4]).astype(float)
            B = np.isin(g, [2, 3, 4]).astype(float)
            AB = (g == 4).astype(float)
            age = _rs.normal(size=n)
            lp = -2.0 + 0.4 * A + 0.5 * B + b3 * AB + 0.3 * age + cell4_shift * (g == 3)
            y = (_rs.random(n) < 1 / (1 + np.exp(-lp))).astype(float)
            d = pd.DataFrame({"A": A, "B": B, "AB": AB, "event": y, "age_z": age,
                              "male": _rs.integers(0, 2, n).astype(float)})
            for _c in ("race_black", "race_other", "sex_other"):
                d[_c] = _rs.integers(0, 2, n).astype(float)
            d["followup_z"] = _rs.normal(size=n)
            d["n_drugs_z"] = _rs.normal(size=n)
            d["n_comp_z"] = _rs.normal(size=n)
            for k in COMORBID:
                d[f"cm_{k}"] = _rs.integers(0, 2, n).astype(float)
            return d

        print("\n" + "=" * 88)
        print("D6-1. 제한 코호트에서 설계행렬이 올바른 폭·이름·AB 색인을 갖는가")
        print("=" * 88)
        _d = _frame(_n, 0.6)
        _r = _d[(_d.A == 1) & (_d.B == 1)]
        COHORT = "both-exposed"
        _X, _y, _j, _nm = build_design(_r)
        _want_w = N_PARAMS - 2
        if _X.shape[1] != _want_w:
            print(f"  FAIL  폭 {_X.shape[1]} != {_want_w}"); fails.append("d6_width")
        elif "A" in _nm or "B" in _nm:
            print(f"  FAIL  A/B 열이 남아 있습니다: {_nm}"); fails.append("d6_names")
        elif _nm[_j] != "AB":
            print(f"  FAIL  AB 색인 {_j} 이 가리키는 것은 {_nm[_j]}"); fails.append("d6_abidx")
        elif design_width() != _want_w:
            print(f"  FAIL  design_width() {design_width()} != {_want_w}"); fails.append("d6_dw")
        else:
            print(f"  PASS  폭 {_want_w}, AB 색인 {_j}, 이름 {_nm[:4]}...")

        print("\n" + "=" * 88)
        print("D6-2. 제한 아닌 프레임을 넘기면 조용히 다른 추정량이 되지 않고 예외가 나는가")
        print("=" * 88)
        try:
            build_design(_d)                      # full frame while COHORT says restricted
            print("  FAIL  예외 없이 통과했습니다 -- 칸 ①②③ 이 절편에 흡수됩니다")
            fails.append("d6_guard")
        except RuntimeError as _e:
            print(f"  PASS  거부됨: {str(_e)[:70]}...")

        print("\n" + "=" * 88)
        print("D6-3. 게이트 수량이 제한 전후로 불변인가 (게이트를 먼저 두는 근거)")
        print("=" * 88)
        _cf, _cr = epv_counts(_d), epv_counts(_r)
        _inv = [k for k in ("n_coexposed", "n_both_ever", "events_coexposed",
                            "n_both_seq", "n_both_conc", "ev_both_seq", "ev_both_conc")
                if _cf[k] != _cr[k]]
        if _inv:
            print(f"  FAIL  제한이 게이트 수량을 바꿉니다: {_inv}"); fails.append("d6_gate_inv")
        elif not (_cr["n_neither"] == _cr["n_a_only"] == _cr["n_b_only"] == 0):
            print("  FAIL  제한 프레임에 ①②③ 이 남아 있습니다"); fails.append("d6_cells")
        else:
            print(f"  PASS  events_coexposed {_cf['events_coexposed']} 불변, ①②③ = 0, "
                  f"n_person {_cf['n_person']} -> {_cr['n_person']}")

        print("\n" + "=" * 88)
        print("D6-4. 로그가법성이 성립하면 두 적합이 일치하고, 깨지면 제한 쪽만 불편인가")
        print("=" * 88)
        _B3 = 0.6

        def _fit(df, cohort_mode):
            global COHORT
            COHORT = cohort_mode
            _x, _yy, _jj, _ = build_design(df)
            return float(firth_logit(_x, _yy, _jj, ci=False)["beta"])

        # WHAT THE TRUE VALUE IS WHEN CELL 4 MOVES, AND WHY THE FIRST VERSION OF THIS TEST WAS
        # WRONG. The estimand is log-odds(5) - log-odds(4). Shifting cell 4 by `s` therefore moves
        # the estimand itself to b3 - s; it does not leave a fixed b3 for the restricted fit to
        # recover. The first draft asserted the restricted fit should return b3 under a shift, and
        # it failed -- correctly, because the restricted fit had returned the shifted contrast to
        # two decimal places. D6's "-0.005" is measured against the shifted contrast for exactly
        # this reason; the restricted fit tracks whatever cell 4 actually is, which is the point of
        # not modelling it.
        _SHIFT = 0.5              # cell 4 sits ABOVE the constraint -- D6's direction, biasing up
        _true_d = _B3 - _SHIFT
        _clean = _frame(60000, _B3, cell4_shift=0.0)
        _b_full = _fit(_clean, "full")
        _b_rest = _fit(_clean[(_clean.A == 1) & (_clean.B == 1)], "both-exposed")
        _dirty = _frame(60000, _B3, cell4_shift=_SHIFT)
        _b_full_d = _fit(_dirty, "full")
        _b_rest_d = _fit(_dirty[(_dirty.A == 1) & (_dirty.B == 1)], "both-exposed")
        COHORT = "both-exposed"
        _ok_clean = abs(_b_full - _b_rest) < 0.12 and abs(_b_rest - _B3) < 0.12
        _err_full, _err_rest = _b_full_d - _true_d, _b_rest_d - _true_d
        # Three claims, all of them D6's: the restricted fit is unbiased for the contrast that is
        # actually there; the full-cohort fit is not; and its error runs UPWARD when cell 4 sits
        # above the constraint, which is the direction that manufactures apparent harm.
        _ok_dirty = (abs(_err_rest) < 0.12) and (abs(_err_full) > abs(_err_rest)) and (_err_full > 0)
        print(f"  가법성 성립: full {_b_full:+.3f}  restricted {_b_rest:+.3f}  (참값 {_B3:+.3f})")
        print(f"  가법성 깨짐(셀④ {_SHIFT:+.1f}): 참 대비값은 {_true_d:+.3f} 로 이동")
        print(f"    full {_b_full_d:+.3f} (편향 {_err_full:+.3f})   "
              f"restricted {_b_rest_d:+.3f} (편향 {_err_rest:+.3f})")
        if not _ok_clean:
            print("  FAIL  가법성이 성립하는데 두 적합이 다릅니다"); fails.append("d6_agree")
        elif not _ok_dirty:
            print("  FAIL  제한 적합이 불편이 아니거나, full 이 위쪽으로 더 틀리지 않았습니다")
            fails.append("d6_bias")
        else:
            print(f"  PASS  성립 시 일치 / 깨질 때 restricted 불편({_err_rest:+.3f}), "
                  f"full 은 위쪽으로 {_err_full:+.3f} -- D6 의 +0.23 과 같은 방향")

        print("\n" + "=" * 88)
        print("D6-5. 제한 모드에서 RERI 가 숫자가 아니라 NaN 인가 (비노출 칸이 없으므로)")
        print("=" * 88)
        COHORT = "both-exposed"
        _X, _y, _j, _nm = build_design(_r)
        _f = firth_logit(_X, _y, _j, ci=False, want_cov=True)
        _rr = _reri(_f, _nm)
        if any(np.isfinite(_rr.get(k, np.nan)) for k in ("reri", "reri_p", "or_a_only")):
            print(f"  FAIL  RERI 가 계산되었습니다: {_rr}"); fails.append("d6_reri")
        else:
            print("  PASS  RERI 전부 NaN")

        # ==========================================================================================
        # variant_tag -- the guard against a sensitivity run overwriting the published artifact.
        # ==========================================================================================
        print("\n" + "=" * 88)
        print("V. 민감도 실행이 주 결과 파일과 다른 경로에 쓰는가")
        print("=" * 88)
        _seen, _bad = {}, []
        for _co in ("full", "both-exposed"):
            for _qc in ("all", "measured"):
                for _qf in ("pooled", "fridericia", "bazett"):
                    COHORT, QTC_COHORT, QTC_FORMULA = _co, _qc, _qf
                    _t = variant_tag()
                    if _t in _seen:
                        _bad.append(f"{(_co,_qc,_qf)} 와 {_seen[_t]} 가 같은 태그 {_t!r}")
                    _seen[_t] = (_co, _qc, _qf)
        COHORT, QTC_COHORT, QTC_FORMULA = "full", "all", "pooled"
        if _bad:
            print("  FAIL  " + "; ".join(_bad)); fails.append("variant_collision")
        elif variant_tag() != "":
            print(f"  FAIL  주 분석의 태그가 비어 있지 않습니다: {variant_tag()!r}")
            fails.append("variant_default")
        else:
            print(f"  PASS  12개 조합 전부 고유한 접미사, 주 분석은 빈 문자열 "
                  f"(예: {sorted(k for k in _seen if k)[:3]})")
    finally:
        COHORT, QTC_COHORT, QTC_FORMULA = _save

    print("\n" + "=" * 88)
    print("전부 통과" if not fails else "FAILED: " + ", ".join(fails))
    print("=" * 88)
    return 1 if fails else 0


def main() -> None:
    # Declared here because --epv rebinds them below, and a `global` after the first use of
    # the name in this function is a SyntaxError -- the help text reads N_PARAMS.
    global MIN_EVENTS, EPV_MIN, N_PARAMS, CI_SCREEN, INDEX_DATE, ROUTE_POLICY
    global COHORT, QTC_COHORT, QTC_FORMULA
    ap = argparse.ArgumentParser()
    ap.add_argument("--resolve", action="store_true", help="개념 해석 결과를 출력하고 멈춘다")
    ap.add_argument("--run", action="store_true", help="전체 분석 실행")
    ap.add_argument("--n-params", dest="n_params", type=int, default=None,
                    choices=(11, 13, 15, 17),
                    help="공변량 개수. 중첩 사다리이며 각 단이 실제 모델이다 (열 수가 이 값과 "
                         "다르면 build_design 이 예외를 던진다). 17=전체 / 15=n_drugs_z·"
                         "n_comp_z 제외(시점 보정 불가) / 13=race 2개 추가 제외 / "
                         "11=followup_z(붕괴변수 가능)·sex_other 추가 제외. A·B·AB 는 절대 "
                         "빠지지 않는다. EPV 게이트는 5 x 모수로 함께 움직인다.")
    ap.add_argument("--epv", type=float, default=None,
                    help=f"events-per-variable 문턱 (기본 {EPV_MIN}). --n-params 와 조합 가능. "
                         "5 미만은 Vittinghoff & McCulloch (2007) 의 허용 구간 밖이라 구간 "
                         "포함확률이 떨어지므로, 거기서만 나오는 히트는 더 약한 결과다.")
    ap.add_argument("--census", action="store_true",
                    help="검정력 인구조사: 동시노출·사건 수만 세고 Firth 적합 전에 멈춘다. "
                         "출력은 주변 도수뿐이므로 결과를 본 것이 아니며, 이 수치로 후보를 "
                         "고르는 것은 검정력에 기반한 선택이지 결과에 기반한 선택이 아니다.")
    ap.add_argument("--selftest", action="store_true", help="통계 로직만 오프라인 검증")
    ap.add_argument("--model", default="logistic", choices=("logistic", "cox"),
                    help="logistic = the original whole-cohort Firth model; cox = time-varying Cox (aou_cox_tv.py): "
                         "index date at the first prescription of either drug, current-exposure coding, "
                         "covariates at the index date, never-users excluded")
    ap.add_argument("--scenario", default="S1_strict",
                    choices=["S1_strict", "S2_broad", "S3_deep", "NC_panel", "NC2_emergent",
                             "VUMC"],
                    help="어느 후보 집합을 돌릴지. 앞의 셋은 탐색적이며 우열 없음 "
                         "(AOU_DESIGN.md 5b절). NC_panel 은 음성대조 패널을 후보와 **동일한** "
                         "경로로 통과시키기 위한 출력 슬롯이다 -- 결과가 "
                         "aou_results_raw_NC_panel_p17.csv 로 따로 쓰이므로 확증 결과 파일을 "
                         "덮어쓰지 않는다. VUMC 는 외부 재현 사이트의 출력 슬롯이다. 어느 쪽도 "
                         "분석을 바꾸지 않는다 -- 시나리오는 후보 파일의 기본 경로와 출력 파일명, "
                         "결과 CSV 의 scenario 열에만 쓰이고, 이 값으로 분기하는 코드는 없다.")
    ap.add_argument("--candidates", default=None,
                    help="기본값: results/aou/aou_candidates_<scenario>.csv")
    ap.add_argument("--emergence", default="as-is",
                    choices=["as-is", "emergent", "emergent+unknown", "all"],
                    help="SIDER 기준 후보 범위. emergent = 둘 다 SIDER 등재 & 어느 쪽도 이 축을 "
                         "단독으로 일으키지 않음. unknown = 최소 한쪽이 SIDER 미등재(따라서 "
                         "'아무도 단독으로 일으키지 않는다'가 미검증). 'as-is' 는 CSV 를 그대로 "
                         "쓴다 -- S1_strict 는 이미 emergent 전용, S2_broad 는 emergent+unknown "
                         "이므로 동결된 계획을 재현하려면 as-is 가 맞다. "
                         "WARNING: 범위를 좁히면 Bonferroni 분모 m 도 줄어든다. 결과를 본 뒤에 "
                         "고르면 그건 검정 다중성을 숨기는 것이다 -- 실행 전에 정하라.")
    ap.add_argument("--calibration", default="off", choices=["off", "on"],
                    help="경험적 널 보정 (Schuemie 2014). 기본 OFF -- AOU_DESIGN.md 7절이 이 "
                         "실행에서 음성대조를 의도적으로 연기했기 때문이며, 동결된 계획을 코드가 "
                         "말없이 바꾸지 않는다. ON 으로 켜려면 --negative-controls 로 패널을 "
                         "줘야 하고, 그 패널은 후보와 '동일한' analyse_one 경로를 통과한다.")
    ap.add_argument("--negative-controls", dest="neg_controls", default=None,
                    help="음성대조 CSV (drug_a,drug_b,axis). --calibration on 에 필수. "
                         "AOU_DESIGN.md 7절이 지목한 CRESCENDDI 864 트리플이 여기 들어간다.")
    ap.add_argument("--route-policy", dest="route_policy", default=ROUTE_POLICY,
                    choices=["systemic", "all"],
                    help="어느 조제를 노출로 셀 것인가. systemic=aou_routes 의 분자별 규칙(기본), "
                         "all=경로를 보지 않음(예전 동작). 측정치: clotrimazole 조제의 72.5%%, "
                         "mometasone 의 88%%, hydrocortisone 의 53%% 가 국소·국한 경로다.")
    ap.add_argument("--index-date", dest="index_date", default=INDEX_DATE,
                    choices=["either", "both"],
                    help="위험시작 기준. either=둘 중 먼저 시작한 약(기본, 기존 동작), "
                         "both=두 약이 모두 시작된 날. both 는 두 약이 다 시작되기 전의 사건을 "
                         "위험집합에서 빼며, AB 대조의 양쪽 arm 에 같은 규칙으로 적용된다.")
    ap.add_argument("--ci-screen", dest="ci_screen", type=float, default=None,
                    help=f"프로파일 구간을 계산할 p 문턱 (기본 {CI_SCREEN}). 구간은 보고되는 "
                         f"곳에서만 계산하면 되므로, 실제 다중검정 문턱에 맞추면 크게 절약됩니다.")
    ap.add_argument("--null-boot", type=int, default=0,
                    help="(mu,tau) 재표본 오차를 구간에 전파 (0=끄기). 측정 결과 구간을 체계적으로 "
                         "넓히지는 않는다 -- empirical_null.calibrate 문서 참조.")
    ap.add_argument("--cohort", default=_DEF_COHORT, choices=("full", "both-exposed"),
                    help="AOU_DESIGN.md D6 민감도. full=다섯 칸 전부(주 분석). "
                         "both-exposed=A·B 를 모두 쓴 사람만(칸 ④⑤). 후자는 "
                         "log-odds(④)=b0+b1+b2 로그가법성 가정을 쓰지 않는다. A·B 열이 "
                         "상수가 되므로 설계에서 빠지고 게이트도 2모수만큼 내려간다.")
    ap.add_argument("--qtc-cohort", dest="qtc_cohort", default=_DEF_QTC_COHORT,
                    choices=("all", "measured"),
                    help="AOU_DESIGN.md D2 민감도. measured=QTc 행에 한해 해석 가능한 QTc "
                         "측정치를 1회 이상 가진 사람으로 코호트를 제한한다(확인편향). "
                         "다른 축은 영향받지 않는다.")
    ap.add_argument("--qtc-formula", dest="qtc_formula", default=_DEF_QTC_FORMULA,
                    choices=("pooled", "fridericia", "bazett"),
                    help="AOU_DESIGN.md D2 민감도. pooled=세 LOINC 개념 전부(주 분석). "
                         "fridericia/bazett=해당 보정식 개념만. 동결된 개념집합과 교집합을 "
                         "취하므로 단위가 틀린 개념이 다시 들어오지 않는다.")
    a = ap.parse_args()

    if a.selftest:
        sys.exit(selftest())
    # SET BEFORE THE GATE IS COMPUTED. design_width() reads COHORT, and MIN_EVENTS reads
    # design_width(); binding COHORT after the --n-params block would gate the restricted arm at
    # the full arm's event floor.
    COHORT, QTC_COHORT, QTC_FORMULA = a.cohort, a.qtc_cohort, a.qtc_formula
    if COHORT != "full":
        print(f"[cohort] --cohort {COHORT}: A·B 를 모두 쓴 사람만 적합합니다 (AOU_DESIGN.md D6). "
              f"A·B 열은 상수이므로 설계에서 빠지고, 설계폭 {N_PARAMS} -> {design_width()}. "
              f"RERI 는 비노출 칸이 없으므로 NaN 입니다.")
    if QTC_COHORT != "all" or QTC_FORMULA != "pooled":
        print(f"[qtc] --qtc-cohort {QTC_COHORT} --qtc-formula {QTC_FORMULA} "
              f"(AOU_DESIGN.md D2). QTc 축 행에만 적용됩니다.")
    # THE LADDER AND THE GATE ARE REBOUND FROM FROZEN DEFAULTS ON EVERY CALL, unconditionally.
    #
    # Same leak as the argparse defaults above, one level deeper: N_PARAMS, EPV_MIN and MIN_EVENTS
    # are module globals that main() assigns, so a second in-process call that omits --n-params or
    # --epv would otherwise keep the first call's ladder rung and event floor while reporting the
    # default in its own log line. Recomputing from `_DEF_*` costs nothing and makes each
    # invocation independent of the ones before it.
    N_PARAMS = int(a.n_params) if a.n_params else _DEF_N_PARAMS
    EPV_MIN = float(a.epv) if a.epv else _DEF_EPV_MIN
    MIN_EVENTS = math.ceil(EPV_MIN * design_width())
    if a.n_params:
        _drop = {17: "(전체)", 15: "n_drugs_z, n_comp_z 제외",
                 13: "+ race_black, race_other 제외",
                 11: "+ followup_z, sex_other 제외"}[int(a.n_params)]
        print(f"[model] 공변량 {N_PARAMS}개 {_drop} -> 설계폭 {design_width()} "
              f"-> 게이트 {MIN_EVENTS} 사건")
    elif COHORT != "full":
        print(f"[model] 설계폭 {design_width()} -> 게이트 {MIN_EVENTS} 사건")
    ROUTE_POLICY = a.route_policy
    if a.index_date != INDEX_DATE:
        INDEX_DATE = a.index_date
    print(f"[model] 위험시작 --index-date {INDEX_DATE}"
          + ("  (두 약이 모두 시작된 날부터 사건을 집계)" if INDEX_DATE == "both"
             else "  (둘 중 먼저 시작한 약부터 -- 기존 동작)"))
    if a.ci_screen is not None:
        # THE INTERVAL IS THE EXPENSIVE PART AND IT IS ONLY EVER PRINTED FOR REPORTED ROWS. One
        # profile interval is ~120 constrained refits: measured at 219 s per test on a 120,000-row
        # cohort before the leverage fix and 92 s after, against 2.5 s for the p-value alone. The
        # default screen of 0.01 is ~160x looser than the Bonferroni threshold this study can
        # actually report at (0.05/786 = 6.4e-05), so most of that time buys intervals for rows
        # that will never appear. Passing the real threshold (with margin for BH-only hits) is the
        # same policy the default already states, applied to the number we now know from the
        # census. Rows above the screen carry NaN intervals -- never Wald ones.
        _old_ci, CI_SCREEN = CI_SCREEN, float(a.ci_screen)
        print(f"[model] 프로파일 구간 문턱 {_old_ci} -> {CI_SCREEN:.3g} "
              f"(이보다 큰 p 는 구간 NaN)")
    if a.epv:
        # Rebind the module global rather than threading a parameter through: epv_counts,
        # analyse_one and the census reporter all read MIN_EVENTS, and a second source for the
        # same number is how N_PARAMS came to be 11, 13 and 17 simultaneously in this codebase.
        _oldg = math.ceil(_DEF_EPV_MIN * design_width())
        print(f"[epv] EPV {EPV_MIN} x {design_width()} 모수 -> 게이트 {_oldg} -> {MIN_EVENTS} 사건. "
              f"모델은 그대로 {N_PARAMS} 공변량입니다"
              + ("" if EPV_MIN >= 5 else "  <-- EPV<5: 구간 포함확률 저하 구간 (민감도 전용)"))
    if not (a.resolve or a.run or a.census):
        ap.error("--resolve, --run, --census, --selftest 중 하나를 지정하세요")

    cpath = a.candidates or str(AOU / f"aou_candidates_{a.scenario}.csv")
    work = pd.read_csv(cpath)
    # 빈 후보표는 여기서 멈춘다. 예전에는 그대로 진행해서 축 개념 해석을 마친 뒤
    # descendants() 가 `IN ()` 을 만들어 BigQuery 문법 오류로 죽었다 -- 원인이 후보 파일에
    # 있다는 것을 짐작할 수 없는 자리에서, 조회를 다 태운 뒤에.
    if not len(work):
        raise SystemExit(f"후보표가 비어 있습니다: {cpath}\n"
                         f"파일이 실제로 채워졌는지 확인하세요 (wc -l {cpath}).")
    # candidate_id 는 쌍 루프가 모든 행에 붙이는 식별자다(2232행 근처). 음성대조를 덧붙이는
    # 경로에는 없을 때 만들어 주는 코드가 있었는데 후보 파일 경로에는 없어서, 그 열이 없는
    # 후보표를 주면 노출 수집을 다 마친 뒤 AttributeError 로 죽었다. 정규화를 한쪽에만 두면
    # 다른 쪽에서 같은 파일이 다르게 취급된다.
    if "candidate_id" not in work.columns:
        work["candidate_id"] = [f"C{i:05d}" for i in range(1, len(work) + 1)]
        print(f"[run] candidate_id 열이 없어 생성했습니다 ({len(work)}행)")
    n_in = len(work)
    # ------------------------------------------------------------------ 보정표를 필터 이전에 적용
    #
    # pool.csv 는 All of Us 가 처음 소비한 입력 그대로이고, 그 안의 `emergence` 는 SIDER 판독을
    # 고치기 전의 라벨이다. `--emergence emergent` 를 그 라벨에 적용하면 이제 obvious 로 밝혀진
    # 쌍을 신규로 취급한 채 적합하게 된다. 보정표는 보고 시점에만 적용되는 것이 아니라 무엇을
    # 검정할지에도 적용되어야 한다.
    #
    # 보정은 단방향이다(aou_relabel_emergence 참조): emergent 에서 나가는 이동만 허용된다.
    # 따라서 여기서 적용하는 것이 검정 대상을 늘릴 수는 없다.
    try:
        from aou_relabel_emergence import apply_corrections as _apply_corr
    except Exception:                                              # noqa: BLE001
        _apply_corr = None
        print("[run] !! aou_relabel_emergence 를 임포트할 수 없습니다 -- 보정 없이 진행합니다. "
              "체크아웃이 최신인지 확인하세요.")
    if _apply_corr is not None and "emergence" in work.columns:
        _e0 = int((work.emergence.astype(str) == "emergent").sum())
        work = _apply_corr(work).reset_index(drop=True)
        _e1 = int((work.emergence.astype(str) == "emergent").sum())
        print(f"[run] 보정 적용: {n_in} -> {len(work)}행, emergent {_e0} -> {_e1}")
        assert _e1 <= _e0, "보정이 emergent 를 늘렸습니다 -- 단방향 규칙 위반"
        n_in = len(work)

    if a.emergence != "as-is":
        if "emergence" not in work.columns:
            raise SystemExit(f"--emergence {a.emergence} 를 요청했지만 {cpath} 에 `emergence` "
                             f"열이 없습니다. gen_candidates 가 SIDER 체를 적용한 후보만 이 "
                             f"필터를 지원합니다.")
        scope = {"emergent": {"emergent"},
                 "emergent+unknown": {"emergent", "unknown"},
                 "all": set(work.emergence.astype(str).unique())}[a.emergence]
        before = work.emergence.value_counts().to_dict()
        work = work[work.emergence.astype(str).isin(scope)].reset_index(drop=True)
        print(f"[run] --emergence {a.emergence}: {n_in} -> {len(work)}건   (입력 구성 {before})")
        if not len(work):
            raise SystemExit("해당 범위에 남는 후보가 없습니다.")
    print(f"[run] 시나리오 {a.scenario}  ({len(work)}건)  <- {cpath}")
    if a.calibration == "on" and not a.neg_controls:
        ap.error("--calibration on 에는 --negative-controls <csv> 가 필요합니다. 패널 없이 "
                 "보정하는 것은 OR=1 을 다른 이름으로 부르는 것일 뿐입니다.")
    if a.calibration == "off" and not a.census:
        # census computes no p-value, so an explanation of which null it would be tested against
        # is noise at best and misleading at worst -- it implies a test happened.
        print("[null] 경험적 널 OFF -- 이론적 널 OR=1 로 검정합니다 (AOU_DESIGN.md 7절의 동결된 "
              "선택). MIMIC 에서 같은 설계의 오탐률은 nominal 19.5% / Bonferroni 후 6.8% 로 "
              "측정되었습니다. 그 수치가 이 결과에 적용되는 상한입니다.")
    work["is_control"] = False
    # THE CENSUS COUNTS THE CONTROL PANEL TOO, when one is supplied.
    #
    # The empirical null is fitted PER AXIS from the negative controls, so an axis whose controls
    # do not clear the EPV gate cannot be calibrated at all -- and without counting them here that
    # only becomes visible after --run, five to ten hours later. Counting is cheap: the controls go
    # through the identical marginal path as the candidates and are flagged is_control, so the
    # report can say "this axis has 3 estimable controls, the null needs 5" BEFORE anything is
    # fitted. No p-value is computed for them either; census computes none for anything.
    if a.census and a.neg_controls and Path(a.neg_controls).exists():
        _nc = pd.read_csv(a.neg_controls)
        if {"drug_a", "drug_b", "axis"} <= set(_nc.columns):
            _nc = _nc.copy()
            _nc["is_control"] = True
            if "candidate_id" not in _nc.columns:
                _nc["candidate_id"] = [f"NC{i:04d}" for i in range(1, len(_nc) + 1)]
            for col in work.columns:
                if col not in _nc.columns:
                    _nc[col] = np.nan if col not in ("is_control",) else True
            work = pd.concat([work, _nc[work.columns]], ignore_index=True)
            print(f"[census] 음성대조 {len(_nc)}쌍을 후보와 같은 주변 계수 경로로 함께 셉니다 "
                  f"-> 축별로 널을 맞출 수 있는지 미리 알 수 있습니다", flush=True)
    if a.calibration == "on" and not a.census:
        # (census already appended the panel above; appending twice would double-count every
        #  control in the per-axis estimability table)
        # THE PANEL IS APPENDED TO `work`, NOT ANALYSED SEPARATELY. A null fitted by a second code
        # path is a null for a different design: the cohort build, the washout, the covariates, the
        # EPV gate and the Firth fit must all be the ones the candidates went through, or exp(mu)
        # is not this experiment's confounding centre. Concatenating is the only way to make that
        # true by construction rather than by review.
        nc = pd.read_csv(a.neg_controls)
        for c in ("drug_a", "drug_b", "axis"):
            if c not in nc.columns:
                raise SystemExit(f"{a.neg_controls} 에 `{c}` 열이 없습니다.")
        nc = nc.copy()
        nc["is_control"] = True
        if "candidate_id" not in nc.columns:
            nc["candidate_id"] = [f"NC{i:04d}" for i in range(1, len(nc) + 1)]
        for col in work.columns:
            if col not in nc.columns:
                nc[col] = work[col].iloc[0] if col in ("buffer_days",) else np.nan
        nc = nc[work.columns]
        print(f"[null] 음성대조 {len(nc)}건을 후보와 동일한 경로로 통과시킵니다 <- {a.neg_controls}")
        work = pd.concat([work, nc], ignore_index=True)
    if not a.census:
        # A census computes no p-value. Printing which null it would be tested against, or how the
        # three sets rank as evidence, implies a test happened when none did.
        print("[run] 탐색 단계입니다. 세 집합 모두 탐색적이며 확증이 아닙니다. "
              "어느 것을 본문에 올리든 세 결과를 모두 보고해야 합니다 (AOU_DESIGN.md 5b절).")
    else:
        print("[census] 검정력 인구조사 — 주변 도수만 셉니다. 회귀도, p값도, 연관성 추정도 "
              "계산하지 않습니다.")
    be = Backend()
    cov, miss = coverage(set(work.drug_a) | set(work.drug_b))
    if miss:
        raise SystemExit("washout 미커버 성분이 있습니다 -- 기본값으로 조용히 넘어가지 않습니다:\n  "
                         + ", ".join(miss) + "\nscripts/washout.py 의 EXTRA_WASHOUT 에 추가하세요.")

    drugs = sorted(set(work.drug_a) | set(work.drug_b))
    ing = be.ingredients(drugs)
    missing = [d for d in drugs if d not in set(ing.nm)]
    print(f"[resolve] 약물 {len(drugs)}종 -> RxNorm Ingredient {len(ing)}건 해석, 미해석 {len(missing)}")
    if missing:
        # THE IDENTIFIER COLUMNS ARE OPTIONAL. This block assumed syn_a/syn_b/unii_a/unii_b, which
        # aou_export_candidates writes but a hand-built pool need not -- and it crashed the whole
        # run on a DIAGNOSTIC, so 29 unresolvable names took down all four model sizes. A message
        # that cannot be printed must not be able to stop the analysis it is describing.
        _has_ids = {"syn_a", "syn_b", "unii_a", "unii_b"} <= set(work.columns)
        print(f"[resolve] 미해석 {len(missing)}종" +
              (" (동의어/UNII 로 수동 확인 필요):" if _has_ids else
               " -- 이 후보 CSV 에는 syn/unii 열이 없어 이름만 표시합니다:"))
        for d in missing[:60]:
            if not _has_ids:
                print(f"    {d}")
                continue
            r = work[(work.drug_a == d) | (work.drug_b == d)].iloc[0]
            syn = r.syn_a if r.drug_a == d else r.syn_b
            unii = r.unii_a if r.drug_a == d else r.unii_b
            print(f"    {d:<28} UNII={unii}  syn={syn}")
        if len(missing) > 60:
            print(f"    ... 외 {len(missing) - 60}종")
        # These drugs cannot be resolved to an ingredient, so every candidate touching them will
        # come back `unresolved`. Saying how many rows that is here is cheaper than discovering it
        # in the funnel afterwards.
        _lost = int(work.drug_a.isin(missing).sum() + work.drug_b.isin(missing).sum()
                    - work.drug_a.isin(missing).mul(work.drug_b.isin(missing)).sum())
        print(f"[resolve] 이 {len(missing)}종이 포함된 후보 {_lost:,}행은 unresolved 로 "
              f"기록됩니다 (전체 {len(work):,}행 중 {100*_lost/max(len(work),1):.1f}%)")

    seeds = be.condition_seeds([t for v in AXIS_SEEDS.values() for t in v])
    print(f"\n[resolve] 축 시드 개념 {len(seeds)}건 해석")
    for ax, terms in AXIS_SEEDS.items():
        got = seeds[seeds.nm.isin([t.lower() for t in terms])]
        miss = [t for t in terms if t.lower() not in set(seeds.nm)]
        print(f"    {ax:<26} {len(got)}/{len(terms)} 해석" + (f"   미해석: {miss}" if miss else ""))

    if a.resolve:
        out = AOU / "resolved_concepts.json"
        out.write_text(json.dumps(dict(
            ingredients=ing.to_dict("records"), missing_drugs=missing,
            axis_seeds=seeds.to_dict("records")), indent=1))
        print(f"\n[resolve] 저장 -> {out}")
        print("[resolve] 위 목록을 사람이 검토한 뒤 --run 을 실행하세요.")
        return

    # ---------------------------------------------------------------- cohort + per-pair analysis
    ing_map = dict(zip(ing.nm, ing.concept_id))
    desc = be.descendants(sorted(set(ing_map.values())))
    drug_sets = {nm: sorted(desc[desc.ancestor_concept_id == cid].descendant_concept_id)
                 for nm, cid in ing_map.items()}

    # ------------------------------------------------------------------ axis concept sets
    #
    # THE FROZEN FILE IS PREFERRED, and the exact-name path below is now the fallback rather than
    # the definition. Resolving axes by concept NAME at run time is what silently killed QTc: 13 of
    # 37 seed strings did not exist in the CDR (`Hematuria` is not a concept, `Hematuria syndrome`
    # with 34,883 people is), a miss raises nothing, and the axis reads as rare instead of broken.
    #
    # `aou_axis_discover.py --build` resolves every standard Condition concept against the axis
    # rules, expands the hierarchy, applies the exclusions, writes an audit CSV recording the
    # verdict and reason for EVERY concept, and freezes the surviving id sets here.
    _AXJSON = AOU / "axis_concepts.json"
    qtc_cfg = None
    if _AXJSON.exists():
        _ax = json.loads(_AXJSON.read_text())
        axis_sets = {_ax_nm: list(v) for _ax_nm, v in _ax["condition"].items()}
        qtc_cfg = _ax.get("qtc")
        if qtc_cfg and qtc_cfg.get("concept_ids"):
            print(f"[axis] QTc from the Measurement domain: "
                  f"{len(qtc_cfg['concept_ids'])} concept(s), event = value "
                  f"{qtc_cfg['operator']} {qtc_cfg['threshold_ms']} ms")
            if QTC_FORMULA != "pooled":
                # INTERSECT, NEVER REPLACE. concepts_by_loinc does not know about the unit audit
                # that produced the frozen set, so using its answer directly could re-admit a
                # concept the builder dropped for storing something other than milliseconds.
                _codes = QTC_FORMULA_LOINC[QTC_FORMULA]
                _res = be.concepts_by_loinc(_codes)
                _sel = sorted(set(int(i) for i in _res.concept_id)
                              & set(int(i) for i in qtc_cfg["concept_ids"]))
                if not _sel:
                    # FAIL LOUDLY. An empty concept set does not raise anywhere downstream: the
                    # QTc axis simply yields no events, every QTc pair falls below the gate, and
                    # the run reports "no QTc pair was testable" -- which reads as a finding about
                    # All of Us rather than as a broken flag. Three AoU runs were lost to failures
                    # shaped exactly like this.
                    raise SystemExit(
                        f"--qtc-formula {QTC_FORMULA}: LOINC {_codes} resolved to "
                        f"{sorted(int(i) for i in _res.concept_id)} and the frozen QTc set is "
                        f"{sorted(int(i) for i in qtc_cfg['concept_ids'])}; the intersection is "
                        f"empty, so there is no concept to count. Rebuild axis_concepts.json or "
                        f"drop the flag -- do not run, the result would be a silent zero.")
                qtc_cfg = dict(qtc_cfg, concept_ids=_sel)
                print(f"[qtc] --qtc-formula {QTC_FORMULA} (LOINC {','.join(_codes)}): "
                      f"{len(_sel)} of {len(_ax['qtc']['concept_ids'])} frozen concept(s) kept "
                      f"-> {_sel}")
        # THE FILE MUST HAVE BEEN BUILT AGAINST THE CDR WE ARE ABOUT TO QUERY.
        #
        # Absence already fails closed below; a MISMATCH did not, it only printed the CDR name.
        # But concept ids are resolved against a specific vocabulary release: carrying a file
        # from another site or another schema -- a copied directory, a dev schema frozen once and
        # then pointed at production -- silently substitutes someone else's outcome definitions.
        # Nothing downstream raises, because the ids are well-formed integers either way. That is
        # the same failure shape as the missing-file case, so it gets the same answer.
        _axcdr = str(_ax.get("cdr") or "")
        if _axcdr and _axcdr != str(be.cdr):
            raise SystemExit(
                f"{_AXJSON.name} 은 CDR '{_axcdr}' 에서 동결되었는데 지금 질의하는 CDR 은 "
                f"'{be.cdr}' 입니다.\n개념 id 는 어휘판마다 다르므로, 이대로 돌리면 다른 "
                f"코호트의 결과 정의를 쓰게 되고 아무 예외도 나지 않습니다.\n"
                f"  이 사이트에서 다시 동결하세요:  python scripts/aou_axis_discover.py --build\n"
                f"  (의도한 것이라면 파일의 'cdr' 값을 고치기 전에 왜 그런지 적어 두세요.)")
        drop = _ax.get("dropped") or {}
        print(f"[axis] frozen sets from {_AXJSON.name} (CDR {_ax.get('cdr')}): "
              f"{len(axis_sets)} Condition axes"
              + (f" + QTc; dropped {sorted(drop)}" if drop else ""))
    else:
        # FAIL CLOSED AWAY FROM All of Us. The fallback resolves axes by exact concept NAME, and
        # 13 of 37 of those names do not exist in the CDR -- a miss raises nothing and the axis
        # simply yields no events. Inside All of Us that warning has a reader who knows the
        # history. At a replication site it would scroll past in a few hundred lines of log and
        # the run would finish with different outcome definitions, which is not a replication.
        if _SITE != "aou":
            raise SystemExit(
                f"{_AXJSON} 이 없습니다.\n"
                "  이름 기반 시드로 대체하면 결과 정의가 All of Us 와 달라집니다 (37개 이름 중\n"
                "  13개는 CDR 에 존재하지 않고, 빗나가도 아무 예외가 나지 않습니다).\n"
                "  먼저 이 사이트의 어휘에 대해 축을 해석하고 동결하세요:\n"
                "      python scripts/aou_axis_discover.py --build\n"
                "  All of Us 안에서 옛 동작이 필요하면 DDI_SITE=aou 로 두세요.")
        print("[axis] WARNING: axis_concepts.json is absent, falling back to exact concept-NAME\n"
              "       seeds. 13 of 37 of those names do not exist in the CDR and a miss is silent.\n"
              "       Run `python scripts/aou_axis_discover.py --build` first.")
        seed_map = dict(zip(seeds.nm, seeds.concept_id))
        ax_seed_ids = {ax: [seed_map[t.lower()] for t in terms if t.lower() in seed_map]
                       for ax, terms in AXIS_SEEDS.items()}
        ax_desc = be.descendants(sorted({c for v in ax_seed_ids.values() for c in v}))
        axis_sets = {ax: sorted(ax_desc[ax_desc.ancestor_concept_id.isin(ids_)]
                                .descendant_concept_id)
                     for ax, ids_ in ax_seed_ids.items()}

    demo = _cached("demo", "all", lambda: be.demographics()).set_index("person_id")
    obs = _cached("obs", "all", lambda: be.observation_periods()).set_index("person_id")
    obs["entry"] = pd.to_datetime(obs.entry)
    obs["exit"] = pd.to_datetime(obs.exit)
    # P5. 관찰 종료를 사망일로 절단한다. death 테이블이 없는 환경에서는 조용히 넘어가되 그
    # 사실을 출력한다 -- 절단이 일어나지 않았다는 것은 결과 해석에 필요한 정보다.
    try:
        _dth = _cached("death", "all", lambda: be.death_dates())
        if len(_dth):
            _dd = pd.to_datetime(_dth.set_index("person_id").death_date).reindex(obs.index)
            _n = int((_dd.notna() & (_dd < obs.exit)).sum())
            obs["exit"] = obs.exit.where(_dd.isna(), np.minimum(obs.exit, _dd))
            print(f"[run] 사망으로 관찰 종료를 절단: {_n:,}명 (P5)")
        else:
            print("[run] death 테이블이 비어 있습니다 -- 절단 없음")
    except Exception as _e:                                        # noqa: BLE001
        print(f"[run] death 테이블 조회 실패({type(_e).__name__}) -- 절단 없이 진행합니다")
    obs["followup"] = (obs.exit - obs.entry).dt.days.astype(float)
    burden = _cached("burden", "all", lambda: be.drug_burden()).set_index("person_id").n_drugs.astype(float)
    ehr = set(_cached("ehr", "all", lambda: be.has_ehr()).person_id)
    # COMORBIDITIES ARE EXPANDED THROUGH THE HIERARCHY, LIKE THE AXES ALREADY WERE.
    #
    # condition_dates matches `condition_concept_id IN (...)` exactly. Nobody is coded with the
    # generic parent: a patient with stage 3 kidney disease carries the concept for stage 3, not
    # for "Chronic kidney disease". So the seed alone catches only the minority coded at the top
    # level. Measured on this CDR: heart failure is 24,099 by exact match and 41,585 with
    # descendants -- 1.7x, and the exact-match number is what every previous run used. The axis
    # path has always expanded (aou_axis_discover freezes descendant sets); the comorbidity path
    # never did. Under-ascertained comorbidity is weaker confounder adjustment, so this is a
    # correction, not a change of definition.
    cm_seed = be.condition_seeds([t for v in COMORBID.values() for t in v])
    cm_map = dict(zip(cm_seed.nm, cm_seed.concept_id))
    _cm_missing = [k for k, ts in COMORBID.items()
                   if not any(t.lower() in cm_map for t in ts)]
    if _cm_missing:
        raise SystemExit(
            "동반질환 시드가 Condition 도메인에서 해석되지 않습니다: "
            + ", ".join(f"{k} ({COMORBID[k]})" for k in _cm_missing)
            + "\n해석되지 않은 동반질환은 전원 0 인 상수 열이 되고, 설계행렬이 특이해져 "
              "모든 Firth 적합이 beta=0, p=NaN 으로 실패합니다 (2026-08-20 에 8시간을 이렇게 "
              "잃었습니다). COMORBID 의 시드 이름을 표준 Condition 개념으로 고치세요.")
    _cm_desc = be.descendants(sorted({int(cm_map[t.lower()]) for ts in COMORBID.values()
                                      for t in ts if t.lower() in cm_map}))
    cm_dates = {}
    _cm_first = {}
    for k, terms in COMORBID.items():
        seed = [int(cm_map[t.lower()]) for t in terms if t.lower() in cm_map]
        ids_ = sorted(set(seed) | set(
            _cm_desc[_cm_desc.ancestor_concept_id.isin(seed)].descendant_concept_id.astype(int)))
        cm_dates[k] = set(_cached(f"cm_{k}", _ckey(*ids_),
                                  lambda i=ids_: be.condition_dates(i)).person_id)
        _cmf = _cached(f"cm_{k}", _ckey(*ids_), lambda i=ids_: be.condition_dates(i))
        _cm_first[k] = (pd.to_datetime(_cmf.groupby("person_id").dt.min()) if len(_cmf)
                        else pd.Series(dtype="datetime64[ns]"))
        print(f"[comorbid] {k:<14} 시드 {seed} -> 개념 {len(ids_):>5}개 -> "
              f"환자 {len(cm_dates[k]):>7,}", flush=True)
    # A COVARIATE NOBODY HAS IS THE SAME CONSTANT COLUMN AS A COVARIATE THAT DID NOT RESOLVE.
    # The name check above cannot catch a concept that exists and reaches no one, so the count is
    # checked too, before any pair is fitted.
    _cm_empty = [k for k, v in cm_dates.items() if not v]
    if _cm_empty:
        raise SystemExit(f"동반질환 {_cm_empty} 에 해당하는 환자가 0명입니다 -- 상수 열이 되어 "
                         f"모든 적합이 실패합니다. 개념 선택을 다시 확인하세요.")

    # CHUNKED, because memory is the binding constraint on an n1-standard-8 (30 GB). One query for
    # every ingredient is 124-251 full scans of a ~10^9-row table; one query for all of them
    # materialises every exposure record for those ingredients at once, and for the broad sets that
    # includes acetaminophen, hydrochlorothiazide and gabapentin. Pulling them in ingredient chunks
    # keeps the peak to one chunk plus the accumulated per-ingredient frames, and the raw chunk is
    # released as soon as it has been split.
    ing_ids = sorted(set(ing_map.values()))
    # ---------------------------------------------------------------- 경로 정책을 SQL 로
    #
    # 무제한 목록은 성분 이름이 아니라 concept_id 로 넘긴다 -- 질의가 아는 것은 id 뿐이고, 이름을
    # SQL 안에서 다시 맞추면 두 번째 이름 정규화 경로가 생긴다.
    global _ROUTE_SQL
    if ROUTE_POLICY == "all":
        _ROUTE_SQL = None
        print("[run] 경로 정책 all -- 모든 조제를 노출로 셉니다 (예전 동작)")
    else:
        import aou_routes as _AR
        _free_names = _AR.unrestricted(ing_map.keys())
        _free_ids = sorted({int(ing_map[n]) for n in _free_names if n in ing_map})
        _ROUTE_SQL = _AR.sql_filter(_free_ids)
        print(f"[run] 경로 정책 systemic -- 전신 경로만 셉니다. 전 경로를 허용한 성분 "
              f"{len(_free_ids)}종 (국소 투여 자체가 전신 작용): "
              + (", ".join(sorted(_free_names)[:6]) + ("..." if len(_free_names) > 6 else "")
                 if _free_names else "없음"))
    _by_ing, n_rows, n_kept = {}, 0, 0

    # ---------------------------------------------------------------- exposure cache, PER INGREDIENT
    #
    # THE KEY USED TO BE THE CHUNK. Forty ingredients were hashed together, so changing ONE
    # ingredient changed every chunk boundary and invalidated all twelve files -- a 68.6-minute
    # re-pull of 98.5M rows to add twenty-two names. Keying by ingredient makes a changed pool
    # cost only the ingredients that actually changed.
    #
    # WHAT IS STORED IS THE COALESCED FRAME, not the raw one. It is what the caller uses, it is a
    # third of the size, and coalescing is proven answer-preserving (see coalesce_intervals), so
    # replaying it is identical to replaying the raw rows and merging them again.
    # 경로 정책이 캐시 키에 들어가야 한다. 이것이 빠져 있어서 --route-policy all 로 채운 v3
    # 캐시를 --route-policy systemic 실행이 그대로 재사용할 뻔했다 -- 경로 필터가 조용히 아무
    # 일도 하지 않는 형태로. 같은 이름 아래 다른 내용이 들어가는 것이 캐시의 최악이고,
    # _QUERY_SCHEMA 는 정확히 그것을 막으려고 있는데 새 질의 변종을 키에 반영하지 않았다.
    _RTAG = "sys" if ROUTE_POLICY == "systemic" else "all"
    _ing_file = lambda cid: (_CACHE_DIR /
                             f"expo_ing_{_QUERY_SCHEMA}{_RTAG}_{int(cid)}.parquet")

    # ONE-TIME MIGRATION from the old chunk files. They already hold every ingredient in the
    # previous pool; splitting them locally costs a minute of I/O and saves the entire re-pull.
    # Old files are left in place rather than deleted -- reclaiming the disk is not worth the
    # chance of destroying the only copy if the split is interrupted.
    #
    # THE MIGRATION IS SCHEMA-GATED, AND THAT GATE IS THE WHOLE POINT. Without it this block
    # DEFEATS _QUERY_SCHEMA: it globs `expo_*.parquet`, so after the version bump the v1
    # per-ingredient files -- built with COALESCE(end_date, start_date), the one-day-interval bug
    # P2 exists to fix -- match as "old chunk files" and get copied straight into v2 names. The
    # run would then replay exactly the data the bump was meant to discard, and every log line
    # would say `cache hit`. A source file may only be migrated if it carries the CURRENT schema
    # token, so today nothing does and the migration is correctly a no-op.
    _MIG_PREFIX = f"expo_chunk_{_QUERY_SCHEMA}{_RTAG}_"
    if not _CACHE_OFF and _CACHE_DIR.exists():
        _old = sorted(_CACHE_DIR.glob(f"{_MIG_PREFIX}*.parquet"))
        _stale = [f for f in _CACHE_DIR.glob("expo_*.parquet")
                  if not f.name.startswith((f"expo_ing_{_QUERY_SCHEMA}{_RTAG}_", _MIG_PREFIX))]
        if _stale:
            print(f"[cache] 이전 스키마의 노출 캐시 {len(_stale)}개는 무시합니다 "
                  f"(현재 {_QUERY_SCHEMA}; 질의가 바뀌어 재사용할 수 없습니다)", flush=True)
        _need = {int(c) for c in ing_ids if not _ing_file(c).exists()}
        if _old and _need:
            print(f"[cache] 청크 캐시 {len(_old)}개를 성분 단위로 분해합니다 "
                  f"(재-pull 회피, 필요 성분 {len(_need)}종)", flush=True)
            _mig = 0
            for f in _old:
                try:
                    raw = pd.read_parquet(f)
                except Exception as e:
                    print(f"[cache] {f.name} 읽기 실패 ({type(e).__name__}); 건너뜀", flush=True)
                    continue
                raw["start_date"] = pd.to_datetime(raw.start_date)
                raw["end_date"] = pd.to_datetime(raw.end_date)
                for kk, vv in raw.groupby("ingredient_id"):
                    kk = int(kk)
                    if kk not in _need or _ing_file(kk).exists():
                        continue
                    try:
                        c = coalesce_intervals(
                            vv[["person_id", "start_date", "end_date"]].reset_index(drop=True))
                        t = _ing_file(kk).with_suffix(".parquet.tmp")
                        c.to_parquet(t, index=False)
                        t.replace(_ing_file(kk))
                        _mig += 1
                    except Exception as e:
                        print(f"[cache] 성분 {kk} 기록 실패 ({type(e).__name__}); 건너뜀",
                              flush=True)
                del raw
                gc.collect()
            print(f"[cache] 성분 {_mig}종 이관 완료", flush=True)

    # Read what is cached; query only what is not.
    _hit = []
    for cid in ing_ids:
        f = _ing_file(cid)
        if _CACHE_OFF or not f.exists():
            continue
        try:
            _by_ing[int(cid)] = pd.read_parquet(f)
            _hit.append(int(cid))
        except Exception as e:
            print(f"[cache] {f.name} 손상 ({type(e).__name__}); 다시 받습니다", flush=True)
    if _hit:
        n_kept += sum(len(_by_ing[c]) for c in _hit)
        print(f"[run] 노출 캐시 적중 {len(_hit)}/{len(ing_ids)} 성분, 병합 {n_kept:,}행, "
              f"RSS {_rss_gb():.1f} GB", flush=True)

    todo = [c for c in ing_ids if int(c) not in _by_ing]
    # CHUNKED, because memory is the binding constraint on an n1-standard-8 (30 GB). One query per
    # ingredient is 124-251 full scans of a ~10^9-row table; one query for all of them
    # materialises every exposure record at once. Chunks of forty keep the peak to one chunk.
    CHUNK = 40
    for s_ in range(0, len(todo), CHUNK):
        part = todo[s_:s_ + CHUNK]
        raw = be.exposure_intervals_batch(part, _ROUTE_SQL)
        raw["start_date"] = pd.to_datetime(raw.start_date)
        raw["end_date"] = pd.to_datetime(raw.end_date)
        raw["ingredient_id"] = raw.ingredient_id.astype("int32")
        for kk, vv in raw.groupby("ingredient_id"):
            # COALESCE AT INGESTION. Without this the raw ~98M rows stay resident for the whole
            # run AND intervals() later builds a washout-applied COPY per drug -- two full copies
            # of the same data.
            kk = int(kk)
            _by_ing[kk] = coalesce_intervals(
                vv[["person_id", "start_date", "end_date"]].reset_index(drop=True))
            if not _CACHE_OFF:
                try:
                    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
                    t = _ing_file(kk).with_suffix(".parquet.tmp")
                    _by_ing[kk].to_parquet(t, index=False)
                    t.replace(_ing_file(kk))
                except Exception as e:
                    print(f"[cache] 성분 {kk} 기록 실패 ({type(e).__name__}); 계속",
                          flush=True)
        n_rows += len(raw)
        n_kept += sum(len(_by_ing[int(k)]) for k in raw.ingredient_id.unique())
        del raw
        gc.collect()
        print(f"[run] 노출 수집 {min(s_+CHUNK, len(todo))}/{len(todo)} 신규 성분, "
              f"원시 {n_rows:,} -> 병합 누계 {n_kept:,}행, RSS {_rss_gb():.1f} GB", flush=True)
    # AN INGREDIENT THAT RESOLVED BUT RETRIEVED NOTHING IS THE FAILURE THIS RELEASE EXISTS TO
    # SURFACE. descendant_counts already refuses concepts that cannot reach drug_exposure, so
    # anything landing here is a genuine absence from the CDR rather than a vocabulary-class
    # mistake -- but it still costs candidate rows, so it is named rather than inferred later.
    _empty = [nm for nm, cid in ing_map.items()
              if int(cid) not in _by_ing or not len(_by_ing[int(cid)])]
    if _empty:
        print(f"[run] 해석은 됐으나 AoU 처방기록 0건인 성분 {len(_empty)}종: "
              f"{sorted(_empty)[:20]}{' ...' if len(_empty) > 20 else ''}", flush=True)
    print(f"[run] 노출: 신규 조회 원시 {n_rows:,}건 · 보유 병합 {n_kept:,}행 · "
          f"성분 {len(_by_ing)}/{len(ing_ids)} · RSS {_rss_gb():.1f} GB", flush=True)
    _expo, _evt = {}, {}
    _COALESCE_STATS = [0, 0]   # rows before, rows after

    def intervals(nm):
        """Exposure intervals extended by that ingredient's own washout.

        DUET convention (`depth_v2_horizon`): washout = round(5 x elimination t1/2), after which
        ~94-97% of the drug is gone and its effect is taken to have worn off. Per-drug, not a flat
        allowance: a flat 30 days would treat azathioprine (6-TGN persists ~34 d) and omeprazole
        (gone in hours) as the same exposure, which is wrong in both directions.

        NO ASCERTAINMENT BUFFER IS APPLIED, and this comment used to say the opposite. It claimed
        the 14-day buffer was added to the EVENT window instead of here; it is added in neither.
        BUFFER_DAYS exists as a constant and is written into the candidate CSV as metadata, but no
        code reads it -- the exposure interval is dispensing start to dispensing end plus that
        ingredient's washout, and the event window is [tau, end of observation]. The All of Us
        results were produced this way, so the constant is left in place and unused rather than
        wired in now: turning it on would change the published numbers. A replication must match
        this, buffer and all.

        Cached: an ingredient appears in many pairs and re-querying it per pair would dominate."""
        if nm not in _expo:
            cid = ing_map.get(nm)
            e = _by_ing.get(int(cid)) if cid is not None else None
            if e is None or not len(e):
                _expo[nm] = None
            else:
                e = e[["person_id", "start_date", "end_date"]].copy()
                e["end_date"] = e.end_date + pd.Timedelta(days=washout_days(nm))
                # COALESCE ONCE, PER DRUG, HERE -- the washout has already been applied, so the
                # spans being merged are the real exposure windows. Doing it at cache time means
                # every later pair join sees the small frame; doing it inside the loop would
                # repeat the work for every partner the drug appears with.
                n0 = len(e)
                e = coalesce_intervals(e)
                if n0 and len(e) < n0:
                    _COALESCE_STATS[0] += n0
                    _COALESCE_STATS[1] += len(e)
                _expo[nm] = e
        return _expo[nm]

    def events(ax):
        if ax not in _evt:
            # QTc IS A MEASUREMENT, NOT A DIAGNOSIS. Condition coding gave 53 people in the EHR
            # cohort -- under the EPV floor -- and the only concept carrying volume is `Long QT
            # syndrome`, which in SNOMED is dominated by the CONGENITAL syndrome. A patient born
            # with a long QT is not evidence that two drugs prolonged it. The ECG interval is
            # measured on everyone who had an ECG and needs no clinician to code anything, which
            # also makes it the one axis here with no dependence on documentation habits.
            if ax == "QTc" and qtc_cfg and qtc_cfg.get("concept_ids"):
                _hi = (qtc_cfg.get("plausible_median_ms") or (None, None))[1]
                d = _cached("evt_QTc",
                            _ckey(_QUERY_SCHEMA, qtc_cfg["operator"],
                                  qtc_cfg["threshold_ms"], _hi,
                                  *qtc_cfg["concept_ids"]),
                            lambda: be.measurement_dates(qtc_cfg["concept_ids"],
                                                         qtc_cfg["operator"],
                                                         qtc_cfg["threshold_ms"],
                                                         plausible_hi=_hi))
                _evt[ax] = _event_index(d)
                return _evt[ax]
            ids_ = axis_sets.get(ax)
            if not ids_:
                _evt[ax] = None
            else:
                d = _cached(f"evt_{ax}", _ckey(_QUERY_SCHEMA, *ids_),
                            lambda: be.condition_dates(ids_))
                _evt[ax] = _event_index(d)
        return _evt[ax]

    cohort = sorted(ehr & set(demo.index) & set(obs.index))
    entry = obs.entry.reindex(cohort)
    print(f"\n[run] 코호트 {len(cohort):,}명 (EHR 있음 ∩ 인구정보 ∩ 관찰기간)")

    # ------------------------------------------------------------- D2: QTc ASCERTAINMENT COHORT
    #
    # Built ONCE and only when asked for. The restriction applies to QTc rows alone; every other
    # axis keeps the full cohort, because every other axis is a Condition code that does not
    # require a test to have been ordered.
    _qtc_eligible: list | None = None
    if QTC_COHORT == "measured":
        if not (qtc_cfg and qtc_cfg.get("concept_ids")):
            raise SystemExit(
                "--qtc-cohort measured needs the frozen QTc concept set, and axis_concepts.json "
                "does not carry one. Run aou_axis_discover.py --build first.")
        _lo, _hi = (qtc_cfg.get("plausible_median_ms") or (None, None))
        _elig = _cached("qtc_eligible",
                        _ckey(_QUERY_SCHEMA, "eligible", _lo, _hi, *qtc_cfg["concept_ids"]),
                        lambda: be.measurement_persons(qtc_cfg["concept_ids"], _lo, _hi))
        _qtc_eligible = sorted(set(int(p) for p in _elig.person_id) & set(cohort))
        _pct = 100.0 * len(_qtc_eligible) / max(len(cohort), 1)
        print(f"[qtc] --qtc-cohort measured: QTc 축 코호트 {len(cohort):,} -> "
              f"{len(_qtc_eligible):,}명 ({_pct:.1f}%) -- 해석 가능한 QTc 값 "
              f"[{_lo:g}, {_hi:g}] ms 를 1회 이상 가진 사람. 다른 축은 그대로 {len(cohort):,}명.")
        if not _qtc_eligible:
            raise SystemExit(
                "--qtc-cohort measured resolved to an EMPTY cohort. Every QTc pair would fall "
                "below the gate and the run would report 'no QTc pair was testable', which is a "
                "broken flag reading as a finding. Check the concept set before re-running.")

    def axis_cohort(ax: str) -> list:
        """The person index a given axis is analysed on. Identity except for the D2 restriction."""
        return _qtc_eligible if (ax == "QTc" and _qtc_eligible is not None) else cohort

    # SORTED BY PAIR so the one-entry co-exposure cache below actually hits. Row order does not
    # affect any result -- candidate_id travels with every row and the output is re-sorted -- but
    # it decides whether the interval join runs once per pair or once per (pair, axis).
    _npair = work.groupby(["drug_a", "drug_b"], sort=False).ngroups
    work = work.sort_values(["drug_a", "drug_b", "axis"]).reset_index(drop=True)
    print(f"[run] {len(work):,}행 / 고유쌍 {_npair:,}  "
          f"(쌍당 {len(work)/max(_npair,1):.1f}축 -- 동시노출 조인은 쌍당 1회만 수행)")
    _pair_cache: dict = {}
    _coalesce_reported = [False]
    import time as _time
    _wall0 = _time.time()     # 벽시계 시작. 쌍 루프 안의 _t0(동시노출 시작일)와
                              # 이름이 겹쳐 100쌍째 진행 출력에서 터졌었다.
    # HOISTED OUT OF THE LOOP. encode_demographics was called per pair on a fresh copy of the whole
    # demographics frame -- 402,883 rows copied and re-encoded 6,825 times for a result that never
    # changes. It is a function of the person table alone.
    _dm = Backend.encode_demographics(demo.copy())
    _cox = None
    if a.model == "cox":
        import aou_cox_tv as _C
        _cox = _C.CoxRunner(be, demo, _dm, obs, _cm_first, cached=_cached, cache_key=_ckey(_QUERY_SCHEMA, "cox1"))
        print("[cox] time-varying Cox path: the logistic design, gate and report below are bypassed", flush=True)
    rows = []
    for i, r in work.iterrows():
        # is_control and emergence ride along so the panel can be split off after the loop and
        # the SIDER scope of every tested row stays visible in the artifact. `group` is read with
        # getattr because the frozen candidate CSVs do not carry it.
        base = dict(candidate_id=r.candidate_id, drug_a=r.drug_a, drug_b=r.drug_b,
                    axis=r.axis, group=getattr(r, "group", None),
                    emergence=getattr(r, "emergence", None),
                    # not bool(): a missing flag arrives as NaN and bool(NaN) is True
                    is_control=(getattr(r, "is_control", False) is True
                                or getattr(r, "is_control", False) == 1))
        ea, eb, ev = intervals(r.drug_a), intervals(r.drug_b), events(r.axis)
        if ea is None or eb is None or ev is None:
            rows.append({**base, "status": "unresolved", "n_person": 0, "n_coexposed": 0,
                         "n_both_ever": 0, "events_total": 0, "events_coexposed": 0, "beta": np.nan,
                         "p": np.nan, "or": np.nan, "ci_lo": np.nan, "ci_hi": np.nan})
            continue

        # CO-EXPOSURE IS A PROPERTY OF THE PAIR, NOT OF THE AXIS, and it is by far the most
        # expensive thing in this loop -- a many-to-many interval join over every fill of two
        # drugs. The candidate archive holds 538,511 (pair, axis) cells over 64,481 distinct
        # pairs, i.e. 8.4 axes per pair, so recomputing it per row did the same join eight times
        # and threw seven of them away.
        #
        # `work` is sorted by pair before the loop, so every axis of a pair arrives consecutively
        # and a ONE-ENTRY cache captures the whole saving with no memory growth. Caching by key
        # across 64,481 pairs would need gigabytes; caching the previous pair needs one slot.
        if _cox is not None:
            _cids = None
            if not a.census:
                _competing_counts_for(be, str(r.axis))                     # resolves and caches the SIDER solo causes
                _cids = list(_COMPETING_CACHE[str(r.axis)][1])
            rows.append({**base,
                         **_cox.pair(ea, eb, ev, axis=str(r.axis), cohort=axis_cohort(r.axis), census=a.census,
                                     both_exposed=(a.cohort == "both-exposed"), competing_ids=_cids),
                         "model_score": float(getattr(r, "model_score", np.nan))})
            if (i + 1) % 25 == 0:
                print(f"[cox] {i+1}/{len(work)}  RSS {_rss_gb():.1f} GB", flush=True)
            continue

        if not _coalesce_reported[0] and _COALESCE_STATS[0]:
            # UNDERSCORED, and never `a`/`b`. `a` is the argparse namespace for all of main() and
            # the statement after this block is `if a.census`. Unpacking into it turned the
            # namespace into an int and killed the census one row into the loop, after the full
            # 98.5M-row exposure pull had already been paid for. selftest() now refuses any
            # rebinding of `a` inside main() so this cannot come back.
            _before, _after = _COALESCE_STATS
            print(f"[expo] 구간 병합: {_before:,} -> {_after:,}행 "
                  f"({100*(1-_after/_before):.1f}% 감소). "
                  f"쌍 조인의 크기를 결정하는 수치입니다.", flush=True)
            _coalesce_reported[0] = True
        pkey = (r.drug_a, r.drug_b)
        if _pair_cache.get("key") != pkey:
            # Restrict BOTH sides to people who appear in both first: the join is many-to-many on
            # person_id, so on a common drug pair an unrestricted merge multiplies fills-per-person
            # and can produce tens of millions of rows for a question whose answer is one boolean
            # per person.
            common = np.intersect1d(ea.person_id.unique(), eb.person_id.unique())
            # CHUNKED, SO THE PEAK IS BOUNDED WHATEVER THE PAIR LOOKS LIKE.
            #
            # The join is many-to-many on person_id: a person with n_a spans of A and n_b of B
            # contributes n_a * n_b rows, and the total is the SUM of that product over co-exposed
            # people. Coalescing shrinks the factors but does not cap the product -- one pair of
            # very common drugs can still be the pair that kills the run, which is what happened
            # twice at ~600/6,825 with RSS going 5.7 -> 23.5 GB.
            #
            # Slicing the co-exposed people into batches makes the peak a function of the BATCH,
            # not of the pair. The result is identical: each person's overlap is computed only
            # against their own rows, so partitioning by person cannot change any answer.
            co_parts = []
            if len(common):
                ea_c = ea[ea.person_id.isin(common)]
                eb_c = eb[eb.person_id.isin(common)]
                B = 20000                       # people per batch
                for b0 in range(0, len(common), B):
                    ppl = common[b0:b0 + B]
                    mm = (ea_c[ea_c.person_id.isin(ppl)]
                          .merge(eb_c[eb_c.person_id.isin(ppl)], on="person_id",
                                 suffixes=("_a", "_b")))
                    mm = mm[(mm.start_date_a <= mm.end_date_b)
                            & (mm.start_date_b <= mm.end_date_a)]
                    if len(mm):
                        t0 = mm[["start_date_a", "start_date_b"]].max(axis=1)
                        co_parts.append(t0.groupby(mm.person_id).min())
                    del mm
            co_s = (pd.concat(co_parts) if co_parts
                    else pd.Series(dtype="datetime64[ns]", name="t0"))
            _pair_cache.clear()
            _pair_cache.update(key=pkey, co=co_s,
                               a_first=ea.groupby("person_id").start_date.min(),
                               b_first=eb.groupby("person_id").start_date.min())
        co = _pair_cache["co"]
        a_first = _pair_cache["a_first"]
        b_first = _pair_cache["b_first"]

        # D2: QTc rows are analysed on the measured-eligible index; every other axis on the full
        # cohort. `entry` is reindexed off d below, so a narrower index needs no other change.
        d = pd.DataFrame(index=axis_cohort(r.axis))
        d["A"] = d.index.isin(a_first.index).astype(float)
        d["B"] = d.index.isin(b_first.index).astype(float)
        d["AB"] = d.index.isin(co.index).astype(float)          # overlapping, not merely both

        # ------------------------------------------------------------------ P1: 인덱스 날짜
        #
        # 사건이 노출보다 먼저여도 집계되던 문제. 이전 정의는 "공통 창 안의 첫 사건"이었으므로,
        # 2016년에 QT 사건이 있고 2021년에 두 약을 함께 시작한 사람이 "동시노출자의 사건"으로
        # 읽혔다. 그것은 역인과다.
        #
        # 인덱스 날짜 tau: 두 연구약 중 어느 쪽이든 처음 노출된 날. 어느 쪽도 노출된 적이 없으면
        # 코호트 진입일. 사건은 [tau, exit] 안의 첫 발생으로 정의하고, tau 이전에 같은 축 사건이
        # 있었던 사람은 제외한다 -- 유병 사례 제외 규칙을 노출 시점까지 확장한 것이다.
        #
        # 왜 이것이 불멸시간 편향을 만들지 않는가. 계획서가 경고한 형태는 "노출자는 첫 노출부터,
        # 비노출자는 기록 시작부터" 세는 것인데, 그것은 비노출자에게 더 긴 창을 준다. 여기서
        # 추정량 b3 는 셀 ④(둘 다, 비동시)와 ⑤(둘 다, 동시)의 대비이고 두 셀 모두 노출자이므로
        # tau 의 정의가 동일하다. 대비 자체는 대칭이다. 비노출 셀과의 창 길이 차이는 남으며,
        # 그것이 p>=15 에 followup_z 가 들어 있는 이유다.
        # VECTORISED. `Series.combine(other, lambda)` is element-wise Python: measured 3.0 s per
        # pair on a 400k cohort, which is 5.7 hours over 6,825 candidate rows -- the run would not
        # have finished. Column-wise min over a two-column frame is the same answer in 0.04 s.
        _fa = a_first.reindex(d.index)
        _fb = b_first.reindex(d.index)
        # ------------------------------------------------------------- 인덱스 날짜: either / both
        #
        # 측정된 문제. `either`(= min, 기존 동작)로 돌린 결과에서 동시노출 사건의 41.4% 가 두 약이
        # 겹치기 시작한 날(t0) 이전에 일어났다. 그 사건들은 어떤 상호작용도 반영할 수 없다. 원인은
        # 위험시작을 "둘 중 먼저 시작한 약" 에 맞춘 것이다 -- 두 번째 약이 몇 년 뒤에 시작돼도 그
        # 사이의 사건이 전부 집계된다.
        #
        # `both`(= max) 는 위험시작을 "두 약이 모두 시작된 날" 로 옮긴다. 이 대조에서 대칭인 것이
        # 핵심이다:
        #     AB=1 (겹침)        -> max(첫 A, 첫 B) 는 겹침이 시작될 수 있는 가장 이른 날 = t0
        #     AB=0 (안 겹침)     -> 두 번째 약을 시작한 날
        # 양쪽 arm 모두 두 약을 다 받았으므로 같은 규칙이 같은 방식으로 적용된다. 묻는 질문이
        # "겹친 적 있는 사람이 사건이 많은가" 에서 "두 약이 다 시작된 뒤, 겹치는 것이 차이를
        # 만드는가" 로 바뀐다 -- 후자가 이 연구가 물으려던 것이다.
        #
        # 한쪽만 노출된 사람은 두 규칙이 같은 답을 준다(min/max 가 NaN 을 건너뛰므로 그 약의 첫
        # 노출일). 둘 다 없으면 코호트 진입일. 즉 바뀌는 것은 "둘 다 쓴" 사람뿐이고, AB 대조는
        # 정확히 그 사람들 안에서 이뤄진다.
        #
        # 기본값은 `either` 다. 이미 나온 결과를 코드 업데이트만으로 조용히 바꾸지 않기 위해서다.
        _two = pd.concat([_fa, _fb], axis=1)
        tau = _two.max(axis=1) if INDEX_DATE == "both" else _two.min(axis=1)
        tau = tau.fillna(entry.reindex(d.index))            # 어느 쪽도 노출 없음 -> 코호트 진입
        # P4. 관찰창 상한. exit 은 지금까지 followup 계산에만 쓰였고 사건에는 상한이 없었다.
        _exit = obs.exit.reindex(d.index)
        d = d[tau.notna() & _exit.notna() & (tau <= _exit)]
        tau, _exit = tau.reindex(d.index), _exit.reindex(d.index)
        # 층화 분석이 사람마다의 색인 날짜를 필요로 한다(기저 창을 tau-365 로 잡기 위해).
        # build_design 은 명시된 열 이름만 읽고 epv_counts 는 A/B/AB/event 만 읽으므로,
        # 열을 하나 더 붙여도 설계 행렬과 게이트는 바뀌지 않는다.
        d["tau"] = tau
        # 관찰창은 사람마다 tau -> exit 이다. P1 이전에는 모두에게 코호트 진입 -> 관찰 종료
        # 하나였고, 위 주석은 그 시절의 것이었다 -- "각자의 첫 노출일을 시작점으로 쓰면 안 된다"
        # 고 경고하면서 지금 코드는 정확히 그렇게 한다. 바뀐 이유와, 왜 그 경고가 이 대조에는
        # 해당하지 않는지:
        #
        # 경고가 가리킨 위험은 노출자와 비노출자의 창 길이가 달라지는 것이다. 그건 A 와 B 의
        # 주효과에는 해당한다. 그러나 검정하는 계수는 AB 이고, AB 의 참조군은 "둘 다 복용했으나
        # 동시에는 아님" 이다. 양쪽 arm 모두 두 약을 다 받았으므로 tau = min(첫 A, 첫 B) 가
        # 대조 안에서 같은 규칙으로 정해진다 -- 창 길이는 AB 를 한쪽으로 밀지 않는다.
        #
        # 반대로 P1 이전의 공통 창은 실제 결함이었다: 사건이 노출보다 먼저 일어나도 집계됐고,
        # tau 이전의 유병례가 발생례로 섞였다. 이 실행에서 측정된 값 -- 동시노출 사건의 41.4%
        # 가 여전히 t0 이전이다 (ev_after_t0). tau 는 그 중 유병 부분을 잘라낸다.
        # 사건: tau 이후의 첫 발생. ev 는 사람별 정렬된 날짜 인덱스(_EventIndex)이다.
        _ever = ev.first_ever().reindex(d.index) if ev is not None else pd.Series(pd.NaT, index=d.index)
        first_ev = (ev.first_on_or_after(d.index.to_numpy(), tau.to_numpy())
                    if ev is not None else pd.Series(pd.NaT, index=d.index))
        first_ev.index = d.index
        prior = _ever.notna() & (_ever < tau)              # tau 이전 사건 -> 유병, 제외
        d["event"] = (first_ev.notna() & (first_ev <= _exit)).astype(float)
        # TEMPORAL-ORDERING DIAGNOSTIC. The primary analysis counts any first event inside the
        # shared window, whether or not it FOLLOWED the overlap -- an event in 2016 and a
        # co-exposure in 2021 both count for the same person. That is the standard critique of an
        # ever-exposure / ever-outcome contrast and it cannot be answered by argument, only by a
        # number: among co-exposed cases, what fraction had the event AFTER co-exposure began?
        #
        # `t0` (the overlap start) is already computed above and was previously used only as a
        # membership index. Comparing it to the event date costs one vectorised comparison and
        # runs INSIDE THE CENSUS, before the covariates -- the expensive part. So the diagnostic is
        # free relative to a fit pass.
        #
        # This does NOT change the estimand. Nothing is filtered on it; it is reported alongside
        # the counts so the reader can see how much of the co-exposed signal is time-ordered.
        # P4. 겹침이 관찰창 밖에서 시작했다면 그 사람은 동시노출자가 아니다. t0 는 구성상
        # tau 이상이므로 상한만 확인하면 된다.
        _t0 = co.reindex(d.index)
        _t0 = _t0.where(_t0.isna() | (_t0 <= _exit))
        d["AB"] = (d["AB"].astype(bool) & _t0.notna()).astype(float)
        d["ev_after_t0"] = (first_ev.notna() & _t0.notna() & (first_ev >= _t0)).astype(float)
        d = d[~prior.reindex(d.index).fillna(False)]

        # ---------------------------------------------------------------- CENSUS: stop here
        #
        # WHY A CENSUS MODE EXISTS. The EPV gate is discovered one pair at a time, so the number of
        # tests that will actually run is unknown until every pair has been fitted -- and that
        # number is the Bonferroni denominator. On MIMIC the same design tested 3,691-style pools
        # and produced almost nothing, with the bottleneck being co-prescription rather than
        # candidate quality. Counting first turns "we ran 3,691 tests" into "91 pairs were testable
        # at this venue's scale", which is both an honest denominator and a reportable result.
        #
        # THIS IS NOT SELECTION ON THE OUTCOME. Everything computed here -- who was co-exposed, how
        # many events occurred -- is a MARGINAL count. It is a function of exposure prevalence and
        # disease incidence separately, not of any association between them, so choosing which
        # pairs to fit on the basis of these numbers cannot inflate the type-I error rate. It is
        # the identical argument AOU_DESIGN.md 5 already makes for applying the gate inside AoU at
        # all; the census only moves the arithmetic earlier.
        #
        # It also stops BEFORE the covariates are built, which is most of the per-pair cost --
        # n_competing alone issues a BigQuery query per axis.
        if a.census:
            rows.append({**base, **epv_counts(d), "status": "census",
                         "model_score": float(getattr(r, "model_score", np.nan))})
            del d
            if (i + 1) % 100 == 0:
                _el = _time.time() - _wall0
                _rate = (i + 1) / max(_el, 1e-9)
                _eta = (len(work) - i - 1) / max(_rate, 1e-9)
                print(f"[census] {i+1}/{len(work)}  {_rate:.1f} row/s  "
                      f"elapsed {_el/60:.0f}m  ETA {_eta/60:.0f}m  "
                      f"RSS {_rss_gb():.1f} GB", flush=True)
            continue

        # ---------------------------------------------------------------- GATE BEFORE COVARIATES
        #
        # analyse_one's below_epv branch reads NOTHING but A/B/AB/event, all of which exist here,
        # and returns before build_design is called. So evaluating the gate now and calling the
        # same function on the same frame produces the byte-identical row it would have produced
        # after twelve more columns were attached -- it is the same branch of the same function,
        # reached earlier.
        #
        # WHAT IT SAVES. Covariate construction is twelve reindex/isin passes over a 402,883-row
        # index: 96 ms per row, measured. Only ~790 of 7,467 rows clear even the loosest gate, so
        # --run was spending 48 minutes across its four rungs building design columns for pairs it
        # was about to refuse anyway. This turns that into about four.
        _c_gate = epv_counts(d)
        if _c_gate["events_coexposed"] < MIN_EVENTS:
            rows.append({**base, **analyse_one(d), **_cohort_cols(d, d)})
            del d
            continue

        # ------------------------------------------------------ D6: RESTRICT TO CELLS 4 AND 5
        #
        # AFTER the gate, so the funnel and the Bonferroni denominator are decided on the same
        # quantity in both arms. `events_coexposed` is invariant to this filter -- the co-exposed
        # are a subset of the both-exposed -- so gating before and restricting after cannot change
        # which pairs are tested. That invariance is asserted in --selftest rather than assumed.
        #
        # The census reported on the row is the RESTRICTED one, because it describes the frame
        # that was actually fitted; n_neither/n_a_only/n_b_only come back 0 and that is true of
        # the analysis performed. The full-cohort denominator is preserved alongside it as
        # n_person_full / events_total_full so the two result files can still be diffed.
        _d_full = d
        if COHORT == "both-exposed":
            # .copy() SO THE COVARIATE WRITES BELOW ARE NOT CHAINED ASSIGNMENT. Boolean-mask
            # indexing already returns a new frame and the twelve `d[col] = ...` lines that follow
            # do land on it, so the run is correct without this -- but pandas cannot prove that and
            # emits SettingWithCopyWarning once per pair, which buried the real log lines during
            # the first D6 run. Detaching from the parent silences it at the cost of one copy of a
            # frame that has just been cut down to the both-exposed cells.
            d = d[(d.A == 1) & (d.B == 1)].copy()

        yob = demo.year_of_birth.reindex(d.index)
        age = INDEX_YEAR - yob
        d["age_z"] = ((age - age.mean()) / (age.std() or 1.0)).fillna(0.0).values
        # encode_demographics turns sex_raw/race_raw into the four indicators the design needs.
        # Reindexed with fillna(0) so a person missing from `person` lands in the REFERENCE cell
        # for sex (female) but in `race_other` for race -- unknown race must never be silently
        # counted as white, which is the same rule the MIMIC arm applies.
        d["male"] = _dm.male.reindex(d.index).fillna(0).values.astype(float)
        d["sex_other"] = _dm.sex_other.reindex(d.index).fillna(0).values.astype(float)
        d["race_black"] = _dm.race_black.reindex(d.index).fillna(0).values.astype(float)
        d["race_other"] = _dm.race_other.reindex(d.index).fillna(1).values.astype(float)
        # POLYPHARMACY, WITH THE PAIR'S OWN TWO DRUGS REMOVED.
        #
        # Being co-exposed IS having received two more drugs, so an unadjusted whole-record count
        # is incremented by the exposure itself. The MIMIC arm measured what that costs: the
        # acetaminophen+ondansetron NEGATIVE CONTROL read OR 1.10 unadjusted and OR 0.86 once
        # whole-admission n_drugs was in the model -- one covariate moved a null pair 25% into the
        # protective direction. AoU came back systematically protective, and this is a mechanism
        # that would produce exactly that.
        #
        # REMAINING LIMITATION, NOT FIXED HERE AND STATED SO IT IS NOT FORGOTTEN. MIMIC restricts
        # the count to drugs already running at t0, which makes it a baseline characteristic. AoU
        # cannot do the same without a per-person index date, and this design has none: exposure is
        # "ever inside a window shared by everyone", so any t0 defined from exposure would be
        # measured later for the exposed than for the unexposed and would bias differentially --
        # a worse error than the one it fixes. So the count still spans the record and may include
        # drugs given BECAUSE the outcome occurred. Subtracting the pair removes the mechanical
        # part; the post-outcome part needs an index-anchored redesign, and `--no-nuisance` below
        # measures how much the two covariates are moving anything.
        nd = burden.reindex(d.index).fillna(0.0).astype(float)
        for _nm in (str(r.drug_a).lower(), str(r.drug_b).lower()):
            _cid = ing_map.get(_nm)
            if _cid is None:
                continue
            _ex = a_first.index if _nm == str(r.drug_a).lower() else b_first.index
            _hit = nd.index.intersection(pd.Index(_ex))
            nd.loc[_hit] = (nd.loc[_hit] - 1.0).clip(lower=0.0)
        d["n_drugs_z"] = ((nd - nd.mean()) / (nd.std() or 1.0)).values
        fu = obs.followup.reindex(d.index)
        fu = fu.fillna(fu.median() if fu.notna().any() else 0.0)
        d["followup_z"] = ((fu - fu.mean()) / (fu.std() or 1.0)).values
        # n_competing: distinct OTHER documented solo causes of THIS axis the participant was
        # dispensed. Resolved per axis, and the pair's own two ingredients are excluded so a drug
        # can never count as its own competitor.
        _cmp = _competing_counts_for(be, str(r.axis), ing_map.get(str(r.drug_a).lower()),
                                     ing_map.get(str(r.drug_b).lower()),
                                     a_first.index, b_first.index)
        nc = _cmp.reindex(d.index).fillna(0.0)
        d["n_comp_z"] = ((nc - nc.mean()) / (nc.std() or 1.0)).values
        for k in COMORBID:
            d[f"cm_{k}"] = d.index.isin(cm_dates[k]).astype(float)
        rows.append({**base, **analyse_one(d), **_cohort_cols(d, _d_full)})
        del d, _d_full
        if (i + 1) % 25 == 0:
            print(f"[run] {i+1}/{len(work)}  RSS {_rss_gb():.1f} GB", flush=True)

    if _cox is not None:
        _C.write_results(rows, AOU, f"{a.scenario}{variant_tag()}", a.census, False)
        return

    res = pd.DataFrame(rows)
    res["scenario"] = a.scenario
    if "is_control" not in res.columns:
        res["is_control"] = False

    # ------------------------------------------------------------------ 시간순서 불변식
    #
    # 이것이 없으면 같은 결함이 조용히 돌아온다. 첫 AoU 실행은 동시노출 사건의 41.4% 가 두 약이
    # 겹치기 전에 일어난 상태로 완주했고, 로그 어디에도 그 사실이 없었다 -- 나중에 결과를 손으로
    # 뒤져서야 나왔다. 이제는 실행마다 재고, 낮으면 크게 알린다.
    #
    # --index-date both 에서 tau = max(첫 A, 첫 B) 이므로 "두 약이 다 시작되기 전" 사건은
    # 구성상 불가능하다. 남는 간극은 tau 와 t0 사이다: 첫 처방들이 곧바로 겹치지 않고 나중
    # 재처방에서야 겹치는 경우, 그 사이 사건은 여전히 t0 보다 이르다. 그것까지 없애려면 동시노출
    # arm 에만 t0 를 적용해야 하는데, 참조 arm 에는 t0 가 없으므로 비대칭이 되어 더 나쁜 오류다.
    # 그래서 없애지 않고 잰다.
    if {"events_coexposed_after_t0", "events_coexposed"} <= set(res.columns):
        _k = res[~res.is_control.fillna(False)]
        _num = float(_k.events_coexposed_after_t0.fillna(0).sum())
        _den = float(_k.events_coexposed.fillna(0).sum())
        _frac = (_num / _den) if _den else float("nan")
        print("\n" + "=" * 92)
        print(" 시간순서 불변식 (--index-date " + INDEX_DATE + ")")
        print("=" * 92)
        print(f"  동시노출 사건 {int(_den):,}건 중 t0 이후 {int(_num):,}건 = {_frac:.1%}")
        if INDEX_DATE == "both":
            print("  두 약이 모두 시작되기 전의 사건은 위험집합에서 구성상 제외됩니다.")
            print("  남은 간극은 tau(둘 다 시작) 와 t0(겹침 시작) 사이뿐입니다.")
            if _den and _frac < 0.90:
                print(f"\n  !! 경고: {_frac:.1%} 는 낮습니다. --index-date both 에서는 90% 이상이")
                print("     기대값입니다. 첫 처방들이 곧바로 겹치지 않는 쌍이 많다는 뜻이며,")
                print("     그 쌍들에서는 '동시노출' 라벨과 사건의 시간 관계가 약합니다.")
        else:
            print(f"\n  !! --index-date either 로 돌았습니다. 두 약이 만나기 전의 사건이 위험집합에")
            print("     들어 있습니다. 첫 AoU 실행에서 이 값은 58.6% 였고 그것이 기본값을 both 로")
            print("     바꾼 이유입니다. 재현 목적이 아니라면 both 로 다시 돌리세요.")
        print("=" * 92)

    if a.census:
        # ONE COLUMN PER RUNG, NOT JUST THE CURRENT ONE. The counts do not depend on the model
        # size -- only the threshold they are compared against does -- so a single census can
        # answer "what survives at 11, 13, 15 and 17" and the next step should not have to
        # recompute a comparison it already has the inputs for.
        for _np in (11, 13, 15, 17):
            res[f"clears_p{_np}"] = res.events_coexposed >= 5 * _np
        res["clears_gate"] = res.events_coexposed >= MIN_EVENTS
        out = AOU / f"census_{a.scenario}_p{N_PARAMS}{variant_tag()}.csv"
        res.sort_values("events_coexposed", ascending=False).to_csv(out, index=False)
        # CODE FINGERPRINT BESIDE THE ARTIFACT. Twice now a run has consumed an artifact produced
        # by an older version of this file -- the stale candidate archive, and a VM whose `git
        # reset` had silently failed -- and both times the numbers looked plausible enough to act
        # on. A census is only interpretable against the resolution and coalescing logic that
        # produced it, so the hash of that logic is written next to it and the chain refuses a
        # mismatch instead of trusting the file's timestamp.
        try:
            import hashlib
            _h = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
            out.with_suffix(".codehash").write_text(_h + "\n")
            print(f"[census] 코드 지문 {_h} 기록")
        except Exception as e:
            print(f"[census] 코드 지문 기록 실패 ({type(e).__name__}); 계속")
        n = len(res)
        print("\n" + "=" * 92)
        print(f" 검정력 인구조사 — {a.scenario}   후보 {n:,}쌍")
        print("=" * 92)
        for lbl, m in [("해석 실패 (성분 또는 축 미해석)", res.status == "unresolved"),
                       ("동시노출 0명", res.n_coexposed == 0),
                       ("동시노출 >= 1", res.n_coexposed >= 1),
                       ("동시노출 >= 100", res.n_coexposed >= 100),
                       ("동시노출 >= 1,000", res.n_coexposed >= 1000),
                       (f"병용팔 사건 >= {MIN_EVENTS}  (EPV 게이트 통과)", res.clears_gate)]:
            print(f"  {lbl:<44} {int(m.sum()):>6,}  ({100*m.mean():5.1f}%)")
        # GATE SENSITIVITY, FROM THE SAME COUNTS. The gate is 5 x N_PARAMS events, so relaxing the
        # covariate set moves it. The census already holds events_coexposed, so the whole sweep is
        # a threshold on one column -- no re-run, no extra query.
        #
        # READ IT AS A TRADE, NOT AS FREE POWER. Dropping to 13 parameters means dropping four
        # covariates, and each one was adjusting for something: race, the third sex level,
        # n_competing (other documented causes of the same axis), the comorbidity flags. More
        # pairs become testable and every one of them is less confounder-adjusted. The sweep shows
        # the size of the trade; it does not make it.
        print("\n  " + "-" * 88)
        print(f"  게이트 민감도 (EPV {EPV_MIN} x N_PARAMS):")
        print(f"    {'N_PARAMS':>9}{'게이트':>8}{'통과':>8}{'Bonferroni 0.05/m':>20}")
        for npar in (11, 13, 15, 17, 19):
            g = EPV_MIN * npar
            kk = int((res.events_coexposed >= g).sum())
            mark = "  <- 현재" if npar == N_PARAMS else ""
            thr = f"{0.05/kk:.2e}" if kk else "n/a"
            print(f"    {npar:>9}{g:>8}{kk:>8,}{thr:>20}{mark}")
        print("    13 으로 낮추면 공변량 4개를 버리는 것입니다 (race, sex 3수준, n_competing,")
        print("    동반질환 플래그 중 일부). 검정 수는 늘고 교란 보정은 줄어듭니다.")

        k = int(res.clears_gate.sum())
        print("\n  " + "-" * 88)
        if k:
            print(f"  다중검정 분모 m = {k}  (실제로 돌아갈 검정 수, N_PARAMS={N_PARAMS})")
            print(f"    Bonferroni 임계값  0.05/{k} = {0.05/k:.2e}")
            print(f"    후보 전체를 분모로 쓸 경우  0.05/{n} = {0.05/n:.2e}  "
                  f"— {n/k:.0f}배 엄격")
            print(f"\n  {'축':<26}{'후보':>7}{'게이트통과':>10}{'중앙 동시노출':>14}")
            for ax, g in res.groupby("axis"):
                print(f"  {ax:<26}{len(g):>7,}{int(g.clears_gate.sum()):>10,}"
                      f"{int(g.n_coexposed.median()):>14,}")
            print(f"\n  게이트 통과 상위 20 (model_score 순):")
            top = res[res.clears_gate].sort_values("model_score", ascending=False).head(20)
            for _, x in top.iterrows():
                print(f"    {x.model_score:>7.2f}  {x.drug_a:<22} + {x.drug_b:<22} -> "
                      f"{x.axis:<22} 병용 {int(x.n_coexposed):>6,} 사건 {int(x.events_coexposed):>5,}")
        else:
            print(f"  게이트({MIN_EVENTS}건)를 통과하는 쌍이 없습니다. 이 후보 집합은 AoU 규모에서")
            print(f"  검정 불가이며, 그것이 결과입니다 — 음성 소견이 아니라 검정력 소견입니다.")
            print(f"  최대 병용팔 사건 수: {int(res.events_coexposed.max())}")
        print(f"\n  저장 -> {out}")
        print("  이 표의 모든 수치는 주변 도수입니다. 노출과 결과의 연관성은 계산되지 "
              "않았으므로,\n  여기서 후보를 고르는 것은 검정력에 기반한 선택이며 1종 오류를 "
              "부풀리지 않습니다.")
        return

    mu = tau2 = None
    if a.calibration == "on":
        panel = null_panel(res)
        if len(panel) < 5:
            # SAY WHICH OF THE TWO IT IS. "0 of 642 controls are testable" and "11 of 642 are
            # testable" are different findings, and the first one is usually a bug, not a fact
            # about All of Us. The raw frame is written first either way, so three hours of pair
            # loop is never thrown away because the panel came up short.
            _nc = int(res.get("is_control", pd.Series(dtype=bool)).fillna(False).sum())
            _ok = int(((res.get("is_control", pd.Series(dtype=bool)).fillna(False))
                       & (res.status == "ok")).sum())
            # SAME SCHEMA AS A SUCCESSFUL RUN. The sweep reads these files by column name, so an
            # emergency write that omits `calibrated`/`cal_*` is a file the downstream cannot tell
            # apart from a run that simply had calibration off -- or worse, crashes on. The
            # columns exist and say what is true: nothing was calibrated.
            _raw0 = AOU / f"aou_results_raw_{a.scenario}_p{N_PARAMS}{variant_tag()}.csv"
            res["calibrated"] = False
            for _c in ("cal_or", "cal_lo", "cal_hi", "cal_p", "null_or", "null_tau"):
                if _c not in res.columns:
                    res[_c] = np.nan
            res["cal_method"] = res.get("cal_method", pd.Series(index=res.index, dtype=object))
            res.to_csv(_raw0, index=False)
            print(f"\n[null] 패널 부족: 대조 {_nc}건 중 status=ok {_ok}건, 그 중 "
                  f"(beta, se) 유한 {len(panel)}건 -- 5건 필요")
            if _ok >= 5 and len(panel) < 5:
                print("[null] status=ok 는 충분한데 (beta, se) 가 유한하지 않습니다. "
                      "추정 산출 쪽 결함입니다 -- AoU 검정력 문제가 아닙니다.")
            print(f"[null] 원시 결과는 저장했습니다 -> {_raw0.name} "
                  f"(--calibration off 로 다시 돌리면 이 쌍 루프를 반복하지 않습니다)")
            raise SystemExit("경험적 널을 적합할 수 없습니다. 위 진단을 보고 "
                             "--calibration off 로 돌리거나 결함을 고치세요.")
        mu, tau2 = _fit_null(panel)
        print(f"\n[null] 패널 {len(panel)}건 적합: exp(mu)={np.exp(mu):.3f}  tau={np.sqrt(tau2):.3f}"
              f"   최소검출가능 OR = {_mde(mu, tau2):.2f} (표본을 늘려도 내려가지 않음)")
        for idx, r in res.iterrows():
            if r.get("status") != "ok" or not np.isfinite(r.get("beta", np.nan)):
                continue
            c = _calibrate(float(r["beta"]), float(r["se"]), mu, tau2,
                           n_boot=a.null_boot, panel=panel, seed=0)
            res.loc[idx, ["cal_or", "cal_lo", "cal_hi", "cal_p", "cal_method"]] = [
                c["cal_or"], c["cal_lo"], c["cal_hi"], c["cal_p"], c["cal_method"]]
        res["null_or"] = float(np.exp(mu)); res["null_tau"] = float(np.sqrt(tau2))
    res["calibrated"] = bool(a.calibration == "on")
    # THE MODEL SIZE IS IN THE FILENAME. The four rungs are four different models, so writing
    # them to one path would silently leave whichever ran last and make the ladder unreadable.
    _raw = AOU / f"aou_results_raw_{a.scenario}_p{N_PARAMS}{variant_tag()}.csv"
    res.to_csv(_raw, index=False)
    # Same fingerprint discipline as the census: a rung's output is only reusable by a chain
    # running the code that produced it, and --run is three hours the second time.
    try:
        import hashlib as _hl
        _raw.with_suffix(".codehash").write_text(
            _hl.sha256(Path(__file__).read_bytes()).hexdigest()[:16] + "\n")
    except Exception as _e:
        print(f"[run] 코드 지문 기록 실패 ({type(_e).__name__}); 계속")
    # The panel is a diagnostic, never a finding: it is excluded before multiplicity so it cannot
    # inflate the Bonferroni denominator or appear in the results table.
    n_ctrl = int(res.get("is_control", pd.Series(dtype=bool)).fillna(False).sum())
    if n_ctrl:
        fired = int(((res.is_control.fillna(False)) & (res.status == "ok")
                     & (res.p < ALPHA) & (res["or"] > 1)).sum())
        n_ok = int(((res.is_control.fillna(False)) & (res.status == "ok")).sum())
        print(f"[null] 음성대조 오탐률 (이 venue 에서 직접 측정): "
              f"{fired}/{n_ok} = {100*fired/max(n_ok,1):.1f}% at nominal alpha")
    tested = report(res[~res.is_control.fillna(False)].copy(), mu=mu, tau2=tau2)
    tested.to_csv(AOU / f"aou_results_tested_{a.scenario}_p{N_PARAMS}{variant_tag()}.csv",
                  index=False)
    print(f"\n저장 -> {AOU}/aou_results_*_{a.scenario}_p{N_PARAMS}.csv")


if __name__ == "__main__":
    main()
