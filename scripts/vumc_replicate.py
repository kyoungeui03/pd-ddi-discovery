r"""Run the All of Us analysis at VUMC with the same code; only site settings change.

All of Us 확증을 VUMC 에서 같은 코드로 재현한다.

    python scripts/vumc_replicate.py --build-candidates   # 1,066쌍 목록을 만든다 (AoU 불필요)
    python scripts/vumc_replicate.py --sql-audit          # 모든 질의를 대상 방언으로 옮겨 검사
    python scripts/vumc_replicate.py --smoke              # 합성 OMOP(sqlite)에서 전 과정 검증
    python scripts/vumc_replicate.py --print-run          # VUMC 에서 칠 명령어를 출력

--- 재현이란 무엇인가 ---

같은 결과를 다시 얻는 것이 아니라 **같은 절차를 다른 자료에 적용**하는 것이다. 그러려면
코호트 정의, 노출 정의, 결과 정의, 공변량, 추정량, 판정 규칙이 한 글자도 달라선 안 된다.
그래서 이 파일은 분석을 다시 구현하지 않는다. aou_analysis.py 를 **그대로** 돌리고, 사이트에
따라 달라지는 것만 환경변수로 바꾼다.

All of Us 와 VUMC 는 둘 다 OMOP CDM 이므로 질의는 이미 이식 가능하다. 엔진에 묶인 것은 셋뿐이고
(표 이름의 백틱 인용, 날짜 더하기, 정규식 매치) 전부 aou_analysis 안의 헬퍼 하나씩으로 처리된다
-- _translate, _dateadd, _regex_match. 통계 코드에는 사이트 분기가 하나도 없다.

VUMC 는 Databricks 로 OMOP 을 읽는다. 사이트 정책이 접근 토큰 발급을 막아 DDI_DB_URL(SQLAlchemy)
경로를 쓸 수 없기 때문에 질의가 spark.sql 로 나간다. 그래서 spark 는 "ansi 비슷한 것"이 아니라
독립된 방언이다 -- Spark 에는 정규식 연산자 `~` 가 없고, 거꾸로 Postgres 는 낱말 경계를 `\y` 로
쓰는데 Spark(자바 정규식)는 `\b` 로 쓴다. 축 include 패턴 두 개가 `\b` 를 쓰므로, spark 를
ansi 로 뭉뚱그리면 시끄럽게 실패하는 대신 CNS_depression 과 myotoxicity 의 사례 정의가 조용히
달라진다.

--- 사이트가 바꾸는 것 (환경변수) ---

    DDI_SITE           aou | vumc          기본 aou
    DDI_SQL_DIALECT    bigquery | ansi | spark | sqlite   기본은 사이트에서 유도
                       VUMC 는 Databricks 를 통해 읽으므로 spark 다 (아래 참고)
    DDI_CDR            OMOP 스키마 이름     AoU 밖에서는 필수
    DDI_DB_URL         SQLAlchemy 접속 문자열 (sqlite 면 파일 경로)
    DDI_CACHE_DIR      질의 캐시 위치       사이트마다 분리할 것

--- 사이트가 바꾸지 않는 것 ---

후보 1,066쌍, 16개 축의 결과 정의, tau = max(첫 A, 첫 B), 성분별 washout = 5 x 반감기,
전신 경로 정책, 능동 대조군(둘 다 복용했으나 겹치지 않음), 17개 모수,
Firth 벌점화 + 프로파일 우도 구간, EPV 게이트(모수당 사건 5), 판정 규칙(OR>1 & Bonferroni).

확인 버퍼는 이 목록에 없다. BUFFER_DAYS = 14 가 aou_analysis.py 에 선언되어 있고 산출물에도
기록되지만 사건 판정에서 한 번도 읽히지 않는다(AOU_DESIGN.md D4). All of Us 실행이 버퍼 없이
돌았으므로 이 사이트도 버퍼 없이 돌아야 한다 -- 이 파일의 영문 인계문은 그렇게 적고 있으며,
국문 목록에 버퍼가 남아 있던 것은 오류였다.

--- 분모에 대하여 ---

Bonferroni 분모는 **그 사이트에서 실제로 적합된 검정 수**다. All of Us 에서 58 이었다고 해서
VUMC 에서도 58 인 것이 아니다. 코호트가 다르면 게이트를 넘는 쌍이 다르고, 그것이 정직한
재현이다. AoU 의 20건만 골라 검정하면 그건 재현이 아니라 확인 편향이다 -- 1,066쌍 전부를
제출하고, 그쪽 게이트가 남긴 것으로 분모를 만든다.
"""
from __future__ import annotations

import argparse
import os
import sqlite3
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HOME = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HOME / "scripts"))
CAND_OUT = HOME / "results" / "aou" / "vumc_candidates_1066.csv"

OMOP_TABLES = ("person", "observation_period", "death", "drug_exposure",
               "condition_occurrence", "measurement", "concept",
               "concept_ancestor", "concept_relationship")


# ============================================================================ 후보 목록
def build_candidates(out: Path = CAND_OUT) -> pd.DataFrame:
    """확증에 제출된 바로 그 1,066쌍을 pool.csv 에서 재생산한다.

    All of Us 에서 내보내지 않는다. pool.csv 와 두 보정표(emergence_relabel, excluded_pairs)는
    모두 저장소에 커밋되어 있고, 그 셋에서 결정적으로 나온다 -- 워크벤치 실행이 1,066 을
    보고했고 여기서도 1,066 이 나온다. 약물명과 축뿐이라 참가자 자료가 아니다.
    """
    from aou_relabel_emergence import apply_corrections
    pool = pd.read_csv(HOME / "results" / "aou_sweep" / "pool.csv")
    c = apply_corrections(pool)
    em = c[c.emergence.astype(str) == "emergent"].drop_duplicates(["drug_a", "drug_b", "axis"])
    em = em.reset_index(drop=True)
    em["candidate_id"] = [f"V{i:05d}" for i in range(1, len(em) + 1)]
    em["scenario"] = "VUMC"
    cols = ["candidate_id", "drug_a", "drug_b", "axis", "emergence", "model_score", "scenario"]
    em = em[[c_ for c_ in cols if c_ in em.columns]]
    out.parent.mkdir(parents=True, exist_ok=True)
    em.to_csv(out, index=False)
    return em


# ============================================================================ SQL 감사
#: 질의 함수를 담고 있어 감사 대상이 되는 형제 모듈. 새 모듈을 추가하면 여기에 이름만 넣는다.
SQL_MODULES = ("aou_axis_discover", "aou_diag")

#: 자동 열거가 인자를 채울 때 쓰는 표. 매개변수 이름으로 고르므로, 함수가 늘어도
#: 이름 관례만 지키면 손댈 곳이 없다. 값 자체는 의미가 없다 -- 감사는 문법만 본다.
_ARG = {
    "cdr": None,                      # 호출부에서 실제 CDR 이름으로 채운다
    "ids": [1, 2], "concept_ids": [1, 2], "codes": ["76634-5"],
    "axis_ids": {"arrhythmia": [1, 2]}, "terms": ["arrhythmia"], "names": ["aspirin"],
    "ingredient_ids": [1, 2], "competing_ids": [1, 2], "cid": 1, "concept_id": 1,
    "op": ">", "threshold": 500.0, "lo": 200.0, "hi": 700.0, "n": 5, "limit": 5,
}


def _autoprobe(cap, cdr: str):
    """형제 모듈의 `sql_*` 함수를 전부 찾아 감사 프로브로 만든다.

    매개변수 이름으로 인자를 채우고, 기본값이 있으면 그대로 둔다. 이름을 모르는 필수 인자가
    있으면 그 함수는 건너뛰되 조용히 넘기지 않고 목록에 실패로 남긴다 -- 감사에서 빠진
    질의가 있다는 사실 자체가 보고되어야 한다. 그것이 이 함수가 존재하는 이유다.
    """
    import importlib
    import inspect
    out = []
    for modname in SQL_MODULES:
        for m in [k for k in list(sys.modules) if k.startswith(modname)]:
            del sys.modules[m]
        try:
            mod = importlib.import_module(modname)
        except Exception as e:                                            # noqa: BLE001
            out.append((f"{modname}: 임포트 실패", lambda e=e: (_ for _ in ()).throw(e)))
            continue
        for name, fn in sorted(vars(mod).items()):
            if not (name.startswith("sql_") and inspect.isfunction(fn)):
                continue
            if inspect.getmodule(fn) is not mod:      # 다른 모듈에서 임포트해 온 것
                continue
            try:
                kw, sig = {}, inspect.signature(fn)
                for pn, pm in sig.parameters.items():
                    if pm.default is not inspect.Parameter.empty:
                        continue
                    if pn not in _ARG:
                        raise KeyError(pn)
                    kw[pn] = cdr if pn == "cdr" else _ARG[pn]
            except KeyError as e:
                out.append((f"{modname[4:]}:{name}",
                            lambda e=e: (_ for _ in ()).throw(RuntimeError(
                                f"인자 이름 {e} 를 _ARG 에서 못 찾아 감사할 수 없습니다"))))
                continue
            out.append((f"{modname[4:]}:{name}",
                        lambda fn=fn, kw=kw: cap(fn(**kw))))
    return out


def sql_audit(dialect: str = "ansi") -> int:
    """Backend 가 만드는 모든 질의를 대상 방언으로 옮겨 보고, 남은 BigQuery 문법을 찾는다.

    질의를 실행하지 않는다. Backend.q 를 가로채 SQL 만 모으고 _translate 를 태운다. 변환이
    불완전하면 _translate 가 예외를 던지므로, 이 감사가 통과했다는 것은 그 방언에서 문법상
    보낼 수 있는 SQL 이라는 뜻이다(의미의 정확성은 --smoke 가 본다).
    """
    os.environ["DDI_SQL_DIALECT"] = dialect
    os.environ.setdefault("DDI_CDR", "omop")
    for m in [k for k in sys.modules if k.startswith("aou_analysis")]:
        del sys.modules[m]
    import aou_analysis as A

    seen = []
    be = A.Backend.__new__(A.Backend)
    be.cdr = os.environ["DDI_CDR"]
    be._conn = None

    def cap(sql):
        t = be._translate(sql)          # 실패하면 여기서 예외
        seen.append(t)
        # 호출자가 열을 바로 읽는 메서드가 있으므로(descendant_counts 등) 스키마를 갖춘 빈
        # 프레임을 돌려준다. 값은 보지 않는다 -- 이 감사는 SQL 문법만 본다.
        cols = ["concept_id", "cid", "n", "nm", "concept_name", "person_id", "n_comp", "n_drugs",
                "ingredient_id", "start_date", "end_date", "event_date", "entry", "exit",
                "year_of_birth", "sex_raw", "race_raw", "death_date", "descendant_concept_id",
                "ancestor_concept_id"]
        return pd.DataFrame({c: pd.Series(dtype="object") for c in cols})
    be.q = cap

    print(f"방언 {dialect} 로 모든 질의를 변환합니다\n")
    probes = [
        ("_ing_exact", lambda: be._ing_exact(["aspirin"], ("Ingredient",))),
        ("descendant_counts", lambda: be.descendant_counts([1, 2])),
        ("precise_to_ingredient", lambda: be.precise_to_ingredient(["aspirin sodium"])),
        ("descendants", lambda: be.descendants([1, 2])),
        ("competing_counts", lambda: be.competing_counts([1, 2])),
        ("condition_seeds", lambda: be.condition_seeds(["arrhythmia"])),
        ("exposure_intervals_batch", lambda: be.exposure_intervals_batch([1, 2])),
        # A._ROUTE_SQL 을 그대로 쓰면 안 된다. 그것은 모듈 수준에서 None 이고 main() 안에서만
        # 채워지므로, 감사는 "경로 필터 없는 질의"를 검사하고 OK 를 찍고 있었다 -- 그래서
        # aou_routes 의 REGEXP_CONTAINS 가 이 감사를 통과해 VUMC 까지 갔다. 필터를 여기서
        # 직접 만들어, 기본 정책(systemic)이 실제로 붙이는 조각을 검사한다.
        ("exposure_intervals_batch+route",
         lambda: be.exposure_intervals_batch(
             [1, 2], __import__("aou_routes").sql_filter([1, 2]))),
        ("condition_dates", lambda: be.condition_dates([1, 2])),
        ("measurement_dates", lambda: be.measurement_dates([1], ">", 500.0)),
        ("demographics", lambda: be.demographics()),
        ("observation_periods", lambda: be.observation_periods()),
        ("drug_burden", lambda: be.drug_burden()),
        ("death_dates", lambda: be.death_dates()),
        ("has_ehr", lambda: be.has_ehr()),
    ]
    # 형제 모듈의 질의 함수는 손으로 적지 않고 전부 열거한다.
    #
    # 이 목록이 손으로 관리되던 동안 두 번 새는 일이 있었다. 처음에는 aou_axis_discover 가
    # 통째로 빠져 UNNEST 와 REGEXP_CONTAINS 가 VUMC 까지 갔고, 그것을 고치면서 다섯 함수를
    # 손으로 적었는데 sql_qtc_counts 하나를 빠뜨려 APPROX_QUANTILES 가 다시 갔다. 같은 실수를
    # 세 번째로 하지 않으려면 목록이 아니라 모듈에서 읽어야 한다.
    probes += _autoprobe(cap, be.cdr)
    bad = 0
    for name, fn in probes:
        n0 = len(seen)
        try:
            fn()
            print(f"  OK   {name:<32} 질의 {len(seen) - n0}건")
        except RuntimeError as e:
            print(f"  FAIL {name:<32} {e}")
            bad += 1
        except Exception as e:                                           # noqa: BLE001
            # 질의를 만들기 전에 파이썬 쪽에서 죽은 것은 방언 문제가 아니다
            print(f"  --   {name:<32} 생성 안 됨 ({type(e).__name__})")
    txt = "\n".join(seen)
    print(f"\n  총 {len(seen)}개 질의 · 문자 {len(txt):,}")
    print(f"  남은 백틱 {txt.count('`')}개")
    # BigQuery 전용 문법이 남았는지는 BigQuery 가 아닌 방언에서만 위반이다. bigquery 방언에서는
    # REGEXP_CONTAINS 와 INT64 가 나오는 것이 정상이며 _translate 도 SQL 을 건드리지 않는다.
    # 이 구분이 없어서, 프로브에 경로 필터와 축 질의를 넣자마자 bigquery 감사가 "문제 2건" 을
    # 냈다 -- 코드가 아니라 감사가 틀린 것이었다.
    if dialect != "bigquery":
        for k in A.Backend._BQ_ONLY:
            n = txt.upper().count(k)
            if n:
                print(f"  !! BigQuery 전용 {k} {n}회")
                bad += 1
    else:
        print("  (bigquery 방언이므로 BigQuery 전용 문법 검사는 해당 없음)")
    tbls = sorted({t for t in OMOP_TABLES if f"{be.cdr}.{t}" in txt})
    print(f"  참조 OMOP 표 {len(tbls)}개: {', '.join(tbls)}")
    print("\n" + ("SQL 감사 통과" if not bad else f"!! 문제 {bad}건"))
    return 0 if not bad else 1


# ============================================================================ 합성 OMOP
def build_synthetic_omop(path: str, seed: int = 0) -> dict:
    """알려진 진실을 심은 최소 OMOP 데이터베이스를 sqlite 로 만든다.

    목적은 통계의 정확성이 아니라 **이식의 정확성**이다. 실제 Backend 가 실제 SQL 로 이
    데이터베이스를 읽어 프레임을 만들고, 그 프레임에서 심어둔 상호작용이 되살아나는지 본다.
    AoU 밖에서 파이프라인이 끝까지 도는 것을 보이는 유일한 방법이다.

    심는 것: 약물 A 와 B 를 동시에 쓴 사람에서만 결과의 오즈가 exp(LOR) 배로 오른다. 한쪽만
    쓴 사람에서는 오르지 않는다 -- 이 설계가 재려는 바로 그 대비다.
    """
    rng = np.random.default_rng(seed)
    N, LOR = 4000, 1.0
    # 성분 concept. 이름은 washout 표에 실재하는 성분에서 가져온다 -- 임의의
    # 이름이면 census 가 washout 커버리지 가드에서 멈춰 5단계를 검증할 수 없다.
    A_ID, B_ID, C_ID = 1001, 1002, 1003
    A_DRUG, B_DRUG, C_DRUG = 2001, 2002, 2003        # 조제 concept (성분의 후손)
    C_TOPICAL = 2004                                 # drug_c 의 국소 조제 (경로 필터 표적)
    COND, MEAS = 3001, 4001

    con = sqlite3.connect(path)
    cur = con.cursor()
    for t in OMOP_TABLES:
        cur.execute(f"DROP TABLE IF EXISTS {t}")
    cur.executescript("""
      CREATE TABLE person(person_id INT, year_of_birth INT, sex_at_birth_concept_id INT,
                          race_concept_id INT, gender_concept_id INT);
      CREATE TABLE observation_period(person_id INT, observation_period_start_date TEXT,
                                      observation_period_end_date TEXT);
      CREATE TABLE death(person_id INT, death_date TEXT);
      CREATE TABLE drug_exposure(person_id INT, drug_concept_id INT,
                                 drug_exposure_start_date TEXT, drug_exposure_end_date TEXT,
                                 days_supply INT, route_concept_id INT);
      CREATE TABLE condition_occurrence(person_id INT, condition_concept_id INT,
                                        condition_start_date TEXT);
      CREATE TABLE measurement(person_id INT, measurement_concept_id INT,
                               measurement_date TEXT, value_as_number REAL);
      CREATE TABLE concept(concept_id INT, concept_name TEXT, domain_id TEXT,
                           vocabulary_id TEXT, concept_class_id TEXT, standard_concept TEXT,
                           concept_code TEXT);
      CREATE TABLE concept_ancestor(ancestor_concept_id INT, descendant_concept_id INT,
                                    min_levels_of_separation INT);
      CREATE TABLE concept_relationship(concept_id_1 INT, concept_id_2 INT, relationship_id TEXT);
    """)

    FILLER = 3999
    concepts = [(FILLER, "routine visit finding", "Condition", "SNOMED", "Clinical Finding", "S"),
                (A_ID, "benzonatate", "Drug", "RxNorm", "Ingredient", "S"),
                (B_ID, "losartan", "Drug", "RxNorm", "Ingredient", "S"),
                (C_ID, "amlodipine", "Drug", "RxNorm", "Ingredient", "S"),
                (A_DRUG, "benzonatate 10 mg tablet", "Drug", "RxNorm", "Clinical Drug", "S"),
                (B_DRUG, "losartan 10 mg tablet", "Drug", "RxNorm", "Clinical Drug", "S"),
                (C_DRUG, "amlodipine 10 mg tablet", "Drug", "RxNorm", "Clinical Drug", "S"),
                # 국소 조제. 경로 필터의 이름 정규식을 실제로 태우기 위한 것이다 -- 성분은
                # drug_c 로 같고 경로 concept 은 미상(0)이라, 오직 제품명으로만 걸러진다.
                (C_TOPICAL, "amlodipine 1 % topical cream", "Drug", "RxNorm", "Clinical Drug", "S"),
                (COND, "synthetic arrhythmia", "Condition", "SNOMED", "Clinical Finding", "S"),
                (MEAS, "synthetic qt", "Measurement", "LOINC", "Lab Test", "S"),
                (4132161, "Oral", "Route", "SNOMED", "Qualifier Value", "S"),
                # 축 해소 질의를 실제로 태우기 위한 Condition 개념들.
                #   9101 두 축에 동시에 걸린다 (bleeding + gi_irritation) -- UNION ALL 판이
                #        다축 소속을 잃지 않는지 보는 행. 예전 UNNEST 판이 있던 이유가 이것이다.
                #   9102 낱말 경계 \\bcoma\\b 로만 걸린다 -- Postgres 의 \\y 치환이 필요한 그 갈래.
                #   9103 표준이 아니므로 걸리면 안 된다.
                (9101, "Haemorrhagic gastric ulcer", "Condition", "SNOMED", "Clinical Finding",
                 "S"),
                (9102, "Coma", "Condition", "SNOMED", "Clinical Finding", "S"),
                (9103, "synthetic arrhythmia (non-standard)", "Condition", "SNOMED",
                 "Clinical Finding", "C"),
                # 동반질환 시드. aou_analysis 는 이 다섯이 Condition 도메인에서 해석되지 않으면
                # 중단한다 -- 해석 실패는 전원 0 인 상수 열이 되고 설계행렬이 특이해져 모든 Firth
                # 적합이 조용히 beta=0/p=NaN 으로 끝나기 때문이다. 이것들이 없으면 census 를
                # All of Us 밖에서 끝까지 돌려 볼 수 없다.
                (9201, "Chronic kidney disease", "Condition", "SNOMED", "Clinical Finding", "S"),
                (9202, "Diabetes mellitus", "Condition", "SNOMED", "Clinical Finding", "S"),
                (9203, "Heart failure", "Condition", "SNOMED", "Clinical Finding", "S"),
                (9204, "Chronic liver disease", "Condition", "SNOMED", "Clinical Finding", "S"),
                (9205, "Hypertensive disorder", "Condition", "SNOMED", "Clinical Finding", "S")]
    # concept_code. --qtc-formula 가 읽는 유일한 열이다. 이 열이 없어서 그 민감도 팔은
    # 오프라인에서 한 번도 돌아 본 적이 없었다 -- Fridericia 개념을 찾는 질의가 "no such
    # column: concept_code" 로 죽는다. QTc 개념에 실제 Fridericia LOINC 를 주어 그 갈래를
    # 스모크에 포함시킨다. 나머지 개념은 코드가 없어도 되는 자리라 빈 문자열이다.
    _CODE = {MEAS: "76634-5"}
    cur.executemany("INSERT INTO concept VALUES (?,?,?,?,?,?,?)",
                    [c + (_CODE.get(c[0], ""),) for c in concepts])
    anc = [(FILLER, FILLER, 0),
           (A_ID, A_DRUG, 1), (B_ID, B_DRUG, 1), (C_ID, C_DRUG, 1),
           (C_ID, C_TOPICAL, 1),
           (A_ID, A_ID, 0), (B_ID, B_ID, 0), (C_ID, C_ID, 0),
           (COND, COND, 0), (MEAS, MEAS, 0)]
    anc += [(c, c, 0) for c in (9101, 9102, 9201, 9202, 9203, 9204, 9205)]
    cur.executemany("INSERT INTO concept_ancestor VALUES (?,?,?)", anc)

    persons, obs, dex, cond, meas = [], [], [], [], []
    # 네 집단: 둘 다 겹침 / 둘 다 겹치지 않음 / A 만 / B 만
    grp = rng.choice(["both_overlap", "both_apart", "a_only", "b_only"], N,
                     p=[.30, .30, .20, .20])
    for pid, g in enumerate(grp, start=1):
        persons.append((pid, int(rng.integers(1940, 1990)), 45880669 if pid % 2 else 45878463,
                        8527, 0))
        obs.append((pid, "2010-01-01", "2022-12-31"))
        # 실제 EHR 에서는 누구나 진단 기록이 있다. 결과 진단만 넣으면 has_ehr 코호트가
        # 결과로 정의되어(collider) 스모크가 실제 파이프라인과 다른 것을 재게 된다.
        cond.append((pid, FILLER, "2012-06-01"))
        # 동반질환. 다섯 열이 전부 0 이면 설계행렬이 특이해져 Firth 적합이 전부 실패하므로,
        # census 를 All of Us 밖에서 끝까지 돌리려면 실제로 환자가 있어야 한다. 유병률은
        # 임의이지만 서로 다르게 두어 상수 열이 되지 않게 한다.
        for _cm, _pr in ((9201, .08), (9202, .18), (9203, .06), (9204, .04), (9205, .35)):
            if rng.random() < _pr:
                cond.append((pid, _cm, "2013-03-01"))
        base = pd.Timestamp("2015-01-01") + pd.Timedelta(days=int(rng.integers(0, 500)))
        def add(cid, start, days=30):
            dex.append((pid, cid, str(start.date()),
                        str((start + pd.Timedelta(days=days)).date()), days, 4132161))
        if g == "both_overlap":
            add(A_DRUG, base); add(B_DRUG, base + pd.Timedelta(days=5))
        elif g == "both_apart":
            add(A_DRUG, base); add(B_DRUG, base + pd.Timedelta(days=400))
        elif g == "a_only":
            add(A_DRUG, base)
        else:
            add(B_DRUG, base)
        if rng.random() < .3:                                   # 경쟁 약물, 무작위
            add(C_DRUG, base + pd.Timedelta(days=int(rng.integers(-200, 200))))
            # 같은 성분의 국소 조제. 경로 concept 을 미상(0)으로 두어 이름 정규식이
            # 단독으로 판정하게 한다 -- 경로 필터가 켜지면 이 행만 사라져야 한다.
            dex.append((pid, C_TOPICAL, str(base.date()),
                        str((base + pd.Timedelta(days=30)).date()), 30, 0))
        lp = -2.0 + (LOR if g == "both_overlap" else 0.0)
        if rng.random() < 1 / (1 + np.exp(-lp)):
            when = base + pd.Timedelta(days=int(rng.integers(20, 300)))
            cond.append((pid, COND, str(when.date())))
            meas.append((pid, MEAS, str(when.date()), 520.0))
    cur.executemany("INSERT INTO person VALUES (?,?,?,?,?)", persons)
    cur.executemany("INSERT INTO observation_period VALUES (?,?,?)", obs)
    cur.executemany("INSERT INTO drug_exposure VALUES (?,?,?,?,?,?)", dex)
    cur.executemany("INSERT INTO condition_occurrence VALUES (?,?,?)", cond)
    cur.executemany("INSERT INTO measurement VALUES (?,?,?,?)", meas)
    con.commit()
    con.close()
    return dict(n=N, lor=LOR, a=A_ID, b=B_ID, c=C_ID, cond=COND, path=path,
                a_name="benzonatate", b_name="losartan",
                c_topical=C_TOPICAL, filler=FILLER,
                n_overlap=int((grp == "both_overlap").sum()),
                n_apart=int((grp == "both_apart").sum()))


def smoke() -> int:
    """합성 OMOP 에서 실제 Backend + 실제 SQL 로 전 과정을 돌린다."""
    ok = True

    def chk(name, cond, extra=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  {extra}" if extra else ""))

    tmp = Path(tempfile.mkdtemp()) / "omop.sqlite"
    truth = build_synthetic_omop(str(tmp))
    print(f"합성 OMOP: 사람 {truth['n']:,} · 겹침 {truth['n_overlap']:,} · "
          f"겹치지 않음 {truth['n_apart']:,} · 심어둔 log OR {truth['lor']}\n")

    os.environ.update(DDI_SITE="vumc", DDI_SQL_DIALECT="sqlite",
                      DDI_CDR="main", DDI_DB_URL=str(tmp),
                      DDI_CACHE_DIR=str(tmp.parent / "cache"))
    for m in [k for k in sys.modules if k.startswith("aou_analysis")]:
        del sys.modules[m]
    import aou_analysis as A

    be = A.Backend()
    chk("Backend 가 AoU 밖에서 만들어짐", be.cdr == "main")

    # --- 실제 SQL 로 실제 자료를 읽는다
    d = be.demographics()
    chk("demographics", len(d) == truth["n"], f"{len(d):,}행")
    o = be.observation_periods()
    chk("observation_periods", len(o) == truth["n"], f"{len(o):,}행")
    e = be.has_ehr()
    chk("has_ehr = 전원 (약물 ∩ 진단)", len(e) == truth["n"], f"{len(e):,}명")
    b = be.drug_burden()
    chk("drug_burden", len(b) > 0, f"{len(b):,}명")

    iv = be.exposure_intervals_batch([truth["a"], truth["b"]])
    chk("exposure_intervals_batch (DATE_ADD 방언 포함)", len(iv) > 0, f"{len(iv):,}행")
    chk("  ingredient_id 로 라벨됨", set(iv.ingredient_id) == {truth["a"], truth["b"]})
    chk("  end_date 가 채워짐", iv.end_date.notna().all())

    # --- 경로 필터를 실제 SQL 로 태운다 (_regex_match 의 부정 매치)
    #
    # 이 갈래는 --route-policy systemic(기본값)에서 주 노출 질의에 붙는데, 예전 smoke 는 필터
    # 없는 판만 불렀고 sql-audit 은 None 을 넘기고 있었다. 그래서 aou_routes 의
    # REGEXP_CONTAINS 가 두 검사를 모두 통과해 VUMC 까지 갔다. drug_c 는 경구 정제와 국소
    # 크림 두 조제를 갖고, 크림의 route concept 은 미상이라 제품명 정규식만이 판정할 수 있다.
    import aou_routes as _AR
    c_all = be.exposure_intervals_batch([truth["c"]])
    c_sys = be.exposure_intervals_batch([truth["c"]], _AR.sql_filter([]))
    chk("경로 필터 없이는 국소 조제가 들어옴", len(c_all) > 0, f"{len(c_all):,}행")
    chk("  경로 필터가 국소 조제를 제거", 0 < len(c_sys) < len(c_all),
        f"{len(c_all):,} -> {len(c_sys):,}행")

    # --- 축 해소 질의를 실제로 실행한다
    #
    # VUMC 가 처음 친 명령이 이것이었고 UNNEST 에서 막혔다. 그때 smoke 는 axis_concepts.json
    # 의 "존재"만 확인하고 있어서 통과했다 -- 산출물은 보고 그것을 만드는 질의는 보지 않았다.
    import aou_axis_discover as _AX
    ax = be.q(_AX.sql_condition_concepts(be.cdr))
    got = {(int(r.concept_id), r.axis) for r in ax.itertuples()}
    chk("축 해소 질의가 실제로 실행됨", len(got) > 0, f"(개념,축) {len(got)}쌍")
    chk("  다축 소속 유지 (출혈성 위궤양 -> bleeding + gi_irritation)",
        {(9101, "bleeding"), (9101, "gi_irritation")} <= got)
    chk("  낱말 경계 \\b 가 동작 (coma -> CNS_depression)", (9102, "CNS_depression") in got)
    chk("  비표준 개념은 제외됨", not any(c == 9103 for c, _ in got))
    chk("  어느 축에도 안 걸리는 개념은 제외됨", not any(c == truth["filler"] for c, _ in got))

    cd = be.condition_dates([truth["cond"]])   # 결과 concept 만 (채움 진단 제외)
    chk("condition_dates", 0 < len(cd) < truth["n"], f"{len(cd):,}행 (채움 진단과 분리)")
    md = be.measurement_dates([4001], ">", 500.0)
    chk("measurement_dates", len(md) > 0, f"{len(md):,}행")
    dc = be.descendants([truth["a"], truth["b"]])
    chk("descendants", len(dc) >= 4, f"{len(dc)}행")
    cc = be.competing_counts([1003])
    chk("competing_counts", len(cc) > 0, f"{len(cc):,}명")

    # --- 프레임을 만들어 심어둔 대비를 되찾는다
    iv["start_date"] = pd.to_datetime(iv.start_date)
    iv["end_date"] = pd.to_datetime(iv.end_date)
    obs = o.set_index("person_id")
    ex = {k: v for k, v in iv.groupby("ingredient_id")}
    fa, fb = ex[truth["a"]], ex[truth["b"]]
    pa = fa.groupby("person_id").start_date.min()
    pb = fb.groupby("person_id").start_date.min()
    idx = pd.Index(sorted(set(pa.index) | set(pb.index)), name="person_id")
    ov = []
    for pid in idx:
        ia = fa[fa.person_id == pid]; ib = fb[fb.person_id == pid]
        hit = any((s1 <= e2) and (s2 <= e1)
                  for s1, e1 in zip(ia.start_date, ia.end_date)
                  for s2, e2 in zip(ib.start_date, ib.end_date))
        ov.append(hit)
    frame = pd.DataFrame({"A": idx.isin(pa.index).astype(float),
                          "B": idx.isin(pb.index).astype(float),
                          "AB": np.array(ov, float)}, index=idx)
    # condition_dates 는 (person_id, dt) 를 돌려준다. 컬럼명을 추측하면 사람 id 를 행
    # 번호와 맞춰 버리는 일이 생긴다 -- 첫 판에서 정확히 그래서 log OR 이 0 으로 나왔다.
    assert list(cd.columns) == ["person_id", "dt"], f"예상 밖 컬럼 {list(cd.columns)}"
    ev_pid = set(cd.person_id.astype(int))
    frame["event"] = frame.index.isin(ev_pid).astype(float)
    n_ab = int(frame.AB.sum())
    chk("겹침 판정이 심어둔 수와 일치", abs(n_ab - truth["n_overlap"]) <= 2,
        f"{n_ab} vs {truth['n_overlap']}")

    # 능동 대조군 대비: 둘 다 쓴 사람 안에서 겹친 사람 대 아닌 사람
    both = frame[(frame.A > 0) & (frame.B > 0)]
    p1 = both.loc[both.AB > 0, "event"].mean()
    p0 = both.loc[both.AB == 0, "event"].mean()
    lor = float(np.log((p1 / (1 - p1)) / (p0 / (1 - p0))))
    chk("심어둔 log OR 회복 (조 추정)", abs(lor - truth["lor"]) < 0.35,
        f"{lor:.3f} vs {truth['lor']}")

    # --- Firth 가 같은 답을 준다
    X = np.column_stack([np.ones(len(both)), both.A, both.B, both.AB])
    Xk = X[:, [0, 3]]
    from firth import firth_logit
    f = firth_logit(Xk, both.event.to_numpy(float), 1, ci=False)
    chk("Firth 도 같은 답", abs(f["beta"] - truth["lor"]) < 0.35, f"{f['beta']:.3f}")
    chk("Firth 수렴", f["converged"])

    # --- 캐시가 사이트별로 분리되는지
    chk("캐시 디렉터리가 사이트별", str(A._CACHE_DIR).startswith(str(tmp.parent)))

    # --- 표준 OMOP 성별 컬럼을 쓰는가 (AoU 전용 컬럼이 아니라)
    import re as _re
    sq = []
    _q = be.q
    be.q = lambda x: (sq.append(x), _q(x))[1]
    be.demographics()
    be.q = _q
    chk("성별 컬럼 = 표준 OMOP gender_concept_id",
        "gender_concept_id" in sq[0] and "sex_at_birth" not in sq[0],
        _re.search(r"p\.(\w+_concept_id)(?=\s*$|\s)", sq[0]).group(1)
        if _re.search(r"p\.(\w+_concept_id)", sq[0]) else "?")

    # --- 축 정의가 없으면 AoU 밖에서는 하드 에러여야 한다
    axj = HOME / "results" / "aou" / "axis_concepts.json"
    moved = None
    if axj.exists():
        moved = axj.with_suffix(".json.smoketmp")
        axj.rename(moved)
    try:
        src = (HOME / "scripts" / "aou_analysis.py").read_text()
        has_guard = ('if _SITE != "aou":' in src and "이름 기반 시드로 대체하면" in src)
        chk("축 정의 부재 시 AoU 밖에서는 하드 에러", has_guard,
            "이름 시드 대체는 결과 정의를 바꾸므로 경고가 아니라 중단이어야 함")
    finally:
        if moved:
            moved.rename(axj)

    # --- 방언 변환이 옮길 수 없는 것을 거부하는가
    try:
        be._translate("SELECT ARRAY_AGG(x) FROM t")
        chk("옮길 수 없는 구문을 거부", False, "ARRAY_AGG 가 통과했습니다")
    except RuntimeError:
        chk("옮길 수 없는 구문을 거부", True, "ARRAY_AGG -> RuntimeError")
    chk("INTERSECT DISTINCT 는 재작성",
        "DISTINCT" not in be._translate("SELECT 1 INTERSECT DISTINCT SELECT 2"))

    # --- 후보 목록이 결정적으로 재생산되는가 (두 번 만들어 같은지)
    import hashlib
    h = []
    for _ in range(2):
        d_ = build_candidates(Path(tempfile.mkdtemp()) / "c.csv")
        h.append(hashlib.sha256(
            d_[["drug_a", "drug_b", "axis"]].to_csv(index=False).encode()).hexdigest()[:16])
    chk("후보 1,066쌍이 결정적", h[0] == h[1] and len(d_) == 1066, f"{len(d_)}행 · {h[0]}")

    # --- 참가자 자료가 후보 파일에 섞이지 않았는가
    chk("후보 파일에 참가자 카운트 없음",
        not ({"n_coexposed", "events_coexposed", "n_person", "n_both_ever"} & set(d_.columns)),
        f"열 {len(d_.columns)}개")

    # ---------------------------------------------------------------- 5단계를 끝까지
    #
    # 위 검사들은 Backend 의 메서드를 하나씩 부른다. 그것으로는 main() 이 그 결과들을 엮어
    # 실제로 완주하는지 알 수 없고, 그 구간이 All of Us 밖에서 돌아간 적은 한 번도 없었다.
    # 여기서 --census 를 합성 CDR 에 통째로 돌린다. 0.7초면 끝나므로 안 넣을 이유가 없다.
    # A.AOU 를 임시 디렉터리로 돌려, 사이트에 이미 있는 axis_concepts.json 과 산출물을
    # 건드리지 않는다.
    import json as _json
    work = tmp.parent / "census"
    work.mkdir(exist_ok=True)
    _old_aou = A.AOU
    try:
        A.AOU = work
        (work / "axis_concepts.json").write_text(_json.dumps({
            "cdr": "main", "min_events": 85, "dropped": {},
            "qtc": {"concept_ids": [4001], "threshold_ms": 500.0, "operator": ">",
                    "plausible_lo": 200, "plausible_hi": 700,
                    "plausible_median_ms": [300, 600], "loinc_codes": ["76634-5"]},
            "labs": {}, "condition": {"arrhythmia": [truth["cond"]]}, "summary": []}))
        cand = work / "cand.csv"
        cand.write_text("candidate_id,drug_a,drug_b,axis,emergence,model_score,scenario\n"
                        f"V00001,{truth['a_name']},{truth['b_name']},arrhythmia,"
                        "emergent,0.9,VUMC\n")
        argv = sys.argv
        sys.argv = ["aou_analysis.py", "--census", "--scenario", "VUMC",
                    "--candidates", str(cand), "--emergence", "as-is"]
        try:
            rc = A.main()
        except SystemExit as e:
            rc = e.code or 0
        finally:
            sys.argv = argv
        out = work / "census_VUMC_p17.csv"
        # main() 은 성공하면 아무것도 반환하지 않는다. 0 만 성공으로 보면 언제나 실패한다.
        chk("--census 가 All of Us 밖에서 완주", rc in (0, None) and out.exists(),
            f"종료코드 {rc!r}")
        if out.exists():
            cen = pd.read_csv(out)
            chk("  census 행이 후보 수와 일치", len(cen) == 1, f"{len(cen)}행")
            r0 = cen.iloc[0]
            # 돌았다는 것만이 아니라 맞게 돌았는지 본다: 동시노출 인원이 심어둔 겹침 수와
            # 같아야 한다. 질의 -> 프레임 -> 구간 겹침 판정까지 전 구간이 걸린 단언이다.
            chk("  동시노출 인원 = 심어둔 겹침 수",
                int(r0.n_coexposed) == truth["n_overlap"],
                f"{int(r0.n_coexposed):,} vs {truth['n_overlap']:,}")
            chk("  비동시 칸이 기준군으로 분리됨",
                int(r0.n_both_seq) > 0 and int(r0.ev_both_seq) == 0,
                f"비동시 {int(r0.n_both_seq):,}명 · 사건 {int(r0.ev_both_seq)}")
            chk("  EPV 게이트 판정이 기록됨", bool(r0.clears_gate))
    finally:
        A.AOU = _old_aou

    print("\n" + ("스모크 전부 통과 — VUMC 에서 돌 준비가 됨" if ok else "!! 실패 항목 있음"))
    return 0 if ok else 1


# ============================================================================ preflight
REQUIRED_FILES = [
    ("optimuskg/derived/sider_drug_axis_canon.parquet", "SIDER 단일약물 프로필 (emergent 판정)"),
    ("results/aou_sweep/pool.csv", "후보 풀 (1,066쌍 재생산의 원본)"),
    ("results/aou_sweep/excluded_pairs.csv", "제외 목록"),
    ("results/aou_sweep/emergence_relabel.csv", "emergence 재라벨"),
    ("scripts/washout.py", "성분별 반감기"),
    ("scripts/aou_axis_defs.py", "16개 축의 포함/배제 규칙"),
]
OMOP_COLS = {
    "person": ["person_id", "year_of_birth", "race_concept_id"],
    "observation_period": ["person_id", "observation_period_start_date",
                           "observation_period_end_date"],
    "drug_exposure": ["person_id", "drug_concept_id", "drug_exposure_start_date",
                      "drug_exposure_end_date", "days_supply", "route_concept_id"],
    "condition_occurrence": ["person_id", "condition_concept_id", "condition_start_date"],
    "measurement": ["person_id", "measurement_concept_id", "measurement_date",
                    "value_as_number"],
    "death": ["person_id", "death_date"],
    "concept": ["concept_id", "concept_name", "domain_id", "vocabulary_id",
                "concept_class_id", "standard_concept"],
    "concept_ancestor": ["ancestor_concept_id", "descendant_concept_id",
                         "min_levels_of_separation"],
    "concept_relationship": ["concept_id_1", "concept_id_2", "relationship_id"],
}


def preflight() -> int:
    """자료를 건드리기 전에 이 사이트에서 실행이 성립하는지 전부 검사한다.

    비싼 질의를 하나도 돌리지 않는다. 검사하는 것은 환경, 파일, 스키마, 그리고 축 정의의
    존재다. 마지막 항목이 가장 중요하다 -- axis_concepts.json 이 없으면 aou_analysis 는
    이름 기반 시드로 대체되고, 그 이름 37개 중 13개는 CDR 에 없으며 빗나가도 예외가 나지
    않는다. 경고 한 줄로는 수백 줄 로그 속에서 놓치기 쉬우므로 여기서 막는다.
    """
    ok, warn = True, 0

    def chk(name, cond, extra="", fatal=True):
        nonlocal ok, warn
        if cond:
            print(f"  [PASS] {name}" + (f"  {extra}" if extra else ""))
        elif fatal:
            ok = False
            print(f"  [FAIL] {name}" + (f"  {extra}" if extra else ""))
        else:
            warn += 1
            print(f"  [WARN] {name}" + (f"  {extra}" if extra else ""))

    print("=" * 78)
    print(" VUMC 재현 preflight -- 자료 접근 없이 검사할 수 있는 전부")
    print("=" * 78)

    print("\n[1] 환경")
    site = os.environ.get("DDI_SITE", "aou")
    dia = os.environ.get("DDI_SQL_DIALECT", "bigquery" if site == "aou" else "ansi")
    cdr = os.environ.get("DDI_CDR") or os.environ.get("WORKSPACE_CDR")
    chk("DDI_SITE 가 설정됨", site != "aou", f"DDI_SITE={site}"
        + ("  <- aou 로 두면 AoU 경로로 돕니다" if site == "aou" else ""), fatal=False)
    chk("DDI_SQL_DIALECT 이 유효", dia in ("bigquery", "ansi", "sqlite", "spark"), f"{dia}")
    chk("CDR 스키마가 설정됨", bool(cdr), f"{cdr or '미설정'}")
    # bigquery 는 pandas_gbq 로, spark 는 이미 있는 SparkSession 으로 나가므로 접속 문자열이
    # 없다. VUMC 가 spark 를 쓰는 이유가 바로 접속 문자열을 발급받을 수 없어서이므로, 여기서
    # DDI_DB_URL 을 요구하면 그 사이트는 2단계에서 영영 통과하지 못한다.
    chk("DDI_DB_URL 이 설정됨 (bigquery/spark 는 불필요)",
        bool(os.environ.get("DDI_DB_URL")) or dia in ("bigquery", "spark"),
        "SQLAlchemy 접속 문자열")
    chk("DDI_CACHE_DIR 이 사이트별로 분리됨", bool(os.environ.get("DDI_CACHE_DIR")),
        os.environ.get("DDI_CACHE_DIR", "미설정 -- AoU 캐시와 섞일 수 있음"), fatal=False)
    print(f"  성별 컬럼: {os.environ.get('DDI_SEX_COLUMN', 'gender_concept_id' if site != 'aou' else 'sex_at_birth_concept_id')}"
          "   (AoU 는 sex_at_birth, 표준 OMOP 은 gender)")

    print("\n[2] 파이썬 의존성")
    for m in ("numpy", "pandas", "scipy", "pyarrow"):
        try:
            __import__(m); chk(m, True)
        except ImportError:
            chk(m, False, "pip install 필요")
    if dia == "ansi":
        try:
            __import__("sqlalchemy"); chk("sqlalchemy", True)
        except ImportError:
            chk("sqlalchemy", False, "ansi 방언에 필요")

    print("\n[3] 함께 와야 하는 파일")
    for rel, why in REQUIRED_FILES:
        f = HOME / rel
        chk(rel, f.exists(), f"{why}" + ("" if f.exists() else "  -- 없음"))

    print("\n[4] 축 정의 -- 가장 중요")
    axj = HOME / "results" / "aou" / "axis_concepts.json"
    if axj.exists():
        import json
        try:
            a = json.loads(axj.read_text())
            chk("axis_concepts.json 존재", True, f"CDR={a.get('cdr')}")
            same = str(a.get("cdr")) == str(cdr)
            chk("이 사이트의 CDR 로 만들어짐", same,
                f"파일 {a.get('cdr')} vs 현재 {cdr}"
                + ("" if same else "  -- 다른 어휘로 동결된 것입니다. 다시 만드세요."))
        except Exception as e:                                           # noqa: BLE001
            chk("axis_concepts.json 파싱", False, f"{type(e).__name__}")
    else:
        # STEP 4 에서 만드는 파일인데 preflight 는 STEP 2 다. 새로 받은 저장소에서는 아직 없는
        # 것이 정상이므로 여기서 치명 실패로 잡으면, 순서대로 따라온 사람이 2단계에서 막히고
        # 무엇이 잘못됐는지 찾게 된다. 실제 안전장치는 aou_analysis 쪽에 있다 -- 이 파일이
        # 없으면 AoU 밖에서는 SystemExit 로 멈춘다. 그러니 여기서는 경고면 충분하다.
        chk("axis_concepts.json 존재", False,
            "아직 없습니다 -- STEP 4 의 `python scripts/aou_axis_discover.py --build` 가 "
            "만듭니다. STEP 5 전에 반드시 있어야 하고, 없으면 aou_analysis 가 (경고가 아니라) "
            "중단합니다", fatal=False)

    print("\n[5] 후보 목록")
    cand = CAND_OUT
    if cand.exists():
        d = pd.read_csv(cand)
        chk("후보 파일 존재", True, f"{len(d):,}행")
        chk("1,066쌍", len(d) == 1066, f"{len(d)}")
        chk("전부 emergent", set(d.emergence.astype(str)) == {"emergent"})
        chk("(쌍, 축) 중복 없음", not d.duplicated(["drug_a", "drug_b", "axis"]).any())
        chk("참가자 카운트 열 없음",
            not ({"n_coexposed", "events_coexposed", "n_person"} & set(d.columns)))
    else:
        chk("후보 파일 존재", False, "`--build-candidates` 를 먼저 돌리세요")

    print("\n[6] SQL 이 이 방언으로 옮겨지는가")
    try:
        rc = sql_audit(dia if dia != "bigquery" else "ansi")
        chk("모든 질의 변환 가능", rc == 0)
    except Exception as e:                                               # noqa: BLE001
        chk("모든 질의 변환 가능", False, f"{type(e).__name__}: {e}")

    print("\n[7] OMOP 스키마 -- 이 표와 컬럼이 있어야 합니다")
    print("     (접속이 되면 실제로 확인하고, 아니면 목록만 출력합니다)")
    reachable = False
    if cdr and (os.environ.get("DDI_DB_URL") or dia in ("bigquery", "spark")):
        try:
            for m in [k for k in sys.modules if k.startswith("aou_analysis")]:
                del sys.modules[m]
            import aou_analysis as A
            be = A.Backend()
            be.q(f"SELECT 1 AS x FROM `{be.cdr}.person` LIMIT 1")
            reachable = True
        # SystemExit 을 함께 잡아야 한다. Backend 는 설정이 모자라면 SystemExit 을 던지는데
        # (spark 인데 pyspark 가 없는 경우 등) 그것은 BaseException 이라 `except Exception` 을
        # 그냥 통과해 preflight 자체를 죽인다. 여기서 접속은 부가 확인일 뿐이고, 못 하면
        # 표·컬럼 목록을 출력하는 쪽으로 내려가면 된다 -- 검사기가 죽을 일이 아니다.
        except (Exception, SystemExit) as e:                             # noqa: BLE001
            chk("데이터베이스 접속", False,
                f"{type(e).__name__}: {str(e)[:90]}", fatal=False)
    if reachable:
        for t, cs in OMOP_COLS.items():
            try:
                be.q(f"SELECT {', '.join(cs)} FROM `{be.cdr}.{t}` LIMIT 1")
                chk(f"{t} ({len(cs)}개 컬럼)", True)
            except Exception as e:                                       # noqa: BLE001
                chk(f"{t}", False, str(e)[:100])
        sx = os.environ.get("DDI_SEX_COLUMN",
                            "gender_concept_id" if site != "aou" else "sex_at_birth_concept_id")
        try:
            be.q(f"SELECT {sx} FROM `{be.cdr}.person` LIMIT 1")
            chk(f"person.{sx}", True)
        except Exception as e:                                           # noqa: BLE001
            chk(f"person.{sx}", False, "DDI_SEX_COLUMN 으로 이 사이트의 컬럼명을 지정하세요")
    else:
        for t, cs in OMOP_COLS.items():
            print(f"     {t:<22} {', '.join(cs)}")

    print("\n" + "=" * 78)
    if ok:
        print(f" preflight 통과" + (f" (경고 {warn}건)" if warn else ""))
        print(" 다음: --smoke 로 합성 OMOP 검증 -> --census -> --run")
    else:
        print(" !! 실패 항목이 있습니다. 위를 해결하기 전에는 실행하지 마세요.")
    print("=" * 78)
    return 0 if ok else 1


# ============================================================================ 실행 안내
def print_run() -> int:
    cand = CAND_OUT
    print(f"""
VUMC replication -- how to run it
{'=' * 78}

WHAT THIS IS. The identical analysis that produced the All of Us result, pointed at a
different OMOP instance. Nothing in the statistics is site-aware: the cohort definition,
exposure windows, outcome definitions, covariates, estimator and verdict rule are the same
code. A replication that ran different code would not be a replication.

WHAT TRAVELS. Drug names and axes only -- no participant data.

    {cand.relative_to(HOME)}                 the 1,066 submitted pairs
    scripts/                                          analysis code
    optimuskg/derived/sider_drug_axis_canon.parquet   SIDER single-drug profile
    results/aou_sweep/pool.csv                        source for regenerating the 1,066
    results/aou_sweep/excluded_pairs.csv              exclusion list
    results/aou_sweep/emergence_relabel.csv           emergence relabel

STEP 1 -- environment. Only the OMOP schema and the connection are site-specific.

  VUMC reads OMOP through Databricks, and site policy blocks the access-token issuance that a
  SQLAlchemy DDI_DB_URL needs. Use the spark dialect: queries then go out through spark.sql on
  the session the notebook or cluster already has, and no DDI_DB_URL is required.

    export DDI_SITE=vumc
    export DDI_SQL_DIALECT=spark       # Databricks / EMR -- goes through spark.sql
    export DDI_CDR=<OMOP schema name>
    export DDI_CACHE_DIR=$HOME/vumc_cache

  For a site that CAN hand out a connection string, use ansi instead and add DDI_DB_URL:

    export DDI_SQL_DIALECT=ansi        # Postgres / Snowflake / anything SQLAlchemy reaches
    export DDI_DB_URL=<SQLAlchemy connection string>

  Do NOT run Spark under DDI_SQL_DIALECT=ansi. It is not a near-enough approximation: Spark has
  no `~` regex operator, so ansi would fail outright -- and if it did not, Postgres spells the
  word boundary `\\y` where Spark spells it `\\b`, and two axis include-patterns use it. The
  wrong dialect there changes the case definitions of CNS_depression and myotoxicity quietly
  rather than loudly, which is the one failure mode this module exists to prevent.

  If person.gender_concept_id is not the right column at your site, set DDI_SEX_COLUMN.
  All of Us uses sex_at_birth_concept_id, which is an AoU extension; standard OMOP has
  gender_concept_id, and that is the default away from AoU. The two are different
  constructs and the difference belongs in the write-up.

STEP 2 -- verify the handoff, then preflight. Neither touches data.

    python scripts/vumc_replicate.py --verify-handoff
    python scripts/vumc_replicate.py --preflight

  --verify-handoff asserts that this checkout will run the same thing All of Us ran: the
  1,066 rows re-derive from the committed pool and correction tables and match the submitted
  file, the corrections are idempotent so --emergence as-is is safe on an already-corrected
  file, the parameter count is 17 and the gate 5 x 17 = 85, the Bonferroni denominator is
  computed from the tests THIS site fits, the run command carries its flags rather than
  inheriting defaults, no site branch reaches the design matrix or the estimator, and no code
  applies an ascertainment buffer, and -- added after the first VUMC attempt -- that every
  option and value printed in THIS document is actually accepted by aou_analysis's parser.
  That last one is the check that was missing: the earlier version confirmed `--scenario VUMC`
  had been WRITTEN here, never that the code accepted it, and it did not. 29 assertions; it
  exits non-zero if any fails, and a failure means this checkout differs from the one that
  produced the All of Us result. Do not run the analysis until it is clean.

  --preflight then checks environment, files, schema and, most importantly, that the axis
  definitions exist.

STEP 3 -- smoke. Builds a synthetic OMOP database in sqlite, runs the real Backend against
it end to end and recovers a planted interaction. Proves the port before touching real data.
It now also executes the axis-resolution query and the systemic-route filter for real, because
those were the two queries that reached VUMC unported: the old smoke checked that
axis_concepts.json EXISTED rather than that the query producing it could run.

    python scripts/vumc_replicate.py --smoke

STEP 4 -- freeze the axis definitions against YOUR vocabulary. This is not optional.

    python scripts/aou_axis_discover.py --build

  Without it the analysis would fall back to exact concept-NAME seeds. 13 of those 37 names
  do not exist in the All of Us CDR, a miss raises nothing, and the axis simply yields no
  events. Away from All of Us the code refuses to start rather than warn.

STEP 5 -- power census. No fitting, so it is cheap, and it tells you how many pairs your
gate leaves before any expensive work.

    python scripts/aou_analysis.py --census --scenario VUMC \\
        --candidates {cand.relative_to(HOME)} --emergence as-is

STEP 6 -- the run.

    python scripts/aou_analysis.py --run --scenario VUMC \\
        --candidates {cand.relative_to(HOME)} --emergence as-is \\
        --n-params 17 --ci-screen 0

  Both flags are written out rather than left to their defaults. --n-params 17 is already the
  default, but it is the covariate ladder and the EPV gate (5 x 17 = 85 events), so a
  replication should state it instead of inheriting it -- if the default ever moves, this site
  would diverge silently. --ci-screen 0 turns OFF the profile likelihood intervals during the
  run; it changes no estimate and no verdict, because the rule is OR > 1 with a Bonferroni p
  and both come from the penalised likelihood ratio, but each interval costs about 120
  constrained refits. Measured on All of Us: the same 1,066 rows took roughly 20 minutes
  without intervals and had not finished after six hours with them. Intervals for the reported
  hits are computed afterwards by scripts/aou_ci.py, which is how All of Us produced them.

{'=' * 78}
ON THE DENOMINATOR. The Bonferroni denominator is the number of tests VUMC actually fits,
not the 58 from All of Us. Different cohorts leave different pairs above the gate, and that
is what an honest replication looks like. Testing only the 20 pairs that confirmed in All of
Us would be confirmation bias, so all 1,066 are submitted.

WHAT WILL LEGITIMATELY DIFFER. Vocabulary version, and therefore which concepts each axis
resolves to. Sex construct (sex at birth vs gender). Care setting and documentation
practice. Which pairs clear the power gate. None of these is a defect; all belong in the
write-up.

WHAT MUST NOT DIFFER. The exposure window rule, the washout, the active comparator, the 17
parameters, Firth with profile intervals, the EPV gate, and the verdict rule. Note that
there is NO ascertainment buffer: BUFFER_DAYS exists in aou_analysis.py and is written into
the candidate CSV, but no code reads it. The exposure interval is dispensing start to
dispensing end plus washout, and the event window is [tau, end of observation]. All of Us
ran without a buffer, so this site must too. If any of these needs to change at your site, say so rather than changing it -- the
comparison stops being a replication.
{'=' * 78}
""")
    return 0


# ============================================================================ 동등성 검사
def verify_handoff() -> int:
    """VUMC 가 All of Us 와 같은 것을 돌게 되어 있는지를 기계로 확인한다. 자료 접근 없음.

    사람이 읽어서 확인한 것은 다음에 누가 무엇을 바꾸면 조용히 무너진다. 재현의 전제 --
    같은 행, 같은 모수, 같은 분모, 사이트 분기 없는 통계 경로 -- 를 단언으로 박아 둔다.
    한 항목이라도 실패하면 종료 코드 1 이며, 그 상태로 VUMC 를 돌려서는 안 된다.
    """
    import ast
    import io
    import contextlib
    sys.path.insert(0, str(HOME / "scripts"))
    import aou_analysis as A
    from aou_relabel_emergence import apply_corrections

    ok = []

    def chk(label, cond, detail=""):
        ok.append(bool(cond))
        print(f"  [{'PASS' if cond else 'FAIL'}] {label}{'   ' + detail if detail else ''}")

    K = ["drug_a", "drug_b", "axis"]
    print("=" * 88)
    print(" AoU <-> VUMC 동등성 검사")
    print("=" * 88)

    # ---------------------------------------------------------------- 1. 행
    print("\n[1] 제출 행이 All of Us 가 적합한 그 행인가")
    with contextlib.redirect_stdout(io.StringIO()):
        derived = apply_corrections(pd.read_csv(HOME / "results" / "aou_sweep" / "pool.csv"))
    derived = derived[derived.emergence.astype(str) == "emergent"]
    hand = pd.read_csv(CAND_OUT)
    a_, b_ = {tuple(x) for x in derived[K].values}, {tuple(x) for x in hand[K].values}
    chk("제출 파일이 1,066행", len(hand) == 1066, f"{len(hand)}행")
    chk("파이프라인 재유도와 (쌍,축) 집합 동일", a_ == b_,
        f"교집합 {len(a_ & b_)} · 한쪽만 {len(a_ ^ b_)}")
    m = derived[K + ["model_score"]].merge(hand[K + ["model_score"]], on=K, suffixes=("_d", "_h"))
    chk("model_score 동일", bool((m.model_score_d.round(9) == m.model_score_h.round(9)).all()),
        f"{int((m.model_score_d.round(9) == m.model_score_h.round(9)).sum())}/{len(m)}")
    with contextlib.redirect_stdout(io.StringIO()):
        again = apply_corrections(hand.copy())
    again = again[again.emergence.astype(str) == "emergent"]
    chk("보정 재적용이 멱등 (--emergence as-is 로 같은 행이 남는다)",
        {tuple(x) for x in again[K].values} == b_, f"{len(again)}행")
    chk("제출 파일에 참가자 카운트 열 없음",
        not [c for c in hand.columns if c.startswith(("n_", "ev_", "events"))], str(list(hand.columns)))

    # ---------------------------------------------------------------- 2. 모수와 게이트
    print("\n[2] 모수·게이트·판정 규칙")
    chk("N_PARAMS 기본값 17", A.N_PARAMS == 17, str(A.N_PARAMS))
    chk("전체 코호트 설계폭 17", A.design_width() == 17, str(A.design_width()))
    chk("EPV 게이트 = 5 x 17 = 85", A.MIN_EVENTS == 85 and A.EPV_MIN == 5,
        f"MIN_EVENTS={A.MIN_EVENTS}, EPV_MIN={A.EPV_MIN}")
    chk("판정 유의수준 0.05", A.ALPHA == 0.05, str(A.ALPHA))
    rep = __import__("inspect").getsource(A.report)
    chk("Bonferroni 분모 = 그 사이트가 적합한 검정 수",
        'tested = res[res.status == "ok"]' in rep and "m = len(tested)" in rep)
    chk("Bonferroni 가 status=ok 행에만 적용", "bonferroni(tested[_use], max(m, 1))" in rep)
    main_src = __import__("inspect").getsource(A.main)
    chk("음성대조는 분모에서 제외된 뒤 report 로 간다",
        "report(res[~res.is_control.fillna(False)]" in main_src)

    # ---------------------------------------------------------------- 3. 실행 명령
    print("\n[3] VUMC 가 실제로 칠 명령")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        print_run()
    run_txt = buf.getvalue()
    runline = [l for l in run_txt.splitlines() if "--run" in l and "aou_analysis" in l]
    chk("--run 명령이 인계문에 있음", bool(runline), runline[0].strip() if runline else "없음")
    for flag in ("--n-params 17", "--ci-screen 0", "--emergence as-is",
                 "vumc_candidates_1066.csv"):
        chk(f"명령에 {flag}", flag in run_txt)

    # ------------------------------------------------------------ 3b. 명령이 파서에 통과하는가
    #
    # WHY THIS EXISTS. The checks above compare the handoff text with the handoff text: they
    # confirm that `--scenario VUMC` was WRITTEN, never that aou_analysis ACCEPTS it. It did not --
    # "VUMC" was missing from the argparse choices, and VUMC hit `invalid choice: 'VUMC'` on the
    # first command they typed while this section still printed 26/26. A document verified against
    # itself is not verified. So: pull every aou_analysis command out of the handoff, and hold each
    # flag and value against the parser's real specification.
    #
    # Read statically with ast rather than by importing main() -- the parser is built inside main()
    # and building it for real would mean running the analysis.
    spec, main_fn = {}, None
    for _n in ast.walk(ast.parse((HOME / "scripts" / "aou_analysis.py").read_text())):
        if isinstance(_n, ast.FunctionDef) and _n.name == "main":
            main_fn = _n
    for _n in ast.walk(main_fn) if main_fn else []:
        if not (isinstance(_n, ast.Call) and isinstance(_n.func, ast.Attribute)
                and _n.func.attr == "add_argument"):
            continue
        flags = [a.value for a in _n.args if isinstance(a, ast.Constant)]
        ch = None
        for kw in _n.keywords:
            if kw.arg == "choices":
                try:
                    ch = {c.value for c in kw.value.elts}
                except AttributeError:
                    ch = None
        for f in flags:
            if str(f).startswith("-"):
                spec[f] = ch
    chk("파서에서 옵션 정의를 읽어냄", len(spec) > 10, f"{len(spec)}개")

    # 역슬래시로 이어진 줄을 합치고, aou_analysis 를 부르는 명령만 고른다
    joined, cmds = run_txt.replace("\\\n", " "), []
    for ln in joined.splitlines():
        ln = ln.strip()
        if ln.startswith("python ") and "aou_analysis.py" in ln:
            cmds.append(ln.split("aou_analysis.py", 1)[1].split())
    chk("인계문에서 aou_analysis 명령을 찾음", len(cmds) >= 2, f"{len(cmds)}개")
    bad = []
    for argv in cmds:
        i = 0
        while i < len(argv):
            tok = argv[i]
            if tok.startswith("--"):
                if tok not in spec:
                    bad.append(f"{tok} (파서에 없는 옵션)")
                else:
                    nxt = argv[i + 1] if i + 1 < len(argv) else None
                    if nxt and not nxt.startswith("--"):
                        ch = spec[tok]
                        # argparse 는 type= 으로 변환한 뒤에 choices 를 본다. 여기서도 같은 순서로
                        # 봐야 한다 -- 그러지 않으면 정수 choices 를 가진 --n-params 17 이
                        # 문자열 "17" 과 대조되어 멀쩡한 명령이 실패로 잡힌다.
                        val = nxt
                        if ch is not None and all(isinstance(c, int) for c in ch):
                            try:
                                val = int(nxt)
                            except ValueError:
                                pass
                        if ch is not None and val not in ch:
                            bad.append(f"{tok} {nxt} (허용값 {sorted(map(str, ch))})")
                        i += 1
            i += 1
    chk("인계문의 모든 옵션·값이 파서에 통과", not bad, "; ".join(bad) if bad else "")

    # ---------------------------------------------------------------- 4. 사이트 분기
    print("\n[4] 통계 경로에 사이트 분기가 없는가")
    src = (HOME / "scripts" / "aou_analysis.py").read_text()
    tree, lines = ast.parse(src), src.splitlines()
    SITE = ("DDI_SITE", "DDI_SQL_DIALECT", "DDI_SEX_COLUMN", "_SITE", "_DIALECT", "vumc")
    STAT = {"build_design", "analyse_one", "epv_counts", "_reri", "report", "design_width",
            "firth_logit", "bonferroni"}
    seen = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.FunctionDef) and n.name in STAT:
            seen.add(n.name)
            seg = "\n".join(lines[n.lineno - 1:n.end_lineno])
            hit = [t for t in SITE if t in seg]
            chk(f"{n.name}", not hit, ("사이트 토큰 " + str(hit)) if hit else "")
    for miss in sorted(STAT - seen):
        print(f"  [--  ] {miss}   이 모듈에 정의되지 않음 (다른 모듈)")

    # ---------------------------------------------------------------- 5. 버퍼
    print("\n[5] 확인 버퍼가 실제로 적용되지 않는가")
    import re as _re
    # 토큰을 런타임에 조립한다. 패턴을 리터럴로 적으면 이 줄 자신이 걸려서 검사가 영원히
    # 빨간불이 되고, 그러면 진짜 산술이 들어와도 구분이 안 된다.
    _T = "BUFFER" + "_DAYS"
    _PAT = _re.compile(rf"[-+*]\s*{_T}|{_T}\s*[-+*]|timedelta\([^)]*{_T}")
    arith = [f"{p.name}:{i}" for p in (HOME / "scripts").glob("*.py")
             for i, l in enumerate(p.read_text(errors="ignore").splitlines(), 1)
             if _PAT.search(l)]
    chk("어떤 파일에서도 BUFFER_DAYS 가 산술에 쓰이지 않음", not arith, str(arith))
    chk("제출 파일에 buffer_days 열 없음", "buffer_days" not in hand.columns)

    # ---------------------------------------------------------------- 6. 축 정의 가드
    print("\n[6] 결과 정의가 조용히 달라질 수 없는가")
    chk("동결 축 파일이 없으면 AoU 밖에서는 실행 중단",
        '_SITE != "aou"' in main_src and "aou_axis_discover.py --build" in main_src)
    # 부재만이 아니라 불일치도 막아야 한다. 다른 CDR 에서 동결된 파일은 형식이 멀쩡한 정수
    # id 를 담고 있어 아무 데서도 예외가 나지 않는다 -- 남의 결과 정의로 조용히 도는 것이다.
    chk("다른 CDR 에서 동결된 축 파일이면 실행 중단",
        "_axcdr" in main_src and 'str(be.cdr)' in main_src and "SystemExit" in main_src)

    # 방언 이식이 All of Us 의 사례 정의를 건드리지 않았는지 못박는다.
    #
    # 축 해소 질의는 UNNEST 판에서 UNION ALL 판으로 다시 쓰였다. 표현은 바뀌었지만 BigQuery 에서
    # 각 축에 적용되는 술어는 한 글자도 달라지면 안 된다 -- 달라졌다면 그것은 이식이 아니라
    # 이미 발표된 결과를 사후에 바꾼 것이다. 축마다 REGEXP_CONTAINS(nm, r'<패턴>') 이 정확히
    # 한 번씩 나오고, 그 패턴 집합이 INCLUDE 와 같은지 본다.
    import re as _re2
    _prev = os.environ.get("DDI_SQL_DIALECT")
    try:
        os.environ["DDI_SQL_DIALECT"] = "bigquery"
        for _m in [k for k in sys.modules if k.startswith(("aou_analysis", "aou_axis_discover"))]:
            del sys.modules[_m]
        import aou_axis_discover as _AXV
        from aou_axis_defs import INCLUDE as _INC
        _bq = _AXV.sql_condition_concepts("cdr")
        _pats = _re2.findall(r"REGEXP_CONTAINS\(nm, r'(.*?)'\)", _bq)
        chk("BigQuery 축 술어가 축마다 정확히 하나", len(_pats) == len(_INC),
            f"{len(_pats)}개 / 축 {len(_INC)}개")
        chk("BigQuery 축 패턴이 INCLUDE 와 글자까지 동일", _pats == list(_INC.values()),
            "" if _pats == list(_INC.values()) else "패턴이 이식 과정에서 달라졌습니다")
        chk("이식된 질의에 UNNEST 가 남아 있지 않음", "UNNEST" not in _bq.upper())
    finally:
        if _prev is None:
            os.environ.pop("DDI_SQL_DIALECT", None)
        else:
            os.environ["DDI_SQL_DIALECT"] = _prev
        for _m in [k for k in sys.modules if k.startswith(("aou_analysis", "aou_axis_discover"))]:
            del sys.modules[_m]

    print("\n" + "=" * 88)
    bad = ok.count(False)
    print(f" {len(ok) - bad}/{len(ok)} 통과" + ("" if not bad else f"  --  {bad}건 실패, 이 상태로 돌리지 말 것"))
    print("=" * 88)
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-handoff", action="store_true",
                    help="AoU 와 VUMC 가 같은 것을 돌게 되어 있는지 기계로 확인 (자료 접근 없음)")
    ap.add_argument("--build-candidates", action="store_true")
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--sql-audit", action="store_true")
    ap.add_argument("--dialect", default="ansi",
                    choices=("ansi", "sqlite", "bigquery", "spark"))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--print-run", action="store_true")
    a = ap.parse_args()
    if a.verify_handoff:
        return verify_handoff()
    if a.build_candidates:
        em = build_candidates()
        print(f"후보 {len(em):,}쌍 -> {CAND_OUT}")
        print(em.axis.value_counts().to_string())
        return 0
    if a.preflight:
        return preflight()
    if a.sql_audit:
        return sql_audit(a.dialect)
    if a.smoke:
        return smoke()
    if a.print_run:
        return print_run()
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
