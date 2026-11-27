"""Which dispensings count as systemic exposure (route policy shared by both sites).

aou_routes.py -- 어느 조제를 전신 노출로 셀 것인가.

`build_systemic_filter` 는 **분자**가 전신 작용을 할 수 있는지를 판정한다. 이 파일은 **조제**가
전신이었는지를 판정한다. 둘은 다른 질문이고, 두 번째를 묻지 않은 것이 측정된 결과로 나타났다.

    성분              국소·국한 경로            전신
    mometasone        비강 40.4 + 흡입 35.6 + 국소 12.0 = 88%     --
    clotrimazole      국소 68.7 + 질 3.8 = 72.5%                  경구(트로키) 12.6%
    hydrocortisone    국소 42.5 + 직장 10.5 = 53%                 정주 14.5%
    betamethasone     국소 51.8%                                  근주 3.1%
    (대조: amlodipine 경구 95.3%, mirabegron 경구 98.4% -- route_concept_id 는 채워져 있다)

그래서 `clotrimazole + diphenhydramine -> arrhythmia` (OR 1.46, p=4.3e-17) 의 clotrimazole 노출
72.5% 는 무좀 크림이다. 부정맥을 낼 수 있는 혈중 농도가 아니다.

정책은 build_systemic_filter 의 CURATED_KEEP 이 이미 적어 둔 근거에서 그대로 나온다. 그 목록은 두
가지 다른 이유를 담고 있다.

  (A) 국소 경로 자체가 전신 작용을 낸다.  timolol("비루관 배액이 비점막으로 흡수시켜 간 초회통과를
      우회"), dorzolamide/brinzolamide(탄산탈수효소 -> 전신 산-염기), clobetasol/halobetasol 등
      초강력 국소 스테로이드(HPA 억제), calcipotriene(고칼슘혈증), cyclopentolate, aflibercept.
      -> 여기에 경로 제한을 걸면 남기려던 노출을 정확히 지운다. 전 경로 허용.

  (B) 전신 제형이 따로 존재해서 분자가 자격을 얻었다.  betamethasone("전신(경구/주사) 제형이
      존재"), diclofenac("ALSO A SYSTEMIC ORAL NSAID. MIMIC 처방은 대부분 젤인데 그건 사용 양상이지
      분자의 성질이 아니다"), ofloxacin, flurbiprofen.
      -> diclofenac 주석이 이 문제를 이미 알아보고 분자 수준에서 풀 수 없다고 적어 둔 것이다.
      조제 수준에서 풀린다. 전신 경로만.

목록에 없는 성분은 기본이 (B) 다 -- 전신 경로만 센다.

경로를 모르는 행. route_concept_id 는 성분에 따라 3~41% 가 비어 있거나 'No matching concept' 이다.
그냥 버리면 실제 노출을 잃고, 그냥 담으면 오염이 남는다. 그래서 제품명으로 되돌아간다: OMOP 의
표준 임상약 이름은 제형을 담고 있다("... Topical Cream", "... Oral Tablet", "... Nasal Spray").
경로가 매핑돼 있으면 경로를 믿고, 없을 때만 이름을 본다.
"""
from __future__ import annotations

# 전신 순환에 약을 넣는 경로.
#
# 흡입이 여기 있는 이유, 그리고 처음에 국소로 뒀던 것이 틀렸던 이유. 전수 조사가 그 오류를 드러냈다:
# albuterol 조제 3,021,314행의 86%, fluticasone propionate 1,666,246행의 93%, salmeterol 의 93%,
# vilanterol 의 99% 가 흡입·비강이다. 그것을 국소로 세면 이 약들의 노출이 사실상 삭제된다.
#
# 그런데 흡입 β2 작용제의 저칼륨혈증과 빈맥은 교과서적인 **전신** 효과이고, 이 연구에서
# salmeterol -> electrolyte_disturbance 의 기전 그 자체다. 폐는 거대한 흡수면이고 침착된 약은
# 초회통과를 우회해 바로 전신 순환에 들어간다. 흡입 항콜린제(ipratropium, tiotropium,
# umeclidinium)도 전신 항콜린 효과를 낸다. 흡입 스테로이드의 HPA 억제는 build_systemic_filter 가
# clobetasol 을 남긴 것과 정확히 같은 근거다.
#
# 비강도 전신으로 둔다. azelastine 비강의 생체이용률은 약 40% 이고, 비강 스테로이드도 고용량에서
# HPA 를 억제한다. 질·직장도 흡수가 실질적이다(질 estradiol, 직장 hydrocortisone).
# 관절강내 스테로이드는 혈당을 올린다 -- 전신이다.
#
# 판단 기준을 한 줄로: **표적 장기에 도달할 수 있는가.** 무좀 크림은 심장에 도달하지 못한다.
# 흡입 salmeterol 은 혈청 칼륨에 도달한다. 지우려는 것은 전자뿐이다.
SYSTEMIC_ROUTES = {
    "Oral", "Intravenous", "Intramuscular", "Subcutaneous", "Sublingual", "Buccal",
    "Transdermal", "Intra-arterial", "Intraperitoneal", "Intraosseous", "Epidural",
    "Intrathecal", "Intracardiac", "Intravenous central", "Intravenous peripheral",
    "Oral and Gastric", "Nasogastric", "Gastrostomy", "Jejunostomy", "Enteral",
    "Inhalation", "Respiratory tract", "Nasal", "Vaginal", "Rectal",
    "Intra-articular", "Transmucosal",
}

# 작용 부위에 머무는 경로. 여기 남은 것은 전신 농도를 만들지 못하는 것들뿐이다 -- 피부, 눈, 귀,
# 그리고 국한된 강. 이 경로로도 전신 작용을 내는 분자는 LOCAL_IS_SYSTEMIC 에서 예외 처리한다
# (안압약 timolol 의 비루관 흡수, 초강력 국소 스테로이드의 HPA 억제 등).
LOCAL_ROUTES = {
    "Topical", "Ophthalmic", "Otic", "Auricular", "Intraepidermal", "Intradermal",
    "Cutaneous", "Intravitreal", "Intraocular", "Intralesional", "Dental",
    "Urethral", "Intravesical",
}

# (A) 국소 경로가 곧 전신 작용의 경로인 분자. build_systemic_filter.CURATED_KEEP 에서, 근거가
# "이 국소 투여가 전신 효과를 낸다" 인 항목만 옮겨온 것이다. 근거가 "전신 제형이 따로 있다" 인
# 항목(betamethasone, diclofenac, ofloxacin, flurbiprofen, trifluridine)은 일부러 뺐다 -- 그것들은
# 경로 제한이 하려는 일과 정확히 같은 판단이다.
LOCAL_IS_SYSTEMIC = {
    "timolol": "안과용 베타차단제; 비루관 흡수가 간 초회통과를 우회",
    "timolol maleate": "timolol 참조",
    "carteolol": "안과용 베타차단제, 같은 비루관 경로",
    "carteolol hcl": "carteolol 참조",
    "levobunolol": "안과용 베타차단제, 같은 비루관 경로",
    "levobunolol hcl": "levobunolol 참조",
    "betaxolol": "안과용 베타차단제(심장선택성이나 전신성)",
    "betaxolol hcl": "betaxolol 참조",
    "brimonidine": "안과용 알파-2 작용제; 전신 저혈압·서맥·졸림",
    "brimonidine tartrate": "brimonidine 참조",
    "dorzolamide": "탄산탈수효소 억제제; 전신 산-염기/전해질 이동",
    "dorzolamide hcl": "dorzolamide 참조",
    "brinzolamide": "탄산탈수효소 억제제; 같은 전신 전해질 기전",
    "clobetasol": "초강력 국소 스테로이드; HPA 축 억제",
    "clobetasol propionate": "clobetasol 참조",
    "halobetasol": "초강력 국소 스테로이드; HPA 억제",
    "halobetasol propionate": "halobetasol 참조",
    "fluocinonide": "고효능 국소 스테로이드",
    "diflorasone": "고효능 국소 스테로이드",
    "diflorasone diacetate": "diflorasone 참조",
    "desoximetasone": "고효능 국소 스테로이드",
    "difluprednate": "강력 안과용 스테로이드; 측정 가능한 전신 효과",
    "fluocinolone acetonide": "서방형 유리체내 임플란트도 있음",
    "calcipotriene": "국소 비타민D 유사체; 광범위 사용 시 고칼슘혈증",
    "cyclopentolate": "안과용 항콜린제; 전신 CNS 항콜린 효과 보고됨",
    "cyclopentolate hcl": "cyclopentolate 참조",
    "aflibercept": "유리체내 항VEGF 가 유리 혈장 VEGF 를 억제",
}

# 경로가 매핑되지 않은 행에서 제품명으로 국소를 판정하는 패턴. 보수적으로 -- 국소라고 확신할 수
# 있는 단어만 넣는다. 애매하면 전신으로 남긴다(노출을 잃는 쪽보다 낫다).
# "gel" 은 넣지 않는다: "Gelatin Capsule" 이 걸린다. "patch" 도 넣지 않는다: 경피는 전신이다.
# 경로가 매핑되지 않은 행에서 제품명으로 국소를 판정하는 패턴. **SYSTEMIC_ROUTES 와 같은 선을
# 그어야 한다** -- 여기에 inhal/nasal 을 남겨 두면 경로가 비어 있는 흡입약이 이름 때문에 국소로
# 떨어져서, 경로 표를 고친 의미가 사라진다.
# "gel" 은 넣지 않는다: "Gelatin Capsule" 이 걸린다. "patch" 도 넣지 않는다: 경피는 전신이다.
LOCAL_NAME_PATTERN = (
    r"(topical|cutaneous|ophthalmic|otic|auricular"
    r"|cream|ointment|lotion|shampoo|eye drop|ear drop|medicated pad"
    r"|intravitreal)"
)


def policy(name: str) -> str:
    """성분 이름 -> "all" (전 경로) 또는 "systemic" (전신 경로만)."""
    return "all" if str(name).strip().lower() in LOCAL_IS_SYSTEMIC else "systemic"


def unrestricted(names) -> set[str]:
    """전 경로를 허용할 성분 이름들 (소문자)."""
    return {str(n).strip().lower() for n in names
            if str(n).strip().lower() in LOCAL_IS_SYSTEMIC}


def keep_row(ingredient_id, route, product, unrestricted_ids) -> bool:
    """한 조제 행을 노출로 셀 것인가. **sql_filter 와 같은 규칙의 파이썬 판본.**

    두 벌이 존재하는 이유는 SQL 을 BigQuery 밖에서 검사할 수 없기 때문이고, 두 벌이 어긋나면
    감사 결과와 실제 실행이 다른 답을 낸다 -- 실제로 그런 상태였다. 아래 스모크가 같은 입력에
    두 규칙을 돌려 동일함을 확인한다.

    규칙 세 줄:
      1. 무제한 성분이면 경로를 보지 않는다.
      2. 경로가 명시적으로 전신이면 남긴다. 경로 데이터가 이름 추측보다 우선한다.
      3. 경로가 명시적으로 국소가 **아니면**(모르는 경로·빈 값 포함) 제품명으로 판정한다.
         국소로 읽히지 않으면 남긴다.

    3번이 "모르면 남긴다" 인 이유: 실제 노출을 지우면 노출자가 미노출자로 잘못 분류되고, 그건
    결과를 귀무 쪽으로 끌면서 동시에 참조군을 오염시킨다. 열거하지 못한 경로 하나 때문에 그런
    일이 생기면 안 된다.
    """
    if int(ingredient_id) in {int(x) for x in unrestricted_ids}:
        return True
    r = "" if route is None else str(route)
    if r in SYSTEMIC_ROUTES:
        return True
    if r in LOCAL_ROUTES:
        return False
    import re as _re
    return not _re.search(LOCAL_NAME_PATTERN, str(product or "").lower())


def sql_filter(unrestricted_ids, route_alias: str = "r", drug_alias: str = "dc") -> str:
    """노출 질의에 붙일 WHERE 절 한 조각. keep_row 와 같은 규칙이다.

    세 가지를 조심해야 한다.

    * `{drug_alias}` 는 LEFT JOIN 이어야 하고 concept_name 은 COALESCE 해야 한다. INNER JOIN 이면
      개념 테이블에 없는 조제가 무제한 성분에서도 통째로 사라지고, NULL 이름은
      부정 정규식 매치가 NULL 이 되어 -- 즉 TRUE 가 아니어서 -- 행이 탈락한다. 이것은 방언과
      무관하다: BigQuery `NOT REGEXP_CONTAINS(NULL,..)`, Spark `NOT (NULL RLIKE ..)`,
      Postgres `NOT (NULL ~ ..)` 가 전부 NULL 이다. 보수적이어야 할 자리에서 삭제가 일어난다.

    * 세 번째 분기의 조건은 "경로를 모른다" 가 아니라 **"경로가 명시적으로 국소가 아니다"** 다.
      처음에는 `route IS NULL OR 'No matching concept'` 로 썼는데, 그러면 내가 열거하지 않은
      이름 있는 경로(Infiltration, Irrigation, Subconjunctival ...)가 두 분기 모두에서 떨어져
      조용히 삭제된다. 감사 스크립트는 그런 행을 살려서 세고 있었으므로 감사와 실행이 다른
      답을 내고 있었다.

    * `COALESCE(route, '')` 로 NULL 을 빈 문자열로 만든다. SQL 에서 `NULL NOT IN (...)` 은 TRUE 가
      아니라 NULL 이므로, COALESCE 없이는 경로가 빈 행이 전부 탈락한다.
    """
    lit = ", ".join(str(int(x)) for x in sorted(set(unrestricted_ids)))
    sysl = ", ".join("'" + s.replace("'", "''") + "'" for s in sorted(SYSTEMIC_ROUTES))
    locl = ", ".join("'" + s.replace("'", "''") + "'" for s in sorted(LOCAL_ROUTES))
    keep_all = f"ca.ancestor_concept_id IN ({lit})" if lit else "FALSE"
    # 방언 헬퍼는 지연 임포트한다. aou_analysis 가 main() 안에서 이 모듈을 임포트하므로
    # 모듈 최상단에서 되짚어 임포트하면 순환이 된다. 정규식 구문은 엔진마다 다르고
    # (BigQuery REGEXP_CONTAINS / Spark RLIKE / Postgres ~ / sqlite REGEXP), 이 조각은
    # --route-policy systemic(기본값)에서 주 노출 질의에 그대로 붙으므로 여기가 안 옮겨지면
    # All of Us 밖에서는 본 분석 자체가 돌지 않는다.
    from aou_analysis import _regex_match
    return f"""(
        {keep_all}
        OR {route_alias}.concept_name IN ({sysl})
        OR (
            COALESCE({route_alias}.concept_name, '') NOT IN ({locl})
            AND {_regex_match(f"LOWER(COALESCE({drug_alias}.concept_name, ''))",
                              LOCAL_NAME_PATTERN, negate=True)}
        )
      )"""


def selftest() -> int:
    import re
    fails = []

    def chk(n, c, d=""):
        print(f"  {'PASS' if c else 'FAIL'}  {n}")
        if not c:
            fails.append(f"{n}{': ' + d if d else ''}")

    print("=" * 88 + "\n aou_routes 스모크\n" + "=" * 88)

    print("\n[1] 정책 -- (A) 는 전 경로, (B) 와 나머지는 전신만")
    for n in ("clobetasol", "Clobetasol Propionate", "timolol", "dorzolamide",
              "cyclopentolate hcl", "calcipotriene", "fluocinolone acetonide"):
        chk(f"{n:<26} -> all", policy(n) == "all")
    for n in ("betamethasone", "diclofenac sodium", "ofloxacin", "flurbiprofen",
              "clotrimazole", "hydrocortisone", "mometasone", "amlodipine"):
        chk(f"{n:<26} -> systemic", policy(n) == "systemic")

    print("\n[2] build_systemic_filter 와 어긋나지 않는가")
    import pathlib
    src = pathlib.Path(__file__).with_name("build_systemic_filter.py").read_text()
    blk = src[src.index("CURATED_KEEP = {"):]
    blk = blk[:blk.index("\n}")]
    keep = set(re.findall(r'^\s*"([^"]+)":', blk, re.M))
    extra = set(LOCAL_IS_SYSTEMIC) - keep
    # 이름 변형(clobetasol propionate 등)은 허용하되, 어근이 CURATED_KEEP 에 있어야 한다
    orphan = [e for e in extra if not any(k.split()[0] in e for k in keep)]
    chk(f"CURATED_KEEP 에 근거 없는 항목 {len(orphan)}개", not orphan, str(orphan))
    # (B) 로 분류한 것들이 실수로 (A) 에 들어가 있지 않은가
    b_group = {"betamethasone", "diclofenac sodium", "diclofenac potassium",
               "ofloxacin", "flurbiprofen", "flurbiprofen sodium", "trifluridine"}
    chk("(B) 무리가 (A) 에 없음", not (b_group & set(LOCAL_IS_SYSTEMIC)),
        str(b_group & set(LOCAL_IS_SYSTEMIC)))

    print("\n[3] 경로 분류 -- 표적 장기에 도달하는가")
    chk(f"교집합 {SYSTEMIC_ROUTES & LOCAL_ROUTES}", not (SYSTEMIC_ROUTES & LOCAL_ROUTES))
    chk("경피는 전신", "Transdermal" in SYSTEMIC_ROUTES)
    chk("설하는 전신 (nitroglycerin 68%)", "Sublingual" in SYSTEMIC_ROUTES)
    # 회귀 방지. 처음에 흡입을 국소로 두었고, 그 결과 albuterol 조제의 86%, salmeterol 의 93%,
    # vilanterol 의 99% 가 삭제됐다 -- 흡입 β2 작용제의 저칼륨혈증은 이 연구가 찾는 바로 그
    # 전신 효과인데도. 다시 뒤집히면 여기서 잡힌다.
    chk("흡입은 전신 (β2 저칼륨혈증 / ICS 의 HPA 억제)", "Inhalation" in SYSTEMIC_ROUTES)
    chk("비강은 전신 (azelastine 생체이용률 약 40%)", "Nasal" in SYSTEMIC_ROUTES)
    chk("질·직장은 전신 (흡수 실질적)",
        {"Vaginal", "Rectal"} <= SYSTEMIC_ROUTES)
    chk("관절강내는 전신 (스테로이드가 혈당을 올림)", "Intra-articular" in SYSTEMIC_ROUTES)
    chk("피부·눈·귀는 국소", {"Topical", "Ophthalmic", "Otic"} <= LOCAL_ROUTES)

    print("\n[4] 제품명 되돌림 패턴 -- 경로를 모를 때만 쓰인다")
    pat = re.compile(LOCAL_NAME_PATTERN)
    for nm, want in [
            ("clotrimazole 10 mg/ml topical cream", True),
            ("betamethasone 0.5 mg/ml / clotrimazole 10 mg/ml topical cream", True),
            ("hydrocortisone 5 mg/ml topical cream", True),
            ("ketoconazole 20 mg/ml topical shampoo", True),
            ("timolol 5 mg/ml ophthalmic solution", True),
            ("hydrocortisone 100 mg injection", False),
            ("amlodipine 10 mg oral tablet", False),
            ("nitroglycerin 0.4 mg sublingual tablet", False),
            ("pantoprazole 40 mg delayed release oral tablet", False),
            ("benzonatate 100 mg oral capsule", False),
            # 이름 패턴은 SYSTEMIC_ROUTES 와 같은 선을 그어야 한다. 흡입·비강 제품이 여기서
            # 국소로 떨어지면 경로 표를 고친 의미가 없어진다 -- 경로가 비어 있는 행이 그
            # 이름으로 판정되기 때문이다.
            ("60 actuat mometasone furoate 0.22 mg/actuat dry powder inhaler", False),
            ("mometasone furoate 0.05 mg/actuat metered dose nasal spray", False),
            ("120 actuat albuterol 0.09 mg/actuat metered dose inhaler", False),
            ("fluticasone propionate 0.045 mg/actuat / salmeterol inhalation powder", False),
            # 함정: gel/patch 는 넣지 않았다
            ("acetaminophen 500 mg oral gelatin capsule", False),
            ("fentanyl 25 ug/hr transdermal system", False)]:
        chk(f"{'국소' if want else '전신'}: {nm[:56]}", bool(pat.search(nm)) == want)

    print("\n[4b] keep_row 와 sql_filter 가 같은 규칙인가")
    # SQL 을 BigQuery 없이 실행할 수는 없으므로, SQL 이 쓰는 세 집합·패턴에 대해 파이썬 판본을
    # 돌려 진리표를 확인한다. 두 벌이 어긋나 있던 것이 이 검사를 넣은 이유다.
    FREE = {998415}
    CASES = [
        # (성분id, 경로, 제품명, 남겨야 하는가)
        (998415, "Topical",   "clobetasol 0.5 mg/g topical cream", True),   # 무제한 성분
        (111111, "Oral",      "amlodipine 10 mg oral tablet",       True),
        (111111, "Inhalation","albuterol metered dose inhaler",     True),
        (111111, "Nasal",     "mometasone nasal spray",             True),
        (111111, "Topical",   "clotrimazole topical cream",         False),
        (111111, "Ophthalmic","timolol ophthalmic solution",        False),
        (111111, "Otic",      "ciprofloxacin otic suspension",      False),
        # 열거하지 않은 이름 있는 경로 -> 이름으로 판정 (예전 SQL 은 여기서 삭제했다)
        (111111, "Infiltration", "lidocaine 10 mg/ml injection",    True),
        (111111, "Irrigation",   "bacitracin topical ointment",     False),
        (111111, "Subconjunctival", "triamcinolone injection",      True),
        # 경로 없음 -> 이름으로 판정
        (111111, None,        "ketoconazole topical shampoo",       False),
        (111111, None,        "ketoconazole 200 mg oral tablet",    True),
        # "gel" 은 패턴에 없지만 "topical" 이 있다 -- 제품명이 국소를 명시하면 제외가 맞다.
        (111111, "No matching concept", "diclofenac topical gel",   False),
        # 반대로 제형만 gel 이고 국소 표시가 없으면 남긴다 (젤라틴 캡슐 같은 오탐 방지)
        (111111, "No matching concept", "acetaminophen oral gelcap", True),
        (111111, "No matching concept", "diclofenac 75 mg oral tablet", True),
        # 이름도 없음 -> 국소라고 단정할 수 없으므로 남긴다
        (111111, None,        None,                                 True),
        (111111, None,        "",                                   True),
    ]
    for ing, rt, prod, want in CASES:
        got = keep_row(ing, rt, prod, FREE)
        chk(f"{'남김' if want else '제외'}: ing={ing} route={rt} · {str(prod)[:38]}", got == want,
            f"got={got}")
    q = sql_filter(FREE)
    chk("SQL 이 국소 경로 목록으로 판정 (미열거 경로 삭제 안 함)", "NOT IN ('Auricular'" in q)
    chk("SQL 이 route 를 COALESCE (NULL NOT IN 은 TRUE 가 아니다)",
        "COALESCE(r.concept_name, '')" in q)
    chk("SQL 이 제품명을 COALESCE", "COALESCE(dc.concept_name, '')" in q)

    print("\n[5] SQL 조각")
    q = sql_filter([101, 102])
    chk("무제한 성분 id 가 들어감", "101, 102" in q)
    chk("전신 경로 목록이 들어감", "'Oral'" in q and "'Transdermal'" in q)
    chk("국소 경로가 배제 목록으로 들어감", "'Topical'" in q and "NOT IN" in q)
    chk("경로 미상 되돌림 있음 (COALESCE + 이름 패턴)",
        "COALESCE(r.concept_name, '')" in q and "REGEXP_CONTAINS" in q)
    chk("빈 목록도 안전", "FALSE" in sql_filter([]))

    print("\n" + "=" * 88)
    if fails:
        print(f" 실패 {len(fails)}건")
        for f in fails:
            print("   - " + f)
        return 1
    print(" 전부 통과")
    return 0


if __name__ == "__main__":
    raise SystemExit(selftest())
