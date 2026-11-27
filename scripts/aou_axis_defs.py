#!/usr/bin/env python3
"""aou_axis_defs.py -- the case definition for every ADE axis, as auditable rules.

WHY RULES AND NOT A LIST OF CONCEPT IDS. The obvious fix for "our seed names do not exist in the
CDR" is to hard-code the concept IDs instead. That is worse, and the discovery run showed why:
`bleeding` matches 1,587 standard Condition concepts and we had only looked at the top 25. Pinning
25 IDs would have silently discarded 1,562 -- the same failure as the missing names, with the
evidence of completeness removed.

WHY NOT THE OLD EXACT-NAME SEEDS EITHER. 13 of 37 seed strings resolved to nothing. `Hematuria`
does not exist; `Hematuria syndrome` (34,883 people) does. `Epistaxis` does not; `Bleeding from
nose` (15,109) does. A name that misses raises no error and produces no events, so an axis dies and
looks merely rare.

WHAT THIS DOES INSTEAD. Every standard Condition concept is passed through
    INCLUDE(axis)  AND NOT  EXCLUDE_GLOBAL  AND NOT  EXCLUDE(axis)
and the verdict for EVERY concept is written out with the rule that decided it. The audit artifact
is a CSV a reviewer can read: they do not have to trust the definition, they can check which
concepts it admitted and which it threw away and why. That is the property the old design lacked.

THE FOUR EXCLUSION FAMILIES, each of which the discovery run caught us needing:

  NEGATION. `Gastric ulcer without hemorrhage AND without perforation` matched `bleeding`. Counting
    a record that says the bleeding did NOT happen as a bleeding event is the single worst error
    available here. Negation is AXIS-SPECIFIC, not global: that same concept is a perfectly good
    `gi_irritation` case -- it is an ulcer, and only the haemorrhage is negated.

  CHRONIC DISEASE MASQUERADING AS AN ACUTE EVENT. `Essential hypertension` (200,973 people) is not
    a drug adverse event, and neither is chronic kidney disease. Our own nephrotoxicity seed
    (`Renal impairment`) pulled the CKD subtree in and made that axis the only one where our
    definition was BROADER than a bare name sweep -- 67,686 vs 46,333.

  ATTRIBUTED TO ANOTHER CAUSE. `Hematuria co-occurrent and due to acute cystitis`, `Alcoholic
    gastritis`, `Hepatic coma due to viral hepatitis C`. The record names a cause and it is not the
    drug.

  CONGENITAL / OBSTETRIC / NEONATAL. `Familial long QT syndrome` is present from birth; a drug
    cannot have caused it. Pregnancy-specific haemorrhage has its own physiology and its own
    confounding.

QTc IS DEFINED IN THE MEASUREMENT DOMAIN, NOT HERE. Condition coding gave 53 people in the EHR
cohort, below the EPV floor, and the one concept carrying volume (`Long QT syndrome`, 3,456) is
dominated by the congenital syndrome. QT prolongation is an ECG interval -- a number, measured on
everyone who had an ECG, with no dependence on a clinician coding a diagnosis. See QTC_MEASUREMENT.

serotonin_syndrome IS DROPPED. Not a seed problem: the CDR contains two matching concepts totalling
36 people, and `Serotonin syndrome` is not a standard Condition concept at all. No definition
reaches the floor. This is a finding about All of Us, not about our code.
"""
from __future__ import annotations

# ==================================================================================================
# INCLUDE -- deliberately wide. Precision comes from the exclusions below, which carry reasons;
# a narrow include pattern hides the decision instead of recording it.
# Both British and American spellings in every pattern: the axis mapping was silently wrong for
# `bleeding` for a year because `h[ae]morrhage` is a one-character class.
# ==================================================================================================
INCLUDE = {
    "bleeding":
        r"h(a)?emorrhag|h(a)?ematoma|h(a)?ematemesis|h(a)?ematuria|h(a)?emoptysis|"
        r"mel(a)?ena|epistaxis|ecchymos|petechia|purpura|coagulopath|bleeding",
    "gi_irritation":
        r"(peptic|gastric|duodenal|(o)?esophageal|gastrointestinal|stomach)\s+ulcer|"
        r"gastritis|dyspepsia|(o)?esophagitis|gastroduodenitis|gastrointestinal perforation",
    "electrolyte_disturbance":
        r"hypo(natr|kal|calc|magnes|phosphat)(a)?emia|hyper(natr|calc|magnes|phosphat)(a)?emia|"
        r"electrolyte (imbalance|disorder)|hypo-?osmolality|hyperosmolality",
    "myelosuppression":
        r"neutropenia|agranulocytos|thrombocytopenia|pancytopenia|leukopenia|"
        r"aplastic an(a)?emia|bone marrow (failure|depression|suppression)|myelosuppress",
    "nephrotoxicity":
        # `acute[\w-]*` rather than `acute ` so that "Acute-on-chronic renal failure" is reached at
        # all -- the tighter form required `acute` to sit immediately before `renal`, so the one
        # concept naming an acute injury in a CKD patient never entered the axis to be judged.
        r"acute[\w-]* (kidney|renal) (injury|failure|impairment)|oliguria|anuria|azot(a)?emia|"
        r"tubular necrosis|toxic nephropathy|nephrotoxic",
    "thrombosis":
        r"thrombosis|thromboembol|embolism|thrombophlebitis",
    # `\bshock\b` 는 anaphylactic shock(851 약물), septic shock, electric shock 을 전부
    # 끌어왔다. 아나필락시스는 IgE 매개 면역반응이고 패혈성 쇼크는 감염이며 감전은 손상이다.
    # 셋 다 약력학적 저혈압 상호작용이 아니다. 혈역학적 쇼크만 남긴다.
    "hypotension":
        r"hypotension|syncope|circulatory collapse|"
        r"(cardiogenic|hypovolaemic|hypovolemic|distributive) shock",
    "hypertension":
        r"hypertensive (crisis|urgency|emergency)|blood pressure increased",
    "CNS_depression":
        r"somnolen|sedat|stupor|\bcoma\b|obtundation|lethargy|respiratory depression|"
        r"depressed level of consciousness|central nervous system depression",
    "hyperkalemia": r"hyperkal(a)?emia",
    "hypoglycemia": r"hypoglyc(a)?emia",
    "hyperglycemia": r"hyperglyc(a)?emia|diabetic ketoacidosis|hyperosmolar",
    # `cardiac arrest` 는 원인을 특정하지 않는다. 심정지의 상당수는 부정맥성이 아니며
    # (호흡성, 출혈성, 폐색전) 약력학적 부정맥 상호작용의 종점으로 쓰기에는 비특이적이다.
    # 명명된 부정맥과 전도장애만 남긴다.
    "arrhythmia":
        r"arrhythmia|atrial fibrillation|atrial flutter|ventricular (tachycardia|fibrillation)|"
        r"bradycardia|atrioventricular block|torsade",
    # `myalgia` 는 609 약물이 기록한 비특이 증상이며, 근독성의 객관적 지표가 아니다. 스타틴
    # 근병증 문헌의 표준 종점은 CK 상승 또는 명명된 근손상이다. myalgia 를 빼면 이 축의 결과가
    # "약물 유발 근손상"으로 좁혀지고, 시브도 같은 만큼 좁아진다(불변식이 강제).
    "myotoxicity":
        r"rhabdomyolysis|\bmyopath|myositis|muscle necrosis|"
        r"(creatine kinase|creatine phosphokinase) increased",
}

# ==================================================================================================
# EXCLUDE_GLOBAL -- applied to every axis. (pattern, reason) so the audit CSV explains itself.
# ==================================================================================================
EXCLUDE_GLOBAL = [
    (r"congenital|familial|hereditary|inherited|constitutional",
     "congenital: present from birth, a drug cannot have caused it"),
    (r"pregnan|obstetric|puerperium|postpartum|antepartum|gestational|childbirth|neonatal|"
     r"transitory neonatal",
     "obstetric/neonatal: separate physiology and separate confounding"),
    (r"\bscale\b|\bscore\b|\bfinding\b$",
     "an instrument or a finding label, not an event"),
]

# ==================================================================================================
# EXCLUDE per axis. Negation lives HERE, not in EXCLUDE_GLOBAL, because it is axis-relative:
# `Gastric ulcer without hemorrhage` is not a bleed and IS an ulcer.
# ==================================================================================================
EXCLUDE = {
    "bleeding": [
        (r"without\s+(h(a)?emorrhage|bleeding)",
         "NEGATION: the record states the haemorrhage did not occur"),
        (r"due to acute cystitis|due to (an )?infection",
         "attributed to another cause in the concept itself"),
        (r"uterine bleeding|menstrua|menorrhagia",
         "gynaecological bleeding: very high non-drug base rate, and confounded by indication"),
        (r"nephritic syndrome|glomerulonephrit|nephropathy",
         "glomerular disease. It reaches this axis through haematuria, but haematuria caused by "
         "immune-mediated glomerulonephritis is a kidney disease presenting with blood, not a "
         "bleed a drug pair caused"),
        (r"chronic blood loss",
         "`Anaemia due to chronic blood loss` (5,166) is the sequela of bleeding sustained over "
         "months, not an incident bleed inside an exposure window. Hematochezia, which the "
         "hierarchy also added and which the include pattern misses, IS kept -- it is an incident "
         "bleed whose name simply does not contain the word"),
    ],
    "gi_irritation": [
        (r"gastro-?(o)?esophageal reflux",
         "GERD is chronic reflux disease, not drug-induced mucosal injury"),
        (r"eosinophilic", "allergic/immune disease, not drug irritation"),
        (r"alcoholic", "attributed to alcohol in the concept itself"),
        (r"atrophic|chronic superficial",
         "chronic autoimmune/atrophic gastritis is not an acute drug event"),
        (r"gastroenteritis|enterocolitis",
         "gastroenteritis is infectious or inflammatory bowel inflammation, not drug-induced "
         "mucosal injury of the stomach or duodenum"),
        (r"ulcerative (colitis|pancolitis)|pancolitis|crohn|inflammatory bowel|proctocolitis|"
         r"ileitis",
         "inflammatory bowel disease. `Ulcerative colitis` (4,276) reached this axis only through "
         "the hierarchy -- it is a chronic immune-mediated disease of the colon, not drug-induced "
         "upper-GI mucosal injury, and nothing in the axis name or intent covers it"),
    ],
    "electrolyte_disturbance": [
        (r"hypocalciuric", "a renal handling trait, not an electrolyte event"),
        (r"caused by a drug", ""),      # kept: this one is WANTED, the empty reason marks it
    ],
    "myelosuppression": [
        (r"immune thrombocytopenia|\bitp\b|idiopathic",
         "primary immune cytopenia: an autoimmune disease, not drug marrow suppression"),
        (r"associated with infectious disease|due to (an )?infection",
         "attributed to infection in the concept itself"),
        (r"cyclical neutropenia", "a periodic congenital disorder"),
        (r"lymphocytopenia|lymphopenia|lymphocyte count decreased",
         "lymphopenia is usually REDISTRIBUTION rather than marrow suppression -- corticosteroids "
         "cause it by moving lymphocytes out of the circulation, and acute illness, stress and "
         "infection all produce it. The axis is bone marrow suppression, for which neutropenia, "
         "thrombocytopenia, pancytopenia and aplastic anaemia are the mechanistically right "
         "markers"),
    ],
    "nephrotoxicity": [
        # `chronic` WAS BARE HERE TOO and it removed `Acute-on-chronic renal failure` (152
        # people) -- an ACUTE kidney injury in someone who also has CKD, i.e. precisely the patient
        # in whom a nephrotoxic pair does damage.
        #
        # The lookahead is anchored at the START, not placed after `chronic`, because in
        # "Acute-on-chronic renal failure" the word `acute` comes BEFORE `chronic` and a trailing
        # lookahead would never see it. Lookaheads are usable here at all only because the
        # exclusions run in Python: the INCLUDE patterns go into BigQuery REGEXP_CONTAINS (RE2,
        # no lookaround), the EXCLUDE patterns are applied by classify() in pandas.
        (r"^(?!.*acute).*chronic|\bgout\b|diabetic nephropathy",
         "chronic kidney disease and gout-with-CKD are not acute drug nephrotoxicity. This is the "
         "exclusion that matters most: the old `Renal impairment` seed pulled the whole CKD "
         "subtree in and made our definition BROADER than a bare name sweep (67,686 vs 46,333). "
         "Acute-on-chronic renal failure is deliberately KEPT -- it is an acute event"),
        (r"due to sepsis|caused by contrast agent",
         "attributed to another cause in the concept itself"),
    ],
    "thrombosis": [
        # THE FIRST VERSION OF THIS RULE WAS `infarction` BARE AND IT WAS WRONG. It removed
        # `Pulmonary embolism with pulmonary infarction` -- 4,231 people, and a pulmonary embolism
        # is the single most characteristic drug-induced venous thromboembolic event there is. The
        # intent was to exclude ARTERIAL atherothrombotic disease; the pattern excluded any name
        # containing the word. Now qualified by territory.
        (r"(myocardial|cerebral|cerebellar|brain|spinal cord|renal|splenic|mesenteric|bowel|"
         r"intestinal|retinal|limb) infarct|infarct.{0,30}(artery|arteries|arterial)|"
         r"\bacute (st|non-st) segment|subendocardial|preinfarction",
         "ARTERIAL atherothrombotic disease (myocardial, cerebral, visceral). Drug-induced "
         "thrombosis is predominantly VENOUS, so the axis keeps venous thromboembolism, where a "
         "drug effect is the plausible mechanism. `Pulmonary embolism with pulmonary infarction` "
         "is venous and is KEPT -- an earlier bare `infarction` rule discarded 4,231 such people"),
        (r"h(a)?emorrhoid",
         "thrombosed haemorrhoids are a local, extremely common and benign venous event. They are "
         "not the systemic venous thromboembolism a procoagulant drug interaction produces, and "
         "at 2,448 people they would dilute the axis with noise"),
        (r"sequelae|\bold\b", "a history code, not an incident event"),
    ],
    "hypotension": [
        (r"septic shock|toxic shock|hypovol(a)?emic shock|traumatic shock|cardiogenic shock|"
         r"sepsis without septic shock",
         "shock attributed to sepsis/haemorrhage/trauma/pump failure, not to a drug"),
        (r"intracranial hypotension", "a CSF-pressure disorder, unrelated to blood pressure"),
    ],
    "hypertension": [
        (r"essential hypertension|^hypertension stage|resistant to drug therapy|"
         r"secondary to (endocrine|kidney)|in chronic kidney disease|labile",
         "chronic hypertensive DISEASE. 200,973 people carry essential hypertension; it is a "
         "comorbidity, not an adverse event, and the axis keeps only the acute crisis states"),
        (r"pulmonary hypertension|intracranial hypertension|portal hypertension|ocular hypertension",
         "a different organ system that shares the word"),
    ],
    "CNS_depression": [
        (r"without\s+(hepatic\s+)?coma",
         "NEGATION: `Diabetic ketoacidosis without coma` and `Viral hepatitis B without hepatic "
         "coma` were the two largest contributors before this rule -- both assert the ABSENCE of "
         "the event"),
        (r"hepatic coma|due to (viral )?hepatitis|hyperosmolar|ketoacido|due to (type [12] )?"
         r"diabetes|hypoglyc(a)?emic coma",
         "coma attributed to liver failure or a metabolic crisis, not to CNS drug depression"),
        (r"glaucoma|sarcoma|melanoma|carcinoma|lymphoma|myeloma|-oma\b",
         "the substring `coma` inside an unrelated word"),
        (r"abuse|withdrawal|poisoning|related disorder",
         "a substance-use diagnosis, not an episode of drug-induced sedation"),
    ],
    "hyperglycemia": [
        (r"due to (type [12] )?diabetes|diabetic ketoacidosis|due to secondary diabetes",
         "attributed to diabetes in the concept itself. The axis keeps unqualified, acute, "
         "drug-induced and steroid-induced hyperglycaemia"),
    ],
    "hypoglycemia": [
        (r"reactive|post-?prandial|post gastrointestinal tract surgery|autoimmune|insulinoma",
         "a non-drug hypoglycaemia syndrome. Hypoglycaemia *due to diabetes* is deliberately KEPT: "
         "in practice it is glucose-lowering treatment that causes it"),
    ],
    # arrhythmia HAD NO EXCLUSION RULES AT ALL and it showed: 104,696 people, 26% of the whole EHR
    # cohort, because the hierarchy expansion poured ectopy and conduction disease into it --
    # Ventricular premature complex 15,958, Right BBB 10,594, Atrial premature complex 7,945,
    # Premature beats 5,717, Left BBB 5,494, Sick sinus syndrome 5,016, and a generic `Conduction
    # disorder of the heart` 4,644. That is ~45,000 people whose record says "an extra beat" or "a
    # bundle branch is slow", neither of which is the arrhythmia a drug pair is accused of causing.
    #
    # What is KEPT is deliberate: atrial fibrillation and flutter, VT, VF, torsade, cardiac arrest,
    # bradycardia and AV block of every degree. AV block in particular stays -- beta blockers,
    # digoxin and non-dihydropyridine calcium channel blockers cause it, and it is one of the
    # clearest drug-induced conduction events there is. Only the ectopy and the structural/
    # degenerative conduction diagnoses go.
    "arrhythmia": [
        (r"long qt|qt prolong|prolonged qt",
         "Long QT syndrome (3,456) is a repolarisation disorder, not an arrhythmic event, and in "
         "SNOMED it is dominated by the CONGENITAL syndrome. QTc was moved to the Measurement "
         "domain precisely to avoid it; the hierarchy let it back in through arrhythmia. The "
         "interval belongs to the QTc axis, where it is measured rather than diagnosed -- torsade "
         "de pointes, the actual arrhythmia, stays here"),
        (r"premature\s+\w*\s*(complex|beat|contraction)|ectopic beat|extrasystole",
         "benign ectopy. A premature complex is an extra beat, extremely common, and not the "
         "clinically significant arrhythmia this axis is about"),
        (r"bundle branch block|fascicular block|hemiblock",
         "an intraventricular conduction abnormality, largely structural and chronic. AV block is "
         "deliberately kept -- drugs cause that one"),
        (r"sick sinus|sinus node dysfunction|conduction disorder of the heart$|"
         r"cardiac conduction disorder$",
         "a degenerative or non-specific conduction diagnosis rather than an arrhythmic event"),
    ],
    "myotoxicity": [
        (r"fibromyalgia|polymyalgia",
         "chronic pain syndromes, not muscle injury. `Fibromyalgia` alone was 17,886 of the "
         "29,373 people this axis matched before exclusion -- 61% of the axis was the wrong disease"),
        (r"dermatomyositis|polymyositis|inclusion body|giant cell arteritis",
         "idiopathic inflammatory myopathies: autoimmune disease, not drug toxicity"),
        (r"infective|traumatic|mitochondrial|extraocular|pelvic floor|ossificans",
         "attributed to infection, trauma, a mitochondrial disorder, or a site that is not "
         "systemic muscle"),
    ],
}

# ==================================================================================================
# QTc -- Measurement domain.
#
# Condition coding gives 53 people in the EHR cohort, under the EPV floor, and the only concept
# with volume is `Long QT syndrome` (3,456), which in SNOMED is dominated by the congenital
# syndrome -- a patient born with a long QT is not evidence that two drugs prolonged it. The
# drug-attributed concepts total six people.
#
# The interval itself is the right object: it is measured on everyone who had an ECG and needs no
# clinician to code a diagnosis, which also makes it the ONLY axis here with no ascertainment
# dependence on documentation habits.
#
# The threshold is the conventional one. AHA/ACCF/HRS (Rautaharju et al. 2009) put the upper
# reference limit at 450 ms in men and 460 ms in women; >500 ms is the level at which torsade risk
# rises steeply and is what DDI studies of QT-prolonging drugs use as the event. We take >500 ms so
# the event means the same thing in both sexes and is unambiguous.
# ==================================================================================================
# CORRECTED INTERVALS ONLY, BY LOINC CODE. The first CDR probe matched on the string "qt
# interval" and swept in the UNCORRECTED QT alongside QTc:
#
#     8634-8   Q-T interval                33,057 measured   median 398 ms   <- RAW, rate-dependent
#     44975-1  Q-T interval {ECG lead}      5,842 measured   median 396 ms   <- RAW
#     8636-3   Q-T interval corrected      21,156 measured   median 435 ms   <- QTc
#     76635-2  QTc, Bazett                 18,155 measured   median 446 ms   <- QTc
#     76634-5  QTc, Fridericia              4,379 measured   median 417 ms   <- QTc
#
# Rate correction is the entire content of "QTc". A raw QT of 500 ms at 50 bpm is normal and at
# 100 bpm is dangerous, so thresholding the uncorrected interval measures heart rate as much as
# repolarisation -- and heart rate is itself altered by many of the drugs under test, which turns
# the outcome into a partial proxy for the exposure. 47% of the measured rows in that first probe
# were uncorrected. Matching by LOINC code rather than by name makes the distinction explicit and
# unable to drift.
#
# BAZETT AND FRIDERICIA DISAGREE and both are kept. Bazett over-corrects at high heart rates:
# 2,523/18,155 = 13.9% of its values exceeded 500 ms against 215/4,379 = 4.9% for Fridericia. Both
# are standard and in routine clinical use, and dropping the one that flags more events would be
# choosing the formula by its yield. The disagreement is a sensitivity analysis to report, not a
# reason to pick a winner before looking.
# P6. 값 범위의 근거.
#   하한 500 ms  AHA/ACCF/HRS 권고의 상한 참고치는 남 450 / 여 460 ms 이고, 500 ms 초과가
#                torsade 위험 문턱으로 쓰인다. 성별 무관이므로 두 팔에서 같은 뜻을 갖는다.
#   상한 700 ms  기록된 최장 QT 는 700 ms 대이며 그 이상은 사실상 측정·단위·입력 오류다.
#                상한이 없으면 5,000 ms 같은 값이 사건으로 집계된다. `plausible_median_ms` 가
#                이 범위를 이미 정의하고 있었으나 개념 선택(aou_axis_discover)에만 쓰이고
#                사건 정의에는 적용되지 않았다. 이제 measurement_dates 가 적용한다.
QTC_MEASUREMENT = {
    "loinc_codes": ["8636-3", "76635-2", "76634-5"],
    "operator": ">",
    "threshold_ms": 500.0,
    # Any concept whose median value falls outside this window is not in milliseconds and is
    # dropped. The probe found two concepts with median 0 and p99 0-1 -- whatever they store, a
    # 500 ms threshold is meaningless against it, and they contributed 435 measured rows and zero
    # events. Silent inclusion of a wrong-unit concept is a diluted denominator.
    "plausible_median_ms": (200.0, 700.0),
    "note": "AHA/ACCF/HRS upper reference 450 ms (M) / 460 ms (F); >500 ms is the torsade-risk "
            "threshold and is sex-independent, so the event means one thing in both arms.",
}

# Lab-based definitions that already existed and are kept.
LAB_AXES = {
    "hyperkalemia": ("Potassium [Moles/volume] in Serum or Plasma", ">=", 5.5),
    "hypoglycemia": ("Glucose [Mass/volume] in Serum or Plasma", "<=", 54.0),
}

# ==================================================================================================
# THE AXIS SET.
#
# 16 canonical - 1 (serotonin_syndrome, no CDR representation) = 15.
#
# The four axes previously excluded -- hyperglycemia, thrombosis, myelosuppression, myotoxicity --
# are RESTORED. They were dropped on the reference-set likelihood ratio, which is a statement about
# how our model ranked a held-out set, not about whether All of Us can observe the event. All four
# are observable at volume (65,537 / 66,604 / 23,504 / ~5,000 after the fibromyalgia exclusion),
# and an axis the data supports should not be withheld because an earlier internal metric was
# unenthusiastic about it.
# ==================================================================================================
DROPPED = {
    "serotonin_syndrome":
        "the CDR contains 2 matching concepts totalling 36 people, and `Serotonin syndrome` is not "
        "a standard Condition concept at all. Serotonin syndrome is diagnosed clinically and "
        "almost never coded. No definition reaches the 85-event floor -- this is a property of "
        "All of Us, not of our seeds.",
}
CONDITION_AXES = sorted(INCLUDE)                        # 14, QTc excluded (Measurement)
ALL_AXES = sorted(set(CONDITION_AXES) | {"QTc"})        # 15


def compile_rules():
    """(include, exclude_global, exclude_axis) with every pattern compiled case-insensitively."""
    import re
    inc = {a: re.compile(p, re.I) for a, p in INCLUDE.items()}
    gex = [(re.compile(p, re.I), why) for p, why in EXCLUDE_GLOBAL]
    aex = {a: [(re.compile(p, re.I), why) for p, why in v if why] for a, v in EXCLUDE.items()}
    return inc, gex, aex


def classify(name: str, axis: str, rules=None):
    """NAME path: (included, reason) for a concept found by matching the axis include pattern.

    This is one of TWO ways a concept enters an axis, and the distinction matters when reading a
    verdict. `Hematochezia` returns False here -- correctly, its name contains none of the bleeding
    words -- and is nevertheless a kept bleeding concept, because it arrives by the other path.
    See classify_descendant."""
    inc, gex, aex = rules or compile_rules()
    if axis not in inc:
        return False, f"{axis} is not a Condition-domain axis"
    if not inc[axis].search(name):
        return False, "no include-pattern match"
    for rx, why in gex:
        if rx.search(name):
            return False, why
    for rx, why in aex.get(axis, []):
        if rx.search(name):
            return False, why
    return True, "included"


def classify_descendant(name: str, axis: str, rules=None):
    """HIERARCHY path: (included, reason) for a concept reached as a child of a kept concept.

    Include-matching is deliberately skipped -- being a descendant of an axis concept IS the
    inclusion argument, and requiring the name to match as well would defeat the point of
    expanding the hierarchy at all. `Hematochezia` (12,656 people) is the case that justifies the
    whole mechanism: it is unmistakably a bleed and its name says nothing the include pattern
    looks for.

    Every EXCLUSION still applies, and it has to: the hierarchy also imported `Ulcerative colitis`
    into gi_irritation and ~45,000 people of benign ectopy and bundle branch block into
    arrhythmia. Expansion without the exclusions re-applied is how a case definition quietly
    becomes a different one."""
    _, gex, aex = rules or compile_rules()
    for rx, why in gex:
        if rx.search(name):
            return False, why
    for rx, why in aex.get(axis, []):
        if rx.search(name):
            return False, why
    return True, "included (descendant of a kept concept)"


if __name__ == "__main__":
    rules = compile_rules()
    print(f"{len(ALL_AXES)} axes: {len(CONDITION_AXES)} Condition + 1 Measurement (QTc)")
    print(f"dropped: {sorted(DROPPED)}\n")
    # the concepts the discovery run showed us going the wrong way
    CASES = [
        ("Gastric ulcer without hemorrhage AND without perforation", "bleeding", False),
        ("Gastric ulcer without hemorrhage AND without perforation", "gi_irritation", True),
        ("Diabetic ketoacidosis without coma", "CNS_depression", False),
        ("Viral hepatitis B without hepatic coma", "CNS_depression", False),
        ("Glaucoma", "CNS_depression", False),
        ("Coma", "CNS_depression", True),
        ("Somnolence syndrome", "CNS_depression", True),
        ("Fibromyalgia", "myotoxicity", False),
        ("Polymyalgia rheumatica", "myotoxicity", False),
        ("Rhabdomyolysis", "myotoxicity", True),
        ("Drug-induced myopathy", "myotoxicity", True),
        ("Essential hypertension", "hypertension", False),
        ("Hypertensive crisis", "hypertension", True),
        ("Pulmonary hypertension", "hypertension", False),
        ("Old myocardial infarction", "thrombosis", False),
        ("Cerebral infarction", "thrombosis", False),
        ("Pulmonary embolism", "thrombosis", True),
        ("Acute deep vein thrombosis of lower limb", "thrombosis", True),
        ("Chronic gout of multiple sites without tophus due to renal impairment",
         "nephrotoxicity", False),
        ("Acute kidney injury", "nephrotoxicity", True),
        ("Acute tubular necrosis", "nephrotoxicity", True),
        ("Hematuria syndrome", "bleeding", True),
        ("Bleeding from nose", "bleeding", True),
        ("Hematuria co-occurrent and due to acute cystitis", "bleeding", False),
        ("Antepartum hemorrhage", "bleeding", False),
        ("Gastroesophageal reflux disease without esophagitis", "gi_irritation", False),
        ("Acute gastritis", "gi_irritation", True),
        ("Alcoholic gastritis", "gi_irritation", False),
        ("Hyperglycemia due to type 2 diabetes mellitus", "hyperglycemia", False),
        ("Drug-induced hyperglycemia", "hyperglycemia", True),
        ("Hypoglycemia due to type 2 diabetes mellitus", "hypoglycemia", True),
        ("Reactive hypoglycemia", "hypoglycemia", False),
        ("Immune thrombocytopenia", "myelosuppression", False),
        ("Drug-induced neutropenia", "myelosuppression", True),
        ("Heparin-induced thrombocytopenia", "myelosuppression", True),
        ("Septic shock", "hypotension", False),
        ("Drug-induced hypotension", "hypotension", True),
        ("Orthostatic hypotension", "hypotension", True),
        ("Familial long QT syndrome", "arrhythmia", False),
        ("Glasgow coma scale finding", "CNS_depression", False),
        # --- caught by the first live CDR build, 2026-08-17 ---
        ("Pulmonary embolism with pulmonary infarction", "thrombosis", True),
        ("Chronic pulmonary embolism", "thrombosis", True),
        ("Cerebral infarction due to embolism of middle cerebral artery", "thrombosis", False),
        ("Acute non-ST segment elevation myocardial infarction", "thrombosis", False),
        ("Preinfarction syndrome", "thrombosis", False),
        ("Acute-on-chronic renal failure", "nephrotoxicity", True),
        ("Acute renal impairment", "nephrotoxicity", True),
        ("Renal impairment", "nephrotoxicity", False),
        ("Chronic gouty nephropathy", "nephrotoxicity", False),
        ("Gestational diabetes mellitus", "bleeding", False),
        ("Esophageal varices without bleeding", "bleeding", False),
        ("Malignant essential hypertension", "hypertension", False),
        ("Intracranial hypotension", "hypotension", False),
        ("Sedative withdrawal", "CNS_depression", False),
        ("Volkmann ischemic contracture following traumatic compartment syndrome",
         "myotoxicity", False),
    ]
    # THE HIERARCHY PATH HAS ITS OWN CASES. classify() answers "does this NAME look like the
    # axis"; classify_descendant() answers "may this child of a kept concept stay". Asserting a
    # hierarchy case against classify() fails for the right reason and tells you nothing.
    DESC_CASES = [
        ("Hematochezia", "bleeding", True),                 # the case that justifies expansion
        ("Anemia due to chronic blood loss", "bleeding", False),
        ("Ulcerative colitis", "gi_irritation", False),
        ("Crohn disease of ileum", "gi_irritation", False),
        ("Ventricular premature complex", "arrhythmia", False),
        ("Atrial premature complex", "arrhythmia", False),
        ("Premature beats", "arrhythmia", False),
        ("Right bundle branch block", "arrhythmia", False),
        ("Left bundle branch block", "arrhythmia", False),
        ("Sick sinus syndrome", "arrhythmia", False),
        ("Conduction disorder of the heart", "arrhythmia", False),
        ("Gestational diabetes mellitus", "bleeding", False),
        ("Complete atrioventricular block", "arrhythmia", True),
        ("Deep venous thrombosis of leg", "thrombosis", True),
        # --- caught by the third live CDR build, 2026-08-17 ---
        ("Long QT syndrome", "arrhythmia", False),          # QTc leaking back in via a side door
        ("Torsades de pointes", "arrhythmia", True),
        ("Multiple premature ventricular complexes", "arrhythmia", False),   # plural form
        ("Chronic ulcerative pancolitis", "gi_irritation", False),           # UC, not "colitis"
        ("Gastroenteritis", "gi_irritation", False),
        ("Ulcer of esophagus", "gi_irritation", True),
        ("Ulceration of intestine", "gi_irritation", True),                  # NSAID enteropathy
        ("Nephritic syndrome", "bleeding", False),
        ("Thrombosed external hemorrhoids", "thrombosis", False),
        ("Lymphocytopenia", "myelosuppression", False),
        ("Neutropenic disorder", "myelosuppression", True),
    ]
    bad = []
    for nm, ax, want in DESC_CASES:
        got, why = classify_descendant(nm, ax, rules)
        if got != want:
            bad.append(f"  DESCENDANT {'want IN ' if want else 'want OUT'}  {ax:<22} {nm!r}\n"
                       f"            got {'IN' if got else 'OUT'} -- {why}")
    for nm, ax, want in CASES:
        got, why = classify(nm, ax, rules)
        if got != want:
            bad.append(f"  {'want IN ' if want else 'want OUT'}  {ax:<24} {nm!r}\n"
                       f"            got {'IN' if got else 'OUT'} -- {why}")
    print(f"rule regression: {len(CASES)} name-path + {len(DESC_CASES)} hierarchy-path cases")
    if bad:
        print(f"\n{len(bad)} FAILURE(S):")
        print("\n".join(bad))
        raise SystemExit(1)
    print("all pass")
