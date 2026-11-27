"""
build_rx_prevalence.py — real-prescription-frequency adapter for the "widely-used" sieve.

Source: ClinCalc DrugStats "Top 200 Drugs of 2023" (https://clincalc.com/DrugStats/Top200Drugs.aspx),
derived from the Medical Expenditure Panel Survey (MEPS 2014-2023, AHRQ). The full ranked table is
embedded verbatim below (RAW_CLINCALC) so this crosswalk is reproducible from the repo with no live
fetch and the provenance is auditable.

What it does:
  * splits combination products ("Hydrochlorothiazide; Lisinopril") on ';' and credits EACH ingredient
    with that product's prescription volume, then SUMS across every product an ingredient appears in
    (so lisinopril's total = mono lisinopril + all lisinopril-containing combos);
  * crosswalks each ClinCalc ingredient name to our drug_id via drug.parquet, PRIMARY-name first then
    synonyms then a salt-suffix retry (dextroamphetamine saccharate -> dextroamphetamine), to avoid
    unioning the wrong ingredient's volume. A drug is stored under MULTIPLE ids in drug.parquet (a
    CHEMBL id AND a DRUGBANK/RxNorm id sharing one primary name) and the candidate graph may key on
    EITHER, so the real Rx count is credited to ALL id-variants of the matched name — crediting only
    one id would leave the id the pipeline actually consumes at rx_count=0 (it did, for the GLP-1s /
    insulins / other biologics whose graph node is the DRUGBANK id);
  * rx_count is SUMMED across products (fill events are additive); rx_patients is the MAX product-level
    patient count per ingredient (a conservative unique-patient floor — summing would double-count a
    person on both a mono drug and its fixed-dose combo);
  * writes optimuskg/derived/drug_rx_prevalence.csv (drug_id, name, rx_count, rx_patients) — the exact
    adapter filter_candidates.build_widely_used OVERLAYS on the drug.parquet proxy (a drug in this
    table gets its real Rx count; every drug NOT in the top-200 keeps the proxy verdict).

CAVEAT (stated honestly): this is the top ~200 ingredients only. It upgrades the widely-used signal
for the highest-volume drugs; the rest still rely on the marketed-breadth proxy. A drug's ABSENCE here
means "not top-200", NOT "not used" — hence overlay (not replace).

Run: .venv/bin/python scripts/build_rx_prevalence.py
"""
from __future__ import annotations

import json
import re
from collections import defaultdict, Counter
from pathlib import Path

import numpy as np
import pandas as pd

HOME = Path(__file__).resolve().parent.parent
DRUG_PARQUET = HOME / "optimuskg" / "nodes" / "drug.parquet"
DERIVED = HOME / "optimuskg" / "derived"
RAW_OUT = DERIVED / "clincalc_top200_2023.csv"        # raw source table (data; gitignored)
OUT = DERIVED / "drug_rx_prevalence.csv"              # the adapter filter_candidates consumes

# rank|ingredient(s, ';'-joined for combos)|total_prescriptions|total_patients  (ClinCalc Top 200 of 2023)
RAW_CLINCALC = """
1|Atorvastatin|115271514|29359439
2|Metformin|85685925|20439610
3|Levothyroxine|80930390|18222687
4|Lisinopril|76055039|18501311
5|Amlodipine|68743650|17890210
6|Metoprolol|59547256|14849955
7|Albuterol|59546183|19491794
8|Losartan|56174734|14084276
9|Gabapentin|45964505|11372821
10|Omeprazole|45290895|12767473
11|Sertraline|42578018|9388487
12|Rosuvastatin|42103429|11790764
13|Pantoprazole|37101751|9335363
14|Escitalopram|37088584|8758483
15|Dextroamphetamine; Dextroamphetamine Saccharate; Amphetamine; Amphetamine Aspartate|32566892|4718419
16|Hydrochlorothiazide|31775977|8891444
17|Bupropion|30349390|6316963
18|Fluoxetine|27518944|5723737
19|Semaglutide|25954066|5453051
20|Montelukast|25893501|6495486
21|Trazodone|24708571|5601459
22|Simvastatin|24585762|6448427
23|Amoxicillin|23510711|18545966
24|Tamsulosin|22898080|6660839
25|Acetaminophen; Hydrocodone|21506768|7545384
26|Fluticasone|21041607|8198679
27|Meloxicam|20703689|6804169
28|Apixaban|19829711|4903848
29|Furosemide|19138347|5488921
30|Insulin Glargine|18424802|4007889
31|Duloxetine|18067156|4261516
32|Ibuprofen|17525800|9910191
33|Famotidine|16883437|5210639
34|Empagliflozin|16744581|3796361
35|Carvedilol|16566781|4288833
36|Tramadol|16010294|4995781
37|Alprazolam|15881366|3296320
38|Prednisone|15794243|9128022
39|Hydroxyzine|15272377|4112936
40|Buspirone|15229212|3587235
41|Clopidogrel|15227565|4090131
42|Glipizide|15173475|3896020
43|Citalopram|14769554|3176952
44|Potassium Chloride|14514606|4177294
45|Allopurinol|14311839|3349088
46|Aspirin|14095181|5257546
47|Cyclobenzaprine|13973843|5283574
48|Ergocalciferol|13705855|4459410
49|Oxycodone|13502066|5654494
50|Methylphenidate|13248734|2350510
51|Venlafaxine|13234839|2973726
52|Spironolactone|12777045|3515708
53|Ondansetron|12503157|6097220
54|Zolpidem|11424127|2405571
55|Cetirizine|11399497|3931282
56|Estradiol|11289112|3347560
57|Pravastatin|11060711|3160612
58|Hydrochlorothiazide; Lisinopril|10986814|2395399
59|Lamotrigine|10895178|2048990
60|Quetiapine|10655017|1940616
61|Fluticasone; Salmeterol|10648080|2739984
62|Clonazepam|10614830|2195742
63|Dulaglutide|10358270|2228365
64|Azithromycin|10337595|8348688
65|Hydrochlorothiazide; Losartan|9882017|2369334
66|Amoxicillin; Clavulanate|9831525|7511826
67|Latanoprost|9792338|2715551
68|Cholecalciferol|9737465|3328507
69|Propranolol|9699272|2436578
70|Ezetimibe|9686244|2860227
71|Topiramate|9619219|2029275
72|Paroxetine|9577610|1753057
73|Diclofenac|9438696|3411516
74|Budesonide; Formoterol|9346242|2269426
75|Atenolol|9235305|2669869
76|Lisdexamfetamine|9134058|1477908
77|Doxycycline|8823028|5847755
78|Pregabalin|8644140|1726535
79|Ethinyl Estradiol; Norethindrone|8611956|2206708
80|Glimepiride|8459350|2078077
81|Tizanidine|8292865|2502146
82|Clonidine|8128031|1740033
83|Fenofibrate|8093230|1938765
84|Insulin Lispro|8053451|1834930
85|Valsartan|7983441|2158502
86|Cephalexin|7869737|5838328
87|Baclofen|7753150|1590627
88|Rivaroxaban|7743941|1936505
89|Ferrous Sulfate|7699088|2668685
90|Amitriptyline|7568933|1658411
91|Finasteride|7546064|2365922
92|Dapagliflozin|7444831|1793760
93|Acetaminophen; Oxycodone|7283471|2355340
94|Folic Acid|7276938|2168940
95|Aripiprazole|7197548|1608575
96|Olmesartan|7175746|1957158
97|Ethinyl Estradiol; Norgestimate|7175433|1866523
98|Valacyclovir|7121821|2794911
99|Mirtazapine|6977141|1616829
100|Lorazepam|6963899|2048781
101|Levetiracetam|6904402|1111637
102|Insulin Aspart|6835070|1683030
103|Naproxen|6808486|3219878
104|Cyanocobalamin|6727915|2081388
105|Loratadine|6699690|2271288
106|Diltiazem|6562727|1869478
107|Sumatriptan|6484249|2083076
108|Triamcinolone|6476980|4343165
109|Hydralazine|6327003|1863936
110|Tirzepatide|6310173|1324240
111|Celecoxib|6190143|2201329
112|Acetaminophen|5984654|3351953
113|Alendronate|5876378|1928468
114|Oxybutynin|5874390|1572156
115|Hydrochlorothiazide; Triamterene|5806865|1619114
116|Warfarin|5793664|1369433
117|Progesterone|5570117|1431497
118|Fluticasone; Umeclidinium; Vilanterol|5533174|1137243
119|Testosterone|5337521|1320614
120|Nifedipine|5318746|1327349
121|Methocarbamol|5288774|2566436
122|Benzonatate|5225510|3848465
123|Sitagliptin|5171309|1377092
124|Chlorthalidone|5041667|1459485
125|Isosorbide|5038468|1347588
126|Donepezil|4919269|1249510
127|Dexmethylphenidate|4826840|944279
128|Sulfamethoxazole; Trimethoprim|4667341|3025952
129|Clobetasol|4643351|2351795
130|Methotrexate|4611809|1103153
131|Hydroxychloroquine|4438796|1199079
132|Lovastatin|4392660|1167788
133|Pioglitazone|4381830|1045289
134|Irbesartan|4225718|1003836
135|Methylprednisolone|4190064|3315587
136|Norethindrone|4162876|1470696
137|Meclizine|4086408|1598165
138|Ethinyl Estradiol; Levonorgestrel|4052882|1217443
139|Fluticasone; Vilanterol|4032315|731680
140|Ketoconazole|3987777|1837309
141|Thyroid|3945403|793936
142|Azelastine|3932233|1790839
143|Nitrofurantoin|3917548|2471873
144|Adalimumab|3900241|591018
145|Memantine|3853517|1033550
146|Prednisolone|3839256|2456200
147|Esomeprazole|3828168|1097633
148|Docusate|3798215|1680843
149|Clindamycin|3775741|2471485
150|Acyclovir|3766454|1117946
151|Sildenafil|3760682|1215572
152|Insulin Degludec|3663825|907113
153|Insulin Detemir|3584061|817923
154|Drospirenone; Ethinyl Estradiol|3566507|880241
155|Ciprofloxacin|3513623|2777272
156|Morphine|3500073|647436
157|Insulin Human; Insulin Isophane Human|3487065|540782
158|Levocetirizine|3461897|982120
159|Nirmatrelvir; Ritonavir|3453516|3261698
160|Valproate|3442917|625116
161|Atomoxetine|3431315|755464
162|Budesonide|3366337|890477
163|Tiotropium|3305177|731805
164|Melatonin|3256782|728331
165|Cefdinir|3168051|2519650
166|Doxepin|3122267|604157
167|Olanzapine|3091702|591423
168|Phentermine|3003107|1074539
169|Ofloxacin|2987657|2127082
170|Ethinyl Estradiol; Etonogestrel|2987624|690197
171|Mupirocin|2982603|2180313
172|Benazepril|2965135|712858
173|Timolol|2946884|823663
174|Magnesium Salts|2903672|821090
175|Fluconazole|2871500|2079348
176|Risperidone|2865210|586343
177|Verapamil|2819767|632561
178|Linaclotide|2817174|720731
179|Cyclosporine|2796137|1250521
180|Doxazosin|2735065|765542
181|Albuterol; Ipratropium|2727765|788302
182|Hydrocortisone|2711652|1381068
183|Diazepam|2711267|902266
184|Telmisartan|2693425|661282
185|Carbamazepine|2687079|512106
186|Amlodipine; Benazepril|2681344|770245
187|Lithium|2680151|464216
188|Evolocumab|2633257|457388
189|Desvenlafaxine|2585138|491566
190|Dorzolamide|2569413|609942
191|Nebivolol|2568389|844304
192|Dicyclomine|2561309|1016843
193|Torsemide|2545175|700275
194|Anastrozole|2536493|670491
195|Enalapril|2507125|594999
196|Polyethylene Glycol 3350|2491296|1215999
197|Tretinoin|2454022|1349696
198|Tadalafil|2443768|911096
199|Sacubitril; Valsartan|2442361|657646
200|Calcium|2427416|763301
""".strip()

# salt/ester suffixes to strip on a 2nd-chance ingredient match (base drug is the same chemical entity)
_SALT_SUFFIX = re.compile(
    r"\b(saccharate|aspartate|sulfate|sulphate|hydrochloride|hydrobromide|besylate|maleate|mesylate|"
    r"succinate|fumarate|tartrate|citrate|phosphate|sodium|potassium|calcium|magnesium|hcl|"
    r"acetate|bitartrate|dihydrate|monohydrate|hemihydrate)\b", re.I)


def _load_props(v):
    return v if isinstance(v, dict) else (json.loads(v) if isinstance(v, str) else {})


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", str(s).strip().lower())


def parse_clincalc() -> pd.DataFrame:
    rows = []
    for ln in RAW_CLINCALC.splitlines():
        ln = ln.strip()
        if not ln:
            continue
        rank, name, rx, pts = ln.split("|")
        rows.append((int(rank), name.strip(), int(rx), int(pts)))
    return pd.DataFrame(rows, columns=["rank", "product", "total_rx", "total_patients"])


def build_drug_indexes():
    """Return (name2ids[name-> [all ids]], syn2id[syn->one id], id2name).
    drug.parquet stores some drugs under MULTIPLE ids (e.g. a CHEMBL id AND a DRUGBANK id sharing one
    primary name), and the candidate graph may key on either, so a normalized name must map to ALL of
    its id-variants — crediting only the first-seen id would leave the id the pipeline actually uses at
    rx_count=0. Synonyms map to one representative id (first-seen), later expanded to that drug's full
    id-variant set via its primary name."""
    dp = pd.read_parquet(DRUG_PARQUET)
    name2ids: dict[str, list] = defaultdict(list)
    syn2id: dict[str, str] = {}
    id2name: dict[str, str] = {}
    props_col = dp["properties"].map(_load_props)
    # pass 1: primary names (authoritative) -> every id sharing that name
    for did, props in zip(dp["id"].tolist(), props_col.tolist()):
        nm = props.get("name")
        id2name[did] = nm or ""
        if isinstance(nm, str) and nm.strip():
            name2ids[_norm(nm)].append(did)
    # pass 2: synonyms + trade names (only if not already a primary name), first-seen wins
    for did, props in zip(dp["id"].tolist(), props_col.tolist()):
        for k in ("synonyms", "trade_names"):
            v = props.get(k)
            vals = v if isinstance(v, (list, tuple, np.ndarray)) else ([v] if isinstance(v, str) else [])
            for s in vals:
                s = _norm(s)
                if s and s not in name2ids and s not in syn2id:
                    syn2id[s] = did
    return name2ids, syn2id, id2name


def _expand_syn(rep: str, name2ids: dict, id2name: dict) -> list:
    """A synonym points at one id; return every id sharing that drug's primary name."""
    pn = _norm(id2name.get(rep, ""))
    return name2ids.get(pn, [rep]) if pn else [rep]


def match_ingredient(tok: str, name2ids: dict, syn2id: dict, id2name: dict) -> list:
    """Return the LIST of all drug_ids representing this ClinCalc ingredient (all id-variants)."""
    tok = _norm(tok)
    if not tok:
        return []
    if tok in name2ids:
        return name2ids[tok]
    if tok in syn2id:
        return _expand_syn(syn2id[tok], name2ids, id2name)
    base = _norm(_SALT_SUFFIX.sub("", tok))            # salt-suffix retry
    if base != tok and base:
        if base in name2ids:
            return name2ids[base]
        if base in syn2id:
            return _expand_syn(syn2id[base], name2ids, id2name)
    return []


def main() -> None:
    cc = parse_clincalc()
    DERIVED.mkdir(parents=True, exist_ok=True)
    cc.to_csv(RAW_OUT, index=False)
    print(f"[rx] parsed {len(cc)} ClinCalc products (2023 MEPS/AHRQ) -> {RAW_OUT.name}", flush=True)

    name2ids, syn2id, id2name = build_drug_indexes()
    rx_by_id: dict[str, float] = defaultdict(float)
    pts_by_id: dict[str, float] = defaultdict(float)
    unmatched: Counter = Counter()
    matched_tokens = 0
    total_tokens = 0
    for product, rx, pts in zip(cc["product"], cc["total_rx"], cc["total_patients"]):
        for tok in str(product).split(";"):
            tok = tok.strip()
            if not tok:
                continue
            total_tokens += 1
            ids = match_ingredient(tok, name2ids, syn2id, id2name)
            if not ids:
                unmatched[tok] += 1
                continue
            matched_tokens += 1
            for did in ids:                          # credit EVERY id-variant of this drug
                rx_by_id[did] += float(rx)           # prescriptions are additive across products
                pts_by_id[did] = max(pts_by_id[did], float(pts))   # patients: max product = unique floor
                                                     # (summing would double-count mono+combo switchers)

    out = pd.DataFrame(
        [(did, id2name.get(did, ""), rx_by_id[did], pts_by_id[did]) for did in rx_by_id],
        columns=["drug_id", "name", "rx_count", "rx_patients"],
    ).sort_values("rx_count", ascending=False)
    out.to_csv(OUT, index=False)

    print(f"[rx] matched {matched_tokens}/{total_tokens} ingredient tokens -> "
          f"{len(out)} distinct drug_ids", flush=True)
    if unmatched:
        print(f"[rx] {len(unmatched)} unmatched tokens (kept out of adapter): "
              + ", ".join(f"{t}" for t, _ in unmatched.most_common()))
    print(f"[rx] wrote {OUT}")
    print("[rx] top 8 by summed prescriptions:")
    for _, r in out.head(8).iterrows():
        print(f"    {r['name'][:28]:<28} rx={int(r['rx_count']):>12,}  patients={int(r['rx_patients']):>11,}")


if __name__ == "__main__":
    main()
