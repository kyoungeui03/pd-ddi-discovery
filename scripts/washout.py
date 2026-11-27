"""Per-drug washout for the All of Us exposure window — DUET's convention, extended to our drugs.

SINGLE SOURCE OF TRUTH IS DUET. Its `WASHOUT_DAYS` table (protocol.py in github.com/kyoungeui03/duet-cyp2c19) is used
verbatim wherever it has an entry; nothing here overrides it. This file only ADDS the ingredients
that appear in our candidate list and are absent there, under the identical rule:

    washout_days = round(5 x t1/2)  in days, floored at 1

WHY 5 x t1/2. After five elimination half-lives ~94-97% of the drug is gone, so its effect is taken
to have worn off. This is the VUMC convention DUET already uses; keeping it identical means the two
halves of the project define "still exposed" the same way.

WHICH HALF-LIFE, following DUET's rule exactly:
  * the terminal/effective half-life of the moiety that governs persistence of the RELEVANT effect;
  * a long-lived ACTIVE METABOLITE where one governs (chlordiazepoxide -> desmethyldiazepam,
    leflunomide -> teriflunomide, famciclovir -> penciclovir);
  * the STEADY-STATE value for drugs that accumulate on chronic dosing.

NOT MODELLED, same as DUET: enzyme induction/de-induction, and irreversible (mechanism-based)
inhibition where the effect outlives the drug. `disulfiram` is the visible casualty here — it
inactivates ALDH irreversibly and the effect persists ~14 days while its own t1/2 is hours. It is
entered at 14 days as an explicit, flagged exception rather than at 1 day, because entering the
elimination half-life would be knowingly wrong for the only thing the drug is used for. Every other
entry is mechanical 5 x t1/2.

TOPICAL / NON-ABSORBED agents (chlorhexidine, ciclopirox, imiquimod, oxiconazole, lactulose,
sevelamer, bimatoprost, tafluprost) get 1 day: systemic exposure is negligible, so a systemic
interaction window is not meaningful for them. They are kept in the list rather than dropped so the
funnel shows them being tested and failing on their merits.
"""
from __future__ import annotations
import sys
from pathlib import Path

_DUET = Path.home() / "DUET" / "scripts"
if _DUET.exists():
    sys.path.insert(0, str(_DUET))
try:
    from depth_v2_horizon import WASHOUT_DAYS as DUET_WASHOUT, DEFAULT_WASHOUT
except Exception:                                     # DUET not checked out on this machine
    DUET_WASHOUT, DEFAULT_WASHOUT = {}, 5

BUFFER_DAYS = 14        # post-exposure event-ascertainment buffer, layered ON TOP of the washout

# Ingredients in our candidate list that DUET does not carry. round(5 x t1/2), floor 1.
EXTRA_WASHOUT: dict[str, int] = {
    # --- weeks: very long terminal half-life ---
    "dutasteride": 175,      # t1/2 ~5 weeks
    "leflunomide": 80,       # teriflunomide (active) ~15-18 d
    "perampanel": 22,        # t1/2 ~105 h
    "chlordiazepoxide": 21,  # desmethyldiazepam (active) ~100 h governs; parent 5-30 h
    "atovaquone": 15,        # t1/2 ~2.9 d
    "azithromycin": 14,      # tissue t1/2 ~68 h
    "disulfiram": 14,        # EXCEPTION: irreversible ALDH inactivation; effect ~14 d, t1/2 hours
    # --- days ---
    "rilpivirine": 10,       # t1/2 ~50 h
    "tafamidis": 10,         # t1/2 ~49 h
    "bosutinib": 7,          # t1/2 ~34 h
    "thiothixene": 7,        # t1/2 ~34 h
    "mirtazapine": 6,        # t1/2 20-40 h
    "dapsone": 5,            # t1/2 20-30 h
    "iloperidone": 5,        # t1/2 18-33 h
    "hydroxyzine": 4,        # t1/2 ~20 h (29 h in the elderly)
    "mifepristone": 4,       # t1/2 ~18 h (distribution); terminal longer
    "topiramate": 4,         # t1/2 ~21 h
    "clozapine": 3,          # t1/2 ~12 h (range 6-26)
    "darunavir": 3,          # t1/2 ~15 h boosted
    "felodipine": 3,         # t1/2 11-16 h
    "indapamide": 3,         # t1/2 ~14 h
    "linagliptin": 3,        # effective t1/2 ~12 h (terminal >100 h is not the acting moiety)
    "maraviroc": 3,          # t1/2 14-18 h
    "metolazone": 3,         # t1/2 ~14 h
    "benazepril": 2,         # benazeprilat (active) ~10-11 h effective
    "candesartan": 2,        # t1/2 ~9 h
    "dofetilide": 2,         # t1/2 ~10 h
    "perphenazine": 2,       # t1/2 9-12 h
    "pramipexole": 2,        # t1/2 8-12 h
    "umeclidinium": 2,       # t1/2 ~11 h
    "zafirlukast": 2,        # t1/2 ~10 h
    # --- floor: 5 x t1/2 is under a day ---
    "acetaminophen": 1,      # 2-3 h
    "amoxicillin": 1,        # 1-1.5 h
    "atropine": 1,           # 2-4 h
    "cefadroxil": 1,         # ~1.5 h
    "cefixime": 1,           # 3-4 h
    "ciprofloxacin": 1,      # ~4 h
    "epinephrine": 1,        # ~2 min
    "famciclovir": 1,        # penciclovir (active) 2-3 h
    "hydrocortisone": 1,     # 1.5-2 h
    "hydroxyurea": 1,        # ~3.5 h
    "ipratropium": 1,        # ~2 h
    "isoniazid": 1,          # 1-4 h (acetylator dependent)
    "lovastatin": 1,         # ~3 h
    "methylprednisolone": 1,  # 2-3 h
    "metoclopramide": 1,     # 5-6 h
    "nifedipine": 1,         # ~2 h (ER effective ~7 h)
    "pentoxifylline": 1,     # ~1 h
    "prednisone": 1,         # 2-3 h
    "prilocaine": 1,         # ~1.6 h
    "prochlorperazine": 1,   # 6-8 h
    "rotigotine": 1,         # ~5-7 h after patch removal
    "salmeterol": 1,         # ~5.5 h
    "scopolamine": 1,        # ~4.5 h
    "tetrabenazine": 1,      # ~5 h
    "tobramycin": 1,         # 2-3 h
    "triazolam": 1,          # 1.5-5.5 h
    # --- topical / non-absorbed: no meaningful systemic window ---
    "bimatoprost": 1, "chlorhexidine": 1, "ciclopirox": 1, "imiquimod": 1,
    "lactulose": 1, "oxiconazole": 1, "sevelamer": 1, "tafluprost": 1,


    # ---------------- third pass: scenarios S2/S3 ingredients. round(5 x t1/2), floor 1 ---------
    "teriflunomide": 80, "istradefylline": 17, "cabergoline": 14, "sirolimus": 13,
    "relugolix": 13, "cannabidiol": 12, "anastrozole": 10, "letrozole": 9,
    "everolimus": 6, "dronabinol": 6, "elacestrant": 6, "amphetamine": 2,
    "exemestane": 5, "ospemifene": 5, "mycophenolate mofetil": 4, "estazolam": 4,
    "lemborexant": 4, "oxcarbazepine": 3, "alprazolam": 3, "macitentan": 3,
    "olaparib": 3, "riociguat": 3, "suvorexant": 3, "desvenlafaxine": 3,
    "levomilnacipran": 3, "aripiprazole": 15, "aripiprazole lauroxil": 60,
    "brexpiprazole": 19, "risperidone": 4, "ziprasidone": 2, "asenapine maleate": 5,
    "apixaban": 3, "rivaroxaban": 2, "methotrexate": 2, "valproic acid": 3,
    "lacosamide": 3, "brivaracetam": 2, "rufinamide": 2, "zonisamide": 13,
    "pregabalin": 2, "gabapentin enacarbil": 2, "dalfampridine": 2, "riluzole": 3,
    "buprenorphine": 8, "fentanyl": 2, "codeine": 1, "methocarbamol": 1,
    "baclofen": 1, "chlorzoxazone": 1, "tadalafil": 4, "silodosin": 3,
    "telmisartan": 5, "olmesartan": 3, "candesartan cilexetil": 2, "azilsartan medoxomil": 2,
    "enalapril": 2, "trandolapril": 4, "sacubitril": 2, "amlodipine": 9,
    "nisoldipine": 2, "atenolol": 2, "nadolol": 5,
    "propranolol": 1, "clonidine": 3, "minoxidil": 1, "droxidopa": 1,
    "hydrochlorothiazide": 2, "amiloride": 2, "triamterene": 1, "bumetanide": 1,
    "ethacrynic acid": 1, "acetazolamide": 3, "potassium chloride": 1,
    "sitagliptin": 3, "nateglinide": 1, "repaglinide": 1, "acarbose": 1,
    "exenatide": 1, "liraglutide": 3, "tirzepatide": 24, "febuxostat": 2,
    "allopurinol": 5, "obeticholic acid": 4, "ursodiol": 1, "rifaximin": 1,
    "lubiprostone": 1, "eluxadoline": 8, "tenapanor": 1, "polyethylene glycol": 1,
    "magnesium oxide": 1, "magnesium carbonate": 1, "calcium acetate": 1,
    "dexlansoprazole": 1, "acyclovir": 1, "emtricitabine": 2, "etravirine": 8,
    "ritonavir": 1, "albendazole": 2, "sulfadiazine": 2, "cefdinir": 1,
    "ofloxacin": 2, "imipenem": 1, "tazobactam": 1, "vancomycin": 1,
    "nystatin": 1, "econazole": 1, "acetylcysteine": 2, "caffeine": 1,
    "dextromethorphan": 1, "desloratadine": 6, "azelastine": 5, "zileuton": 1,
    "roflumilast": 6, "formoterol": 3, "vilanterol": 5, "elexacaftor": 5,
    "tezacaftor": 3, "levocarnitine": 4, "niacin": 1, "fenofibric acid": 4,
    "isosorbide mononitrate": 1, "isosorbide dinitrate": 1, "nitroglycerin": 1,
    "lidocaine": 1, "pramoxine": 1, "sumatriptan": 1, "ubrogepant": 2,
    "methimazole": 1, "finasteride": 2, "testosterone": 1, "testosterone cypionate": 2,
    "testosterone enanthate": 2, "teriparatide": 1, "drospirenone": 7,
    "levonorgestrel": 6, "vibegron": 12, "dasatinib": 1, "ibrutinib": 1,
    "abemaciclib": 4, "palbociclib": 6, "upadacitinib": 3, "pomalidomide": 2,
    "lenalidomide": 1, "decitabine": 1, "fluorouracil": 1, "tipiracil": 1,
    "aprepitant": 3, "butalbital": 15,
    "esketamine": 2,          # t1/2 7-12 h
    "eszopiclone": 1,         # t1/2 ~6 h
    "midazolam": 1,           # t1/2 1.5-2.5 h
    "opicapone": 1,           # t1/2 1-2 h (COMT inhibition outlasts it; not modelled, as with DUET)
    "pirfenidone": 1,         # t1/2 ~3 h
    "pitolisant": 2,          # t1/2 10-12 h
    "ramelteon": 1,           # t1/2 1-2.6 h
    "selexipag": 2,           # active metabolite ACT-333679 ~8 h
    "sulfadiazine, silver": 1,  # topical
    # topical / inhaled / ophthalmic corticosteroids and locals: negligible systemic window
    "beclomethasone dipropionate": 1, "budesonide": 1, "ciclesonide": 1,
    "flunisolide": 1, "mometasone": 1, "dexamethasone": 1, "prednisolone": 1,
    "hydrocortisone butyrate": 1, "desoximetasone": 1, "difluprednate": 1,
    "fluocinolone acetonide": 1, "fluocinonide": 1, "fluorometholone": 1,
    "loteprednol etabonate": 1, "crisaborole": 1, "pimecrolimus": 1,
    "calcipotriene": 1, "bacitracin": 1, "ammonium lactate": 1, "nepafenac": 1,
    "latanoprostene bunod": 1, "lifitegrast": 1, "silver": 1,
    "oxaprozin": 11, "piroxicam": 10, "armodafinil": 3, "dextroamphetamine": 3,
    # ---------------- second pass: ingredients carried only by the local half-life table --------
    "ethosuximide": 11,      # t1/2 50-60 h
    "acitretin": 10,         # t1/2 ~49 h (etretinate re-esterification not modelled)
    "aspirin": 10,           # EXCEPTION, see note below
    "olodaterol": 9,         # t1/2 ~45 h
    "lamotrigine": 6,        # t1/2 25-33 h
    "nevirapine": 6,         # steady-state t1/2 25-30 h (autoinduces from ~45 h)
    "ezetimibe": 5,          # t1/2 ~22 h
    "nabumetone": 5,         # 6-MNA (active) ~24 h
    "fenofibrate": 4,        # fenofibric acid ~20 h
    "meloxicam": 4,          # t1/2 ~20 h
    "deferasirox": 3,        # t1/2 8-16 h
    "empagliflozin": 3,      # t1/2 ~12.4 h
    "promethazine": 3,       # t1/2 10-19 h
    "ramipril": 3,           # ramiprilat (active) effective 13-17 h
    "spironolactone": 3,     # canrenone (active) ~16.5 h
    "sulindac": 3,           # sulindac sulfide (active) ~16.4 h
    "benzonatate": 2,        # t1/2 ~8 h
    "bisoprolol": 2,         # t1/2 9-12 h
    "dipyridamole": 2,       # terminal t1/2 ~10-12 h
    "rivastigmine": 2,       # AChE inhibition ~10 h governs; parent t1/2 ~1.5 h
    "ampicillin": 1,         # ~1 h
    "betamethasone": 1,      # t1/2 ~5.6 h (biological effect longer, not modelled)
    "ceftazidime": 1,        # ~2 h
    "etodolac": 1,           # ~7 h
    "ibuprofen": 1,          # ~2 h
    "indomethacin": 1,       # ~4.5 h
    "linezolid": 1,          # ~5 h
    "meropenem": 1,          # ~1 h
    "misoprostol": 1,        # misoprostol acid 20-40 min
    "nitrofurantoin": 1,     # 20-60 min
    "pindolol": 1,           # 3-4 h
    "propylthiouracil": 1,   # t1/2 1-2 h (thyroid effect outlasts it; no thyroid axis here)
    "simvastatin": 1,        # ~2 h
    "timolol": 1,            # ~4 h
    # topical / ophthalmic
    "alclometasone": 1, "brinzolamide": 1, "clotrimazole": 1, "desonide": 1,
    "dorzolamide": 1, "halobetasol": 1, "latanoprost": 1, "permethrin": 1,
    "tazarotene": 1, "travoprost": 1,

    # ==============================================================================================
    # 2026-08-17 ADDITION -- the 78 ingredients the re-exported AoU candidate list brought in.
    #
    # Same rule as everything above: round(5 x t1/2) days, floored at 1, half-life taken from FDA
    # labelling for the moiety that governs persistence of the effect. Three categories are called
    # out explicitly because taking the parent half-life would be knowingly wrong for them:
    #
    #   ACTIVE METABOLITE GOVERNS -- the parent clears fast and a longer-lived metabolite carries
    #     the pharmacology (tamoxifen, imatinib, doxepin, venlafaxine, naltrexone, oxybutynin,
    #     acebutolol, lisdexamfetamine, midodrine, fesoterodine, oseltamivir, anagrelide).
    #     Using the parent would end exposure while the patient is still pharmacologically exposed.
    #
    #   IRREVERSIBLE INHIBITION -- the effect outlives the drug because the target is destroyed and
    #     must be resynthesised. The three MAO inhibitors here all have half-lives of hours and all
    #     carry a labelled 14-day gap before a serotonergic or sympathomimetic drug may be started.
    #     Entering ~1 day for phenelzine would put the single most dangerous interaction window in
    #     this list into the unexposed arm. Same exception disulfiram already gets above.
    #
    #   POLYMORPHIC CLEARANCE -- atomoxetine, nebivolol and tolterodine differ several-fold between
    #     CYP2D6 extensive and poor metabolisers. The extensive-metaboliser value is used (that is
    #     the population value the label reports); the poor-metaboliser figure is in the comment so
    #     the direction of the error is on record. It shortens the window, i.e. it misclassifies
    #     some still-exposed PM person-time as unexposed, which biases toward the null.
    # ==============================================================================================
    # --- weeks ---
    "tamoxifen": 70,         # N-desmethyltamoxifen (active) ~14 d governs; parent 5-7 d
    "bicalutamide": 29,      # R-bicalutamide (the active enantiomer) t1/2 ~5.8 d
    "donepezil": 15,         # t1/2 ~70 h
    "phenelzine": 14,        # EXCEPTION: irreversible MAO inhibition; labelled 14 d gap, t1/2 ~11.6 h
    "rasagiline": 14,        # EXCEPTION: irreversible MAO-B inhibition; labelled 14 d gap, t1/2 ~3 h
    "tranylcypromine": 14,   # EXCEPTION: irreversible MAO inhibition; labelled 14 d gap, t1/2 ~2.5 h
    # --- days ---
    "solifenacin": 11,       # t1/2 45-68 h
    "chlorthalidone": 10,    # t1/2 40-60 h
    "imatinib": 8,           # CGP74588 (active) ~40 h governs; parent ~18 h
    "chlorpromazine": 6,     # t1/2 ~30 h
    "doxepin": 6,            # nordoxepin (active) ~31 h governs; parent ~17 h
    "acamprosate": 5,        # t1/2 20-33 h
    "desipramine": 5,        # t1/2 ~22 h (range 12-54)
    "prucalopride": 5,       # t1/2 ~24 h
    "thioridazine": 5,       # t1/2 21-24 h
    "tiotropium": 5,         # inhaled terminal t1/2 ~25 h
    "vilazodone": 5,         # t1/2 ~25 h
    "amantadine": 4,         # t1/2 ~17 h at normal renal function (much longer in renal impairment)
    "betaxolol": 4,          # oral t1/2 14-22 h
    "flecainide": 4,         # t1/2 ~20 h (range 12-27)
    "fluphenazine": 4,       # oral HCl 15-30 h; the DECANOATE depot (~14 d) is a different product
    "lurasidone": 4,         # t1/2 ~18 h
    "trospium": 4,           # t1/2 ~20 h
    "dapagliflozin": 3,      # t1/2 ~12.9 h
    "darifenacin": 3,        # t1/2 13-19 h
    "naltrexone": 3,         # 6-beta-naltrexol (active) ~13 h governs; parent ~4 h
    "nebivolol": 3,          # ~12 h in CYP2D6 EM (~19 h in PM)
    "orphenadrine": 3,       # t1/2 ~14 h
    "proguanil": 3,          # t1/2 12-21 h
    "sotalol": 3,            # t1/2 ~12 h
    "trifluoperazine": 3,    # t1/2 ~13 h
    "acebutolol": 2,         # diacetolol (active) 8-13 h governs; parent 3-4 h
    "alfuzosin": 2,          # extended-release t1/2 ~10 h
    "cetirizine": 2,         # t1/2 ~8.3 h
    "cyproheptadine": 2,     # t1/2 ~8 h
    "dantrolene": 2,         # oral t1/2 ~8.7 h
    "diphenhydramine": 2,    # t1/2 ~9 h
    "fluticasone propionate": 2,  # systemic t1/2 ~7.8 h -- inhaled/intranasal, but the systemic
    #                               exposure that suppresses the adrenal axis is real, so this is
    #                               NOT treated under the topical rule
    "ivabradine": 2,         # effective t1/2 ~11 h
    "lisdexamfetamine": 2,   # dextroamphetamine (active) 10-12 h governs; the prodrug itself <1 h
    "loperamide": 2,         # t1/2 ~10.8 h
    "oseltamivir": 2,        # oseltamivir carboxylate (active) 6-10 h; prodrug <1-3 h
    "oxybutynin": 2,         # N-desethyloxybutynin (active) 7-8 h governs; parent 2-3 h
    "oxymorphone": 2,        # t1/2 7-9 h
    "probenecid": 2,         # t1/2 6-12 h, dose-dependent
    "venlafaxine": 2,        # O-desmethylvenlafaxine (active) ~11 h governs; parent ~5 h
    # --- floor: 5 x t1/2 is under a day ---
    "alosetron": 1,          # ~1.5 h
    "anagrelide": 1,         # parent ~1.3 h; 3-hydroxyanagrelide (active) ~2.5 h
    "atomoxetine": 1,        # ~5.2 h in CYP2D6 EM (~21.6 h in PM -- see the note above)
    "benztropine": 1,        # ~7 h reported; PK poorly characterised and the anticholinergic
    #                          effect outlasts the plasma level. Flagged, not silently defaulted.
    "bethanechol": 1,        # 1-2 h
    "brimonidine": 1,        # ophthalmic; systemic t1/2 ~3 h after ocular dosing
    "carteolol": 1,          # oral ~6 h
    "cefazolin": 1,          # ~1.8 h
    "desmopressin": 1,       # oral 2-3 h
    "diclofenac": 1,         # oral ~2 h
    "disopyramide": 1,       # ~6.7 h
    "fesoterodine": 1,       # 5-hydroxymethyl tolterodine (active) ~7 h; prodrug hydrolysed on absorption
    "glycopyrronium": 1,     # ~3 h
    "hydrocodone": 1,        # ~3.8 h
    "hydromorphone": 1,      # ~2.3 h
    "levetiracetam": 1,      # ~7 h
    "midodrine": 1,          # desglymidodrine (active) 3-4 h governs; prodrug <1 h
    "milnacipran": 1,        # 6-8 h
    "morphine": 1,           # 2-4 h (M6G accumulates in renal impairment)
    "naloxone": 1,           # ~1.2 h
    "pilocarpine": 1,        # oral ~1 h
    "pyridostigmine": 1,     # 3-4 h
    "tapentadol": 1,         # ~4 h
    "tizanidine": 1,         # ~2.5 h
    "tofacitinib": 1,        # ~3 h
    "tolterodine": 1,        # 2-3 h in CYP2D6 EM (~10 h in PM -- see the note above)
    "treprostinil": 1,       # ~4 h
    "trihexyphenidyl": 1,    # ~3.7 h
    # topical / non-absorbed / locally acting
    "clobetasol propionate": 1,   # topical corticosteroid
    "cyclopentolate": 1,          # ophthalmic
    "glycine": 1,                 # irrigation solution / endogenous amino acid
    "linaclotide": 1,             # acts in the gut lumen, minimally absorbed

    # ==============================================================================================
    # 2026-08-17 ADDITION (2) -- the further 78 ingredients that enter via S2_broad and S3_deep.
    # S1_strict was already complete at 200/200; these make all three scenarios runnable.
    #
    # A FOURTH EXCEPTION CLASS APPEARS HERE and it has to be named, because 5 x t1/2 is not merely
    # imprecise for it, it is undefined:
    #
    #   SKELETAL RESERVOIR (bisphosphonates). Plasma t1/2 is ~1 h; terminal t1/2 from bone is >10
    #     YEARS. 5 x either number is useless -- one ends exposure while the patient is still taking
    #     the drug, the other never ends it. These are dosed weekly/monthly/annually and the window
    #     is set from the DOSING INTERVAL, which is what actually determines whether a second
    #     prescription overlaps a live one. Flagged, not hidden.
    #
    #   DEPOT / SUSTAINED-RELEASE PARENTERALS (leuprolide). The peptide clears in hours; the depot
    #     releases for 1-6 months and the pharmacology follows the depot. Same treatment.
    #
    # Two more irreversible inhibitors turn up and get the labelled-gap treatment used above:
    # selegiline (MAO-B, same class as rasagiline) and acalabrutinib (covalent BTK).
    # ==============================================================================================
    # --- skeletal reservoir / depot: window = dosing interval, NOT 5 x t1/2 ---
    "zoledronic acid anhydrous": 365,  # EXCEPTION: dosed annually; skeletal t1/2 >10 y
    "leuprolide": 90,                  # EXCEPTION: depot, 1/3/6-month formulations; peptide t1/2 ~3 h
    "alendronic acid": 30,             # EXCEPTION: dosed weekly; plasma t1/2 ~1 h, bone >10 y
    "ibandronic acid": 30,             # EXCEPTION: dosed monthly
    "risedronic acid": 30,             # EXCEPTION: dosed weekly/monthly
    # --- weeks ---
    "calcifediol anhydrous": 125,  # 25-OH-D3, t1/2 ~25 d
    "cariprazine": 70,       # didesmethyl-cariprazine (active) ~1-3 wk governs; parent 2-4 d
    "ergocalciferol": 70,    # 25-OH-D2 t1/2 ~2-3 wk
    "pimavanserin": 42,      # AC-279 (active) ~200 h governs; parent ~57 h
    "fingolimod": 35,        # t1/2 6-9 d
    "levothyroxine": 35,     # t1/2 ~7 d
    "mercaptopurine anhydrous": 25,  # intracellular thioguanine nucleotides (active) ~5 d govern;
    #                                  parent 1-2 h. The TGN pool is what causes myelosuppression,
    #                                  which is one of our axes, so the parent is the wrong clock.
    "clorazepic acid": 21,   # desmethyldiazepam (active) ~100 h governs; prodrug hydrolysed in stomach
    "apalutamide": 15,       # t1/2 ~3 d
    "selegiline": 14,        # EXCEPTION: irreversible MAO-B inhibition, labelled 14 d gap; t1/2 ~10 h
    "vortioxetine": 14,      # t1/2 ~66 h
    "liothyronine": 13,      # t1/2 ~2.5 d
    "nabiximols": 12,        # THC/CBD oromucosal; matches cannabidiol above
    # --- days ---
    "ribociclib": 7,         # t1/2 ~32 h
    "lenvatinib": 6,         # t1/2 ~28 h
    "arformoterol": 5,       # t1/2 ~26 h
    "methadone": 5,          # t1/2 8-59 h, highly variable between individuals
    "nortriptyline": 5,      # t1/2 ~26 h (range 18-44)
    "avatrombopag": 4,       # t1/2 ~19 h
    "ertugliflozin": 4,      # t1/2 ~17 h
    "ethinyl estradiol": 4,  # t1/2 15-24 h
    "lumateperone": 4,       # t1/2 ~18 h
    "bromocriptine": 3,      # terminal t1/2 ~15 h
    "canagliflozin anhydrous": 3,  # t1/2 ~13 h
    "dabigatran etexilate": 3,     # dabigatran (active) 12-17 h; prodrug hydrolysed on absorption
    "diphenoxylate": 3,      # difenoxin (active) 12-14 h governs
    "eslicarbazepine acetate": 3,  # eslicarbazepine (active) 13-20 h
    "lisinopril anhydrous": 3,     # effective t1/2 ~12 h
    "mycophenolic acid": 3,  # t1/2 ~16 h
    "nintedanib": 3,         # t1/2 10-15 h
    "pitavastatin": 3,       # t1/2 ~12 h
    "carisoprodol": 2,       # meprobamate (active) ~10 h governs; parent ~2 h
    "dicyclomine": 2,        # terminal t1/2 ~9-10 h
    "dihydroergotamine": 2,  # t1/2 9-10 h
    "levocetirizine": 2,     # t1/2 ~8 h
    "mexiletine": 2,         # t1/2 10-12 h
    "moexipril": 2,          # moexiprilat (active) ~10 h effective
    "naldemedine": 2,        # t1/2 ~11 h
    "naloxegol": 2,          # t1/2 6-11 h
    "phenazopyridine": 2,    # t1/2 ~7 h
    "rimegepant": 2,         # t1/2 ~11 h
    "tetracycline": 2,       # t1/2 8-11 h
    "fluticasone": 2,        # bare synonym of fluticasone propionate above -- same value
    # --- floor: 5 x t1/2 is under a day ---
    "abacavir": 1,           # ~1.5 h
    "acalabrutinib": 1,      # covalent BTK inhibitor, t1/2 ~0.9 h; BTK occupancy recovers ~24 h
    "albuterol": 1,          # 4-6 h
    "calcitriol": 1,         # 5-8 h
    "cilastatin": 1,         # ~1 h
    "cromolyn": 1,           # minimally absorbed
    "dexmethylphenidate": 1,  # ~2.2 h
    "diroximel fumarate": 1,  # monomethyl fumarate (active) ~1 h
    "eplerenone": 1,         # 4-6 h
    "famotidine": 1,         # 2.5-3.5 h
    "folic acid": 1,         # vitamin; plasma 3-6 h
    "hyoscyamine": 1,        # ~3.5 h
    "lasmiditan": 1,         # ~5.7 h
    "levodopa": 1,           # ~1.5 h with carbidopa
    "levosalbutamol": 1,     # ~3.3 h
    "meclizine": 1,          # ~6 h
    "naratriptan": 1,        # ~6 h
    "nicotine": 1,           # ~2 h
    "plecanatide": 1,        # acts in the gut lumen, minimally absorbed
    "prasterone": 1,         # intravaginal DHEA
    "prazosin": 1,           # 2-3 h
    "ropinirole": 1,         # ~6 h
    "solriamfetol": 1,       # ~7.1 h
    "torsemide": 1,          # ~3.5 h
    "tretinoin": 1,          # oral ATRA 0.5-2 h
    "triamcinolone": 1,      # oral/topical t1/2 2-5 h (the IM acetonide depot is a different product)
    "valsartan": 1,          # ~6 h
    "viloxazine": 1,         # ~7 h
    "zinc acetate anhydrous": 1,   # mineral supplement
    "pimozide": 11,          # t1/2 ~55 h

    # ==============================================================================================
    # 2026-08-17 ADDITION (3) -- 30 more, brought in by RESTORING the four axes that had been
    # dropped on the reference-set likelihood ratio (hyperglycemia, thrombosis, myelosuppression,
    # myotoxicity). Restoring an axis restores its drugs, and the oncology / hormonal / antidiabetic
    # agents that dominate those axes were absent from a 12-axis candidate list.
    #
    # warfarin is in this batch and is worth naming: it is the archetypal bleeding interactant and
    # it was silently on the 5-day default. Its anticoagulant effect is governed by the resynthesis
    # of vitamin-K-dependent clotting factors -- factor II has a half-life of 60-72 h -- and INR
    # takes 4-6 days to normalise, not the ~40 h of the S-warfarin plasma half-life.
    # ==============================================================================================
    "medroxyprogesterone acetate": 90,  # EXCEPTION: depot IM suppresses ovulation 3+ months;
    #                                     oral t1/2 ~17 h. The depot product is the one that
    #                                     matters for a months-long exposure window.
    "enzalutamide": 30,      # t1/2 ~5.8 d; active N-desmethyl metabolite similar
    "abiraterone": 3,        # t1/2 ~12 h
    "isotretinoin": 3,       # t1/2 ~15-20 h (4-oxo-isotretinoin ~24 h)
    "alectinib": 8,          # t1/2 ~33 h
    "niraparib": 7,          # t1/2 ~36 h
    "osimertinib": 10,       # t1/2 ~48 h
    "megestrol acetate": 7,  # t1/2 ~34 h
    "warfarin": 6,           # EXCEPTION: not plasma clearance. S-warfarin t1/2 ~40 h, but the
    #                          effect is factor II/VII/IX/X resynthesis and INR takes 4-6 d to
    #                          normalise. 5 x t1/2 would give 8 d; 6 d is the clinical recovery.
    "ranolazine": 2,         # t1/2 ~7 h
    "ruxolitinib": 1,        # t1/2 ~3 h
    "venetoclax": 4,         # t1/2 ~19 h
    "zanubrutinib": 1,       # covalent BTK inhibitor, t1/2 ~2-4 h; occupancy recovers ~24 h
    "dimethyl fumarate": 1,  # monomethyl fumarate (active) ~1 h
    "bempedoic acid": 5,     # t1/2 ~21 h
    "estradiol": 1,          # oral t1/2 ~13-20 h free, but first-pass dominated; 3 d for patch
    "norethindrone": 2,      # t1/2 ~8 h
    "metformin": 1,          # t1/2 ~5 h (plasma); erythrocyte compartment longer
    "pioglitazone": 2,       # parent 3-7 h; active M-III/M-IV 16-24 h govern -> 5 x 20 h = 4 d
    "saxagliptin anhydrous": 2,   # 5-hydroxysaxagliptin (active) ~3 h; DPP-4 inhibition ~24 h
    "sildenafil": 1,         # t1/2 ~4 h
    "montelukast": 1,        # t1/2 ~3-6 h
    "minocycline": 4,        # t1/2 ~16 h
    "trifluridine": 1,       # t1/2 ~1.4 h (oral FTD/TPI)
    "tranexamic acid": 1,    # t1/2 ~2-3 h
    "trazodone": 2,          # t1/2 ~7 h (mCPP metabolite similar)
    "captopril": 1,          # t1/2 ~2 h
    "perindopril": 5,        # perindoprilat (active) effective t1/2 ~25 h
    "prednisolone phosphoric acid": 1,   # prednisolone t1/2 2-3 h
    "calcium chloride": 1,   # electrolyte

    # ---- 2026-08-18: the last 7 the score>0 AoU pool needed -------------------------------------
    "darolutamide": 4,       # t1/2 ~20 h
    "eltrombopag": 5,        # t1/2 21-32 h
    "flurbiprofen": 1,       # t1/2 ~6 h
    "paliperidone": 5,       # oral ER t1/2 ~23 h (the palmitate depot is a different product)
    "propafenone": 1,        # 2-10 h in CYP2D6 EM (10-32 h in PM -- the window is the EM value)
    "raloxifene": 6,         # t1/2 ~27.7 h
    "theophylline": 2,       # t1/2 ~8 h in adults
}

# ASPIRIN IS THE SECOND DELIBERATE EXCEPTION, and it matters more than disulfiram because
# `bleeding` is one of the nine axes and aspirin appears in that arm. Salicylate is cleared in
# 2-3 h, so 5 x t1/2 would give 1 day. But aspirin acetylates platelet COX-1 IRREVERSIBLY: the
# antiplatelet effect persists for the lifetime of the affected platelets, ~7-10 days, and that --
# not salicylate clearance -- is what governs whether a patient is still "exposed" for a bleeding
# endpoint. Entered at 10 days. This is the same class of departure as disulfiram: the elimination
# half-life is the wrong clock when the drug's action is irreversible.

# DUET first, ours only where DUET is silent.
WASHOUT: dict[str, int] = {**EXTRA_WASHOUT, **DUET_WASHOUT}


# FROZEN TABLE. `~/DUET/scripts` does not exist inside the All of Us workbench, and 76 entries live
# only there -- including amiodarone at 290 days and hydroxychloroquine at 220. Falling back to the
# 5-day default for those would be catastrophically wrong, so the merged table is written to
# `washout_frozen.json` next to this file and loaded in preference to the import. When DUET IS
# present the two are compared and any disagreement raises: the frozen copy must never drift from
# the source of truth silently.
# ==================================================================================================
# OVERRIDE_DUET -- the ONLY place this module departs from "DUET is authoritative", with a reason
# per entry. EXTRA_WASHOUT cannot do this job: it is merged UNDER DUET by design, so an entry there
# for an ingredient DUET already carries is silently discarded (measured: adding the six PPIs to
# EXTRA_WASHOUT changed exactly one of them, rabeprazole, the only one DUET does not carry).
#
# An override is admissible only when the elimination half-life is the WRONG CLOCK for the effect,
# which is the same test aspirin and disulfiram already pass inside EXTRA_WASHOUT.
# ==================================================================================================
OVERRIDE_DUET: dict[str, tuple[int, str]] = {
    # Proton pump inhibitors bind H+/K+-ATPase COVALENTLY. Plasma t1/2 is 1-1.5 h, so 5 x t1/2
    # rounds to the 1-day floor -- but acid suppression persists 24-72 h because recovery needs de
    # novo pump synthesis (pump turnover t1/2 ~54 h). DUET carries 1 day for all five it knows,
    # which is the elimination clock, not the effect clock. 3 days is the low end of the 24-72 h
    # recovery range, chosen conservatively: a washout longer than the truth puts unexposed
    # person-time into the exposed arm, so the shorter defensible value is the right error.
    "omeprazole":      (3, "covalent H+/K+-ATPase binding; effect 24-72 h vs t1/2 1-1.5 h"),
    "esomeprazole":    (3, "covalent H+/K+-ATPase binding; effect 24-72 h vs t1/2 1-1.5 h"),
    "pantoprazole":    (3, "covalent H+/K+-ATPase binding; effect 24-72 h vs t1/2 1-1.5 h"),
    "lansoprazole":    (3, "covalent H+/K+-ATPase binding; effect 24-72 h vs t1/2 1-1.5 h"),
    "dexlansoprazole": (3, "covalent H+/K+-ATPase binding; effect 24-72 h vs t1/2 1-1.5 h"),
    "rabeprazole":     (3, "covalent H+/K+-ATPase binding; effect 24-72 h vs t1/2 1-1.5 h"),
}

_FROZEN = Path(__file__).resolve().parent / "washout_frozen.json"
if _FROZEN.exists():
    import json as _json
    _f = _json.loads(_FROZEN.read_text())
    _frozen_tbl = {k: int(v) for k, v in _f["washout"].items()}
    if DUET_WASHOUT:
        # A sanctioned override is EXPECTED to disagree with DUET -- that is what it is for. It
        # must still agree with the override's OWN value, or the frozen file has drifted from both
        # sources. Everything not in OVERRIDE_DUET must match DUET exactly, as before.
        _bad = {}
        for _k, _v in DUET_WASHOUT.items():
            _want = OVERRIDE_DUET[_k][0] if _k in OVERRIDE_DUET else _v
            if _frozen_tbl.get(_k) != _want:
                _bad[_k] = (_want, _frozen_tbl.get(_k))
        if _bad:
            raise RuntimeError(f"washout_frozen.json disagrees with its sources on {len(_bad)} "
                               f"ingredient(s) (expected, frozen): {dict(list(_bad.items())[:5])} "
                               f"-- run `python scripts/washout.py --freeze`.")
    WASHOUT = _frozen_tbl
    _DUET_KEYS = set(_f.get("duet_keys", []))
else:
    _DUET_KEYS = set(DUET_WASHOUT)


def washout_days(drug: str, default: int = DEFAULT_WASHOUT) -> int:
    return WASHOUT.get(str(drug).strip().lower(), default)


def washout_source(drug: str) -> str:
    """Where a drug's window came from, so the CSV can be audited rather than trusted.

    `default` means DUET's DEFAULT_WASHOUT (5 d) was used because the ingredient is in neither
    table. DUET itself keeps that fallback, so it is not unprincipled -- but a default is a guess,
    and a reader is entitled to know which rows rest on one. The count is reported per scenario and
    a pre-specified sensitivity analysis re-runs with those rows dropped."""
    d = str(drug).strip().lower()
    if d in _DUET_KEYS:
        return "duet"
    if d in EXTRA_WASHOUT:
        return "curated"
    return "default"


def coverage(drugs):
    """(covered, missing) so a run can report -- and refuse to hide -- uncurated ingredients."""
    d = [str(x).strip().lower() for x in drugs]
    missing = sorted({x for x in d if x not in WASHOUT})
    return sorted(set(d) - set(missing)), missing


# ==================================================================================================
# FREEZING THE TABLE.
#
# `washout_frozen.json` decides the exposure window for every pair analysed inside All of Us, and
# until now it had no generator: it was produced by hand, so there was no way to answer "how was
# this file made" except "someone made it". That is the wrong answer for the artifact that defines
# what "still exposed" means, and it is why adding 78 ingredients to EXTRA_WASHOUT above changed
# nothing -- the frozen copy is loaded IN PREFERENCE to the live merge, by design, and it did not
# know about them.
#
#   python scripts/washout.py --check    compare the frozen copy to the live merge, exit 1 on drift
#   python scripts/washout.py --freeze   rewrite it from EXTRA_WASHOUT + DUET_WASHOUT
#
# --freeze REFUSES TO RUN WITHOUT DUET. 76 entries exist only there, including amiodarone at 290
# days and hydroxychloroquine at 220. Freezing on a machine where the import silently returned {}
# would drop them to the 5-day default and put months of amiodarone person-time in the unexposed
# arm -- a table that looks complete and is catastrophically wrong. Better to refuse.
# ==================================================================================================


def _live_merge() -> dict:
    """The table as the sources define it, ignoring whatever is currently frozen.

    Order: EXTRA_WASHOUT < DUET_WASHOUT < OVERRIDE_DUET. The last layer is small, explicit and
    reasoned; see its comment for the admissibility test."""
    t = {**EXTRA_WASHOUT, **DUET_WASHOUT}
    for k, (v, _why) in OVERRIDE_DUET.items():
        t[k] = v
    return t


def _freeze(path: Path = None) -> int:
    import json as _j
    path = path or _FROZEN
    if not DUET_WASHOUT:
        print("REFUSING TO FREEZE: DUET_WASHOUT is empty, so ~/DUET/scripts was not importable.\n"
              "  76 ingredients live only in DUET (amiodarone 290 d, hydroxychloroquine 220 d).\n"
              "  Freezing here would silently replace them with the 5-day default. Run this on a\n"
              "  machine with DUET checked out, then ship the JSON.")
        return 1
    tbl = _live_merge()
    payload = {"buffer_days": BUFFER_DAYS, "default_washout": DEFAULT_WASHOUT,
               "duet_keys": sorted(DUET_WASHOUT), "washout": {k: int(v) for k, v in sorted(tbl.items())}}
    old = _j.loads(path.read_text())["washout"] if path.exists() else {}
    path.write_text(_j.dumps(payload, indent=1, sort_keys=True))
    added = sorted(set(tbl) - set(old))
    changed = sorted(k for k in set(tbl) & set(old) if int(old[k]) != int(tbl[k]))
    print(f"froze {len(tbl):,} ingredients -> {path}")
    print(f"  DUET {len(DUET_WASHOUT)} (authoritative) + curated {len(EXTRA_WASHOUT)}")
    print(f"  added {len(added)}   changed {len(changed)}")
    for k in changed:
        print(f"    CHANGED {k}: {old[k]} -> {tbl[k]}")
    return 0


def _check() -> int:
    live, frozen = _live_merge(), WASHOUT
    if not DUET_WASHOUT:
        print(f"DUET not importable here; frozen table has {len(frozen):,} entries. "
              f"Cannot verify -- run --check where DUET exists.")
        return 0
    miss = sorted(set(live) - set(frozen))
    diff = sorted(k for k in set(live) & set(frozen) if int(live[k]) != int(frozen[k]))
    print(f"live merge {len(live):,}   frozen {len(frozen):,}")
    print(f"  in live but NOT frozen: {len(miss)}" + (f"  e.g. {miss[:8]}" if miss else ""))
    print(f"  value disagreements:    {len(diff)}" + (f"  e.g. {diff[:8]}" if diff else ""))
    if miss or diff:
        print("DRIFT -- run `python scripts/washout.py --freeze`")
        return 1
    print("frozen table is current")
    return 0


# --------------------------------------------------------------------------------------------
# SECOND SOURCE AUDIT.
#
# `optimuskg/derived/drug_half_life.csv` is a separate half-life table, read by
# scripts/stage_exposures_timed.py and by nothing else. It is NOT what All of Us ran on -- the
# frozen table above is -- and on 17 of the 70 drugs the two carry, the two disagree. Most are
# +/-1 day of rounding. Three are not, and every one of them is a case where "the elimination
# half-life" is the wrong clock:
#
#   dorzolamide   CSV 3,528 h (147 d)   frozen 1 d    the CSV is the RED-CELL-BOUND terminal half-
#   brinzolamide  CSV 2,664 h (111 d)   frozen 1 d    life; both are ophthalmic drops and the
#                                                     systemic exposure window is a day
#   amiodarone    CSV   600 h  (25 d)   frozen 290 d  the frozen value is right (t1/2 40-60 DAYS);
#                                                     the CSV underestimates by ~2.4x
#   aspirin       CSV   0.3 h           frozen  10 d  documented irreversible-COX exception
#
# Leaving two disagreeing tables in the repository with no way to tell which is authoritative is
# how the wrong one gets picked up later. This makes the disagreement a command rather than a
# thing someone has to rediscover; the frozen table stays authoritative and the CSV is not edited,
# because for dorzolamide and aspirin the CSV number is CORRECT as a half-life and wrong only as a
# washout.
_CSV_INTENDED = {
    "dorzolamide":  "RBC-bound terminal t1/2; ophthalmic -- systemic window is 1 day",
    "brinzolamide": "RBC-bound terminal t1/2; ophthalmic -- systemic window is 1 day",
    "aspirin":      "salicylate t1/2; the washout is set by irreversible COX-1 acetylation",
    "amiodarone":   "CSV underestimates -- true t1/2 is 40-60 days, frozen value is correct",
    # Found by this audit rather than written with it. Nevirapine AUTOINDUCES its own metabolism:
    # 45 h is the single-dose half-life and 25-30 h is the steady-state one. This module's stated
    # rule is "the STEADY-STATE value for drugs that accumulate on chronic dosing", so 5 x ~27 h
    # = 6 days is the value that follows the rule and the CSV carries the single-dose figure.
    "nevirapine":   "CSV is the single-dose t1/2; autoinduction gives 25-30 h at steady state, "
                    "and the module's rule takes the steady-state value",
}


def _audit_csv() -> int:
    """Cross-check the frozen washout against drug_half_life.csv and explain every disagreement."""
    import csv as _csv
    f = Path(__file__).resolve().parent.parent / "optimuskg" / "derived" / "drug_half_life.csv"
    if not f.exists():
        print(f"{f} 없음 -- 대조할 두 번째 표가 없습니다")
        return 0
    tbl, rows, bad = _live_merge() or WASHOUT, [], []
    with open(f) as fh:
        for r in _csv.DictReader(fh):
            nm = str(r["drug"]).strip().lower()
            if nm not in tbl:
                continue
            exp = max(1, round(5 * float(r["half_life_hr"]) / 24))
            got = int(tbl[nm])
            if exp != got:
                rows.append((nm, float(r["half_life_hr"]), exp, got, _CSV_INTENDED.get(nm, "")))
                if abs(exp - got) > 2 and nm not in _CSV_INTENDED:
                    bad.append(nm)
    print(f"두 번째 표 대조 (drug_half_life.csv vs frozen washout): 불일치 {len(rows)}건")
    for nm, h, exp, got, why in sorted(rows, key=lambda x: -abs(x[2] - x[3])):
        tag = "  <- 의도됨: " + why if why else ("  <- 설명 없음" if abs(exp - got) > 2 else "")
        print(f"  {nm:22s} CSV {h:>8.1f}h -> {exp:>4d}일   frozen {got:>4d}일{tag}")
    if bad:
        print(f"\n설명 없는 큰 불일치 {len(bad)}건: {bad}")
        print("frozen 표가 권위입니다. 위 약물을 _CSV_INTENDED 에 사유와 함께 등록하거나 "
              "CSV 값을 고치세요.")
        return 1
    print("\n모든 큰 불일치가 사유와 함께 등록되어 있습니다 (frozen 표가 권위)")
    return 0


if __name__ == "__main__":
    import argparse
    _ap = argparse.ArgumentParser(description="washout table: freeze / check / audit")
    _g = _ap.add_mutually_exclusive_group(required=True)
    _g.add_argument("--freeze", action="store_true")
    _g.add_argument("--check", action="store_true")
    _g.add_argument("--audit", action="store_true", help="drug_half_life.csv 와 대조")
    _a = _ap.parse_args()
    raise SystemExit(_freeze() if _a.freeze else (_audit_csv() if _a.audit else _check()))
