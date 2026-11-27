"""(a) EXPLICIT convergence score for novel PD DDI+ADE — literature-grounded, GNN-free.

Implements the Complementary-Exposure formalism (Cheng, Kovacs, Barabasi, Nat Commun 2019) on the
OptimusKG PPI network, re-pointed from disease/efficacy to an ADE module and flipped to adverse:

  proximity  (Guney 2016):  d_c(T,M) = mean_{t in T} min_{m in M} d(t,m);  z = (d_c - mu)/sigma
                            against DEGREE-PRESERVING random target sets (mu,sigma over K perms).
  separation (Menche 2015):  S_AB = d_AB - (d_AA + d_BB)/2 ;  S_AB >= 0 <=> targets separated.
  Complementary Exposure (Cheng 2019): keep pair iff  z_A < Z_THR  AND  z_B < Z_THR  AND  S_AB >= 0.
  + neither-drug-alone (TWOSIDES/DIPULSE): axis not in either drug's single-drug ADE profile (OnSIDES).
  + widely-used: both drugs on a common-US-outpatient allowlist (a FILTER, not a scored feature -> no degree bias).

Distances are on the gene_gene (PPI) INTERACTS_WITH graph; d(x,y)=shortest-path hops (pure-python BFS).
Only SPECIFIC ADE modules (<= cap genes, flagged by build_ade_modules.py) are scored — proximity is
unreliable for promiscuous modules, so we DROP them rather than emit noise.

Usage:
  python scripts/convergence_score.py --test          # validate on a few named pairs
  python scripts/convergence_score.py --generate       # score all common-drug pairs -> convergence_candidates.parquet
"""
import argparse, re, time, collections
import numpy as np, pandas as pd
from pathlib import Path
HOME = Path(__file__).resolve().parents[1]
N = HOME / "optimuskg" / "nodes"; E = HOME / "optimuskg" / "edges"; D = HOME / "optimuskg" / "derived"

Z_THR = -0.15                 # Guney proximity threshold (proximal iff z < Z_THR); used for CE reporting
Z_KEEP = -2.0                 # STRICT discovery gate: significantly proximal (~p<0.025), both drugs
K_PERM = 200                  # degree-preserving null permutations
CAP = 15                      # distance cap (PPI diameter ~6-8); unreachable = CAP (avoids int overflow
                              # + z-blowup from an infinity sentinel polluting the null)
RNG = np.random.default_rng(0)

COMMON = re.compile(r"\b(" + "|".join([
 "warfarin","diclofenac","naproxen","celecoxib","nabumetone","sulindac","oxaprozin","meloxicam","ibuprofen","ketorolac","indomethacin","aspirin",
 "ramipril","lisinopril","quinapril","perindopril","enalapril","benazepril","captopril","losartan","valsartan","olmesartan","irbesartan","candesartan","telmisartan",
 "duloxetine","escitalopram","desvenlafaxine","venlafaxine","sertraline","fluoxetine","citalopram","paroxetine","mirtazapine","bupropion","trazodone",
 "aripiprazole","risperidone","quetiapine","olanzapine","haloperidol","ziprasidone",
 "clonidine","tizanidine","guanfacine","methyldopa","prazosin","doxazosin",
 "simvastatin","pravastatin","atorvastatin","rosuvastatin","lovastatin",
 "amlodipine","felodipine","nifedipine","diltiazem","verapamil","nicardipine",
 "metoprolol","atenolol","carvedilol","propranolol","bisoprolol","labetalol",
 "furosemide","torsemide","bumetanide","hydrochlorothiazide","chlorthalidone","spironolactone","eplerenone","triamterene","amiloride","metolazone",
 "metformin","glipizide","glyburide","glimepiride","sitagliptin","pioglitazone","empagliflozin",
 "omeprazole","pantoprazole","esomeprazole","lansoprazole","famotidine","ranitidine",
 "clopidogrel","ticagrelor","apixaban","rivaroxaban","dabigatran","enoxaparin",
 "levothyroxine","prednisone","methylprednisolone","hydrocortisone",
 "gabapentin","pregabalin","tramadol","cyclobenzaprine","baclofen",
 "sumatriptan","zolmitriptan","rizatriptan","ondansetron",
 "salmeterol","formoterol","fluticasone","montelukast","tiotropium",
 "digoxin","amiodarone","sotalol","flecainide","diltiazem","quinidine",
 "phenytoin","carbamazepine","valproate","lamotrigine","levetiracetam","topiramate",
 "fluconazole","ciprofloxacin","levofloxacin","azithromycin","clarithromycin","trimethoprim","sulfamethoxazole",
 "lithium","cyclosporine","tacrolimus","methotrexate","allopurinol","colchicine","tamsulosin","sildenafil","tadalafil",
]) + r")\b")

def node_names(nt):
    d = pd.read_parquet(N / f"{nt}.parquet", columns=["id", "properties"])
    return {i: str((p or {}).get("name") or "").lower() for i, p in zip(d["id"], d["properties"])}

def load():
    dn = pd.read_parquet(N / "drug.parquet", columns=["id", "properties"])
    id2name = {i: str((p or {}).get("name") or "") for i, p in zip(dn["id"], dn["properties"])}
    name2id = {v.lower(): k for k, v in id2name.items() if v}
    # PD targets
    dg = pd.read_parquet(E / "drug_gene.parquet", columns=["from", "to", "relation"])
    pdt = dg[~dg["relation"].str.upper().isin({"ENZYME","TRANSPORTER","CARRIER","SUBSTRATE"})]
    tgt = collections.defaultdict(set)
    for d_, g in zip(pdt["from"], pdt["to"]):
        if str(g).startswith("ENSG"): tgt[d_].add(g)
    # PPI adjacency (ENSG-ENSG)
    ppi = pd.read_parquet(E / "gene_gene.parquet", columns=["from", "to"])
    adj = collections.defaultdict(set)
    for x, y in zip(ppi["from"], ppi["to"]):
        if str(x).startswith("ENSG") and str(y).startswith("ENSG"):
            adj[x].add(y); adj[y].add(x)
    # ADE modules (specific only), intersected with PPI genes
    mod = pd.read_parquet(D / "ade_modules.parquet")
    mod = mod[mod["specific"]]
    modules = {ax: set(g for g in gg if g in adj)
               for ax, gg in mod.groupby("ade_axis")["gene_id"].apply(set).items()}
    modules = {ax: m for ax, m in modules.items() if len(m) >= 5}
    # SIDER single-drug ADE profile (for neither-drug-alone). SIDER ONLY -- OnSIDES is a broad
    # automatic parse and unioning the two would let its noise decide which candidates may be
    # called novel. `covered` is carried separately from `axes` because the two answer different
    # questions: axes says "this drug causes k alone", covered says "we have ANY data on this
    # drug". Without covered, a drug absent from SIDER returns an empty axis set and reads as
    # "causes nothing alone" -- absence of data silently becoming evidence of absence, which is
    # what made an earlier run label 200/200 candidates emergent when only 28% of pairs had both
    # drugs in the reference.
    # CANONICALISED BUILD, same reason as ddi_pipeline/slices.py: keying on the raw ids leaves
    # 4,834 (pair, axis) cells unsieved that SIDER documents as single-drug-caused. That is the
    # same direction as the failure this function's own comment above describes.
    _sc = D / "sider_drug_axis_canon.parquet"
    _sp = _sc if _sc.exists() else D / "sider_drug_axis.parquet"
    if _sp != _sc:
        print(f"[conv] WARNING: {_sc.name} missing, using the PRE-CANONICALISATION build "
              f"({_sp.name}); run `python scripts/canonicalize_drug_ids.py`.", flush=True)
    sid = pd.read_parquet(_sp)
    solo, covered = {}, set()
    for did, cov, axes in zip(sid["drug_id"], sid["covered"], sid["axes"]):
        k = str(did)
        if bool(cov):
            covered.add(k)
        s = set()
        if axes is not None:
            try: s = set(map(str, axes))
            except Exception: s = set(str(axes).split("|"))
        solo[k] = s
    return id2name, name2id, tgt, adj, modules, solo, covered

def bfs(adj, sources, node_index, N_nodes):
    """multi-source BFS; returns int32 dist array CAPPED at CAP (unreachable = CAP, so the
    infinity sentinel never pollutes means/null nor overflows)."""
    dist = np.full(N_nodes, -1, dtype=np.int32)
    dq = collections.deque()
    for s in sources:
        if s in node_index:
            i = node_index[s]
            if dist[i] != 0:
                dist[i] = 0; dq.append(s)
    while dq:
        u = dq.popleft(); du = dist[node_index[u]]
        for v in adj[u]:
            j = node_index[v]
            if dist[j] == -1:
                dist[j] = du + 1; dq.append(v)
    dist[dist < 0] = CAP
    np.minimum(dist, CAP, out=dist)
    return dist

class Convergence:
    def __init__(self):
        (self.id2name, self.name2id, self.tgt, self.adj, self.modules,
         self.solo, self.covered) = load()
        self.genes = list(self.adj.keys())
        self.gi = {g: i for i, g in enumerate(self.genes)}
        self.Nn = len(self.genes)
        self.deg = np.array([len(self.adj[g]) for g in self.genes])
        # RWR (Park 2015) transition structures: directed edge arrays + inverse source-degree, so
        # one vectorized step is  out[v] += p[u]/deg(u)  over all edges (np.add.at).
        src = []; dst = []
        for u in self.genes:
            iu = self.gi[u]
            for v in self.adj[u]:
                src.append(iu); dst.append(self.gi[v])
        self.src = np.asarray(src); self.dst = np.asarray(dst)
        self.inv_deg = np.array([1.0 / len(self.adj[g]) for g in self.genes])
        self._rwr = {}
        # degree deciles for degree-preserving null
        self.degbin = pd.qcut(self.deg.argsort().argsort(), 10, labels=False)  # rank-based deciles
        self.bin_members = {b: np.where(self.degbin == b)[0] for b in range(10)}
        # precompute module distance arrays + null mean/std per module size
        self.distM = {}
        for ax, m in self.modules.items():
            self.distM[ax] = bfs(self.adj, m, self.gi, self.Nn)
        self._tcache = {}

    def _dist_from(self, g):
        if g not in self._tcache:
            self._tcache[g] = bfs(self.adj, [g], self.gi, self.Nn)
        return self._tcache[g]

    def rwr(self, targets, r=0.7, K=30):
        """Park 2015 signal propagation: random-walk-with-restart steady state from a drug's targets.
        L-independent -> captures deep (4-hop+) convergence by construction. Cached per drug."""
        idx = [self.gi[t] for t in targets if t in self.gi]
        if not idx: return None
        key = tuple(sorted(idx))
        if key in self._rwr: return self._rwr[key]
        p0 = np.zeros(self.Nn); p0[idx] = 1.0 / len(idx); p = p0.copy()
        for _ in range(K):
            out = np.zeros(self.Nn)
            np.add.at(out, self.dst, p[self.src] * self.inv_deg[self.src])
            p = (1.0 - r) * out + r * p0
        self._rwr[key] = p
        return p

    def park_overlap(self, TA, TB, ax):
        """Park DDIScore restricted to the ADE module: sum_{i in M} V_A[i]*V_B[i] (x1e3 for readability).
        High when both drugs' propagated signals converge ON the ADE module."""
        vA = self.rwr(list(TA)); vB = self.rwr(list(TB))
        if vA is None or vB is None: return None
        midx = np.array([self.gi[g] for g in self.modules.get(ax, ()) if g in self.gi])
        if midx.size == 0: return None
        return float(np.dot(vA[midx], vB[midx]) * 1e3)

    def proximity_z(self, targets, ax):
        T = [t for t in targets if t in self.gi]
        if not T: return None
        dm = self.distM[ax]
        idx = np.array([self.gi[t] for t in T])
        d_c = float(np.mean(np.minimum(dm[idx], 32767)))
        if d_c >= 32767: return None
        # degree-preserving null: for each target draw a random gene from its degree decile
        bins = [self.degbin[self.gi[t]] for t in T]
        samp = np.empty((K_PERM, len(T)))
        for j, b in enumerate(bins):
            members = self.bin_members[int(b)]
            pick = members[RNG.integers(0, len(members), size=K_PERM)]
            samp[:, j] = dm[pick]
        null = samp.mean(axis=1)
        mu, sd = null.mean(), null.std()
        sd = max(sd, 0.5)                      # sd FLOOR: small tight modules give near-0 null variance
        return float(np.clip((d_c - mu) / sd, -6.0, 6.0))   # clip so one tiny module can't dominate

    def separation(self, A, B):
        A = [a for a in A if a in self.gi]; B = [b for b in B if b in self.gi]
        if not A or not B: return None
        def mean_min(P, Q):
            vals = []
            for p in P:
                dp = self._dist_from(p)
                vals.append(min(dp[self.gi[q]] for q in Q))
            return float(np.mean(vals))
        d_AB = (sum(min(self._dist_from(a)[self.gi[b]] for b in B) for a in A)
                + sum(min(self._dist_from(b)[self.gi[a]] for a in A) for b in B)) / (len(A) + len(B))
        def d_within(S):
            if len(S) < 2: return 0.0
            return float(np.mean([min(self._dist_from(s)[self.gi[s2]] for s2 in S if s2 != s) for s in S]))
        return d_AB - (d_within(A) + d_within(B)) / 2.0

    def score_pair(self, A_id, B_id, ax):
        TA, TB = self.tgt.get(A_id, set()), self.tgt.get(B_id, set())
        if not TA or not TB or (TA & TB):          # need targets, disjoint (S_AB handles rest)
            return None
        zA = self.proximity_z(TA, ax); zB = self.proximity_z(TB, ax)
        if zA is None or zB is None: return None
        S = self.separation(TA, TB)
        if S is None: return None
        neither_alone = (ax not in self.solo.get(A_id, set())) and (ax not in self.solo.get(B_id, set()))
        ce = (zA < Z_THR) and (zB < Z_THR) and (S >= 0)
        return dict(axis=ax, zA=round(zA,3), zB=round(zB,3), S_AB=round(S,3),
                    neither_alone=neither_alone, complementary_exposure=ce,
                    conv_score=round(-(zA+zB)/2, 3), keep=bool(ce and neither_alone))

# =========================================================================================== #
# ANNOTATION FOR THE CANDIDATE PIPELINE
# =========================================================================================== #
def annotate_candidates(df, z_thresh: float = Z_KEEP, progress_every: int = 200, quiet: bool = False):
    """Attach the Complementary-Exposure view of each candidate row. NEVER drops a row.

    WHY THIS EXISTS. stage7's `top_path` is a walk from drug A to drug B: it shows that the two
    drugs are connected, but the ADE never appears on it, so it cannot answer "why THIS ADE".
    A medical explanation is not a line, it is a triangle --

        A --> targets T_A --.
                             >-- both proximal to the queried ADE's gene module M, T_A disjoint T_B
        B --> targets T_B --'

    -- and every ingredient is already present: drug->gene edges, the PPI network, and
    ade_modules.parquet (17/17 axes after the axis reduction -- it was 27/34, and one of the seven
    unscoreable axes was QTc, which had a module all along under the name 'qt_prolongation'). This
    computes that triangle per (pair, axis) and writes it beside the path.

    METHOD (published, re-pointed -- not invented here):
      proximity z  Guney et al., Nat Commun 2016 -- mean over a drug's targets of the shortest PPI
                   distance to the module, z-scored against DEGREE-PRESERVING random target sets
                   (K_PERM=200). Negative z = closer to the module than chance.
      separation   Menche et al., Science 2015 -- S_AB = d_AB - (d_AA + d_BB)/2; S_AB >= 0 means
                   the two target sets are separated rather than overlapping.
      pattern      Cheng, Kovacs, Barabasi, Nat Commun 2019 -- "Complementary Exposure": both
                   modules proximal AND separated.
      CAVEAT to state in any write-up: Cheng validated this for THERAPEUTIC combinations against a
      DISEASE module. Re-pointing it at an ADE module and an adverse outcome is OUR adaptation, not
      something the original work established.

    THRESHOLD DISCIPLINE. Every quantitative column (zA, zB, S_AB, distances, target lists) is
    CONTINUOUS and threshold-free, so a reader can re-derive any cutoff. `z_thresh` affects ONLY
    the derived `mechanism_class` label; its default is the conventional two-standard-deviation
    level (one-sided p<0.025), i.e. a statistical convention rather than a tuned hyper-parameter.
    `shared_target` needs no threshold at all.
    """
    import numpy as _np
    out = df.copy()
    cols = ["ce_computable", "zA", "zB", "S_AB", "shared_target", "n_shared_in_module",
            "neither_alone", "emergence", "n_tgt_a", "n_tgt_b", "tgt_a_in_module", "tgt_b_in_module",
            "module_size", "mechanism_class"]
    if not len(out):
        for c in cols:
            out[c] = pd.Series(dtype="object")
        return out
    try:
        C = Convergence()
    except Exception as e:                      # missing ade_modules / PPI -> degrade, never crash
        if not quiet:
            print(f"[convergence] unavailable ({type(e).__name__}: {e}); columns left empty", flush=True)
        for c in cols:
            out[c] = _np.nan if c in ("zA", "zB", "S_AB") else None
        out["ce_computable"] = False
        return out

    z_cache, s_cache = {}, {}                   # (drug, axis) -> z ;  (a,b) -> S_AB (axis-INDEPENDENT)
    rows = []
    for i, r in enumerate(out.itertuples(index=False)):
        if progress_every and i and i % progress_every == 0 and not quiet:
            print(f"[convergence] {i}/{len(out)}", flush=True)
        A, B, ax = str(r.drug_a), str(r.drug_b), str(r.ade_axis)
        TA, TB = C.tgt.get(A, set()), C.tgt.get(B, set())
        mod = C.modules.get(ax, set())
        shared = TA & TB
        # EMERGENCE, three-valued -- the middle state is the point.
        #   additive  SIDER covers a drug AND lists this axis for it -> a known single-drug effect
        #   emergent  BOTH drugs covered and neither lists the axis  -> the novelty claim holds
        #   unknown   at least one drug absent from SIDER            -> no evidence either way
        # Only `emergent` may be described as a novel drug-drug finding; `unknown` rows are carried
        # so they can be counted, never so they can be claimed.
        _hitA = A in C.covered and ax in C.solo.get(A, set())
        _hitB = B in C.covered and ax in C.solo.get(B, set())
        if _hitA or _hitB:
            emergence = "additive"
        elif A in C.covered and B in C.covered:
            emergence = "emergent"
        else:
            emergence = "unknown"
        na = (emergence == "emergent")
        rec = dict(ce_computable=False, zA=_np.nan, zB=_np.nan, S_AB=_np.nan,
                   shared_target=bool(shared), n_shared_in_module=len(shared & mod),
                   neither_alone=bool(na), emergence=emergence,
                   n_tgt_a=len(TA), n_tgt_b=len(TB),
                   tgt_a_in_module=";".join(sorted(TA & mod)),
                   tgt_b_in_module=";".join(sorted(TB & mod)),
                   module_size=len(mod), mechanism_class="uncomputable")
        # Proximity and separation are DEFINED whether or not the target sets overlap, so they are
        # computed for every scorable row. (score_pair() short-circuits on overlap because it is a
        # CE gate; here we are reporting, and "their targets overlap AND sit on the ADE module" is
        # exactly the additive mechanism a reader needs to see, not a reason to withhold numbers.)
        if TA and TB and mod:
            if (A, ax) not in z_cache:
                z_cache[(A, ax)] = C.proximity_z(TA, ax)
            if (B, ax) not in z_cache:
                z_cache[(B, ax)] = C.proximity_z(TB, ax)
            zA, zB = z_cache[(A, ax)], z_cache[(B, ax)]
            key = (A, B) if A < B else (B, A)
            if key not in s_cache:
                s_cache[key] = C.separation(TA, TB)
            S = s_cache[key]
            if zA is not None and zB is not None and S is not None:
                rec.update(ce_computable=True, zA=round(float(zA), 3), zB=round(float(zB), 3),
                           S_AB=round(float(S), 3))
                # LABELS say exactly what was measured:
                #   additive          they share a target that IS in the ADE's module -> both push
                #                     the same node of that module (the classic additive PD story)
                #   shared_offmodule  they share a target, but none of the shared ones is in the
                #                     module -> the overlap is real but not evidence for THIS ADE
                #   complementary     disjoint targets, both significantly proximal, separated
                #   unexplained       scorable, but neither pattern holds
                if rec["n_shared_in_module"] > 0:
                    rec["mechanism_class"] = "additive"
                elif shared:
                    rec["mechanism_class"] = "shared_offmodule"
                elif zA < z_thresh and zB < z_thresh and S >= 0:
                    rec["mechanism_class"] = "complementary"
                else:
                    rec["mechanism_class"] = "unexplained"
        rows.append(rec)
    ann = pd.DataFrame(rows, index=out.index)
    for c in cols:
        out[c] = ann[c]
    if not quiet:
        vc = out.mechanism_class.value_counts().to_dict()
        print(f"[convergence] {len(out)} rows: " + " · ".join(f"{k} {v}" for k, v in vc.items())
              + f"   (z_thresh={z_thresh} affects ONLY mechanism_class; zA/zB/S_AB/"
                f"n_shared_in_module are threshold-free)", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--generate", action="store_true")
    args = ap.parse_args()
    t0 = time.time(); C = Convergence()
    print(f"[conv] loaded: {C.Nn} PPI genes, {len(C.modules)} specific ADE modules, "
          f"{len(C.name2id)} named drugs ({time.time()-t0:.0f}s)", flush=True)

    if args.test:
        pairs = [("celecoxib","warfarin","hyperkalemia"), ("celecoxib","warfarin","hyponatremia"),
                 ("sertraline","tramadol","serotonin_syndrome"), ("lisinopril","spironolactone","hyperkalemia"),
                 ("simvastatin","warfarin","hyperkalemia"), ("clonidine","tizanidine","hypotension")]
        for a,b,ax in pairs:
            ia,ib = C.name2id.get(a), C.name2id.get(b)
            if not ia or not ib: print(f"  {a}+{b}: id없음"); continue
            if ax not in C.modules: print(f"  {a}+{b} [{ax}]: 모듈 non-specific/없음"); continue
            print(f"  {a}+{b} [{ax}]: {C.score_pair(ia,ib,ax)}")
        return

    if args.generate:
        common = [i for n,i in C.name2id.items() if COMMON.search(n) and C.tgt.get(i)]
        common = sorted(set(common))
        print(f"[conv] common-outpatient drugs with PD targets: {len(common)}", flush=True)
        rows = []; axes = list(C.modules.keys())
        for x in range(len(common)):
            for y in range(x+1, len(common)):
                A, B = common[x], common[y]
                TA, TB = C.tgt.get(A, set()), C.tgt.get(B, set())
                if not TA or not TB or (TA & TB):          # disjoint targets required
                    continue
                S = C.separation(TA, TB)                    # once per pair (axis-independent)
                if S is None or S < 0:                      # CE needs S_AB >= 0 (separated)
                    continue
                for ax in axes:
                    zA = C.proximity_z(TA, ax); zB = C.proximity_z(TB, ax)
                    if zA is None or zB is None: continue
                    if not (zA <= Z_KEEP and zB <= Z_KEEP):  # both SIGNIFICANTLY proximal to ADE module
                        continue
                    if (ax in C.solo.get(A, set())) or (ax in C.solo.get(B, set())):
                        continue                            # neither-drug-alone gate
                    rwr = C.park_overlap(TA, TB, ax)        # Park 2015 signal-overlap on the module
                    rows.append(dict(drug_a=C.id2name.get(A,A), drug_b=C.id2name.get(B,B), axis=ax,
                                     zA=round(zA,3), zB=round(zB,3), S_AB=round(S,3),
                                     conv_score=round(-(zA+zB)/2,3),
                                     rwr_overlap=round(rwr,4) if rwr else 0.0))
            if x % 25 == 0: print(f"    ...{x}/{len(common)} ({time.time()-t0:.0f}s, {len(rows)} kept)", flush=True)
        out = pd.DataFrame(rows).sort_values("conv_score", ascending=False)
        # cap per axis so a single small/noisy module can't flood the shortlist (EXPERIMENTAL)
        out = out.groupby("axis", group_keys=False).head(40).reset_index(drop=True)
        p = D / "convergence_candidates.parquet"; out.to_parquet(p, index=False)
        print(f"\n[conv] KEPT {len(out)} candidates (CE + neither-drug-alone, top-40/axis) -> {p}")
        print("  per-axis counts:", out["axis"].value_counts().to_dict())
        print(out.head(30)[["drug_a","drug_b","axis","zA","zB","S_AB","conv_score"]].to_string(index=False) if len(out) else "  (none)")

if __name__ == "__main__":
    main()
