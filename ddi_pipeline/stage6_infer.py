"""
stage6_infer.py — DISCOVERY + RANKING over UNOBSERVED drug pairs.

Pipeline:
  1. CandidateGenerator: pairs whose two drugs SHARE >= shared_ade_min ADE axes
     (the PD-convergence heuristic), EXCLUDING any known drug_drug pair (canonical).
     If the candidate set exceeds max_candidates, an UNBIASED seeded random subsample
     is taken (NOT a sorted-prefix truncation, which would bias toward low indices).
  2. InferenceEngine: score each pair through the trained encoder+decoder in the CANONICAL
     orientation f(a,b), a<b, and ONLY that one (audit-r7 removed the 0.5*(f(a,b)+f(b,a))
     symmetrization -- see score_batch); the support graph has no drug_drug edges.
  3. DiscoveryRanker: emit one row per (pair, shared axis), filtered to NOVEL (not a
     known pair) and PD (not a known PK pair), sorted by priority desc.

Output columns: drug_a, drug_b, drug_a_name, drug_b_name, ade_axis, model_score,
priority_score. model_score = the RAW EmerGNN logit (rank by this; NOT sigmoid, which
saturates to 1.0 and destroys the candidate ordering). priority_score = model_score +
log(prevalence-prior) so widely-used pairs rank first. Always drug_a < drug_b.
Apply sigmoid(model_score) if a 0-1 probability is wanted for display.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, List, Tuple

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .slices import DEFAULT_SIDER
from .graph_types import SupportGraph
from .utils import canonical_pair, atomic_write_parquet


@dataclass
class DrugProfiles:
    profile: np.ndarray            # [num_drugs, 34] uint8
    index_to_id: list
    axis_names: list

    @classmethod
    def from_stage0(cls, bundle) -> "DrugProfiles":
        return cls(bundle.drug_axis_profile, bundle.graph.index_to_id,
                   bundle.labels.axis_names)

    def axes_of(self, drug_idx: int) -> np.ndarray:
        return np.where(self.profile[drug_idx] > 0)[0]

    def drugs_with_axis(self, axis_idx: int) -> np.ndarray:
        return np.where(self.profile[:, axis_idx] > 0)[0]


class CandidateGenerator:
    def __init__(self, profiles: DrugProfiles, known_pairs: frozenset,
                 max_candidates: Optional[int], shared_ade_min: int,
                 rng: np.random.Generator, include_known: bool = False):
        self.p = profiles
        self.known = known_pairs
        self.max_candidates = max_candidates
        self.shared_ade_min = int(shared_ade_min)
        self.rng = rng
        # triple-novelty: also propose KNOWN pairs (they can carry an undocumented ADE axis);
        # pair-novelty: drop them here. The (pair,axis) triple filter runs in DiscoveryRanker.
        self.include_known = bool(include_known)
        self.truncated = False

    def generate(self) -> List[Tuple[int, int, np.ndarray]]:
        prof = self.p.profile
        n_axes = prof.shape[1]
        cap = self.max_candidates if self.max_candidates else None
        # RESERVOIR sample of unique qualifying pairs across ALL axes (unbiased). Each pair is
        # enumerated EXACTLY ONCE — at its MINIMUM shared axis (dedup with no unbounded seen-set) —
        # and Algorithm-R keeps a uniform `cap`-size subset over the full stream. This replaces the old
        # axis-ordered prefix cut (break when a hard_cap filled), which silently dropped every pair whose
        # only shared axis was high-index (e.g. tendinopathy). Identical SET to the old code when uncapped.
        reservoir: List[Tuple[int, int, np.ndarray]] = []
        t = 0                                          # stream position = # unique qualifying pairs seen
        for k in range(n_axes):
            bucket = self.p.drugs_with_axis(k)
            for i in range(len(bucket)):
                a = int(bucket[i])
                for j in range(i + 1, len(bucket)):
                    b = int(bucket[j])                 # a < b (bucket sorted)
                    if (a, b) in self.known and not self.include_known:
                        continue
                    shared = np.where(np.bitwise_and(prof[a], prof[b]) > 0)[0]
                    if len(shared) < self.shared_ade_min:
                        continue
                    if int(shared[0]) != k:            # dedup: process a pair only at its MIN shared axis
                        continue
                    t += 1
                    if cap is None or len(reservoir) < cap:
                        reservoir.append((a, b, shared))
                    else:
                        r = int(self.rng.integers(0, t))   # Algorithm R: keep with prob cap/t (uniform)
                        if r < cap:
                            reservoir[r] = (a, b, shared)
        self.truncated = (cap is not None and t > cap)
        return reservoir


class InferenceEngine:
    def __init__(self, encoder, decoder, support_graph,
                 node_feat: torch.Tensor, axis_names: list):
        # SupportGraph must be drug_drug-free; a PropagationKG intentionally carries
        # rel-0 DDI facts (candidates are non-known pairs, so never their own edge).
        if hasattr(support_graph, "assert_no_drug_drug"):
            support_graph.assert_no_drug_drug()
        self.encoder = encoder
        self.decoder = decoder
        self.graph = support_graph
        self.node_feat = node_feat
        self.axis_names = axis_names

    @torch.no_grad()
    def score_batch(self, pairs: np.ndarray, axes: Optional[np.ndarray] = None) -> np.ndarray:
        """pairs [M,2] drug indices -> RAW LOGITS [M,34], in the CANONICAL orientation only.

        axes given (E1) -> [M] instead: the logit of THAT axis, from a flow conditioned on it.
        An axis-conditioned encoder's propagation depends on the axis, so one forward is valid
        for one axis only; reading the other 33 columns would report a flow that was asked a
        different question.

        EmerGNN-faithful: rank by the raw score (logit), NOT sigmoid(logit). sigmoid saturates
        to 1.0 in float near high logits and collapses the candidate ordering into ties; the
        logit keeps full discrimination (AUROC/AP are rank metrics -> identical, but the ORDER
        survives). Callers that want a 0-1 probability apply sigmoid for display only.

        NO (A,B)/(B,A) SYMMETRIZATION (audit-r7). This used to average the two orientations, which
        looked principled for an unordered relation but was a train/serve skew:
          * every training label is canonical a<b (verified: 233/233) and every enumerated candidate
            is canonical (verified: 120/120), so the model is ONLY ever fit on f(a,b);
          * the reverse orientation is not new information -- encode_pairs already computes BOTH
            flow directions and returns pair = cat([head_hid, tail_hid]) (stage2_encoder ~:222).
            Swapping the arguments just swaps those two halves, so the decoder's Linear applies the
            weights it learned for the head half to the tail representation, and the query-conditioned
            relation attention (ht = cat([seed(h), seed(t)]), :219) is likewise fed a reversed query.
            f(b,a) is therefore an OFF-DISTRIBUTION evaluation, not a second opinion;
          * and it made the reported metric describe a different function than the candidate list:
            eval_suite.score_pairs scores one orientation, so held-out AUROC/AUPR measured f(a,b)
            while the handoff list was ranked by 0.5*(f(a,b)+f(b,a)).
        Measured on the trained smoke model (200 pairs x 34 axes, pre-reduction): Spearman between the two rankings
        averaged 0.9339 but fell to 0.6706 on the worst axis, where only 1 of the top-10 candidates
        survived the change. Scoring one orientation makes train, eval and serve the same function."""
        self.encoder.eval(); self.decoder.eval()
        # ENFORCE the invariant the no-symmetrization decision rests on. Everything upstream
        # already produces a<b (stage0 asserts it for labels, PDCandidateGenerator emits a<b
        # because drugs_with_axis is sorted, run_full_discovery canonicalizes explicitly), but
        # nothing CHECKED it here -- and if a future caller passes b>a, this function silently
        # evaluates the model off-distribution and ranks the handoff list on it.
        assert bool((pairs[:, 0] < pairs[:, 1]).all()), \
            "score_batch requires canonical pairs (a<b); f(b,a) is off-distribution, not a second opinion"
        h = torch.as_tensor(pairs[:, 0], dtype=torch.long)
        t = torch.as_tensor(pairs[:, 1], dtype=torch.long)
        if axes is not None and bool(getattr(self.encoder, "axis_conditioned", False)):
            ax = torch.as_tensor(np.asarray(axes), dtype=torch.long)
            eo = self.encoder.encode_pairs(self.graph, h, t, self.node_feat, axes=ax)
            lg = self.decoder(eo.pair_repr)
            return lg.gather(1, ax.to(lg.device).view(-1, 1)).squeeze(1).cpu().numpy()
        eo = self.encoder.encode_pairs(self.graph, h, t, self.node_feat)
        return self.decoder(eo.pair_repr).cpu().numpy()


class DiscoveryRanker:
    def __init__(self, engine: InferenceEngine, drug_names: list, index_to_id: list,
                 known_pairs: frozenset, known_pk_pairs: frozenset,
                 axis_names: list, known_triples: Optional[frozenset] = None,
                 novelty_level: str = "triple", allowed_axes=None,
                 solo=None, covered=None):
        self.engine = engine
        self.drug_names = drug_names
        self.index_to_id = index_to_id
        self.known = known_pairs
        self.known_pk = known_pk_pairs
        self.axis_names = axis_names
        # documented (canonical_pair, axis_idx) triples — used when novelty_level=="triple"
        self.known_triples = known_triples if known_triples is not None else frozenset()
        self.novelty_level = novelty_level
        # per-axis handoff gate: axis INDICES allowed to emit. None = every axis.
        self.allowed_axes = None if allowed_axes is None else set(int(k) for k in allowed_axes)
        # SIDER emergence sieve, same contract as run_full_discovery: solo[d,k] drops the cell,
        # covered[d] decides emergent-vs-unknown. None on either = sieve off (nothing dropped, all
        # rows labelled 'unknown' -- never silently labelled emergent without the reference).
        self.solo, self.covered = solo, covered
        self.n_solo_dropped = 0

    def rank(self, candidates, top_k: int, batch_size: int = 256,
             restrict_to_shared_axes: bool = True, ehr_freq_fn=None,
             drug_prior=None) -> pd.DataFrame:
        """drug_prior: optional per-drug-index float array. prior<=0 DROPS the drug (not
        approved / not widely used); priority = model_score * sqrt(prior_a * prior_b) so
        commonly-prescribed pairs rank first (NC-CSF needs co-prescribed patients for power)."""
        cols = ["drug_a", "drug_b", "drug_a_name", "drug_b_name",
                "ade_axis", "model_score", "priority_score", "emergence"]
        if not candidates:
            return pd.DataFrame(columns=cols)
        rows = []
        # audit-r6 C1: exclude DrugBank-recorded pairs described only generically (zero documented
        # triples) — the pair IS recorded, so it is not a novel interaction.
        generic_known = (_generic_known_pairs(self.known, self.known_triples)
                         if self.novelty_level == "triple" else frozenset())
        # E1: with an axis-conditioned encoder a forward is valid for ONE axis, so the surviving
        # (pair, axis) rows are collected first and scored per axis afterwards. With a faithful
        # encoder nothing changes -- the same one-forward-per-chunk call, the same logits, the
        # same order -- so the non-E1 numbers are byte-identical.
        _axis_cond = bool(getattr(self.engine.encoder, "axis_conditioned", False))
        for s in range(0, len(candidates), batch_size):
            chunk = candidates[s:s + batch_size]
            pairs = np.array([[a, b] for a, b, _ in chunk], dtype=np.int64)
            if _axis_cond:
                logits = [None] * len(chunk)
                pending = []                                  # (a, b, ax, logfreq)
            else:
                logits = self.engine.score_batch(pairs)       # [m,34] RAW logits (EmerGNN score)
            for (a, b, shared), lg in zip(chunk, logits):
                key = canonical_pair(a, b)
                # PK pairs are a different mechanism (we do PD discovery) -> always excluded.
                if key in self.known_pk:
                    continue
                if key in generic_known:                  # audit-r6 C1: recorded DDI w/ generic ADE -> not novel
                    continue
                # PAIR novelty (legacy): drop any known pair whole. TRIPLE novelty: keep the pair,
                # drop only its DOCUMENTED axes below (a known pair may carry an undocumented axis).
                if self.novelty_level != "triple" and key in self.known:
                    continue
                if drug_prior is not None and (drug_prior[a] <= 0.0 or drug_prior[b] <= 0.0):
                    continue                                  # keep only widely-used/approved drugs
                axes = shared if restrict_to_shared_axes else range(len(self.axis_names))
                if drug_prior is not None:
                    freq = float(np.sqrt(max(float(drug_prior[a]), 0.0) * max(float(drug_prior[b]), 0.0)))
                elif ehr_freq_fn is not None:
                    freq = float(ehr_freq_fn(a, b))
                else:
                    freq = 1.0
                logfreq = float(np.log(max(freq, 1e-9)))      # prevalence adds in logit space
                for ax in axes:
                    # HANDOFF GATE: an axis that failed its held-out per-axis bar emits nothing.
                    # Placed before the E1 `pending` append so a gated axis costs no forward either.
                    if self.allowed_axes is not None and int(ax) not in self.allowed_axes:
                        continue
                    # EMERGENCE SIEVE: SIDER says one of the two drugs causes this ADE alone.
                    if self.solo is not None and (self.solo[a, int(ax)] or self.solo[b, int(ax)]):
                        self.n_solo_dropped += 1
                        continue
                    if self.novelty_level == "triple" and (key, int(ax)) in self.known_triples:
                        continue                              # this specific ADE axis IS documented
                    if _axis_cond:
                        pending.append((a, b, int(ax), logfreq))
                        continue
                    score = float(lg[ax])                     # model_score = raw logit (EmerGNN)
                    rows.append((
                        self.index_to_id[a], self.index_to_id[b],
                        self.drug_names[a], self.drug_names[b],
                        self.axis_names[int(ax)], score, score + logfreq,
                        _emergence_label(self.covered, a, b) if self.covered is not None
                        else "unknown"))
            if _axis_cond and pending:
                arr = np.array([[a, b] for a, b, _, _ in pending], dtype=np.int64)
                axs = np.array([ax for _, _, ax, _ in pending], dtype=np.int64)
                sc = self.engine.score_batch(arr, axes=axs)   # [K] axis-conditioned logits
                for (a, b, ax, logfreq), score in zip(pending, sc):
                    rows.append((
                        self.index_to_id[a], self.index_to_id[b],
                        self.drug_names[a], self.drug_names[b],
                        self.axis_names[int(ax)], float(score), float(score) + logfreq,
                        _emergence_label(self.covered, a, b) if self.covered is not None
                        else "unknown"))
        df = pd.DataFrame(rows, columns=cols)
        if len(df):
            df = df.sort_values("priority_score", ascending=False,
                                kind="mergesort").reset_index(drop=True)
            df = df.head(top_k)
        return df


class GraphConnectedCandidateGenerator:
    """Candidate pool defined by the GRAPH, not by the DDI label table.

    WHY THIS REPLACES the shared-ADE-axis generator. That one selected pairs on
    drug_axis_profile, which is built by OR-ing the ADE axes of every documented DDI a drug
    appears in -- so a drug with NO documented DDI has an all-zero profile and can never become a
    candidate. Measured: only 3,135 of 16,766 drugs (18.7%) were eligible at all, and the pool was
    therefore defined by what has already been WRITTEN DOWN about interactions, which is the
    opposite of what a mechanism-first discovery claim needs. It also let through pairs the model
    structurally cannot answer for: 62.5% of those candidates had no <=L-hop path, and for such a
    pair the two flows never meet, so pair_repr degenerates to two independent single-drug
    summaries and the score carries no interaction information at all.

    The pool here is
        both drugs widely prescribed (CMS Part D, see build_cms_partd_prevalence.py)
        AND both carry >=1 pharmacological edge in the KG
        AND connected within L hops
        AND not an already-recorded DDI
        AND not a recorded PK pair
    i.e. exactly the questions the model can answer, chosen without consulting the DDI labels.

    CONNECTIVITY TEST. d(a,b) <= L iff  ring_ka(a) INTERSECT ring_kb(b) != {}  with
    ka = ceil(L/2), kb = floor(L/2) -- a path of length <= L has a midpoint within ka of one end
    and kb of the other. Rings are packed bitsets so the ~10^5-10^6 pair tests stay exact.

    MEASURED at L=4 on the deployed graph with the CMS >=10,000-fills set:
        972 drug_ids matched, of which 433 carry any pharmacological edge (55.5% of widely
        prescribed drugs have NO target/contraindication annotation in OptimusKG -- the real
        coverage ceiling of this study, and it must be reported);
        93,528 pairs -> 92,375 connected within 4 hops (98.8%) -> 52,190 unrecorded (55.8%).
        Note 98.8%: once both drugs have any edge they are almost always within 4 hops, so the
        binding constraint is ANNOTATION, not path length.
    """

    def __init__(self, graph, known_pairs, known_pk_pairs, prevalence_ids, n_layers: int,
                 n_axes: int, max_candidates=None, rng=None, axes_mode: str = "all",
                 profile=None):
        self.g = graph
        self.known = known_pairs
        self.known_pk = known_pk_pairs
        self.prevalence_ids = set(str(x) for x in prevalence_ids)
        self.L = int(n_layers)
        self.n_axes = int(n_axes)
        self.max_candidates = max_candidates
        self.rng = rng if rng is not None else np.random.default_rng(0)
        # "all"    -> every axis is asked of every pair: the pool stays completely label-free.
        # "shared" -> only axes both drugs already carry (needs `profile`); reintroduces the label
        #             dependency this generator exists to remove, so it is NOT the default.
        self.axes_mode = str(axes_mode)
        self.profile = profile
        self.truncated = False
        self.stats = {}

    # ---- ring construction -------------------------------------------------------------
    def _rings(self, drugs, indptr, nbr, N, k):
        """Packed-bitset k-ring (inclusive) for each drug, self-loops excluded from expansion."""
        nbytes = (N + 7) // 8
        bits = np.zeros((len(drugs), nbytes), dtype=np.uint8)
        for i, d in enumerate(drugs):
            frontier = np.array([d], dtype=np.int64)
            seen = np.zeros(N, dtype=bool); seen[d] = True
            for _ in range(k):
                acc = []
                for u in frontier:
                    r = nbr[indptr[u]:indptr[u + 1]]
                    acc.append(r[r != u])
                if not acc:
                    break
                nxt = np.unique(np.concatenate(acc))
                nxt = nxt[~seen[nxt]]
                if not len(nxt):
                    break
                seen[nxt] = True
                frontier = nxt
            bits[i] = np.packbits(seen)
        return bits

    def generate(self):
        from .propagation_kg import build_skeleton, build_propagation_kg, _csr_by_dst
        import torch
        g = self.g
        kg = build_propagation_kg(g, set(), "serve", build_skeleton(g))
        N = int(kg.num_nodes)
        A_to = torch.cat([kg.edge_dst, kg.edge_src]); A_from = torch.cat([kg.edge_src, kg.edge_dst])
        indptr, nbr = _csr_by_dst(A_to, A_from, N)
        indptr = indptr.numpy(); nbr = nbr.numpy()

        ids = [str(x) for x in g.index_to_id]
        in_prev = [i for i in range(g.num_drugs) if ids[i] in self.prevalence_ids]
        # a drug whose only incident edge is its own idd self-loop is isolated: it can never share a
        # ring with anything, and asking the model about it yields a bias-only representation.
        def n_real(v):
            r = nbr[indptr[v]:indptr[v + 1]]
            return int(np.unique(r[r != v]).size)
        D = [i for i in in_prev if n_real(i) > 0]
        self.stats.update(n_prevalence=len(self.prevalence_ids), n_in_graph=len(in_prev),
                          n_connectable=len(D))
        if len(D) < 2:
            print(f"[stage6] graph-connected pool EMPTY: {len(in_prev)} prevalence drugs in graph, "
                  f"{len(D)} with edges. Check the prevalence table matches this graph.", flush=True)
            return []

        ka, kb = (self.L + 1) // 2, self.L // 2
        bits_a = self._rings(D, indptr, nbr, N, ka)
        bits_b = bits_a if ka == kb else self._rings(D, indptr, nbr, N, kb)

        out, tot, conn = [], 0, 0
        cap = self.max_candidates or None
        t = 0
        for i in range(len(D) - 1):
            ov = np.bitwise_and(bits_a[i], bits_b[i + 1:]).any(axis=1)
            if ka != kb:                     # odd L: a path may hug either end, so test both ways
                ov |= np.bitwise_and(bits_b[i], bits_a[i + 1:]).any(axis=1)
            js = np.nonzero(ov)[0] + i + 1
            tot += len(D) - i - 1; conn += len(js)
            a = int(D[i])
            for j in js:
                c = int(D[j])
                key = (a, c) if a < c else (c, a)
                if key in self.known or key in self.known_pk:
                    continue
                if self.axes_mode == "shared" and self.profile is not None:
                    shared = np.where(np.bitwise_and(self.profile[key[0]], self.profile[key[1]]) > 0)[0]
                    if not len(shared):
                        continue
                else:
                    shared = np.arange(self.n_axes)
                t += 1
                if cap is None or len(out) < cap:
                    out.append((key[0], key[1], shared))
                else:                        # Algorithm R: uniform cap-size subset of the stream
                    r = int(self.rng.integers(0, t))
                    if r < cap:
                        out[r] = (key[0], key[1], shared)
        self.truncated = (cap is not None and t > cap)
        self.stats.update(n_pairs=tot, n_connected=conn, n_pool=t, n_emitted=len(out))
        print(f"[stage6] graph-connected pool: {len(self.prevalence_ids):,} widely-prescribed ids -> "
              f"{len(in_prev):,} in graph -> {len(D):,} with edges | pairs {tot:,} -> "
              f"connected<=L{self.L} {conn:,} ({100*conn/max(tot,1):.1f}%) -> unrecorded & non-PK "
              f"{t:,} | emitted {len(out):,} (axes_mode={self.axes_mode})", flush=True)
        return out


def load_prevalence_ids(path) -> set:
    """drug_ids from a prevalence table (build_cms_partd_prevalence.py). Empty set if absent."""
    p = Path(path)
    if not p.exists():
        return set()
    return set(pd.read_csv(p)["drug_id"].astype(str))


def load_sider_solo(path, index_to_id, axis_names):
    """SIDER single-drug ADE reference -> (solo[n_drugs, K] bool, covered[n_drugs] bool).

    THE EMERGENCE SIEVE. This project claims EMERGENT adverse events: ones that appear when two
    drugs are taken together and that NEITHER drug produces on its own. SIDER is the single-drug
    ground truth for the second half of that sentence -- FDA-label side effects for one ingredient
    at a time -- so a candidate (A, B, axis k) where SIDER already records k for A alone is not an
    emergent finding, it is that drug's known monograph effect with a second drug beside it.

    THREE STATES, and the difference between them is the difference between a measurement and an
    assumption:
        solo[d, k]   SIDER covers drug d AND lists axis k for it   -> DROPPED before ranking
        covered[d]   SIDER has ANY side-effect data for drug d
      A pair is `emergent` only when BOTH drugs are covered and neither lists the axis; if either
      drug is absent from SIDER the pair is `unknown` -- we did not observe that it lacks the ADE,
      we merely have no record. Reading absence-of-data as absence-of-effect is what made an
      earlier version report 200/200 candidates as emergent while only 28% of the pairs had both
      drugs in the reference at all.

    SIDER ONLY, deliberately: OnSIDES covers far more drugs but is a broad automatic parse, and
    unioning the two would let its noise decide which candidates are allowed to be called novel.
    A narrower reference that says "unknown" honestly beats a wider one that guesses.
    """
    p = Path(path)
    n, K = len(index_to_id), len(axis_names)
    solo = np.zeros((n, K), dtype=bool)
    covered = np.zeros(n, dtype=bool)
    if not p.exists():
        print(f"[stage6] WARNING: SIDER profile missing at {p} -> emergence sieve DISABLED; every "
              f"candidate will be labelled 'unknown' and NOTHING is dropped for being a known "
              f"single-drug effect. Build it with scripts/build_sider_axis.py.", flush=True)
        return solo, covered
    ax_idx = {str(a): i for i, a in enumerate(axis_names)}
    df = pd.read_parquet(p)
    by_id = {str(r.drug_id): (bool(r.covered), r.axes) for r in df.itertuples(index=False)}
    for i, did in enumerate(index_to_id):
        rec = by_id.get(str(did))
        if rec is None:
            continue
        cov, axes = rec
        covered[i] = cov
        if not cov or axes is None:
            continue
        for a in (axes if isinstance(axes, (list, tuple, np.ndarray)) else str(axes).split("|")):
            j = ax_idx.get(str(a))
            if j is not None:
                solo[i, j] = True
    print(f"[stage6] SIDER emergence sieve: {int(covered.sum()):,}/{n:,} drugs covered; "
          f"{int(solo.sum()):,} (drug, axis) single-drug effects will be dropped from candidates",
          flush=True)
    return solo, covered


def _emergence_label(covered, a: int, b: int) -> str:
    """`emergent` = both drugs are IN SIDER and neither lists the axis (the solo hit was already
    dropped upstream). `unknown` = at least one drug is absent from SIDER, so the pair carries no
    evidence either way and the novelty claim is not made for it."""
    return "emergent" if (covered[a] and covered[b]) else "unknown"


def _build_known_triples(bundle) -> frozenset:
    """Documented (canonical_pair, axis_idx) triples from the PD+specific label set —
    the granular 'what is already in DrugBank' used for triple-level novelty."""
    lp = bundle.labels.pairs
    ll = bundle.labels.labels
    lp = lp.numpy() if hasattr(lp, "numpy") else np.asarray(lp)
    ll = ll.numpy() if hasattr(ll, "numpy") else np.asarray(ll)
    kt = set()
    for i in range(len(lp)):
        key = canonical_pair(int(lp[i][0]), int(lp[i][1]))
        for ax in np.where(ll[i] > 0)[0]:
            kt.add((key, int(ax)))
    return frozenset(kt)


def _generic_known_pairs(known_pairs, known_triples) -> frozenset:
    """DrugBank-recorded DDI pairs that contribute ZERO (pair,axis) triples (audit-r6 C1). These are
    interactions recorded in DrugBank only with a GENERIC ADE ("adverse effects can be increased"), no
    specific axis. Under triple novelty they would otherwise be emitted as FULLY novel on every axis —
    but the PAIR itself IS recorded, violating the project target ("PD DDI NOT recorded in DrugBank").
    Exclude them entirely. Pairs WITH >=1 specific label keep triple novelty (documented axes dropped
    per-axis, undocumented axes remain discoverable). [Relax by setting novelty_level to a pair-mode or
    reverting this exclusion if new-ADE-for-recorded-pair discovery is explicitly wanted.]"""
    with_triple = {p for (p, _ax) in known_triples}
    return frozenset(set(known_pairs) - with_triple)


def run_stage6_infer(config, encoder, decoder, bundle, node_feat,
                     write: bool = False, eval_kg=None, drug_prior=None,
                     allowed_axes=None) -> pd.DataFrame:
    """allowed_axes: axis INDICES permitted to emit (the per-axis handoff gate; None = all).

    This path and run_full_discovery BOTH write a candidates.parquet, and gating only one of them
    meant run_experiment's artifact still carried axes the gate had rejected -- two candidate files
    with different admission rules and nothing on their face to say which was which."""
    from .utils import make_generators
    from .propagation_kg import build_serve_kg, lift_support_to_prop
    g_np, _ = make_generators(config.seed)
    profiles = DrugProfiles.from_stage0(bundle)
    nlevel = getattr(config.infer, "novelty_level", "triple")
    mode = str(getattr(config, "candidate_mode", "shared_axis"))
    if mode == "graph_connected":
        prev = load_prevalence_ids(getattr(config, "cms_prevalence_path", ""))
        if not prev:
            raise FileNotFoundError(
                f"candidate_mode='graph_connected' needs the prescription-volume table at "
                f"{getattr(config, 'cms_prevalence_path', '?')}. Build it with "
                f"`python scripts/build_cms_partd_prevalence.py`, or set candidate_mode="
                f"'shared_axis' to use the legacy label-based pool.")
        gen = GraphConnectedCandidateGenerator(
            bundle.graph, bundle.known_pairs, bundle.known_pk_pairs, prev,
            n_layers=int(config.n_layers), n_axes=int(bundle.labels.n_axes),
            max_candidates=config.infer.max_candidates, rng=g_np,
            axes_mode=str(getattr(config, "candidate_axes_mode", "all")),
            profile=bundle.drug_axis_profile)
    else:
        gen = CandidateGenerator(profiles, bundle.known_pairs,
                                 config.infer.max_candidates, config.infer.shared_ade_min,
                                 g_np, include_known=(nlevel == "triple"))
    candidates = gen.generate()
    known_triples = _build_known_triples(bundle)
    # serve KG. Baseline (train/serve-skew fix): fact-bearing serve KG = all known DDIs as rel-0 facts,
    # matching training. LEAK GATE for triple-novelty: scoring a KNOWN pair must NOT expose its OWN DDI
    # edge, so in standard mode we remove the scored known pairs' facts. NOTE: this is a single
    # BATCH-GLOBAL removal (every scored known pair's fact dropped from one shared serve KG), NOT a
    # per-query rebuild — a CONSERVATIVE SUPERSET of training's per-query removal. It still prevents
    # self-leak, and ranking stays self-consistent (all candidates see the same graph), but the removed
    # facts make the serve graph slightly sparser than any single training query saw, so ABSOLUTE logits
    # are mildly mis-calibrated on this non-mechanism path (relative ranking unaffected). mechanism-only
    # serve is already DDI-free -> no leak, use as-is.
    mech = bool(getattr(config.train, "mechanism_only", False))
    # graph_connected never emits a known pair, so there is no own-DDI-edge to hide from.
    if nlevel == "triple" and not mech and mode != "graph_connected":
        cand_known = {canonical_pair(a, b) for a, b, _ in candidates} & set(bundle.known_pairs)
        graph = build_serve_kg(bundle.graph, set(bundle.known_pairs) - cand_known)
    elif eval_kg is not None:
        graph = eval_kg
    elif mech:
        graph = lift_support_to_prop(bundle.graph)
    else:
        graph = build_serve_kg(bundle.graph, bundle.known_pairs)
    engine = InferenceEngine(encoder, decoder, graph, node_feat,
                             bundle.labels.axis_names)
    _solo, _covered = load_sider_solo(
        getattr(config, "sider_profile_path", "") or
        # CANONICALISED BUILD when nothing set sider_profile_path. gen_candidates.py sets it to
        # the canon file already; this fallback is what a stage6 inside a training run gets, and
        # it was the raw build. See ddi_pipeline/slices.DEFAULT_SIDER for the measured cost.
        (Path(getattr(config, "derived_dir", ".")) / Path(DEFAULT_SIDER).name),
        bundle.graph.index_to_id, bundle.labels.axis_names)
    ranker = DiscoveryRanker(engine, bundle.graph.drug_names,
                             bundle.graph.index_to_id, bundle.known_pairs,
                             bundle.known_pk_pairs, bundle.labels.axis_names,
                             known_triples=known_triples, novelty_level=nlevel,
                             allowed_axes=allowed_axes, solo=_solo, covered=_covered)
    df = ranker.rank(candidates, config.infer.top_k, serve_batch_size(config),
                     config.infer.restrict_to_shared_axes, drug_prior=drug_prior)
    if ranker.n_solo_dropped:
        print(f"[stage6] emergence sieve: dropped {ranker.n_solo_dropped:,} (pair,axis) cells whose "
              f"ADE SIDER records for one of the two drugs ALONE (additive, not emergent)", flush=True)
    if len(df):
        _ec = df["emergence"].value_counts().to_dict()
        print(f"[stage6] surviving rows by emergence: {_ec}  "
              f"(`unknown` = at least one drug absent from SIDER -> the novelty claim is NOT made "
              f"for those rows; they are kept, not asserted)", flush=True)
    if gen.truncated:
        print(f"[stage6] NOTE: candidate set capped to {config.infer.max_candidates} "
              f"by UNBIASED random subsample (not a discovery-complete sweep).")
    if write:
        atomic_write_parquet(df, config.infer.output_path)
    return df


def serve_batch_size(config) -> int:
    """Batch size for every SERVE/DISCOVERY scoring pass (audit-r7 A1).

    The receptive field is NO LONGER a function of this value: the encoder holds nodes-per-pair
    invariant (stage2_encoder.nodes_per_pair = train.subgraph_max_nodes / train.batch_queries) and
    scales the union budget with the segment, so a pair gets the SAME neighbourhood at any batch.
    Before that fix the union budget was fixed and the per-pair field was max_nodes/B, which
    collapsed to 4.7 at eval's batch 256 and 2.3 at discovery's batch 512 -- where the five-node
    convergence motif L=4 exists for cannot physically fit.

    WHAT nodes_per_pair ACTUALLY IS NOW depends on the deployed training config, so the number is
    not baked in here. At the deployed SMN=300 / BATCHQ=16 it is 18.8, and because this function
    preserves it, train and serve see the same field -- there is no skew either way. Measured on
    the real graph, on 640 sampled training pairs, against the quantity that matters (are a pair's
    two endpoints reachable from each other INSIDE the extracted subgraph):

        nodes/pair   4-hop reachable   relative propagation work
             300.0            41.4%       1.00x   (the SMN=1200 / BATCHQ=4 era)
              75.0            41.2%       0.09x   (SMN=300  / BATCHQ=4)
              18.8            38.4%       0.02x   (SMN=300  / BATCHQ=16, deployed)

    i.e. -3.0pp of reachability for ~50x less propagation work. The budget stopped being the
    binding constraint long before 18.8: ~50% of positive pairs have no <=4-hop path in the graph
    AT ALL, so enlarging the neighbourhood cannot manufacture one.

    This remains a throughput knob rather than a correctness one. Keep it <= 64."""
    return max(1, int(getattr(config.infer, "serve_batch_size", 64)))


def run_full_discovery(config, encoder, decoder, bundle, node_feat, *, eval_kg=None,
                       drug_scope: str = "smiles", top_k_per_axis: int = 50,
                       max_pairs: Optional[int] = None, batch_size: Optional[int] = None,
                       drug_prior=None, pair_source=None, allowed_axes=None):
    """FULL-candidate discovery (the 'test = all non-known PD pairs' framework).

    Enumerate EVERY unordered pair among a drug scope, EXCLUDE DrugBank-known pairs,
    score every ADE axis (no shared-axis narrowing), and keep the top_k_per_axis
    candidates per axis via streaming heaps (so the axes x millions-of-pairs grid is
    never materialized). New drugs ARE includable (drug_scope='smiles' -> any drug with
    ChemBERTa features is scoreable in M-mode even with no biomedical edges).

    allowed_axes: optional set of axis INDICES permitted to emit candidates. This is the handoff
    gate -- an axis whose held-out per-axis AUPR did not clear the pre-declared bar has not been
    shown to have learned anything, so its top-k would be noise wearing a rank. Axis reduction
    (34->17) removed the axes that could not be evaluated at all; this removes the ones that COULD
    be evaluated and failed, on measurement rather than on a row count. None = all axes.

    drug_scope: 'smiles' (drugs with SMILES, incl. emerging) | 'all' (every drug) |
                'profile' (only drugs already in a known PD pair).

    pair_source (preferred): an explicit iterable of canonical (a,b) drug-index pairs, e.g. from
    GraphConnectedCandidateGenerator. When given, drug_scope is IGNORED and no combinatorial
    enumeration happens -- the pool has already been defined by the graph (widely prescribed +
    has a pharmacological edge + within L hops + unrecorded). This matters: the combinatorial
    path enumerates every pair in the scope, including pairs the model structurally cannot answer
    for (no <=L-hop path -> the two flows never meet -> pair_repr is two independent single-drug
    summaries), and then ranks those scores alongside real ones.
    Returns (DataFrame[drug_a,drug_b,names,ade_axis,model_score], meta). On CPU bound the
    cost with max_pairs; the full scope (~51M pairs for 'smiles') needs a GPU.
    """
    import heapq
    import itertools
    from .propagation_kg import build_serve_kg
    if batch_size is None:                     # audit-r7 A1: serve batch == training batch
        batch_size = serve_batch_size(config)
    g = bundle.graph
    if drug_scope == "all":
        drugs = list(range(g.num_drugs))
    elif drug_scope == "profile":
        drugs = [i for i in range(g.num_drugs) if bool(bundle.drug_axis_profile[i].any())]
    else:  # 'smiles' — includes emerging drugs (features exist even with no edges)
        drugs = [i for i in range(g.num_drugs) if g.drug_smiles[i]]
    if drug_prior is not None:
        drugs = [i for i in drugs if float(drug_prior[i]) > 0.0]   # widely-used/approved gate (+ big speedup)
    drugs = sorted(drugs)
    known = bundle.known_pairs
    known_pk = bundle.known_pk_pairs           # PD-only invariant: PK-mechanism pairs are never candidates
    nlevel = getattr(config.infer, "novelty_level", "triple")
    known_triples = _build_known_triples(bundle)
    generic_known = _generic_known_pairs(known, known_triples) if nlevel == "triple" else frozenset()
    if generic_known:
        print(f"[discovery] excluding {len(generic_known):,} DrugBank-recorded pairs described only "
              f"generically (audit-r6 C1: recorded interaction, not novel)", flush=True)
    # TRIPLE mode scores KNOWN pairs (for undocumented axes) -> every scored known pair's own
    # edge would leak on a fact-bearing serve KG, so full-sweep triple discovery scores on the
    # DDI-free graph (leak-safe for ALL known pairs; anti-tautological). PAIR mode: fact-bearing.
    from .propagation_kg import lift_support_to_prop
    if nlevel == "triple":
        serve = lift_support_to_prop(g)
    else:
        serve = eval_kg if eval_kg is not None else build_serve_kg(g, known)
    engine = InferenceEngine(encoder, decoder, serve, node_feat, bundle.labels.axis_names)
    K = int(config.n_ade_axes)
    heaps = [[] for _ in range(K)]                    # per-axis min-heaps of (score,a,b)
    total = len(drugs) * (len(drugs) - 1) // 2
    buf, n_scored = [], 0
    # AXIS GATE: axes whose held-out performance did not clear the pre-declared bar emit NO
    # candidates. `None` = every axis (the historical behaviour). Scoring is skipped for gated
    # axes as well, so an E1 sweep also pays nothing for them.
    _axes_iter = sorted(allowed_axes) if allowed_axes is not None else list(range(K))
    # EMERGENCE SIEVE, applied HERE rather than in a downstream filter script: a (pair, axis) whose
    # ADE is a documented single-drug effect of either drug is not a candidate at all, so it must
    # never enter a heap, never consume a top-k slot, and never appear in a rank. Filtering it after
    # the fact would leave the published ranking computed over rows we had already decided to reject.
    _solo, _covered = load_sider_solo(
        getattr(config, "sider_profile_path", "") or
        # CANONICALISED BUILD when nothing set sider_profile_path. gen_candidates.py sets it to
        # the canon file already; this fallback is what a stage6 inside a training run gets, and
        # it was the raw build. See ddi_pipeline/slices.DEFAULT_SIDER for the measured cost.
        (Path(getattr(config, "derived_dir", ".")) / Path(DEFAULT_SIDER).name),
        g.index_to_id, bundle.labels.axis_names)
    n_solo_dropped = 0
    # E1 CRASH FIX. An axis-conditioned encoder changes the PROPAGATION per axis, so one forward is
    # valid for exactly one axis: score_batch must be called per axis and its per-row scalar taken.
    # This path called score_batch(arr) with no `axes`, which lands in the axis-free branch and trips
    # EmerGNNEncoder._query's `assert axes is not None` -- i.e. --axis-conditioned + full-discovery
    # (which auto-triggers on --mechanism) died on the first flush. DiscoveryRanker.rank had already
    # been given an E1 branch; this one had not.
    # COST: E1 needs len(_axes_iter) forwards per pair where the axis-free encoder needs 1, because
    # without conditioning all K logits come from ONE shared pair representation. That is the real
    # price of E1 at inference and it is linear in the number of axes -- the 34->17 reduction halves
    # it. Reported once so the run cost is never a surprise.
    _axis_cond = bool(getattr(encoder, "axis_conditioned", False))
    if _axis_cond:
        print(f"[discovery] axis-conditioned encoder: {len(_axes_iter)} forwards per pair "
              f"(one per scored axis), not 1 — total {len(_axes_iter)}x the axis-free cost", flush=True)

    def _flush():
        nonlocal n_scored, n_solo_dropped
        if not buf:
            return
        arr = np.array(buf, dtype=np.int64)
        if _axis_cond:
            # [m, K] filled only at the scored axes; gated axes stay -inf and never enter a heap.
            probs = np.full((arr.shape[0], K), -np.inf, dtype=np.float64)
            for k in _axes_iter:
                # SIEVE BEFORE THE FORWARD, not after. Under E1 each (pair, axis) costs its own
                # encoder pass, so scoring a cell we are about to discard as a known single-drug
                # effect is pure waste -- measured at full scale the SIDER sieve rejects 30.3% of
                # cells, i.e. ~268,500 of 887,230 forwards. Restricting the batch to the surviving
                # rows removes exactly that. (The axis-free branch below already gets all K logits
                # from ONE pass, so there is nothing to save there.)
                keep = ~(_solo[arr[:, 0], k] | _solo[arr[:, 1], k])
                n_keep = int(keep.sum())
                if n_keep == 0:
                    continue
                sub = arr[keep] if n_keep < arr.shape[0] else arr
                probs[keep, k] = engine.score_batch(
                    sub, axes=np.full(n_keep, k, dtype=np.int64))
        else:
            probs = engine.score_batch(arr)           # [m, K] raw logits, canonical only
        for r in range(arr.shape[0]):
            a, b = int(arr[r, 0]), int(arr[r, 1])          # a<b (drugs sorted) -> canonical
            for k in _axes_iter:
                if _solo[a, k] or _solo[b, k]:              # SIDER: one drug causes it ALONE
                    n_solo_dropped += 1
                    continue                                # additive, not emergent -> not a candidate
                if nlevel == "triple" and ((a, b), k) in known_triples:
                    continue                                # documented (pair,axis) -> not novel
                sc = float(probs[r, k])
                h = heaps[k]
                if len(h) < top_k_per_axis:
                    heapq.heappush(h, (sc, a, b))
                elif sc > h[0][0]:
                    heapq.heapreplace(h, (sc, a, b))
        n_scored += arr.shape[0]
        buf.clear()

    # UNBIASED truncation (audit-r6 C5): a fixed sorted-index combinations order makes a --max-pairs cut
    # drop a LOW-DRUG-INDEX prefix (every pair among the highest-index drugs is never scored). Shuffle the
    # enumeration order with a SEEDED rng so the cut is a uniform random subsample; canonicalize each pair
    # to a<b afterward (score_batch REQUIRES canonical a<b; so do the known/triple/heap checks).
    if pair_source is not None:
        _pairs = [((x, y) if x < y else (y, x)) for x, y in pair_source]
        print(f"[stage6] full-discovery over an EXPLICIT pool of {len(_pairs):,} pairs "
              f"(drug_scope ignored)", flush=True)
        _iter = iter(_pairs)
    else:
        _order = list(drugs)
        np.random.default_rng(int(getattr(config, "seed", 0))).shuffle(_order)
        _iter = itertools.combinations(_order, 2)
    stop = False
    for a0, b0 in _iter:
        a, b = (a0, b0) if a0 < b0 else (b0, a0)      # canonical a<b
        if (a, b) in known_pk:                        # PD-only: never a PK pair (any novelty_level)
            continue
        if (a, b) in generic_known:                   # audit-r6 C1: recorded DDI w/ only generic ADE ->
            continue                                  #   the pair IS in DrugBank, not a novel interaction
        if nlevel != "triple" and (a, b) in known:    # pair-novelty: skip ALL known pairs
            continue
        buf.append((a, b))
        if len(buf) >= batch_size:
            _flush()
            if max_pairs and n_scored >= max_pairs:
                stop = True
        if stop:
            break
    _flush()

    names, ids, axn = g.drug_names, g.index_to_id, bundle.labels.axis_names
    # per-drug known-DDI degree -> novelty coverage (candidates touching a zero-prior-DDI drug
    # are the ones the tautological shared-axis generator could NEVER have proposed).
    if known:
        ka = np.fromiter((v for pair in known for v in pair), dtype=np.int64)
        deg = np.bincount(ka, minlength=g.num_drugs)
    else:
        deg = np.zeros(g.num_drugs, dtype=np.int64)
    rows, zero_ddi = [], 0
    for k in _axes_iter:                                      # gated axes emit nothing
        for (lg, a, b) in heaps[k]:                           # lg = raw logit (EmerGNN score)
            if drug_prior is not None:
                freq = float(np.sqrt(max(float(drug_prior[a]), 0.0) * max(float(drug_prior[b]), 0.0)))
                pri = lg + float(np.log(max(freq, 1e-9)))      # prevalence adds in logit space
            else:
                pri = lg
            rows.append((ids[a], ids[b], names[a], names[b], axn[k], lg, pri,
                         _emergence_label(_covered, a, b)))
            if deg[a] == 0 or deg[b] == 0:
                zero_ddi += 1
    df = pd.DataFrame(rows, columns=["drug_a", "drug_b", "drug_a_name", "drug_b_name",
                                     "ade_axis", "model_score", "priority_score", "emergence"])
    if len(df):
        df = df.sort_values("priority_score", ascending=False, kind="mergesort").reset_index(drop=True)
    meta = {"drug_scope": drug_scope, "n_candidate_drugs": len(drugs),
            "total_possible_pairs": total, "pairs_scored": n_scored,
            # triple mode scores known pairs (for undocumented axes) rather than excluding them
            "known_excluded": (0 if nlevel == "triple" else len(known)),
            "known_pk_excluded": len(known_pk), "top_k_per_axis": top_k_per_axis,
            "complete": not stop,
            # NO SILENT CAPS: which axes were allowed to emit, and which were gated out, is part of
            # what the candidate list means. A reader must never have to infer it from absences.
            # emergence sieve accounting -- how many (pair,axis) cells SIDER rejected as a known
            # single-drug effect, and how many survivors we can actually CALL emergent vs merely
            # have no record for. Both belong in the artifact: "emergent" is the paper's claim and
            # "unknown" is the population that claim is NOT made about.
            "sider_solo_dropped": n_solo_dropped,
            "sider_drugs_covered": int(_covered.sum()),
            "n_emergent": int((df["emergence"] == "emergent").sum()) if len(df) else 0,
            "n_unknown": int((df["emergence"] == "unknown").sum()) if len(df) else 0,
            "n_axes_total": K, "n_axes_emitting": len(_axes_iter),
            "axes_emitting": [str(axn[k]) for k in _axes_iter],
            "axes_gated_out": [str(axn[k]) for k in range(K) if k not in set(_axes_iter)],
            "axis_conditioned": _axis_cond,
            "novelty_coverage_zeroDDI": round((zero_ddi / len(rows)) if rows else 0.0, 4)}
    return df, meta


def _selftest() -> None:
    from .config import PipelineConfig
    from .stage0_data import load_stage0
    from .registry import autoload, build_featurizer, build_encoder, build_decoder
    autoload()
    cfg = PipelineConfig.smoke_config()
    bundle = load_stage0(cfg)
    feat = build_featurizer(cfg)
    enc = build_encoder(cfg, bundle.graph)
    dec = build_decoder(cfg, in_dim=enc.out_dim)
    with torch.no_grad():
        node_feat, _ = feat(bundle.graph)
    df = run_stage6_infer(cfg, enc, dec, bundle, node_feat)
    assert list(df.columns) == ["drug_a", "drug_b", "drug_a_name", "drug_b_name",
                                "ade_axis", "model_score", "priority_score", "emergence"]
    assert len(df) <= cfg.infer.top_k
    # EMERGENCE SIEVE contract: `additive` must never reach the artifact (those cells are dropped
    # before scoring), and every surviving row is one of the two states we are willing to publish.
    assert set(df["emergence"]) <= {"emergent", "unknown"}, set(df["emergence"])
    if len(df):
        kt = _build_known_triples(bundle)
        nlevel = getattr(cfg.infer, "novelty_level", "triple")
        assert np.isfinite(df["priority_score"]).all()
        assert df["priority_score"].is_monotonic_decreasing
        # novelty + canonical + PD checks (TRIPLE novelty: a known pair may appear for an
        # UNDOCUMENTED axis, but never a documented (pair,axis) triple)
        for _, r in df.iterrows():
            a = bundle.graph.id_to_index[r["drug_a"]]
            b = bundle.graph.id_to_index[r["drug_b"]]
            assert a < b, "non-canonical output row"
            assert r["ade_axis"] in bundle.labels.axis_names
            ax = bundle.labels.axis_names.index(r["ade_axis"])
            if nlevel == "triple":
                assert (canonical_pair(a, b), ax) not in kt, "emitted a DOCUMENTED (pair,axis) triple"
            else:
                assert canonical_pair(a, b) not in bundle.known_pairs, "emitted a known pair"
            assert canonical_pair(a, b) not in bundle.known_pk_pairs, "emitted a PK pair"
    print(f"[stage6] OK discovery ranked {len(df)} rows; novel+PD+canonical+sorted PASS")
    if len(df):
        print(df.head(3).to_string(index=False))

    # regression guard: run_full_discovery must ALSO honor PD-only (no known_pk pair) + triple novelty
    fdf, _ = run_full_discovery(cfg, enc, dec, bundle, node_feat, drug_scope="profile",
                                top_k_per_axis=5, max_pairs=5000)
    if len(fdf):
        kt2 = _build_known_triples(bundle)
        aidx = {v: i for i, v in enumerate(bundle.labels.axis_names)}
        nlevel2 = getattr(cfg.infer, "novelty_level", "triple")
        for _, r in fdf.iterrows():
            ia = bundle.graph.id_to_index[r["drug_a"]]
            ib = bundle.graph.id_to_index[r["drug_b"]]
            key = canonical_pair(ia, ib)
            assert key not in bundle.known_pk_pairs, "full_discovery emitted a PK pair"
            if nlevel2 == "triple":
                assert (key, aidx[r["ade_axis"]]) not in kt2, "full_discovery emitted a documented triple"
    print(f"[stage6] OK run_full_discovery ({len(fdf)} rows): PD-only + triple novelty PASS")


if __name__ == "__main__":
    _selftest()
