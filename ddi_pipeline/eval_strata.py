"""Evaluation strata for the control programme: mechanism-evaluability and chemical novelty.

Both are `strata_fn(ctx) -> {name: bool mask over eval rows}`, the signature
`scripts/score_expA.py:run()` already accepts, so P4 and P9(a) are rescorings of checkpoints that
already exist -- no retraining. See docs/P_EXPERIMENTS.md.

WHY A MODULE AND NOT A SECOND SCORER. score_expA's own docstring sets the rule: one scoring pass,
one split rebuild, every stratification parameterised through `strata_fn`. A stratum that rebuilt
the split itself would be free to drift, and the first sign of the drift would be two different
AUROCs for the same checkpoint with nothing to say which was right.

TWO DEFINITIONS OF "CONNECTED" ARE IN CIRCULATION, AND THEY ARE NOT THE SAME.
`propagation_kg.connectivity_strata_masks` -- the implemented and published one, behind the
35.9 / 36.7 / 38.3% figures -- calls a pair connected when BOTH DRUGS HAVE BIOMEDICAL DEGREE > 0.
REPORT.md and the technical report both describe it as "a path of at most 4 hops joins the two
drugs", which is a strictly stronger predicate. The published stratum is used here, unchanged, so
the new tables line up with the old ones; `shortest_path_within` below computes the 4-hop version
for the bounded sample P10 needs, and the gap between them is a result to report, not a bug to
paper over.
"""
from __future__ import annotations

import numpy as np
import torch

from .propagation_kg import connectivity_strata_masks

# Drug -> protein-target edges. SELECTED BY RELATION NAME, for the reason SumGNNEncoder._target_csr
# gives: filtering by node TYPE does not work on this graph (DRG-GEN::ACTIVATOR edges land on nodes
# typed 'disease'), so the relation prefix is the reliable key.
DRUG_GENE_PREFIX = "DRG-GEN::"

# P9(a). The ChemBERTa-2 cache the similarity is computed from, and the bin edges.
#
# THE EDGES WERE CHOSEN FROM THE MARGINAL DISTRIBUTION, NOT FROM A RESULT. Measured on s1 seed 0,
# the maximum cosine from a held-out drug to its nearest TRAINING drug has median 0.972 and p25
# 0.953 -- the held-out drugs are chemically close to drugs the model trained on, which is the
# whole reason P9(a) exists. An earlier (0.80, 0.90, 0.95) put 75% of rows in one bin and could
# not separate anything. These edges give 6.0 / 10.6 / 39.0 / 31.0 / 5.4 percent, and the top bin
# is carved at 0.999 because a held-out drug with a cosine that high has a near-exact twin in
# training and is not a new drug in any useful sense; 5.4% of s1 test rows are in that state.
CHEMBERTA_CACHE = "optimuskg/derived/chemberta2_raw.npz"
CHEMSIM_EDGES = (0.90, 0.95, 0.98, 0.999)


def drug_gene_rel_ids(graph) -> np.ndarray:
    """Base relation ids whose name is a drug->gene action."""
    names = list(getattr(graph.relation_vocab, "base_names", ()) or ())
    if not names:
        raise ValueError("graph carries no relation vocabulary; cannot resolve DRG-GEN relations")
    ids = [i for i, n in enumerate(names) if str(n).startswith(DRUG_GENE_PREFIX)]
    if not ids:
        raise ValueError(f"no {DRUG_GENE_PREFIX}* relation among {len(names)} base relations. "
                         f"Sample: {names[:8]}")
    return np.asarray(sorted(ids), dtype=np.int64)


def pd_target_sets(graph) -> list[set]:
    """drug index -> set of gene nodes it targets over DRG-GEN::* edges.

    Direction as stored: stage0 writes drug->gene with the drug in `from`, and the inverse copy
    lives in the propagation layout rather than in GraphData, so reading `edge_src < num_drugs`
    does not double-count.
    """
    nd = int(graph.num_drugs)
    src = graph.edge_src.cpu().numpy()
    dst = graph.edge_dst.cpu().numpy()
    rel = graph.edge_rel.cpu().numpy()
    keep = np.isin(rel, drug_gene_rel_ids(graph)) & (src < nd)
    out: list[set] = [set() for _ in range(nd)]
    for s, t in zip(src[keep], dst[keep]):
        out[int(s)].add(int(t))
    return out


def has_pd_target(graph) -> np.ndarray:
    """[num_drugs] bool: does this drug carry at least one DRG-GEN::* edge.

    After the seven removals a drug's only possible edge is a PD drug-gene edge, so this should
    coincide with `biomed_degree > 0` -- 3,666 of 16,766 drugs. It is written against the RELATION
    rather than against degree so that it keeps its meaning when an edge class is restored
    (E1/E2/E3 each do exactly that), where a degree test would quietly start counting something
    else. scripts/smoke_controls.py asserts the two agree on the deployed graph.
    """
    nd = int(graph.num_drugs)
    src = graph.edge_src.cpu().numpy()
    rel = graph.edge_rel.cpu().numpy()
    keep = np.isin(rel, drug_gene_rel_ids(graph)) & (src < nd)
    out = np.zeros(nd, dtype=bool)
    out[src[keep]] = True
    return out


# ---------------------------------------------------------------- exact distances, for P10 ---
def build_csr(src: np.ndarray, dst: np.ndarray, n: int):
    """Symmetrised CSR. Both directions, because DRNL and the flow both treat the enclosing
    subgraph as undirected when deciding what is reachable.

    Byte-faithful to scripts/receptive_field.py:build_csr, which is the original; this is the
    library home so the new control scripts share one implementation. smoke_controls.py asserts
    the two agree.
    """
    s = np.concatenate([src, dst])
    d = np.concatenate([dst, src])
    o = np.argsort(s, kind="stable")
    s, d = s[o], d[o]
    indptr = np.zeros(n + 1, dtype=np.int64)
    indptr[1:] = np.cumsum(np.bincount(s, minlength=n))
    return indptr, d


def shortest_path_within(indptr, indices, a: int, b: int, max_hops: int, n: int) -> int:
    """Exact hop distance a->b if <= max_hops, else -1. BFS with early exit.

    Early exit is what makes the per-pair loop affordable; without it a 4-hop frontier on this
    graph is hundreds of thousands of nodes for a hub.
    """
    if a == b:
        return 0
    seen = np.zeros(n, dtype=bool)
    seen[a] = True
    front = np.array([a], dtype=np.int64)
    for d in range(1, max_hops + 1):
        if front.size == 0:
            return -1
        cnt = indptr[front + 1] - indptr[front]
        tot = int(cnt.sum())
        if tot == 0:
            return -1
        st = indptr[front]
        seg = np.repeat(np.arange(front.size), cnt)
        within = np.arange(tot) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        nb = np.unique(indices[st[seg] + within])
        nb = nb[~seen[nb]]
        if nb.size == 0:
            return -1
        seen[nb] = True
        if seen[b]:
            return d
        front = nb
    return -1


# --------------------------------------------------------------------------------------- P4 ---
def mechanism_evaluable_strata(ctx) -> dict:
    """P4. {both drugs carry a PD target} x {the published connectivity stratum}.

    `mech_evaluable` is the pre-registered PRIMARY population: only on those rows can a PD
    mechanism linking the two drugs be read off the graph at all. Everything else is scored from
    drug-level features, so including it dilutes exactly the effect the paper claims.

    The cross with the published `connected` stratum is kept even though the two predicates are
    expected to coincide on the deployed graph (see has_pd_target). If they do coincide, the
    off-diagonal cells come back empty and are dropped, and THAT is the reportable finding -- it
    means the manuscript's two connectivity sentences describe one set, not two.
    """
    g, labels, idx = ctx["graph"], ctx["labels"], ctx["idx"]
    ph, pt = ctx["ph"], ctx["pt"]
    hpt = has_pd_target(g)
    both = hpt[ph] & hpt[pt]
    conn = np.asarray(connectivity_strata_masks(g, labels, idx)["connected"], bool)
    out = {
        "mech_evaluable": both,
        "mech_and_connected": both & conn,
        "mech_not_connected": both & ~conn,
        "not_mech_evaluable": ~both,
        "not_mech_but_connected": (~both) & conn,
    }
    return {k: v for k, v in out.items() if v.any()}


# ------------------------------------------------------------------------------------ P9(a) ---
def chemsim_strata(ctx) -> dict:
    """P9(a). How chemically novel is a held-out drug, really?

    Per held-out endpoint: the maximum ChemBERTa-2 cosine to ANY training drug. Per pair: the
    MINIMUM over its held-out endpoints, because a pair is only as novel as its most familiar new
    drug.

    THE VECTORS COME FROM THE RAW CACHE, NOT FROM ctx["node_feat"]. node_feat is whatever the run
    was configured with -- for the hash featurizer it is a 32-d random projection whose
    drug-to-drug cosines have median 0.000, so a "chemical similarity" computed from it would be
    measuring hash collisions. CHEMBERTA_CACHE is the 384-d ChemBERTa-2 cache `chemberta_cached`
    serves, row-aligned to graph.drug_ids, so this stratum means the same thing whichever
    featurizer a run used.

    THREE DECISIONS, ALL MADE BEFORE ANY PERFORMANCE RESULT.
    1. Bin edges are CHEMSIM_EDGES, fixed above, with the reason they are those numbers.
    2. 39.5% of drugs have no SMILES and so no vector. They are their own stratum, not dropped and
       not scored as similarity 0. Dropping them would silently remove the stratum where our model
       is known to differ from the molecule-only baselines; scoring them 0 would assert maximal
       novelty for a drug that cannot be measured at all.
    3. On known-known no endpoint is held out, so every row lands in `no_heldout`. That is the
       honest answer -- the question does not apply there -- rather than a number.
    """
    import pathlib
    g, split = ctx["graph"], ctx["split"]
    ph, pt = ctx["ph"], ctx["pt"]
    nd = int(g.num_drugs)

    root = pathlib.Path(__file__).resolve().parents[1]
    cache = pathlib.Path(ctx.get("chemberta_cache") or (root / CHEMBERTA_CACHE))
    if not cache.exists():
        raise FileNotFoundError(
            f"chemsim_strata needs the ChemBERTa-2 cache at {cache}. It is built by "
            f"scripts/precompute_chemberta.py. Refusing to fall back to ctx['node_feat'], which "
            f"for a hash featurizer would silently measure hash collisions instead of chemistry.")
    z = np.load(cache, allow_pickle=True)
    ids = [str(x) for x in z["ids"]]
    if ids != list(g.drug_ids):
        raise ValueError(f"{cache.name} is not row-aligned to graph.drug_ids "
                         f"({len(ids)} vs {nd} rows); the similarities would be mis-assigned")
    X = np.asarray(z["emb"], dtype=np.float64)
    has_vec = np.asarray(z["has"], dtype=bool) & (np.linalg.norm(X, axis=1) > 0)

    held = np.zeros(nd, dtype=bool)
    ho = np.array(sorted(int(d) for d in split.heldout_drugs), dtype=np.int64)
    if ho.size:
        held[ho] = True
    train_drugs = np.array(sorted(int(d) for d in split.train_drugs), dtype=np.int64)
    tr = train_drugs[has_vec[train_drugs]] if train_drugs.size else train_drugs

    best = np.full(nd, np.nan, dtype=np.float64)
    if tr.size:
        Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
        T = Xn[tr]
        idx_v = np.where(has_vec)[0]
        for lo in range(0, len(idx_v), 2048):          # blocked: nd x |tr| is never allocated
            chunk = idx_v[lo:lo + 2048]
            best[chunk] = (Xn[chunk] @ T.T).max(axis=1)

    n = len(ph)
    held_a, held_b = held[ph], held[pt]
    any_held = held_a | held_b
    sim = np.full(n, np.nan, dtype=np.float64)
    unmeasurable = np.zeros(n, dtype=bool)
    for i in np.where(any_held)[0]:
        vals = []
        for d, is_h in ((int(ph[i]), bool(held_a[i])), (int(pt[i]), bool(held_b[i]))):
            if not is_h:
                continue
            if not has_vec[d] or np.isnan(best[d]):
                unmeasurable[i] = True
            else:
                vals.append(best[d])
        if vals and not unmeasurable[i]:
            sim[i] = min(vals)

    measurable = any_held & ~unmeasurable & ~np.isnan(sim)
    out = {"no_heldout": ~any_held, "no_smiles": unmeasurable}
    lo_edge = None
    for e in CHEMSIM_EDGES:
        m = measurable & (sim < e) if lo_edge is None else \
            measurable & (sim >= lo_edge) & (sim < e)
        out[f"sim_lt{e:g}" if lo_edge is None else f"sim_{lo_edge:g}_{e:g}"] = m
        lo_edge = e
    out[f"sim_ge{lo_edge:g}"] = measurable & (sim >= lo_edge)
    return {k: v for k, v in out.items() if v.any()}


# ------------------------------------------------------- P9(a) x P4: the confound check ---
def chemsim_x_mechanism_strata(ctx) -> dict:
    """Is the chemical-novelty gradient about chemistry, or about obscurity?

    THE OBSERVATION THAT PROMPTED THIS. On s2 the AUROC rises monotonically with a held-out
    drug's maximum ChemBERTa cosine to a training drug: 0.6317 below 0.90, then 0.7977, 0.8241,
    0.8434. Read naively that says the model only works on drugs it has effectively already
    seen. But a drug with no chemically similar training drug is likely to be an obscure one,
    and an obscure drug is likely to have no PD target either -- the `no_smiles` stratum scores
    0.6559, right beside the 0.6317, which is exactly what a shared cause would look like.

    So the gradient is crossed with mechanism-evaluability. If it survives INSIDE the
    mechanism-evaluable cells, chemical novelty is doing its own work. If it flattens there, the
    gradient was obscurity wearing chemistry's clothes, and the honest statement is about
    coverage rather than about generalisation.

    Cells only, not marginals: the marginals are already in the chemsim and mechanism runs, and
    repeating them would just make the table longer. Empty cells are dropped, so a bin that
    exists on one side of the split and not the other says so by its absence.
    """
    cs = chemsim_strata(ctx)
    me = np.asarray(mechanism_evaluable_strata(ctx)["mech_evaluable"], bool)
    out = {}
    for k, v in cs.items():
        v = np.asarray(v, bool)
        for suffix, m in ((":mech", v & me), (":nomech", v & ~me)):
            if m.any():
                out[k + suffix] = m
    return out


STRATA_FNS = {
    "mechanism": mechanism_evaluable_strata,
    "chemsim": chemsim_strata,
    "chemsim_x_mech": chemsim_x_mechanism_strata,
}
