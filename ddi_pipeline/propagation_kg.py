"""
propagation_kg.py — THE single authoritative EmerGNN propagation-relation layout +
pure-torch generalized_rspmm + per-split fact/query KG builder.

Faithful to LARS-research/EmerGNN (TWOSIDES load_data.load_graph + shuffle_train),
re-expressed on our stage0 GraphData. The relation-id layout is owned HERE and read
(never recomputed) by the encoder.

Compact-isomorphic relation-id layout (isomorphic to GT, not bit-identical ids —
GT keeps dead eval-relation rows; we drop them):
    rel 0                       = generic DDI fact (bidirectional "these two interact")
    [1 .. num_base]             = biomedical forward relations  (stage0 rel r -> r+1)
    [num_base+1 .. 2*num_base]  = biomedical inverse relations
    2*num_base+1                = identity self-loop (idd)  [LAST id]
    all_rel_prop                = 2*num_base + 2

generalized_rspmm semantics (== torchdrug, sum='add', mul='mul'):
    out[dst, b, :] = SUM over edges (src->dst, rel): relation_input[b, rel, :] * H[src, b, :]

Leakage safety (faithful transductive growth):
    train_kg facts = train FACT pairs only (train QUERY pairs excluded)
    valid_kg facts = train facts + ALL train-query positives
    test_kg  facts = valid facts + ALL valid-query positives   (NEVER test positives)
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace as dc_replace
from typing import Optional, Tuple

import numpy as np
import torch

DDI_FACT_ID = 0


def rel_layout(num_base: int) -> dict:
    return {
        "ddi_fact": 0,
        "bio_fwd_lo": 1, "bio_fwd_hi": num_base,
        "bio_inv_lo": num_base + 1, "bio_inv_hi": 2 * num_base,
        "idd": 2 * num_base + 1,
        "all_rel_prop": 2 * num_base + 2,
        "num_base": num_base,
    }


# =========================================================================== #
# pure-torch generalized_rspmm (verified bit-exact vs brute force)
# =========================================================================== #
def generalized_rspmm(edge_src: torch.Tensor, edge_dst: torch.Tensor,
                      edge_rel: torch.Tensor, relation_input: torch.Tensor,
                      hiddens: torch.Tensor, chunk: Optional[int] = None,
                      deg_norm: bool = False) -> torch.Tensor:
    """out[j,b,:] = SUM over (i->j, r): relation_input[b,r,:] * hiddens[i,b,:].
    edge_*: Long[E]; relation_input: [B,R,d]; hiddens: [N,B,d] -> [N,B,d].
    Chunked over the batch axis B to bound the [E,chunk,d] message tensor.

    deg_norm=False (default) = the faithful EmerGNN SUM aggregation (bit-exact preserved).
    deg_norm=True = MEAN aggregation (divide each destination by its in-degree). This makes
    the flow density-ROBUST: without it, a high-degree drug hub blows |H| up by orders of
    magnitude over L layers on a dense KG. Used by the mechanism-first model."""
    N, B, d = hiddens.shape
    out = torch.zeros_like(hiddens)
    E = int(edge_src.shape[0])
    if E == 0:
        return out
    # The scatter-sum accumulation (index_add_ over E edges) and the degree count are done in FP32
    # regardless of the working dtype: under bf16 autocast a hub summing 1e5-1e6 messages (or counting
    # a high in-degree) would lose precision in bf16. For an fp32 `hiddens` this is bit-identical to the
    # previous code (msg.float()/acc are already fp32), so it only changes the amp path.
    inv_deg = None
    if deg_norm:
        deg = torch.zeros(N, dtype=torch.float32, device=hiddens.device)
        deg.index_add_(0, edge_dst, torch.ones(E, dtype=torch.float32, device=hiddens.device))
        inv_deg = (1.0 / deg.clamp_min(1.0)).view(N, 1, 1)   # [N,1,1] fp32, broadcast over [N,c,d]
    step = chunk or B
    for s in range(0, B, step):
        e = min(s + step, B)
        H = hiddens[:, s:e, :]                          # [N,c,d]
        Rin = relation_input[s:e]                        # [c,R,d]
        gated = Rin[:, edge_rel, :].transpose(0, 1)      # [E,c,d]
        msg = H[edge_src] * gated                        # [E,c,d] (bf16 under amp — the intended low-prec matmul)
        acc = torch.zeros(N, e - s, d, dtype=torch.float32, device=H.device)
        acc.index_add_(0, edge_dst, msg.float())         # fp32 reduction (hub-precision safe)
        if inv_deg is not None:
            acc = acc * inv_deg                          # mean aggregation (fp32)
        out[:, s:e, :] = acc.to(out.dtype)               # back to working dtype for the next layer
    return out


def _brute_force_rspmm(edge_src, edge_dst, edge_rel, relation_input, hiddens):
    N, B, d = hiddens.shape
    out = torch.zeros(N, B, d)
    for k in range(edge_src.shape[0]):
        i, j, r = int(edge_src[k]), int(edge_dst[k]), int(edge_rel[k])
        for b in range(B):
            out[j, b] += relation_input[b, r] * hiddens[i, b]
    return out


# =========================================================================== #
# PropagationKG
# =========================================================================== #
class LeakageError(RuntimeError):
    pass


@dataclass
class PropagationKG:
    edge_src: torch.Tensor          # Long [Eprop]
    edge_dst: torch.Tensor
    edge_rel: torch.Tensor
    num_nodes: int
    num_drugs: int
    all_rel_prop: int
    idd_rel: int
    phase: str
    fact_pairs: frozenset           # canonical (a,b) drug-index pairs present as rel-0
    heldout_drugs: frozenset = field(default_factory=frozenset)
    ddi_fact_id: int = DDI_FACT_ID

    @property
    def num_edges(self) -> int:
        return int(self.edge_src.shape[0])

    @property
    def num_relations(self) -> int:
        return int(self.all_rel_prop)

    def to(self, device) -> "PropagationKG":
        return PropagationKG(
            self.edge_src.to(device), self.edge_dst.to(device), self.edge_rel.to(device),
            self.num_nodes, self.num_drugs, self.all_rel_prop, self.idd_rel,
            self.phase, self.fact_pairs, self.heldout_drugs, self.ddi_fact_id)

    def assert_no_query_leak(self, heads: torch.Tensor, tails: torch.Tensor) -> None:
        """Hard gate: none of the (head,tail) query pairs may appear as a rel-0 fact."""
        for h, t in zip(heads.tolist(), tails.tolist()):
            key = (h, t) if h < t else (t, h)
            if key in self.fact_pairs:
                raise LeakageError(
                    f"query pair {key} is a DDI-fact edge in {self.phase} KG (leak)")

    def assert_invariants(self) -> None:
        assert self.idd_rel == self.all_rel_prop - 1, "idd must be the last relation id"
        if self.num_edges:
            assert int(self.edge_rel.max()) < self.all_rel_prop, "rel id out of range"
            assert int(self.edge_rel.min()) >= 0
            assert int(self.edge_src.max()) < self.num_nodes
            assert int(self.edge_dst.max()) < self.num_nodes
        # exactly num_nodes idd self-loops, all (i,i)
        idd_mask = self.edge_rel == self.idd_rel
        assert int(idd_mask.sum()) == self.num_nodes, "missing/extra idd self-loops"
        assert bool((self.edge_src[idd_mask] == self.edge_dst[idd_mask]).all())
        # ONLY idd edges may be self-loops: a biomedical self-loop (dropped in stage0) would re-create
        # the trivial shared-target shortcut drug A -> gene X -> X -> drug B. Lock the contract here so
        # any future data/code path that reintroduces one fails loudly in the selftest.
        nonidd = ~idd_mask
        if bool(nonidd.any()):
            assert bool((self.edge_src[nonidd] != self.edge_dst[nonidd]).all()), \
                "biomedical self-loop present (non-idd edge with src==dst)"


# =========================================================================== #
# Builders
# =========================================================================== #
def build_skeleton(graph) -> dict:
    """Biomedical fwd+inv (re-derived from stage0 FORWARD edges only) + idd loops on
    every node. Returned as numpy (src,dst,rel) arrays; cache and reuse across phases."""
    num_base = graph.relation_vocab.num_base
    lay = rel_layout(num_base)
    es = graph.edge_src.numpy(); ed = graph.edge_dst.numpy(); er = graph.edge_rel.numpy()
    fwd = er < num_base                                  # stage0 forward half only
    s, d, r = es[fwd], ed[fwd], er[fwd]
    # forward: s->d rel r+1 ; inverse: d->s rel r+1+num_base
    src = np.concatenate([s, d, np.arange(graph.num_nodes)])
    dst = np.concatenate([d, s, np.arange(graph.num_nodes)])
    rel = np.concatenate([r + 1, r + 1 + num_base,
                          np.full(graph.num_nodes, lay["idd"])])
    return {"src": src.astype(np.int64), "dst": dst.astype(np.int64),
            "rel": rel.astype(np.int64), "layout": lay}


def build_propagation_kg(graph, fact_pairs, phase: str, skeleton: dict,
                         heldout_drugs: frozenset = frozenset()) -> PropagationKG:
    """skeleton (cached) + bidirectional rel-0 DDI fact edges for `fact_pairs`."""
    lay = skeleton["layout"]
    fp = [(int(a), int(b)) if a < b else (int(b), int(a)) for a, b in fact_pairs]
    fp = sorted(set(fp))
    if fp:
        fa = np.array(fp, dtype=np.int64)
        f_src = np.concatenate([fa[:, 0], fa[:, 1]])
        f_dst = np.concatenate([fa[:, 1], fa[:, 0]])
        f_rel = np.zeros(2 * len(fp), dtype=np.int64)   # rel 0
        src = np.concatenate([skeleton["src"], f_src])
        dst = np.concatenate([skeleton["dst"], f_dst])
        rel = np.concatenate([skeleton["rel"], f_rel])
    else:
        src, dst, rel = skeleton["src"], skeleton["dst"], skeleton["rel"]
    return PropagationKG(
        edge_src=torch.from_numpy(src), edge_dst=torch.from_numpy(dst),
        edge_rel=torch.from_numpy(rel), num_nodes=int(graph.num_nodes),
        num_drugs=int(graph.num_drugs), all_rel_prop=int(lay["all_rel_prop"]),
        idd_rel=int(lay["idd"]), phase=phase, fact_pairs=frozenset(fp),
        heldout_drugs=frozenset(int(d) for d in heldout_drugs))


def build_serve_kg(graph, known_pairs, skeleton: Optional[dict] = None) -> PropagationKG:
    """Inference/serve KG matching the TRAINING distribution: ALL known drug_drug pairs
    as rel-0 facts (transductive serve) + biomed + idd. Fixes train/serve skew — the
    model trained with rel-0 fact edges present, so discovery must score on a fact-bearing
    graph too. Candidates are UNOBSERVED (not in known_pairs), so a candidate's own edge
    is never a fact here -> leak-safe by construction."""
    skeleton = skeleton or build_skeleton(graph)
    return build_propagation_kg(graph, set(known_pairs), "serve", skeleton)


def lift_support_to_prop(graph, phase: str = "infer") -> PropagationKG:
    """Back-compat: lift a stage0 GraphData/SupportGraph into a DDI-fact-FREE
    PropagationKG (biomed fwd+inv + idd loops). Used by stage6/baselines so flow
    does not collapse (idd loops carry the seed)."""
    skel = build_skeleton(graph)
    return build_propagation_kg(graph, frozenset(), phase, skel)


# =========================================================================== #
# Fact/query split (faithful shuffle_train: S0/S1/S2) + per-split KGs
# =========================================================================== #
@dataclass(frozen=True)
class FactQuerySplit:
    train_fact_pairs: np.ndarray        # [F,2] canonical
    train_query_rows: np.ndarray        # row indices into LabelSet.pairs
    val_rows: np.ndarray
    test_rows: np.ndarray
    train_ent: frozenset
    scheme: str
    meta: dict = field(default_factory=dict)


def make_fact_query_split(labels, split, scheme: str, rng: np.random.Generator,
                          fact_ratio: float = 0.8) -> FactQuerySplit:
    scheme = scheme.upper()
    pairs = labels.pairs.numpy()
    tr = np.asarray(split.train_idx)
    tr_pairs = pairs[tr]
    tr_drugs = np.unique(tr_pairs)
    n_ent = max(1, int(round(len(tr_drugs) * fact_ratio)))
    train_ent = set(int(x) for x in rng.choice(tr_drugs, size=min(n_ent, len(tr_drugs)),
                                               replace=False))

    def both(a, b): return (a in train_ent) and (b in train_ent)
    def one(a, b): return (a in train_ent) ^ (b in train_ent)
    def neither(a, b): return (a not in train_ent) and (b not in train_ent)

    fact_rows, query_rows = [], []
    meta = {"scheme": scheme}
    if scheme == "S0" or scheme == "RANDOM":
        perm = rng.permutation(len(tr))
        n_fact = int(len(tr) * fact_ratio)
        fact_rows = tr[perm[:n_fact]].tolist()
        query_rows = tr[perm[n_fact:]].tolist()
    else:
        for i, (a, b) in zip(tr, tr_pairs):
            a, b = int(a), int(b)
            if both(a, b):
                fact_rows.append(int(i))
            elif (scheme == "S1" and one(a, b)) or (scheme == "S2" and neither(a, b)):
                query_rows.append(int(i))
        # fallback if the (tiny) query set is empty -> S0 on train
        if len(query_rows) == 0:
            perm = rng.permutation(len(tr))
            n_fact = int(len(tr) * fact_ratio)
            fact_rows = tr[perm[:n_fact]].tolist()
            query_rows = tr[perm[n_fact:]].tolist()
            meta["factquery_fallback"] = True

    train_fact_pairs = pairs[np.array(fact_rows, dtype=np.int64)] if fact_rows \
        else np.zeros((0, 2), np.int64)
    return FactQuerySplit(
        train_fact_pairs=train_fact_pairs,
        train_query_rows=np.array(query_rows, dtype=np.int64),
        val_rows=np.asarray(split.val_idx), test_rows=np.asarray(split.test_idx),
        train_ent=frozenset(train_ent), scheme=scheme, meta=meta)


def _rows_to_pairs(labels, rows) -> set:
    if len(rows) == 0:
        return set()
    p = labels.pairs.numpy()[np.asarray(rows)]
    return set((int(a), int(b)) for a, b in p)


def make_split_kgs(graph, labels, split, scheme: str, rng: np.random.Generator,
                   skeleton: Optional[dict] = None, mechanism_only: bool = False):
    """Return (train_kg, valid_kg, test_kg, fq, skeleton).

    train facts = train FACT pairs; valid += train-query positives.
    test facts: faithful transductive growth (+= valid positives) ONLY for transductive
    splits. For an INDUCTIVE split (non-empty held-out drug set, i.e. S1/S2) the val
    positives touch the held-out "emerging" drugs, so adding them would hand those drugs
    DDI edges the model never saw during train/selection — which inverts the test scores
    (held-out AUROC collapses 0.95 -> 0.43). Inductive test_kg therefore stays at the
    valid_kg fact set, keeping held-out drugs emerging. Test positives are NEVER facts."""
    fq = make_fact_query_split(labels, split, scheme, rng)
    if mechanism_only:
        # EVERY train positive is a supervised QUERY target; NONE is a rel-0 (DDI) fact.
        # (fact_ratio can't express this — it's entity-based and degenerates at 0.)
        fq = dc_replace(fq, train_query_rows=np.asarray(split.train_idx),
                        train_fact_pairs=np.empty((0, 2), dtype=np.int64))
    skeleton = skeleton or build_skeleton(graph)
    train_facts = set((int(a), int(b)) for a, b in fq.train_fact_pairs)
    train_query_pairs = _rows_to_pairs(labels, fq.train_query_rows)
    val_pairs = _rows_to_pairs(labels, fq.val_rows)
    valid_facts = train_facts | train_query_pairs
    inductive = bool(split.heldout_drugs)          # S1/S2 hold out a DRUG set; S0/temporal don't
    test_facts = valid_facts if inductive else (valid_facts | val_pairs)
    if mechanism_only:
        # DDI-free in EVERY split KG: the model must reason through biomedical (drug-gene-...)
        # paths + chemistry, NEVER through DDI-graph transitivity. DDI pairs = LABELS only.
        train_facts = valid_facts = test_facts = set()
    held = split.heldout_drugs
    train_kg = build_propagation_kg(graph, train_facts, "train", skeleton, held)
    valid_kg = build_propagation_kg(graph, valid_facts, "valid", skeleton, held)
    test_kg = build_propagation_kg(graph, test_facts, "test", skeleton, held)
    return train_kg, valid_kg, test_kg, fq, skeleton


def rebuild_train_kg(graph, labels, split, scheme, rng, skeleton, mechanism_only: bool = False):
    """Per-epoch faithful shuffle_train: re-sample fact/query, rebuild ONLY the train
    KG (skeleton cached). mechanism_only => DDI-free train KG (all positives supervised)."""
    fq = make_fact_query_split(labels, split, scheme, rng)
    if mechanism_only:
        fq = dc_replace(fq, train_query_rows=np.asarray(split.train_idx),
                        train_fact_pairs=np.empty((0, 2), dtype=np.int64))
    train_facts = set() if mechanism_only else set((int(a), int(b)) for a, b in fq.train_fact_pairs)
    kg = build_propagation_kg(graph, train_facts, "train", skeleton, split.heldout_drugs)
    return kg, fq


# =========================================================================== #
# Connectivity strata (from stage0 biomedical degree ONLY)
# =========================================================================== #
def biomed_degree(graph) -> np.ndarray:
    """[num_drugs] biomedical degree from stage0 edges (idd/DDI-fact NOT present here)."""
    deg = np.zeros(graph.num_drugs, dtype=np.int64)
    es = graph.edge_src.numpy(); ed = graph.edge_dst.numpy()
    for arr in (es, ed):
        m = arr < graph.num_drugs
        np.add.at(deg, arr[m], 1)
    return deg


def connectivity_strata_masks(graph, labels, idx) -> dict:
    """Boolean masks over `idx` eval rows: connected (both drugs biomed-deg>0) vs
    any-isolated; has-smiles vs any-no-smiles. Empty bucket -> all-False mask (count 0)."""
    idx = np.asarray(idx)
    pairs = labels.pairs.numpy()[idx]
    deg = biomed_degree(graph)
    has_smiles = np.array([s is not None and s != "" for s in graph.drug_smiles])
    a, b = pairs[:, 0], pairs[:, 1]
    both_conn = (deg[a] > 0) & (deg[b] > 0)
    any_iso = ~both_conn
    both_smiles = has_smiles[a] & has_smiles[b]
    any_no_smiles = ~both_smiles
    return {"connected": both_conn, "isolated": any_iso,
            "has_smiles": both_smiles, "no_smiles": any_no_smiles,
            "counts": {"connected": int(both_conn.sum()), "isolated": int(any_iso.sum()),
                       "has_smiles": int(both_smiles.sum()),
                       "no_smiles": int(any_no_smiles.sum())}}


# =========================================================================== #
# Per-query L-hop subgraph extraction (exact uncapped; RED-GNN sampled when capped)
# =========================================================================== #
@dataclass
class SubgraphPropagationKG:
    """Compact local twin of PropagationKG carrying only what _propagate/rspmm read
    (duck-typed: num_nodes/edge_src/edge_dst/edge_rel/all_rel_prop/idd_rel)."""
    edge_src: torch.Tensor
    edge_dst: torch.Tensor
    edge_rel: torch.Tensor
    num_nodes: int
    num_drugs: int
    all_rel_prop: int
    idd_rel: int
    exact: bool = True
    ddi_fact_id: int = DDI_FACT_ID

    @property
    def num_edges(self) -> int:
        return int(self.edge_src.shape[0])

    @property
    def num_relations(self) -> int:
        return int(self.all_rel_prop)

    def to(self, device) -> "SubgraphPropagationKG":
        return SubgraphPropagationKG(
            self.edge_src.to(device), self.edge_dst.to(device), self.edge_rel.to(device),
            self.num_nodes, self.num_drugs, self.all_rel_prop, self.idd_rel,
            self.exact, self.ddi_fact_id)

    def assert_no_query_leak(self, heads, tails) -> None:
        raise NotImplementedError(
            "the leak gate must run on the PARENT PropagationKG BEFORE extraction "
            "(this view's fact ids are local-relabelled)")

    def assert_invariants(self) -> None:
        assert self.idd_rel == self.all_rel_prop - 1
        idd = self.edge_rel == self.idd_rel
        assert int(idd.sum()) == self.num_nodes, "subgraph dropped an idd self-loop"
        assert bool((self.edge_src[idd] == self.edge_dst[idd]).all())


@dataclass
class LocalSubgraph:
    kg: SubgraphPropagationKG
    local_heads: torch.Tensor       # Long[B] head positions in [0,n_S)
    local_tails: torch.Tensor
    global_nodes: torch.Tensor      # Long[n_S] local->global node id
    global_to_local: torch.Tensor   # Long[n_full] global->local (-1 absent)
    exact: bool
    n_full_nodes: int


def _csr_by_dst(A_to: torch.Tensor, A_from: torch.Tensor, N: int):
    """CSR for BFS traversal ONLY (never feeds propagation tensors -> order preserved).

    device= is load-bearing (audit-r7): without it `indptr` is built on CPU while A_to lives on the
    accelerator, and the UNCAPPED branch of extract_batch_subgraph then indexes a CPU tensor with an
    accelerator-resident frontier -> RuntimeError("indices should be either on cpu or on the same
    device as the indexed tensor"). Reproduced on MPS: fanout_cap=30 OK, fanout_cap=None crashes.
    The deployed config always passes --subgraph-fanout 30 so it never took that branch, but it is a
    landmine for any uncapped GPU run (and stage7's explain_pair DID pass fanout_cap=None until
    audit-r7 threaded the encoder's caps through, i.e. the gen job would have crashed on CUDA)."""
    dev = A_to.device
    order = torch.argsort(A_to, stable=True)
    indptr = torch.zeros(N + 1, dtype=torch.long, device=dev)
    indptr[1:] = torch.bincount(A_to, minlength=N).cumsum(0)
    return indptr, A_from[order]


def _csr_by_src(A_from: torch.Tensor, N: int):
    """CSR over EDGE IDS grouped by source node, for the induced-edge gather.

    Returns (indptr, eid_by_src) where eid_by_src[indptr[v]:indptr[v+1]] are the ids of the
    edges leaving v. Ids -- not endpoints -- because the caller needs src/dst/rel of the kept
    edges AND needs to restore the original edge order (see extract_batch_subgraph)."""
    dev = A_from.device
    order = torch.argsort(A_from, stable=True)
    indptr = torch.zeros(N + 1, dtype=torch.long, device=dev)
    indptr[1:] = torch.bincount(A_from, minlength=N).cumsum(0)
    return indptr, order


def _gather_neighbors(indptr, nbr_sorted, frontier):
    dev = frontier.device
    counts = indptr[frontier + 1] - indptr[frontier]
    total = int(counts.sum())
    if total == 0:
        return frontier.new_zeros(0)
    starts = indptr[frontier]
    seg = torch.repeat_interleave(torch.arange(frontier.numel(), device=dev), counts)
    within = torch.arange(total, device=dev) - torch.repeat_interleave(
        torch.cumsum(counts, 0) - counts, counts)
    return nbr_sorted[starts[seg] + within]


def extract_batch_subgraph(kg: PropagationKG, heads: torch.Tensor, tails: torch.Tensor,
                           n_layers: int, *, fanout_cap: Optional[int] = None,
                           max_nodes: Optional[int] = None, seed: int = 0) -> LocalSubgraph:
    """Undirected L-hop union BFS from {heads,tails}; keep ALL induced edges (mask-based,
    order-preserving); relabel S->[0,n_S). Uncapped => exact h^L vs full graph (allclose
    atol 1e-6). fanout_cap (per-node) / max_nodes set exact=False (RED-GNN sampling)."""
    N = int(kg.num_nodes)
    src, dst, rel = kg.edge_src, kg.edge_dst, kg.edge_rel
    dev = src.device                                    # device-consistent (CPU or CUDA)
    heads = heads.to(dev).long(); tails = tails.to(dev).long()
    # Cache the symmetrized BFS CSR ON the kg object: it is a pure function of the kg's (immutable
    # after construction) edges, so it is recomputed only when a NEW kg is built (e.g. the per-epoch
    # train-KG rebuild) -- NOT on every extract call (hundreds/epoch + every budget-subdivision retry),
    # each of which was an O(E log E) argsort over ~2E edges. Bit-identical to recomputing.
    _csr = getattr(kg, "_bfs_csr", None)
    if _csr is not None:
        indptr, nbr_sorted = _csr
    else:
        A_to = torch.cat([dst, src]); A_from = torch.cat([src, dst])   # symmetrize for BFS
        indptr, nbr_sorted = _csr_by_dst(A_to, A_from, N)
        try:
            kg._bfs_csr = (indptr, nbr_sorted)
        except Exception:
            pass   # frozen/slotted kg -> just recompute (still correct, only slower)
    seen = torch.zeros(N, dtype=torch.bool, device=dev)
    frontier = torch.unique(torch.cat([heads, tails]))
    seen[frontier] = True
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    exact = True
    for _ in range(n_layers):
        if fanout_cap is None:
            nbrs = _gather_neighbors(indptr, nbr_sorted, frontier)
        else:
            # VECTORIZED fanout sampling (audit-r7). The previous version looped in Python over
            # every frontier node and called torch.randperm(deg) to take `fanout_cap` of them.
            # Measured on the real graph: 87.4% of frontier nodes exceed the cap and their MEAN
            # degree is 1,035, so it was materializing a full 1,035-element permutation to keep 30
            # -- ~1.09M permuted elements per extraction, 471,678 extractions per epoch. py-spy put
            # 53% of training wall-clock inside this loop.
            #
            # Two branches, both tensor-wide:
            #   deg <= cap : take ALL neighbors via _gather_neighbors -> BIT-IDENTICAL to before.
            #   deg >  cap : draw offsets WITH replacement and let the caller's torch.unique
            #                collapse duplicates (it already does: `torch.unique(nbrs[~seen[nbrs]])`).
            #
            # Naive with-replacement would UNDER-sample, and unevenly: E[#unique] = d(1-(1-1/d)^k),
            # measured 90.1% of the cap on average but only 73% for degrees just above it -- a
            # degree-correlated bias, i.e. exactly the kind of silent distortion this pipeline must
            # not have. So draw m(d) times instead of k, where m solves E[#unique] = k:
            #     d(1 - (1-1/d)^m) = k   =>   m = ln(1 - k/d) / ln(1 - 1/d)
            # m is 30.4 at d=1000 and peaks at 104.7 for d = cap+1 (the worst integer case), so the
            # sampled block is [n_hi, <=105] instead of ~1.09M permutation elements.
            d_all = indptr[frontier + 1] - indptr[frontier]
            lo_m = d_all <= fanout_cap
            parts = []
            if bool(lo_m.any()):
                parts.append(_gather_neighbors(indptr, nbr_sorted, frontier[lo_m]))
            hi_m = ~lo_m
            if bool(hi_m.any()):
                f_hi = frontier[hi_m]
                d_hi = d_all[hi_m]
                dz = d_hi.to(torch.float64)
                # log1p keeps both logs accurate when k/d or 1/d is tiny (d up to ~1e5 here).
                m = torch.ceil(torch.log1p(-float(fanout_cap) / dz)
                               / torch.log1p(-1.0 / dz)).to(torch.long).clamp_(min=1)
                M = int(m.max())
                off = (torch.rand(f_hi.numel(), M, generator=gen, device=dev,
                                  dtype=torch.float64) * dz.unsqueeze(1)).to(torch.long)
                # torch.rand is [0,1); the clamp only guards a float64 rounding edge at exactly d.
                off = torch.minimum(off, (d_hi - 1).unsqueeze(1))
                keep_col = torch.arange(M, device=dev).unsqueeze(0) < m.unsqueeze(1)
                parts.append(nbr_sorted[(indptr[f_hi].unsqueeze(1) + off)[keep_col]])
                exact = False
            # Order differs from the old per-node concatenation, which is safe: the only consumer
            # is `torch.unique(...)` below, and torch.unique returns a SORTED set.
            nbrs = torch.cat(parts) if parts else frontier.new_zeros(0)
        if nbrs.numel() == 0:
            break
        new = torch.unique(nbrs[~seen[nbrs]])
        if new.numel() == 0:
            break
        if max_nodes is not None and int(seen.sum()) + int(new.numel()) > max_nodes:
            room = max_nodes - int(seen.sum())
            exact = False
            if room <= 0:
                break
            # `new` is torch.unique-sorted, so new[:room] would keep the numerically-lowest global
            # node ids — a systematic, node-id-correlated bias across every pair. Sample instead
            # (same generator as the fanout sampler) so max_nodes truncation is unbiased.
            new = new[torch.randperm(new.numel(), generator=gen, device=dev)[:room]]
        seen[new] = True
        frontier = new
    S = torch.nonzero(seen, as_tuple=False).squeeze(1)
    n_S = int(S.numel())
    g2l = torch.full((N,), -1, dtype=torch.long, device=dev)
    g2l[S] = torch.arange(n_S, device=dev)
    # INDUCED EDGES. The obvious `keep = (g2l[src] >= 0) & (g2l[dst] >= 0)` touches EVERY edge of
    # the full KG on every extraction -- 3,503,180 edges scanned to keep 66,499 (1.898%). Measured
    # at the deployed setting (B=4, SMN=1200, fanout=30, L=4) that mask was 77.7% of the whole
    # extraction (13.88 ms of 17.96 ms), and there are 6 encode_pairs per optimizer step.
    # Instead gather only the edges LEAVING S via a source-CSR of edge ids (built once per kg,
    # like the BFS CSR), then keep the ones landing in S: 583,837 candidates instead of 3.5M.
    # torch.sort restores the original edge order, so the result is BIT-EXACT vs the mask --
    # which matters: index_add_ is fp-order-sensitive and serve_max_in_degree keeps the first k
    # in-edges IN EDGE ORDER. Verified equal (edges + order) over 100 real extractions.
    _scsr = getattr(kg, "_src_csr", None)
    if _scsr is None:
        _scsr = _csr_by_src(src, N)
        try:
            kg._src_csr = _scsr
        except Exception:
            pass                                     # frozen kg -> recompute (correct, slower)
    s_indptr, eid_by_src = _scsr
    eid = _gather_neighbors(s_indptr, eid_by_src, S)     # edge ids leaving S
    eid = eid[g2l[dst[eid]] >= 0]                        # ...and landing in S
    keep = torch.sort(eid).values                        # original edge order (bit-exactness)
    sub = SubgraphPropagationKG(
        edge_src=g2l[src[keep]], edge_dst=g2l[dst[keep]], edge_rel=rel[keep],
        num_nodes=n_S, num_drugs=int(kg.num_drugs), all_rel_prop=int(kg.all_rel_prop),
        idd_rel=int(kg.idd_rel), exact=exact)
    return LocalSubgraph(kg=sub, local_heads=g2l[heads.long()], local_tails=g2l[tails.long()],
                         global_nodes=S, global_to_local=g2l, exact=exact, n_full_nodes=N)


# =========================================================================== #
def _selftest() -> None:
    # (1) rspmm bit-exact vs brute force
    torch.manual_seed(0)
    N, B, d, R, E = 7, 3, 4, 5, 12
    es = torch.randint(0, N, (E,)); ed = torch.randint(0, N, (E,)); er = torch.randint(0, R, (E,))
    ri = torch.randn(B, R, d); hid = torch.randn(N, B, d)
    a = generalized_rspmm(es, ed, er, ri, hid)
    b = _brute_force_rspmm(es, ed, er, ri, hid)
    c = generalized_rspmm(es, ed, er, ri, hid, chunk=1)
    assert float((a - b).abs().max()) < 1e-5 and float((a - c).abs().max()) < 1e-6
    assert generalized_rspmm(es[:0], ed[:0], er[:0], ri, hid).abs().max() == 0  # empty
    print("  rspmm: bit-exact vs brute force + chunk-invariant + empty-graph OK")

    # (2) layout + KG invariants on a real slice
    from .config import PipelineConfig
    from .stage0_data import load_stage0
    from .stage1_split import make_splitter
    cfg = PipelineConfig.smoke_config(split_kind="s1")
    bundle = load_stage0(cfg)
    lay = rel_layout(bundle.graph.relation_vocab.num_base)
    assert lay["all_rel_prop"] == 2 * bundle.graph.relation_vocab.num_base + 2
    rng = np.random.default_rng(0)
    split = make_splitter(cfg).split(bundle.labels.pairs.numpy(), bundle.drug_dates, rng)
    train_kg, valid_kg, test_kg, fq, skel = make_split_kgs(
        bundle.graph, bundle.labels, split, "S1", rng)
    for kg in (train_kg, valid_kg, test_kg):
        kg.assert_invariants()
    # transductive monotonicity of facts
    assert train_kg.fact_pairs <= valid_kg.fact_pairs <= test_kg.fact_pairs
    # leak gates: query pairs absent from their own KG
    P = bundle.labels.pairs
    train_kg.assert_no_query_leak(P[fq.train_query_rows, 0], P[fq.train_query_rows, 1])
    if len(fq.val_rows):
        valid_kg.assert_no_query_leak(P[fq.val_rows, 0], P[fq.val_rows, 1])
    if len(fq.test_rows):
        test_kg.assert_no_query_leak(P[fq.test_rows, 0], P[fq.test_rows, 1])
    # NEVER a test positive in the test KG
    test_pairs = _rows_to_pairs(bundle.labels, fq.test_rows)
    assert not (test_pairs & test_kg.fact_pairs), "test positive leaked into test KG"
    # connectivity strata
    strata = connectivity_strata_masks(bundle.graph, bundle.labels, split.test_idx)
    assert strata["connected"].sum() + 0 <= len(split.test_idx)
    print(f"  KG: all_rel_prop={lay['all_rel_prop']} train_facts={len(train_kg.fact_pairs)} "
          f"valid={len(valid_kg.fact_pairs)} test={len(test_kg.fact_pairs)} "
          f"strata_counts={strata['counts']}")

    # (3) subgraph extraction: exactness vs full graph (rspmm-level), invariants, leak gate
    P = bundle.labels.pairs
    heads, tails = P[:4, 0], P[:4, 1]
    ls = extract_batch_subgraph(train_kg, heads, tails, n_layers=2, fanout_cap=None)
    ls.kg.assert_invariants()
    try:
        ls.kg.assert_no_query_leak(heads, tails); raise AssertionError("leak gate not refused")
    except NotImplementedError:
        pass
    torch.manual_seed(0)
    d, Bq, Rr = 8, 4, train_kg.all_rel_prop
    rin = [torch.randn(Bq, Rr, d) for _ in range(2)]
    seed_emb = torch.randn(Bq, d)
    ar = torch.arange(Bq)

    def _prop(es, ed, er, n_nodes, seeds):
        H = torch.zeros(n_nodes, Bq, d); H[seeds, ar] = seed_emb
        for l in range(2):
            H = generalized_rspmm(es, ed, er, rin[l], H)
        return H
    full = _prop(train_kg.edge_src, train_kg.edge_dst, train_kg.edge_rel,
                 train_kg.num_nodes, heads)[tails, ar]
    sub = _prop(ls.kg.edge_src, ls.kg.edge_dst, ls.kg.edge_rel,
                ls.kg.num_nodes, ls.local_heads)[ls.local_tails, ar]
    diff = float((full - sub).abs().max())
    assert torch.allclose(full, sub, atol=1e-6), f"subgraph readout != full ({diff})"
    # capped -> exact flag False
    lc = extract_batch_subgraph(train_kg, heads, tails, n_layers=2, fanout_cap=3, max_nodes=50)
    assert lc.exact is False
    print(f"  subgraph: n_S={ls.kg.num_nodes}/{train_kg.num_nodes} exact uncapped "
          f"(max|diff|={diff:.1e}) · capped exact={lc.exact} · idd retained · leak-gate refused")
    print("[propagation_kg] OK — rspmm + fact/query KG + leak gates + strata + subgraph exact")


if __name__ == "__main__":
    _selftest()
