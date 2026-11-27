"""
baselines_subgraph.py — ENCLOSING-SUBGRAPH DDI baselines (pure torch).

Both score a pair from the L-hop subgraph around (head, tail). To respect each paper's
PER-PAIR enclosing-subgraph semantics (vs EmerGNN's shared batch union), they loop pairs
(or micro-batches) and call extract_batch_subgraph per single pair — faithful, and fine on
CPU/smoke where B is small. Caps (fanout / max_nodes) bound cost (exact=False, recorded).

  - sumgnn  (Yu et al. 2021, SumGNN): double-radius node labels folded into h^(0), then L
            layers of {edge-softmax ATTENTION-gated basis-relational message + self-loop},
            JK readout = concat over the (1+L) layer states of [mean ‖ head ‖ tail].
            out_dim = 3*(1+L)*hidden.
  - knowddi (Wang et al. 2023, KnowDDI): (A) a global relational GraphSAGE over the WHOLE
            KG (pair-independent, computed once via generalized_rspmm), then (B) a per-pair
            Graph-Structure-Learning (GSL) refinement on the local subgraph with learned,
            edge-softmax-normalized, threshold-sparsified edge weights + 'resemble'
            candidate edges. JK over (1+L+T) states; readout = [mean ‖ head ‖ tail].
            out_dim = 3*(1+L+T)*hidden.
"""
from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .interfaces import Encoder, EncoderOutput
from .registry import register_encoder
from .propagation_kg import extract_batch_subgraph, generalized_rspmm
from .stage2_encoder import _as_prop_kg, _scatter_sum


def _scatter_softmax(scores: torch.Tensor, index: torch.Tensor, n: int) -> torch.Tensor:
    """Softmax of edge scores grouped by destination node (numerically stable)."""
    if scores.numel() == 0:
        return scores
    m = scores.new_full((n,), float("-inf"))
    m.scatter_reduce_(0, index, scores, reduce="amax", include_self=True)
    z = (scores - m[index]).exp()
    denom = _scatter_sum(z, index, n).clamp(min=1e-12)
    return z / denom[index]


def _bfs_dist(lsrc: torch.Tensor, ldst: torch.Tensor, n: int, source: int,
              max_dist: int) -> torch.Tensor:
    """Unweighted BFS distance from `source` on the (symmetrized) local subgraph.
    Unreachable / >max_dist -> bucket max_dist+1."""
    dev = lsrc.device
    dist = torch.full((n,), max_dist + 1, dtype=torch.long, device=dev)
    dist[source] = 0
    frontier = torch.tensor([source], dtype=torch.long, device=dev)
    a_to = torch.cat([ldst, lsrc]); a_from = torch.cat([lsrc, ldst])     # symmetrize
    for d in range(1, max_dist + 1):
        if frontier.numel() == 0:
            break
        emask = torch.isin(a_from, frontier)
        cand = torch.unique(a_to[emask])
        cand = cand[dist[cand] > max_dist]                              # unvisited only
        if cand.numel() == 0:
            break
        dist[cand] = d
        frontier = cand
    return dist


def _bfs_dist_multi(lsrc: torch.Tensor, ldst: torch.Tensor, n: int,
                    sources: torch.Tensor, max_dist: int) -> torch.Tensor:
    """Multi-source BFS distance in `max_dist` relaxation sweeps (no Python frontier loop).

    Per source the semantics are IDENTICAL to _bfs_dist: unweighted distance on the SYMMETRIZED
    subgraph, unreachable or > max_dist -> bucket max_dist+1. Proof of equality: Bellman-Ford
    relaxation over an unweighted graph reaches the exact shortest distance for every path of
    length <= k after k sweeps, and `.clamp(max=INF)` reproduces _bfs_dist's "> max_dist means
    bucket max_dist+1" (a neighbour of a node at max_dist gets max_dist+1 = INF; a neighbour of
    an INF node gets INF+1 clamped back to INF). _bfs_dist's early `break` on an empty frontier
    is a speed-only shortcut -- once no node improves, later sweeps are no-ops here too.

    Why ONE call replaces B: on the BLOCK-DIAGONAL stack of B per-pair subgraphs no edge crosses
    a component, so relaxation from all B sources at once cannot leak between graphs and d[v] is
    exactly the distance from v's OWN graph's source. Same scatter_reduce(amin) idiom that
    stage2_encoder._bfs_hops uses for DRNL.
    """
    dev = lsrc.device
    INF = max_dist + 1
    d = torch.full((n,), INF, dtype=torch.long, device=dev)
    d[sources] = 0
    if lsrc.numel() == 0 or max_dist <= 0:
        return d
    a_from = torch.cat([lsrc, ldst])
    a_to = torch.cat([ldst, lsrc])                      # symmetrize, exactly as _bfs_dist does
    for _ in range(max_dist):
        cand = (d[a_from] + 1).clamp(max=INF)
        d = d.scatter_reduce(0, a_to, cand, reduce="amin", include_self=True)
    return d


def _drug_gene_rel_ids(base_names) -> "torch.Tensor":
    """Relation ids that carry a drug -> protein statement, for edges whose SOURCE is a drug.

    DRG-GEN::* is the obvious half. The other half is not obvious and was found by auditing the
    v2 graph: gene_gene.parquet contains 9,344 rows whose "from" endpoint is a CHEMBL COMPOUND,
    not a gene. Those land on drug node indices, keep the label GEN-GEN::INTERACTS_WITH, and are
    real drug->target bioactivity records wearing the wrong name. They matter enormously here --
    on the v2 graph DRG-GEN::* is only 2,876 edges while these are 9,344, so ignoring them throws
    away three quarters of the drug->gene information and drops the shared-target block from
    firing on 3.6% of pairs to 0.7% (i.e. from sparse to dead).

    Including the id is safe because the CALLER filters on src < num_drugs, so genuine gene->gene
    INTERACTS_WITH edges (the overwhelming majority) are excluded by the source, not by the name.
    Audited: 0 of the 9,344 point at one of the 77 curated PK disposition genes, so admitting them
    does not smuggle PK mechanism past pd_relation_only (which only ever filtered drug_gene.parquet).

    Hard-fails rather than returning an empty set: an empty target relation list would make every
    pooled target vector zero, the feature would silently do nothing, and the ablation would report
    'no effect' for a reason that has nothing to do with the science."""
    names = list(base_names or [])
    if not names:
        raise ValueError("--sumgnn-target-feat needs graph.relation_vocab.base_names to resolve "
                         "the drug->protein relations; this graph carries no relation vocab.")
    ids = [i for i, n in enumerate(names)
           if str(n).startswith("DRG-GEN::") or str(n) == "GEN-GEN::INTERACTS_WITH"]
    if not ids:
        raise ValueError(f"--sumgnn-target-feat found no drug->protein relations among "
                         f"{len(names)} base relations. Sample: {names[:8]}")
    return torch.as_tensor(sorted(ids), dtype=torch.long)




@register_encoder("sumgnn")
class SumGNNEncoder(Encoder):
    def __init__(self, config, num_nodes, num_relations, node_feat_dim, *,
                 all_rel_prop=None, num_bases=8, relation_base_names=(), **kwargs):
        super().__init__(config, num_nodes, num_relations, node_feat_dim, **kwargs)
        self.hidden = int(config.hidden); self.L = int(config.n_layers)
        self.R = int(all_rel_prop or num_relations)
        self.num_bases = int(min(num_bases, self.R))
        self.attn_dim = int(getattr(config, "sumgnn_attn_dim", self.hidden))
        self.gamma = float(getattr(config, "sumgnn_gamma", 0.0))        # gate threshold (repo default 0)
        self.fanout = int(config.baseline_subgraph_fanout) if config.baseline_subgraph_fanout is not None else 10
        self.max_nodes = int(config.baseline_subgraph_max_nodes) if config.baseline_subgraph_max_nodes is not None else 64
        self.node_emb = nn.Embedding(num_nodes, self.hidden)
        self.feat_proj = nn.Linear(node_feat_dim, self.hidden)
        # ---- EXPERIMENT D: per-TYPE input projection ------------------------------------
        # h0 = W_type . x_type instead of one W shared by every node type. A gene's 768-d text
        # vector and a drug's 384-d ChemBERTa vector do not live in the same space; with 62,350
        # of 79,116 nodes carrying zeros today a single Linear has had no reason to separate them.
        self.typed_node_proj = bool(getattr(config, "typed_node_proj", False))
        self.type_proj = None
        if self.typed_node_proj:
            n_types = int(kwargs.get("num_node_types") or 0)
            nt = kwargs.get("node_type")
            if n_types <= 0 or nt is None:
                raise ValueError("typed_node_proj needs num_node_types and node_type from "
                                 "build_encoder")
            self.type_proj = nn.ModuleList([nn.Linear(node_feat_dim, self.hidden)
                                            for _ in range(n_types)])
            self.register_buffer("node_type_buf", torch.as_tensor(nt, dtype=torch.long),
                                 persistent=True)
        # Variant 3: no per-node ID embedding in the seed, so inductive generalisation is read
        # off the features alone.
        self.no_node_id_emb = bool(getattr(config, "no_node_id_emb", False))
        if self.no_node_id_emb and bool(getattr(config, "sumgnn_knn_prior", False)):
            warnings.warn("no_node_id_emb drops node_emb from the h0 seed, but sumgnn_knn_prior "
                          "still POOLS node_emb over seen neighbours, so an ID table is not fully "
                          "removed. Turn the kNN prior off for a clean no-ID variant.")
        self.pos_proj = nn.Linear(2 * (self.L + 2), self.hidden)        # double-radius labels
        self.bases = nn.ParameterList(
            [nn.Parameter(torch.randn(self.num_bases, self.hidden, self.hidden) * 0.1)
             for _ in range(self.L)])
        self.coeff = nn.ParameterList(
            [nn.Parameter(torch.randn(self.R, self.num_bases) * 0.1) for _ in range(self.L)])
        self.self_w = nn.ModuleList([nn.Linear(self.hidden, self.hidden) for _ in range(self.L)])
        self.A1 = nn.ModuleList([nn.Linear(self.hidden, self.attn_dim) for _ in range(self.L)])
        self.A2 = nn.ModuleList([nn.Linear(self.hidden, self.attn_dim) for _ in range(self.L)])
        self.attn_rel = nn.ModuleList([nn.Embedding(self.R, self.attn_dim) for _ in range(self.L)])
        self.act = nn.ReLU()
        nn.init.normal_(self.node_emb.weight, std=0.1)
        # ---- REGULARISATION -----------------------------------------------------------------
        # The single most consistent pathology in this project is that val AUPR peaks at epoch 0-1
        # and then decays while train loss keeps falling (qattn s1: val 0.8931 at ep1, loss 0.0316
        # at ep8, six epochs with no improvement). That is textbook overfitting -- and SumGNN has
        # NO dropout anywhere and weight_decay 1e-6, i.e. essentially no regularisation at all. The
        # standard remedy has never been tried on this model.
        # Applied to the node state after each layer's activation, and to the readout inputs by
        # extension. eval() makes it identity, so scoring and the necessity test are unaffected.
        self.dropout_p = float(getattr(config, "sumgnn_dropout", 0.0))
        self.drop = nn.Dropout(self.dropout_p) if self.dropout_p > 0 else None
        # ---- HELD-OUT DRUG EMBEDDINGS: start at ZERO, not at noise -----------------------------
        # node_emb is a per-node lookup table drawn from N(0, 0.1). On s2 BOTH endpoints are held
        # out, so their rows never receive a gradient from a labelled pair -- they stay at their
        # random draw and that draw is ADDED to h^(0) alongside ChemBERTa features and the DRNL
        # position. The held-out drug therefore contributes NOISE, not "no information".
        #
        # 2026-08-13 BUG FIX. The previous implementation was `nn.init.zeros_(self.node_emb.weight)`
        # -- it blanked ALL 79,116 rows, not the ~596 held-out DRUGS. That was justified in a
        # comment reading "symmetry breaking is unaffected: feat_proj(ChemBERTa) already gives every
        # node a distinct vector". MEASURED, that premise is false: only 10,138 of 79,116 nodes have
        # a non-zero feature row (SMILES-bearing drugs); all 62,350 NON-drug nodes are exactly zero,
        # because they are not molecules. So node_emb=0 plus feat=0 left every gene, GO term and
        # disease distinguishable ONLY by its DRNL hop label -- in a real subgraph, 52 non-drug
        # nodes collapsed to 3 distinct seed vectors. A mechanism model that cannot tell CYP2D6
        # from SLC6A4 at init has to rebuild 62,350 identities from perfect symmetry, and on this
        # task the winning checkpoint is epoch 1-2, so there is no time to do it.
        #
        # The fix restricts the zeroing to its actual intent: drug rows NOT in train_drugs.
        # Everything else keeps its N(0, 0.1) draw, which is what breaks symmetry for the graph.
        # Without train_drugs the init is INERT by design -- gen_candidates.py / eval_deobvious.py /
        # eval_checkpoint.py / necessity_test.py all build the encoder without it and then
        # load_state_dict overwrites node_emb wholesale, so the init value there is irrelevant.
        self.zero_unseen = bool(getattr(config, "sumgnn_zero_unseen", False))
        self.zero_unseen_n = -1
        if self.zero_unseen:
            _nd = int(kwargs.get("num_drugs") or 0)
            _td = kwargs.get("train_drugs", None)
            if _td is not None and _nd > 0:
                seen = torch.zeros(_nd, dtype=torch.bool)
                _t = np.asarray(list(_td), dtype=np.int64)
                _t = _t[(_t >= 0) & (_t < _nd)]
                if _t.size:
                    seen[torch.as_tensor(_t)] = True
                held = torch.nonzero(~seen, as_tuple=False).squeeze(1)
                with torch.no_grad():
                    self.node_emb.weight[held] = 0.0
                self.zero_unseen_n = int(held.numel())
            else:
                warnings.warn(
                    "sumgnn_zero_unseen is on but train_drugs was not passed to build_encoder; "
                    "the zero-init is INERT. Harmless when a checkpoint is loaded straight after "
                    "(every eval/gen script does), but if this is a TRAINING run the held-out rows "
                    "keep their random draw.", RuntimeWarning)
        # ---- E1 PORT: axis-conditioned query --------------------------------------------------
        # de-obviousness is a PER-AXIS verdict (emergent for QTc, obvious for bleeding, same pair),
        # but pair_repr is one vector shared by all 16 axes -- only the decoder row differs. The
        # encoder literally cannot route a different mechanism for a different ADE. Appending a
        # learned axis embedding to the qattn query makes the relation gate, and therefore the
        # whole propagation, axis-specific. Read by the trainer/eval/conformal via
        # getattr(encoder, "axis_conditioned"), so turning it on feeds axes through automatically.
        self.axis_conditioned = bool(getattr(config, "axis_conditioned", False))
        self.n_axes = int(kwargs.get("n_axes", 34) or 34)
        self.axis_emb = nn.Embedding(self.n_axes, self.hidden) if self.axis_conditioned else None
        # ---- PORTED: EmerGNN's query-conditioned per-RELATION attention -------------------------
        # SumGNN's own attention (A1/A2/attn_rel below) scores an EDGE from the two node states
        # plus a relation embedding -- it never sees the QUERY pair except through the double-radius
        # position encoding folded into h^(0). So it can ask "is this edge locally salient?" but not
        # "is this RELATION TYPE the kind of mechanism that matters for THIS drug pair?". EmerGNN's
        # attention answers exactly that, and it is the one mechanism that distinguishes our encoder:
        #     rw  = sigmoid(attn_relation[l](relu(relation_linear[l]([h_emb ; t_emb]))))   # [B, R]
        #     rin = rw.unsqueeze(2) * rel_kg[l].weight
        # The 5-unit bottleneck is faithful to LARS-research/EmerGNN, kept here so the ported module
        # is the same object, not a re-parameterisation.
        #
        # INSERT POINT. Relation identity enters SumGNN in exactly ONE place: the basis-mixing
        # coefficients `coeff[l][rel]`. Scaling those by the query-conditioned per-relation weight
        # is the faithful analogue -- it re-weights how much each relation TYPE contributes to the
        # message, which is what EmerGNN's rw does to rel_kg.
        #
        # 2*sigmoid (not sigmoid) and zero-init on the second layer: together they make the gate
        # EXACTLY 1.0 at step 0, so `--sumgnn-qattn` is a strict superset of plain SumGNN rather
        # than a run that also silently halves every message (plain sigmoid centres at 0.5). Same
        # construction, and same reason, as the DRNL gate in stage2_encoder. Zero-init leaves q_proj
        # with no gradient on the very first step (dL/dW1 is proportional to W2 = 0); W2 itself does
        # receive gradient, so from step 1 both layers train. Standard zero-init-last-layer.
        self.qattn = bool(getattr(config, "sumgnn_qattn", False))
        if self.qattn:
            _qdim = (3 if self.axis_conditioned else 2) * self.hidden
            self.q_proj = nn.ModuleList([nn.Linear(_qdim, 5) for _ in range(self.L)])
            self.q_attn = nn.ModuleList([nn.Linear(5, self.R) for _ in range(self.L)])
            for lin in self.q_attn:
                nn.init.zeros_(lin.weight); nn.init.zeros_(lin.bias)
        else:
            self.q_proj = None
            self.q_attn = None
        # Per-step subgraph resampling. extract_batch_subgraph defaults to seed=0, and the original
        # _embed_one never passed one -- so SumGNN saw the SAME fanout/max_nodes realization for every
        # batch of every epoch. That is the frozen-sampler bug audit-r8 found and fixed for EmerGNN
        # (BEHAVIOR_CODE_VERSION 1->2); it is still live here. It HANDICAPS the baseline (less data
        # variety), so leaving it silently in place is not neutral. Fixed behind a flag, default OFF,
        # so every number reported so far stays exactly reproducible.
        self.resample = bool(getattr(config, "sumgnn_resample", False))
        self.sample_seed = 0
        # ---- CONVERGENCE-PARTITIONED READOUT (CPR) ----------------------------------------------
        # SumGNN computes the double-radius labels (d_head, d_tail) and then uses them ONLY as an
        # input feature folded into h^(0) (pos_proj). The READOUT stays one flat mean over every
        # node in the subgraph. So the structure the labels describe is available to the network
        # but never given a place of its own in the output.
        #
        # This project's mechanistic hypothesis is Cheng's Complementary Exposure: a genuine
        # combination effect arises when the two drugs' neighbourhoods CONVERGE on a shared module.
        # In double-radius terms that motif is exactly d_head == d_tail -- the equidistant shell.
        # CPR gives it, and the two one-sided regions, their own pooled channels:
        #
        #     [ mean(all) ‖ mean(d_h == d_t) ‖ mean(d_h < d_t) ‖ mean(d_t < d_h) ‖ head ‖ tail ]
        #
        # mean(all) is KEPT, so CPR is a strict superset of SumGNN's readout: the model can ignore
        # the new channels and reproduce the old representation exactly.
        #
        # WHY IT SHOULD HELP THE SLICE WE CARE ABOUT. `emergent` means NEITHER drug causes the axis
        # alone, so the single-drug channels (S[head], S[tail], and the drug embedding inside them)
        # are uninformative there BY CONSTRUCTION -- that is the definition of the slice, not a
        # modelling assumption. What is left is the shared substructure, which is what the
        # convergence shell pools. On `obvious` the single-drug channels already answer the
        # question, so CPR is predicted to move emergent MORE than obvious -- a falsifiable
        # prediction, not just an extra feature.
        #
        # Nodes unreachable from BOTH endpoints have d_h == d_t == L+1 and would otherwise fall in
        # the convergence bucket while representing the opposite of convergence; they are excluded
        # (see the `reach` mask in encode_pairs). Empty partitions pool to 0, which is meaningful:
        # "this pair has no convergence shell inside the sampled subgraph".
        # COST: three extra segment means per layer state. No extra edges, no extra pair encodings.
        self.conv_readout = bool(getattr(config, "sumgnn_conv_readout", False))
        # ---- SOLO HEAD: the drug-INTRINSIC representation, for the additive decomposition -------
        # AdditiveDecoder needs s_A and s_B -- "does drug A alone cause this axis" -- and the whole
        # decomposition is only well defined if s_A is a function of A and NOTHING ELSE. That rules
        # out reading them off the pair readout: S[head] has absorbed messages from B's side of the
        # subgraph, and even S[head] at layer 0 carries pos_proj(DRNL), whose head-distance depends
        # on where the TAIL is. Subtracting a B-contaminated "A alone" term would not be an additive
        # baseline, it would be a leak.
        # So the solo channel is node_emb(d) + feat_proj(node_feat[d]) -- provably per-drug, and it
        # is the same tensor the qattn query already builds, so it costs nothing.
        self.solo_head = bool(getattr(config, "sumgnn_solo_head", False))
        # ---- TARGET-SET FEATURES ----------------------------------------------------------------
        # A drug's PD target list predicts its interactions far better than its SMILES does, and the
        # list is already in the graph -- but today the model can only reach it by TRAVERSING, and
        # the traversal budget is tiny: fanout=10, max_nodes=64 shared between two drugs, i.e. ~32
        # nodes per drug across FOUR hops. A drug with 20 targets loses most of them to sampling,
        # and when they are lost the model does not know the drug is, say, an MAO inhibitor at all.
        # Handing the pooled target set directly to the drug representation removes that dependence.
        # It also preserves SET semantics the 32-d node state cannot: the shared-target block below
        # is literally |targets(A) ∩ targets(B)| pooled, i.e. Cheng's complementary exposure
        # expressed as a feature rather than as a path the sampler may or may not have kept.
        # HONEST SCOPE: this is not NEW information -- the readout already concatenates both drugs'
        # states, so a disconnected subgraph does not hide either drug from the decoder. The gain,
        # if any, comes from (a) sampling reliability and (b) set identity, not from reach.
        # tgt_proj is ZERO-INIT so the drug representation is bit-identical at step 0.
        self.target_feat = bool(getattr(config, "sumgnn_target_feat", False))
        if self.target_feat:
            self.register_buffer("tgt_rel_ids",
                                 _drug_gene_rel_ids(relation_base_names), persistent=True)
            self.tgt_proj = nn.Linear(self.hidden, self.hidden)
            nn.init.zeros_(self.tgt_proj.weight); nn.init.zeros_(self.tgt_proj.bias)
        else:
            self.tgt_proj = None
        self._tgt_cache = None
        # ---- SIMILARITY TRANSFER (kNN prior) -------------------------------------------------
        # Under S2 the drug's own embedding row is meaningless -- with --sumgnn-zero-unseen it is
        # exactly zero. This fills it from the drugs it most resembles AMONG THE TRAIN SET, whose
        # rows ARE trained: r(d) += W . weighted_mean(node_emb[kNN_seen(d)]).
        # Similarity is Jaccard over the target sets above. ChemBERTa cosine was measured on the
        # real splits and is noise (s2 AUPR 0.5344, and it DROPS to 0.5203 on the subset where it
        # is applicable), so it is deliberately not blended in -- adding it would dilute.
        # W is zero-init: the model starts bit-identical to knn_prior=off.
        self.knn_prior = bool(getattr(config, "sumgnn_knn_prior", False))
        self.knn_k = int(getattr(config, "sumgnn_knn_k", 10))
        if self.knn_prior:
            if not self.target_feat:
                raise ValueError("--sumgnn-knn-prior needs --sumgnn-target-feat: the neighbour "
                                 "similarity IS target-set Jaccard, so it has no source without it.")
            self.knn_proj = nn.Linear(self.hidden, self.hidden)
            nn.init.zeros_(self.knn_proj.weight); nn.init.zeros_(self.knn_proj.bias)
            # PERSISTED, and that is the whole point. gen_candidates.py / eval_deobvious.py /
            # eval_checkpoint.py / necessity_test.py all call build_encoder(cfg, graph) WITHOUT
            # train_drugs. If the seen set were reconstructed at those call sites it would come out
            # empty, every neighbour list would be empty, the prior would silently evaluate to zero
            # and the model would score differently than it trained -- with no error anywhere.
            # Round-tripping the mask through the state_dict makes that impossible.
            # kwargs.get, not a consumed parameter: build_encoder threads num_drugs to every
            # encoder and super() still wants to see it.
            nd0 = int(kwargs.get("num_drugs") or num_nodes)
            seen = torch.zeros(nd0, dtype=torch.bool)
            td = kwargs.get("train_drugs", None)
            if td is not None:
                _td = np.asarray(list(td), dtype=np.int64)
                seen[torch.as_tensor(_td[_td < nd0])] = True
            self.register_buffer("knn_seen", seen, persistent=True)
        else:
            self.knn_proj = None

    @property
    def solo_dim(self) -> int:
        """Width of ONE solo block. 0 when the solo head is off."""
        return self.hidden if self.solo_head else 0

    @property
    def out_dim(self) -> int:
        # 3 pieces per layer state (mean ‖ head ‖ tail), 6 with CPR (+ conv ‖ head-side ‖ tail-side).
        # build_fusion derives n_tokens = out_dim // hidden, so both stay block-aligned for the
        # Transformer readout (3(1+L) and 6(1+L) tokens of width `hidden`); the two solo blocks are
        # also `hidden` wide, so the tokenization survives the solo head too.
        return ((6 if self.conv_readout else 3) * (1 + self.L)
                + (1 if self.target_feat else 0)          # pooled SHARED targets (pair-level)
                + (2 if self.solo_head else 0)) * self.hidden

    def _target_csr(self, kg, dev):
        """drug -> its PROTEIN TARGETS (DRG-GEN::* relations), as a CSR.

        SELECTED BY RELATION NAME, and that is deliberate. The obvious shortcut -- "any drug ->
        non-drug 1-hop neighbour" -- is WRONG on this graph, and measurably so. Of the 104,832
        drug->non-drug edges under the default config:
            DRG-DIS::OFF_LABEL_USE + ::INDICATION   69,319  (66%)  prescribing pattern, NOT mechanism
            DRG-GEN::*                              ~20,700 (20%)  the actual targets
            DRG-PHE::*                              ~13,200 (13%)  incl. ADVERSE_DRUG_REACTION
            other                                    ~1,400
        Two of those buckets are disqualifying. Indications are a CONFOUNDER: drugs co-prescribed
        for the same disease share indications, so pooling them would teach the model to recognise
        co-prescription rather than interaction. And DRG-PHE::ADVERSE_DRUG_REACTION is the SOLO-ADE
        evidence that slices.py uses to define the 'obvious' slice -- feeding it to the model would
        inflate exactly the slice our de-obviousness claim needs to be clean on. Filtering by node
        TYPE does not save us either: the type labels disagree with the relation names on some rows
        (DRG-GEN::ACTIVATOR edges landing on 'disease' nodes), so the relation is the reliable key.

        The ids are resolved once in __init__ against graph.relation_vocab and stored as a
        persistent buffer, so a checkpoint carries the exact vocabulary it was trained under and a
        renumbering shows up as a state_dict mismatch instead of a silent change of meaning.
        idd self-loops and the gene->drug inverses are both excluded by src<num_drugs plus the id
        set. Cached, keyed by (num_nodes, num_edges), so a train-KG rebuild invalidates it."""
        key = (int(kg.num_nodes), int(kg.edge_src.numel()))
        if self._tgt_cache is not None and self._tgt_cache[0] == key:
            return self._tgt_cache[1]
        import numpy as _np
        nd = int(kg.num_drugs)
        src = kg.edge_src.detach().cpu().numpy()
        dst = kg.edge_dst.detach().cpu().numpy()
        rel = kg.edge_rel.detach().cpu().numpy()
        m = (src < nd) & _np.isin(rel, self.tgt_rel_ids.cpu().numpy())
        s_, d_ = src[m], dst[m]
        order = _np.argsort(s_, kind="stable")
        s_, d_ = s_[order], d_[order]
        indptr = _np.zeros(nd + 1, dtype=_np.int64)
        indptr[1:] = _np.cumsum(_np.bincount(s_, minlength=nd))
        # de-duplicate and SORT within each drug: np.intersect1d(assume_unique=True) below needs it.
        parts = []
        newptr = _np.zeros(nd + 1, dtype=_np.int64)
        for i in range(nd):
            u = _np.unique(d_[indptr[i]:indptr[i + 1]])
            parts.append(u); newptr[i + 1] = newptr[i] + u.size
        idxs = _np.concatenate(parts) if parts else _np.zeros(0, dtype=_np.int64)
        out = [newptr, idxs.astype(_np.int64),
               torch.as_tensor(newptr, dtype=torch.long, device=dev),
               torch.as_tensor(idxs, dtype=torch.long, device=dev)]
        if self.knn_prior:
            out += list(self._knn_table(newptr, idxs.astype(_np.int64), nd, dev))
        out = tuple(out)
        self._tgt_cache = (key, out)
        return out

    def _knn_table(self, ptr, idx, nd, dev):
        """Top-k SEEN neighbours per drug by target-set Jaccard, as dense [nd, k] (idx, weight).

        Restricted to SEEN columns and self-excluded: a drug must not be its own prior, and an
        UNSEEN neighbour would contribute an untrained (with zero_unseen, exactly zero) row, which
        is the very thing this feature exists to route around. Drugs with no targets get an all-zero
        weight row and therefore a zero prior -- honest, and 34% of s2 eval endpoints are in that
        state. ChemBERTa is not used as a fallback: measured at 0.5344 AUPR on s2 it is noise."""
        seen = self.knn_seen.detach().cpu().numpy()
        if not seen.any():
            raise RuntimeError(
                "--sumgnn-knn-prior: the seen-drug mask is empty. Either construct the encoder "
                "with build_encoder(..., train_drugs=split.train_drugs), or load a checkpoint "
                "first -- the mask round-trips through the state_dict. Continuing would make every "
                "neighbour list empty and the prior a silent zero.")
        sz = np.diff(ptr)
        rows = np.nonzero(sz > 0)[0]
        cols = np.nonzero((sz > 0) & seen[:nd])[0]
        k = min(int(self.knn_k), max(1, len(cols) - 1))
        knn_i = np.zeros((nd, k), dtype=np.int64)
        knn_w = np.zeros((nd, k), dtype=np.float32)
        if len(rows) and len(cols):
            genes = np.unique(idx)
            gpos = {int(g): j for j, g in enumerate(genes)}
            def mat(ids):
                M = np.zeros((len(ids), len(genes)), dtype=np.float32)
                for r, d in enumerate(ids):
                    t = idx[ptr[d]:ptr[d + 1]]
                    M[r, [gpos[int(x)] for x in t]] = 1.0
                return M
            A, Bm = mat(rows), mat(cols)
            szA = A.sum(1)[:, None]; szB = Bm.sum(1)[None, :]
            inter = A @ Bm.T
            J = inter / np.maximum(szA + szB - inter, 1e-8)
            J[rows[:, None] == cols[None, :]] = -1.0            # never your own neighbour
            kk = min(k, J.shape[1])
            part = np.argpartition(-J, kth=kk - 1, axis=1)[:, :kk]
            rr = np.arange(len(rows))[:, None]
            order = np.argsort(-J[rr, part], axis=1)
            sel = part[rr, order]
            knn_i[rows[:, None], np.arange(kk)[None, :]] = cols[sel]
            knn_w[rows[:, None], np.arange(kk)[None, :]] = np.clip(J[rr, sel], 0.0, None)
        return (torch.as_tensor(knn_i, device=dev),
                torch.as_tensor(knn_w, dtype=torch.float32, device=dev))

    def _knn_pool(self, rows, knn_i, knn_w, dev):
        n = knn_i[rows]                                          # [B, k]
        w = knn_w[rows].to(self.node_emb.weight.dtype)           # [B, k]
        e = self.node_emb(n)                                     # [B, k, hidden]
        return (e * w.unsqueeze(-1)).sum(1) / w.sum(1, keepdim=True).clamp(min=1e-8)

    def _pool_sets(self, ptr_t, idx_t, rows, dev):
        """Mean of node_emb over each row's set; a row with an empty set pools to 0.
        Same flat-gather idiom as propagation_kg._gather_neighbors."""
        cnt = (ptr_t[rows + 1] - ptr_t[rows])
        tot = int(cnt.sum())
        B = int(rows.numel())
        if tot == 0:
            return torch.zeros(B, self.hidden, device=dev, dtype=self.node_emb.weight.dtype)
        seg = torch.repeat_interleave(torch.arange(B, device=dev), cnt)
        within = (torch.arange(tot, device=dev)
                  - torch.repeat_interleave(torch.cumsum(cnt, 0) - cnt, cnt))
        flat = idx_t[ptr_t[rows][seg] + within]
        emb = self.node_emb(flat)
        return _scatter_sum(emb, seg, B) / cnt.clamp(min=1).unsqueeze(1).to(emb.dtype)

    def _pool_list(self, sets, dev):
        """Mean of node_emb over each explicit (numpy) index set. Used for A ∩ B."""
        B = len(sets)
        cnt = torch.tensor([len(x) for x in sets], dtype=torch.long, device=dev)
        tot = int(cnt.sum())
        if tot == 0:
            return torch.zeros(B, self.hidden, device=dev, dtype=self.node_emb.weight.dtype)
        import numpy as _np
        flat = torch.as_tensor(_np.concatenate([x for x in sets if len(x)]).astype("int64"),
                               dtype=torch.long, device=dev)
        seg = torch.repeat_interleave(torch.arange(B, device=dev), cnt)
        emb = self.node_emb(flat)
        return _scatter_sum(emb, seg, B) / cnt.clamp(min=1).unsqueeze(1).to(emb.dtype)

    def _shared_targets(self, tgt, heads, tails, dev):
        """Pooled |targets(A) ∩ targets(B)| -- Cheng's complementary exposure as a FEATURE rather
        than as a path the subgraph sampler may or may not have kept. Empty intersection pools to 0,
        which is meaningful ("these two drugs share no target"). Both lists are unique+sorted by
        _target_csr, so assume_unique is safe. B is 32 and target lists are tens of entries, so the
        python loop costs well under a millisecond against an 18-min epoch."""
        import numpy as _np
        ptr, idx = tgt[0], tgt[1]
        hn = heads.detach().cpu().numpy(); tn = tails.detach().cpu().numpy()
        sets = []
        for b in range(len(hn)):
            a0, b0 = int(hn[b]), int(tn[b])
            sets.append(_np.intersect1d(idx[ptr[a0]:ptr[a0 + 1]],
                                        idx[ptr[b0]:ptr[b0 + 1]], assume_unique=True))
        return self._pool_list(sets, dev)

    def _id_term(self, idx):
        """node_emb(idx), or zeros under experiment D's no-ID variant."""
        if not self.no_node_id_emb:
            return self.node_emb(idx)
        return torch.zeros(tuple(idx.shape) + (self.hidden,),
                           device=self.node_emb.weight.device, dtype=self.node_emb.weight.dtype)

    def _feat_term(self, idx, node_feat, dev):
        """feat_proj(x), or the per-type W_type under experiment D's typed projection.

        Every site that seeds h0 from node_feat routes through here. There are three -- the
        per-drug representation, the single-pair seed and the batched seed -- and patching two
        of them would have left the typed projection silently inactive on the path training
        actually uses."""
        x = node_feat.to(dev)[idx]
        if self.type_proj is None:
            return self.feat_proj(x)
        t = self.node_type_buf.to(dev)[idx]
        out = torch.zeros(tuple(x.shape[:-1]) + (self.hidden,), device=dev, dtype=x.dtype)
        for ti, proj in enumerate(self.type_proj):
            m = (t == ti)
            if bool(m.any()):
                out[m] = proj(x[m]).to(out.dtype)
        return out

    def _drug_repr(self, idx, node_feat, dev, tgt=None):
        """Per-drug intrinsic representation: node embedding + projected molecular features.
        A pure function of the drug -- no graph, no partner. Used for BOTH the qattn query and
        the additive decomposition's solo channel."""
        r = self._id_term(idx)
        if node_feat is not None:
            r = r + self._feat_term(idx, node_feat, dev)
        if self.tgt_proj is not None and tgt is not None:
            # ADDITIVE and hidden-wide, so no layout anywhere changes; zero-init makes it a
            # bit-exact no-op at step 0. Reuses node_emb rather than a second table on purpose:
            # on s2 the DRUG's own row is zero (untrained) while its TARGET genes are seen and
            # trained, so this is precisely the channel that survives when the drug does not.
            r = r + self.tgt_proj(self._pool_sets(tgt[2], tgt[3], idx, dev).to(r.dtype))
        if self.knn_proj is not None and tgt is not None and len(tgt) >= 6:
            r = r + self.knn_proj(self._knn_pool(idx, tgt[4], tgt[5], dev).to(r.dtype))
        return r

    def _endpoint_inject(self, H, global_nodes, lh, lt, tgt, dev):
        """Add the pooled TARGET SET and the kNN PRIOR to the two ENDPOINT node states.

        WHY HERE AND NOT ONLY IN _drug_repr. _drug_repr feeds the query-conditioned attention
        gate, and q_attn's second layer is zero-init, so at step 0 the gate is exactly 1.0 no
        matter what the query says. Under sg1 -- which has no solo head -- the query is the ONLY
        place the drug representation goes, so a feature that lived only there would be invisible
        to the readout and would have to bootstrap itself through a gate that starts closed. The
        smoke test caught exactly that: waking tgt_proj/knn_proj moved the output by 0.000e+00.
        Seeding the endpoints instead puts the information into message passing AND into the
        S[lh]/S[lt] readout blocks, which is where "what this drug IS" belongs. Both projections
        stay zero-init, so this is still a bit-exact no-op at step 0.
        """
        if tgt is None or (self.tgt_proj is None and self.knn_proj is None):
            return H
        ends = torch.cat([torch.as_tensor(lh, device=dev).reshape(-1),
                          torch.as_tensor(lt, device=dev).reshape(-1)]).long()
        ids = global_nodes.to(dev)[ends]
        add = torch.zeros(int(ends.numel()), self.hidden, device=dev, dtype=H.dtype)
        if self.tgt_proj is not None:
            add = add + self.tgt_proj(self._pool_sets(tgt[2], tgt[3], ids, dev).to(H.dtype))
        if self.knn_proj is not None and len(tgt) >= 6:
            add = add + self.knn_proj(self._knn_pool(ids, tgt[4], tgt[5], dev).to(H.dtype))
        return H.index_add(0, ends, add)

    def _seed(self, global_nodes, node_feat, lh, lt, n_S, lsrc, ldst, tgt=None):
        dev = self.node_emb.weight.device
        H = self._id_term(global_nodes)
        if node_feat is not None:
            H = H + self._feat_term(global_nodes, node_feat, dev)
        dh = _bfs_dist(lsrc, ldst, n_S, lh, self.L)
        dt = _bfs_dist(lsrc, ldst, n_S, lt, self.L)
        oh = F.one_hot(dh, num_classes=self.L + 2).float()
        ot = F.one_hot(dt, num_classes=self.L + 2).float()
        H = H + self.pos_proj(torch.cat([oh, ot], dim=-1))
        return self._endpoint_inject(H, global_nodes, lh, lt, tgt, dev)

    def _embed_one(self, kg, h_b, t_b, node_feat, seed: int = 0, axes=None):
        """REFERENCE implementation: one pair, one subgraph, one Python-level layer loop.

        No longer on the training path -- encode_pairs runs the block-diagonal batched equivalent.
        Kept because it is the known-good code every SumGNN number so far was produced by, so
        scripts/smoke_sumgnn_opt.py can assert the batched path reproduces it."""
        dev = self.node_emb.weight.device
        ls = extract_batch_subgraph(kg, h_b.view(1), t_b.view(1), self.L,
                                    fanout_cap=self.fanout, max_nodes=self.max_nodes, seed=seed)
        sub = ls.kg; n_S = int(sub.num_nodes)
        lsrc = sub.edge_src.to(dev); ldst = sub.edge_dst.to(dev); rel = sub.edge_rel.to(dev)
        lh = int(ls.local_heads[0]); lt = int(ls.local_tails[0])
        _tgt = self._target_csr(kg, dev) if self.target_feat else None
        H = self._seed(ls.global_nodes.to(dev), node_feat, lh, lt, n_S, lsrc, ldst, _tgt)
        ht_embed = None
        if self.q_attn is not None:
            qh = self._drug_repr(h_b.view(1), node_feat, dev, _tgt)
            qt = self._drug_repr(t_b.view(1), node_feat, dev, _tgt)
            _q1 = [qh, qt]
            if self.axis_conditioned:
                assert axes is not None, "reference path needs `axes` when axis_conditioned"
                _q1.append(self.axis_emb(torch.as_tensor(axes, dtype=torch.long,
                                                         device=dev).reshape(1)))
            ht_embed = torch.cat(_q1, dim=-1)                            # [1, {2,3}*hidden]
        states = [H]
        for l in range(self.L):
            if lsrc.numel() == 0:
                H = self.act(self.self_w[l](H))
                if keepf is not None:
                    H = H * keepf.to(H.dtype)
                states.append(H); continue
            HV = torch.einsum("nd,bde->bne", H, self.bases[l])           # [bases,n_S,d]
            a_c = self.coeff[l][rel]                                     # [E,bases]
            if self.q_attn is not None:
                rw = 2.0 * torch.sigmoid(self.q_attn[l](self.act(self.q_proj[l](ht_embed))))  # [1,R]
                a_c = a_c * rw[0, rel].unsqueeze(-1).to(a_c.dtype)
            msg_rel = (a_c.unsqueeze(-1) * HV[:, lsrc].permute(1, 0, 2)).sum(1)   # [E,d]
            q = self.A1[l](H)[lsrc]
            k = self.A2[l](H)[ldst] + self.attn_rel[l](rel)
            # SumGNN gate: rectified tanh, gamma-thresholded, then UN-normalized weighted
            # SUM (aggregators.py bmm(alpha,msg) — NOT softmax; magnitude scales with #paths).
            e = (q * k).sum(-1) / (self.attn_dim ** 0.5)                 # [E]
            a = torch.relu(torch.tanh(e))                               # [E] in [0,1)
            a = torch.where(a > self.gamma, a, torch.zeros_like(a))      # gamma sparsification
            agg = _scatter_sum(msg_rel * a.unsqueeze(-1), ldst, n_S)
            H = self.act(agg + self.self_w[l](H))
            if self.drop is not None:
                H = self.drop(H)
            states.append(H)
        # JK readout: per state -> [mean ‖ head ‖ tail], and with CPR the three DRNL partitions
        # in between. Mirrors encode_pairs exactly (same order, same reach mask, same empty-set
        # convention) so the smoke can assert equality in BOTH readout modes.
        cparts = None
        if self.conv_readout:
            dh = _bfs_dist(lsrc, ldst, n_S, lh, self.L)
            dt = _bfs_dist(lsrc, ldst, n_S, lt, self.L)
            reach = (dh <= self.L) & (dt <= self.L)
            cparts = [(reach & (dh == dt)), (dh < dt), (dt < dh)]
        out = []
        for S in states:
            out.append(S.mean(0))
            if cparts is not None:
                for m in cparts:
                    mf = m.to(S.dtype).unsqueeze(1)
                    out.append((S * mf).sum(0) / mf.sum().clamp(min=1.0).to(S.dtype))
            out += [S[lh], S[lt]]
        # Same block order as encode_pairs; the reference is only a reference if it matches.
        if self.target_feat:
            out.append(self._shared_targets(_tgt, h_b.view(1), t_b.view(1), dev).squeeze(0))
        if self.solo_head:
            out += [self._drug_repr(h_b.view(1), node_feat, dev, _tgt).squeeze(0),
                    self._drug_repr(t_b.view(1), node_feat, dev, _tgt).squeeze(0)]
        return torch.cat(out, dim=0)

    def set_sample_seed(self, value: int) -> None:
        """Trainer hook, same contract as EmerGNNEncoder.set_sample_seed. Consumed ONLY when
        config.sumgnn_resample is on; otherwise extraction stays at seed=0, which is what every
        SumGNN number reported so far was produced under."""
        self.sample_seed = int(value)

    def _extract_block(self, kg, heads, tails, dev):
        """B PER-PAIR enclosing subgraphs -- one extraction per pair, exactly as the paper and
        _embed_one require -- stacked into ONE block-diagonal graph.

        Extraction semantics are UNCHANGED (that is the SumGNN-vs-EmerGNN distinction and must not
        move). What changes is that the L propagation layers then run once over the stack instead
        of B times over B tiny graphs. This cannot alter the result: node ids are offset per graph,
        so no edge, no index_add_ and no BFS relaxation can cross a component boundary.

        Why it is worth doing: the measured 113 min/epoch (s1, 9 epochs, 17h00m) is launch- and
        sync-bound, not arithmetic-bound -- SumGNN's subgraphs cap at 64 nodes, so each layer is
        microseconds of maths behind ~10 kernel launches, paid B times per encode_pairs.

        local_heads/local_tails are kept as TENSORS. int() on them would reintroduce B GPU syncs
        per call, i.e. the exact cost this refactor exists to remove.
        """
        B = int(heads.shape[0])
        gn, es, ed, er, lh, lt, sizes = [], [], [], [], [], [], []
        off = 0
        for b in range(B):
            sd = (self.sample_seed + b) if self.resample else 0
            ls = extract_batch_subgraph(kg, heads[b].view(1), tails[b].view(1), self.L,
                                        fanout_cap=self.fanout, max_nodes=self.max_nodes, seed=sd)
            sub = ls.kg
            n_b = int(sub.num_nodes)            # already a python int on LocalSubgraph -- no sync
            gn.append(ls.global_nodes.to(dev))
            es.append(sub.edge_src.to(dev) + off)
            ed.append(sub.edge_dst.to(dev) + off)
            er.append(sub.edge_rel.to(dev))
            lh.append(ls.local_heads.to(dev) + off)
            lt.append(ls.local_tails.to(dev) + off)
            sizes.append(n_b)
            off += n_b
        return (torch.cat(gn), torch.cat(es), torch.cat(ed), torch.cat(er),
                torch.cat(lh), torch.cat(lt),
                torch.tensor(sizes, dtype=torch.long, device=dev), off)

    def encode_pairs(self, graph, heads, tails, node_feat=None, axes=None, *,
                     ablate_global=None, return_attr: bool = False) -> EncoderOutput:
        """Block-diagonal batched equivalent of `[self._embed_one(...) for b in range(B)]`.

        _embed_one is retained above as the REFERENCE implementation; scripts/smoke_sumgnn_opt.py
        asserts the two agree to fp tolerance on CPU (where index_add_ is deterministic)."""
        kg = _as_prop_kg(graph)
        dev = self.node_emb.weight.device
        heads = heads.to(dev).long(); tails = tails.to(dev).long()
        B = int(heads.shape[0])
        if B == 0:
            return EncoderOutput(pair_repr=torch.zeros(0, self.out_dim, device=dev))
        gnodes, src, dst, rel, lh, lt, sizes, N = self._extract_block(kg, heads, tails, dev)
        gid = torch.repeat_interleave(torch.arange(B, device=dev), sizes)      # [N] graph id / node

        # ---- ABLATION MASK (necessity test) -----------------------------------------------------
        # `ablate_global` names GLOBAL node ids to delete from the pair's subgraph. Implemented as a
        # hard zero on the node state after seeding AND after every layer, which is equivalent to
        # deletion: message passing reads H[src], so a permanently-zero node emits nothing and can
        # carry no path. It is ALSO dropped from every pooling denominator below, so "remove the
        # node" does not silently become "keep it but average in a zero".
        # Endpoints are force-kept -- ablating the query itself is not an explanation test.
        # SCOPE: the ids are GLOBAL, so the request applies to every pair in the batch. A drug that
        # is an endpoint of one pair but an intermediate node of another IS removed from the second.
        # That is the right semantics for "delete this node from the graph", but it means a
        # per-pair necessity test must be run one pair at a time (necessity_test.py does).
        keepf = None
        if ablate_global is not None:
            ab = torch.as_tensor(ablate_global, dtype=torch.long, device=dev).reshape(-1)
            if ab.numel():
                keep = ~torch.isin(gnodes, ab)
                keep[lh] = True
                keep[lt] = True
                keepf = keep.to(self.node_emb.weight.dtype).unsqueeze(1)       # [N,1]

        # ---- h^(0): node embedding (+ features) + double-radius position encoding --------------
        H = self._id_term(gnodes)
        if node_feat is not None:
            H = H + self._feat_term(gnodes, node_feat, dev)
        with torch.no_grad():                       # integer hop labels carry no gradient
            dh = _bfs_dist_multi(src, dst, N, lh, self.L)
            dt = _bfs_dist_multi(src, dst, N, lt, self.L)
        oh = F.one_hot(dh, num_classes=self.L + 2).float()
        ot = F.one_hot(dt, num_classes=self.L + 2).float()
        H = H + self.pos_proj(torch.cat([oh, ot], dim=-1))
        # BEFORE the ablation mask, so an ablated node stays zeroed -- the ablation contract is
        # "H is zero after seeding and after every layer", and injecting afterwards would resurrect
        # the very node necessity_test.py just removed.
        _tgtb = self._target_csr(kg, dev) if self.target_feat else None
        H = self._endpoint_inject(H, gnodes, lh, lt, _tgtb, dev)
        if keepf is not None:
            H = H * keepf.to(H.dtype)

        # ---- per-drug intrinsic representation: the qattn query AND the additive solo channel ---
        # Mirrors EmerGNN's [head_emb ; tail_emb]: the DRUG-level representation, deliberately NOT
        # the seeded h^(0), so it stays a property of the DRUG and does not absorb the subgraph's
        # position encoding. For the query that keeps its meaning stable across sampled
        # neighbourhoods; for the additive baseline it is LOAD-BEARING -- s_A must not depend on B,
        # or the subtraction is a leak rather than a decomposition.
        tgt = self._target_csr(kg, dev) if self.target_feat else None
        sa = sb = None
        if self.q_attn is not None or self.solo_head:
            sa = self._drug_repr(heads, node_feat, dev, tgt)                   # [B, hidden]
            sb = self._drug_repr(tails, node_feat, dev, tgt)
        ht_embed = eg = None
        if self.q_attn is not None:
            _q = [sa, sb]
            if self.axis_conditioned:
                if axes is None:
                    raise ValueError(
                        "axis_conditioned encoder called without `axes`. Every caller that matters "
                        "(trainer, eval_suite, conformal, FusedEncoder) forwards it when "
                        "encoder.axis_conditioned is True; silently substituting a default axis "
                        "would answer a different question than the one asked.")
                _q.append(self.axis_emb(torch.as_tensor(axes, dtype=torch.long, device=dev)))
            ht_embed = torch.cat(_q, dim=-1)                                   # [B, {2,3}*hidden]
            eg = gid[src]                                                      # [E] graph id / edge

        node_attr = torch.zeros(N, device=dev) if return_attr else None

        states = [H]
        for l in range(self.L):
            if src.numel() == 0:                    # identical to agg=0 below; skips a dead einsum
                H = self.act(self.self_w[l](H)); states.append(H); continue
            HV = torch.einsum("nd,bde->bne", H, self.bases[l])                 # [bases, N, d]
            a_c = self.coeff[l][rel]                                           # [E, bases]
            if self.q_attn is not None:
                rw = 2.0 * torch.sigmoid(self.q_attn[l](self.act(self.q_proj[l](ht_embed))))  # [B,R]
                a_c = a_c * rw[eg, rel].unsqueeze(-1).to(a_c.dtype)
            msg_rel = (a_c.unsqueeze(-1) * HV[:, src].permute(1, 0, 2)).sum(1)  # [E, d]
            q = self.A1[l](H)[src]
            k = self.A2[l](H)[dst] + self.attn_rel[l](rel)
            e = (q * k).sum(-1) / (self.attn_dim ** 0.5)
            a = torch.relu(torch.tanh(e))
            a = torch.where(a > self.gamma, a, torch.zeros_like(a))
            if node_attr is not None:
                # Per-node saliency PROPOSAL = attention mass the node RECEIVES, summed over layers.
                # Attention is not evidence; scripts/necessity_test.py decides whether the proposal
                # survives deletion against a degree-matched random control.
                node_attr = node_attr + _scatter_sum(
                    a.detach().float().unsqueeze(1), dst, N).squeeze(1)
            agg = _scatter_sum(msg_rel * a.unsqueeze(-1), dst, N)
            H = self.act(agg + self.self_w[l](H))
            if self.drop is not None:
                H = self.drop(H)
            if keepf is not None:
                H = H * keepf.to(H.dtype)
            states.append(H)

        # ---- JK readout, per graph. S.mean(0) becomes a SEGMENT mean: a global mean over the
        # stack would average across pairs and is the one place block-diagonal batching could
        # silently go wrong. Feature order [mean ‖ head ‖ tail] x (1+L) matches _embed_one exactly.
        ones = (torch.ones(N, 1, device=dev, dtype=states[-1].dtype)
                if keepf is None else keepf.to(states[-1].dtype))
        cnt_all = _scatter_sum(ones, gid, B).clamp(min=1.0)                    # [B,1] kept per graph
        parts = None
        if self.conv_readout:
            # reach: inside L hops of BOTH endpoints. Without it, nodes unreachable from either
            # (d = L+1 for both) satisfy d_h == d_t and would be pooled as "convergence" while
            # representing its opposite.
            reach = (dh <= self.L) & (dt <= self.L)
            masks = [(reach & (dh == dt)), (dh < dt), (dt < dh)]
            parts = []
            for m in masks:
                mf = m.to(ones.dtype).unsqueeze(1)                             # [N,1]
                if keepf is not None:
                    mf = mf * keepf.to(mf.dtype)
                parts.append((mf, _scatter_sum(mf, gid, B).clamp(min=1.0)))    # (mask, per-graph n)
        out = []
        for S in states:
            out.append(_scatter_sum(S, gid, B) / cnt_all.to(S.dtype))          # mean over KEPT nodes
            if parts is not None:
                for mf, cnt in parts:
                    out.append(_scatter_sum(S * mf.to(S.dtype), gid, B) / cnt.to(S.dtype))
            out += [S[lh], S[lt]]
        # Block order is fixed: per-layer blocks | shared-targets | solo_A | solo_B.
        # The solo pair MUST stay last -- AdditiveDecoder slices it off the tail.
        if self.target_feat:
            out.append(self._shared_targets(tgt, heads, tails, dev).to(states[-1].dtype))
        if self.solo_head:
            out += [sa, sb]                       # AdditiveDecoder reads the last 2*hidden dims
        aux = None
        if return_attr:
            # in-degree inside the sampled subgraph. The necessity test needs it to build a
            # DEGREE-MATCHED random control: without matching, "deleting the top-attention node
            # hurt" is confounded with "deleting a hub hurt", and every attention map would pass.
            _deg = _scatter_sum(torch.ones(dst.numel(), 1, device=dev), dst, N).squeeze(1) \
                if dst.numel() else torch.zeros(N, device=dev)
            aux = {"node_attr": node_attr, "global_nodes": gnodes, "graph_id": gid,
                   "local_head": lh, "local_tail": lt, "sizes": sizes,
                   "d_head": dh, "d_tail": dt, "degree": _deg}
        return EncoderOutput(pair_repr=torch.cat(out, dim=-1), aux=aux)


@register_encoder("knowddi")
class KnowDDIEncoder(Encoder):
    def __init__(self, config, num_nodes, num_relations, node_feat_dim, *,
                 all_rel_prop=None, **kwargs):
        super().__init__(config, num_nodes, num_relations, node_feat_dim, **kwargs)
        self.hidden = int(config.hidden); self.L = int(config.n_layers)
        self.R = int(all_rel_prop or num_relations)
        self.resemble_id = self.R                          # 'resemble' candidate relation = all_rel_prop
        self.T = int(getattr(config, "knowddi_gsl_layers", 2))
        self.lamda = float(getattr(config, "knowddi_lambda", 0.7))
        self.threshold = float(getattr(config, "knowddi_threshold", 1.0))
        self.threshold_mode = str(getattr(config, "knowddi_threshold_mode", "relative"))
        if self.threshold_mode not in ("relative", "absolute"):
            raise ValueError(f"knowddi_threshold_mode must be 'relative' or 'absolute', got {self.threshold_mode!r}")
        self._gsl_collapse_warned = False   # one-shot guard: GSL pruning everything = inert module
        self.fanout = int(config.baseline_subgraph_fanout) if config.baseline_subgraph_fanout is not None else 10
        self.max_nodes = int(config.baseline_subgraph_max_nodes) if config.baseline_subgraph_max_nodes is not None else 48
        self._pass_cache = None                            # memoized pair-independent global pass (per step)
        # global GraphSAGE
        self.node_emb = nn.Embedding(num_nodes, self.hidden)
        self.feat_proj = nn.Linear(node_feat_dim, self.hidden)
        self.rel_weight = nn.Parameter(torch.randn(self.R, self.hidden) * 0.1)
        self.W_c = nn.ModuleList([nn.Linear(2 * self.hidden, self.hidden) for _ in range(self.L)])
        # GSL (tables sized resemble_id+1 to hold the resemble relation)
        self.rel_emb = nn.Embedding(self.resemble_id + 1, self.hidden)
        self.gsl_mlp = nn.ModuleList([
            nn.Sequential(nn.Linear(2 * self.hidden, 16), nn.ReLU(), nn.Linear(16, 1))
            for _ in range(self.T)])
        self.gsl_lin = nn.ModuleList([nn.Linear(self.hidden, self.hidden) for _ in range(self.T)])
        self.act = nn.ReLU()
        nn.init.normal_(self.node_emb.weight, std=0.1)

    @property
    def out_dim(self) -> int:
        return 3 * (1 + self.L + self.T) * self.hidden

    def _global_pass(self, kg, node_feat):
        """Pair-independent relational GraphSAGE over the WHOLE KG -> per-node JK stack."""
        dev = self.node_emb.weight.device
        N = int(kg.num_nodes)
        H = self.node_emb(torch.arange(N, device=dev))
        if node_feat is not None:
            H = H + self.feat_proj(node_feat.to(dev))
        src = kg.edge_src.to(dev); dst = kg.edge_dst.to(dev); rel = kg.edge_rel.to(dev)
        deg = _scatter_sum(torch.ones(src.shape[0], device=dev), dst, N).clamp(min=1).unsqueeze(-1)
        states = [H]
        rin = self.rel_weight.unsqueeze(0)                              # [1,R,d]

        def _layer(l, H):
            agg = generalized_rspmm(src, dst, rel, rin, H.unsqueeze(1)).squeeze(1) / deg
            return self.act(self.W_c[l](torch.cat([agg, H], dim=-1)))   # GraphSAGE concat

        # OPTIONAL gradient checkpointing (audit-r7). This pass runs over the WHOLE KG, and
        # generalized_rspmm is called with H.unsqueeze(1) -> B=1, which its chunker cannot subdivide
        # (it splits only the batch axis). So each layer materializes msg[E,1,d] and RETAINS it for
        # backward: at the full support graph (E = 23,039,164 directed) with h=128 that is 11.8 GB per
        # layer, x L=4 = 47.2 GB from this pass alone -- an instant OOM on a 40 GB A100. Checkpointing
        # keeps one layer's activations instead of L and recomputes in backward (~4x less memory here,
        # ~1.3x more compute), which lets Pipeline B run at MATCHED h=128/L=4 on the full support graph
        # instead of paying for fairness with reduced capacity or a dropped edge file.
        # Was previously unreachable: --grad-checkpoint is read only by EmerGNNEncoder, so it was a
        # silent no-op for exactly the model whose memory it needed to bound.
        use_ckpt = bool(getattr(self.config.train, "grad_checkpoint", False)) and torch.is_grad_enabled()
        if use_ckpt:
            from torch.utils.checkpoint import checkpoint
        for l in range(self.L):
            H = (checkpoint(_layer, l, H, use_reentrant=False, preserve_rng_state=False)
                 if use_ckpt else _layer(l, H))
            states.append(H)
        return torch.stack(states, dim=1)                              # [N, 1+L, d]

    def _gsl_one(self, ls, global_stack):
        dev = self.node_emb.weight.device
        sub = ls.kg; n_S = int(sub.num_nodes)
        gnodes = ls.global_nodes.to(dev)
        node_stack = [global_stack[gnodes][:, i] for i in range(global_stack.shape[1])]  # list of [n_S,d]
        H = node_stack[-1]
        lh = int(ls.local_heads[0]); lt = int(ls.local_tails[0])
        # candidate edges: KnowDDI's GSL learns weights over the FULL set of node pairs
        # in the subgraph (build_full_connect_graph: every ordered (u,v) incl. self-loops),
        # original edges overwriting their type; each ordered pair appears once.
        lsrc = sub.edge_src.to(dev); ldst = sub.edge_dst.to(dev); ltype = sub.edge_rel.to(dev)
        # GSL full-connect materializes O(n_S^2) candidate edges PER PAIR; n_S is capped by
        # baseline_subgraph_max_nodes so this is bounded at smoke/medium, but fail LOUD rather than
        # OOM-silently if that cap is ever raised too high.
        assert n_S * n_S <= 200_000, (
            f"KnowDDI GSL full-connect = {n_S * n_S} candidate edges/pair (n_S={n_S}); "
            f"lower baseline_subgraph_max_nodes (currently {self.max_nodes}) or restrict candidates to top-k.")
        idx = torch.arange(n_S, device=dev)
        cs = idx.repeat_interleave(n_S); cd = idx.repeat(n_S)            # all N*N ordered pairs
        orig_key = lsrc * n_S + ldst                                     # dedup vs original edges
        mask = ~torch.isin(cs * n_S + cd, orig_key)
        cs, cd = cs[mask], cd[mask]
        ctype = torch.full((cs.numel(),), self.resemble_id, dtype=torch.long, device=dev)
        e_src = torch.cat([lsrc, cs]); e_dst = torch.cat([ldst, cd]); e_type = torch.cat([ltype, ctype])
        is_orig = torch.cat([torch.ones(lsrc.numel(), device=dev),
                             torch.zeros(cs.numel(), device=dev)]).bool()
        for t in range(self.T):
            if e_src.numel() == 0:
                H = self.act(self.gsl_lin[t](H)); node_stack.append(H); continue
            h_uv = torch.exp(-(H[e_src] - H[e_dst]).abs())             # [E,d]
            s = self.gsl_mlp[t](torch.cat([h_uv, self.rel_emb(e_type)], dim=1)).squeeze(-1)  # [E]
            w = torch.where(is_orig, (1 - self.lamda) * s + self.lamda, s)
            w = _scatter_softmax(w, e_dst, n_S)
            # Sparsification cutoff. The softmax above normalizes over the FULL-CONNECT candidate set,
            # so weights live at the scale 1/n_S; an ABSOLUTE cutoff is therefore only meaningful for a
            # fixed n_S and silently prunes 100% of edges once n_S > 1/threshold (audit-r7: the shipped
            # 0.05 with n_S=48 killed every edge and made the whole GSL stack a constant relu(bias)).
            # 'relative' expresses the cutoff as a MULTIPLE of the uniform weight, which is scale-free.
            thr = (self.threshold / max(n_S, 1)) if self.threshold_mode == "relative" else self.threshold
            keep = w > thr
            if not self._gsl_collapse_warned and not bool(keep.any()):
                self._gsl_collapse_warned = True
                warnings.warn(
                    f"[KnowDDI GSL COLLAPSE] threshold={self.threshold} mode={self.threshold_mode} "
                    f"(effective cutoff {thr:.3g}) pruned ALL {w.numel()} candidate edges at n_S={n_S}; "
                    f"max weight was {float(w.max()):.3g}. Every GSL layer degenerates to relu(bias) -> "
                    f"constant node states, zero gradient to the GSL parameters, and KnowDDI reduces to a "
                    f"two-tower model with no interaction module. Lower knowddi_threshold.",
                    RuntimeWarning, stacklevel=2)
            w = torch.where(keep, w, torch.zeros_like(w))
            # renormalize surviving weights so each destination's incoming weights sum to 1 (convex
            # combination). Without this the aggregated message magnitude depends on HOW MANY edges
            # cleared the threshold rather than being a proper weighted mean -> inconsistent scaling
            # across nodes feeding the readout. (dst with all-zero survivors stays 0: 0/eps = 0.)
            w = w / _scatter_sum(w, e_dst, n_S)[e_dst].clamp_min(1e-12)
            msg = H[e_src] * w.unsqueeze(-1)
            H = self.act(self.gsl_lin[t](_scatter_sum(msg, e_dst, n_S)))
            node_stack.append(H)
        full = torch.cat(node_stack, dim=-1)                          # [n_S, (1+L+T)*d]
        return torch.cat([full.mean(0), full[lh], full[lt]], dim=0)   # [3*(1+L+T)*d]

    def reset_pass_cache(self) -> None:
        """Invalidate the memoized global pass. The trainer calls this at the START of each optimizer
        step so the pair-independent pass is recomputed when params change; within a step the K+2
        interaction-objective encode_pairs calls then share ONE pass (peak memory K+2->1, plus a speedup)."""
        self._pass_cache = None

    def encode_pairs(self, graph, heads, tails, node_feat=None) -> EncoderOutput:
        kg = _as_prop_kg(graph)
        dev = self.node_emb.weight.device
        heads = heads.to(dev).long(); tails = tails.to(dev).long()
        # Memoized PAIR-INDEPENDENT global pass. Behavior-identical: a pure fn of kg+node_feat+params, so
        # sharing ONE autograd node across the step's K+2 calls gives the same forward values and, by
        # gradient linearity, the same grads. Reused only WITHIN a step (self.training AND not reset);
        # eval (self.training=False) always recomputes fresh, so it never touches a stale/freed graph.
        _key = (id(kg), id(node_feat))
        if self.training and self._pass_cache is not None and self._pass_cache[0] == _key:
            global_stack = self._pass_cache[1]
        else:
            global_stack = self._global_pass(kg, node_feat)           # [N,1+L,d]
            if self.training:
                self._pass_cache = (_key, global_stack)
        reps = []
        for b in range(heads.shape[0]):
            ls = extract_batch_subgraph(kg, heads[b].view(1), tails[b].view(1), self.L,
                                        fanout_cap=self.fanout, max_nodes=self.max_nodes)
            reps.append(self._gsl_one(ls, global_stack))
        return EncoderOutput(pair_repr=torch.stack(reps, dim=0))


def _selftest() -> None:
    from .config import PipelineConfig, N_ADE_AXES
    from .stage0_data import load_stage0
    from .stage1_split import make_splitter
    from .propagation_kg import make_split_kgs, rel_layout
    from .registry import ENCODER_REGISTRY, DECODER_REGISTRY, autoload, build_featurizer
    import numpy as np
    autoload()
    cfg = PipelineConfig.smoke_config(split_kind="s1")
    bundle = load_stage0(cfg)
    rng = np.random.default_rng(0)
    split = make_splitter(cfg).split(bundle.labels.pairs.numpy(), bundle.drug_dates, rng)
    train_kg, *_ = make_split_kgs(bundle.graph, bundle.labels, split, "S1", rng)
    arp = rel_layout(bundle.graph.relation_vocab.num_base)["all_rel_prop"]
    nf, _ = build_featurizer(cfg)(bundle.graph)
    P = bundle.labels.pairs
    h = P[split.train_idx[:5], 0]; t = P[split.train_idx[:5], 1]
    for name in ("sumgnn", "knowddi"):
        enc = ENCODER_REGISTRY[name](cfg, num_nodes=bundle.graph.num_nodes,
                                     num_relations=bundle.graph.num_relations,
                                     node_feat_dim=cfg.emb_dim, num_drugs=bundle.graph.num_drugs,
                                     all_rel_prop=arp)
        enc.eval()
        out = enc.encode_pairs(train_kg, h, t, nf)
        assert out.pair_repr.shape == (5, enc.out_dim), (name, out.pair_repr.shape)
        assert torch.isfinite(out.pair_repr).all(), name
        dec = DECODER_REGISTRY["bilinear"](cfg, enc.out_dim)
        assert dec(out.pair_repr).shape == (5, N_ADE_AXES)
        # distinct pairs -> distinct reps
        o1 = enc.encode_pairs(train_kg, h[:1], t[:1], nf).pair_repr
        o2 = enc.encode_pairs(train_kg, h[1:2], t[1:2], nf).pair_repr
        assert not torch.allclose(o1, o2), f"{name} degenerate"
        # gradients flow
        enc.train()
        loss = enc.encode_pairs(train_kg, h[:2], t[:2], nf).pair_repr.sum()
        loss.backward()
        print(f"  [{name}] OK out_dim={enc.out_dim}, finite, distinct, grad")
    print("[baselines_subgraph] OK sumgnn + knowddi (per-pair subgraph) -> [B,34]")


if __name__ == "__main__":
    _selftest()
