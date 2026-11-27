"""
stage2_encoder.py — pluggable encoders. FAITHFUL EmerGNN + baselines (GCN/DistMult/RGCN).

EmerGNNEncoder reproduces LARS-research/EmerGNN models.py enc_ht EXACTLY (pure torch):
  - boundary init = head ENTITY embedding seeded at the head node (others 0);
  - per-layer query-conditioned per-relation attention
        rw = sigmoid(attn_relation[l](relu(relation_linear[l]([head_emb;tail_emb]))))  # [B, all_rel_prop]
        relation_input = rw.unsqueeze(2) * rel_kg[l].weight                             # [B, all_rel_prop, n_dim]
  - propagation via generalized_rspmm; layer update H = act(linear[l](rspmm(...)))  — NO self-transform
    (node self-information flows ONLY through the idd self-loops the PropagationKG always provides);
  - bidirectional: head->* read at tail, tail->* read at head;
  - readout E-mode cat([head_emb, head_hid, tail_hid, tail_emb]) out_dim=4*n_dim;
            M-mode cat([head_hid, tail_hid]) out_dim=2*n_dim;
  - all_rel_prop is READ from the PropagationKG (single source of truth), never recomputed.

Faithfulness vs GT: drug-only entity table (non-drug nodes seed 0); xavier only on
requires_grad params; query-conditioned attention identical. M-mode substitutes our
node_feat (ChemBERTa/offline_hash) for GT's frozen Morgan matrix (documented deviation).
"""
from __future__ import annotations

from typing import Any, Optional

import torch
import torch.nn as nn

from .interfaces import Encoder, EncoderOutput
from .registry import register_encoder
from .propagation_kg import (generalized_rspmm, lift_support_to_prop, rel_layout,
                             extract_batch_subgraph)

# ONE fixed realization of the subgraph sample for every non-training pass (eval / serve /
# discovery), the same discipline as stage1_split.EVAL_NEG_SEED: a model-vs-model or
# epoch-vs-epoch difference must be a difference in the MODEL, not in which neighbours the
# sampler happened to draw. Training resamples every step (see set_sample_seed).
SUBGRAPH_EVAL_SEED = 20260803


def _as_prop_kg(graph):
    """Accept a PropagationKG directly, or lift a stage0 GraphData to a DDI-fact-free
    PropagationKG (with idd loops + biomed inverses so flow does not collapse)."""
    if hasattr(graph, "all_rel_prop") and hasattr(graph, "idd_rel"):
        return graph
    if hasattr(graph, "relation_vocab"):              # stage0 GraphData
        return lift_support_to_prop(graph)
    raise TypeError("EmerGNNEncoder needs a PropagationKG or a stage0 GraphData "
                    "(SupportGraph lacks relation_vocab to derive the prop layout)")


def _scatter_sum(msg, index, n):
    out = msg.new_zeros((n,) + tuple(msg.shape[1:]))
    out.index_add_(0, index, msg)
    return out


@register_encoder("emergnn")
class EmerGNNEncoder(Encoder):
    def __init__(self, config: Any, num_nodes: int, num_relations: int,
                 node_feat_dim: int, *, num_drugs: int, all_rel_prop: int,
                 feat_mode: str = "E", n_axes: int = 34, **kwargs: Any) -> None:
        super().__init__(config, num_nodes, num_relations, node_feat_dim, **kwargs)
        self.n_dim = int(config.hidden)
        self.L = int(config.n_layers)
        self.num_drugs = int(num_drugs)
        self.all_rel_prop = int(all_rel_prop)
        self.feat_mode = feat_mode.upper()
        self.mem_budget_mb = int(getattr(config.train, "chunk_mem_budget_mb", 256))
        if self.feat_mode == "E":
            self.ent_kg = nn.Embedding(self.num_drugs, self.n_dim)   # DRUG-ONLY table
            self.Went = None
        else:                                                        # 'M': project node_feat
            self.ent_kg = None
            self.Went = nn.Linear(node_feat_dim, self.n_dim)
        # ---- M-mode seed readout (measured 2026-08-09) ---------------------------------
        # In 'M' the seed IS the molecule: head_emb = Went(chemberta[h]). The original readout
        # kept the seeds only in 'E' (where they are a learned entity table) and dropped them in
        # 'M', so the ONLY route from molecular structure to the decoder was survival through L
        # layers of propagation over a deliberately sparsified graph -- no skip path at all.
        # All four baselines do the opposite: sumgnn/knowddi put states[0] (the seed) in the JK
        # readout, dsnddi carries in_proj through a residual, ssiddi's readout IS the projected
        # feature. Measured consequence on random: a 1-hidden-layer MLP on the same ChemBERTa
        # features and NO graph reaches val AUPR 0.8284 (6 epochs, still climbing) while the full
        # pipeline stalls at 0.8694 and SSI-DDI converges to 0.9555.
        # Enabling this restores the skip, so it REMOVES an asymmetry that applied only to us.
        # Default False keeps every existing checkpoint and result bit-identical.
        self.m_seed_readout = bool(getattr(config, "m_seed_readout", False))
        self.coattn_S = int(getattr(config, "m_coattn_heads", 0) or 0)
        self.coattn = self.coattn_proj = None
        if self.coattn_S > 0:
            if self.feat_mode != "M":
                raise ValueError("m_coattn_heads is an M-mode seed feature; feat_mode is "
                                 f"{self.feat_mode!r}")
            if self.n_dim % self.coattn_S:
                raise ValueError(f"hidden={self.n_dim} not divisible by m_coattn_heads="
                                 f"{self.coattn_S}")
            d_sub = self.n_dim // self.coattn_S
            if d_sub % 2:
                raise ValueError(f"substructure width {d_sub} must be even (co-attention uses d/2)")
            from .baselines_struct import CoAttentionLayer   # local: identical formulation to SSI-DDI
            self.coattn = CoAttentionLayer(d_sub)
            self.coattn_proj = nn.Linear(self.coattn_S * self.coattn_S, self.n_dim)
        # ---- HYBRID ENTITY EMBEDDING (see config.hybrid_entity) --------------------------
        # Drug-only table, like E mode's ent_kg. Two properties do the work:
        #   zero init  -> adding it changes nothing at step 0, so hybrid-on and hybrid-off start
        #                 from the SAME model and any difference is learned, not initialisation;
        #   seen mask  -> a drug outside the split's train set contributes 0. Its row also never
        #                 receives a gradient (and Adam's L2 on a zero param is zero), so the row
        #                 would stay zero anyway; the mask makes the guarantee explicit and holds
        #                 even if someone changes the initialiser later.
        self.jk_readout = bool(getattr(config, "jk_readout", False))
        # width of ONE direction's propagation output: all L layers under JK, else just the last.
        self._hid_width = (self.L * self.n_dim) if self.jk_readout else self.n_dim
        self.hybrid_entity = bool(getattr(config, "hybrid_entity", False))
        self.ent_hybrid = None
        if self.hybrid_entity:
            if self.feat_mode != "M":
                raise ValueError("hybrid_entity is an M-mode feature; feat_mode is "
                                 f"{self.feat_mode!r} (E mode already has ent_kg)")
            self.ent_hybrid = nn.Embedding(self.num_drugs, self.n_dim)
            nn.init.zeros_(self.ent_hybrid.weight)   # re-applied after the xavier sweep below
            seen = torch.zeros(self.num_drugs)
            td = kwargs.get("train_drugs", None)
            if td is None:
                raise ValueError(
                    "hybrid_entity needs train_drugs (the split's seen set) to build the mask. "
                    "Pass it through build_encoder(..., train_drugs=split.train_drugs).")
            ti = torch.as_tensor(sorted(int(d) for d in td), dtype=torch.long)
            ti = ti[ti < self.num_drugs]
            seen[ti] = 1.0
            self.register_buffer("seen_mask", seen.unsqueeze(-1))   # [num_drugs, 1]
        # ---- DRNL: double-radius node labelling (see config.drnl) ------------------------
        # Applied as a MULTIPLICATIVE gate on the node state before each propagation layer, NOT as
        # an additive layer-0 feature the way SumGNN does it. That choice is forced by this
        # encoder's semantics: H starts at ZERO everywhere except the seed, and the whole model --
        # including stage7's beam-search path recovery -- reads that as "flow outward from the
        # seed". Adding a positional vector to every node would make every node emit messages from
        # step 0 and destroy that reading. A gate multiplies, so an unreached node (H=0) still
        # emits nothing, and the flow semantics survive untouched.
        #
        # One shared table, not one per layer: the label is a property of where a node SITS
        # relative to the two endpoints, which does not change with depth. Per-layer tables are the
        # obvious extension if this arm wins.
        #
        # Zero init -> sigmoid(0)=0.5 -> gate = 2*0.5 = 1.0 EXACTLY, so drnl-on and drnl-off are
        # bit-identical at step 0 and any difference is learned. The 2*sigmoid range (0,2) lets the
        # gate both damp and amplify (up to 2x) while staying bounded -- an unbounded scale is how
        # v3 diverged, and this table multiplies every message in the model.
        self.drnl = bool(getattr(config, "drnl", False))
        self.drnl_tab = None
        if self.drnl:
            self._drnl_n = self.L + 2                      # buckets 0..L, plus "unreachable/>L"
            self.drnl_tab = nn.Embedding(self._drnl_n * self._drnl_n, 1)
            nn.init.zeros_(self.drnl_tab.weight)           # re-applied after the xavier sweep
        self.rel_kg = nn.ModuleList(
            [nn.Embedding(self.all_rel_prop, self.n_dim) for _ in range(self.L)])
        # ---- E1: AXIS-CONDITIONED QUERY -------------------------------------------------
        # Faithful EmerGNN's query is [emb_head ; emb_tail], so the per-layer relation attention
        # -- and hence the whole propagation -- knows WHICH TWO DRUGS but not WHICH ADE is being
        # asked about. Prediction tolerates that (the decoder keeps one weight row per axis), but
        # the EXPLANATION cannot: stage7's beam search scores paths with these same relation
        # weights and never touches the decoder, so `top_path` is byte-identical across all 34
        # axes of a pair. Appending a learned axis embedding makes the flow, and therefore the
        # recovered path, axis-specific. axis_conditioned=False reproduces faithful EmerGNN
        # exactly (same parameter shapes, same values) -- this is an opt-in.
        self.axis_conditioned = bool(getattr(config, "axis_conditioned", False))
        self.n_axes = int(n_axes)
        q_dim = 2 * self.n_dim
        if self.axis_conditioned:
            self.axis_emb = nn.Embedding(self.n_axes, self.n_dim)
            q_dim = 3 * self.n_dim
        else:
            self.axis_emb = None
        self.relation_linear = nn.ModuleList(
            [nn.Linear(q_dim, 5) for _ in range(self.L)])
        self.attn_relation = nn.ModuleList(
            [nn.Linear(5, self.all_rel_prop) for _ in range(self.L)])
        self.linear = nn.ModuleList(
            [nn.Linear(self.n_dim, self.n_dim) for _ in range(self.L)])
        self.act = nn.ReLU()
        # subgraph extraction (scales to the full KG); off by default (full-graph path)
        self.use_subgraph = bool(getattr(config.train, "subgraph_extract", False))
        self.subgraph_fanout = getattr(config.train, "subgraph_fanout", None)
        self.subgraph_max_nodes = getattr(config.train, "subgraph_max_nodes", None)
        self.subgraph_min_nodes = int(getattr(config.train, "subgraph_min_nodes", 5000))
        # PER-PAIR node budget (audit-r7). subgraph_max_nodes caps the BATCH UNION, so the actual
        # receptive field a pair gets is max_nodes/B -- it silently shrinks as the batch grows.
        # Measured on the real graph (max_nodes=1200, fanout=30, L=4): 300 nodes/pair at the training
        # batch of 4, but 4.7 at eval's old batch 256 and 2.3 at discovery's old batch 512, where the
        # 5-node convergence motif L=4 exists for cannot even fit. Pinning every stage to the training
        # batch fixes the regime but makes discovery ~128x slower.
        # Instead, hold NODES-PER-PAIR invariant and let max_nodes scale with the batch. At the
        # training batch this is bit-identical to the old behaviour (1200/4 * 4 = 1200); at any other
        # batch it reproduces the TRAINING receptive field instead of a shrunken one, so batch size
        # becomes a pure throughput knob. Both inputs are in checkpoint.BEHAVIOR_FIELDS, so a run that
        # changes either cannot silently resume.
        _bq = int(getattr(config.train, "batch_queries", 0) or 0)
        self.nodes_per_pair = (float(self.subgraph_max_nodes) / _bq
                               if (self.subgraph_max_nodes and _bq > 0) else None)
        # per-node in-degree cap for the unnormalized SUM aggregation (index_add_). 0 = OFF
        # (exact training/eval behavior). Set > 0 ONLY when scoring on a DENSE KG (e.g. the
        # discovery serve KG with all known DDIs as facts): a high-degree node otherwise blows
        # up |H| by orders of magnitude over L layers -> logits ±1e6 -> sigmoid saturates to
        # 0/0.5/1. A no-op wherever every node already has <= cap in-edges (the trained regime).
        self.max_in_degree = int(getattr(config.train, "serve_max_in_degree", 0))
        # MEAN aggregation (degree-normalized) instead of SUM — density-robust, no explosion.
        # OFF by default (faithful SUM); ON for the mechanism-first model.
        self.deg_norm = bool(getattr(config.train, "aggr_deg_norm", False))
        # gradient checkpointing: recompute each propagation layer in backward instead of retaining
        # its [E_S,b,d] activations -> ~L× less activation memory for ~30% more compute. Numerically
        # identical to non-checkpointed (no dropout/RNG inside the layer). Applied only while training.
        self.grad_checkpoint = bool(getattr(config.train, "grad_checkpoint", False))
        # Base seed for the fanout/max_nodes sampler. The trainer bumps it EVERY optimizer step;
        # eval/serve ignore it and use SUBGRAPH_EVAL_SEED. See set_sample_seed for why.
        self.sample_seed = 0
        self._init_weight()

    def _init_weight(self) -> None:
        for p in self.parameters():
            if p.data.ndim > 1 and p.requires_grad:
                nn.init.xavier_uniform_(p.data)
        # MUST come AFTER the xavier sweep above: ent_hybrid.weight is 2-D and requires_grad, so
        # the sweep would have re-initialised it to xavier and silently destroyed the whole point
        # of the zero start (hybrid-on would then differ from hybrid-off at step 0, and an unseen
        # drug's row would hold noise instead of nothing). Re-zero here, last.
        if self.ent_hybrid is not None:
            nn.init.zeros_(self.ent_hybrid.weight)
        # Same trap: drnl_tab.weight is 2-D, so the sweep above xavier-initialises it and the gate
        # would start at a random value instead of exactly 1.0 -- drnl-on would then differ from
        # drnl-off at step 0 and the ablation would not be measuring DRNL alone.
        if self.drnl_tab is not None:
            nn.init.zeros_(self.drnl_tab.weight)

    @property
    def out_dim(self) -> int:
        # [seed_h?] + head_hid + tail_hid + [seed_t?] (+ co-attention block). head_hid/tail_hid are
        # L blocks wide under JK and one block otherwise, so this stays a whole multiple of hidden
        # and TransformerReadout's tokens remain block-aligned in every combination.
        wide = (self.feat_mode == "E") or self.m_seed_readout
        d = (2 * self.n_dim if wide else 0) + 2 * self._hid_width
        return d + (self.n_dim if self.coattn is not None else 0)

    def _query(self, head_emb: torch.Tensor, tail_emb: torch.Tensor,
               axes: Optional[torch.Tensor]) -> torch.Tensor:
        """The vector the per-layer relation attention is conditioned on.

        axis_conditioned=False -> [emb_head ; emb_tail]                      (faithful EmerGNN)
        axis_conditioned=True  -> [emb_head ; emb_tail ; emb_axis]           (E1)

        `axes` is REQUIRED when axis_conditioned: silently falling back to a zero vector would
        make training and explanation disagree about what the model was asked, which is exactly
        the bug E1 exists to remove."""
        if not self.axis_conditioned:
            return torch.cat([head_emb, tail_emb], dim=-1)
        assert axes is not None, (
            "axis_conditioned encoder called without `axes`; pass the ADE axis index per row "
            "(the whole point of E1 is that the flow depends on which ADE is being asked)")
        ax = axes.to(head_emb.device).long().view(-1)
        assert int(ax.max()) < self.n_axes and int(ax.min()) >= 0, "axis index out of range"
        return torch.cat([head_emb, tail_emb, self.axis_emb(ax)], dim=-1)

    def _seed_embed(self, idx: torch.Tensor, node_feat: Optional[torch.Tensor]) -> torch.Tensor:
        if self.feat_mode == "E":
            return self.ent_kg(idx)
        assert node_feat is not None, "M-mode requires node_feat"
        h = self.Went(node_feat[idx])
        if self.ent_hybrid is not None:
            # idx here is always a DRUG index (encode_pairs passes heads/tails), but assert it:
            # a non-drug index would silently read the wrong row rather than fail.
            assert int(idx.max()) < self.num_drugs, (
                f"hybrid_entity got node index {int(idx.max())} >= num_drugs {self.num_drugs}")
            h = h + self.ent_hybrid(idx) * self.seen_mask[idx]
        return h

    def _auto_chunk(self, n_edges: int, B: int) -> int:
        if n_edges == 0:
            return B
        per_col = n_edges * self.n_dim * 4               # bytes of msg per batch column
        budget = self.mem_budget_mb * (1 << 20)
        return max(1, min(B, budget // max(1, per_col)))

    def _bfs_hops(self, src, dst, N, b, roots, dev):
        """Per-query hop distance from `roots`, on the UNDIRECTED view of this (sub)graph.
        -> [N, b] long, where L+1 means "unreachable within L hops".

        Batched over queries: one scatter_reduce(amin) per hop instead of b separate BFS walks.
        Chunked over the query dimension because each relaxation materialises a [2*E, chunk] long
        tensor -- on the FULL graph (3.37M edges) an unchunked b=16 would allocate ~860 MB for a
        buffer that is discarded immediately.

        Undirected on purpose: the KG stores forward+inverse edges, and "how many hops apart are
        these two drugs" is a symmetric question regardless of which direction messages flow.
        """
        INF = self.L + 1
        d = torch.full((N, b), INF, dtype=torch.long, device=dev)
        d[roots, torch.arange(b, device=dev)] = 0
        E2 = 2 * int(src.numel())
        if E2 == 0:
            return d
        a_from = torch.cat([src, dst]); a_to = torch.cat([dst, src])
        # two [E2, cb] int64 buffers live at once (cand + the materialised index), so budget for 2
        cb = max(1, min(b, (32 << 20) // max(1, E2 * 8)))
        for s in range(0, b, cb):
            e = min(s + cb, b)
            dc = d[:, s:e].contiguous()
            idx = a_to.unsqueeze(1).expand(-1, e - s).contiguous()
            for _ in range(self.L):
                cand = (dc[a_from] + 1).clamp(max=INF)
                dc = dc.scatter_reduce(0, idx, cand, reduce="amin", include_self=True)
            d[:, s:e] = dc
        return d

    def _propagate(self, kg, ht_embed, seeds, targets, seed_embed, chunk):
        dev = seed_embed.device
        seeds = seeds.to(dev); targets = targets.to(dev)   # local subgraph ids may be CPU
        N, b = kg.num_nodes, int(seeds.shape[0])
        src, dst, rel = kg.edge_src.to(dev), kg.edge_dst.to(dev), kg.edge_rel.to(dev)
        if self.max_in_degree > 0 and dst.numel() > 0:
            # keep at most `max_in_degree` in-edges per destination (deterministic, order-
            # preserving) so the SUM aggregation stays bounded on dense KGs. No-op when all
            # in-degrees already <= cap, so it never perturbs the trained/eval regime.
            order = torch.argsort(dst, stable=True)
            _, counts = torch.unique_consecutive(dst[order], return_counts=True)
            starts = torch.repeat_interleave(torch.cumsum(counts, 0) - counts, counts)
            within = torch.arange(dst.numel(), device=dev) - starts
            keep = torch.zeros(dst.numel(), dtype=torch.bool, device=dev)
            keep[order] = within < self.max_in_degree
            # NEVER drop idd self-loops: node self-information flows ONLY through them (no self-transform
            # in the layer update), so a hub whose biomedical in-edges fill the cap must still keep its
            # self-loop or its self-channel is silently zeroed. idd is one loop per node -> negligible cost.
            keep = keep | (rel == kg.idd_rel)
            src, dst, rel = src[keep], dst[keep], rel[keep]
        # dtype must match seed_embed for the scatter below. Under amp, seed_embed (Embedding/Went
        # output) stays fp32 -> layer-0 H is fp32; only intermediate H (linear/act, layers >=1) is bf16.
        H = torch.zeros(N, b, self.n_dim, device=dev, dtype=seed_embed.dtype)
        H[seeds, torch.arange(b, device=dev)] = seed_embed
        # DRNL gate, [N, b, 1]. The hop distances are discrete and carry no gradient, so the BFS
        # runs under no_grad; only the table lookup is differentiable. Labels are (d_from_seed,
        # d_from_target) -- the SAME semantics in both propagation directions, since head->tail is
        # called with (seeds=heads, targets=tails) and tail->head with the two swapped, so the pair
        # always reads "distance from where this flow started, distance from where it is going".
        drnl_g = None
        if self.drnl_tab is not None:
            with torch.no_grad():
                d_s = self._bfs_hops(src, dst, N, b, seeds, dev)
                d_t = self._bfs_hops(src, dst, N, b, targets, dev)
                lab = d_s * self._drnl_n + d_t            # max = (L+1)*(L+2)+(L+1) = table_size-1
            drnl_g = (2.0 * torch.sigmoid(self.drnl_tab(lab))).to(H.dtype)
        use_ckpt = self.grad_checkpoint and torch.is_grad_enabled()
        if use_ckpt:
            from torch.utils.checkpoint import checkpoint
        jk_out = []
        for l in range(self.L):
            def _layer(H_in, _l=l):                               # one propagation layer (bind l)
                rw = torch.sigmoid(self.attn_relation[_l](self.act(self.relation_linear[_l](ht_embed))))
                rin = rw.unsqueeze(2) * self.rel_kg[_l].weight    # [b, R, n_dim]
                # Scaling H_in by the per-node gate scales exactly the messages that node EMITS
                # (generalized_rspmm gathers H_in[src]), which is the per-edge gate we want without
                # touching the fused kernel. H_in[v]==0 for an unreached node stays 0, so the
                # seed-outward flow semantics are preserved.
                H_use = H_in if drnl_g is None else H_in * drnl_g
                Hs = generalized_rspmm(src, dst, rel, rin, H_use, chunk=chunk, deg_norm=self.deg_norm)
                return self.act(self.linear[_l](Hs))              # NO self-transform (faithful)
            # checkpoint recomputes _layer in backward (frees [E_S,b,d] activations); the direct call
            # is bit-identical, so the non-checkpoint path is unchanged. preserve_rng_state=False: _layer
            # has no stochastic op (subgraph sampling happens OUTSIDE, in _run_subgraph), so skipping the
            # per-layer RNG save/restore is safe and avoids pure overhead.
            H = (checkpoint(_layer, H, use_reentrant=False, preserve_rng_state=False)
                 if use_ckpt else _layer(H))
            if self.jk_readout:
                # Read this layer AT THE TARGET NODE and keep it. Only [b, n_dim] is retained per
                # layer -- the full [N, b, n_dim] state is still freed (or recomputed under
                # checkpointing) exactly as before, so JK adds no activation-memory pressure.
                jk_out.append(H[targets, torch.arange(b, device=dev)])
        if self.jk_readout:
            return torch.cat(jk_out, dim=-1)                  # [b, L*n_dim]
        return H[targets, torch.arange(b, device=dev)]

    def set_sample_seed(self, value: int) -> None:
        """Set the base seed of the subgraph sampler for the NEXT training pass.

        WHY THIS EXISTS (measured bug). _run_subgraph used to pass `seed=s`, the segment offset,
        which is 0 for every batch that does not subdivide -- i.e. the SAME generator state for
        every batch of every epoch. The fanout sampler draws `torch.rand(len(f_hi), M)` and a
        frontier node at row i of f_hi therefore always got row i of the SAME random matrix, i.e.
        the same FRACTIONAL offsets into its (fixed-order) neighbour list. Measured on the real
        graph: drug 4675 (undirected degree 608) drew the IDENTICAL 30 neighbours in all 20
        differently-composed batches tested, while a different seed changed 26 of the 30.

        So the "sampled" receptive field was not a stochastic estimator of the neighbourhood at
        all -- it was one frozen 5% slice per hub, chosen by node-id rank within the batch. That
        is the same node-id-correlated bias already fixed for the max_nodes truncation, and it
        applies to training, eval and candidate generation alike.

        Making the seed a function of (epoch, step, rank) restores independent resampling while
        staying exactly reproducible across a resume."""
        self.sample_seed = int(value)

    def _should_subgraph(self, kg) -> bool:
        return self.use_subgraph and int(kg.num_nodes) >= self.subgraph_min_nodes

    def _run_subgraph(self, kg, ht, heads, tails, head_emb, tail_emb):
        """Extract a shared batch-union L-hop subgraph (both directions), with
        budget-aware batch SUBDIVISION (re-extract a smaller union if E_S*b*d exceeds
        the byte budget) so the [E_S,b,d] message tensor stays bounded. Readout values
        are identical to the full graph when uncapped (subgraph fanout=None)."""
        B = int(heads.shape[0])
        budget = self.mem_budget_mb * (1 << 20)
        th = head_emb.new_zeros(B, self._hid_width)
        hh = head_emb.new_zeros(B, self._hid_width)
        sb, s = B, 0
        while s < B:
            e = min(s + sb, B)
            b = e - s
            # scale the union budget with the SEGMENT size so nodes-per-pair is invariant. This also
            # keeps the budget-subdivision retry below honest: halving sb now halves the node budget
            # too, instead of quietly handing the surviving pairs a larger receptive field than the
            # rest of the batch got.
            _mn = (max(1, int(round(self.nodes_per_pair * b)))
                   if self.nodes_per_pair is not None else self.subgraph_max_nodes)
            # +s keeps the segments of one batch independent of each other; the base is the
            # per-step seed while training and a FIXED constant otherwise, so every evaluation
            # and every candidate-generation pass sees one reproducible realization.
            _seed = (self.sample_seed if self.training else SUBGRAPH_EVAL_SEED) + s
            ls = extract_batch_subgraph(
                kg, heads[s:e], tails[s:e], self.L,
                fanout_cap=self.subgraph_fanout, max_nodes=_mn, seed=_seed)
            if ls.kg.num_edges * b * self.n_dim * 4 > budget and sb > 1:
                sb = max(1, sb // 2)            # shrink this segment and retry
                continue
            chunk = self._auto_chunk(ls.kg.num_edges, b)
            th[s:e] = self._propagate(ls.kg, ht[s:e], ls.local_heads, ls.local_tails,
                                      head_emb[s:e], chunk)
            hh[s:e] = self._propagate(ls.kg, ht[s:e], ls.local_tails, ls.local_heads,
                                      tail_emb[s:e], chunk)
            s = e
        return th, hh

    @torch.no_grad()
    def query_relation_weights(self, head, tail, node_feat=None, axis=None) -> torch.Tensor:
        """Per-LAYER query-conditioned relation attention for ONE (head,tail) query —
        the basis of EmerGNN's path interpretation. Returns [L, all_rel_prop] in [0,1].
        An edge's interpretive weight at layer l is this vector indexed by the edge's
        relation id (relation-level attention, exactly as models.py visualize_forward)."""
        dev = (self.ent_kg.weight.device if self.feat_mode == "E" else self.Went.weight.device)
        h = torch.as_tensor([int(head)], device=dev).long()
        t = torch.as_tensor([int(tail)], device=dev).long()
        nf = None if node_feat is None else node_feat.to(dev)
        ax = None if axis is None else torch.as_tensor([int(axis)], device=dev)
        ht = self._query(self._seed_embed(h, nf), self._seed_embed(t, nf), ax)   # [1, 2n or 3n]
        ws = [torch.sigmoid(self.attn_relation[l](self.act(self.relation_linear[l](ht)))).squeeze(0)
              for l in range(self.L)]
        return torch.stack(ws, 0)                                  # [L, all_rel_prop]

    def encode_pairs(self, graph, heads, tails, node_feat=None, axes=None) -> EncoderOutput:
        kg = _as_prop_kg(graph)
        assert kg.all_rel_prop == self.all_rel_prop, (
            f"KG all_rel_prop {kg.all_rel_prop} != encoder {self.all_rel_prop}")
        dev = (self.ent_kg.weight.device if self.feat_mode == "E"
               else self.Went.weight.device)
        heads = heads.to(dev).long(); tails = tails.to(dev).long()
        nf = None if node_feat is None else node_feat.to(dev)
        head_emb = self._seed_embed(heads, nf)
        tail_emb = self._seed_embed(tails, nf)
        ht = self._query(head_emb, tail_emb, axes)               # [B, 2*n_dim] or [B, 3*n_dim]
        if self._should_subgraph(kg):
            tail_hid, head_hid = self._run_subgraph(kg, ht, heads, tails, head_emb, tail_emb)
        else:
            chunk = self._auto_chunk(kg.num_edges, int(heads.shape[0]))
            tail_hid = self._propagate(kg, ht, heads, tails, head_emb, chunk)   # head->* @ tail
            head_hid = self._propagate(kg, ht, tails, heads, tail_emb, chunk)   # tail->* @ head
        if self.feat_mode == "E" or self.m_seed_readout:
            # Same layout in both cases, so the E-mode ordering stays the reference and a
            # 4*n_dim readout means one thing everywhere.
            pair = torch.cat([head_emb, head_hid, tail_hid, tail_emb], dim=1)
        else:
            pair = torch.cat([head_hid, tail_hid], dim=1)
        if self.coattn is not None:
            S = self.coattn_S
            hb = head_emb.view(head_emb.shape[0], S, -1)
            tb = tail_emb.view(tail_emb.shape[0], S, -1)
            grid = self.coattn(hb, tb).reshape(hb.shape[0], S * S)   # [B, S, S] -> [B, S*S]
            pair = torch.cat([pair, self.coattn_proj(grid)], dim=1)
        return EncoderOutput(pair_repr=pair)


# --------------------------------------------------------------------------- #
# Baselines (same ABC; isolate different ablations)
# --------------------------------------------------------------------------- #
def _reject_if_inductive(config, name: str) -> None:
    """Transductive per-entity-embedding encoders cannot score held-out drugs on an inductive split
    (their per-entity node_emb rows never train). Raise loudly rather than silently mis-score. Shared by
    rgcn/decagon, compgcn, complex, gcn, distmult so the refusal policy is IDENTICAL across all of them."""
    sk = str(getattr(config, "split_kind", "random"))
    if sk in ("s1", "s2", "temporal"):
        raise ValueError(
            f"{name} is transductive (per-entity embeddings); it cannot score the "
            f"held-out drugs of split_kind='{sk}'. Use split_kind='random' (S0).")


@register_encoder("gcn")
class GCNEncoder(Encoder):
    """Query-agnostic symmetric-mean GCN. Reads any graph with edge_src/dst.
    out_dim=2*hidden. Isolates: value of EmerGNN's query-conditioned flow."""

    def __init__(self, config, num_nodes, num_relations, node_feat_dim, **kwargs):
        super().__init__(config, num_nodes, num_relations, node_feat_dim, **kwargs)
        _reject_if_inductive(config, "GCN")   # per-entity node_emb -> transductive (consistency w/ rgcn/complex)
        self.hidden = int(config.hidden); self.L = int(config.n_layers)
        self.node_emb = nn.Embedding(num_nodes, self.hidden)
        self.feat_proj = nn.Linear(node_feat_dim, self.hidden)
        self.lin = nn.ModuleList([nn.Linear(self.hidden, self.hidden) for _ in range(self.L)])
        self.act = nn.ReLU()
        nn.init.normal_(self.node_emb.weight, std=0.1)

    @property
    def out_dim(self) -> int:
        return 2 * self.hidden

    def _embed(self, graph, node_feat):
        dev = self.node_emb.weight.device
        H = self.node_emb(torch.arange(self.num_nodes, device=dev))
        if node_feat is not None:
            H = H + self.feat_proj(node_feat.to(dev))
        src, dst = graph.edge_src.to(dev), graph.edge_dst.to(dev)
        if src.numel() == 0:
            for l in range(self.L):
                H = self.act(self.lin[l](H))
            return H
        deg = _scatter_sum(torch.ones(src.shape[0], device=dev), dst, self.num_nodes).clamp(min=1).unsqueeze(-1)
        for l in range(self.L):
            H = self.act(self.lin[l](H) + _scatter_sum(H[src], dst, self.num_nodes) / deg)
        return H

    def encode_pairs(self, graph, heads, tails, node_feat=None) -> EncoderOutput:
        dev = self.node_emb.weight.device
        heads = heads.to(dev).long(); tails = tails.to(dev).long()
        H = self._embed(graph, node_feat)
        return EncoderOutput(pair_repr=torch.cat([H[heads], H[tails]], dim=1))


@register_encoder("distmult")
class DistMultEncoder(Encoder):
    """Embedding-only link predictor: pair_repr=cat([emb[h],emb[t]]), NO propagation.
    out_dim=2*hidden. Isolates: value of message passing at all."""

    def __init__(self, config, num_nodes, num_relations, node_feat_dim, **kwargs):
        super().__init__(config, num_nodes, num_relations, node_feat_dim, **kwargs)
        _reject_if_inductive(config, "DistMult")   # per-entity node_emb -> transductive (consistency)
        self.hidden = int(config.hidden)
        self.node_emb = nn.Embedding(num_nodes, self.hidden)
        self.feat_proj = nn.Linear(node_feat_dim, self.hidden)
        nn.init.normal_(self.node_emb.weight, std=0.1)

    @property
    def out_dim(self) -> int:
        return 2 * self.hidden

    def encode_pairs(self, graph, heads, tails, node_feat=None) -> EncoderOutput:
        dev = self.node_emb.weight.device
        heads = heads.to(dev).long(); tails = tails.to(dev).long()
        H = self.node_emb(torch.arange(self.num_nodes, device=dev))
        if node_feat is not None:
            H = H + self.feat_proj(node_feat.to(dev))
        return EncoderOutput(pair_repr=torch.cat([H[heads], H[tails]], dim=1))


@register_encoder("rgcn")
class RGCNEncoder(Encoder):
    """Relation-aware GCN (basis-decomposed), query-AGNOSTIC, over the same Propagation
    KG (incl rel-0 DDI facts) for a fair contrast. out_dim=2*hidden. Isolates: value of
    EmerGNN's QUERY-conditioning (vs fixed per-relation transforms)."""

    def __init__(self, config, num_nodes, num_relations, node_feat_dim, *,
                 all_rel_prop: int = None, num_bases: int = 8, **kwargs):
        super().__init__(config, num_nodes, num_relations, node_feat_dim, **kwargs)
        _reject_if_inductive(config, "RGCN/Decagon")
        self.hidden = int(config.hidden); self.L = int(config.n_layers)
        self.R = int(all_rel_prop or num_relations)
        self.num_bases = int(num_bases)
        self.node_emb = nn.Embedding(num_nodes, self.hidden)
        self.feat_proj = nn.Linear(node_feat_dim, self.hidden)
        # basis matrices V[b] and per-(layer,rel) coeffs a[l][rel, b]
        self.bases = nn.ParameterList(
            [nn.Parameter(torch.randn(self.num_bases, self.hidden, self.hidden) * 0.1)
             for _ in range(self.L)])
        self.coeff = nn.ParameterList(
            [nn.Parameter(torch.randn(self.R, self.num_bases) * 0.1) for _ in range(self.L)])
        self.act = nn.ReLU()
        # Per-layer LayerNorm: without it, small-init basis transforms + degree-normalized MEAN
        # aggregation + ReLU contract the activation ~2 orders of magnitude PER layer, so after L
        # layers H collapses to ~1e-5. The Decagon DEDICOM decoder is a QUADRATIC form (logit ~
        # z_h·z_t), squaring that to ~1e-9 ≈ 0 → sigmoid(0)=0.5 → loss frozen at ln(2), gradients
        # ~1e-9 so nothing moves. LayerNorm restores O(1) scale each layer and the model trains.
        self.norms = nn.ModuleList([nn.LayerNorm(self.hidden) for _ in range(self.L)])
        nn.init.normal_(self.node_emb.weight, std=0.1)

    @property
    def out_dim(self) -> int:
        return 2 * self.hidden

    def _embed(self, graph, node_feat):
        dev = self.node_emb.weight.device
        H = self.node_emb(torch.arange(self.num_nodes, device=dev))
        if node_feat is not None:
            H = H + self.feat_proj(node_feat.to(dev))
        src, dst, rel = graph.edge_src.to(dev), graph.edge_dst.to(dev), graph.edge_rel.to(dev)
        if src.numel() == 0:
            for l in range(self.L):
                H = self.act(self.norms[l](H @ self.bases[l].mean(0)))
            return H
        deg = _scatter_sum(torch.ones(src.shape[0], device=dev), dst, self.num_nodes).clamp(min=1).unsqueeze(-1)
        for l in range(self.L):
            HV = torch.einsum("nd,bde->bne", H, self.bases[l])    # [num_bases, N, d]
            a = self.coeff[l][rel]                                 # [E, num_bases]
            msg = (a.unsqueeze(-1) * HV[:, src].permute(1, 0, 2)).sum(1)   # [E, d]
            H = self.act(self.norms[l](_scatter_sum(msg, dst, self.num_nodes) / deg))
        return H

    def encode_pairs(self, graph, heads, tails, node_feat=None) -> EncoderOutput:
        kg = _as_prop_kg(graph)
        dev = self.node_emb.weight.device
        heads = heads.to(dev).long(); tails = tails.to(dev).long()
        H = self._embed(kg, node_feat)
        return EncoderOutput(pair_repr=torch.cat([H[heads], H[tails]], dim=1))


@register_encoder("compgcn")
class CompGCNEncoder(Encoder):
    """CompGCN (Vashishth et al. 2020): composition-based directional message passing with
    a per-layer relation update. comp(h_s,h_r) ∈ {sub, mult, corr (circular-correlation)};
    direction-specific weights W_O/W_I/W_S; basis decomposition of the layer-0 relation
    table. Distinct from rgcn (which has no relation update / no composition). out_dim=
    2*hidden; pairs with decoder='decagon' or 'bilinear'."""

    def __init__(self, config, num_nodes, num_relations, node_feat_dim, *,
                 all_rel_prop=None, num_bases=8, comp_op="corr", **kwargs):
        super().__init__(config, num_nodes, num_relations, node_feat_dim, **kwargs)
        _reject_if_inductive(config, "CompGCN")
        self.hidden = int(config.hidden); self.L = int(config.n_layers)
        self.R = int(all_rel_prop or num_relations)
        self.num_bases = int(min(num_bases, self.R))
        self.comp_op = str(comp_op)
        self.node_emb = nn.Embedding(num_nodes, self.hidden)
        self.feat_proj = nn.Linear(node_feat_dim, self.hidden)
        # layer-0 relation table via basis decomposition (CompGCN's relation basis is layer-0 only)
        self.bases0 = nn.Parameter(torch.randn(self.num_bases, self.hidden) * 0.1)
        self.coeff0 = nn.Parameter(torch.randn(self.R, self.num_bases) * 0.1)
        mk = lambda n=self.L: nn.ModuleList([nn.Linear(self.hidden, self.hidden, bias=False) for _ in range(n)])
        self.W_O, self.W_I, self.W_S = mk(), mk(), mk()
        # relation table is updated BETWEEN layers; the final layer's relation output is
        # unused (the decoder consumes no relation embeddings) -> only L-1 update weights.
        self.W_rel = mk(max(self.L - 1, 0))
        self.bn = nn.ModuleList([nn.BatchNorm1d(self.hidden) for _ in range(self.L)])
        self.drop = nn.Dropout(float(getattr(config, "compgcn_dropout", 0.1)))
        self.act = nn.Tanh()
        nn.init.normal_(self.node_emb.weight, std=0.1)
        # direction-of-relation buffer {0:out/forward(+ddi fact), 1:in/inverse, 2:self/idd},
        # matching rel_layout(num_base): fwd 1..nb, inv nb+1..2nb, idd 2nb+1=R-1.
        nb = (self.R - 2) // 2; idd = self.R - 1
        dirv = torch.zeros(self.R, dtype=torch.long)
        if nb >= 1:
            dirv[nb + 1:2 * nb + 1] = 1
        dirv[idd] = 2
        self.register_buffer("dir_of_rel", dirv)

    @property
    def out_dim(self) -> int:
        return 2 * self.hidden

    def _ccorr(self, a, b):
        # circular correlation; conjugate the FIRST operand (the source node), per CompGCN.
        fa = torch.conj(torch.fft.rfft(a, dim=-1))
        fb = torch.fft.rfft(b, dim=-1)
        return torch.fft.irfft(fa * fb, n=a.shape[-1], dim=-1)

    def _compose(self, h_s, h_r):
        if self.comp_op == "sub":
            return h_s - h_r
        if self.comp_op == "mult":
            return h_s * h_r
        return self._ccorr(h_s, h_r)

    def _embed(self, graph, node_feat):
        dev = self.node_emb.weight.device
        N = self.num_nodes
        H = self.node_emb(torch.arange(N, device=dev))
        if node_feat is not None:
            H = H + self.feat_proj(node_feat.to(dev))
        Rrel = self.coeff0 @ self.bases0                       # [R,d] layer-0 relation table
        src = graph.edge_src.to(dev); dst = graph.edge_dst.to(dev); rel = graph.edge_rel.to(dev)
        if src.numel() == 0:
            for l in range(self.L):
                H = self.drop(self.act(self.bn[l](self.W_S[l](H))))
            return H
        ones = torch.ones(src.shape[0], device=dev)
        deg_out = _scatter_sum(ones, src, N).clamp(min=1)
        deg_in = _scatter_sum(ones, dst, N).clamp(min=1)
        edge_norm = (deg_in[dst] * deg_out[src]).rsqrt()
        dirr = self.dir_of_rel.to(dev)[rel]                    # [E] in {0,1,2}
        edge_norm = torch.where(dirr == 2, torch.ones_like(edge_norm), edge_norm)
        for l in range(self.L):
            comp = self._compose(H[src], Rrel[rel])           # [E,d]
            msg = torch.empty_like(comp)
            mo, mi, ms = dirr == 0, dirr == 1, dirr == 2
            if mo.any(): msg[mo] = self.W_O[l](comp[mo])
            if mi.any(): msg[mi] = self.W_I[l](comp[mi])
            if ms.any(): msg[ms] = self.W_S[l](comp[ms])
            msg = msg * edge_norm.unsqueeze(-1) / 3.0          # fold the 3-branch averaging
            H = self.drop(self.act(self.bn[l](_scatter_sum(msg, dst, N))))
            if l < self.L - 1:
                Rrel = self.W_rel[l](Rrel)                     # relation update (between layers)
        return H

    def encode_pairs(self, graph, heads, tails, node_feat=None) -> EncoderOutput:
        kg = _as_prop_kg(graph)
        dev = self.node_emb.weight.device
        heads = heads.to(dev).long(); tails = tails.to(dev).long()
        H = self._embed(kg, node_feat)
        return EncoderOutput(pair_repr=torch.cat([H[heads], H[tails]], dim=1))


@register_encoder("complex")
class ComplExEncoder(Encoder):
    """ComplEx (Trouillon et al. 2016) transductive KGE: per-entity complex embeddings
    (Re,Im). NO propagation, NO node_feat. Pair with decoder='complex'; out_dim=4*hidden.
    Raises on inductive splits (s1/s2/temporal) — held-out drugs have no learned row."""

    def __init__(self, config, num_nodes, num_relations, node_feat_dim, **kwargs):
        super().__init__(config, num_nodes, num_relations, node_feat_dim, **kwargs)
        _reject_if_inductive(config, "ComplEx")
        self.K = int(config.hidden)
        self.re_ent = nn.Embedding(num_nodes, self.K)
        self.im_ent = nn.Embedding(num_nodes, self.K)
        nn.init.xavier_uniform_(self.re_ent.weight)
        nn.init.xavier_uniform_(self.im_ent.weight)

    @property
    def out_dim(self) -> int:
        return 4 * self.K

    def encode_pairs(self, graph, heads, tails, node_feat=None) -> EncoderOutput:
        dev = self.re_ent.weight.device
        heads = heads.to(dev).long(); tails = tails.to(dev).long()
        reh, imh = self.re_ent(heads), self.im_ent(heads)
        ret, imt = self.re_ent(tails), self.im_ent(tails)
        return EncoderOutput(pair_repr=torch.cat([reh, imh, ret, imt], dim=1))


def _selftest() -> None:
    from .config import PipelineConfig
    from .stage0_data import load_stage0
    from .stage1_split import make_splitter
    from .propagation_kg import make_split_kgs, rel_layout
    from .registry import ENCODER_REGISTRY, autoload, build_featurizer
    import numpy as np
    autoload()
    cfg = PipelineConfig.smoke_config(split_kind="s1")
    bundle = load_stage0(cfg)
    rng = np.random.default_rng(0)
    split = make_splitter(cfg).split(bundle.labels.pairs.numpy(), bundle.drug_dates, rng)
    train_kg, *_ = make_split_kgs(bundle.graph, bundle.labels, split, "S1", rng)
    arp = rel_layout(bundle.graph.relation_vocab.num_base)["all_rel_prop"]
    nf, _ = build_featurizer(cfg)(bundle.graph)

    def mk(name, **kw):
        return ENCODER_REGISTRY[name](cfg, num_nodes=bundle.graph.num_nodes,
                                      num_relations=bundle.graph.num_relations,
                                      node_feat_dim=cfg.emb_dim, num_drugs=bundle.graph.num_drugs,
                                      all_rel_prop=arp, **kw)
    P = bundle.labels.pairs
    h = P[split.train_idx[:6], 0]; t = P[split.train_idx[:6], 1]
    enc = mk("emergnn", feat_mode="E")
    out = enc.encode_pairs(train_kg, h, t, nf)
    assert out.pair_repr.shape == (6, enc.out_dim) and torch.isfinite(out.pair_repr).all()
    # featureless distinctness must come from flow via idd loops (E-mode seed carried)
    o1 = enc.encode_pairs(train_kg, h[:1], t[:1], nf)
    o2 = enc.encode_pairs(train_kg, h[1:2], t[1:2], nf)
    assert not torch.allclose(o1.pair_repr, o2.pair_repr)
    # M-mode
    encM = mk("emergnn", feat_mode="M")
    assert encM.encode_pairs(train_kg, h, t, nf).pair_repr.shape == (6, 2 * encM.n_dim)
    # ALL of gcn/distmult/rgcn/compgcn/complex carry a per-entity nn.Embedding, so _reject_if_inductive
    # refuses s1 for every one of them. (This block used to build gcn/distmult from the S1 `mk`, which
    # raised and killed the whole selftest before a single EmerGNN assertion below it could run --
    # stage2 was left with no working regression guard at all.)
    # transductive encoders have per-entity embeddings with no row for held-out drugs -> must
    # REJECT inductive s1 and ACCEPT a random(S0) config.
    cfg0 = PipelineConfig.smoke_config(split_kind="random")
    def mk0(name, **kw):
        return ENCODER_REGISTRY[name](cfg0, num_nodes=bundle.graph.num_nodes,
                                      num_relations=bundle.graph.num_relations,
                                      node_feat_dim=cfg0.emb_dim, num_drugs=bundle.graph.num_drugs,
                                      all_rel_prop=arp, **kw)
    for name in ("gcn", "distmult", "rgcn", "compgcn", "complex"):
        try:
            mk(name); raise AssertionError(f"{name} should reject s1")
        except ValueError:
            pass
        e = mk0(name); e.eval()   # eval(): avoids batch-size-1 BatchNorm issues in the probe
        o = e.encode_pairs(train_kg, h, t, nf)
        assert o.pair_repr.shape == (6, e.out_dim) and torch.isfinite(o.pair_repr).all()
    ec = mk0("complex")
    oc = ec.encode_pairs(train_kg, h, t, nf)
    assert oc.pair_repr.shape == (6, ec.out_dim) == (6, 4 * cfg0.hidden) and torch.isfinite(oc.pair_repr).all()
    # lift a raw GraphData (no DDI facts) -> still has idd loops -> finite, non-collapse
    o3 = enc.encode_pairs(bundle.graph, h, t, nf)
    assert torch.isfinite(o3.pair_repr).all()
    # subgraph exactness through the FULL encoder (uncapped) vs full-graph oracle
    enc.use_subgraph = False
    full = enc.encode_pairs(train_kg, h, t, nf).pair_repr
    enc.use_subgraph = True; enc.subgraph_min_nodes = 0
    enc.subgraph_fanout = None; enc.subgraph_max_nodes = None
    subg = enc.encode_pairs(train_kg, h, t, nf).pair_repr
    sdiff = float((full - subg).detach().abs().max())
    assert torch.allclose(full, subg, atol=1e-6), f"encoder subgraph != full ({sdiff})"
    # SAMPLER RESAMPLES (audit-r8 R1). With a capped fanout the drawn neighbourhood must change
    # when set_sample_seed changes, and must NOT change between two eval passes.
    enc.use_subgraph = True; enc.subgraph_min_nodes = 0
    enc.subgraph_fanout = 2; enc.subgraph_max_nodes = 40; enc.nodes_per_pair = 40 / 6
    enc.train()
    enc.set_sample_seed(1); s1 = enc.encode_pairs(train_kg, h, t, nf).pair_repr.clone()
    enc.set_sample_seed(2); s2 = enc.encode_pairs(train_kg, h, t, nf).pair_repr.clone()
    assert not torch.allclose(s1, s2), "subgraph sampler is FROZEN across seeds (audit-r8 R1)"
    enc.eval()
    e1 = enc.encode_pairs(train_kg, h, t, nf).pair_repr.clone()
    enc.set_sample_seed(999)
    e2 = enc.encode_pairs(train_kg, h, t, nf).pair_repr.clone()
    assert torch.allclose(e1, e2), "eval pass must use the FIXED SUBGRAPH_EVAL_SEED"
    enc.train()
    enc.use_subgraph = False
    print(f"[stage2] OK faithful EmerGNN E(out={enc.out_dim})/M(out={2*encM.n_dim}) "
          f"+ gcn/distmult/rgcn/compgcn/complex swap; featureless-distinct; "
          f"subgraph==full(max|diff|={sdiff:.1e}); sampler resamples on train / frozen on eval")


if __name__ == "__main__":
    _selftest()
