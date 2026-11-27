"""
baselines_struct.py — KG-FREE, structure-only DDI baselines (ChemBERTa-adapted).

These two models ignore OptimusKG entirely and score a pair purely from the two drugs'
molecular features (ChemBERTa M-mode features stand in for the papers' GNN-over-atom-graph
substructure encoders, so they run without rdkit). They isolate the value of the KG:

  - ssiddi  (Nyamabo et al. 2021, SSI-DDI): S "substructure" projections per drug + a
            co-attention layer over the S×S substructure grid. Pairs with decoder
            'ssiddi_rescal' (per-axis RESCAL bilinear, co-attention-weighted double sum).
            out_dim = 2*S*d + S*S.
  - dsnddi  (Li et al. 2023, DSN-DDI): per-block LOCAL (self) view + GLOBAL (cross-drug
            multi-head attention) view, merged with a residual (dual graph/view network,
            adapted to the 2-drug featural setting). Pairs with decoder 'bilinear'.
            out_dim = 2*hidden.

Both are inductive by construction (purely featural — no per-entity embedding), so they
work on s1/s2/temporal and random. They REQUIRE node_feat (raise otherwise).
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .interfaces import Encoder, EncoderOutput
from .registry import register_encoder


# --------------------------------------------------------------------------- #
# SSI-DDI co-attention (ported verbatim from LARS/SSI-DDI layers.py)
# --------------------------------------------------------------------------- #
class CoAttentionLayer(nn.Module):
    """SSI-DDI CoAttentionLayer: e_{ij} = a^T tanh(W_q q_j + W_k k_i + b), giving an
    [.., S, S] attention grid over the two drugs' substructure sets. receiver indexes the
    first S axis, attendant the second."""

    def __init__(self, n_features: int) -> None:
        super().__init__()
        assert n_features % 2 == 0, "CoAttentionLayer needs even n_features (uses d/2)"
        self.n_features = n_features
        self.w_q = nn.Parameter(torch.zeros(n_features, n_features // 2))
        self.w_k = nn.Parameter(torch.zeros(n_features, n_features // 2))
        self.bias = nn.Parameter(torch.zeros(n_features // 2))
        self.a = nn.Parameter(torch.zeros(n_features // 2))
        nn.init.xavier_uniform_(self.w_q)
        nn.init.xavier_uniform_(self.w_k)
        nn.init.xavier_uniform_(self.bias.view(*self.bias.shape, -1))
        nn.init.xavier_uniform_(self.a.view(*self.a.shape, -1))

    def forward(self, receiver: torch.Tensor, attendant: torch.Tensor) -> torch.Tensor:
        keys = receiver @ self.w_k                       # [B,S,d/2]
        queries = attendant @ self.w_q                   # [B,S,d/2]
        # [B, S(receiver), S(attendant), d/2]
        e_act = queries.unsqueeze(-3) + keys.unsqueeze(-2) + self.bias
        return torch.tanh(e_act) @ self.a                # [B,S,S]


@register_encoder("ssiddi")
class SSIDDIEncoder(Encoder):
    """SSI-DDI (adapted): S learned substructure projections of the ChemBERTa feature +
    co-attention. The KG arg is ignored (this is the KG-isolation baseline). out_dim =
    2*S*d + S*S; must be paired with decoder='ssiddi_rescal'."""

    def __init__(self, config, num_nodes, num_relations, node_feat_dim, **kwargs):
        super().__init__(config, num_nodes, num_relations, node_feat_dim, **kwargs)
        self.d = int(config.hidden)
        assert self.d % 2 == 0, "ssiddi hidden (kge_dim) must be even (co-attention uses d/2)"
        self.S = int(config.encoder_kwargs.get("n_substructs", config.n_layers))
        self.subs = nn.ModuleList([nn.Linear(node_feat_dim, self.d) for _ in range(self.S)])
        self.act = nn.ELU()
        self.co_attn = CoAttentionLayer(self.d)

    @property
    def out_dim(self) -> int:
        return 2 * self.S * self.d + self.S * self.S

    def encode_pairs(self, graph, heads, tails, node_feat=None) -> EncoderOutput:
        assert node_feat is not None, "ssiddi is structure-only: requires node_feat (ChemBERTa)"
        dev = self.subs[0].weight.device
        heads = heads.to(dev).long(); tails = tails.to(dev).long()
        nf = node_feat.to(dev)
        hf, tf = nf[heads], nf[tails]                                  # [B,F] each
        B = hf.shape[0]
        repr_h = torch.stack([self.act(lin(hf)) for lin in self.subs], dim=-2)  # [B,S,d]
        repr_t = torch.stack([self.act(lin(tf)) for lin in self.subs], dim=-2)  # [B,S,d]
        # alpha[s,t] aligns with the decoder's raw[head=s, tail=t]: receiver=head, attendant=tail
        alpha = self.co_attn(repr_h, repr_t)                          # [B,S,S]
        pair = torch.cat([repr_h.reshape(B, self.S * self.d),
                          repr_t.reshape(B, self.S * self.d),
                          alpha.reshape(B, self.S * self.S)], dim=1)
        return EncoderOutput(pair_repr=pair)


@register_encoder("dsnddi")
class DSNDDIEncoder(Encoder):
    """DSN-DDI (adapted): n_blocks of {LOCAL per-token self-view MLP + GLOBAL cross-drug multi-head
    attention}, merged with a residual. Each drug is expanded into S substructure tokens so the
    inter-view is a genuine S×S bipartite cross-attention (drug-h's tokens attend to drug-t's tokens
    and vice versa) — the whole point of DSN-DDI's cross-graph attention. KG-free (purely featural ->
    inductive). out_dim = 2*hidden; pair with decoder='bilinear'.

    NOTE: an earlier 1-token-per-drug adaptation gave a 2×2 diagonal-masked softmax that ALWAYS
    collapses to a fixed [[0,1],[1,0]] swap (h_glob=cv(t) deterministically), making cq/ck dead
    params and the 'attention' vacuous. Using S>=2 substructure tokens restores real, input-
    dependent attention weights; being strictly bipartite (h-tokens vs t-tokens are different
    molecules) there are no self-edges to mask."""

    def __init__(self, config, num_nodes, num_relations, node_feat_dim, **kwargs):
        super().__init__(config, num_nodes, num_relations, node_feat_dim, **kwargs)
        self.H = int(config.hidden)
        self.n_heads = int(config.encoder_kwargs.get("n_heads", 4))
        assert self.H % self.n_heads == 0, "dsnddi hidden must be divisible by n_heads"
        self.dh = self.H // self.n_heads
        self.n_blocks = int(config.n_layers)
        # S substructure tokens per drug (>=2 so the cross-attention softmax is non-trivial).
        self.S = max(2, int(config.encoder_kwargs.get("n_substructs", 4)))
        self.in_proj = nn.Linear(node_feat_dim, self.H)
        self.to_tokens = nn.Linear(self.H, self.S * self.H)   # expand a drug into S substructure tokens
        self.local = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(self.H), nn.Linear(self.H, self.H), nn.ELU())
            for _ in range(self.n_blocks)])
        self.cq = nn.ModuleList([nn.Linear(self.H, self.H) for _ in range(self.n_blocks)])
        self.ck = nn.ModuleList([nn.Linear(self.H, self.H) for _ in range(self.n_blocks)])
        self.cv = nn.ModuleList([nn.Linear(self.H, self.H) for _ in range(self.n_blocks)])
        self.merge = nn.ModuleList([nn.Linear(2 * self.H, self.H) for _ in range(self.n_blocks)])
        self.mnorm = nn.ModuleList([nn.LayerNorm(self.H) for _ in range(self.n_blocks)])

    @property
    def out_dim(self) -> int:
        return 2 * self.H

    def encode_pairs(self, graph, heads, tails, node_feat=None) -> EncoderOutput:
        assert node_feat is not None, "dsnddi is structure-only: requires node_feat (ChemBERTa)"
        dev = self.in_proj.weight.device
        heads = heads.to(dev).long(); tails = tails.to(dev).long()
        nf = node_feat.to(dev)
        B = heads.shape[0]; nh, dh, S, H = self.n_heads, self.dh, self.S, self.H
        # expand each drug into S substructure tokens: [B,H] -> [B,S,H]
        h = self.to_tokens(self.in_proj(nf[heads])).view(B, S, H)
        t = self.to_tokens(self.in_proj(nf[tails])).view(B, S, H)

        def cross(q_src, kv_src, l):
            # q_src's S tokens attend to kv_src's S tokens (strictly cross-molecule bipartite GAT);
            # scores are [B,nh,S,S] so softmax over the OTHER drug's tokens is real and input-dependent.
            Q = self.cq[l](q_src).view(B, S, nh, dh).transpose(1, 2)   # [B,nh,S,dh]
            K = self.ck[l](kv_src).view(B, S, nh, dh).transpose(1, 2)
            V = self.cv[l](kv_src).view(B, S, nh, dh).transpose(1, 2)
            att = torch.softmax(Q @ K.transpose(-1, -2) / (dh ** 0.5), dim=-1)  # [B,nh,S,S]
            return (att @ V).transpose(1, 2).reshape(B, S, H)         # [B,S,H]

        for l in range(self.n_blocks):
            h_loc, t_loc = self.local[l](h), self.local[l](t)         # LOCAL per-token self-view
            h_glob = cross(h, t, l)                                   # h's tokens <- t's tokens
            t_glob = cross(t, h, l)                                   # t's tokens <- h's tokens
            h = h + self.mnorm[l](self.merge[l](torch.cat([h_loc, h_glob], dim=-1)))
            t = t + self.mnorm[l](self.merge[l](torch.cat([t_loc, t_glob], dim=-1)))
        # pool the S substructure tokens back to one vector per drug -> out_dim = 2*H unchanged
        h_vec, t_vec = h.mean(dim=1), t.mean(dim=1)                   # [B,H] each
        return EncoderOutput(pair_repr=torch.cat([h_vec, t_vec], dim=1))  # [B,2H]


def _selftest() -> None:
    from .config import PipelineConfig, N_ADE_AXES
    from .registry import ENCODER_REGISTRY, DECODER_REGISTRY, autoload
    autoload()
    cfg = PipelineConfig.smoke_config(split_kind="s1")
    N, F_, B = 40, cfg.emb_dim, 6
    nf = torch.randn(N, F_)
    heads = torch.arange(B); tails = torch.arange(B) + B
    # ssiddi encoder + ssiddi_rescal decoder must agree on in_dim and emit [B,34]
    enc = ENCODER_REGISTRY["ssiddi"](cfg, num_nodes=N, num_relations=4, node_feat_dim=F_,
                                     num_drugs=N, all_rel_prop=10)
    out = enc.encode_pairs(None, heads, tails, nf)
    assert out.pair_repr.shape == (B, enc.out_dim), out.pair_repr.shape
    dec = DECODER_REGISTRY["ssiddi_rescal"](cfg, enc.out_dim, n_substructs=cfg.n_layers)
    log = dec(out.pair_repr)
    assert log.shape == (B, N_ADE_AXES) and torch.isfinite(log).all()
    # requires node_feat
    try:
        enc.encode_pairs(None, heads, tails, None); raise AssertionError("ssiddi needs node_feat")
    except AssertionError as e:
        if "needs node_feat" in str(e): raise
    # dsnddi encoder + bilinear decoder
    enc2 = ENCODER_REGISTRY["dsnddi"](cfg, num_nodes=N, num_relations=4, node_feat_dim=F_,
                                      num_drugs=N, all_rel_prop=10)
    out2 = enc2.encode_pairs(None, heads, tails, nf)
    assert out2.pair_repr.shape == (B, 2 * cfg.hidden) and torch.isfinite(out2.pair_repr).all()
    dec2 = DECODER_REGISTRY["bilinear"](cfg, enc2.out_dim)
    assert dec2(out2.pair_repr).shape == (B, N_ADE_AXES)
    # distinct pairs -> distinct reps (no degenerate collapse)
    a = enc2.encode_pairs(None, heads[:1], tails[:1], nf).pair_repr
    b = enc2.encode_pairs(None, heads[1:2], tails[1:2], nf).pair_repr
    assert not torch.allclose(a, b)
    print(f"[baselines_struct] OK ssiddi(out={enc.out_dim})+ssiddi_rescal, "
          f"dsnddi(out={enc2.out_dim})+bilinear -> [B,34]; node_feat-guard PASS")


if __name__ == "__main__":
    _selftest()
