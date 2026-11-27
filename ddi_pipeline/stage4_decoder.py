"""
stage4_decoder.py — pluggable decoders: pair_repr[B,in_dim] -> RAW logits[B,34].

  - mlp          : MLP head over the pooled pair_repr.
  - bilinear     : linear (W[34,in_dim]) OR split-bilinear (split pair_repr into two
                   halves h_s,h_t and score logit_k = h_s^T W_k h_t). in_dim from
                   encoder.out_dim; split mode requires in_dim even.
  - zeroddi_text : project to d_text, L2-normalize, score against per-axis text
                   embeddings (ZeroDDI-style). Offline-safe: if no axis_text_emb is
                   injected, a learnable [34,d_text] table is used (no download).

in_dim is supplied by build_decoder (= encoder.out_dim); out_features is asserted to
equal config.n_ade_axes there.
"""
from __future__ import annotations

from typing import Any, Optional

import torch
import torch.nn as nn

from .interfaces import Decoder
from .registry import register_decoder


@register_decoder("linear")
class LinearDecoder(Decoder):
    """Faithful EmerGNN scorer == enc_r's Wr: a single Linear(in_dim, n_ade_axes).
    The faithful path is encoder='emergnn' + decoder='linear'."""

    def __init__(self, config: Any, in_dim: int, **kwargs: Any) -> None:
        super().__init__(config, in_dim, **kwargs)
        self.Wr = nn.Linear(in_dim, self.out_features)
        nn.init.xavier_uniform_(self.Wr.weight)
        nn.init.zeros_(self.Wr.bias)

    def forward(self, pair_repr: torch.Tensor) -> torch.Tensor:
        return self.Wr(pair_repr)


@register_decoder("mlp")
class MLPDecoder(Decoder):
    def __init__(self, config: Any, in_dim: int, **kwargs: Any) -> None:
        super().__init__(config, in_dim, **kwargs)
        dc = config.decoder_cfg
        dims = [in_dim] + list(dc.hidden_dims)
        layers = []
        for a, b in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(a, b), nn.ReLU(), nn.Dropout(dc.dropout)]
        layers += [nn.Linear(dims[-1], self.out_features)]
        self.net = nn.Sequential(*layers)

    def forward(self, pair_repr: torch.Tensor) -> torch.Tensor:
        return self.net(pair_repr)


@register_decoder("bilinear")
class BilinearDecoder(Decoder):
    def __init__(self, config: Any, in_dim: int, **kwargs: Any) -> None:
        super().__init__(config, in_dim, **kwargs)
        self.split = bool(config.decoder_cfg.bilinear_split) and (in_dim % 2 == 0)
        if self.split:
            self.d = in_dim // 2
            # one bilinear form per ADE axis: W [K, d, d]
            self.W = nn.Parameter(torch.empty(self.out_features, self.d, self.d))
            nn.init.xavier_uniform_(self.W)
            self.bias = nn.Parameter(torch.zeros(self.out_features))
        else:
            self.lin = nn.Linear(in_dim, self.out_features)

    def forward(self, pair_repr: torch.Tensor) -> torch.Tensor:
        if self.split:
            hs, ht = pair_repr[:, :self.d], pair_repr[:, self.d:]
            # logit_{b,k} = hs_b^T W_k ht_b
            logits = torch.einsum("bi,kij,bj->bk", hs, self.W, ht) + self.bias
            return logits
        return self.lin(pair_repr)


@register_decoder("zeroddi_text")
class ZeroDDITextDecoder(Decoder):
    def __init__(self, config: Any, in_dim: int,
                 axis_text_emb: Optional[torch.Tensor] = None, **kwargs: Any) -> None:
        super().__init__(config, in_dim, **kwargs)
        dc = config.decoder_cfg
        self.d_text = int(dc.d_text)
        self.proj = nn.Linear(in_dim, self.d_text)
        self.logit_scale = nn.Parameter(torch.tensor(float(dc.init_logit_scale)))
        if axis_text_emb is not None:
            emb = torch.as_tensor(axis_text_emb, dtype=torch.float32)
            assert emb.shape == (self.out_features, self.d_text), (
                f"axis_text_emb must be [{self.out_features},{self.d_text}], "
                f"got {tuple(emb.shape)}")
            self.axis_emb = nn.Parameter(emb, requires_grad=not dc.freeze_text_emb)
        else:
            # offline fallback: learnable axis embeddings (no PubMedBERT download)
            self.axis_emb = nn.Parameter(torch.randn(self.out_features, self.d_text) * 0.1)

    def forward(self, pair_repr: torch.Tensor) -> torch.Tensor:
        p = torch.nn.functional.normalize(self.proj(pair_repr), dim=-1)   # [B,d]
        e = torch.nn.functional.normalize(self.axis_emb, dim=-1)          # [K,d]
        scale = self.logit_scale.clamp(max=4.6052).exp()                  # <= 100
        return scale * (p @ e.t())                                        # [B,K]


@register_decoder("decagon")
class DecagonDEDICOMDecoder(Decoder):
    """Decagon (Zitnik 2018) DEDICOM polypharmacy decoder: per-axis diagonal D_k +
    ONE shared dense G. logit_k = (z_h ⊙ D_k)^T G (z_t ⊙ D_k). Pair with encoder='rgcn'
    (pair_repr = [z_h || z_t], even in_dim)."""

    def __init__(self, config: Any, in_dim: int, *, use_bias: bool = False,
                 dedicom: bool = True, **kwargs: Any) -> None:
        super().__init__(config, in_dim, **kwargs)
        assert in_dim % 2 == 0, "decagon decoder needs even in_dim (split [z_h||z_t])"
        self.d = in_dim // 2
        self.dedicom = bool(dedicom)
        self.D = nn.Parameter(torch.empty(self.out_features, self.d))
        nn.init.normal_(self.D, std=0.1)
        if self.dedicom:
            self.G = nn.Parameter(torch.empty(self.d, self.d))
            nn.init.xavier_uniform_(self.G)
        self.use_bias = bool(use_bias)
        if self.use_bias:
            self.bias = nn.Parameter(torch.zeros(self.out_features))

    def forward(self, pair_repr: torch.Tensor) -> torch.Tensor:
        zh, zt = pair_repr[:, :self.d], pair_repr[:, self.d:]
        left = zh.unsqueeze(1) * self.D.unsqueeze(0)        # [B,K,d]
        right = zt.unsqueeze(1) * self.D.unsqueeze(0)       # [B,K,d]
        if self.dedicom:
            logits = torch.einsum("bki,ij,bkj->bk", left, self.G, right)
        else:
            logits = (zh.unsqueeze(1) * zt.unsqueeze(1) * self.D.unsqueeze(0)).sum(-1)
        if self.use_bias:
            logits = logits + self.bias
        return logits


@register_decoder("complex")
class ComplExDecoder(Decoder):
    """ComplEx (Trouillon 2016) scorer with ADE-axis = relation. pair_repr = [Re(h)||Im(h)
    ||Re(t)||Im(t)] (in_dim=4K). logit_k = <Re(w_k),Re(h),Re(t)> + <Re(w_k),Im(h),Im(t)>
    + <Im(w_k),Re(h),Im(t)> - <Im(w_k),Im(h),Re(t)>."""

    def __init__(self, config: Any, in_dim: int, **kwargs: Any) -> None:
        super().__init__(config, in_dim, **kwargs)
        assert in_dim % 4 == 0, "complex decoder needs in_dim = 4K"
        self.K = in_dim // 4
        self.re_rel = nn.Parameter(torch.empty(self.out_features, self.K))
        self.im_rel = nn.Parameter(torch.empty(self.out_features, self.K))
        nn.init.xavier_uniform_(self.re_rel); nn.init.xavier_uniform_(self.im_rel)

    def forward(self, pair_repr: torch.Tensor) -> torch.Tensor:
        reh, imh, ret, imt = torch.chunk(pair_repr, 4, dim=1)   # each [B,K]
        real_part = reh * ret + imh * imt                       # [B,K]
        cross_part = reh * imt - imh * ret                      # [B,K]
        return real_part @ self.re_rel.t() + cross_part @ self.im_rel.t()


@register_decoder("ssiddi_rescal")
class SSIDDIRescalDecoder(Decoder):
    """SSI-DDI RESCAL head over co-attention. pair_repr = [Hh(S*d) || Ht(S*d) || alpha(S*S)].
    Per axis k: logit = sum_{s,s'} alpha[s,s'] * (Hn_s^T M_k Tn_{s'}). S,d via decoder_kwargs
    (n_substructs) + config.hidden (build_decoder forwards decoder_kwargs only)."""

    def __init__(self, config: Any, in_dim: int, *, n_substructs: int = None, **kwargs: Any) -> None:
        super().__init__(config, in_dim, **kwargs)
        self.d = int(config.hidden)
        self.S = int(n_substructs if n_substructs is not None else config.n_layers)
        assert in_dim == 2 * self.S * self.d + self.S * self.S, (
            f"ssiddi_rescal in_dim {in_dim} != 2*S*d+S*S (S={self.S}, d={self.d})")
        self.rel_emb = nn.Embedding(self.out_features, self.d * self.d)
        nn.init.xavier_uniform_(self.rel_emb.weight)

    def forward(self, pair_repr: torch.Tensor) -> torch.Tensor:
        B = pair_repr.shape[0]; S, d, K = self.S, self.d, self.out_features
        Hh = pair_repr[:, :S * d].view(B, S, d)
        Ht = pair_repr[:, S * d:2 * S * d].view(B, S, d)
        alpha = pair_repr[:, 2 * S * d:].view(B, S, S)
        Hn = torch.nn.functional.normalize(Hh, dim=-1)
        Tn = torch.nn.functional.normalize(Ht, dim=-1)
        M = torch.nn.functional.normalize(self.rel_emb.weight, dim=-1).view(K, d, d)
        raw = torch.einsum("bsd,kde,bte->bkst", Hn, M, Tn)      # [B,K,S,S]
        return (alpha.unsqueeze(1) * raw).sum(dim=(-2, -1))     # [B,K]


def _selftest() -> None:
    from .config import PipelineConfig, N_ADE_AXES
    from .registry import DECODER_REGISTRY
    cfg = PipelineConfig.smoke_config()
    B, in_dim = 5, 64
    pr = torch.randn(B, in_dim)
    for name in ("linear", "mlp", "bilinear", "zeroddi_text", "decagon", "complex"):
        dec = DECODER_REGISTRY[name](cfg, in_dim)
        out = dec(pr)
        assert out.shape == (B, N_ADE_AXES), (name, out.shape)
        assert dec.out_features == N_ADE_AXES
        assert torch.isfinite(out).all()
    # ssiddi_rescal binds shapes: in_dim must equal 2*S*d + S*S
    S, d = cfg.n_layers, cfg.hidden
    in_ss = 2 * S * d + S * S
    dec_ss = SSIDDIRescalDecoder(cfg, in_ss, n_substructs=S)
    out_ss = dec_ss(torch.randn(B, in_ss))
    assert (out_ss.shape == (B, N_ADE_AXES) and dec_ss.out_features == N_ADE_AXES
            and torch.isfinite(out_ss).all())
    # wrong text-emb shape must raise
    try:
        ZeroDDITextDecoder(cfg, in_dim, axis_text_emb=torch.randn(33, cfg.decoder_cfg.d_text))
        raise AssertionError("should have rejected bad axis_text_emb shape")
    except AssertionError as e:
        if "should have rejected" in str(e):
            raise
    print("[stage4] OK linear/mlp/bilinear/zeroddi_text -> [B,N_ADE_AXES] raw logits; shape-guard PASS")


if __name__ == "__main__":
    _selftest()


@register_decoder("additive")
class AdditiveDecoder(Decoder):
    """EXCESS-OVER-ADDITIVE decoder: emergence becomes a model OUTPUT, not an evaluation slice.

    WHY
    ---
    `emergent` means NEITHER drug causes the axis alone. Today that judgement is made AFTER the
    fact, by slicing a single pair score with SIDER. The model never represents it, so nothing in
    training pushes it to separate "A is a dangerous drug" from "A and B interact" -- which is
    exactly the single-drug shortcut that makes DDI benchmarks propensity-saturated.

    This decoder writes the pharmacological null model into the architecture instead:

        s_A      = logit that drug A ALONE causes axis k          (supervised by SIDER/OnSIDES)
        s_B      = logit that drug B ALONE causes axis k          (same head, shared weights)
        excess   = logit contribution that requires BOTH          (no direct supervision)

        p_add    = 1 - (1 - sigma(s_A))(1 - sigma(s_B))           Bliss independence
        logit    = logit(p_add) + excess

    `excess` is then the model's own additive-excess -- the ML analogue of RERI -- and it is the
    quantity to RANK CANDIDATES BY. A pair that scores high only because one of its drugs is
    dangerous gets a high logit and a near-zero excess, and is correctly not proposed as a
    discovery.

    INPUT LAYOUT
    ------------
    [ pair_part (in_dim - 2*solo_dim) | solo_A (solo_dim) | solo_B (solo_dim) ]
    The encoder appends the two per-drug intrinsic blocks; see SumGNNEncoder.solo_dim. s_A must be
    a function of A ALONE or the subtraction is a leak, not a decomposition, which is why those
    blocks are node_emb+feat_proj and never the pair readout.

    NUMERICS
    --------
    w = softplus(s_A) + softplus(s_B) = -log(1 - p_add) >= 0, and
    logit(p_add) = w + log(-expm1(-w)).
    d logit/d s_A = sigmoid(s_A)/(1 - e^-w) blows up as w -> 0 taken alone, but w >= softplus(s_A)
    and softplus(s) ~ sigmoid(s) in that limit, so the ratio tends to 1 -- the chain rule cancels
    it. The clamp is belt-and-braces for the doubly-saturated corner (both logits ~ -30), where it
    floors p_add at 1e-4 and simply stops the gradient instead of exploding it.
    """

    def __init__(self, config: Any, in_dim: int, *, solo_dim: Optional[int] = None,
                 **kwargs: Any) -> None:
        super().__init__(config, in_dim, **kwargs)
        dc = config.decoder_cfg
        sd = int(solo_dim if solo_dim is not None else getattr(config, "hidden", 0) or 0)
        if sd <= 0 or in_dim <= 2 * sd:
            raise ValueError(
                f"additive decoder needs the encoder's two solo blocks appended to pair_repr "
                f"(in_dim={in_dim}, solo_dim={sd}). Turn the encoder's solo head on "
                f"(--additive-head sets both).")
        self.solo_dim = sd
        self.pair_dim = in_dim - 2 * sd
        # ONE shared solo head applied to A and to B: "does this drug cause axis k" is the same
        # question either way, and sharing makes s_A and s_B commensurable, which the noisy-OR
        # combination assumes.
        self.solo_net = nn.Sequential(nn.Linear(sd, max(sd, 32)), nn.ReLU(),
                                      nn.Dropout(dc.dropout),
                                      nn.Linear(max(sd, 32), self.out_features))
        dims = [self.pair_dim] + list(dc.hidden_dims)
        layers = []
        for a, b in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(a, b), nn.ReLU(), nn.Dropout(dc.dropout)]
        layers += [nn.Linear(dims[-1], self.out_features)]
        self.excess_net = nn.Sequential(*layers)
        # Start with zero excess so the model begins as a PURE additive baseline and has to earn
        # every interaction claim. Same zero-init-last-layer discipline as the qattn gate.
        nn.init.zeros_(self.excess_net[-1].weight)
        nn.init.zeros_(self.excess_net[-1].bias)
        self.last_parts: Optional[dict] = None

    def forward(self, pair_repr: torch.Tensor) -> torch.Tensor:
        pd, sd = self.pair_dim, self.solo_dim
        pair_part = pair_repr[:, :pd]
        sA = self.solo_net(pair_repr[:, pd:pd + sd])            # [B, K]
        sB = self.solo_net(pair_repr[:, pd + sd:pd + 2 * sd])   # [B, K]
        excess = self.excess_net(pair_part)                     # [B, K]
        w = (nn.functional.softplus(sA) + nn.functional.softplus(sB)).clamp(min=1e-4)
        logit_add = w + torch.log(-torch.expm1(-w))
        # Kept for the auxiliary SIDER loss and for ranking candidates by `excess` at inference.
        # detach() is NOT applied: the trainer needs the graph to backprop the solo supervision.
        self.last_parts = {"solo_head": sA, "solo_tail": sB,
                           "excess": excess, "logit_add": logit_add}
        return logit_add + excess
