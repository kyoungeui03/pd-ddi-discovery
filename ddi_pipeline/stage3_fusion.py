"""
stage3_fusion.py — OPTIONAL add-on modules that make "add a Transformer" and "add
contrastive learning (CL)" first-class, pluggable extensions with NO change to the
Encoder/Decoder contracts. They are NOT on the default path (so the smoke stays
minimal); they wrap an encoder's EncoderOutput.

  - TransformerReadout (PathTransformerHook): self-attention over the encoder's
    representation pieces (the 4*hidden EmerGNN layout = 4 tokens of width `hidden`,
    or any tokenization), injecting global context the local flow lacks. Returns a
    refined EncoderOutput with the SAME pair_repr width (drop-in).
  - CLProjectionHead (ProjectionHead) + info_nce: a contrastive head + loss, so a CL
    objective can be added to training as an auxiliary term.

USAGE (later, without touching stage2/stage4):
    enc_out = encoder.encode_pairs(graph, h, t, node_feat=feat)
    enc_out = transformer(enc_out)            # optional global-context refinement
    logits  = decoder(enc_out.pair_repr)
    z       = cl_head(enc_out.pair_repr)      # optional CL embedding for info_nce
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .interfaces import Encoder, EncoderOutput, PathTransformerHook, ProjectionHead


class TransformerReadout(PathTransformerHook):
    """Tokenize pair_repr into `n_tokens` tokens and run a TransformerEncoder over
    them (global self-attention), then flatten back to the original width."""

    def __init__(self, in_dim: int, n_tokens: int = 4, n_heads: int = 2,
                 ff_mult: int = 2, n_layers: int = 1, dropout: float = 0.0) -> None:
        super().__init__()
        assert in_dim % n_tokens == 0, "in_dim must be divisible by n_tokens"
        self.n_tokens = n_tokens
        self.d_token = in_dim // n_tokens
        # nhead must divide d_token
        if self.d_token % n_heads != 0:
            n_heads = 1
        layer = nn.TransformerEncoderLayer(
            d_model=self.d_token, nhead=n_heads,
            dim_feedforward=self.d_token * ff_mult, dropout=dropout,
            batch_first=True)
        self.tr = nn.TransformerEncoder(layer, num_layers=n_layers)

    def forward(self, enc_out: EncoderOutput) -> EncoderOutput:
        x = enc_out.pair_repr                         # [B, in_dim]
        B = x.shape[0]
        tok = x.view(B, self.n_tokens, self.d_token)  # [B, T, d]
        ref = self.tr(tok).reshape(B, self.n_tokens * self.d_token)
        return EncoderOutput(pair_repr=ref, node_states=enc_out.node_states,
                             node_states_rev=enc_out.node_states_rev, aux=enc_out.aux)


class CLProjectionHead(ProjectionHead):
    """Projection head for contrastive learning. Returns L2-normalized embeddings."""

    def __init__(self, in_dim: int, proj_dim: int = 32, hidden: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(),
                                 nn.Linear(hidden, proj_dim))

    def forward(self, pair_repr: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(pair_repr), dim=-1)


def info_nce(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.2) -> torch.Tensor:
    """Symmetric InfoNCE (NT-Xent) over two L2-normalized views [B, d]."""
    B = z1.shape[0]
    logits = (z1 @ z2.t()) / temperature                       # [B, B]
    target = torch.arange(B, device=z1.device)
    return 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.t(), target))


def supcon_loss(z: torch.Tensor, pos_mask: torch.Tensor, temperature: float = 0.2) -> torch.Tensor:
    """Supervised contrastive loss (Khosla et al. 2020) over L2-normalized z:[B, d].
    pos_mask:[B, B] bool — True where rows i,j are same-class positives (here: share >=1 ADE
    axis). Self-pairs are excluded from BOTH numerator and denominator; anchors with no positive
    are skipped. Pulls same-mechanism pairs together and pushes different-mechanism apart, which
    de-correlates the representation from shared-DDI-neighbor count (tautology) and spreads the
    scores off the saturation ceiling (calibration). Returns a 0-grad-safe scalar."""
    B = z.shape[0]
    self_mask = torch.eye(B, dtype=torch.bool, device=z.device)
    sim = (z @ z.t()) / temperature                            # [B, B]
    sim = sim - sim.max(dim=1, keepdim=True).values.detach()   # numerical stability
    exp_sim = torch.exp(sim.masked_fill(self_mask, torch.finfo(sim.dtype).min))
    log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True).clamp_min(1e-12))
    pos = pos_mask & (~self_mask)
    pos_count = pos.sum(dim=1)
    valid = pos_count > 0
    if int(valid.sum()) == 0:
        return z.sum() * 0.0                                   # keeps the graph connected
    mean_log_prob_pos = (pos.float() * log_prob).sum(dim=1)[valid] / pos_count[valid].clamp_min(1).float()
    return -mean_log_prob_pos.mean()


class FusedEncoder(Encoder):
    """Wraps a base Encoder + a PathTransformerHook so the Transformer readout is applied
    TRANSPARENTLY inside encode_pairs. Every scoring path (training, eval_split, InferenceEngine)
    calls encode_pairs, so all of them get the SAME refined pair_repr with NO edits to
    eval_suite/stage6. out_dim is unchanged (the readout preserves width), so the decoder sizing
    and the checkpoint drift-guards (out_dim / encoder_name) still match. Flow internals for
    stage7 path-explanation live on `.base` (the readout is post-flow, so explanation uses base)."""

    def __init__(self, base: Encoder, transformer: PathTransformerHook) -> None:
        nn.Module.__init__(self)                               # skip Encoder.__init__ arg reqs
        self.base = base
        self.transformer = transformer

    @property
    def out_dim(self) -> int:
        return int(self.base.out_dim)

    @property
    def axis_conditioned(self) -> bool:
        return bool(getattr(self.base, "axis_conditioned", False))

    def encode_pairs(self, graph, heads, tails, node_feat=None, axes=None) -> EncoderOutput:
        # Forward `axes` ONLY to a base that understands it, so this wrapper still composes with
        # the baselines (gcn/knowddi/...) whose encode_pairs has the 4-argument signature.
        if axes is not None and getattr(self.base, "axis_conditioned", False):
            out = self.base.encode_pairs(graph, heads, tails, node_feat=node_feat, axes=axes)
        else:
            out = self.base.encode_pairs(graph, heads, tails, node_feat=node_feat)
        return self.transformer(out)

    def set_sample_seed(self, value: int) -> None:
        """Forward the trainer's per-step subgraph-sampler seed to the wrapped base encoder.
        Same reason as reset_pass_cache below: nn.Module.__getattr__ forwards submodules and
        parameters, NOT methods, so without this passthrough the seed would silently stay 0 and
        the sampler would stay frozen for the whole run."""
        base_set = getattr(self.base, "set_sample_seed", None)
        if callable(base_set):
            base_set(value)

    def reset_pass_cache(self) -> None:
        """Forward the trainer's per-batch cache-invalidation hook to the wrapped base encoder.
        Without this passthrough, wrapping a memoizing encoder (knowddi) in the Transformer would
        silently skip the reset -- nn.Module.__getattr__ forwards submodules/params, not methods --
        so the memoized pair-independent pass would be reused across optimizer steps and backward
        would hit an already-freed graph ('backward through the graph a second time')."""
        base_reset = getattr(self.base, "reset_pass_cache", None)
        if callable(base_reset):
            base_reset()


def build_fusion(config, in_dim: int):
    """Build (transformer, cl_head) from config.fusion; either may be None. Centralized so
    training and inference construct IDENTICAL modules. n_tokens is snapped to a divisor of
    in_dim (falling back 4 -> 2 -> 1) so the readout never asserts on an odd width."""
    fc = getattr(config, "fusion", None)
    transformer = cl_head = None
    if fc is not None and bool(getattr(fc, "use_transformer", False)):
        # BLOCK-ALIGNED tokenization: EmerGNN pair_repr is (2 in M-mode = [head_hid; tail_hid], 4 in
        # E-mode) blocks each of width `hidden`. One token per block keeps tokens semantically
        # meaningful; divisibility-only snapping gave 4 tokens of 64 at h128-M (out_dim 256), which
        # BISECTS each 128-d head/tail block into arbitrary halves. Fall back to a divisor if hidden
        # is unknown, and WARN loudly whenever d_token != hidden so mis-alignment is never silent.
        hidden = int(getattr(config, "hidden", 0) or 0)
        if hidden > 0 and in_dim % hidden == 0:
            n_tokens = in_dim // hidden
        else:
            n_tokens = next((t for t in (int(fc.tr_n_tokens), 4, 2, 1) if t > 0 and in_dim % t == 0), 1)
        if hidden > 0 and (in_dim // n_tokens) != hidden:
            print(f"[fusion] WARNING TransformerReadout d_token={in_dim // n_tokens} != hidden={hidden} "
                  f"(tokens NOT block-aligned, in_dim={in_dim})", flush=True)
        elif n_tokens != int(fc.tr_n_tokens):
            print(f"[fusion] TransformerReadout n_tokens {fc.tr_n_tokens}->{n_tokens} "
                  f"(block-aligned to hidden={hidden}, in_dim={in_dim})", flush=True)
        transformer = TransformerReadout(in_dim, n_tokens=n_tokens, n_heads=int(fc.tr_n_heads),
                                         ff_mult=int(fc.tr_ff_mult), n_layers=int(fc.tr_layers),
                                         dropout=float(fc.tr_dropout))
    if fc is not None and bool(getattr(fc, "use_cl", False)):
        cl_head = CLProjectionHead(in_dim, proj_dim=int(fc.cl_proj_dim))
    return transformer, cl_head


def _selftest() -> None:
    B, in_dim = 6, 64
    pr = torch.randn(B, in_dim, requires_grad=True)
    eo = EncoderOutput(pair_repr=pr)
    tr = TransformerReadout(in_dim, n_tokens=4, n_heads=2)
    refined = tr(eo)
    assert refined.pair_repr.shape == (B, in_dim), refined.pair_repr.shape
    head = CLProjectionHead(in_dim, proj_dim=16)
    z1, z2 = head(refined.pair_repr), head(refined.pair_repr)
    loss = info_nce(z1, z2)
    loss.backward()
    assert torch.isfinite(loss) and pr.grad is not None

    # supcon: same-class rows (share an axis) pull together; grad flows; empty-positive safe
    z = F.normalize(torch.randn(B, 16, requires_grad=True), dim=-1)
    axis = torch.tensor([[1, 0], [1, 0], [0, 1], [0, 1], [1, 1], [0, 0]]).float()
    pos_mask = (axis @ axis.t()) > 0
    sc = supcon_loss(z, pos_mask)
    sc.backward()
    assert torch.isfinite(sc)
    no_pos = supcon_loss(F.normalize(torch.randn(3, 16), dim=-1),
                         torch.zeros(3, 3, dtype=torch.bool))
    assert float(no_pos) == 0.0, no_pos

    # FusedEncoder: transparent readout, out_dim preserved, encode_query routes through it
    class _Base(Encoder):
        def __init__(self):
            nn.Module.__init__(self)
            self.lin = nn.Linear(4, in_dim)
        @property
        def out_dim(self): return in_dim
        def encode_pairs(self, graph, heads, tails, node_feat=None):
            x = self.lin(torch.ones(len(heads), 4))
            return EncoderOutput(pair_repr=x)
    fused = FusedEncoder(_Base(), TransformerReadout(in_dim, n_tokens=4, n_heads=2))
    o1 = fused.encode_pairs(None, torch.arange(B), torch.arange(B))
    o2 = fused.encode_query(None, torch.arange(B), torch.arange(B))
    assert o1.pair_repr.shape == (B, in_dim) == o2.pair_repr.shape and fused.out_dim == in_dim

    # build_fusion honors flags + snaps n_tokens to a divisor of an odd width (no assert)
    class _Cfg:
        class fusion:
            use_transformer, use_cl = True, True
            tr_n_tokens, tr_n_heads, tr_layers, tr_ff_mult, tr_dropout = 4, 2, 1, 2, 0.0
            cl_proj_dim, cl_temperature, cl_weight = 16, 0.2, 0.1
    t_odd, h_odd = build_fusion(_Cfg, 30)
    assert t_odd is not None and h_odd is not None
    print("[stage3] OK Transformer readout + CL head + info_nce + supcon + FusedEncoder + build_fusion")


if __name__ == "__main__":
    _selftest()
