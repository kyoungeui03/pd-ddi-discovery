"""
interfaces.py — THE single source of truth for cross-stage contracts. Every
pluggable component subclasses one of these ABCs; no stage redefines them.

Unified contracts (resolving the earlier 4-encoder / 2-decoder divergence):
  Featurizer.forward(graph)            -> (features[N,emb_dim], mask[N])
  Encoder.encode_pairs(graph,h,t,...)  -> EncoderOutput(pair_repr[B,out_dim], ...)
  Decoder.forward(pair_repr[B,in_dim]) -> logits[B,n_ade_axes]   (RAW logits)

All are nn.Modules so they hold learnable params and compose. A future Transformer
readout subclasses PathTransformerHook; a contrastive head subclasses ProjectionHead
— neither changes these signatures.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Optional, Tuple, TYPE_CHECKING

import torch
import torch.nn as nn

if TYPE_CHECKING:
    from .config import PipelineConfig


class Featurizer(ABC, nn.Module):
    """Node ids -> [N, emb_dim] init features + a real/fallback mask.

    forward(graph) -> (features[N,emb_dim] float, mask[N] bool). Non-drug nodes may
    be zeros (mask False). Must be deterministic given config.seed.
    """

    def __init__(self, config: "PipelineConfig", **kwargs: Any) -> None:
        super().__init__()
        self.config = config
        self.out_dim: int = int(config.emb_dim)

    @abstractmethod
    def forward(self, graph: Any) -> Tuple[torch.Tensor, torch.Tensor]:
        ...


@dataclass(frozen=True)
class EncoderOutput:
    """What every Encoder returns. pair_repr is the only required field; the rest let
    richer encoders expose internals (for a Transformer readout / CL head) without
    changing the contract."""
    pair_repr: torch.Tensor                          # [B, out_dim]
    node_states: Optional[torch.Tensor] = None       # [N, B, hidden] (flow encoders)
    node_states_rev: Optional[torch.Tensor] = None
    aux: Optional[dict] = None


class Encoder(ABC, nn.Module):
    """Query-conditioned link encoder (EmerGNN/GCN/...). Swappable behind one method.

    __init__(config, num_nodes, num_relations, node_feat_dim, **kwargs)
    out_dim          : width of pair_repr (read by build_decoder to size the decoder)
    encode_pairs(graph, heads[B], tails[B], node_feat=None) -> EncoderOutput

    LEAKAGE NOTE: the support graph passed in contains NO drug_drug edges (those are
    targets), so there is no per-query target edge to mask at the graph level. The
    training stage additionally removes held-out drugs' edges for inductive splits.
    """

    def __init__(self, config: "PipelineConfig", num_nodes: int, num_relations: int,
                 node_feat_dim: int, **kwargs: Any) -> None:
        super().__init__()
        self.config = config
        self.num_nodes = int(num_nodes)
        self.num_relations = int(num_relations)
        self.node_feat_dim = int(node_feat_dim)

    @property
    @abstractmethod
    def out_dim(self) -> int:
        ...

    @abstractmethod
    def encode_pairs(self, graph: Any, heads: torch.Tensor, tails: torch.Tensor,
                     node_feat: Optional[torch.Tensor] = None, **kwargs: Any) -> EncoderOutput:
        """**kwargs so an axis-conditioned encoder (E1) can accept `axes=` without breaking the
        baselines, whose implementations keep the 4-argument form and simply never receive it."""
        ...

    def encode_query(self, graph: Any, src_idx: torch.Tensor, tail_idx: torch.Tensor,
                     node_feat: Optional[torch.Tensor] = None) -> EncoderOutput:
        """Alias used by stage6 inference; identical semantics to encode_pairs."""
        return self.encode_pairs(graph, src_idx, tail_idx, node_feat=node_feat)


class Decoder(ABC, nn.Module):
    """pair_repr[B,in_dim] -> RAW logits[B, n_ade_axes] (no sigmoid).

    __init__(config, in_dim, **kwargs); out_features == config.n_ade_axes.
    """

    def __init__(self, config: "PipelineConfig", in_dim: int, **kwargs: Any) -> None:
        super().__init__()
        self.config = config
        self.in_dim = int(in_dim)
        self._out_features = int(config.n_ade_axes)

    @property
    def out_features(self) -> int:
        return self._out_features

    @abstractmethod
    def forward(self, pair_repr: torch.Tensor) -> torch.Tensor:
        ...


class PathTransformerHook(ABC, nn.Module):
    """Optional post-encoder module (e.g. a Transformer over node/path states).
    forward(enc_out) -> EncoderOutput (typically with a refined pair_repr)."""

    @abstractmethod
    def forward(self, enc_out: EncoderOutput) -> EncoderOutput:
        ...


class ProjectionHead(ABC, nn.Module):
    """Optional contrastive-learning projection head. forward(pair_repr)->[B,proj]."""

    @abstractmethod
    def forward(self, pair_repr: torch.Tensor) -> torch.Tensor:
        ...
