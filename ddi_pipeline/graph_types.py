"""
graph_types.py — the ONE graph contract stages 2/3/5/6 bind to.

SupportGraph wraps the stage0 edge tensors and exposes BOTH a triplet view
(edge_src/edge_dst/edge_rel) and an edge_index[2,E]+edge_type[E] view, so an encoder
can use whichever it prefers. It also provides:
  - assert_no_drug_drug(): the support graph must never contain a drug-drug edge
    (those are prediction targets; a drug-drug edge = both endpoints < num_drugs).
  - subgraph_without_drugs(heldout): remove edges incident to held-out drugs, for
    inductive (S1/S2) training where emerging drugs' DDI edges aren't yet known.
    (Their biomedical edges ARE removed at train time and RESTORED at eval time.)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch


@dataclass
class SupportGraph:
    edge_src: torch.Tensor      # Long [E]
    edge_dst: torch.Tensor      # Long [E]
    edge_rel: torch.Tensor      # Long [E]
    num_nodes: int
    num_relations: int
    num_drugs: int

    # --- views ---
    @property
    def num_edges(self) -> int:
        return int(self.edge_src.shape[0])

    @property
    def edge_index(self) -> torch.Tensor:
        return torch.stack([self.edge_src, self.edge_dst], dim=0)

    @property
    def edge_type(self) -> torch.Tensor:
        return self.edge_rel

    @property
    def device(self) -> torch.device:
        return self.edge_src.device

    # --- constructors ---
    @classmethod
    def from_graphdata(cls, g) -> "SupportGraph":
        return cls(
            edge_src=g.edge_src, edge_dst=g.edge_dst, edge_rel=g.edge_rel,
            num_nodes=int(g.num_nodes), num_relations=int(g.num_relations),
            num_drugs=int(g.num_drugs),
        )

    # --- invariants / ops ---
    def assert_no_drug_drug(self) -> None:
        if self.num_edges == 0:
            return
        both_drug = (self.edge_src < self.num_drugs) & (self.edge_dst < self.num_drugs)
        n = int(both_drug.sum())
        assert n == 0, f"support graph contains {n} drug-drug edges (label leakage)"

    def subgraph_without_drugs(self, heldout) -> "SupportGraph":
        """Return a view with every edge incident to a held-out drug removed."""
        if not heldout or self.num_edges == 0:
            return self
        held = torch.as_tensor(sorted(int(d) for d in heldout),
                               dtype=torch.long, device=self.device)
        bad = torch.isin(self.edge_src, held) | torch.isin(self.edge_dst, held)
        keep = ~bad
        return SupportGraph(
            edge_src=self.edge_src[keep], edge_dst=self.edge_dst[keep],
            edge_rel=self.edge_rel[keep], num_nodes=self.num_nodes,
            num_relations=self.num_relations, num_drugs=self.num_drugs,
        )

    def to(self, device) -> "SupportGraph":
        return SupportGraph(
            edge_src=self.edge_src.to(device), edge_dst=self.edge_dst.to(device),
            edge_rel=self.edge_rel.to(device), num_nodes=self.num_nodes,
            num_relations=self.num_relations, num_drugs=self.num_drugs,
        )


@dataclass
class NodeIndex:
    """id <-> contiguous index, with drug-prefix knowledge (drugs occupy [0,num_drugs))."""
    id_to_index: dict
    index_to_id: list
    num_drugs: int

    @classmethod
    def from_graphdata(cls, g) -> "NodeIndex":
        return cls(id_to_index=g.id_to_index, index_to_id=g.index_to_id,
                   num_drugs=int(g.num_drugs))

    def drug_idx(self, drug_id: str) -> int:
        i = self.id_to_index[drug_id]
        if i >= self.num_drugs:
            raise KeyError(f"{drug_id!r} is not a drug node")
        return i

    def is_drug(self, idx: int) -> bool:
        return 0 <= int(idx) < self.num_drugs


@dataclass
class QueryBatch:
    """A batch of (head,tail) link queries with multi-label targets + per-axis mask.

    head/tail : Long [B] drug node indices (CANONICAL order: head < tail)
    y         : Float [B, 34]  target (1 positive axis, 0 confident negative)
    label_mask: Float [B, 34]  1 = supervised cell, 0 = unknown (PU) -> excluded
    is_pos    : Bool  [B]      whether the row is a positive pair
    """
    head: torch.Tensor
    tail: torch.Tensor
    y: torch.Tensor
    label_mask: torch.Tensor
    is_pos: torch.Tensor
    paired_pos_row: Optional[torch.Tensor] = None   # Long[n_neg]: each neg's positive row (faithful BCE)

    @property
    def size(self) -> int:
        return int(self.head.shape[0])

    def to(self, device) -> "QueryBatch":
        ppr = None if self.paired_pos_row is None else self.paired_pos_row.to(device)
        return QueryBatch(self.head.to(device), self.tail.to(device),
                          self.y.to(device), self.label_mask.to(device),
                          self.is_pos.to(device), ppr)
