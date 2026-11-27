"""
featurizers.py — node Featurizer implementations (stage0 ships these).

All produce a [num_nodes, emb_dim] init-feature matrix + a [num_nodes] real/fallback
mask, over the SHARED contiguous node index space. Only DRUG nodes carry chemistry
features; non-drug nodes (gene/disease/...) get zeros (mask False) and are meant to
be combined with a learned embedding inside the encoder.

Registered names:
  - "offline_hash" : deterministic SMILES hashed-random-projection. NO downloads,
                     NO transformers. The smoke/default featurizer.
  - "learned"      : pure nn.Embedding over node indices (ignores SMILES). Useful as
                     a baseline / when chemistry is irrelevant.
  - "chemberta"    : ChemBERTa(SMILES) via transformers, LAZY-imported; refuses to
                     run offline. Falls back is the CALLER's choice (pick offline_hash).

Swapping featurizer = change config.featurizer. Adding one = new @register_featurizer
class here (or any imported module).
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn as nn

from .interfaces import Featurizer
from .registry import register_featurizer
from .utils import hashed_random_projection

if TYPE_CHECKING:
    from .config import PipelineConfig
    from .stage0_data import GraphData


@register_featurizer("offline_hash")
class OfflineHashFeaturizer(Featurizer):
    """Deterministic, download-free SMILES -> emb_dim via hashed random projection.

    For each DRUG node with a SMILES, project the SMILES string to emb_dim and write
    that row; drugs without SMILES and all non-drug nodes get a zero row + mask False.
    Stateless (no learnable params) so it's a stable, reproducible init.
    """

    def __init__(self, config: "PipelineConfig", n_active: int = 16, **kwargs) -> None:
        super().__init__(config, **kwargs)
        self.n_active = int(n_active)

    @torch.no_grad()
    def forward(self, graph: "GraphData") -> tuple[torch.Tensor, torch.Tensor]:
        n = graph.num_nodes
        feats = np.zeros((n, self.out_dim), dtype=np.float32)
        mask = np.zeros(n, dtype=bool)
        # graph.drug_node_indices: LongTensor of node indices that are drugs.
        # graph.drug_smiles: list[str|None] aligned to graph.drug_node_indices.
        for node_idx, smi in zip(graph.drug_node_indices.tolist(), graph.drug_smiles):
            if smi:
                feats[node_idx] = hashed_random_projection(
                    smi, self.out_dim, self.n_active)
                mask[node_idx] = True
        return (torch.from_numpy(feats),
                torch.from_numpy(mask))


@register_featurizer("learned")
class LearnedEmbeddingFeaturizer(Featurizer):
    """Pure learned embedding over the node index space. Ignores SMILES entirely.
    Mask is all-True (every node has a 'real' learned vector)."""

    def __init__(self, config: "PipelineConfig", **kwargs) -> None:
        super().__init__(config, **kwargs)
        self._num_nodes: int | None = None
        self.embedding: nn.Embedding | None = None  # lazily sized to graph

    def _ensure(self, num_nodes: int, device) -> None:
        if self.embedding is None:
            self._num_nodes = num_nodes
            self.embedding = nn.Embedding(num_nodes, self.out_dim).to(device)
            # Seed from config.seed via a local generator so two builds are identical
            # (honors the Featurizer determinism contract; verified in smoke).
            gen = torch.Generator(device="cpu").manual_seed(int(self.config.seed))
            w = torch.empty(num_nodes, self.out_dim)
            nn.init.normal_(w, std=0.1, generator=gen)
            with torch.no_grad():
                self.embedding.weight.copy_(w.to(device))
        elif self._num_nodes != num_nodes:
            raise ValueError(
                f"LearnedEmbeddingFeaturizer sized for {self._num_nodes} nodes, "
                f"got graph with {num_nodes}")

    def forward(self, graph: "GraphData") -> tuple[torch.Tensor, torch.Tensor]:
        dev = graph.edge_src.device
        self._ensure(graph.num_nodes, dev)
        idx = torch.arange(graph.num_nodes, device=dev)
        feats = self.embedding(idx)
        mask = torch.ones(graph.num_nodes, dtype=torch.bool, device=dev)
        return feats, mask


@register_featurizer("chemberta_cached")
class ChemBERTaCachedFeaturizer(Featurizer):
    """FROZEN raw ChemBERTa features loaded from a PRECOMPUTED cache (offline; never
    imports transformers). The faithful M-mode featurizer: the encoder's Went learns
    <cache_width>->n_dim, exactly like GT's frozen Morgan matrix. Width-agnostic: emb_dim
    must equal the cache's embedding width (768 for ChemBERTa-v1, 384 for ChemBERTa-2 77M-MTR).

    Cache = optimuskg/derived/chemberta*_raw.npz (scripts/precompute_chemberta.py),
    keys ids/emb[*,dim]/has. Gathered BY drug id (robust to any subset/order).
    Missing-SMILES / non-drug nodes -> zero row + mask False (their seed becomes the
    learned Went bias, faithful to GT; the mask is informational, not consumed)."""

    def __init__(self, config: "PipelineConfig", cache_path=None, **kwargs) -> None:
        super().__init__(config, **kwargs)
        self._cache_path = cache_path or config.chemberta_cache_path
        self._cache = None

    def _load(self):
        if self._cache is None:
            from pathlib import Path as _P
            p = _P(self._cache_path)
            if not p.exists():
                raise FileNotFoundError(
                    f"ChemBERTa cache not found at {p}; run "
                    f"`./.venv/bin/python scripts/precompute_chemberta.py` (online, once)")
            z = np.load(p, allow_pickle=True)
            ids = [str(x) for x in z["ids"].tolist()]
            emb = z["emb"].astype(np.float32)
            if emb.shape[1] != self.out_dim:
                raise ValueError(
                    f"chemberta_cached: config emb_dim={self.out_dim} but cache {p} has embedding "
                    f"width {emb.shape[1]}. Set emb_dim to the cache width (768=ChemBERTa-v1, "
                    f"384=ChemBERTa-2 77M-MTR), or re-run precompute for the intended backbone.")
            self._cache = ({i: r for r, i in enumerate(ids)}, emb,
                           np.asarray(z["has"], dtype=bool))
        return self._cache

    @torch.no_grad()
    def forward(self, graph: "GraphData") -> tuple[torch.Tensor, torch.Tensor]:
        id2row, emb, has = self._load()
        n = graph.num_nodes
        feats = np.zeros((n, self.out_dim), dtype=np.float32)
        mask = np.zeros(n, dtype=bool)
        for node_idx, did in zip(graph.drug_node_indices.tolist(), graph.drug_ids):
            r = id2row.get(str(did))
            if r is not None and has[r]:
                feats[node_idx] = emb[r]
                mask[node_idx] = True
        return torch.from_numpy(feats), torch.from_numpy(mask)


@register_featurizer("chemberta")
class ChemBERTaFeaturizer(Featurizer):
    """ChemBERTa(SMILES) embeddings via HuggingFace transformers (LAZY import).

    Hard-gated: raises if config.allow_model_download is False AND the model isn't
    already cached locally — we NEVER hit the network implicitly, and NEVER in smoke.
    Output is mean-pooled last-hidden-state projected to emb_dim by a learnable
    linear head (so emb_dim stays decoupled from the 768-d backbone).
    """

    def __init__(self, config: "PipelineConfig", **kwargs) -> None:
        super().__init__(config, **kwargs)
        self._loaded = False
        self.tokenizer = None
        self.backbone = None
        self.proj: nn.Linear | None = None

    def _lazy_load(self) -> None:
        if self._loaded:
            return
        try:
            from transformers import AutoModel, AutoTokenizer  # noqa: WPS433
        except ImportError as e:
            raise ImportError(
                "ChemBERTaFeaturizer requires `transformers` (not installed). Use "
                "featurizer='offline_hash' for offline/smoke runs.") from e
        local_only = not self.config.allow_model_download
        name = self.config.chemberta_model
        self.tokenizer = AutoTokenizer.from_pretrained(
            name, local_files_only=local_only)
        self.backbone = AutoModel.from_pretrained(
            name, local_files_only=local_only)
        self.backbone.eval()
        hidden = self.backbone.config.hidden_size
        self.proj = nn.Linear(hidden, self.out_dim)
        self._loaded = True

    def forward(self, graph: "GraphData") -> tuple[torch.Tensor, torch.Tensor]:
        self._lazy_load()
        dev = graph.edge_src.device
        feats = torch.zeros((graph.num_nodes, self.out_dim), device=dev)
        mask = torch.zeros(graph.num_nodes, dtype=torch.bool, device=dev)
        node_ids = graph.drug_node_indices.tolist()
        smiles = graph.drug_smiles
        keep = [(i, s) for i, s in zip(node_ids, smiles) if s]
        if not keep:
            return feats, mask
        idxs = [i for i, _ in keep]
        smis = [s for _, s in keep]
        with torch.no_grad():
            enc = self.tokenizer(smis, padding=True, truncation=True,
                                 max_length=256, return_tensors="pt").to(dev)
            out = self.backbone(**enc).last_hidden_state          # [k, T, H]
            attn = enc["attention_mask"].unsqueeze(-1).float()    # [k, T, 1]
            pooled = (out * attn).sum(1) / attn.sum(1).clamp(min=1)  # [k, H]
        proj = self.proj(pooled)                                  # [k, emb_dim]
        feats[torch.tensor(idxs, device=dev)] = proj
        mask[torch.tensor(idxs, device=dev)] = True
        return feats, mask


@register_featurizer("typed")
class TypedNodeFeaturizer(Featurizer):
    """EXPERIMENT D: features for EVERY node type, not just drugs.

    Two frozen caches laid out in DISJOINT column blocks of one matrix:

        [0 : d_drug)            drugs      ChemBERTa, exactly the rows `chemberta_cached` serves
        [d_drug : d_drug+d_txt) everything else   SapBERT text embedding of name/definition,
                                                  from scripts/build_node_features.py

    Disjoint rather than overlapping on purpose. With the per-type projection on, overlapping
    blocks would be harmless because each W_type reads only its own type's rows -- but with it
    OFF a single Linear would be handed a 384-d chemical vector and a 768-d text vector in the
    same coordinates and would quietly average two unrelated spaces. Disjoint blocks make the
    featurizer safe to use either way.

    A node absent from both caches keeps a zero row and mask False, which is what the encoder's
    missing-feature indicator reads.
    """

    def __init__(self, config: "PipelineConfig", **kwargs) -> None:
        super().__init__(config, **kwargs)
        self._drug_cache = getattr(config, "chemberta_cache_path", None)
        self._text_cache = getattr(config, "node_text_cache_path", None)
        self._loaded = None

    def _load(self):
        if self._loaded is None:
            from pathlib import Path as _P
            dp, tp = _P(self._drug_cache), _P(self._text_cache)
            for p, how in ((dp, "scripts/precompute_chemberta.py"),
                           (tp, "scripts/build_node_features.py")):
                if not p.exists():
                    raise FileNotFoundError(f"typed featurizer: missing {p}; run `{how}`")
            dz, tz = np.load(dp, allow_pickle=True), np.load(tp, allow_pickle=True)
            d_emb, t_emb = dz["emb"].astype(np.float32), tz["emb"].astype(np.float32)
            self._loaded = (
                {str(i): r for r, i in enumerate(dz["ids"].tolist())}, d_emb,
                np.asarray(dz["has"], dtype=bool),
                {str(i): r for r, i in enumerate(tz["ids"].tolist())}, t_emb,
                np.asarray(tz["has"], dtype=bool))
        return self._loaded

    @torch.no_grad()
    def forward(self, graph: "GraphData") -> tuple[torch.Tensor, torch.Tensor]:
        d_i2r, d_emb, d_has, t_i2r, t_emb, t_has = self._load()
        dd, dt = int(d_emb.shape[1]), int(t_emb.shape[1])
        width = dd + dt
        if width != self.out_dim:
            raise ValueError(
                f"typed featurizer: config emb_dim={self.out_dim} but the two caches are "
                f"{dd} (drug) + {dt} (text) = {width}. Set emb_dim={width}.")
        n = graph.num_nodes
        feats = np.zeros((n, width), dtype=np.float32)
        mask = np.zeros(n, dtype=bool)
        for node_idx, did in zip(graph.drug_node_indices.tolist(), graph.drug_ids):
            r = d_i2r.get(str(did))
            if r is not None and d_has[r]:
                feats[node_idx, :dd] = d_emb[r]; mask[node_idx] = True
        # index_to_id covers EVERY node, drugs included; a drug that also has a text row gets
        # both blocks filled, which is information, not a conflict.
        for node_idx, nid in enumerate(graph.index_to_id):
            r = t_i2r.get(str(nid))
            if r is not None and t_has[r]:
                feats[node_idx, dd:] = t_emb[r]; mask[node_idx] = True
        return torch.from_numpy(feats), torch.from_numpy(mask)
