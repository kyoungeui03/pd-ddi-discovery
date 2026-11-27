"""
ddi_pipeline — modular, swappable EmerGNN-over-OptimusKG pipeline for discovering
novel pharmacodynamic drug-drug interaction -> specific-ADE candidates.

One file per stage:
  config.py        — PipelineConfig (+ TrainConfig/DecoderConfig/LossConfig/InferConfig)
  registry.py      — register_*/build_* swap-by-name registries
  interfaces.py    — Featurizer / Encoder / Decoder ABCs + EncoderOutput + hooks
  graph_types.py   — SupportGraph / NodeIndex / QueryBatch (the graph contract)
  utils.py         — seeding, local RNGs, canonical_pair, AP, atomic write
  featurizers.py   — offline_hash / learned / chemberta
  stage0_data.py   — DATA: OptimusKG -> GraphData + LabelSet + known/profile/dates
  stage1_split.py  — SPLIT + PU negative sampling + QueryBatch assembly
  stage2_encoder.py— EmerGNN flow encoder + GCN (pluggable)
  stage3_fusion.py — optional Transformer readout + CL head (add-ons)
  stage4_decoder.py— bilinear / mlp / zeroddi_text (pluggable)
  stage5_train.py  — masked losses + Trainer (leakage-safe)
  stage6_infer.py  — discovery candidate generation + ranking
  smoke_e2e.py     — end-to-end smoke chaining ALL real stages
"""
from __future__ import annotations

from .config import (PipelineConfig, N_ADE_AXES, EMERGNN_SWEEP_SPACE,
                     TrainConfig, DecoderConfig, LossConfig, InferConfig)
from .stage7_interpret import explain_pair, explain_candidates, beam_search_paths
from .stage6_infer import run_stage6_infer, run_full_discovery
from .registry import (
    register_featurizer, register_encoder, register_decoder,
    build_featurizer, build_encoder, build_decoder,
    autoload, list_registered,
)
from .interfaces import Featurizer, Encoder, Decoder, EncoderOutput
from .graph_types import SupportGraph, NodeIndex, QueryBatch
from .stage0_data import (
    load_stage0, Stage0Bundle, GraphData, LabelSet, RelationVocab, validate_bundle,
)
from .propagation_kg import (
    PropagationKG, generalized_rspmm, rel_layout, build_skeleton,
    make_split_kgs, make_fact_query_split, rebuild_train_kg, lift_support_to_prop,
    connectivity_strata_masks,
    SubgraphPropagationKG, LocalSubgraph, extract_batch_subgraph,
)
from .eval_suite import (
    run_eval_suite, eval_split, per_axis_metrics, ranking_metrics, roc_auc_score_np,
    discovery_eval,
)
from .propagation_kg import build_serve_kg
from .checkpoint import (
    save_checkpoint, load_checkpoint, restore_into, resume, graph_fingerprint, JsonlLogger,
)

__all__ = [
    "PipelineConfig", "N_ADE_AXES", "EMERGNN_SWEEP_SPACE", "TrainConfig", "DecoderConfig",
    "LossConfig", "InferConfig",
    "explain_pair", "explain_candidates", "beam_search_paths",
    "run_stage6_infer", "run_full_discovery",
    "register_featurizer", "register_encoder", "register_decoder",
    "build_featurizer", "build_encoder", "build_decoder",
    "autoload", "list_registered",
    "Featurizer", "Encoder", "Decoder", "EncoderOutput",
    "SupportGraph", "NodeIndex", "QueryBatch",
    "load_stage0", "Stage0Bundle", "GraphData", "LabelSet", "RelationVocab",
    "validate_bundle",
    "PropagationKG", "generalized_rspmm", "rel_layout", "build_skeleton",
    "make_split_kgs", "make_fact_query_split", "rebuild_train_kg", "lift_support_to_prop",
    "connectivity_strata_masks", "SubgraphPropagationKG", "LocalSubgraph", "extract_batch_subgraph",
    "run_eval_suite", "eval_split", "per_axis_metrics", "ranking_metrics", "roc_auc_score_np",
    "discovery_eval", "build_serve_kg",
    "save_checkpoint", "load_checkpoint", "restore_into", "resume", "graph_fingerprint",
    "JsonlLogger",
]
