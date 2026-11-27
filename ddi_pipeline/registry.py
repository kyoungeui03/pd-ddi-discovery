"""
registry.py — the swap-by-name backbone for pluggable components.

Three independent registries: FEATURIZER, ENCODER, DECODER. Each is a name -> class
map populated by a decorator (`@register_featurizer("offline_hash")`, etc.) and
read by a `build_*` factory that the pipeline calls with a PipelineConfig.

This is the ONE place that knows how a name maps to a class, so adding a GCN encoder
or a contrastive decoder is: (1) write the class in its own file, (2) decorate it,
(3) ensure the file is imported (see `autoload`). No other file changes.

The registries store CLASSES (not instances) so build_* can pass config + kwargs.
We keep the registry torch-free; concrete components import torch themselves.
"""
from __future__ import annotations

import importlib
from typing import Any, Callable, Dict, Type, TYPE_CHECKING

from .config import N_ADE_AXES     # RUNTIME import: used as the axis-count fallback in build_encoder

if TYPE_CHECKING:  # avoid importing config at module load is fine, but keep typing tidy
    from .config import PipelineConfig, N_ADE_AXES

# --------------------------------------------------------------------------- #
# Internal stores. Values are classes; we don't constrain the base type here to
# keep the registry decoupled (interfaces live in interfaces.py). Concrete classes
# SHOULD subclass the matching ABC, but the registry only requires callability.
# --------------------------------------------------------------------------- #
FEATURIZER_REGISTRY: Dict[str, Type[Any]] = {}
ENCODER_REGISTRY: Dict[str, Type[Any]] = {}
DECODER_REGISTRY: Dict[str, Type[Any]] = {}


def _make_register(store: Dict[str, Type[Any]], kind: str) -> Callable:
    def register(name: str) -> Callable[[Type[Any]], Type[Any]]:
        def deco(cls: Type[Any]) -> Type[Any]:
            key = name.lower()
            if key in store and store[key] is not cls:
                # tolerate the `python -m pkg.module` double-import (same class imported
                # once as __main__ and once as pkg.module): same qualname -> overwrite.
                if getattr(store[key], "__qualname__", None) != getattr(cls, "__qualname__", None):
                    raise KeyError(
                        f"{kind} name {name!r} already registered to {store[key]!r}")
            store[key] = cls
            # stash the canonical name on the class for round-trip/logging
            setattr(cls, "_registry_name", key)
            return cls
        return deco
    return register


register_featurizer = _make_register(FEATURIZER_REGISTRY, "featurizer")
register_encoder = _make_register(ENCODER_REGISTRY, "encoder")
register_decoder = _make_register(DECODER_REGISTRY, "decoder")


def _lookup(store: Dict[str, Type[Any]], kind: str, name: str) -> Type[Any]:
    key = name.lower()
    if key not in store:
        raise KeyError(
            f"unknown {kind} {name!r}. registered: {sorted(store)}")
    return store[key]


# --------------------------------------------------------------------------- #
# build_* factories. They take (config, **extra) and instantiate. By convention a
# component __init__ accepts (config, **component_kwargs). The factory merges the
# config's *_kwargs dict with any explicit extra kwargs (extra wins).
# --------------------------------------------------------------------------- #
def build_featurizer(config: "PipelineConfig", **extra: Any):
    cls = _lookup(FEATURIZER_REGISTRY, "featurizer", config.featurizer)
    kwargs = {**config.featurizer_kwargs, **extra}
    return cls(config, **kwargs)


def build_encoder(config: "PipelineConfig", graph: Any, **extra: Any):
    """Instantiate the configured encoder, threading graph-derived sizes
    (num_nodes, num_relations, node_feat_dim) AND the faithful-EmerGNN propagation
    layout (num_drugs, all_rel_prop, feat_mode) so the encoder never recomputes them.
    Baseline encoders accept and ignore the extras via **kwargs."""
    cls = _lookup(ENCODER_REGISTRY, "encoder", config.encoder)
    num_base = (graph.relation_vocab.num_base if hasattr(graph, "relation_vocab")
                else int(graph.num_relations) // 2)
    sizes = dict(num_nodes=int(graph.num_nodes),
                 num_relations=int(graph.num_relations),
                 node_feat_dim=int(config.emb_dim),
                 num_drugs=int(graph.num_drugs),
                 all_rel_prop=2 * num_base + 2,
                 feat_mode=getattr(config, "emergnn_feat", "E"),
                 # E1: size of the per-axis embedding table. Threaded here (not passed by every
                 # call site) so gen/eval/bench construct an encoder identical to training's.
                 n_axes=int(getattr(config, "n_ade_axes", N_ADE_AXES)),
                 # EXPERIMENT D: the per-type input projection needs to know which type
                 # each node is. GraphData already carries both, so nothing is recomputed.
                 num_node_types=int(len(getattr(graph, "node_type_names", []) or [])),
                 node_type=getattr(graph, "node_type", None),
                 # Relation NAMES, not just counts: --sumgnn-target-feat has to tell
                 # DRG-GEN::* (protein targets) apart from DRG-DIS::* (indications, a
                 # co-prescription confounder) and DRG-PHE::ADVERSE_DRUG_REACTION (the
                 # solo-ADE evidence behind the 'obvious' slice). Ids alone cannot.
                 relation_base_names=tuple(getattr(getattr(graph, "relation_vocab", None),
                                                   "base_names", ()) or ()))
    kwargs = {**config.encoder_kwargs, **sizes, **extra}
    return cls(config, **kwargs)


def build_decoder(config: "PipelineConfig", in_dim: int,
                  axis_text_emb: Any = None, **extra: Any):
    """Instantiate the configured decoder with in_dim from encoder.out_dim. Asserts
    the decoder emits exactly n_ade_axes logits (no axis-width drift)."""
    cls = _lookup(DECODER_REGISTRY, "decoder", config.decoder)
    kwargs = {**config.decoder_kwargs, **extra}
    if axis_text_emb is not None:
        kwargs["axis_text_emb"] = axis_text_emb
    dec = cls(config, int(in_dim), **kwargs)
    assert dec.out_features == config.n_ade_axes, (
        f"decoder out_features={dec.out_features} != n_ade_axes={config.n_ade_axes}")
    return dec


# --------------------------------------------------------------------------- #
# autoload — import the modules that DEFINE & register components so the registries
# are populated without the caller importing each file. stage0 only ships the
# featurizers; encoder/decoder modules (stage2/stage4) self-register and are added
# to this list as they land. Missing optional modules are ignored quietly so the
# package imports cleanly before later stages exist.
# --------------------------------------------------------------------------- #
_AUTOLOAD_MODULES = (
    ".featurizers",          # offline_hash, learned, (lazy) chemberta
    ".stage2_encoder",       # emergnn, gcn, distmult, rgcn, compgcn, complex
    ".stage3_fusion",        # transformer_readout, cl_head (optional add-ons)
    ".stage4_decoder",       # linear, bilinear, mlp, zeroddi_text, decagon, complex, ssiddi_rescal
    ".baselines_struct",     # ssiddi, dsnddi (KG-free, ChemBERTa-adapted)
    ".baselines_subgraph",   # sumgnn, knowddi (per-pair enclosing-subgraph)
)


def autoload(strict: bool = False) -> None:
    """Import component-defining modules to populate the registries.

    strict=False (default): silently skip modules that don't exist yet (so the
    package is usable mid-build). strict=True: re-raise unexpected import errors
    while still tolerating genuinely-absent optional modules.
    """
    pkg = __package__ or "ddi_pipeline"
    for mod in _AUTOLOAD_MODULES:
        try:
            importlib.import_module(mod, package=pkg)
        except ModuleNotFoundError as e:
            # the *target* module not existing yet is fine; a missing dep INSIDE it
            # (e.g. transformers) should not happen because featurizers import lazily.
            missing_self = e.name in (
                f"{pkg}{mod}", f"{pkg}.{mod.lstrip('.')}", mod.lstrip("."))
            if strict and not missing_self:
                raise
            continue


def list_registered() -> dict[str, list[str]]:
    return {
        "featurizers": sorted(FEATURIZER_REGISTRY),
        "encoders": sorted(ENCODER_REGISTRY),
        "decoders": sorted(DECODER_REGISTRY),
    }
