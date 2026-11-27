"""
checkpoint.py — atomic checkpoint + drift-guarded restore + resume + metric logging.

A single .pt holds encoder/decoder/featurizer state, identity metadata (names, axis
order, relation order, sizes), a graph_fingerprint, the config dict, and RNG states for
exact resume; a .config.json sidecar mirrors the config for provenance.

restore_into is the DRIFT GUARD: it raises on encoder/decoder name, in/out dim,
axis-name ORDER, relation base-name ORDER, size, OR graph_fingerprint mismatch — the
fingerprint catches silent NODE re-indexing that axis/relation guards miss (would
corrupt the boundary-seed entity embedding table).
"""
from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path
from typing import Optional

import numpy as np
import torch

CKPT_FORMAT_VERSION = 1

# TRAINING-BEHAVIOR CODE REVISION. BEHAVIOR_FIELDS below guards config values, but a CODE change
# can alter the objective or the sampler with every config field untouched -- and the self-chaining
# SLURM job resumes from checkpoint.pt automatically, so such a change silently produces a model
# trained half under the old regime and half under the new. Bump this whenever a code edit changes
# what training computes; a resume across a bump then FAILS LOUDLY instead of mixing regimes.
#   1 -> 2 (audit-r8): (a) the subgraph fanout sampler was frozen at generator seed 0 for every
#          batch of every epoch and now resamples per (epoch, step, rank);
#          (b) InfoNCE partner-swap negatives are now CANONICALIZED (31.25% were encoded head>tail,
#          an orientation no positive ever has) and swap EITHER endpoint instead of always the tail.
#   2 -> 3 (2026-08-09): drop_indication_edges now ALSO removes CONTRAINDICATION (19,997 edges) —
#          after the indication and solo-ADE drops it was the only surviving drug<->disease/
#          phenotype relation, so every drug->disease->drug bridge was contraindication-shaped by
#          construction, and all 7 All-of-Us-significant pairs rode exactly that bridge with
#          mechanism_class unexplained/uncomputable. Same config value, different graph — the
#          graph_fingerprint would also trip, but this fails first with a readable reason.
BEHAVIOR_CODE_VERSION = 3


def graph_fingerprint(graph) -> str:
    h = hashlib.blake2b(digest_size=16)
    h.update("|".join(graph.index_to_id).encode("utf-8"))
    h.update(b"||")
    h.update("|".join(graph.relation_vocab.base_names).encode("utf-8"))
    h.update(f"||{graph.num_nodes}|{graph.num_drugs}".encode("utf-8"))
    # EDGE STRUCTURE: a change that leaves node ids + the relation vocab intact but alters the
    # propagation edges (e.g. biomedical self-loop removal, drop_indication_edges, pd_relation_only)
    # would otherwise be INVISIBLE here, letting a checkpoint trained on a different graph silently
    # resume. Hash the (src,dst,rel) arrays so any such change trips the drift guard on resume.
    for arr in (graph.edge_src, graph.edge_dst, graph.edge_rel):
        a = np.ascontiguousarray(arr.detach().cpu().numpy().astype(np.int64)
                                 if hasattr(arr, "detach") else np.asarray(arr, dtype=np.int64))
        h.update(f"||{a.shape[0]}".encode("utf-8"))
        h.update(a.tobytes())
    return h.hexdigest()


def label_fingerprint(bundle) -> str:
    """Hash the SUPERVISION, not the graph. graph_fingerprint covers the propagation edges, but the
    training labels live in bundle.labels and are loaded from a derived parquet that is regenerated
    whenever the labeler is fixed -- so a label-bug fix (audit-r6 C2/M1, audit-r7 direction gate)
    changed 10,707 positives while every existing checkpoint still restored CLEANLY. A self-chaining
    SLURM run would then train half on the old labels and half on the new with no warning anywhere.
    Hashing pairs + the per-pair axis matrix + the axis names makes that trip the drift guard."""
    lab = bundle.labels
    h = hashlib.blake2b(digest_size=16)
    h.update("|".join(lab.axis_names).encode("utf-8"))
    for arr in (getattr(lab, "pairs", None), getattr(lab, "labels", None)):
        if arr is None:
            continue
        a = np.ascontiguousarray(arr.detach().cpu().numpy() if hasattr(arr, "detach") else np.asarray(arr))
        h.update(f"||{a.shape}|{a.dtype}".encode("utf-8"))
        h.update(a.tobytes())
    return h.hexdigest()


# Config fields that change the FORWARD PASS or the supervision but NOT any tensor shape, so a
# checkpoint trained under one value loads cleanly under another and silently computes something
# else. Verified (audit-r7): 20 mutated configs all restored without error. The documented OOM
# recovery ("lower SMN/BATCHQ and resubmit") walks straight into this, because the job self-chains
# and auto-resumes from checkpoint.pt.
BEHAVIOR_FIELDS = (
    ("train", "mechanism_only"), ("train", "aggr_deg_norm"), ("train", "subgraph_extract"),
    ("train", "subgraph_fanout"), ("train", "subgraph_max_nodes"), ("train", "subgraph_min_nodes"),
    ("train", "serve_max_in_degree"), ("train", "batch_queries"), ("train", "val_monitor_max_pairs"),
    # batch_queries and val_monitor_max_pairs are not "just" throughput knobs since audit-r7:
    # batch_queries fixes the eval/serve receptive field (nodes-per-pair = max_nodes/(2*B)) and
    # val_monitor_max_pairs fixes WHICH rows the early-stop signal is computed on. Changing either
    # mid-chain makes `best_val` incomparable across links and silently changes the eval regime.
    (None, "baseline_subgraph_fanout"), (None, "baseline_subgraph_max_nodes"),
    (None, "knowddi_threshold"), (None, "knowddi_threshold_mode"), (None, "knowddi_gsl_layers"),
    (None, "knowddi_lambda"), (None, "n_layers"), (None, "hidden"),
    (None, "pd_relation_only"), (None, "drop_indication_edges"), (None, "drop_contradicted_axes"),
    (None, "drop_solo_ade_edges"),
    # E1: axis_conditioned changes the encoder's query width AND what a forward means (one axis
    # vs all 34), so a checkpoint from one setting must never load into the other. The state_dict
    # shapes differ too, but this fails FIRST with a readable reason.
    # m_seed_readout does NOT bump BEHAVIOR_CODE_VERSION: with the default False the encoder
    # computes exactly what it did before, so every v3 checkpoint stays valid and the live
    # chains keep their banked epochs. Cross-setting resumes are caught here instead -- a
    # checkpoint saved with the flag carries the key and mismatches a run without it (and the
    # 2*hidden vs 4*hidden readout makes the decoder shapes differ anyway).
    (None, "m_seed_readout"),
    (None, "m_coattn_heads"), ("train", "neg_per_pos"),
    (None, "jk_readout"), (None, "drnl"), ("train", "lr"),
    (None, "hybrid_entity"), ("train", "lr_schedule"), ("train", "warmup_epochs"),
    ("train", "cosine_horizon"), ("train", "ema_decay"), ("train", "slice_weighting"),
    ("train", "emergent_weight"), ("train", "obvious_weight"), ("train", "slice_source"),
    # obvious_partial_weight: the 4-way slice moved ~a quarter of `unknown` into `obvious_partial`,
    # so a run with obvious_weight != 1.0 does NOT reproduce a pre-change run. Guard the resume.
    ("train", "obvious_partial_weight"),
    (None, "axis_conditioned"), (None, "n_ade_axes"),
    # sumgnn_qattn adds q_proj/q_attn to the state_dict, so the shapes differ too -- but this
    # fails FIRST with a readable reason. sumgnn_resample leaves shapes untouched and changes only
    # WHICH subgraph realization each step sees, which is precisely the kind of silent regime change
    # a mid-chain resume must never mix (same argument as subgraph_fanout, already in this list).
    (None, "sumgnn_qattn"), (None, "sumgnn_resample"), (None, "sumgnn_conv_readout"),
    # solo head changes out_dim AND what the decoder computes; solo_aux_weight decides whether the
    # additive/excess split is identified at all, so a resume across either mixes two objectives.
    (None, "sumgnn_solo_head"), ("train", "solo_aux_weight"),
    # dropout changes the training distribution; zero_unseen changes h^(0) for every node. Both
    # leave tensor SHAPES intact, so a checkpoint would load cleanly and compute something else.
    (None, "sumgnn_dropout"), (None, "sumgnn_zero_unseen"), ("train", "weight_decay"),
    (None, "sumgnn_target_feat"), (None, "sumgnn_knn_prior"), (None, "sumgnn_knn_k"),
    # The interaction objective itself. interaction_negs sets how many partner-swap negatives
    # enter the softmax denominator and interaction_mode picks margin vs InfoNCE -- between them
    # they ARE the objective, yet neither changes a tensor shape, so a K=4 checkpoint resumed
    # under K=8 would load cleanly and train its second half against a different loss. Presence-
    # gated like the rest: checkpoints written before this line stay loadable.
    ("loss", "interaction_negs"), ("loss", "interaction_mode"),
)


def _behavior_values(config) -> dict:
    out = {}
    for parent, name in BEHAVIOR_FIELDS:
        obj = getattr(config, parent) if parent else config
        if hasattr(obj, name):
            out[f"{parent}.{name}" if parent else name] = getattr(obj, name)
    return out


def save_checkpoint(path, *, encoder, decoder, featurizer, config, bundle,
                    all_rel_prop: int, epoch: int = 0, best_metric: Optional[float] = None,
                    best_metric_name: str = "val_macro_aupr", best_epoch: int = -1,
                    optimizer=None, scheduler=None, cl_head=None,
                    np_gen: Optional[np.random.Generator] = None, ema=None) -> Path:
    # NOTE: `encoder` may be a FusedEncoder (base + Transformer readout); its state_dict carries
    # both under base./transformer. keys, so the readout round-trips with zero extra handling —
    # only the train-only CL head lives outside the encoder and is saved separately (optional).
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ckpt = {
        "format_version": CKPT_FORMAT_VERSION,
        "encoder_name": config.encoder, "decoder_name": config.decoder,
        "featurizer_name": config.featurizer, "emergnn_feat": config.emergnn_feat,
        "encoder_state": encoder.state_dict(), "decoder_state": decoder.state_dict(),
        "featurizer_state": featurizer.state_dict(),
        "cl_head_state": (cl_head.state_dict() if cl_head is not None else None),
        "out_dim": int(encoder.out_dim), "n_ade_axes": int(config.n_ade_axes),
        "axis_names": list(bundle.labels.axis_names),
        "relation_base_names": list(bundle.graph.relation_vocab.base_names),
        "num_nodes": int(bundle.graph.num_nodes), "num_drugs": int(bundle.graph.num_drugs),
        "num_relations": int(bundle.graph.num_relations), "all_rel_prop": int(all_rel_prop),
        "graph_fingerprint": graph_fingerprint(bundle.graph),
        "label_fingerprint": label_fingerprint(bundle),
        "behavior_fields": _behavior_values(config),
        "behavior_code_version": BEHAVIOR_CODE_VERSION,
        "config": config.to_dict(), "epoch": int(epoch),
        "best_metric": best_metric, "best_metric_name": best_metric_name,
        "best_epoch": int(best_epoch),
        "rng_torch": torch.get_rng_state(),
        "rng_numpy": (np_gen.bit_generator.state if np_gen is not None else None),
        "rng_python": random.getstate(),
        "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
        "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
        # EMA shadow, so a resumed chain keeps averaging instead of restarting the average
        # from whatever the raw weights happen to be at the resume point.
        "ema_state": (ema.state_dict() if ema is not None else None),
    }
    tmp = path.with_suffix(path.suffix + ".part")
    torch.save(ckpt, tmp)
    os.replace(tmp, path)
    with open(path.with_suffix(".config.json"), "w") as f:
        json.dump(config.to_dict(), f, indent=1)
    return path


def load_checkpoint(path, map_location="cpu") -> dict:
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    assert ckpt.get("format_version") == CKPT_FORMAT_VERSION, "checkpoint format mismatch"
    return ckpt


def restore_into(ckpt: dict, *, encoder, decoder, featurizer, bundle,
                 all_rel_prop: int, config=None, strict: bool = True) -> None:
    g = bundle.graph
    checks = [
        ("axis order", ckpt["axis_names"], list(bundle.labels.axis_names)),
        ("relation order", ckpt["relation_base_names"], list(g.relation_vocab.base_names)),
        ("num_nodes", ckpt["num_nodes"], int(g.num_nodes)),
        ("num_relations", ckpt["num_relations"], int(g.num_relations)),
        ("all_rel_prop", ckpt["all_rel_prop"], int(all_rel_prop)),
        ("graph_fingerprint", ckpt["graph_fingerprint"], graph_fingerprint(g)),
        ("out_dim", ckpt["out_dim"], int(encoder.out_dim)),
    ]
    if config is not None:
        checks += [("encoder_name", ckpt["encoder_name"], config.encoder),
                   ("decoder_name", ckpt["decoder_name"], config.decoder)]
        # also guard the FEATURE pipeline: save stores featurizer_name/emergnn_feat but restore only
        # checked encoder/decoder, so a train/serve featurizer or feat-mode (M vs E) mismatch loaded
        # silently wrong node_feat. Presence-gated for backward-compat with pre-existing checkpoints.
        for _k, _cur in (("featurizer_name", config.featurizer), ("emergnn_feat", config.emergnn_feat)):
            if _k in ckpt:
                checks.append((_k, ckpt[_k], _cur))
    # supervision + behavior-only drift (audit-r7). Both are presence-gated so pre-existing
    # checkpoints still load; new ones are guarded.
    if "label_fingerprint" in ckpt:
        checks.append(("label_fingerprint", ckpt["label_fingerprint"], label_fingerprint(bundle)))
    if "behavior_code_version" in ckpt:
        checks.append(("behavior_code_version", ckpt["behavior_code_version"], BEHAVIOR_CODE_VERSION))
    if "behavior_fields" in ckpt and config is not None:
        cur_bf = _behavior_values(config)
        for _k, _sv in ckpt["behavior_fields"].items():
            if _k in cur_bf:
                checks.append((f"behavior:{_k}", _sv, cur_bf[_k]))
    # REPORT EVERY MISMATCH, NOT JUST THE FIRST (measured cost, gen job 10848183). This loop used
    # to raise inside the `if`, so a serve script whose flags differed from training in N places
    # surfaced them ONE PER RUN. On a cluster where each run costs a fresh queue wait, finding
    # three missing flags meant three waits -- and each failure looked like a brand-new bug rather
    # than the next item on one list. Collect them all, then raise once with the whole list.
    _bad = []
    for name, saved, cur in checks:
        if saved != cur:
            hint = ""
            if name == "label_fingerprint":
                hint = ("  <- the label parquet was regenerated since this checkpoint was written. "
                        "Do NOT resume: delete checkpoint.pt/best.pt or pass --fresh, or the run "
                        "trains partly on the old labels and partly on the new.")
            elif name == "behavior_code_version":
                hint = ("  <- the TRAINING CODE changed what it computes (objective and/or sampler) "
                        "since this checkpoint was written. Resuming would train the same weights "
                        "half under the old regime and half under the new. Start fresh (--fresh, or "
                        "delete checkpoint.pt/best.pt) -- or check out the matching revision.")
            elif name.startswith("behavior:"):
                hint = ("  <- changes the forward pass/supervision but no tensor shape, so it would "
                        "otherwise load silently. Restore the original value or start fresh.")
            _bad.append(f"  {name}: saved={saved!r} current={cur!r}{hint}")
    if _bad:
        raise ValueError(f"checkpoint drift ({len(_bad)} field(s) differ from the checkpoint):\n"
                         + "\n".join(_bad))
    encoder.load_state_dict(ckpt["encoder_state"], strict=strict)
    decoder.load_state_dict(ckpt["decoder_state"], strict=strict)
    featurizer.load_state_dict(ckpt["featurizer_state"], strict=strict)


def load_training_state(ckpt: dict, *, optimizer=None, scheduler=None,
                        np_gen: Optional[np.random.Generator] = None,
                        device=None, restore_torch: bool = True,
                        restore_python: bool = True) -> None:
    """Restore optimizer + LR-scheduler + RNG state for an EXACT mid-training resume
    (restore_into only handles model weights). Optimizer moment buffers are moved onto
    `device` so a GPU resume doesn't hit a CPU/CUDA mismatch on the first step."""
    if optimizer is not None and ckpt.get("optimizer_state") is not None:
        optimizer.load_state_dict(ckpt["optimizer_state"])
        if device is not None:
            for st in optimizer.state.values():
                for k, v in st.items():
                    if torch.is_tensor(v):
                        st[k] = v.to(device)
    if scheduler is not None and ckpt.get("scheduler_state") is not None:
        scheduler.load_state_dict(ckpt["scheduler_state"])
    if np_gen is not None and ckpt.get("rng_numpy") is not None:
        np_gen.bit_generator.state = ckpt["rng_numpy"]
    if restore_torch and ckpt.get("rng_torch") is not None:
        torch.set_rng_state(ckpt["rng_torch"])
    if restore_python and ckpt.get("rng_python") is not None:
        random.setstate(ckpt["rng_python"])


def build_for_resume(config, bundle, all_rel_prop: int):
    """Rebuild (featurizer, encoder, decoder) from config via the registry. When config.fusion
    requests a Transformer readout, the encoder is wrapped in a FusedEncoder so its base+readout
    state_dict keys match a fusion checkpoint (no-op when fusion is off)."""
    from .registry import autoload, build_featurizer, build_encoder, build_decoder
    from .stage3_fusion import FusedEncoder, build_fusion
    autoload()
    feat = build_featurizer(config)
    enc = build_encoder(config, bundle.graph)
    transformer, _ = build_fusion(config, int(enc.out_dim))
    if transformer is not None:
        enc = FusedEncoder(enc, transformer)
    dec = build_decoder(config, in_dim=enc.out_dim)
    return feat, enc, dec


def resume(path, bundle, all_rel_prop: int, *, config_cls=None):
    """Rebuild components from the saved config, restore weights + RNG state."""
    ckpt = load_checkpoint(path)
    if config_cls is None:
        from .config import PipelineConfig as config_cls  # noqa
    # from_dict RECONSTRUCTS nested dataclass fields (train/loss/fusion/...) that to_dict()/asdict()
    # flattened to plain dicts; the old cls(**{...}) left them as dicts -> getattr(cfg.train, x, default)
    # silently returned defaults (mechanism/transformer/interaction dropped on resume).
    cfg = config_cls.from_dict(ckpt["config"]) if hasattr(config_cls, "from_dict") else config_cls(
        **{k: v for k, v in ckpt["config"].items() if k in _config_field_names(config_cls)})
    feat, enc, dec = build_for_resume(cfg, bundle, all_rel_prop)
    restore_into(ckpt, encoder=enc, decoder=dec, featurizer=feat, bundle=bundle,
                 all_rel_prop=all_rel_prop, config=cfg)
    if ckpt.get("rng_torch") is not None:
        torch.set_rng_state(ckpt["rng_torch"])
    if ckpt.get("rng_python") is not None:
        random.setstate(ckpt["rng_python"])
    rng_np = np.random.default_rng()
    if ckpt.get("rng_numpy") is not None:
        rng_np.bit_generator.state = ckpt["rng_numpy"]
    return {"config": cfg, "encoder": enc, "decoder": dec, "featurizer": feat,
            "start_epoch": int(ckpt["epoch"]) + 1, "best_metric": ckpt["best_metric"],
            "rng_np": rng_np}


def _config_field_names(config_cls) -> set:
    import dataclasses
    return {f.name for f in dataclasses.fields(config_cls)}


class JsonlLogger:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(self.path, "a")

    def log(self, record: dict) -> None:
        self._f.write(json.dumps(record) + "\n")
        self._f.flush()

    def close(self) -> None:
        self._f.close()


def write_summary(path, summary: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(summary, f, indent=1)


def _selftest() -> None:
    import tempfile
    import numpy as np
    from .config import PipelineConfig
    from .stage0_data import load_stage0
    from .stage1_split import make_splitter
    from .propagation_kg import make_split_kgs, rel_layout
    from .registry import autoload, build_featurizer, build_encoder, build_decoder
    autoload()
    cfg = PipelineConfig.smoke_config(split_kind="s1", decoder="linear")
    bundle = load_stage0(cfg)
    arp = rel_layout(bundle.graph.relation_vocab.num_base)["all_rel_prop"]
    rng = np.random.default_rng(0)
    split = make_splitter(cfg).split(bundle.labels.pairs.numpy(), bundle.drug_dates, rng)
    train_kg, *_ = make_split_kgs(bundle.graph, bundle.labels, split, "S1", rng)
    feat = build_featurizer(cfg); enc = build_encoder(cfg, bundle.graph)
    dec = build_decoder(cfg, in_dim=enc.out_dim)
    nf, _ = feat(bundle.graph)
    P = bundle.labels.pairs
    h = P[split.train_idx[:5], 0]; t = P[split.train_idx[:5], 1]
    with torch.no_grad():
        logits0 = dec(enc.encode_pairs(train_kg, h, t, nf).pair_repr)

    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "best.pt"
        save_checkpoint(p, encoder=enc, decoder=dec, featurizer=feat, config=cfg,
                        bundle=bundle, all_rel_prop=arp, epoch=3, best_metric=0.5)
        assert (Path(d) / "best.config.json").exists()
        feat2, enc2, dec2 = build_for_resume(cfg, bundle, arp)
        ck = load_checkpoint(p)
        restore_into(ck, encoder=enc2, decoder=dec2, featurizer=feat2, bundle=bundle,
                     all_rel_prop=arp, config=cfg)
        with torch.no_grad():
            logits1 = dec2(enc2.encode_pairs(train_kg, h, t, nf).pair_repr)
        assert torch.allclose(logits0, logits1, atol=1e-6), "round-trip logits differ"
        # drift guards
        bad = dict(ck); bad["axis_names"] = list(reversed(ck["axis_names"]))
        try:
            restore_into(bad, encoder=enc2, decoder=dec2, featurizer=feat2, bundle=bundle,
                         all_rel_prop=arp, config=cfg); raise AssertionError("axis drift not caught")
        except ValueError:
            pass
        bad2 = dict(ck); bad2["graph_fingerprint"] = "deadbeef"
        try:
            restore_into(bad2, encoder=enc2, decoder=dec2, featurizer=feat2, bundle=bundle,
                         all_rel_prop=arp, config=cfg); raise AssertionError("fingerprint drift not caught")
        except ValueError:
            pass
        # resume
        r = resume(p, bundle, arp)
        assert r["start_epoch"] == 4 and r["best_metric"] == 0.5
    print("[checkpoint] OK save/restore round-trip (allclose) + axis/fingerprint guards + resume")


if __name__ == "__main__":
    _selftest()
