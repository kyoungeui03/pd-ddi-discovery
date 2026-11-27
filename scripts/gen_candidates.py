"""
gen_candidates.py — CANDIDATES ONLY (no gate re-eval). Load best.pt -> candidates.parquet
(drug×drug→ADE + model_score + priority_score + mechanistic top_path) for NC-CSF.

Two supply modes:
  * default (faithful emergnn): shared-ADE-axis CandidateGenerator on a DDI-fact serve KG.
  * --mechanism: FULL discovery (all non-known pairs among approved drugs, every ADE axis) on a
    DDI-free KG -> escapes the shared-axis tautology (can propose zero-prior-DDI drugs).
Both apply a 'widely-used' drug prior (approved & not-withdrawn) so NC-CSF has co-prescribed
patients for power; priority = model_score * sqrt(prior_a*prior_b). --no-approved-filter disables.

Example (server):
  python scripts/gen_candidates.py --tag emergnn_full_s1_M --device cuda --max-candidates 8000
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
from pathlib import Path
from types import SimpleNamespace

HOME = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HOME / "scripts"))
sys.path.insert(0, str(HOME))

from run_experiment import build_config                       # noqa: E402
from ddi_pipeline.registry import autoload, build_featurizer, build_encoder, build_decoder
from ddi_pipeline.stage0_data import load_stage0
from ddi_pipeline.propagation_kg import rel_layout, build_serve_kg
from ddi_pipeline.stage5_train import Trainer
from ddi_pipeline.stage6_infer import run_stage6_infer, run_full_discovery
from ddi_pipeline.stage7_interpret import explain_candidates
from ddi_pipeline.checkpoint import load_checkpoint, restore_into


def build_drug_prior(bundle, use_approved: bool = True, use_rx: bool = False, rx_min: float = 0.0):
    """Per-drug 'widely-used' prior for NC-CSF power: 0.0 = DROP, 1.0 = usable.
    use_rx=True (RECOMMENDED): restrict the discovery universe to genuinely widely-PRESCRIBED drugs
    from optimuskg/derived/drug_rx_prevalence.csv (real Rx counts), not merely approved. Approval
    alone (the default) admits obscure-but-approved drugs (vitamin-D analogs, cabergoline, ...) that
    (a) make implausible candidates and (b) aren't co-prescribed in the EHR (0 confirmation power).
    Falls back to the approval gate if the Rx table is absent."""
    import json
    import numpy as np
    import pandas as pd
    if not use_approved:
        return None
    n = bundle.graph.num_drugs
    rx_path = HOME / "optimuskg" / "derived" / "drug_rx_prevalence.csv"
    if use_rx and rx_path.exists():
        rx = pd.read_csv(rx_path)
        keep = set(rx.loc[pd.to_numeric(rx["rx_count"], errors="coerce").fillna(0) > rx_min, "drug_id"].astype(str))
        prior = np.array([1.0 if str(bundle.graph.index_to_id[i]) in keep else 0.0 for i in range(n)], dtype=np.float64)
        print(f"[gen] Rx-prevalence universe: {int(prior.sum())}/{n} widely-PRESCRIBED drugs "
              f"(rx_count>{rx_min})", flush=True)
        return prior
    dp_path = HOME / "optimuskg" / "nodes" / "drug.parquet"
    if not dp_path.exists():
        print("[gen] drug.parquet not found -> no approved/widely-used filter", flush=True)
        return None

    def _usable(props):
        try:
            d = props if isinstance(props, dict) else json.loads(props)
            approved = d.get("is_approved", d.get("approved"))
            withdrawn = d.get("has_been_withdrawn", d.get("withdrawn"))
            return bool(approved) and not bool(withdrawn)
        except Exception:
            return False

    dp = pd.read_parquet(dp_path)
    ok_by_id = dict(zip(dp["id"], dp["properties"].map(_usable)))
    n = bundle.graph.num_drugs
    prior = np.zeros(n, dtype=np.float64)
    for i in range(n):
        if ok_by_id.get(bundle.graph.index_to_id[i], False):
            prior[i] = 1.0
    print(f"[gen] approved/widely-used prior: {int((prior > 0).sum())}/{n} drugs kept", flush=True)
    return prior


# Fields gen legitimately owns at SERVE time -- everything else is replayed from the trained
# config. These are budgets and destinations, not architecture: changing them cannot change what
# the model computes for a given pair, only how many pairs are asked and how much memory it uses.
_SERVE_OWNED = {
    "device", "dtype", "project_root",
    "infer.max_candidates", "infer.top_k", "infer.batch_size", "infer.serve_batch_size",
    "infer.output_path",
    "train.serve_max_in_degree", "train.subgraph_max_nodes", "train.subgraph_fanout",
    "train.chunk_mem_budget_mb", "train.progress", "train.max_epochs", "train.patience",
}


def apply_trained_arch(cfg, saved: dict, quiet: bool = False) -> list:
    """Replay the trained run's architecture/behaviour fields onto a fresh config.

    WHY THIS EXISTS. gen_candidates reconstructs the config from CLI flags, and it does not have a
    flag for every field the encoder reads. `sumgnn_qattn`, `sumgnn_target_feat` and
    `sumgnn_knn_prior` -- the three that define the sg3 arm, i.e. our final model -- have no flag
    here at all, so the checkpoint simply could not be loaded: the drift guard reported
    `out_dim: saved=512 current=480` plus three behaviour mismatches and refused.

    Adding nine more flags would fix this instance and leave the class of bug intact: every future
    architecture knob is another flag someone has to remember to retype identically. The trained
    config is already on disk next to the checkpoint, and it is authoritative by construction. So
    replay it, and keep the drift guard as the check that the replay was complete.

    Paths are NOT replayed -- an absolute path from the training host is not necessarily valid now
    -- and neither are the serve-time budgets in _SERVE_OWNED. Returns the list of applied changes
    so the log records exactly what the CLI said versus what the checkpoint said.
    """
    changed = []

    def _walk(node, sub: dict, prefix: str):
        for k, v in sub.items():
            path = f"{prefix}{k}"
            if path in _SERVE_OWNED or k.endswith(("_path", "_dir")):
                continue
            if not hasattr(node, k):
                continue
            cur = getattr(node, k)
            if isinstance(v, dict) and hasattr(cur, "__dataclass_fields__"):
                _walk(cur, v, path + ".")
                continue
            if isinstance(cur, tuple) and isinstance(v, list):
                v = tuple(v)
            if cur != v:
                setattr(node, k, v)
                changed.append((path, cur, v))

    _walk(cfg, saved, "")
    if changed and not quiet:
        print(f"[gen] replayed {len(changed)} field(s) from the trained config "
              f"(CLI value -> checkpoint value):", flush=True)
        for path, was, now in changed:
            print(f"[gen]     {path:<38} {str(was)[:28]:<28} -> {now}", flush=True)
    return changed


def main() -> None:
    ap = argparse.ArgumentParser(description="Candidates-only generation from a trained checkpoint")
    ap.add_argument("--tag", default="emergnn_full_s1_M")
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cuda")
    # config reconstruction (must match the trained run)
    ap.add_argument("--model", default="emergnn")
    ap.add_argument("--scale", choices=["smoke", "medium", "full"], default="full")
    ap.add_argument("--split", choices=["s1", "s2", "random", "all"], default="s1")
    ap.add_argument("--feat", choices=["M", "E"], default="M")
    ap.add_argument("--drugs", type=int, default=600)
    ap.add_argument("--n-layers", dest="n_layers", type=int, default=0,
                    help="MUST match the checkpoint's n_layers (e.g. 4 if trained with --n-layers 4).")
    ap.add_argument("--hidden", dest="hidden", type=int, default=0,
                    help="MUST match the checkpoint's hidden dim (e.g. 128 if trained with --hidden 128); "
                         "0 = factory default (32). Mismatch -> checkpoint drift on out_dim.")
    ap.add_argument("--decoder", dest="decoder", default=None,
                    help="MUST match the checkpoint's decoder (e.g. 'linear' for the capacity-matched "
                         "baseline arm). None = factory default.")
    ap.add_argument("--baseline-subgraph-fanout", dest="baseline_subgraph_fanout", type=int, default=0,
                    help="knowddi/sumgnn per-pair enclosing-subgraph fanout; MUST match training. "
                         "0 = baseline default (10). NOT shape-bearing, so a mismatch loads cleanly "
                         "and silently mis-scores.")
    ap.add_argument("--baseline-subgraph-max-nodes", dest="baseline_subgraph_max_nodes", type=int, default=0,
                    help="knowddi/sumgnn per-pair |S| cap; MUST match training. 0 = baseline default "
                         "(48 knowddi / 64 sumgnn). Same silent-mismatch caveat as --baseline-subgraph-fanout.")
    # bounding / memory
    ap.add_argument("--max-candidates", dest="max_candidates", type=int, default=8000,
                    help="shared-ADE pool scored (lower = faster; NC-CSF only needs the top)")
    ap.add_argument("--top-k", dest="top_k", type=int, default=500,
                    help="how many ranked candidates to keep. 0 = NO CAP: keep every scored "
                         "(pair, axis) cell that survives the sieves. Use 0 when the artifact is "
                         "meant to be the complete result set rather than a shortlist; the "
                         "per-axis heap is then unbounded and the final head() is skipped.")
    ap.add_argument("--systemic-filter", dest="systemic_filter", default=None,
                    help="CSV from build_systemic_filter.py (drug_id, keep). Drops drugs shown by "
                         "MIMIC route data to be given only locally -- eye drops, creams, nail "
                         "lacquers -- which cannot produce a systemic PD interaction and only "
                         "consume multiplicity budget downstream. Applies to the "
                         "candidate_mode=graph_connected pool.")
    ap.add_argument("--subgraph-max-nodes", dest="smn", type=int, default=4000)
    ap.add_argument("--subgraph-fanout", dest="sf", type=int, default=40)
    ap.add_argument("--chunk-mb", dest="cmb", type=int, default=1024)
    # batch_queries is a BEHAVIOR_FIELD, not a throughput knob: the per-pair node budget is
    # subgraph_max_nodes / batch_queries, so serving at a different B gives the model a DIFFERENT
    # receptive field than it was fit under. run_experiment applies --batch-queries in main(), not
    # in build_config, so gen (which imports only build_config) silently kept the factory default
    # of 8 while the deployed checkpoint was trained at 16 -- the drift guard caught it, correctly.
    ap.add_argument("--batch-queries", dest="batch_queries", type=int, default=0,
                    help="MUST match the checkpoint's training value (the guard enforces it). "
                         "0 = leave the config factory default.")
    ap.add_argument("--check-inputs", dest="check_inputs", action="store_true",
                    help="Build the config, load the data, restore the checkpoint (running the FULL "
                         "drift guard), verify every declared input path -- then exit without "
                         "generating anything. Run this on a login node with --device cpu BEFORE "
                         "sbatch: it catches missing files and checkpoint drift in minutes instead "
                         "of after a queue wait plus a GPU allocation.")
    ap.add_argument("--force-subgraph", dest="force_subgraph", action="store_true",
                    help="B: match a checkpoint trained with run_experiment --force-subgraph.")
    ap.add_argument("--no-deg-norm", dest="no_deg_norm", action="store_true",
                    help="B: match a checkpoint trained with run_experiment --no-deg-norm (SUM aggr).")
    ap.add_argument("--mechanism", action="store_true",
                    help="score with the MECHANISM-FIRST model: DDI-free serve KG + degree-norm "
                         "(use for a checkpoint trained with run_experiment --mechanism).")
    ap.add_argument("--transformer", action="store_true",
                    help="checkpoint was trained with +Transformer (run_experiment --transformer). "
                         "MUST match training: rebuilds the FusedEncoder so the readout weights load "
                         "and are applied while scoring.")
    ap.add_argument("--cl", action="store_true",
                    help="checkpoint was trained with +CL (run_experiment --cl). No effect on scoring "
                         "(CL is a train-only loss); accepted for config parity/provenance.")
    # TRAIN-ONLY interaction/loss flags: accepted and IGNORED here so the SAME arch string can be passed
    # to BOTH run_experiment (train) and gen_candidates (infer) without an argparse 'unrecognized
    # arguments' crash (exit 2). The interaction objective is a train-time loss already baked into the
    # checkpoint; it has zero effect on scoring, so gen just needs to tolerate the flags.
    ap.add_argument("--interaction-mode", dest="_ignore_imode", default=None,
                    help="(train-only; ignored at inference — accepted for arch-string parity)")
    ap.add_argument("--interaction-negs", dest="_ignore_inegs", default=None,
                    help="(train-only; ignored at inference)")
    ap.add_argument("--interaction-temp", dest="_ignore_itemp", default=None,
                    help="(train-only; ignored at inference)")
    ap.add_argument("--interaction-margin", dest="_ignore_imargin", default=None,
                    help="(train-only; ignored at inference)")
    ap.add_argument("--interaction-hard", dest="_ignore_ihard", action="store_true",
                    help="(train-only; ignored at inference)")
    ap.add_argument("--pd-relation-only", dest="pd_relation_only", action="store_true",
                    help="checkpoint trained with --pd-relation-only (PK drug->gene edges dropped). MUST "
                         "match: rebuilds the PD-only graph so the fingerprint drift guard passes.")
    ap.add_argument("--drop-indication-edges", dest="drop_indication_edges", action="store_true",
                    help="checkpoint trained with --drop-indication-edges (drug->disease co-treatment dropped).")
    ap.add_argument("--drop-contradicted-axes", dest="drop_contradicted_axes", action="store_true",
                    help="checkpoint trained with --drop-contradicted-axes (label plausibility gate).")
    ap.add_argument("--drop-disease-gene", dest="drop_disease_gene", action="store_true",
                    help="checkpoint trained with --drop-disease-gene (MUST match to avoid graph drift).")
    ap.add_argument("--serve-max-in-degree", dest="serve_mid", type=int, default=16,
                    help="cap per-node in-edges when scoring on the dense serve KG. The "
                         "unnormalized SUM aggregation otherwise blows |pair_repr| from ~10 to "
                         "~1e6 on high-degree drug hubs -> logits saturate to 0/0.5/1 (useless). "
                         "16 restores the trained-regime magnitude (~10-22). 0 = off.")
    ap.add_argument("--no-explain", action="store_true",
                    help="skip the (slow) mechanistic-path beam search entirely")
    ap.add_argument("--explain-top-n", dest="explain_top_n", type=int, default=0,
                    help="0 (default) = explain EVERY candidate, so the mechanism columns survive "
                         "into the file the filter reads. >0 explains only the first N rows (beam "
                         "search is slow); the remaining rows still ship, with empty path columns. "
                         "NOTE the ranking here is PRE-SIDER, so a positive N explains a different "
                         "set than the final list -- use 0 unless you are just eyeballing output.")
    ap.add_argument("--no-approved-filter", action="store_true",
                    help="do NOT drop non-approved/withdrawn drugs (default: keep only approved & "
                         "not-withdrawn = 'widely-used' proxy so NC-CSF has co-prescribed patients)")
    ap.add_argument("--drop-solo-ade-edges", dest="drop_solo_ade_edges", action="store_true",
                    help="MUST MATCH TRAIN. Drops drug->phenotype ADVERSE_DRUG_REACTION/"
                         "ASSOCIATED_WITH; changes the graph, so a mismatch against the trained "
                         "checkpoint changes the relation vocabulary and the drift guard fires.")
    ap.add_argument("--axis-conditioned", dest="axis_conditioned", action="store_true",
                    help="MUST MATCH TRAIN (E1). Changes the encoder's query width; a mismatch is "
                         "a state_dict shape error.")
    ap.add_argument("--candidate-mode", dest="candidate_mode",
                    choices=["graph_connected", "shared_axis"], default=None,
                    help="candidate pool definition (default: config = graph_connected).")
    ap.add_argument("--candidate-axes-mode", dest="candidate_axes_mode",
                    choices=["all", "shared"], default=None,
                    help="which ADE axes to ask of each pair (default: config = all).")
    ap.add_argument("--rx-universe", dest="rx_universe", action="store_true",
                    help="restrict the discovery universe to genuinely widely-PRESCRIBED drugs "
                         "(drug_rx_prevalence.csv real Rx counts) instead of merely approved — drops "
                         "obscure-but-approved drugs and lifts EHR-confirmation coverage.")
    ap.add_argument("--max-pairs", dest="max_pairs", type=int, default=3_000_000,
                    help="[--mechanism] cap pairs scored by full-discovery (all non-known pairs "
                         "among approved drugs, all 34 axes -> escapes the shared-axis tautology)")
    ap.add_argument("--out", default="candidates.parquet")
    ap.add_argument("--min-logit", dest="min_logit", type=float, default=None,
                    help="HYGIENE FLOOR on the raw model_score. 0 keeps only rows the model does "
                         "not vote against. NOTE this is a floor, not a selection rule: the "
                         "decoder was trained at neg_per_pos=1, so logit 0 is the 50%% boundary "
                         "under a 1:1 base rate. Discovery is nowhere near 1:1 -- at a prior of "
                         "1/1000 the 50%% boundary sits at logit 6.91 -- so `>0` is a far weaker "
                         "bar than it looks and is expected to remove very little. The count "
                         "removed is logged so that expectation is checkable.")
    ap.add_argument("--no-canonical-ids", dest="no_canonical_ids", action="store_true",
                    help="do NOT use the salt/parent-collapsed id tables from "
                         "canonicalize_drug_ids.py. OptimusKG stores one molecule as several nodes "
                         "and hangs the pharmacological edges off ONE of them, so the raw tables "
                         "silently drop atorvastatin, amlodipine, metoprolol and 250+ other "
                         "high-volume drugs from the pool and mark them absent from SIDER. Only "
                         "pass this to reproduce a pre-fix run.")
    ap.add_argument("--no-arch-from-config", dest="no_arch_from_config", action="store_true",
                    help="do NOT replay architecture/behaviour fields from the run's "
                         "best.config.json. Only for reproducing an old hand-flagged invocation; "
                         "with it, every arch knob must be passed correctly by hand or the "
                         "checkpoint drift guard refuses the load.")
    args = ap.parse_args()

    run_dir = HOME / "results" / args.tag
    ckpt_path = run_dir / args.ckpt
    if not ckpt_path.exists():
        raise FileNotFoundError(f"no checkpoint at {ckpt_path}")

    autoload()
    a = SimpleNamespace(model=args.model, scale=args.scale, device=args.device, split=args.split,
                        feat=args.feat, epochs=0, drugs=args.drugs, full_discovery=False,
                        max_pairs=0, fresh=False, tag="", batch_queries=0,
                        subgraph_max_nodes=0, subgraph_fanout=0, chunk_mb=0,
                        n_layers=args.n_layers)   # MUST match checkpoint L (else state_dict mismatch)
    cfg = build_config(a)
    if getattr(args, "decoder", None):
        cfg.decoder = str(args.decoder)   # shape-bearing: a mismatch trips the drift guard, not silent
    if getattr(args, "hidden", 0):
        cfg.hidden = int(args.hidden)   # MUST match the checkpoint (build_config doesn't read --hidden)
    # ...and the same for depth. build_config returns each BASELINE factory verbatim at --scale full
    # (it applies --n-layers only on the emergnn branch), so a depth-matched baseline checkpoint
    # trained at L=4 would be rebuilt here at the factory default L=3 -> state_dict shape mismatch on
    # restore. run_experiment.run() applies this override AFTER build_config; gen must mirror it
    # exactly or train and gen disagree (audit-r7).
    if getattr(args, "n_layers", 0):
        cfg.n_layers = int(args.n_layers)
        if args.model == "ssiddi":      # ssiddi's depth is its substructure count S, which SHADOWS n_layers
            cfg.encoder_kwargs["n_substructs"] = int(args.n_layers)
            cfg.decoder_kwargs["n_substructs"] = int(args.n_layers)
    # KnowDDI/SumGNN per-pair enclosing-subgraph caps: not parameter-shape-bearing, so the checkpoint
    # drift guard (out_dim/encoder_name) CANNOT catch a mismatch -- a train-time cap override would
    # silently score inference on a different-sized subgraph. Mirror them explicitly.
    if getattr(args, "baseline_subgraph_fanout", 0):
        cfg.baseline_subgraph_fanout = int(args.baseline_subgraph_fanout)
    if getattr(args, "baseline_subgraph_max_nodes", 0):
        cfg.baseline_subgraph_max_nodes = int(args.baseline_subgraph_max_nodes)
    # graph-level ablations MUST match the trained checkpoint (else the fingerprint drift guard fails on
    # the differently-built graph). Set BEFORE load_stage0 so the graph is rebuilt identically.
    cfg.pd_relation_only = bool(getattr(args, "pd_relation_only", False))
    cfg.drop_indication_edges = bool(getattr(args, "drop_indication_edges", False))
    cfg.drop_contradicted_axes = bool(getattr(args, "drop_contradicted_axes", False))
    cfg.drop_solo_ade_edges = bool(getattr(args, "drop_solo_ade_edges", False))
    if getattr(args, "axis_conditioned", False):
        cfg.axis_conditioned = True
    if getattr(args, "candidate_mode", None):
        cfg.candidate_mode = str(args.candidate_mode)
    if getattr(args, "candidate_axes_mode", None):
        cfg.candidate_axes_mode = str(args.candidate_axes_mode)
    if getattr(args, "drop_disease_gene", False):
        cfg.support_edge_files = tuple(f for f in cfg.support_edge_files if f != "disease_gene")
    if cfg.train.subgraph_extract:
        cfg.train.subgraph_max_nodes = args.smn
        cfg.train.subgraph_fanout = args.sf
        cfg.train.chunk_mem_budget_mb = args.cmb
    if getattr(args, "batch_queries", 0):
        cfg.train.batch_queries = int(args.batch_queries)
    cfg.infer.max_candidates = args.max_candidates
    cfg.infer.top_k = args.top_k
    # MECHANISM-FIRST model: no DDI edges in propagation + degree-norm (density-robust, no cap
    # needed). Must be set BEFORE build_encoder. For the faithful emergnn model instead, the
    # dense serve KG needs the in-degree cap or |pair_repr| explodes -> 0/0.5/1 scores.
    if args.mechanism:
        cfg.train.mechanism_only = True
        cfg.train.aggr_deg_norm = True
        cfg.train.serve_max_in_degree = 0
    else:
        cfg.train.serve_max_in_degree = args.serve_mid
    # B (de-saturation) — MUST match how the checkpoint was trained (run_experiment flags).
    if getattr(args, "force_subgraph", False):
        cfg.train.subgraph_extract = True
        cfg.train.subgraph_min_nodes = 0
    if getattr(args, "no_deg_norm", False):
        cfg.train.aggr_deg_norm = False
        # The in-degree cap protects the DENSE (non-mechanism) serve KG from SUM |pair_repr| explosion.
        # The MECHANISM serve KG is DDI-free = SAME density the model trained on (uncapped), so capping
        # it (serve_mid) creates a train/serve regime the weights never saw -> miscalibrated candidate
        # ranking. Only cap the dense (non-mechanism) path.
        if not args.mechanism:
            cfg.train.serve_max_in_degree = args.serve_mid
    # 4-config ablation: must MATCH the checkpoint's architecture. --transformer rebuilds the
    # FusedEncoder (readout weights load + apply); --cl is train-only (parity flag, no score effect).
    cfg.fusion.use_transformer = bool(args.transformer)
    cfg.fusion.use_cl = bool(args.cl)

    # LAST, so it wins over every unconditional CLI assignment above (several of them --
    # cfg.pd_relation_only, cfg.fusion.use_transformer -- write a False whenever their flag is
    # absent, which would silently undo the replay if this ran earlier).
    _cfgp = run_dir / "best.config.json"
    if not args.no_arch_from_config:
        if _cfgp.exists():
            apply_trained_arch(cfg, json.loads(_cfgp.read_text()))
        else:
            print(f"[gen] WARNING: no {_cfgp} -- architecture comes from the CLI flags alone. "
                  f"Any knob without a flag here keeps its factory default, and the drift guard "
                  f"will refuse the checkpoint if that differs from training.", flush=True)

    # AFTER the replay: apply_trained_arch deliberately skips every key ending in _path/_dir, so
    # these survive it. They are inference-side inputs (which drugs may be asked about, and what
    # SIDER knows about them); they do not touch the graph the checkpoint was fit on.
    if not args.no_canonical_ids:
        _cc = HOME / "optimuskg/derived/drug_cms_partd_canon.csv"
        _sc = HOME / "optimuskg/derived/sider_drug_axis_canon.parquet"
        if _cc.exists() and _sc.exists():
            cfg.cms_prevalence_path = _cc
            cfg.sider_profile_path = _sc
            print(f"[gen] canonical drug ids ON: salt/parent duplicate nodes collapsed onto the "
                  f"edge-bearing representative.\n[gen]   prevalence -> {_cc.name}\n"
                  f"[gen]   sider      -> {_sc.name}", flush=True)
        else:
            print(f"[gen] WARNING: canonical id tables missing -- running on the RAW tables, which "
                  f"drop ~300 high-volume drugs from the pool and understate SIDER coverage by "
                  f"~260 drugs. Build them with scripts/canonicalize_drug_ids.py.", flush=True)

    print(f"[gen] tag={args.tag} device={cfg.device} max_candidates={args.max_candidates} "
          f"top_k={args.top_k} mechanism={args.mechanism} "
          f"serve_max_in_degree={cfg.train.serve_max_in_degree}", flush=True)
    bundle = load_stage0(cfg)
    # E1: the axis-embedding table is sized from this, and it is a checkpoint
    # BEHAVIOR field -- if it is left at the default while training used the real axis
    # count, the encoder is built with the wrong nn.Embedding and the state_dict load
    # fails (or, worse, silently mismatches).
    cfg.n_ade_axes = int(bundle.labels.n_axes)
    arp = rel_layout(bundle.graph.relation_vocab.num_base)["all_rel_prop"]
    feat = build_featurizer(cfg); enc = build_encoder(cfg, bundle.graph)
    dec = build_decoder(cfg, in_dim=enc.out_dim)
    # Build Trainer FIRST so it wraps enc in a FusedEncoder when --transformer; then restore the
    # checkpoint INTO trainer.encoder (its state_dict carries the base+readout keys). For the plain
    # (non-transformer) configs trainer.encoder IS the base encoder, so this is a no-op wrap.
    trainer = Trainer(cfg, enc, dec, feat, bundle, all_rel_prop=arp)   # builds node_feat (+ wrap)
    enc = trainer.encoder
    ck = load_checkpoint(str(ckpt_path))
    restore_into(ck, encoder=enc, decoder=dec, featurizer=feat, bundle=bundle,
                 all_rel_prop=arp, config=cfg)
    print(f"[gen] restored {args.ckpt} (trained epoch {ck.get('epoch')})", flush=True)

    # ---- --check-inputs: stop HERE, before any GPU work ------------------------------------------
    # WHY THIS EXISTS. Every prerequisite failure so far surfaced only after SLURM had granted an
    # allocation -- so each one cost a fresh queue wait, and each looked like a new bug rather than
    # the next item on one list (checkpoint drift on batch_queries; then a missing
    # optimuskg/derived/drug_cms_partd.csv). Everything above this line is exactly what the real run
    # does -- same config construction, same checkpoint drift guard, same data-file reads -- and it
    # runs on CPU in a couple of minutes on a login node. Run it BEFORE sbatch and the job either
    # starts clean or never gets submitted.
    if getattr(args, "check_inputs", False):
        _need = [("cms_prevalence_path", getattr(cfg, "cms_prevalence_path", "")),
                 ("sider_profile_path", getattr(cfg, "sider_profile_path", "")
                  # the canonicalised build, matching what line ~396 above actually sets and
                  # what ddi_pipeline.slices.DEFAULT_SIDER resolves to
                  or Path(getattr(cfg, "derived_dir", ".")) / "sider_drug_axis_canon.parquet"),
                 ("chemberta_cache_path", getattr(cfg, "chemberta_cache_path", "")),
                 ("label table", Path(getattr(cfg, "derived_dir", ".")) / "ddi_labeled.parquet")]
        bad = []
        print("[check] declared input paths:", flush=True)
        for name, p in _need:
            p = Path(str(p))
            ok = p.exists() and p.stat().st_size > 0
            print(f"[check]   {'OK  ' if ok else 'MISS'} {name:<22} {p}", flush=True)
            if not ok:
                bad.append(f"{name} -> {p}")
        print(f"[check] checkpoint drift: PASS (restore_into accepted {args.ckpt})", flush=True)
        if bad:
            print(f"[check] FAILED: {len(bad)} missing input(s):", flush=True)
            for b in bad:
                print(f"[check]   {b}", flush=True)
            raise SystemExit(1)
        print("[check] ALL INPUTS OK -- safe to sbatch.", flush=True)
        raise SystemExit(0)

    prior = build_drug_prior(bundle, use_approved=not args.no_approved_filter,
                             use_rx=bool(getattr(args, "rx_universe", False)))
    t = time.time()
    if args.mechanism:
        # DE-TAUTOLOGY (review P0-1): the mechanism model enumerates ALL non-known pairs among
        # approved drugs across every ADE axis -- NOT the observed-DDI shared-axis heuristic -- so it
        # can surface pairs that share a TARGET but no DDI neighbor (mechanism, not transitivity),
        # incl. drugs with ZERO prior DDIs. Scored on the DDI-free serve KG.
        from ddi_pipeline.propagation_kg import lift_support_to_prop
        serve = lift_support_to_prop(bundle.graph)
        print(f"[gen] mechanism full-discovery (DDI-free KG, {cfg.n_ade_axes} axes, approved drugs)...", flush=True)
        # GRAPH-DEFINED POOL (default). The pair list comes from the graph -- widely prescribed
        # (CMS Part D), carries a pharmacological edge, within n_layers hops, unrecorded, non-PK --
        # never from the DDI label table. drug_prior is NOT applied on top: the pool already
        # encodes "widely prescribed", and layering the old 235-drug ClinCalc prior over a
        # 972-drug CMS pool would silently cut it back by 4x.
        _pool = None
        if str(getattr(cfg, "candidate_mode", "graph_connected")) == "graph_connected":
            from ddi_pipeline.stage6_infer import (GraphConnectedCandidateGenerator,
                                                   load_prevalence_ids)
            _prev = load_prevalence_ids(getattr(cfg, "cms_prevalence_path", ""))
            if args.systemic_filter:
                _sf = pd.read_csv(args.systemic_filter)
                _keep = set(_sf.loc[_sf["keep"].astype(bool), "drug_id"].astype(str))
                _before = len(_prev)
                # ID-SPACE GUARD. This is a set intersection between two tables, so a mismatch does
                # not error -- it just deletes drugs. Canonicalising the prevalence table but not
                # this one cut the pool 852 -> 597 and produced a run SMALLER than the bug it was
                # fixing, with no warning. The curated filter removes ~5%; anything near 20% means
                # the two files are keyed differently, which is a defect, not a filter result.
                _all_ids = set(_sf["drug_id"].astype(str))
                _known = len(_prev & _all_ids)
                if _prev and _known / len(_prev) < 0.90:
                    raise SystemExit(
                        f"--systemic-filter id space does not match the prevalence table: only "
                        f"{_known}/{len(_prev)} prevalence ids appear in {args.systemic_filter} at "
                        f"all. Both must be canonicalised together -- rerun "
                        f"scripts/canonicalize_drug_ids.py and pass drug_systemic_canon.csv.")
                _dropped = sorted(_prev - _keep)
                _prev = _prev & _keep
                print(f"[gen] systemic filter: {_before} -> {len(_prev)} drugs "
                      f"(dropped {len(_dropped)} shown by MIMIC route data to be local-only)",
                      flush=True)
                if _dropped:
                    _nm = dict(zip(_sf["drug_id"].astype(str), _sf["name"].astype(str)))
                    print(f"[gen]   dropped: {', '.join(_nm.get(d, d) for d in _dropped[:20])}"
                          f"{' ...' if len(_dropped) > 20 else ''}", flush=True)
            if not _prev:
                raise FileNotFoundError(
                    "candidate_mode='graph_connected' needs "
                    f"{getattr(cfg, 'cms_prevalence_path', '?')}; build it with "
                    "`python scripts/build_cms_partd_prevalence.py` (or pass "
                    "--candidate-mode shared_axis).")
            _gen = GraphConnectedCandidateGenerator(
                bundle.graph, bundle.known_pairs, bundle.known_pk_pairs, _prev,
                n_layers=int(cfg.n_layers), n_axes=int(bundle.labels.n_axes),
                max_candidates=None, rng=np.random.default_rng(int(cfg.seed)),
                axes_mode=str(getattr(cfg, "candidate_axes_mode", "all")),
                profile=bundle.drug_axis_profile)
            _pool = [(a_, b_) for a_, b_, _ax in _gen.generate()]
            # build_drug_prior() has already PRINTED whichever universe it built, so dropping it
            # silently here left the log asserting a restriction that was then discarded. Say it.
            if prior is not None:
                print(f"[gen] NOTE: the drug prior just reported is NOT applied in "
                      f"candidate_mode=graph_connected -- the pool is defined by the graph "
                      f"(CMS Part D prevalence + pharmacological edge + <={cfg.n_layers} hops), "
                      f"which already encodes 'widely prescribed'. --rx-universe therefore has NO "
                      f"effect in this mode; use --candidate-mode shared_axis if you want it.",
                      flush=True)
            prior = None
        # HANDOFF AXIS GATE. The training run measured each axis's held-out (VAL) per-axis AUPR and
        # recorded the pass/fail decision in summary.json:axis_health. Read it rather than recompute
        # it: recomputing here would use whatever split this invocation happens to build, and the
        # gate must be the one that was decided when the model was selected. Absent file -> no gate,
        # stated out loud (silently ungating would ship exactly the candidates the gate exists for).
        _allowed = None
        _sump = run_dir / "summary.json"
        if _sump.exists():
            try:
                _ah = json.load(open(_sump)).get("axis_health") or {}
                _allowed = _ah.get("allowed_axis_indices")
                if _allowed is not None:
                    print(f"[gen] axis gate (BH q < {_ah.get('gate_q')}): "
                          f"{len(_allowed)}/{_ah.get('n_axes')} axes emit; "
                          f"gated out {_ah.get('axes_gated_out')}", flush=True)
            except Exception as e:
                print(f"[gen] WARNING: could not read axis_health ({type(e).__name__}: {e})", flush=True)
        if _allowed is None:
            print("[gen] WARNING: no axis_health in summary.json -> NO axis gate applied; every "
                  "axis emits candidates, including any that failed to learn. Re-run training with "
                  "the current run_experiment.py to produce it.", flush=True)
        _K = int(cfg.n_ade_axes)
        _n_emit = len(_allowed) if _allowed is not None else _K
        # top_k=0 means "no cap". run_full_discovery keeps a per-axis heap bounded by
        # top_k_per_axis, so an unbounded run is expressed as a bound nothing can reach rather
        # than by teaching the heap a None case.
        _uncapped = int(args.top_k) <= 0
        _tkpa = 10 ** 9 if _uncapped else max(20, args.top_k // max(_n_emit, 1))
        df, meta = run_full_discovery(cfg, enc, dec, bundle, trainer.node_feat, eval_kg=serve,
                                      drug_scope="smiles",
                                      # per-axis budget from the axes that actually EMIT, not from a
                                      # hard-coded 34: with the gate on, dividing by the full axis
                                      # count would under-fill every surviving axis.
                                      top_k_per_axis=_tkpa,
                                      max_pairs=args.max_pairs, drug_prior=prior,
                                      pair_source=_pool, allowed_axes=_allowed)
        if not _uncapped:
            df = df.head(args.top_k).reset_index(drop=True)
        else:
            print(f"[gen] --top-k 0: keeping ALL {len(df):,} scored (pair, axis) rows, no cap",
                  flush=True)
        print(f"[gen]   full-discovery meta: {meta}", flush=True)
    else:
        serve = build_serve_kg(bundle.graph, bundle.known_pairs)       # known DDI as facts
        print("[gen] build_serve_kg + shared-axis stage6 infer (bounded)...", flush=True)
        df = run_stage6_infer(cfg, enc, dec, bundle, trainer.node_feat, eval_kg=serve, drug_prior=prior)
    print(f"[gen]   scoring done: {time.time() - t:.1f}s, {len(df)} candidates", flush=True)

    if args.min_logit is not None and len(df):
        # ANNOTATE, DO NOT DELETE. This was a row filter and it removed 98.54% of the archive
        # (618,416/627,560) -- the prediction that it would remove "very little" came from the
        # existing candidate files, every one of which was top-k truncated, so their minimum was
        # the bottom of the SELECTED rows, not of the distribution. Most scored pairs are not
        # interactions and the model says so, which is the expected shape of a discovery run.
        # Deleting them defeats the point of --top-k 0, so the floor is recorded as a column and
        # applied downstream by whoever wants it.
        df["passes_logit_floor"] = df["model_score"] > float(args.min_logit)
        _pass = int(df["passes_logit_floor"].sum())
        print(f"[gen] logit floor (model_score > {args.min_logit}) recorded as column "
              f"`passes_logit_floor`: {_pass:,}/{len(df):,} pass "
              f"({100 * _pass / max(len(df), 1):.2f}%). NO ROWS DROPPED.", flush=True)

    # SAVE THE FULL LIST NOW — before the slow beam-search explain — so a walltime kill
    # can't lose it. explain_candidates returns ONLY its top-N rows, so it goes to a
    # SEPARATE file (never overwrite the full list).
    out_path = run_dir / args.out
    df.to_parquet(out_path, index=False)
    print(f"[gen] saved FULL list: {len(df)} candidates -> {out_path}", flush=True)

    # path explanation runs on the FLOW internals (pre-readout) -> use the base encoder, not the
    # FusedEncoder wrapper (which has no query_relation_weights / beam-search hooks).
    base_enc = getattr(enc, "base", enc)
    if not args.no_explain and len(df) and hasattr(base_enc, "query_relation_weights"):
        t = time.time()
        # audit-r7 C4: explain the WHOLE frame and write it back to out_path (the file the
        # downstream filter actually reads), instead of writing a separate *_explained.parquet that
        # nothing in the repo ever opened. Previously the mechanism columns existed only in that
        # orphan file, computed on the PRE-SIDER list, so the deliverable that goes to VUMC carried
        # no explanation at all and the path score -- the only quantitative evidence for the G3
        # claim -- was discarded entirely.
        n = None if args.explain_top_n <= 0 else min(args.explain_top_n, len(df))
        print(f"[gen] explain {'ALL' if n is None else f'top {n}'} of {len(df)} "
              f"(beam-search mechanistic paths)...", flush=True)
        df = explain_candidates(base_enc, serve, bundle, trainer.node_feat, df,
                                n_layers=cfg.n_layers, top_n=n)
        df.to_parquet(out_path, index=False)          # overwrite in place: same file, +4 columns
        # These four lines used to sit in the `except` of the convergence try below. Two
        # consequences, both real: on the SUCCESS path the path diagnostics were never printed and
        # `preview` was never advanced past the PRE-explain frame (so the final preview showed no
        # `why:` line, ever); and on the FAILURE path they ran unguarded, so a run with
        # --no-explain -- which never creates `top_path` -- raised KeyError *inside* the exception
        # handler. They belong to explain, so they live with explain.
        if "top_path" in df.columns:
            got = int((df["top_path"].astype(str) != "").sum())
            shape = df.loc[df["top_path"].astype(str) != "", "path_shape"].value_counts().to_dict()
            print(f"[gen]   explain done: {time.time() - t:.1f}s -> {out_path} "
                  f"(+top_path/path_score/n_hops/path_shape)", flush=True)
            print(f"[gen]   paths found: {got}/{len(df)}   shapes: {shape}", flush=True)
    # COMPLEMENTARY-EXPOSURE view (see convergence_score.annotate_candidates): the triangle
    # A-targets -> ADE module <- B-targets, which is what makes a candidate medically readable.
    # top_path only shows that the two drugs are connected, never why the ADE follows.
    #
    # annotate_candidates RECOMPUTES an `emergence` column with the same three-valued definition
    # stage6 used, but from its own SIDER handle keyed by drug-id STRINGS rather than by graph
    # index. Same intent, different key space -- so it can disagree, and it would overwrite the
    # label the sieve was actually applied with. Layer 2b's emergent deliverable is selected on
    # this column, so the stage6 label stays authoritative and any disagreement is reported rather
    # than silently absorbed.
    _em_before = df["emergence"].copy() if "emergence" in df.columns else None
    try:
        from convergence_score import annotate_candidates
        df = annotate_candidates(df)
        if _em_before is not None and "emergence" in df.columns:
            _dis = (df["emergence"].values != _em_before.values)
            if _dis.any():
                _pairs = (pd.crosstab(_em_before.values[_dis], df["emergence"].values[_dis])
                          .to_dict()) if len(df) else {}
                print(f"[gen] WARNING: convergence relabelled emergence on {int(_dis.sum())}/"
                      f"{len(df)} rows (stage6 -> convergence: {_pairs}). KEEPING the stage6 "
                      f"label, which is the one the sieve was applied with; the convergence "
                      f"reading is preserved as `emergence_ce`.", flush=True)
            df["emergence_ce"] = df["emergence"].values
            df["emergence"] = _em_before.values
        df.to_parquet(out_path, index=False)
    except Exception as _e:
        print(f"[gen] convergence annotation skipped: {type(_e).__name__}: {_e}", flush=True)
    # ---- Layer 2 (per-axis top-N) + Layer 3 (Mondrian conformal merge) --------------------------
    # Written beside the full list, never over it: candidates.parquet stays the complete scored set
    # so both layers can be re-derived and checked against the pre-declared constants.
    from ddi_pipeline.conformal import (build_axis_calibration, layer2_per_axis, layer3_merge,
                                        PER_AXIS_N, PER_AXIS_N_EMERGENT, HANDOFF_N, EMIT_HANDOFF)
    _axn = list(bundle.labels.axis_names)
    l2 = layer2_per_axis(df, n=PER_AXIS_N)
    l2.to_parquet(run_dir / "candidates_per_axis.parquet", index=False)
    print(f"[gen] Layer 2: top-{PER_AXIS_N}/axis -> {len(l2)} rows across "
          f"{l2['ade_axis'].nunique() if len(l2) else 0} axes -> candidates_per_axis.parquet",
          flush=True)

    # ---- Layer 2b: EMERGENT-ONLY, deeper (see conformal.PER_AXIS_N_EMERGENT) --------------------
    # Emitted so the emergent stock per axis can be inspected BEFORE deciding what goes to the EHR.
    # The per-axis supply report below is the point of it: an axis with fewer than N emergent rows
    # can never contribute N of them, and that has to be visible now rather than discovered later.
    if "emergence" in df.columns:
        _em = df[df["emergence"] == "emergent"]
        l2e = layer2_per_axis(_em, n=PER_AXIS_N_EMERGENT)
        l2e.to_parquet(run_dir / "candidates_per_axis_emergent.parquet", index=False)
        _supply = _em.groupby("ade_axis").size().reindex(_axn).fillna(0).astype(int)
        _short = _supply[_supply < PER_AXIS_N_EMERGENT]
        print(f"[gen] Layer 2b: emergent-only top-{PER_AXIS_N_EMERGENT}/axis -> {len(l2e)} rows "
              f"across {l2e['ade_axis'].nunique() if len(l2e) else 0} axes "
              f"-> candidates_per_axis_emergent.parquet", flush=True)
        print(f"[gen]   emergence mix in the retained pool: "
              f"{df['emergence'].value_counts().to_dict()}", flush=True)
        print(f"[gen]   emergent supply per axis (retained pool): "
              f"min={int(_supply.min())} median={int(_supply.median())} max={int(_supply.max())}",
              flush=True)
        if len(_short):
            print(f"[gen]   SHORT of {PER_AXIS_N_EMERGENT} emergent: "
                  f"{_short.to_dict()}  <- these axes cannot fill the quota; raise --top-k to keep "
                  f"a deeper per-axis pool, or accept a smaller N for them.", flush=True)
        else:
            print(f"[gen]   every axis has >= {PER_AXIS_N_EMERGENT} emergent rows.", flush=True)
    else:
        print("[gen] Layer 2b SKIPPED: no 'emergence' column (SIDER profile missing?)", flush=True)
    # Calibration needs the VALIDATION positives of the run that trained this checkpoint, scored on
    # the SAME serve graph as the candidates. Rebuild the identical split (make_splitter is
    # deterministic in (seed, split_kind, drug dates)).
    #
    # --split all DOES have a validation fold: AllTrainSplitter holds out config.all_monitor_frac
    # (5%) to drive early stopping, and Layer 3 calibrates on half of that -- 2.5% of positives,
    # which at full scale clears MIN_CALIBRATION for 16 of 17 axes. The guard below is for a split
    # that genuinely holds nothing out, not for --split all.
    if not EMIT_HANDOFF:
        print(f"[gen] Layer 3 OFF (conformal.EMIT_HANDOFF=False): candidates_per_axis.parquet "
              f"is the deliverable; no conformal calibration pass, no merged hand-off.", flush=True)
    try:
        if not EMIT_HANDOFF:
            raise RuntimeError("handoff disabled")
        from ddi_pipeline.stage1_split import make_splitter
        from ddi_pipeline.utils import make_generators
        _g_np, _ = make_generators(cfg.seed)
        _split = make_splitter(cfg).split(bundle.labels.pairs.numpy(), bundle.drug_dates, _g_np)
        if len(_split.val_idx) == 0:
            raise ValueError(f"split '{cfg.split_kind}' holds out no validation rows, so there is "
                             f"nothing to calibrate the conformal p-values on")
        # Same 50/50 gate/calibration split as the training run, reproduced from the same seed so
        # the hand-off is calibrated on the half the gate did NOT select on.
        from ddi_pipeline.conformal import split_gate_calibration
        _, _calib_idx = split_gate_calibration(_split.val_idx, seed=cfg.seed)
        cal = build_axis_calibration(enc, dec, serve, trainer.node_feat, bundle,
                                     _calib_idx, axis_names=_axn)
        l3, l3rep = layer3_merge(df, cal, _axn, handoff_n=HANDOFF_N)
        l3.to_parquet(run_dir / "handoff.parquet", index=False)
        print(f"[gen] Layer 3: {l3rep}", flush=True)
        print(f"[gen] hand-off {len(l3)} rows across {l3rep['n_axes_in_handoff']} axes "
              f"-> handoff.parquet", flush=True)
    except Exception as _e:
        if EMIT_HANDOFF:
            print(f"[gen] Layer 3 SKIPPED ({type(_e).__name__}: {_e}). candidates_per_axis.parquet "
              f"(Layer 2) is unaffected and makes no cross-axis comparison; there is simply no "
              f"merged hand-off list for this run.", flush=True)
    print(f"[gen] FINAL: full={len(df)} -> {out_path}", flush=True)
    for _, r in df.head(20).iterrows():
        sc = r.get("model_score")
        sc = f"{sc:.3f}" if isinstance(sc, (int, float)) else str(sc)
        print(f"   {r.get('drug_a_name', '?')} + {r.get('drug_b_name', '?')} -> "
              f"{r.get('ade_axis', '?')} ({sc})")
        if r.get("top_path"):
            print(f"       why: {r['top_path']}")


if __name__ == "__main__":
    main()
