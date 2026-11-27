"""run_experiment.py -- train and evaluate one model on one split and seed.

load_stage0 (graph + labels) -> split (random | s1 | s2) -> negative sampler -> Trainer.fit
-> evaluation on the test file (ROC-AUC, PR-AUC, AP@50 and the ranking metrics)
-> results/<tag>/summary.json, best.pt, best.config.json.

The model of the paper is the subgraph encoder (`--model sumgnn`) with three additions:
pair-conditioned relation attention (--sumgnn-qattn), target features with the similar-drug
prior (--sumgnn-target-feat --sumgnn-knn-prior), and the partner-swap contrastive term
(--interaction-mode infonce --interaction-negs 4).  Every model, ours and the baselines, is
trained on the same pharmacodynamic graph and labels:

  SKIP_STAGE6=1 python scripts/run_experiment.py --model sumgnn --scale full --device cuda \
      --split s1 --seed 0 --patience 4 --tag sumgnn_s1_v2_sg3nomlp_abl_seed0 \
      --mechanism --pd-relation-only --drop-indication-edges --drop-contradicted-axes \
      --drop-disease-gene --drop-solo-ade-edges --n-layers 4 --faithful-neg-hard \
      --sumgnn-qattn --sumgnn-target-feat --sumgnn-knn-prior \
      --interaction-mode infonce --interaction-negs 4 --batch-queries 32

Baselines replace `--model` (knowddi, emergnn, ssiddi, dsnddi) and drop the three additions.
The factorial ablation turns the additions off one at a time, and the control experiments add
the flags documented below (for example --rewire-drug-gene for P2, --shortcut-only-graph for B2,
--init-encoder-from for C).  --scale medium and --scale smoke run on a connected slice for a
quick CPU check.
"""
from __future__ import annotations
import argparse, json, time, datetime
from itertools import chain
from pathlib import Path
import numpy as np
import torch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # repo root importable when run
from ddi_pipeline.config import PipelineConfig, FusionConfig      # as `python scripts/run_experiment.py`
from ddi_pipeline.registry import autoload, build_featurizer, build_encoder, build_decoder
from ddi_pipeline.stage0_data import load_stage0
from ddi_pipeline.stage1_split import (make_splitter, NegativeSampler, eval_neg_rng,
                                        apply_shuffle_label_control)
from ddi_pipeline.stage5_train import Trainer
from ddi_pipeline import distributed as ddp
from ddi_pipeline.propagation_kg import rel_layout, build_serve_kg
from ddi_pipeline.eval_suite import discovery_eval, connectivity_report
from ddi_pipeline.checkpoint import load_checkpoint, restore_into
from ddi_pipeline.stage6_infer import run_stage6_infer, run_full_discovery
from ddi_pipeline.stage7_interpret import explain_candidates
from ddi_pipeline.utils import make_generators

HOME = Path(__file__).resolve().parent.parent

# Paired-bootstrap resamples for the per-axis AUROC CI + chance test. 2000 gives a
# p-value floor of 1/2001 = 5e-4, comfortably below the 0.05 the BH family is read at.
AXIS_BOOTSTRAP = 2000


# baseline name -> factory (each fixes encoder/decoder/kwargs + its natural split).
BASELINE_FACTORIES = {
    "decagon": PipelineConfig.decagon_run, "compgcn": PipelineConfig.compgcn_run,
    "complex": PipelineConfig.complex_run, "sumgnn": PipelineConfig.sumgnn_run,
    "knowddi": PipelineConfig.knowddi_run, "ssiddi": PipelineConfig.ssiddi_run,
    "dsnddi": PipelineConfig.dsnddi_run,
}
SMOKE_SLICE = dict(smoke=True, smoke_max_genes=None, smoke_max_pos=500000,
                   smoke_max_support_edges=2_000_000)


def _apply_mechanism(cfg, args):
    """--mechanism: turn the faithful EmerGNN into the MECHANISM-FIRST model (no DDI edges in
    propagation + degree-normalized MEAN aggregation). Anti-tautology; must be trained fresh."""
    if getattr(args, "mechanism", False):
        cfg.train.mechanism_only = True
        cfg.train.aggr_deg_norm = True
    return cfg


def _apply_desaturate(cfg, args):
    """B (score de-saturation). MEAN aggregation (--mechanism sets aggr_deg_norm=True) dilutes the
    idd self-loop over L layers -> every target node converges to the graph stationary distribution
    regardless of the seed -> within-axis pair reprs collapse (over-smoothing, Li/Han/Wu AAAI'18).
    Two independent remedies, both preserving seed-specificity:
      --force-subgraph : restrict propagation to the pair's L-hop neighborhood (EmerGNN's intended
                         design; the subgraph_min_nodes=5000 gate silently disabled it at our scale).
      --no-deg-norm    : SUM aggregation (faithful EmerGNN) — the self-loop keeps full weight, so the
                         seed channel is not washed out. Pair with serve_max_in_degree on the dense
                         serve KG to stay bounded."""
    if getattr(args, "force_subgraph", False):
        cfg.train.subgraph_extract = True
        cfg.train.subgraph_min_nodes = 0
    if getattr(args, "no_deg_norm", False):
        cfg.train.aggr_deg_norm = False
    return cfg


def _apply_fusion(cfg, args):
    """--transformer / --cl: the 4-way ablation (EmerGNN / +Transformer / +CL / +both). Transformer
    is a path-readout applied inside encode_pairs (FusedEncoder); CL is a train-only SupCon aux loss.
    CL works for ANY encoder — build_fusion sizes cl_head to encoder.out_dim and the SupCon block reads
    only pair_repr + labels, so it is architecture-agnostic (e.g. `--model sumgnn --cl`). Adding either
    requires a fresh train (its own results/<tag>_cl dir keeps checkpoints from colliding).

    TRANSFORMER, emergnn-only RELAXED to the block-aligned encoders. The old guard's reason -- "its
    token readout assumes EmerGNN's per-layer equal-width layout" -- described TransformerReadout's
    original fixed n_tokens=4. build_fusion was since made BLOCK-ALIGNED: it derives
    n_tokens = out_dim // hidden and warns whenever d_token != hidden. Every encoder whose out_dim is
    an integer multiple of `hidden` therefore tokenizes correctly, and sumgnn/knowddi both are --
    sumgnn's out_dim is 3*(1+L)*hidden, giving 3*(1+L) tokens, one per [mean‖head‖tail] piece per
    layer state, which is exactly the semantic unit the readout wants.
    So gate on the PROPERTY, not the model name, and fail loudly rather than silently ignoring the
    flag (the old branch dropped --transformer on the floor for every non-emergnn model)."""
    cfg.fusion.use_cl = bool(getattr(args, "cl", False))
    want_tr = bool(getattr(args, "transformer", False))
    if want_tr:
        _model = getattr(args, "model", "emergnn")
        if _model in ("emergnn", "sumgnn", "knowddi"):
            cfg.fusion.use_transformer = True
        else:
            raise SystemExit(
                f"--transformer is not wired for --model {_model}: the readout needs an out_dim that "
                f"is a whole multiple of `hidden` so build_fusion can block-align the tokens. "
                f"Supported: emergnn, sumgnn, knowddi.")
    return cfg


def build_config(args) -> PipelineConfig:
    if args.model != "emergnn":
        bf = BASELINE_FACTORIES[args.model]
        # split override: None (the default) = keep each factory's NATIVE split (decagon/compgcn/complex
        # random; sumgnn/knowddi/ssiddi/dsnddi s1). An explicit --split forces it — e.g. `--split random`
        # makes the s1-native subgraph/structure baselines transductive so all models share one split for
        # the transductive eval cells (Headline / PD-purity / Tautology).
        split_kw = {} if getattr(args, "split", None) is None else {"split_kind": args.split}
        if args.scale == "full":
            cfg = bf(device=args.device, **split_kw)
            if args.epochs:
                cfg.train.max_epochs = args.epochs
            if getattr(args, "zero_layers", False):
                cfg.n_layers = 0             # EXPERIMENT P1; baselines return before the
                #                              n_layers block below, so it is applied here too
            return _apply_fusion(cfg, args)
        # medium/smoke: offline slice. Respect --feat so baselines match EmerGNN's feature mode for
        # an apples-to-apples comparison. --feat M keeps each baseline factory's NATIVE mode (ChemBERTa
        # M for the inductive sumgnn/knowddi/ssiddi/dsnddi; the transductive decagon/compgcn/complex are
        # E-native anyway). --feat E forces offline_hash (no ChemBERTa cache needed).
        slice_kw = dict(device=args.device, smoke_max_drugs=args.drugs,
                        smoke_max_genes=max(2000, args.drugs * 5), smoke_max_pos=getattr(args, "max_pos", 500000),
                        smoke_max_support_edges=2_000_000, smoke=True)
        slice_kw.update(split_kw)
        if args.feat == "E":
            slice_kw.update(featurizer="offline_hash", emergnn_feat="E", emb_dim=32)
        cfg = bf(**slice_kw)
        cfg.train.max_epochs = args.epochs or (3 if args.scale == "smoke" else 20)
        cfg.train.batch_queries = 16
        if getattr(args, "zero_layers", False):
            cfg.n_layers = 0             # EXPERIMENT P1; baselines return before the
            #                              n_layers block below, so it is applied here too
        return _apply_fusion(cfg, args)

    split = getattr(args, "split", None) or "s1"      # None sentinel -> emergnn keeps its s1 default
    factory = {"s1": PipelineConfig.s1_chemberta, "s2": PipelineConfig.s2_chemberta,
               "random": PipelineConfig.s1_chemberta,
               "all": PipelineConfig.s1_chemberta}[split]   # factory only sets split_kind; 'all'=train-on-all
    if args.scale == "full":
        cfg = factory(device=args.device, split_kind=split)
        if args.epochs:
            cfg.train.max_epochs = args.epochs
        cfg = _apply_desaturate(_apply_fusion(_apply_mechanism(cfg, args), args), args)
        if getattr(args, "n_layers", 0):
            cfg.n_layers = int(args.n_layers)
        if getattr(args, "zero_layers", False):
            cfg.n_layers = 0             # EXPERIMENT P1; see --zero-layers
        return cfg
    # medium / smoke: connected slice, full-graph (subgraph proven exact; faster here)
    cfg = factory(device=args.device, split_kind=split, smoke=True,
                  smoke_max_drugs=args.drugs, smoke_max_genes=max(2000, args.drugs * 5),
                  smoke_max_pos=getattr(args, "max_pos", 500000), smoke_max_support_edges=2_000_000)
    cfg.train.subgraph_extract = (args.scale != "medium")  # medium=full-graph for speed
    cfg.train.max_epochs = args.epochs or (3 if args.scale == "smoke" else 20)
    cfg.train.batch_queries = 16
    if args.feat == "E":                       # offline-friendly (no ChemBERTa cache)
        cfg.emergnn_feat = "E"; cfg.featurizer = "offline_hash"; cfg.emb_dim = 32
    cfg = _apply_desaturate(_apply_fusion(_apply_mechanism(cfg, args), args), args)
    if getattr(args, "n_layers", 0):     # L override (default 3); 4 reaches 4-hop convergence
        cfg.n_layers = int(args.n_layers)
    if getattr(args, "zero_layers", False):
        cfg.n_layers = 0                 # EXPERIMENT P1; see --zero-layers
    return cfg


def main():
    ap = argparse.ArgumentParser(description="EmerGNN DDI-ADE experiment driver")
    ap.add_argument("--scale", choices=["smoke", "medium", "full"], default="medium")
    ap.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cuda")
    ap.add_argument("--model", default="emergnn",
                    choices=["emergnn", "decagon", "compgcn", "complex",
                             "sumgnn", "knowddi", "ssiddi", "dsnddi"],
                    help="emergnn (default) or a comparison baseline (each baseline fixes "
                         "its own encoder/decoder; --split defaults to each baseline's native "
                         "split but can be overridden)")
    ap.add_argument("--split", choices=["s1", "s2", "random", "all"], default=None,
                    help="emergnn: split to train on (default s1). 'all' = train-on-all "
                         "(deployment/discovery fit: every known pair informs the model, NO "
                         "held-out test; a tiny seeded fold monitors early-stop only). baselines: "
                         "if given, OVERRIDES the factory's native split (e.g. --split random "
                         "forces the s1-native subgraph/structure baselines transductive); if "
                         "omitted each baseline keeps its native split.")
    ap.add_argument("--feat", choices=["M", "E"], default="M")
    ap.add_argument("--mechanism", action="store_true",
                    help="MECHANISM-FIRST model: no DDI edges in the propagation graph + "
                         "degree-normalized aggregation (anti-tautology; DDI pairs = labels only). "
                         "Forces mechanism/chemistry reasoning, not DDI-graph transitivity.")
    ap.add_argument("--pd-relation-only", dest="pd_relation_only", action="store_true",
                    help="PD-restriction ablation: drop PK drug->gene edges (ENZYME/TRANSPORTER/"
                         "CARRIER/SUBSTRATE + INHIBITOR-of-a-CYP/transporter) so the flow reasons via "
                         "PD shared-target paths only. Changes the support graph; needs fresh train.")
    ap.add_argument("--drop-indication-edges", dest="drop_indication_edges", action="store_true",
                    help="DISCOVERY: drop drug->disease co-treatment edges (INDICATION/OFF_LABEL_USE) so "
                         "the flow cannot exploit the drug->disease->drug confounding-by-indication "
                         "shortcut. Changes the support graph; needs fresh train.")
    ap.add_argument("--drop-contradicted-axes", dest="drop_contradicted_axes", action="store_true",
                    help="drop OnSIDES-contradicted (demonstrably-backwards) pair-ADE axes from training "
                         "positives; supported + coverage-gap axes kept. Needs a label file with "
                         "ade_axis_plausible (re-run label_ddi_v0.py); changes labels, needs fresh train.")
    ap.add_argument("--drop-disease-gene", dest="drop_disease_gene", action="store_true",
                    help="exclude the 9.7M disease<->gene HUB edges from the propagation graph "
                         "(cuts hub-inflation/dilution + memory; changes the graph, needs fresh train).")
    ap.add_argument("--transformer", action="store_true",
                    help="ablation +Transformer: path-readout self-attention on pair_repr "
                         "(FusedEncoder, applied inside encode_pairs). emergnn only; needs fresh train.")
    ap.add_argument("--cl", action="store_true",
                    help="ablation +CL: train-only SupCon aux loss on pair_repr (34 ADE axes = class). "
                         "emergnn only; needs fresh train. Combine with --transformer for config 4.")
    ap.add_argument("--epochs", type=int, default=0, help="0 = scale default")
    ap.add_argument("--hidden", dest="hidden", type=int, default=0,
                    help="override EmerGNN hidden dim (capacity); 0 = factory default (32). "
                         "Baselines' JK-concat/GSL give them 5-90x more params at the same hidden.")
    ap.add_argument("--n-layers", dest="n_layers", type=int, default=0,
                    help="0 = config default (3). Set 4 so the flow reaches 4-hop cross-mechanism "
                         "convergence (drug->gene->[shared module]->gene->drug), not just 3-hop PPI.")
    ap.add_argument("--decoder", dest="decoder", default=None,
                    help="override the factory decoder. REQUIRED for a capacity-matched baseline arm: "
                         "the baselines' JK-concat out_dim makes 'bilinear' explode (knowddi h128/L4 = "
                         "61,415,458 decoder params vs emergnn+linear 91,426 at the same width) and the "
                         "bilinear split is never block-aligned for a 3B-wide JK readout. Pass "
                         "'--decoder linear' to match Pipeline A. None = factory default.")
    ap.add_argument("--adv-temp", dest="adv_temp", type=float, default=0.0,
                    help="self-adversarial negative weighting temperature (RotatE). >0 (e.g. 1.0) fixes "
                         "per-axis score saturation by concentrating gradient on the hardest negatives.")
    ap.add_argument("--interaction-margin", dest="interaction_margin", type=float, default=0.0,
                    help="partner-swap contrastive margin (e.g. 1.0): forces the pair score to depend on the "
                         "PARTNER (interaction), not one drug's single-drug propensity.")
    ap.add_argument("--interaction-negs", dest="interaction_negs", type=int, default=1,
                    help="K random-partner negatives per positive (contrastive negatives).")
    ap.add_argument("--interaction-mode", dest="interaction_mode", choices=["margin", "infonce"], default="margin",
                    help="margin = triplet margin ranking | infonce = softmax-CE over {true, K randoms}.")
    ap.add_argument("--interaction-temp", dest="interaction_temp", type=float, default=1.0, help="InfoNCE temperature.")
    ap.add_argument("--interaction-hard", dest="interaction_hard", action="store_true",
                    help="margin mode: contrast against the HARDEST of K random partners (hard-neg mining).")
    ap.add_argument("--faithful-neg-hard", dest="faithful_neg_hard", action="store_true",
                    help="supervise the corrupted negative as a hard 0 at the positive's axes (bypass the "
                         "over-masking PU carve-out that nulls all negatives -> faithful BCE positives-only).")
    ap.add_argument("--force-subgraph", dest="force_subgraph", action="store_true",
                    help="B: extract the pair's L-hop subgraph even below subgraph_min_nodes "
                         "(pair-local propagation; de-saturates over-smoothed reprs).")
    ap.add_argument("--no-deg-norm", dest="no_deg_norm", action="store_true",
                    help="B: SUM aggregation instead of MEAN (faithful EmerGNN) — preserves the idd "
                         "self-loop seed channel that MEAN washes out. Overrides --mechanism's deg-norm.")
    ap.add_argument("--drugs", type=int, default=600, help="drug cap for medium/smoke")
    ap.add_argument("--max-pos", dest="max_pos", type=int, default=500000,
                    help="medium/smoke: cap on labeled POSITIVE pairs. Decouples the two knobs that "
                         "--drugs used to move together: the GRAPH (which sets how much receptive "
                         "field there is to sample) and the TRAINING SET (which sets steps/epoch). "
                         "A receptive-field ablation needs a large graph AND a small step count; "
                         "without this the graph can only be grown by also making every epoch "
                         "proportionally slower. NOTE: stage0 takes a PREFIX (pos_pairs[:N]), not a "
                         "random sample -- fine for an ablation (every config sees the identical "
                         "subset) but the subset itself is not representative of the full label set.")
    ap.add_argument("--full-discovery", action="store_true",
                    help="also score ALL non-known pairs over every ADE axis (heavy)")
    ap.add_argument("--max-pairs", type=int, default=2_000_000)
    ap.add_argument("--fresh", action="store_true",
                    help="ignore any existing results/<tag>/checkpoint.pt and train from scratch "
                         "(default: auto-resume an interrupted run)")
    # ---- memory knobs (lower these if CUDA OOM; 0 = use config default) ----
    ap.add_argument("--batch-queries", dest="batch_queries", type=int, default=0,
                    help="override train.batch_queries (lower if CUDA OOM)")
    ap.add_argument("--subgraph-max-nodes", dest="subgraph_max_nodes", type=int, default=0,
                    help="override per-query subgraph node cap (BIGGEST OOM lever; lower it)")
    ap.add_argument("--subgraph-fanout", dest="subgraph_fanout", type=int, default=0,
                    help="override per-node neighbor sampling cap")
    ap.add_argument("--chunk-mb", dest="chunk_mb", type=int, default=0,
                    help="override rspmm message-tensor memory budget in MB (lower if OOM)")
    ap.add_argument("--amp", action="store_true",
                    help="bf16 autocast for forward/loss (memory-limited GPUs; rspmm SUM stays fp32)")
    ap.add_argument("--grad-checkpoint", dest="grad_checkpoint", action="store_true",
                    help="checkpoint each propagation layer: ~L× less activation memory, ~30%% more compute")
    ap.add_argument("--seed", type=int, default=None,
                    help="RNG seed (init + neg-sampling + monitor fold) for multi-seed CIs. None = config default 0.")
    ap.add_argument("--baseline-subgraph-fanout", dest="baseline_subgraph_fanout", type=int, default=None,
                    help="[sumgnn/knowddi] per-pair enclosing-subgraph fanout (None=baseline default 10). "
                         "Raise to match EmerGNN's receptive field for a fair sweep, or lower to fix OOM.")
    ap.add_argument("--baseline-subgraph-max-nodes", dest="baseline_subgraph_max_nodes", type=int, default=None,
                    help="[sumgnn/knowddi] per-pair subgraph node cap (None=baseline default 64/48).")
    ap.add_argument("--sumgnn-qattn", dest="sumgnn_qattn", action="store_true",
                    help="[sumgnn] PORT EmerGNN's query-conditioned per-relation attention onto "
                         "SumGNN's basis-mixing coefficients. SumGNN's native attention never sees "
                         "the query pair, so it cannot weight a RELATION TYPE by relevance to THIS "
                         "pair; this is the one mechanism that separates the two encoders. Gate is "
                         "2*sigmoid with a zero-init second layer, so it is exactly 1.0 at step 0 "
                         "and the arm is a strict superset of plain SumGNN. Needs a fresh train "
                         "(new q_proj/q_attn parameters; BEHAVIOR_FIELDS refuses a cross-resume).")
    ap.add_argument("--sumgnn-conv-readout", dest="sumgnn_conv_readout", action="store_true",
                    help="[sumgnn] CONVERGENCE-PARTITIONED READOUT. Split the JK pooling by the "
                         "double-radius labels SumGNN already computes: "
                         "[all | d_h==d_t | d_h<d_t | d_t<d_h | head | tail]. The equidistant "
                         "shell IS Cheng's complementary-exposure motif, and it is the channel "
                         "that survives on the `emergent` de-obviousness slice, where the "
                         "single-drug channels are uninformative by construction. Keeps mean(all), "
                         "so it is a strict superset; doubles out_dim -> fresh train.")
    ap.add_argument("--sumgnn-dropout", dest="sumgnn_dropout", type=float, default=None,
                    help="[sumgnn] dropout on the node state after each propagation layer. The "
                         "model ships with none and overfits by epoch 2; 0.2-0.3 is the range to "
                         "try. eval() makes it identity, so scoring is unaffected.")
    ap.add_argument("--sumgnn-target-feat", dest="sumgnn_target_feat", action="store_true",
                    help="[sumgnn] give the drug representation its pooled TARGET SET directly "
                         "(drug->non-drug 1-hop neighbours = drug_gene TARGET after the PK and "
                         "indication drops), plus one pair block for the pooled SHARED targets. "
                         "Removes the dependence on a fanout-10 / 64-node traversal finding them, "
                         "and preserves set identity a 32-d node state cannot. Zero-init, so the "
                         "drug representation is bit-identical at step 0.")
    ap.add_argument("--sumgnn-knn-prior", dest="sumgnn_knn_prior", action="store_true",
                    help="[sumgnn] similarity transfer: add a weighted mean of the k nearest "
                         "TRAIN drugs' embeddings (target-set Jaccard) to the drug representation, "
                         "so an unseen drug inherits trained knowledge instead of a zero row. "
                         "Requires --sumgnn-target-feat. Zero-init, so it starts as a no-op.")
    ap.add_argument("--sumgnn-knn-k", dest="sumgnn_knn_k", type=int, default=None,
                    help="[sumgnn] neighbours for --sumgnn-knn-prior (default 10)")
    ap.add_argument("--sumgnn-zero-unseen", dest="sumgnn_zero_unseen", action="store_true",
                    help="[sumgnn] zero-init node_emb so a drug that never receives a gradient "
                         "contributes 0 rather than its random draw. Matters on s2, where BOTH "
                         "endpoints are held out and their rows are pure noise added on top of "
                         "ChemBERTa features and the DRNL position encoding.")
    ap.add_argument("--weight-decay", dest="weight_decay", type=float, default=None,
                    help="L2 on the optimizer. The baselines ship with 1e-6, i.e. none.")
    ap.add_argument("--additive-head", dest="additive_head", action="store_true",
                    help="[sumgnn] EXCESS-OVER-ADDITIVE decomposition. Turns on the encoder's two "
                         "per-drug solo blocks AND switches the decoder to `additive`, which "
                         "predicts s_A / s_B (does each drug cause the axis ALONE, supervised by "
                         "SIDER/OnSIDES on covered drugs) and scores the pair as "
                         "logit(Bliss(s_A,s_B)) + excess. `excess` is then the model's own "
                         "additive-excess -- the ML analogue of RERI -- and is the quantity to rank "
                         "candidates by, so a pair that looks dangerous only because ONE of its "
                         "drugs is dangerous is no longer proposed as a discovery.")
    ap.add_argument("--solo-aux-weight", dest="solo_aux_weight", type=float, default=None,
                    help="weight on the single-drug supervision that identifies s_A/s_B. 0 leaves "
                         "the additive/excess split arbitrary; default 1.0.")
    ap.add_argument("--sumgnn-resample", dest="sumgnn_resample", action="store_true",
                    help="[sumgnn] feed the trainer's per-step seed to the subgraph extractor. OFF "
                         "(default) keeps the frozen seed=0 realization every SumGNN result so far "
                         "used -- the audit-r8 bug, still live for this baseline and handicapping "
                         "it. Turn ON only for runs where the baseline is meant to be un-handicapped, "
                         "and say so in the table.")
    ap.add_argument("--candidate-mode", dest="candidate_mode",
                    choices=["graph_connected", "shared_axis"], default=None,
                    help="how the candidate pool is defined. graph_connected (default): widely "
                         "prescribed + has a pharmacological edge + within n_layers hops + "
                         "unrecorded -- never consults the DDI label table. shared_axis: legacy "
                         "label-based pool (ablation only).")
    ap.add_argument("--candidate-axes-mode", dest="candidate_axes_mode",
                    choices=["all", "shared"], default=None,
                    help="which ADE axes to ask of each candidate pair (default all = label-free).")
    ap.add_argument("--jk-readout", dest="jk_readout", action="store_true",
                    help="Jumping-Knowledge readout: hand the decoder EVERY propagation layer, not "
                         "just the last. sumgnn/knowddi already do this; costs no extra compute.")
    ap.add_argument("--drnl", dest="drnl", action="store_true",
                    help="double-radius node labelling (SEAL 2018): gate each node's outgoing "
                         "messages by its (hops-from-seed, hops-from-target) label. Lets the model "
                         "see CONVERGENCE -- a node equidistant from both drugs -- which our "
                         "seed-outward propagation currently cannot express. sumgnn has this; we "
                         "do not. Gate is 2*sigmoid(table), zero-init, so off == on at step 0.")
    ap.add_argument("--lr", dest="lr", type=float, default=None,
                    help="peak learning rate (default 1e-3, which had never been varied because "
                         "no flag exposed it). With --lr-schedule cosine the warmup makes a larger "
                         "peak safe.")
    ap.add_argument("--hybrid-entity", dest="hybrid_entity", action="store_true",
                    help="M mode: add a zero-init per-DRUG embedding, MASKED to the split's train "
                         "drugs. Recovers the transductive signal knowddi/sumgnn get from their "
                         "entity table without feeding untrained rows to unseen drugs.")
    ap.add_argument("--lr-schedule", dest="lr_schedule", choices=("plateau", "cosine"), default=None,
                    help="plateau (default, and effectively constant: its patience 10 exceeds the "
                         "early-stop patience) | cosine (per-step warmup + cosine decay).")
    ap.add_argument("--warmup-epochs", dest="warmup_epochs", type=float, default=None)
    ap.add_argument("--cosine-horizon", dest="cosine_horizon", type=int, default=None,
                    help="epochs the cosine decays over. Set it to the epoch count the run will "
                         "actually reach -- defaulting to max_epochs (100) barely decays at all.")
    ap.add_argument("--ema-decay", dest="ema_decay", type=float, default=None,
                    help="0 = off. EMA weights are both evaluated and saved to best.pt.")
    ap.add_argument("--patience", dest="patience", type=int, default=None)
    ap.add_argument("--slice-weighting", dest="slice_weighting", action="store_true",
                    help="re-weight the TRAINING loss by de-obviousness slice (ddi_pipeline.slices). "
                         "Never touches val/test.")
    ap.add_argument("--emergent-weight", dest="emergent_weight", type=float, default=None)
    ap.add_argument("--obvious-weight", dest="obvious_weight", type=float, default=None)
    ap.add_argument("--obvious-partial-weight", dest="obvious_partial_weight", type=float,
                    default=None,
                    help="loss weight for the obvious_partial slice (one endpoint uncovered, the "
                         "other documented as a solo cause -> explained, not a discovery). "
                         "Unset/-1 follows --obvious-weight, which is the semantically right "
                         "default since these rows ARE obvious.")
    ap.add_argument("--slice-source", dest="slice_source", default=None,
                    choices=["sider", "onsides", "both"],
                    help="single-drug ADE reference defining emergent/obvious/unknown. "
                         "sider=1,047 covered drugs (default); "
                         "onsides=1,930; both=union of 2,143 and the STRICT reading -- a pair is "
                         "emergent only when NEITHER reference documents solo causation.")
    ap.add_argument("--m-coattn", dest="m_coattn_heads", type=int, default=None,
                    help="M mode: S x S SSI-DDI-style co-attention across the two seeds' S "
                         "substructure blocks, projected to hidden and appended to the readout. "
                         "0=off. Needs hidden %% S == 0 and (hidden/S) even.")
    ap.add_argument("--decoder-hidden", dest="decoder_hidden", type=int, default=None,
                    help="width of the MLP decoder's hidden layer (--decoder mlp). Default 64, "
                         "which is a hard bottleneck under a 512-wide readout.")
    ap.add_argument("--neg-per-pos", dest="neg_per_pos", type=int, default=None,
                    help="corrupted negatives per positive (default 1). RAISING THIS SHRINKS THE "
                         "RECEPTIVE FIELD: the batch subgraph budget is shared by ALL queries, so "
                         "nodes/pair = subgraph_max_nodes / (batch_queries * (1+neg_per_pos)). "
                         "Scale --subgraph-max-nodes by the same factor or the comparison is "
                         "confounded by receptive field, not negatives.")
    ap.add_argument("--m-seed-readout", dest="m_seed_readout", action="store_true",
                    help="EmerGNN 'M' mode: put the seed (=ChemBERTa projection) back in the pair "
                         "readout, as E mode and ALL FOUR baselines already do. Without it the only "
                         "route from molecular structure to the decoder is survival through L layers "
                         "of propagation. out_dim 2*hidden -> 4*hidden. Default off.")
    ap.add_argument("--init-encoder-from", dest="init_encoder_from", default=None,
                    help="EXPERIMENT C: a scripts/pretrain_kg.py checkpoint; transfers "
                         "node_emb and the input projection(s) only.")
    ap.add_argument("--freeze-encoder", dest="freeze_encoder", action="store_true",
                    help="EXPERIMENT C variant 3: train the decoder only.")
    ap.add_argument("--featurizer", dest="featurizer", default=None,
                    help="override cfg.featurizer (EXPERIMENT D uses `typed`).")
    ap.add_argument("--emb-dim", dest="emb_dim", type=int, default=0,
                    help="override cfg.emb_dim; must equal the featurizer cache width.")
    ap.add_argument("--zero-layers", dest="zero_layers", action="store_true",
                    help="EXPERIMENT P1: ZERO message-passing layers, so the pair score is "
                         "a function of the seeded node states alone. --n-layers cannot "
                         "express this: it is consumed as `if args.n_layers:`, so 0 means "
                         "'use the default'. --sumgnn-target-feat and --sumgnn-knn-prior "
                         "still READ the graph without propagating, so P1a ('no graph') "
                         "must also turn those off while P1b ('no propagation') leaves "
                         "them on. See docs/P_EXPERIMENTS.md.")
    ap.add_argument("--rewire-drug-gene", dest="rewire_drug_gene", default="off",
                    choices=["off", "rewire", "shuffle_rel", "both"],
                    help="EXPERIMENT P2: degree-preserving rewiring of the drug->gene "
                         "edges and/or a permutation of their relation labels. Destroys "
                         "which drug hits which gene; both degree sequences survive.")
    ap.add_argument("--shuffle-labels", dest="shuffle_labels", default="off",
                    choices=["off", "axis", "pair", "both"],
                    help="GATE-0 negative control: destroy TRAIN+VAL supervision, keep test "
                         "labels true. 'axis' permutes the per-pair axis matrix (the null for "
                         "the within-row MRR/hits@K statistic); 'pair' re-draws each row's "
                         "endpoints inside its own partition (the null for macro AUROC, ~0.5); "
                         "'both' applies pair then axis.")
    ap.add_argument("--disease-gene-cap", dest="disease_gene_cap", type=int, default=0,
                    help="EXPERIMENT E1: max disease_gene edges per disease (0 = no cap).")
    ap.add_argument("--typed-node-proj", dest="typed_node_proj", action="store_true",
                    help="EXPERIMENT D: per-node-type input projection W_type.")
    ap.add_argument("--no-node-id-emb", dest="no_node_id_emb", action="store_true",
                    help="EXPERIMENT D variant 3: no per-node ID embedding in the h0 seed.")
    ap.add_argument("--shortcut-only-graph", dest="shortcut_only_graph", action="store_true",
                    help="EXPERIMENT B2: keep only the drug->ADE shortcut edges, delete every "
                         "biological relation. Needs --drop-solo-ade-edges OFF.")
    ap.add_argument("--drop-solo-ade-edges", dest="drop_solo_ade_edges", action="store_true",
                    help="DISCOVERY: drop drug->phenotype ADVERSE_DRUG_REACTION/ASSOCIATED_WITH so "
                         "the flow cannot bridge two drugs through an ADE each already causes ALONE "
                         "-- that bridge is the opposite of the EMERGENT ADE we claim to discover, "
                         "and it is recoverable by intersecting two ADR lists with no model.")
    ap.add_argument("--axis-conditioned", dest="axis_conditioned", action="store_true",
                    help="E1: append a learned ADE-axis embedding to the relation-attention query "
                         "so the propagation -- and therefore the explanation path stage7 recovers "
                         "-- is axis-specific. Without it the attention is a function of the drug "
                         "pair alone and every axis of a pair receives a byte-identical top_path, "
                         "so 'why THIS ADE' cannot be answered. Costs ~1x (training supervises the "
                         "pair's true axes only; measured mean 1.04 of 34).")
    ap.add_argument("--dump-config", dest="dump_config", default=None,
                    help="EXPERIMENT C: write this run's PipelineConfig to PATH as JSON and exit "
                         "before stage0, so scripts/pretrain_kg.py --config gets a config that "
                         "matches the finetune by construction rather than by hand.")
    ap.add_argument("--tag", type=str, default="")
    args = ap.parse_args()
    run(args)


def _rp(*a, **k):
    """print on rank 0 only. Under torchrun every rank executes this driver and would emit the
    SAME banner N times; the log stays readable and, more importantly, honest about how many
    processes are doing distinct work (exactly one prints, all N train)."""
    if ddp.is_main():
        print(*a, **k)


def run(args) -> dict:
    """Train+evaluate+discover one model (args = the argparse namespace, or any object with
    the same attributes). Writes results/<tag>/ and RETURNS the summary dict. Reused by the
    unified multi-baseline runner (scripts/run_all_baselines.py)."""
    t0 = time.time()
    # Data parallelism. No-op unless launched under torchrun (RANK/WORLD_SIZE in env), in which case
    # this pins THIS rank to its own GPU before any tensor is allocated -- resolve_device() then
    # returns cuda:<local_rank> instead of a bare "cuda" that would put all ranks on card 0.
    ddp.setup(args.device)
    autoload()
    cfg = build_config(args)
    # Graph-level ablation flags -> apply for EVERY model (emergnn + baselines) uniformly, so the
    # baseline path honors them instead of silently ignoring the flag while stamping the tag.
    # (Idempotent for emergnn, whose build_config already applies mechanism.)
    cfg.pd_relation_only = bool(getattr(args, "pd_relation_only", False))
    cfg.drop_indication_edges = bool(getattr(args, "drop_indication_edges", False))
    cfg.drop_contradicted_axes = bool(getattr(args, "drop_contradicted_axes", False))
    cfg.drop_solo_ade_edges = bool(getattr(args, "drop_solo_ade_edges", False))
    cfg.shortcut_only_graph = bool(getattr(args, "shortcut_only_graph", False))
    if getattr(args, "featurizer", None):
        cfg.featurizer = str(args.featurizer)
    if int(getattr(args, "emb_dim", 0) or 0):
        cfg.emb_dim = int(args.emb_dim)
    cfg.disease_gene_cap = int(getattr(args, "disease_gene_cap", 0) or 0)
    cfg.rewire_drug_gene = str(getattr(args, "rewire_drug_gene", "off") or "off")
    cfg.shuffle_labels = str(getattr(args, "shuffle_labels", "off") or "off")
    cfg.typed_node_proj = bool(getattr(args, "typed_node_proj", False))
    cfg.no_node_id_emb = bool(getattr(args, "no_node_id_emb", False))
    cfg.m_seed_readout = bool(getattr(args, "m_seed_readout", False))
    cfg.jk_readout = bool(getattr(args, "jk_readout", False))
    cfg.drnl = bool(getattr(args, "drnl", False))
    cfg.hybrid_entity = bool(getattr(args, "hybrid_entity", False))
    cfg.train.slice_weighting = bool(getattr(args, "slice_weighting", False))
    for _a, _o in (("lr", None), ("lr_schedule", None), ("warmup_epochs", None), ("cosine_horizon", None),
                   ("ema_decay", None), ("patience", None), ("emergent_weight", None),
                   ("obvious_weight", None), ("obvious_partial_weight", None),
                   ("solo_aux_weight", None), ("weight_decay", None),
                   ("slice_source", None)):
        _v = getattr(args, _a, _o)
        if _v is not None:
            setattr(cfg.train, _a, _v)
    if getattr(args, "m_coattn_heads", None) is not None:
        cfg.m_coattn_heads = int(args.m_coattn_heads)
    if getattr(args, "decoder_hidden", None) is not None:
        cfg.decoder_cfg.hidden_dims = (int(args.decoder_hidden),)
    if getattr(args, "neg_per_pos", None) is not None:
        cfg.train.neg_per_pos = int(args.neg_per_pos)
    if getattr(args, "candidate_mode", None):
        cfg.candidate_mode = str(args.candidate_mode)
    if getattr(args, "candidate_axes_mode", None):
        cfg.candidate_axes_mode = str(args.candidate_axes_mode)
    if getattr(args, "drop_disease_gene", False):
        cfg.support_edge_files = tuple(f for f in cfg.support_edge_files if f != "disease_gene")
    if getattr(args, "mechanism", False):
        cfg.train.mechanism_only = True
        cfg.train.aggr_deg_norm = True
    # B (de-saturation) — MUST come AFTER the mechanism block above (which force-sets deg_norm=True),
    # else --no-deg-norm is silently clobbered. Idempotent with build_config's _apply_desaturate.
    if getattr(args, "force_subgraph", False):
        cfg.train.subgraph_extract = True
        cfg.train.subgraph_min_nodes = 0
    if getattr(args, "no_deg_norm", False):
        cfg.train.aggr_deg_norm = False
    if getattr(args, "adv_temp", 0.0):          # C: self-adversarial loss (fix saturation)
        cfg.loss.adv_temp = float(args.adv_temp)
    if getattr(args, "interaction_margin", 0.0):   # interaction objective (fix single-drug propensity)
        cfg.loss.interaction_margin = float(args.interaction_margin)
    if getattr(args, "interaction_negs", 1) != 1:
        cfg.loss.interaction_negs = int(args.interaction_negs)
    if getattr(args, "interaction_mode", "margin") != "margin":
        cfg.loss.interaction_mode = str(args.interaction_mode)
    if getattr(args, "interaction_temp", 1.0) != 1.0:
        cfg.loss.interaction_temp = float(args.interaction_temp)
    if getattr(args, "interaction_hard", False):
        cfg.loss.interaction_hard = True
    if getattr(args, "faithful_neg_hard", False):
        cfg.loss.faithful_neg_hard = True
    if getattr(args, "axis_conditioned", False):
        cfg.axis_conditioned = True
    if getattr(args, "sumgnn_qattn", False):
        cfg.sumgnn_qattn = True
    if getattr(args, "sumgnn_resample", False):
        cfg.sumgnn_resample = True
    if getattr(args, "sumgnn_conv_readout", False):
        cfg.sumgnn_conv_readout = True
    if getattr(args, "sumgnn_dropout", None) is not None:
        cfg.sumgnn_dropout = float(args.sumgnn_dropout)
    if getattr(args, "sumgnn_zero_unseen", False):
        cfg.sumgnn_zero_unseen = True
    if getattr(args, "sumgnn_target_feat", False):
        cfg.sumgnn_target_feat = True
    if getattr(args, "sumgnn_knn_prior", False):
        cfg.sumgnn_knn_prior = True
    if getattr(args, "sumgnn_knn_k", None) is not None:
        cfg.sumgnn_knn_k = int(args.sumgnn_knn_k)
    if getattr(args, "decoder", None):
        cfg.decoder = str(args.decoder)
    if getattr(args, "additive_head", False):
        # One switch, BOTH halves: the encoder must EMIT the two solo blocks and the decoder must
        # READ them. Setting only one silently produces a wrong input layout, so they are never
        # independent -- and this must run AFTER --decoder or that flag would clobber it.
        cfg.sumgnn_solo_head = True
        if getattr(args, "decoder", None) not in (None, "additive"):
            raise SystemExit(
                f"--additive-head requires the additive decoder; --decoder {args.decoder} "
                f"cannot read the solo blocks. Drop one of the two flags.")
        cfg.decoder = "additive"
    if getattr(args, "hidden", 0):
        cfg.hidden = int(args.hidden)
    if getattr(args, "n_layers", 0):
        cfg.n_layers = int(args.n_layers)   # shared block -> baselines honor --n-layers too (KnowDDI reads
        #                                     config.n_layers); build_config only applied it for emergnn,
        #                                     silently ignoring it for a depth-matched baseline comparison.
        if args.model == "ssiddi":          # ssiddi's "depth" is its substructure count S, set via
            cfg.encoder_kwargs["n_substructs"] = int(args.n_layers)   # encoder_kwargs/decoder_kwargs which
            cfg.decoder_kwargs["n_substructs"] = int(args.n_layers)   # SHADOW config.n_layers -> propagate
            #                                   so --n-layers actually takes effect for a depth-matched sweep.
    if getattr(args, "zero_layers", False):
        cfg.n_layers = 0                 # EXPERIMENT P1; see --zero-layers
    # memory-pressure overrides (tune DOWN if CUDA OOM; 0 = keep config default)
    if getattr(args, "batch_queries", 0):
        cfg.train.batch_queries = int(args.batch_queries)
    if getattr(args, "subgraph_max_nodes", 0):
        cfg.train.subgraph_max_nodes = int(args.subgraph_max_nodes)
    if getattr(args, "subgraph_fanout", 0):
        cfg.train.subgraph_fanout = int(args.subgraph_fanout)
    if getattr(args, "chunk_mb", 0):
        cfg.train.chunk_mem_budget_mb = int(args.chunk_mb)
    if getattr(args, "amp", False):
        cfg.train.amp = True
    if getattr(args, "grad_checkpoint", False):
        cfg.train.grad_checkpoint = True
    if getattr(args, "seed", None) is not None:
        cfg.seed = int(args.seed)                 # multi-seed CIs (P1): varies init + neg-sampling + monitor fold
    if getattr(args, "baseline_subgraph_fanout", None) is not None:
        cfg.baseline_subgraph_fanout = int(args.baseline_subgraph_fanout)   # sumgnn/knowddi receptive field
    if getattr(args, "baseline_subgraph_max_nodes", None) is not None:
        cfg.baseline_subgraph_max_nodes = int(args.baseline_subgraph_max_nodes)
    tag = args.tag or (f"{args.model}_{args.scale}_{cfg.split_kind}_{cfg.emergnn_feat}"
                       + ("_mech" if getattr(args, "mechanism", False) else "")
                       + ("_pdonly" if cfg.pd_relation_only else "")
                       + ("_noindic" if cfg.drop_indication_edges else "")
                       + ("_nocontra" if cfg.drop_contradicted_axes else "")
                       + ("_nosolo" if getattr(cfg, "drop_solo_ade_edges", False) else "")
                       + ("_shortcut" if getattr(cfg, "shortcut_only_graph", False) else "")
                       + ("_typed" if getattr(cfg, "typed_node_proj", False) else "")
                       + (f"_dg{cfg.disease_gene_cap}" if getattr(cfg, "disease_gene_cap", 0) else "")
                       + ("_L0" if int(getattr(cfg, "n_layers", 4)) == 0 else "")
                       + (f"_rw{cfg.rewire_drug_gene}"
                          if str(getattr(cfg, "rewire_drug_gene", "off")) != "off" else "")
                       + (f"_shuf{cfg.shuffle_labels}"
                          if str(getattr(cfg, "shuffle_labels", "off")) != "off" else "")
                       + ("_pre" if getattr(args, "init_encoder_from", None) else "")
                       + ("_frozen" if getattr(args, "freeze_encoder", False) else "")
                       + ("_noid" if getattr(cfg, "no_node_id_emb", False) else "")
                       + ("_ax" if getattr(cfg, "axis_conditioned", False) else "")
                       + ("_tr" if cfg.fusion.use_transformer else "")
                       + ("_cl" if cfg.fusion.use_cl else "")
                       + ("" if args.scale == "full" else f"_d{args.drugs}"))
    run_dir = HOME / "results" / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    _rp(f"[run] tag={tag} scale={args.scale} device={cfg.device} split={cfg.split_kind} "
          f"feat={cfg.emergnn_feat} epochs={cfg.train.max_epochs} "
          f"subgraph={cfg.train.subgraph_extract}", flush=True)

    # EXPERIMENT C: pretrain_kg.py takes a config JSON, and the tensors it transfers
    # (node_emb, feat_proj/type_proj) are shaped by num_nodes / hidden / feature width. Writing
    # that JSON from a hand-built config would let the two drift apart silently and the transfer
    # would then die on a shape mismatch mid-queue. Dumping it from the finetune's OWN config,
    # at the last point before the graph is touched, makes the match structural.
    if getattr(args, "dump_config", None):
        import json as _json
        _p = Path(args.dump_config); _p.parent.mkdir(parents=True, exist_ok=True)
        _p.write_text(_json.dumps(cfg.to_dict(), indent=2, default=str))
        _rp(f"[dump-config] {_p}", flush=True)
        return {"dumped": str(_p)}

    bundle = load_stage0(cfg)
    g, lab = bundle.graph, bundle.labels
    cfg.n_ade_axes = int(lab.n_axes)      # axis-embedding table must match the label set
    arp = rel_layout(g.relation_vocab.num_base)["all_rel_prop"]
    _rp(f"[run] graph: nodes={g.num_nodes} drugs={g.num_drugs} edges={g.num_edges} "
          f"PD-positives={lab.num_positives} axes={lab.n_axes} ({time.time()-t0:.0f}s)", flush=True)

    g_np, _ = make_generators(cfg.seed)
    split = make_splitter(cfg).split(lab.pairs.numpy(), bundle.drug_dates, g_np)
    _rp(f"[run] split {cfg.split_kind}: train={len(split.train_idx)} val={len(split.val_idx)} "
          f"test={len(split.test_idx)} heldout_drugs={len(split.heldout_drugs)}", flush=True)
    # GATE-0 NEGATIVE CONTROL. Must land HERE: after the split exists (it is computed from the
    # true pairs, so the partitions are the real ones) and before the NegativeSampler, the KGs,
    # or the checkpoint's label_fingerprint. The fingerprint is therefore the DESTROYED labels',
    # which is what makes a self-chaining resume safe and also means score_expA will refuse to
    # re-score this run against the true labels -- correct, and the reason the control reports
    # from its own in-run summary.json instead.
    shuf_info = apply_shuffle_label_control(
        lab, split, str(getattr(cfg, "shuffle_labels", "off")),
        int(getattr(cfg, "shuffle_label_seed", 20261101)))
    if shuf_info.get("mode", "off") != "off":
        _rp(f"[run] SHUFFLE-LABEL CONTROL {shuf_info}", flush=True)

    sampler = NegativeSampler(cfg, bundle.known_pairs, split.train_drugs, bundle.drug_axis_profile)
    # audit-r7 A2: register the held-out drugs so EVAL negatives can be composition-matched to the
    # positives (training negatives keep the train-only pool -- attach_heldout_pool does not touch
    # sample()/sample_corrupted()). Without this, "#held-out endpoints" is a zero-parameter rule that
    # scores macro AUROC 1.0000 on S2 and 0.77 on S1.
    sampler.attach_heldout_pool(split.heldout_drugs)

    # train_drugs is needed by hybrid_entity to build its seen mask; every other encoder
    # takes it as an ignored **kwargs extra.
    feat = build_featurizer(cfg)
    enc = build_encoder(cfg, g, train_drugs=split.train_drugs)
    # ---- EXPERIMENT C: start from the KG-pretrained pair-independent tensors ----------------
    if getattr(args, "init_encoder_from", None):
        _pre = torch.load(args.init_encoder_from, map_location="cpu", weights_only=False)
        _st = _pre.get("state", _pre)
        # Only node_emb and the input projection(s) transfer. Everything else in SumGNN is
        # defined relative to a pair's subgraph and has no counterpart in a DistMult triple.
        _want = {k: v for k, v in _st.items()
                 if k.startswith(("node_emb.", "feat_proj.", "type_proj."))}
        _have = enc.state_dict()
        _ok = {k: v for k, v in _want.items() if k in _have and _have[k].shape == v.shape}
        _bad = {k: (tuple(v.shape), tuple(_have[k].shape)) for k, v in _want.items()
                if k in _have and _have[k].shape != v.shape}
        if _bad:
            raise SystemExit(f"--init-encoder-from: shape mismatch {_bad}. The pretrain run and "
                             f"this run must share hidden size, feature width and typed/untyped "
                             f"projection.")
        if not _ok:
            raise SystemExit(f"--init-encoder-from: nothing transferable in "
                             f"{args.init_encoder_from} (keys {sorted(_st)[:6]}...)")
        enc.load_state_dict(_ok, strict=False)
        _rp(f"[pretrain] loaded {len(_ok)} tensors from {args.init_encoder_from} "
            f"(best val MRR {_pre.get('best_val_mrr')}): {sorted(_ok)}", flush=True)
        if getattr(args, "freeze_encoder", False):
            for _p in enc.parameters():
                _p.requires_grad_(False)
            _n = sum(1 for _p in enc.parameters())
            _rp(f"[pretrain] encoder FROZEN ({_n} parameter tensors); decoder trains alone",
                flush=True)
    dec = build_decoder(cfg, in_dim=enc.out_dim)
    trainer = Trainer(cfg, enc, dec, feat, bundle, all_rel_prop=arp)
    # Trainer wraps enc in a FusedEncoder when --transformer; use trainer.encoder EVERYWHERE below so
    # discovery_eval/stage6/full_discovery apply the readout too (decoder was trained on refined repr).
    enc = trainer.encoder
    cl_params = list(trainer.cl_head.parameters()) if trainer.cl_head is not None else []
    n_params = int(sum(p.numel() for p in chain(enc.parameters(), dec.parameters(), cl_params)))
    _rp(f"[run] model on {trainer.device}: out_dim={enc.out_dim} params={n_params:,} "
          f"transformer={cfg.fusion.use_transformer} cl={cfg.fusion.use_cl}", flush=True)

    # crash-safe auto-resume: if this run_dir already has a checkpoint, continue from it
    # (exact: weights + optimizer + scheduler + RNG). --fresh ignores it and restarts.
    resume_ckpt = None
    ckpt_path = run_dir / "checkpoint.pt"
    if not getattr(args, "fresh", False) and ckpt_path.exists():
        resume_ckpt = str(ckpt_path)
        _rp(f"[run] found {ckpt_path.name} -> AUTO-RESUME (pass --fresh to restart)", flush=True)

    ttr = time.time()
    fit = trainer.fit(split, sampler, g_np, run_dir=str(run_dir), resume_ckpt=resume_ckpt)
    # Training is over and every rank broke out of the epoch loop on the SAME epoch (the early-stop
    # test reads the broadcast val_aupr). Tear the process group down HERE rather than at the end of
    # run(): from this point only rank 0 works, and its held-out eval + stage6 candidate generation
    # can run for tens of minutes -- long enough for an outstanding collective on the idle ranks to
    # trip the NCCL watchdog. After teardown the other ranks have nothing left to contribute
    # (weights are identical on every rank), so they return.
    _was_main = ddp.is_main()
    ddp.teardown()
    if not _was_main:
        return {}
    print(f"[run] trained {len(fit['history'])} epochs in {time.time()-ttr:.0f}s; "
          f"best_val_macro_aupr={fit['best_val_macro_aupr']:.4f} (epoch {fit['best_epoch']})", flush=True)
    for h in fit["history"][-5:]:
        _rp(f"        epoch {h['epoch']}: loss={h['loss']:.4f} val_aupr={h['val_aupr']:.4f}", flush=True)

    # ---- select the model we actually report on: best.pt, NOT the last epoch ----------------------
    # Trainer.fit writes best.pt on every val improvement but never restores it before returning, so
    # `trainer.encoder` holds the LAST epoch's weights -- after an early stop that is `patience` (=8)
    # epochs past the selected checkpoint. Without this, summary.json's metrics and the candidates
    # written below describe a DIFFERENT model than the best.pt that gen_candidates.py:231 and
    # eval_checkpoint.py:137 load, so the reported number and the shipped model disagree (audit-r7).
    best_path = run_dir / "best.pt"
    if best_path.exists():
        _bck = load_checkpoint(str(best_path))
        restore_into(_bck, encoder=enc, decoder=dec, featurizer=trainer.featurizer,
                     bundle=bundle, all_rel_prop=arp, config=cfg)
        _rp(f"[run] restored best.pt (epoch {fit['best_epoch']}, val_macro_aupr="
              f"{fit['best_val_macro_aupr']:.4f}) for eval + candidate generation", flush=True)
    else:
        _rp("[run] WARNING: no best.pt -> reporting LAST-EPOCH weights (they are not the selected "
              "model; any metric below is not the one gen_candidates will reproduce)", flush=True)

    # train-on-all (split=all) holds out NO test set -> skip the held-out report (there is nothing
    # to generalize to here; the s1/s2/random report runs carry the evaluation story).
    if len(split.test_idx) > 0:
        # audit-r7 A3: the TEST negatives come from a dedicated fixed generator, NOT from g_np.
        # g_np has been consumed by training for a model-dependent number of draws, so reusing it
        # gave every model a different evaluation set (measured: one extra draw changed ~80% of the
        # negatives; the resulting AUPR spread matches the A-vs-B gap being reported).
        faithful = trainer.evaluate(trainer.test_kg, split.test_idx, sampler, eval_neg_rng("test"),
                                    bootstrap=AXIS_BOOTSTRAP)
        fo = faithful["overall"]
        # VAL evaluation of the SELECTED weights. The per-axis handoff gate must be decided on
        # validation, never on test: gating candidate axes by their test AUPR and then reporting
        # test AUPR would be selecting on the set we report on. Cheap (val is 10% of positives) and
        # it is the only place the gate's input can come from without leaking.
        # SPLIT THE VALIDATION FOLD. Half decides the Layer 1 axis gate, the other half is the
        # Layer 3 conformal calibration. Calibrating on the same per-axis rows the gate selected on
        # would feed a per-axis selection straight back into the per-axis null.
        from ddi_pipeline.conformal import split_gate_calibration
        _gate_idx, _calib_idx = split_gate_calibration(split.val_idx, seed=cfg.seed)
        # bootstrap ON for the gate fold: axis_health reports a per-axis CI + p (H0: AUROC=0.5)
        # and applies BH across the 17-axis family. This is the ONLY family we BH.
        faithful_val = trainer.evaluate(trainer.valid_kg, _gate_idx, sampler, eval_neg_rng("val"),
                                        bootstrap=AXIS_BOOTSTRAP)
        _fmt = lambda k: (f"{fo[k]:.4f}" if fo.get(k) is not None else "nan")
        _rp(f"[run] FAITHFUL 1:1 test: AUROC={_fmt('auroc')} AUPR={_fmt('aupr')} "
              f"AP@50={_fmt('ap50')}", flush=True)
        disc = discovery_eval(enc, dec, trainer.test_kg, trainer.node_feat, bundle, split.test_idx,
                              np.random.default_rng(7), neg_ratio=100, ks=(10, 50, 100), max_pos=500)
        if disc.get("n_queries", 0):
            _rp(f"[run] DISCOVERY 1:{disc['neg_ratio']} (n={disc['n_queries']}): "
                  f"AUPR={disc['aupr']:.4f} (lift {disc['aupr_lift']:.1f}x) "
                  f"MRR lift {disc['mrr_lift']:.1f}x Hits@10={disc['hits@10']:.3f}", flush=True)
    else:
        faithful, faithful_val, disc = {"overall": {}}, {"overall": {}}, {"n_queries": 0}
        _gate_idx = _calib_idx = np.asarray([], dtype=np.int64)
        _rp("[run] split=all (train-on-all): no held-out TEST -> skipping faithful/discovery "
              "report (best.pt selected on the 5% monitor fold)", flush=True)

    # ---- degree-only (propensity) baseline on the SAME eval set --------------------------------
    # Mandatory under the transductive --split random the deployment uses: it is the number that
    # says how much of the headline AUROC is interaction modelling and how much is remembering
    # which drugs interact often. Reported always, never suppressed.
    from ddi_pipeline.eval_suite import propensity_baseline
    prop = propensity_baseline(bundle, split, sampler, eval_neg_rng("prop"))
    _fo = faithful.get("overall", {})
    _rp(f"[run] PROPENSITY (degree-only) baseline on the same set: AUROC={prop['auroc']:.4f} "
        f"AUPR={prop['aupr']:.4f}   vs model AUROC={_fo.get('auroc', float('nan')):.4f} "
        f"AUPR={_fo.get('aupr', float('nan')):.4f}", flush=True)
    if np.isfinite(prop.get("auroc", np.nan)) and np.isfinite(_fo.get("auroc", np.nan)):
        _gap = _fo["auroc"] - prop["auroc"]
        _rp(f"[run]   interaction gap (model - degree-only) = {_gap:+.4f}"
            + ("   <-- SMALL: the split is transductive, so most of the score may be popularity, "
               "not interaction. Report both." if _gap < 0.05 else ""), flush=True)

    # ---- per-axis learning diagnostics + handoff gate (decided on VAL) ---------------------------
    from ddi_pipeline.eval_suite import axis_health_report
    _axn = list(bundle.labels.axis_names)
    _tc = {a: int(bundle.labels.labels.numpy()[split.train_idx][:, i].sum())
           for i, a in enumerate(_axn)}
    axis_health = axis_health_report(decoder=dec, encoder=enc, axis_names=_axn, train_counts=_tc,
                                     val_per_axis=faithful_val["overall"].get("per_axis"))
    _rp(f"\n[axis-health] gate = BH q < {axis_health['gate_q']:.2f} "
        f"(H0: AUROC=0.5, paired bootstrap, BH over the axis family). AUPR is reported, not gated."
        if axis_health["gate_live"] else
        "\n[axis-health] NO validation fold (--split all) -> the AUPR bar is NOT applied; only "
        "dead decoder rows are rejected. Do not describe this run's axes as held-out-validated.",
        flush=True)
    _rp(f"{'axis':26}{'n_train':>9}{'val_AUPR':>10}{'val_AUROC':>11}{'95% CI':>18}"
        f"{'BH q':>9}  flags", flush=True)
    for a in _axn:
        h = axis_health["per_axis"][a]
        fl = ("DEAD " if h["dead_decoder_row"] else "") + ("E1-WEAK " if h["e1_embedding_weak"] else "")
        fl += "pass" if h["passes_handoff_gate"] else "GATED-OUT"
        if h["gate_fail_reason"]:
            fl += f" [{h['gate_fail_reason']}]"
        _ci = (f"[{h['val_auroc_ci_lo']:.3f},{h['val_auroc_ci_hi']:.3f}]"
               if np.isfinite(h["val_auroc_ci_lo"]) else "        n/a")
        _q = f"{h['val_auroc_q']:.4f}" if np.isfinite(h["val_auroc_q"]) else "   n/a"
        _rp(f"{a:26}{h['n_train_pos']:>9,}{h['val_aupr']:>10.4f}{h['val_auroc']:>11.4f}"
            f"{_ci:>18}{_q:>9}  {fl}", flush=True)
    _rp(f"[axis-health] BH family = {axis_health['bh_family_size']} measurable axes; "
        f"{axis_health['n_axes_beating_chance_q05']} beat chance at q<0.05", flush=True)
    if axis_health["axes_gated_out"]:
        _rp(f"[axis-health] {len(axis_health['axes_gated_out'])} axis/axes will emit NO candidates: "
            f"{axis_health['axes_gated_out']}", flush=True)

    # SKIP_STAGE6=1 skips the (CPU-slow) candidate generation + path explanation. Ablation needs
    # only train + faithful/discovery eval; candidates are a separate downstream concern.
    import os
    df, serve, summary_layers = None, None, None
    if os.environ.get("SKIP_STAGE6"):
        _rp("[run] SKIP_STAGE6 -> stage6 candidate/explain 건너뜀 (train+eval만 사용)", flush=True)
    else:
        if getattr(cfg.train, "mechanism_only", False):
            from ddi_pipeline.propagation_kg import lift_support_to_prop
            serve = lift_support_to_prop(g)           # DDI-free: match the mechanism-first model
        else:
            serve = build_serve_kg(g, bundle.known_pairs)
        # Same gate as gen_candidates. Without it this run writes a candidates.parquet containing
        # axes the axis-health report just rejected, sitting next to the gated one under an
        # identical filename -- the reader has no way to tell which admission rule produced which.
        df = run_stage6_infer(cfg, enc, dec, bundle, trainer.node_feat, eval_kg=serve,
                              allowed_axes=axis_health["allowed_axis_indices"])
        if len(df):
            # mechanistic path explanation is EmerGNN-specific (relation-attention beam search) and
            # operates on the FLOW internals (pre-readout) -> use the base encoder, not the wrapper;
            # baselines emit ranked candidates without top_path.
            base_enc = getattr(enc, "base", enc)
            if hasattr(base_enc, "query_relation_weights"):
                df = explain_candidates(base_enc, serve, bundle, trainer.node_feat, df,
                                        n_layers=cfg.n_layers, top_n=min(50, len(df)))
            # COMPLEMENTARY-EXPOSURE view. top_path is a walk from drug A to drug B -- it shows the
            # two are connected but the ADE never appears on it, so it cannot answer "why THIS
            # ADE". This adds the triangle (each drug's targets -> the queried ADE's gene module,
            # and whether the two target sets are separated), which is the part a clinician reads.
            # Threshold-free columns; never drops a row; degrades to empty columns if the module
            # table is absent.
            try:
                from convergence_score import annotate_candidates
                df = annotate_candidates(df)
            except Exception as _e:
                _rp(f"[run] convergence annotation skipped: {type(_e).__name__}: {_e}", flush=True)
            df.to_parquet(run_dir / "candidates.parquet", index=False)
            _rp(f"[run] stage6: {len(df)} ranked novel candidates -> candidates.parquet", flush=True)
            for _, r in df.head(6).iterrows():
                _rp(f"   {r['drug_a_name']} + {r['drug_b_name']} -> {r['ade_axis']} ({r['model_score']:.3f})", flush=True)
                if r.get("top_path"):
                    _rp(f"       why: {r['top_path']}", flush=True)

            # ---- Layer 2 (per-axis top-N) + Layer 3 (Mondrian conformal merge) ------------------
            # Both are written as SEPARATE artifacts beside candidates.parquet rather than
            # replacing it: candidates.parquet stays the full scored set, so a reader can always
            # re-derive either layer and check that we did not quietly move a threshold.
            from ddi_pipeline.conformal import (build_axis_calibration, layer2_per_axis,
                                                layer3_merge, PER_AXIS_N, HANDOFF_N, EMIT_HANDOFF)
            l2 = layer2_per_axis(df, n=PER_AXIS_N)
            l2.to_parquet(run_dir / "candidates_per_axis.parquet", index=False)
            _rp(f"[run] Layer 2: top-{PER_AXIS_N} per axis -> {len(l2)} rows across "
                f"{l2['ade_axis'].nunique()} axes -> candidates_per_axis.parquet", flush=True)
            summary_layers = {"layer2_rows": int(len(l2)),
                              "layer2_axes": int(l2["ade_axis"].nunique()) if len(l2) else 0,
                              "layer3": None}
            if EMIT_HANDOFF:
                # Calibration MUST be scored on the same serve graph as the candidates, and on the
                # VALIDATION fold -- test is what we report on, so calibrating there would tune the
                # hand-off on the set used to judge it.
                cal = build_axis_calibration(enc, dec, serve, trainer.node_feat, bundle,
                                             _calib_idx, axis_names=_axn)
                l3, l3rep = layer3_merge(df, cal, _axn, handoff_n=HANDOFF_N)
                l3.to_parquet(run_dir / "handoff.parquet", index=False)
                _rp(f"[run] Layer 3: {l3rep}", flush=True)
                summary_layers["layer3"] = l3rep
            else:
                _rp(f"[run] Layer 3 OFF (conformal.EMIT_HANDOFF=False): candidates_per_axis.parquet "
                    f"({len(l2)} rows) IS the deliverable -- small enough to test whole, so no "
                    f"cross-axis merge is needed.", flush=True)

    full_df = None
    if args.full_discovery:
        full_df, fmeta = run_full_discovery(cfg, enc, dec, bundle, trainer.node_feat, eval_kg=serve,
                                            drug_scope="smiles", top_k_per_axis=50,
                                            max_pairs=args.max_pairs,
                                            allowed_axes=axis_health["allowed_axis_indices"])
        full_df.to_parquet(run_dir / "full_candidates.parquet", index=False)
        _rp(f"[run] full discovery: {fmeta}", flush=True)

    summary = {
        "tag": tag, "model": args.model, "params": n_params,
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "config": cfg.to_dict(),
        "provenance": {"feature_mode": cfg.emergnn_feat, "featurizer": cfg.featurizer,
                       "subgraph_exact": cfg.train.subgraph_fanout is None,
                       "subgraph_fanout": cfg.train.subgraph_fanout, "device": str(trainer.device),
                       "scale": args.scale},
        "graph": {"nodes": g.num_nodes, "drugs": g.num_drugs, "edges": g.num_edges,
                  "positives": lab.num_positives},
        "split": {"train": len(split.train_idx), "val": len(split.val_idx),
                  "test": len(split.test_idx), "heldout_drugs": len(split.heldout_drugs)},
        # Always present, "off" for every real arm, so a reader never has to infer from absence
        # whether a row is a deployed number or a negative control.
        "shuffle_label_control": shuf_info,
        "train": fit, "faithful_test_1to1": faithful["overall"],
        "faithful_val_1to1": faithful_val["overall"], "axis_health": axis_health,
        "propensity_baseline": prop,
        "candidate_layers": summary_layers,
        "discovery_test_1toR": disc,
        "top_candidates": df.head(50).to_dict(orient="records") if (df is not None and len(df)) else [],
        "wall_clock_s": round(time.time() - t0, 1),
    }
    with open(run_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=1, default=str)
    _rp(f"[run] DONE {time.time()-t0:.0f}s -> {run_dir}/summary.json", flush=True)
    return summary


if __name__ == "__main__":
    main()
