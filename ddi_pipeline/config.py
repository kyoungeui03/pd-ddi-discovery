"""
config.py — single source of truth for the DDI-ADE discovery pipeline.

One `PipelineConfig` dataclass carries every knob every stage needs: paths, device,
task dims, model hyper-params, swap-by-name component selectors, and four nested
sub-configs (train / decoder_cfg / loss / infer) for stage-specific detail.

HARD REQUIREMENTS honored here:
  - PLUGGABILITY: `featurizer`/`encoder`/`decoder` are *names* resolved by the
    registry. Swapping EmerGNN -> GCN, or adding a Transformer/CL head, is a config
    edit + a new @register_* class — no rewrites elsewhere.
  - ONE CONFIG: every stage takes a PipelineConfig and nothing implicit.

No heavy imports (no torch) so this stays cheap to import everywhere.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict, fields
from pathlib import Path
from typing import Any, Optional, Sequence

_PKG_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = _PKG_DIR.parent
OPTIMUSKG_DIR = PROJECT_ROOT / "optimuskg"
NODES_DIR = OPTIMUSKG_DIR / "nodes"
EDGES_DIR = OPTIMUSKG_DIR / "edges"
DERIVED_DIR = OPTIMUSKG_DIR / "derived"

# Raw chemical-featurizer embedding width — the single knob for the backbone swap. It must equal
# the width in the precomputed cache (scripts/precompute_chemberta.py). ChemBERTa-2 77M-MTR = 384;
# ChemBERTa-v1 (seyonec/ChemBERTa-zinc-base-v1) = 768. The frozen cached featurizer reads its width
# from the cache and validates it against emb_dim, so this constant must match the built cache.
CHEMBERTA_DIM = 384

# The labeler (scripts/label_ddi_v0.py) emits exactly this many ADE axes; stage0 validates.
#
# 34 -> 16 (axis-reduction). The labeler still DETECTS 34 phenotypes; label_ddi_v0.canon_axes then
# merges 9 of them into 5 survivors and drops 10, on four measured criteria (statistical power,
# CE-module availability, label/module distinctness, EHR ascertainability). 95.8% of positive
# (row, axis) cells survive and only 4.11% of positive rows are lost. The reduction also halves the
# axis-conditioned (E1) inference cost, which is linear in the axis count, and halves the FDR family.
# The canonical list lives in label_ddi_v0.FINAL_AXES -- this is only the arity check.
N_ADE_AXES = 16

# EmerGNN hyperparameter search space (from tune_hyperms.py: TPE, 100 evals). Field names
# mapped to OUR config knobs. Use with a sweep driver for paper-grade HPO.
EMERGNN_SWEEP_SPACE = {
    "lr": [1e-2, 3e-3, 1e-3, 3e-4],
    "weight_decay": [1e-8, 1e-6, 1e-4, 1e-2],   # GT 'lamb'
    "batch_queries": [32, 64, 128],             # GT 'n_batch'
    "hidden": [32, 64],                         # GT 'n_dim'
    "n_layers": [2, 3, 4, 5],                   # GT 'length' (L)
    "emergnn_feat": ["M", "E"],
}

# Biomedical edge stems forming the SUPPORT/PROPAGATION graph. drug_drug is ABSENT
# on purpose — drug-drug edges are prediction TARGETS, never support (would leak).
DEFAULT_SUPPORT_EDGE_FILES: tuple = (
    "drug_gene",          # 20,694   drug -> gene (TARGET/ENZYME/TRANSPORTER/CARRIER)
    "gene_gene",          # 327,924  gene -> gene (INTERACTS_WITH)
    "drug_disease",       # drug -> disease
    "drug_phenotype",     # drug -> phenotype (ADVERSE_DRUG_REACTION/...)
    "pathway_gene",
    "phenotype_gene",
    "molecular_function_gene",
    "cellular_component_gene",
    "biological_process_gene",
    "disease_phenotype",  # 157k  disease <-> phenotype (shared-pathophysiology convergence)
    "disease_gene",       # 9.7M  disease <-> gene. HEAVY (30x the PPI) + makes diseases high-degree
                          # hubs -> stresses SUM |H| bound; the subgraph_fanout cap (=50) bounds it,
                          # but VERIFY stability at scale. Moved in per project decision (2026-07).
)
HEAVY_SUPPORT_EDGE_FILES: tuple = ("anatomy_gene",)   # 41M; anatomy not central to PD DDI+ADE

_VALID_SPLITS = {"random", "s1", "s2", "temporal", "all"}   # 'all' = train-on-all (deployment fit)
_SPLIT_ALIASES = {"transductive": "random", "S1": "s1", "S2": "s2"}


@dataclass
class TrainConfig:
    """Stage-5 training knobs (splits + negatives + loop)."""
    neg_per_pos: int = 1                 # negatives sampled per positive query
    hard_neg_frac: float = 0.5           # fraction of negs that are mechanism-anchored
    positive_axes_are_closed: bool = False  # False => pure per-axis PU on positives
    lr: float = 1e-3
    weight_decay: float = 0.0
    max_epochs: int = 20
    patience: int = 5
    batch_queries: int = 16              # query chunk size (bounds encoder memory)
    grad_clip: float = 1.0
    # LR SCHEDULE. Default "plateau" keeps ReduceLROnPlateau(mode="max") for backward
    # compatibility -- but note it can never fire in our runs: its default patience is 10 while
    # early stopping ends the run at train.patience (8), so the LR was effectively CONSTANT.
    # "cosine" installs a per-STEP linear warmup + cosine decay instead.
    lr_schedule: str = "plateau"          # plateau | cosine
    warmup_epochs: float = 0.0            # cosine only; fractional epochs allowed
    # Horizon for the cosine, in epochs. 0 = use max_epochs, which is usually WRONG: max_epochs is
    # 100 while runs early-stop near 20-40, and cos(pi*0.2) is still 0.9, so the LR would barely
    # move. Set this to the epoch count the run is actually expected to reach.
    cosine_horizon: int = 0
    # EMA of the weights, evaluated AND saved (never eval one set and save the other). 0 = off.
    # Decay ramps as min(ema_decay, (1+t)/(10+t)) so the first steps are not an average over
    # random initial weights.
    ema_decay: float = 0.0
    # Emergent re-weighting of the TRAINING loss (ddi_pipeline.slices). 1.0/1.0 == unweighted.
    slice_weighting: bool = False
    emergent_weight: float = 1.0
    obvious_weight: float = 1.0
    # obvious_partial = one endpoint uncovered but the OTHER is documented to cause the axis
    # alone -> already explained, not a discovery. -1.0 means "follow obvious_weight", which is
    # the semantically right default (it IS obvious). Set it to separate the two.
    obvious_partial_weight: float = -1.0
    # Weight on the AUXILIARY single-drug supervision that identifies the additive decoder's
    # s_A / s_B heads (SIDER/OnSIDES solo labels, masked to COVERED drugs). 0 disables it, which
    # leaves `excess` unidentified -- the split between baseline and excess would then be arbitrary.
    solo_aux_weight: float = 1.0
    # Which single-drug ADE reference defines emergent/obvious/unknown: sider | onsides | both.
    # Default stays 'sider' so every existing checkpoint keeps its recorded behaviour.
    slice_source: str = "sider"
    amp: bool = False                    # bf16 autocast for the forward/loss (memory-limited GPUs, e.g.
    #                                      GB10/Blackwell). The rspmm SUM reduction + degree count stay
    #                                      fp32 (see generalized_rspmm) so hub accumulation keeps precision.
    grad_checkpoint: bool = False        # checkpoint each propagation layer: recompute activations in
    #                                      backward -> ~L× less retained activation memory for ~30% more
    #                                      compute. Numerically identical to non-checkpointed (fp32).
    val_monitor_max_pairs: int = 2000    # cap on the PER-EPOCH validation subsample used for
    #                                      early-stop / best.pt selection. 0 = no cap. Needed because
    #                                      evaluation now runs at the TRAINING batch (so the model is
    #                                      scored on the receptive field it was trained for), which is
    #                                      ~64x more eval batches than the old infer.batch_size=256;
    #                                      an uncapped full-scale val fold would dominate the wall
    #                                      clock every epoch. The subsample is frozen (fixed seed) so
    #                                      it is identical across epochs/models/seeds, and the held-out
    #                                      TEST evaluation is NEVER subsampled.
    temporal_field: str = "year_of_first_approval"
    temporal_cutoff: int = 2010
    temporal_min_coverage: float = 0.5   # below this, TemporalSplitter falls back to s1
    chunk_mem_budget_mb: int = 256       # bound EmerGNN rspmm [E,chunk,n_dim] message tensor
    kg_rebuild_per_epoch: bool = True    # faithful shuffle_train (re-sample fact/query each epoch)
    fact_ratio: float = 0.8              # fraction of train DDI drugs that are "train_ent" (facts)
    progress: bool = True                # tqdm epoch+batch progress bars (only when stderr is a tty)
    # ---- per-query L-hop subgraph extraction (scales EmerGNN to the full KG) ----
    subgraph_extract: bool = False       # extract per-batch L-hop subgraph instead of full graph
    subgraph_fanout: Optional[int] = None  # None=exact (uncapped); int=RED-GNN sampled (exact=False)
    subgraph_max_nodes: Optional[int] = None  # hard cap on |S| per (sub)batch union
    subgraph_min_nodes: int = 5000       # below this num_nodes, never extract (smoke/full-graph oracle)
    serve_max_in_degree: int = 0         # 0=OFF (train/eval). >0 caps per-node in-edges when scoring
                                         # on a DENSE serve KG, so the unnormalized SUM aggregation
                                         # (index_add_) can't explode |H| on high-degree drug hubs.
    # --- mechanism-first model (anti-tautology) knobs; both OFF = faithful EmerGNN ---
    mechanism_only: bool = False         # DDI edges NEVER in the propagation graph (train/val/test/
                                         # serve); DDI pairs are labels only. Forces the model to
                                         # reason via biomedical (drug-gene) paths + chemistry, not
                                         # DDI-graph transitivity ("friend-of-friend"). Needs retrain.
    aggr_deg_norm: bool = False          # MEAN (degree-normalized) aggregation instead of SUM →
                                         # density-robust (no |H| explosion); pair with mechanism_only.


@dataclass
class DecoderConfig:
    hidden_dims: tuple = (64,)
    dropout: float = 0.0
    bilinear_split: bool = True          # split pair_repr into two halves for bilinear
    d_text: int = 64                     # ZeroDDI text-projection width
    init_logit_scale: float = 2.6592     # log(1/0.07), CLIP-style
    freeze_text_emb: bool = True


@dataclass
class LossConfig:
    name: str = "ml_bce"                 # "ml_bce" | "nnpu"
    pos_weight: Optional[Sequence] = None
    pu_prior: float = 1e-3               # per-axis positive class-prior for nnPU
    pu_beta: float = 0.0                 # nnPU non-negativity clamp
    adv_temp: float = 0.0                # >0 = self-adversarial negative weighting (fix score saturation)
    interaction_margin: float = 0.0      # >0 = partner-swap contrastive: the true pair must beat random-
                                         # partner pairs at its labeled axes -> forces PARTNER-dependence
                                         # (interaction), not one drug's single-drug propensity.
    interaction_negs: int = 1            # K random-partner negatives per positive (contrastive negatives)
    interaction_mode: str = "margin"     # "margin" (triplet margin ranking) | "infonce" (softmax-CE over
                                         #   {true partner, K randoms}; temperature = interaction_temp)
    interaction_temp: float = 1.0        # InfoNCE temperature
    interaction_hard: bool = False       # margin mode: contrast against the HARDEST (highest-scoring) of
                                         #   the K random partners instead of their mean (hard-neg mining)
    faithful_neg_hard: bool = False      # DIAGNOSTIC/fix toggle for the paired-corrupted-negative PU mask.
                                         #   False (default) = both-endpoint PU mask (prof[nh]|prof[nt]); this
                                         #   over-masks because the PRESERVED endpoint tautologically carries
                                         #   the positive's axes -> 0/N negatives survive -> positives-only BCE
                                         #   (stage5_train emits a loud NEG-MASK COLLAPSE warning if this fires).
                                         #   True = mask by the CHANGED drug's profile only
                                         #   (neg_sel = pos_y*(1-changed_carries)): supervise neg=0 on the
                                         #   positive's axes the corrupted endpoint does NOT itself carry,
                                         #   leaving its genuinely-carried axes unknown. Hard-0 (neg_sel=pos_y)
                                         #   is only the no-profile fallback. Restores negative supervision.


@dataclass
class FusionConfig:
    """OPTIONAL Transformer-readout + contrastive-learning (CL) add-ons (stage3_fusion).
    All OFF by default == the faithful EmerGNN path (zero behavior change). The four ablation
    configs are (use_transformer, use_cl) in {(F,F)=EmerGNN, (T,F)=+Transformer,
    (F,T)=+CL, (T,T)=+Transformer+CL}. Transformer is applied INSIDE encode_pairs (via
    FusedEncoder) so train/eval/inference/checkpoint all see the same refined pair_repr; CL
    is a train-only auxiliary SupCon loss on the same pair_repr (34 ADE axes = the class)."""
    use_transformer: bool = False
    tr_n_tokens: int = 4                 # pair_repr split into this many self-attention tokens
    tr_n_heads: int = 2
    tr_layers: int = 1
    tr_ff_mult: int = 2
    tr_dropout: float = 0.0
    use_cl: bool = False
    cl_weight: float = 0.1               # auxiliary SupCon weight added to faithful_bce (0 = off)
    cl_proj_dim: int = 32
    cl_temperature: float = 0.2


@dataclass
class InferConfig:
    top_k: int = 200
    max_candidates: Optional[int] = 100_000
    batch_size: int = 256
    serve_batch_size: int = 64           # batch used by EVERY scoring pass outside training
    #   (held-out eval, DiscoveryRanker, run_full_discovery). Since the encoder holds
    #   NODES-PER-PAIR invariant (stage2_encoder.nodes_per_pair) the batch no longer changes the
    #   receptive field, so this is a pure throughput knob -- but it is capped at 64 on purpose:
    #   measured on the real graph (100,920 nodes, per-pair budget 300, fanout 30, L=4) the union
    #   still reaches the full 300 nodes/pair at B=64, while B=256 saturates the reachable ball at
    #   178 and B=512 at 90. Above ~64 the serve receptive field silently degrades again.
    shared_ade_min: int = 1              # candidate needs >= this many shared axes
    restrict_to_shared_axes: bool = True # only score/emit a pair's shared axes
    exclude_external: bool = False       # filter pairs in DDI_ADE_drugbank.csv (needs crosswalk)
    # novelty granularity for discovery:
    #  "triple" (default) — a (pair, ADE-axis) is novel unless THAT specific axis is documented for
    #     the pair; so a KNOWN pair can surface for an UNDOCUMENTED axis (e.g. a bleeding-labeled
    #     pair proposed for QTc). Leak-safe: a scored known pair's own DDI edge is removed from the
    #     serve KG (matching training's fact/query split).
    #  "pair" — legacy: any pair in known_pairs is excluded entirely.
    novelty_level: str = "triple"
    output_path: Path = DERIVED_DIR / "stage6_candidates.parquet"


@dataclass
class PipelineConfig:
    """Every stage receives one of these. Defaults give a valid full-run config;
    PipelineConfig.smoke_config() gives a CPU-only seconds-long offline config."""

    # ---- paths ----
    project_root: Path = PROJECT_ROOT
    nodes_dir: Path = NODES_DIR
    edges_dir: Path = EDGES_DIR
    derived_dir: Path = DERIVED_DIR
    ddi_label_file: Path = DERIVED_DIR / "ddi_labeled.parquet"
    support_edge_files: tuple = DEFAULT_SUPPORT_EDGE_FILES
    pd_relation_only: bool = False       # PD-restriction ablation: drop PK drug->gene edges (ENZYME/
                                         # TRANSPORTER/CARRIER/SUBSTRATE + INHIBITOR-of-a-CYP/transporter)
                                         # so the flow reasons through PD shared-target paths only.
    disease_gene_cap: int = 0            # EXPERIMENT E1: keep at most N disease_gene edges
                                         # per disease (0 = no cap). The file is 9,734,774
                                         # rows, 2.9x the whole current graph, so restoring
                                         # it uncapped changes the compute class as well as
                                         # the graph.
    typed_node_proj: bool = False        # EXPERIMENT D: h0 = W_type . x_type, one input
                                         # projection per node type instead of one shared Linear.
    no_node_id_emb: bool = False         # EXPERIMENT D variant 3: drop the per-node ID embedding
                                         # from h0 so generalisation rests on features alone.
    node_text_cache_path: Path = DERIVED_DIR / "node_text_emb.npz"   # scripts/build_node_features.py
    shortcut_only_graph: bool = False    # EXPERIMENT B2: keep ONLY the drug->ADE shortcut edges
                                         # and delete every biological relation, so the model is
                                         # trained on the shortcut and nothing else. The train-split
                                         # DDI edges are added later by make_split_kgs and are NOT
                                         # touched here. Requires drop_solo_ade_edges=False, since
                                         # the shortcut IS the solo-ADE edge.
    # EXPERIMENT P2: destroy the biology, keep the shape. "rewire" does degree-preserving
    # double-edge swaps on the drug->gene edges (each edge keeps its head and its relation, only
    # the tail moves), so every drug keeps its target COUNT and relation profile and every gene
    # keeps its in-degree, but which drug hits which gene is randomised. "shuffle_rel" permutes
    # the relation names among those edges instead, keeping topology and relation marginals and
    # destroying only the INHIBITOR-vs-AGONIST semantics. "both" applies rewire then shuffle.
    # If the model scores the same on a rewired graph, it is reading shape, not pharmacology.
    rewire_drug_gene: str = "off"        # off | rewire | shuffle_rel | both
    rewire_seed: int = 20261030          # fixed: two runs with the same mode see the same graph
    # GATE-0 SHUFFLE-LABEL CONTROL. Destroy the supervision on TRAIN+VAL rows and keep the test
    # rows on their TRUE labels, so the reported floor is measured against the real target. Val is
    # destroyed too: if it were not, early stopping would still select the epoch that best fits a
    # REAL validation signal, which is precisely the channel a negative control exists to close.
    #
    # TWO MODES, BECAUSE THE TWO HEADLINE METRICS HAVE DIFFERENT NULLS.
    #   "axis" permutes the per-pair axis matrix among those rows. The multiset of label vectors
    #     survives exactly (axis marginals, co-occurrence, row sparsity), so the only casualty is
    #     WHICH pair carries WHICH axes. This is the null for the WITHIN-ROW axis statistic
    #     (eval_suite.ranking_metrics: MRR, hits@K). Its floor is NOT H_16/16 = 0.2113 / 1/16: those
    #     are chance for SINGLE-axis rows only (a row with k true axes has E[RR] = H(K-k+1)/(K-k+1)
    #     and hits@1 = k/K), and since the permutation preserves the axis MARGINALS exactly a model
    #     may learn them -- the floor is the train-prevalence ranker, which scripts/final_verdict.py
    #     computes from the real test labels. It is NOT the null for macro AUROC: eval_suite scores axis r as
    #     "rows labeled r" against CORRUPTED NON-PAIRS, not against rows labeled some other axis,
    #     so a model that has only learned pair-level DDI-ness keeps its AUROC when the axes move.
    #   "pair" re-draws each row's two endpoints from the drugs already in that row's own split
    #     partition, carrying the label vector along. Pair-level DDI-ness is now unlearnable, which
    #     IS the null for macro AUROC (expect ~0.5). Drawing within the partition keeps every
    #     partition's drug set, and therefore stage1_split's inductive leakage guard, intact.
    # "both" applies pair then axis. Expect patience to fire within a few epochs either way, so
    # these runs are cheap relative to a deployed arm.
    shuffle_labels: str = "off"          # off | axis | pair | both
    shuffle_label_seed: int = 20261101   # fixed, NOT drawn from the run rng: a self-chaining SLURM
                                         # resume must reproduce the identical permutation, and the
                                         # checkpoint's label_fingerprint is computed AFTER it.
    drop_indication_edges: bool = False  # DISCOVERY-only: drop drug->disease co-TREATMENT edges
                                         # (INDICATION + OFF_LABEL_USE) so the flow cannot exploit the
                                         # drug->disease->drug confounding-by-indication shortcut.
                                         # Default False => eval/leaderboard KG byte-identical.
    drop_contradicted_axes: bool = False
    # DISCOVERY: drop drug->phenotype single-drug ADE edges (ADVERSE_DRUG_REACTION/ASSOCIATED_WITH).
    # Their 2-hop bridge means "both drugs already cause this alone" -- the opposite of an EMERGENT
    # ADE, and a shortcut recoverable by intersecting two ADR lists without any model.
    # EmerGNN 'M' mode puts the ChemBERTa projection in the SEED but dropped it from the
    # readout, leaving no skip path from molecular structure to the decoder (see
    # stage2_encoder.EmerGNNEncoder.__init__). All four baselines expose their input
    # representation; only we did not. True restores it: out_dim 2*hidden -> 4*hidden.
    # Default False so every existing checkpoint and reported number is unchanged.
    m_seed_readout: bool = False
    # SSI-DDI-style substructure co-attention on the SEED (M mode only). Went is a single
    # Linear(feat_dim -> hidden), which is mathematically S stacked Linear(feat_dim -> hidden/S)
    # blocks -- so the "S substructure projections" already exist implicitly. What is missing is
    # the S x S CROSS-DRUG grid that lets block i of drug A meet block j of drug B; a linear
    # decoder over a concat can never form those products. 0 disables (default = unchanged).
    # The S*S grid is projected to `hidden` before it joins the readout so the pair vector stays
    # a whole multiple of hidden and TransformerReadout's tokens remain block-aligned.
    m_coattn_heads: int = 0
    # HYBRID ENTITY EMBEDDING (M mode). We are purely featural: a drug is only ever its
    # ChemBERTa vector, so nothing training learns about a SPECIFIC drug is stored against that
    # drug. knowddi/sumgnn carry a per-node table (2,531,712 params = 98-99% of them) and that is
    # where their transductive lead comes from -- measured: they reach 0.98 on random where every
    # test drug was seen, and collapse to the same 0.78-0.79 as everyone else on s2 where both
    # endpoints are unseen. True adds our own table, ZERO-INITIALISED and MASKED to the split's
    # train drugs, so an unseen drug contributes exactly nothing instead of the untrained random
    # row knowddi/sumgnn actually feed it. At step 0 the model is bit-identical to hybrid off.
    hybrid_entity: bool = False
    # JUMPING KNOWLEDGE readout. _propagate overwrites H every layer and hands the decoder only
    # the LAST one, which is why out_dim does not depend on L today. Both KG baselines do the
    # opposite -- sumgnn's JK readout walks `states = [H] + all layers`, knowddi stacks 1+L+T --
    # so this is the same class of omission as m_seed_readout, which restored layer 0 and was
    # worth +0.09. Two of our own measurements point the same way: 50% of positives have NO 4-hop
    # path at all, so for half the data the last layer cannot carry cross-drug information while
    # layers 1-2 still carry per-drug signal, and deep aggregation over-smooths what layer 1 had.
    # Costs ZERO extra computation -- the states already exist inside the loop, we just drop them.
    # out_dim becomes (2 + 2L)*hidden (+hidden for coattn), still a whole multiple of hidden.
    jk_readout: bool = False
    # DOUBLE-RADIUS NODE LABELLING (Zhang & Chen, SEAL 2018), the one structural feature SumGNN has
    # and this encoder does not. Every node is labelled by the PAIR of hop distances (d_from_seed,
    # d_from_target) and that label gates the messages the node emits.
    #
    # Why it is not redundant with the query conditioning we already have. Our propagation seeds ONE
    # endpoint and reads the other, so a node's state encodes "how reachable am I from the seed" --
    # and the tail only enters globally, through ht_embed modulating the relation weights. No
    # intermediate node ever knows BOTH distances at once. The consequence is that every head->tail
    # path of the same LENGTH looks identical: (2,2), (1,3) and (3,1) are indistinguishable. But
    # (k,k) is exactly CONVERGENCE -- two drugs meeting at an equidistant node -- which is this
    # project's mechanistic hypothesis and currently lives only in a post-hoc filter
    # (scripts/convergence_score.py), never inside the model.
    drnl: bool = False
    drop_solo_ade_edges: bool = False  # train pair-ADE POSITIVES on ade_axis_plausible (raw ade_axis
                                         # MINUS OnSIDES-'contradicted' axes = the demonstrably-backwards
                                         # labels, e.g. anticholinergic-side 'extrapyramidal'). Coverage-
                                         # gap ('unlabeled') axes are KEPT (no modern-label bias). Vocab
                                         # stays 34 axes. Default False => labels unchanged; needs a label
                                         # file with ade_axis_plausible (re-run label_ddi_v0 with oracle).

    # ---- subgraph baselines (sumgnn/knowddi) per-pair enclosing-subgraph caps ----
    # None = per-baseline default (fanout 10; max_nodes 64[sumgnn]/48[knowddi]). Set to match EmerGNN's
    # receptive field (train.subgraph_fanout/max_nodes) for a fair sweep, or LOWER to fix CUDA OOM. These
    # are the knobs the run scripts reference (previously dead getattr defaults -> editing had no effect).
    baseline_subgraph_fanout: Optional[int] = None
    baseline_subgraph_max_nodes: Optional[int] = None

    # ---- SumGNN + the ported EmerGNN mechanism ----
    # sumgnn_qattn: add EmerGNN's query-conditioned per-relation attention to SumGNN's basis-mixing
    #   coefficients. This is the one mechanism that separates our encoder from SumGNN -- SumGNN's own
    #   attention scores an edge from node states and a relation embedding but never from the QUERY,
    #   so it cannot ask which relation TYPE matters for THIS pair. New parameters (q_proj/q_attn),
    #   so it changes the state_dict: a checkpoint from one setting must not load into the other.
    # sumgnn_resample: pass the trainer's per-step seed to extract_batch_subgraph. OFF reproduces the
    #   frozen-sampler behaviour every SumGNN number so far was produced under (extract defaults to
    #   seed=0 and _embed_one never passed one) -- the same bug audit-r8 fixed for EmerGNN. It
    #   handicaps the baseline, so it is exposed rather than left silent, but the default does NOT
    #   move so past results stay reproducible.
    # Both are BEHAVIOR_FIELDS in checkpoint.py: a chain must never resume across a change to either.
    # sumgnn_conv_readout: partition the JK readout by the double-radius labels into
    #   [all ‖ d_h==d_t (convergence shell) ‖ d_h<d_t ‖ d_t<d_h ‖ head ‖ tail]. SumGNN already
    #   COMPUTES those labels and then uses them only as an input feature; this gives the motif its
    #   own pooled channel. Doubles out_dim (3(1+L)h -> 6(1+L)h) and so needs a fresh decoder.
    sumgnn_qattn: bool = False
    sumgnn_resample: bool = False
    sumgnn_conv_readout: bool = False
    # Emit the two per-drug intrinsic blocks so AdditiveDecoder can build the additive baseline.
    # Set together with decoder='additive' by --additive-head.
    sumgnn_solo_head: bool = False
    # Hand the pooled TARGET SET to the drug representation instead of making the model
    # traverse for it under a fanout-10 / 64-node budget, plus one pair-level block for the
    # pooled SHARED targets (complementary exposure as a feature).
    sumgnn_target_feat: bool = False
    # Similarity transfer: fill an unseen drug's representation from its nearest TRAIN drugs
    # by target-set Jaccard. Requires sumgnn_target_feat (that is where the similarity lives).
    sumgnn_knn_prior: bool = False
    sumgnn_knn_k: int = 10
    # Dropout on the node state after each propagation layer. SumGNN ships with NONE, and every
    # run in this project peaks at epoch 0-1 and then decays -- the standard remedy, untried.
    sumgnn_dropout: float = 0.0
    # Zero-init node_emb so an UNSEEN drug contributes 0 instead of its random draw. On s2 both
    # endpoints are unseen, so today the model adds noise to two informative signals.
    sumgnn_zero_unseen: bool = False

    # ---- KnowDDI graph-structure-learning (GSL) ----
    # These were previously `getattr(config, ...)` reads with no dataclass field behind them, i.e. dead
    # knobs: unsettable from any run script, absent from to_dict()/checkpoints/summary.json, and any
    # "ablation" over them was silently a no-op. Promoted to real fields (audit-r7).
    knowddi_gsl_layers: int = 2          # T: number of GSL refinement layers
    knowddi_lambda: float = 0.7          # convex mix on ORIGINAL edges: (1-lamda)*score + lamda
    knowddi_threshold: float = 1.0       # sparsification cutoff, in units set by knowddi_threshold_mode
    knowddi_threshold_mode: str = "relative"
    # "relative" (default): keep edge iff w > knowddi_threshold / n_S, i.e. the cutoff is a MULTIPLE of
    #   the uniform attention 1/n_S. Scale-free -- the surviving fraction does not collapse as the
    #   subgraph grows.  "absolute": keep iff w > knowddi_threshold (the literal pre-audit-r7 semantics).
    # WHY (audit-r7, measured): the softmax at _gsl_one normalizes over the FULL-CONNECT candidate set,
    # so every destination has n_S incoming edges and weights sit at ~1/n_S. With the old absolute
    # threshold=0.05 and max_nodes=48, 1/48 = 0.0208 < 0.05 killed EVERY edge; renormalizing 0/1e-12
    # gave 0, so H collapsed to relu(bias) -- one identical vector for all nodes. Verified: all GSL
    # parameters had |grad|_1 == 0.000000e+00 while non-GSL controls were healthy (node_emb 147.1,
    # W_c 156.5). KnowDDI was running as a two-tower model with its interaction module inert.

    # ---- runtime ----
    device: str = "cpu"
    seed: int = 0
    dtype: str = "float32"

    # ---- task ----
    n_ade_axes: int = N_ADE_AXES

    # ---- model dims ----
    emb_dim: int = 32
    hidden: int = 32
    n_layers: int = 3                    # L = max path length captured
    # ---- E1: AXIS-CONDITIONED relation attention -------------------------------------------
    # Faithful EmerGNN conditions the per-layer relation attention on the QUERY PAIR only:
    #     rw = sigmoid(attn(act(linear([emb_head ; emb_tail]))))
    # so the propagation -- and therefore the path the relation-attention beam search recovers --
    # is IDENTICAL for all 34 ADE axes of a pair. Prediction survives that (the decoder holds a
    # separate weight row per axis), but the EXPLANATION does not: stage7 never consults the
    # decoder, so `top_path` is byte-identical whether we ask why the pair causes hyperkalemia or
    # why it causes bleeding. Measured on a real artifact: path genes fall inside the queried ADE's
    # gene module only 8.1% of the time (axis-shuffled null 4.5%).
    # axis_conditioned=True appends a learned per-axis embedding to that query, so the flow -- and
    # the recovered path -- become axis-specific. Cost is ~1x, not 34x: training supervises only
    # the pair's TRUE axes (measured mean 1.04 of 34; 97% of pairs carry exactly one), so one
    # sampled axis per pair per step keeps the step count unchanged.
    # ---- candidate pool definition ----------------------------------------------------------
    # "graph_connected" (default): the pool is defined by the GRAPH -- widely-prescribed drugs that
    #   carry a pharmacological edge and sit within n_layers hops of each other. It never consults
    #   the DDI label table, which is what a mechanism-first discovery claim requires.
    # "shared_axis": the legacy pool -- pairs sharing >=1 ADE axis in drug_axis_profile, i.e. both
    #   drugs already documented in SOME DDI with that ADE. Only 18.7% of drugs were ever eligible
    #   and 62.5% of the resulting candidates had no <=L-hop path. Kept for ablation only.
    candidate_mode: str = "graph_connected"
    # Prescription-volume table gating "widely prescribed" (build_cms_partd_prevalence.py).
    cms_prevalence_path: Path = DERIVED_DIR / "drug_cms_partd.csv"
    # "all" asks every ADE axis of every pair (label-free); "shared" restricts to axes both drugs
    # already carry, which reintroduces the label dependency.
    candidate_axes_mode: str = "all"
    axis_conditioned: bool = False
    # (n_ade_axes is declared ONCE, above, as `= N_ADE_AXES`. A second declaration lived here with a
    # hard-coded 34; in a dataclass the later field wins, so that literal -- not the constant -- was
    # the real default, and editing N_ADE_AXES changed only the __post_init__ check it then failed.
    # Deliberately not re-declared: one field, one source.)

    # ---- swap-by-name selectors ----
    featurizer: str = "offline_hash"
    encoder: str = "emergnn"
    decoder: str = "bilinear"
    featurizer_kwargs: dict = field(default_factory=dict)
    encoder_kwargs: dict = field(default_factory=dict)
    decoder_kwargs: dict = field(default_factory=dict)

    # ---- splits ----
    split_kind: str = "s1"              # {random, s1, s2, temporal, all} (transductive->random)
    val_frac: float = 0.1
    test_frac: float = 0.1
    all_monitor_frac: float = 0.05      # split_kind='all' (train-on-all): tiny seeded fold held out
    #                                     ONLY for early-stop/best.pt selection (no held-out TEST set).

    # ---- featurizer specifics ----
    chemberta_model: str = "DeepChem/ChemBERTa-77M-MTR"   # ChemBERTa-2 (384-d); v1 = seyonec/ChemBERTa-zinc-base-v1
    allow_model_download: bool = False

    # ---- faithful EmerGNN ----
    emergnn_feat: str = "E"             # 'E' drug-only entity embedding | 'M' Went(node_feat)
    chemberta_cache_path: Path = DERIVED_DIR / "chemberta2_raw.npz"  # frozen ChemBERTa-2 384-d cache

    # ---- nested sub-configs ----
    train: TrainConfig = field(default_factory=TrainConfig)
    decoder_cfg: DecoderConfig = field(default_factory=DecoderConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    infer: InferConfig = field(default_factory=InferConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)  # optional Transformer/CL add-ons

    # ---- smoke mode ----
    smoke: bool = False
    smoke_max_drugs: int = 64
    smoke_max_genes: int = 256
    smoke_max_pos: int = 256
    smoke_max_support_edges: int = 20000

    def __post_init__(self) -> None:
        for f in ("project_root", "nodes_dir", "edges_dir", "derived_dir",
                  "ddi_label_file"):
            setattr(self, f, Path(getattr(self, f)))
        if self.n_layers < 1:
            raise ValueError("n_layers must be >= 1 (flow needs at least one hop)")
        if self.n_ade_axes != N_ADE_AXES:
            raise ValueError(f"n_ade_axes must be {N_ADE_AXES}; got {self.n_ade_axes}")
        # only the TINY CI smoke (<=128 drugs) is pinned to CPU; a 'medium' slice (a real
        # connected subgraph, thousands of drugs) is a legitimate GPU run.
        if self.smoke and self.smoke_max_drugs is not None and self.smoke_max_drugs <= 128 \
                and self.device != "cpu":
            raise ValueError("tiny smoke runs (<=128 drugs) MUST use device='cpu'")
        if self.smoke and self.allow_model_download:
            raise ValueError("smoke runs MUST be offline (allow_model_download=False)")
        # normalize split_kind: aliases + lowercase
        sk = _SPLIT_ALIASES.get(self.split_kind, str(self.split_kind).lower())
        if sk not in _VALID_SPLITS:
            raise ValueError(f"unknown split_kind={self.split_kind!r}; "
                             f"valid: {sorted(_VALID_SPLITS)} (+ alias 'transductive')")
        self.split_kind = sk
        # faithful M-mode guard: the learnable-proj 'chemberta' is NOT frozen-faithful;
        # use 'chemberta_cached' (frozen raw cache) so Went alone learns the projection.
        if (self.encoder == "emergnn" and self.emergnn_feat == "M"
                and self.featurizer == "chemberta"):
            raise ValueError(
                "faithful M-mode requires featurizer='chemberta_cached' (frozen raw "
                "cache), not 'chemberta' (adds a non-faithful learnable projection)")

    def to_dict(self) -> dict:
        d = asdict(self)
        for k, v in list(d.items()):
            if isinstance(v, Path):
                d[k] = str(v)
        # nested InferConfig.output_path is a Path inside a nested dict
        if isinstance(d.get("infer"), dict) and isinstance(d["infer"].get("output_path"), Path):
            d["infer"]["output_path"] = str(d["infer"]["output_path"])
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "PipelineConfig":
        """Inverse of to_dict(): rebuild the config, RECONSTRUCTING the nested dataclass fields
        (train/decoder_cfg/loss/infer/fusion) that asdict() had flattened to plain dicts. Passing
        those dicts straight to cls(**d) leaves cfg.train etc. as dicts, so getattr(cfg.train, x, d)
        silently returns defaults (mechanism/transformer/interaction dropped on resume). Unknown keys
        are ignored for forward/backward-compat."""
        _NESTED = {"train": TrainConfig, "decoder_cfg": DecoderConfig, "loss": LossConfig,
                   "infer": InferConfig, "fusion": FusionConfig}
        own = {f.name for f in fields(cls)}
        kw = {}
        for k, v in dict(d).items():
            if k not in own:
                continue
            if k in _NESTED and isinstance(v, dict):
                sub = _NESTED[k]
                subf = {f.name for f in fields(sub)}
                kw[k] = sub(**{kk: vv for kk, vv in v.items() if kk in subf})
            else:
                kw[k] = v
        return cls(**kw)

    @classmethod
    def smoke_config(cls, **overrides: Any) -> "PipelineConfig":
        base: dict = dict(
            smoke=True, device="cpu", allow_model_download=False,
            emb_dim=16, hidden=16, n_layers=2,
            featurizer="offline_hash", encoder="emergnn", decoder="bilinear",
            split_kind="random",   # most robust for a tiny slice; s1/s2 tested in stage1
            support_edge_files=("drug_gene", "gene_gene", "drug_phenotype"),
            train=TrainConfig(max_epochs=1, patience=1, batch_queries=4, neg_per_pos=2),
            infer=InferConfig(top_k=10, max_candidates=50),
        )
        base.update(overrides)
        return cls(**base)

    # ---- real-run factories: hyperparameters VERBATIM from EmerGNN evaluate.py
    #      run_model per-split values (weight_decay == GT 'lamb'=1e-6; Adam; L=3).
    #      batch_queries reduced from paper 32/64 for CPU full-graph flow; auto-chunk
    #      (chunk_mem_budget_mb) further bounds the rspmm message tensor. ----
    @classmethod
    def s1_run(cls, **overrides: Any) -> "PipelineConfig":
        base: dict = dict(
            encoder="emergnn", decoder="linear", emergnn_feat="M", split_kind="s1",
            emb_dim=32, hidden=32, n_layers=3,
            train=TrainConfig(lr=1e-3, weight_decay=1e-6, max_epochs=100, patience=8,
                              batch_queries=8, neg_per_pos=1),
            loss=LossConfig(name="faithful_bce"))
        base.update(overrides)
        return cls(**base)

    @classmethod
    def s2_run(cls, **overrides: Any) -> "PipelineConfig":
        base: dict = dict(
            encoder="emergnn", decoder="linear", emergnn_feat="M", split_kind="s2",
            emb_dim=64, hidden=64, n_layers=3,
            train=TrainConfig(lr=3e-3, weight_decay=1e-6, max_epochs=100, patience=8,
                              batch_queries=8, neg_per_pos=1),
            loss=LossConfig(name="faithful_bce"))
        base.update(overrides)
        return cls(**base)

    @classmethod
    def s1_chemberta(cls, **overrides: Any) -> "PipelineConfig":
        """S1 faithful run with REAL ChemBERTa-2 M-mode (frozen 384-d) + subgraph extraction.
        Requires the precomputed cache (scripts/precompute_chemberta.py). subgraph_fanout
        defaults to a RED-GNN sampled cap (exact=False) since uncapped L=3 balls engulf
        the hub-heavy KG; set subgraph_fanout=None for the (small-graph) exact mode."""
        base: dict = dict(
            encoder="emergnn", decoder="linear", emergnn_feat="M",
            featurizer="chemberta_cached", split_kind="s1",
            emb_dim=CHEMBERTA_DIM, hidden=32, n_layers=3,
            train=TrainConfig(lr=1e-3, weight_decay=1e-6, max_epochs=100, patience=8,
                              batch_queries=8, neg_per_pos=1,
                              subgraph_extract=True, subgraph_fanout=50,
                              subgraph_max_nodes=20000),
            loss=LossConfig(name="faithful_bce"))
        base.update(overrides)
        return cls(**base)

    @classmethod
    def s1_mech(cls, **overrides: Any) -> "PipelineConfig":
        """MECHANISM-FIRST S1 model (anti-tautology). Same faithful EmerGNN flow + ChemBERTa,
        but the propagation graph has NO DDI edges (mechanism_only) and uses degree-normalized
        MEAN aggregation (aggr_deg_norm). The model therefore CANNOT exploit DDI-graph
        transitivity ('friend-of-friend') and must predict interactions from biomedical
        (drug-gene-...) paths + chemistry — the only way to surface 'mechanism-but-not-transitive'
        (genuinely novel) pairs. Must be TRAINED from scratch (a different regime than emergnn).
        Score/discover on a DDI-free serve KG (lift_support_to_prop / build_serve_kg(g, {}))."""
        base: dict = dict(
            encoder="emergnn", decoder="linear", emergnn_feat="M",
            featurizer="chemberta_cached", split_kind="s1",
            emb_dim=CHEMBERTA_DIM, hidden=32, n_layers=3,
            train=TrainConfig(lr=1e-3, weight_decay=1e-6, max_epochs=100, patience=8,
                              batch_queries=8, neg_per_pos=1,
                              subgraph_extract=True, subgraph_fanout=50,
                              subgraph_max_nodes=20000,
                              mechanism_only=True, aggr_deg_norm=True),
            loss=LossConfig(name="faithful_bce"))
        base.update(overrides)
        return cls(**base)

    @classmethod
    def s2_chemberta(cls, **overrides: Any) -> "PipelineConfig":
        base: dict = dict(
            encoder="emergnn", decoder="linear", emergnn_feat="M",
            featurizer="chemberta_cached", split_kind="s2",
            emb_dim=CHEMBERTA_DIM, hidden=64, n_layers=3,
            train=TrainConfig(lr=3e-3, weight_decay=1e-6, max_epochs=100, patience=8,
                              batch_queries=8, neg_per_pos=1,
                              subgraph_extract=True, subgraph_fanout=50,
                              subgraph_max_nodes=20000),
            loss=LossConfig(name="faithful_bce"))
        base.update(overrides)
        return cls(**base)

    @classmethod
    def s0_run(cls, **overrides: Any) -> "PipelineConfig":
        base: dict = dict(
            encoder="emergnn", decoder="linear", emergnn_feat="E", split_kind="random",
            emb_dim=32, hidden=32, n_layers=3,
            train=TrainConfig(lr=1e-2, weight_decay=1e-6, max_epochs=100, patience=8,
                              batch_queries=8, neg_per_pos=1),
            loss=LossConfig(name="faithful_bce"))
        base.update(overrides)
        return cls(**base)

    # ---- BASELINE run factories (same Trainer / faithful_bce / eval KG / 1:1 paired
    #      negatives as EmerGNN, for an apples-to-apples comparison). Transductive KGE
    #      baselines (decagon/compgcn/complex) use split='random' (S0); inductive ones
    #      (sumgnn/knowddi/ssiddi/dsnddi) use 's1' with ChemBERTa M-mode like EmerGNN. ----
    @classmethod
    def decagon_run(cls, **overrides: Any) -> "PipelineConfig":
        """Decagon (Zitnik 2018): RGCN encoder + DEDICOM polypharmacy decoder, transductive."""
        base: dict = dict(
            encoder="rgcn", decoder="decagon", emergnn_feat="E", featurizer="offline_hash",
            split_kind="random", emb_dim=32, hidden=32, n_layers=3,
            decoder_kwargs={"use_bias": False, "dedicom": True},
            train=TrainConfig(lr=1e-2, weight_decay=1e-6, max_epochs=100, patience=8,
                              batch_queries=8, neg_per_pos=1),
            loss=LossConfig(name="faithful_bce"))
        base.update(overrides)
        return cls(**base)

    @classmethod
    def compgcn_run(cls, **overrides: Any) -> "PipelineConfig":
        """CompGCN (Vashishth 2020): composition GNN (corr) + bilinear decoder, transductive."""
        base: dict = dict(
            encoder="compgcn", decoder="bilinear", emergnn_feat="E", featurizer="offline_hash",
            split_kind="random", emb_dim=32, hidden=32, n_layers=3,
            encoder_kwargs={"comp_op": "corr", "num_bases": 8},
            train=TrainConfig(lr=1e-3, weight_decay=1e-6, max_epochs=100, patience=8,
                              batch_queries=8, neg_per_pos=1),
            loss=LossConfig(name="faithful_bce"))
        base.update(overrides)
        return cls(**base)

    @classmethod
    def complex_run(cls, **overrides: Any) -> "PipelineConfig":
        """ComplEx (Trouillon 2016) typed (ADE-axis = relation), transductive (S0 only).
        weight_decay supplies the eq.12 L2 regularization."""
        base: dict = dict(
            encoder="complex", decoder="complex", emergnn_feat="E", featurizer="offline_hash",
            split_kind="random", emb_dim=32, hidden=64, n_layers=3,
            train=TrainConfig(lr=1e-2, weight_decay=1e-5, max_epochs=100, patience=8,
                              batch_queries=8, neg_per_pos=1),
            loss=LossConfig(name="faithful_bce"))
        base.update(overrides)
        return cls(**base)

    @classmethod
    def sumgnn_run(cls, **overrides: Any) -> "PipelineConfig":
        """SumGNN (Yu 2021): per-pair enclosing subgraph + attention + JK, ChemBERTa M-mode."""
        base: dict = dict(
            encoder="sumgnn", decoder="bilinear", emergnn_feat="M",
            featurizer="chemberta_cached", split_kind="s1",
            emb_dim=CHEMBERTA_DIM, hidden=32, n_layers=3,
            train=TrainConfig(lr=1e-3, weight_decay=1e-6, max_epochs=100, patience=8,
                              batch_queries=8, neg_per_pos=1),
            loss=LossConfig(name="faithful_bce"))
        base.update(overrides)
        return cls(**base)

    @classmethod
    def knowddi_run(cls, **overrides: Any) -> "PipelineConfig":
        """KnowDDI (Wang 2023): global GraphSAGE + per-pair GSL refinement, ChemBERTa M-mode."""
        base: dict = dict(
            encoder="knowddi", decoder="bilinear", emergnn_feat="M",
            featurizer="chemberta_cached", split_kind="s1",
            emb_dim=CHEMBERTA_DIM, hidden=32, n_layers=3,
            train=TrainConfig(lr=1e-3, weight_decay=1e-6, max_epochs=100, patience=8,
                              batch_queries=8, neg_per_pos=1),
            loss=LossConfig(name="faithful_bce"))
        base.update(overrides)
        return cls(**base)

    @classmethod
    def ssiddi_run(cls, **overrides: Any) -> "PipelineConfig":
        """SSI-DDI (Nyamabo 2021): substructure co-attention + RESCAL, structure-only (M-mode).
        n_substructs (S) must match in encoder_kwargs AND decoder_kwargs."""
        S = int(overrides.pop("n_substructs", 4))
        base: dict = dict(
            encoder="ssiddi", decoder="ssiddi_rescal", emergnn_feat="M",
            featurizer="chemberta_cached", split_kind="s1",
            emb_dim=CHEMBERTA_DIM, hidden=64, n_layers=S,
            encoder_kwargs={"n_substructs": S}, decoder_kwargs={"n_substructs": S},
            train=TrainConfig(lr=1e-3, weight_decay=1e-6, max_epochs=100, patience=8,
                              batch_queries=8, neg_per_pos=1),
            loss=LossConfig(name="faithful_bce"))
        base.update(overrides)
        return cls(**base)

    @classmethod
    def dsnddi_run(cls, **overrides: Any) -> "PipelineConfig":
        """DSN-DDI (Li 2023): dual local/global view network, structure-only (M-mode)."""
        base: dict = dict(
            encoder="dsnddi", decoder="bilinear", emergnn_feat="M",
            featurizer="chemberta_cached", split_kind="s1",
            emb_dim=CHEMBERTA_DIM, hidden=64, n_layers=3,
            encoder_kwargs={"n_heads": 4},
            train=TrainConfig(lr=1e-3, weight_decay=1e-6, max_epochs=100, patience=8,
                              batch_queries=8, neg_per_pos=1),
            loss=LossConfig(name="faithful_bce"))
        base.update(overrides)
        return cls(**base)
