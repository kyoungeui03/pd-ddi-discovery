"""
stage0_data.py — DATA stage. Loads OptimusKG (via DuckDB), builds the contiguous
node index space, the typed support-graph edge tensors (with inverse relations),
the relation vocabulary, the fixed 34-axis ADE vocabulary, and the multi-label
positive set. Exposes everything through two frozen dataclasses (`GraphData`,
`LabelSet`) plus a single entry point `load_stage0(config) -> Stage0Bundle`.

This file is independently importable and testable: `python -m ddi_pipeline.stage0_data`
runs the smoke check.

=========================== KEY DESIGN DECISIONS ===========================

(A) ONE SHARED NODE INDEX SPACE for ALL node types (drug, gene, disease, ...).
    Justification:
      * EmerGNN/NBFNet flow propagation traverses heterogeneous paths
        drug -> gene -> gene -> drug; messages cross node types, so a single index
        space lets edge_src/edge_dst be one LongTensor and the encoder hold one
        [num_nodes, hidden] state. Separate spaces would force per-type bookkeeping
        in every hop with no benefit.
      * Node TYPE is still preserved (node_type LongTensor) for type-aware models
        and for restricting queries/labels to drugs.
      * CHEMBL vs ENSG vs EFO/HP/GO ids never collide (verified), so the union map
        is unambiguous.
    Drugs are indexed FIRST (indices [0, num_drugs)) so drug-only tensors are a
    contiguous prefix — cheap slicing for the featurizer and the label endpoints.

(B) SUPPORT GRAPH EXCLUDES drug_drug. drug_drug edges are prediction TARGETS; using
    them as support would leak the label. (Per-query masking of the specific (A,B)
    target edge is a TRAINING-stage concern; stage0 simply never ingests drug_drug
    into the support graph.)

(C) INVERSE RELATIONS ARE FIRST-CLASS. The KG stores edges directionally and is NOT
    symmetric (verified: gene_gene has only ~1.8% reverse pairs present). For
    flow-based GNNs every base relation R gets a DISTINCT inverse relation id R_inv
    (NBFNet/EmerGNN convention), and we materialize the reverse edge (dst->src) with
    that id. So num_relations == 2 * num_base_relations, and rel R is paired with
    rel R + num_base_relations. This makes the graph fully traversable while letting
    the model learn direction-specific transforms.

(D) RELATION GRANULARITY = (edge_file_label, relation_string). e.g.
    ("DRG-GEN","TARGET"), ("DRG-GEN","ENZYME"), ("GEN-GEN","INTERACTS_WITH"),
    ("DRG-PHE","ADVERSE_DRUG_REACTION"). The edge `label` disambiguates same-named
    relations across type pairs (INTERACTS_WITH appears for gene_gene, pathway_gene,
    *_gene). Vocabulary is built deterministically (sorted) for reproducible ids.

(E) ADE AXIS VOCAB is FIXED at 34, derived from the data deterministically (sorted),
    and VALIDATED to equal 34. The axis<->index map is stable across runs.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import duckdb
import numpy as np
import torch

from .config import PipelineConfig, N_ADE_AXES
from .utils import set_seed


# =========================================================================== #
# Containers
# =========================================================================== #
@dataclass
class RelationVocab:
    """Bidirectional map for the relation vocabulary, including inverses.

    rel ids [0, num_base)              == base (forward) relations
    rel ids [num_base, 2*num_base)     == their inverses, where inverse(r) = r+num_base
    """
    base_names: list[str]                       # len == num_base; index == base rel id
    name_to_id: dict[str, int]                  # base name -> base id
    num_base: int

    @property
    def num_relations(self) -> int:
        return 2 * self.num_base

    def inverse_of(self, rel_id: int) -> int:
        return (rel_id + self.num_base) % self.num_relations

    def is_inverse(self, rel_id: int) -> bool:
        return rel_id >= self.num_base


@dataclass
class GraphData:
    """The support/propagation graph as flat typed edge tensors over the shared
    contiguous node index space, plus node metadata the featurizer needs.

    All edge tensors are 1-D, same length E (E already INCLUDES inverse edges).
    """
    # --- edges (Long, shape [E]) ---
    edge_src: torch.Tensor
    edge_dst: torch.Tensor
    edge_rel: torch.Tensor
    # --- sizes ---
    num_nodes: int
    relation_vocab: RelationVocab
    # --- node bookkeeping ---
    node_type: torch.Tensor                     # Long [num_nodes]; type-name via node_type_names
    node_type_names: list[str]                  # index == type id -> e.g. "drug","gene"
    # drug fast-access (drugs occupy index prefix [0, num_drugs))
    num_drugs: int
    drug_node_indices: torch.Tensor             # Long [num_drugs] == arange(num_drugs)
    drug_ids: list[str]                          # CHEMBL ids aligned to [0, num_drugs)
    drug_names: list[Optional[str]]
    drug_smiles: list[Optional[str]]
    # full id<->index maps (all node types)
    id_to_index: dict[str, int]
    index_to_id: list[str]

    @property
    def num_edges(self) -> int:
        return int(self.edge_src.shape[0])

    @property
    def num_relations(self) -> int:
        return self.relation_vocab.num_relations

    def to(self, device) -> "GraphData":
        self.edge_src = self.edge_src.to(device)
        self.edge_dst = self.edge_dst.to(device)
        self.edge_rel = self.edge_rel.to(device)
        self.node_type = self.node_type.to(device)
        self.drug_node_indices = self.drug_node_indices.to(device)
        return self


@dataclass
class LabelSet:
    """Multi-label positive set: each row is (drug_idx_a, drug_idx_b) + 34-hot.

    pairs    : Long  [P, 2]   drug node indices (in the shared space; both < num_drugs)
    labels   : Float [P, 34]  multi-hot over ADE axes
    The (A,B) ordering is as stored in the label table (relation is the symmetric
    SYNERGISTIC_INTERACTION; downstream may add (B,A) — kept faithful here).
    """
    pairs: torch.Tensor
    labels: torch.Tensor
    axis_names: list[str]                        # len 34; index == axis id
    axis_to_index: dict[str, int]

    @property
    def num_positives(self) -> int:
        return int(self.pairs.shape[0])

    @property
    def n_axes(self) -> int:
        return len(self.axis_names)


@dataclass
class Stage0Bundle:
    """What load_stage0 returns: everything downstream stages need from data.

    known_pairs       : canonical (min_idx,max_idx) of ALL observed drug_drug pairs
                        (any mechanism) — stage6 excludes these (not novel).
    known_pk_pairs    : canonical pairs whose mechanism is PK_* — stage6 PD-only filter.
    drug_axis_profile : [num_drugs, 34] uint8; axes each drug appears with in any
                        positive — drives mechanism-anchored negatives + candidates.
    drug_dates        : [num_drugs] int32 approval year (-1 missing) — temporal split.
    """
    config: PipelineConfig
    graph: GraphData
    labels: LabelSet
    known_pairs: frozenset = field(default_factory=frozenset)
    known_pk_pairs: frozenset = field(default_factory=frozenset)
    drug_axis_profile: Optional[np.ndarray] = None
    drug_dates: Optional[np.ndarray] = None


# =========================================================================== #
# Internal DuckDB helpers
# =========================================================================== #
def _connect() -> duckdb.DuckDBPyConnection:
    return duckdb.connect()  # in-memory; reads parquet directly


def _qpath(p: Path) -> str:
    return str(p).replace("'", "''")


# --------------------------------------------------------------------------- #
# Node id discovery. We must enumerate every node id that appears either as a node
# or as an edge endpoint in the chosen support graph, so edges never reference an
# unknown index. We index DRUGS first (full drug node table), then every other
# node id that appears in the chosen support edges, then the gene table tail.
# --------------------------------------------------------------------------- #
def _load_drug_nodes(con, cfg: PipelineConfig):
    """Return (ids, names, smiles) for ALL drugs, ordered by id (deterministic)."""
    drug_pq = _qpath(cfg.nodes_dir / "drug.parquet")
    df = con.execute(
        f"""SELECT id,
                   properties.name AS name,
                   properties.canonical_smiles AS smiles
            FROM '{drug_pq}'
            ORDER BY id"""
    ).df()
    ids = df["id"].tolist()
    names = [None if (x is None or x != x) else str(x) for x in df["name"].tolist()]
    smiles = [None if (x is None or x != x or x == "") else str(x)
              for x in df["smiles"].tolist()]
    return ids, names, smiles


def _endpoint_ids_for_support(con, cfg: PipelineConfig) -> dict[str, set[str]]:
    """Collect, per support edge file, the set of NON-drug endpoint ids that appear,
    so they get node indices. Returns {edge_file: set(ids)} of *to/from* ids that are
    not drugs (drugs already have indices). We classify by id prefix is fragile, so
    instead we union all endpoints and subtract the drug-id set later."""
    out: dict[str, set[str]] = {}
    for stem in cfg.support_edge_files:
        pq = _qpath(cfg.edges_dir / f"{stem}.parquet")
        df = con.execute(
            f"""SELECT DISTINCT x AS id FROM (
                    SELECT \"from\" AS x FROM '{pq}'
                    UNION
                    SELECT \"to\" AS x FROM '{pq}')"""
        ).df()
        out[stem] = set(df["id"].tolist())
    return out


def _build_node_index(con, cfg: PipelineConfig):
    """Construct the shared contiguous index space.

    Layout: [drugs ...][other endpoint nodes ...]. Drugs first => drug prefix.
    Returns: id_to_index, index_to_id, node_type (np int64), node_type_names,
             drug_ids, drug_names, drug_smiles, num_drugs.
    """
    drug_ids, drug_names, drug_smiles = _load_drug_nodes(con, cfg)
    drug_set = set(drug_ids)

    # gather all non-drug endpoint ids from the support edges
    endpoint_sets = _endpoint_ids_for_support(con, cfg)
    other_ids: set[str] = set()
    for s in endpoint_sets.values():
        other_ids |= s
    other_ids -= drug_set
    other_ids_sorted = sorted(other_ids)  # deterministic

    index_to_id: list[str] = list(drug_ids) + other_ids_sorted
    id_to_index = {nid: i for i, nid in enumerate(index_to_id)}
    num_drugs = len(drug_ids)

    # node types: drugs are type "drug"; others get a coarse type from id prefix.
    # (Prefix typing is only for metadata/type-aware models; not used for indexing.)
    def _type_of(nid: str) -> str:
        if nid.startswith("CHEMBL"):
            return "drug"
        if nid.startswith("ENSG"):
            return "gene"
        if nid.startswith(("EFO", "DOID", "MONDO")):
            return "disease"
        if nid.startswith("HP"):
            return "phenotype"
        if nid.startswith("GO"):
            return "gene_ontology"
        if nid.startswith(("REACT", "R-HSA", "REACT:")):
            return "pathway"
        if nid.startswith("UBERON"):
            return "anatomy"
        return "other"

    type_names: list[str] = []
    type_id: dict[str, int] = {}
    node_type = np.empty(len(index_to_id), dtype=np.int64)
    for i, nid in enumerate(index_to_id):
        t = "drug" if i < num_drugs else _type_of(nid)
        if t not in type_id:
            type_id[t] = len(type_names)
            type_names.append(t)
        node_type[i] = type_id[t]

    return (id_to_index, index_to_id, node_type, type_names,
            drug_ids, drug_names, drug_smiles, num_drugs)


# --------------------------------------------------------------------------- #
# Edge tensors + relation vocab (with inverses).
# --------------------------------------------------------------------------- #
# PK (pharmacokinetic) drug->gene relations: the gene PROCESSES the drug (ADME), not a PD target.
_PK_DRUG_GENE_RELATIONS = frozenset({"ENZYME", "TRANSPORTER", "CARRIER", "SUBSTRATE"})

# drug->disease CO-TREATMENT relations ("drug X treats disease D"). Two drugs that treat the SAME
# disease are co-prescribed to overlapping patients, so a drug->disease->drug bridge makes them look
# like a DDI purely by confounding-by-indication — NOT a shared PD mechanism. OFF_LABEL_USE is the same
# "treats" semantics as INDICATION so both are dropped together.
#
# CONTRAINDICATION WAS RETAINED UNTIL 2026-08-09, AND THE ALL OF US RUN REFUTED THE REASON.
# The old rationale read "opposite semantics, no co-prescription path, may carry legitimate
# shared-pathophysiology signal". What the data showed:
#   (1) After the INDICATION and solo-ADE drops, CONTRAINDICATION was the ONLY surviving
#       drug<->disease/phenotype relation — 19,997 of 19,997 edges (11,718 drug_disease +
#       8,279 drug_phenotype). Every drug->disease->drug 2-hop was therefore contraindication-
#       shaped by construction; the model did not choose these paths, it had no other.
#   (2) All 7 pairs that survived multiplicity correction in All of Us (2026-08-08 sweep,
#       S1/S2/S3, 402,883 participants) were explained by contraindication-bridge top_paths,
#       every one with mechanism_class uncomputable/unexplained and shared_target False.
#   (3) The decisive falsification: if shared contraindications carried outcome-relevant
#       pharmacology, the bridging disease should relate to the outcome axis. It did in 0 of 7 —
#       epilepsy bridging a nephrotoxicity claim, peripheral vascular disease bridging an
#       electrolyte claim, kidney abnormality bridging a bleeding claim.
#   (4) Each of the 7 had a concrete confounding story on the EHR side (reverse causation for
#       electrolyte salts, a single combination product read as a pair, misoprostol marking
#       steroid-GI risk, alcohol-use-disorder co-markers), i.e. the graph edge and the EHR signal
#       shared the same confounder: a common patient population.
# "Contraindicated in the same disease" IS a co-patient-population statement, exactly like
# "indicated for the same disease" — message passing does not respect the sign of the label, only
# the bridge. Cost, measured before the change: 81% of candidate drugs (265/328) and 76% of
# candidate pairs (1,324/1,750) keep PD drug->gene attachment without these edges; the drugs that
# lose all attachment are the inorganic salts (magnesium oxide, potassium chloride) whose
# "interactions" were the reverse-causation findings above. Gated by drop_indication_edges.
_INDICATION_DRUG_DISEASE_RELATIONS = frozenset({"INDICATION", "OFF_LABEL_USE",
                                                "CONTRAINDICATION"})

# SINGLE-DRUG ADE edges. drug->phenotype ADVERSE_DRUG_REACTION records "drug A causes phenotype P
# ON ITS OWN". Leaving it in the propagation graph hands the flow a 2-hop bridge
#     drug A --[ADVERSE_DRUG_REACTION]--> P <--[ADVERSE_DRUG_REACTION]-- drug B
# whose meaning is "both of them already cause P separately" -- the exact OPPOSITE of the EMERGENT
# ADE (one neither drug causes alone) this project claims to discover, and a shortcut that needs no
# GNN at all: intersect the two drugs' ADR lists. It is also precisely the `neither_alone` signal
# convergence_score.py uses as a de-obviousness FILTER, so having it inside the graph lets the model
# learn the thing we filter candidates on afterwards.
# ASSOCIATED_WITH is included: on drug->phenotype it carries the same "this drug is linked to this
# phenotype" semantics with no direction of benefit, so it leaks the same single-drug outcome.
# CONTRAINDICATION is not listed here because it is not a solo-ADE statement; it is removed by the
# indication filter above (see _INDICATION_DRUG_DISEASE_RELATIONS), which runs on drug_phenotype too.
_SOLO_ADE_DRUG_PHENOTYPE_RELATIONS = frozenset({"ADVERSE_DRUG_REACTION", "ASSOCIATED_WITH"})

# CURATED drug-DISPOSITION (PK) gene SYMBOLS. Family-name matching is WRONG: the CYP/SLC/ABC
# superfamilies mix xenobiotic-disposition proteins (PK) with therapeutic TARGETS (PD) — e.g. SLC6A4
# is the serotonin transporter (SSRI target), CYP19A1 is aromatase (letrozole target), ABCC8 is the
# sulfonylurea receptor. So we allow-list ONLY the true absorption/metabolism/excretion genes; every
# gene NOT here (incl. those PD targets) keeps its INHIBITOR edge under pd_relation_only.
_PK_GENE_SYMBOLS = frozenset({
    # phase-I xenobiotic CYP450s (NOT steroidogenic/biosynthetic CYPs, which are PD targets)
    "CYP1A1", "CYP1A2", "CYP1B1", "CYP2A6", "CYP2A13", "CYP2B6", "CYP2C8", "CYP2C9", "CYP2C18",
    "CYP2C19", "CYP2D6", "CYP2E1", "CYP2F1", "CYP2J2", "CYP3A4", "CYP3A5", "CYP3A7", "CYP3A43",
    "CYP4F2", "CYP4F12",
    # phase-II conjugation + other metabolizing enzymes
    "UGT1A1", "UGT1A3", "UGT1A4", "UGT1A5", "UGT1A6", "UGT1A7", "UGT1A8", "UGT1A9", "UGT1A10",
    "UGT2B4", "UGT2B7", "UGT2B10", "UGT2B15", "UGT2B17", "UGT2B28",
    "FMO1", "FMO3", "NAT1", "NAT2", "SULT1A1", "SULT1A2", "SULT1E1", "SULT2A1",
    "GSTM1", "GSTP1", "GSTT1", "TPMT", "DPYD", "CES1", "CES2",
    # ABC efflux transporters (NOT ABCC8/9 = sulfonylurea receptors = PD targets)
    "ABCB1", "ABCB11", "ABCC1", "ABCC2", "ABCC3", "ABCC4", "ABCC5", "ABCG2",
    # SLC uptake transporters for drug disposition (NOT neurotransmitter / PD-target SLCs like
    # SLC6A*, SLC5A2, SLC12A*, SLC18A*, SLC9A3, SLC22A12)
    "SLCO1A2", "SLCO1B1", "SLCO1B3", "SLCO2B1", "SLC22A1", "SLC22A2", "SLC22A3", "SLC22A6",
    "SLC22A7", "SLC22A8", "SLC22A11", "SLC47A1", "SLC47A2", "SLC15A1", "SLC15A2", "SLC10A1",
    "SLC28A1", "SLC28A3", "SLC29A1",
})


def _rewire_drug_gene(f, t, relnames, mode: str, seed: int):
    """EXPERIMENT P2. Destroy which drug hits which gene, keep the shape exactly.

    `rewire` is a Maslov-Sneppen double-edge swap: pick two edges (f1,t1) and (f2,t2) and
    exchange their TAILS. Each edge keeps its head and its relation, so every drug keeps its
    target count AND its relation profile, and the multiset of tails is only permuted, so every
    gene keeps its in-degree. Duplicates and self-pairs are rejected, which is why this is a swap
    chain and not a permutation of the tail column: permuting the column also preserves both
    degree sequences, but it creates duplicate (drug, gene) pairs at a rate that depends on
    degree, so the edge multiset would change in a degree-correlated way -- the one kind of
    distortion that would make the comparison uninterpretable.

    `shuffle_rel` permutes the relation names among the same edges: topology and relation
    marginals survive, INHIBITOR-vs-AGONIST semantics do not.

    10x|E| swaps are proposed, which is the usual mixing budget for a graph this sparse. The
    accepted count is printed, so a chain that failed to mix is visible rather than assumed.
    """
    rng = np.random.default_rng(seed)
    E = len(f)
    if mode in ("rewire", "both") and E > 1:
        present = set(zip(f.tolist(), t.tolist()))
        t = t.copy()
        n_acc = 0
        for _ in range(10 * E):
            i, j = int(rng.integers(E)), int(rng.integers(E))
            if i == j:
                continue
            fi, ti, fj, tj = f[i], t[i], f[j], t[j]
            if fi == tj or fj == ti:            # no drug->itself
                continue
            if (fi, tj) in present or (fj, ti) in present:
                continue
            present.discard((fi, ti)); present.discard((fj, tj))
            present.add((fi, tj)); present.add((fj, ti))
            t[i], t[j] = tj, ti
            n_acc += 1
        print(f"[stage0] rewire_drug_gene={mode}: {n_acc:,} of {10 * E:,} proposed swaps accepted "
              f"over {E:,} drug->gene edges; both degree sequences preserved exactly", flush=True)
    if mode in ("shuffle_rel", "both") and E > 1:
        relnames = relnames[rng.permutation(E)]
        print(f"[stage0] rewire_drug_gene={mode}: permuted {E:,} drug->gene relation labels; "
              f"topology and relation marginals unchanged", flush=True)
    return f, t, relnames

def _pk_gene_ids(con, cfg: PipelineConfig) -> set:
    """Gene node ids that are drug-DISPOSITION proteins (metabolizing enzymes + xenobiotic
    transporters), by CURATED symbol allow-list (_PK_GENE_SYMBOLS). Used to disambiguate the INHIBITOR
    relation: a drug that INHIBITs one of these acts on it PHARMACOKINETICALLY (e.g. a CYP3A4 inhibitor
    slowing metabolism), NOT on a PD therapeutic target, so under pd_relation_only that edge is dropped.
    A curated list (not a family-name regex) is required because CYP/SLC/ABC families also contain PD
    drug TARGETS (SERT/SLC6A4, aromatase/CYP19A1, SUR1/ABCC8) whose inhibition is a PD mechanism."""
    gene_pq = _qpath(cfg.nodes_dir / "gene.parquet")
    df = con.execute(f"SELECT id, properties.symbol AS symbol FROM '{gene_pq}'").df()
    sym = df["symbol"].fillna("").astype(str).str.upper()
    return set(df.loc[sym.isin(_PK_GENE_SYMBOLS), "id"].tolist())


def _load_support_edges(con, cfg: PipelineConfig, id_to_index: dict[str, int]):
    """Read every support edge file, map endpoints to indices, build the (label,
    relation) base-relation vocabulary, and emit forward + inverse edges.

    Returns (edge_src, edge_dst, edge_rel) np int64 arrays and a RelationVocab.
    """
    # First pass: discover base relation names deterministically across all files.
    pd_only = bool(getattr(cfg, "pd_relation_only", False))
    pk_genes = _pk_gene_ids(con, cfg) if pd_only else set()
    n_pk_dropped = 0
    drop_indic = bool(getattr(cfg, "drop_indication_edges", False))
    n_indic_dropped = 0
    drop_solo = bool(getattr(cfg, "drop_solo_ade_edges", False))
    n_solo_dropped = 0
    shortcut_only = bool(getattr(cfg, "shortcut_only_graph", False))
    n_shortcut_dropped = 0
    n_dg_capped = 0
    if shortcut_only and drop_solo:
        raise ValueError("shortcut_only_graph needs the solo-ADE edges it is built from, but "
                         "drop_solo_ade_edges is also on. The combination would leave the base "
                         "graph empty and train on the DDI edges alone, which is a different "
                         "experiment -- set drop_solo_ade_edges=False.")
    base_rel_set: set[str] = set()
    per_file_rows: list[tuple[str, "np.ndarray", "np.ndarray", "np.ndarray"]] = []
    for stem in cfg.support_edge_files:
        pq = _qpath(cfg.edges_dir / f"{stem}.parquet")
        df = con.execute(
            f"""SELECT \"from\" AS f, \"to\" AS t, label AS lbl, relation AS rel
                FROM '{pq}'"""
        ).df()
        if len(df) == 0:
            continue
        f = df["f"].to_numpy()
        t = df["t"].to_numpy()
        lbl = df["lbl"].astype(str).to_numpy()
        rel = df["rel"].astype(str).to_numpy()
        # PD-restriction: drop PK drug->gene edges so the flow uses PD (shared-target) paths only.
        if pd_only and stem == "drug_gene":
            drop = np.isin(rel, list(_PK_DRUG_GENE_RELATIONS))
            if pk_genes:
                # EVERY drug->PK-gene edge goes, whatever the relation is named -- not just
                # INHIBITOR. Measured: 121 edges (0.98% of the 12,341 that survived) still pointed at
                # an allow-listed disposition gene, all of them typed TARGET, incl. TARGET->CYP3A4.
                # Dropping only INHIBITOR was an asymmetry we could not defend: same gene, same
                # disposition role, kept or dropped purely on the relation's NAME. PK and PD are not
                # disjoint gene sets (310 genes / 12.4% receive both kinds of edge, CYP3A4 first
                # among them), so the claim has to rest on the curated gene list, applied uniformly.
                # Real PD targets that happen to sit in the CYP/SLC/ABC families (CYP19A1 aromatase,
                # CYP17A1, SLC6A4/SERT, ABCC8/SUR1) are NOT on that list and are unaffected.
                drop = drop | np.isin(t, list(pk_genes))
            keep = ~drop
            n_pk_dropped += int(drop.sum())
            f, t, lbl, rel = f[keep], t[keep], lbl[keep], rel[keep]
        # DISCOVERY: drop drug->disease co-treatment edges so the flow cannot exploit the
        # drug->disease->drug confounding-by-indication shortcut (co-prescribed, not a PD mechanism).
        if drop_indic and stem == "drug_disease":
            drop = np.isin(rel, list(_INDICATION_DRUG_DISEASE_RELATIONS))
            keep = ~drop
            n_indic_dropped += int(drop.sum())
            f, t, lbl, rel = f[keep], t[keep], lbl[keep], rel[keep]
        # the SAME co-treatment semantics also live on drug->PHENOTYPE, which the flag above never
        # touched -- INDICATION/OFF_LABEL_USE there is the identical confounding-by-indication path.
        if drop_indic and stem == "drug_phenotype":
            drop = np.isin(rel, list(_INDICATION_DRUG_DISEASE_RELATIONS))
            keep = ~drop
            n_indic_dropped += int(drop.sum())
            f, t, lbl, rel = f[keep], t[keep], lbl[keep], rel[keep]
        # DISCOVERY: drop SINGLE-DRUG ADE edges (see _SOLO_ADE_DRUG_PHENOTYPE_RELATIONS).
        if drop_solo and stem == "drug_phenotype":
            drop = np.isin(rel, list(_SOLO_ADE_DRUG_PHENOTYPE_RELATIONS))
            keep = ~drop
            n_solo_dropped += int(drop.sum())
            f, t, lbl, rel = f[keep], t[keep], lbl[keep], rel[keep]
        # EXPERIMENT E1. disease_gene is 9.7M rows and makes every disease a hub; cap the
        # fan-out per disease so the experiment is about the edges, not about the compute.
        # Deterministic: a fixed generator, so two runs with the same cap see the same graph.
        _dg_cap = int(getattr(cfg, "disease_gene_cap", 0) or 0)
        if _dg_cap > 0 and stem == "disease_gene" and len(f):
            _rng = np.random.default_rng(20261017)
            _order = np.argsort(f, kind="stable")
            _fs = f[_order]
            _starts = np.searchsorted(_fs, _fs, side="left")
            _keep_pos = []
            for _u in np.unique(_fs):
                _idx = _order[np.searchsorted(_fs, _u, "left"):np.searchsorted(_fs, _u, "right")]
                _keep_pos.append(_idx if len(_idx) <= _dg_cap
                                 else _rng.choice(_idx, size=_dg_cap, replace=False))
            _keep = np.concatenate(_keep_pos) if _keep_pos else np.empty(0, dtype=np.int64)
            n_dg_capped += int(len(f) - len(_keep))
            f, t, lbl, rel = f[_keep], t[_keep], lbl[_keep], rel[_keep]
        # EXPERIMENT B2. Keep the solo-ADE drug->phenotype edges and delete every other
        # relation, biological ones included. Applied last so the drops above are already
        # reflected in the count it reports.
        if shortcut_only:
            keep = (np.isin(rel, list(_SOLO_ADE_DRUG_PHENOTYPE_RELATIONS))
                    if stem == "drug_phenotype" else np.zeros(len(f), dtype=bool))
            n_shortcut_dropped += int((~keep).sum())
            f, t, lbl, rel = f[keep], t[keep], lbl[keep], rel[keep]
            if len(f) == 0:
                continue
        relnames = np.char.add(np.char.add(lbl, "::"), rel)  # "DRG-GEN::TARGET"
        base_rel_set.update(np.unique(relnames).tolist())
        per_file_rows.append((stem, f, t, relnames))
    if pd_only:
        print(f"[stage0] pd_relation_only: dropped {n_pk_dropped:,} PK drug->gene edges "
              f"(relation in ENZYME/TRANSPORTER/CARRIER/SUBSTRATE, OR any relation pointing at one "
              f"of the {len(pk_genes):,} curated disposition genes)", flush=True)
    if drop_indic:
        print(f"[stage0] drop_indication_edges: dropped {n_indic_dropped:,} drug->disease and "
              f"drug->phenotype disease-bridge edges (INDICATION/OFF_LABEL_USE/CONTRAINDICATION); "
              f"no drug<->disease or drug<->phenotype relations remain", flush=True)
    if n_dg_capped:
        print(f"[stage0] disease_gene_cap={int(getattr(cfg, 'disease_gene_cap', 0))}: dropped "
              f"{n_dg_capped:,} disease->gene edges beyond the per-disease cap", flush=True)
    if shortcut_only:
        print(f"[stage0] shortcut_only_graph: dropped {n_shortcut_dropped:,} edges; only the "
              f"solo-ADE drug->phenotype relations survive. Train-split DDI edges are added "
              f"later by make_split_kgs and are unaffected.", flush=True)
    if drop_solo:
        print(f"[stage0] drop_solo_ade_edges: dropped {n_solo_dropped:,} single-drug ADE edges "
              f"(drug->phenotype ADVERSE_DRUG_REACTION/ASSOCIATED_WITH) so the flow cannot bridge "
              f"two drugs through an ADE each already causes ALONE", flush=True)

    # EXPERIMENT P2, applied AFTER every removal so it rewires the graph the model actually
    # gets. Neither mode changes the set of relation NAMES (rewire moves tails, shuffle permutes
    # labels), so base_rel_set collected above is still correct.
    _rw = str(getattr(cfg, "rewire_drug_gene", "off") or "off")
    if _rw != "off":
        if _rw not in ("rewire", "shuffle_rel", "both"):
            raise ValueError(f"rewire_drug_gene must be off|rewire|shuffle_rel|both, got {_rw!r}")
        _seen_dg = False
        for _k, (_stem, _f, _t, _rn) in enumerate(per_file_rows):
            if _stem != "drug_gene":
                continue
            _seen_dg = True
            per_file_rows[_k] = (_stem,) + _rewire_drug_gene(
                _f, _t, _rn, _rw, int(getattr(cfg, "rewire_seed", 20261030)))
        if not _seen_dg:
            raise ValueError("rewire_drug_gene is on but no drug_gene edge file survived the "
                             "removals; there is nothing to rewire and the run would silently "
                             "be an unrewired control")

    base_names = sorted(base_rel_set)  # deterministic base rel ids
    name_to_id = {n: i for i, n in enumerate(base_names)}
    num_base = len(base_names)
    vocab = RelationVocab(base_names=base_names, name_to_id=name_to_id,
                          num_base=num_base)

    src_list: list[np.ndarray] = []
    dst_list: list[np.ndarray] = []
    rel_list: list[np.ndarray] = []
    n_selfloop_dropped = 0
    for stem, f, t, relnames in per_file_rows:
        # map endpoint ids -> indices; drop edges whose endpoint is unknown (should
        # not happen since the index space is built FROM these endpoints, but the
        # smoke slice prunes nodes -> we must drop dangling edges, handled later).
        s_idx = np.fromiter((id_to_index.get(x, -1) for x in f),
                            dtype=np.int64, count=len(f))
        d_idx = np.fromiter((id_to_index.get(x, -1) for x in t),
                            dtype=np.int64, count=len(t))
        r_idx = np.fromiter((name_to_id[r] for r in relnames),
                            dtype=np.int64, count=len(relnames))
        # drop dangling endpoints AND biomedical self-loops (src==dst). A node->itself edge (e.g.
        # gene X INTERACTS_WITH gene X, 5,761 in gene_gene) carries no relational information and
        # creates the trivial shared-target shortcut drug A -> X -> X -> drug B, making any two drugs
        # that share a target look like a DDI. The idd self-loops the encoder relies on are added
        # SEPARATELY in build_skeleton (np.arange, rel=idd) and are untouched here. Vocab is unaffected
        # (built in the first pass; INTERACTS_WITH still has its ~322k non-self edges).
        valid = (s_idx >= 0) & (d_idx >= 0)
        keep = valid & (s_idx != d_idx)
        n_selfloop_dropped += int((valid & (s_idx == d_idx)).sum())
        s_idx, d_idx, r_idx = s_idx[keep], d_idx[keep], r_idx[keep]
        # forward
        src_list.append(s_idx)
        dst_list.append(d_idx)
        rel_list.append(r_idx)
        # inverse (DISTINCT rel id = r + num_base; dst->src)
        src_list.append(d_idx)
        dst_list.append(s_idx)
        rel_list.append(r_idx + num_base)
    if n_selfloop_dropped:
        print(f"[stage0] dropped {n_selfloop_dropped:,} biomedical self-loop facts (src==dst; "
              f"forward+inverse both removed = {2 * n_selfloop_dropped:,} directed edges); idd "
              f"self-loops added separately in build_skeleton are untouched", flush=True)

    if src_list:
        edge_src = np.concatenate(src_list)
        edge_dst = np.concatenate(dst_list)
        edge_rel = np.concatenate(rel_list)
    else:
        edge_src = np.zeros(0, dtype=np.int64)
        edge_dst = np.zeros(0, dtype=np.int64)
        edge_rel = np.zeros(0, dtype=np.int64)
    return edge_src, edge_dst, edge_rel, vocab


# --------------------------------------------------------------------------- #
# ADE axis vocabulary (fixed 34) + positive multi-label set.
# --------------------------------------------------------------------------- #
def _build_axis_vocab(con, cfg: PipelineConfig) -> tuple[list[str], dict[str, int]]:
    pq = _qpath(cfg.ddi_label_file)
    df = con.execute(
        f"""WITH pd AS (
                SELECT ade_axis FROM '{pq}'
                WHERE is_PD AND has_specific_ade AND ade_axis IS NOT NULL),
            atoms AS (SELECT UNNEST(string_split(ade_axis,'|')) AS axis FROM pd)
            SELECT DISTINCT axis FROM atoms ORDER BY axis"""
    ).df()
    axis_names = [str(a) for a in df["axis"].tolist()]
    if len(axis_names) != N_ADE_AXES:
        raise ValueError(
            f"expected {N_ADE_AXES} ADE axes in label file, found {len(axis_names)}: "
            f"{axis_names}")
    axis_to_index = {a: i for i, a in enumerate(axis_names)}
    return axis_names, axis_to_index


def _load_positives(
    con, cfg: PipelineConfig, id_to_index: dict[str, int],
    axis_to_index: dict[str, int], num_drugs: int,
    restrict_drug_idx: Optional[set[int]] = None,
):
    """Build the multi-label positive set: aggregate (src,dst) over their ADE axes.

    Returns (pairs np[P,2] int64, labels np[P,34] float32).
    Rows whose src/dst are not in the node map (or, in smoke, not in the kept drug
    set) are dropped.
    """
    n_axes = len(axis_to_index)
    pq = _qpath(cfg.ddi_label_file)
    # ADE-axis plausibility gate: when drop_contradicted_axes is set, train POSITIVES on ade_axis_plausible
    # (raw ade_axis MINUS the OnSIDES-'contradicted' axes — the demonstrably-backwards labels, e.g. the
    # anticholinergic-side 'extrapyramidal') instead of raw ade_axis. Coverage-gap ('unlabeled') axes are
    # KEPT so we do not re-introduce the modern-label bias by deleting legitimate old-drug labels. The
    # 34-axis VOCAB stays on raw ade_axis (kept stable elsewhere). Backward-compatible: falls back to raw
    # ade_axis if ade_axis_plausible is absent (oracle was missing at label time). WHERE gates on raw.
    axis_col = "ade_axis"
    if bool(getattr(cfg, "drop_contradicted_axes", False)):
        cols = {str(c).lower() for c in
                con.execute(f"DESCRIBE SELECT * FROM '{pq}'").df()["column_name"].tolist()}
        if "ade_axis_plausible" in cols:
            axis_col = "ade_axis_plausible"
            print("[stage0] drop_contradicted_axes: positives drop OnSIDES-contradicted (backwards) ADE "
                  "axes; supported + coverage-gap(unlabeled) axes kept", flush=True)
        else:
            print("[stage0] drop_contradicted_axes set but label file lacks ade_axis_plausible (oracle "
                  "absent at label time) -> using raw ade_axis; re-run precompute_onsides.py then "
                  "scripts/label_ddi_v0.py", flush=True)
    df = con.execute(
        f"""SELECT src, dst, {axis_col} AS axcol FROM '{pq}'
            WHERE is_PD AND has_specific_ade AND ade_axis IS NOT NULL"""
    ).df()

    # aggregate per (src,dst) -> set of axis ids
    acc: dict[tuple[int, int], set[int]] = {}
    for src, dst, axis_str in zip(df["src"].to_numpy(), df["dst"].to_numpy(),
                                  df["axcol"].to_numpy()):
        si = id_to_index.get(src, -1)
        di = id_to_index.get(dst, -1)
        if si < 0 or di < 0:
            continue
        if si >= num_drugs or di >= num_drugs:
            continue  # endpoints must be drugs (they are, by construction)
        if restrict_drug_idx is not None and (
                si not in restrict_drug_idx or di not in restrict_drug_idx):
            continue
        if si == di:
            continue  # a drug interacting with itself is not a DDI
        axes = set()
        for a in str(axis_str).split("|"):
            ai = axis_to_index.get(a)
            if ai is not None:
                axes.add(ai)
        if not axes:
            continue
        # CANONICALIZE on the integer node index so pairs[:,0] < pairs[:,1] for ALL
        # rows (DDI is undirected; this makes every downstream pair filter/assert
        # consistent and dedupes A->B with B->A into one positive).
        key = (si, di) if si < di else (di, si)
        if key in acc:
            acc[key] |= axes
        else:
            acc[key] = axes

    P = len(acc)
    pairs = np.zeros((P, 2), dtype=np.int64)
    labels = np.zeros((P, n_axes), dtype=np.float32)
    for row, ((si, di), axes) in enumerate(acc.items()):
        pairs[row, 0] = si
        pairs[row, 1] = di
        for ai in axes:
            labels[row, ai] = 1.0
    return pairs, labels


# --------------------------------------------------------------------------- #
# Smoke slicing: pick a tiny set of CONNECTED drugs so that paths exist, then keep
# only the nodes/edges around them. We pick drugs that (a) appear in PD positives
# and (b) have a drug_gene edge, then keep their 1-hop gene neighborhood + a bit of
# gene_gene so 2-hop drug->gene->gene->drug paths can form.
# --------------------------------------------------------------------------- #
def _select_smoke_drug_ids(con, cfg: PipelineConfig) -> list[str]:
    lab = _qpath(cfg.ddi_label_file)
    dg = _qpath(cfg.edges_dir / "drug_gene.parquet")
    # Pick drugs that are BOTH endpoints of some PD positive pair AND gene-connected,
    # and crucially pick pairs where BOTH drugs are gene-connected so positives
    # survive. We grab a deterministic set by ordering on id.
    df = con.execute(
        f"""WITH pos AS (
                SELECT src, dst FROM '{lab}' WHERE is_PD AND has_specific_ade),
             dgd AS (SELECT DISTINCT \"from\" AS d FROM '{dg}'),
             goodpairs AS (
                SELECT src, dst FROM pos
                WHERE src IN (SELECT d FROM dgd) AND dst IN (SELECT d FROM dgd)),
             drugs AS (
                SELECT src AS d FROM goodpairs
                UNION SELECT dst FROM goodpairs)
            SELECT d FROM drugs ORDER BY d LIMIT {int(cfg.smoke_max_drugs)}"""
    ).df()
    return df["d"].tolist()


def _smoke_keep_nodes(
    con, cfg: PipelineConfig, drug_ids: list[str]
) -> set[str]:
    """Given the chosen smoke drugs, compute the set of node ids to keep: the drugs
    plus a capped gene neighborhood reachable in 1 hop via drug_gene, so propagation
    paths exist. gene_gene edges among kept genes are retained by the edge loader's
    dangling-drop."""
    keep: set[str] = set(drug_ids)
    if not drug_ids:
        return keep
    dg = _qpath(cfg.edges_dir / "drug_gene.parquet")
    placeholders = ",".join("?" for _ in drug_ids)
    genes = con.execute(
        f"""SELECT DISTINCT \"to\" AS g FROM '{dg}'
            WHERE \"from\" IN ({placeholders})
            ORDER BY g LIMIT {int(cfg.smoke_max_genes)}""",
        drug_ids,
    ).df()["g"].tolist()
    keep.update(genes)
    return keep


# --------------------------------------------------------------------------- #
# Known drug_drug pairs (for novelty/PD filters) + per-drug ADE profile + dates.
# --------------------------------------------------------------------------- #
def _build_known_pairs(con, cfg: PipelineConfig, id_to_index: dict, num_drugs: int):
    """Return (known_pairs, known_pk_pairs) as canonical (min_idx,max_idx) frozensets,
    over ALL observed drug_drug edges (restricted to drugs present in the node map)."""
    pq = _qpath(cfg.ddi_label_file)
    df = con.execute(f"SELECT src, dst, mechanism FROM '{pq}'").df()
    src = df["src"].to_numpy()
    dst = df["dst"].to_numpy()
    mech = df["mechanism"].astype(str).to_numpy()
    known = set()
    known_pk = set()
    for s, d, m in zip(src, dst, mech):
        si = id_to_index.get(s, -1)
        di = id_to_index.get(d, -1)
        if si < 0 or di < 0 or si >= num_drugs or di >= num_drugs or si == di:
            continue
        key = (si, di) if si < di else (di, si)
        known.add(key)
        if m.startswith("PK_"):
            known_pk.add(key)
    return frozenset(known), frozenset(known_pk)


def _build_drug_axis_profile(pairs: np.ndarray, labels: np.ndarray,
                             num_drugs: int, n_axes: int) -> np.ndarray:
    """[num_drugs, n_axes] uint8: OR of the axes each drug appears with in positives."""
    prof = np.zeros((num_drugs, n_axes), dtype=np.uint8)
    for r in range(pairs.shape[0]):
        a, b = int(pairs[r, 0]), int(pairs[r, 1])
        row = (labels[r] > 0)
        prof[a] |= row
        prof[b] |= row
    return prof


def _build_drug_dates(con, cfg: PipelineConfig, drug_ids: list) -> np.ndarray:
    """[num_drugs] int32 approval year aligned to drug_ids; -1 if missing."""
    pq = _qpath(cfg.nodes_dir / "drug.parquet")
    df = con.execute(
        f"SELECT id, properties.year_of_first_approval AS yr FROM '{pq}'").df()
    import pandas as pd
    # coerce to numeric; non-parseable / missing -> NaN -> -1
    yr = pd.to_numeric(df["yr"], errors="coerce")
    year_of = {str(i): (None if pd.isna(y) else int(y))
               for i, y in zip(df["id"].tolist(), yr.tolist())}
    out = np.full(len(drug_ids), -1, dtype=np.int32)
    for i, d in enumerate(drug_ids):
        y = year_of.get(d)
        if y is not None:
            out[i] = y
    return out


# =========================================================================== #
# Public entry point
# =========================================================================== #
def load_stage0(config: PipelineConfig) -> Stage0Bundle:
    """Load OptimusKG into a Stage0Bundle (graph + labels) per `config`.

    Smoke path: cap drugs to a connected slice, restrict nodes/edges/positives to
    that slice, everything on CPU in seconds, no downloads.
    """
    set_seed(config.seed)
    con = _connect()
    try:
        # ----- node index space -----
        (id_to_index, index_to_id, node_type, type_names,
         drug_ids, drug_names, drug_smiles, num_drugs) = _build_node_index(con, config)

        smoke_keep: Optional[set[str]] = None
        if config.smoke:
            smoke_drugs = _select_smoke_drug_ids(con, config)
            smoke_keep = _smoke_keep_nodes(con, config, smoke_drugs)
            # Rebuild the index space restricted to kept nodes, drugs-first.
            kept_drug_ids = [d for d in drug_ids if d in smoke_keep]
            kept_other = sorted(x for x in smoke_keep if x not in set(drug_ids))
            index_to_id = list(kept_drug_ids) + kept_other
            id_to_index = {nid: i for i, nid in enumerate(index_to_id)}
            num_drugs = len(kept_drug_ids)
            # recompute drug metadata aligned to kept order
            full_meta = {d: (n, s) for d, n, s in
                         zip(drug_ids, drug_names, drug_smiles)}
            drug_ids = kept_drug_ids
            drug_names = [full_meta[d][0] for d in kept_drug_ids]
            drug_smiles = [full_meta[d][1] for d in kept_drug_ids]
            # recompute node types for the reduced space
            node_type = np.empty(len(index_to_id), dtype=np.int64)
            type_names, type_id = [], {}

            def _t(i, nid):
                if i < num_drugs:
                    return "drug"
                if nid.startswith("ENSG"):
                    return "gene"
                if nid.startswith("HP"):
                    return "phenotype"
                if nid.startswith("GO"):
                    return "gene_ontology"
                return "other"
            for i, nid in enumerate(index_to_id):
                t = _t(i, nid)
                if t not in type_id:
                    type_id[t] = len(type_names)
                    type_names.append(t)
                node_type[i] = type_id[t]

        # ----- support edges + relation vocab (inverses included) -----
        edge_src, edge_dst, edge_rel, rel_vocab = _load_support_edges(
            con, config, id_to_index)

        if config.smoke and config.smoke_max_support_edges < edge_src.shape[0]:
            # deterministic cap: keep the first K edges by (rel, src, dst) order so
            # the slice is stable and relation-diverse.
            order = np.lexsort((edge_dst, edge_src, edge_rel))
            order = order[: int(config.smoke_max_support_edges)]
            edge_src = edge_src[order]
            edge_dst = edge_dst[order]
            edge_rel = edge_rel[order]

        # ----- ADE axis vocab + positives -----
        axis_names, axis_to_index = _build_axis_vocab(con, config)
        restrict = (set(range(num_drugs)) if config.smoke else None)
        pos_pairs, pos_labels = _load_positives(
            con, config, id_to_index, axis_to_index, num_drugs,
            restrict_drug_idx=restrict)

        if config.smoke and config.smoke_max_pos < pos_pairs.shape[0]:
            pos_pairs = pos_pairs[: int(config.smoke_max_pos)]
            pos_labels = pos_labels[: int(config.smoke_max_pos)]

        # ----- assemble tensors -----
        num_nodes = len(index_to_id)
        graph = GraphData(
            edge_src=torch.from_numpy(edge_src),
            edge_dst=torch.from_numpy(edge_dst),
            edge_rel=torch.from_numpy(edge_rel),
            num_nodes=num_nodes,
            relation_vocab=rel_vocab,
            node_type=torch.from_numpy(node_type),
            node_type_names=type_names,
            num_drugs=num_drugs,
            drug_node_indices=torch.arange(num_drugs, dtype=torch.long),
            drug_ids=drug_ids,
            drug_names=drug_names,
            drug_smiles=drug_smiles,
            id_to_index=id_to_index,
            index_to_id=index_to_id,
        )
        labels = LabelSet(
            pairs=torch.from_numpy(pos_pairs),
            labels=torch.from_numpy(pos_labels),
            axis_names=axis_names,
            axis_to_index=axis_to_index,
        )

        # ----- derived artifacts the later stages consume (built ONCE here so they
        #       never re-derive and re-diverge on canonicalization) -----
        known_pairs, known_pk_pairs = _build_known_pairs(
            con, config, id_to_index, num_drugs)
        drug_axis_profile = _build_drug_axis_profile(
            pos_pairs, pos_labels, num_drugs, len(axis_names))
        drug_dates = _build_drug_dates(con, config, drug_ids)

        bundle = Stage0Bundle(
            config=config, graph=graph, labels=labels,
            known_pairs=known_pairs, known_pk_pairs=known_pk_pairs,
            drug_axis_profile=drug_axis_profile, drug_dates=drug_dates,
        )
        validate_bundle(bundle)
        return bundle
    finally:
        con.close()


# =========================================================================== #
# Correctness invariants — call after building; cheap, run always.
# =========================================================================== #
def validate_bundle(bundle: Stage0Bundle) -> None:
    g, lab = bundle.graph, bundle.labels

    # (1) node index contiguity & map bijection
    assert len(g.index_to_id) == g.num_nodes, "index_to_id length != num_nodes"
    assert len(g.id_to_index) == g.num_nodes, "id_to_index has duplicate ids"
    assert all(g.id_to_index[g.index_to_id[i]] == i for i in
               range(min(g.num_nodes, 1000))), "id<->index not bijective (sampled)"

    # (2) drugs occupy the contiguous prefix [0, num_drugs)
    assert g.num_drugs <= g.num_nodes
    assert torch.equal(g.drug_node_indices,
                       torch.arange(g.num_drugs)), "drug indices not a prefix"
    assert len(g.drug_ids) == g.num_drugs == len(g.drug_smiles) == len(g.drug_names)

    # (3) edge tensors aligned, in-range, Long
    E = g.num_edges
    for name, t in (("edge_src", g.edge_src), ("edge_dst", g.edge_dst),
                    ("edge_rel", g.edge_rel)):
        assert t.dtype == torch.long, f"{name} must be int64"
        assert t.shape == (E,), f"{name} shape mismatch"
    if E > 0:
        assert int(g.edge_src.max()) < g.num_nodes and int(g.edge_src.min()) >= 0
        assert int(g.edge_dst.max()) < g.num_nodes and int(g.edge_dst.min()) >= 0
        assert int(g.edge_rel.max()) < g.num_relations and int(g.edge_rel.min()) >= 0

    # (4) inverse relations: distinct ids, E is even (forward+inverse paired),
    #     and num_relations == 2*num_base.
    rv = g.relation_vocab
    assert rv.num_relations == 2 * rv.num_base
    assert E % 2 == 0, "edge count must be even (forward + inverse per base edge)"
    assert rv.inverse_of(0) == rv.num_base and rv.is_inverse(rv.num_base)
    if E > 0 and rv.num_base > 0:
        # every base rel id < num_base; inverse ids in [num_base, 2*num_base)
        assert int(g.edge_rel.max()) < rv.num_relations

    # (5) label endpoints are drugs and exist in the node map
    if lab.num_positives > 0:
        assert lab.pairs.dtype == torch.long
        assert lab.pairs.shape[1] == 2
        assert int(lab.pairs.max()) < g.num_drugs, "label endpoint not a drug index"
        assert int(lab.pairs.min()) >= 0

    # (6) label width fixed at 34 and matches axis vocab
    assert lab.n_axes == N_ADE_AXES, f"axis vocab != {N_ADE_AXES}"
    assert lab.labels.shape == (lab.num_positives, N_ADE_AXES)
    assert lab.labels.dtype == torch.float32
    if lab.num_positives > 0:
        # multi-hot: every positive row has >=1 axis (no all-zero positives)
        assert int(lab.labels.sum(dim=1).min()) >= 1, "a positive has no ADE axis"

    # (7) no self-loops among label pairs (A != B); a drug interacting with itself
    #     is not a DDI.
    if lab.num_positives > 0:
        assert int((lab.pairs[:, 0] == lab.pairs[:, 1]).sum()) == 0, \
            "self-pair (A,A) in positives"

    # (8) CANONICAL pairs: every positive has pairs[:,0] < pairs[:,1] (integer index).
    #     This is the invariant every downstream filter/assert relies on.
    if lab.num_positives > 0:
        assert bool((lab.pairs[:, 0] < lab.pairs[:, 1]).all()), \
            "positives are not canonical (need col0 < col1 on integer node index)"

    # (9) derived artifacts well-formed (when present)
    if bundle.drug_axis_profile is not None:
        assert bundle.drug_axis_profile.shape == (g.num_drugs, N_ADE_AXES)
    if bundle.drug_dates is not None:
        assert bundle.drug_dates.shape == (g.num_drugs,)
    for kp in (bundle.known_pairs, bundle.known_pk_pairs):
        for (a, b) in list(kp)[:200]:        # sample-check canonicality + range
            assert 0 <= a < b < g.num_drugs, "known pair not canonical drug indices"
    assert bundle.known_pk_pairs <= bundle.known_pairs, "PK pairs must subset known"

    # (10) positives ⊆ known_pairs — LOAD-BEARING: the corrupted-negative known-rejection loop
    #      (stage1_split.NegativeSampler) relies on every positive being in known_pairs so it can
    #      never redraw the exact positive as a labeled-0 negative. In production both derive from the
    #      same DDI file (known ⊇ positives), but assert it (sample-checked) so a future divergent data
    #      path fails loudly here instead of silently emitting false negatives on true interactions.
    if lab.num_positives > 0 and bundle.known_pairs:
        for r in range(min(lab.num_positives, 500)):
            a, b = int(lab.pairs[r, 0]), int(lab.pairs[r, 1])
            assert (a, b) in bundle.known_pairs, \
                "a positive pair is absent from known_pairs (neg-sampling could redraw it as a negative)"


# =========================================================================== #
# Smoke check — runs end-to-end on a tiny real slice, CPU, offline, in seconds.
# =========================================================================== #
def _smoke() -> None:
    from .registry import autoload, build_featurizer, list_registered

    cfg = PipelineConfig.smoke_config()
    print("[smoke] config:", {k: cfg.to_dict()[k] for k in
          ("smoke", "device", "featurizer", "encoder", "decoder",
           "emb_dim", "n_layers", "support_edge_files")})

    bundle = load_stage0(cfg)
    g, lab = bundle.graph, bundle.labels
    print(f"[smoke] nodes={g.num_nodes} drugs={g.num_drugs} "
          f"edges={g.num_edges} base_rels={g.relation_vocab.num_base} "
          f"total_rels={g.num_relations}")
    print(f"[smoke] positives={lab.num_positives} axes={lab.n_axes} "
          f"label_density={float(lab.labels.mean()):.4f}")
    assert g.num_nodes > 0 and g.num_edges > 0, "empty smoke graph"
    assert lab.num_positives > 0, "no smoke positives (slice too small?)"

    # featurizer round-trip (offline, deterministic)
    autoload()
    print("[smoke] registered:", list_registered())
    feat = build_featurizer(cfg)
    features, mask = feat(g)
    assert features.shape == (g.num_nodes, cfg.emb_dim), features.shape
    assert mask.shape == (g.num_nodes,)
    print(f"[smoke] features={tuple(features.shape)} "
          f"real_feat_rows={int(mask.sum())}/{g.num_nodes} "
          f"feat_dtype={features.dtype}")

    # determinism: re-featurize, identical
    f2, _ = feat(g)
    assert torch.allclose(features, f2), "featurizer not deterministic"

    validate_bundle(bundle)
    print("[smoke] OK — stage0 invariants pass.")


if __name__ == "__main__":
    _smoke()
