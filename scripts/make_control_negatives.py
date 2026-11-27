#!/usr/bin/env python3
"""P3 and P8(a): evaluation negatives that remove a specific shortcut, written once to a file.

WHY A FILE AND NOT A SAMPLER CALL -- the same reason make_degree_matched_negatives.py gives.
Every model has to be scored on the IDENTICAL negatives or the comparison is between negative
draws rather than between models. This writes the pairs once, stamps what produced them, and
every scorer loads the same rows. Output format is the npz scripts/score_expA.py already reads
(ph, pt, pos_y, nh, nt, meta), and that scorer asserts the positives match the split it rebuilt,
so a file from the wrong split or seed is refused rather than silently scored.

TWO RULES.

  --rule pk_only      P3. The replacement partner has a DrugBank record with the SURVIVING
                      endpoint whose mechanism is PK_metabolism or PK_disposition. The question
                      is whether the model learned pharmacodynamics or "these two drugs interact
                      a lot": a PK-only pair is a real, recorded interaction that is not PD, so a
                      model that separates PD from "interacts" must still rank the positive
                      higher. 486,414 PK records exist and NONE of the 331,236 PD-positive pairs
                      carries one, so the two classes are disjoint by construction.

  --rule connectivity P8(a). The replacement has the SAME EDGE STATUS (carries a DRG-GEN::* edge
                      or does not) as the drug it replaces, then the same propagation-degree
                      decile. 78.1% of drugs are edgeless, so a uniformly random substitute is
                      usually edgeless and "has a PD target" alone can separate positives from
                      negatives -- the model could be reading the frame rather than the picture.
                      Experiment A matched INTERACTION degree, which is a different quantity and
                      does not touch this.

THREE THINGS THAT WOULD HAVE BEEN WRONG.

1. DIRECTION (pk_only). A PK partner must exist for the endpoint that is KEPT, and for many rows
   only one of the two endpoints has one. The coin is therefore allowed to fall back to the other
   endpoint and `n_coin_flipped` records how often. Forcing the coin would drop those rows, and
   the rows it dropped would not be a random subset -- they would be the ones whose kept endpoint
   is poorly connected, biasing the retained set toward hub drugs.

2. CLASS. The replacement keeps the seen/held-out class of the drug it replaces, exactly as
   NegativeSampler.sample_corrupted_matched does. Dropping that re-opens the audit-r7 A2 confound
   in which the NUMBER OF HELD-OUT ENDPOINTS alone separates positives from negatives.

3. COIN SHARING. Both rules draw the head/tail coin from one shared constant (COIN_SEED), so the
   two regimes corrupt the same endpoint of the same row and differ ONLY in the replacement pool.
   The existing random_matched and degree_matched regimes each use their own coin; that is a
   property of files already published, documented here rather than silently changed.

ROWS THAT CANNOT BE BUILT ARE NOT DROPPED. A row with no admissible partner under the rule falls
back to the rule's own relaxation and then, if that also fails, to a class-preserving random
draw, and every level is counted in the metadata. Dropping them would change the positive set
between regimes and make the AUROCs incomparable, which is the one thing these files exist to
prevent.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ddi_pipeline.config import PipelineConfig                              # noqa: E402
from ddi_pipeline.eval_strata import has_pd_target                          # noqa: E402
from ddi_pipeline.propagation_kg import biomed_degree                       # noqa: E402
from ddi_pipeline.registry import autoload                                  # noqa: E402
from ddi_pipeline.stage0_data import load_stage0                            # noqa: E402
from ddi_pipeline.stage1_split import make_splitter                         # noqa: E402
from ddi_pipeline.utils import make_generators                              # noqa: E402

COIN_SEED = 20261030        # shared by every rule here: same row -> same endpoint corrupted
POOL_SEED = {"pk_only": 20261031, "connectivity": 20261032}
_EMPTY = np.empty(0, dtype=np.int64)
PK_MECHANISMS = ("PK_metabolism", "PK_disposition")
DDI_LABELLED = "optimuskg/derived/ddi_labeled.parquet"


def load_cfg(path: Path) -> PipelineConfig:
    raw = json.loads(path.read_text())
    old = raw.get("project_root")
    if old and str(old) != str(ROOT):                       # a config saved on the cluster
        def remap(d):
            for k, v in list(d.items()):
                if isinstance(v, dict):
                    remap(v)
                elif isinstance(v, str) and v.startswith(str(old)):
                    d[k] = str(ROOT) + v[len(str(old)):]
        remap(raw)
    cfg = PipelineConfig.from_dict(raw)
    cfg.device = "cpu"
    cfg.train.progress = False
    return cfg


def decile_map(values: np.ndarray, pool: np.ndarray, n_bins: int) -> dict:
    """Bin `pool` by `values[pool]` into at most n_bins quantile bins.

    Degenerate pools (every value identical, which is what held-out drugs look like under any
    train-derived quantity) collapse to one bin rather than raising; the metadata reports how
    often a bin failed to narrow anything, so a vacuous constraint is visible instead of implied.
    """
    if pool.size == 0:
        return {}
    v = values[pool]
    if np.unique(v).size < 2:
        return {int(x): 0 for x in pool}
    edges = np.unique(np.quantile(v, np.linspace(0, 1, n_bins + 1)))
    b = np.clip(np.searchsorted(edges, v, side="right") - 1, 0, len(edges) - 2)
    return {int(x): int(bi) for x, bi in zip(pool, b)}


def pk_partner_index(graph) -> dict:
    """drug index -> np.array of drug indices with which it has a PK-only DrugBank record.

    Built from the labelled DrugBank table, not from the graph: drug_drug edges never enter the
    propagation graph, so the records exist nowhere else by design.
    """
    import duckdb
    pq = (ROOT / DDI_LABELLED).as_posix()
    mech = ", ".join(f"'{m}'" for m in PK_MECHANISMS)
    df = duckdb.connect().execute(
        f"SELECT src, dst FROM '{pq}' WHERE mechanism IN ({mech})").df()
    id2i = {d: i for i, d in enumerate(graph.drug_ids)}
    out: dict[int, set] = {}
    n_resolved = 0
    for s, t in zip(df["src"].astype(str), df["dst"].astype(str)):
        a, b = id2i.get(s), id2i.get(t)
        if a is None or b is None or a == b:
            continue
        n_resolved += 1
        out.setdefault(a, set()).add(b)
        out.setdefault(b, set()).add(a)
    arr = {k: np.array(sorted(v), dtype=np.int64) for k, v in out.items()}
    return arr, dict(pk_records=int(len(df)), pk_records_resolved=int(n_resolved),
                     drugs_with_pk_partner=int(len(arr)))


def build(cfg: PipelineConfig, rule: str, n_bins: int):
    bundle = load_stage0(cfg)
    g, lab = bundle.graph, bundle.labels
    g_np, _ = make_generators(cfg.seed)
    split = make_splitter(cfg).split(lab.pairs.numpy(), bundle.drug_dates, g_np)
    nd = int(g.num_drugs)
    pairs = lab.pairs.numpy()

    train_pool = np.array(sorted(int(d) for d in split.train_drugs), dtype=np.int64)
    held_pool = np.array(sorted(int(d) for d in split.heldout_drugs), dtype=np.int64)
    held = set(int(x) for x in held_pool)

    extra = {}
    if rule == "pk_only":
        pk_part, extra = pk_partner_index(g)
        # Degree for the secondary match is the TRAIN-INTERACTION degree experiment A used, so
        # "degree-matched" means the same thing in both files.
        deg = np.bincount(pairs[np.asarray(split.train_idx)].reshape(-1),
                          minlength=nd).astype(np.int64)
        deg_name = "bincount(train_pairs)  == eval_suite.propensity_baseline"
    elif rule == "connectivity":
        pk_part = None
        # Degree here is the PROPAGATION-GRAPH degree, which is the quantity the shortcut is
        # about. Using the interaction degree would re-run experiment A under a new name.
        deg = biomed_degree(g).astype(np.int64)
        deg_name = "propagation_kg.biomed_degree (stage0 biomedical degree)"
    else:
        raise ValueError(f"unknown rule {rule!r}")

    hpt = has_pd_target(g)
    bin_tr = decile_map(deg, train_pool, n_bins)
    bin_he = decile_map(deg, held_pool, n_bins)

    # PRECOMPUTED LOOKUPS, not per-row filtering. The obvious implementation tests each
    # candidate pool row by row -- `[x for x in pool if bin_of(x) == want]` -- which is a Python
    # loop over up to 13,100 drugs for each of 50,519 test rows. Everything below is an O(1)
    # dict lookup or an O(|base|) numpy mask instead.
    bin_of = np.full(nd, -1, dtype=np.int64)
    for d, b in bin_tr.items():
        bin_of[d] = b
    for d, b in bin_he.items():
        bin_of[d] = b
    in_pool = {"train": np.zeros(nd, dtype=bool), "held": np.zeros(nd, dtype=bool)}
    in_pool["train"][train_pool] = True
    in_pool["held"][held_pool] = True
    full_of = {"train": train_pool, "held": held_pool}

    # (class, edge-status, degree-bin) -> members. Only the connectivity rule reads it; the
    # pk_only rule's pool is the kept endpoint's PK partner list, which is small by nature.
    members: dict[tuple, np.ndarray] = {}
    edge_pool: dict[tuple, np.ndarray] = {}
    for tag, pool in full_of.items():
        if pool.size == 0:
            continue
        for edge in (False, True):
            sel = pool[hpt[pool] == edge]
            edge_pool[(tag, edge)] = sel
            if sel.size == 0:
                continue
            for b in np.unique(bin_of[sel]):
                members[(tag, edge, int(b))] = sel[bin_of[sel] == int(b)]

    idx = np.asarray(split.test_idx)
    ph = pairs[idx][:, 0].astype(np.int64)
    pt = pairs[idx][:, 1].astype(np.int64)
    pos_y = lab.labels.numpy()[idx].astype(np.float32)

    coin_rng = np.random.default_rng(COIN_SEED)
    pool_rng = np.random.default_rng(POOL_SEED[rule])

    # THE EXCLUSION SET IS PER RULE, and getting this wrong makes pk_only impossible.
    #
    # Every other regime excludes `bundle.known_pairs` -- any DrugBank record at all -- because a
    # recorded pair might be an unrecorded PD interaction and would be a false negative. But a
    # PK-ONLY NEGATIVE IS A KNOWN PAIR BY CONSTRUCTION: "has a PK record with the kept endpoint"
    # and "has no DrugBank record" are contradictory requirements, and applying both silently
    # rejected 100% of candidates and fell back to random draws on every row -- a file labelled
    # pk_only that contained no PK pairs at all.
    #
    # What pk_only must exclude instead is the PD POSITIVE set: the negative has to be a real
    # recorded interaction that is NOT pharmacodynamic. That is the whole design. It is safe
    # because the two classes are disjoint in the source data -- none of the PD-positive pairs
    # carries a PK record -- and the assertion below holds the data to that claim rather than
    # trusting it.
    if rule == "pk_only":
        _pp = pairs.astype(np.int64)
        exclude = set(map(tuple, np.sort(_pp, axis=1).tolist()))
        n_overlap = sum(1 for d, parts in pk_part.items()
                        for q in parts.tolist()
                        if (min(d, int(q)), max(d, int(q))) in exclude)
        if n_overlap:
            raise ValueError(
                f"{n_overlap} PK-recorded pairs are also PD positives. P3 assumes the two classes "
                f"are disjoint (measured: 0 of 331,236 PD positives carry a PK record); they are "
                f"not, so a PK-only negative could be a true PD positive and the experiment would "
                f"be scoring false negatives.")
        extra["exclusion_set"] = "PD positive pairs (a PK negative IS a known pair)"
        extra["pk_pd_overlap"] = 0
    else:
        exclude = bundle.known_pairs
        extra["exclusion_set"] = "bundle.known_pairs (any DrugBank record)"
    known = exclude
    nh = np.empty(len(ph), np.int64)
    nt = np.empty(len(ph), np.int64)
    n_strict = n_relaxed = n_random = n_flip = n_binding = 0
    narrow = []

    def admissible(cand: np.ndarray, kept: int, corrupt_head: bool):
        """First draw from `cand` that is not the other endpoint and not a known pair."""
        if cand.size == 0:
            return None
        for _ in range(256):
            r = int(pool_rng.choice(cand))
            a, b = (r, kept) if corrupt_head else (kept, r)
            if a == b:
                continue
            key = (a, b) if a < b else (b, a)
            if key in known:
                continue
            return key
        return None

    def pools_for(a0: int, b0: int, corrupt_head: bool):
        """(strict, relaxed, full) candidate arrays for corrupting this endpoint."""
        victim = a0 if corrupt_head else b0
        kept = b0 if corrupt_head else a0
        tag = "held" if victim in held else "train"
        full = full_of[tag]
        want_bin = int(bin_of[victim])
        if rule == "pk_only":
            base = pk_part.get(kept, _EMPTY)
            if base.size:
                base = base[in_pool[tag][base]]
            strict = base[bin_of[base] == want_bin] if base.size else base
            return strict, base, full
        want_edge = bool(hpt[victim])
        relaxed = edge_pool.get((tag, want_edge), _EMPTY)
        strict = members.get((tag, want_edge, want_bin), _EMPTY)
        return strict, relaxed, full

    for i in range(len(ph)):
        a0, b0 = int(ph[i]), int(pt[i])
        coin = bool(coin_rng.random() < 0.5)                # SHARED across rules by construction
        picked = None
        for j, corrupt_head in enumerate((coin, not coin)):
            strict, relaxed, full = pools_for(a0, b0, corrupt_head)
            if j == 0:
                narrow.append(relaxed.size / max(1, full.size))
                if relaxed.size < full.size:
                    n_binding += 1
            kept = b0 if corrupt_head else a0
            got = admissible(strict, kept, corrupt_head)
            level = "strict"
            if got is None:
                got = admissible(relaxed, kept, corrupt_head)
                level = "relaxed"
            if got is not None:
                picked = (got, level)
                n_flip += int(j == 1)
                break
        if picked is None:                                  # last resort: class-preserving random
            _s, _r, full = pools_for(a0, b0, coin)
            kept = b0 if coin else a0
            got = admissible(full, kept, coin)
            if got is None:
                raise RuntimeError(f"row {i}: no admissible negative under any relaxation")
            picked = (got, "random")
        key, level = picked
        n_strict += (level == "strict")
        n_relaxed += (level == "relaxed")
        n_random += (level == "random")
        nh[i], nt[i] = key

    meta = dict(regime=rule, split=cfg.split_kind, cfg_seed=int(cfg.seed),
                coin_seed=COIN_SEED, pool_seed=POOL_SEED[rule], n_bins=n_bins,
                n_rows=int(len(ph)), n_strict=int(n_strict), n_relaxed=int(n_relaxed),
                n_random_fallback=int(n_random), n_coin_flipped=int(n_flip),
                n_binding=int(n_binding),
                mean_pool_narrowing=round(float(np.mean(narrow)), 4),
                n_train_drugs=int(len(train_pool)), n_heldout_drugs=int(len(held_pool)),
                degree_def=deg_name, **extra)
    return dict(ph=ph, pt=pt, pos_y=pos_y, nh=nh, nt=nt, deg=deg), meta


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="a run's best.config.json (gives split+seed)")
    ap.add_argument("--rule", required=True, choices=sorted(POOL_SEED))
    ap.add_argument("--out", required=True)
    ap.add_argument("--bins", type=int, default=10)
    ap.add_argument("--min-bound", type=float, default=0.5,
                    help="refuse to write unless the rule bound on this fraction of rows")
    ap.add_argument("--allow-degenerate", action="store_true",
                    help="write anyway; only with a plan to report the binding subset")
    a = ap.parse_args(argv)
    autoload()
    cfg = load_cfg(Path(a.config))
    arr, meta = build(cfg, a.rule, a.bins)
    bound = (meta["n_strict"] + meta["n_relaxed"]) / max(1, meta["n_rows"])
    if bound < a.min_bound and not a.allow_degenerate:
        print(json.dumps(meta, indent=1))
        raise SystemExit(
            f"[ctrlneg:{a.rule}] REFUSING TO WRITE: the rule bound on only {100*bound:.1f}% of "
            f"rows (minimum {100*a.min_bound:.0f}%). The remaining rows fell back to a plain "
            f"class-preserving random draw, so the file would be labelled '{a.rule}' while "
            f"mostly containing random negatives, and any number computed from it would be "
            f"attributed to a control that was not applied. Pass --allow-degenerate only if you "
            f"intend to report the binding subset separately.")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **arr, meta=json.dumps(meta))
    print(json.dumps(meta, indent=1))
    n = max(1, meta["n_rows"])
    print(f"[ctrlneg:{a.rule}] -> {a.out}")
    print(f"[ctrlneg:{a.rule}] 규칙을 그대로 만족한 행: {meta['n_strict']:,}/{n:,} "
          f"({100.0 * meta['n_strict'] / n:.1f}%)")
    print(f"[ctrlneg:{a.rule}] 디사일만 완화한 행: {meta['n_relaxed']:,}  ·  "
          f"규칙을 포기하고 무작위로 뽑은 행: {meta['n_random_fallback']:,}")
    print(f"[ctrlneg:{a.rule}] 반대쪽 끝점으로 뒤집은 행: {meta['n_coin_flipped']:,} "
          f"({100.0 * meta['n_coin_flipped'] / n:.1f}%)")
    print(f"[ctrlneg:{a.rule}] 평균 풀 축소율: {meta['mean_pool_narrowing']}  (1.0 = 전혀 안 좁힘)")
    if meta["n_random_fallback"] > 0.05 * n:
        print(f"[ctrlneg:{a.rule}] 경고: 5% 넘는 행이 규칙을 만족하지 못했습니다. "
              f"이 파일로 낸 수치는 규칙이 걸린 부분집합에 대한 것이 아닙니다.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
