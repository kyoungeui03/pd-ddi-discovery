#!/usr/bin/env python3
"""P6: does one line of graph arithmetic beat a 3.65M-parameter model?

THE QUESTION. Our encoder's claim is that it reads a pharmacodynamic corridor between two drugs.
If a rule with no parameters and no training -- "do these two drugs hit the same gene?" -- scores
the same, the encoder has not been shown to contribute, whatever its AUROC says. This is the
cheapest experiment in the programme and the only one that can end the model contribution, so it
runs before anything is retrained (docs/P_EXPERIMENTS.md, Wave 0).

FOUR RULES, all computed on the deployed propagation graph, none fitted on labels:

  shared    |targets(A) INTERSECT targets(B)|          direct target overlap
  jaccard   Jaccard of the two target sets             overlap, size-normalised
  linked    |N<=2(A) INTERSECT N<=2(B)|                the symmetric convergence shell
  spath     -d(A,B), capped at 4, unreachable = -inf   pure proximity

`linked` is the SYMMETRIC shell d(A,g) <= 2 and d(B,g) <= 2, not the full d(A,g)+d(B,g) <= 4 set.
It is the 2+2 motif -- two flows meeting in the middle -- which is Cheng's complementary exposure
and the thing the paper actually claims. The asymmetric arms (0+4, 1+3) are mostly already
counted by `shared`, and enumerating them exactly would need 4-hop balls from every drug, which
on this graph is not a bounded computation. The restriction makes the baseline WEAKER, which is
the dangerous direction for us: a straw man we beat proves nothing. Per-drug ball sizes are
capped and the cap hits are reported so the weakening is visible rather than assumed away.

PAIR-LEVEL, AND WHY THAT IS THE HONEST COMPARISON. These rules are axis-blind: one score per
pair, the same for all 16 axes. Pooling them against the model's per-axis scores would compare
two different tasks. So the primary P6 number is PAIR-LEVEL -- "does this pair interact at all"
-- and the MODEL is scored the same way, as its maximum over the 16 axes, from the same
checkpoint, on the same rows, against the same negative file. The model's axis-level advantage is
a separate claim and is reported by P8(b), not credited here.

TIES ARE REPORTED, NOT HIDDEN. 78.1% of drugs carry no target, so `shared` and `jaccard` are 0
for most rows. Rank-based AUROC handles the ties correctly, but a rule that is constant on most
of the data has a ceiling, and a reader cannot see that from the AUROC alone. The fraction of
rows at the modal score is in the output for every rule.

    python scripts/p6_target_rule.py --tags sumgnn_s2_v2_sg3nomlp_abl --out results/p6.csv
"""
from __future__ import annotations
import argparse, csv, json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from ddi_pipeline.checkpoint import graph_fingerprint, label_fingerprint, load_checkpoint  # noqa: E402
from ddi_pipeline.config import PipelineConfig                                  # noqa: E402
from ddi_pipeline.eval_strata import (build_csr, has_pd_target, pd_target_sets,  # noqa: E402
                                      shortest_path_within)
from ddi_pipeline.propagation_kg import make_split_kgs, rel_layout             # noqa: E402
from ddi_pipeline.registry import autoload, build_decoder, build_encoder, build_featurizer  # noqa: E402
from ddi_pipeline.stage0_data import load_stage0                               # noqa: E402
from ddi_pipeline.stage1_split import NegativeSampler, eval_neg_rng, make_splitter  # noqa: E402
from ddi_pipeline.stage5_train import Trainer                                  # noqa: E402
from ddi_pipeline.utils import make_generators                                 # noqa: E402
from eval_deobvious import score_pos_neg                                       # noqa: E402

RULES = ("shared", "jaccard", "linked", "spath")
BALL_CAP = 20000            # per-drug 2-hop ball cap; hits are counted and reported
COLS = ["experiment", "model", "variant", "split", "seed", "neg_type", "stratum", "predictor",
        "roc_auc", "pr_auc", "n_pos", "n_neg", "tie_frac", "notes"]


def remap_root(raw):
    old = raw.get("project_root")
    if old and str(old) != str(ROOT):
        def go(d):
            for k, v in list(d.items()):
                if isinstance(v, dict):
                    go(v)
                elif isinstance(v, str) and v.startswith(str(old)):
                    d[k] = str(ROOT) + v[len(str(old)):]
        go(raw)
    return raw


def roc_auc(scores: np.ndarray, y: np.ndarray) -> float:
    """Rank-based AUROC with correct mid-rank handling for ties.

    -inf is a legal score here (`spath` on an unreachable pair) and ranks below every finite
    value, which is the intended meaning. np.argsort would also place it first, but computing the
    ranks explicitly keeps the tie correction honest when most rows share one value.
    """
    y = np.asarray(y).astype(bool)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    s = np.asarray(scores, dtype=np.float64)
    finite_min = np.min(s[np.isfinite(s)]) if np.isfinite(s).any() else 0.0
    s = np.where(np.isfinite(s), s, finite_min - 1.0)
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[order[j + 1]] == s[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def avg_precision(scores: np.ndarray, y: np.ndarray) -> float:
    s = np.asarray(scores, dtype=np.float64)
    s = np.where(np.isfinite(s), s, np.nanmin(s[np.isfinite(s)]) - 1.0 if np.isfinite(s).any() else 0.0)
    order = np.argsort(-s, kind="mergesort")
    yy = np.asarray(y).astype(bool)[order]
    tp = np.cumsum(yy)
    prec = tp / np.arange(1, len(yy) + 1)
    return float(prec[yy].sum() / max(1, int(yy.sum())))


def two_hop_ball(indptr, indices, v: int, cap: int):
    """N<=2(v) as a set, truncated at `cap` nodes. Returns (set, hit_cap)."""
    lvl1 = indices[indptr[v]:indptr[v + 1]]
    seen = {int(v)} | {int(x) for x in lvl1}
    if len(seen) >= cap:
        return seen, True
    for u in lvl1:
        seen.update(int(x) for x in indices[indptr[u]:indptr[u + 1]])
        if len(seen) >= cap:
            return seen, True
    return seen, False


def rule_scores(graph, ah, at, cap_hits: dict):
    """The four rules for one array of pairs."""
    tsets = pd_target_sets(graph)
    n_nodes = int(graph.num_nodes)
    indptr, indices = build_csr(graph.edge_src.cpu().numpy(),
                                graph.edge_dst.cpu().numpy(), n_nodes)
    ball_cache: dict[int, set] = {}

    def ball(v: int) -> set:
        if v not in ball_cache:
            b, hit = two_hop_ball(indptr, indices, v, BALL_CAP)
            ball_cache[v] = b
            cap_hits["n"] += int(hit)
        return ball_cache[v]

    n = len(ah)
    out = {r: np.zeros(n, dtype=np.float64) for r in RULES}
    for i in range(n):
        a, b = int(ah[i]), int(at[i])
        ta, tb = tsets[a], tsets[b]
        inter = len(ta & tb)
        union = len(ta | tb)
        out["shared"][i] = inter
        out["jaccard"][i] = inter / union if union else 0.0
        out["linked"][i] = len(ball(a) & ball(b)) if (ta or tb) else 0.0
        d = shortest_path_within(indptr, indices, a, b, 4, n_nodes)
        out["spath"][i] = -float(d) if d >= 0 else -np.inf
    return out


def run(tag, results_dir, degneg, device, batch_size, limit):
    run_dir = Path(results_dir) / tag
    cfg_path, ckpt_path = run_dir / "best.config.json", run_dir / "best.pt"
    for p in (cfg_path, ckpt_path):
        if not p.exists():
            raise FileNotFoundError(f"{tag}: missing {p}")
    autoload()
    cfg = PipelineConfig.from_dict(remap_root(json.loads(cfg_path.read_text())))
    if device:
        cfg.device = device
    cfg.train.progress = False

    bundle = load_stage0(cfg)
    g, lab = bundle.graph, bundle.labels
    cfg.n_ade_axes = int(lab.n_axes)
    arp = rel_layout(g.relation_vocab.num_base)["all_rel_prop"]
    ckpt = load_checkpoint(ckpt_path)
    for nm, got, want in (("graph", graph_fingerprint(g), ckpt.get("graph_fingerprint")),
                          ("label", label_fingerprint(bundle), ckpt.get("label_fingerprint"))):
        if want is not None and got != want:
            raise SystemExit(f"{tag}: {nm} fingerprint mismatch -- data changed since training")
    g_np, _ = make_generators(cfg.seed)
    split = make_splitter(cfg).split(lab.pairs.numpy(), bundle.drug_dates, g_np)
    sampler = NegativeSampler(cfg, bundle.known_pairs, split.train_drugs, bundle.drug_axis_profile)
    sampler.attach_heldout_pool(split.heldout_drugs)
    feat, enc = build_featurizer(cfg), build_encoder(cfg, g)
    dec = build_decoder(cfg, in_dim=enc.out_dim)
    trainer = Trainer(cfg, enc, dec, feat, bundle, all_rel_prop=arp)
    encoder, decoder = trainer.encoder, trainer.decoder
    encoder.load_state_dict(ckpt["encoder_state"]); decoder.load_state_dict(ckpt["decoder_state"])
    encoder.eval(); decoder.eval()
    _, _, test_kg, _, _ = make_split_kgs(
        g, lab, split, trainer.scheme, np.random.default_rng(cfg.seed), trainer.skeleton,
        mechanism_only=bool(getattr(cfg.train, "mechanism_only", False)))
    test_kg = test_kg.to(trainer.device)

    idx = np.asarray(split.test_idx)
    pr = lab.pairs.numpy()[idx]
    ph, pt = pr[:, 0].astype(np.int64), pr[:, 1].astype(np.int64)
    pos_y = lab.labels.numpy()[idx].astype(np.float32)

    if degneg:
        z = np.load(degneg, allow_pickle=True)
        meta = json.loads(str(z["meta"]))
        if meta["split"] != cfg.split_kind or int(meta["cfg_seed"]) != int(cfg.seed):
            raise SystemExit(f"{tag}: negatives file is {meta['split']}/seed{meta['cfg_seed']}, "
                             f"checkpoint is {cfg.split_kind}/seed{cfg.seed}")
        if not (np.array_equal(z["ph"], ph) and np.array_equal(z["pt"], pt)):
            raise SystemExit(f"{tag}: negatives file positives do not match this split's rows")
        nh, nt = z["nh"], z["nt"]
        neg_type = str(meta.get("regime") or "degree_matched")
    else:
        rng = eval_neg_rng("test")
        nh, nt = (sampler.sample_corrupted_matched(ph, pt, rng)
                  if getattr(sampler, "heldout_pool", None) is not None
                  else sampler.sample_corrupted(ph, pt, rng))
        neg_type = "random_matched"

    if limit and limit < len(ph):
        # A PREFIX, not a random subsample: the rows stay aligned with the negatives file, which
        # is validated above against the full positive array. Smoke use only.
        ph, pt, pos_y, nh, nt = ph[:limit], pt[:limit], pos_y[:limit], nh[:limit], nt[:limit]

    # ---- pair-level labels: a positive pair has at least one positive axis -------------------
    y = np.concatenate([np.ones(len(ph), bool), np.zeros(len(nh), bool)])
    ah = np.concatenate([ph, nh]); at = np.concatenate([pt, nt])

    cap_hits = {"n": 0}
    rs = rule_scores(g, ah, at, cap_hits)

    # ---- the model, scored the same way: max over the 16 axes --------------------------------
    pos_s, neg_s = score_pos_neg(encoder, decoder, test_kg, trainer.node_feat,
                                 ph, pt, nh, nt, pos_y, batch_size)
    model_pair = np.concatenate([np.asarray(pos_s).max(axis=1), np.asarray(neg_s).max(axis=1)])

    rows = []
    hpt = has_pd_target(g)
    strata = {"all": np.ones(len(y), bool),
              "mech_evaluable": hpt[ah] & hpt[at]}
    for sname, smask in strata.items():
        if not smask.any():
            continue
        for pname, sc in list(rs.items()) + [("model_max_axis", model_pair)]:
            s = np.asarray(sc)[smask]
            yy = y[smask]
            vals, cnts = np.unique(s[np.isfinite(s)], return_counts=True)
            tie = float(cnts.max() / len(s)) if len(vals) else 1.0
            rows.append(dict(
                experiment="P6", model=ckpt.get("encoder_name") or cfg.encoder, variant=tag,
                split=cfg.split_kind, seed=int(cfg.seed), neg_type=neg_type, stratum=sname,
                predictor=pname, roc_auc=round(roc_auc(s, yy), 6),
                pr_auc=round(avg_precision(s, yy), 6),
                n_pos=int(yy.sum()), n_neg=int((~yy).sum()), tie_frac=round(tie, 4),
                notes=f"ball_cap_hits={cap_hits['n']}" if pname == "linked" else ""))
        print(f"[p6] {tag} {sname:<16}"
              + "  ".join(f"{r['predictor']}={r['roc_auc']:.4f}"
                          for r in rows if r["stratum"] == sname), flush=True)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--degneg", help="npz from make_degree_matched_negatives / make_control_negatives")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0, help="score only the first N rows (smoke use)")
    a = ap.parse_args(argv)
    rows = []
    for t in a.tags:
        try:
            rows += run(t, a.results_dir, a.degneg, a.device, a.batch_size, a.limit)
        except Exception as e:
            print(f"[p6] {t} FAILED: {type(e).__name__}: {e}", flush=True)
    if not rows:
        print("[p6] no rows")
        return 1
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    new = not Path(a.out).exists()
    with open(a.out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        if new:
            w.writeheader()
        w.writerows(rows)
    print(f"[p6] {len(rows)} rows -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
