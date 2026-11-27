#!/usr/bin/env python3
"""Experiment A: score a trained checkpoint under BOTH negative regimes, with de-obvious strata.

Emits the column set the manuscript table needs, one row per (model, split, seed, neg_type,
stratum):

    experiment, model, variant, split, seed, neg_type, stratum, roc_auc, pr_auc, p_at_50,
    hits_at_10, n_pos, n_neg, best_epoch, config_path, checkpoint_path

neg_type is `random_matched` for the negatives the published table used -- eval_neg_rng("test")
through sampler.sample_corrupted_matched, exactly what run_experiment.py:669 draws -- and
`degree_matched` for the file written by make_degree_matched_negatives.py. Both are scored in
ONE pass over the same checkpoint so the two rows differ only in the negatives.

ROW ALIGNMENT IS ASSERTED, NOT ASSUMED. The negatives file carries the positives it was built
against; this rebuilds the split from the checkpoint's own config and refuses to score if the
positive rows disagree. Scoring a model against another split's negatives would produce a
plausible number with no meaning, and nothing downstream would catch it.

p_at_50 is eval_suite's `ap50` (average precision at K = n_pos on the balanced 1:1 set, the
EmerGNN AP@50 convention), reported under the requested column name.
"""
from __future__ import annotations
import argparse, csv, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from ddi_pipeline.checkpoint import graph_fingerprint, label_fingerprint, load_checkpoint
from ddi_pipeline.config import PipelineConfig
from ddi_pipeline.eval_strata import STRATA_FNS
from ddi_pipeline.eval_suite import per_axis_metrics, ranking_metrics
from ddi_pipeline.propagation_kg import make_split_kgs, rel_layout
from ddi_pipeline.registry import autoload, build_decoder, build_encoder, build_featurizer
from ddi_pipeline.slices import SliceOracle
from ddi_pipeline.stage0_data import load_stage0
from ddi_pipeline.stage1_split import NegativeSampler, eval_neg_rng, make_splitter
from ddi_pipeline.stage5_train import Trainer
from ddi_pipeline.utils import make_generators
from eval_deobvious import score_pos_neg

COLS = ["experiment", "model", "variant", "split", "seed", "neg_type", "stratum",
        "roc_auc", "pr_auc", "p_at_50", "hits_at_10", "n_pos", "n_neg",
        "best_epoch", "config_path", "checkpoint_path"]


def remap_root(raw):
    old = raw.get("project_root")
    if old and str(old) != str(ROOT):
        def go(d):
            for k, v in list(d.items()):
                if isinstance(v, dict): go(v)
                elif isinstance(v, str) and v.startswith(str(old)):
                    d[k] = str(ROOT) + v[len(str(old)):]
        go(raw)
    return raw


def deobvious_strata(ctx):
    """The de-obviousness 3-way split: the strata experiment A asks for."""
    oracle = SliceOracle.from_parquet(ctx["bundle"], ctx["slice_source"], root=str(ROOT),
                                      scheme="3way")
    row_slice, mixed = oracle.row_slices(ctx["ph"], ctx["pt"], ctx["pos_y"])
    # A row whose axes fall in different slices has no single stratum; row_slices returns those
    # in `mixed` for exclusion. Folding them into a named slice would quietly mis-file them, so
    # they get their own row and the strata then account for every test row exactly once.
    mixed = np.asarray(mixed, dtype=bool)
    out = {}
    for sname in sorted(set(str(x) for x in row_slice[~mixed])):
        out[sname] = (~mixed) & np.array([str(x) == sname for x in row_slice])
    if mixed.any():
        out["mixed"] = mixed
    return out


def run(tag, results_dir, degneg, device, batch_size, experiment, variant, slice_source,
        strata_fn=None, dump_dir=None):
    """strata_fn(ctx) -> {name: bool mask over eval rows}; defaults to de-obviousness.

    PARAMETERISED RATHER THAN COPIED. A second scorer with its own split rebuild and its own
    checkpoint load would be free to drift from this one, and the first sign of the drift
    would be two different AUROCs for the same checkpoint with nothing to say which was
    right. Every stratification goes through this function."""
    run_dir = results_dir / tag
    cfg_path, ckpt_path = run_dir / "best.config.json", run_dir / "best.pt"
    for p in (cfg_path, ckpt_path):
        if not p.exists(): raise FileNotFoundError(f"{tag}: missing {p}")
    autoload()
    cfg = PipelineConfig.from_dict(remap_root(json.loads(cfg_path.read_text())))
    if device: cfg.device = device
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
    _, _, test_kg, _, _ = make_split_kgs(g, lab, split, trainer.scheme,
                                         np.random.default_rng(cfg.seed), trainer.skeleton,
                                         mechanism_only=bool(getattr(cfg.train, "mechanism_only", False)))
    test_kg = test_kg.to(trainer.device)

    idx = np.asarray(split.test_idx)
    pr = lab.pairs.numpy()[idx]
    ph, pt = pr[:, 0].astype(np.int64), pr[:, 1].astype(np.int64)
    pos_y = lab.labels.numpy()[idx].astype(np.float32)

    regimes = {}
    rng = eval_neg_rng("test")
    regimes["random_matched"] = (sampler.sample_corrupted_matched(ph, pt, rng)
                                 if getattr(sampler, "heldout_pool", None) is not None
                                 else sampler.sample_corrupted(ph, pt, rng))
    if degneg:
        z = np.load(degneg, allow_pickle=True)
        meta = json.loads(str(z["meta"]))
        if meta["split"] != cfg.split_kind or int(meta["cfg_seed"]) != int(cfg.seed):
            raise SystemExit(f"{tag}: negatives file is {meta['split']}/seed{meta['cfg_seed']}, "
                             f"checkpoint is {cfg.split_kind}/seed{cfg.seed}")
        if not (np.array_equal(z["ph"], ph) and np.array_equal(z["pt"], pt)):
            raise SystemExit(f"{tag}: negatives file positives do not match this split's test rows "
                             f"-- refusing to score misaligned pairs")
        # The regime NAME comes from the file. make_control_negatives.py writes `regime`
        # (pk_only / connectivity); make_degree_matched_negatives.py predates the field and
        # its files fall back to the name they were published under.
        regimes[str(meta.get("regime") or "degree_matched")] = (z["nh"], z["nt"])

    ctx = {"bundle": bundle, "graph": g, "labels": lab, "cfg": cfg, "split": split,
           "idx": idx, "ph": ph, "pt": pt, "pos_y": pos_y, "slice_source": slice_source,
           "node_feat": trainer.node_feat}
    strata = {"all": np.ones(len(ph), bool)}
    strata.update((strata_fn or deobvious_strata)(ctx))

    out = []
    st_names = list(strata)
    for neg_type, (nh, nt) in regimes.items():
        pos_s, neg_s = score_pos_neg(encoder, decoder, test_kg, trainer.node_feat,
                                     ph, pt, nh, nt, pos_y, batch_size)
        if dump_dir is not None:
            # PER-ROW SCORES, so a drug-level cluster bootstrap runs offline with no re-scoring.
            # ph/pt carry the drug identity the clustering needs; nh/nt and test_idx let the
            # reader REFUSE to pair two tags that were not scored on the same rows against the
            # same negatives. The strata go out as a boolean MATRIX, not a single label per row,
            # because these strata OVERLAP (`all` contains every other one) and a one-label-per-row
            # encoding would silently drop that.
            dump_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                dump_dir / f"{tag}__{neg_type}.npz",
                pos_s=np.asarray(pos_s, dtype=np.float32),
                neg_s=np.asarray(neg_s, dtype=np.float32),
                pos_y=np.asarray(pos_y, dtype=np.int8),
                ph=np.asarray(ph, dtype=np.int64), pt=np.asarray(pt, dtype=np.int64),
                nh=np.asarray(nh, dtype=np.int64), nt=np.asarray(nt, dtype=np.int64),
                test_idx=np.asarray(idx, dtype=np.int64),
                strata_names=np.array([str(x) for x in st_names]),
                strata_masks=np.stack([np.asarray(strata[k], dtype=bool) for k in st_names])
                              if st_names else np.zeros((0, len(ph)), dtype=bool),
                axis_names=np.array([str(x) for x in lab.axis_names]),
                seed=np.int64(cfg.seed), split_kind=np.array(str(cfg.split_kind)),
                neg_type=np.array(str(neg_type)), tag=np.array(str(tag)),
                slice_source=np.array(str(slice_source)),
                n_drugs=np.int64(g.num_drugs))
        for st, mask in strata.items():
            n = int(mask.sum())
            if n == 0: continue
            m = per_axis_metrics(pos_s, neg_s, pos_y, row_mask=mask)
            ov = m.get("overall", m)
            # hits@K is an AXIS ranking within each positive row and lives in
            # ranking_metrics, not per_axis_metrics; without this the requested
            # hits_at_10 column is NaN for every row.
            rk = ranking_metrics(pos_s, pos_y, row_mask=mask)
            # PipelineConfig has `encoder`, not `model`. And `encoder` alone cannot tell OURS
            # from the SumGNN baseline -- both are "sumgnn" -- so the TAG goes in `variant`,
            # which makes every row identify itself without a lookup table.
            out.append({"experiment": experiment,
                        "model": ckpt.get("encoder_name") or cfg.encoder,
                        "variant": variant or tag,
                        "split": cfg.split_kind, "seed": int(cfg.seed), "neg_type": neg_type,
                        "stratum": st,
                        "roc_auc": round(float(ov.get("auroc", float("nan"))), 6),
                        "pr_auc": round(float(ov.get("aupr", float("nan"))), 6),
                        "p_at_50": round(float(ov.get("ap50", float("nan"))), 6),
                        "hits_at_10": round(float(rk.get("hits@10", float("nan"))), 6),
                        "n_pos": n, "n_neg": n,
                        "best_epoch": (ckpt.get("epoch") if ckpt.get("epoch") is not None
                                       else (json.loads((run_dir / "summary.json").read_text())
                                             .get("train", {}).get("best_epoch")
                                             if (run_dir / "summary.json").exists() else "")),
                        "config_path": str(cfg_path), "checkpoint_path": str(ckpt_path)})
        print(f"[expA] {tag:<34}{neg_type:<16}"
              + "  ".join(f"{r['stratum']}={r['roc_auc']:.4f}" for r in out if r["neg_type"] == neg_type),
              flush=True)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--degneg", help="npz from make_degree_matched_negatives.py (one split+seed)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--experiment", default="A")
    ap.add_argument("--variant", default="",
                    help="label for the variant column; defaults to the run tag.")
    ap.add_argument("--strata", default="deobvious",
                    choices=["deobvious"] + sorted(STRATA_FNS),
                    help="which stratification to report. deobvious (default) is the "
                         "published one; mechanism is P4, chemsim is P9(a).")
    ap.add_argument("--slice-source", default="sider")
    ap.add_argument("--dump-rows", dest="dump_rows", default=None,
                    help="directory for per-row score dumps (one npz per tag x negative "
                         "regime). Needed for the drug-level cluster bootstrap that section 10 "
                         "of the technical report asks for; scripts/cluster_ci.py reads them.")
    ap.add_argument("--device", default=None)
    ap.add_argument("--batch-size", type=int, default=64)
    a = ap.parse_args(argv)
    rows = []
    for t in a.tags:
        try:
            rows += run(t, Path(a.results_dir), a.degneg, a.device, a.batch_size,
                        a.experiment, a.variant, a.slice_source,
                        strata_fn=STRATA_FNS.get(a.strata),
                        dump_dir=(Path(a.dump_rows) if a.dump_rows else None))
        except Exception as e:
            print(f"[expA] {t} FAILED: {type(e).__name__}: {e}", flush=True)
    if not rows:
        print("[expA] no rows"); return 1
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    new = not Path(a.out).exists()
    with open(a.out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        if new: w.writeheader()
        w.writerows(rows)
    print(f"[expA] {len(rows)} rows -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
