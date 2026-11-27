#!/usr/bin/env python3
"""Does the KG carry a held-out drug that has no SMILES? -- the direct test of mechanism-first.

A drug with no SMILES (a biologic, a mixture, a contrast agent) gets a ZERO feature row and
mask=False from the featurizer (featurizers.py:53-62). In an inductive split its own node_emb row
also never saw a labelled gradient. So for a pair whose HELD-OUT endpoint has no SMILES, a model
has only whatever the knowledge graph supplies:

  * ours      target-set features, the kNN prior pooled over SEEN neighbours by target-set
              Jaccard (baselines_subgraph.py:328 -- KG-derived, NOT chemical), and the subgraph
  * ssiddi /  nothing at all. baselines_struct.py is "KG-FREE, structure-only ... ignore
    dsnddi    OptimusKG entirely", so their input for that drug is the zero vector. They still
              emit a score; the prediction is that it is uninformative.

That makes this stratum the one place where "the KG does real work" is falsifiable, and it is
invisible in the headline table because the stratum is small.

PROTOCOL. Setup is copied from eval_deobvious.py so the split, the graph and the fingerprint
guards are identical, and the negatives are the HEADLINE ones -- eval_neg_rng("test") through
sampler.sample_corrupted_matched, the same draw run_experiment.py:669 uses. Metrics come from
eval_suite.per_axis_metrics, which already takes a row_mask, so a stratum is a mask over the
same scored arrays and NOT a second scoring pass with its own conventions.

The `all` row here will NOT exactly equal summary.json's faithful auroc. per_axis_metrics is a
macro over axes and the two differ in the low-1e-3 (measured 0.00093 on the deployed S1 tag
against final_tags). The delta is reported per tag as a diagnostic; it is not an error.

NOT CONTROLLED, and it has to be said wherever these numbers are used: drugs without SMILES are
not a random sample of drugs. They are biologics, mixtures and imaging agents, which may simply
be harder. The WITHIN-model has-vs-no contrast therefore cannot separate "SMILES mattered" from
"these drugs are harder". The BETWEEN-model contrast at the same stratum does control for it --
every model faces the identical pairs -- and that is the comparison to lead with.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from ddi_pipeline.checkpoint import (graph_fingerprint, label_fingerprint,
                                     load_checkpoint)
from ddi_pipeline.config import PipelineConfig
from ddi_pipeline.eval_suite import per_axis_metrics
from ddi_pipeline.propagation_kg import make_split_kgs, rel_layout
from ddi_pipeline.registry import autoload, build_decoder, build_encoder, build_featurizer
from ddi_pipeline.stage0_data import load_stage0
from ddi_pipeline.stage1_split import NegativeSampler, eval_neg_rng, make_splitter
from ddi_pipeline.stage5_train import Trainer
from ddi_pipeline.utils import make_generators
from eval_deobvious import score_pos_neg


def strata(ph, pt, heldout, has_smi, split_kind=None):
    """Masks over the test rows. Returns (dict of mask, diagnostics). Asserts a partition.

    `heldout` is coerced to an int array on purpose: np.isin(x, <python set>) treats the set as a
    0-d object and matches NOTHING, which a unit test caught here. It fails silently -- the
    partition assert still passes because every row lands in `no_heldout_endpoint` -- and the
    result reads as "the stratum is empty" rather than as a bug.
    """
    ph, pt = np.asarray(ph), np.asarray(pt)
    held_arr = np.fromiter((int(d) for d in heldout), dtype=np.int64,
                           count=len(heldout)) if len(heldout) else np.empty(0, np.int64)
    h_held, t_held = np.isin(ph, held_arr), np.isin(pt, held_arr)
    n_held = h_held.astype(int) + t_held.astype(int)
    # A held-out endpoint that has no SMILES is the case a co-author review asked about. An endpoint that is
    # SEEN and has no SMILES is NOT: the model had labelled gradients for it during training.
    held_nosmi = (h_held & ~has_smi[ph]) | (t_held & ~has_smi[pt])
    m = {"all": np.ones(len(ph), bool),
         "heldout_nosmiles": held_nosmi,
         "heldout_smiles": (n_held > 0) & ~held_nosmi,
         "no_heldout_endpoint": n_held == 0,
         # the pre-existing connectivity stratum, reported so the two definitions can be
         # reconciled by anyone comparing against propagation_kg.connectivity_strata_masks
         "any_endpoint_nosmiles": ~(has_smi[ph] & has_smi[pt])}
    part = m["heldout_nosmiles"].astype(int) + m["heldout_smiles"].astype(int) + m["no_heldout_endpoint"].astype(int)
    assert (part == 1).all(), f"strata do not partition the rows ({np.bincount(part)})"
    # On an inductive split EVERY test pair has at least one held-out endpoint by construction
    # (stage1_split._InductiveBase keeps only rows with n_heldout_endpoints matches). A non-zero
    # count here means the held-out set did not reach this function.
    if split_kind in ("s1", "s2"):
        assert not m["no_heldout_endpoint"].any(), (
            f"{split_kind}: {int(m['no_heldout_endpoint'].sum())} test rows have no held-out "
            f"endpoint, which is impossible for this split -- heldout_drugs did not arrive")
    return m, {"n_rows": int(len(ph)),
               "n_heldout_drugs": int(len(heldout)),
               "n_heldout_drugs_nosmiles": int(sum(1 for d in heldout if not has_smi[d])),
               "n_endpoints_held": {str(k): int(v) for k, v in
                                    zip(*np.unique(n_held, return_counts=True))}}


def run_tag(tag, results_dir, device, batch_size):
    run = results_dir / tag
    cfg_path, ckpt_path = run / "best.config.json", run / "best.pt"
    for p in (cfg_path, ckpt_path):
        if not p.exists(): raise FileNotFoundError(f"{tag}: missing {p}")
    autoload()
    cfg = PipelineConfig.from_dict(json.loads(cfg_path.read_text()))
    if device: cfg.device = device
    cfg.train.progress = False
    bundle = load_stage0(cfg)
    g, lab = bundle.graph, bundle.labels
    cfg.n_ade_axes = int(lab.n_axes)
    arp = rel_layout(g.relation_vocab.num_base)["all_rel_prop"]
    ckpt = load_checkpoint(ckpt_path)
    for name, got, want in (("graph", graph_fingerprint(g), ckpt.get("graph_fingerprint")),
                            ("label", label_fingerprint(bundle), ckpt.get("label_fingerprint"))):
        if want is not None and got != want:
            raise SystemExit(f"{tag}: {name} fingerprint mismatch -- data changed since training")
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
    pairs = lab.pairs.numpy()[idx]
    ph, pt = pairs[:, 0].astype(np.int64), pairs[:, 1].astype(np.int64)
    pos_y = lab.labels.numpy()[idx].astype(np.float32)
    rng = eval_neg_rng("test")                       # the HEADLINE draw, not a new one
    nh, nt = (sampler.sample_corrupted_matched(ph, pt, rng)
              if getattr(sampler, "heldout_pool", None) is not None
              else sampler.sample_corrupted(ph, pt, rng))
    pos_s, neg_s = score_pos_neg(encoder, decoder, test_kg, trainer.node_feat,
                                 ph, pt, nh, nt, pos_y, batch_size)

    has_smi = np.array([bool(s) for s in g.drug_smiles])
    masks, diag = strata(ph, pt, split.heldout_drugs, has_smi, cfg.split_kind)
    out = {"tag": tag, "split": cfg.split_kind, "seed": int(cfg.seed), **diag, "strata": {}}
    for nm, mask in masks.items():
        n = int(mask.sum())
        if n == 0: out["strata"][nm] = {"n_rows": 0}; continue
        met = per_axis_metrics(pos_s, neg_s, pos_y, row_mask=mask)
        ov = met.get("overall", met)
        out["strata"][nm] = {"n_rows": n,
                             **{k: float(v) for k, v in ov.items() if isinstance(v, (int, float))}}
    sj = run / "summary.json"
    if sj.exists():
        try:
            ref = (json.loads(sj.read_text()).get("faithful_test_1to1") or {}).get("auroc")
            got = out["strata"]["all"].get("auroc")
            if isinstance(ref, float) and isinstance(got, float):
                out["all_vs_summary_delta"] = round(got - ref, 6)
        except Exception: pass
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--batch-size", type=int, default=64)
    a = ap.parse_args(argv)
    rows = []
    for t in a.tags:
        try:
            r = run_tag(t, Path(a.results_dir), a.device, a.batch_size)
            s = r["strata"]
            print(f"[smiles] {t}: heldout_nosmiles n={s['heldout_nosmiles']['n_rows']} "
                  f"auroc={s['heldout_nosmiles'].get('auroc', float('nan')):.4f} | "
                  f"heldout_smiles n={s['heldout_smiles']['n_rows']} "
                  f"auroc={s['heldout_smiles'].get('auroc', float('nan')):.4f} | "
                  f"all={s['all'].get('auroc', float('nan')):.4f} "
                  f"(vs summary {r.get('all_vs_summary_delta')})", flush=True)
        except Exception as e:
            print(f"[smiles] {t} FAILED: {type(e).__name__}: {e}", flush=True)
            r = {"tag": t, "error": f"{type(e).__name__}: {e}"}
        rows.append(r)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rows, indent=1))
    print(f"[smiles] wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
