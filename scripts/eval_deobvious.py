#!/usr/bin/env python3
"""eval_deobvious.py -- per-slice AUPR/AUROC for trained runs, split by DE-OBVIOUSNESS.

WHY THIS EXISTS
---------------
Headline val/test AUPR measures "can you re-predict the labelled DDI set". That set is
dominated by pairs where BOTH drugs already cause the outcome on their own (two benzos ->
CNS depression), which is answerable by intersecting two SIDER lists and needs no GNN. A
model can therefore win the headline number while discovering nothing.

This script splits every evaluated (pair, axis) by a single-drug ADE reference and reports
the metrics separately. DEFAULT SCHEME IS 3-WAY (`--slice-scheme 3way`, specified 2026-08-15):

  emergent  both drugs covered AND neither lists the axis alone -> the combination-only
            effect this project claims to discover. List intersection CANNOT produce these.
  obvious   at least ONE covered AND at least one lists the axis alone -> the observation is
            already explained by a single agent, so it is not a discovery.
  unknown   everything else -> no evidence either way. Reported, never a discovery.

`unknown` is deliberately wider than the literal "neither endpoint covered": it also holds
the pairs with exactly one covered endpoint that is SILENT on the axis. Those are none of
the three by the letter of the specification -- not emergent (the uncovered partner was
never checked, and "nobody causes it alone" is a claim about everybody), not obvious
(nothing documents solo causation). `n_unknown_one_covered_silent` in the output counts
them so the widening is visible in the artifact rather than left to be remembered.

`--slice-scheme 4way` splits `obvious_partial` (exactly one endpoint covered) back out of
`obvious`, which is what every table before 2026-08-15 used. Its argument was that
`emergent` and `obvious` then share the both-covered condition and so differ only in the
axis -- a coverage-controlled contrast -- whereas the 3-way `obvious` mixes in less-studied
partner drugs. That trade is real and is the cost of the 3-way reading; it is recorded here
rather than argued again.

WHAT IS AND IS NOT SCHEME-INVARIANT. The emergent CLASSIFICATION is identical under both schemes
and the selftest pins that: same rows, same count (measured on s2, 160 either way, and
344+1371 obvious+partial = 1715 obvious). The emergent NUMBER is invariant only under `default`
negatives. Under `matched` it is not, and the reason is mechanical rather than deep:
slice_matched_negatives draws from ONE rng stream for all rows, so moving 1,371 rows between
slices shifts every later draw and the emergent rows receive DIFFERENT corrupted negatives.
Measured on s2, that is 8.5e-02 of macro AUROC -- large enough to be mistaken for a stale table
if the regime is not named. An earlier version of this paragraph claimed bit-identity outright;
it was true of the classification and false of the matched metric.

THE FALSIFIABLE PREDICTION -- AND ITS MEASURED OUTCOME
------------------------------------------------------
The prediction this was built to test: a structure-only model (SSI-DDI, DSN-DDI) should do
relatively BETTER on `obvious` than on `emergent`, because same-class drugs are structurally
similar and "both cause it alone" is inferable from structure, while `emergent` has no such
shortcut.

MEASURED 2026-08-15 on S1/SIDER, matched negatives, macro AUROC (obvious - emergent):

    ssiddi  +0.0115      OURS(sg3_nomlp)  +0.0141      knowddi  -0.0098
    dsnddi  +0.0087      sumgnn           +0.0117      emergnn  -0.0071

The prediction is NOT CONFIRMED. The obvious-over-emergent gap is not concentrated in the
structure-only models -- theirs (+0.0115, +0.0087) is the same size as ours (+0.0141) and
SumGNN's (+0.0117), and the two KG models that move the other way are knowddi and emergnn.
So the gap is a property of the slices, not of the encoder family.

Consequence, recorded here so it cannot quietly return to the paper: the defence "the
headline metric does not measure what we sell, which is why a baseline leads it" is DEAD and
must not be used. It is also not needed -- the emergent slice is reported directly and can be
argued on its own numbers. Those numbers are close, so quote them only with the paired CIs
from scripts/deobvious_bootstrap.py, never as bare point estimates.

NEGATIVES (the part that is easy to get wrong)
----------------------------------------------
The stock evaluator draws one axis-matched corrupted negative per positive, with no
control over which slice the CORRUPTED pair lands in. Masking rows by the POSITIVE's
slice would then compare, say, emergent positives against mostly-unknown negatives, and
a per-slice difference could come entirely from negative difficulty. So this script
resamples each negative until it falls in the SAME slice as its positive (`matched`,
the primary number) and ALSO reports the stock negatives (`default`) as a sensitivity.
If the two disagree, the slice effect is not robust and neither number should be quoted
on its own.

Slice-matched resampling preserves the seen/unseen composition of the replaced endpoint
(audit-r7 A2). Without that, "#held-out endpoints" is a zero-parameter rule that scores
macro AUROC 1.0000 on S2, and we would be measuring the split, not the model.

USAGE
-----
    python scripts/eval_deobvious.py --tags ourmodel_random_v2 ssiddi_random_v2 \
        [--results-dir results] [--out deobvious.json] [--batch-size 64] [--device cpu]

Each tag is read from <results-dir>/<tag>/best.config.json + best.pt, so the graph, the
split and the seed are exactly the ones that produced the checkpoint. The checkpoint's
graph/label fingerprints are verified against the rebuilt bundle and a mismatch is fatal.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from ddi_pipeline.checkpoint import (graph_fingerprint, label_fingerprint,  # noqa: E402
                                     load_checkpoint)
from ddi_pipeline.config import PipelineConfig  # noqa: E402
from ddi_pipeline.eval_suite import per_axis_metrics, score_pairs  # noqa: E402
from ddi_pipeline.propagation_kg import make_split_kgs, rel_layout  # noqa: E402
from ddi_pipeline.registry import (autoload, build_decoder, build_encoder,  # noqa: E402
                                   build_featurizer)
from ddi_pipeline.slices import SLICES, SliceOracle, load_sider  # noqa: E402
from ddi_pipeline.stage0_data import load_stage0  # noqa: E402
from ddi_pipeline.stage1_split import (NegativeSampler, eval_neg_rng,  # noqa: E402
                                       make_splitter)
from ddi_pipeline.stage5_train import Trainer  # noqa: E402
from ddi_pipeline.utils import make_generators  # noqa: E402

# SLICES / load_sider / SliceOracle now live in ddi_pipeline.slices so stage5_train can
# re-weight training on the SAME classification this evaluator reports on. One definition,
# one selftest -- a second copy here would let the two drift apart silently.


# --------------------------------------------------------------------------- #
# slice-matched negatives
# --------------------------------------------------------------------------- #
def slice_matched_negatives(oracle: SliceOracle, ph, pt, pos_y, row_slice, heldout,
                            known_pairs, n_drugs, rng, *, tries: int = 64):
    """Resample each row's corrupted negative until it lands in the positive's slice.

    Preserves (a) which endpoint is corrupted, (b) the seen/unseen class of the replaced
    drug, and (c) the not-a-known-pair constraint. Rows that cannot be matched inside
    `tries` draws are flagged and excluded from the matched analysis.
    """
    n = len(ph)
    nh = ph.copy()
    nt = pt.copy()
    ok = np.zeros(n, dtype=bool)
    heldout = set(int(x) for x in (heldout if heldout is not None else ()))
    all_d = np.arange(n_drugs, dtype=np.int64)
    is_held = np.zeros(n_drugs, dtype=bool)
    if heldout:
        is_held[np.fromiter(heldout, dtype=np.int64, count=len(heldout))] = True
    # Pools are pre-split on BOTH constraints the draw has to satisfy: the seen/unseen class
    # of the replaced endpoint (audit-r7 A2 composition matching) and SIDER coverage.
    # Coverage matters because it is the binding one: only 11.3% of labelled pair-axes have
    # both drugs covered, so drawing uniformly needs ~9 tries just to land a covered drug and
    # ~38 to land an emergent one -- which would blow the retry cap and silently drop most of
    # the emergent slice, i.e. bias precisely the number this script exists to produce.
    pools = {(h, c): all_d[(is_held == h) & (oracle.cov == c)] for h in (0, 1) for c in (0, 1)}
    # first true axis of the row -- the row is single-slice by construction here, so any
    # of its axes gives the same verdict
    first_ax = np.full(n, -1, dtype=np.int64)
    rr, aa = np.nonzero(pos_y > 0)
    for r, a in zip(rr, aa):
        if first_ax[r] < 0:
            first_ax[r] = a

    for r in range(n):
        want = row_slice[r]
        a0, b0, ax = int(ph[r]), int(pt[r]), int(first_ax[r])
        if ax < 0:
            continue
        for _ in range(tries):
            corrupt_head = bool(rng.integers(2))
            victim, keep = (a0, b0) if corrupt_head else (b0, a0)
            # Which coverage class must the replacement have for the pair to land in `want`?
            #   emergent / obvious -> both endpoints covered, so the replacement must be.
            #   unknown -> at least one endpoint uncovered; if the KEPT one already is, the
            #              replacement is unconstrained, otherwise it must be uncovered.
            #   obvious_partial -> NOT both covered AND somebody documents the axis. Exactly one
            #              endpoint is covered in the positive, and (since `alone` fired) it is
            #              the documented one. So if we KEPT the covered endpoint the replacement
            #              must be UNCOVERED -- a covered replacement would make the pair
            #              both-covered, i.e. obvious, and never match. If we kept the uncovered
            #              endpoint the replacement must be COVERED, and the classify() check
            #              below additionally enforces that it lists the axis.
            #              Without this branch the generic `need_cov = 1` wastes half the draws
            #              on a combination that cannot match.
            if want == "unknown":
                need_cov = None if not oracle.cov[keep] else 0
            elif want == "obvious_partial":
                need_cov = 0 if oracle.cov[keep] else 1
            elif want == "obvious" and getattr(oracle, "scheme", "4way") == "3way":
                #   3-way obvious -> at least ONE endpoint covered and at least one lists the axis.
                #              If the kept endpoint is already covered the replacement is
                #              unconstrained on coverage (the classify() check below still has to
                #              see the axis documented by somebody); if it is not, the replacement
                #              must supply the coverage. The 4-way branch's blanket need_cov = 1
                #              would throw away every legal draw of the first kind.
                need_cov = None if oracle.cov[keep] else 1
            else:
                need_cov = 1
            if need_cov is None:
                pool = np.concatenate([pools[(int(is_held[victim]), 0)],
                                       pools[(int(is_held[victim]), 1)]])
            else:
                pool = pools[(int(is_held[victim]), need_cov)]
            if pool.size == 0:
                break
            c = int(pool[rng.integers(pool.size)])
            cand_h, cand_t = (c, b0) if corrupt_head else (a0, c)
            if cand_h == cand_t:
                continue
            key = (min(cand_h, cand_t), max(cand_h, cand_t))
            if key in known_pairs:
                continue
            got = oracle.classify(np.array([cand_h]), np.array([cand_t]),
                                  np.array([ax]))[0]
            if got == want:
                nh[r], nt[r] = cand_h, cand_t
                ok[r] = True
                break
    return nh, nt, ok


# --------------------------------------------------------------------------- #
# scoring (mirrors eval_split's interleaving + axis-conditioned handling)
# --------------------------------------------------------------------------- #
def score_pos_neg(encoder, decoder, kg, node_feat, ph, pt, nh, nt, pos_y, batch_size):
    """Score positives and their paired negatives in ONE INTERLEAVED pass.

    audit-r7 A4: a batch-union subgraph encoder gives a pair a receptive field that
    depends on which other pairs share its batch, so scoring the two arrays separately
    puts positives and negatives under different truncation regimes -- and the effect
    hits only the union-subgraph model, i.e. exactly the 1:1 comparison being reported.
    """
    if bool(getattr(encoder, "axis_conditioned", False)):
        rr, aa = np.nonzero(pos_y > 0)
        m = len(rr)
        ih = np.empty(2 * m, dtype=np.int64)
        it = np.empty(2 * m, dtype=np.int64)
        ih[0::2], ih[1::2] = ph[rr], nh[rr]
        it[0::2], it[1::2] = pt[rr], nt[rr]
        iax = np.repeat(aa, 2)
        flat = score_pairs(encoder, decoder, kg, node_feat, ih, it, batch_size, axes=iax)
        pos_s = np.full(pos_y.shape, np.nan)
        neg_s = np.full(pos_y.shape, np.nan)
        pos_s[rr, aa] = flat[0::2]
        neg_s[rr, aa] = flat[1::2]
        return pos_s, neg_s
    ih = np.empty(2 * len(ph), dtype=np.int64)
    it = np.empty(2 * len(ph), dtype=np.int64)
    ih[0::2], ih[1::2] = ph, nh
    it[0::2], it[1::2] = pt, nt
    alls = score_pairs(encoder, decoder, kg, node_feat, ih, it, batch_size)
    return alls[0::2], alls[1::2]


# --------------------------------------------------------------------------- #
def evaluate_tag(tag: str, results_dir: Path, sider_path: Path, *,
                 batch_size: int, device: str | None, tries: int,
                 scheme: str = "3way", dump_dir: Path | None = None) -> dict:
    run = results_dir / tag
    cfg_path, ckpt_path = run / "best.config.json", run / "best.pt"
    for p in (cfg_path, ckpt_path):
        if not p.exists():
            raise FileNotFoundError(f"{tag}: missing {p}")

    autoload()
    cfg = PipelineConfig.from_dict(json.loads(cfg_path.read_text()))
    if device:
        cfg.device = device
    cfg.train.progress = False

    bundle = load_stage0(cfg)
    g, lab = bundle.graph, bundle.labels
    cfg.n_ade_axes = int(lab.n_axes)
    arp = rel_layout(g.relation_vocab.num_base)["all_rel_prop"]

    ckpt = load_checkpoint(ckpt_path)
    # A checkpoint trained on a DIFFERENT graph would silently produce numbers that look
    # fine and mean nothing. Refuse rather than report.
    for name, got, want in (("graph", graph_fingerprint(g), ckpt.get("graph_fingerprint")),
                            ("label", label_fingerprint(bundle), ckpt.get("label_fingerprint"))):
        if want is not None and got != want:
            raise SystemExit(f"{tag}: {name} fingerprint mismatch "
                             f"(rebuilt {got} != checkpoint {want}). The data changed since "
                             f"training; re-train or check out the matching revision.")

    g_np, _ = make_generators(cfg.seed)
    split = make_splitter(cfg).split(lab.pairs.numpy(), bundle.drug_dates, g_np)
    sampler = NegativeSampler(cfg, bundle.known_pairs, split.train_drugs,
                              bundle.drug_axis_profile)
    sampler.attach_heldout_pool(split.heldout_drugs)

    feat = build_featurizer(cfg)
    enc = build_encoder(cfg, g)
    dec = build_decoder(cfg, in_dim=enc.out_dim)
    trainer = Trainer(cfg, enc, dec, feat, bundle, all_rel_prop=arp)
    encoder, decoder = trainer.encoder, trainer.decoder   # FusedEncoder when --transformer
    encoder.load_state_dict(ckpt["encoder_state"])
    decoder.load_state_dict(ckpt["decoder_state"])
    encoder.eval()
    decoder.eval()

    _, _, test_kg, _, _ = make_split_kgs(
        g, lab, split, trainer.scheme, np.random.default_rng(cfg.seed), trainer.skeleton,
        mechanism_only=bool(getattr(cfg.train, "mechanism_only", False)))
    test_kg = test_kg.to(trainer.device)

    idx = np.asarray(split.test_idx)
    pairs = lab.pairs.numpy()[idx]
    ph, pt = pairs[:, 0].astype(np.int64), pairs[:, 1].astype(np.int64)
    pos_y = lab.labels.numpy()[idx].astype(np.float32)

    # sider_path is either one of the source NAMES (sider|onsides|both) or an explicit parquet
    # path. from_parquet dispatches on that, and both schemas parse correctly now -- the OnSIDES
    # parquet stores `axes` as a pipe-delimited STRING while SIDER stores a list, and the old
    # loader silently turned the OnSIDES string into a set of single characters.
    oracle = SliceOracle.from_parquet(bundle, str(sider_path), scheme=scheme)
    row_slice, mixed = oracle.row_slices(ph, pt, pos_y)
    # Under 3way, `unknown` is wider than the literal "neither endpoint covered": it also absorbs
    # the pairs with exactly one covered endpoint that is silent on the axis. Counted per run so
    # that widening is a number in the artifact, not a footnote someone has to remember.
    n_unassigned = 0
    if oracle.scheme == "3way":
        rr, aa = np.nonzero(pos_y > 0)
        if len(rr):
            u = oracle.unassigned_one_covered(ph[rr], pt[rr], aa)
            n_unassigned = int(len(np.unique(rr[u])))

    out = {"tag": tag, "split": cfg.split_kind, "n_test_rows": int(len(idx)),
           # STAMPED so two runs scored under different references cannot be merged into one table:
           # the slice definition itself changes, not just the numbers.
           "slice_source": str(sider_path),
           "n_covered_drugs": int(oracle.cov.sum()),
           # The slice table is only as good as the reference's axis vocabulary lining up with
           # ours. n_solo_cells == 0 (or a big unmapped list) means solo causation was silently
           # invisible and every both-covered pair got promoted to `emergent` -- a failure that
           # produces a beautiful table and no error. Recorded per run so the artifact carries
           # the evidence instead of requiring the reader to trust that it was checked.
           "n_solo_cells": int(getattr(oracle, "n_solo_cells", -1)),
           "n_reference_axes": len(getattr(oracle, "reference_axes", [])),
           "unmapped_reference_axes": list(getattr(oracle, "unmapped_axes", [])),
           "n_excluded_mixed_or_empty": int(mixed.sum()),
           "slice_scheme": oracle.scheme,
           "n_unknown_one_covered_silent": n_unassigned,
           "slice_counts": {s: int(((row_slice == s) & ~mixed).sum()) for s in oracle.slices},
           "regimes": {}}

    # -- default negatives: exactly what the headline evaluator uses -------------------
    rng = eval_neg_rng("test")
    if getattr(sampler, "heldout_pool", None) is not None:
        dnh, dnt = sampler.sample_corrupted_matched(ph, pt, rng)
    else:
        dnh, dnt = sampler.sample_corrupted(ph, pt, rng)
    # -- slice-matched negatives: the primary number ----------------------------------
    mnh, mnt, mok = slice_matched_negatives(
        oracle, ph, pt, pos_y, row_slice, split.heldout_drugs, bundle.known_pairs,
        int(g.num_drugs), np.random.default_rng(cfg.seed + 977), tries=tries)
    out["n_unmatched_negative"] = int((~mok & ~mixed).sum())

    for regime, (nh, nt, extra_ok) in {
            "matched": (mnh, mnt, mok),
            "default": (dnh, dnt, np.ones(len(ph), dtype=bool))}.items():
        pos_s, neg_s = score_pos_neg(encoder, decoder, test_kg, trainer.node_feat,
                                     ph, pt, nh, nt, pos_y, batch_size)
        if dump_dir is not None:
            # Per-ROW scores so a PAIRED bootstrap across tags runs offline with no GPU re-scoring.
            # ph/pt/test_idx are stamped so the loader can REFUSE to pair two tags whose test rows
            # are not the identical set in the identical order -- an unpaired "paired" bootstrap
            # would silently understate the variance and manufacture significance.
            # extra_ok is stamped per regime because matched DROPS unmatchable rows and default
            # does not, so the two regimes are NOT scored on the same rows unless intersected.
            dump_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                dump_dir / f"{tag}__{regime}.npz",
                pos_s=np.asarray(pos_s, dtype=np.float32),
                neg_s=np.asarray(neg_s, dtype=np.float32),
                pos_y=np.asarray(pos_y, dtype=np.int8),
                row_slice=np.array([str(x) for x in row_slice]),
                mixed=np.asarray(mixed, dtype=bool),
                extra_ok=np.asarray(extra_ok, dtype=bool),
                ph=ph, pt=pt,
                # nh/nt ARE THE POINT OF THE FAIRNESS CHECK, and they were missing. The corrupted
                # negative is half of every score pair, so two models scored against different
                # negatives are not comparable at all; deobvious_bootstrap.load_and_verify compares
                # these across tags and refuses to proceed if they differ. It shipped requiring
                # fields this writer never wrote, and the bootstrap selftest passed anyway because
                # it builds its own fixture with _mkdump -- it validated the fixture, not the
                # contract between the two files. Job 11085947 died on exactly that.
                nh=np.asarray(nh, dtype=np.int64), nt=np.asarray(nt, dtype=np.int64),
                test_idx=np.asarray(idx, dtype=np.int64),
                seed=np.int64(cfg.seed),
                axis_names=np.array([str(a) for a in lab.axis_names]),
                slice_source=np.array(str(sider_path)),
                split_kind=np.array(str(cfg.split_kind)))
        res = {}
        for s in oracle.slices:
            mask = (row_slice == s) & ~mixed & extra_ok
            if not mask.any():
                res[s] = {"n": 0, "auroc": float("nan"), "aupr": float("nan")}
                continue
            m = per_axis_metrics(pos_s, neg_s, pos_y, row_mask=mask)
            m.pop("per_axis", None)
            m["n"] = int(mask.sum())
            res[s] = m
        allm = per_axis_metrics(pos_s, neg_s, pos_y, row_mask=(~mixed & extra_ok))
        allm.pop("per_axis", None)
        allm["n"] = int((~mixed & extra_ok).sum())
        res["ALL"] = allm
        out["regimes"][regime] = res
    return out


def _fmt(v) -> str:
    return "  n/a  " if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.4f}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--sider", "--slice-source", dest="sider", default="sider",
                    help="single-drug ADE reference: 'sider' (1,047 covered drugs, default) | "
                         "'onsides' (1,930) | 'both' (union, 2,143 -- a pair is emergent only if "
                         "NEITHER reference documents solo causation), or an explicit parquet path. "
                         "MUST match the --slice-source a slice-weighted checkpoint trained under, "
                         "and is recorded in the output json so mismatched tables cannot be merged.")
    ap.add_argument("--out", default=None)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default=None)
    ap.add_argument("--slice-scheme", choices=("3way", "4way"), default="3way",
                    help="3way (default, the 2026-08-15 specification): emergent = both covered & "
                         "neither lists the axis; obvious = >=1 covered & >=1 lists it; unknown = "
                         "the rest. 4way additionally splits `obvious_partial` (exactly one "
                         "endpoint covered) out of `obvious`, which keeps emergent-vs-obvious a "
                         "coverage-controlled contrast; use it to reproduce the pre-08-15 tables. "
                         "`emergent` is identical under both -- only the other slices are re-cut.")
    ap.add_argument("--dump-scores", default=None,
                    help="directory for per-row score arrays (<tag>__<regime>.npz), consumed by "
                         "scripts/deobvious_bootstrap.py. Costs nothing extra on the GPU pass.")
    ap.add_argument("--tries", type=int, default=64,
                    help="resampling attempts per slice-matched negative")
    a = ap.parse_args(argv)

    rows = []
    for tag in a.tags:
        print(f"[deobv] {tag} ...", flush=True)
        try:
            rows.append(evaluate_tag(tag, Path(a.results_dir), Path(a.sider),
                                     batch_size=a.batch_size, device=a.device,
                                     tries=a.tries, scheme=a.slice_scheme,
                                     dump_dir=Path(a.dump_scores) if a.dump_scores else None))
        except Exception as e:                       # keep going; report per-tag
            print(f"[deobv] {tag} FAILED: {type(e).__name__}: {e}", flush=True)
            rows.append({"tag": tag, "error": f"{type(e).__name__}: {e}"})

    for regime in ("matched", "default"):
        print(f"\n=== negatives = {regime}"
              + ("   (PRIMARY: negative drawn from the same slice)" if regime == "matched"
                 else "   (sensitivity: stock corrupted negative, slice uncontrolled)"))
        # Driven by what the run actually produced, so a 3way table cannot print an empty
        # obvious_partial column and a 4way one cannot silently hide it.
        cols = tuple(dict.fromkeys(
            [s for r in rows if "error" not in r for s in r["regimes"][regime]]))
        print(f"{'tag':<24}{'split':<8}" + "".join(f"{s:>22}" for s in cols))
        print(f"{'':<32}" + "".join(f"{'AUPR / AUROC (n)':>22}" for _ in cols))
        print("-" * (32 + 22 * len(cols)))
        for r in rows:
            if "error" in r:
                print(f"{r['tag']:<24}{'-':<8}  {r['error'][:80]}")
                continue
            cells = ""
            for s in cols:
                m = r["regimes"][regime][s]
                cells += f"{_fmt(m.get('aupr'))}/{_fmt(m.get('auroc'))} ({m['n']:,})".rjust(22)
            print(f"{r['tag']:<24}{r['split']:<8}{cells}")

    for r in rows:
        if "error" not in r:
            print(f"\n[deobv] {r['tag']}: rows={r['n_test_rows']:,} "
                  f"excluded(mixed/empty)={r['n_excluded_mixed_or_empty']:,} "
                  f"unmatched_negative={r['n_unmatched_negative']:,} "
                  f"slices={r['slice_counts']}")

    if a.out:
        Path(a.out).write_text(json.dumps(rows, indent=1, default=str))
        print(f"\n[deobv] wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
