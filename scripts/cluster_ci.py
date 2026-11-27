#!/usr/bin/env python3
"""cluster_ci.py -- drug-level cluster CIs for the MAIN results, off score_expA row dumps.

Section 10 of the technical report asks for "a drug-level cluster bootstrap within each seed,
because test pairs sharing a drug are not independent", and for 95% CIs and multiplicity control
on the headline cells. We had none of the three: the published tables carry `mean +/- SE` over
seeds, and the only bootstrap in the project (deobvious_bootstrap.py) resamples the ROW and
applies to the de-obvious slice table, not to the main numbers.

WHY NOT eval_deobvious's DUMPS. They exist, they carry ph/pt, and reusing them was the first
plan. They are the wrong input twice over. (1) Their negatives are drawn from pools split on
BOTH held-out class AND SIDER coverage (eval_deobvious.py, `pools`), so their scores depend on
which SIDER build is installed -- a live question, since the server's reference predates the
2026-08-21 torsade->QTc mapping repair that ddi_pipeline/slices.py documents as current. The main
eval's negatives come from sampler.sample_corrupted_matched, which matches on held-out class only
and never touches SIDER. (2) Their row_slice is the de-obviousness partition, not the strata the
main table reports. So this reads score_expA's own dumps instead, and is SIDER-independent.

THE SAMPLING UNIT IS THE DRUG, via the vertex (pigeonhole) bootstrap -- Owen (2007); Aronow,
Samii & Assenova (2015). An ordinary one-way cluster bootstrap is not defined here because the
clusters OVERLAP: a test pair belongs to two drugs at once and cannot be partitioned into
clusters. Implementation and validation live in deobvious_bootstrap.make_resampler, which is
imported rather than copied -- a second resampler would be free to drift.

BOTH UNITS ARE REPORTED, side by side. The point of the exercise is the ratio: the row-unit
interval is the one the project has been quoting, and the drug-unit interval says what it was
understating. Reporting only the new one would hide that.

USAGE
    python scripts/score_expA.py --tags <...> --strata mechanism --degneg <npz> \
        --out /dev/null --dump-rows dumps/main_s1_seed0
    python scripts/cluster_ci.py --dump-dir dumps/main_s1_seed0 --ref <OURS_TAG> \
        [--csv results/wave0/followup_mechanism.csv] [-B 2000] [--out cluster_s1_0.json]
    python scripts/cluster_ci.py --selftest        # no data needed
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.deobvious_bootstrap import (bh, macro, make_resampler,  # noqa: E402
                                         two_sided)

# score_expA's CSV column <-> the metric name macro() takes
CSV_COL = {"auroc": "roc_auc", "aupr": "pr_auc", "ap50": "p_at_50"}
UNITS = ("row", "drug")


def load_dumps(dump_dir: Path, ref: str, only=None):
    """-> {(tag, neg_type): npz}, tags (ref first), neg_types. Fatal on an unpairable set."""
    files = sorted(dump_dir.glob("*__*.npz"))
    if not files:
        raise SystemExit(f"no *__*.npz in {dump_dir} -- run score_expA.py --dump-rows first")
    Z, tags, negs = {}, [], []
    for f in files:
        tag, neg = f.name[: -len(".npz")].rsplit("__", 1)
        if only and tag not in only:
            continue
        Z[(tag, neg)] = dict(np.load(f, allow_pickle=False))
        if tag not in tags:
            tags.append(tag)
        if neg not in negs:
            negs.append(neg)
    if ref not in tags:
        raise SystemExit(f"--ref {ref} not among the dumped tags {tags}")
    tags = [ref] + [t for t in tags if t != ref]
    # Every tag must carry every regime, or a "paired" delta would compare different problems.
    for t in tags:
        for g in negs:
            if (t, g) not in Z:
                raise SystemExit(f"{t} has no dump for regime {g!r}; the set is not rectangular")
    # PAIRING, the same two conditions deobvious_bootstrap.load_and_verify enforces: identical
    # test rows in identical order, and identical negatives within a regime.
    for g in negs:
        base = Z[(ref, g)]
        for t in tags[1:]:
            z = Z[(t, g)]
            for k in ("ph", "pt", "test_idx"):
                if not np.array_equal(z[k], base[k]):
                    raise SystemExit(
                        f"NOT PAIRED: {t}/{g} has a different `{k}` than {ref}/{g} "
                        f"(n={len(z[k])} vs {len(base[k])}, seed {int(z['seed'])} vs "
                        f"{int(base['seed'])}). Different split or seed; re-dump on one.")
            for k in ("nh", "nt"):
                if not np.array_equal(z[k], base[k]):
                    raise SystemExit(
                        f"UNFAIR COMPARISON: {t}/{g} was scored against different negatives than "
                        f"{ref}/{g} ({k} differs on {int((z[k] != base[k]).sum()):,} of "
                        f"{len(z[k]):,} rows). The corrupted negative is half of every score "
                        f"pair, so these are not comparable.")
    print(f"[verify] OK -- {len(tags)} tags x {len(negs)} regimes share "
          f"{len(Z[(ref, negs[0])]['ph']):,} test rows, identical negatives per regime")
    return Z, tags, negs


def strata_of(z) -> dict:
    names = [str(x) for x in z["strata_names"]]
    masks = np.asarray(z["strata_masks"], dtype=bool)
    return {n: masks[i] for i, n in enumerate(names)}


def self_check(Z, tags, negs, csv_path, metrics) -> None:
    """Recomputed point estimates must match score_expA's own CSV, or exit.

    The same rule deobvious_bootstrap applies to its --json: a bootstrap whose point estimate
    disagrees with the published one is measuring a different quantity, and the CI it produces
    would be attached to the wrong number. The CSV rounds to 6 decimals, so that is the tolerance.
    """
    import csv as _csv
    if not csv_path:
        print("[self-check] SKIPPED -- no --csv given; point estimates are UNVERIFIED")
        return
    want = {}
    with open(csv_path, newline="") as f:
        for r in _csv.DictReader(f):
            for met, col in CSV_COL.items():
                v = r.get(col, "")
                if v not in ("", None):
                    want[(r["variant"], r["neg_type"], r["stratum"], met)] = float(v)
    checked, worst = 0, 0.0
    for g in negs:
        for t in tags:
            z = Z[(t, g)]
            for st, mask in strata_of(z).items():
                rows = np.nonzero(mask)[0]
                if len(rows) < 8:
                    continue
                for met in metrics:
                    k = (t, g, st, met)
                    if k not in want:
                        continue
                    got = macro(z["pos_s"], z["neg_s"], z["pos_y"], rows, met)
                    if not np.isfinite(got) and not np.isfinite(want[k]):
                        continue
                    d = abs(got - want[k])
                    worst = max(worst, d)
                    checked += 1
                    if d > 2e-6:
                        raise SystemExit(
                            f"[self-check] {t}/{g}/{st}/{met}: recomputed {got:.6f} != published "
                            f"{want[k]:.6f} (|delta|={d:.2e}). The dumps and the CSV disagree; "
                            f"a CI on this would be attached to the wrong point estimate.")
    if not checked:
        print("[self-check] no overlapping cells between the dumps and the CSV -- UNVERIFIED")
    else:
        print(f"[self-check] OK -- {checked} published point estimates reproduced, "
              f"max |delta| = {worst:.2e}")


def run(a) -> dict:
    D = Path(a.dump_dir)
    Z, tags, negs = load_dumps(D, a.ref, only=(set(a.tags) if a.tags else None))
    metrics = list(a.metrics)
    self_check(Z, tags, negs, a.csv, metrics)
    base = Z[(a.ref, negs[0])]
    ph, pt = base["ph"], base["pt"]
    n_drugs = len(np.unique(np.concatenate([ph, pt])))
    out = {"dump_dir": str(D), "ref": a.ref, "n_boot": a.n_boot, "seed": a.seed,
           "n_test_drugs": int(n_drugs), "cells": []}
    print(f"[boot] {n_drugs:,} distinct drugs over the test rows; B={a.n_boot}")

    want_strata = None if a.strata == ["all-present"] else set(a.strata)
    for met in metrics:
        for g in negs:
            S = strata_of(Z[(a.ref, g)])
            for st in S:
                if want_strata is not None and st not in want_strata:
                    continue
                rows = np.nonzero(S[st])[0]
                if len(rows) < 8:
                    continue
                point = {t: macro(Z[(t, g)]["pos_s"], Z[(t, g)]["neg_s"],
                                  Z[(t, g)]["pos_y"], rows, met) for t in tags}
                res = {}
                for unit in UNITS:
                    # One rng per unit, re-seeded, so the row and drug columns are independent
                    # draws of the same size rather than one sharing the other's stream.
                    draw = make_resampler(unit, ph, pt, np.random.default_rng(a.seed))
                    b = {t: np.empty(a.n_boot) for t in tags}
                    for i in range(a.n_boot):
                        sel = draw(rows)                 # SAME sel for every tag -> paired
                        for t in tags:
                            z = Z[(t, g)]
                            b[t][i] = macro(z["pos_s"], z["neg_s"], z["pos_y"], sel, met)
                    res[unit] = b

                print(f"\n=== {met.upper()}  regime={g}  stratum={st}  rows={len(rows):,}")
                print(f"  {'tag':<34}{'point':>9}"
                      + "".join(f"{u + ' 95% CI':>22}" for u in UNITS) + f"{'infl':>7}")
                cell = []
                for t in tags:
                    cols, w = "", {}
                    for unit in UNITS:
                        lo, hi = np.percentile(res[unit][t], [2.5, 97.5])
                        w[unit] = hi - lo
                        cols += f"  [{lo:.4f},{hi:.4f}]"
                    infl = w["drug"] / w["row"] if w["row"] > 0 else float("nan")
                    print(f"  {t:<34}{point[t]:>9.4f}{cols}{infl:>7.2f}")
                    cell.append({"tag": t, "point": point[t],
                                 **{f"{u}_ci": list(np.percentile(res[u][t], [2.5, 97.5]))
                                    for u in UNITS},
                                 "inflation": infl})
                # PAIRED DELTAS against the reference, drug-clustered, BH over this cell's family.
                deltas, ps = [], []
                for t in tags[1:]:
                    d = res["drug"][a.ref] - res["drug"][t]
                    lo, hi = np.percentile(d, [2.5, 97.5])
                    pv = two_sided(d)
                    deltas.append({"tag": t, "delta": point[a.ref] - point[t],
                                   "ci": [float(lo), float(hi)], "p": float(pv)})
                    ps.append(pv)
                if ps:
                    for rec, q in zip(deltas, bh(np.array(ps))):
                        rec["q"] = float(q)
                    print(f"  {'delta (ref - tag), drug-clustered':<34}"
                          f"{'':>9}{'95% CI':>22}{'p':>12}{'q':>9}")
                    for rec in deltas:
                        print(f"  {rec['tag']:<34}{rec['delta']:>9.4f}"
                              f"  [{rec['ci'][0]:+.4f},{rec['ci'][1]:+.4f}]"
                              f"{rec['p']:>12.4f}{rec['q']:>9.4f}")
                out["cells"].append({"metric": met, "regime": g, "stratum": st,
                                     "n_rows": int(len(rows)), "tags": cell,
                                     "deltas": deltas})
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=1, default=float))
        print(f"\n[boot] -> {a.out}")
    return out


def _selftest() -> int:
    import tempfile
    rng = np.random.default_rng(5)
    N, K, ND = 500, 3, 60
    ph = (rng.integers(0, ND, N)).astype(np.int64)
    pt = ((ph + 1 + rng.integers(0, ND - 1, N)) % ND).astype(np.int64)
    pos_y = np.zeros((N, K), np.int8)
    pos_y[np.arange(N), rng.integers(0, K, N)] = 1
    eff = rng.normal(0, 1.0, ND)                       # signal carried by the DRUG
    neg_s = rng.normal(0, 0.3, (N, K))
    strata = {"all": np.ones(N, bool), "half": np.arange(N) < N // 2}
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        for tag, lift in (("OURS", 1.0), ("BASE", 0.4)):
            for g in ("random_matched", "degree_matched"):
                np.savez_compressed(
                    d / f"{tag}__{g}.npz",
                    pos_s=(neg_s + lift + (eff[ph] + eff[pt])[:, None]).astype(np.float32),
                    neg_s=neg_s.astype(np.float32), pos_y=pos_y,
                    ph=ph, pt=pt, nh=ph.copy(), nt=((pt + 7) % ND).astype(np.int64),
                    test_idx=np.arange(N),
                    strata_names=np.array(list(strata)),
                    strata_masks=np.stack([strata[k] for k in strata]),
                    axis_names=np.array([f"a{i}" for i in range(K)]),
                    seed=np.int64(1), split_kind=np.array("s1"),
                    neg_type=np.array(g), tag=np.array(tag),
                    slice_source=np.array("sider"), n_drugs=np.int64(ND))
        Z, tags, negs = load_dumps(d, "OURS")
        assert tags == ["OURS", "BASE"] and len(negs) == 2, (tags, negs)
        # A NON-RECTANGULAR SET must be refused: a tag present in one regime and absent from
        # another would otherwise contribute to one table and vanish from the next.
        np.savez_compressed(d / "BAD__random_matched.npz",
                            **dict(np.load(d / "BASE__random_matched.npz")))
        try:
            load_dumps(d, "OURS")
            raise AssertionError("a non-rectangular set was not refused")
        except SystemExit as e:
            assert "not rectangular" in str(e), e
        # DIFFERENT NEGATIVES must be refused too, and that check is only reachable once the
        # set IS rectangular -- which is why the fixture now writes BAD for both regimes.
        for g in ("random_matched", "degree_matched"):
            np.savez_compressed(d / f"BAD__{g}.npz",
                                **{**dict(np.load(d / f"BASE__{g}.npz")),
                                   "nh": ((ph + 3) % ND).astype(np.int64)})
        try:
            load_dumps(d, "OURS")
            raise AssertionError("different negatives were not refused")
        except SystemExit as e:
            assert "UNFAIR COMPARISON" in str(e), e
        # And a different ROW SET, which is the other half of "paired".
        for g in ("random_matched", "degree_matched"):
            np.savez_compressed(d / f"BAD__{g}.npz",
                                **{**dict(np.load(d / f"BASE__{g}.npz")),
                                   "test_idx": np.arange(N) + 1})
        try:
            load_dumps(d, "OURS")
            raise AssertionError("a different row set was not refused")
        except SystemExit as e:
            assert "NOT PAIRED" in str(e), e
        for g in ("random_matched", "degree_matched"):
            (d / f"BAD__{g}.npz").unlink()

        class A:
            dump_dir, ref, tags, csv = str(d), "OURS", None, None
            metrics, strata, n_boot, seed, out = ["auroc"], ["all-present"], 300, 11, None
        res = run(A())
        for c in res["cells"]:
            ours = next(x for x in c["tags"] if x["tag"] == "OURS")
            # the drug unit must be the WIDER one on drug-carried signal
            assert ours["inflation"] > 1.0, (c["stratum"], ours["inflation"])
            # and the paired delta must still find the planted OURS - BASE gap
            assert c["deltas"][0]["delta"] > 0 and c["deltas"][0]["ci"][0] > 0, c["deltas"]
    print("cluster_ci selftest OK")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--dump-dir")
    ap.add_argument("--ref", help="tag treated as OURS; deltas are ref - other")
    ap.add_argument("--tags", nargs="*", default=None, help="restrict to these tags")
    ap.add_argument("--csv", default=None,
                    help="score_expA CSV to verify the point estimates against. Omitting it "
                         "leaves them unverified and says so.")
    ap.add_argument("--metrics", nargs="+", default=["auroc", "aupr"],
                    choices=sorted(CSV_COL))
    ap.add_argument("--strata", nargs="+", default=["all-present"])
    ap.add_argument("-B", "--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261101)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.selftest:
        return _selftest()
    if not (a.dump_dir and a.ref):
        ap.error("--dump-dir and --ref are required (or --selftest)")
    run(a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
