"""
stage1_split.py — DATA SPLIT + NEGATIVE SAMPLING (the leakage-critical stage).

Splits (over the positive (pair,multihot) set, indices into LabelSet.pairs):
  - random   : transductive shuffle (sanity only; drugs may appear across splits).
  - s1       : inductive, test/val pairs touch EXACTLY ONE held-out (emerging) drug.
  - s2       : inductive, test/val pairs touch TWO held-out drugs (hardest).
  - temporal : train = pairs approved <= cutoff, test = later (novelty proof). Falls
               back to s1 (meta['temporal_stub']=True) when date coverage is too low.

Leakage rules enforced by _check_invariants (raise LeakageError):
  - train pairs never touch a held-out drug (inductive);
  - the support graph used for TRAINING removes held-out drugs' edges (done in stage5
    via SupportGraph.subgraph_without_drugs); restored at eval.

Negatives are PU + PER-AXIS:
  - unobserved pairs are UNLABELED (not negative). We sample candidate negatives from
    SEEN (train) drugs, never a known drug_drug pair.
  - for a negative pair, only axes where NEITHER drug carries the axis (per the
    per-drug profile) are supervised as confident 0; axes either drug carries are left
    UNKNOWN (label_mask=0) — they could be a real undocumented interaction.
  - hard negatives are mechanism-anchored: the two drugs share NO profile axis at all.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch

from .graph_types import QueryBatch


class LeakageError(RuntimeError):
    pass


# =========================================================================== #
# Splits
# =========================================================================== #
@dataclass(frozen=True)
class Split:
    train_idx: np.ndarray          # row indices into LabelSet.pairs
    val_idx: np.ndarray
    test_idx: np.ndarray
    train_drugs: frozenset         # drug indices usable for negative sampling
    heldout_drugs: frozenset
    kind: str
    meta: dict = field(default_factory=dict)


def _drugs_in(pairs: np.ndarray, rows: np.ndarray) -> set:
    if len(rows) == 0:
        return set()
    sub = pairs[rows]
    return set(int(x) for x in np.unique(sub))


class Splitter(ABC):
    def __init__(self, config):
        self.config = config

    @abstractmethod
    def split(self, pairs: np.ndarray, drug_dates: Optional[np.ndarray],
              rng: np.random.Generator) -> Split:
        ...

    def _check(self, split: Split, pairs: np.ndarray) -> None:
        # indices disjoint + complete
        all_idx = np.concatenate([split.train_idx, split.val_idx, split.test_idx])
        assert len(set(all_idx.tolist())) == len(all_idx), "overlapping split indices"
        # inductive leakage: train pairs must not touch held-out drugs
        if split.heldout_drugs:
            tr = pairs[split.train_idx] if len(split.train_idx) else np.zeros((0, 2), int)
            held = split.heldout_drugs
            bad = sum(1 for a, b in tr if int(a) in held or int(b) in held)
            if bad:
                raise LeakageError(f"{bad} train pairs touch held-out drugs ({split.kind})")
            # train_drugs and heldout_drugs disjoint
            if split.train_drugs & split.heldout_drugs:
                raise LeakageError("train_drugs overlap heldout_drugs")


class RandomSplitter(Splitter):
    def split(self, pairs, drug_dates, rng):
        P = len(pairs)
        idx = rng.permutation(P)
        n_test = int(P * self.config.test_frac)
        n_val = int(P * self.config.val_frac)
        test_idx = idx[:n_test]
        val_idx = idx[n_test:n_test + n_val]
        train_idx = idx[n_test + n_val:]
        # transductive: ALL drugs are 'seen', so the negative-sampling pool must include every drug in
        # the pair set (not just those appearing in a TRAIN pair) -- otherwise a drug that lands only in
        # val/test pairs is excluded from negatives, biasing coverage away from low-degree drugs.
        # (Inductive s1/s2/temporal keep the train-only train_drugs.)
        all_drugs = frozenset(int(x) for x in np.unique(np.asarray(pairs)))
        s = Split(train_idx, val_idx, test_idx, all_drugs, frozenset(), "random", {})
        self._check(s, pairs)
        return s


class AllTrainSplitter(Splitter):
    """train-on-all (DEPLOYMENT/DISCOVERY fit): every known positive pair informs the model.

    There is NO held-out TEST set — this fit exists to build the best candidate generator,
    not to report generalization (that is what the s1/s2/random report runs are for). A tiny
    seeded fold (config.all_monitor_frac, default 5%) is held out ONLY to drive early-stop and
    best.pt selection; without any val signal the stopping epoch would be a blind guess and the
    served model could overfit -> worse candidates. Transductive negative pool = all drugs.
    """
    kind = "all"

    def split(self, pairs, drug_dates, rng):
        P = len(pairs)
        idx = rng.permutation(P)
        n_mon = int(P * float(getattr(self.config, "all_monitor_frac", 0.05)))
        n_mon = min(max(n_mon, 1 if P > 1 else 0), P - 1) if P > 1 else 0   # keep >=1 train
        val_idx = idx[:n_mon]
        train_idx = idx[n_mon:]
        test_idx = np.zeros(0, dtype=idx.dtype)          # no held-out TEST
        # transductive: all drugs are 'seen' -> negative pool spans every drug (see RandomSplitter).
        all_drugs = frozenset(int(x) for x in np.unique(np.asarray(pairs)))
        s = Split(train_idx, val_idx, test_idx, all_drugs, frozenset(), "all",
                  {"train_on_all": True, "monitor_frac": float(getattr(self.config, "all_monitor_frac", 0.05)),
                   "n_monitor": int(n_mon)})
        self._check(s, pairs)
        return s


class _InductiveBase(Splitter):
    n_heldout_endpoints = 1   # 1 => S1, 2 => S2

    def split(self, pairs, drug_dates, rng):
        P = len(pairs)
        all_drugs = np.unique(pairs)
        n_held = max(1, int(len(all_drugs) * (self.config.val_frac + self.config.test_frac)))
        held = set(int(x) for x in rng.choice(all_drugs, size=min(n_held, len(all_drugs)),
                                              replace=False))
        in_held = np.array([(int(a) in held) + (int(b) in held) for a, b in pairs])
        train_idx = np.where(in_held == 0)[0]
        eval_pool = np.where(in_held == self.n_heldout_endpoints)[0]
        rng.shuffle(eval_pool)
        half = len(eval_pool) // 2
        val_idx = eval_pool[:half]
        test_idx = eval_pool[half:]
        s = Split(train_idx, val_idx, test_idx,
                  frozenset(_drugs_in(pairs, train_idx)), frozenset(held),
                  self.kind, {"n_heldout_drugs": len(held)})
        self._check(s, pairs)
        return s


class InductiveS1Splitter(_InductiveBase):
    kind = "s1"
    n_heldout_endpoints = 1


class InductiveS2Splitter(_InductiveBase):
    kind = "s2"
    n_heldout_endpoints = 2


class TemporalSplitter(Splitter):
    kind = "temporal"

    def split(self, pairs, drug_dates, rng):
        cfg = self.config
        if drug_dates is None:
            return _fallback_s1(cfg, pairs, rng, reason="no drug_dates")
        has = drug_dates >= 0
        # pair date = max of the two endpoint approval years (both must be known)
        both_known = np.array([has[int(a)] and has[int(b)] for a, b in pairs])
        coverage = float(both_known.mean()) if len(pairs) else 0.0
        if coverage < cfg.train.temporal_min_coverage:
            return _fallback_s1(cfg, pairs, rng,
                                reason=f"date coverage {coverage:.2f} < "
                                       f"{cfg.train.temporal_min_coverage}")
        pdate = np.array([max(int(drug_dates[int(a)]), int(drug_dates[int(b)]))
                          if both_known[i] else 10**9
                          for i, (a, b) in enumerate(pairs)])
        cutoff = cfg.train.temporal_cutoff
        train_idx = np.where((pdate <= cutoff) & both_known)[0]
        later = np.where((pdate > cutoff) & both_known)[0]
        rng.shuffle(later)
        half = len(later) // 2
        val_idx, test_idx = later[:half], later[half:]
        s = Split(train_idx, val_idx, test_idx,
                  frozenset(_drugs_in(pairs, train_idx)), frozenset(),
                  "temporal", {"coverage": coverage, "cutoff": cutoff})
        # temporal has no held-out drug set -> base check passes trivially
        self._check(s, pairs)
        return s


def _fallback_s1(cfg, pairs, rng, reason: str) -> Split:
    s = InductiveS1Splitter(cfg).split(pairs, None, rng)
    return Split(s.train_idx, s.val_idx, s.test_idx, s.train_drugs, s.heldout_drugs,
                 "temporal", {"temporal_stub": True, "reason": reason})


_SPLITTERS = {"random": RandomSplitter, "s1": InductiveS1Splitter,
              "s2": InductiveS2Splitter, "temporal": TemporalSplitter,
              "all": AllTrainSplitter}


def make_splitter(config) -> Splitter:
    return _SPLITTERS[config.split_kind](config)


# =========================================================================== #
# GATE-0 negative control: destroy the supervision, keep the shape
# =========================================================================== #
_KEY = 1 << 32       # pair -> scalar key; drug indices are far below 2**32


def apply_shuffle_label_control(labels, split: Split, mode: str, seed: int) -> dict:
    """Destroy TRAIN+VAL supervision IN PLACE on `labels`; leave test rows untouched.

    Returns a provenance dict for summary.json. Must be called AFTER the split exists and
    BEFORE the NegativeSampler, the KGs or the checkpoint fingerprint are built, so that
    everything downstream derives from the destroyed labels and a resumed run reproduces
    them (hence a FIXED seed, never the run rng).

    "axis"  permutes the rows of the axis matrix among the affected rows. The multiset of
            label vectors is preserved exactly, so only pair->axis dies. This is the null for
            the within-row axis statistic, NOT for macro AUROC (see config.shuffle_labels).
    "pair"  re-draws each affected row's endpoints from the drugs ALREADY PRESENT in that
            row's own partition, carrying its label vector along. Pair-level DDI-ness becomes
            unlearnable, which is the null for macro AUROC. Drawing within the partition is
            what keeps every partition's drug set -- and therefore _check's inductive leakage
            guard -- bit-identical to the real split.
    """
    if mode in (None, "", "off"):
        return {"mode": "off"}
    if mode not in ("axis", "pair", "both"):
        raise ValueError(f"shuffle_labels must be off|axis|pair|both, got {mode!r}")

    rng = np.random.default_rng(int(seed))
    pairs = labels.pairs.numpy()
    Y = labels.labels.numpy()
    info = {"mode": mode, "seed": int(seed), "partitions": {}}
    # Order-insensitive keys for the test pairs, taken while `pairs` is still untouched.
    _t = pairs[np.asarray(split.test_idx)] if np.asarray(split.test_idx).size else np.zeros((0, 2), np.int64)
    test_keys = np.unique(np.minimum(_t[:, 0], _t[:, 1]).astype(np.int64) * _KEY
                          + np.maximum(_t[:, 0], _t[:, 1]))

    # Each partition is destroyed independently so no row ever moves between train and val.
    for name, rows in (("train", split.train_idx), ("val", split.val_idx)):
        rows = np.asarray(rows)
        if rows.size == 0:
            info["partitions"][name] = {"n": 0}
            continue
        rec = {"n": int(rows.size)}

        if mode in ("pair", "both"):
            pool = np.fromiter(sorted(_drugs_in(pairs, rows)), dtype=np.int64)
            if pool.size < 2:
                raise ValueError(f"{name}: {pool.size} drugs in partition; cannot redraw pairs")
            # REJECT TWO KINDS OF DRAW, not one.
            #  - a self-pair (d,d), which the splitter can never produce and would read as a
            #    distinct artifact rather than as a random pair;
            #  - a draw that lands on a TEST pair. On s1/s2 that is impossible (the train pool
            #    excludes held-out drugs, and every test pair touches one), but on the
            #    transductive `random` split every drug is in every partition, so an unguarded
            #    redraw would quietly put real test positives into the training set -- leakage
            #    introduced BY the leakage control.
            h = rng.choice(pool, size=rows.size, replace=True)
            t = rng.choice(pool, size=rows.size, replace=True)
            def _bad(h, t):
                key = np.minimum(h, t).astype(np.int64) * _KEY + np.maximum(h, t)
                return (h == t) | np.isin(key, test_keys)
            bad = _bad(h, t)
            redraws = 0
            for _ in range(64):
                if not bad.any():
                    break
                n = int(bad.sum()); redraws += n
                h[bad] = rng.choice(pool, size=n, replace=True)
                t[bad] = rng.choice(pool, size=n, replace=True)
                bad = _bad(h, t)
            if bad.any():
                raise ValueError(f"{name}: {int(bad.sum())} rows could not be redrawn clear of "
                                 f"self-pairs and test pairs in 64 attempts")
            pairs[rows, 0] = h
            pairs[rows, 1] = t
            rec.update(pool_drugs=int(pool.size), redraws=redraws)

        if mode in ("axis", "both"):
            perm = rng.permutation(rows.size)
            Y[rows] = Y[rows][perm]
            # A permutation can fix points; report how many rows kept their own label vector so
            # the control's strength is a number in the record rather than an assumption.
            rec["axis_rows_unmoved"] = int((perm == np.arange(rows.size)).sum())

        info["partitions"][name] = rec

    labels.pairs = torch.from_numpy(pairs)
    labels.labels = torch.from_numpy(Y)
    # The guard that makes the inductive splits meaningful must still hold: destroying labels is
    # not a licence to leak. Re-assert it on the rewritten pairs.
    if split.heldout_drugs:
        touched = _drugs_in(pairs, np.asarray(split.train_idx)) & set(split.heldout_drugs)
        if touched:
            raise LeakageError(
                f"shuffle_labels={mode} put {len(touched)} held-out drugs into train pairs")
    return info


# =========================================================================== #
# Negative sampling (PU, per-axis)
# =========================================================================== #
class NegativeSampler:
    def __init__(self, config, known_pairs: frozenset, train_drugs: frozenset,
                 drug_axis_profile: np.ndarray):
        self.config = config
        self.known = known_pairs
        self.profile = drug_axis_profile                # [num_drugs, 34] uint8
        self.pool = np.array(sorted(int(d) for d in train_drugs), dtype=np.int64)
        if len(self.pool) < 2:
            raise ValueError("need >= 2 train drugs to sample negatives")
        # EVAL-ONLY held-out pool (audit-r7 A2). Left None by default so the TRAINING negative
        # distribution is bit-identical to before; set via attach_heldout_pool() for evaluation.
        self.heldout_pool: Optional[np.ndarray] = None

    def attach_heldout_pool(self, heldout_drugs) -> "NegativeSampler":
        """Register the split's held-out drugs so EVAL negatives can be composition-matched.
        Does NOT affect sample()/sample_corrupted() -- training keeps the train-only pool."""
        hp = np.array(sorted(int(d) for d in heldout_drugs), dtype=np.int64)
        self.heldout_pool = hp if len(hp) else None
        return self

    def sample_corrupted_matched(self, pos_head: np.ndarray, pos_tail: np.ndarray,
                                 rng: np.random.Generator):
        """EVALUATION negatives whose HELD-OUT-ENDPOINT COMPOSITION matches the positive's.

        WHY (audit-r7 A2, measured): sample_corrupted() always draws the replacement from the
        TRAIN pool. That is correct at training time (every train pair is seen-seen), but at
        eval it stamps the label onto the inputs:
          * S2 -- every positive has 2 held-out endpoints, every negative has exactly 1, so the
            zero-parameter rule f(pair) = #held-out endpoints scores macro AUROC = 1.0000.
          * S1 -- positives all have 1, negatives split ~50/50 between 1 and 0 -> AUROC 0.7714.
        Worse, the confound is EXPLOITABLE ASYMMETRICALLY: a baseline with a per-entity
        nn.Embedding has untrained rows for held-out drugs (a usable "unseen" signal), while
        our M-mode EmerGNN has no per-entity parameter at all. An inductive headline measured on
        a set a constant-free rule separates perfectly is not defensible.

        FIX: the replacement drug is drawn from the SAME CLASS as the drug it replaces --
        held-out replaced by held-out, train replaced by train -- so #held-out endpoints is
        preserved exactly, row by row. Everything else (canonical ordering, never-a-known-pair,
        no self-pairs) is unchanged.
        """
        n = len(pos_head)
        nh = np.empty(n, dtype=np.int64); nt = np.empty(n, dtype=np.int64)
        held = set(int(x) for x in self.heldout_pool) if self.heldout_pool is not None else set()

        def _pool_for(drug: int) -> np.ndarray:
            """the pool of drugs in the same seen/unseen class as `drug`"""
            if drug in held and self.heldout_pool is not None and len(self.heldout_pool) >= 2:
                return self.heldout_pool
            return self.pool

        for i in range(n):
            a0, b0 = int(pos_head[i]), int(pos_tail[i])
            pair = None
            for _ in range(256):
                if rng.random() < 0.5:                    # corrupt head -> draw from head's class
                    a = int(rng.choice(_pool_for(a0))); b = b0
                else:                                      # corrupt tail -> draw from tail's class
                    a = a0; b = int(rng.choice(_pool_for(b0)))
                if a == b:
                    continue
                key = (a, b) if a < b else (b, a)
                if key in self.known:
                    continue
                pair = key
                break
            if pair is None:
                # Composition-preserving draw exhausted (tiny held-out pool saturated with known
                # pairs). Fall back to the train-pool corruption rather than emit nothing, and
                # count it so the caller can report how often the match was not achievable.
                fb_h, fb_t = self.sample_corrupted(np.array([a0]), np.array([b0]), rng)
                pair = (int(fb_h[0]), int(fb_t[0]))
                self._matched_fallbacks = getattr(self, "_matched_fallbacks", 0) + 1
            nh[i], nt[i] = pair
        return nh, nt

    def _rand_pair(self, rng) -> tuple:
        a, b = rng.choice(self.pool, size=2, replace=False)
        a, b = int(a), int(b)
        return (a, b) if a < b else (b, a)

    def sample_corrupted(self, pos_head: np.ndarray, pos_tail: np.ndarray,
                         rng: np.random.Generator):
        """Faithful EmerGNN negative: corrupt ONE endpoint of each positive to a random
        non-known partner from the train pool, keep the other. Row-aligned to positives;
        canonical; never a known pair. The negative inherits the positive's AXIS profile
        (the caller scores it at the positive's true axes)."""
        n = len(pos_head)
        nh = np.empty(n, dtype=np.int64)
        nt = np.empty(n, dtype=np.int64)
        for i in range(n):
            a0, b0 = int(pos_head[i]), int(pos_tail[i])
            pair = None
            for _ in range(64):
                if rng.random() < 0.5:               # corrupt head
                    a = int(rng.choice(self.pool)); b = b0
                else:                                 # corrupt tail
                    a = a0; b = int(rng.choice(self.pool))
                if a == b:
                    continue
                key = (a, b) if a < b else (b, a)
                if key in self.known:
                    continue
                pair = key
                break
            if pair is None:                              # last resort: keep trying for a NON-known pair
                for _ in range(64):
                    a, b = self._rand_pair(rng)
                    if a == b:
                        continue
                    k = (a, b) if a < b else (b, a)
                    if k not in self.known:
                        pair = k; break
                if pair is None:                          # extended search — NEVER emit a KNOWN pair as a neg
                    for _ in range(4096):
                        k2 = self._rand_pair(rng)
                        if k2 not in self.known:
                            pair = k2; break
                if pair is None:                          # pool genuinely saturated with known pairs
                    raise RuntimeError("NegativeSampler.sample_corrupted: cannot draw a non-known negative")
            nh[i], nt[i] = pair
        return nh, nt

    def sample(self, n: int, rng: np.random.Generator):
        """Return (heads[n], tails[n], is_hard[n]) numpy int64/bool. Never a known
        pair; hard negs additionally share NO profile axis."""
        n_hard = int(round(n * self.config.train.hard_neg_frac))
        heads = np.empty(n, dtype=np.int64)
        tails = np.empty(n, dtype=np.int64)
        is_hard = np.zeros(n, dtype=bool)
        for i in range(n):
            want_hard = i < n_hard
            pair = None
            for _ in range(64):
                a, b = self._rand_pair(rng)
                if (a, b) in self.known:
                    continue
                if want_hard:
                    shared = int(np.bitwise_and(self.profile[a], self.profile[b]).sum())
                    if shared != 0:
                        continue
                    is_hard[i] = True
                pair = (a, b)
                break
            if pair is None:                              # fall back to any non-known
                for _ in range(64):
                    a, b = self._rand_pair(rng)
                    if (a, b) not in self.known:
                        pair = (a, b)
                        break
                if pair is None:                          # extended search — NEVER emit a KNOWN pair as a neg
                    for _ in range(4096):
                        k2 = self._rand_pair(rng)
                        if k2 not in self.known:
                            pair = k2; break
                if pair is None:                          # pool genuinely saturated with known pairs
                    raise RuntimeError("NegativeSampler.sample: cannot draw a non-known negative")
            heads[i], tails[i] = pair
        return heads, tails, is_hard


# Fixed seed for EVERY evaluation-negative draw (audit-r7 A3). Deliberately a CONSTANT, not
# cfg.seed: the eval set must be one fixed realization shared by every model, every seed and every
# epoch, so a model-vs-model or seed-vs-seed difference is a difference in the MODEL and not in
# which negatives happened to be drawn.
#
# WHY (measured): run_experiment used ONE generator for the split, then training, then evaluation.
# Training consumes a model-dependent number of draws (epochs to early-stop, InfoNCE's K draws per
# step, per-epoch val evals), so the generator reaching evaluate() is at a different state for
# every model. Starting from the same seed 0 but consuming 5,000 vs 5,001 draws left only 3/31 and
# 6/31 of the eval negatives in common -- ~80-90% of the evaluation set silently differs. The
# resulting spread (macro AUPR 0.9560-0.9800) is the same order as the A-vs-B gap being reported.
EVAL_NEG_SEED = 20260801
# Separate fixed seed for the per-epoch validation SUBSAMPLE (Trainer._val_monitor_idx). Distinct
# from EVAL_NEG_SEED so the choice of rows and the choice of negatives are independent draws.
EVAL_MONITOR_SEED = 20260802


def eval_neg_rng(tag: str = "") -> np.random.Generator:
    """Generator for evaluation negatives. Independent of training consumption by construction.
    `tag` separates the val and test draws so they are not correlated."""
    off = 0
    for ch in tag:
        off = (off * 131 + ord(ch)) % 1_000_003
    return np.random.default_rng(EVAL_NEG_SEED + off)


def build_eval_pairs(labels, idx: np.ndarray, sampler: NegativeSampler,
                     rng: np.random.Generator, *, composition_matched: bool = True):
    """Faithful EmerGNN eval set: 1 axis-matched corrupted negative per positive,
    row-aligned. Returns (pos_head[n], pos_tail[n], pos_y[n,K], neg_head[n], neg_tail[n]).
    The eval reads neg scores at each positive's TRUE axes (pos_y>0).

    composition_matched (default True, audit-r7 A2): draw the replacement drug from the same
    seen/unseen class as the drug it replaces, so #held-out endpoints matches the positive's and
    the eval set is not separable by a zero-parameter rule. Requires
    sampler.attach_heldout_pool(...); with no held-out pool registered (e.g. split_kind='random',
    where every drug is seen) it is identical to the plain corruption."""
    idx = np.asarray(idx)
    pairs = labels.pairs.numpy()[idx]
    pos_y = labels.labels.numpy()[idx].astype(np.float32)
    ph = pairs[:, 0].astype(np.int64)
    pt = pairs[:, 1].astype(np.int64)
    if composition_matched and getattr(sampler, "heldout_pool", None) is not None:
        nh, nt = sampler.sample_corrupted_matched(ph, pt, rng)
    else:
        nh, nt = sampler.sample_corrupted(ph, pt, rng)
    return ph, pt, pos_y, nh, nt


# =========================================================================== #
# QueryBatch assembly (positives + sampled negatives), per-axis masks
# =========================================================================== #
def assemble_query_batch(labels, pos_rows: np.ndarray, sampler: NegativeSampler,
                         drug_axis_profile: np.ndarray, config,
                         rng: np.random.Generator) -> QueryBatch:
    n_axes = labels.n_axes
    pairs = labels.pairs.numpy()
    lab = labels.labels.numpy()
    closed = bool(config.train.positive_axes_are_closed)

    # ---- positives ----
    ph = pairs[pos_rows, 0].astype(np.int64)
    pt = pairs[pos_rows, 1].astype(np.int64)
    py = lab[pos_rows].astype(np.float32)                          # [P, 34] multihot
    if closed:
        pmask = np.ones_like(py)                                   # absence == true 0
    else:
        pmask = (py > 0).astype(np.float32)                        # pure per-axis PU

    # ---- negatives ----
    n_neg = len(pos_rows) * int(config.train.neg_per_pos)
    nh, nt, _hard = sampler.sample(n_neg, rng) if n_neg > 0 else (
        np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, bool))
    ny = np.zeros((n_neg, n_axes), dtype=np.float32)
    # confident-negative axes = axes NEITHER drug carries; others UNKNOWN (mask 0)
    prof = drug_axis_profile
    nmask = np.zeros((n_neg, n_axes), dtype=np.float32)
    for i in range(n_neg):
        neither = (np.bitwise_or(prof[nh[i]], prof[nt[i]]) == 0)
        nmask[i] = neither.astype(np.float32)

    # ---- concat (canonicalize negatives: head<tail) ----
    nlo = np.minimum(nh, nt)
    nhi = np.maximum(nh, nt)
    head = np.concatenate([ph, nlo])
    tail = np.concatenate([pt, nhi])
    y = np.concatenate([py, ny], axis=0)
    mask = np.concatenate([pmask, nmask], axis=0)
    is_pos = np.concatenate([np.ones(len(pos_rows), bool), np.zeros(n_neg, bool)])

    return QueryBatch(
        head=torch.from_numpy(head), tail=torch.from_numpy(tail),
        y=torch.from_numpy(y), label_mask=torch.from_numpy(mask),
        is_pos=torch.from_numpy(is_pos),
    )


def _selftest() -> None:
    from .config import PipelineConfig, N_ADE_AXES
    from .stage0_data import load_stage0
    from .utils import make_generators
    cfg = PipelineConfig.smoke_config()
    bundle = load_stage0(cfg)
    pairs = bundle.labels.pairs.numpy()
    g_np, _ = make_generators(0)
    for kind in ("random", "s1", "s2", "temporal"):
        c = PipelineConfig.smoke_config(split_kind=kind)
        sp = make_splitter(c).split(pairs, bundle.drug_dates, np.random.default_rng(1))
        assert len(sp.train_idx) > 0, f"{kind}: empty train"
        # leakage check already ran inside split(); assert it holds for inductive
        if sp.heldout_drugs:
            tr = pairs[sp.train_idx]
            assert not any(int(a) in sp.heldout_drugs or int(b) in sp.heldout_drugs
                           for a, b in tr)
        print(f"  [{kind}] train={len(sp.train_idx)} val={len(sp.val_idx)} "
              f"test={len(sp.test_idx)} heldout_drugs={len(sp.heldout_drugs)} "
              f"meta={sp.meta}")
    # a hand-crafted leaky split must raise
    try:
        bad = Split(np.array([0]), np.array([]), np.array([]),
                    frozenset({int(pairs[0, 0])}), frozenset({int(pairs[0, 0])}),
                    "s1", {})
        RandomSplitter(cfg)._check(bad, pairs)
        raise AssertionError("leaky split not caught")
    except LeakageError:
        pass
    # negative sampler + batch assembly
    sp = make_splitter(PipelineConfig.smoke_config(split_kind="random")).split(
        pairs, bundle.drug_dates, np.random.default_rng(2))
    sampler = NegativeSampler(cfg, bundle.known_pairs, sp.train_drugs,
                              bundle.drug_axis_profile)
    rows = sp.train_idx[:8]
    qb = assemble_query_batch(bundle.labels, rows, sampler,
                              bundle.drug_axis_profile, cfg, np.random.default_rng(3))
    assert qb.size == len(rows) * (1 + cfg.train.neg_per_pos)
    assert qb.y.shape[1] == N_ADE_AXES and qb.label_mask.shape == qb.y.shape
    # no sampled negative is a known pair
    from .utils import canonical_pair
    negs = [(int(h), int(t)) for h, t, p in zip(qb.head, qb.tail, qb.is_pos) if not p]
    assert all(canonical_pair(h, t) not in bundle.known_pairs for h, t in negs)
    print(f"[stage1] OK splits + PU sampler; batch size={qb.size} "
          f"neg_known_leak=0 per-axis-mask OK")

    # ---- GATE-0 negative control: the destruction must be exactly as advertised -------------
    import copy
    from .stage0_data import LabelSet
    for kind in ("random", "s1", "s2"):
        c = PipelineConfig.smoke_config(split_kind=kind)
        sp = make_splitter(c).split(pairs, bundle.drug_dates, np.random.default_rng(1))
        tr, va, te = sp.train_idx, sp.val_idx, sp.test_idx
        P0, Y0 = pairs.copy(), bundle.labels.labels.numpy().copy()
        te_keys = set(zip(np.minimum(P0[te, 0], P0[te, 1]).tolist(),
                          np.maximum(P0[te, 0], P0[te, 1]).tolist()))
        for mode in ("axis", "pair", "both"):
            lab = LabelSet(pairs=torch.from_numpy(P0.copy()),
                           labels=torch.from_numpy(Y0.copy()),
                           axis_names=list(bundle.labels.axis_names),
                           axis_to_index=dict(bundle.labels.axis_to_index))
            info = apply_shuffle_label_control(lab, sp, mode, 20261101)
            P1, Y1 = lab.pairs.numpy(), lab.labels.numpy()
            # TEST ROWS ARE SACRED: the floor is only meaningful against the real target.
            assert np.array_equal(P1[te], P0[te]), f"{kind}/{mode}: test pairs moved"
            assert np.array_equal(Y1[te], Y0[te]), f"{kind}/{mode}: test labels moved"
            aff = np.concatenate([tr, va])
            if mode in ("axis", "both"):
                # a row permutation preserves the MULTISET of label vectors exactly
                assert np.array_equal(np.sort(Y1[aff].sum(0)), np.sort(Y0[aff].sum(0))), \
                    f"{kind}/{mode}: axis marginals changed"
                assert Y1[aff].sum() == Y0[aff].sum(), f"{kind}/{mode}: positive cells changed"
            else:
                assert np.array_equal(Y1[aff], Y0[aff]), f"{kind}/{mode}: labels touched"
            if mode in ("pair", "both"):
                assert not np.array_equal(P1[tr], P0[tr]), f"{kind}/{mode}: train pairs unchanged"
                assert (P1[aff, 0] != P1[aff, 1]).all(), f"{kind}/{mode}: self-pair emitted"
                # the redraw may not invent a drug, nor land on a test pair
                assert set(np.unique(P1[tr]).tolist()) <= set(np.unique(P0[tr]).tolist()), \
                    f"{kind}/{mode}: train drug set grew"
                hit = te_keys & set(zip(np.minimum(P1[tr, 0], P1[tr, 1]).tolist(),
                                        np.maximum(P1[tr, 0], P1[tr, 1]).tolist()))
                assert not hit, f"{kind}/{mode}: {len(hit)} redrawn train pairs ARE test pairs"
            else:
                assert np.array_equal(P1[aff], P0[aff]), f"{kind}/{mode}: pairs touched"
            if sp.heldout_drugs:
                assert not (set(np.unique(P1[tr]).tolist()) & set(sp.heldout_drugs)), \
                    f"{kind}/{mode}: held-out drug in train"
            print(f"  [ctl {kind}/{mode}] {info['partitions']}")
    print("[stage1] OK shuffle-label control (axis|pair|both x random|s1|s2): "
          "test rows untouched, marginals preserved, no test-pair collision, no leakage")


if __name__ == "__main__":
    _selftest()
