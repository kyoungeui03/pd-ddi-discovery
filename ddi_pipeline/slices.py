"""slices.py — de-obviousness classification of a (drug, drug, axis) triple.

FOUR slices, because "somebody causes this alone" and "NOBODY causes this alone" are claims of
opposite polarity and need different amounts of evidence -- a positive claim needs one witness,
a negative claim needs everyone checked:

  obvious          both endpoints covered AND >=1 lists the axis alone. Recoverable by
                   intersecting two reference lists; needs no graph.
  emergent         both covered AND NEITHER lists it alone -- the combination-only effect this
                   project claims to discover. List intersection cannot produce these.
  obvious_partial  one endpoint uncovered, but the OTHER is documented to cause the axis alone.
                   The observation is already explained, so it is NOT a discovery -- yet the old
                   3-way rule filed it under `unknown` because it demanded both-covered for
                   `obvious` too. Split out so `unknown` means what it says and so candidate
                   filtering can drop these explicitly.
  unknown          no endpoint documents the axis and at least one is uncovered: absence of the
                   axis is absence of evidence, not evidence of absence.

`obvious` and `emergent` keep the shared both-covered condition on purpose: they are then drawn
from the same drug population and differ only in the axis, which makes their comparison a
controlled contrast. Folding obvious_partial into `obvious` would confound it with coverage.

Used in two places, which is why it lives here and not in a script:
  - scripts/eval_deobvious.py  slices the TEST set to report per-slice AUPR/AUROC;
  - stage5_train              optionally re-weights the TRAINING loss toward emergent pairs.

The covered/axes split matters. An earlier revision read only `axes` and so treated a drug that
SIDER simply does not cover as "causes nothing alone", which labelled 200/200 candidates emergent
when only 28% of pairs had both endpoints covered.
"""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

SLICES_4WAY = ("emergent", "obvious", "obvious_partial", "unknown")
SLICES_3WAY = ("emergent", "obvious", "unknown")
SCHEMES = ("4way", "3way")
# SLICES stays the 4-way tuple. stage5_train imports it for slice-weighted training and
# checkpoint.BEHAVIOR_FIELDS records obvious_partial_weight, so redefining this name would silently
# change what a slice-weighted run optimises. The scheme is a per-ORACLE choice instead.
SLICES = SLICES_4WAY
# THE REFERENCE IS THE CANONICALISED BUILD, and this module was the last place still keying on
# the raw one. scripts/canonicalize_drug_ids.py collapses salt/parent duplicate drug nodes onto
# the member that carries the biology, and its docstring already measures what the raw ids cost
# this very sieve: "334/972 covered by id-join versus 624/972 by molecule ... pairs that SIDER
# would have rejected as a known single-drug effect survive because we never found the drug's
# record to check."
#
# MEASURED 2026-11-01 over the full positive set (321,183 pairs, drop_contradicted_axes as every
# deployed arm had it):
#     build                            both-covered pairs   judgeable cells   sieved as obvious
#     sider_drug_axis.parquet            32,139 (10.01%)          33,766            30,896
#     sider_drug_axis_canon.parquet      36,864 (11.48%)          38,786            35,730
# The raw build therefore leaves 4,834 (pair, axis) cells UNSIEVED that SIDER documents as
# single-drug-caused -- the audit-r5 failure mode (amiodarone/sotalol -> QTc passing as novel),
# at scale, and in the direction the sieve cannot tolerate.
#
# Two comments in this repo already describe the canon build and not the raw one, which is how we
# found it: load_profile's own table below (1,041 covered, 985 with >=1 axis, 6.43 mean axes per
# covered drug, 113 QTc) reproduces on canon to the digit and on raw gives 1,047/991/6.78/114;
# and eval_deobvious.py's "only 11.3% of labelled pair-axes have both drugs covered" is canon's
# 11.48%, not raw's 10.01%. The AoU/VUMC side (aou_analysis, aou_relabel_emergence, aou_sweep,
# vumc_replicate, gen_candidates) has keyed on canon all along.
DEFAULT_SIDER = "optimuskg/derived/sider_drug_axis_canon.parquet"
DEFAULT_SIDER_RAW = "optimuskg/derived/sider_drug_axis.parquet"
DEFAULT_ONSIDES = "optimuskg/derived/onsides_drug_axis.parquet"
SOURCES = ("sider", "onsides", "both")


def _axset(v) -> set:
    """The two reference parquets DO NOT share a schema and this cost us silently.

    build_sider_axis.py writes `axes` as a LIST (numpy object array of axis names);
    precompute_onsides.py writes it as a PIPE-DELIMITED STRING ('CNS_depression|arrhythmia|...').
    The old loader did `set(r.axes)`, which on the OnSIDES parquet iterates the STRING and yields a
    set of single CHARACTERS -- {'C','N','S','_','d',...}. Those never match an axis name, so every
    OnSIDES drug looked like "causes nothing on its own" and every pair it covered was classified
    `emergent`. It raised no error; it just quietly produced a wrong slice table.
    """
    if v is None:
        return set()
    if isinstance(v, str):
        return {x for x in v.split("|") if x}
    try:
        return {str(x) for x in v if str(x)}
    except TypeError:
        return set()


def load_profile(source: str = "sider", *, root: Path | str = ".") -> Tuple[dict, dict]:
    """-> (covered: drug_id -> bool, solo: drug_id -> set(axis_name)).

    source:
      sider    CURATED, manually reviewed label-derived reference. Every record is a curator's
               reading of a product label, so a listed effect is an assertion someone checked --
               which is what the neither-alone sieve needs, because the sieve's expensive error is
               a FALSE `emergent` (novelty claimed for a pair a label already documents), and that
               error is made by MISSING a record, not by carrying a spurious one. SIDER is the
               DEFAULT and the deployed setting; it is never silently dropped.
      onsides  NLP-extracted from FDA/EU/UK/JP labels. Broader in drug coverage (1.84x SIDER) but
               machine-read, so a missing record is at least as likely to be an extraction failure
               as a genuine absence -- the failure mode the sieve cannot tolerate.
      both     UNION: covered if EITHER reference documents it, solo-axis set is the union, so a
               pair is `emergent` only when BOTH are silent. Strictest available reading.

      MEASURED after the 2026-08-21 mapping repair (torsade -> QTc, the MedDRA `Investigations`
      family, and the outcome/sieve superset alignment). Re-measure and update these numbers if
      either builder changes; a stale count here is how the wrong source gets picked.

      Unit is the ChEMBL drug id, so the union row is the union of two id sets and is NOT the
      sum of the two rows above it.

               source     covered   with >=1 axis   mean solo axes   QTc drugs
               sider        1,041           985           6.43            113
               onsides      1,930         1,620           3.70            176
               union        2,145             -              -            228
    """
    if source not in SOURCES:
        raise ValueError(f"slice source must be one of {SOURCES}, got {source!r}")
    root = Path(root)
    paths = {"sider": [DEFAULT_SIDER], "onsides": [DEFAULT_ONSIDES],
             "both": [DEFAULT_SIDER, DEFAULT_ONSIDES]}[source]
    covered: dict = {}
    solo: dict = {}
    for rel in paths:
        p = root / rel
        if not p.exists() and rel == DEFAULT_SIDER and (root / DEFAULT_SIDER_RAW).exists():
            # NOISY, NOT SILENT. A quiet fallback is exactly how keying on the raw build survived
            # two months here while the rest of the project moved to canon, so the cost is in the
            # message. Deliberately not a hard failure: jobs already in flight must not break on
            # a copy that has not received the canon file yet.
            print(f"[slices] WARNING: {p.name} is missing, falling back to {DEFAULT_SIDER_RAW} "
                  f"-- the PRE-CANONICALISATION build, which leaves ~4,834 (pair, axis) cells "
                  f"unsieved that SIDER documents as single-drug-caused. Build it with "
                  f"`python scripts/canonicalize_drug_ids.py`.", flush=True)
            p = root / DEFAULT_SIDER_RAW
        if not p.exists():
            raise FileNotFoundError(
                f"{p} missing -- build it (scripts/build_sider_axis.py then "
                f"scripts/canonicalize_drug_ids.py for sider, "
                f"scripts/precompute_onsides.py for onsides) before using --slice-source {source}")
        df = pd.read_parquet(p)
        for did, cov, axes in zip(df["drug_id"], df["covered"], df["axes"]):
            k = str(did)
            covered[k] = bool(cov) or covered.get(k, False)
            solo[k] = solo.get(k, set()) | _axset(axes)
    return covered, solo


def load_sider(path=DEFAULT_SIDER) -> Tuple[dict, dict]:
    """Back-compat single-file loader (callers that already hold a path). Uses the same schema-
    tolerant parser as load_profile, so pointing it at the OnSIDES parquet now works correctly."""
    sid = pd.read_parquet(Path(path))
    covered = {str(r.drug_id): bool(r.covered) for r in sid.itertuples()}
    solo = {str(r.drug_id): _axset(r.axes) for r in sid.itertuples()}
    return covered, solo


class SliceOracle:
    """Classify (drug_idx, drug_idx, axis_idx) into one of slices.SLICES (4-way).

    Densified to arrays indexed by DRUG INDEX at construction so the hot path is pure numpy --
    it runs once per training batch when emergent re-weighting is on.
    """

    def __init__(self, bundle, covered: dict, solo: dict, scheme: str = "4way"):
        if scheme not in SCHEMES:
            raise ValueError(f"scheme must be one of {SCHEMES}, got {scheme!r}")
        self.scheme = scheme
        self.slices = SLICES_4WAY if scheme == "4way" else SLICES_3WAY
        idx2id = list(bundle.graph.index_to_id)
        self.axis_names = list(bundle.labels.axis_names)
        n_drugs = int(bundle.graph.num_drugs)
        self.n_drugs = n_drugs
        self.cov = np.zeros(n_drugs, dtype=bool)
        self.solo = np.zeros((n_drugs, len(self.axis_names)), dtype=bool)
        ax_pos = {a: i for i, a in enumerate(self.axis_names)}
        seen_axes: set = set()
        for i in range(n_drugs):
            did = idx2id[i]
            self.cov[i] = covered.get(did, False)
            for a in solo.get(did, ()):
                seen_axes.add(a)
                j = ax_pos.get(a)
                if j is not None:
                    self.solo[i, j] = True

        # ---- AXIS-VOCABULARY GUARD ------------------------------------------------------
        # `ax_pos.get(a)` returning None is a SILENT drop, and dropping every solo axis makes
        # each drug look like it causes nothing on its own -- which does not error, it just
        # reclassifies every both-covered pair as `emergent` and hands back a table that says
        # the model discovered everything. This project has already been bitten twice by exactly
        # that shape (the OnSIDES pipe-string parsed into single characters; the audit-r5
        # wrong-taxonomy parquet that left 7 axes including QTc un-sieved), so the mismatch is
        # measured and surfaced instead of being left to inference from a suspicious slice table.
        self.reference_axes = sorted(seen_axes)
        self.unmapped_axes = sorted(seen_axes - set(ax_pos))
        self.n_solo_cells = int(self.solo.sum())
        if seen_axes and not (seen_axes & set(ax_pos)):
            raise ValueError(
                f"SliceOracle: NONE of the reference's {len(seen_axes)} axis names match the "
                f"label vocabulary. Every drug would look like it causes nothing alone and every "
                f"both-covered pair would be misfiled as `emergent`.\n"
                f"  label vocabulary ({len(self.axis_names)}): {self.axis_names}\n"
                f"  reference axes   ({len(seen_axes)}): {self.reference_axes[:16]}\n"
                f"This is a taxonomy mismatch -- rebuild the reference parquet against the "
                f"canonical axis vocabulary rather than reading the slice table it would produce.")
        if self.unmapped_axes:
            import warnings
            warnings.warn(
                f"[slices] {len(self.unmapped_axes)} of {len(seen_axes)} reference axis names do "
                f"not exist in the label vocabulary and were DROPPED: {self.unmapped_axes}. "
                f"Solo causation carried only by those axes is invisible, which biases rows "
                f"toward `emergent`/`unknown`. Expected when the reference is broader than the "
                f"canonical 16; investigate if a name looks like a near-miss spelling.",
                RuntimeWarning, stacklevel=2)

    @classmethod
    def from_parquet(cls, bundle, source="sider", *, root=".", scheme="4way") -> "SliceOracle":
        """`source` is 'sider' | 'onsides' | 'both', or an explicit path to one parquet."""
        if source in SOURCES:
            return cls(bundle, *load_profile(source, root=root), scheme=scheme)
        return cls(bundle, *load_sider(source), scheme=scheme)          # explicit path

    def classify(self, h: np.ndarray, t: np.ndarray, ax: np.ndarray) -> np.ndarray:
        """Vectorised; returns an object array of slice names, one per (pair, axis).

        FOUR slices, because `obvious` and `emergent` are claims of OPPOSITE polarity and do not
        need the same evidence:

            obvious          POSITIVE claim -- "somebody causes this alone". One witness suffices.
            emergent         NEGATIVE claim -- "NOBODY causes this alone". Needs everyone checked.

        The previous 3-way rule demanded `both covered` for BOTH, which is right for emergent and
        too strong for obvious: a pair where drug A is documented to cause the axis alone is
        already explained by A, whatever we do or do not know about B. Those rows were being filed
        as `unknown` ("no evidence either way") when in fact the evidence is in and the answer is
        "not a discovery". Estimated at ~22% of s1 rows, i.e. about a quarter of the old `unknown`.

        Splitting them out rather than merging them into `obvious` is deliberate. `obvious` and
        `emergent` share the `both covered` condition, so they are drawn from the SAME drug
        population and differ only in the axis -- a controlled contrast. Widening `obvious` would
        pull in less-studied partner drugs and confound that contrast with coverage. So the new
        rows get their own name and the contrast survives.

            both covered  &  someone lists it   -> obvious            (controlled contrast pair)
            both covered  &  nobody lists it    -> emergent           (controlled contrast pair)
            NOT both cov  &  someone lists it   -> obvious_partial    (explained; NOT a discovery)
            NOT both cov  &  nobody lists it    -> unknown            (genuinely no evidence)

        The four cases are disjoint and exhaustive by construction: they are the full 2x2 of
        (both covered) x (someone lists it), so every triple lands in exactly one.

        They do NOT rely on `solo` implying `cov`. An earlier version of this docstring claimed
        it did, which contradicted the selftest two screens down: the builders only ever emit
        solo axes for covered=True rows, but if an inconsistent parquet ever carries a solo axis
        on an uncovered drug, `alone` fires and the row is `obvious_partial` -- a DOCUMENTED solo
        cause is evidence, and evidence outranks the coverage flag. That is the intended
        behaviour, not an accident of the invariant.
        """
        h = np.asarray(h); t = np.asarray(t); ax = np.asarray(ax)
        both = self.cov[h] & self.cov[t]
        either = self.cov[h] | self.cov[t]
        alone = self.solo[h, ax] | self.solo[t, ax]
        out = np.full(len(h), "unknown", dtype=object)
        if self.scheme == "3way":
            # THE 3-WAY RULE, as specified 2026-08-15:
            #   emergent  both covered AND neither lists the axis
            #   obvious   at least ONE covered AND at least one lists the axis
            #   unknown   neither covered
            # Those three do not tile the space: a pair with exactly ONE endpoint covered whose
            # covered endpoint is SILENT on the axis is none of them. It is not emergent (the
            # uncovered partner was never checked, and "nobody causes it alone" is a claim about
            # everybody), and it is not obvious (nothing documents solo causation). It is filed
            # under `unknown`, which is the honest reading -- we lack the evidence either way --
            # and `unassigned_one_covered` counts it so the widening of `unknown` beyond the
            # literal "neither covered" is visible in every artifact rather than inferred.
            out[either & alone] = "obvious"
            out[both & ~alone] = "emergent"
        else:
            out[both & alone] = "obvious"
            out[both & ~alone] = "emergent"
            out[~both & alone] = "obvious_partial"
        return out

    def unassigned_one_covered(self, h, t, ax) -> np.ndarray:
        """3-way only: the cell the specification does not name -- exactly one endpoint covered,
        and it does not list the axis. Reported as a share of `unknown`, never silently absorbed."""
        h = np.asarray(h); t = np.asarray(t); ax = np.asarray(ax)
        both = self.cov[h] & self.cov[t]
        either = self.cov[h] | self.cov[t]
        alone = self.solo[h, ax] | self.solo[t, ax]
        return either & ~both & ~alone

    def weights(self, h, t, ax, *, emergent: float = 1.0, obvious: float = 1.0,
                unknown: float = 1.0, obvious_partial=None) -> np.ndarray:
        """Per-(pair, axis) loss weight. Every slice defaults to 1.0, i.e. exactly the unweighted
        objective, so turning the feature on with default weights is still a no-op by construction.

        obvious_partial defaults to whatever `obvious` is, because it IS obvious -- one endpoint is
        documented to cause the axis alone. Pass it explicitly to separate the two. NOTE this is a
        deliberate behaviour change: under the old 3-way rule those rows were `unknown` and took the
        unknown weight, so a run with obvious_weight != 1.0 will not reproduce a pre-change run.
        obvious_partial_weight is in checkpoint.BEHAVIOR_FIELDS so a chain cannot cross the change."""
        op = float(obvious) if obvious_partial is None else float(obvious_partial)
        sl = self.classify(h, t, ax)
        w = np.full(len(sl), float(unknown), dtype=np.float32)
        w[sl == "emergent"] = float(emergent)
        w[sl == "obvious"] = float(obvious)
        w[sl == "obvious_partial"] = op
        return w

    def row_slices(self, ph: np.ndarray, pt: np.ndarray, pos_y: np.ndarray):
        """Per-ROW slice for evaluators that mask by row. A row whose axes fall in DIFFERENT
        slices cannot be assigned one and is returned in `mixed` for exclusion (measured at 204
        of 331,236 labelled rows = 0.06%, but counted rather than assumed away).

        Vectorised. The obvious loop -- `for r in range(n): sel = cls[rr == r]` -- rescans the
        whole positive-cell array once per row, i.e. O(n * nnz): on the S1 test set that is
        50,519 rows x ~70k cells = 3.5e9 comparisons for a result that is two segment reductions.
        Encoding the slice names as small ints and taking a per-row min and max is exact, not an
        approximation: min == max iff every cell in the row carries the same code. `_row_slices_ref`
        keeps the original loop and the selftest pins the two against each other on random input,
        so the speedup cannot silently change a verdict.
        """
        n = len(ph)
        out = np.full(n, "unknown", dtype=object)
        rr, aa = np.nonzero(pos_y > 0)
        if len(rr) == 0:                      # no positives anywhere -> every row is unassignable
            return out, np.ones(n, dtype=bool)
        cls = self.classify(ph[rr], pt[rr], aa)
        codes = np.empty(len(cls), dtype=np.int16)
        for i, s in enumerate(self.slices):          # self.slices, NOT the module-level 4-way
            codes[cls == s] = i
        cmin = np.full(n, np.iinfo(np.int16).max, dtype=np.int16)
        cmax = np.full(n, -1, dtype=np.int16)
        np.minimum.at(cmin, rr, codes)
        np.maximum.at(cmax, rr, codes)
        has = cmax >= 0                       # a row with no positive cell has no slice
        single = has & (cmin == cmax)
        out[single] = np.array(self.slices, dtype=object)[cmax[single]]
        return out, ~single

    def _row_slices_ref(self, ph: np.ndarray, pt: np.ndarray, pos_y: np.ndarray):
        """The pre-vectorisation loop, kept ONLY as the selftest's oracle. Do not call it."""
        n = len(ph)
        out = np.full(n, "unknown", dtype=object)
        mixed = np.zeros(n, dtype=bool)
        rr, aa = np.nonzero(pos_y > 0)
        cls = self.classify(ph[rr], pt[rr], aa)
        for r in range(n):
            sel = cls[rr == r]
            if len(sel) == 0:
                mixed[r] = True
            elif len(set(sel)) == 1:
                out[r] = sel[0]
            else:
                mixed[r] = True
        return out, mixed


def _selftest() -> None:
    import types
    G = types.SimpleNamespace(index_to_id=["dA", "dB", "dC", "dD"], num_drugs=4)
    B = types.SimpleNamespace(graph=G,
                              labels=types.SimpleNamespace(axis_names=["bleeding", "QTc"]))
    o = SliceOracle(B, {"dA": True, "dB": True, "dC": True, "dD": False},
                    {"dA": {"bleeding"}, "dB": set(), "dC": set(), "dD": {"QTc"}})
    # dA covered/{bleeding}, dB covered/{}, dC covered/{}, dD UNcovered/{QTc}.
    # dD is deliberately inconsistent (uncovered yet carrying a solo axis). The real builders
    # cannot emit that -- build_sider_axis.py writes covered=True rows only -- but the classifier
    # must still do the right thing if it ever sees it: a DOCUMENTED solo cause is evidence, and
    # evidence outranks the coverage flag. So (dC,dD,QTc) is obvious_partial, not unknown.
    cases = [(0, 1, 0, "obvious"),          # both covered, dA lists bleeding
             (0, 1, 1, "emergent"),         # both covered, neither lists QTc
             (1, 2, 0, "emergent"),         # both covered, neither lists bleeding
             (0, 3, 0, "obvious_partial"),  # dD uncovered, but dA IS documented -> explained
             (2, 3, 1, "obvious_partial"),  # dD uncovered yet documented for QTc -> explained
             (1, 3, 0, "unknown")]          # dD uncovered, dB covered but silent -> no evidence
    for h, t, a, want in cases:
        got = o.classify(np.array([h]), np.array([t]), np.array([a]))[0]
        assert got == want, f"({h},{t},{a}) -> {got} != {want}"
    w = o.weights(np.array([0, 0]), np.array([1, 1]), np.array([0, 1]),
                  emergent=3.0, obvious=0.5)
    assert list(w) == [0.5, 3.0], w
    # obvious_partial follows `obvious` unless given, and can be separated when it is
    wp = o.weights(np.array([0]), np.array([3]), np.array([0]), obvious=0.5)
    assert list(wp) == [0.5], wp
    wp2 = o.weights(np.array([0]), np.array([3]), np.array([0]), obvious=0.5, obvious_partial=2.0)
    assert list(wp2) == [2.0], wp2
    # the four slices must be disjoint and exhaustive over every (cov, solo) combination
    allc = o.classify(np.array([0, 0, 1, 2]), np.array([1, 3, 2, 3]), np.array([0, 0, 0, 1]))
    assert set(allc) <= set(SLICES), allc
    # default weights must reproduce the unweighted objective exactly
    w1 = o.weights(np.array([0, 0, 0]), np.array([1, 1, 3]), np.array([0, 1, 0]))
    assert list(w1) == [1.0, 1.0, 1.0], w1
    ph, pt = np.array([0, 1, 0]), np.array([1, 2, 1])
    pos_y = np.array([[1, 0], [1, 0], [1, 1]], dtype=np.float32)
    rs, mx = o.row_slices(ph, pt, pos_y)
    assert list(rs[:2]) == ["obvious", "emergent"] and mx.tolist() == [False, False, True]

    # --- the vectorised row_slices must equal the loop it replaced, including the corner
    #     cases the fast path handles implicitly: rows with NO positive axis (-> mixed) and
    #     rows whose axes disagree (-> mixed). Random input, so it is not just the 3 rows above.
    rng = np.random.default_rng(0)
    for trial in range(25):
        m = int(rng.integers(1, 40))
        rph = rng.integers(0, 4, m)
        rpt = rng.integers(0, 4, m)
        rpy = (rng.random((m, 2)) < 0.45).astype(np.float32)
        a1, m1 = o.row_slices(rph, rpt, rpy)
        a2, m2 = o._row_slices_ref(rph, rpt, rpy)
        assert np.array_equal(m1, m2), f"trial {trial}: mixed differs"
        assert list(a1) == list(a2), f"trial {trial}: slices differ"
    # an all-zero label block means no row can be assigned -- every row mixed, no crash
    z1, zm = o.row_slices(np.array([0, 1]), np.array([1, 2]), np.zeros((2, 2), np.float32))
    assert zm.all() and list(z1) == ["unknown", "unknown"]

    # --- 3-WAY SCHEME (the 2026-08-15 specification) ------------------------------------------
    o3 = SliceOracle(B, {"dA": True, "dB": True, "dC": True, "dD": False},
                     {"dA": {"bleeding"}, "dB": set(), "dC": set(), "dD": {"QTc"}},
                     scheme="3way")
    assert o3.slices == SLICES_3WAY and o.slices == SLICES_4WAY
    cases3 = [(0, 1, 0, "obvious"),    # both covered, dA lists bleeding
              (0, 1, 1, "emergent"),   # both covered, neither lists QTc
              (1, 2, 0, "emergent"),   # both covered, neither lists bleeding
              (0, 3, 0, "obvious"),    # dA covered AND lists it; dD uncovered -> still explained
              (2, 3, 1, "obvious"),    # dC covered, dD documents QTc -> >=1 covered & >=1 lists
              (1, 3, 0, "unknown")]    # dB covered but silent, dD uncovered -> no evidence
    for h, t, a, want in cases3:
        got = o3.classify(np.array([h]), np.array([t]), np.array([a]))[0]
        assert got == want, f"3way ({h},{t},{a}) -> {got} != {want}"
    # the cell the specification does not name: exactly one covered, and it is silent
    u = o3.unassigned_one_covered(np.array([1, 0, 0]), np.array([3, 1, 3]), np.array([0, 1, 0]))
    assert u.tolist() == [True, False, False], u
    assert o3.classify(np.array([1]), np.array([3]), np.array([0]))[0] == "unknown"
    # emergent must be BIT-IDENTICAL across schemes -- the headline slice cannot move because the
    # other two were re-cut. The rest must only ever move from unknown/partial INTO obvious.
    rng0 = np.random.default_rng(5)
    hh, tt, aa = rng0.integers(0, 4, 400), rng0.integers(0, 4, 400), rng0.integers(0, 2, 400)
    c4, c3 = o.classify(hh, tt, aa), o3.classify(hh, tt, aa)
    assert ((c4 == "emergent") == (c3 == "emergent")).all(), "emergent moved between schemes"
    assert set(c3) <= set(SLICES_3WAY) and "obvious_partial" not in set(c3)
    moved = c4[(c3 == "obvious") & (c4 != "obvious")]
    assert set(moved) <= {"obvious_partial"}, f"3way obvious absorbed something odd: {set(moved)}"
    stayed = c3[(c4 == "obvious_partial") & (c3 != "obvious")]
    assert set(stayed) <= {"unknown"}, stayed          # only the neither-covered partials
    r3, m3 = o3.row_slices(np.array([0, 1, 0]), np.array([1, 2, 1]),
                           np.array([[1, 0], [1, 0], [1, 1]], dtype=np.float32))
    assert list(r3[:2]) == ["obvious", "emergent"] and m3.tolist() == [False, False, True]
    try:
        SliceOracle(B, {}, {}, scheme="5way")
    except ValueError as e:
        assert "scheme must be" in str(e)
    else:
        raise AssertionError("bad scheme accepted")

    # --- axis-vocabulary guard: a reference built against a DIFFERENT taxonomy must be fatal,
    #     not silently reclassified into `emergent`. This is the audit-r5 failure shape.
    try:
        SliceOracle(B, {"dA": True, "dB": True},
                    {"dA": {"haemorrhage"}, "dB": {"long_qt"}})   # neither name is in the vocab
    except ValueError as e:
        assert "NONE of the reference" in str(e), e
    else:
        raise AssertionError("axis-vocabulary guard did not fire on a total taxonomy mismatch")
    # a PARTIAL mismatch is legal (the reference may be broader) but must be reported, not hidden
    import warnings as _w
    with _w.catch_warnings(record=True) as caught:
        _w.simplefilter("always")
        o2 = SliceOracle(B, {"dA": True}, {"dA": {"bleeding", "not_an_axis"}})
    assert o2.unmapped_axes == ["not_an_axis"], o2.unmapped_axes
    assert o2.n_solo_cells == 1, o2.n_solo_cells          # bleeding mapped, the other dropped
    assert any("were DROPPED" in str(c.message) for c in caught), "partial mismatch not warned"

    # --- schema tolerance: the SIDER (list) and OnSIDES (pipe-string) parquets disagree ---
    assert _axset(np.array(["bleeding", "QTc"], dtype=object)) == {"bleeding", "QTc"}
    assert _axset("bleeding|QTc") == {"bleeding", "QTc"}, "pipe-delimited OnSIDES axes not parsed"
    assert _axset("") == set() and _axset(None) == set() and _axset([]) == set()
    # the exact regression: iterating the string would give characters, never an axis name
    assert "C" not in _axset("CNS_depression"), "OnSIDES axes still being split into characters"
    assert _axset("CNS_depression") == {"CNS_depression"}

    # --- union semantics: covered = EITHER, solo = UNION (strict DIPULSE) ---
    covA, soloA = {"d1": True, "d2": True}, {"d1": {"bleeding"}, "d2": set()}
    covB, soloB = {"d2": True, "d3": True}, {"d2": {"QTc"}, "d3": {"bleeding"}}
    cov, solo = dict(covA), {k: set(v) for k, v in soloA.items()}
    for k, v in covB.items():
        cov[k] = v or cov.get(k, False)
    for k, v in soloB.items():
        solo[k] = solo.get(k, set()) | v
    assert cov == {"d1": True, "d2": True, "d3": True}, cov
    assert solo["d2"] == {"QTc"}, "union must adopt an axis documented by EITHER source"
    assert solo["d1"] == {"bleeding"}
    print("slices selftest OK")


if __name__ == "__main__":
    _selftest()
