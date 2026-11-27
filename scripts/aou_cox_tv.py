"""Time-varying Cox analysis for one drug pair and one outcome.

Drop-in companion to scripts/aou_analysis.py. It consumes what the existing pipeline already builds for a pair
(coalesced, washout-extended exposure intervals for drug A and drug B; each person's observation end; the event
index for the outcome axis) and replaces the one-row-per-person Firth logistic fit with a Cox model in
counting-process format.

Design (matches Fig. 3a of the manuscript):
  * index date  = first prescription of EITHER drug; people with an event before it are excluded
  * follow-up   = index date -> first event, death or end of observation, whichever comes first
  * A(t), B(t)  = 1 on days inside a washout-extended exposure interval of that drug ("taking it on day t")
  * O(t)        = A(t) x B(t): taking both on day t, so exp(beta_O) is the departure from the product of the
                  hazard ratios for taking each drug alone
  * an event is attributed to the exposure status on the day it occurs

Time is measured in days since the index date. A calendar day with offset k occupies the interval (k, k+1], so an
event on the index date itself has stop = 1 and is never a zero-length interval.

Run `python aou_cox_tv.py --selftest` to check the row builder and the fit on simulated data with a known HR.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy.stats import chi2

ID_COLS = ["person_id", "start", "stop", "event"]
NOT_IN_MODEL = ID_COLS + ["ever_both"]   # ever_both only selects person-time for the both-drug sensitivity analysis


def _first_start(e: pd.DataFrame) -> pd.Series:
    return e.groupby("person_id").start_date.min()


def build_tv_rows(ea, eb, exit_date, first_event_ever, first_event_on_or_after, cohort=None):
    """Counting-process rows (person_id, start, stop, A, B, O, ever_both, event) for one pair and one outcome.

    ea, eb                   : exposure intervals [person_id, start_date, end_date], coalesced, washout included
    exit_date                : Series person_id -> end of observation (already truncated at death)
    first_event_ever         : Series person_id -> first outcome date anywhere in the record (NaT if none)
    first_event_on_or_after  : callable(person_ids, index_dates) -> Series of the first outcome date on or after
                               the index date (NaT if none); _EventIndex.first_on_or_after has this signature
    cohort                   : optional iterable of eligible person_ids (e.g. the QTc-measured cohort)
    """
    fa, fb = _first_start(ea), _first_start(eb)
    idx = fa.index.union(fb.index)
    if cohort is not None:
        idx = idx.intersection(pd.Index(cohort))
    fa, fb = fa.reindex(idx), fb.reindex(idx)
    tau = pd.concat([fa, fb], axis=1).min(axis=1)                      # first prescription of either drug
    ex = exit_date.reindex(idx)
    ever = first_event_ever.reindex(idx)
    keep = tau.notna() & ex.notna() & (tau <= ex) & ~(ever.notna() & (ever < tau))   # prevalent cases excluded
    n_prior = int((ever.notna() & (ever < tau)).sum())
    idx = idx[keep.to_numpy()]
    fa, fb, tau, ex = fa.reindex(idx), fb.reindex(idx), tau.reindex(idx), ex.reindex(idx)

    fe = pd.Series(np.asarray(first_event_on_or_after(idx.to_numpy(), tau.to_numpy())), index=idx)
    fe = pd.to_datetime(fe)
    event = fe.notna() & (fe <= ex)
    end = fe.where(event, ex)                                          # first event, else censoring date
    K = ((end - tau).dt.days + 1).astype(int)                          # follow-up ends at offset K
    ka, kb = (fa - tau).dt.days, (fb - tau).dt.days                    # NaN when the drug was never received

    def _switches(e, col):
        """+1 where an exposure span starts and -1 on the day after it ends, as day offsets clipped to [0, K)."""
        e = e[e.person_id.isin(idx)]
        t0 = e.person_id.map(tau)
        ks = np.maximum((e.start_date - t0).dt.days.to_numpy(), 0)
        ke = np.minimum((e.end_date - t0).dt.days.to_numpy() + 1, e.person_id.map(K).to_numpy())
        ok = ks < ke
        pid = e.person_id.to_numpy()[ok]
        return pd.concat([pd.DataFrame({"person_id": pid, "k": ks[ok], col: 1}),
                          pd.DataFrame({"person_id": pid, "k": ke[ok], col: -1})], ignore_index=True)

    pts = pd.concat([pd.DataFrame({"person_id": idx, "k": 0}), _switches(ea, "dA"), _switches(eb, "dB")],
                    ignore_index=True).fillna(0)
    g = pts.groupby(["person_id", "k"], sort=True)[["dA", "dB"]].sum().reset_index()
    g["A"] = (g.groupby("person_id").dA.cumsum() > 0).astype(float)     # taking drug A on that day (washout included)
    g["B"] = (g.groupby("person_id").dB.cumsum() > 0).astype(float)
    g["O"] = g.A * g.B                                                  # taking both on that day
    g["K"] = g.person_id.map(K)
    g["stop"] = g.groupby("person_id").k.shift(-1).fillna(g.K).clip(upper=g.K)
    g = g[g.k < g.K].copy()
    g["ever_both"] = ((g.person_id.map(ka) <= g.k) & (g.person_id.map(kb) <= g.k)).astype(float)   # not a model term
    g["event"] = ((g.stop == g.K) & g.person_id.map(event)).astype(int)
    rows = g.rename(columns={"k": "start"})[["person_id", "start", "stop", "A", "B", "O", "ever_both", "event"]].reset_index(drop=True)
    info = {"n_person": int(len(idx)), "n_excluded_prior_event": n_prior, "events_total": int(rows.event.sum()),
            "events_during_overlap": int(rows.loc[rows.O == 1, "event"].sum()),
            "n_ever_overlap": int(rows.loc[rows.O == 1, "person_id"].nunique()),
            "person_days_overlap": float((rows.stop - rows.start)[rows.O == 1].sum())}
    info["index_date"] = tau                                           # person_id -> index date, for baseline covariates
    return rows, info


def fit_cox_tv(rows: pd.DataFrame, covariates: pd.DataFrame | None = None, penalizer: float = 0.0) -> dict:
    """Cox model with time-varying A, B, O (Efron ties). covariates: person_id-indexed baseline columns.

    Returns the overlap-associated HR with a Wald 95% CI and the likelihood-ratio P value for beta_O = 0.
    For the both-drug sensitivity analysis pass rows[rows.ever_both == 1] (person-time after both drugs have been
    received); constant columns are dropped.
    """
    from lifelines import CoxTimeVaryingFitter

    df = rows if covariates is None else rows.merge(covariates, left_on="person_id", right_index=True, how="left")
    xcols = [c for c in df.columns if c not in NOT_IN_MODEL and df[c].nunique() > 1]
    if "O" not in xcols:
        return {"status": "no_overlap_variation"}
    # A covariate that duplicates another column makes the information matrix singular and would cost the whole pair.
    # Exposure terms are never dropped; among covariates the later duplicate goes.
    person = df.groupby("person_id")[xcols].first()
    dropped = []
    for i_, c in enumerate(xcols):
        if c in ("A", "B", "O"):
            continue
        if any(abs(person[c].corr(person[k])) > 0.9999 for k in xcols[:i_] if k not in dropped and k not in ("A", "B", "O")):
            dropped.append(c)
    xcols = [c for c in xcols if c not in dropped]

    def _fit(cols):
        m = CoxTimeVaryingFitter(penalizer=penalizer)
        m.fit(df[ID_COLS + cols], id_col="person_id", event_col="event", start_col="start", stop_col="stop")
        return m

    full = _fit(xcols)
    b, se = float(full.params_["O"]), float(full.standard_errors_["O"])
    # lifelines can return without raising and still hand back a diverged fit -- the first real
    # All of Us run produced rcond 5.9e-17 with an overflow in exp on one of five pairs. A NaN or
    # infinite coefficient must not travel to the results table wearing status "ok".
    if not (np.isfinite(b) and np.isfinite(se) and se > 0):
        raise FloatingPointError(f"non-finite fit: beta={b}, se={se}")
    reduced = [c for c in xcols if c != "O"]
    if reduced:
        lr = 2.0 * (full.log_likelihood_ - _fit(reduced).log_likelihood_)
        p = float(chi2.sf(max(lr, 0.0), 1))
    else:                                                               # nothing left to compare against
        p = float(chi2.sf((b / se) ** 2, 1))
    return {"status": "ok", "beta": b, "se": se, "hr": float(np.exp(b)), "ci_lo": float(np.exp(b - 1.959964 * se)),
            "ci_hi": float(np.exp(b + 1.959964 * se)), "p": p, "n_params": len(xcols),
            "dropped_collinear": ",".join(dropped), "penalizer": float(penalizer)}


MIN_OVERLAP_EVENTS = 20


def passes_gate(info: dict, n_params: int, events_per_param: int = 5, min_overlap_events: int = MIN_OVERLAP_EVENTS) -> bool:
    """Two-part event-count gate.

    (1) Events per parameter: every parameter is informed by every event in the fitted person-time, so the total number of
        outcome events must reach events_per_param x number of parameters (5 x 16 = 80).
    (2) The overlap term alone is informed only by events that occur during overlapping exposure, so those must reach
        min_overlap_events (20). A single 5-per-parameter rule applied to overlap events (80) would demand for one
        coefficient what the rule intends for the whole model.
    """
    return (info["events_total"] >= events_per_param * n_params
            and info["events_during_overlap"] >= min_overlap_events)


# ------------------------------------------------------------------------ baseline covariates at the index date
_EPOCH = pd.Timestamp("1900-01-01")
_STRIDE = 100_000                                   # larger than any day offset since 1900


class FirstDateCounter:
    """Counts, per person, how many first dates fall strictly before a person-specific index date.

    Built once from a (person_id, first_date) frame with one row per person and ingredient. Counting strictly before
    the index date leaves the two study drugs out automatically: the index date is the first prescription of either.
    """

    def __init__(self, df: pd.DataFrame):
        df = df.dropna(subset=["person_id", "first_date"])
        pid = df.person_id.to_numpy()
        day = (pd.to_datetime(df.first_date) - _EPOCH).dt.days.to_numpy()
        # The key is rank * _STRIDE + day, so a day outside [0, _STRIDE) lands in a neighbouring
        # person's block and is counted for them instead: one 1899 date silently costs its owner
        # a drug and hands one to the person before them. Measured, not supposed -- a person with
        # first dates in 1899 and 2010 is counted as having one drug before 2020, not two.
        # VUMC is shielded from this because its notebook filters 1900--2035 inside Backend.q;
        # All of Us has no such filter. Drop the offenders and say how many, rather than passing
        # a wrong covariate on quietly.
        keep = (day >= 0) & (day < _STRIDE)
        if not keep.all():
            hi = (_EPOCH + pd.Timedelta(days=_STRIDE - 1)).date()
            print(f"[cox] first_date {int((~keep).sum()):,}행이 표현 범위(1900-01-01 ~ {hi}) "
                  f"밖이라 약물 수 공변량에서 제외했습니다", flush=True)
            pid, day = pid[keep], day[keep]
        self.upid, rank = np.unique(pid, return_inverse=True)
        self.keys = np.sort(rank.astype(np.int64) * _STRIDE + day)
        self.start = np.searchsorted(self.keys, np.arange(len(self.upid), dtype=np.int64) * _STRIDE, "left")

    def count_before(self, persons, index_dates) -> np.ndarray:
        persons = np.asarray(persons)
        day = ((pd.to_datetime(pd.Series(index_dates)) - _EPOCH).dt.days).to_numpy()
        out = np.zeros(len(persons))
        if not len(self.upid):
            return out
        r = np.clip(np.searchsorted(self.upid, persons), 0, len(self.upid) - 1)
        known = self.upid[r] == persons
        pos = np.searchsorted(self.keys, r.astype(np.int64) * _STRIDE + day, "left")
        out[known] = (pos - self.start[r])[known]
        return out


def ingredient_first_dates(be, ingredient_ids=None) -> pd.DataFrame:
    """(person_id, first_date) per person and RxNorm ingredient; same definition as Backend.drug_burden().

    ingredient_ids=None returns every ingredient (the polypharmacy covariate); a list restricts it (competing causes).
    Written in the BigQuery style of aou_analysis.py so that Backend._translate() can move it to the site dialect.
    """
    where = "" if ingredient_ids is None else "WHERE ca.ancestor_concept_id IN ({})".format(
        ", ".join(str(int(c)) for c in ingredient_ids))
    return be.q(f"""
        SELECT de.person_id, MIN(de.drug_exposure_start_date) AS first_date
        FROM `{be.cdr}.drug_exposure` de
        JOIN `{be.cdr}.concept_ancestor` ca
          ON ca.descendant_concept_id = de.drug_concept_id
        JOIN `{be.cdr}.concept` c
          ON c.concept_id = ca.ancestor_concept_id
         AND c.vocabulary_id = 'RxNorm' AND c.concept_class_id = 'Ingredient'
        {where}
        GROUP BY de.person_id, ca.ancestor_concept_id""")


def _z(s: pd.Series) -> pd.Series:
    s = pd.Series(np.asarray(s, dtype=float), index=s.index)
    return ((s - s.mean()) / (s.std() or 1.0)).fillna(0.0)


def baseline_covariates(tau: pd.Series, demo, dm, obs_entry, drug_counter, comp_counter, cm_first: dict) -> pd.DataFrame:
    """The 13 covariate terms of the manuscript, all assessed at the index date (tau: person_id -> date)."""
    idx = tau.index
    X = pd.DataFrame(index=idx)
    X["age_z"] = _z(tau.dt.year - demo.year_of_birth.reindex(idx))
    X["male"] = dm.male.reindex(idx).fillna(0).to_numpy(float)
    X["sex_other"] = dm.sex_other.reindex(idx).fillna(0).to_numpy(float)
    X["race_black"] = dm.race_black.reindex(idx).fillna(0).to_numpy(float)
    X["race_other"] = dm.race_other.reindex(idx).fillna(1).to_numpy(float)   # unknown race is never counted as White
    pre = (tau - pd.to_datetime(obs_entry.reindex(idx))).dt.days.clip(lower=0)
    X["preindex_obs_z"] = _z(pre.fillna(pre.median() if pre.notna().any() else 0.0))
    X["n_drugs_z"] = _z(pd.Series(drug_counter.count_before(idx, tau), index=idx))
    nc = comp_counter.count_before(idx, tau) if comp_counter is not None else np.zeros(len(idx))
    X["n_comp_z"] = _z(pd.Series(nc, index=idx))
    for k, first in cm_first.items():
        X[f"cm_{k}"] = (pd.to_datetime(first.reindex(idx)) <= tau).to_numpy(float)   # diagnosed on or before the index date
    return X


class CoxRunner:
    """Holds what is shared across pairs (first-date counters) and analyses one pair-outcome row at a time."""

    N_PARAMS = 16                                    # 3 exposure terms + 13 covariates; a Cox model has no intercept
    MIN_OVERLAP_EVENTS = MIN_OVERLAP_EVENTS          # events during overlapping exposure needed for the overlap term
    PENALIZER_FALLBACK = 0.1                         # ridge used only when the unpenalised fit diverges

    def __init__(self, be, demo, dm, obs, cm_first, cached=None, cache_key="v1"):
        self.be, self.demo, self.dm, self.obs, self.cm_first = be, demo, dm, obs, cm_first
        self._cached = cached or (lambda name, key, produce: produce())
        self._key = cache_key
        self._drug = None
        self._comp = {}

    def _drug_counter(self):
        if self._drug is None:
            print("[cox] first prescription date of every ingredient (one query, cached) ...", flush=True)
            self._drug = FirstDateCounter(self._cached("cox_drug_first", f"{self._key}-all",
                                                       lambda: ingredient_first_dates(self.be)))
        return self._drug

    def _comp_counter(self, axis, ids):
        if axis not in self._comp:
            ids = sorted(int(c) for c in (ids or []))
            self._comp[axis] = (FirstDateCounter(self._cached(
                f"cox_comp_first_{axis}", f"{self._key}-{axis}-{len(ids)}-{sum(ids)}",
                lambda: ingredient_first_dates(self.be, ids))) if ids else None)
        return self._comp[axis]

    def pair(self, ea, eb, ev, axis, cohort=None, census=False, both_exposed=False, competing_ids=None) -> dict:
        # An axis that resolved to no concept arrives as ev = None. aou_analysis.py handles that
        # case explicitly on the logistic path (`ev.first_ever() ... if ev is not None else`);
        # calling through it here raises AttributeError, and because that happens OUTSIDE the
        # try/except below it escapes pair() and kills the whole 1,066-row loop -- after the
        # expensive first-prescription query has already been paid for. Record the axis as having
        # no events and carry on, which is what the logistic path does.
        if ev is None:
            first_ever = pd.Series(dtype="datetime64[ns]")
            def first_on(p, t):
                return pd.Series(pd.NaT, index=p, dtype="datetime64[ns]")
        else:
            first_ever, first_on = ev.first_ever(), ev.first_on_or_after
        rows, info = build_tv_rows(ea, eb, self.obs.exit, first_ever, first_on, cohort=cohort)
        tau = info.pop("index_date")
        if both_exposed:
            rows = rows[rows.ever_both == 1]
            info["events_total"] = int(rows.event.sum())
            info["events_during_overlap"] = int(rows.loc[rows.O == 1, "event"].sum())
        n_params = self.N_PARAMS          # A(t) and B(t) still vary within the both-drug person-time
        info.update(gate_total_events=5 * n_params, gate_overlap_events=self.MIN_OVERLAP_EVENTS,
                    clears_gate=passes_gate(info, n_params, min_overlap_events=self.MIN_OVERLAP_EVENTS))
        if census:
            return {**info, "status": "census"}
        if not info["clears_gate"]:
            return {**info, "status": "below_gate"}
        tau = tau.reindex(pd.Index(rows.person_id.unique()))
        X = baseline_covariates(tau, self.demo, self.dm, self.obs.entry, self._drug_counter(),
                                self._comp_counter(axis, competing_ids), self.cm_first)
        # An unpenalised Cox fit on a thin overlap cell can diverge; one of the five pairs that
        # cleared the original gate did. The remedy is the same one the logistic path uses for the
        # same reason (Firth): a small ridge keeps the coefficient finite. Fixed in advance rather
        # than chosen per pair, and recorded in the `penalizer` column so every penalised fit is
        # visible in the results table.
        try:
            return {**info, **fit_cox_tv(rows, X)}
        except Exception as err:
            try:
                out = fit_cox_tv(rows, X, penalizer=self.PENALIZER_FALLBACK)
                print(f"[cox] {axis}: unpenalised fit failed ({type(err).__name__}), "
                      f"refitted with penalizer={self.PENALIZER_FALLBACK}", flush=True)
                return {**info, **out, "fallback_from": type(err).__name__}
            except Exception as err2:                                   # one failed fit must not stop a 1,066-row run
                return {**info, "status": f"fit_failed: {type(err2).__name__}: {err2}"[:200],
                        "penalizer": float(self.PENALIZER_FALLBACK)}


def write_results(rows: list, out_dir, scenario: str, census: bool, both_exposed: bool):
    """Bonferroni over the combinations fitted in THIS run, then one CSV next to the logistic outputs."""
    from pathlib import Path
    res = pd.DataFrame(rows)
    if not census and "p" in res.columns:
        ok = res.status == "ok"
        # THE DENOMINATOR IS THE NUMBER THAT CLEARED THE GATE, NOT THE NUMBER THAT FITTED.
        # The census fixes m before any estimate exists; that guarantee is the reason the gate is
        # computed from marginal counts alone. Letting a diverged fit shrink m hands back some of
        # the correction -- measured, not supposed: the first All of Us run cleared five and
        # fitted four, which would have moved the threshold from 0.010 to 0.0125. A pair that
        # failed to fit is a test that was attempted, not a test that was never run.
        m = int(res.clears_gate.sum()) if "clears_gate" in res.columns else int(ok.sum())
        res.loc[ok, "p_bonf"] = np.minimum(1.0, res.loc[ok, "p"] * max(m, 1))
        res["signal"] = ok & (res.hr > 1) & (res.p_bonf < .05)
        _pen = int((res.get("penalizer", pd.Series(0.0, index=res.index)).fillna(0) > 0).sum())
        print(f"[cox] gate {m}, fitted {int(ok.sum())} of {len(res)} rows"
              + (f" ({_pen} penalised)" if _pen else "")
              + f"; Bonferroni denominator m = {m}; signals (HR > 1, P_bonf < 0.05): {int(res.signal.sum())}")
    elif census:
        print(f"[cox] census: {int(res.clears_gate.sum())} of {len(res)} rows clear the gate")
    else:
        print(f"[cox] no row was fitted ({len(res)} rows; see the status column)")
    name = f"cox_{'census' if census else 'results'}_{scenario}{'_bothexp' if both_exposed else ''}.csv"
    out = Path(out_dir) / name
    res.to_csv(out, index=False)
    print(f"[cox] wrote {out}")
    return res


# --------------------------------------------------------------------------------------------- self-test
def _simulate(n=40000, hr_o=2.0, seed=7):
    rng = np.random.default_rng(seed)
    day0 = pd.Timestamp("2015-01-01")
    pid = np.arange(n)
    exit_date = pd.Series(day0 + pd.to_timedelta(np.full(n, 3000), unit="D"), index=pid)

    def spans(prob):
        has = rng.random(n) < prob
        s = rng.integers(0, 2000, n)
        d = rng.integers(30, 600, n)
        return pd.DataFrame({"person_id": pid[has], "start_date": day0 + pd.to_timedelta(s[has], unit="D"),
                             "end_date": day0 + pd.to_timedelta(s[has] + d[has], unit="D")})

    ea, eb = spans(.6), spans(.6)
    x = pd.DataFrame({"x": rng.normal(size=n)}, index=pid)
    never = pd.Series(pd.NaT, index=pid)
    states, _ = build_tv_rows(ea, eb, exit_date, never, lambda p, t: pd.Series(pd.NaT, index=p))
    lin = .2 * states.A + .1 * states.B + np.log(hr_o) * states.O + .3 * states.person_id.map(x.x)
    states["H"] = (1 / 6000) * np.exp(lin) * (states.stop - states.start)
    states["cum"] = states.groupby("person_id").H.cumsum()
    states["target"] = states.person_id.map(pd.Series(rng.exponential(size=n), index=pid))
    hit = states[states.cum >= states.target].groupby("person_id").head(1)
    frac = 1 - (hit.cum - hit.target) / hit.H
    k_event = np.ceil(hit.start + frac * (hit.stop - hit.start)).clip(lower=hit.start + 1).astype(int) - 1
    fa, fb = _first_start(ea), _first_start(eb)
    tau = pd.concat([fa, fb], axis=1).min(axis=1)
    ev_date = pd.Series(tau.reindex(hit.person_id).to_numpy() + pd.to_timedelta(k_event.to_numpy(), unit="D"),
                        index=hit.person_id.to_numpy())
    first_on = lambda p, t: ev_date.reindex(p)                          # noqa: E731 (all events are after tau)
    return ea, eb, exit_date, never, first_on, x


def selftest() -> int:
    hr_true = 2.0
    ea, eb, exit_date, ever, first_on, x = _simulate(hr_o=hr_true)
    rows, info = build_tv_rows(ea, eb, exit_date, ever, first_on)
    assert (rows.stop > rows.start).all() and rows.groupby("person_id").event.sum().max() <= 1
    fit = fit_cox_tv(rows, x)
    info.pop("index_date")
    print("cohort:", info)
    print(f"time-varying Cox     HR = {fit['hr']:.2f} ({fit['ci_lo']:.2f}-{fit['ci_hi']:.2f}), LR P = {fit['p']:.1e}"
          f"   [true HR = {hr_true:.2f}]")
    both = fit_cox_tv(rows[rows.ever_both == 1], x)
    print(f"both-drug restriction HR = {both['hr']:.2f} ({both['ci_lo']:.2f}-{both['ci_hi']:.2f})")

    # What goes wrong with one row per person and a logistic model (the two codings discussed for Fig. 3a).
    import statsmodels.api as sm
    last = rows.groupby("person_id").tail(1).set_index("person_id")
    ever_o = rows.groupby("person_id").O.max()
    for label, o in (("status at end of follow-up", last.O), ("ever overlapped", ever_o.reindex(last.index))):
        X = sm.add_constant(pd.DataFrame({"A": last.A, "B": last.B, "O": o, "x": x.x.reindex(last.index)}))
        try:
            r = sm.Logit(last.event, X.loc[:, X.nunique() > 1].assign(const=1.0)).fit(disp=0)
            print(f"logistic, O = {label:<27s} OR = {np.exp(r.params['O']):.2f}")
        except Exception as err:                                        # perfect separation: O = 1 only ever ends in an event
            print(f"logistic, O = {label:<27s} not estimable ({type(err).__name__})")
    ok = abs(np.log(fit["hr"] / hr_true)) < .15
    print("SELFTEST", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selftest", action="store_true", help="simulate data with a known HR and check that it is recovered")
    raise SystemExit(selftest() if ap.parse_args().selftest else 0)
