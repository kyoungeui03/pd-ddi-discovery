"""empirical_null.py -- Schuemie empirical-null calibration, shared by the MIMIC and AoU venues.

WHY IT IS A MODULE. `ehr_validate.py` (MIMIC) grew its own `fit_null`/`calibrate`; `aou_analysis.py`
has none at all. Two venues that report the same estimand must not calibrate it two different ways,
and the AoU run cannot acquire the machinery by copy-paste without the two drifting the first time
one is fixed. The functions here are lifted VERBATIM from the MIMIC implementation so that turning
calibration on in AoU reproduces the MIMIC arithmetic exactly, not something that resembles it.

THE MODEL (Schuemie MJ, Ryan PB, DuMouchel W, Suchard MA, Madigan D. "Interpreting observational
studies: why empirical calibration is needed to correct p-values." Stat Med 2014;33(2):209-218).

    b_i ~ N(mu, tau^2 + s_i^2)      over pairs that CANNOT interact

`mu` is the systematic error this design makes on a null pair; `tau` is how much that error varies
from pair to pair. A candidate is judged against exp(mu), not against 1. Measured motivation on our
own data: 220 CRESCENDDI negative controls fired at 19.5% at nominal alpha and 6.8% after
Bonferroni, where Bonferroni's guarantee is under one false positive in 220. Bonferroni lowers a
threshold; it cannot move a null that is off-centre.

WHAT A CONTAMINATED PANEL DOES TO YOU, AND IN WHICH DIRECTION. A negative control is an ASSUMPTION
(Lipsitch M, Tchetgen Tchetgen E, Cohen T. "Negative controls: a tool for detecting confounding and
bias in observational studies." Epidemiology 2010;21(3):383-388), never a proven fact -- a pair may
simply be an undiscovered interaction. That is survivable here because of the direction: an
undiscovered ADE is a HARM, so a contaminated control has b_i > 0, which pushes mu UP and tau UP,
which RAISES the bar a candidate must clear and WIDENS its interval. Contamination costs power, not
validity. The dangerous direction would be controls contaminated with PROTECTIVE effects, which is
not the failure mode an unknown ADE produces.

WHY A WALD-TYPE STATISTIC IS LEGITIMATE HERE, THOUGH THE ESTIMATOR REJECTS WALD. Schuemie's model
is defined on (estimate, standard error) pairs, so cal_p is z = |b - mu| / sqrt(s^2 + tau^2) -- a
Wald test, while firth.py deliberately reports a PENALIZED LIKELIHOOD-RATIO p because "Wald loses
all power under separation". The two are reconciled by the EPV gate, not by luck: a pair only
reaches calibration after clearing >= 5 events per parameter in the co-exposed cell, which is far
from separation by construction. Measured on the two MIMIC nephrotoxicity pairs (se 0.021 and
0.057): penalized-LR p 2.3e-170 / 1.5e-20 vs uncalibrated Wald p 3.8e-170 / 7.4e-21 -- the same to
within a factor of two, so the entire distance from 1e-170 to a calibrated 2.1e-04 is the null
subtraction and none of it is the switch of test. Remove or weaken the EPV gate and this stops
being true.

WHAT IT DOES NOT FIX. Calibration removes the AVERAGE systematic error of the design. It does
nothing about confounding specific to one candidate: if two drugs are co-prescribed to sicker
patients in a way the control panel does not share, no panel removes it. Schuemie is explicit about
this and so must any result quoted from these functions.

n_boot > 0 propagates the resampling error of (mu, tau) itself. MEASURED, because it was added on
the theory that the plug-in form is anti-conservative and that theory did not survive: over 40
simulated panels per size, the bootstrap interval was wider than the plug-in one in only 32-60% of
trials and its mean log-width was SMALLER at n >= 30. The two effects cancel -- resampling adds
spread in mu, but the refitted tau^2 falls below the point estimate about as often as above. What
IS real is a downward bias in the tau^2 MLE at very small panels (n=12: 0.076 fitted vs 0.090 true;
n>=30: 0.089 vs 0.090), and the remedy for that is more controls, not this bootstrap. Default 0,
which also keeps the historical MIMIC arithmetic byte-identical.
"""
from __future__ import annotations

import math

import numpy as np


def fit_null(estimates) -> tuple:
    """[(b_i, s_i), ...] from known-null pairs -> (mu, tau2), profile MLE over a tau2 grid.

    The grid starts at exactly 0 so a panel with no over-dispersion returns tau2 = 0 rather than the
    smallest positive grid point, and runs to 25 in log space, which is far past any log-OR spread a
    real panel produces (tau = 5 is an OR spread of e^5).
    """
    b = np.asarray([e[0] for e in estimates], dtype=float)
    s = np.asarray([e[1] for e in estimates], dtype=float)
    if len(b) == 0:
        raise ValueError("fit_null: empty panel")

    # VECTORISED over the grid, not a 401-iteration Python loop. The loop form is what
    # ehr_validate shipped, and it is fine for one fit -- but calibrate(n_boot=...) calls this
    # once per resample, so a 300-replicate bootstrap became 120,000 grid evaluations and did not
    # finish. Same grid, same argmin, same tie-breaking (np.argmin returns the FIRST minimum in
    # both forms), so the returned (mu, tau2) is unchanged; only the time is.
    grid = np.concatenate([[0.0], np.geomspace(1e-4, 25.0, 400)])
    v = grid[:, None] + s[None, :] ** 2                       # [G, n]
    w = 1.0 / v
    mu_g = (b[None, :] * w).sum(axis=1) / w.sum(axis=1)       # [G]
    nll = 0.5 * (np.log(2 * np.pi * v) + (b[None, :] - mu_g[:, None]) ** 2 / v).sum(axis=1)
    tau2 = float(grid[int(np.argmin(nll))])
    w = 1.0 / (tau2 + s ** 2)
    return float((b * w).sum() / w.sum()), tau2


def calibrate(b: float, s: float, mu: float, tau2: float, *,
              n_boot: int = 0, panel=None, seed: int = 0) -> dict:
    """Bias-correct and variance-inflate one estimate against the fitted null.

    n_boot = 0 (default) treats (mu, tau2) as KNOWN, which is what every published MIMIC number
    used. Simulation says that is ADEQUATE for a panel of 30 or more: the tau^2 MLE is close to
    unbiased there (0.089 fitted vs 0.090 true) so the plug-in interval is not meaningfully narrow.

    n_boot > 0 resamples the PANEL (which must then be passed) and refits (mu, tau2) per replicate,
    in the spirit of Schuemie MJ, Hripcsak G, Ryan PB, Madigan D, Suchard MA, "Empirical confidence
    interval calibration for population-level effect estimation," PNAS 2018;115(11):2571-2577.
    DO NOT reach for it expecting a wider, safer interval -- measured, it is wider in only 32-60%
    of panels and slightly narrower on average at n >= 30. It is here so the null's resampling
    error can be INSPECTED, not because it corrects a demonstrated anti-conservatism. Whichever
    form produced a number, say so: the `cal_method` field records it.
    """
    v = s ** 2 + tau2
    est = b - mu
    if n_boot and panel:
        rng = np.random.default_rng(seed)
        pan = list(panel)
        n = len(pan)
        draws = np.empty(n_boot)
        for i in range(n_boot):
            samp = [pan[j] for j in rng.integers(0, n, n)]
            try:
                m_i, t2_i = fit_null(samp)
            except ValueError:
                draws[i] = np.nan
                continue
            draws[i] = (b - m_i) + rng.normal(0.0, math.sqrt(max(s ** 2 + t2_i, 0.0)))
        d = draws[np.isfinite(draws)]
        if len(d) >= max(20, n_boot // 4):
            lo, hi = np.percentile(d, [2.5, 97.5])
            # two-sided p from the resampled null-centred distribution, +1 corrected
            p = 2.0 * min((np.sum(d <= 0) + 1) / (len(d) + 1),
                          (np.sum(d >= 0) + 1) / (len(d) + 1))
            return dict(cal_or=math.exp(est), cal_lo=math.exp(float(lo)),
                        cal_hi=math.exp(float(hi)), cal_p=float(min(p, 1.0)),
                        cal_method=f"bootstrap({len(d)})")
        # too few usable replicates -> fall through to the analytic form rather than report nothing
    z = abs(est) / math.sqrt(v)
    return dict(cal_or=math.exp(est), cal_lo=math.exp(est - 1.96 * math.sqrt(v)),
                cal_hi=math.exp(est + 1.96 * math.sqrt(v)),
                cal_p=math.erfc(z / math.sqrt(2)), cal_method="analytic")


def bonferroni(p, m: int):
    """Corrected p against a denominator that must be the number of tests ACTUALLY run.

    Accepts a scalar OR an array. It used to `float(...)` the result, which made it scalar-only and
    is why aou_analysis kept a second, vectorised copy of this function -- two implementations of a
    multiple-testing correction in one study is exactly the kind of divergence that is invisible
    until the two disagree. A scalar in still gives a float out, so every existing caller is
    unaffected.
    """
    out = np.clip(np.asarray(p, float) * m, 0.0, 1.0)
    return float(out) if out.ndim == 0 else out


def bh(p):
    """Benjamini-Hochberg q, input order preserved, NaN passed through.

    REPORTED BESIDE BONFERRONI, NOT INSTEAD OF IT, and the gap between them is itself informative.
    Bonferroni bounds the chance of even ONE false claim across all tests -- the right guarantee if
    each pair will be read as an individual finding, and what Duke et al. (2012) and Jeong et al.
    (2025) used. BH bounds the EXPECTED PROPORTION of false claims among those declared -- the right
    guarantee if the output is read as a prioritised list to follow up, which is what this is. BH is
    the more powerful of the two and will never declare fewer.

    Which one governs is deliberately NOT decided here: both columns are written out and the choice
    is made once, in writing, before the results are read. NaN p are excluded from m and returned
    as NaN. (Rationale moved here from aou_analysis when its duplicate copy was removed.)
    """
    p = np.asarray(p, dtype=float)
    q = np.full(p.shape, np.nan)
    idx = np.nonzero(np.isfinite(p))[0]
    if idx.size == 0:
        return q
    o = idx[np.argsort(p[idx], kind="mergesort")]
    n = len(o)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        prev = min(prev, p[o[i]] * n / (i + 1))
        q[o[i]] = prev
    return q


def mde(mu: float, tau2: float) -> float:
    """Smallest OR this design can call significant EVEN WITH AN INFINITE COHORT.

    Significance needs |b - mu| > 1.96*sqrt(s^2 + tau^2). As n grows s -> 0 but tau does NOT: it is
    the spread of the systematic error across pairs, not sampling noise. So the floor converges to
    exp(mu + 1.96*tau) and no amount of data lowers it. Measured on MIMIC: 2.16 bleeding, 1.81
    hyperkalemia, 1.44 nephrotoxicity -- which is why warfarin+aspirin, a textbook interaction, is
    not confirmable there. Print it before a venue is trusted, not after it disappoints.
    """
    return math.exp(mu + 1.96 * math.sqrt(tau2))


def selftest() -> int:
    fails = []
    rng = np.random.default_rng(20260815)

    # 1. recover a planted (mu, tau)
    for true_mu, true_tau in ((0.0, 0.10), (0.55, 0.30), (-0.2, 0.0)):
        s = rng.uniform(0.08, 0.30, 60)
        b = rng.normal(true_mu, np.sqrt(true_tau ** 2 + s ** 2))
        mu, tau2 = fit_null(list(zip(b, s)))
        if abs(mu - true_mu) > 0.12 or abs(math.sqrt(tau2) - true_tau) > 0.15:
            fails.append(f"fit_null({true_mu},{true_tau}) -> ({mu:.3f},{math.sqrt(tau2):.3f})")

    # 2. an estimate sitting ON the null must not be significant; one far above must be
    mu, tau2 = 0.55, 0.09
    near = calibrate(0.60, 0.15, mu, tau2)
    far = calibrate(1.60, 0.15, mu, tau2)
    if not (near["cal_p"] > 0.05 and near["cal_lo"] < 1.0):
        fails.append(f"near-null called significant: {near}")
    if not (far["cal_p"] < 0.05 and far["cal_lo"] > 1.0):
        fails.append(f"far-from-null called non-significant: {far}")

    # 3. CONTAMINATION IS CONSERVATIVE -- the claim the module docstring rests on, tested.
    s = rng.uniform(0.1, 0.25, 40)
    clean = list(zip(rng.normal(0.0, np.sqrt(0.01 + s ** 2)), s))
    dirty = clean[:34] + [(1.2, 0.2)] * 6          # six hidden true harms in the panel
    mu_c, t_c = fit_null(clean)
    mu_d, t_d = fit_null(dirty)
    if not (mu_d > mu_c and t_d >= t_c):
        fails.append(f"contamination did not raise the bar: clean({mu_c:.3f},{t_c:.4f}) "
                     f"dirty({mu_d:.3f},{t_d:.4f})")
    pc = calibrate(0.9, 0.2, mu_c, t_c)["cal_p"]
    pd_ = calibrate(0.9, 0.2, mu_d, t_d)["cal_p"]
    if not pd_ > pc:
        fails.append(f"contaminated panel made a candidate EASIER to confirm ({pd_:.4f} < {pc:.4f})")

    # 4. the bootstrap path must RUN and return a sane interval. It is deliberately NOT asserted
    #    to be wider than the plug-in form -- measured, it is not (see calibrate's docstring), and
    #    a test that demanded it would be encoding a belief the simulation refuted.
    small = [(float(x), 0.2) for x in rng.normal(0.3, 0.28, 12)]
    mu_s, t_s = fit_null(small)
    a_ = calibrate(1.0, 0.2, mu_s, t_s)
    b_ = calibrate(1.0, 0.2, mu_s, t_s, n_boot=400, panel=small, seed=1)
    if not b_["cal_method"].startswith("bootstrap"):
        fails.append("bootstrap fell back to analytic on a usable panel")
    if not (0 < b_["cal_lo"] < b_["cal_or"] < b_["cal_hi"] and 0 <= b_["cal_p"] <= 1):
        fails.append(f"bootstrap returned an ill-formed interval: {b_}")
    if abs(b_["cal_or"] - a_["cal_or"]) > 1e-12:
        fails.append("bootstrap moved the point estimate; it must only change the interval/p")
    # a panel too small to resample must degrade to analytic rather than emit noise
    if calibrate(1.0, 0.2, 0.0, 0.01, n_boot=5, panel=small)["cal_method"] != "analytic":
        fails.append("tiny n_boot did not fall back to analytic")

    # 5. multiplicity, against the closed form
    pv = np.array([0.001, 0.008, 0.02, 0.04, 0.9])
    if [round(bonferroni(p, 5), 6) for p in pv] != [0.005, 0.04, 0.1, 0.2, 1.0]:
        fails.append("bonferroni")
    q = bh(pv)
    if not np.allclose(q, [0.005, 0.02, 0.0333333, 0.05, 0.9], atol=1e-6):
        fails.append(f"bh values {q}")
    if not (np.all(np.diff(q) >= -1e-12) and np.all(q <= 1.0) and np.all(q >= pv - 1e-12)):
        fails.append("bh monotone / bounds")
    if not np.isnan(bh([0.01, np.nan, 0.02])[1]):
        fails.append("bh NaN passthrough")

    # 6. mde is driven by tau, not by precision
    if not (mde(0.0, 0.0) == 1.0 and mde(0.1, 0.25) > mde(0.1, 0.01)):
        fails.append("mde")

    print("empirical_null selftest " + ("OK" if not fails else "FAILED"))
    for f in fails:
        print("   !", f)
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(selftest())
