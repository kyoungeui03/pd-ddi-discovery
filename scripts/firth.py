"""Firth penalized logistic regression, numpy only.

WHY THIS AND NOT PLAIN LOGISTIC REGRESSION. The quantity we test is the A:B interaction term, and
the cell that identifies it -- patients exposed to both drugs who then had the event -- is the
smallest cell in the design. Measured on our own MIMIC run: the median event count in the co-exposed
cell is 1, and 93% of estimable candidate tests fall below 5 events per variable. In that regime
ordinary maximum likelihood does not merely lose precision, it breaks: when the co-exposed cell has
zero events the likelihood is monotone in beta_AB and the MLE diverges. That is where our
`b = 12.2, se = 332.8, OR = 195822` fits came from -- not outliers, but the expected behaviour of
MLE under separation.

Firth (1993, Biometrika 80:27-38) removes the O(1/n) bias of the MLE by penalising the likelihood
with Jeffreys prior:

    l*(beta) = l(beta) + 0.5 * log |I(beta)|

which is equivalent to solving the modified score equation

    U*(beta)_j = sum_i [ y_i - pi_i + h_i (0.5 - pi_i) ] x_ij

with h_i the i-th leverage of H = W^(1/2) X (X'WX)^(-1) X' W^(1/2), W = diag(pi(1-pi)).
Heinze & Schemper (2002, Stat Med 21:2409-2419) showed this always yields finite estimates under
separation, which is exactly the failure mode above. Jeong et al. (Clin Pharmacol Ther 2025;
117:1078-1087) use Firth for the same reason on the same kind of DDI-SADR test.

INFERENCE IS BY PENALIZED LIKELIHOOD RATIO, NOT WALD. Under separation the Wald standard error is
enormous and the Wald test loses all power -- the same pathology in a different coat. The penalized
LR statistic 2[l*(full) - l*(beta_j fixed at 0)] ~ chi2_1 is what `logistf` reports and what is used
here. Intervals are profile penalized-likelihood intervals for the same reason: a symmetric Wald
interval around a Firth estimate is not the interval the test corresponds to.
"""
from __future__ import annotations
import math

import numpy as np

CHI2_1_95 = 3.841458820694124          # qchisq(0.95, 1)


def _expit(eta):
    """Numerically stable logistic. The naive 1/(1+exp(-eta)) overflows for large |eta|, which is
    routine here: under separation the fit walks out to eta of several hundred before the penalty
    pulls it back. The result of the naive form is still correct in the limit, but it raises and
    the intermediate inf can poison a downstream product."""
    eta = np.asarray(eta, float)
    out = np.empty_like(eta)
    pos = eta >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-eta[pos]))
    e = np.exp(eta[~pos])
    out[~pos] = e / (1.0 + e)
    return out


def _loglik_pen(X, y, beta):
    """l*(beta) = sum[y*eta - log(1+e^eta)] + 0.5*log|X'WX|."""
    eta = X @ beta
    # log(1+exp(eta)) computed stably
    ll = float(np.sum(y * eta - np.logaddexp(0.0, eta)))
    pi = _expit(eta)
    w = pi * (1.0 - pi)
    XWX = X.T @ (X * w[:, None])
    sign, logdet = np.linalg.slogdet(XWX)
    if sign <= 0:
        return -np.inf
    return ll + 0.5 * logdet


def _fit(X, y, fixed=None, max_iter=200, tol=1e-8, start=None):
    """Newton-Raphson on the modified score, with step-halving.

    `fixed` = (index, value) holds one coefficient at a value and profiles over the rest; this is
    how the reduced model for the LR test and the profile interval are obtained."""
    n, p = X.shape
    # Warm start. The profile interval refits the model ~120 times on the same data with only
    # beta_j moved, so restarting from zero each time repeats the entire descent every time. On a
    # 250k-row All of Us cohort that is the difference between minutes and hours per pair.
    beta = np.zeros(p) if start is None else np.asarray(start, float).copy()
    if fixed is not None:
        beta[fixed[0]] = fixed[1]
    free = np.array([j for j in range(p) if fixed is None or j != fixed[0]])
    ll = _loglik_pen(X, y, beta)
    for _ in range(max_iter):
        eta = X @ beta
        pi = _expit(eta)
        w = pi * (1.0 - pi)
        w = np.clip(w, 1e-12, None)
        XWX = X.T @ (X * w[:, None])
        try:
            XWX_inv = np.linalg.pinv(XWX)
        except np.linalg.LinAlgError:
            break
        # leverages h_i = w_i * x_i' (X'WX)^-1 x_i
        #
        # TWO STEPS, NOT ONE einsum. `np.einsum("ij,jk,ik->i", X, A, X)` cannot dispatch to BLAS --
        # it walks the three-index contraction elementwise -- and this line runs once per Newton
        # iteration, of which the profile interval requests ~120 fits per test. Splitting it into
        # a gemm (X @ A, 402,883x17 by 17x17) and a row-wise dot is 12x faster at cohort scale
        # (243 ms -> 20 ms measured) and agrees to 1.4e-15 relative, i.e. to floating point.
        h = w * np.einsum("ij,ij->i", X @ XWX_inv, X)
        U = X.T @ (y - pi + h * (0.5 - pi))
        if len(free) == 0:
            break
        step = XWX_inv[np.ix_(free, free)] @ U[free]
        if not np.all(np.isfinite(step)):
            break
        # step-halving: never accept a move that lowers the penalized likelihood
        ok = False
        for _h in range(30):
            cand = beta.copy()
            cand[free] = beta[free] + step
            ll_new = _loglik_pen(X, y, cand)
            if np.isfinite(ll_new) and ll_new >= ll - 1e-12:
                ok = True
                break
            step = step / 2.0
        if not ok:
            break
        delta = float(np.max(np.abs(cand - beta)))
        beta, ll = cand, ll_new
        if delta < tol:
            break
    return beta, ll


def _se(X, y, beta):
    """Wald SE from the penalized information. Reported for the effect size only -- the p-value
    and the interval come from the penalized likelihood, not from this."""
    eta = X @ beta
    pi = _expit(eta)
    w = np.clip(pi * (1.0 - pi), 1e-12, None)
    XWX = X.T @ (X * w[:, None])
    try:
        cov = np.linalg.pinv(XWX)
    except np.linalg.LinAlgError:
        return np.full(X.shape[1], np.nan)
    d = np.diag(cov)
    return np.sqrt(np.clip(d, 0.0, None))


def _covmat(X, y, beta):
    """벌점 정보행렬의 역행렬. _se 가 대각만 쓰는 그 행렬 전체다.

    RERI 는 세 계수(beta_A, beta_B, beta_AB)의 비선형 함수이므로 델타법에 그 3x3 블록이 필요하다.
    대각만으로는 계산할 수 없다 -- 공분산을 0으로 두면 분산이 틀리고, 세 계수는 같은 적합에서
    나왔으므로 상관이 0 일 이유가 없다."""
    X = np.asarray(X, float)
    pi = _expit(X @ np.asarray(beta, float))
    w = np.clip(pi * (1.0 - pi), 1e-12, None)
    try:
        return np.linalg.pinv(X.T @ (X * w[:, None]))
    except np.linalg.LinAlgError:
        return np.full((X.shape[1], X.shape[1]), np.nan)


def _profile_ci(X, y, j, beta_hat, ll_full, lo_hi=(-30.0, 30.0)):
    """Profile penalized-likelihood interval: the beta_j where 2[l*(hat) - l*(beta_j)] = 3.8415."""
    # Warm start from the UNCONSTRAINED estimate, the same point for every probe -- never from the
    # previous probe. Bisection jumps between distant beta_j values, so carrying state forward
    # starts a near probe from a far constrained optimum; since _fit only accepts steps that
    # improve the penalized likelihood *relative to its start*, it then stalls there and returns a
    # too-low l*, which inflates the deviance and moves the interval boundary. Measured: rolling
    # warm starts dropped interval/p-value agreement from 60/60 to 20/60. beta_hat is close to
    # every constrained optimum and is path-independent, so it keeps the speedup without the bias.
    b0 = np.asarray(beta_hat, float)

    def dev(b):
        _, ll = _fit(X, y, fixed=(j, b), start=b0)
        return 2.0 * (ll_full - ll) - CHI2_1_95

    out = []
    for direction, bound in ((-1.0, lo_hi[0]), (1.0, lo_hi[1])):
        lo, hi = beta_hat[j], bound
        if dev(hi) < 0:                     # never crosses inside the search range
            out.append(direction * np.inf)
            continue
        for _ in range(60):        # bisection on a <=60-wide bracket: 60 halvings is far past 1e-6
            mid = 0.5 * (lo + hi)
            if dev(mid) < 0:
                lo = mid
            else:
                hi = mid
            if abs(hi - lo) < 1e-6:
                break
        out.append(0.5 * (lo + hi))
    return out[0], out[1]


def firth_logit(X, y, test_idx, ci=True, want_cov=False):
    """Fit Firth logistic regression and test coefficient `test_idx` by penalized LR.

    X must already include the intercept column. Returns a dict:
        beta       Firth estimate of the tested coefficient (log OR)
        se         Wald SE from the penalized information (effect-size reporting only)
        plr        penalized likelihood ratio statistic, ~chi2_1 under H0
        p          two-sided p-value from the penalized LR
        ci_lo/hi   profile penalized-likelihood 95% interval
        converged  whether both the full and reduced fits produced a finite penalized likelihood
        beta_all   (want_cov) 전체 계수 벡터
        cov        (want_cov) 그 계수들의 공분산 행렬
    """
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    beta, ll_full = _fit(X, y)
    _, ll_red = _fit(X, y, fixed=(test_idx, 0.0), start=beta)
    plr = 2.0 * (ll_full - ll_red)
    plr = float(max(plr, 0.0))             # numerical noise can make this slightly negative
    p = math.erfc(math.sqrt(plr / 2.0))    # P(chi2_1 > plr), two-sided by construction
    se = _se(X, y, beta)
    out = dict(beta=float(beta[test_idx]), se=float(se[test_idx]), plr=plr, p=float(p),
               converged=bool(np.isfinite(ll_full) and np.isfinite(ll_red)))
    if want_cov:
        # 전체 계수 벡터와 공분산. 호출자가 AB 이외의 계수를 조합해야 할 때만 요청한다
        # (RERI). 17x17 float64 = 2.3 KB 이므로 비용은 없지만, 기본으로 돌려주면 이 함수의
        # 반환값이 무엇인지가 흐려지므로 명시적으로 켠다.
        out["beta_all"] = np.asarray(beta, float)
        out["cov"] = _covmat(X, y, beta)
    if ci:
        lo, hi = _profile_ci(X, y, test_idx, beta, ll_full)
        out["ci_lo"], out["ci_hi"] = float(lo), float(hi)
    return out


def mle_logit(X, y, test_idx):
    """Unpenalised MLE by IRLS, for side-by-side comparison in the smoke tests. Diverges under
    separation, which is the point of showing it."""
    X = np.asarray(X, float); y = np.asarray(y, float)
    beta = np.zeros(X.shape[1])
    for _ in range(100):
        eta = X @ beta
        pi = _expit(eta)
        w = np.clip(pi * (1 - pi), 1e-12, None)
        XWX = X.T @ (X * w[:, None])
        try:
            step = np.linalg.pinv(XWX) @ (X.T @ (y - pi))
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(step)):
            break
        beta = beta + step
        if np.max(np.abs(step)) < 1e-10:
            break
    se = _se(X, y, beta)
    return float(beta[test_idx]), float(se[test_idx])
