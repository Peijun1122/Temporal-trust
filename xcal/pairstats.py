"""Paired per-recording statistics of the xbase follow-up (exploratory, not a gate): the sign test and the Wilcoxon
signed-rank test of per-recording differences, Holm-adjusted p-values, and the mean of per-recording values with a
t-interval (recording-equal weighting).

Library module, no I/O; xcal/baselines.py and xscripts/xbase_run.py call it.
  sign_test(d)        two-sided exact binomial test of the signs (zeros dropped)
  wilcoxon(d)         two-sided signed-rank test: exact null distribution without ties and n <= EXACT_MAX, else the
                      normal approximation with the tie correction and a continuity correction of 0.5
  holm(pvals)         Holm step-down adjusted p-values (monotone; nan entries stay nan and are not counted)
  mean_iv(x, level)   mean of the finite values with a t-interval (df = n - 1); status insufficient below 3 values
  paired(a, b, level) the three above for d = b - a over the recordings where both are finite
numpy and p11.stats only, Python 3.8 compatible.
"""
import math

import numpy as np

from p11 import stats as _S

EXACT_MAX = 60
NAN = float("nan")


def _finite(x):
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    return x[np.isfinite(x)]


def _binom_cdf(k, n):
    """P(X <= k) for X ~ Binomial(n, 1/2), exact (integer arithmetic)."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    return float(sum(math.comb(n, i) for i in range(int(k) + 1))) / float(2 ** n)


def sign_test(d, zero_tol=0.0):
    """Two-sided exact sign test of the finite values of d; |d| <= zero_tol counts as a tie and is dropped.
    Returns {n_pos, n_neg, n_zero, n, p} (p nan without a non-zero value)."""
    x = _finite(d)
    pos, neg = int((x > zero_tol).sum()), int((x < -zero_tol).sum())
    n = pos + neg
    p = NAN if n == 0 else min(1.0, 2.0 * _binom_cdf(min(pos, neg), n))
    return {"n_pos": pos, "n_neg": neg, "n_zero": int(len(x) - n), "n": n, "p": p}


def _ranks(a):
    """Midranks (1-based) of a and the tie groups' sizes."""
    a = np.asarray(a, dtype=np.float64)
    o = np.argsort(a, kind="mergesort")
    r = np.empty(len(a), dtype=np.float64)
    ties = []
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and a[o[j + 1]] == a[o[i]]:
            j += 1
        r[o[i:j + 1]] = (i + j) / 2.0 + 1.0
        if j > i:
            ties.append(j - i + 1)
        i = j + 1
    return r, ties


def _exact_counts(n):
    """counts[w] = number of subsets of {1..n} with sum w (the null distribution of W+ times 2^n)."""
    top = n * (n + 1) // 2
    c = [0] * (top + 1)
    c[0] = 1
    for k in range(1, n + 1):
        for w in range(top, k - 1, -1):
            c[w] += c[w - k]
    return c


def wilcoxon(d, zero_tol=0.0, exact_max=EXACT_MAX):
    """Two-sided Wilcoxon signed-rank test of the finite values of d (|d| <= zero_tol dropped). Exact null
    distribution when there are no tied |d| and n <= exact_max; else the normal approximation with the tie
    correction and a continuity correction. Returns {n, w_plus, w_minus, p, method}."""
    x = _finite(d)
    x = x[np.abs(x) > zero_tol]
    n = int(len(x))
    if n == 0:
        return {"n": 0, "w_plus": NAN, "w_minus": NAN, "p": NAN, "method": "none"}
    r, ties = _ranks(np.abs(x))
    wp = float(r[x > 0].sum())
    wm = float(r[x < 0].sum())
    if not ties and n <= exact_max:
        c = _exact_counts(n)
        tot = float(2 ** n)
        w = int(round(wp))
        lo = sum(c[:w + 1]) / tot
        hi = sum(c[w:]) / tot
        return {"n": n, "w_plus": wp, "w_minus": wm, "p": min(1.0, 2.0 * min(lo, hi)), "method": "exact"}
    mean = n * (n + 1) / 4.0
    var = n * (n + 1) * (2 * n + 1) / 24.0 - sum(t ** 3 - t for t in ties) / 48.0
    if var <= 0:
        return {"n": n, "w_plus": wp, "w_minus": wm, "p": 1.0, "method": "normal"}
    z = (abs(wp - mean) - 0.5) / math.sqrt(var)
    p = min(1.0, math.erfc(max(z, 0.0) / math.sqrt(2.0)))
    return {"n": n, "w_plus": wp, "w_minus": wm, "p": p, "method": "normal"}


def holm(pvals):
    """Holm step-down adjusted p-values in the input order; nan (or None) entries stay nan and do not count."""
    p = np.asarray([NAN if v is None else float(v) for v in pvals], dtype=np.float64)
    out = np.full(len(p), NAN)
    idx = [i for i in range(len(p)) if np.isfinite(p[i])]
    m = len(idx)
    run = 0.0
    for rank, i in enumerate(sorted(idx, key=lambda j: p[j])):
        run = max(run, min(1.0, (m - rank) * p[i]))
        out[i] = run
    return [float(v) for v in out]


def mean_iv(x, level=0.95, min_n=3):
    """Mean of the finite values with a t-interval (df = n - 1): {est, lo, hi, se, df, level, n, status}."""
    v = _finite(x)
    n = int(len(v))
    est = float(v.mean()) if n else NAN
    if n < min_n:
        return {"est": est, "lo": NAN, "hi": NAN, "se": NAN, "df": max(n - 1, 0), "level": float(level), "n": n,
                "status": "insufficient"}
    se = float(v.std(ddof=1) / math.sqrt(n))
    q = _S.t_ppf(1.0 - (1.0 - float(level)) / 2.0, n - 1)
    return {"est": est, "lo": est - q * se, "hi": est + q * se, "se": se, "df": n - 1, "level": float(level), "n": n,
            "status": "ok"}


def paired(a, b, level=0.95):
    """Per-recording paired comparison of b against a (d = b - a) over the recordings where both are finite:
    {'n', 'mean' (mean_iv of d), 'sign' (sign_test), 'wilcoxon'}."""
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    ok = np.isfinite(a) & np.isfinite(b)
    d = b[ok] - a[ok]
    return {"n": int(ok.sum()), "mean": mean_iv(d, level), "sign": sign_test(d), "wilcoxon": wilcoxon(d)}
