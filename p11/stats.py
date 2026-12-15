"""Student's t quantiles and delete-one-recording jackknife-t intervals.

Recordings are the resampling unit. Intervals are delete-one-recording jackknife intervals with t quantiles on R - 1
degrees of freedom (``jackknife_t``, ``jackknife_values``, ``jackknife_fn``); ratios are handled on the log scale.
"""
import functools
import math

import numpy as np


# Student's t without scipy (the base environment can lack it)
def _betacf(a, b, x, itmax=300, eps=3e-16):
    """Continued fraction of the incomplete beta function (modified Lentz)."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = tiny if abs(d) < tiny else d
    d = 1.0 / d
    h = d
    for m in range(1, itmax + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = tiny if abs(d) < tiny else d
        c = 1.0 + aa / c
        c = tiny if abs(c) < tiny else c
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = tiny if abs(d) < tiny else d
        c = 1.0 + aa / c
        c = tiny if abs(c) < tiny else c
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betainc(a, b, x):
    """Regularised incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    ln = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    front = math.exp(ln)
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def t_cdf(t, df):
    """Distribution function of Student's t."""
    x = df / (df + t * t)
    tail = 0.5 * _betainc(0.5 * df, 0.5, x)
    return 1.0 - tail if t > 0 else tail


def t_ppf(p, df):
    """Quantile of Student's t (bisection on t_cdf)."""
    if not 0.0 < p < 1.0:
        raise ValueError("p must lie strictly between 0 and 1")
    if p == 0.5:
        return 0.0
    if p < 0.5:
        return -t_ppf(1.0 - p, df)
    lo, hi = 0.0, 1.0
    while t_cdf(hi, df) < p:
        hi *= 2.0
        if hi > 1e12:
            break
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# ------------------------------------------------------------------------------------------------------ jackknife-t
@functools.lru_cache(maxsize=1024)
def _t_quantile(p, df):
    """t_ppf cached per (p, df): jackknife intervals of one analysis share a handful of degrees of freedom."""
    return t_ppf(p, df)


def _insufficient(level, log, R, n_ok, est=np.nan, why=""):
    try:
        est = float(est)
    except (TypeError, ValueError):
        est = np.nan
    return dict(est=est, lo=np.nan, hi=np.nan, se=np.nan, df=int(max(R - 1, 0)), level=float(level),
                R=int(R), n_ok=int(n_ok), log=bool(log), log_est=np.nan, log_se=np.nan, status="insufficient",
                why=why)


def jackknife_values(theta_full, theta_loo, level=0.95, log=False, min_recs=3):
    """Delete-one-recording jackknife interval from precomputed values.

    theta_full: the statistic on every recording; theta_loo: (R,) the statistic with recording r left out.
    se_J = sqrt((R - 1) / R * sum_r (theta_(-r) - mean)^2) over the finite leave-one-out values; df = R - 1; the
    interval is theta_full +- t_(1 - (1 - level) / 2, R - 1) * se_J, centred at the full-data estimate.
    log=True: the interval is built for log(theta) and transformed back (ratios); theta_full must be positive, and a
    non-positive leave-one-out value counts as non-finite. ``se`` is always the jackknife standard error on the scale
    of ``est``; ``log_se`` is the one on the log scale (p-values of ratios use log_est and log_se).
    Status "insufficient" when R < min_recs, when fewer than R - 1 leave-one-out values are finite or when the
    full-data value is not finite (log=True: not positive)."""
    loo = np.asarray(theta_loo, dtype=float).reshape(-1)
    R = int(loo.size)
    try:
        full = float(theta_full)
    except (TypeError, ValueError):
        full = np.nan
    if R < int(min_recs):
        return _insufficient(level, log, R, 0, full, "fewer than {} recordings".format(min_recs))
    with np.errstate(all="ignore"):
        if log:
            if not (np.isfinite(full) and full > 0):
                return _insufficient(level, log, R, 0, full, "statistic not positive on the full data")
            vals = np.where(loo > 0, np.log(np.where(loo > 0, loo, 1.0)), np.nan)
            centre = math.log(full)
        else:
            if not np.isfinite(full):
                return _insufficient(level, log, R, 0, full, "statistic not finite on the full data")
            vals = loo
            centre = full
        ok = np.isfinite(vals)
        n_ok = int(ok.sum())
        if n_ok < R - 1:
            return _insufficient(level, log, R, n_ok, full, "{} of {} leave-one-out values finite".format(n_ok, R))
        v = vals[ok]
        se_t = float(np.sqrt((R - 1) / R * np.sum((v - v.mean()) ** 2)))
        df = R - 1
        q = _t_quantile(1.0 - (1.0 - float(level)) / 2.0, int(df))
        lo_t, hi_t = centre - q * se_t, centre + q * se_t
        if log:
            raw = loo[ok & np.isfinite(loo)]
            se_raw = float(np.sqrt((R - 1) / R * np.sum((raw - raw.mean()) ** 2))) if raw.size else np.nan
            return dict(est=full, lo=float(math.exp(lo_t)), hi=float(math.exp(hi_t)), se=se_raw, df=int(df),
                        level=float(level), R=R, n_ok=n_ok, log=True, log_est=float(centre), log_se=se_t,
                        status="ok", theta_loo=[float(x) for x in loo])
    return dict(est=full, lo=float(lo_t), hi=float(hi_t), se=se_t, df=int(df), level=float(level), R=R, n_ok=n_ok,
                log=False, log_est=float(math.log(full)) if full > 0 else np.nan, log_se=np.nan, status="ok",
                theta_loo=[float(x) for x in loo])


def jackknife_t(sums, stat, level=0.95, log=False, min_recs=3):
    """Jackknife-t interval of a statistic of per-recording sums (ratios of sums, means, slopes through the origin).

    sums: {name: (R,) per-recording sums} in one recording order. stat maps a dict of totals to the statistic. It is
    called once with np.float64 totals and once with arrays of shape (R,) whose element r is the total minus recording
    r (the leave-one-out totals); division by zero gives nan. Returns the dict of jackknife_values plus the
    per-recording count R."""
    arrs = {k: np.asarray(v, dtype=float).reshape(-1) for k, v in sums.items()}
    lens = set(len(v) for v in arrs.values())
    if len(lens) > 1:
        raise ValueError("jackknife_t: per-recording sums of different lengths {}".format(sorted(lens)))
    R = lens.pop() if lens else 0
    with np.errstate(all="ignore"):
        tot = {k: np.float64(np.sum(v)) for k, v in arrs.items()}
        est = stat(tot)
        if R:
            loo = np.asarray(stat({k: tot[k] - v for k, v in arrs.items()}), dtype=float).reshape(-1)
            if loo.size == 1 and R > 1:
                loo = np.full(R, float(loo[0]))
        else:
            loo = np.zeros(0)
    return jackknife_values(est, loo, level=level, log=log, min_recs=min_recs)


def jackknife_fn(recs, fn, level=0.95, log=False, min_recs=3):
    """Jackknife-t interval of a statistic that needs a refit: fn(kept) is called with the sorted list of distinct
    recordings and with each list missing one recording. Returns the dict of jackknife_values plus ``recs``."""
    rr = sorted(set(recs))
    with np.errstate(all="ignore"):
        full = fn(list(rr))
        if len(rr) < int(min_recs):
            out = _insufficient(level, log, len(rr), 0, full, "fewer than {} recordings".format(min_recs))
        else:
            loo = np.asarray([fn([x for x in rr if x != r]) for r in rr], dtype=float)
            out = jackknife_values(full, loo, level=level, log=log, min_recs=min_recs)
    out["recs"] = list(rr)
    return out
