"""Recording-clustered bootstrap, jackknife-t intervals, p-values, naming rules and random-effects summaries.

Recordings are the resampling unit. ``resample_plan`` draws the bootstrap samples once per dataset so that every cell
on that dataset uses the same recordings in each replicate (joint resampling across detectors).

Confirmatory intervals (contract 9.2, preregistration section 7) are delete-one-recording jackknife intervals with
t quantiles on R - 1 degrees of freedom (``jackknife_t``, ``jackknife_values``, ``jackknife_fn``); ratios are handled on
the log scale. Detectors are named by Holm's step-down rule, PE4 by Hochberg's step-up rule (``gate_b_rule``) and PE2
by the sequentially rejective graph over frame ages (``graph_sequence``). The percentile bootstrap stays for threshold
crossings and display only.
"""
import functools
import math
from statistics import NormalDist

import numpy as np


# Student's t without scipy (the base environment on the server can lack it)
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


def resample_plan(recs, B=2000, seed=20261124):
    recs = np.asarray(sorted(set(recs)))
    rng = np.random.default_rng(seed)
    return recs, [recs[rng.integers(0, len(recs), len(recs))] for _ in range(B)]


_COUNTS = {}


def plan_counts(plan):
    """(B, R) matrix: how often each recording of plan[0] occurs in each replicate (cached per plan)."""
    recs, samples = plan
    key = id(samples)
    C = _COUNTS.get(key)
    if C is None or C.shape != (len(samples), len(recs)):
        idx = {r: i for i, r in enumerate(recs)}
        C = np.zeros((len(samples), len(recs)))
        for b, smp in enumerate(samples):
            for x in smp:
                C[b, idx[x]] += 1
        _COUNTS[key] = C
    return C


def rec_sums(tab_rec, recs, **values):
    """Per-recording sums (in the order of recs) of row values; non-finite values and unknown recordings are left out."""
    idx = {r: i for i, r in enumerate(recs)}
    codes = np.array([idx.get(r, -1) for r in tab_rec], dtype=int)
    out = {}
    for name, v in values.items():
        v = np.asarray(v, dtype=float)
        ok = (codes >= 0) & np.isfinite(v)
        out[name] = np.bincount(codes[ok], weights=v[ok], minlength=len(recs)).astype(float)
    return out


def sum_bootstrap(sums, stat, plan, level=0.95):
    """Recording bootstrap of a statistic of per-recording sums (ratios of sums, means, lag fractions): the replicate
    sums are the counts of each recording in the replicate times its sums, which is what resampling the rows of the
    recordings with multiplicity gives, without touching the rows. stat maps a dict of sums (scalars, or arrays over
    the replicates) to the statistic."""
    C = plan_counts(plan)
    with np.errstate(all="ignore"):
        # numpy scalars, so an empty stratum gives nan instead of a ZeroDivisionError
        est = float(stat({k: np.float64(np.sum(v)) for k, v in sums.items()}))
        reps = np.asarray(stat({k: C @ v for k, v in sums.items()}), dtype=float).reshape(-1)
    ok = reps[np.isfinite(reps)]
    a = (1 - level) / 2
    if len(ok) < 10:
        return dict(est=est, lo=np.nan, hi=np.nan, se=np.nan, n_ok=int(len(ok)))
    return dict(est=est, lo=float(np.quantile(ok, a)), hi=float(np.quantile(ok, 1 - a)),
                se=float(np.std(ok, ddof=1)), n_ok=int(len(ok)))


def _rows_for(tab_rec, sample):
    """Row indices for a bootstrap sample of recordings (with multiplicity)."""
    by = {}
    for i, r in enumerate(tab_rec):
        by.setdefault(r, []).append(i)
    idx = [np.asarray(by.get(r, []), dtype=int) for r in sample]
    return np.concatenate(idx) if idx else np.zeros(0, int)


def bootstrap(tabs, stat, plan, level=0.95):
    """stat(*tabs_resampled) -> float. tabs: tuple of tables sharing the 'rec' column semantics.

    Returns dict(est, lo, hi, se, n_ok) with percentile limits.
    """
    import warnings
    from .analysis import select
    vals = []
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        est = stat(*tabs)
        for sample in plan[1]:
            rs = []
            for t in tabs:
                rs.append(select(t, _rows_for(t["rec"], sample)))
            try:
                v = stat(*rs) if all(len(r["k"]) for r in rs) else np.nan
            except Exception:
                v = np.nan
            vals.append(v)
    vals = np.asarray(vals, dtype=float)
    ok = vals[np.isfinite(vals)]
    a = (1 - level) / 2
    if len(ok) < 10:
        return dict(est=est, lo=np.nan, hi=np.nan, se=np.nan, n_ok=int(len(ok)))
    return dict(est=est, lo=float(np.quantile(ok, a)), hi=float(np.quantile(ok, 1 - a)),
                se=float(np.std(ok, ddof=1)), n_ok=int(len(ok)))


def tost_ratio(ci90, lo=0.8, hi=1.25):
    """Equivalence of a ratio to 1: the 90% interval must lie inside [lo, hi]."""
    a, b = ci90
    if not (np.isfinite(a) and np.isfinite(b)):
        return False
    return bool(a >= lo and b <= hi)


def random_effects(est_log, se_log, level=0.95, prediction=True):
    """DerSimonian-Laird pooled log effect, tau^2 and (prediction=True) a prediction interval for a new cell of the
    same kind. ci_lo and ci_hi are the normal-quantile interval of the pooled mean at ``level``. With
    prediction=False the prediction-interval keys (pi_lo, pi_hi, q, df) are left out (E13 supplement: the forest plot
    pools the testable combinations without a prediction interval)."""
    y = np.asarray(est_log, float)
    s2 = np.asarray(se_log, float) ** 2
    ok = np.isfinite(y) & np.isfinite(s2) & (s2 > 0)
    y, s2 = y[ok], s2[ok]
    k = len(y)
    if k < 2:
        return dict(k=int(k))
    w = 1 / s2
    mu_f = (w * y).sum() / w.sum()
    Q = (w * (y - mu_f) ** 2).sum()
    c = w.sum() - (w ** 2).sum() / w.sum()
    tau2 = max(0.0, (Q - (k - 1)) / c) if c > 0 else 0.0
    wr = 1 / (s2 + tau2)
    mu = (wr * y).sum() / wr.sum()
    se_mu = np.sqrt(1 / wr.sum())
    z = norm_ppf(0.5 + level / 2)
    out = dict(k=int(k), mu=float(mu), se_mu=float(se_mu), tau2=float(tau2), Q=float(Q),
               ci_lo=float(mu - z * se_mu), ci_hi=float(mu + z * se_mu))
    if not prediction:
        return out
    df = max(k - 2, 1)
    q = t_ppf(0.5 + level / 2, df)  # prediction interval on k - 2 degrees of freedom (Higgins et al. 2009)
    half = q * np.sqrt(tau2 + se_mu ** 2)
    out.update(pi_lo=float(mu - half), pi_hi=float(mu + half), q=float(q), df=int(df))
    return out


# --------------------------------------------------------------------------------------- jackknife-t (contract 9.2)
def norm_ppf(p):
    """Quantile of the standard normal distribution (standard library, no scipy)."""
    return float(NormalDist().inv_cdf(float(p)))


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

    sums: {name: (R,) per-recording sums} in one recording order (as rec_sums gives them). stat maps a dict of totals
    to the statistic. It is called once with np.float64 totals and once with arrays of shape (R,) whose element r is
    the total minus recording r (the leave-one-out totals), as sum_bootstrap does with replicate sums; division by
    zero gives nan. Returns the dict of jackknife_values plus the per-recording count R."""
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


# ----------------------------------------------------------------------------------------------- p-values
def _p_ok(est, se, df):
    try:
        est, se, df = float(est), float(se), float(df)
    except (TypeError, ValueError):
        return None
    if not (np.isfinite(est) and np.isfinite(se) and se > 0 and np.isfinite(df) and df >= 1):
        return None
    return est, se, df


def p_greater(est, se, df, theta0):
    """One-sided p-value for theta > theta0 from the jackknife t statistic on df degrees of freedom:
    1 - T_df((est - theta0) / se). A missing or non-positive standard error gives p = 1."""
    v = _p_ok(est, se, df)
    if v is None or not np.isfinite(float(theta0)):
        return 1.0
    est, se, df = v
    return float(min(1.0, max(0.0, 1.0 - t_cdf((est - float(theta0)) / se, df))))


def p_less(est, se, df, theta0):
    """One-sided p-value for theta < theta0: T_df((est - theta0) / se); p = 1 without a usable standard error."""
    v = _p_ok(est, se, df)
    if v is None or not np.isfinite(float(theta0)):
        return 1.0
    est, se, df = v
    return float(min(1.0, max(0.0, t_cdf((est - float(theta0)) / se, df))))


def p_tost(est, se, df, lo, hi):
    """Equivalence p-value: the larger of the two one-sided p-values against the margins lo and hi, on the scale the
    caller passes (log margins for ratios). It equals alpha exactly when the (1 - 2 alpha) interval touches a margin,
    so p_tost <= alpha is the same decision as that interval lying inside [lo, hi]."""
    return max(p_greater(est, se, df, lo), p_less(est, se, df, hi))


def p_iut(ps):
    """Intersection-union p-value: the largest component, nan counted as 1; no component gives 1."""
    vals = [1.0 if (p is None or not np.isfinite(float(p))) else float(p) for p in ps]
    return max(vals) if vals else 1.0


# ----------------------------------------------------------------------------------------------- naming rules
_TOL = 1e-12  # relative slack of the threshold comparisons (p-values carry about 1e-12 of numerical error)


def _pdict(pvals):
    """Ordered {name: p} with nan or None as 1."""
    items = pvals.items() if isinstance(pvals, dict) else list(pvals)
    out = {}
    for name, p in items:
        try:
            p = float(p)
        except (TypeError, ValueError):
            p = 1.0
        out[name] = p if np.isfinite(p) else 1.0
    return out


def _le(p, thr):
    return p <= thr * (1.0 + _TOL)


def holm(pvals, alpha):
    """Holm's step-down naming. pvals: {name: p}, missing detectors passed in by the caller with p = 1 (nan is read
    as 1). Names are sorted by p (stable); the i-th smallest of m is compared with alpha / (m - i + 1) and naming
    stops at the first p above its bound. With m = 3 and alpha 0.025 the bounds are 0.00833, 0.0125 and 0.025.
    Returns {"named", "order", "thresholds", "rejected", "alpha", "m"}."""
    pd = _pdict(pvals)
    names = list(pd)
    m = len(names)
    order = sorted(names, key=lambda n: pd[n])  # stable: ties keep the caller's order
    thr = {n: alpha / (m - i) for i, n in enumerate(order)}
    rejected = {n: False for n in names}
    named = []
    for n in order:
        if not _le(pd[n], thr[n]):
            break
        rejected[n] = True
        named.append(n)
    return dict(named=named, order=order, thresholds=thr, rejected=rejected, alpha=float(alpha), m=m,
                p={n: pd[n] for n in names})


def hochberg(pvals, alpha):
    """Hochberg's step-up naming: with p sorted ascending, the largest i with p_(i) <= alpha / (m - i + 1) rejects
    that hypothesis and every smaller one. Same return keys as holm."""
    pd = _pdict(pvals)
    names = list(pd)
    m = len(names)
    order = sorted(names, key=lambda n: pd[n])
    thr = {n: alpha / (m - i) for i, n in enumerate(order)}
    last = -1
    for i, n in enumerate(order):
        if _le(pd[n], thr[n]):
            last = i
    rejected = {n: False for n in names}
    named = order[:last + 1]
    for n in named:
        rejected[n] = True
    return dict(named=list(named), order=order, thresholds=thr, rejected=rejected, alpha=float(alpha), m=m,
                p={n: pd[n] for n in names})


def gate_b_rule(pvals, alpha=0.025):
    """Gate B (PE4) over the three core detectors: stat = min(2 p_(2), p_(3)) and pass = stat <= alpha, which is
    Hochberg's rule naming at least two detectors. A missing detector (or one with status "insufficient") enters with
    p = 1; fewer than three names are padded with p = 1. In general, stat = min over i >= 2 of (m - i + 1) p_(i)."""
    pd = _pdict(pvals)
    i = 0
    while len(pd) < 3:
        name = "_missing{}".format(i)
        if name not in pd:
            pd[name] = 1.0
        i += 1
    order = sorted(pd, key=lambda n: pd[n])
    m = len(order)
    stat = min((m - i) * pd[order[i]] for i in range(1, m))
    out = dict(stat=float(stat), alpha=float(alpha), sorted=[[n, pd[n]] for n in order], hochberg=hochberg(pd, alpha))
    out["pass"] = bool(_le(stat, alpha))
    return out


def graph_sequence(pvals_by_det, alpha=0.025):
    """PE2 naming: a sequentially rejective graph at one-sided alpha that extends Holm's procedure to the age sequence
    (contract 9.2, preregistration PE2).

    pvals_by_det: {detector: [p_k1, p_k2, ..., p_kK]} (PE2: K = 4; a missing detector enters as [1] * K; nan reads
    as 1; shorter lists are padded with 1). Each detector starts with level alpha / m at k = 1 (m detectors). Every
    open hypothesis whose p is at or below its level is rejected; a rejection at k < K passes the detector's level to
    its next age; a rejection at the last age K splits the level equally among the other detectors that still hold an
    open hypothesis (their lowest unrejected age), which are retested; with no such detector the level is dropped. A
    level that sits at a non-rejected age stays there. The loop runs until nothing changes; levels of open hypotheses
    only grow, so the result does not depend on the order of the checks.
    Returns {"rejected": {det: [bool] * K}, "named": [dets with H(d, 1) rejected], "reached": {det: largest
    rejected age, 0 when not named}, "x_common": smallest reached age over the named detectors (0 when none),
    "levels": final levels, "alpha", "m", "K"}."""
    dets = list(pvals_by_det)
    m = len(dets)
    K = max([len(list(v)) for v in pvals_by_det.values()] + [1])
    P = {}
    for d in dets:
        row = []
        for p in list(pvals_by_det[d]):
            try:
                p = float(p)
            except (TypeError, ValueError):
                p = 1.0
            row.append(p if np.isfinite(p) else 1.0)
        P[d] = row + [1.0] * (K - len(row))
    pos = {d: 0 for d in dets}            # index of the lowest open (unrejected) age; K when all rejected
    level = {d: (alpha / m if m else 0.0) for d in dets}
    rejected = {d: [False] * K for d in dets}
    changed = True
    while changed:
        changed = False
        for d in dets:
            if pos[d] >= K or level[d] <= 0:
                continue
            if _le(P[d][pos[d]], level[d]):
                rejected[d][pos[d]] = True
                pos[d] += 1
                changed = True
                if pos[d] >= K:  # rejection at the last age: share the level among the other open detectors
                    give, level[d] = level[d], 0.0
                    open_ = [e for e in dets if e != d and pos[e] < K]
                    for e in open_:
                        level[e] += give / len(open_)
    named = [d for d in dets if rejected[d][0]]
    reached = {d: int(pos[d]) for d in dets}
    x_common = min(reached[d] for d in named) if named else 0
    return dict(rejected=rejected, named=named, reached=reached, x_common=int(x_common),
                levels={d: float(level[d]) for d in dets}, alpha=float(alpha), m=m, K=K)


def bonferroni_bins(p_loc, p_cls, B):
    """PE8 bin correction: min(1, min_b B * max(p_loc[b], p_cls[b])), nan read as 1, B fixed in Phase 0."""
    a = np.asarray(p_loc, dtype=float).reshape(-1)
    b = np.asarray(p_cls, dtype=float).reshape(-1)
    if a.shape != b.shape:
        raise ValueError("bonferroni_bins: {} location and {} class p-values".format(a.size, b.size))
    if a.size == 0:
        return 1.0
    a = np.where(np.isfinite(a), a, 1.0)
    b = np.where(np.isfinite(b), b, 1.0)
    return float(min(1.0, float(np.min(float(B) * np.maximum(a, b)))))


def inverse_variance_pool(log_est, log_se, level=0.90):
    """Fixed-effect inverse-variance pool of log estimates (paste ratios over the testable PE5 combinations) with a
    normal quantile. Entries with a non-finite estimate or a non-positive standard error are left out.
    Returns {"est", "lo", "hi" (back-transformed), "se", "log_est", "log_se", "k", "level", "df", "n_ok"}."""
    y = np.asarray(log_est, dtype=float).reshape(-1)
    s = np.asarray(log_se, dtype=float).reshape(-1)
    ok = np.isfinite(y) & np.isfinite(s) & (s > 0)
    y, s = y[ok], s[ok]
    k = int(y.size)
    if k == 0:
        return dict(est=np.nan, lo=np.nan, hi=np.nan, se=np.nan, log_est=np.nan, log_se=np.nan, k=0,
                    level=float(level), df=None, n_ok=0)
    w = 1.0 / s ** 2
    mu = float(np.sum(w * y) / np.sum(w))
    se = float(math.sqrt(1.0 / np.sum(w)))
    z = norm_ppf(1.0 - (1.0 - level) / 2.0)
    return dict(est=float(math.exp(mu)), lo=float(math.exp(mu - z * se)), hi=float(math.exp(mu + z * se)),
                se=se, log_est=mu, log_se=se, k=k, level=float(level), df=None, n_ok=k)


def percentile_interval(values, level, keep_inf=False):
    """Percentile interval of resampled values: the (1 - level) / 2 and 1 - (1 - level) / 2 quantiles of the finite
    values (keep_inf=True keeps +-inf, so a replicate without a crossing counts as lying outside a margin); (nan, nan)
    without usable values."""
    v = np.asarray(values, dtype=float).reshape(-1)
    v = v[~np.isnan(v)] if keep_inf else v[np.isfinite(v)]
    if v.size == 0:
        return float("nan"), float("nan")
    a = (1.0 - level) / 2.0
    if keep_inf:
        return _quantile_inf(v, a), _quantile_inf(v, 1.0 - a)
    return float(np.quantile(v, a)), float(np.quantile(v, 1.0 - a))


def _quantile_inf(v, q):
    """numpy's linear-interpolation quantile, with the limit of the interpolation where an end is infinite (numpy
    gives nan there, inf - inf): -inf when the lower end is -inf, +inf when the upper end is +inf."""
    v = np.sort(np.asarray(v, dtype=float).reshape(-1))
    h = (v.size - 1) * float(q)
    lo = int(math.floor(h))
    hi = min(lo + 1, v.size - 1)
    t = h - lo
    x0, x1 = float(v[lo]), float(v[hi])
    if t <= 0.0 or x0 == x1:
        return x0
    if math.isinf(x0) and math.isinf(x1):
        return float("nan")  # -inf to +inf: no limit
    if math.isinf(x0):
        return x0
    if math.isinf(x1):
        return x1
    return x0 + (x1 - x0) * t
