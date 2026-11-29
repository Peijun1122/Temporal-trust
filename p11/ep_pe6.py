"""PE6 (H8): the localization threshold of the stale frame, observed and predicted without any stale frame.

Rows: lag arm, moving objects (total rho over the lag >= registration.min_rho), every lag k >= 1 of the table, finite
par, par_sync, par_wh (and par_ew for route (ii)), positive size. Bins: registration.pe6_bin_edges.<ds> (Phase-0
deciles plus the 95th and 99th percentiles of total rho among moving objects, lags pooled), so a cell has
len(edges) + 1 bins: [min_rho, e_0), [e_0, e_1), ..., [e_last, inf). The x of a bin is the mean rho of its rows.

  observed, per object        y_obs  = (par_wh^2 - par^2) / s^2
  lambda0                     sum (par - par_sync) shift_par / sum shift_par^2 over shift rows of moving objects with
                              |shift_par| <= 0.2 s, fitted on four recording folds and applied to the fifth
  route (ii)                  par_pred = (1 - lambda0) par_wh + lambda0 par_ew - lambda0 d
  route (i)                   par_pred = par_sync - lambda0 d
  predicted, per object       y_pred = (par_wh^2 - par_pred^2) / s^2          (no stale frame enters)
  curves                      count-weighted bin means, a non-increasing isotonic fit (pool adjacent violators)
  threshold                   first bin whose fitted value is below 0, linear interpolation in x from the bin before
  ratio                       rho*_obs / rho*_pred

Every quantity is a function of per-recording sums: the bin sums of y_obs, the counts and the rho sums, and the
predicted bin sums as polynomials in lambda0 (route (i): sum (wh^2 - sync^2)/s^2 + 2 lambda0 sum sync d/s^2 -
lambda0^2 sum d^2/s^2; route (ii): with g = ew - wh - d, -2 lambda0 sum wh g/s^2 - lambda0^2 sum g^2/s^2). A recording
bootstrap replicate re-weights these sums by the recording counts (stats.plan_counts), and the fold-wise lambda0 sums
are re-weighted in the same replicate, which repeats the cross-fit in each resample with fold membership held fixed.
A replicate whose observed curve has no crossing takes ratio +inf, one whose predicted curve has none takes ratio 0
(both count against equivalence); a crossing below the first bin keeps its truncated value and is flagged.

The blind precision rule (projected_se) returns a standard error only; this module prints nothing.
numpy only.
"""
import math

import numpy as np

from . import crossfit as _crossfit
from . import stats as _stats
from .analysis import canonical_rec as _canon
from .schema import ARMS

_LAG, _SHIFT = ARMS["lag"], ARMS["shift"]
ROUTES = ("ii", "i")
WORDING = {
    "keep": "at a threshold predicted from separately measured error scales",
    "route_i": "predicted, without stale frames, from the frame's value and the detector's response to a "
               "translated frame",
    "measured": "at a threshold measured on each detector",
}
FLAGS = ("ok", "none", "below_range")


# --------------------------------------------------------------------------------------------- small helpers
def _f(tab, col):
    return np.asarray(tab[col], dtype=np.float64)


def _route(route):
    """'ii' or 'i' from 'ii', 'i', 'route_ii', '(ii)', 2 or 1."""
    if isinstance(route, (int, np.integer)):
        r = {1: "i", 2: "ii"}.get(int(route))
    else:
        r = str(route).lower().replace("route", "").strip(" _()")
    if r not in ROUTES:
        raise ValueError("unknown PE6 route {!r}: use 'ii' or 'i'".format(route))
    return r


def _get(reg, key, default):
    """reg[key] when present (registration keys named by the endpoint's criteria), else default."""
    try:
        v = reg[key]
    except (KeyError, TypeError, IndexError):
        return default
    return default if v is None else v


def _ctx_get(ctx, key, default=None):
    return ctx[key] if key in ctx else default


def _missing(ctx, cell, value=True):
    """Reason why a cell is missing (contract 7.7), or '' when it can be used. value=True: a fine-tune that failed
    acceptance counts as missing (value endpoints)."""
    comp = _ctx_get(ctx, "completed", {}) or {}
    if cell in comp and not comp[cell]:
        return "not completed"
    acc = _ctx_get(ctx, "acceptance", {}) or {}
    if value and cell in acc and acc[cell] == "fail":
        return "failed acceptance"
    tabs = _ctx_get(ctx, "tab", {})
    if tabs is None:
        return "no tables"
    try:
        tabs[cell]
    except KeyError:
        return "no table"
    return ""


def _dataset(ctx, cell):
    cells = _ctx_get(ctx, "cells", {}) or {}
    if cell in cells and "dataset" in cells[cell]:
        return cells[cell]["dataset"]
    return "pku"


def _cell_recs(ctx, cell, tab):
    """Canonical recordings of a cell: its shards (ctx['paths']) and the recordings of its rows."""
    recs = set(str(r) for r in np.asarray(tab["rec"]).tolist())
    paths = _ctx_get(ctx, "paths", {}) or {}
    try:
        for p in paths[cell]:
            recs.add(_canon(p))
    except (KeyError, TypeError):
        pass
    return sorted(recs)


def _lam_lookup(lam0_of_rec):
    """A function rec -> lambda0 from a mapping, a callable or a number."""
    if callable(lam0_of_rec) and not isinstance(lam0_of_rec, dict):
        return lambda r: float(lam0_of_rec(r))
    if isinstance(lam0_of_rec, (int, float, np.floating, np.integer)):
        val = float(lam0_of_rec)
        return lambda r: val
    return lambda r: float(lam0_of_rec[r]) if r in lam0_of_rec else float("nan")


def _quantile(values, q):
    """Linear-interpolation quantile that keeps +-inf (numpy's interpolation gives nan between two infinite values):
    between a finite value and +inf the result is +inf. nan values are left out; nan without values."""
    v = np.asarray(values, dtype=np.float64).reshape(-1)
    v = np.sort(v[~np.isnan(v)])
    n = v.size
    if n == 0:
        return float("nan")
    h = (n - 1) * float(q)
    lo = int(math.floor(h))
    hi = min(lo + 1, n - 1)
    t = h - lo
    a, b = float(v[lo]), float(v[hi])
    if t <= 0.0 or a == b:
        return a
    if not (math.isfinite(a) and math.isfinite(b)):
        return b
    return a + (b - a) * t


def percentile_interval(values, level):
    """(lo, hi) percentile interval that keeps infinite replicates (a replicate without a crossing lies outside any
    finite margin)."""
    a = (1.0 - float(level)) / 2.0
    return _quantile(values, a), _quantile(values, 1.0 - a)


# --------------------------------------------------------------------------------------------- rows and sums
def value_rows(tab, route=None, min_rho=0.10):
    """Mask of the PE6 rows of a measured table: lag arm, k >= 1, rho >= min_rho, finite par, par_sync, par_wh, d, s
    (s > 0); route 'ii' also needs a finite par_ew."""
    arm = np.asarray(tab["arm"]).astype(np.int64)
    k = np.asarray(tab["k"]).astype(np.int64)
    rho, s = _f(tab, "rho"), _f(tab, "s")
    m = (arm == _LAG) & (k >= 1) & np.isfinite(rho) & (rho >= float(min_rho)) & np.isfinite(s) & (s > 0)
    for c in ("par", "par_sync", "par_wh", "d"):
        m &= np.isfinite(_f(tab, c))
    if route is not None and _route(route) == "ii":
        m &= np.isfinite(_f(tab, "par_ew"))
    return m


def _bins(rho, edges):
    """Bin index of each rho: 0 below edges[0], len(edges) at or above the last edge."""
    e = np.asarray(edges, dtype=np.float64).reshape(-1)
    return np.searchsorted(e, np.asarray(rho, dtype=np.float64), side="right").astype(np.int64)


def _rec_codes(rec, recs):
    idx = {r: i for i, r in enumerate(recs)}
    return np.asarray([idx.get(str(r), -1) for r in np.asarray(rec).tolist()], dtype=np.int64)


def _grid(ri, bi, R, J, w):
    return np.bincount(ri * J + bi, weights=w, minlength=R * J).astype(np.float64).reshape(R, J)


def _curve_sums(tab, edges, recs, route=None, min_rho=0.10):
    """Per-recording, per-bin sums (R x J) of the PE6 rows: n, rho, obs and, with a route, the coefficients p0, p1,
    p2 of the predicted sum p0 + p1 lambda0 + p2 lambda0^2."""
    R, J = len(recs), len(np.asarray(edges).reshape(-1)) + 1
    m = value_rows(tab, route, min_rho)
    ri = _rec_codes(np.asarray(tab["rec"])[m], recs)
    keep = ri >= 0
    ri = ri[keep]
    sel = lambda c: _f(tab, c)[m][keep]  # noqa: E731
    rho, s, d = sel("rho"), sel("s"), sel("d")
    par, sync, wh = sel("par"), sel("par_sync"), sel("par_wh")
    bi = _bins(rho, edges)
    s2 = s * s
    out = dict(n=_grid(ri, bi, R, J, np.ones(len(ri))), rho=_grid(ri, bi, R, J, rho),
               obs=_grid(ri, bi, R, J, (wh ** 2 - par ** 2) / s2), n_rows=int(len(ri)), J=J, R=R)
    if route is not None:
        r = _route(route)
        if r == "i":
            p0 = (wh ** 2 - sync ** 2) / s2
            p1 = 2.0 * sync * d / s2
            p2 = -(d ** 2) / s2
        else:
            ew = sel("par_ew")
            g = ew - wh - d
            p0 = np.zeros(len(ri))
            p1 = -2.0 * wh * g / s2
            p2 = -(g ** 2) / s2
        out.update(p0=_grid(ri, bi, R, J, p0), p1=_grid(ri, bi, R, J, p1), p2=_grid(ri, bi, R, J, p2), route=r)
    return out


def _lambda0_rows(tab, max_rel_shift=0.2, min_rho=0.10):
    """Mask of the lambda0 rows: shift arm, moving, finite par, par_sync, shift_par, |shift_par| <= max_rel_shift s."""
    arm = np.asarray(tab["arm"]).astype(np.int64)
    rho, s, sp = _f(tab, "rho"), _f(tab, "s"), _f(tab, "shift_par")
    m = (arm == _SHIFT) & np.isfinite(rho) & (rho >= float(min_rho)) & np.isfinite(s) & (s > 0) & np.isfinite(sp)
    m &= np.isfinite(_f(tab, "par")) & np.isfinite(_f(tab, "par_sync"))
    m &= np.abs(sp) <= float(max_rel_shift) * s
    return m


def _lambda0_sums(tab, recs, max_rel_shift=0.2, min_rho=0.10):
    """Per-recording numerator sum (par - par_sync) shift_par and denominator sum shift_par^2 (R,)."""
    m = _lambda0_rows(tab, max_rel_shift, min_rho)
    ri = _rec_codes(np.asarray(tab["rec"])[m], recs)
    keep = ri >= 0
    sp = _f(tab, "shift_par")[m][keep]
    pull = (_f(tab, "par") - _f(tab, "par_sync"))[m][keep]
    R = len(recs)
    num = np.bincount(ri[keep], weights=pull * sp, minlength=R).astype(np.float64)
    den = np.bincount(ri[keep], weights=sp * sp, minlength=R).astype(np.float64)
    return num, den, int(keep.sum())


def lambda0(tab, train_recs, max_rel_shift=0.2, min_rho=0.10):
    """Calibration slope lambda0 on the training recordings: slope through the origin of the paired offset change
    par - par_sync on the applied along-track translation shift_par, over shift rows of moving objects with
    |shift_par| <= max_rel_shift * s. nan without such rows."""
    recs = sorted(set(str(r) for r in train_recs))
    num, den, _ = _lambda0_sums(tab, recs, max_rel_shift, min_rho)
    tot = float(den.sum())
    return float(num.sum() / tot) if tot > 0 else float("nan")


def _fold_array(recs, folds):
    return np.asarray([int(folds[r]) for r in recs], dtype=np.int64)


def _fold_lambdas(num, den, fold_arr, W):
    """{fold: (B,) cross-fitted lambda0} with recording weights W (B x R): fitted on the recordings outside the fold."""
    out = {}
    for f in sorted(set(fold_arr.tolist())):
        tr = fold_arr != f
        with np.errstate(all="ignore"):
            out[f] = (W[:, tr] @ num[tr]) / (W[:, tr] @ den[tr])
    return out


def lambda0_by_rec(tab, recs, max_rel_shift=0.2, min_rho=0.10, folds=None):
    """{rec: lambda0 cross-fitted on the other folds} (crossfit.fold_map over recs unless folds is given)."""
    recs = sorted(set(str(r) for r in recs))
    fm = dict(folds) if folds is not None else _crossfit.fold_map(recs)
    num, den, _ = _lambda0_sums(tab, recs, max_rel_shift, min_rho)
    fa = _fold_array(recs, fm)
    lam = _fold_lambdas(num, den, fa, np.ones((1, len(recs))))
    return {r: float(lam[int(fm[r])][0]) for r in recs}


# --------------------------------------------------------------------------------------------- isotonic fit and crossing
def isotonic_decreasing(y, w=None):
    """Weighted least-squares non-increasing fit (pool adjacent violators). Entries with a non-finite value or a
    non-positive weight are left out of the fit and returned as nan."""
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    w = np.ones_like(y) if w is None else np.asarray(w, dtype=np.float64).reshape(-1)
    out = np.full(y.shape, np.nan)
    ok = np.isfinite(y) & np.isfinite(w) & (w > 0)
    idx = np.nonzero(ok)[0]
    if not idx.size:
        return out
    means, weights, counts = [], [], []
    for i in idx:
        means.append(float(y[i]))
        weights.append(float(w[i]))
        counts.append(1)
        while len(means) > 1 and means[-2] < means[-1]:
            m2, w2, c2 = means.pop(), weights.pop(), counts.pop()
            m1, w1, c1 = means.pop(), weights.pop(), counts.pop()
            wt = w1 + w2
            means.append((m1 * w1 + m2 * w2) / wt)
            weights.append(wt)
            counts.append(c1 + c2)
    out[idx] = np.repeat(np.asarray(means), np.asarray(counts))
    return out


def first_crossing(x, y):
    """(rho_star, flag) of a fitted non-increasing curve: the first bin whose value is below 0, interpolated linearly
    in x between it and the bin before at y = 0 ("ok"); (x of the first bin, "below_range") when the first bin is
    already negative; (x of the last bin, "none") without a negative bin. Bins with nan x or y are skipped; no usable
    bin gives (nan, "none")."""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    ok = np.isfinite(x) & np.isfinite(y)
    xs, ys = x[ok], y[ok]
    if not xs.size:
        return float("nan"), "none"
    neg = np.nonzero(ys < 0)[0]
    if not neg.size:
        return float(xs[-1]), "none"
    i = int(neg[0])
    if i == 0:
        return float(xs[0]), "below_range"
    x0, y0, x1, y1 = float(xs[i - 1]), float(ys[i - 1]), float(xs[i]), float(ys[i])
    return float(x0 + (x1 - x0) * y0 / (y0 - y1)), "ok"


def _ratio(r_obs, f_obs, r_pred, f_pred):
    """Replicate ratio rho*_obs / rho*_pred: +inf without an observed crossing, 0 without a predicted one."""
    if f_obs == "none":
        return float("inf")
    if f_pred == "none":
        return 0.0
    if not (math.isfinite(r_obs) and math.isfinite(r_pred)) or r_pred <= 0:
        return float("nan")
    return float(r_obs / r_pred)


# --------------------------------------------------------------------------------------------- curves
def _means(cs, W, lam=None, fold_arr=None):
    """Bin x, y_obs (and y_pred with fold lambdas) for weights W (B x R): arrays (B x J)."""
    n = W @ cs["n"]
    with np.errstate(all="ignore"):
        x = (W @ cs["rho"]) / n
        yo = (W @ cs["obs"]) / n
    out = dict(n=n, x=np.where(n > 0, x, np.nan), y_obs=np.where(n > 0, yo, np.nan))
    if lam is not None:
        pred = np.zeros_like(n)
        for f, lf in lam.items():
            mf = fold_arr == f
            if not mf.any():
                continue
            Wf = W[:, mf]
            lf = np.asarray(lf, dtype=np.float64).reshape(-1, 1)
            pred = pred + Wf @ cs["p0"][mf] + lf * (Wf @ cs["p1"][mf]) + lf ** 2 * (Wf @ cs["p2"][mf])
        with np.errstate(all="ignore"):
            yp = pred / n
        out["y_pred"] = np.where(n > 0, yp, np.nan)
    return out


def _crossings(x, y, n):
    fit = isotonic_decreasing(y, n)
    r, flag = first_crossing(x, fit)
    return fit, r, flag


def curves(tab, edges, lam0_of_rec, route, min_rho=0.10):
    """Observed and predicted PE6 curves of one table with a given lambda0 per recording (mapping, callable or
    number; the caller cross-fits it, as lambda0_by_rec does).

    Returns {"route", "edges", "x", "n", "y_obs", "y_pred", "fit_obs", "fit_pred", "rho_obs", "flag_obs",
    "rho_pred", "flag_pred", "ratio", "n_objects", "n_recordings"}; per-bin lists have len(edges) + 1 entries (nan
    for empty bins). WP17 uses rho_pred of route (i) as the box threshold."""
    r = _route(route)
    look = _lam_lookup(lam0_of_rec)
    m = value_rows(tab, r, min_rho)
    rec = np.asarray(tab["rec"])[m]
    sel = lambda c: _f(tab, c)[m]  # noqa: E731
    rho, s, d = sel("rho"), sel("s"), sel("d")
    par, sync, wh = sel("par"), sel("par_sync"), sel("par_wh")
    lam = np.asarray([look(str(x)) for x in rec.tolist()], dtype=np.float64)
    if r == "i":
        pp = sync - lam * d
    else:
        pp = (1.0 - lam) * wh + lam * sel("par_ew") - lam * d
    s2 = s * s
    yo = (wh ** 2 - par ** 2) / s2
    yp = (wh ** 2 - pp ** 2) / s2
    J = len(np.asarray(edges).reshape(-1)) + 1
    bi = _bins(rho, edges)
    n = np.bincount(bi, minlength=J).astype(np.float64)
    ok_p = np.isfinite(yp)
    n_p = np.bincount(bi[ok_p], minlength=J).astype(np.float64)
    with np.errstate(all="ignore"):
        x = np.bincount(bi, weights=rho, minlength=J) / n
        y_obs = np.bincount(bi, weights=yo, minlength=J) / n
        y_pred = np.bincount(bi[ok_p], weights=yp[ok_p], minlength=J) / n_p
    x = np.where(n > 0, x, np.nan)
    y_obs = np.where(n > 0, y_obs, np.nan)
    y_pred = np.where(n_p > 0, y_pred, np.nan)
    fo, ro, flo = _crossings(x, y_obs, n)
    fp, rp, flp = _crossings(x, y_pred, n_p)
    return dict(route=r, edges=[float(e) for e in np.asarray(edges).reshape(-1)], x=x.tolist(), n=n.tolist(),
                y_obs=y_obs.tolist(), y_pred=y_pred.tolist(), fit_obs=fo.tolist(), fit_pred=fp.tolist(),
                rho_obs=ro, flag_obs=flo, rho_pred=rp, flag_pred=flp, ratio=_ratio(ro, flo, rp, flp),
                n_objects=int(m.sum()), n_recordings=int(len(set(rec.tolist()))))


def _replicates(cs, W, lam=None, fold_arr=None):
    """Per replicate (rows of W): observed crossing and, with lam, predicted crossing and ratio."""
    mm = _means(cs, W, lam, fold_arr)
    B = W.shape[0]
    r_o, f_o = np.full(B, np.nan), []
    r_p, f_p, ratio = np.full(B, np.nan), [], np.full(B, np.nan)
    lam_ok = np.ones(B, bool)
    if lam is not None:
        for lf in lam.values():
            lam_ok &= np.isfinite(np.asarray(lf, dtype=np.float64).reshape(-1))
    for b in range(B):
        _, ro, flo = _crossings(mm["x"][b], mm["y_obs"][b], mm["n"][b])
        r_o[b] = ro
        f_o.append(flo)
        if lam is not None:
            if not lam_ok[b]:
                f_p.append("nan")
                continue
            _, rp, flp = _crossings(mm["x"][b], mm["y_pred"][b], mm["n"][b])
            r_p[b] = rp
            f_p.append(flp)
            ratio[b] = _ratio(ro, flo, rp, flp)
    return dict(r_obs=r_o, f_obs=f_o, r_pred=r_p, f_pred=f_p, ratio=ratio, means=mm)


def _sd_log(values):
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v) & (v > 0)]
    return float(np.std(np.log(v), ddof=1)) if v.size >= 10 else float("nan")


def _route_result(cs, num, den, fold_arr, C, level, margin):
    """Full-data curves, bootstrap ratio interval and flags of one route."""
    R = C.shape[1]
    ones = np.ones((1, R))
    lam_full = _fold_lambdas(num, den, fold_arr, ones)
    full = _replicates(cs, ones, lam_full, fold_arr)
    mm = full["means"]
    fit_o = isotonic_decreasing(mm["y_obs"][0], mm["n"][0])
    fit_p = isotonic_decreasing(mm["y_pred"][0], mm["n"][0])
    est = float(full["ratio"][0])
    reps = _replicates(cs, C, _fold_lambdas(num, den, fold_arr, C), fold_arr)
    lo, hi = percentile_interval(reps["ratio"], level)
    flagged = np.asarray([(a != "ok") or (b != "ok") for a, b in zip(reps["f_obs"], reps["f_pred"])], bool)
    n_ok = int(np.sum(~np.isnan(reps["ratio"])))
    ok = bool(np.isfinite(lo) and np.isfinite(hi) and lo >= margin[0] and hi <= margin[1] and n_ok >= 10)
    counts = {}
    for a in ("obs", "pred"):
        fl = reps["f_" + a]
        counts[a] = {k: int(sum(1 for x in fl if x == k)) for k in FLAGS}
    return dict(est=est, lo=lo, hi=hi, level=float(level), pass_=ok, se_log=_sd_log(reps["ratio"]), n_ok=n_ok,
                rho_obs=float(full["r_obs"][0]), flag_obs=full["f_obs"][0], rho_pred=float(full["r_pred"][0]),
                flag_pred=full["f_pred"][0], flag_share=float(flagged.mean()) if flagged.size else float("nan"),
                flag_counts=counts, lambda0={int(f): float(v[0]) for f, v in lam_full.items()},
                curves=dict(x=mm["x"][0].tolist(), n=mm["n"][0].tolist(), y_obs=mm["y_obs"][0].tolist(),
                            y_pred=mm["y_pred"][0].tolist(), fit_obs=fit_o.tolist(), fit_pred=fit_p.tolist()))


def v0_prerequisite(tab, recs, min_rho=0.10, level=0.95):
    """V0 = mean (par_wh^2 - par_sync^2) / s^2 over the PE6 rows with a delete-one-recording jackknife interval;
    the prerequisite holds when the lower limit is above 0."""
    m = value_rows(tab, None, min_rho)
    v = ((_f(tab, "par_wh") ** 2 - _f(tab, "par_sync") ** 2) / _f(tab, "s") ** 2)[m]
    rec = np.asarray(tab["rec"])[m]
    rr = sorted(set(str(r) for r in rec.tolist()) & set(str(r) for r in recs))  # recordings with rows
    sums = _stats.rec_sums(rec, rr, v=v, n=np.ones(len(v)))
    jk = _stats.jackknife_t(sums, lambda t: t["v"] / t["n"], level=level)
    ok = bool(jk.get("status") == "ok" and np.isfinite(jk["lo"]) and jk["lo"] > 0)
    out = {k: jk[k] for k in ("est", "lo", "hi", "se", "df", "level", "n_ok", "status") if k in jk}
    out["holds"] = ok
    return out


def _observed_only(cs, C, level, quantile_lo=None):
    """rho*_obs on the full data and its bootstrap distribution (no crossing: +inf)."""
    R = C.shape[1]
    full = _replicates(cs, np.ones((1, R)))
    reps = _replicates(cs, C)
    vals = np.asarray([np.inf if f == "none" else r for r, f in zip(reps["r_obs"], reps["f_obs"])], dtype=np.float64)
    lo, hi = percentile_interval(vals, level)
    flagged = np.asarray([f != "ok" for f in reps["f_obs"]], bool)
    out = dict(est=float(full["r_obs"][0]), flag=full["f_obs"][0], lo=lo, hi=hi, level=float(level),
               flag_share=float(flagged.mean()) if flagged.size else float("nan"),
               n_ok=int(np.sum(~np.isnan(vals))))
    if quantile_lo is not None:
        out["lower"] = _quantile(vals, quantile_lo)
    return out


def _plan_matrix(recs, B, seed):
    plan = _stats.resample_plan([str(r) for r in recs], B=int(B), seed=int(seed))
    return [str(r) for r in plan[0]], _stats.plan_counts(plan)


# --------------------------------------------------------------------------------------------- one detector
def _detector(tab, recs, edges, reg_vals, level, margin, cells, with_alpha=True):
    min_rho, max_shift, B, seed, min_obj = reg_vals
    recs, C = _plan_matrix(recs, B, seed)
    folds = _crossfit.fold_map(recs)
    fold_arr = _fold_array(recs, folds)
    num, den, n_shift = _lambda0_sums(tab, recs, max_shift, min_rho)
    v0 = v0_prerequisite(tab, recs, min_rho)
    routes = {}
    n_obj = 0
    for r in ROUTES:
        cs = _curve_sums(tab, edges, recs, r, min_rho)
        n_obj = max(n_obj, cs["n_rows"])
        routes[r] = _route_result(cs, num, den, fold_arr, C, level, margin)
        routes[r]["n_objects"] = cs["n_rows"]
    n_rec = int(np.sum(_curve_sums(tab, edges, recs, None, min_rho)["n"].sum(1) > 0))
    status = "ok"
    why = ""
    if n_obj < min_obj or n_rec < 3:
        status, why = "insufficient", "{} rows from {} recordings".format(n_obj, n_rec)
    elif n_shift == 0 or not np.all(np.isfinite(list(routes["ii"]["lambda0"].values()))):
        status, why = "insufficient", "no shift rows with |shift_par| <= {} s for lambda0".format(max_shift)
    elif not v0["holds"]:
        status, why = "prerequisite_failed", "lower 95% limit of V0 not above 0"
    for r in ROUTES:
        routes[r]["pass"] = bool(status == "ok" and routes[r].pop("pass_"))
        routes[r].pop("pass_", None)
    main = routes["ii"]
    detail = dict(routes=routes, v0=v0, lambda0=main["lambda0"], folds={k: int(v) for k, v in folds.items()},
                  flag_share=main["flag_share"], n_shift_rows=int(n_shift), why=why, edges=[float(e) for e in edges],
                  rho_star_obs=main["rho_obs"], rho_star_pred=main["rho_pred"])  # route (ii), read by SEC_B
    if with_alpha:
        lam = lambda0_by_rec(tab, recs, max_shift, min_rho, folds=folds)
        detail["alpha_star"] = alpha_star(tab, edges, lam, min_rho=min_rho)
    return dict(status=status, est=main["est"], lo=main["lo"], hi=main["hi"], level=float(level), se=main["se_log"],
                df=None, p=float("nan"), pass_=main["pass"], pass_route_i=routes["i"]["pass"],
                n_objects=int(n_obj), n_recordings=n_rec, cells=list(cells), detail=detail)


def _reg_vals(reg, crit):
    return (float(_get(reg, "min_rho", 0.10)),
            float(_get(reg, crit.get("lambda0_max_shift", "pe6_lambda0_max_shift"), 0.2)),
            int(_get(reg, crit.get("bootstrap", "bootstrap"), 2000)),
            int(_get(reg, "seed", 20261124)),
            int(_get(reg, "min_objects", 20)))


# --------------------------------------------------------------------------------------------- endpoint
def run(ctx, spec):
    """PE6 endpoint (contract 9.3): detectors cafr = cafr_pku_s0 and era = era_pku_ft, intersection-union per route;
    seeds 1 and 2 descriptive; rho_loc_lower for S3 in secondary (computed in every case)."""
    reg = ctx["reg"]
    crit = dict(spec.get("criteria") or {})
    level = float(spec.get("level", 0.90))
    margin = [float(x) for x in _get(reg, crit.get("margin", "kappa_margin"), [0.8, 1.25])]
    vals = _reg_vals(reg, crit)
    edges_by_ds = _get(reg, crit.get("bins", "pe6_bin_edges"), {})
    cov_by_ds = _get(reg, crit.get("coverage", "pe6_coverage_ok"), {})
    demoted_precision = bool(_get(reg, crit.get("demoted", "pe6_demoted"), False))
    notes = []
    dets = {}
    missing = []
    coverage_fail = []
    for name, dspec in (spec.get("detectors") or {}).items():
        cells = list(dspec.get("cells") or [])
        cell = cells[0] if cells else None
        why = _missing(ctx, cell, value=True) if cell else "no cell"
        if why:
            missing.append(name)
            dets[name] = dict(status="missing", est=float("nan"), lo=float("nan"), hi=float("nan"), level=level,
                              se=float("nan"), df=None, p=1.0, pass_=False, pass_route_i=False, n_objects=0,
                              n_recordings=0, cells=cells, detail=dict(why=why))
            notes.append("{} ({}) is missing ({}): PE6 is not written".format(name, cell, why))
            continue
        ds = _dataset(ctx, cell)
        edges = edges_by_ds.get(ds) if hasattr(edges_by_ds, "get") else None
        if edges is None:
            dets[name] = dict(status="insufficient", est=float("nan"), lo=float("nan"), hi=float("nan"), level=level,
                              se=float("nan"), df=None, p=1.0, pass_=False, pass_route_i=False, n_objects=0,
                              n_recordings=0, cells=cells, detail=dict(why="no pe6_bin_edges for " + str(ds)))
            notes.append("{}: no registered PE6 bin edges for dataset {}".format(name, ds))
            continue
        if hasattr(cov_by_ds, "get") and cov_by_ds.get(ds) is False:
            coverage_fail.append(ds)
        tab = ctx["tab"][cell]
        dets[name] = _detector(tab, _cell_recs(ctx, cell, tab), edges, vals, level, margin, cells)
    for d in dets.values():
        d["pass"] = bool(d.pop("pass_"))
    names = list(dets)
    pass_ii = bool(names) and not missing and all(dets[n]["pass"] for n in names)
    pass_i = bool(names) and not missing and all(dets[n]["pass_route_i"] for n in names)
    key = "keep" if pass_ii else ("route_i" if pass_i else "measured")
    status = "ok"
    demoted = dict(coverage=bool(coverage_fail), precision=demoted_precision)
    if coverage_fail:
        status = "secondary"
        notes.append("coverage rule [P0-7] not met on {}: PE6 is secondary".format(sorted(set(coverage_fail))))
    if demoted_precision:
        status = "secondary"
        notes.append("blind precision rule: projected SE of the log ratio above the registered bound; "
                     "PE6 is secondary")
    secondary = {}
    desc = {}
    for cell in list(spec.get("descriptive") or []):
        why = _missing(ctx, cell, value=True)
        if why:
            desc[cell] = dict(status="missing", why=why)
            continue
        tab = ctx["tab"][cell]
        ds = _dataset(ctx, cell)
        edges = edges_by_ds.get(ds) if hasattr(edges_by_ds, "get") else None
        if edges is None:
            desc[cell] = dict(status="insufficient", why="no pe6_bin_edges for " + str(ds))
            continue
        recs, C = _plan_matrix(_cell_recs(ctx, cell, tab), vals[2], vals[3])
        cs = _curve_sums(tab, edges, recs, None, vals[0])
        res = _observed_only(cs, C, level)
        res.update(status="ok", n_objects=int(cs["n_rows"]))
        desc[cell] = res
    secondary["descriptive"] = desc
    detail_loc = _rho_loc(ctx, spec)
    secondary["rho_loc_lower"] = {d: v.get("lower", float("nan")) for d, v in detail_loc.items()}
    secondary["rho_loc_detail"] = detail_loc
    secondary["demoted"] = demoted
    named = [n for n in names if dets[n]["pass"]]
    return {"id": "PE6", "status": status, "detectors": dets,
            "naming": {"method": "none", "alpha": float(spec.get("alpha", 0.05)), "named": named,
                       "p": {n: dets[n]["p"] for n in names}},
            "pass": bool(pass_ii), "pass_all": bool(pass_ii), "pass_route_i": bool(pass_i), "n_named": len(named),
            "wording": {"key": key, "text": WORDING[key], "missing": missing, "demoted": status == "secondary"},
            "secondary": secondary, "notes": notes, "margin": margin, "level": level}


def _rho_loc(ctx, spec):
    """Per value-path detector of spec['rho_loc_detectors']: rho*_obs with its bootstrap distribution and the lower
    95% limit (2.5% quantile, no crossing counted as +inf)."""
    reg = ctx["reg"]
    crit = dict(spec.get("criteria") or {})
    min_rho, _, B, seed, min_obj = _reg_vals(reg, crit)
    edges_by_ds = _get(reg, crit.get("bins", "pe6_bin_edges"), {})
    out = {}
    for name, dspec in (spec.get("rho_loc_detectors") or {}).items():
        cells = list(dspec.get("cells") or [])
        used = [c for c in cells if not _missing(ctx, c, value=True)]
        if not used:
            out[name] = dict(status="missing", lower=float("nan"), cells=cells)
            continue
        ds = _dataset(ctx, used[0])
        edges = edges_by_ds.get(ds) if hasattr(edges_by_ds, "get") else None
        if edges is None:
            out[name] = dict(status="insufficient", lower=float("nan"), cells=used, why="no bin edges")
            continue
        tabs = [ctx["tab"][c] for c in used]
        recs = set()
        for c, t in zip(used, tabs):
            recs |= set(_cell_recs(ctx, c, t))
        recs, C = _plan_matrix(sorted(recs), B, seed)
        cs = None
        for t in tabs:  # seeds pooled: per-recording sums add, recordings resampled jointly
            one = _curve_sums(t, edges, recs, None, min_rho)
            if cs is None:
                cs = one
            else:
                for k in ("n", "rho", "obs"):
                    cs[k] = cs[k] + one[k]
                cs["n_rows"] += one["n_rows"]
        res = _observed_only(cs, C, 0.95, quantile_lo=0.025)
        n_rec = int(np.sum(cs["n"].sum(1) > 0))
        res.update(cells=used, n_objects=int(cs["n_rows"]), n_recordings=n_rec,
                   status="ok" if (cs["n_rows"] >= min_obj and n_rec >= 3) else "insufficient")
        if res["status"] != "ok":
            res["lower"] = float("nan")
        out[name] = res
    return out


def rho_loc_lower(ctx, spec):
    """{detector: lower 95% limit of rho*_obs} for the value-path detectors of spec['rho_loc_detectors'] (cafr pooled
    seeds, era_pku_ft, faod_pku_ts_ft); nan for a missing or insufficient detector. S3 reads it from
    ctx['results']['PE6']['secondary']['rho_loc_lower']."""
    return {d: v.get("lower", float("nan")) for d, v in _rho_loc(ctx, spec).items()}


# --------------------------------------------------------------------------------------------- display and precision
def alpha_star(tab, edges, lam0_of_rec, frame_shift="full", min_rho=0.10):
    """Ideal weight of the stale frame per PE6 bin (display beside lambda(rho), E19), in size units.

    e_E = par_wh / s (frame withheld), e_F = par_ew / s - rho (frame path seeing the object at its earlier position;
    frame_shift="lambda0" uses par_ew / s - lambda0 rho, the WP13 text). alpha* = (E[e_E^2] - E[e_E e_F]) /
    (E[e_E^2] + E[e_F^2] - 2 E[e_E e_F]) clipped to [0, 1]. With the full shift, the predicted threshold is the rho
    at which lambda0 = 2 alpha*(rho). Beside it: lambda(rho) = -sum (par - par_sync) d / sum d^2 of the bin's lag rows
    and the mean cross-fitted lambda0 of the bin's rows."""
    look = _lam_lookup(lam0_of_rec)
    m = value_rows(tab, "ii", min_rho)
    rec = np.asarray(tab["rec"])[m]
    sel = lambda c: _f(tab, c)[m]  # noqa: E731
    rho, s, d = sel("rho"), sel("s"), sel("d")
    lam = np.asarray([look(str(x)) for x in rec.tolist()], dtype=np.float64)
    e_e = sel("par_wh") / s
    shift = lam * rho if frame_shift == "lambda0" else rho
    e_f = sel("par_ew") / s - shift
    pull = sel("par") - sel("par_sync")
    J = len(np.asarray(edges).reshape(-1)) + 1
    bi = _bins(rho, edges)
    n = np.bincount(bi, minlength=J).astype(np.float64)

    def bmean(v):
        with np.errstate(all="ignore"):
            return np.where(n > 0, np.bincount(bi, weights=v, minlength=J) / n, np.nan)

    m_ee, m_ff, m_ef = bmean(e_e * e_e), bmean(e_f * e_f), bmean(e_e * e_f)
    with np.errstate(all="ignore"):
        den = m_ee + m_ff - 2 * m_ef
        a = np.where(den > 0, (m_ee - m_ef) / den, np.nan)
        lam_rho = -np.bincount(bi, weights=pull * d, minlength=J) / np.bincount(bi, weights=d * d, minlength=J)
    a = np.where(np.isfinite(a), np.clip(a, 0.0, 1.0), np.nan)
    ok_l = np.isfinite(lam)
    with np.errstate(all="ignore"):
        lam0_bin = np.bincount(bi[ok_l], weights=lam[ok_l], minlength=J) / np.bincount(bi[ok_l], minlength=J)
    return dict(bin=list(range(J)), x=bmean(rho).tolist(), n=n.tolist(), alpha_star=a.tolist(),
                two_alpha_star=(2 * a).tolist(), **{"lambda": np.where(n > 0, lam_rho, np.nan).tolist()},
                lambda0=np.where(n > 0, lam0_bin, np.nan).tolist(), frame_shift=str(frame_shift),
                edges=[float(e) for e in np.asarray(edges).reshape(-1)])


def projected_se(tab, edges, fold_recs, n_total, B=2000, seed=20261124, max_rel_shift=0.2, min_rho=0.10):
    """Blind precision rule (WP31): bootstrap standard error of log(rho*_obs / rho*_pred), route (ii), on the given
    fold's recordings (lambda0 cross-fitted over folds of those recordings), times sqrt(n_fold / n_total). Returns
    the standard error only (float, nan with fewer than 10 usable replicates); no ratio leaves this function."""
    recs = sorted(set(str(r) for r in fold_recs))
    if len(recs) < 2 or not n_total:
        return float("nan")
    recs, C = _plan_matrix(recs, B, seed)
    folds = _crossfit.fold_map(recs)
    fold_arr = _fold_array(recs, folds)
    num, den, _ = _lambda0_sums(tab, recs, max_rel_shift, min_rho)
    cs = _curve_sums(tab, edges, recs, "ii", min_rho)
    reps = _replicates(cs, C, _fold_lambdas(num, den, fold_arr, C), fold_arr)
    se = _sd_log(reps["ratio"])
    return float(se * math.sqrt(len(recs) / float(n_total))) if math.isfinite(se) else float("nan")
