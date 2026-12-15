"""Reference statistics for tests/selftest_xcal.py: the stratum masks and the delete-one-recording jackknife, an
independent implementation against which the xcal timing statistics are
checked. numpy and p11.stats only.
"""
import numpy as np

from p11 import stats as S

_NAN = float("nan")


def _get(m, key, default=None):
    """m[key] for plain and lazy mappings alike (only `in` and item access are used)."""
    if m is None:
        return default
    try:
        return m[key] if key in m else default
    except (KeyError, TypeError):
        return default


def sigma_j(reg, ds):
    """Registered label jitter of a dataset in label pixels; 0.0 (no correction) when it is not registered."""
    v = _get(reg, "sigma_j")
    if isinstance(v, dict) or (v is not None and hasattr(v, "keys")):
        v = _get(v, ds) if ds is not None else None
    try:
        v = float(v)
    except (TypeError, ValueError):
        return 0.0
    return v if np.isfinite(v) and v > 0 else 0.0


def thresholds(reg, ds=None):
    """Stratum thresholds of a dataset (registration.strata.<ds>); the flat keys are the fallback."""
    th = (reg.get("strata") or {}).get(ds) if ds is not None else None
    if th is None:
        th = {k: reg[k] for k in ("fast_rho_per_interval", "small_size_px")}
    return th


def _density_of(tab, density):
    """Event density per row from {(rec, t_idx, obj): density}; nan where the mapping has no entry."""
    n = len(tab["k"])
    out = np.full(n, np.nan)
    if not density:
        return out
    rec = np.asarray(tab["rec"]).astype(str)
    t_idx = np.asarray(tab["t_idx"]).astype(np.int64)
    obj = np.asarray(tab["obj"]).astype(np.int64)
    for i in range(n):
        v = density.get((rec[i], int(t_idx[i]), int(obj[i])))
        if v is not None:
            out[i] = float(v)
    return out


def _rec_sums(tab_rec, recs, **values):
    """Per-recording sums (in the order of recs) of row values; non-finite values and unknown recordings are left
    out."""
    idx = {r: i for i, r in enumerate(recs)}
    codes = np.array([idx.get(r, -1) for r in tab_rec], dtype=int)
    out = {}
    for name, v in values.items():
        v = np.asarray(v, dtype=float)
        ok = (codes >= 0) & np.isfinite(v)
        out[name] = np.bincount(codes[ok], weights=v[ok], minlength=len(recs)).astype(float)
    return out


def _jk(rec, level, stat, log=False, **values):
    """Jackknife-t of stat(per-recording sums) over the recordings with at least one row (values: row arrays; a
    non-finite value is left out of its own sum)."""
    rec = np.asarray(rec).astype(str)
    recs = sorted(set(rec.tolist()))
    sums = _rec_sums(rec, recs, **values)
    if not recs:
        out = S.jackknife_values(_NAN, np.zeros(0), level=level, log=log)
    else:
        out = S.jackknife_t(sums, stat, level=level, log=log)
    out = {k: v for k, v in out.items() if k != "theta_loo"}
    out["n_recordings"] = len(recs)
    return out


def mean_jk(tab, x, level=0.95):
    """Jackknife-t interval of the mean of a row value over recordings (non-finite values left out): the statistic is
    sum x / n from per-recording sums. Adds n (finite rows) and n_recordings."""
    x = np.asarray(x, dtype=float).reshape(-1)
    fin = np.isfinite(x)
    rec = np.asarray(tab["rec"]).astype(str)
    out = _jk(rec[fin], level, lambda m: m["x"] / m["n"], x=x[fin], n=np.ones(int(fin.sum())))
    out["n"] = int(fin.sum())
    return out


def _slope_jk(sub, level=0.95, num=None, den=None):
    """Slope through the origin -sum s d / sum d^2 (s = par - par_sync) with its jackknife interval; num and den
    replace s d and d^2 (lambda_shift: s shift_par and shift_par^2, sign handled by the caller)."""
    if num is None:
        s = np.asarray(sub["par"], float) - np.asarray(sub["par_sync"], float)
        d = np.asarray(sub["d"], float)
        num, den = -s * d, d * d
    fin = np.isfinite(num) & np.isfinite(den)
    rec = np.asarray(sub["rec"]).astype(str)
    out = _jk(rec[fin], level, lambda m: m["sd"] / m["dd"], sd=num[fin], dd=den[fin])
    out["n"] = int(fin.sum())
    return out


def strata(tab, reg, ds=None, density=None):
    """Row masks of the strata: all, fast (rho per interval >= the registered
    threshold), slow, small (sqrt(w h) below the small-object threshold), moving (total rho >= min_rho),
    fast_or_small, pedestrian (class registration.pedestrian_class.<ds>), accel (accelerating or
    turning: constant-velocity residual > accel_k_sigma * sigma_j; false when the residual is nan or sigma_j is not
    registered) and sparse (event density of (rec, t_idx, obj) <= registration.sparse_events_q25.<ds>, from the
    ``density`` mapping; false without it)."""
    th = thresholds(reg, ds)
    n = len(tab["k"])
    rho = np.asarray(tab["rho"], dtype=float)
    rho_int = rho / np.maximum(np.asarray(tab["k"], dtype=float), 1.0)
    fast = rho_int >= th["fast_rho_per_interval"]
    small = np.asarray(tab["s"], dtype=float) < th["small_size_px"]
    out = dict(all=np.ones(n, bool), fast=fast, slow=rho_int < th["fast_rho_per_interval"], small=small,
               moving=rho >= reg["min_rho"], fast_or_small=fast | small)
    pc = _get(reg, "pedestrian_class")
    ped = _get(pc, ds) if (pc is not None and ds is not None and not isinstance(pc, (int, float))) else None
    out["pedestrian"] = (np.asarray(tab["cls"]).astype(np.int64) == int(ped)) if (ped is not None and "cls" in tab) \
        else np.zeros(n, bool)
    sig = sigma_j(reg, ds)
    if sig > 0 and "cv_resid" in tab:
        cv = np.asarray(tab["cv_resid"], dtype=float)
        out["accel"] = np.isfinite(cv) & (cv > float(_get(reg, "accel_k_sigma", 3.0)) * sig)
    else:
        out["accel"] = np.zeros(n, bool)
    q25 = _get(_get(reg, "sparse_events_q25") or {}, ds) if ds is not None else None
    if density and q25 is not None:
        dens = _density_of(tab, density)
        out["sparse"] = np.isfinite(dens) & (dens <= float(q25))
    else:
        out["sparse"] = np.zeros(n, bool)
    return out
