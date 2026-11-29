"""PE5 (gate U, H5): shift equivalence of the stale frame per registered combination, with testability, levels,
controls, the aligned cells and the forest plot.

  kappa              sum C_lag / sum C_shift over objects present in both arms (same recording, decision time, object
                     and lag) with total rho over the lag >= registration.min_rho, lags pooled; C_arm = par^2 -
                     par_sync^2. Interval: delete-one-recording jackknife of log kappa on R - 1 degrees of freedom
                     (stats.jackknife_t). A kappa <= 0 is reported as it is (no truncation, no log of a floor) and
                     fails; its interval is the linear-scale jackknife interval.
  corrected kappa    kappa / f with f the label-only jitter factor (P0-10: per cell and lag; the cell's own
                     registration.kappa_factor_cell.<cell> when registered, else registration.kappa_factor.<ds>,
                     pooled or per k)
  equivalence        the 90% interval inside registration.kappa_margin, with and without f, in every cell of the
                     combination; p = the largest TOST p-value over the cells and both versions
  testability        from the synchronous and shift arms only: lower 95% limit of the mean C_shift above 0 and the
                     point estimate of lambda_shift = sum (par - par_sync) shift_par / sum shift_par^2 >= 0.10
  [X]                the testable combinations plus registered combinations with a missing cell (not equivalent,
                     p = 1); Holm at 0.05 over [X] names combinations
  level 1            [X] >= 1, every combination of [X] equivalent, the pooled appearance-only paste cost over the
                     natural cost has an upper 95% limit <= 0.2 and the bias share (ep_h1.bias_share) a lower 95% limit
                     >= 0.8 in every cell of every testable combination
  level 2            Holm names all but one combination of [X] (two of three when [X] = 3)
  level 3            otherwise; registration.gate_u.level_cap = 2 (pilot projection) caps level 1 at 2
  S5                 displacement-only paste cost over the shift cost per testable combination (first cell), log
                     ratios pooled by inverse variance, 90% interval inside the margin
  controls           natural cost over control cost (C_nat / C_arm, decision 14 of the brief) with a 95% jackknife
                     interval, and the reciprocal; geometry gives about 2 for the random direction

numpy only.
"""
import importlib
import math

import numpy as np

from . import analysis as _A
from . import stats as _stats
from .schema import ARMS, CONTROL_ARMS

RANDOM_NOTE = ("random direction: geometry gives C_nat / C_arm near 2 (C_arm / C_nat near 0.5), because only the "
               "along-track part of a random translation of the same magnitude enters the along-track cost; it is "
               "the control that shows the test can fail")
UNTESTABLE_TEXT = "the frame does not drive localization"
NAN = float("nan")


# --------------------------------------------------------------------------------------------- helpers
def _f(tab, col):
    return np.asarray(tab[col], dtype=np.float64)


def _get(reg, key, default):
    try:
        v = reg[key]
    except (KeyError, TypeError, IndexError):
        return default
    return default if v is None else v


def _ctx_get(ctx, key, default=None):
    return ctx[key] if key in ctx else default


def _missing(ctx, cell, value=False):
    """Reason why a cell is missing (contract 7.7) or ''. PE5 keeps fine-tunes that failed acceptance (value=False)."""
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
    return None


def _margin(reg):
    m = _get(reg, "kappa_margin", [0.8, 1.25])
    return float(m[0]), float(m[1])


def _rows(tab, arm, min_rho, ks=None):
    """Rows of one arm, moving (rho >= min_rho), finite par and par_sync, lag in ks."""
    a = np.asarray(tab["arm"]).astype(np.int64)
    rho = _f(tab, "rho")
    m = (a == ARMS[arm]) & np.isfinite(rho) & (rho >= float(min_rho))
    m &= np.isfinite(_f(tab, "par")) & np.isfinite(_f(tab, "par_sync"))
    if ks is not None:
        m &= np.isin(np.asarray(tab["k"]).astype(np.int64), [int(k) for k in ks])
    return _A.select(tab, m)


def _default_ks(tab, reg, ds=None):
    """Every lag of the table's lag rows; k = 1 dropped when registration.k1_excluded.<ds> (E16 (6))."""
    a = np.asarray(tab["arm"]).astype(np.int64)
    k = np.asarray(tab["k"]).astype(np.int64)
    ks = sorted(set(int(x) for x in k[(a == ARMS["lag"]) & (k >= 1)].tolist()))
    if ds is not None:
        excl = _get(reg, "k1_excluded", {})
        if hasattr(excl, "get") and excl.get(ds):
            ks = [x for x in ks if x != 1]
    return ks


def _factor(reg, ds, factor):
    """(pooled factor, {k: factor}, source) from a number, a registration entry {pooled, k1..k4} or the
    registration (factor None and a dataset)."""
    src = "argument"
    if factor is None:
        kf = _get(reg, "kappa_factor", {})
        if ds is not None and hasattr(kf, "get") and kf.get(ds) is not None:
            factor, src = kf.get(ds), "registration.kappa_factor.{}".format(ds)
        else:
            return 1.0, {}, "none (factor 1)"
    if isinstance(factor, dict):
        pooled = float(factor.get("pooled", 1.0))
        per_k = {}
        for key, v in factor.items():
            if str(key).startswith("k") and str(key)[1:].isdigit() and v is not None:
                per_k[int(str(key)[1:])] = float(v)
        return pooled, per_k, src
    return float(factor), {}, src


def _cell_factor(reg, factors, cell, ds):
    """The registered jitter factor of one cell. P0-10 names f per cell and lag: registration.kappa_factor_cell.<cell>
    when it is registered (cells whose count cell is not the one behind the dataset entry), else factors.<ds>."""
    per_cell = _get(reg, "kappa_factor_cell", {}) or {}
    if hasattr(per_cell, "get") and per_cell.get(cell) is not None:
        return per_cell.get(cell)
    return factors.get(ds) if (ds is not None and hasattr(factors, "get")) else None


def _pair_costs(ta, tb):
    """Costs of the common objects of two arm tables: (C_a, C_b, rec, number of distinct keys)."""
    il, ib, n = _A.kappa_pairs(ta, tb)
    ca = _f(ta, "par")[il] ** 2 - _f(ta, "par_sync")[il] ** 2
    cb = _f(tb, "par")[ib] ** 2 - _f(tb, "par_sync")[ib] ** 2
    return ca, cb, np.asarray(ta["rec"])[il].astype(str), int(n)


def _ratio(num, den, rec, level=0.90, min_objects=20, n_keys=None):
    """Ratio of sums with a delete-one-recording jackknife interval: log scale when positive, else linear scale.
    Interval dict keys: est, lo, hi, se, df, level, n_ok, status, log_est, log_se, positive, n, n_recordings."""
    num = np.asarray(num, dtype=np.float64)
    den = np.asarray(den, dtype=np.float64)
    rec = np.asarray(rec).astype(str)
    recs = sorted(set(rec.tolist()))
    n = int(len(num) if n_keys is None else n_keys)
    with np.errstate(all="ignore"):
        tot = float(den.sum())
        est = float(num.sum() / tot) if tot != 0 else NAN
    base = dict(n=n, n_recordings=len(recs), level=float(level), positive=bool(np.isfinite(est) and est > 0))
    if n < int(min_objects) or len(recs) < 3 or not np.isfinite(est):
        return dict(base, status="insufficient", est=est, lo=NAN, hi=NAN, se=NAN, df=max(len(recs) - 1, 0), n_ok=0,
                    log_est=NAN, log_se=NAN, scale="none",
                    why="{} objects from {} recordings".format(n, len(recs)) if np.isfinite(est) else "zero denominator")
    sums = _stats.rec_sums(rec, recs, a=num, b=den)

    def stat(t):
        return t["a"] / t["b"]

    lin = _stats.jackknife_t(sums, stat, level=level, log=False)
    if base["positive"]:
        jk = _stats.jackknife_t(sums, stat, level=level, log=True)
        return dict(base, status=jk["status"], est=est, lo=jk["lo"], hi=jk["hi"], se=jk["se"], df=jk["df"],
                    n_ok=jk["n_ok"], log_est=jk["log_est"], log_se=jk["log_se"], scale="log", se_linear=lin["se"],
                    lo_linear=lin["lo"], hi_linear=lin["hi"], why=jk.get("why", ""))
    return dict(base, status=lin["status"], est=est, lo=lin["lo"], hi=lin["hi"], se=lin["se"], df=lin["df"],
                n_ok=lin["n_ok"], log_est=NAN, log_se=NAN, scale="linear", se_linear=lin["se"], lo_linear=lin["lo"],
                hi_linear=lin["hi"], why="ratio not positive: linear-scale interval, no log")


def _reciprocal(r):
    """1 / ratio with the reciprocal interval (display)."""
    est, lo, hi = r.get("est", NAN), r.get("lo", NAN), r.get("hi", NAN)
    if r.get("scale") == "log" and r.get("status") == "ok" and lo > 0:
        return dict(est=1.0 / est, lo=1.0 / hi, hi=1.0 / lo)
    return dict(est=(1.0 / est if np.isfinite(est) and est != 0 else NAN), lo=NAN, hi=NAN)


def _interval_only(r):
    return {k: r.get(k) for k in ("est", "lo", "hi", "se", "df", "level", "n_ok", "status", "log_est", "log_se",
                                  "scale")}


def _kappa_core(lag, sh, level, min_objects, margin, f):
    cl, cs, rec, n = _pair_costs(lag, sh)
    r = _ratio(cl, cs, rec, level, min_objects, n)
    m_lo, m_hi = margin
    ok = r["status"] == "ok"
    pos = ok and r["positive"] and r["scale"] == "log"
    f_ok = np.isfinite(f) and f > 0
    kap = _interval_only(r)
    corr = dict(kap)
    if f_ok:
        corr.update(est=r["est"] / f, lo=r["lo"] / f, hi=r["hi"] / f,
                    se=r["se"] / f if np.isfinite(r["se"]) else NAN,
                    log_est=(r["log_est"] - math.log(f)) if np.isfinite(r["log_est"]) else NAN)
    else:
        corr.update(est=NAN, lo=NAN, hi=NAN, status="insufficient")
    lm_lo, lm_hi = math.log(m_lo), math.log(m_hi)
    p = _stats.p_tost(r["log_est"], r["log_se"], r["df"], lm_lo, lm_hi) if pos else 1.0
    pc = _stats.p_tost(corr["log_est"], r["log_se"], r["df"], lm_lo, lm_hi) if (pos and f_ok) else 1.0
    tost = bool(pos and r["lo"] >= m_lo and r["hi"] <= m_hi)
    tost_c = bool(pos and f_ok and corr["lo"] >= m_lo and corr["hi"] <= m_hi)
    return dict(status=r["status"], n=r["n"], n_recordings=r["n_recordings"], kappa=kap, kappa_corrected=corr,
                log_est=r["log_est"], log_se=r["log_se"], df=r["df"], factor=float(f) if f_ok else NAN,
                p_tost=float(p), p_tost_corrected=float(pc), tost=tost, tost_corrected=tost_c,
                positive=bool(r["positive"]), why=r.get("why", ""))


# --------------------------------------------------------------------------------------------- public functions
def kappa_cell(tab, reg, factor=None, ks=None, level=0.90, ds=None):
    """kappa of one cell, uncorrected and divided by the jitter factor, with TOST p-values and per-k values.

    factor: None (the registration entry of ds, or 1 without ds), a number or a {pooled, k1, ..} mapping; ks: lags
    (default every lag of the table, k = 1 dropped when registration.k1_excluded.<ds>). Status "insufficient" below
    registration.min_objects common objects or 3 recordings. Returns {"status", "n", "n_recordings", "kappa",
    "kappa_corrected", "log_est", "log_se", "df", "factor", "p_tost", "p_tost_corrected", "tost", "tost_corrected",
    "positive", "per_k", "ks", "level", "factor_source"}."""
    min_rho = float(_get(reg, "min_rho", 0.10))
    min_obj = int(_get(reg, "min_objects", 20))
    margin = _margin(reg)
    ks = _default_ks(tab, reg, ds) if ks is None else sorted(set(int(k) for k in ks))
    pooled, per_k, src = _factor(reg, ds, factor)
    lag = _rows(tab, "lag", min_rho, ks)
    sh = _rows(tab, "shift", min_rho, ks)
    out = _kappa_core(lag, sh, level, min_obj, margin, pooled)
    pk = {}
    for k in ks:
        lk = _A.select(lag, np.asarray(lag["k"]).astype(np.int64) == k)
        sk = _A.select(sh, np.asarray(sh["k"]).astype(np.int64) == k)
        pk[int(k)] = _kappa_core(lk, sk, level, min_obj, margin, per_k.get(int(k), pooled))
    out.update(per_k=pk, ks=list(ks), level=float(level), factor_source=src)
    return out


def testability(tab, reg, level=0.95, ks=None, ds=None):
    """Testability from the synchronous and shift arms only: lower limit of the mean C_shift (jackknife, level) above
    0 and lambda_shift >= registration.testability_lambda_shift_min (point estimate)."""
    min_rho = float(_get(reg, "min_rho", 0.10))
    thr = float(_get(reg, "testability_lambda_shift_min", 0.10))
    ks = _default_ks(tab, reg, ds) if ks is None else sorted(set(int(k) for k in ks))
    sh = _rows(tab, "shift", min_rho, ks)
    par, sync = _f(sh, "par"), _f(sh, "par_sync")
    c = par ** 2 - sync ** 2
    rec = np.asarray(sh["rec"]).astype(str)
    recs = sorted(set(rec.tolist()))
    reasons = []
    if len(c):
        sums = _stats.rec_sums(rec, recs, c=c, n=np.ones(len(c)))
        jk = _stats.jackknife_t(sums, lambda t: t["c"] / t["n"], level=level)
    else:
        jk = dict(est=NAN, lo=NAN, hi=NAN, se=NAN, df=0, level=level, n_ok=0, status="insufficient")
    sp = _f(sh, "shift_par")
    ok = np.isfinite(sp)
    den = float(np.sum(sp[ok] ** 2))
    lam = float(np.sum((par - sync)[ok] * sp[ok]) / den) if den > 0 else NAN
    c_ok = bool(jk.get("status") == "ok" and np.isfinite(jk["lo"]) and jk["lo"] > 0)
    l_ok = bool(np.isfinite(lam) and lam >= thr)
    if not c_ok:
        reasons.append("lower {:.0f}% limit of C_shift not above 0".format(100 * level) if jk.get("status") == "ok"
                       else "C_shift interval {}".format(jk.get("status")))
    if not l_ok:
        reasons.append("lambda_shift {:.3f} below {}".format(lam, thr))
    return dict(testable=bool(c_ok and l_ok), c_shift={k: jk.get(k) for k in ("est", "lo", "hi", "se", "df", "level",
                                                                               "n_ok", "status")},
                lambda_shift=lam, lambda_shift_min=thr, n=int(len(c)), n_recordings=len(recs), ks=list(ks),
                reasons=reasons, text="" if (c_ok and l_ok) else UNTESTABLE_TEXT)


def control_ratios(tab, reg, level=0.95, k=2):
    """Per control arm, on objects common to the arm and the lag arm at the control lag k: the natural cost over the
    control cost C_nat / C_arm with a jackknife interval (log scale when positive), and the reciprocal C_arm / C_nat
    for display."""
    min_rho = float(_get(reg, "min_rho", 0.10))
    min_obj = int(_get(reg, "min_objects", 20))
    lag = _rows(tab, "lag", min_rho, [k])
    out = {"k": int(k), "ratio": "C_nat / C_arm", "arms": {}, "notes": [RANDOM_NOTE]}
    for arm in CONTROL_ARMS:
        ta = _rows(tab, arm, min_rho, [k])
        if not len(ta["k"]):
            out["arms"][arm] = dict(status="absent")
            continue
        ca, cn, rec, n = _pair_costs(ta, lag)
        r = _ratio(cn, ca, rec, level, min_obj, n)
        r["reciprocal"] = _reciprocal(r)
        out["arms"][arm] = r
    return out


def aligned_direction(tab, reg, k=1, factor=None, ds=None, level=0.95):
    """Aligned cells: kappa at lag k (jitter-corrected by default through the registration); consistent with the
    predicted direction when the upper limit of the two-sided 95% interval of log kappa is below 0 (kappa < 1). A
    kappa <= 0 uses its linear-scale interval (upper limit below 1)."""
    kc = kappa_cell(tab, reg, factor=factor, ks=[int(k)], level=level, ds=ds)
    hi_c, hi_u = kc["kappa_corrected"]["hi"], kc["kappa"]["hi"]
    ok = kc["status"] == "ok"
    return dict(k=int(k), kappa=kc["kappa"], kappa_corrected=kc["kappa_corrected"], status=kc["status"],
                n=kc["n"], n_recordings=kc["n_recordings"], factor=kc["factor"],
                consistent=bool(ok and np.isfinite(hi_c) and hi_c < 1.0),
                consistent_uncorrected=bool(ok and np.isfinite(hi_u) and hi_u < 1.0), positive=kc["positive"])


def ratio_ts_align(tab_ts, tab_align, reg, k=1, level=0.95):
    """kappa(Align + Time Shift) / kappa(Align-only) at lag k on the recordings common to both cells, recording-paired
    jackknife on the log scale; secondary criterion: upper limit <= 1. Both cells share the dataset's jitter factor,
    which cancels in the ratio."""
    min_rho = float(_get(reg, "min_rho", 0.10))
    min_obj = int(_get(reg, "min_objects", 20))
    lt, st, rt, nt = _pair_costs(_rows(tab_ts, "lag", min_rho, [k]), _rows(tab_ts, "shift", min_rho, [k]))
    la, sa, ra, na = _pair_costs(_rows(tab_align, "lag", min_rho, [k]), _rows(tab_align, "shift", min_rho, [k]))
    recs = sorted(set(rt.tolist()) & set(ra.tolist()))
    base = dict(k=int(k), n_ts=nt, n_align=na, n_recordings=len(recs), level=float(level))
    if nt < min_obj or na < min_obj or len(recs) < 3:
        return dict(base, status="insufficient", est=NAN, lo=NAN, hi=NAN, se=NAN, df=max(len(recs) - 1, 0),
                    pass_secondary=False)
    s1 = _stats.rec_sums(rt, recs, l=lt, s=st)
    s2 = _stats.rec_sums(ra, recs, l=la, s=sa)
    sums = {"lt": s1["l"], "st": s1["s"], "la": s2["l"], "sa": s2["s"]}

    def stat(t):
        return (t["lt"] / t["st"]) / (t["la"] / t["sa"])

    with np.errstate(all="ignore"):
        est = float(stat({key: np.float64(np.sum(v)) for key, v in sums.items()}))
    log = bool(np.isfinite(est) and est > 0)
    jk = _stats.jackknife_t(sums, stat, level=level, log=log)
    ok = jk.get("status") == "ok"
    return dict(base, status=jk["status"], est=est, lo=jk["lo"], hi=jk["hi"], se=jk["se"], df=jk["df"],
                log_est=jk.get("log_est", NAN), log_se=jk.get("log_se", NAN), scale="log" if log else "linear",
                pass_secondary=bool(ok and np.isfinite(jk["hi"]) and jk["hi"] <= 1.0))


def _paste_ratio(tab, reg, num_arm, den_arm, k, level):
    """sum C_num / sum C_den over objects common to both arms at lag k (moving), jackknife on the log scale."""
    min_rho = float(_get(reg, "min_rho", 0.10))
    min_obj = int(_get(reg, "min_objects", 20))
    ta, tb = _rows(tab, num_arm, min_rho, [k]), _rows(tab, den_arm, min_rho, [k])
    if not len(ta["k"]) or not len(tb["k"]):
        return dict(status="absent", est=NAN, lo=NAN, hi=NAN, se=NAN, log_est=NAN, log_se=NAN, scale="none",
                    positive=False, n=0, n_recordings=0)
    ca, cb, rec, n = _pair_costs(ta, tb)
    return _ratio(ca, cb, rec, level, min_obj, n)


def _pool_ratios(entries, level):
    """Inverse-variance pool of per-combination ratios: on the log scale (stats.inverse_variance_pool) when every
    entry is positive with a log-scale standard error; otherwise on the original scale with the jackknife standard
    errors and a normal quantile (a non-positive ratio has no logarithm)."""
    use = {n: e for n, e in entries.items() if e.get("status") == "ok"}
    if not use:
        return dict(status="insufficient", est=NAN, lo=NAN, hi=NAN, k=0, scale="none", members=[])
    if all(e.get("scale") == "log" and np.isfinite(e.get("log_se", NAN)) and e["log_se"] > 0 for e in use.values()):
        p = _stats.inverse_variance_pool([e["log_est"] for e in use.values()], [e["log_se"] for e in use.values()],
                                         level=level)
        p.update(status="ok" if p["k"] else "insufficient", scale="log", members=list(use))
        return p
    y = np.asarray([e["est"] for e in use.values()], dtype=np.float64)
    s = np.asarray([e.get("se_linear", e.get("se", NAN)) for e in use.values()], dtype=np.float64)
    ok = np.isfinite(y) & np.isfinite(s) & (s > 0)
    if not ok.any():
        return dict(status="insufficient", est=NAN, lo=NAN, hi=NAN, k=0, scale="linear", members=[])
    w = 1.0 / s[ok] ** 2
    mu = float(np.sum(w * y[ok]) / np.sum(w))
    se = float(math.sqrt(1.0 / np.sum(w)))
    z = _stats.norm_ppf(1.0 - (1.0 - level) / 2.0)
    return dict(status="ok", est=mu, lo=mu - z * se, hi=mu + z * se, se=se, k=int(ok.sum()), level=float(level),
                scale="linear", members=[n for n, o in zip(use, ok) if o],
                note="a ratio was not positive: pooled on the original scale")


def _bias_share(tab, reg, ds):
    """ep_h1.bias_share (WP10) with the dataset's sigma_j; None when the module is not available."""
    try:
        h1 = importlib.import_module(".ep_h1", __package__)
    except ImportError:
        return None
    sig = _get(reg, "sigma_j", {})
    sigma = float(sig.get(ds, NAN)) if hasattr(sig, "get") else NAN
    return h1.bias_share(tab, reg, ds, sigma, arm="lag", level=0.95)


# --------------------------------------------------------------------------------------------- endpoint
def run(ctx, spec):
    """PE5 endpoint (contract 9.3 with "combinations" in place of "detectors"); parts["S5"] holds S5."""
    reg = ctx["reg"]
    cfg = _ctx_get(ctx, "cfg", {}) or {}
    combos_cfg = cfg.get("combinations", {}) if hasattr(cfg, "get") else {}
    names = list(spec.get("combinations") or list(combos_cfg))
    level = float(spec.get("level", 0.90))
    alpha = float(spec.get("alpha", 0.05))
    crit = dict(spec.get("criteria") or {})
    ck = int(spec.get("control_k", 2))
    paste_max = float(_get(reg, crit.get("paste_app_max", "paste_app_max"), 0.2))
    bias_min = float(_get(reg, crit.get("bias_share_min", "bias_share_min"), 0.8))
    factors = _get(reg, crit.get("factor", "kappa_factor"), {})
    gate_u = _get(reg, crit.get("level_cap", "gate_u"), {})
    cap = gate_u.get("level_cap") if hasattr(gate_u, "get") else None
    s5_spec = dict((spec.get("parts") or {}).get("S5") or {})
    s5_level = float(s5_spec.get("level", 0.90))
    notes = []
    cache = {}

    def cell_eval(cell):
        if cell not in cache:
            tab = ctx["tab"][cell]
            ds = _dataset(ctx, cell)
            ks = _default_ks(tab, reg, ds)
            fac = _cell_factor(reg, factors, cell, ds)
            cache[cell] = dict(dataset=ds, ks=ks, testability=testability(tab, reg, level=0.95, ks=ks, ds=ds),
                               kappa=kappa_cell(tab, reg, factor=fac, ks=ks, level=level, ds=ds))
        return cache[cell]

    combos = {}
    for name in names:
        cells = list((combos_cfg.get(name) or {}).get("cells") or [])
        miss = {c: _missing(ctx, c) for c in cells}
        miss = {c: w for c, w in miss.items() if w}
        if not cells or miss:
            combos[name] = dict(status="missing", cells=cells, missing=miss or {"": "no registered cell"},
                                testable=None, in_X=True, pass_=False, p=1.0,
                                note="registered combination with a missing cell: counts as not equivalent")
            notes.append("{}: missing cell {} counts as not equivalent (p = 1)".format(name, sorted(miss)))
            continue
        ev = {c: cell_eval(c) for c in cells}
        testable = all(ev[c]["testability"]["testable"] for c in cells)
        p = max(max(ev[c]["kappa"]["p_tost"], ev[c]["kappa"]["p_tost_corrected"]) for c in cells)
        equiv = all(ev[c]["kappa"]["tost"] and ev[c]["kappa"]["tost_corrected"] for c in cells)
        combos[name] = dict(status="ok", cells=cells, testable=bool(testable), in_X=bool(testable),
                            pass_=bool(equiv and testable), p=float(p), equivalent=bool(equiv),
                            cell_results={c: dict(testability=ev[c]["testability"], kappa=ev[c]["kappa"],
                                                  dataset=ev[c]["dataset"], ks=ev[c]["ks"]) for c in cells},
                            text="" if testable else UNTESTABLE_TEXT)
        if not testable:
            notes.append("{}: untestable ({}), leaves [X] and the pooling".format(name, UNTESTABLE_TEXT))
    in_x = [n for n in names if combos[n]["in_X"]]
    X = len(in_x)
    hol = _stats.holm({n: combos[n]["p"] for n in in_x}, alpha) if in_x else dict(named=[], thresholds={})
    named = list(hol["named"])
    avail = [n for n in in_x if combos[n]["status"] == "ok"]
    # level-1 conditions: pooled appearance-only paste cost and the bias share
    app = {}
    for n in avail:
        first = combos[n]["cells"][0]
        app[n] = _paste_ratio(ctx["tab"][first], reg, "paste_app", "lag", ck, 0.95)
    app_pool = _pool_ratios(app, 0.95)
    paste_ok = bool(app_pool.get("status") == "ok" and np.isfinite(app_pool["hi"]) and app_pool["hi"] <= paste_max)
    bias = {}
    bias_ok = bool(avail)
    for n in avail:
        for c in combos[n]["cells"]:
            ds = _dataset(ctx, c)
            bs = _bias_share(ctx["tab"][c], reg, ds)
            if bs is None:
                bias[c] = dict(status="not_run", why="p11.ep_h1 not available")
                bias_ok = False
                continue
            lo = bs.get("lo", NAN)
            lo = float(lo) if lo is not None else NAN
            ok = bool(bs.get("status", "ok") == "ok" and np.isfinite(lo) and lo >= bias_min)
            bias[c] = dict(bs, pass_min=ok)
            bias_ok = bias_ok and ok
    if any(b.get("status") == "not_run" for b in bias.values()):
        notes.append("bias share not available (p11.ep_h1): level 1 cannot be reached")
    all_pass = bool(X) and all(combos[n]["pass_"] for n in in_x)
    if X and all_pass and paste_ok and bias_ok:
        level_raw = 1
    elif X and len(named) >= max(X - 1, 1):
        level_raw = 2
    else:
        level_raw = 3
    lev = level_raw
    if cap is not None and int(cap) == 2 and lev == 1:
        lev = 2
        notes.append("gate U capped at level 2 by the pilot projection (registration.gate_u.level_cap)")
    # S5: displacement-only paste over the shift cost, pooled over the testable combinations
    disp = {}
    for n in avail:
        first = combos[n]["cells"][0]
        disp[n] = _paste_ratio(ctx["tab"][first], reg, "paste_disp", "shift", ck, s5_level)
    s5_pool = _pool_ratios(disp, s5_level)
    m_lo, m_hi = _margin(reg)
    s5_pass = bool(s5_pool.get("status") == "ok" and np.isfinite(s5_pool["lo"]) and np.isfinite(s5_pool["hi"])
                   and s5_pool["lo"] >= m_lo and s5_pool["hi"] <= m_hi)
    s5 = dict(id="S5", status=s5_pool.get("status"), est=s5_pool.get("est"), lo=s5_pool.get("lo"),
              hi=s5_pool.get("hi"), level=s5_level, k=ck, pass_=s5_pass, pooled=s5_pool, entries=disp,
              margin=[m_lo, m_hi])
    if not avail:
        notes.append("S5: no testable combination with data")
    secondary = dict(paste_app=dict(pooled=app_pool, entries=app, max=paste_max, pass_=paste_ok),
                     bias_share=dict(cells=bias, min=bias_min, pass_=bias_ok), controls={}, aligned={},
                     exploratory={})
    for n in names:
        if combos[n]["status"] != "ok":
            continue
        for c in combos[n]["cells"]:
            if c not in secondary["controls"]:
                secondary["controls"][c] = control_ratios(ctx["tab"][c], reg, level=0.95, k=ck)
    # aligned PKU cells and the Time Shift / Align ratio
    for c in list(cfg.get("aligned", []) if hasattr(cfg, "get") else []):
        ds = _dataset(ctx, c)
        if ds != "pku":
            continue
        why = _missing(ctx, c)
        if why:
            secondary["aligned"][c] = dict(status="missing", why=why)
            continue
        fac = _cell_factor(reg, factors, c, ds)
        secondary["aligned"][c] = aligned_direction(ctx["tab"][c], reg, k=1, factor=fac, ds=ds, level=0.95)
    ts_align = dict(spec.get("ts_align") or {"ts": "faod_pku_ts", "align": "faod_pku_align"})
    if not _missing(ctx, ts_align["ts"]) and not _missing(ctx, ts_align["align"]):
        secondary["ratio_ts_align"] = ratio_ts_align(ctx["tab"][ts_align["ts"]], ctx["tab"][ts_align["align"]], reg,
                                                     k=1, level=0.95)
    else:
        secondary["ratio_ts_align"] = dict(status="missing", cells=ts_align)
    # excluded (exploratory) and forest-only cells: kappa reported, never in the intersection-union test
    texts = {}
    excl = cfg.get("excluded", {}) if hasattr(cfg, "get") else {}
    for ename, e in (excl.items() if hasattr(excl, "items") else []):
        for c in list((e or {}).get("cells") or []):
            texts[c] = "excluded from PE5 ({}): {}".format(ename, (e or {}).get("reason", "exploratory"))
    for c in list(cfg.get("forest_only", []) if hasattr(cfg, "get") else []):
        texts[c] = "forest plot only"
    cells_cfg = _ctx_get(ctx, "cells", {}) or {}
    for c, text in texts.items():
        why = _missing(ctx, c)
        if why:
            secondary["exploratory"][c] = dict(status="missing", why=why, text=text)
            continue
        info_text = cells_cfg[c].get("exploratory") if (c in cells_cfg and hasattr(cells_cfg[c], "get")) else None
        ds = _dataset(ctx, c)
        fac = _cell_factor(reg, factors, c, ds)
        kc = kappa_cell(ctx["tab"][c], reg, factor=fac, level=level, ds=ds)
        secondary["exploratory"][c] = dict(kc, text=text, exploratory=info_text or text)
    for n in combos:
        combos[n]["pass"] = bool(combos[n].pop("pass_"))
    s5["pass"] = bool(s5.pop("pass_"))
    secondary["paste_app"]["pass"] = bool(secondary["paste_app"].pop("pass_"))
    secondary["bias_share"]["pass"] = bool(secondary["bias_share"].pop("pass_"))
    key = {1: "keep", 2: "level2", 3: "level3"}[lev]
    untestable = [n for n in names if combos[n]["status"] == "ok" and not combos[n]["testable"]]
    return {"id": "PE5", "status": "ok", "combinations": combos,
            "naming": {"method": "holm", "alpha": alpha, "named": named, "p": {n: combos[n]["p"] for n in in_x},
                       "thresholds": hol.get("thresholds", {})},
            "pass": bool(lev == 1), "pass_all": bool(all_pass), "n_named": len(named), "X": X, "in_X": in_x,
            "level": lev, "level_uncapped": level_raw, "level_cap": cap,
            "wording": {"key": key, "level": lev, "X": X, "k": len(named), "named": named, "untestable": untestable},
            "secondary": secondary, "parts": {"S5": s5}, "notes": notes}


def _testable_combinations(ctx, spec):
    """{name: testable} from ctx['results']['PE5'] when present, else recomputed from the sync and shift arms."""
    res = _ctx_get(ctx, "results", {}) or {}
    if "PE5" in res and isinstance(res["PE5"], dict) and "combinations" in res["PE5"]:
        return {n: (c.get("status") == "ok" and bool(c.get("testable"))) for n, c in res["PE5"]["combinations"].items()}
    reg = ctx["reg"]
    cfg = _ctx_get(ctx, "cfg", {}) or {}
    combos_cfg = cfg.get("combinations", {}) if hasattr(cfg, "get") else {}
    out = {}
    for name in list(spec.get("combinations") or list(combos_cfg)):
        cells = list((combos_cfg.get(name) or {}).get("cells") or [])
        if not cells or any(_missing(ctx, c) for c in cells):
            out[name] = False
            continue
        out[name] = all(testability(ctx["tab"][c], reg, ds=_dataset(ctx, c),
                                    ks=_default_ks(ctx["tab"][c], reg, _dataset(ctx, c)))["testable"] for c in cells)
    return out


def forest(ctx, spec):
    """Forest plot: every cell with lag and shift rows (jitter-corrected kappa and its jackknife interval); the
    random-effects pooled estimate (stats.random_effects, no prediction interval) covers the first cell of each
    testable combination whose cell has pool: true and a positive kappa. Cells with pool: false never enter the
    pooling; a kappa <= 0 is listed with a note and not pooled (no truncation)."""
    reg = ctx["reg"]
    cfg = _ctx_get(ctx, "cfg", {}) or {}
    combos_cfg = cfg.get("combinations", {}) if hasattr(cfg, "get") else {}
    cells_cfg = _ctx_get(ctx, "cells", {}) or {}
    level = float(spec.get("forest_level", 0.95))
    factors = _get(reg, "kappa_factor", {})
    entries, notes = [], []
    testable = _testable_combinations(ctx, spec)
    members = {}
    for name, ok in testable.items():
        cells = list((combos_cfg.get(name) or {}).get("cells") or [])
        if ok and cells:
            members[cells[0]] = name
    by_cell = {}
    for cell in list(cells_cfg):
        why = _missing(ctx, cell)
        if why:
            entries.append(dict(cell=cell, status="missing", why=why, member=False))
            continue
        tab = ctx["tab"][cell]
        if not np.any(np.asarray(tab["arm"]).astype(np.int64) == ARMS["shift"]):
            notes.append("{}: no shift rows, not in the forest plot".format(cell))
            continue
        ds = _dataset(ctx, cell)
        fac = _cell_factor(reg, factors, cell, ds)
        kc = kappa_cell(tab, reg, factor=fac, level=level, ds=ds)
        info = cells_cfg[cell] if hasattr(cells_cfg[cell], "get") else {}
        pool_flag = bool(info.get("pool", False))
        e = dict(cell=cell, dataset=ds, status=kc["status"], kappa_corrected=kc["kappa_corrected"], kappa=kc["kappa"],
                 n=kc["n"], n_recordings=kc["n_recordings"], pool=pool_flag, combination=members.get(cell),
                 member=False, note="")
        if cell in members:
            if not pool_flag:
                e["note"] = "pool: false, not pooled"
            elif kc["status"] != "ok" or not kc["positive"]:
                e["note"] = "kappa <= 0 or insufficient: listed, not pooled (no truncation)"
            else:
                e["member"] = True
        elif kc["status"] == "ok" and not kc["positive"]:
            e["note"] = "kappa <= 0: listed (no truncation)"
        entries.append(e)
        by_cell[cell] = e
    mem = [e for e in entries if e.get("member")]
    y = [e["kappa_corrected"]["log_est"] for e in mem]
    s = [e["kappa_corrected"]["log_se"] for e in mem]
    pooled = dict(k=len(mem), members=[e["cell"] for e in mem])
    if len(mem) >= 2:
        re = _stats.random_effects(y, s, level=0.95, prediction=False)
        pooled.update(re)
        if "mu" in re:
            pooled.update(est=math.exp(re["mu"]), lo=math.exp(re["ci_lo"]), hi=math.exp(re["ci_hi"]))
    elif len(mem) == 1:
        e = mem[0]["kappa_corrected"]
        pooled.update(est=e["est"], lo=e["lo"], hi=e["hi"], note="one testable combination: its own interval")
    else:
        pooled.update(est=NAN, lo=NAN, hi=NAN, note="no testable combination to pool")
    return dict(entries=entries, pooled=pooled, level=level, notes=notes, prediction_interval=False)
