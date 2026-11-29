"""Per-cell summaries and the gate A, H6 and descriptive analyses of the measured tables (contract 10.11, WP16): gate
A (PE1, residual bias after temporal alignment), paired contrasts between cells (H6), the DSEC protocol analysis
(costs relative to the 50 ms frame the ERA-Det DSEC weights were trained with), the recalibration analysis by frame
age, the controls, strata, recording conditions, the router weight by displacement, robustness outputs, objects first
labelled after capture, SIMEX sensitivities and the FAOD Time Shift cost split.

Confirmatory numbers (gate A, the H6 contrast) and the new descriptive outputs use delete-one-recording jackknife-t
intervals of statistics of per-recording sums (contract 9.2, ``mean_jk``). Display numbers of the older per-cell
summaries keep the recording bootstrap of a resampling plan (``mean_boot``, ``_boot``), whose replicates weight the
per-recording sums by how often each recording was drawn (p11.stats.sum_bootstrap). The bias share is the one of PE7
(``ep_h1.bias_share``).

Thresholds come from the registration block of config/analysis.yaml; keys added in this round are read with defaults,
so the minimal registration of tests/selftest_p11.py still works. The values marked PHASE0 there must be replaced by
the Phase 0 values before any outcome is computed.
"""
import json

import numpy as np

from . import analysis as A
from . import ep_h1
from . import stats as S

EPS = 1e-9
_NAN = float("nan")
CONTROL_ARMS = ("shift_rand", "shift_cross", "shift_away", "paste_disp", "paste_app")
STRATA_BASE = ("all", "fast", "slow", "small")
STRATA_EXTRA = ("pedestrian", "accel", "sparse")


def _get(m, key, default=None):
    return ep_h1._get(m, key, default)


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


def strata(tab, reg, ds=None, density=None):
    """Row masks of the strata (section 5 of the preregistration): all, fast (rho per interval >= the registered
    threshold), slow, small (sqrt(w h) below the small-object threshold), moving (total rho >= min_rho),
    fast_or_small (the gate A fallback), pedestrian (class registration.pedestrian_class.<ds>), accel (accelerating or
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
    sig = ep_h1.sigma_j(reg, ds)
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


def _strata(tab, reg, ds=None, density=None):
    """Alias of strata (the name used before this round)."""
    return strata(tab, reg, ds, density)


# ----------------------------------------------------------------------------------------------- intervals
def _boot(tab, plan, stat, level=0.95, **values):
    return S.sum_bootstrap(S.rec_sums(tab["rec"], plan[0], **values), stat, plan, level)


def mean_boot(tab, plan, x, level=0.95):
    """Mean of a row value over the rows (non-finite values left out), with its recording bootstrap (display)."""
    x = np.asarray(x, dtype=float)
    fin = np.isfinite(x)
    return _boot(tab, plan, lambda m: m["x"] / m["n"], level, x=np.where(fin, x, 0.0), n=fin.astype(float))


def _jk(rec, level, stat, log=False, **values):
    """Jackknife-t of stat(per-recording sums) over the recordings with at least one row (values: row arrays; a
    non-finite value is left out of its own sum)."""
    rec = np.asarray(rec).astype(str)
    recs = sorted(set(rec.tolist()))
    sums = S.rec_sums(rec, recs, **values)
    if not recs:
        out = S.jackknife_values(_NAN, np.zeros(0), level=level, log=log)
    else:
        out = S.jackknife_t(sums, stat, level=level, log=log)
    out = {k: v for k, v in out.items() if k != "theta_loo"}
    out["n_recordings"] = len(recs)
    return out


def mean_jk(tab, x, level=0.95):
    """Jackknife-t interval of the mean of a row value over recordings (non-finite values left out): the statistic is
    sum x / n from per-recording sums (contract 9.2). Adds n (finite rows) and n_recordings."""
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


def _scale(iv, c):
    out = dict(iv)
    for key in ("est", "lo", "hi", "se"):
        if key in out and out[key] is not None:
            out[key] = float(out[key]) * c
    return out


# ----------------------------------------------------------------------------------------------- per cell
def _measures(sub, plan, ref="par_sync", ce_ref="ce_sync", disp_scale=None, reg=None, ds=None):
    """Lag fraction, inherited latency, identity cost, bias share (PE7 definition, key bias_fraction) and cost of the
    rows in sub, relative to the reference arm (columns ref and ce_ref). disp_scale rescales the displacement for the
    lag fraction (the extra displacement beyond a lag-1 reference is (k - 1) / k of it under a constant velocity).
    With the lag-1 reference the bias share is computed on a view in which the reference takes the place of the
    synchronous arm (its offset from the fitted centre shifted by the same amount as the synchronous one); the
    label-noise terms of that view are those of the synchronous reference, so the number is descriptive."""
    s = sub["par"] - sub[ref]
    d = sub["d"] * (1.0 if disp_scale is None else disp_scale)
    reg = reg if reg is not None else {}
    view = sub
    if ref != "par_sync":
        view = dict(sub)
        view["par_sync"] = np.asarray(sub[ref], float)
        if "par_sync_lfo" in sub:
            view["par_sync_lfo"] = np.asarray(sub[ref], float) + (np.asarray(sub["par_sync_lfo"], float)
                                                                   - np.asarray(sub["par_sync"], float))
        view["d"] = np.asarray(d, float)
    if all(c in view for c in ("par_lfo", "par_sync_lfo")):
        bs = ep_h1.bias_share(view, reg, ds, ep_h1.sigma_j(reg, ds))
        bf = {k: bs[k] for k in ("est", "lo", "hi", "se", "df", "level", "status") if k in bs}
    else:
        bf = dict(est=_NAN, lo=_NAN, hi=_NAN, status="insufficient")
    return dict(
        n=int(len(sub["k"])),
        lam=_boot(sub, plan, lambda m: -m["sd"] / m["dd"], sd=s * d, dd=d ** 2),
        latency_ms=mean_boot(sub, plan, -s / np.maximum(sub["speed"], EPS)),
        identity_ce=mean_boot(sub, plan, sub["ce"] - sub[ce_ref]),
        bias_fraction=bf,
        cost=mean_boot(sub, plan, sub["par"] ** 2 - sub[ref] ** 2),
    )


def cell_measures(tab, reg, plan, ds=None, density=None):
    """Per lag k and stratum (moving objects): lag fraction, inherited latency, identity cost, bias share and cost
    relative to the synchronous frame (strata all, fast, slow, small and, when present, pedestrian, accel, sparse);
    and the lag fraction per lag and bin of total rho over the lag (registration.lambda_bin_edges.<ds>), keys
    lambda_rho_k<k>_bin<b>; rho per interval only defines the fast stratum."""
    out = {}
    lag = A.select(tab, A.arm_mask(tab, "lag"))
    st = strata(lag, reg, ds, density)
    names = list(STRATA_BASE) + [x for x in STRATA_EXTRA if st[x].any()]
    ks = sorted(set(np.asarray(lag["k"]).tolist()))
    for k in ks:
        for sname in names:
            m = (lag["k"] == k) & st[sname] & st["moving"]
            n = int(m.sum())
            out[f"k{k}_{sname}"] = dict(n=n) if n < 5 else _measures(A.select(lag, m), plan, reg=reg, ds=ds)
    edges = ep_h1.bin_edges(reg, ds)
    if len(edges):
        b = np.digitize(np.asarray(lag["rho"], float), edges)
        bounds = [float(reg["min_rho"])] + [float(e) for e in edges] + [float("inf")]
        for k in ks:
            for bi in range(len(edges) + 1):
                m = st["moving"] & (lag["k"] == k) & (b == bi)
                n = int(m.sum())
                sub = A.select(lag, m)
                s = sub["par"] - sub["par_sync"]
                out[f"lambda_rho_k{k}_bin{bi}"] = dict(
                    n=n, k=int(k), rho=[bounds[bi], bounds[bi + 1]],
                    lam=_boot(sub, plan, lambda mm: -mm["sd"] / mm["dd"], sd=s * sub["d"], dd=sub["d"] ** 2)
                    if n >= 5 else None)
    return out


def _gate_a_rows(tab, reg, ds, stratum, k=1):
    lag = A.select(tab, A.arm_mask(tab, "lag", k=k))
    st = strata(lag, reg, ds)
    m = st[stratum] & st["moving"]
    for c in ("par", "par_sync", "speed", "ce", "ce_sync"):
        m &= np.isfinite(np.asarray(lag[c], float))
    return A.select(lag, m)


def gate_a(tab, reg, plan=None, ds=None, level=0.95):
    """Gate A (PE1) on one cell: k = 1 lag rows of moving objects in the registered stratum (registration.gate_a:
    stratum fast, or fast_or_small after the fallback), accelerating and turning objects included.

    latency = mean of -(par - par_sync) / speed (ms) with its 95% jackknife interval; identity = mean of ce - ce_sync;
    passed = lower limit of the latency >= smallest_latency_ms and upper limit of the identity <= identity_ce_max;
    p = max(p_greater(latency, 10), p_less(identity, 0.05)). With the fallback statistic lambda_interval the latency
    key holds lambda-hat times the frame interval (ms) with its interval. Sensitivities: lambda_interval_ms,
    sync_lag_ms (mean -par_sync / speed), latency_mean_ms, n_accel. plan is accepted for compatibility (intervals are
    jackknife intervals). Fewer than registration.min_objects rows: verdict "insufficient objects in the fast
    stratum"."""
    ga = _get(reg, "gate_a") or {}
    stratum = "fast_or_small" if _get(ga, "stratum", "fast") == "fast_or_small" else "fast"
    statistic = "lambda_interval" if _get(ga, "statistic", "latency") == "lambda_interval" else "latency"
    sub = _gate_a_rows(tab, reg, ds, stratum)
    n = int(len(sub["k"]))
    base = dict(n=n, stratum=stratum, statistic=statistic, level=float(level))
    if n < int(_get(reg, "min_objects", 20)):
        return dict(base, verdict="insufficient objects in the fast stratum", passed=False, p=1.0)
    s = sub["par"] - sub["par_sync"]
    speed = np.maximum(sub["speed"], EPS)
    lat = mean_jk(sub, -s / speed, level)
    ce = mean_jk(sub, sub["ce"] - sub["ce_sync"], level)
    sync_lag = mean_jk(sub, -sub["par_sync"] / speed, level)
    iv = np.asarray(sub["dt_ms"], float) / np.maximum(np.asarray(sub["k"], float), 1.0)
    iv = iv[np.isfinite(iv) & (iv > 0)]
    interval_ms = float(np.median(iv)) if iv.size else _NAN
    lam_ms = _scale(_slope_jk(sub, level), interval_ms)
    primary = lam_ms if statistic == "lambda_interval" else lat
    lmin, cmax = float(reg["smallest_latency_ms"]), float(reg["identity_ce_max"])
    passed = bool(primary.get("status") == "ok" and ce.get("status") == "ok" and np.isfinite(primary["lo"])
                  and primary["lo"] >= lmin and np.isfinite(ce["hi"]) and ce["hi"] <= cmax)
    p = max(S.p_greater(primary["est"], primary["se"], primary["df"], lmin) if primary.get("status") == "ok" else 1.0,
            S.p_less(ce["est"], ce["se"], ce["df"], cmax) if ce.get("status") == "ok" else 1.0)
    sig = ep_h1.sigma_j(reg, ds)
    n_accel = 0
    if sig > 0 and "cv_resid" in sub:
        cv = np.asarray(sub["cv_resid"], float)
        n_accel = int((np.isfinite(cv) & (cv > float(_get(reg, "accel_k_sigma", 3.0)) * sig)).sum())
    return dict(base, latency_ms=primary, identity_ce=ce, passed=passed, p=float(p), latency_mean_ms=lat,
                lambda_interval_ms=lam_ms, sync_lag_ms=sync_lag, interval_ms=interval_ms, n_accel=n_accel,
                n_recordings=int(lat.get("n_recordings", 0)))


def _table_of(ctx, cell):
    return ep_h1.cell_table(ctx, cell)


def gate_a_endpoint(ctx, spec):
    """PE1 (gate A, the gatekeeper) on spec.cell (faod_pku_ts, step mode, k = 1, uncorrected values). secondary: the
    persistent cell's gate_a, registration.gate_a (power, fallbacks, passable) and, with spec.simex, the SIMEX-corrected
    latency. A gate registered as not passable (power below 0.5) does not pass."""
    reg = ctx["reg"]
    level = float(_get(spec, "level", 0.95))
    cell = _get(spec, "cell") or (list(_get(spec, "cells") or [None])[0])
    ga_reg = _get(reg, "gate_a") or {}
    notes, secondary = [], dict(registration=dict(ga_reg) if hasattr(ga_reg, "keys") else ga_reg)
    why = ep_h1.cell_missing_reason(ctx, cell)
    tab = _table_of(ctx, cell) if why is None else None
    if tab is None:
        entry = ep_h1._fix_pass(ep_h1.missing_entry(dict(cells=[cell], missing=[[cell, why or "no data"]])))
        return dict(id=_get(spec, "id", "PE1"), status="not_run", detectors={cell: entry},
                    naming=dict(method="none", alpha=float(_get(spec, "alpha", 0.025)), named=[], p={cell: 1.0}),
                    pass_all=False, n_named=0, wording=dict(), secondary=secondary,
                    notes=["gate A cell {} missing ({})".format(cell, why or "no data")], **{"pass": False})
    ds = ep_h1.cell_dataset(ctx, cell)
    ga = gate_a(tab, reg, None, ds, level)
    passable = bool(_get(ga_reg, "passable", True))
    passed = bool(ga.get("passed")) and passable
    if not passable:
        notes.append("gate A registered as failed (power below 0.5): the line stops")
    lat = ga.get("latency_ms") or {}
    status = "ok" if "latency_ms" in ga else "insufficient"
    entry = dict(status=status, est=float(lat.get("est", _NAN)), lo=float(lat.get("lo", _NAN)),
                 hi=float(lat.get("hi", _NAN)), level=level, se=float(lat.get("se", _NAN)),
                 df=int(lat.get("df", 0) or 0), p=float(ga.get("p", 1.0)), n_objects=int(ga.get("n", 0)),
                 n_recordings=int(ga.get("n_recordings", 0)), cells=[cell], detail=ga)
    entry["pass"] = passed
    for c in list(_get(spec, "sensitivity") or []):
        t = _table_of(ctx, c) if ep_h1.cell_missing_reason(ctx, c) is None else None
        secondary.setdefault("persistent", {})[c] = gate_a(t, reg, None, ep_h1.cell_dataset(ctx, c, ds), level) \
            if t is not None else dict(status="missing")
    if _get(spec, "simex"):
        secondary["simex"] = simex_secondary(ctx, cell, dict(what=["latency"], reps=_get(spec, "simex_reps", 20)))
    stratum_words = "fast or small objects" if ga.get("stratum") == "fast_or_small" else "fast objects"
    return dict(id=_get(spec, "id", "PE1"), status=status, detectors={cell: entry},
                naming=dict(method="none", alpha=float(_get(spec, "alpha", 0.025)), named=[cell] if passed else [],
                            p={cell: entry["p"]}),
                pass_all=passed, n_named=1 if passed else 0,
                wording=dict(latency_ms=entry["est"], stratum=stratum_words, statistic=ga.get("statistic")),
                secondary=secondary, notes=notes, **{"pass": passed})


def _kappa_boot(lag, sh, plan, level=0.90):
    il, is_, ncommon = A.kappa_pairs(lag, sh)
    if ncommon == 0:
        return None, None, 0
    cl = lag["par"][il] ** 2 - lag["par_sync"][il] ** 2
    cs = sh["par"][is_] ** 2 - sh["par_sync"][is_] ** 2
    sums = S.rec_sums(lag["rec"][il], plan[0], cl=cl, cs=cs)
    kap = S.sum_bootstrap(sums, lambda m: m["cl"] / m["cs"], plan, level)
    logk = S.sum_bootstrap(sums, lambda m: np.log(m["cl"] / m["cs"]), plan, level)
    return kap, logk, ncommon


def gate_u_cell(tab, reg, plan, ks=None):
    """kappa = C_lag / C_shift on common objects, moving stratum; 90% CI; TOST against the margin; also per lag
    (display bootstrap; the confirmatory PE5 is ep_gateu)."""
    lag = A.select(tab, A.arm_mask(tab, "lag"))
    sh = A.select(tab, A.arm_mask(tab, "shift"))
    m1 = lag["rho"] >= reg["min_rho"]
    m2 = sh["rho"] >= reg["min_rho"]
    if ks:
        m1 &= np.isin(lag["k"], ks)
        m2 &= np.isin(sh["k"], ks)
    lag, sh = A.select(lag, m1), A.select(sh, m2)
    kap, logk, ncommon = _kappa_boot(lag, sh, plan)
    if ncommon < 20:
        return dict(n=int(ncommon), verdict="too few common objects")
    lo, hi = reg["kappa_margin"]
    per_k = {}
    for k in sorted(set(lag["k"].tolist())):
        kk, _, nk = _kappa_boot(A.select(lag, lag["k"] == k), A.select(sh, sh["k"] == k), plan)
        per_k[f"k{k}"] = dict(n=int(nk), kappa=kk) if nk >= 20 else dict(n=int(nk))
    return dict(n=int(ncommon), kappa=kap, log_kappa_se=logk["se"],
                tost=S.tost_ratio((kap["lo"], kap["hi"]), lo, hi), per_k=per_k)


def _control_numbers(sub, lag, reg, ds, plan, arm, level=0.95):
    r, n = A.kappa(lag, sub)
    bs = ep_h1.bias_share(sub, reg, ds, ep_h1.sigma_j(reg, ds), arm=arm, level=level)
    cost = sub["par"] ** 2 - sub["par_sync"] ** 2
    return dict(n=int(n), lag_over_arm=r,
                arm_cost=mean_boot(sub, plan, cost) if plan is not None else mean_jk(sub, cost, level),
                arm_bias_fraction=float(bs["est"]), arm_bias_share=bs,
                identity_cost=mean_jk(sub, sub["ce"] - sub["ce_sync"], level))


def controls_cell(tab, reg, plan, ds=None):
    """Random-direction, cross-track, away and paste controls (moving stratum): n and lag_over_arm (C_lag / C_arm on
    common objects), arm_cost, arm_bias_fraction (the PE7 bias share estimate; arm_bias_share holds its interval),
    identity_cost (mean ce - ce_sync, jackknife; the paste_app row is the appearance-only identity cost, S1) and the
    same numbers on the fast stratum (key fast). The ratios with intervals of PE5 belong to ep_gateu.control_ratios."""
    out = {}
    moving = tab["rho"] >= reg["min_rho"]
    lag = A.select(tab, A.arm_mask(tab, "lag") & moving)
    try:
        thresholds(reg, ds)
        has_strata = True
    except KeyError:  # a caller without ds on a registration that holds only per-dataset strata
        has_strata = False
    for arm in CONTROL_ARMS:
        sub = A.select(tab, A.arm_mask(tab, arm) & moving)
        if len(sub["k"]) < 10:
            continue
        out[arm] = _control_numbers(sub, lag, reg, ds, plan, arm)
        if not has_strata:
            out[arm]["fast"] = dict(n=0, note="no stratum thresholds for dataset {}".format(ds))
            continue
        fast = strata(sub, reg, ds)["fast"]
        if int(fast.sum()) >= 10:
            lag_f = A.select(lag, strata(lag, reg, ds)["fast"])
            out[arm]["fast"] = _control_numbers(A.select(sub, fast), lag_f, reg, ds, plan, arm)
        else:
            out[arm]["fast"] = dict(n=int(fast.sum()))
    return out


def protocol_measures(tab, reg, plan, ds=None):
    """DSEC with ERA-Det: the weights were trained with the frame at the window start (lag 1, 50 ms), so costs,
    latency and identity cost of older frames (k >= 2) are taken relative to that frame (par_ref1); the synchronous
    frame lies outside the training pairing and is reported against it as information (fresh_vs_protocol). The S1
    descriptive row reads the identity cost at k = 2 from here."""
    out = {}
    lag = A.select(tab, A.arm_mask(tab, "lag") & np.isfinite(tab["par_ref1"]))
    st = strata(lag, reg, ds)
    for k in sorted(set(lag["k"].tolist())):
        if k < 2:
            continue
        for sname in STRATA_BASE:
            m = (lag["k"] == k) & st[sname] & st["moving"]
            n = int(m.sum())
            out[f"k{k}_{sname}"] = dict(n=n) if n < 5 else _measures(
                A.select(lag, m), plan, ref="par_ref1", ce_ref="ce_ref1", disp_scale=(k - 1) / k, reg=reg, ds=ds)
    one = A.select(lag, (lag["k"] == 1) & st["moving"])
    if len(one["k"]) >= 5:
        out["fresh_vs_protocol"] = dict(
            n=int(len(one["k"])),
            cost_sync_minus_protocol=mean_boot(one, plan, one["par_sync"] ** 2 - one["par"] ** 2),
            identity_sync_minus_protocol=mean_boot(one, plan, one["ce_sync"] - one["ce"]))
    return out


def _contrast_rows(t, reg, ds, k, ref):
    lag = A.select(t, A.arm_mask(t, "lag", k=k) & np.isfinite(np.asarray(t[ref], float)))
    st = strata(lag, reg, ds)
    sub = A.select(lag, st["fast"] & st["moving"])
    x = -(np.asarray(sub["par"], float) - np.asarray(sub[ref], float)) / np.maximum(sub["speed"], EPS)
    return np.asarray(sub["rec"]).astype(str), x


def contrast(tab_a, tab_b, reg, ds, k, reference, B=None, seed=None, level=0.95):
    """Paired contrast of the fast-stratum inherited latency at lag k between two cells on the recordings both have
    (H6): per-recording sums of x = -(par - par_ref) / speed and of the counts per cell, difference
    x_a / n_a - x_b / n_b with a paired delete-one-recording jackknife (one deletion removes the recording from both
    cells). reference: 'sync' or 'lag1'. verdict "narrows" when the lower 95% limit of the difference is above 0, else
    "leaves this bias"; p = p_greater(difference, 0). B and seed are accepted for compatibility and ignored."""
    ref = "par_ref1" if reference == "lag1" else "par_sync"
    common = set(np.asarray(tab_a["rec"]).astype(str).tolist()) & set(np.asarray(tab_b["rec"]).astype(str).tolist())
    ra, xa = _contrast_rows(tab_a, reg, ds, k, ref)
    rb, xb = _contrast_rows(tab_b, reg, ds, k, ref)
    fa, fb = np.isfinite(xa) & np.isin(ra, list(common)), np.isfinite(xb) & np.isin(rb, list(common))
    recs = sorted(set(ra[fa].tolist()) | set(rb[fb].tolist()))
    base = dict(k=int(k), reference=reference, n_recordings=len(recs), n_a=int(fa.sum()), n_b=int(fb.sum()),
                level=float(level))
    if not recs:
        return dict(base, verdict="leaves this bias", p=1.0, status="insufficient")
    sa = S.rec_sums(ra[fa], recs, x=xa[fa], n=np.ones(int(fa.sum())))
    sb = S.rec_sums(rb[fb], recs, x=xb[fb], n=np.ones(int(fb.sum())))
    sums = dict(xa=sa["x"], na=sa["n"], xb=sb["x"], nb=sb["n"])

    def strip(iv):
        return {kk: v for kk, v in iv.items() if kk != "theta_loo"}
    diff = strip(S.jackknife_t(sums, lambda m: m["xa"] / m["na"] - m["xb"] / m["nb"], level=level))
    lat_a = strip(S.jackknife_t(dict(x=sa["x"], n=sa["n"]), lambda m: m["x"] / m["n"], level=level))
    lat_b = strip(S.jackknife_t(dict(x=sb["x"], n=sb["n"]), lambda m: m["x"] / m["n"], level=level))
    ok = diff.get("status") == "ok"
    narrows = bool(ok and np.isfinite(diff["lo"]) and diff["lo"] > 0)
    return dict(base, latency_a=lat_a, latency_b=lat_b, difference_a_minus_b=diff,
                verdict="narrows" if narrows else "leaves this bias",
                p=float(S.p_greater(diff["est"], diff["se"], diff["df"], 0.0)) if ok else 1.0,
                status="ok" if ok else "insufficient", **{"pass": narrows})


def _contrast_cells(ctx, con, level):
    a, b = con["a"], con["b"]
    ta = _table_of(ctx, a) if ep_h1.cell_missing_reason(ctx, a) is None else None
    tb = _table_of(ctx, b) if ep_h1.cell_missing_reason(ctx, b) is None else None
    if ta is None or tb is None:
        return None
    ds = ep_h1.cell_dataset(ctx, a)
    return dict(contrast(ta, tb, ctx["reg"], ds, int(_get(con, "k", 1)), _get(con, "reference", "sync"),
                         level=level), a=a, b=b)


def h6_endpoint(ctx, spec):
    """H6 (secondary endpoint with a registered criterion): fast-stratum inherited latency at k = 1 with the
    synchronous reference, FAOD Align-only minus FAOD Align + Time Shift, paired by recording (contrast); "narrows"
    when the lower 95% limit is above 0, else the fallback "leaves this bias". "without removing it" rests on PE1
    (wording.without_removing). secondary: the other contrasts of cfg["contrasts"] (CTAA support, persistent
    sensitivity, descriptive) and, with spec.simex, the SIMEX-corrected difference."""
    level = float(_get(spec, "level", 0.95))
    con = _get(spec, "contrast") or {}
    name = "{}-{}".format(_get(con, "a"), _get(con, "b"))
    res = _contrast_cells(ctx, con, level) if con else None
    pe1 = _get(_get(ctx, "results") or {}, "PE1")
    without = bool(_get(pe1, "pass", False)) if pe1 is not None else None
    secondary, notes = {}, []
    for c in list(_get(_get(ctx, "cfg") or {}, "contrasts") or []):
        if _get(c, "role") == "H6" or (_get(c, "a") == _get(con, "a") and _get(c, "b") == _get(con, "b")):
            continue
        r = _contrast_cells(ctx, c, level)
        secondary["{}-{}_k{}".format(c["a"], c["b"], _get(c, "k", 1))] = dict(r or dict(status="missing"),
                                                                             role=_get(c, "role"))
    if res is None:
        entry = ep_h1._fix_pass(ep_h1.missing_entry(dict(cells=[_get(con, "a"), _get(con, "b")], missing=[])))
        return dict(id=_get(spec, "id", "H6"), status="not_run", detectors={name: entry},
                    naming=dict(method="none", alpha=float(_get(spec, "alpha", 0.025)), named=[], p={name: 1.0}),
                    pass_all=False, n_named=0, wording=dict(verdict="leaves this bias", without_removing=without),
                    secondary=secondary, notes=["a contrast cell is missing"], **{"pass": False})
    diff = res.get("difference_a_minus_b") or {}
    passed = bool(res.get("pass"))
    entry = dict(status=res.get("status", "insufficient"), est=float(diff.get("est", _NAN)),
                 lo=float(diff.get("lo", _NAN)), hi=float(diff.get("hi", _NAN)), level=level,
                 se=float(diff.get("se", _NAN)), df=int(diff.get("df", 0) or 0), p=float(res.get("p", 1.0)),
                 n_objects=int(res.get("n_a", 0)) + int(res.get("n_b", 0)), n_recordings=int(res["n_recordings"]),
                 cells=[res["a"], res["b"]], detail=res)
    entry["pass"] = passed
    if _get(spec, "simex"):
        secondary["simex"] = simex_secondary(ctx, res["a"], dict(what=["h6"], contrast=con,
                                                                 reps=_get(spec, "simex_reps", 20)))
    return dict(id=_get(spec, "id", "H6"), status=entry["status"], detectors={name: entry},
                naming=dict(method="none", alpha=float(_get(spec, "alpha", 0.025)), named=[name] if passed else [],
                            p={name: entry["p"]}),
                pass_all=passed, n_named=1 if passed else 0,
                wording=dict(verdict=res["verdict"], without_removing=without), secondary=secondary, notes=notes,
                **{"pass": passed})


def recalibration(tab, reg=None, ds=None, level=0.95):
    """Recalibration analysis of the ERA-Det DSEC cells (descriptive): per lag k, the absolute lag -par / speed and
    the synchronous arm's -par_sync / speed (ms) with jackknife intervals on the fast stratum of moving objects; no
    fitted offset. Without reg the rows are the lag rows with rho >= 0.05 (no stratum). Keys lag_k<k>; mean_par and
    mean_par_sync are kept."""
    out = {}
    if reg is None:
        sub = A.select(tab, A.arm_mask(tab, "lag") & (tab["rho"] >= 0.05))
    else:
        lag = A.select(tab, A.arm_mask(tab, "lag"))
        st = strata(lag, reg, ds)
        sub = A.select(lag, st["fast"] & st["moving"])
    for k in sorted(set(sub["k"].tolist())):
        sk = A.select(sub, sub["k"] == k)
        speed = np.maximum(sk["speed"], EPS)
        out[f"lag_k{k}"] = dict(n=int(len(sk["k"])), mean_par=float(np.mean(sk["par"])),
                                mean_par_sync=float(np.mean(sk["par_sync"])),
                                lag_ms=mean_jk(sk, -sk["par"] / speed, level),
                                sync_lag_ms=mean_jk(sk, -sk["par_sync"] / speed, level))
    return out


def faod_ts_split(tab_align, tab_ts):
    """Where the Time Shift cost at age 0 sits: identity vs box error on the same objects (sync arm rows)."""
    def sync_view(t):
        # every measured row carries the sync values of its object; keep one row per (rec, t_idx, obj)
        seen, idx = set(), []
        for i in range(len(t["k"])):
            key = (t["rec"][i], t["t_idx"][i], t["obj"][i])
            if key not in seen:
                seen.add(key)
                idx.append(i)
        return A.select(t, np.asarray(idx, int))
    a, b = sync_view(tab_align), sync_view(tab_ts)
    ka = {(a["rec"][i], a["t_idx"][i], a["obj"][i]): i for i in range(len(a["k"]))}
    pairs = [(ka[(b["rec"][j], b["t_idx"][j], b["obj"][j])], j) for j in range(len(b["k"]))
             if (b["rec"][j], b["t_idx"][j], b["obj"][j]) in ka]
    if not pairs:
        return dict(n=0)
    ia, ib = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
    return dict(n=len(pairs),
                d_identity_ce=float(np.mean(b["ce_sync"][ib] - a["ce_sync"][ia])),
                d_sq_err_par=float(np.mean(b["par_sync"][ib] ** 2 - a["par_sync"][ia] ** 2)),
                d_sq_err_perp=float(np.mean(b["perp_sync"][ib] ** 2 - a["perp_sync"][ia] ** 2)),
                d_presence=float(np.mean(b["pres_sync"][ib] - a["pres_sync"][ia])))


# ----------------------------------------------------------------------------------------------- secondary outputs
def conditions(tab, reg, ds=None, level=0.95):
    """lambda (moving lag rows) and lambda_shift (moving shift rows, sum s shift_par / sum shift_par^2) per recording
    condition (analysis.condition_of: normal, low light, motion blur), with jackknife intervals over the recordings of
    that condition (E19, descriptive)."""
    out = {}
    rec = np.asarray(tab["rec"]).astype(str)
    cond = np.asarray([A.condition_of(r) for r in rec])
    moving = np.asarray(tab["rho"], float) >= float(reg["min_rho"])
    for c in sorted(set(cond.tolist())):
        if not c:
            continue
        mc = (cond == c) & moving
        lag = A.select(tab, A.arm_mask(tab, "lag") & mc)
        shf = A.select(tab, A.arm_mask(tab, "shift") & mc)
        entry = dict(n_lag=int(len(lag["k"])), n_shift=int(len(shf["k"])), lambda_=_slope_jk(lag, level))
        if len(shf["k"]):
            s = np.asarray(shf["par"], float) - np.asarray(shf["par_sync"], float)
            sp = np.asarray(shf["shift_par"], float)
            entry["lambda_shift"] = _slope_jk(shf, level, num=s * sp, den=sp * sp)
        out[c] = entry
    return out


def router_by_rho(tab, reg, ds=None, level=0.95):
    """ERA-Det: mean gR - gR_sync (router frame weight under the stale frame minus under the synchronous frame) of
    moving lag rows per lag and per bin of total rho (registration.lambda_bin_edges.<ds>), with jackknife intervals
    (E19, descriptive). Empty when the cell has no finite router weight."""
    lag = A.select(tab, A.arm_mask(tab, "lag") & (tab["rho"] >= reg["min_rho"]))
    g = np.asarray(lag["gR"], float) - np.asarray(lag["gR_sync"], float)
    fin = np.isfinite(g)
    if not fin.any():
        return {}
    edges = ep_h1.bin_edges(reg, ds)
    b = np.digitize(np.asarray(lag["rho"], float), edges) if len(edges) else np.zeros(len(g), np.int64)
    bounds = [float(reg["min_rho"])] + [float(e) for e in edges] + [float("inf")]
    out = {}
    for k in sorted(set(np.asarray(lag["k"])[fin].tolist())):
        for bi in range(len(edges) + 1):
            m = fin & (lag["k"] == k) & (b == bi)
            if not m.any():
                continue
            out[f"k{k}_bin{bi}"] = dict(k=int(k), rho=[bounds[bi], bounds[bi + 1]],
                                        d_gR=mean_jk(A.select(lag, m), g[m], level))
    return out


def robustness(tab, reg, ds=None, level=0.95):
    """Post-registration secondary outputs per lag (moving lag rows, E17): increase in 1 - IoU (iou_sync - iou), in
    centre squared error (cse - cse_sync), mean dlogw and dlogh, and the cost par^2 - par_sync^2 plain and with 1%
    winsorizing (clipped at its 1st and 99th percentiles over the rows of that lag), all with jackknife intervals."""
    lag = A.select(tab, A.arm_mask(tab, "lag") & (tab["rho"] >= reg["min_rho"]))
    out = {}
    for k in sorted(set(lag["k"].tolist())):
        sk = A.select(lag, lag["k"] == k)
        cost = np.asarray(sk["par"], float) ** 2 - np.asarray(sk["par_sync"], float) ** 2
        fin = cost[np.isfinite(cost)]
        if fin.size:
            lo, hi = np.percentile(fin, [1.0, 99.0])
            wins = np.clip(cost, lo, hi)
        else:
            wins = cost
        out[f"k{k}"] = dict(
            n=int(len(sk["k"])),
            d_one_minus_iou=mean_jk(sk, np.asarray(sk["iou_sync"], float) - np.asarray(sk["iou"], float), level),
            d_centre_sq_err=mean_jk(sk, np.asarray(sk["cse"], float) - np.asarray(sk["cse_sync"], float), level),
            dlogw=mean_jk(sk, sk["dlogw"], level), dlogh=mean_jk(sk, sk["dlogh"], level),
            cost=mean_jk(sk, cost, level), cost_winsorized=mean_jk(sk, wins, level))
    return out


def new_objects(tab_new, reg, ds=None, level=0.95):
    """Objects first labelled after the capture of the stale frame (analysis.measure_new_objects, E17): per lag the
    identity cost ce_lag - ce_sync and the presence cost pres_sync - pres_lag with jackknife intervals."""
    out = {}
    if tab_new is None or not len(tab_new["k"]):
        return out
    for k in sorted(set(np.asarray(tab_new["k"]).tolist())):
        sk = A.select(tab_new, tab_new["k"] == k)
        out[f"k{k}"] = dict(n=int(len(sk["k"])),
                            identity_cost=mean_jk(sk, np.asarray(sk["ce_lag"], float) - np.asarray(sk["ce_sync"], float),
                                                  level),
                            presence_cost=mean_jk(sk, np.asarray(sk["pres_sync"], float)
                                                  - np.asarray(sk["pres_lag"], float), level))
    return out


# ----------------------------------------------------------------------------------------------- SIMEX
def simex_multi(groups, sigma_px, statistics, zetas=None, reps=None, seed=None, measure_kw=None):
    """SIMEX (E16 (5)) of several statistics in one pass over the pseudo-data sets. groups: {cell: [shards]} (cells
    of one detector or of a paired contrast); statistics: {name: fn({cell: concatenated measured table}) -> float}.
    Each pseudo-data set adds jitter of variance zeta sigma^2 per axis to the labels; the draw is made once per
    recording (canonical name) and shared by every shard of that recording whose labels have the same shape, because
    the cells share their labels. The procedure is that of simex.simex (naive value at zeta 0, the mean of ``reps``
    pseudo-data sets per zeta, quadratic least squares in zeta, value at zeta = -1, the same seeding), run once for all
    statistics. Returns {name: {"naive", "simex", "by_zeta", "sd_by_zeta", "n_by_zeta", "coef", "reps", "zetas"}}."""
    from . import simex as SX  # run-time import, as simex.simex_shards does with analysis
    zs = [float(z) for z in (zetas if zetas is not None else SX.ZETAS)]
    reps = int(reps if reps is not None else SX.MIN_REPS)
    seed = int(seed if seed is not None else SX.SEED)
    if reps < SX.MIN_REPS:
        raise ValueError("simex: at least {} replicates per zeta, got {}".format(SX.MIN_REPS, reps))
    kw = dict(measure_kw or {})

    def tables_at(zeta, rng):
        drawn = {}
        out = {}
        for cell, shards in groups.items():
            tabs = []
            for sh in shards:
                s2 = dict(sh)
                if zeta > 0 and sigma_px > 0:
                    key = (A.canonical_rec(sh["meta"].get("rec", "")), tuple(np.asarray(sh["lab_box"]).shape))
                    if key not in drawn:
                        drawn[key] = SX.jitter_boxes(sh["lab_box"], sigma_px, zeta, rng)
                    s2["lab_box"] = drawn[key]
                tabs.append(A.measure(s2, **kw))
            out[cell] = A.concat(tabs) if tabs else None
        return out

    def evaluate(tables):
        res = {}
        for name, fn in statistics.items():
            try:
                res[name] = float(fn(tables))
            except (ValueError, ZeroDivisionError, KeyError, IndexError, TypeError):
                res[name] = _NAN
        return res
    with np.errstate(all="ignore"):
        naive = evaluate(tables_at(0.0, np.random.default_rng([seed, 0, 0])))
        vals = {name: {z: [] for z in zs} for name in statistics}
        for zi, z in enumerate(zs):
            for r in range(reps):
                v = evaluate(tables_at(z, np.random.default_rng([seed, zi + 1, r])))
                for name in statistics:
                    vals[name][z].append(v[name])
    out = {}
    for name in statistics:
        means, sds, ns = {}, {}, {}
        for z in zs:
            a = np.asarray(vals[name][z], dtype=float)
            ok = a[np.isfinite(a)]
            means[z] = float(ok.mean()) if ok.size else _NAN
            sds[z] = float(ok.std(ddof=1)) if ok.size > 1 else _NAN
            ns[z] = int(ok.size)
        x = np.asarray([0.0] + zs)
        y = np.asarray([naive[name]] + [means[z] for z in zs])
        good = np.isfinite(y)
        if good.sum() >= 3 and good[0]:
            X = np.stack([np.ones(int(good.sum())), x[good], x[good] ** 2], 1)
            coef = np.linalg.lstsq(X, y[good], rcond=None)[0]
            corrected = float(coef[0] - coef[1] + coef[2])
        else:
            coef, corrected = np.full(3, np.nan), _NAN
        out[name] = dict(naive=float(naive[name]), simex=corrected, by_zeta=means, sd_by_zeta=sds, n_by_zeta=ns,
                         coef=[float(c) for c in coef], reps=reps, zetas=zs)
    return out


def _lambda_point(t, reg):
    m = A.arm_mask(t, "lag") & (np.asarray(t["rho"], float) >= float(reg["min_rho"]))
    s = np.asarray(t["par"], float)[m] - np.asarray(t["par_sync"], float)[m]
    d = np.asarray(t["d"], float)[m]
    fin = np.isfinite(s) & np.isfinite(d)
    den = float(np.sum(d[fin] ** 2))
    return -float(np.sum(s[fin] * d[fin])) / den if den > 0 else _NAN


def simex_secondary(ctx, cell, spec):
    """SIMEX sensitivities of one cell (secondary, E16 (5)) with sigma_j of its dataset: spec.what lists any of
    "lambda" (pooled lag fraction of moving lag rows), "lambda_rho" (per lag and total-rho bin), "latency" (the
    gate A statistic of the cell) and "h6" (the difference of spec.contrast, both cells re-measured with shared
    label jitter). reps (default 20) and zetas follow simex.simex. Needs ctx["paths"] and ctx["load"]."""
    reg = ctx["reg"]
    what = list(_get(spec, "what") or ["lambda", "lambda_rho", "latency"])
    load, paths = _get(ctx, "load"), _get(ctx, "paths")
    if load is None or paths is None or not _get(paths, cell):
        return dict(status="not_run", why="shards not available")
    ds = ep_h1.cell_dataset(ctx, cell)
    sig = ep_h1.sigma_j(reg, ds)
    groups = {cell: [load(p) for p in list(_get(paths, cell))]}
    stats_ = {}
    if "lambda" in what:
        stats_["lambda"] = lambda tabs: _lambda_point(tabs[cell], reg)
    if "lambda_rho" in what:
        edges = ep_h1.bin_edges(reg, ds)
        for k in (1, 2, 3, 4):
            for bi in range(len(edges) + 1):
                def f(tabs, k=k, bi=bi):
                    t = tabs[cell]
                    b = np.digitize(np.asarray(t["rho"], float), edges) if len(edges) else np.zeros(len(t["k"]))
                    return _lambda_point(A.select(t, (np.asarray(t["k"]) == k) & (b == bi)), reg)
                stats_[f"lambda_rho_k{k}_bin{bi}"] = f
    if "latency" in what:
        def lat(tabs):
            g = gate_a(tabs[cell], reg, None, ds)
            v = g.get("latency_ms") or {}
            return float(v.get("est", _NAN))
        stats_["latency"] = lat
    con = _get(spec, "contrast")
    if "h6" in what and con:
        b_cell = con["b"] if con["a"] == cell else con["a"]
        if not _get(paths, b_cell):
            return dict(status="not_run", why="shards of {} not available".format(b_cell))
        groups[b_cell] = [load(p) for p in list(_get(paths, b_cell))]

        def h6(tabs):
            r = contrast(tabs[con["a"]], tabs[con["b"]], reg, ds, int(_get(con, "k", 1)),
                         _get(con, "reference", "sync"))
            return float((r.get("difference_a_minus_b") or {}).get("est", _NAN))
        stats_["h6_difference"] = h6
    if not stats_:
        return dict(status="not_run", why="nothing requested")
    res = simex_multi(groups, sig, stats_, reps=_get(spec, "reps", None))
    return dict(status="ok", sigma_px=sig, results=res)


# ----------------------------------------------------------------------------------------------- summary text
def _ci(d, fmt="{:.3f}"):
    if not isinstance(d, dict) or d.get("est") is None:
        return "n/a"
    f = lambda v: "nan" if v is None else fmt.format(v)  # noqa: E731
    return f"{f(d.get('est'))} [{f(d.get('lo'))}, {f(d.get('hi'))}]"


def to_markdown(summary):
    """Markdown summary: per cell the gate A, kappa (display), protocol and robustness lines; the contrasts; one line
    per endpoint (summary["endpoints"]: id, status, pass, named). Claim rows are rendered by claims.to_markdown."""
    lines = ["# Paper 11 probe summary", ""]
    for cell, s in summary.get("cells", {}).items():
        lines.append(f"## {cell}")
        lines.append(f"rows {s.get('rows')}, skipped {s.get('skipped')}, tracks {s.get('track_source')}, "
                     f"reference {s.get('reference')}")
        ga = s.get("gate_a")
        if ga:
            if "latency_ms" in ga:
                lines.append(f"- gate A ({ga.get('stratum', 'fast')}, {ga.get('statistic', 'latency')}): "
                             f"n={ga.get('n')} latency {_ci(ga.get('latency_ms'), '{:.2f}')} ms, identity CE "
                             f"{_ci(ga.get('identity_ce'), '{:.4f}')}, passed={ga.get('passed')}")
            else:
                lines.append(f"- gate A: n={ga.get('n')}, {ga.get('verdict')}")
        gu = s.get("gate_u")
        if gu and "kappa" in gu:
            note = f" ({gu['exploratory']})" if gu.get("exploratory") else ""
            se = gu.get("log_kappa_se")
            lines.append(f"- kappa (display): {_ci(gu['kappa'])} (90% CI), n={gu['n']}, SE(log kappa)="
                         f"{se if se is None else round(se, 3)}, TOST={gu['tost']}{note}")
        pr = s.get("protocol")
        if pr:
            for key in sorted(k for k in pr if k.endswith("_fast")):
                v = pr[key]
                if "latency_ms" in v:
                    lines.append(f"- protocol {key}: n={v['n']}, latency vs lag 1 {_ci(v['latency_ms'], '{:.2f}')} ms, "
                                 f"cost {_ci(v['cost'])}")
        rc = s.get("recalibration")
        if rc:
            for key in sorted(rc):
                v = rc[key]
                if isinstance(v, dict) and "lag_ms" in v:
                    lines.append(f"- recalibration {key}: n={v['n']}, lag {_ci(v['lag_ms'], '{:.2f}')} ms, "
                                 f"synchronous {_ci(v['sync_lag_ms'], '{:.2f}')} ms")
        rb = s.get("robustness")
        if rb:
            for key in sorted(rb):
                v = rb[key]
                lines.append(f"- robustness {key}: n={v.get('n')}, cost {_ci(v.get('cost'))}, winsorized "
                             f"{_ci(v.get('cost_winsorized'))}, 1 - IoU increase {_ci(v.get('d_one_minus_iou'))}")
        lines.append("")
    for name, c in (summary.get("contrasts") or {}).items():
        if "difference_a_minus_b" in c:
            lines.append(f"Contrast {name} (k={c['k']}, reference {c['reference']}): latency a "
                         f"{_ci(c['latency_a'], '{:.2f}')}, b {_ci(c['latency_b'], '{:.2f}')}, a - b "
                         f"{_ci(c['difference_a_minus_b'], '{:.2f}')} ms, {c.get('verdict', '')}")
    eps = summary.get("endpoints") or {}
    if eps:
        lines += ["", "## Endpoints", ""]
        for eid, r in eps.items():
            if not isinstance(r, dict):
                continue
            named = (r.get("naming") or {}).get("named")
            lines.append(f"- {eid}: status {r.get('status')}, pass {r.get('pass')}, pass_all {r.get('pass_all')}, "
                         f"named {named}")
    re = summary.get("random_effects")
    if re:
        lines.append(f"Random effects over non-aligned cells with the synchronous reference: {json.dumps(re)}")
    return "\n".join(lines) + "\n"

