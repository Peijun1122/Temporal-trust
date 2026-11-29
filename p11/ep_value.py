"""Value endpoints on detectors with an in-distribution frame-withheld path (contract 10.10, WP11): PE2 (H2, the
identity value by frame age, named by the registered graph), S1 (the title's identity bound on the three staleness
cells) and PE8 (H4, the window of ordered thresholds), with descriptive quadrant shares and value curves.

Values per row (analysis.measure): V_loc = v_box = par_wh^2 - par^2 and V_cls = v_id = ce_wh - ce, the frame-withheld
pass minus the frame-used pass (the row's own arm), along the row's own displacement; v_id0 = ce_wh0 - ce_sync is the
value of the synchronous frame on the same object. On FAOD's persistent cell the withheld pass keeps the stream's
recurrent memory, so its values are relative to that memory.

Every interval is the delete-one-recording jackknife of a mean of per-recording sums (contract 9.2); one-sided
criteria use the bound of the two-sided 95% interval. A detector with fewer than registration.min_objects (20) fast
objects or 3 recordings is "insufficient" and enters naming with p = 1; a cell that did not complete, or a fine-tune
that failed acceptance, is missing (contract 7.7) and enters with p = 1.
"""
import math

import numpy as np

from . import analysis as A
from . import stats as S
from .ep_h1 import (_fix_pass, _get, bin_edges, cell_dataset, detector_table, frame_interval_ms, missing_entry,
                    n_objects)
from .schema import ARMS

EPS = 1e-9
_NAN = float("nan")
_LAG = ARMS["lag"]


# ------------------------------------------------------------------------------------------- helpers
def _fast_threshold(reg, ds):
    th = (_get(reg, "strata") or {})
    th = _get(th, ds) if ds is not None else None
    if th is None:
        th = reg
    return float(_get(th, "fast_rho_per_interval", np.inf))


def _moving_lag(tab, reg, need=()):
    m = np.asarray(tab["arm"]).astype(np.int64) == _LAG
    m &= np.asarray(tab["rho"], float) >= float(_get(reg, "min_rho", 0.10))
    for c in need:
        m &= np.isfinite(np.asarray(tab[c], float))
    return m


def _fast(tab, reg, ds):
    rho_int = np.asarray(tab["rho"], float) / np.maximum(np.asarray(tab["k"], float), 1.0)
    return rho_int >= _fast_threshold(reg, ds)


def mean_interval(rec, x, level=0.95, min_recs=3):
    """Jackknife-t interval of the mean of x over rows (non-finite values left out), from per-recording sums.
    Returns the interval dict of stats.jackknife_values plus n and n_recordings."""
    x = np.asarray(x, dtype=float).reshape(-1)
    rec = np.asarray(rec).astype(str).reshape(-1)
    fin = np.isfinite(x)
    recs = sorted(set(rec[fin].tolist()))
    sums = S.rec_sums(rec, recs, x=np.where(fin, x, 0.0), n=fin.astype(float))
    if not recs:
        out = S.jackknife_values(_NAN, np.zeros(0), level=level, min_recs=min_recs)
    else:
        out = S.jackknife_t(sums, lambda m: m["x"] / m["n"], level=level, min_recs=min_recs)
    out = {k: v for k, v in out.items() if k != "theta_loo"}
    out["n"] = int(fin.sum())
    out["n_recordings"] = len(recs)
    return out


def ratio_interval(rec, x, y, level=0.95, min_recs=3):
    """sum x / sum y over rows with both values finite; log-scale jackknife when both sums are positive, else the
    point value without an interval (status "no_interval")."""
    x = np.asarray(x, dtype=float).reshape(-1)
    y = np.asarray(y, dtype=float).reshape(-1)
    rec = np.asarray(rec).astype(str).reshape(-1)
    fin = np.isfinite(x) & np.isfinite(y)
    recs = sorted(set(rec[fin].tolist()))
    sx, sy = float(np.sum(x[fin])), float(np.sum(y[fin]))
    est = sx / sy if abs(sy) > EPS else _NAN
    if sx > 0 and sy > 0 and len(recs) >= min_recs:
        sums = S.rec_sums(rec, recs, x=np.where(fin, x, 0.0), y=np.where(fin, y, 0.0))
        out = S.jackknife_t(sums, lambda m: m["x"] / m["y"], level=level, log=True, min_recs=min_recs)
        out = {k: v for k, v in out.items() if k != "theta_loo"}
    else:
        out = dict(est=est, lo=_NAN, hi=_NAN, se=_NAN, df=max(len(recs) - 1, 0), level=float(level),
                   status="no_interval", why="a sum is not positive" if len(recs) >= min_recs else "few recordings")
    out["n"] = int(fin.sum())
    out["n_recordings"] = len(recs)
    return out


def _value_entry(status, iv, p, passed, n_obj, cells, detail):
    return _fix_pass(dict(status=status, est=float(iv.get("est", _NAN)), lo=float(iv.get("lo", _NAN)),
                          hi=float(iv.get("hi", _NAN)), level=float(iv.get("level", _NAN)),
                          se=float(iv.get("se", _NAN)), df=int(iv.get("df", 0) or 0), p=float(p), pass_=bool(passed),
                          n_objects=int(n_obj), n_recordings=int(iv.get("n_recordings", 0)), cells=list(cells),
                          detail=detail))


# ------------------------------------------------------------------------------------------- PE2 (H2)
def identity_value(ctx, spec):
    """PE2: per detector and k = 1..4 the mean identity value V_id over moving lag rows with a 95% jackknife interval
    and p_k = p_greater(V_id(k), 0). Detectors: CAFR PKU-DAVIS-SOD seeds pooled (completed seeds), the ERA-Det dropout
    fine-tune, the FAOD dropout fine-tune (persistent streams, values relative to the recurrent memory). Fewer than
    registration.min_objects fast-stratum objects: insufficient, p = 1 at every age. Naming: stats.graph_sequence at
    one-sided alpha (contract 9.2); named = detectors whose k = 1 hypothesis is rejected; wording.up_to_ms = x_common
    times the frame interval (row I3) and each named detector's own reached age in ms. Secondary per k: V_id(k) /
    V_id(0) on the same rows (log-scale jackknife when both sums are positive) and the share of rows with V_id > 0."""
    reg = ctx["reg"]
    alpha = float(_get(spec, "alpha", 0.025))
    level = float(_get(spec, "level", 0.95))
    ks = [int(k) for k in (_get(spec, "ks") or (1, 2, 3, 4))]
    min_objects = int(_get(reg, "min_objects", 20))
    dets = _get(spec, "detectors") or {}
    entries, pvals, secondary, notes, intervals = {}, {}, {}, [], {}
    for name in dets:
        info = detector_table(ctx, dets[name], value=True)
        if info["table"] is None:
            entries[name] = _fix_pass(missing_entry(info))
            pvals[name] = [1.0] * len(ks)
            notes.append("{}: missing ({})".format(name, info["missing"]))
            continue
        tab, ds = info["table"], info["dataset"]
        if "persistent" in str(_get(_get(_get(ctx, "cells"), info["cells"][0]), "mode", "")) or \
                str(tab.get("_mode")) == "persistent":
            notes.append("{}: persistent streams, values relative to the recurrent memory".format(name))
        sub = A.select(tab, _moving_lag(tab, reg, ("v_id",)))
        n_fast = n_objects(A.select(sub, _fast(sub, reg, ds)))
        insufficient = n_fast < min_objects
        by_k, ps = {}, []
        for k in ks:
            sk = A.select(sub, np.asarray(sub["k"]).astype(np.int64) == k)
            iv = mean_interval(sk["rec"], sk["v_id"], level=level)
            ok = (not insufficient) and iv["status"] == "ok" and n_objects(sk) >= min_objects
            p = S.p_greater(iv["est"], iv["se"], iv["df"], 0.0) if ok else 1.0
            ratio = ratio_interval(sk["rec"], sk["v_id"], sk["v_id0"], level=level) if len(sk["k"]) else None
            share = float(np.mean(np.asarray(sk["v_id"], float) > 0)) if len(sk["k"]) else _NAN
            by_k[k] = dict(status="ok" if ok else "insufficient", value=iv, p=float(p),
                           pass_=bool(ok and iv["lo"] > 0), n_objects=n_objects(sk), ratio_to_k0=ratio,
                           share_positive=share)
            _fix_pass(by_k[k])
            ps.append(float(p))
        pvals[name] = ps
        intervals[name] = frame_interval_ms(ctx, info["cells"], tab, default=_NAN)
        k1 = by_k.get(ks[0]) if ks else None
        iv1 = k1["value"] if k1 else {}
        entries[name] = _value_entry("insufficient" if insufficient else "ok", iv1, ps[0] if ps else 1.0, False,
                                     n_objects(sub), info["cells"],
                                     dict(by_k=by_k, n_fast_objects=n_fast, dataset=ds, fallback=info["fallback"],
                                          missing=info["missing"], interval_ms=intervals[name]))
        secondary[name] = {k: dict(ratio_to_k0=by_k[k]["ratio_to_k0"], share_positive=by_k[k]["share_positive"])
                           for k in by_k}
    g = S.graph_sequence(pvals, alpha) if pvals else dict(rejected={}, named=[], reached={}, x_common=0, levels={})
    for name in entries:
        rej = g["rejected"].get(name, [])
        entries[name]["pass"] = bool(rej and rej[0])
        entries[name]["detail"]["rejected"] = list(rej)
        entries[name]["detail"]["reached"] = int(g["reached"].get(name, 0))
    named = list(g["named"])
    iv_named = [intervals[n] for n in named if np.isfinite(intervals.get(n, _NAN))]
    interval = iv_named[0] if iv_named else _NAN
    x = int(g["x_common"])
    up_to = float(x * interval) if (named and x > 0 and np.isfinite(interval)) else None
    own = {n: (float(g["reached"][n] * intervals[n]) if np.isfinite(intervals.get(n, _NAN)) else None) for n in named}
    present = [n for n in entries if entries[n]["status"] == "ok"]
    pass_all = bool(entries) and all(entries[n]["status"] == "ok" and entries[n]["pass"] for n in entries)
    return _fix_pass(dict(id=_get(spec, "id", "PE2"), status="ok" if present else "insufficient", detectors=entries,
                          naming=dict(method="graph", alpha=alpha, named=named,
                                      p={n: (pvals[n][0] if pvals[n] else 1.0) for n in pvals},
                                      p_by_k={n: list(pvals[n]) for n in pvals}, rejected=g["rejected"],
                                      reached=g["reached"], x_common=x, levels=g.get("levels")),
                          pass_=bool(named), pass_all=pass_all, n_named=len(named),
                          wording=dict(x_common=x, up_to_ms=up_to, interval_ms=interval, reached_ms=own),
                          secondary=secondary, notes=notes))


# ------------------------------------------------------------------------------------------- S1 (title bound)
def identity_bound(ctx, spec):
    """S1: on each detector (ERA-Det released, FAOD Align + Time Shift, CAFR seeds pooled) the fast-stratum identity
    staleness cost ce - ce_sync at k = spec.k (1), moving lag rows, has an upper 95% limit <= identity_ce_max (0.05
    nats); fewer than registration.min_objects fast objects: insufficient (p = 1). pass_all (the title's
    intersection-union clause) only when every detector is present and passes. Descriptive: the ERA-Det DSEC cells at
    k = 2 against the 50 ms reference (ce - ce_ref1) and the identity cost of the appearance-only paste."""
    reg = ctx["reg"]
    level = float(_get(spec, "level", 0.95))
    k_eval = int(_get(spec, "k", 1))
    cmax = float(_get(reg, "identity_ce_max", 0.05))
    min_objects = int(_get(reg, "min_objects", 20))
    dets = _get(spec, "detectors") or {}
    entries, pvals, notes, paste = {}, {}, [], {}
    for name in dets:
        info = detector_table(ctx, dets[name], value=False)
        if info["table"] is None:
            entries[name] = _fix_pass(missing_entry(info))
            pvals[name] = 1.0
            notes.append("{}: missing ({})".format(name, info["missing"]))
            continue
        tab, ds = info["table"], info["dataset"]
        m = _moving_lag(tab, reg, ("ce", "ce_sync")) & (np.asarray(tab["k"]).astype(np.int64) == k_eval)
        sub = A.select(tab, m & _fast(tab, reg, ds))
        n_fast = n_objects(sub)
        iv = mean_interval(sub["rec"], np.asarray(sub["ce"], float) - np.asarray(sub["ce_sync"], float), level)
        ok = n_fast >= min_objects and iv["status"] == "ok"
        p = S.p_less(iv["est"], iv["se"], iv["df"], cmax) if ok else 1.0
        passed = bool(ok and np.isfinite(iv["hi"]) and iv["hi"] <= cmax)
        entries[name] = _value_entry("ok" if ok else "insufficient", iv, p, passed, n_fast, info["cells"],
                                     dict(dataset=ds, k=k_eval, identity_ce_max=cmax, fallback=info["fallback"],
                                          missing=info["missing"]))
        pvals[name] = float(p)
        pa = np.asarray(tab["arm"]).astype(np.int64) == ARMS["paste_app"]
        pa &= np.asarray(tab["rho"], float) >= float(_get(reg, "min_rho", 0.10))
        if pa.any():
            sp = A.select(tab, pa)
            paste[name] = mean_interval(sp["rec"], np.asarray(sp["ce"], float) - np.asarray(sp["ce_sync"], float),
                                        level)
    descriptive = {}
    dsc = _get(spec, "descriptive") or {}
    kd = int(_get(dsc, "k", 2))
    for cell in list(_get(dsc, "cells") or []):
        try:
            t = ctx["tab"][cell]
        except KeyError:
            descriptive[cell] = dict(status="missing")
            continue
        ds = cell_dataset(ctx, cell)
        m = _moving_lag(t, reg, ("ce", "ce_ref1")) & (np.asarray(t["k"]).astype(np.int64) == kd)
        x = np.asarray(t["ce"], float) - np.asarray(t["ce_ref1"], float)
        descriptive[cell] = dict(
            k=kd, reference=_get(dsc, "reference", "lag1"),
            moving=mean_interval(np.asarray(t["rec"])[m], x[m], level),
            fast=mean_interval(np.asarray(t["rec"])[m & _fast(t, reg, ds)], x[m & _fast(t, reg, ds)], level))
    named = [n for n in entries if entries[n]["pass"]]
    pass_all = bool(entries) and all(entries[n]["status"] == "ok" and entries[n]["pass"] for n in entries)
    return _fix_pass(dict(id=_get(spec, "id", "S1"), status="ok" if any(e["status"] == "ok" for e in entries.values())
                          else "insufficient", detectors=entries,
                          naming=dict(method="none", alpha=float(_get(spec, "alpha", 0.025)), named=named, p=pvals),
                          pass_=pass_all, pass_all=pass_all, n_named=len(named), wording=dict(),
                          secondary=dict(descriptive_dsec=descriptive, paste_app_identity=paste), notes=notes))


# ------------------------------------------------------------------------------------------- descriptive values
def value_quadrants(tab, min_rho=0.10):
    """Shares of the four sign quadrants of (V_id, V_box) on moving lag rows with both values finite, per k and
    pooled: "pp" (V_id > 0, V_box > 0), "pm", "mp", "mm", the marginal shares P(V_id > 0) and P(V_box > 0), and the
    off-diagonal difference P(+, -) - P(-, +), which equals P(V_id > 0) - P(V_box > 0) (Methods). Descriptive."""
    m = np.asarray(tab["arm"]).astype(np.int64) == _LAG
    m &= np.asarray(tab["rho"], float) >= float(min_rho)
    vid, vbox = np.asarray(tab["v_id"], float), np.asarray(tab["v_box"], float)
    m &= np.isfinite(vid) & np.isfinite(vbox)
    k = np.asarray(tab["k"]).astype(np.int64)

    def shares(mask):
        n = int(mask.sum())
        if n == 0:
            return dict(n=0)
        a, b = vid[mask] > 0, vbox[mask] > 0
        out = dict(n=n, pp=float(np.mean(a & b)), pm=float(np.mean(a & ~b)), mp=float(np.mean(~a & b)),
                   mm=float(np.mean(~a & ~b)), p_id_pos=float(np.mean(a)), p_box_pos=float(np.mean(b)))
        out["off_diagonal_difference"] = out["pm"] - out["mp"]
        out["marginal_difference"] = out["p_id_pos"] - out["p_box_pos"]
        return out
    res = dict(pooled=shares(m), note="P(+, -) - P(-, +) equals P(V_id > 0) - P(V_box > 0)")
    for kk in sorted(set(k[m].tolist())):
        res["k{}".format(kk)] = shares(m & (k == kk))
    return res


def _bin_index(rho, edges):
    """Bins with lower bounds edges[0] < edges[1] < ...; the last bin is open. -1 below edges[0]."""
    return np.digitize(np.asarray(rho, float), np.asarray(edges, float)) - 1


def value_curves(tab, edges, level=0.95, min_rho=None, min_objects=20):
    """Per bin of total rho (lower bounds ``edges``, last bin open; lags pooled) on moving lag rows: n, recordings,
    mean rho, mean V_loc (v_box) and V_cls (v_id) with jackknife intervals, p_loc = p_less(V_loc, 0) and
    p_cls = p_greater(V_cls, 0). A bin with fewer than min_objects objects or 3 recordings gets p = 1 (status
    "insufficient"). min_rho None: edges[0] is the lower limit."""
    edges = np.asarray([float(e) for e in edges], dtype=float)
    lo_rho = float(edges[0]) if min_rho is None else max(float(min_rho), float(edges[0]))
    m = np.asarray(tab["arm"]).astype(np.int64) == _LAG
    rho = np.asarray(tab["rho"], float)
    m &= rho >= lo_rho
    b = _bin_index(rho, edges)
    out = []
    for bi in range(len(edges)):
        mb = m & (b == bi)
        sub = A.select(tab, mb)
        vloc = mean_interval(sub["rec"], sub["v_box"], level)
        vcls = mean_interval(sub["rec"], sub["v_id"], level)
        n_obj = n_objects(A.select(sub, np.isfinite(np.asarray(sub["v_box"], float))
                                   & np.isfinite(np.asarray(sub["v_id"], float))))
        ok = n_obj >= min_objects and vloc["status"] == "ok" and vcls["status"] == "ok"
        upper = float(edges[bi + 1]) if bi + 1 < len(edges) else float("inf")
        out.append(dict(bin=bi, rho_lo=float(edges[bi]), rho_hi=upper, n_objects=n_obj,
                        n_recordings=max(vloc["n_recordings"], vcls["n_recordings"]),
                        rho_mean=float(np.mean(sub["rho"])) if len(sub["k"]) else _NAN, v_loc=vloc, v_cls=vcls,
                        p_loc=float(S.p_less(vloc["est"], vloc["se"], vloc["df"], 0.0)) if ok else 1.0,
                        p_cls=float(S.p_greater(vcls["est"], vcls["se"], vcls["df"], 0.0)) if ok else 1.0,
                        status="ok" if ok else "insufficient"))
    return dict(bins=out, edges=[float(e) for e in edges], level=float(level))


def staleness_curves(tab, edges, level=0.95, min_rho=None):
    """Detectors without a withheld path (PE8, descriptive): per bin of total rho (lower bounds ``edges``, last bin
    open; lags pooled) on moving lag rows, the localization staleness cost C_nat = par^2 - par_sync^2 and the identity
    staleness cost ce - ce_sync with jackknife intervals."""
    edges = np.asarray([float(e) for e in edges], dtype=float)
    lo_rho = float(edges[0]) if min_rho is None else max(float(min_rho), float(edges[0]))
    m = np.asarray(tab["arm"]).astype(np.int64) == _LAG
    rho = np.asarray(tab["rho"], float)
    m &= rho >= lo_rho
    b = _bin_index(rho, edges)
    out = []
    for bi in range(len(edges)):
        sub = A.select(tab, m & (b == bi))
        c_nat = np.asarray(sub["par"], float) ** 2 - np.asarray(sub["par_sync"], float) ** 2
        c_id = np.asarray(sub["ce"], float) - np.asarray(sub["ce_sync"], float)
        out.append(dict(bin=bi, rho_lo=float(edges[bi]),
                        rho_hi=float(edges[bi + 1]) if bi + 1 < len(edges) else float("inf"),
                        n_objects=n_objects(sub), c_nat=mean_interval(sub["rec"], c_nat, level),
                        identity_cost=mean_interval(sub["rec"], c_id, level)))
    return dict(bins=out, edges=[float(e) for e in edges], level=float(level))


def first_sign_change(x, y):
    """First change of y from positive to non-positive along increasing x, by linear interpolation between bin means.
    Returns (x_star, flag): flag "ok", "below_range" (already non-positive at the first finite point) or "none"."""
    pts = [(float(a), float(b)) for a, b in zip(x, y) if np.isfinite(a) and np.isfinite(b)]
    if not pts:
        return _NAN, "none"
    if pts[0][1] <= 0:
        return pts[0][0], "below_range"
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        if y0 > 0 >= y1:
            return (x0 + (x1 - x0) * y0 / (y0 - y1) if y0 != y1 else x1), "ok"
    return _NAN, "none"


def h4_verdict(curves):
    """"holds" if some bin has hi(V_loc) < 0 and lo(V_cls) > 0 and no lower bin has hi(V_cls) < 0; "refuted" if some
    bin has hi(V_cls) < 0 and lo(V_loc) > 0; otherwise "undetermined". Returns (verdict, window bins, refuting bins)."""
    bins = [b for b in curves["bins"] if b["status"] == "ok"]
    window, refute = [], []
    for i, b in enumerate(bins):
        loc, cls = b["v_loc"], b["v_cls"]
        if loc["hi"] < 0 and cls["lo"] > 0 and not any(c["v_cls"]["hi"] < 0 for c in bins[:i]):
            window.append(b["bin"])
        if cls["hi"] < 0 and loc["lo"] > 0:
            refute.append(b["bin"])
    if window:
        return "holds", window, refute
    if refute:
        return "refuted", window, refute
    return "undetermined", window, refute


def _head_radius(ctx, cells, sub):
    """Mean of 0.5 + r / s over the rows, r = half the cell diagonal (stride sqrt(2) / 2, evaluation pixels) of the
    row's candidate level: the head-geometry prediction of the identity sign change (descriptive). Needs the shards'
    cand_level and anchor_grid; nan when they are not available."""
    load, paths = _get(ctx, "load"), _get(ctx, "paths")
    if load is None or paths is None or not len(sub["k"]):
        return dict(est=_NAN, why="shards not available")
    radius = {}
    for cell in cells:
        for path in list(_get(paths, cell) or []):
            try:
                sh = load(path, keys=["t_idx", "obj", "arm", "cand_level"])
            except (OSError, KeyError, ValueError):
                continue
            meta = sh["meta"]
            grid = meta.get("anchor_grid") or {}
            hw = meta.get("plan_hw") or meta.get("img_hw")
            strides = grid.get("strides")
            scale = 1.0
            if strides and grid.get("grid_hw") and hw:
                scale = float(hw[1]) / float(grid["grid_hw"][0][1] * strides[0])
            elif grid.get("input_hw") and hw:  # RetinaNet: P3..P7, strides 2^(3 + level) in input pixels
                strides = [2 ** (3 + i) for i in range(len(grid.get("level_offsets") or [0] * 5))]
                scale = float(hw[1]) / float(grid["input_hw"][1])
            if not strides or "cand_level" not in sh:
                continue
            rec = A.canonical_rec(meta.get("rec", path))
            arm, lev = np.asarray(sh["arm"]).astype(np.int64), np.asarray(sh["cand_level"]).astype(np.int64)
            for t, o, a, lv in zip(np.asarray(sh["t_idx"]).tolist(), np.asarray(sh["obj"]).tolist(), arm, lev):
                if a == ARMS["sync"] and 0 <= lv < len(strides):
                    radius[(rec, int(t), int(o))] = float(strides[lv]) * scale * math.sqrt(2.0) / 2.0
    vals = []
    for rec, t, o, s in zip(np.asarray(sub["rec"]).astype(str), np.asarray(sub["t_idx"]).tolist(),
                            np.asarray(sub["obj"]).tolist(), np.asarray(sub["s"], float)):
        r = radius.get((rec, int(t), int(o)))
        if r is not None and s > 0:
            vals.append(0.5 + r / s)
    if not vals:
        return dict(est=_NAN, why="no candidate levels")
    return dict(est=float(np.mean(vals)), n=len(vals))


# ------------------------------------------------------------------------------------------- PE8 (H4)
def h4(ctx, spec):
    """PE8: value curves per detector on the registered bins (registration.h4_bins.<ds>: edges merged in Phase 0 and
    B, never re-merged here); verdict by h4_verdict; p = stats.bonferroni_bins(p_loc, p_cls, B); Holm at alpha.
    pass_all (clause "on each detector") requires "holds" on every detector; pass: a window on at least one detector
    (row U1). Descriptive: rho*_loc and rho*_cls (first sign changes of the bin means, with flags) and the
    head-geometry prediction of the identity sign change."""
    reg = ctx["reg"]
    alpha = float(_get(spec, "alpha", 0.025))
    level = float(_get(spec, "level", 0.95))
    min_objects = int(_get(reg, "min_objects", 20))
    dets = _get(spec, "detectors") or {}
    entries, pvals, notes, secondary = {}, {}, [], {}
    for name in dets:
        info = detector_table(ctx, dets[name], value=True)
        if info["table"] is None:
            entries[name] = _fix_pass(missing_entry(info))
            pvals[name] = 1.0
            notes.append("{}: missing ({})".format(name, info["missing"]))
            continue
        tab, ds = info["table"], info["dataset"]
        hb = _get(_get(reg, "h4_bins") or {}, ds)
        if not hb or not _get(hb, "edges"):
            entries[name] = _fix_pass(dict(missing_entry(info, "registration.h4_bins.{} not set".format(ds)),
                                           status="insufficient"))
            pvals[name] = 1.0
            continue
        edges = [float(e) for e in hb["edges"]]
        B = int(_get(hb, "B", len(edges)))
        sub = A.select(tab, _moving_lag(tab, reg, ("v_box", "v_id")))
        cur = value_curves(sub, edges, level=level, min_rho=_get(reg, "min_rho", 0.10), min_objects=min_objects)
        verdict, window, refute = h4_verdict(cur)
        p_loc = [b["p_loc"] for b in cur["bins"]]
        p_cls = [b["p_cls"] for b in cur["bins"]]
        p = S.bonferroni_bins(p_loc, p_cls, B)
        rm = [b["rho_mean"] for b in cur["bins"]]
        loc_star = first_sign_change(rm, [b["v_loc"]["est"] for b in cur["bins"]])
        cls_star = first_sign_change(rm, [b["v_cls"]["est"] for b in cur["bins"]])
        ok_bins = [b for b in cur["bins"] if b["status"] == "ok"]
        status = "ok" if ok_bins else "insufficient"
        # the entry's interval is V_loc of the bin with the smallest max(p_loc, p_cls); the curves are in detail
        best = min(cur["bins"], key=lambda b: max(b["p_loc"], b["p_cls"])) if cur["bins"] else {}
        iv = dict(best.get("v_loc") or {})
        iv["n_recordings"] = int(best.get("n_recordings") or 0)
        entries[name] = _value_entry(status, iv, p if status == "ok" else 1.0, verdict == "holds",
                                     n_objects(sub), info["cells"],
                                     dict(verdict=verdict, window_bins=window, refuting_bins=refute, B=B,
                                          curves=cur, rho_star_loc=dict(value=loc_star[0], flag=loc_star[1]),
                                          rho_star_cls=dict(value=cls_star[0], flag=cls_star[1]), dataset=ds,
                                          missing=info["missing"]))
        pvals[name] = float(p) if status == "ok" else 1.0
        secondary[name] = dict(rho_star_loc=dict(value=loc_star[0], flag=loc_star[1]),
                               rho_star_cls=dict(value=cls_star[0], flag=cls_star[1]),
                               head_geometry=_head_radius(ctx, info["cells"], sub),
                               quadrants=value_quadrants(sub, _get(reg, "min_rho", 0.10)))
    # detectors without a withheld path: both staleness costs per bin, descriptive (spec.staleness_cells)
    stale = {}
    for cell in list(_get(spec, "staleness_cells") or []):
        try:
            t = ctx["tab"][cell]
        except KeyError:
            stale[cell] = dict(status="missing")
            continue
        hb = _get(_get(reg, "h4_bins") or {}, cell_dataset(ctx, cell))
        stale[cell] = staleness_curves(t, hb["edges"], level, _get(reg, "min_rho", 0.10)) if hb and \
            _get(hb, "edges") else dict(status="no registered bins")
    if stale:
        secondary["staleness_cells"] = stale
    h = S.holm(pvals, alpha) if pvals else dict(named=[], p={}, thresholds={})
    holds = [n for n in entries if entries[n]["pass"]]
    pass_all = bool(entries) and all(entries[n]["status"] == "ok" and entries[n]["pass"] for n in entries)
    return _fix_pass(dict(id=_get(spec, "id", "PE8"), status="ok" if any(e["status"] == "ok" for e in entries.values())
                          else "insufficient", detectors=entries,
                          naming=dict(method="holm", alpha=alpha, named=list(h["named"]), p=dict(h["p"]),
                                      thresholds=dict(h.get("thresholds", {}))),
                          pass_=bool(holds), pass_all=pass_all, n_named=len(h["named"]),
                          wording=dict(holds=holds, window_detectors=holds), secondary=secondary, notes=notes))
