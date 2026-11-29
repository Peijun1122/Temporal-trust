"""H1, bias and not noise (PE7; contract 10.10, WP10): a stale frame shifts the box centre along the motion direction
towards the object's earlier position, the shift grows with displacement, and the spread around it stays near the
synchronous level.

Rows: one arm (lag by default), moving objects (total rho over the lag >= registration.min_rho), every lag of the
table, finite along-track offsets. Groups g = (k, bin of total rho with registration.lambda_bin_edges.<ds>). A group
enters the spread statistics when it holds at least MIN_GROUP_ROWS (10) rows in the full data; that set is fixed
before the jackknife. Per recording and group the module keeps the sums

    n, Sd = sum d, Sdd = sum d^2, Ssd = sum s d, Ss = sum s, Sp = sum p, Spp = sum p^2, Spd = sum p d,
    Sq = sum q, Sqq = sum q^2, Sa, Sb, Sc, SC = sum (par^2 - par_sync^2)

with s = par - par_sync (the pull is -s), p = par_lfo and q = par_sync_lfo (offsets from the fitted current centre,
which never uses the label at t), and a, b, c the label-noise weights of the row (plan.fit_weights). Every statistic
is a function of the totals, so the delete-one-recording jackknife of contract 9.2 applies (one deletion removes the
recording from every cell pooled into the detector).

Statistics:
    lambda = -sum Ssd / sum Sdd                       slope of the pull on |d| through the origin (all groups)
    beta   = -(n Ssd - Sd Ss) / (n Sdd - Sd^2)        slope of the pull on |d| with an intercept (all groups)
    R      = sqrt(sum_g n_g (V_lag,g - N_lag,g) / sum_g n_g (V_sync,g - N_sync,g))     spread ratio (kept groups)
    BF     = 1 - dV / C, dV = sum_g n_g ((V_lag,g - N_lag,g) - (V_sync,g - N_sync,g)), C = sum_g SC_g   bias share
with lam_g = -Ssd_g / Sdd_g, the lag residual r = p + lam_g d (the bin's mean shift removed), V_lag,g and V_sync,g the
sample variances of r and q in the group and N_lag,g, N_sync,g their label-noise terms:

    N_lag,g  = sigma^2 ((1 - lam_g)^2 Sa_g + 2 lam_g (1 - lam_g) Sc_g + lam_g^2 Sb_g) / n_g,   N_sync,g = sigma^2 Sa_g / n_g.

Derivation of the noise terms (exact for the registered estimators). Each label carries jitter n_m, independent with
variance sigma^2 per axis (sigma = registration.sigma_j.<ds>). The current centre is sum_m now_w[m] (c_m + n_m) and the
earlier centre sum_m old_w[m] (c_m + n_m), so their noise n_now and n_old have per-axis variances sigma^2 a and
sigma^2 b and covariance sigma^2 c (a = sum now_w^2, b = sum old_w^2, c = sum now_w old_w). The measured displacement
is d_vec = d_true + n_now - n_old and u = d_vec / |d_vec|, hence d_true . u = |d_vec| - (n_now - n_old) . u exactly.
A lag box at c_true + e - lam d_true lies p = (e - lam d_true - n_now) . u from the fitted centre, so
r = p + lam d = (e - (1 - lam) n_now - lam n_old) . u, whose label-noise variance is the bracket of N_lag; the
synchronous offset q = (e_sync - n_now) . u carries sigma^2 a. Subtracting both terms leaves the detector's own
along-track variances, whose ratio is R (1 when the stale frame adds no spread). R = 1.10 lets the stale frame add 21%
to the synchronous variance.

Tests: (a) lower 95% limits of lambda and beta above 0, p_a1 = p_greater(lambda, 0), p_a2 = p_greater(beta, 0);
(b) upper 95% limit of R <= registration.spread_ratio_max (1.10) on the log scale, p_b = p_less(log R, log 1.10); the
detector's p is max(p_a1, p_a2, p_b) and detectors are named by Holm at 0.025. Validity: the random-direction control
must fail (b) on the detector's control cells; otherwise (b) counts as failed (p_b = 1).
"""
import math

import numpy as np

from . import analysis as A
from . import plan as _plan
from . import stats as S
from .schema import ARMS

EPS = 1e-9
MIN_GROUP_ROWS = 10
SUM_NAMES = ("n", "Sd", "Sdd", "Ssd", "Ss", "Sp", "Spp", "Spd", "Sq", "Sqq", "Sa", "Sb", "Sc", "SC")
_LAG = ARMS["lag"]
_NAN = float("nan")


# ------------------------------------------------------------------------------------------- context helpers
def _get(m, key, default=None):
    """m[key] for plain and lazy mappings alike (only `in` and item access are used)."""
    if m is None:
        return default
    try:
        return m[key] if key in m else default
    except (KeyError, TypeError):
        return default


def cell_dataset(ctx, cell, default=None):
    """Strata key of a cell from the analysis view of the cells (ctx["cells"][cell]["dataset"])."""
    return _get(_get(_get(ctx, "cells"), cell), "dataset", default)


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


def bin_edges(reg, ds, key="lambda_bin_edges"):
    """Registered bin edges of a dataset (registration.<key>.<ds>), or the flat list when the key holds one; empty
    when nothing is registered (one bin)."""
    e = _get(reg, key)
    if e is not None and not isinstance(e, (list, tuple, np.ndarray)):
        e = _get(e, ds) if ds is not None else None
    if e is None:
        return np.zeros(0)
    return np.asarray([float(x) for x in e], dtype=float)


def cell_missing_reason(ctx, cell, value=False):
    """None when the cell can be used, else why it counts as missing (contract 7.7): a cell whose run did not complete
    is missing for every endpoint; with value=True (PE2, PE4, PE6, PE8, gate C) a cell that failed acceptance is
    missing as well."""
    comp = _get(ctx, "completed")
    if comp is not None and cell in comp and not bool(comp[cell]):
        return "not completed"
    if value:
        acc = _get(ctx, "acceptance")
        if acc is not None and cell in acc and str(acc[cell]) == "fail":
            return "failed acceptance"
    return None


def cell_table(ctx, cell, which="tab"):
    """ctx[which][cell] or None when the lazy mapping has no such cell (KeyError)."""
    try:
        m = ctx[which]
    except (KeyError, TypeError):
        return None
    try:
        return m[cell]
    except KeyError:
        return None


def _paths_available(ctx, cell):
    paths = _get(_get(ctx, "paths"), cell)
    return bool(paths)


def detector_cells(ctx, dspec, value=False, available=None):
    """Resolve one detector entry of an endpoint spec (analysis.yaml: {cells, ks, extra: {cells, ks}, pool, fallback}).

    The main cells are pooled when the entry names a pool (seeds pooled: the completed seeds are used and the detector
    is missing only when none is left); otherwise every cell is required. The extra part (FAOD persistent rows at
    k = 2..4) is required. When the main part is missing and the entry names fallback cells, those are used and
    fallback is True. available(cell) -> bool says whether the cell's data exist (default: a table in ctx["tab"]).
    Returns {"ok", "parts": [(cell, ks or None)], "cells", "missing": [[cell, why]], "fallback", "dataset"}."""
    if available is None:
        def available(c):
            return cell_table(ctx, c) is not None

    def part(cells, ks, pooled):
        used, miss = [], []
        for c in cells:
            why = cell_missing_reason(ctx, c, value)
            if why is None and not available(c):
                why = "no data"
            if why is None:
                used.append((c, None if ks is None else tuple(int(k) for k in ks)))
            else:
                miss.append([c, why])
        return (bool(used) if pooled else (bool(used) and not miss)), used, miss

    cells = list(_get(dspec, "cells") or [])
    pooled = _get(dspec, "pool") is not None
    ok, used, miss = part(cells, _get(dspec, "ks"), pooled)
    extra = _get(dspec, "extra")
    if extra:
        ok2, used2, miss2 = part(list(_get(extra, "cells") or []), _get(extra, "ks"), _get(extra, "pool") is not None)
        used, miss, ok = used + used2, miss + miss2, ok and ok2
    fallback = False
    fb = list(_get(dspec, "fallback") or [])
    if not ok and fb:
        okf, usedf, missf = part(fb, _get(dspec, "fallback_ks"), False)
        miss = miss + missf
        if okf:
            ok, used, fallback = True, usedf, True
    ds = cell_dataset(ctx, used[0][0]) if used else None
    return dict(ok=bool(ok), parts=used if ok else [], cells=[c for c, _ in used] if ok else [], missing=miss,
                fallback=fallback, dataset=ds)


def detector_table(ctx, dspec, value=False, which="tab"):
    """detector_cells plus the concatenated table of the used cells (ks filters applied when the table has a k
    column); "table" is None when the detector is missing."""
    info = detector_cells(ctx, dspec, value=value, available=lambda c: cell_table(ctx, c, which) is not None)
    tabs = []
    for c, ks in info["parts"]:
        t = cell_table(ctx, c, which)
        if ks is not None and "k" in t:
            t = A.select(t, np.isin(np.asarray(t["k"]).astype(np.int64), list(ks)))
        tabs.append(t)
    info["table"] = A.concat(tabs) if (info["ok"] and tabs) else None
    return info


def frame_interval_ms(ctx, cells, tab=None, default=None):
    """Frame interval of a cell in ms: meta["frame_interval_us"] of its first shard (ctx["paths"], ctx["load"]), else
    the median of dt_ms / k over the table's rows, else default."""
    load = _get(ctx, "load")
    for c in cells or []:
        paths = _get(_get(ctx, "paths"), c)
        if not paths or load is None:
            continue
        try:
            meta = load(list(paths)[0], keys=[])["meta"]
            v = float(meta.get("frame_interval_us", 0) or 0)
        except (OSError, KeyError, ValueError, TypeError):
            continue
        if v > 0:
            return v / 1000.0
    if tab is not None and "dt_ms" in tab and len(tab["k"]):
        r = np.asarray(tab["dt_ms"], float) / np.maximum(np.asarray(tab["k"], float), 1.0)
        r = r[np.isfinite(r) & (r > 0)]
        if r.size:
            return float(np.median(r))
    return default


def n_objects(tab):
    """Distinct objects (recording, decision time, object) among the rows."""
    if tab is None or not len(tab["k"]):
        return 0
    return len(set(zip(np.asarray(tab["rec"]).astype(str).tolist(), np.asarray(tab["t_idx"]).tolist(),
                       np.asarray(tab["obj"]).tolist())))


def missing_entry(info, why="missing"):
    """Detector entry of the endpoint result (contract 9.3) for a missing detector: p = 1, no pass."""
    return dict(status="missing", est=_NAN, lo=_NAN, hi=_NAN, level=_NAN, se=_NAN, df=0, p=1.0, pass_=False,
                n_objects=0, n_recordings=0, cells=list(info.get("cells") or []),
                detail=dict(missing=info.get("missing"), why=why))


def _fix_pass(entry):
    """Endpoint entries are built with pass_ (a Python keyword) and published as 'pass'."""
    if "pass_" in entry:
        entry["pass"] = bool(entry.pop("pass_"))
    return entry


# ------------------------------------------------------------------------------------------- sums and statistics
def _rows_mask(tab, reg, arm, sigma_px):
    code = ARMS[arm] if isinstance(arm, str) else int(arm)
    m = np.asarray(tab["arm"]).astype(np.int64) == code
    m &= np.asarray(tab["rho"], dtype=float) >= float(_get(reg, "min_rho", 0.10))
    for c in ("par", "par_sync", "par_lfo", "par_sync_lfo", "d"):
        m &= np.isfinite(np.asarray(tab[c], dtype=float))
    if sigma_px > 0:
        for c in ("a", "b", "c"):
            m &= np.isfinite(np.asarray(tab[c], dtype=float))
    return m


def _group_sums(sub, edges, sigma_px):
    """Per-recording, per-group sums. Returns recs (R,), group keys [(k, bin)], {name: (R, G)}."""
    rec = np.asarray(sub["rec"]).astype(str)
    recs, rcode = np.unique(rec, return_inverse=True)
    k = np.asarray(sub["k"]).astype(np.int64)
    rho = np.asarray(sub["rho"], dtype=float)
    b = np.digitize(rho, edges).astype(np.int64) if len(edges) else np.zeros(len(k), np.int64)
    key = k * 1000 + b
    gkeys, gcode = np.unique(key, return_inverse=True)
    R, G = len(recs), len(gkeys)
    d = np.asarray(sub["d"], dtype=float)
    par, par_sync = np.asarray(sub["par"], dtype=float), np.asarray(sub["par_sync"], dtype=float)
    s = par - par_sync
    p = np.asarray(sub["par_lfo"], dtype=float)
    q = np.asarray(sub["par_sync_lfo"], dtype=float)

    def col(c):
        v = np.asarray(sub[c], dtype=float) if c in sub else np.zeros(len(k))
        return v if sigma_px > 0 else np.nan_to_num(v)
    vals = dict(n=np.ones(len(k)), Sd=d, Sdd=d * d, Ssd=s * d, Ss=s, Sp=p, Spp=p * p, Spd=p * d, Sq=q, Sqq=q * q,
                Sa=col("a"), Sb=col("b"), Sc=col("c"), SC=par ** 2 - par_sync ** 2)
    idx = rcode.astype(np.int64) * G + gcode.astype(np.int64)
    sums = {name: np.bincount(idx, weights=v, minlength=R * G).reshape(R, G) for name, v in vals.items()}
    groups = [(int(g // 1000), int(g % 1000)) for g in gkeys]
    return recs, groups, sums


def _statistics(T, keep, sigma2):
    """Statistics from totals T {name: (..., G)}; keep: bool (G,) groups entering R and BF. Leading axes broadcast,
    so one call gives the full-data values (T of shape (G,)) or every leave-one-out value (T of shape (R, G))."""
    with np.errstate(all="ignore"):
        tot = {k: v.sum(-1) for k, v in T.items()}
        lam = -tot["Ssd"] / tot["Sdd"]
        beta = -(tot["n"] * tot["Ssd"] - tot["Sd"] * tot["Ss"]) / (tot["n"] * tot["Sdd"] - tot["Sd"] ** 2)
        g = {k: v[..., keep] for k, v in T.items()}
        n = g["n"]
        lam_g = -g["Ssd"] / g["Sdd"]
        sr = g["Sp"] + lam_g * g["Sd"]
        srr = g["Spp"] + 2.0 * lam_g * g["Spd"] + lam_g ** 2 * g["Sdd"]
        v_lag = (srr - sr ** 2 / n) / (n - 1.0)
        n_lag = sigma2 * ((1.0 - lam_g) ** 2 * g["Sa"] + 2.0 * lam_g * (1.0 - lam_g) * g["Sc"]
                          + lam_g ** 2 * g["Sb"]) / n
        v_sync = (g["Sqq"] - g["Sq"] ** 2 / n) / (n - 1.0)
        n_sync = sigma2 * g["Sa"] / n
        ok = n >= 2  # a group emptied by a deletion contributes nothing
        num = np.where(ok, n * (v_lag - n_lag), 0.0).sum(-1)
        den = np.where(ok, n * (v_sync - n_sync), 0.0).sum(-1)
        cost = np.where(ok, g["SC"], 0.0).sum(-1)
        ratio = np.where((num > 0) & (den > 0), np.sqrt(np.where(den > 0, num / den, 1.0)), np.nan)
        bf = np.where(cost > 0, 1.0 - (num - den) / np.where(cost > 0, cost, 1.0), np.nan)
    return dict(lam=lam, beta=beta, R=ratio, BF=bf, num=num, den=den, C=cost, lam_g=lam_g, v_lag=v_lag,
                n_lag=n_lag, v_sync=v_sync, n_sync=n_sync, n=n)


def _compute(tab, reg, ds, sigma_px, arm="lag", level=0.95):
    sigma_px = float(sigma_px or 0.0)
    if not np.isfinite(sigma_px) or sigma_px < 0:
        sigma_px = 0.0
    edges = bin_edges(reg, ds)
    min_objects = int(_get(reg, "min_objects", 20))
    base = dict(arm=arm if isinstance(arm, str) else int(arm), sigma_px=sigma_px, level=float(level),
                edges=[float(e) for e in edges], min_group_rows=MIN_GROUP_ROWS)
    m = _rows_mask(tab, reg, arm, sigma_px) if len(tab["k"]) else np.zeros(0, bool)
    sub = A.select(tab, m)
    n_rows = int(m.sum())
    n_obj = n_objects(sub)
    if n_rows == 0:
        return dict(base, status="insufficient", why="no rows", n_rows=0, n_objects=0, n_recordings=0, groups=[],
                    full=None, jk={})
    recs, groups, sums = _group_sums(sub, edges, sigma_px)
    T = {k: v.sum(0) for k, v in sums.items()}
    keep = T["n"] >= MIN_GROUP_ROWS
    sigma2 = sigma_px ** 2
    full = _statistics(T, keep, sigma2)
    loo = _statistics({k: T[k][None, :] - v for k, v in sums.items()}, keep, sigma2)
    jk = {}
    for name, log in (("lam", False), ("beta", False), ("R", True), ("BF", False)):
        jk[name] = S.jackknife_values(float(full[name]), loo[name], level=level, log=log)
    gtab = []
    kept = [i for i in range(len(groups)) if keep[i]]
    for j, i in enumerate(kept):
        gtab.append(dict(k=groups[i][0], bin=groups[i][1], n=int(T["n"][i]), lam_g=float(full["lam_g"][j]),
                         v_lag=float(full["v_lag"][j]), n_lag=float(full["n_lag"][j]),
                         v_sync=float(full["v_sync"][j]), n_sync=float(full["n_sync"][j])))
    status = "ok"
    why = ""
    if n_obj < min_objects or len(recs) < 3:
        status, why = "insufficient", "{} objects in {} recordings".format(n_obj, len(recs))
    elif not keep.any():
        status, why = "insufficient", "no group of {} rows".format(MIN_GROUP_ROWS)
    return dict(base, status=status, why=why, n_rows=n_rows, n_objects=n_obj, n_recordings=int(len(recs)),
                n_groups=len(groups), n_groups_used=int(keep.sum()),
                n_rows_left_out=int(T["n"][~keep].sum()), groups=gtab,
                full={k: float(full[k]) for k in ("lam", "beta", "R", "BF", "num", "den", "C")}, jk=jk)


def _clean(iv):
    out = {k: v for k, v in iv.items() if k != "theta_loo"}
    return out


def bias_noise(tab, reg, ds, sigma_px, arm="lag", level=0.95):
    """PE7 parts (a) and (b) on one table (several cells pooled by the caller). Returns {"status", "lambda", "beta",
    "spread_ratio" (jackknife on the log scale), "bias_share", "pass_a", "pass_b", "p_a1", "p_a2", "p_b", "p",
    "n_objects", "n_rows", "n_recordings", "groups" (n, lam_g, V and N terms per kept group), ...}. An insufficient
    table (fewer than registration.min_objects objects or 3 recordings) gives p = 1 and no pass."""
    c = _compute(tab, reg, ds, sigma_px, arm, level)
    rmax = float(_get(reg, "spread_ratio_max", 1.10))
    out = {k: v for k, v in c.items() if k not in ("jk", "full")}
    jk = c["jk"]
    if not jk:
        out.update(pass_a=False, pass_b=False, p_a1=1.0, p_a2=1.0, p_b=1.0, p=1.0)
        return out
    lam, beta, rr, bf = jk["lam"], jk["beta"], jk["R"], jk["BF"]
    out.update({"lambda": _clean(lam), "beta": _clean(beta), "spread_ratio": _clean(rr), "bias_share": _clean(bf),
                "full": c["full"]})
    ok = c["status"] == "ok"
    pass_a = bool(ok and lam["status"] == "ok" and beta["status"] == "ok" and lam["lo"] > 0 and beta["lo"] > 0)
    pass_b = bool(ok and rr["status"] == "ok" and np.isfinite(rr["hi"]) and rr["hi"] <= rmax)
    if ok:
        p_a1 = S.p_greater(lam["est"], lam["se"], lam["df"], 0.0) if lam["status"] == "ok" else 1.0
        p_a2 = S.p_greater(beta["est"], beta["se"], beta["df"], 0.0) if beta["status"] == "ok" else 1.0
        p_b = S.p_less(rr["log_est"], rr["log_se"], rr["df"], math.log(rmax)) if rr["status"] == "ok" else 1.0
    else:
        p_a1 = p_a2 = p_b = 1.0
    if c["full"]["num"] <= 0 and ok:
        out["note_b"] = "corrected lag variance not positive: spread ratio not defined, (b) not passed"
    out.update(pass_a=pass_a, pass_b=pass_b, p_a1=float(p_a1), p_a2=float(p_a2), p_b=float(p_b),
               p=float(max(p_a1, p_a2, p_b)), spread_ratio_max=rmax)
    return out


def bias_share(tab, reg, ds, sigma_px, arm="lag", level=0.95):
    """Bias share BF = 1 - dV / C with its delete-one-recording jackknife interval (est, lo, hi, se, df, level,
    status) plus n_objects, n_rows, n_recordings and pass = lo >= registration.bias_share_min (0.8). Used by PE5 level
    1 (WP14) and by report._measures and report.controls_cell (WP16)."""
    c = _compute(tab, reg, ds, sigma_px, arm, level)
    thr = float(_get(reg, "bias_share_min", 0.8))
    base = dict(n_objects=c["n_objects"], n_rows=c["n_rows"], n_recordings=c["n_recordings"], arm=c["arm"],
                sigma_px=c["sigma_px"], bias_share_min=thr)
    if not c["jk"]:
        return _fix_pass(dict(base, est=_NAN, lo=_NAN, hi=_NAN, se=_NAN, df=0, level=float(level),
                              status="insufficient", why=c.get("why", ""), p=1.0, pass_=False, C=_NAN, dV=_NAN))
    bf = _clean(c["jk"]["BF"])
    status = "ok" if (c["status"] == "ok" and bf["status"] == "ok") else "insufficient"
    out = dict(base, **bf)
    out["status"] = status
    out["why"] = c.get("why") or bf.get("why", "")
    out["C"] = c["full"]["C"]
    out["dV"] = c["full"]["num"] - c["full"]["den"]
    out["p"] = float(S.p_greater(bf["est"], bf["se"], bf["df"], thr)) if status == "ok" else 1.0
    out["pass"] = bool(status == "ok" and np.isfinite(bf["lo"]) and bf["lo"] >= thr)
    return out


# ------------------------------------------------------------------------------------------- PE7 endpoint
def _entry_from(bn, cells, p, passed, detail):
    lam = bn.get("lambda") or {}
    return _fix_pass(dict(status=bn["status"], est=float(lam.get("est", _NAN)), lo=float(lam.get("lo", _NAN)),
                          hi=float(lam.get("hi", _NAN)), level=float(lam.get("level", _NAN)),
                          se=float(lam.get("se", _NAN)), df=int(lam.get("df", 0) or 0), p=float(p), pass_=passed,
                          n_objects=int(bn.get("n_objects", 0)), n_recordings=int(bn.get("n_recordings", 0)),
                          cells=list(cells), detail=detail))


def _naming(pvals, alpha, method="holm"):
    h = S.holm(pvals, alpha)
    return dict(method=method, alpha=float(alpha), named=list(h["named"]), p=dict(h["p"]),
                thresholds=dict(h["thresholds"]))


def run(ctx, spec):
    """PE7 endpoint (contract 9.3). spec: the analysis.yaml entry (detectors with cells, ks, extra, pool, fallback;
    control_cells per detector and '<det>_fallback'; alpha; level). Parts: "a" (both slopes) and "b" (spread) per
    detector with their own Holm naming, so claim rows can use (a) alone (T1, A2, I4, I5); the detector's p is the
    largest of its three one-sided p-values. pass = at least one detector named; pass_all = every registered detector
    present and passing (a) and (b) (the intersection-union clause "in three detectors")."""
    reg = ctx["reg"]
    alpha = float(_get(spec, "alpha", 0.025))
    level = float(_get(spec, "level", 0.95))
    rmax = float(_get(reg, "spread_ratio_max", 1.10))
    dets = _get(spec, "detectors") or {}
    ctrl = _get(spec, "control_cells") or {}
    entries, part_a, part_b, secondary, notes = {}, {}, {}, {}, []
    p_all, p_a, p_b = {}, {}, {}
    for name in dets:
        dspec = dets[name]
        info = detector_table(ctx, dspec, value=False)
        if info["table"] is None:
            e = missing_entry(info)
            entries[name] = _fix_pass(e)
            part_a[name] = _fix_pass(dict(missing_entry(info)))
            part_b[name] = _fix_pass(dict(missing_entry(info)))
            p_all[name] = p_a[name] = p_b[name] = 1.0
            notes.append("{}: missing ({})".format(name, info["missing"]))
            continue
        ds = info["dataset"]
        sig = sigma_j(reg, ds)
        if sig <= 0:
            notes.append("{}: registration.sigma_j.{} not set, no label-noise correction".format(name, ds))
        bn = bias_noise(info["table"], reg, ds, sig, arm="lag", level=level)
        # validity: the random-direction control must fail (b) on the detector's control cells
        ccells = _get(ctrl, name + "_fallback") if info["fallback"] else _get(ctrl, name)
        ccells = list(ccells or [])
        cinfo = detector_table(ctx, {"cells": ccells}, value=False) if ccells else dict(table=None, cells=[])
        control = None
        if cinfo["table"] is not None:
            control = bias_noise(cinfo["table"], reg, ds, sig, arm="shift_rand", level=level)
        ctl_fails_b = bool(control is not None and control["status"] == "ok"
                           and (control.get("spread_ratio") or {}).get("status") == "ok"
                           and np.isfinite(control["spread_ratio"]["hi"]) and control["spread_ratio"]["hi"] > rmax)
        pb = bn["p_b"] if ctl_fails_b else 1.0
        passb = bool(bn["pass_b"] and ctl_fails_b)
        pa = max(bn["p_a1"], bn["p_a2"])
        p = max(pa, pb)
        if bn["status"] != "ok":
            pa = pb = p = 1.0
        validity = "ok" if ctl_fails_b else ("random-direction control missing" if control is None else
                                             "random-direction control did not fail (b): (b) counts as failed")
        if not ctl_fails_b:
            notes.append("{}: {}".format(name, validity))
        cnum = None
        if control is not None:
            cnum = dict(status=control["status"], n_objects=control["n_objects"], n_recordings=control["n_recordings"],
                        spread_ratio=control.get("spread_ratio"), bias_share=control.get("bias_share"),
                        lambda_=control.get("lambda"), pass_b=control["pass_b"], cells=cinfo["cells"])
        detail = dict(dataset=ds, sigma_px=sig, fallback=info["fallback"], missing=info["missing"],
                      beta=bn.get("beta"), spread_ratio=bn.get("spread_ratio"), bias_share=bn.get("bias_share"),
                      p_a1=bn["p_a1"], p_a2=bn["p_a2"], p_b=float(pb), p_b_raw=bn["p_b"], pass_a=bn["pass_a"],
                      pass_b=passb, pass_b_raw=bn["pass_b"], validity=validity, control=cnum,
                      groups=bn.get("groups"), n_rows=bn.get("n_rows"), why=bn.get("why", ""))
        entries[name] = _entry_from(bn, info["cells"], p, bool(bn["pass_a"] and passb), detail)
        part_a[name] = _entry_from(bn, info["cells"], pa, bool(bn["pass_a"]),
                                   dict(beta=bn.get("beta"), p_a1=bn["p_a1"], p_a2=bn["p_a2"]))
        rr = bn.get("spread_ratio") or {}
        part_b[name] = _fix_pass(dict(status=bn["status"], est=float(rr.get("est", _NAN)), lo=float(rr.get("lo", _NAN)),
                                      hi=float(rr.get("hi", _NAN)), level=float(rr.get("level", _NAN)),
                                      se=float(rr.get("log_se", _NAN)), df=int(rr.get("df", 0) or 0), p=float(pb),
                                      pass_=passb, n_objects=bn["n_objects"], n_recordings=bn["n_recordings"],
                                      cells=info["cells"], detail=dict(validity=validity, p_b_raw=bn["p_b"])))
        p_all[name], p_a[name], p_b[name] = float(p), float(pa), float(pb)
        secondary[name] = dict(bias_share=bn.get("bias_share"), control=cnum, fallback=info["fallback"])
    nm = _naming(p_all, alpha)
    na = _naming(p_a, alpha)
    nb = _naming(p_b, alpha)
    present = [n for n in entries if entries[n]["status"] == "ok"]
    pass_all = bool(entries) and all(entries[n]["status"] == "ok" and entries[n]["pass"] for n in entries)
    status = "ok" if present else "insufficient"
    parts = dict(a=dict(detectors=part_a, naming=na, n_named=len(na["named"]), pass_=bool(na["named"]),
                        pass_all=bool(entries) and all(part_a[n]["status"] == "ok" and part_a[n]["pass"]
                                                       for n in part_a)),
                 b=dict(detectors=part_b, naming=nb, n_named=len(nb["named"]), pass_=bool(nb["named"]),
                        pass_all=bool(entries) and all(part_b[n]["status"] == "ok" and part_b[n]["pass"]
                                                       for n in part_b)))
    for v in parts.values():
        _fix_pass(v)
    return _fix_pass(dict(id=_get(spec, "id", "PE7"), status=status, detectors=entries, naming=nm,
                          pass_=bool(nm["named"]), pass_all=pass_all, n_named=len(nm["named"]),
                          wording=dict(named=nm["named"], named_a=na["named"], named_b=nb["named"]),
                          secondary=secondary, notes=notes, parts=parts))


# ------------------------------------------------------------------------------------------- delivered boxes
_SHARD_KEYS = ("lab_us", "lab_t_idx", "lab_row", "lab_box", "lab_cls", "lab_track", "lab_track_probe", "lab_frame_us",
               "lab_frame_idx", "lab_eval", "lab_decision", "det_t_idx", "det_box", "det_score", "det_cls", "det_arm",
               "det_k", "det_frames")


def _label_index(lab_us, t, tol):
    if not len(lab_us):
        return -1
    j = int(np.argmin(np.abs(np.asarray(lab_us, dtype=np.int64) - int(t))))
    return j if abs(int(lab_us[j]) - int(t)) <= tol else -1


def _iou_many(boxes, b):
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64)
    ix = np.clip(np.minimum(boxes[:, 2], b[2]) - np.maximum(boxes[:, 0], b[0]), 0, None)
    iy = np.clip(np.minimum(boxes[:, 3], b[3]) - np.maximum(boxes[:, 1], b[1]), 0, None)
    inter = ix * iy
    area = ((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)
    return inter / np.maximum(area, EPS)


def delivered_shard(sh, ks, old_iou_max=0.3, match_iou=0.5, tol_us=2_000):
    """Counts of one shard for the delivered-box check: per k, objects (evaluated, at probed decision times) whose old
    box (the same track's label at the frame k intervals earlier) overlaps the current label at IoU <= old_iou_max,
    and among them those with a stored post-NMS detection of the lag-k pass of the object's class at IoU >= match_iou
    with the old box only ("jump back") or with both boxes ("duplicate"). Objects whose lag pass was not stored are
    counted apart."""
    out = {int(k): dict(eligible=0, jump=0, duplicate=0, not_stored=0) for k in ks}
    if "det_t_idx" not in sh or "lab_us" not in sh:
        return out
    tracks, _ = A.recording_tracks(sh)
    lab_us = np.asarray(sh["lab_us"]).astype(np.int64)
    t_idx, box, cls = np.asarray(sh["lab_t_idx"]), np.asarray(sh["lab_box"], float), np.asarray(sh["lab_cls"])
    frame_us = np.asarray(sh["lab_frame_us"]).astype(np.int64) if "lab_frame_us" in sh else lab_us
    fidx = np.asarray(sh["lab_frame_idx"]) if "lab_frame_idx" in sh else np.searchsorted(frame_us, lab_us)
    evalf = np.asarray(sh["lab_eval"]) if "lab_eval" in sh else np.ones(len(t_idx), np.int8)
    dec = np.nonzero(np.asarray(sh["lab_decision"]))[0] if "lab_decision" in sh else np.arange(len(lab_us))
    tindex = _plan.TrackIndex(t_idx, tracks, box)
    d_t = np.asarray(sh["det_t_idx"]).astype(np.int64)
    d_box = np.asarray(sh["det_box"], dtype=float).reshape(-1, 4)
    d_cls = np.asarray(sh["det_cls"]).astype(np.int64)
    d_arm = np.asarray(sh["det_arm"]).astype(np.int64)
    d_k = np.asarray(sh["det_k"]).astype(np.int64)
    stored = None
    if "det_frames" in sh:
        fr = np.asarray(sh["det_frames"]).reshape(-1, 3)
        stored = set((int(a), int(b), int(c)) for a, b, c in fr)
    by_t = {}
    for q in range(len(t_idx)):
        by_t.setdefault(int(t_idx[q]), []).append(q)
    for li in dec:
        li = int(li)
        f = int(fidx[li])
        for k in ks:
            k = int(k)
            if f - k < 0 or f - k >= len(frame_us):
                continue
            j = _label_index(lab_us, int(frame_us[f - k]), tol_us)
            if j < 0:
                continue
            dm = (d_t == li) & (d_arm == _LAG) & (d_k == k)
            is_stored = ((li, _LAG, k) in stored) if stored is not None else bool(dm.any())
            for q in by_t.get(li, []):
                if not evalf[q]:
                    continue
                tr = int(tracks[q])
                if tr < 0:
                    continue
                ob = tindex.box(j, tr)
                if ob is None:
                    continue
                cur = box[q]
                if float(_iou_many(np.asarray(ob)[None], cur)[0]) > old_iou_max:
                    continue
                if not is_stored:
                    out[k]["not_stored"] += 1
                    continue
                out[k]["eligible"] += 1
                same = dm & (d_cls == int(cls[q]))
                if not same.any():
                    continue
                old_hit = bool((_iou_many(d_box[same], ob) >= match_iou).any())
                cur_hit = bool((_iou_many(d_box[same], cur) >= match_iou).any())
                if old_hit and cur_hit:
                    out[k]["duplicate"] += 1
                elif old_hit:
                    out[k]["jump"] += 1
    return out


def delivered(ctx, spec):
    """Secondary check of PE7 (row A2): "boxes" in the abstract covers delivered boxes when, among objects whose old
    and current boxes overlap at IoU <= criteria.old_iou_max (0.3), fewer than criteria.share_max (10%) have a
    post-NMS detection of the lag pass near the old box only ("jump back") or near both boxes ("duplicate"), at
    k = 1..4 (the PE7 rows of each detector). Uses ctx["paths"] and ctx["load"] for the stored detections and labels.
    pass_all: every detector below the share; wording.boxes "delivered" or "candidates"."""
    reg = ctx["reg"]
    crit = _get(spec, "criteria") or {}
    old_iou_max = float(_get(crit, "old_iou_max", 0.3))
    match_iou = float(_get(crit, "match_iou", 0.5))
    share_max = float(_get(crit, "share_max", 0.10))
    min_objects = int(_get(reg, "min_objects", 20))
    dets = _get(spec, "detectors") or {}
    load = _get(ctx, "load")
    entries, notes = {}, []
    for name in dets:
        info = detector_cells(ctx, dets[name], value=False, available=lambda c: _paths_available(ctx, c))
        if not info["ok"] or load is None:
            entries[name] = _fix_pass(missing_entry(info))
            continue
        tot = dict(eligible=0, jump=0, duplicate=0, not_stored=0)
        by_k, recs = {}, set()
        for cell, ks in info["parts"]:
            ks = ks if ks is not None else (1, 2, 3, 4)
            for path in list(_get(_get(ctx, "paths"), cell) or []):
                sh = load(path, keys=list(_SHARD_KEYS))
                cnt = delivered_shard(sh, ks, old_iou_max, match_iou)
                for k, v in cnt.items():
                    bk = by_k.setdefault(k, dict(eligible=0, jump=0, duplicate=0, not_stored=0))
                    for key in v:
                        bk[key] += v[key]
                        tot[key] += v[key]
                    if v["eligible"]:
                        recs.add(A.canonical_rec(sh["meta"].get("rec", path)))
        n = tot["eligible"]
        share_j = tot["jump"] / n if n else _NAN
        share_d = tot["duplicate"] / n if n else _NAN
        share = share_j + share_d if n else _NAN
        status = "ok" if n >= min_objects else "insufficient"
        passed = bool(status == "ok" and share < share_max)
        for k, v in by_k.items():
            v["share_jump"] = v["jump"] / v["eligible"] if v["eligible"] else _NAN
            v["share_duplicate"] = v["duplicate"] / v["eligible"] if v["eligible"] else _NAN
        entries[name] = _fix_pass(dict(status=status, est=float(share), lo=_NAN, hi=_NAN, level=_NAN, se=_NAN, df=0,
                                       p=_NAN, pass_=passed, n_objects=int(n), n_recordings=len(recs),
                                       cells=info["cells"],
                                       detail=dict(share_jump=share_j, share_duplicate=share_d, counts=tot,
                                                   by_k={int(k): v for k, v in sorted(by_k.items())},
                                                   fallback=info["fallback"], missing=info["missing"])))
    pass_all = bool(entries) and all(e["status"] == "ok" and e["pass"] for e in entries.values())
    named = [n for n, e in entries.items() if e["pass"]]
    return dict(id=_get(spec, "id", "SEC_PE7"), status="ok" if any(e["status"] == "ok" for e in entries.values())
                else "insufficient", detectors=entries,
                naming=dict(method="none", alpha=_NAN, named=named, p={}), pass_all=pass_all, n_named=len(named),
                wording=dict(boxes="delivered" if pass_all else "candidates"),
                secondary=dict(old_iou_max=old_iou_max, match_iou=match_iou, share_max=share_max), notes=notes,
                **{"pass": pass_all})
