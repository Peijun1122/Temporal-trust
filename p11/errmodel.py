"""Closed-loop error model and the reaction-distance endpoint R1 (contract 10.10, WP18; preregistration section 7, R1;
plan E12).

Bins: total rho over the lag with the edges [0, min_rho] + registration.lambda_bin_edges.<ds> + [inf] (the PE4 bins:
a bin below min_rho, then the Phase-0 quintiles), classes and lags pooled. Rows: lag arm, k >= 1, of the gate C cell
(and, for the sign check, of the CAFR PKU-DAVIS-SOD seeds, seeds pooled as one set of recordings).

scale_lag      lambda_s per bin: slope through the origin of the log-size offset o = (dlogw + dlogh) / 2 of the stale
               frame's output (relative to the synchronous output of the same candidate) on the true log-size change
               g = dlog_s_true (from fitted sizes): lambda_s = -sum o g / sum g^2 (the stale frame shows the older size,
               o = -lambda_s g), delete-one-recording jackknife; rows with |g| < 1e-3 stay (they carry no weight).
error_model    per recording and bin the sums behind every simulation input:
                 lambda(rho)      n_lag, Ssd = sum (par - par_sync) d, Sdd = sum d^2              lambda = -Ssd / Sdd
                 lambda_s         n_og, Sog = sum o g, Sgg = sum g^2                              lambda_s = -Sog / Sgg
                 frame spread     the residual of WP10 (ep_h1) over the object size, r = (par_lfo + lambda d) / s:
                                  n_r, P1 = sum p, P2 = sum p^2, P3 = sum p rho, R1 = sum rho, R2 = sum rho^2 with
                                  p = par_lfo / s, and Na, Nb, Nc = sum a / s^2, b / s^2, c / s^2 for its label-noise
                                  term sigma_j^2 ((1 - lambda)^2 a + 2 lambda (1 - lambda) c + lambda^2 b) / s^2
                 withheld spread  n_w, W1 = sum par_wh / s, W2 = sum (par_wh / s)^2, Ns = sum 1 / s^2 (the label at t
                                  carries sigma_j^2 along track)
                 switching        n_cand (rows with a motion candidate), n_linked, n_switch (the gate C rule takes the
                                  box from the frame-withheld pass: linked and noise-floor-corrected rho_hat >= theta_box,
                                  or unlinked and the age-only value says so), with the rule cross-fitted on the cell's
                                  folds exactly as in C1 (p11.gatec.rule_model) and refitted without each recording for
                                  the deletion replicates (n_switch_loo, fold membership fixed)
                 descriptive      n, Sr, Srr: r = par_lfo + lambda d in pixels at the full-data lambda of the bin (WP10)
               plus the added compute time (ctx["latency"]), the frame interval, the recording list and the bootstrap
               count matrix (stats.plan_counts with registration.bootstrap and seed; display only, the jackknife needs
               none). Written through the guard to <ctx["out"]>/error_model_<cell>.json (and error_model_cafr_pku.json
               for the sign check); scripts/closed_loop.py reads them.
model_from_sums  per-bin inputs from the sums of any set of recordings: lambda, lambda_s, sigma_frame and
               sigma_withheld (size units, label noise removed), p_switch; an empty bin takes the nearest bin with data.
sim_endpoint   R1 from the results of scripts/closed_loop.py (ctx["closed_loop"]), four conditions: (1) lower 95%
               jackknife limit of the mean reduction in reaction distance (always frame minus rule, net of compute
               time) above 0; (2) kerb-stop false triggers of the rule not more frequent than with always frame;
               (3) negative-control difference within +- v x 10 ms at every speed of the control grid; (4) the same
               sign with the CAFR PKU-DAVIS-SOD error model. Runs only after PE4 and C1 pass (after C2).

numpy only.
"""
import hashlib
import json
import math
import os
import time

import numpy as np

from . import guard, stats
from .schema import ARMS

_LAG = ARMS["lag"]
NAN = float("nan")
INF = float("inf")
SCHEMA = "p11.error_model.v1"
SPREAD_SUMS = ("n_r", "P1", "P2", "P3", "R1", "R2", "Na", "Nb", "Nc")
SUM_NAMES = ("n_lag", "Ssd", "Sdd", "n_og", "Sog", "Sgg") + SPREAD_SUMS + ("n_w", "W1", "W2", "Ns", "n_cand", "n_linked",
                                                                          "n_switch", "n", "Sr", "Srr")
MODEL_KEYS = ("lambda", "lambda_s", "sigma_frame", "sigma_withheld", "p_switch")


# --------------------------------------------------------------------------------------------- small helpers
def _get(m, key, default=None):
    if m is None:
        return default
    try:
        return m[key] if key in m else default
    except (KeyError, TypeError):
        return default


def _f(tab, col):
    return np.asarray(tab[col], dtype=np.float64)


def _col(tab, col):
    """A float column, or nan everywhere when the table has none (a v1 table without the new columns)."""
    if col in tab:
        return np.asarray(tab[col], dtype=np.float64)
    return np.full(len(tab["k"]), NAN)


def full_edges(reg, ds=None, inner=None):
    """[0, min_rho] + inner edges above min_rho + [inf] (gateb.rho_bins); inner defaults to
    registration.lambda_bin_edges[ds]."""
    min_rho = float(reg.get("min_rho", 0.10))
    if inner is None:
        lam = reg.get("lambda_bin_edges") or {}
        inner = lam.get(ds) if isinstance(lam, dict) else lam
        if inner is None:
            raise KeyError("registration.lambda_bin_edges has no entry {!r}".format(ds))
    inner = sorted(set(float(e) for e in inner if math.isfinite(float(e)) and float(e) > min_rho))
    return np.asarray([0.0, min_rho] + inner + [INF], dtype=np.float64)


def _norm_edges(edges, reg):
    """Full bin edges from either full edges (0 ... inf) or inner edges."""
    e = [float(x) for x in edges]
    if e and e[0] == 0.0 and math.isinf(e[-1]):
        return np.asarray(e, dtype=np.float64)
    if e and e[0] == 0.0:
        return np.asarray(e + [INF], dtype=np.float64)
    return full_edges(reg, inner=e)


def bin_index(rho, edges):
    """Bin of rho among full edges ([e_b, e_b+1), last bin open); -1 for nan."""
    e = np.asarray(edges, dtype=np.float64)
    rho = np.asarray(rho, dtype=np.float64)
    nb = len(e) - 1
    b = np.clip(np.searchsorted(e, np.where(np.isfinite(rho), rho, 0.0), side="right") - 1, 0, nb - 1)
    return np.where(np.isfinite(rho), b, -1).astype(np.int64)


def _sigma_j(reg, ds):
    v = reg.get("sigma_j")
    if isinstance(v, dict):
        v = v.get(ds)
    try:
        v = float(v)
    except (TypeError, ValueError):
        return 0.0
    return v if math.isfinite(v) and v > 0 else 0.0


def _brief(jk):
    keys = ("est", "lo", "hi", "se", "df", "level", "n_ok", "status", "R", "why")
    return {k: jk[k] for k in keys if k in jk}


def _jsonable(o):
    """Plain JSON values: dict keys as strings, arrays and tuples as lists, non-finite floats as None."""
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return [_jsonable(v) for v in o.tolist()]
    if isinstance(o, (np.floating, float)):
        return float(o) if math.isfinite(float(o)) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def _arr(x):
    """float array from JSON lists (None -> nan)."""
    return np.asarray([[NAN if v is None else v for v in row] for row in x] if (len(x) and isinstance(x[0], list))
                      else [NAN if v is None else v for v in x], dtype=np.float64)


# --------------------------------------------------------------------------------------------- scale lag
def _lag_mask(tab):
    arm = np.asarray(tab["arm"]).astype(np.int64)
    k = np.asarray(tab["k"]).astype(np.int64)
    rho, s = _f(tab, "rho"), _f(tab, "s")
    return (arm == _LAG) & (k >= 1) & np.isfinite(rho) & np.isfinite(s) & (s > 0)


def scale_lag(tab, reg, edges, level=0.95):
    """Scale lag fraction lambda_s per bin of total rho over the lag and pooled over bins (module docstring), with
    delete-one-recording jackknife intervals over the recordings that have rows in the bin. edges: full edges
    (0 ... inf, as full_edges gives them) or the inner edges. Returns {"edges", "bins": [{bin, lo_edge, hi_edge, n,
    n_small_g, n_recordings, est, lo, hi, se, df, level, status}], "pooled", "level"}."""
    e = _norm_edges(edges, reg)
    B = len(e) - 1
    m = _lag_mask(tab)
    for c in ("dlogw", "dlogh", "dlog_s_true"):
        m &= np.isfinite(_col(tab, c))
    rec = np.asarray(tab["rec"]).astype(str)[m]
    o = 0.5 * (_col(tab, "dlogw") + _col(tab, "dlogh"))[m]
    g = _col(tab, "dlog_s_true")[m]
    b = bin_index(_f(tab, "rho")[m], e)
    small = np.abs(g) < 1e-3

    def one(sel):
        recs = sorted(set(rec[sel].tolist()))
        if not recs:
            return {"status": "insufficient", "est": NAN, "lo": NAN, "hi": NAN, "se": NAN, "df": 0, "R": 0,
                    "level": float(level), "n_recordings": 0}
        sums = stats.rec_sums(rec[sel], recs, og=(o * g)[sel], gg=(g * g)[sel])
        jk = stats.jackknife_t(sums, lambda t: -t["og"] / t["gg"], level=level)
        out = _brief(jk)
        out["n_recordings"] = len(recs)
        return out

    bins = []
    for j in range(B):
        sel = b == j
        r = one(sel)
        r.update(bin=j, lo_edge=float(e[j]), hi_edge=float(e[j + 1]) if math.isfinite(e[j + 1]) else None,
                 n=int(sel.sum()), n_small_g=int((sel & small).sum()))
        bins.append(r)
    pooled = one(np.ones(len(g), bool))
    pooled.update(n=int(len(g)), n_small_g=int(small.sum()))
    return {"edges": [float(x) for x in e[:-1]], "last_open": True, "bins": bins, "pooled": pooled,
            "level": float(level)}


# --------------------------------------------------------------------------------------------- per-recording sums
def rec_bin_sums(tab, recs, edges, sigma_px=0.0):
    """(R, B) per-recording, per-bin sums of the lag rows (SUM_NAMES without the switching sums), recordings in the
    order of recs (rows of other recordings left out). Returns (sums, lam_full) with lam_full the full-data lambda
    per bin used by the descriptive n, Sr, Srr."""
    e = np.asarray(edges, dtype=np.float64)
    B = len(e) - 1
    R = len(recs)
    ridx = {r: i for i, r in enumerate(recs)}
    m = _lag_mask(tab)
    rec = np.asarray(tab["rec"]).astype(str)
    rc = np.asarray([ridx.get(r, -1) for r in rec.tolist()], dtype=np.int64)
    m &= rc >= 0
    rho = _f(tab, "rho")
    s = _f(tab, "s")
    b = bin_index(rho, e)
    idx = np.where(m, rc * B + np.clip(b, 0, B - 1), 0)

    def acc(mask, values):
        mk = m & mask
        v = np.broadcast_to(np.asarray(values, dtype=np.float64), mk.shape)
        return np.bincount(idx[mk], weights=v[mk], minlength=R * B).astype(np.float64).reshape(R, B)

    par, sync, d = _col(tab, "par"), _col(tab, "par_sync"), _col(tab, "d")
    m_lam = np.isfinite(par) & np.isfinite(sync) & np.isfinite(d)
    out = {"n_lag": acc(m_lam, 1.0), "Ssd": acc(m_lam, np.nan_to_num((par - sync) * d)),
           "Sdd": acc(m_lam, np.nan_to_num(d * d))}
    o = 0.5 * (_col(tab, "dlogw") + _col(tab, "dlogh"))
    g = _col(tab, "dlog_s_true")
    m_og = np.isfinite(o) & np.isfinite(g)
    out.update(n_og=acc(m_og, 1.0), Sog=acc(m_og, np.nan_to_num(o * g)), Sgg=acc(m_og, np.nan_to_num(g * g)))
    lfo = _col(tab, "par_lfo")
    a, bb, cc = (_col(tab, c) for c in ("a", "b", "c"))
    p = lfo / s
    m_r = np.isfinite(p) & np.isfinite(d)
    if sigma_px > 0:
        m_r &= np.isfinite(a) & np.isfinite(bb) & np.isfinite(cc)
    s2 = s * s
    out.update(n_r=acc(m_r, 1.0), P1=acc(m_r, np.nan_to_num(p)), P2=acc(m_r, np.nan_to_num(p * p)),
               P3=acc(m_r, np.nan_to_num(p * rho)), R1=acc(m_r, np.nan_to_num(rho)), R2=acc(m_r, np.nan_to_num(rho * rho)),
               Na=acc(m_r, np.nan_to_num(a / s2)), Nb=acc(m_r, np.nan_to_num(bb / s2)),
               Nc=acc(m_r, np.nan_to_num(cc / s2)))
    wh = _col(tab, "par_wh")
    q = wh / s
    m_w = np.isfinite(q)
    out.update(n_w=acc(m_w, 1.0), W1=acc(m_w, np.nan_to_num(q)), W2=acc(m_w, np.nan_to_num(q * q)),
               Ns=acc(m_w, np.nan_to_num(1.0 / s2)))
    with np.errstate(all="ignore"):
        lam_full = np.where(out["Sdd"].sum(0) > 0, -out["Ssd"].sum(0) / out["Sdd"].sum(0), NAN)
    lb = lam_full[np.clip(b, 0, B - 1)]
    r_px = lfo + lb * d
    m_px = m_r & np.isfinite(r_px)
    out.update(n=acc(m_px, 1.0), Sr=acc(m_px, np.nan_to_num(r_px)), Srr=acc(m_px, np.nan_to_num(r_px * r_px)))
    return out, lam_full


# --------------------------------------------------------------------------------------------- model from sums
def _fill(v):
    """nan entries take the value of the nearest finite bin (the lower bin on a tie); all nan gives 0."""
    v = np.asarray(v, dtype=np.float64).copy()
    have = np.nonzero(np.isfinite(v))[0]
    if not len(have):
        return np.zeros_like(v)
    for j in np.nonzero(~np.isfinite(v))[0]:
        near = have[np.argmin(np.abs(have - j) * 2 + (have > j))]
        v[j] = v[near]
    return v


def model_from_sums(em, keep=None, n_switch=None, fill=True):
    """Per-bin simulation inputs from the per-recording sums of an error-model dict (the JSON of error_model).

    keep: boolean mask over em["recs"] (None: every recording); n_switch: (R, B) switch counts replacing
    em["sums"]["n_switch"] (deletion replicates). Returns {"edges_full", "lambda", "lambda_s", "sigma_frame",
    "sigma_withheld", "p_switch", "n_lag", "n_og", "n_r", "n_w", "n_cand", "filled"} with float arrays (B,); spreads
    in object sizes, label noise removed (sigma_j of the dataset). With fill, an empty bin takes the nearest bin with
    data and "filled" lists the bins filled per quantity."""
    sums = {k: _arr(v) for k, v in em["sums"].items()}
    R = len(em["recs"])
    w = np.ones(R) if keep is None else np.asarray(keep, dtype=np.float64).reshape(-1)
    tot = {k: w @ v for k, v in sums.items()}
    if n_switch is not None:
        tot["n_switch"] = w @ _arr(n_switch)
    sig2 = float(em.get("sigma_j") or 0.0) ** 2
    with np.errstate(all="ignore"):
        lam = np.where(tot["Sdd"] > 0, -tot["Ssd"] / tot["Sdd"], NAN)
        lam_s = np.where(tot["Sgg"] > 0, -tot["Sog"] / tot["Sgg"], NAN)
        nr = tot["n_r"]
        mean = (tot["P1"] + lam * tot["R1"]) / nr
        m2 = (tot["P2"] + 2.0 * lam * tot["P3"] + lam * lam * tot["R2"]) / nr
        var = (m2 - mean * mean) * nr / (nr - 1.0)
        noise = sig2 * ((1.0 - lam) ** 2 * tot["Na"] + 2.0 * lam * (1.0 - lam) * tot["Nc"] + lam * lam * tot["Nb"]) / nr
        sf = np.where((nr > 1) & np.isfinite(lam), np.sqrt(np.maximum(var - noise, 0.0)), NAN)
        nw = tot["n_w"]
        mw = tot["W1"] / nw
        vw = (tot["W2"] / nw - mw * mw) * nw / (nw - 1.0)
        sw = np.where(nw > 1, np.sqrt(np.maximum(vw - sig2 * tot["Ns"] / nw, 0.0)), NAN)
        p = np.where(tot["n_cand"] > 0, tot["n_switch"] / tot["n_cand"], NAN)
    out = {"lambda": lam, "lambda_s": lam_s, "sigma_frame": sf, "sigma_withheld": sw, "p_switch": p}
    filled = {}
    if fill:
        for key in MODEL_KEYS:
            filled[key] = [int(j) for j in np.nonzero(~np.isfinite(out[key]))[0]]
            out[key] = _fill(out[key])
    e = [float(x) for x in em["edges"]] + [INF]
    out.update(edges_full=np.asarray(e, dtype=np.float64), n_lag=tot["n_lag"], n_og=tot["n_og"], n_r=nr, n_w=nw,
               n_cand=tot["n_cand"], filled=filled)
    return out


def deletion_models(em):
    """{rec: model_from_sums without that recording} (switch counts of the deletion's refit when the JSON has them)."""
    recs = list(em["recs"])
    loo = em.get("n_switch_loo") or {}
    out = {}
    for i, r in enumerate(recs):
        keep = np.ones(len(recs), bool)
        keep[i] = False
        out[r] = model_from_sums(em, keep=keep, n_switch=loo.get(r))
    return out


def load(path):
    """An error-model JSON written by error_model."""
    with open(path, encoding="utf-8") as f:
        em = json.load(f)
    if em.get("schema") != SCHEMA:
        raise ValueError("{}: schema {!r}, expected {!r}".format(path, em.get("schema"), SCHEMA))
    return em


def digest(em):
    """SHA-256 of the data that drive the simulation (recordings, sums, deletion switch counts, edges, sigma_j and
    added compute time)."""
    keys = ("recs", "sums", "n_switch_loo", "edges", "sigma_j", "added_ms")
    text = json.dumps(_jsonable({k: em.get(k) for k in keys}), sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------------------------- the error model
def _cell_list(ctx, cells):
    """Cells with a measured table that are produced (ctx["completed"]); missing ones reported."""
    used, notes = [], []
    tabs = _get(ctx, "tab")
    for c in cells:
        comp = _get(_get(ctx, "completed"), c, True)
        if not comp:
            notes.append("{}: not completed".format(c))
            continue
        try:
            t = tabs[c] if tabs is not None else None
        except KeyError:
            t = None
        if t is None or not len(t.get("k", [])):
            notes.append("{}: no measured table".format(c))
            continue
        used.append(c)
    return used, notes


def _frame_interval_ms(ctx, cells, tab):
    load_fn = _get(ctx, "load")
    for c in cells:
        paths = list(_get(_get(ctx, "paths"), c) or [])
        if not paths or load_fn is None:
            continue
        try:
            v = float(load_fn(paths[0], keys=[])["meta"].get("frame_interval_us", 0) or 0)
        except (OSError, KeyError, ValueError, TypeError):
            continue
        if v > 0:
            return v / 1000.0
    if "dt_ms" in tab and len(tab["k"]):
        r = _f(tab, "dt_ms") / np.maximum(np.asarray(tab["k"], dtype=np.float64), 1.0)
        r = r[np.isfinite(r) & (r > 0)]
        if r.size:
            return float(np.median(r))
    return NAN


def _latency(ctx):
    lat = _get(ctx, "latency")
    add = _get(lat, "added_ms")
    if add is None:
        return None
    med, p95 = _get(add, "median"), _get(add, "p95")
    try:
        med = float(med)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(med):
        return None
    try:
        p95 = float(p95)
    except (TypeError, ValueError):
        p95 = NAN
    return {"median": med, "p95": p95, "source": "ctx latency (scripts/latency_bench.py)",
            "n": _get(lat, "n"), "device": _get(lat, "device")}


def _switch_sums(ctx, spec, cells, rule_cell, recs, edges, per_deletion):
    """(n_cand, n_linked, n_switch (R, B), n_switch_loo {rec: (R, B)} or None, info): the gate C rule (box source)
    applied to the lag rows of the cells, cross-fitted on the folds of the rule cell's policy images as in C1."""
    from . import crossfit, gatec
    reg = ctx["reg"]
    B = len(edges) - 1
    R = len(recs)
    ridx = {r: i for i, r in enumerate(recs)}
    parts = []
    for c in cells:
        rows = gatec.lag_rows(ctx, c, reg, need=())
        if rows is not None and len(rows["k"]):
            parts.append(rows)
    info = {"rule_cell": rule_cell, "notes": []}
    zeros = np.zeros((R, B))
    if not parts:
        info["notes"].append("no lag rows with motion candidates")
        return zeros, zeros, zeros, None, info
    keys = ("rec", "k", "rho", "linked", "rho_hat", "s_hat", "has_cand")
    rows = {k: np.concatenate([np.asarray(p[k]) for p in parts]) for k in keys}
    rows["rec"] = rows["rec"].astype(str)
    info["rows_without_candidate"] = int(sum(int(p["n_without_candidate"]) for p in parts))
    rc = np.asarray([ridx.get(r, -1) for r in rows["rec"].tolist()], dtype=np.int64)
    b = bin_index(rows["rho"], edges)
    ok = rows["has_cand"] & (rc >= 0) & (b >= 0)
    flat = np.where(ok, rc * B + b, 0)
    n_cand = np.bincount(flat[ok], minlength=R * B).astype(np.float64).reshape(R, B)
    lk = ok & rows["linked"]
    n_linked = np.bincount(flat[lk], minlength=R * B).astype(np.float64).reshape(R, B)
    kk = np.asarray(rows["k"]).astype(np.int64)
    ks = tuple(sorted(set(kk[ok].tolist()))) or (1,)
    fixed = _get(spec, "thresholds")
    if fixed is not None:
        model = gatec.fixed_model(fixed, ks)
        rec_all = list(recs)
        fm = crossfit.fold_map(rec_all)

        def fit(train):
            return model
        info["rule"] = "fixed by the spec"
    else:
        from . import gateb
        imgs = gateb.cell_images(ctx, rule_cell, ks)
        rec_all = imgs.recs()
        fm = crossfit.fold_map(rec_all)
        rspec = {"ks": list(ks), "criteria": _get(spec, "rule_criteria") or {}}

        def fit(train):
            return gatec.rule_model(ctx, rule_cell, train, rspec, INF, imgs=imgs, folds=fm)
        info["rule"] = "gatec.rule_model on {} (ks {}), cross-fitted on {} folds".format(rule_cell, list(ks),
                                                                                      len(set(fm.values())))
    by = {}
    for i in np.nonzero(ok)[0]:
        by.setdefault(rows["rec"][i], []).append(i)
    by = {r: np.asarray(v, dtype=np.int64) for r, v in by.items()}
    stray = sorted(set(by) - set(rec_all))
    if stray:
        info["notes"].append("rows of recordings outside the rule's folds never switch: {}".format(stray[:5]))

    def apply(model, r):
        cnt = np.zeros(B)
        idx = by.get(r)
        if idx is None:
            return cnt
        for k in sorted(set(kk[idx].tolist())):
            sel = idx[kk[idx] == k]
            _, box_w = gatec.rule_sources(rows["rho_hat"][sel], rows["s_hat"][sel], k, model)
            np.add.at(cnt, b[sel][box_w], 1.0)
        return cnt

    def counts(res):
        out = np.zeros((R, B))
        for r, v in res["by_rec"].items():
            if r in ridx:
                out[ridx[r]] = v
        return out

    full = crossfit.crossfit(rec_all, fit, apply, folds=fm)
    n_switch = counts(full)
    loo = None
    if per_deletion:
        loo = {}
        for d in recs:
            res = crossfit.crossfit(rec_all, fit, apply, exclude={d}, folds=fm)
            loo[d] = counts(res)
    info["folds"] = {r: int(f) for r, f in fm.items()}
    return n_cand, n_linked, n_switch, loo, info


def build_model(ctx, spec, cells, rule_cell, name, role, per_deletion=True, level=0.95):
    """One error-model dict (the JSON content) from the lag rows of the cells (recordings pooled over cells)."""
    from . import analysis as _A
    reg = ctx["reg"]
    ds = _get(_get(_get(ctx, "cells"), cells[0]), "dataset")
    edges = full_edges(reg, ds)
    tab = _A.concat([ctx["tab"][c] for c in cells])
    m = _lag_mask(tab)
    recs = sorted(set(np.asarray(tab["rec"]).astype(str)[m].tolist()))  # measured tables carry canonical names
    sigma = _sigma_j(reg, ds)
    sums, lam_full = rec_bin_sums(tab, recs, edges, sigma)
    n_cand, n_linked, n_switch, loo, info = _switch_sums(ctx, spec, cells, rule_cell, recs, edges, per_deletion)
    sums.update(n_cand=n_cand, n_linked=n_linked, n_switch=n_switch)
    B = int(_get(reg, "bootstrap", 2000) or 2000)
    seed = int(_get(reg, "seed", 20261124) or 20261124)
    plan = stats.resample_plan(recs, B=B, seed=seed)
    em = {"schema": SCHEMA, "role": role, "name": name, "cell": cells[0] if role == "gate_c" else name,
          "cells": list(cells), "rule_cell": rule_cell, "dataset": ds,
          "edges": [float(x) for x in edges[:-1]], "last_open": True, "bins": int(len(edges) - 1),
          "recs": recs, "sums": {k: sums[k] for k in SUM_NAMES},
          "n_switch_loo": loo, "sigma_j": sigma, "lambda_full_px": lam_full,
          "rule": info, "added_ms": _latency(ctx), "frame_interval_ms": _frame_interval_ms(ctx, cells, tab),
          "bootstrap": {"B": B, "seed": seed, "recs": [str(r) for r in plan[0]],
                        "counts": stats.plan_counts(plan).astype(np.int64)},
          "level": float(level), "created": time.strftime("%Y-%m-%d %H:%M:%S"),
          "units": {"lambda": "fraction of the image displacement since capture", "lambda_s": "fraction of the log-size "
                    "change", "sigma": "object sizes (sqrt(w h)), along track, label noise removed",
                    "added_ms": "ms at batch 1"}}
    em = _jsonable(em)
    mdl = model_from_sums(em)
    em["model"] = _jsonable({k: v for k, v in mdl.items() if k != "edges_full"})
    em["scale_lag"] = _jsonable(scale_lag(tab, reg, edges, level))
    em["digest"] = digest(em)
    return em


def _rule_summary(ctx, cell):
    """theta_box and theta_cls of C1 when C1 ran on this cell, for the record (switching uses the fold rules)."""
    c1 = _get(_get(ctx, "results"), "C1") or {}
    th = _get(c1, "thresholds") or {}
    if _get(c1, "cell") == cell and th:
        return {"theta_box": th.get("theta_box"), "theta_cls": th.get("theta_cls"), "source": "C1"}
    return {"source": "fold rules of p11.gatec (C1 did not run on this cell)"}


def _write(ctx, em, notes):
    out_dir = _get(ctx, "out")
    if not out_dir:
        notes.append("no output folder in the context: {} not written".format(em["name"]))
        return None
    path = os.path.join(out_dir, "error_model_{}.json".format(em["name"]))
    try:
        guard.atomic_write_text(path, json.dumps(em))
    except guard.GuardError as e:
        notes.append(str(e))
        return None
    return path


def _compact(em):
    return {"name": em["name"], "cells": em["cells"], "dataset": em["dataset"], "edges": em["edges"],
            "recs": em["recs"], "model": em["model"], "scale_lag": em["scale_lag"], "added_ms": em["added_ms"],
            "frame_interval_ms": em["frame_interval_ms"], "sigma_j": em["sigma_j"], "digest": em["digest"],
            "rule": {k: v for k, v in (em.get("rule") or {}).items() if k != "folds"}}


def error_model(ctx, spec):
    """EM (no criterion): writes error_model_<gate C cell>.json and, for spec["check_cells"], error_model_<check
    name>.json (default cafr_pku) to ctx["out"] through the guard; returns a contract 9.3 style dict with the compact
    models and the file paths. The gate C cell is the one C1 used (ctx["results"]["C1"]["cell"]) when C1 ran,
    else spec["cell"]. spec["thresholds"] freezes the rule (self-tests only)."""
    level = float(_get(spec, "level", 0.95))
    notes = []
    c1 = _get(_get(ctx, "results"), "C1") or {}
    cell = _get(c1, "cell") or _get(spec, "cell") or "cafr_dsecdet_ft"
    base = {"id": "EM", "detectors": {}, "naming": {"method": "none", "alpha": None, "named": [], "p": {}},
            "pass": False, "pass_all": False, "n_named": 0, "wording": {}, "secondary": {}}
    used, cnotes = _cell_list(ctx, [cell])
    notes += cnotes
    if not used:
        return dict(base, status="not_run", notes=notes + ["no error model: the gate C cell has no table"], files={})
    if _latency(ctx) is None:
        notes.append("no latency measurement: the simulation needs added_ms (scripts/latency_bench.py)")
    files, models = {}, {}
    main = build_model(ctx, spec, [cell], cell, cell, "gate_c", per_deletion=True, level=level)
    main["rule"]["thresholds"] = _jsonable(_rule_summary(ctx, cell))
    files[cell] = _write(ctx, main, notes)
    models["gate_c"] = _compact(main)
    check = list(_get(spec, "check_cells") or [])
    if check:
        cu, cn = _cell_list(ctx, check)
        notes += cn
        if cu:
            name = _get(spec, "check_name") or "cafr_pku"
            rule_cell = _get(spec, "check_rule_cell") or cu[0]
            em = build_model(ctx, spec, cu, rule_cell, name, "check", per_deletion=False, level=level)
            em["rule"]["thresholds"] = _jsonable(_rule_summary(ctx, rule_cell))
            files[name] = _write(ctx, em, notes)
            models["check"] = _compact(em)
        else:
            notes.append("no CAFR PKU-DAVIS-SOD cell: the sign check of R1 has no error model")
    return dict(base, status="ok", cell=cell, files=files, models=models, notes=notes)


# --------------------------------------------------------------------------------------------- R1
def _requires_failed(ctx, spec):
    req = _get(spec, "requires")
    req = ["PE4", "C1"] if req is None else list(req)
    res = _get(ctx, "results") or {}
    return [r for r in req if not (r in res and bool(_get(res[r], "pass", False)))]


def _num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return NAN
    return v


def sim_endpoint(ctx, spec):
    """R1 endpoint (contract 9.3) from ctx["closed_loop"] (the closed_loop.json of scripts/closed_loop.py)."""
    level = float(_get(spec, "level", 0.95))
    alpha = _num(_get(spec, "alpha", 0.025))
    base = {"id": "R1", "detectors": {}, "naming": {"method": "none", "alpha": alpha, "named": [], "p": {}},
            "pass": False, "pass_all": False, "n_named": 0, "wording": {}, "secondary": {}}
    failed = _requires_failed(ctx, spec)
    if failed:
        return dict(base, status="skipped_by_sequence",
                    notes=["requires {} to pass (fixed testing sequence)".format(", ".join(failed))])
    notes = []
    res = _get(ctx, "results") or {}
    if "C2" in res and not bool(_get(res["C2"], "pass", False)):
        notes.append("C2 did not pass: R1 is still tested (it needs PE4 and C1)")
    cl = _get(ctx, "closed_loop")
    if not cl:
        return dict(base, status="not_run", notes=notes + [
            "no closed-loop results: run STAGE=simulate on the error model of this analysis, then analyse again "
            "with --closed-loop"])
    em_res = _get(res, "EM") or {}
    want = _get(_get(_get(em_res, "models") or {}, "gate_c") or {}, "digest")
    got = _get(_get(cl, "model") or {}, "digest")
    stale = bool(want and got and want != got)
    if stale:
        notes.append("the closed-loop results were made from another error model (digest {} != {}): rerun "
                     "STAGE=simulate".format(str(got)[:12], str(want)[:12]))
    prim = _get(cl, "primary") or {}
    theta_loo = [_num(x) for x in (_get(prim, "theta_loo") or [])]
    est = _num(_get(prim, "est"))
    jk = stats.jackknife_values(est, np.asarray(theta_loo, dtype=np.float64), level=level)
    ok_jk = jk.get("status") == "ok"
    lo = _num(jk.get("lo"))
    c1_ok = ok_jk and math.isfinite(lo) and lo > 0
    kerb = _get(cl, "kerb") or {}
    rf, rr = _num(_get(kerb, "false_trigger_rate_frame")), _num(_get(kerb, "false_trigger_rate_rule"))
    c2_ok = math.isfinite(rf) and math.isfinite(rr) and rr <= rf
    ctrl = _get(_get(cl, "control") or {}, "by_speed") or {}
    per_speed = {}
    for v, d in ctrl.items():
        diff, band = _num(_get(d, "diff_gross_m")), _num(_get(d, "band_m"))
        per_speed[str(v)] = {"diff_gross_m": diff, "band_m": band, "diff_net_m": _num(_get(d, "diff_net_m")),
                             "scale_cost_m": _num(_get(d, "scale_cost_m")),
                             "within": bool(math.isfinite(diff) and math.isfinite(band) and abs(diff) <= band)}
    c3_ok = bool(per_speed) and all(x["within"] for x in per_speed.values())
    sc = _get(cl, "sign_check") or {}
    est_c = _num(_get(sc, "est"))
    c4_ok = bool(math.isfinite(est) and math.isfinite(est_c) and est != 0 and np.sign(est_c) == np.sign(est))
    if not sc:
        notes.append("no CAFR PKU-DAVIS-SOD error model in the simulation: condition 4 fails")
    conds = {"lower_limit_above_0": c1_ok, "kerb_false_triggers_not_above_frame": c2_ok,
             "negative_control_within_band": c3_ok, "same_sign_with_cafr_pku": c4_ok}
    passed = all(conds.values()) and not stale
    p = stats.p_greater(est, jk.get("se"), jk.get("df"), 0.0) if (ok_jk and not stale) else 1.0
    cell = _get(_get(cl, "model") or {}, "cell") or _get(spec, "cell")
    n_runs = _num(_get(prim, "n_runs"))
    det = {"status": "ok" if ok_jk else "insufficient", "est": est, "lo": jk.get("lo"), "hi": jk.get("hi"),
           "level": level, "se": jk.get("se"), "df": jk.get("df"), "p": float(p), "pass": bool(passed),
           "n_objects": int(n_runs) if math.isfinite(n_runs) else 0, "n_recordings": len(theta_loo),
           "cells": [cell] if cell else [],
           "detail": {"conditions": conds, "kerb": {"false_trigger_rate_frame": rf, "false_trigger_rate_rule": rr,
                                                    "n_runs": _get(kerb, "n_runs")},
                      "control_by_speed": per_speed, "sign_check": {"est": est_c, "est_main": est},
                      "units": "metres of reaction distance, always frame minus rule, net of compute time",
                      "misses": {"frame": _get(prim, "misses_frame"), "rule": _get(prim, "misses_rule")},
                      "secondary_interval": _get(cl, "secondary"), "stale_model": stale}}
    named = ["gate_c"] if passed else []
    out = dict(base, status="ok", detectors={"gate_c": det}, notes=notes,
               naming={"method": "none", "alpha": alpha, "named": named, "p": {"gate_c": det["p"]}},
               wording={"reaction_distance": "write" if passed else "fallback", "reduction_m": est,
                        "conditions": conds})
    out.update({"pass": bool(passed), "pass_all": bool(passed), "n_named": len(named)})
    return out
