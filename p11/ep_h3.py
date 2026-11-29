"""H3, displacement and not age (PE3; contract 10.10, WP12): at equal size-relative displacement over the lag, neither
the stale frame's along-track pull (lambda) nor its size-normalized localization cost (C_nat / s^2) changes with frame
age.

Bins: registration.h3_bins.<ds> (Phase 0, P0-6): bins of total rho over the lag with lower limit min_rho and the
registered interior edges (bin 0 = [min_rho, edges[0]), the last bin open), the eligible list [[bin, k_short, k_long],
...] and fixed weights w_b = 1 / (1/n_short + 1/n_long). Per eligible bin the statistic compares the longest and the
shortest eligible lag:

    lambda(b, k) = -sum s d / sum d^2 (lag arm; s = par - par_sync), or sum s shift_par / sum shift_par^2 (shift arm,
                   the attribution analysis), and C(b, k) = mean of (par^2 - par_sync^2) / s^2;
    L = sum_b w_b (log q(b, k_long) - log q(b, k_short)) / sum_b w_b,  ratio = exp(L).

L is a function of per-recording sums, so its delete-one-recording jackknife (contract 9.2) gives the 90% interval on
the log scale; p_tost = max of the two one-sided p-values against log 0.8 and log 1.25. A detector passes when both
ratios lie inside [0.8, 1.25]; its p-value is the largest of the four one-sided p-values, and detectors are named by
Holm at 0.05. Size rule: lambda of the smallest and the largest size tercile over the middle one in the eligible bins
(ages pooled inside each bin, same weights) and, on value-path cells, the mean V0 / s^2 = (se_wh - se_sync) / s^2 per
tercile from measure_k0; "relative to object size" is written only when every ratio lies inside the margin.
"""
import math

import numpy as np

from . import analysis as A
from . import stats as S
from .ep_h1 import _fix_pass, _get, detector_table, missing_entry, n_objects, sigma_j
from .schema import ARMS

EPS = 1e-9
_NAN = float("nan")


# ------------------------------------------------------------------------------------------- registered bins
def _weights(h3_bins):
    w = _get(h3_bins, "weights") or {}
    out = {}
    for key in list(w.keys()) if hasattr(w, "keys") else []:
        try:
            out[int(key)] = float(w[key])
        except (TypeError, ValueError):
            continue
    return out


def eligible_list(h3_bins, k1_excluded=False):
    """[(bin, k_short, k_long, w)] from the registered list. When k1_excluded is set and an entry still uses k = 1,
    k_short becomes 2 (the entry is dropped when no shorter lag is left) and a note says so (P0-10)."""
    w = _weights(h3_bins)
    out, notes = [], []
    for e in list(_get(h3_bins, "eligible") or []):
        b, ks, kl = int(e[0]), int(e[1]), int(e[2])
        if k1_excluded and ks == 1:
            notes.append("eligible bin {} used k = 1 although k1_excluded is set: k_short moved to 2".format(b))
            ks = 2
            if ks >= kl:
                notes.append("eligible bin {} dropped (no second lag left)".format(b))
                continue
        out.append((b, ks, kl, float(w.get(b, 1.0))))
    return out, notes


def _bins(rho, edges, min_rho):
    rho = np.asarray(rho, dtype=float)
    b = np.digitize(rho, np.asarray(edges, dtype=float)).astype(np.int64) if len(edges) else np.zeros(len(rho),
                                                                                                         np.int64)
    b[~(rho >= float(min_rho))] = -1
    return b


def _terciles(s, terciles):
    return np.digitize(np.asarray(s, dtype=float), np.asarray(terciles, dtype=float)).astype(np.int64)


def _row_terms(sub, quantity, arm):
    """Per-row numerator and denominator of q and the sign: lambda (lag) q = -sum s d / sum d^2; lambda (shift)
    q = sum s shift_par / sum shift_par^2; cost q = sum ((par^2 - par_sync^2) / s^2) / n."""
    par, par_sync = np.asarray(sub["par"], float), np.asarray(sub["par_sync"], float)
    s = par - par_sync
    if quantity == "lambda":
        if arm == "lag":
            d = np.asarray(sub["d"], float)
            return s * d, d * d, -1.0
        sp = np.asarray(sub["shift_par"], float)
        return s * sp, sp * sp, 1.0
    if quantity == "cost":
        size = np.asarray(sub["s"], float)
        return (par ** 2 - par_sync ** 2) / np.maximum(size, EPS) ** 2, np.ones(len(s)), 1.0
    raise ValueError("quantity must be 'lambda' or 'cost', got {!r}".format(quantity))


def _select_rows(tab, arm, quantity, min_rho, terciles=None, tercile=None):
    code = ARMS[arm]
    m = np.asarray(tab["arm"]).astype(np.int64) == code
    m &= np.asarray(tab["rho"], float) >= float(min_rho)
    need = ["par", "par_sync", "rho", "s"] + (["d"] if (quantity == "lambda" and arm == "lag") else []) + \
        (["shift_par"] if (quantity == "lambda" and arm != "lag") else [])
    for c in need:
        m &= np.isfinite(np.asarray(tab[c], float))
    if terciles is not None and tercile is not None:
        m &= _terciles(tab["s"], terciles) == int(tercile)
    return A.select(tab, m)


def _cell_sums(sub, keys, quantity, arm, edges, min_rho):
    """Per-recording sums of numerator and denominator for each (bin, k) in keys. Returns recs and
    {(bin, k): (num (R,), den (R,), n_rows)}."""
    rec = np.asarray(sub["rec"]).astype(str)
    recs, rcode = np.unique(rec, return_inverse=True)
    num, den, sign = _row_terms(sub, quantity, arm)
    b = _bins(sub["rho"], edges, min_rho)
    k = np.asarray(sub["k"]).astype(np.int64)
    out = {}
    for key in keys:
        bb, kk = key
        if isinstance(kk, tuple):  # (k_lo, k_hi): ages pooled
            m = (b == bb) & (k >= kk[0]) & (k <= kk[1])
        else:
            m = (b == bb) & (k == kk)
        out[key] = (np.bincount(rcode[m], weights=num[m], minlength=len(recs)),
                    np.bincount(rcode[m], weights=den[m], minlength=len(recs)), int(m.sum()))
    return recs, out, sign


def _log_q(num, den, sign):
    with np.errstate(all="ignore"):
        q = sign * num / den
        return np.where(q > 0, np.log(np.where(q > 0, q, 1.0)), np.nan)


def _pooled_log_ratio(pairs, sums, sign, recs_len):
    """L for the full data and for each deletion. pairs: [(key_num, key_den, w)] comparing q(key_num) / q(key_den)."""
    wsum = sum(w for _, _, w in pairs)
    full = 0.0
    loo = np.zeros(recs_len)
    for ka, kb, w in pairs:
        na, da, _ = sums[ka]
        nb, db, _ = sums[kb]
        la = _log_q(np.sum(na), np.sum(da), sign)
        lb = _log_q(np.sum(nb), np.sum(db), sign)
        full = full + w * (float(la) - float(lb))
        loo = loo + w * (_log_q(np.sum(na) - na, np.sum(da) - da, sign) - _log_q(np.sum(nb) - nb, np.sum(db) - db, sign))
    return full / wsum, loo / wsum


def _ratio_result(full, loo, level, margin, n_obj, R, extra):
    iv = S.jackknife_values(full, loo, level=level, log=False)
    lo_m, hi_m = float(margin[0]), float(margin[1])
    ok = iv["status"] == "ok" and np.isfinite(full)
    out = dict(extra, status="ok" if ok else "insufficient", why=iv.get("why", ""), level=float(level),
               n_objects=int(n_obj), n_recordings=int(R), df=int(iv.get("df", 0) or 0),
               log_est=float(full) if np.isfinite(full) else _NAN, log_se=float(iv.get("se", _NAN)),
               est=float(math.exp(full)) if np.isfinite(full) else _NAN,
               lo=float(math.exp(iv["lo"])) if ok else _NAN, hi=float(math.exp(iv["hi"])) if ok else _NAN,
               margin=[lo_m, hi_m])
    out["se"] = out["log_se"]
    if ok:
        out["p_tost"] = float(S.p_tost(full, out["log_se"], out["df"], math.log(lo_m), math.log(hi_m)))
        out["pass"] = bool(out["lo"] >= lo_m and out["hi"] <= hi_m)
    else:
        out["p_tost"], out["pass"] = 1.0, False
    return out


def age_ratio(tab, h3_bins, quantity="lambda", terciles=None, tercile=None, arm="lag", level=0.90, min_rho=0.10,
              margin=(0.8, 1.25), eligible=None, min_objects=20):
    """Pooled age ratio of lambda (quantity "lambda") or of the mean size-normalized cost (quantity "cost") over the
    eligible bins of h3_bins, on the rows of one arm (lag; shift for the attribution analysis) with total rho >= min_rho,
    optionally inside one size tercile (``terciles`` edges, ``tercile`` in 0, 1, 2). Returns est (ratio), lo, hi (90%),
    log_est, log_se, df, per-bin ratios, p_tost and pass (interval inside ``margin``). A non-positive q in the full data
    gives status "insufficient" and p = 1. eligible: [(bin, k_short, k_long, w)] (default: the registered list)."""
    edges = [float(e) for e in (_get(h3_bins, "edges") or [])]
    if eligible is None:
        eligible, _ = eligible_list(h3_bins)
    base = dict(quantity=quantity, arm=arm, tercile=tercile)
    sub = _select_rows(tab, arm, quantity, min_rho, terciles, tercile)
    if not eligible or not len(sub["k"]):
        return _fix_pass(dict(base, status="insufficient", why="no eligible bin or no rows", est=_NAN, lo=_NAN,
                              hi=_NAN, log_est=_NAN, log_se=_NAN, se=_NAN, df=0, p_tost=1.0, pass_=False, per_bin=[],
                              n_objects=0, n_recordings=0, level=float(level)))
    keys = sorted(set([(b, ks) for b, ks, _, _ in eligible] + [(b, kl) for b, _, kl, _ in eligible]))
    recs, sums, sign = _cell_sums(sub, keys, quantity, arm, edges, min_rho)
    per_bin, bad = [], False
    for b, ks, kl, w in eligible:
        ls = float(_log_q(np.sum(sums[(b, ks)][0]), np.sum(sums[(b, ks)][1]), sign))
        ll = float(_log_q(np.sum(sums[(b, kl)][0]), np.sum(sums[(b, kl)][1]), sign))
        bad = bad or not (np.isfinite(ls) and np.isfinite(ll))
        per_bin.append(dict(bin=b, k_short=ks, k_long=kl, w=w, n_short=sums[(b, ks)][2], n_long=sums[(b, kl)][2],
                            q_short=float(math.exp(ls)) if np.isfinite(ls) else _NAN,
                            q_long=float(math.exp(ll)) if np.isfinite(ll) else _NAN,
                            ratio=float(math.exp(ll - ls)) if np.isfinite(ls) and np.isfinite(ll) else _NAN))
    pairs = [((b, kl), (b, ks), w) for b, ks, kl, w in eligible]
    full, loo = _pooled_log_ratio(pairs, sums, sign, len(recs))
    n_obj = n_objects(sub)
    if bad or n_obj < min_objects:
        out = dict(base, status="insufficient", why="non-positive {} in the full data".format(quantity) if bad else
                   "{} objects".format(n_obj), est=_NAN, lo=_NAN, hi=_NAN, log_est=_NAN, log_se=_NAN, se=_NAN, df=0,
                   p_tost=1.0, pass_=False, per_bin=per_bin, n_objects=n_obj, n_recordings=len(recs),
                   level=float(level))
        return _fix_pass(out)
    return _ratio_result(full, loo, level, margin, n_obj, len(recs), dict(base, per_bin=per_bin))


def age_log_ratio_point(tab, h3_bins, quantity="lambda", arm="lag", min_rho=0.10, eligible=None):
    """The pooled log ratio L only (no interval), for SIMEX pseudo-data sets (rebinned with the registered edges)."""
    edges = [float(e) for e in (_get(h3_bins, "edges") or [])]
    if eligible is None:
        eligible, _ = eligible_list(h3_bins)
    sub = _select_rows(tab, arm, quantity, min_rho)
    if not eligible or not len(sub["k"]):
        return _NAN
    keys = sorted(set([(b, ks) for b, ks, _, _ in eligible] + [(b, kl) for b, _, kl, _ in eligible]))
    recs, sums, sign = _cell_sums(sub, keys, quantity, arm, edges, min_rho)
    full, _ = _pooled_log_ratio([((b, kl), (b, ks), w) for b, ks, kl, w in eligible], sums, sign, len(recs))
    return float(full)


# ------------------------------------------------------------------------------------------- size rule
def size_rule(tab, k0, h3_bins, terciles, level=0.90, min_rho=0.10, margin=(0.8, 1.25), eligible=None,
              min_objects=20):
    """Size range rule of PE3: lambda of tercile 0 over tercile 1 and of tercile 2 over tercile 1 in the eligible bins
    (ages k_short..k_long pooled inside each bin, the registered weights) and, when k0 holds withheld rows, the mean
    V0 / s^2 = (se_wh - se_sync) / s^2 of tercile 0 and 2 over tercile 1. Every ratio inside the margin at 90% ->
    holds ("relative to object size"); otherwise the terciles that pass are listed (wording.size_range)."""
    edges = [float(e) for e in (_get(h3_bins, "edges") or [])]
    if eligible is None:
        eligible, _ = eligible_list(h3_bins)
    if terciles is None or not len(list(terciles)):
        return dict(status="insufficient", why="registration.size_terciles not set", holds=False, ratios={},
                    passing_terciles=[1], size_range=None)
    sub = _select_rows(tab, "lag", "lambda", min_rho)
    t = _terciles(sub["s"], terciles)
    ratios = {}
    for tt in (0, 2):
        keys = [(b, (ks, kl)) for b, ks, kl, _ in eligible]
        pieces = {}
        for which in (tt, 1):
            part = A.select(sub, t == which)
            pieces[which] = part
        recs = np.unique(np.asarray(sub["rec"]).astype(str))
        # per-recording sums on a shared recording order, so one deletion removes the recording from both terciles
        sums = {}
        for which, part in pieces.items():
            r_, s_, sign = _cell_sums(part, keys, "lambda", "lag", edges, min_rho)
            pos = {r: i for i, r in enumerate(r_)}
            for key, (nu, de, nn) in s_.items():
                full_nu, full_de = np.zeros(len(recs)), np.zeros(len(recs))
                for i, r in enumerate(recs):
                    if r in pos:
                        full_nu[i], full_de[i] = nu[pos[r]], de[pos[r]]
                sums[(which,) + key] = (full_nu, full_de, nn)
        pairs = [((tt, b, (ks, kl)), (1, b, (ks, kl)), w) for b, ks, kl, w in eligible]
        bad = any(not np.isfinite(float(_log_q(np.sum(sums[p][0]), np.sum(sums[p][1]), -1.0)))
                  for pr in pairs for p in pr[:2])
        n_obj = n_objects(pieces[tt])
        if bad or not pairs or n_obj < min_objects:
            ratios["lambda_t{}_over_t1".format(tt)] = _fix_pass(dict(
                status="insufficient", why="non-positive lambda or few objects", est=_NAN, lo=_NAN, hi=_NAN,
                p_tost=1.0, pass_=False, n_objects=n_obj))
            continue
        full, loo = _pooled_log_ratio(pairs, sums, -1.0, len(recs))
        ratios["lambda_t{}_over_t1".format(tt)] = _ratio_result(full, loo, level, margin, n_obj, len(recs), {})
    if k0 is not None and len(k0.get("s", [])) and "se_wh" in k0:
        x = (np.asarray(k0["se_wh"], float) - np.asarray(k0["se_sync"], float)) / np.maximum(
            np.asarray(k0["s"], float), EPS) ** 2
        fin = np.isfinite(x)
        if fin.sum():
            tk = _terciles(k0["s"], terciles)
            rec = np.asarray(k0["rec"]).astype(str)
            recs = sorted(set(rec[fin].tolist()))
            for tt in (0, 2):
                vals = {}
                for which in (tt, 1):
                    mm = fin & (tk == which)
                    vals["x{}".format(which)] = np.where(mm, x, 0.0)
                    vals["n{}".format(which)] = mm.astype(float)
                sums = S.rec_sums(rec, recs, **vals)
                xa, na, xb, nb = "x{}".format(tt), "n{}".format(tt), "x1", "n1"
                mean_a = np.sum(sums[xa]) / max(np.sum(sums[na]), EPS)
                mean_b = np.sum(sums[xb]) / max(np.sum(sums[nb]), EPS)
                key = "v0_t{}_over_t1".format(tt)
                if not (mean_a > 0 and mean_b > 0) or np.sum(sums[na]) < min_objects:
                    ratios[key] = _fix_pass(dict(status="insufficient", why="mean V0 / s^2 not positive or few "
                                                 "objects", est=_NAN, lo=_NAN, hi=_NAN, p_tost=1.0, pass_=False,
                                                 n_objects=int(np.sum(sums[na]))))
                    continue
                jk = S.jackknife_t(sums, lambda m: np.log((m[xa] / m[na]) / (m[xb] / m[nb])), level=level)
                ratios[key] = _ratio_result(float(jk["est"]), np.asarray(jk.get("theta_loo", []), float), level,
                                            margin, int(np.sum(sums[na])), len(recs), {})
    holds = bool(ratios) and all(r.get("pass") for r in ratios.values())
    passing = [1] + [tt for tt in (0, 2) if all(r.get("pass") for key, r in ratios.items()
                                                if "_t{}_".format(tt) in key)]
    edges_t = [float(e) for e in terciles]
    rng = None
    if not holds:
        lo_t, hi_t = min(passing), max(passing)
        lo_px = 0.0 if lo_t == 0 else edges_t[lo_t - 1]
        hi_px = float("inf") if hi_t == 2 else edges_t[hi_t]
        rng = dict(terciles=sorted(passing), size_px=[lo_px, hi_px])
    return dict(status="ok" if ratios else "insufficient", holds=holds, ratios=ratios,
                passing_terciles=sorted(passing), size_range=rng, terciles=edges_t)


# ------------------------------------------------------------------------------------------- PE3 endpoint
def _entry(lam, cost, p, passed, cells, detail):
    return _fix_pass(dict(status="ok" if (lam["status"] == "ok" and cost["status"] == "ok") else "insufficient",
                          est=float(lam.get("est", _NAN)), lo=float(lam.get("lo", _NAN)), hi=float(lam.get("hi", _NAN)),
                          level=float(lam.get("level", _NAN)), se=float(lam.get("log_se", _NAN)),
                          df=int(lam.get("df", 0) or 0), p=float(p), pass_=bool(passed),
                          n_objects=int(lam.get("n_objects", 0)), n_recordings=int(lam.get("n_recordings", 0)),
                          cells=list(cells), detail=detail))


def run(ctx, spec):
    """PE3 endpoint (contract 9.3): per detector (era_pku_s0, faod_pku_ts_persist, CAFR seeds pooled) the age ratios
    of lambda and of C_nat / s^2; p = max(p_tost_lambda, p_tost_cost) (intersection-union); Holm at spec.alpha (0.05).
    wording.verb: "sets this cost" (row I8; A4 "decides when") when Holm names detectors on both ratios, "sets this
    pull" (A4 "sets the size of this shift") when only the lambda ratio names detectors, None otherwise; the size rule
    per detector; the attribution (shift arm) and, with spec.simex, SIMEX of the pooled log lambda ratio in secondary.
    With registration.h3_demoted the endpoint is computed and its status is "secondary"."""
    reg = ctx["reg"]
    alpha = float(_get(spec, "alpha", 0.05))
    level = float(_get(spec, "level", 0.90))
    margin = tuple(float(x) for x in (_get(reg, "kappa_margin") or (0.8, 1.25)))
    min_rho = float(_get(reg, "min_rho", 0.10))
    min_objects = int(_get(reg, "min_objects", 20))
    demoted = bool(_get(reg, "h3_demoted", False))
    dets = _get(spec, "detectors") or {}
    entries, p_both, p_lam, notes, secondary = {}, {}, {}, [], {}
    for name in dets:
        dspec = dets[name]
        info = detector_table(ctx, dspec, value=False)
        if info["table"] is None:
            entries[name] = _fix_pass(missing_entry(info))
            p_both[name] = p_lam[name] = 1.0
            notes.append("{}: missing ({})".format(name, info["missing"]))
            continue
        tab, ds = info["table"], info["dataset"]
        h3b = _get(_get(reg, "h3_bins") or {}, ds)
        if not h3b:
            entries[name] = _fix_pass(dict(missing_entry(info, "registration.h3_bins.{} not set".format(ds)),
                                           status="insufficient"))
            p_both[name] = p_lam[name] = 1.0
            continue
        k1x = bool(_get(_get(reg, "k1_excluded") or {}, ds, False))
        elig, enotes = eligible_list(h3b, k1x)
        notes += ["{}: {}".format(name, x) for x in enotes]
        kw = dict(level=level, min_rho=min_rho, margin=margin, eligible=elig, min_objects=min_objects)
        lam = age_ratio(tab, h3b, "lambda", **kw)
        cost = age_ratio(tab, h3b, "cost", **kw)
        p = max(lam["p_tost"], cost["p_tost"])
        passed = bool(lam["pass"] and cost["pass"])
        terc = _get(_get(reg, "size_terciles") or {}, ds)
        k0 = None
        if any(bool(_get(_get(_get(ctx, "cells"), c), "value_path", False)) for c in info["cells"]):
            k0info = detector_table(ctx, dspec, value=False, which="k0")
            k0 = k0info["table"]
        size = size_rule(tab, k0, h3b, terc, level=level, min_rho=min_rho, margin=margin, eligible=elig,
                         min_objects=min_objects)
        attribution = None
        if (np.asarray(tab["arm"]).astype(np.int64) == ARMS["shift"]).any():
            attribution = age_ratio(tab, h3b, "lambda", arm="shift", **kw)
        entries[name] = _entry(lam, cost, p, passed, info["cells"],
                               dict(lambda_ratio=lam, cost_ratio=cost, size_rule=size, dataset=ds,
                                    eligible=[list(e) for e in elig], fallback=info["fallback"],
                                    missing=info["missing"], p_lambda=lam["p_tost"], p_cost=cost["p_tost"]))
        p_both[name], p_lam[name] = float(p), float(lam["p_tost"])
        sec = dict(attribution_shift=attribution)
        if _get(spec, "simex"):
            sec["simex"] = _simex(ctx, info, h3b, elig, sigma_j(reg, ds), min_rho, spec)
        secondary[name] = sec
    hb = S.holm(p_both, alpha) if p_both else dict(named=[], p={}, thresholds={})
    hl = S.holm(p_lam, alpha) if p_lam else dict(named=[], p={}, thresholds={})
    if hb["named"]:
        verb, verb_a4 = "sets this cost", "decides when"
    elif hl["named"]:
        verb, verb_a4 = "sets this pull", "sets the size of this shift"
    else:
        verb, verb_a4 = None, None
    present = [n for n in entries if entries[n]["status"] == "ok"]
    sizes = {n: entries[n]["detail"]["size_rule"] for n in present}
    size_holds = bool(present) and all(s.get("holds") for s in sizes.values())
    pass_all = bool(entries) and all(entries[n]["status"] == "ok" and entries[n]["pass"] for n in entries)
    status = "secondary" if demoted else ("ok" if present else "insufficient")
    if demoted:
        notes.append("PE3 demoted by the Phase-0 precision rule (registration.h3_demoted): computed, not confirmatory")
    return _fix_pass(dict(
        id=_get(spec, "id", "PE3"), status=status, detectors=entries,
        naming=dict(method="holm", alpha=alpha, named=list(hb["named"]), p=dict(hb["p"]),
                    thresholds=dict(hb.get("thresholds", {})), named_lambda=list(hl["named"])),
        pass_=bool(hb["named"]) and not demoted, pass_all=pass_all and not demoted, n_named=len(hb["named"]),
        wording=dict(verb=verb, verb_a4=verb_a4, named_both=list(hb["named"]), named_lambda=list(hl["named"]),
                     size="relative to object size" if size_holds else None,
                     size_range={n: sizes[n].get("size_range") for n in sizes if not sizes[n].get("holds")},
                     demoted=demoted),
        secondary=secondary, notes=notes))


def _simex(ctx, info, h3b, elig, sigma_px, min_rho, spec):
    """SIMEX of the pooled log lambda ratio (secondary, E16 (5)): every cell of the detector re-measured on
    pseudo-data sets with extra label jitter, one draw per recording shared by the cells (report.simex_multi), rebinned
    with the registered edges."""
    from . import report  # run-time import: report imports ep_h1, which this module also uses
    load, paths = _get(ctx, "load"), _get(ctx, "paths")
    if load is None or paths is None:
        return dict(status="not_run", why="shards not available")
    groups = {}
    for cell, ks in info["parts"]:
        shards = [load(p) for p in list(_get(paths, cell) or [])]
        if shards:
            groups[cell] = shards
    if not groups:
        return dict(status="not_run", why="shards not available")
    parts = dict(info["parts"])

    def stat(tables):
        tabs = []
        for cell, t in tables.items():
            if t is None:
                continue
            ks = parts.get(cell)
            if ks is not None:
                t = A.select(t, np.isin(np.asarray(t["k"]).astype(np.int64), list(ks)))
            tabs.append(t)
        return age_log_ratio_point(A.concat(tabs), h3b, "lambda", "lag", min_rho, elig) if tabs else _NAN
    res = report.simex_multi(groups, sigma_px, {"log_lambda_ratio": stat},
                             reps=int(_get(spec, "simex_reps", 20)))
    out = res["log_lambda_ratio"]
    out["ratio_naive"] = float(math.exp(out["naive"])) if np.isfinite(out["naive"]) else _NAN
    out["ratio_simex"] = float(math.exp(out["simex"])) if np.isfinite(out["simex"]) else _NAN
    out["sigma_px"] = sigma_px
    return out
