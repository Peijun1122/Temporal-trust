"""Gate C: C1 (transfer of the per-output rule to the DSEC dataset) and C2 (lag cut net of compute time).

Contract 10.10 (WP17); preregistration section 7, C1 and C2; plan E11 and its supplement.

C1. Cell: the CAFR DSEC-Det fine-tune (cafr_dsecdet_ft) on the 13 DSEC-Det test recordings, ages of one to three
intervals pooled; when it failed acceptance or is missing, the ERA-Det DSEC dropout fine-tune (era_dsec_hr_ft) if that
passed its own acceptance; with neither, C1 is "ok" with pass False (contract 7.7). Policies act per anchor on the
stored frame-used and frame-withheld passes (p11.gateb policy images) and are followed by the host's own threshold and
NMS. The thresholded per-output rule:

  class    from the frame-withheld pass when the anchor's rho_hat >= theta_cls, else from the frame-used pass;
  box      (and YOLOX objectness) from the frame-withheld pass when the anchor's rho_hat, with its noise floor removed,
           is >= theta_box, else from the frame-used pass;
  unlinked anchors (no withheld detection of their track k frames earlier) take the per-output value of their age bin
           (n_rho + k - 1), fitted on the training folds with gateb.fit as in PE4: the age-only rule.

theta_cls (class_threshold) is frozen from CAFR PKU-DAVIS-SOD seed 0: per_output is fitted with gateb.fit (PE4 bins,
ages 1 to 4, host rule) separately on each single fold f = 1, 2, 3, 4 (the training folds when fold 0 is held out);
theta_cls is the lower edge of the lowest rho_hat bin (rho bins only, not age bins) whose class source is the
frame-withheld pass in at least three of the four fits, +inf when no bin qualifies (the class then always comes from the
frame-used pass). It is fitted on rho_hat and compared with the raw rho_hat.

theta_box (box_threshold) is PE6 route (i) on the gate C cell itself: lambda0 from shift rows with |shift_par| <= 0.2 s
(cross-fitted on the cell's folds), the predicted curve y = (par_wh^2 - (par_sync - lambda0 d)^2) / s^2 over lag rows of
moving objects in the registered PE6 bins, decreasing isotonic fit and first crossing (ep_pe6.curves). Only the
synchronous, frame-withheld and translated-frame outputs enter. theta_box is a predicted threshold in true units, so the
anchor's rho_hat enters with its noise floor removed (preregistration section 6: the mean rho_hat^2 of objects with
label rho < 0.05 per size bin of s_hat, from the training folds; motion.corrected_rho). No crossing gives +inf (the box
always comes from the frame-used pass); a crossing below the first bin keeps the first bin's rho.

Every outcome-based quantity of the rule (theta_box with its lambda0, the noise floor, the age-only values) and of the
comparators is fitted on four folds and applied to the fifth, and refitted within every jackknife deletion with fold
membership held fixed (crossfit, contract 9.1). theta_cls comes from another dataset and stays frozen.

Comparators: the best shared weighting and the fixed split, cross-fitted on the DSEC folds. Statistics in points:
fast-stratum AP75 (ages pooled) of the rule minus each comparator, and overall mAP of the rule minus always frame. Pass:
the lower limits of the two-sided 95% jackknife intervals (one-sided 97.5%, df = R - 1 = 12) of both fast differences
lie above 0 and the overall difference has a lower 95% limit >= -0.3. p = max of the three one-sided p-values. C1 runs
only after PE4 passes. Secondary: every threshold frozen from PKU-DAVIS-SOD (theta_box from PE6 route (i) of
cafr_pku_s0), the displacement rule against the age-only rule, and the thresholded rule against the per-output rule
fitted on the DSEC folds.

C2. Runs only after C1 passes, on the gate C cell C1 used. Rows: lag arm at k = 1, fast stratum, with a motion
candidate. lat_frame = -(par - par_sync) / speed; par_rule = par_wh where the cross-fitted rule of C1 takes the box from
the frame-withheld pass, else par; lat_rule = -(par_rule - par_sync) / speed. Gross cut = mean(lat_frame - lat_rule)
with a refit jackknife; net cut = gross - the median added compute time at batch 1 (ctx["latency"]["added_ms"]
["median"], scripts/latency_bench.py). Pass: lower 95% limit of the net cut >= registration.c2_min_ms (10 ms). The
gross cut, the 95th-percentile variant and, secondary, FAOD's gross cut on PKU-DAVIS-SOD (its PE4 per-output rule,
no FAOD timing exists) are reported.

numpy only.
"""
import math

import numpy as np

from . import analysis as _A
from . import crossfit, ep_pe6, gateb, motion, stats
from .schema import ARMS

_LAG = ARMS["lag"]
INF = float("inf")
NAN = float("nan")
CLASS_FOLDS = (1, 2, 3, 4)
MIN_VOTES = 3
C1_TERMS = {
    "vs_shared": [(1.0, "rule", "fast", "AP75"), (-1.0, "shared", "fast", "AP75")],
    "vs_fixed_split": [(1.0, "rule", "fast", "AP75"), (-1.0, "fixed_split", "fast", "AP75")],
    "overall": [(1.0, "rule", "overall", "mAP"), (-1.0, "always_frame", "overall", "mAP")],
}
PKU_TERMS = {
    "pku_vs_shared": [(1.0, "rule_pku", "fast", "AP75"), (-1.0, "shared", "fast", "AP75")],
    "pku_vs_fixed_split": [(1.0, "rule_pku", "fast", "AP75"), (-1.0, "fixed_split", "fast", "AP75")],
    "pku_overall": [(1.0, "rule_pku", "overall", "mAP"), (-1.0, "always_frame", "overall", "mAP")],
}
OTHER_TERMS = {
    "displacement_vs_age": [(1.0, "rule", "fast", "AP75"), (-1.0, "age_only", "fast", "AP75")],
    "rule_vs_fitted_per_output": [(1.0, "rule", "fast", "AP75"), (-1.0, "per_output", "fast", "AP75")],
}
MOTION_KEYS = ("lab_us", "lab_frame_idx", "lab_frame_us", "det_t_idx", "det_arm", "det_k", "det_score", "det_frames",
               "det_box", "det_cls", "arm", "k", "t_idx", "obj", "box")
_CORE_MEMO = {}
_FLOOR_MEMO = {}


# --------------------------------------------------------------------------------------------- context helpers
def _get(m, key, default=None):
    """m[key] for plain and lazy mappings (only `in` and item access); default when absent."""
    if m is None:
        return default
    try:
        return m[key] if key in m else default
    except (KeyError, TypeError):
        return default


def _reg_value(spec, reg, name, default):
    """spec["criteria"][name] names a registration key or holds a number; without it, registration[name]; else
    default."""
    crit = dict(_get(spec, "criteria") or {})
    v = crit.get(name, name)
    if isinstance(v, str):
        return reg[v] if (v in reg and reg[v] is not None) else default
    return v if v is not None else default


def _dataset(ctx, cell):
    return _get(_get(_get(ctx, "cells"), cell), "dataset")


def _table(ctx, cell, which="tab"):
    """ctx[which][cell], or None when the (lazy) mapping has no such cell."""
    tabs = _get(ctx, which)
    if tabs is None:
        return None
    try:
        return tabs[cell]
    except KeyError:
        return None


def _ks(spec, default=(1, 2, 3)):
    ks = _get(spec, "ks")
    return tuple(sorted(set(int(k) for k in (ks if ks else default))))


def _requires_failed(ctx, spec, default):
    """Endpoints of spec["requires"] (default list when the key is absent) that have not passed."""
    req = _get(spec, "requires")
    req = list(default) if req is None else list(req)
    res = _get(ctx, "results") or {}
    return [r for r in req if not (r in res and bool(_get(res[r], "pass", False)))]


def _num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return NAN
    return v


def _result(eid, status, spec, passed=False, detectors=None, notes=None, **extra):
    """Endpoint result dictionary of contract 9.3 (one detector entry, naming "none")."""
    dets = detectors or {}
    named = [d for d, v in dets.items() if v.get("pass")]
    out = {"id": eid, "status": status, "detectors": dets,
           "naming": {"method": "none", "alpha": _num(_get(spec, "alpha", 0.025)), "named": named,
                      "p": {d: v.get("p", 1.0) for d, v in dets.items()}},
           "pass": bool(passed), "pass_all": bool(passed), "n_named": len(named), "wording": {}, "secondary": {},
           "notes": list(notes or [])}
    out.update(extra)
    return out


def _skipped(eid, spec, failed):
    return _result(eid, "skipped_by_sequence", spec,
                   notes=["requires {} to pass (fixed testing sequence)".format(", ".join(failed))])


def _brief(jk):
    keys = ("est", "lo", "hi", "se", "df", "level", "n_ok", "status", "R", "why")
    return {k: jk[k] for k in keys if k in jk}


def _shift_interval(jk, delta):
    """A jackknife dict moved by delta (est, lo, hi; se and df unchanged)."""
    out = _brief(jk)
    for key in ("est", "lo", "hi"):
        if key in out:
            out[key] = _num(out[key]) + float(delta)
    return out


def clear_cache():
    """Drop the memoized rule fits and noise-floor sums (gateb.clear_cache drops the image builds)."""
    _CORE_MEMO.clear()
    _FLOOR_MEMO.clear()


# --------------------------------------------------------------------------------------------- class threshold
def _param(params, b):
    v = params.get(b) if isinstance(params, dict) else None
    if v is None and isinstance(params, dict):
        v = params.get(str(b))
    return v


def votes_threshold(fits, edges, n_rho, min_votes=MIN_VOTES):
    """theta_cls from single-fold per_output fits ({bin: (cls_src, box_src)}, keys int or str): the lower edge of the
    lowest rho_hat bin b in 0..n_rho-1 whose class source is "w" in at least min_votes fits; +inf when no bin
    qualifies. Returns (theta, bin or None, votes per rho bin)."""
    votes = []
    for b in range(int(n_rho)):
        n = 0
        for p in fits:
            v = _param(p, b)
            if v is not None and str(v[0]) == "w":
                n += 1
        votes.append(n)
    for b, n in enumerate(votes):
        if n >= int(min_votes):
            return float(edges[b]), b, votes
    return INF, None, votes


def class_threshold(ctx, spec):
    """Frozen class threshold of the per-output rule (preregistration C1; contract open question 6).

    Cell: spec["class_threshold_cell"], else spec["cell"] (cafr_pku_s0). Images of the cell at ages
    spec["class_threshold_ks"] (default 1..4, the PE4 build), folds crossfit.fold_map of its recordings (as in PE4);
    gateb.fit of per_output on each single fold of CLASS_FOLDS (1..4: the training folds when fold 0 is held out).
    Returns {"theta", "bin", "votes", "fits" {fold: {bin: [cls, box]}}, "edges", "cell", "n_recordings", "status",
    "notes"}; a missing cell gives theta +inf (the class always from the frame-used pass) and status "missing"."""
    cell = _get(spec, "class_threshold_cell") or _get(spec, "cell") or "cafr_pku_s0"
    ks = tuple(sorted(set(int(k) for k in (_get(spec, "class_threshold_ks") or (1, 2, 3, 4)))))
    folds_used = tuple(int(f) for f in (_get(spec, "class_threshold_folds") or CLASS_FOLDS))
    min_votes = int(_get(spec, "class_threshold_votes") or MIN_VOTES)
    out = {"cell": cell, "ks": list(ks), "folds_used": list(folds_used), "min_votes": min_votes, "theta": INF,
           "bin": None, "votes": [], "fits": {}, "edges": [], "n_recordings": 0, "status": "ok", "notes": []}
    usable, notes = gateb.usable_cells(ctx, [cell])
    if not usable:
        out.update(status="missing", notes=notes + ["class threshold not frozen: +inf, the class always comes from "
                                                    "the frame-used pass"])
        return out
    imgs = gateb.cell_images(ctx, cell, ks)
    recs = imgs.recs()
    if not len(imgs) or not recs:
        out.update(status="missing", notes=["{}: no anchor images; class threshold +inf".format(cell)])
        return out
    fm = crossfit.fold_map(recs)
    fits = []
    for f in folds_used:
        train = tuple(r for r in recs if fm[r] == f)
        if not train:
            out["notes"].append("fold {} holds no recording".format(f))
            continue
        p = gateb.fit(imgs, train, "per_output", imgs.rule, imgs.n_bins, imgs.ks)
        fits.append(p)
        out["fits"][str(f)] = {str(b): list(v) for b, v in sorted(p.items())}
    if len(fits) < len(folds_used):
        out["notes"].append("{} of {} single-fold fits; the rule still needs {} votes".format(
            len(fits), len(folds_used), min_votes))
    theta, b, votes = votes_threshold(fits, imgs.edges, imgs.n_rho, min_votes)
    out.update(theta=float(theta), bin=b, votes=votes, edges=[float(e) for e in imgs.edges],
               n_recordings=len(recs), folds={r: int(fm[r]) for r in recs})
    return out


# --------------------------------------------------------------------------------------------- box threshold
def _pe6_edges(reg, ds, spec=None):
    key = _get(_get(spec, "criteria") or {}, "bins") or "pe6_bin_edges"
    e = reg.get(key) if isinstance(key, str) else key
    if e is None:
        e = reg.get("pe6_bin_edges")
    if isinstance(e, dict):
        e = e.get(ds)
    if e is None:
        return None
    return [float(x) for x in e]


def box_threshold_fit(tab, train, edges, reg, folds=None):
    """theta_box of PE6 route (i) on the rows of the training recordings. lambda0 is cross-fitted within them by the
    fold membership given (ep_pe6.lambda0_by_rec; a recording takes the slope of the training recordings outside its
    fold), the curves come from ep_pe6.curves(route "i"). Returns (theta, flag, detail): flag "ok" or "below_range"
    (theta = rho*_pred), "none" (no crossing: +inf), "no_rows" (no usable row: +inf)."""
    train = sorted(set(str(r) for r in train))
    min_rho = float(reg.get("min_rho", 0.10))
    max_shift = float(reg.get("pe6_lambda0_max_shift", 0.2))
    if not train or tab is None or not len(tab.get("k", [])):
        return INF, "no_rows", {"n_objects": 0}
    fm = None
    if folds is not None:
        fm = {r: int(folds[r]) for r in train if r in folds}
        train = sorted(fm)
    lam = ep_pe6.lambda0_by_rec(tab, train, max_shift, min_rho, folds=fm)
    sub = _A.select(tab, np.isin(np.asarray(tab["rec"]).astype(str), train))
    cv = ep_pe6.curves(sub, edges, lam, "i", min_rho)
    yp = np.asarray(cv["y_pred"], dtype=np.float64)
    rp, flag = float(cv["rho_pred"]), str(cv["flag_pred"])
    lam_v = np.asarray(list(lam.values()), dtype=np.float64)
    detail = {"n_objects": int(cv["n_objects"]), "n_recordings": int(cv["n_recordings"]), "rho_pred": rp,
              "flag_pred": flag, "x": cv["x"], "y_pred": cv["y_pred"], "fit_pred": cv["fit_pred"],
              "lambda0_mean": float(np.nanmean(lam_v)) if np.isfinite(lam_v).any() else NAN}
    if not np.isfinite(yp).any() or not math.isfinite(rp):
        return INF, "no_rows", detail
    if flag == "none":
        return INF, "none", detail
    return rp, flag, detail


def box_threshold(ctx, spec):
    """Full-data theta_box of spec["cell"] (PE6 route (i), lambda0 cross-fitted on the cell's folds; folds from
    spec["folds"], else crossfit.fold_map of the table's recordings) and the per-fold values fitted without each fold.
    With spec["cell"] = cafr_pku_s0 it gives the PKU-DAVIS-SOD threshold of the secondary analysis. Returns {"theta",
    "flag", "by_fold", "flag_by_fold", "detail", "cell", "dataset", "status", "notes"}."""
    reg = ctx["reg"]
    cell = _get(spec, "cell")
    ds = _dataset(ctx, cell)
    out = {"cell": cell, "dataset": ds, "theta": INF, "flag": "no_rows", "by_fold": {}, "flag_by_fold": {},
           "detail": {}, "status": "ok", "notes": []}
    edges = _pe6_edges(reg, ds, spec)
    tab = _table(ctx, cell)
    if edges is None:
        out.update(status="insufficient", notes=["no registered pe6_bin_edges for dataset {}: theta_box +inf".format(
            ds)])
        return out
    if tab is None or not len(tab.get("k", [])):
        out.update(status="missing", notes=["{}: no measured table: theta_box +inf".format(cell)])
        return out
    recs = sorted(set(np.asarray(tab["rec"]).astype(str).tolist()))
    fm = dict(_get(spec, "folds") or {}) or crossfit.fold_map(recs)
    recs = [r for r in recs if r in fm]
    theta, flag, detail = box_threshold_fit(tab, recs, edges, reg, fm)
    out.update(theta=float(theta), flag=flag, detail=detail, edges=edges)
    for f in sorted(set(int(fm[r]) for r in recs)):
        tr = [r for r in recs if int(fm[r]) != f]
        th, fl, _ = box_threshold_fit(tab, tr, edges, reg, fm)
        out["by_fold"][str(f)] = float(th)
        out["flag_by_fold"][str(f)] = fl
    if flag == "no_rows":
        out["notes"].append("{}: no lag rows with sync, withheld and shift outputs: theta_box +inf".format(cell))
    return out


# --------------------------------------------------------------------------------------------- noise floor
def _size_bins(s, size_edges):
    """Bin of s among (-inf, e0), [e0, e1), ..., [e_last, inf) (motion's size bins); -1 for nan."""
    e = np.asarray(sorted(float(x) for x in (size_edges or [])), dtype=np.float64)
    s = np.asarray(s, dtype=np.float64)
    b = np.searchsorted(e, s, side="right").astype(np.int64)
    return np.where(np.isfinite(s), b, -1)


def floor_sums(imgs, size_edges, rho_max=0.05):
    """Per-recording sums of the rho_hat noise floor from the images' ground truth (k >= 1): S[r, b] = sum rho_hat^2
    and N[r, b] = count over linked ground truth with label rho < rho_max, per size bin of s_hat. Memoized per image
    build. Returns (recs, S, N, n_bins)."""
    key = (getattr(imgs, "build", id(imgs)), id(imgs), tuple(float(x) for x in (size_edges or [])), float(rho_max))
    hit = _FLOOR_MEMO.get(key)
    if hit is not None and hit[0] is imgs:
        return hit[1]
    nb = len(list(size_edges or [])) + 1
    recs = imgs.recs() if hasattr(imgs, "recs") else sorted(set(im["rec"] for im in imgs))
    idx = {r: i for i, r in enumerate(recs)}
    S = np.zeros((len(recs), nb))
    N = np.zeros((len(recs), nb))
    for im in imgs:
        if int(im["k"]) < 1:
            continue
        rh = np.asarray(im["gt_rho_hat"], dtype=np.float64)
        lr = np.asarray(im["gt_rho"], dtype=np.float64)
        sh = np.asarray(im["gt_s_hat"], dtype=np.float64)
        ok = np.asarray(im["gt_linked"], dtype=bool) & np.isfinite(rh) & np.isfinite(lr) & (lr < float(rho_max))
        sb = _size_bins(sh, size_edges)
        ok &= sb >= 0
        if not ok.any():
            continue
        r = idx[im["rec"]]
        np.add.at(S[r], sb[ok], rh[ok] ** 2)
        np.add.at(N[r], sb[ok], 1.0)
    out = (recs, S, N, nb)
    _FLOOR_MEMO[key] = (imgs, out)
    return out


def floor_of(sums, train):
    """motion.noise_floor from precomputed sums: mean rho_hat^2 per size bin over the training recordings; an empty
    bin takes the nearest bin with rows (the smaller sizes on a tie); no row at all gives 0 everywhere."""
    recs, S, N, nb = sums
    sel = [i for i, r in enumerate(recs) if r in set(train)]
    tot = S[sel].sum(0) if sel else np.zeros(nb)
    cnt = N[sel].sum(0) if sel else np.zeros(nb)
    have = np.nonzero(cnt > 0)[0]
    out = {}
    for b in range(nb):
        if cnt[b] > 0:
            out[b] = float(tot[b] / cnt[b])
        elif len(have):
            near = have[np.argmin(np.abs(have - b) * 2 + (have > b))]
            out[b] = float(tot[near] / cnt[near])
        else:
            out[b] = 0.0
    return out


def gt_tables(imgs):
    """Candidate-like and geometry-like tables of the images' ground truth (k >= 1), the inputs of
    motion.noise_floor (used by the self-test to check floor_of against it)."""
    cols = {c: [] for c in ("rec", "t_idx", "obj", "k", "linked", "rho_hat", "s_hat", "rho", "has_disp")}
    for im in imgs:
        k = int(im["k"])
        if k < 1:
            continue
        G = len(im["gt_row"])
        cols["rec"] += [im["rec"]] * G
        cols["t_idx"] += [int(im["t_idx"])] * G
        cols["obj"] += [int(x) for x in im["gt_row"]]
        cols["k"] += [k] * G
        cols["linked"] += [bool(x) for x in im["gt_linked"]]
        cols["rho_hat"] += [float(x) for x in im["gt_rho_hat"]]
        cols["s_hat"] += [float(x) for x in im["gt_s_hat"]]
        cols["rho"] += [float(x) for x in im["gt_rho"]]
        cols["has_disp"] += [bool(np.isfinite(x)) for x in im["gt_rho"]]
    a = {c: np.asarray(v) for c, v in cols.items()}
    a["rec"] = a["rec"].astype(str)
    cand = {c: a[c] for c in ("rec", "t_idx", "obj", "k", "linked", "rho_hat", "s_hat")}
    geo = {"rec": a["rec"], "t_idx": a["t_idx"], "row": a["obj"], "k": a["k"], "rho": a["rho"],
           "has_disp": a["has_disp"]}
    return cand, geo


# --------------------------------------------------------------------------------------------- the rule
def _size_cfg(reg, ds):
    rh = dict(reg.get("rho_hat") or {})
    se = rh.get("size_bin_edges") or {}
    se = se.get(ds) if isinstance(se, dict) else se
    return [float(x) for x in (se or [])], float(rh.get("noise_floor_rho", 0.05))


def _rule_core(ctx, cell, train, spec, theta_box=None, imgs=None, folds=None):
    """The theta_cls-free part of the rule fitted on the training recordings (memoized per context, cell, image
    build, training set and fixed theta_box): theta_box (route (i) on train) and its flag, the noise floor, the
    size edges and the age-only values {k: (cls_src, box_src)}."""
    reg = ctx["reg"]
    if imgs is None:
        imgs = gateb.cell_images(ctx, cell, _ks(spec))
    train = tuple(sorted(set(str(r) for r in train)))
    key = (id(ctx), cell, getattr(imgs, "build", id(imgs)), train,
           None if theta_box is None else float(theta_box))
    hit = _CORE_MEMO.get(key)
    if hit is not None and hit[0] is ctx:
        return hit[1]
    ds = imgs.dataset if getattr(imgs, "dataset", None) else _dataset(ctx, cell)
    if theta_box is None:
        tab = _table(ctx, cell)
        edges = _pe6_edges(reg, ds, spec)
        fm = folds if folds is not None else crossfit.fold_map(imgs.recs())
        if tab is None or edges is None:
            tb, flag = INF, "no_table" if tab is None else "no_bins"
        else:
            tb, flag, _ = box_threshold_fit(tab, train, edges, reg, fm)
    else:
        tb, flag = float(theta_box), "fixed"
    size_edges, rho_max = _size_cfg(reg, ds)
    floor = floor_of(floor_sums(imgs, size_edges, rho_max), train)
    params = gateb.fit(imgs, train, "per_output", imgs.rule, imgs.n_bins, imgs.ks) if (train and len(imgs)) else {}
    age = {int(k): tuple(params.get(imgs.n_rho + int(k) - 1, ("f", "f"))) for k in imgs.ks if int(k) >= 1}
    core = {"theta_box": float(tb), "theta_box_flag": flag, "floor": {int(b): float(v) for b, v in floor.items()},
            "size_edges": [float(x) for x in size_edges], "age": age, "n_rho": int(imgs.n_rho)}
    _CORE_MEMO[key] = (ctx, core)
    return core


def rule_model(ctx, cell, train, spec, theta_cls=INF, theta_box=None, imgs=None, folds=None):
    """The gate C rule fitted on the training recordings: {"theta_cls", "theta_box", "theta_box_flag", "floor",
    "size_edges", "age", "n_rho"}. theta_box None fits it (box_threshold_fit on the training recordings); a number
    freezes it (secondary analysis with every threshold from PKU-DAVIS-SOD)."""
    core = _rule_core(ctx, cell, train, spec, theta_box=theta_box, imgs=imgs, folds=folds)
    return dict(core, theta_cls=float(theta_cls))


def fixed_model(thresholds, ks=(1, 2, 3)):
    """A rule with every part given (self-tests and sensitivity analyses): thresholds {"theta_cls" (default +inf),
    "theta_box", "floor" ({size bin: value} or a number, default 0), "size_edges" (default []), "age" ({k: [cls,
    box]}, default frame-used)}."""
    th = dict(thresholds or {})
    se = [float(x) for x in (th.get("size_edges") or [])]
    fl = th.get("floor", 0.0)
    if isinstance(fl, dict):
        floor = {int(b): float(v) for b, v in fl.items()}
    else:
        floor = {b: float(fl or 0.0) for b in range(len(se) + 1)}
    age_in = th.get("age") or {}
    age = {int(k): tuple(age_in.get(k, age_in.get(str(k), ("f", "f")))) for k in ks}
    return {"theta_cls": float(th.get("theta_cls", INF)), "theta_box": float(th.get("theta_box", INF)),
            "theta_box_flag": "fixed", "floor": floor, "size_edges": se, "age": age, "n_rho": None}


def rule_sources(rho_hat, s_hat, k, model):
    """(cls_w, box_w) bool arrays: True where the rule takes the class, or the box, from the frame-withheld pass.
    Linked (finite rho_hat): class when rho_hat >= theta_cls, box when the noise-floor-corrected rho_hat >= theta_box;
    unlinked: the age-only value of age k (frame-used when the model has none)."""
    rh = np.asarray(rho_hat, dtype=np.float64).reshape(-1)
    linked = np.isfinite(rh)
    with np.errstate(invalid="ignore"):
        cls_w = linked & (np.where(linked, rh, -INF) >= float(model["theta_cls"]))
        rc = motion.corrected_rho(rh, np.asarray(s_hat, dtype=np.float64).reshape(-1), model["floor"],
                                  model["size_edges"]) if len(rh) else np.zeros(0)
        box_w = linked & np.isfinite(rc) & (np.where(np.isfinite(rc), rc, -INF) >= float(model["theta_box"]))
    age = model.get("age") or {}
    av = age.get(int(k), age.get(str(int(k)))) if int(k) >= 1 else None
    if av is not None:
        cls_w = np.where(linked, cls_w, str(av[0]) == "w")
        box_w = np.where(linked, box_w, str(av[1]) == "w")
    return cls_w.astype(bool), box_w.astype(bool)


def rule_actions(img, model):
    """Per-anchor weights (w_cls, w_obj, w_box) of the frame-used pass (1) or the frame-withheld pass (0); YOLOX
    objectness follows the box. Images at k = 0 keep always-frame."""
    A = len(img["anc_bin"])
    k = int(img["k"])
    if k < 1 or A == 0:
        return np.ones(A, np.float32), np.ones(A, np.float32), np.ones(A, np.float32)
    cls_w, box_w = rule_sources(img["anc_rho_hat"], img["anc_s_hat"], k, model)
    wc = np.where(cls_w, 0.0, 1.0).astype(np.float32)
    wb = np.where(box_w, 0.0, 1.0).astype(np.float32)
    return wc, wb, wb


def rule_variant(ctx, cell, spec, theta_cls, theta_box=None, folds=None, fixed=None):
    """gateb.jackknife_effects variant of the thresholded rule: fitted per training set (rule_model), or fixed (a
    fixed_model, never refitted)."""

    def fit_fn(c, imgs, train):
        if fixed is not None:
            return fixed
        return rule_model(ctx, c, train, spec, theta_cls, theta_box=theta_box, imgs=imgs, folds=folds)

    def actions_fn(img, model):
        wc, wo, wb = rule_actions(img, model)
        return wc, wo, wb, None, None

    return {"fit": fit_fn, "actions": actions_fn, "key": gateb.model_key, "policy": "rule"}


def age_variant(ks=None):
    """The age-only rule: per_output fitted on age bins only (every anchor and ground truth in its age bin,
    gateb.age_only); every anchor of an image takes the value of its age."""
    sets = {}

    def fit_fn(cell, imgs, train):
        key = (getattr(imgs, "build", id(imgs)), id(imgs), len(imgs))
        a = sets.get(key)
        if a is None:
            a = gateb.age_only(imgs)
            sets[key] = a
        params = gateb.fit(a, train, "per_output", a.rule, a.n_bins, ks if ks is not None else a.ks)
        return {"age": {int(k): tuple(params.get(a.n_rho + int(k) - 1, ("f", "f"))) for k in a.ks if int(k) >= 1}}

    def actions_fn(img, model):
        k = int(img["k"])
        v = model["age"].get(k, ("f", "f")) if k >= 1 else ("f", "f")
        wc, wo, wb = gateb.value_action("per_output", v)
        return wc, wo, wb, None, None

    return {"fit": fit_fn, "actions": actions_fn, "key": gateb.model_key, "policy": "age_only"}


def _json_model(m):
    if m is None:
        return None
    out = {}
    for key, v in m.items():
        if key == "age":
            out[key] = {str(k): list(x) for k, x in sorted(v.items())}
        elif key == "floor":
            out[key] = {str(b): float(x) for b, x in sorted(v.items())}
        elif isinstance(v, (list, tuple)):
            out[key] = [float(x) for x in v]
        else:
            out[key] = v
    return out


# --------------------------------------------------------------------------------------------- gate C cell
def gate_c_cell(ctx, spec):
    """(cell, notes, fallback_used): spec["cell"] when it is produced and not failed at acceptance, else
    spec["fallback"] when it is produced and passed its own acceptance, else (None, notes, False)."""
    primary = _get(spec, "cell") or "cafr_dsecdet_ft"
    usable, notes = gateb.usable_cells(ctx, [primary])
    if usable:
        return primary, list(notes), False
    fb = _get(spec, "fallback")
    if fb:
        u2, n2 = gateb.usable_cells(ctx, [fb])
        notes = list(notes) + list(n2)
        acc = _get(_get(ctx, "acceptance"), fb, "none")
        if u2 and acc == "pass":
            return fb, notes + ["{} is not usable: gate C runs on the fallback {} (contract 7.7)".format(primary, fb)], \
                True
        if u2:
            notes.append("{}: acceptance {}, the fallback must pass its own acceptance".format(fb, acc))
    return None, list(notes), False


# --------------------------------------------------------------------------------------------- C1
def _component(jk, theta0, kind):
    ok = jk.get("status") == "ok"
    est, lo = _num(jk.get("est")), _num(jk.get("lo"))
    p = stats.p_greater(est, jk.get("se"), jk.get("df"), theta0) if ok else 1.0
    if kind == "overall":
        passed = ok and math.isfinite(lo) and lo >= theta0
    else:
        passed = ok and math.isfinite(lo) and lo > theta0
    out = _brief(jk)
    out.update(theta0=float(theta0), p=float(p), passed=bool(passed))
    return out


def c1(ctx, spec):
    """C1 endpoint (contract 9.3): the thresholded per-output rule on the gate C cell against the best shared
    weighting and the fixed split (fast-stratum AP75) and against always frame (overall mAP), refit jackknife.
    spec["thresholds"] ({"theta_cls", "theta_box", "floor", "size_edges", "age"}) freezes the rule (self-tests and
    sensitivity analyses only); spec["secondary"] False skips the secondary analyses."""
    reg = ctx["reg"]
    level = float(_get(spec, "level", 0.95))
    failed = _requires_failed(ctx, spec, ["PE4"])
    if failed:
        return _skipped("C1", spec, failed)
    notes = []
    res = _get(ctx, "results") or {}
    if "PE1" in res and not bool(_get(res["PE1"], "pass", False)):
        notes.append("PE1 (gatekeeper) did not pass: C1 is reported but not confirmatory")
    cell, cnotes, used_fb = gate_c_cell(ctx, spec)
    notes += cnotes
    if cell is None:
        return _result("C1", "ok", spec, notes=notes + ["gate C failed: no accepted DSEC fine-tune"], cell=None,
                       fallback_used=False, thresholds={}, wording={"transfer": "delete"})
    ks = _ks(spec)
    imgs = gateb.cell_images(ctx, cell, ks)
    recs = imgs.recs()
    if not len(imgs) or len(recs) < 1:
        return _result("C1", "ok", spec, notes=notes + ["{}: no anchor images: gate C failed".format(cell)],
                       cell=cell, fallback_used=used_fb, thresholds={}, wording={"transfer": "delete"})
    fm = crossfit.fold_map(recs)
    drop_max = float(_reg_value(spec, reg, "overall_ap_drop_max", 0.3))
    min_objects = int(reg.get("min_objects", 20))
    shared_w = tuple(float(x) for x in (_reg_value(spec, reg, "shared_weights", gateb.SHARED_WEIGHTS)
                                        or gateb.SHARED_WEIGHTS))
    fixed_th = _get(spec, "thresholds")
    # thresholds
    if fixed_th is not None and "theta_cls" in fixed_th:
        ct = {"theta": float(fixed_th["theta_cls"]), "status": "fixed", "notes": ["theta_cls given by the spec"]}
    else:
        ct = class_threshold(ctx, spec)
    theta_cls = float(ct["theta"])
    notes += ["class threshold: " + n for n in ct.get("notes") or []]
    fixed, frozen_box = None, None
    if fixed_th is not None and ("age" in fixed_th or "floor" in fixed_th):
        fixed = fixed_model(fixed_th, ks)  # every part given: never refitted
        fixed["theta_cls"] = theta_cls
        bt = {"theta": fixed["theta_box"], "flag": "fixed", "by_fold": {}, "status": "fixed"}
    elif fixed_th is not None and "theta_box" in fixed_th:
        frozen_box = float(fixed_th["theta_box"])  # theta_box frozen; noise floor and age-only values still fitted
        bt = {"theta": frozen_box, "flag": "fixed", "by_fold": {}, "status": "fixed"}
    else:
        bt = box_threshold(ctx, {"cell": cell, "folds": fm, "criteria": _get(spec, "criteria")})
        notes += ["box threshold: " + n for n in bt.get("notes") or []]
    if fixed_th is not None:
        notes.append("thresholds given by the spec ({}): not the registered C1".format(sorted(fixed_th)))
    variants = {"rule": rule_variant(ctx, cell, spec, theta_cls, theta_box=frozen_box, folds=fm, fixed=fixed),
                "shared": gateb.policy_variant("shared", values=shared_w, ks=ks),
                "fixed_split": gateb.policy_variant("fixed_split"),
                "always_frame": gateb.policy_variant("always_frame")}
    terms = dict(C1_TERMS)
    secondary = {}
    pku = None
    if bool(_get(spec, "secondary", True)):
        pku_cell = _get(spec, "class_threshold_cell") or "cafr_pku_s0"
        pku = box_threshold(ctx, {"cell": pku_cell, "criteria": _get(spec, "criteria")})
        if pku["status"] == "ok" and pku["flag"] != "no_rows":
            variants["rule_pku"] = rule_variant(ctx, cell, spec, theta_cls, theta_box=pku["theta"], folds=fm)
            terms.update(PKU_TERMS)
        else:
            secondary["pku_frozen"] = {"status": "not_run", "why": "no PKU-DAVIS-SOD box threshold",
                                       "notes": pku.get("notes")}
        variants["age_only"] = age_variant(ks)
        variants["per_output"] = gateb.policy_variant("per_output", ks=ks)
        terms.update(OTHER_TERMS)
    jk = gateb.jackknife_effects({cell: imgs}, variants, terms, level=level, folds=fm)
    used = set(jk["recs"])
    n_fast = int(sum(int(np.sum(im["gt_fast"])) for im in imgs if im["rec"] in used))
    comps = {"vs_shared": _component(jk["stats"]["vs_shared"], 0.0, "gain"),
             "vs_fixed_split": _component(jk["stats"]["vs_fixed_split"], 0.0, "gain"),
             "overall": _component(jk["stats"]["overall"], -drop_max, "overall")}
    R = len(jk["recs"])
    insufficient = R < 3 or n_fast < min_objects or any(c.get("status") != "ok" for c in comps.values())
    if n_fast < min_objects:
        notes.append("fewer than {} fast ground-truth instances".format(min_objects))
    p_raw = max(c["p"] for c in comps.values())
    p_det = 1.0 if insufficient else float(p_raw)
    passed = (not insufficient) and all(c["passed"] for c in comps.values())
    bind = max(("vs_shared", "vs_fixed_split", "overall"),
               key=lambda k: (comps[k]["p"], -("vs_shared", "vs_fixed_split", "overall").index(k)))
    b = comps[bind]
    fits = jk["fits"][cell]
    ap = jk["ap"].get(cell, {})
    det = {"status": "insufficient" if insufficient else "ok", "est": b.get("est"), "lo": b.get("lo"),
           "hi": b.get("hi"), "level": level, "se": b.get("se"), "df": b.get("df"), "p": p_det, "pass": bool(passed),
           "n_objects": n_fast, "n_recordings": R, "cells": [cell],
           "detail": {"binding": bind, "vs_shared": comps["vs_shared"], "vs_fixed_split": comps["vs_fixed_split"],
                      "overall": comps["overall"], "p_components": {k: comps[k]["p"] for k in comps},
                      "ap": ap, "counts": imgs.counts, "recordings": list(jk["recs"]), "n_fits": jk.get("n_fits"),
                      "folds": {r: int(f) for r, f in jk["folds"].items()}}}
    if "rule_pku" in variants:
        secondary["pku_frozen"] = {"theta_cls": theta_cls, "theta_box": pku["theta"], "flag": pku["flag"],
                                   "vs_shared": _brief(jk["stats"]["pku_vs_shared"]),
                                   "vs_fixed_split": _brief(jk["stats"]["pku_vs_fixed_split"]),
                                   "overall": _brief(jk["stats"]["pku_overall"]),
                                   "fits": [_json_model(m) for m in fits.get("rule_pku", [])]}
    if "age_only" in variants:
        da = _brief(jk["stats"]["displacement_vs_age"])
        secondary["displacement_vs_age"] = dict(da, fits=[{str(k): list(v) for k, v in (m or {}).get("age", {}).items()}
                                                          for m in fits.get("age_only", [])])
        secondary["rule_vs_fitted_per_output"] = _brief(jk["stats"]["rule_vs_fitted_per_output"])
    thresholds = {"theta_cls": theta_cls, "theta_box": float(bt["theta"]), "theta_box_flag": bt.get("flag"),
                  "theta_box_by_fold": bt.get("by_fold", {}), "class_threshold": ct,
                  "box_threshold": {k: v for k, v in bt.items() if k != "detail"},
                  "box_threshold_detail": bt.get("detail", {}),
                  "rule_by_fold": [_json_model(m) for m in fits.get("rule", [])],
                  "noise_floor_note": "theta_box is compared with rho_hat after the noise floor of the training folds "
                                      "is removed; theta_cls with the raw rho_hat"}
    if used_fb:
        notes.append("the class threshold stays frozen from {} on the fallback cell".format(
            _get(spec, "class_threshold_cell") or "cafr_pku_s0"))
    return _result("C1", "ok", spec, passed=passed, detectors={"gate_c": det}, notes=notes, cell=cell,
                   fallback_used=used_fb, ks=list(ks), thresholds=thresholds, secondary=secondary,
                   wording={"transfer": "write" if passed else "delete"})


# --------------------------------------------------------------------------------------------- C2
def _encode(rec, t, o, k, codes):
    """One int64 key per (rec, t_idx, obj, k): t_idx < 2^22, obj < 2^16, k < 16."""
    rc = np.asarray([codes[str(r)] for r in np.asarray(rec).tolist()], dtype=np.int64)
    t = np.asarray(t, dtype=np.int64)
    o = np.asarray(o, dtype=np.int64)
    k = np.asarray(k, dtype=np.int64)
    return ((rc * (1 << 22) + t) * (1 << 16) + o) * 16 + k


def join_candidates(rows, cand):
    """Index into cand of every row by (rec, t_idx, obj, k) (-1: no candidate)."""
    n = len(rows["k"])
    if not cand or not len(cand.get("k", [])) or not n:
        return np.full(n, -1, dtype=np.int64)
    recs = sorted(set(np.asarray(rows["rec"]).astype(str).tolist()) | set(np.asarray(cand["rec"]).astype(str).tolist()))
    codes = {r: i for i, r in enumerate(recs)}
    kr = _encode(rows["rec"], rows["t_idx"], rows["obj"], rows["k"], codes)
    kc = _encode(cand["rec"], cand["t_idx"], cand["obj"], cand["k"], codes)
    order = np.argsort(kc, kind="stable")
    ks = kc[order]
    pos = np.searchsorted(ks, kr)
    pc = np.clip(pos, 0, len(ks) - 1)
    found = (pos < len(ks)) & (ks[pc] == kr)
    return np.where(found, order[pc], -1).astype(np.int64)


def candidates_of(ctx, cell, reg, ks=(1, 2, 3, 4)):
    """Motion candidates of a cell: ctx["motion"][cell]["cand"] (a list of per-shard estimates is concatenated),
    else motion.estimate on every shard of the cell. {} when the cell has neither."""
    m = None
    mot = _get(ctx, "motion")
    if mot is not None:
        try:
            m = mot[cell]
        except KeyError:
            m = None
    if isinstance(m, (list, tuple)):
        m = motion.concat(m)
    if isinstance(m, dict) and m.get("cand") is not None:
        return m["cand"]
    paths = list(_get(_get(ctx, "paths"), cell) or [])
    load = _get(ctx, "load")
    if not paths or load is None:
        return {}
    rh = dict(reg.get("rho_hat") or {})
    cfg = {"score_min": float(rh.get("score_min", 0.3)), "iou_link": float(rh.get("iou_link", 0.5)),
           "ks": tuple(int(k) for k in ks)}
    ests = [motion.estimate(load(p, keys=list(MOTION_KEYS)), cfg) for p in paths]
    return motion.concat(ests).get("cand") or {}


def lag_rows(ctx, cell, reg, k=None, fast_only=False, need=("par", "par_sync", "par_wh")):
    """Lag rows of a cell joined with its motion candidates: {rec, t_idx, obj, k, rho, rho_int, s, d, speed, par,
    par_sync, par_wh, linked, rho_hat, s_hat, has_cand} (numpy arrays) plus "n_without_candidate". k filters the lag;
    fast_only keeps rho per interval >= the dataset's fast threshold; need lists columns that must be finite."""
    tab = _table(ctx, cell)
    if tab is None or not len(tab.get("k", [])):
        return None
    ds = _dataset(ctx, cell)
    arm = np.asarray(tab["arm"]).astype(np.int64)
    kk = np.asarray(tab["k"]).astype(np.int64)
    m = (arm == _LAG) & (kk >= 1)
    if k is not None:
        m &= kk == int(k)
    for c in need:
        m &= np.isfinite(np.asarray(tab[c], dtype=np.float64))
        if c == "speed":
            m &= np.asarray(tab[c], dtype=np.float64) > 0
    if fast_only:
        thr = float(reg["strata"][ds]["fast_rho_per_interval"])
        ri = np.asarray(tab["rho_int"], dtype=np.float64)
        m &= np.isfinite(ri) & (ri >= thr)
    cols = ("rec", "t_idx", "obj", "k", "rho", "rho_int", "s", "d", "speed", "par", "par_sync", "par_wh")
    rows = {c: np.asarray(tab[c])[m] for c in cols if c in tab}
    rows["rec"] = np.asarray(rows["rec"]).astype(str)
    ks_needed = tuple(sorted(set(int(x) for x in rows["k"].tolist()))) or (1,)
    cand = candidates_of(ctx, cell, reg, ks_needed)
    j = join_candidates(rows, cand)
    has = j >= 0
    jj = np.where(has, j, 0)
    if len(j) and cand:
        rows["linked"] = np.where(has, np.asarray(cand["linked"], dtype=bool)[jj], False)
        rows["rho_hat"] = np.where(has, np.asarray(cand["rho_hat"], dtype=np.float64)[jj], NAN)
        rows["s_hat"] = np.where(has, np.asarray(cand["s_hat"], dtype=np.float64)[jj], NAN)
    else:
        rows["linked"] = np.zeros(len(j), bool)
        rows["rho_hat"] = np.full(len(j), NAN)
        rows["s_hat"] = np.full(len(j), NAN)
    rows["rho_hat"] = np.where(rows["linked"], rows["rho_hat"], NAN)
    rows["has_cand"] = has
    rows["n_without_candidate"] = int((~has).sum())
    return rows


def _latency(ctx):
    """(median, p95) added compute time in ms from ctx["latency"] (scripts/latency_bench.py), or None."""
    lat = _get(ctx, "latency")
    add = _get(lat, "added_ms")
    if add is None:
        return None
    med, p95 = _num(_get(add, "median")), _num(_get(add, "p95"))
    if not math.isfinite(med):
        return None
    return med, (p95 if math.isfinite(p95) else NAN)


def _cut_jackknife(rows, k, fit, recs, fm, level, switch_fn=None):
    """Refit jackknife of the mean latency cut sum((par_rule - par) / speed) / n over the rows; the rule of a
    recording comes from fit(train) of its fold (crossfit_jackknife over recs with folds fm)."""
    sel = rows["has_cand"]
    rec = rows["rec"][sel]
    cut = ((rows["par_wh"] - rows["par"]) / rows["speed"])[sel]
    rh = rows["rho_hat"][sel]
    sh = rows["s_hat"][sel]
    by = {}
    for i, r in enumerate(rec.tolist()):
        by.setdefault(r, []).append(i)
    by = {r: np.asarray(v, dtype=np.int64) for r, v in by.items()}
    sw_count = {}

    def apply(model, r):
        idx = by.get(r)
        if idx is None or not len(idx):
            return (0.0, 0, 0)
        if switch_fn is not None:
            box_w = switch_fn(rh[idx], sh[idx], k, model)
        else:
            _, box_w = rule_sources(rh[idx], sh[idx], k, model)
        return (float(np.sum(np.where(box_w, cut[idx], 0.0))), int(len(idx)), int(box_w.sum()))

    def stat(res):
        S = sum(v[0] for v in res["by_rec"].values())
        N = sum(v[1] for v in res["by_rec"].values())
        return S / N if N else NAN

    jk = crossfit.crossfit_jackknife(recs, fit, apply, stat, level=level, folds=fm)
    full = jk.get("full_results") or {}
    sw_count["switched"] = int(sum(v[2] for v in full.values()))
    sw_count["rows"] = int(sum(v[1] for v in full.values()))
    return jk, sw_count


def _faod_switch(edges, n_rho, n_bins):
    """switch_fn for the PE4 per-output rule: the box source of the row's rho_hat bin (raw rho_hat, PE4 bins) or of
    its age bin n_rho + k - 1 when unlinked."""
    edges = np.asarray(edges, dtype=np.float64)

    def fn(rh, sh, k, params):
        rh = np.asarray(rh, dtype=np.float64)
        linked = np.isfinite(rh)
        src = np.asarray([str((_param(params, b) or ("f", "f"))[1]) == "w" for b in range(int(n_bins))], dtype=bool)
        b = np.clip(np.searchsorted(edges, np.where(linked, rh, 0.0), side="right") - 1, 0, n_rho - 1)
        b = np.where(linked, b, min(n_rho + int(k) - 1, int(n_bins) - 1))
        return src[b]

    return fn


def c2(ctx, spec):
    """C2 endpoint (contract 9.3): inherited latency of always frame minus that of the C1 rule on the gate C cell at
    k = spec["k"] (1), fast stratum, minus the median added compute time; pass: lower 95% limit >= c2_min_ms.
    spec["thresholds"] freezes the rule (self-tests and sensitivity analyses only)."""
    reg = ctx["reg"]
    level = float(_get(spec, "level", 0.95))
    failed = _requires_failed(ctx, spec, ["C1"])
    if failed:
        return _skipped("C2", spec, failed)
    res = _get(ctx, "results") or {}
    c1res = _get(res, "C1") or {}
    cell = _get(c1res, "cell") or _get(spec, "cell") or "cafr_dsecdet_ft"
    k = int(_get(spec, "k", 1))
    min_ms = float(_reg_value(spec, reg, "lag_cut_min", reg.get("c2_min_ms", 10.0)))
    min_objects = int(reg.get("min_objects", 20))
    notes = []
    lat = _latency(ctx)
    rows = lag_rows(ctx, cell, reg, k=k, fast_only=True, need=("par", "par_sync", "par_wh", "speed"))
    if rows is None:
        return _result("C2", "insufficient", spec, notes=["{}: no measured table".format(cell)], cell=cell)
    if rows["n_without_candidate"]:
        notes.append("{} fast rows without a motion candidate are left out".format(rows["n_without_candidate"]))
    fixed_th = _get(spec, "thresholds")
    if fixed_th is not None:
        model = fixed_model(fixed_th, (k,))
        recs = sorted(set(rows["rec"][rows["has_cand"]].tolist()))
        fm = crossfit.fold_map(recs)

        def fit(train):
            return model
    else:
        ks_c1 = tuple(int(x) for x in (_get(c1res, "ks") or _ks(spec)))
        imgs = gateb.cell_images(ctx, cell, ks_c1)
        recs = imgs.recs()
        fm = crossfit.fold_map(recs)
        theta_cls = _num(_get(_get(c1res, "thresholds") or {}, "theta_cls", INF))
        theta_cls = theta_cls if not math.isnan(theta_cls) else INF
        c1spec = dict(spec, ks=list(ks_c1))

        def fit(train):
            return rule_model(ctx, cell, train, c1spec, theta_cls, imgs=imgs, folds=fm)
    stray = sorted(set(rows["rec"][rows["has_cand"]].tolist()) - set(fm))
    if stray:
        notes.append("rows of recordings without policy images are left out: {}".format(stray[:5]))
        keep = ~np.isin(rows["rec"], stray)
        rows = {c: (v[keep] if isinstance(v, np.ndarray) else v) for c, v in rows.items()}
    n_rows = int(rows["has_cand"].sum())
    jk, cnt = _cut_jackknife(rows, k, fit, recs, fm, level)
    gross = _brief(jk)
    n_rec = len(set(rows["rec"][rows["has_cand"]].tolist()))
    detail = {"gross": gross, "rows": n_rows, "switched": cnt["switched"],
              "switched_share": cnt["switched"] / n_rows if n_rows else NAN,
              "linked_share": float(np.mean(rows["linked"][rows["has_cand"]])) if n_rows else NAN,
              "recordings_with_rows": n_rec, "k": k, "lag_cut_min_ms": min_ms}
    secondary = {"faod": _faod_secondary(ctx, spec, reg, level)}
    if lat is None:
        notes.append("no latency measurement (ctx latency, scripts/latency_bench.py): the net cut is not computed")
        det = {"status": "insufficient", "est": NAN, "lo": NAN, "hi": NAN, "level": level, "se": NAN,
               "df": gross.get("df", 0), "p": 1.0, "pass": False, "n_objects": n_rows, "n_recordings": n_rec,
               "cells": [cell], "detail": detail}
        return _result("C2", "insufficient", spec, detectors={"gate_c": det}, notes=notes, cell=cell, gross=gross,
                       secondary=secondary)
    med, p95 = lat
    net = _shift_interval(jk, -med)
    net95 = _shift_interval(jk, -p95) if math.isfinite(p95) else {"est": NAN}
    ok = jk.get("status") == "ok"
    insufficient = (not ok) or n_rows < min_objects or n_rec < 3
    if n_rows < min_objects:
        notes.append("fewer than {} fast rows".format(min_objects))
    p = stats.p_greater(net.get("est"), jk.get("se"), jk.get("df"), min_ms) if ok else 1.0
    passed = (not insufficient) and math.isfinite(_num(net.get("lo"))) and _num(net["lo"]) >= min_ms
    detail.update(net=net, net_p95=net95, added_ms={"median": med, "p95": p95})
    det = {"status": "insufficient" if insufficient else "ok", "est": net.get("est"), "lo": net.get("lo"),
           "hi": net.get("hi"), "level": level, "se": net.get("se"), "df": net.get("df"),
           "p": 1.0 if insufficient else float(p), "pass": bool(passed), "n_objects": n_rows, "n_recordings": n_rec,
           "cells": [cell], "detail": detail}
    return _result("C2", "ok", spec, passed=passed, detectors={"gate_c": det}, notes=notes, cell=cell, gross=gross,
                   net=net, net_p95=net95, added_ms={"median": med, "p95": p95}, secondary=secondary,
                   wording={"lag_cut": "write" if passed else "delete", "lag_cut_ms": net.get("est")})


def _faod_secondary(ctx, spec, reg, level):
    """Secondary: FAOD's gross lag cut on PKU-DAVIS-SOD at k = 1 (fast stratum) under its PE4 per-output rule
    (cross-fitted on its PKU folds, raw rho_hat bins as in PE4). No FAOD timing exists, so no net cut."""
    cells = _get(spec, "secondary_cells")
    if cells is None:
        cells = {"faod": "faod_pku_ts_ft"}
    out = {}
    for name, cell in dict(cells).items():
        usable, notes = gateb.usable_cells(ctx, [cell])
        if not usable or _table(ctx, cell) is None:
            out[name] = {"status": "missing", "cell": cell, "notes": notes}
            continue
        try:
            imgs = gateb.cell_images(ctx, cell, (1, 2, 3, 4))
            rows = lag_rows(ctx, cell, reg, k=1, fast_only=True, need=("par", "par_sync", "par_wh", "speed"))
            if not len(imgs) or rows is None:
                out[name] = {"status": "missing", "cell": cell, "notes": ["no images or rows"]}
                continue
            recs = imgs.recs()
            fm = crossfit.fold_map(recs)
            keep = np.isin(rows["rec"], recs)
            rows = {c: (v[keep] if isinstance(v, np.ndarray) else v) for c, v in rows.items()}

            def fit(train, _i=imgs):
                return gateb.fit(_i, train, "per_output", _i.rule, _i.n_bins, _i.ks)
            jk, cnt = _cut_jackknife(rows, 1, fit, recs, fm, level,
                                     switch_fn=_faod_switch(imgs.edges, imgs.n_rho, imgs.n_bins))
            out[name] = dict(_brief(jk), cell=cell, rows=cnt["rows"], switched=cnt["switched"],
                             note="gross cut only: no FAOD timing; FAOD's withheld pass carries frame memory")
        except (KeyError, ValueError) as e:
            out[name] = {"status": "not_run", "cell": cell, "why": str(e)}
    return out
