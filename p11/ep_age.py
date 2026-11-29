"""S2 (averages hide), S3 (most objects) and S4 (low-displacement control): aggregate AP against the fast stratum per
frame age (E15 (1) to (4)).

ap_by_age, per cell and stored base pass (meta["stored_arms"]): on the decision times stored for both the pass and the
reference pass (apeval.common_frames; reference sync, or lag 1 for cells whose synchronous frame lies outside the
training pairing), with the dataset's registration.ap_filter:
  mAP, AP50, AP75 of both passes (points);
  fast AP75: ground truth whose label rho per interval at the pass's lag (lag 1 for passes at k = 0) is at least
             registration.strata.<ds>.fast_rho_per_interval (label geometry of the shard); ground truth without a
             displacement is not fast and is ignored, as are the detections matched to it;
  differences pass minus reference in points with a recording-paired delete-one-recording jackknife
             (stats.jackknife_fn; a deletion gives the recording weight 0 in both matched tables);
  fast-stratum inherited latency of lag passes: mean of -(par - par_ref) / speed over fast rows of the measured
             table, par_ref = par_sync, or par_ref1 for reference lag1 cells; 95% jackknife interval.
S2 rule per cell: one interval beyond the reference (k = 1, or k = 2 for reference lag1 cells) the 90% interval of the
overall mAP difference lies within +-registration.averages_hide_band points and the fast latency has a lower 95% limit
>= registration.smallest_latency_ms; it must hold on the gate A cell. "Conflict" only on cells with a value path.
S3: label geometry at k = 1 of every evaluated labelled object of the PKU-DAVIS-SOD decision times (objects without a
displacement counted above every threshold); share below each value detector's lower 95% limit of rho*_obs (PE6
secondary rho_loc_lower) must exceed registration.most_objects_share on every value detector.
S4: size-normalized cost (par^2 - par_ref^2) / s^2 one interval beyond the reference for objects with rho per interval
below registration.min_rho, 90% jackknife interval within +-registration.low_disp_band, the fast stratum beside it.

numpy only.
"""
import math

import numpy as np

from . import analysis as _A
from . import apeval as _ap
from . import stats as _stats
from .schema import ARM_NAMES, ARMS

NAN = float("nan")
_LAB_KEYS = ("lab_us", "lab_t_idx", "lab_row", "lab_box", "lab_cls", "lab_track", "lab_track_probe", "lab_frame_us",
             "lab_frame_idx", "lab_eval", "lab_decision", "lab_ign_box", "lab_ign_t_idx")
_AP_KEYS = ("det_t_idx", "det_box", "det_score", "det_cls", "det_arm", "det_k", "det_frames", "t_idx") + _LAB_KEYS
WORD_VALUE = "averages hide this conflict"
WORD_OTHER = "averages hide the localization cost"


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


def _info(ctx, cell):
    cells = _ctx_get(ctx, "cells", {}) or {}
    return cells[cell] if cell in cells else {}


def _missing(ctx, cell):
    """Reason why a cell has no shards to analyse (contract 7.7), or ''. Fine-tunes that failed acceptance stay
    (staleness costs)."""
    comp = _ctx_get(ctx, "completed", {}) or {}
    if cell in comp and not comp[cell]:
        return "not completed"
    paths = _ctx_get(ctx, "paths", {}) or {}
    try:
        p = paths[cell]
    except KeyError:
        return "no shards"
    if not p:
        return "no shards"
    return ""


def _reference(info):
    """(arm, k) of the reference pass: lag 1 for cells registered with reference lag1, else sync."""
    return ("lag", 1) if str((info or {}).get("reference", "sync")) == "lag1" else ("sync", 0)


def _code(arm_k):
    return (ARMS[arm_k[0]] if isinstance(arm_k[0], str) else int(arm_k[0]), int(arm_k[1]))


def _name(code, k):
    return "{}_k{}".format(ARM_NAMES[int(code)], int(k))


def _load(ctx, cell, keys):
    load = ctx["load"]
    return [load(p, keys=list(keys)) for p in ctx["paths"][cell]]


def _stored_passes(shards):
    """Base passes in the order of meta["stored_arms"] (union over shards); det_frames when the meta has none."""
    seen, out = set(), []
    for s in shards:
        sa = (s.get("meta") or {}).get("stored_arms") or []
        pairs = [(int(a), int(k)) for a, k in sa]
        if not pairs and "det_frames" in s:
            fr = np.asarray(s["det_frames"]).reshape(-1, 3)
            pairs = sorted(set((int(a), int(k)) for _, a, k in fr.tolist()))
        for p in pairs:
            if p not in seen:
                seen.add(p)
                out.append(p)
    return out


def _num_classes(shards):
    n = 0
    for s in shards:
        n = max(n, int((s.get("meta") or {}).get("num_classes", 0) or 0))
        for key in ("lab_cls", "det_cls"):
            if key in s and len(s[key]):
                n = max(n, int(np.max(s[key])) + 1)
    return n


def _mean_jk(rec, x, level, min_n=1):
    """Mean of a row value with a delete-one-recording jackknife interval."""
    x = np.asarray(x, dtype=np.float64)
    rec = np.asarray(rec).astype(str)
    ok = np.isfinite(x)
    x, rec = x[ok], rec[ok]
    recs = sorted(set(rec.tolist()))
    if not len(x):
        return dict(status="insufficient", est=NAN, lo=NAN, hi=NAN, se=NAN, df=0, level=float(level), n=0,
                    n_recordings=0, n_ok=0)
    sums = _stats.rec_sums(rec, recs, x=x, n=np.ones(len(x)))
    jk = _stats.jackknife_t(sums, lambda t: t["x"] / t["n"], level=level)
    out = {k: jk.get(k) for k in ("est", "lo", "hi", "se", "df", "level", "n_ok", "status")}
    out.update(n=int(len(x)), n_recordings=len(recs))
    if len(x) < int(min_n) and out["status"] == "ok":
        out["status"] = "insufficient"
    return out


class _Fast:
    """Fast ground truth per lag from the label geometry of the shards (cached)."""

    def __init__(self, shards, thr):
        self.shards, self.thr, self.cache = shards, float(thr), {}

    def sets(self, k):
        if k not in self.cache:
            fast = {}
            for s in self.shards:
                g = _A.label_geometry(s, decisions_only=True, ks=(int(k),), include_missing=False)
                if not len(g["rec"]):
                    continue
                ok = np.asarray(g["has_disp"], bool) & (np.asarray(g["rho"], float) / float(k) >= self.thr)
                rec = _A.canonical_rec(s["meta"]["rec"])
                cur = fast.setdefault(rec, set())
                cur |= set(zip(np.asarray(g["t_idx"])[ok].tolist(), np.asarray(g["row"])[ok].tolist()))
            self.cache[k] = fast
        return self.cache[k]

    def keep_fn(self, k):
        fast = self.sets(k)

        def keep(rec, t, rows):
            f = fast.get(rec, set())
            return np.asarray([(int(t), int(r)) in f for r in rows], dtype=bool)

        return keep


class _APT:
    """Matched tables of one set of items, AP for a kept set of recordings (weight 1, others 0)."""

    def __init__(self, items, nc, thrs=None):
        kw = {} if thrs is None else {"iou_thrs": thrs}
        self.tables = _ap.match_tables(items, nc, **kw)
        self.prep = None
        if hasattr(_ap, "_prepare") and hasattr(_ap, "_ap_prepared"):
            try:
                self.prep = _ap._prepare(self.tables)
            except Exception:
                self.prep = None

    def ap(self, kept):
        if self.prep is not None:
            w = np.asarray([1.0 if r in kept else 0.0 for r in self.prep["recs"]], dtype=np.float64)
            return _ap._ap_prepared(self.prep, w)
        return _ap.ap_from_tables(self.tables, {r: (1.0 if r in kept else 0.0) for r in self.tables["recs"]})


def _pts(x):
    return 100.0 * float(x) if x is not None and np.isfinite(x) else NAN


def _pass_eval(shards, ref, pas, ap_filter, nc, fast, level):
    frames = _ap.common_frames(shards, [ref, pas])
    if not frames:
        return dict(status="insufficient", why="no decision time stored for both passes", frames=0)
    k_fast = int(pas[1]) if int(pas[1]) >= 1 else 1
    keep = fast.keep_fn(k_fast)
    items = dict(ref=_ap.image_items(shards, ref[0], ref[1], frames=frames, ap_filter=ap_filter),
                 pas=_ap.image_items(shards, pas[0], pas[1], frames=frames, ap_filter=ap_filter),
                 fref=_ap.image_items(shards, ref[0], ref[1], frames=frames, keep_fn=keep, ap_filter=ap_filter),
                 fpas=_ap.image_items(shards, pas[0], pas[1], frames=frames, keep_fn=keep, ap_filter=ap_filter))
    T = dict(ref=_APT(items["ref"], nc), pas=_APT(items["pas"], nc), fref=_APT(items["fref"], nc, (0.75,)),
             fpas=_APT(items["fpas"], nc, (0.75,)))
    recs = sorted(set(it["rec"] for it in items["ref"]) | set(it["rec"] for it in items["pas"]))
    memo = {}

    def ev(kept):
        key = tuple(kept)
        if key not in memo:
            ks = set(kept)
            memo[key] = {n: t.ap(ks) for n, t in T.items()}
        return memo[key]

    def diff(metric, a, b):
        def fn(kept):
            e = ev(kept)
            return 100.0 * (float(e[a][metric]) - float(e[b][metric]))
        return fn

    diffs = {}
    for name, (metric, a, b) in (("mAP", ("mAP", "pas", "ref")), ("AP50", ("AP50", "pas", "ref")),
                                 ("AP75", ("AP75", "pas", "ref")), ("fast_AP75", ("AP75", "fpas", "fref"))):
        jk = _stats.jackknife_fn(recs, diff(metric, a, b), level=level)
        diffs[name] = {k: jk.get(k) for k in ("est", "lo", "hi", "se", "df", "level", "n_ok", "status", "theta_loo",
                                              "recs")}
    full = ev(tuple(recs))
    return dict(status="ok", frames=len(frames), n_recordings=len(recs), k_fast=k_fast,
                n_images_ref=int(full["ref"]["n_images"]), n_images_pass=int(full["pas"]["n_images"]),
                n_fast_gt=float(full["fref"]["n_gt"]),
                reference={"mAP": _pts(full["ref"]["mAP"]), "AP50": _pts(full["ref"]["AP50"]),
                           "AP75": _pts(full["ref"]["AP75"]), "fast_AP75": _pts(full["fref"]["AP75"])},
                value={"mAP": _pts(full["pas"]["mAP"]), "AP50": _pts(full["pas"]["AP50"]),
                       "AP75": _pts(full["pas"]["AP75"]), "fast_AP75": _pts(full["fpas"]["AP75"])},
                diff=diffs)


def fast_latency(tab, k, ref, fast_thr, level=0.95, min_objects=20):
    """Fast-stratum inherited latency at lag k: mean of -(par - par_ref) / speed (ms) over lag rows with rho per
    interval >= fast_thr; par_ref = par_ref1 for reference lag1 cells, else par_sync."""
    base = "par_ref1" if tuple(ref) == ("lag", 1) else "par_sync"
    a = np.asarray(tab["arm"]).astype(np.int64)
    kk = np.asarray(tab["k"]).astype(np.int64)
    sp = _f(tab, "speed")
    m = (a == ARMS["lag"]) & (kk == int(k)) & (_f(tab, "rho_int") >= float(fast_thr)) & np.isfinite(sp) & (sp > 0)
    m &= np.isfinite(_f(tab, "par")) & np.isfinite(_f(tab, base))
    lat = (-(_f(tab, "par") - _f(tab, base)) / np.where(sp > 0, sp, 1.0))[m]
    out = _mean_jk(np.asarray(tab["rec"])[m], lat, level, min_n=min_objects)
    out.update(k=int(k), reference=base)
    return out


def ap_by_age(ctx, cell, level=0.90):
    """AP per stored base pass against the reference pass on shared decision times (see the module docstring).
    Returns {"cell", "status", "reference": [arm, k], "passes": {"<arm>_k<k>": {...}}, "dataset", "fast_threshold"}."""
    reg = ctx["reg"]
    info = _info(ctx, cell)
    ds = info.get("dataset") if hasattr(info, "get") else None
    ref = _code(_reference(info))
    why = _missing(ctx, cell)
    if why:
        return dict(cell=cell, status="missing", why=why, passes={})
    shards = _load(ctx, cell, _AP_KEYS)
    filt = _get(reg, "ap_filter", {})
    ap_filter = filt.get(ds) if hasattr(filt, "get") else None
    strata = _get(reg, "strata", {})
    fast_thr = float(((strata.get(ds) if hasattr(strata, "get") else None) or {}).get("fast_rho_per_interval", NAN))
    nc = _num_classes(shards)
    fast = _Fast(shards, fast_thr)
    try:
        tab = ctx["tab"][cell]
    except KeyError:
        tab = None
    min_obj = int(_get(reg, "min_objects", 20))
    passes = {}
    stored = _stored_passes(shards)
    if ref not in stored:
        return dict(cell=cell, status="insufficient", why="reference pass {} not stored".format(_name(*ref)),
                    passes={}, reference=[ARM_NAMES[ref[0]], ref[1]])
    for pas in stored:
        if pas == ref:
            continue
        res = _pass_eval(shards, ref, pas, ap_filter, nc, fast, level)
        if pas[0] == ARMS["lag"] and pas[1] >= 1:
            ref_name = ("lag", 1) if ref == (ARMS["lag"], 1) else ("sync", 0)
            res["latency"] = (fast_latency(tab, pas[1], ref_name, fast_thr, 0.95, min_obj) if tab is not None
                              else dict(status="missing", why="no measured table"))
        passes[_name(*pas)] = res
    return dict(cell=cell, status="ok", dataset=ds, reference=[ARM_NAMES[ref[0]], ref[1]], fast_threshold=fast_thr,
                passes=passes, stored=[[ARM_NAMES[a], k] for a, k in stored])


def _rule(ab, ref, band, lat_min, value_path):
    """S2 rule one interval beyond the reference."""
    k = 1 if tuple(ref) == ("sync", 0) else 2
    p = (ab.get("passes") or {}).get("lag_k{}".format(k))
    word = WORD_VALUE if value_path else WORD_OTHER
    if not p or p.get("status") != "ok":
        return dict(k=k, hide=False, why="no lag {} pass".format(k), word=word)
    dm = p["diff"]["mAP"]
    lat = p.get("latency") or {}
    map_ok = bool(dm.get("status") == "ok" and np.isfinite(dm["lo"]) and dm["lo"] >= -band and dm["hi"] <= band)
    lat_ok = bool(lat.get("status") == "ok" and np.isfinite(lat.get("lo", NAN)) and lat["lo"] >= lat_min)
    return dict(k=k, hide=bool(map_ok and lat_ok), map_within_band=map_ok, latency_ok=lat_ok,
                map_diff={x: dm.get(x) for x in ("est", "lo", "hi", "level", "status")},
                fast_ap75_diff={x: p["diff"]["fast_AP75"].get(x) for x in ("est", "lo", "hi", "level", "status")},
                latency={x: lat.get(x) for x in ("est", "lo", "hi", "level", "status", "n")}, band=band,
                latency_min=lat_min, word=word)


def low_displacement(tab, reg, ds, ref=("sync", 0), level=0.90):
    """S4: mean size-normalized cost (par^2 - par_ref^2) / s^2 one interval beyond the reference for rows with rho per
    interval below registration.min_rho, with its jackknife interval (level), and the fast stratum beside it."""
    k = 1 if tuple(ref) == ("sync", 0) else 2
    base = "par_sync" if k == 1 else "par_ref1"
    band = float(_get(reg, "low_disp_band", 0.10))
    min_rho = float(_get(reg, "min_rho", 0.10))
    strata = _get(reg, "strata", {})
    fast_thr = float(((strata.get(ds) if hasattr(strata, "get") else None) or {}).get("fast_rho_per_interval", NAN))
    a = np.asarray(tab["arm"]).astype(np.int64)
    kk = np.asarray(tab["k"]).astype(np.int64)
    s = _f(tab, "s")
    ri = _f(tab, "rho_int")
    m = (a == ARMS["lag"]) & (kk == k) & np.isfinite(s) & (s > 0) & np.isfinite(ri)
    m &= np.isfinite(_f(tab, "par")) & np.isfinite(_f(tab, base))
    v = (_f(tab, "par") ** 2 - _f(tab, base) ** 2) / np.where(s > 0, s, 1.0) ** 2
    rec = np.asarray(tab["rec"])
    low = _mean_jk(rec[m & (ri < min_rho)], v[m & (ri < min_rho)], level)
    fast = _mean_jk(rec[m & (ri >= fast_thr)], v[m & (ri >= fast_thr)], level)
    ok = bool(low["status"] == "ok" and np.isfinite(low["lo"]) and low["lo"] >= -band and low["hi"] <= band)
    return _with_pass(dict(k=k, reference=base, low=low, fast=fast, band=band, pass_=ok))


def most_objects(ctx, spec, share_min=0.5):
    return _with_pass(_most_objects(ctx, spec, share_min))


def _most_objects(ctx, spec, share_min=0.5):
    """S3 on the label geometry of spec['label_cell'] (default era_pku_s0) at k = 1 with objects without a
    displacement counted above every threshold; thresholds from ctx['results']['PE6']['secondary']['rho_loc_lower']."""
    cells = list(spec.get("cells") or [])
    label_cell = spec.get("label_cell", "era_pku_s0")
    notes = []
    if _missing(ctx, label_cell):
        alt = [c for c in cells if not _missing(ctx, c) and _info(ctx, c).get("dataset") == "pku"]
        if not alt:
            return dict(status="not_run", pass_=False, why="no PKU-DAVIS-SOD shards for the label geometry",
                        detectors={})
        notes.append("label cell {} missing: labels of {}".format(label_cell, alt[0]))
        label_cell = alt[0]
    shards = _load(ctx, label_cell, _LAB_KEYS)
    geos = [_A.label_geometry(s, decisions_only=True, ks=(1,), include_missing=True) for s in shards]
    rho = np.concatenate([np.asarray(g["rho"], float) for g in geos]) if geos else np.zeros(0)
    has = np.concatenate([np.asarray(g["has_disp"], bool) for g in geos]) if geos else np.zeros(0, bool)
    n_all = int(len(rho))
    res = _ctx_get(ctx, "results", {}) or {}
    pe6 = res["PE6"] if "PE6" in res else None
    lows = ((pe6 or {}).get("secondary") or {}).get("rho_loc_lower") if isinstance(pe6, dict) else None
    out = dict(label_cell=label_cell, n_objects=n_all, n_with_displacement=int(has.sum()),
               share_without_displacement=float(1.0 - has.mean()) if n_all else NAN,
               median_rho=float(np.median(rho[has])) if has.any() else NAN,
               median_rho_worst_case=(float(np.median(np.where(has, rho, np.inf))) if n_all else NAN),
               share_min=float(share_min), notes=notes)
    if lows is None:
        out.update(status="not_run", pass_=False, why="PE6 result with rho_loc_lower not available", detectors={})
        return out
    dets = {}
    for d in list(spec.get("value_detectors") or list(lows)):
        L = lows.get(d) if hasattr(lows, "get") else None
        L = float(L) if L is not None else NAN
        if not np.isfinite(L) or not n_all:
            dets[d] = dict(status="missing", threshold=L, share=NAN, pass_=False)
            continue
        share = float(np.sum(has & (rho < L)) / n_all)
        dets[d] = dict(status="ok", threshold=L, share=share, pass_=bool(share > share_min))
    for v in dets.values():
        v["pass"] = bool(v.pop("pass_"))
    ok = bool(dets) and all(v["pass"] for v in dets.values())
    out.update(status="ok", detectors=dets, pass_=ok,
               missing=[d for d, v in dets.items() if v["status"] != "ok"])
    return out


def _with_pass(d):
    """Rename the internal pass_ key to pass."""
    if "pass_" in d:
        d["pass"] = bool(d.pop("pass_"))
    return d


def _cell_result(ctx, cell, reg, level, band, lat_min):
    why = _missing(ctx, cell)
    if why:
        return dict(status="missing", why=why)
    info = _info(ctx, cell)
    ref = _reference(info)
    ab = ap_by_age(ctx, cell, level)
    rule = _rule(ab, ref, band, lat_min, bool(info.get("value_path", False)))
    try:
        tab = ctx["tab"][cell]
    except KeyError:
        tab = None
    low = low_displacement(tab, reg, info.get("dataset"), ref) if tab is not None else dict(status="missing")
    return dict(status=ab.get("status", "ok"), reference=list(ref), value_path=bool(info.get("value_path", False)),
                ap_by_age=ab, rule=rule, low_displacement=low)


def run(ctx, spec):
    """S2 endpoint (contract 9.3 with "cells" in place of "detectors"); parts S3 and S4; DAGr in secondary."""
    reg = ctx["reg"]
    level = float(spec.get("level", 0.90))
    crit = dict(spec.get("criteria") or {})
    band = float(_get(reg, crit.get("band", "averages_hide_band"), 1.0))
    lat_min = float(_get(reg, crit.get("latency_min", "smallest_latency_ms"), 10.0))
    share_min = float(_get(reg, crit.get("most_objects_share", "most_objects_share"), 0.5))
    gate = spec.get("must_hold_on", "faod_pku_ts")
    notes = []
    cells = {}
    for cell in list(spec.get("cells") or []):
        cells[cell] = _cell_result(ctx, cell, reg, level, band, lat_min)
        if cells[cell]["status"] == "missing":
            notes.append("{}: missing ({})".format(cell, cells[cell]["why"]))
    g = cells.get(gate)
    if g is None and gate not in cells:
        g = _cell_result(ctx, gate, reg, level, band, lat_min)
        cells[gate] = g
    ok_gate = bool(g and g.get("status") == "ok" and g["rule"]["hide"])
    evaluated = [c for c, v in cells.items() if v.get("status") == "ok"]
    hiding = [c for c in evaluated if cells[c]["rule"]["hide"]]
    s4_cells = {c: cells[c]["low_displacement"] for c in evaluated}
    g_low = (g or {}).get("low_displacement") or {}
    s4 = dict(id="S4", cell=gate, status=(g_low.get("low") or {}).get("status", "missing"),
              pass_=bool(g_low.get("pass", False)), result=g_low, cells=s4_cells)
    s3 = most_objects(ctx, spec, share_min)
    _with_pass(s4)
    s3["id"] = "S3"
    secondary = {}
    for cell in list(spec.get("secondary_cells") or []):
        r = _cell_result(ctx, cell, reg, level, band, lat_min)
        r["exploratory"] = "exploratory, reference {}".format("lag 1" if r.get("reference") == ["lag", 1] else "sync")
        secondary[cell] = r
    word = WORD_VALUE if (g and g.get("value_path")) else WORD_OTHER
    return {"id": "S2", "status": "ok", "cells": cells, "pass": ok_gate, "pass_all": bool(evaluated)
            and len(hiding) == len(evaluated), "n_named": len(hiding),
            "naming": {"method": "none", "alpha": float(spec.get("alpha", 0.05)), "named": hiding, "p": {}},
            "wording": {"key": "averages_hide" if ok_gate else "delete", "word": word, "gate_cell": gate},
            "parts": {"S3": s3, "S4": s4}, "secondary": secondary, "notes": notes, "must_hold_on": gate}
