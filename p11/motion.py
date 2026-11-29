"""Event-estimated displacement (preregistration section 6, plan E10).

d_hat is the change, over the frame age, of the centre of the object's post-NMS detection in the frame-withheld pass:
d_hat = c_E(t) - c_E(t - k). s_hat is the square root of that detection's area at t and rho_hat = |d_hat| / s_hat.

  linking     withheld detections with a stored score >= 0.3 (the host's ranking score of contract 3.3) are linked
              across decision times by the registered association (p11.assoc.associate) run without class gating,
              because H2 predicts that the class of the frame-withheld pass is unreliable; the decision times are
              compacted to consecutive indices, so max_gap counts decision times;
  candidates  an object with a withheld row takes the track of the withheld detection whose box has the highest IoU
              (>= 0.5) with its own withheld box; without such a detection, or without a detection of that track at
              the decision time whose frame lies k frames earlier, the candidate uses the age-only rule (linked False)
              and is counted (fallback_k<k>);
  error       each estimate carries the noise of two detections, about sqrt(2) sigma_E per axis at every age, so it
              does not grow with k.

The withheld pass is k_w = 0 in every mode (stream 0 on persistent FAOD cells; that pass carries frame memory, so FAOD
estimates are reported apart). Thresholds on rho_hat are fitted on rho_hat itself; where rho_hat enters a quantity in
true units (a predicted threshold, alpha*), the noise floor is removed first (noise_floor, corrected_rho): the mean
rho_hat^2 of objects with label rho < 0.05, per size bin of s_hat, from training recordings only. Label displacement
defines strata, the oracle and PE3; it never replaces rho_hat in PE4.

numpy only, Python 3.8 compatible.
"""
import numpy as np

from . import analysis as _A
from . import assoc as _assoc
from .candidates import iou_xyxy
from .schema import ARMS

# The registered association (p11.assoc.associate defaults, run class-agnostic): max_log_size_ratio = log(1.6).
DEFAULT = {"score_min": 0.3, "iou_link": 0.5, "withheld_k": 0,
           "assoc": {"gate": 0.75, "max_log_size_ratio": float(np.log(1.6)), "max_gap": 2}}

CAND_COLUMNS = ("rec", "t_idx", "obj", "k", "linked", "dx_hat", "dy_hat", "s_hat", "rho_hat", "det_t", "det_old",
                "track")
DET_BASE_COLUMNS = ("rec", "t_idx", "det", "det_row", "track", "score", "cls", "x1", "y1", "x2", "y2", "s_hat")
_INT = {"t_idx", "obj", "k", "det_t", "det_old", "track", "det", "det_row", "cls"}
_WH = ARMS["withheld"]


def _cfg(cfg):
    """DEFAULT updated by cfg; registration.rho_hat can be passed as it is (keys other than score_min, iou_link,
    withheld_k, ks and assoc are ignored)."""
    out = dict(DEFAULT)
    out["assoc"] = dict(DEFAULT["assoc"])
    for key, val in dict(cfg or {}).items():
        if key == "assoc":
            out["assoc"].update(dict(val or {}))
        elif key in ("score_min", "iou_link", "withheld_k", "ks"):
            out[key] = val
    return out


def _centres(b):
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    return np.stack([(b[:, 0] + b[:, 2]) / 2.0, (b[:, 1] + b[:, 3]) / 2.0], 1)


def _areas_sqrt(b):
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    return np.sqrt(np.clip(b[:, 2] - b[:, 0], 0.0, None) * np.clip(b[:, 3] - b[:, 1], 0.0, None))


def _cxcywh_to_xyxy(b):
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    return np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1)


def _frame_index(sh):
    """Frame index of every label time (lab_frame_idx; else the label times placed among lab_frame_us; else the
    label index itself)."""
    lab_us = np.asarray(sh["lab_us"], dtype=np.int64)
    if "lab_frame_idx" in sh and len(sh["lab_frame_idx"]) == len(lab_us):
        return np.asarray(sh["lab_frame_idx"], dtype=np.int64)
    if "lab_frame_us" in sh and len(sh["lab_frame_us"]):
        return np.searchsorted(np.asarray(sh["lab_frame_us"], dtype=np.int64), lab_us).astype(np.int64)
    return np.arange(len(lab_us), dtype=np.int64)


def _frame_to_label(sh, fidx):
    """{frame index: label index}; when several label times share a frame, the one closest to the frame time
    (the earlier on a tie)."""
    lab_us = np.asarray(sh["lab_us"], dtype=np.int64)
    frame_us = np.asarray(sh["lab_frame_us"], dtype=np.int64) if "lab_frame_us" in sh else None
    out, best = {}, {}
    for j in range(len(lab_us)):
        f = int(fidx[j])
        if frame_us is not None and 0 <= f < len(frame_us):
            gap = abs(int(lab_us[j]) - int(frame_us[f]))
        else:
            gap = 0
        if f not in out or gap < best[f]:
            out[f] = j
            best[f] = gap
    return out


def _ks(sh, cfg):
    """Lags of the estimate: cfg["ks"], else the plan's ks in the meta, else the lags of the lag rows, else 1..4."""
    if cfg.get("ks"):
        return tuple(sorted(set(int(k) for k in cfg["ks"] if int(k) >= 1)))
    plan = sh["meta"].get("plan") if isinstance(sh.get("meta"), dict) else None
    if isinstance(plan, dict) and plan.get("ks"):
        return tuple(sorted(set(int(k) for k in plan["ks"] if int(k) >= 1)))
    if "arm" in sh and len(sh["arm"]):
        kk = np.asarray(sh["k"])[np.asarray(sh["arm"]) == ARMS["lag"]]
        if len(kk):
            return tuple(sorted(set(int(k) for k in kk if int(k) >= 1)))
    return (1, 2, 3, 4)


def withheld_detections(sh, k_w=0, score_min=0.3):
    """Stored detections of the withheld pass (arm withheld, k = k_w) with det_score >= score_min.

    Returns {"t_idx" (n,), "box" (n, 4) x1 y1 x2 y2 float64, "score", "cls", "row" (row in the shard's det arrays),
    "frames" (sorted decision label indices at which the pass was stored, empty frames included; a p11.v1 shard
    without det_frames gives the times of its detections)}. Detections are ordered by decision time, then by their
    row in the shard."""
    empty = {"t_idx": np.zeros(0, np.int64), "box": np.zeros((0, 4)), "score": np.zeros(0),
             "cls": np.zeros(0, np.int64), "row": np.zeros(0, np.int64), "frames": []}
    if "det_t_idx" not in sh:
        return empty
    t = np.asarray(sh["det_t_idx"]).astype(np.int64).reshape(-1)
    a = np.asarray(sh["det_arm"]).astype(np.int64).reshape(-1)
    kk = np.asarray(sh["det_k"]).astype(np.int64).reshape(-1)
    sc = np.asarray(sh["det_score"]).reshape(-1)
    of_pass = (a == _WH) & (kk == int(k_w))
    if "det_frames" in sh:
        fr = np.asarray(sh["det_frames"]).reshape(-1, 3).astype(np.int64)
        frames = set(int(x) for x in fr[(fr[:, 1] == _WH) & (fr[:, 2] == int(k_w)), 0])
    else:
        frames = set()
    frames |= set(int(x) for x in t[of_pass])
    thr = np.asarray(score_min, dtype=sc.dtype if np.issubdtype(sc.dtype, np.floating) else np.float64)
    sel = np.nonzero(of_pass & (sc >= thr))[0]
    sel = sel[np.lexsort((sel, t[sel]))]
    return {"t_idx": t[sel], "box": np.asarray(sh["det_box"], dtype=np.float64).reshape(-1, 4)[sel],
            "score": np.asarray(sc[sel], dtype=np.float64), "cls": np.asarray(sh["det_cls"]).astype(np.int64)[sel],
            "row": sel.astype(np.int64), "frames": sorted(frames)}


def _finish(cols, order):
    out = {}
    for c in order:
        v = cols[c]
        if c == "rec":
            out[c] = np.asarray(v, dtype=str)
        elif c == "linked":
            out[c] = np.asarray(v, dtype=bool)
        elif c in _INT:
            out[c] = np.asarray(v, dtype=np.int64)
        else:
            out[c] = np.asarray(v, dtype=np.float64)
    return out


def det_columns(ks):
    """Column names of the det table for the lags ks."""
    ks = [int(k) for k in ks]
    return DET_BASE_COLUMNS + tuple("rho_hat_k{}".format(k) for k in ks) + \
        tuple("dx_hat_k{}".format(k) for k in ks) + tuple("dy_hat_k{}".format(k) for k in ks)


def estimate(sh, cfg=None):
    """Event-estimated displacement of one shard.

    Returns {"cand": table (CAND_COLUMNS: rec, t_idx, obj, k, linked, dx_hat, dy_hat, s_hat, rho_hat, det_t,
    det_old, track), "det": table (det_columns(ks): every kept withheld detection with its track, score, class, box,
    s_hat and, per lag, rho_hat_k<k>, dx_hat_k<k>, dy_hat_k<k>, nan when the track has no detection at the earlier
    decision time), "log": {"candidates_k<k>", "linked_k<k>", "fallback_k<k>", "candidates", "no_det_t",
    "detections", "decision_times", "tracks"}}.

    det_t and det_old index rows of the det table of this shard (-1 when absent). s_hat is set whenever det_t exists
    (also at lags without a link); rho_hat, dx_hat and dy_hat only when linked. rec is canonical."""
    c = _cfg(cfg)
    meta = sh["meta"]
    rec = _A.canonical_rec(meta["rec"])
    lab_us = np.asarray(sh["lab_us"], dtype=np.int64)
    fidx = _frame_index(sh)
    f2l = _frame_to_label(sh, fidx)
    ks = _ks(sh, c)
    k_w = int(c["withheld_k"])
    wd = withheld_detections(sh, k_w, float(c["score_min"]))
    frames = sorted(wd["frames"], key=lambda t: (int(lab_us[t]), int(t)))
    pos = {int(t): i for i, t in enumerate(frames)}
    n = len(wd["t_idx"])
    if n:
        comp = np.asarray([pos[int(t)] for t in wd["t_idx"]], dtype=np.int64)
        times = lab_us[np.asarray(frames, dtype=np.int64)]
        track = np.asarray(_assoc.associate(times, comp, wd["box"], np.zeros(n, np.int64), **c["assoc"]),
                           dtype=np.int64)
    else:
        track = np.zeros(0, np.int64)
    by_tt = {}
    for i in range(n):
        by_tt[(int(track[i]), int(wd["t_idx"][i]))] = i
    det_by_t = {}
    for i in range(n):
        det_by_t.setdefault(int(wd["t_idx"][i]), []).append(i)
    cen = _centres(wd["box"])
    s_det = _areas_sqrt(wd["box"])
    nan = float("nan")

    def earlier(t, k):
        """Decision label index whose frame lies k frames before the frame of t, or -1."""
        j = f2l.get(int(fidx[int(t)]) - int(k), -1)
        return j if j in pos else -1

    def link(i, k):
        """(det_old, dx, dy, rho) of detection i at lag k."""
        j = earlier(wd["t_idx"][i], k)
        o = by_tt.get((int(track[i]), j), -1) if j >= 0 else -1
        if o < 0:
            return -1, nan, nan, nan
        d = cen[i] - cen[o]
        s = s_det[i]
        rho = float(np.hypot(d[0], d[1]) / s) if s > 0 else nan
        return o, float(d[0]), float(d[1]), rho

    dcols = {col: [] for col in det_columns(ks)}
    links = {}
    for i in range(n):
        b = wd["box"][i]
        dcols["rec"].append(rec)
        dcols["t_idx"].append(int(wd["t_idx"][i]))
        dcols["det"].append(i)
        dcols["det_row"].append(int(wd["row"][i]))
        dcols["track"].append(int(track[i]))
        dcols["score"].append(float(wd["score"][i]))
        dcols["cls"].append(int(wd["cls"][i]))
        for name, v in zip(("x1", "y1", "x2", "y2"), b):
            dcols[name].append(float(v))
        dcols["s_hat"].append(float(s_det[i]))
        for k in ks:
            o, dx, dy, rho = link(i, k)
            links[(i, k)] = (o, dx, dy, rho)
            dcols["rho_hat_k{}".format(k)].append(rho)
            dcols["dx_hat_k{}".format(k)].append(dx)
            dcols["dy_hat_k{}".format(k)].append(dy)
    det = _finish(dcols, det_columns(ks))

    ccols = {col: [] for col in CAND_COLUMNS}
    log = {}
    for k in ks:
        for key in ("candidates", "linked", "fallback"):
            log["{}_k{}".format(key, k)] = 0
    n_cand = no_det = 0
    if "arm" in sh and len(sh["arm"]):
        arm = np.asarray(sh["arm"]).astype(np.int64)
        kk = np.asarray(sh["k"]).astype(np.int64)
        rows = np.nonzero((arm == _WH) & (kk == k_w))[0]
        t_rows = np.asarray(sh["t_idx"]).astype(np.int64)
        o_rows = np.asarray(sh["obj"]).astype(np.int64)
        boxes = _cxcywh_to_xyxy(np.asarray(sh["box"], dtype=np.float64)[rows]) if len(rows) else np.zeros((0, 4))
    else:
        rows = np.zeros(0, np.int64)
        t_rows = o_rows = np.zeros(0, np.int64)
        boxes = np.zeros((0, 4))
    seen = set()
    link_iou = float(c["iou_link"])
    for qi, q in enumerate(rows):
        t, ob = int(t_rows[q]), int(o_rows[q])
        if (t, ob) in seen:
            continue
        seen.add((t, ob))
        n_cand += 1
        di = det_by_t.get(t, [])
        det_t = -1
        if di:
            ious = iou_xyxy(boxes[qi][None], wd["box"][di])[0]
            m = int(np.argmax(ious))
            if ious[m] >= link_iou:
                det_t = int(di[m])
        if det_t < 0:
            no_det += 1
        for k in ks:
            log["candidates_k{}".format(k)] += 1
            if det_t >= 0:
                o, dx, dy, rho = links[(det_t, k)]
            else:
                o, dx, dy, rho = -1, nan, nan, nan
            linked = o >= 0 and np.isfinite(rho)
            log["linked_k{}".format(k) if linked else "fallback_k{}".format(k)] += 1
            ccols["rec"].append(rec)
            ccols["t_idx"].append(t)
            ccols["obj"].append(ob)
            ccols["k"].append(int(k))
            ccols["linked"].append(bool(linked))
            ccols["dx_hat"].append(dx if linked else nan)
            ccols["dy_hat"].append(dy if linked else nan)
            ccols["s_hat"].append(float(s_det[det_t]) if det_t >= 0 else nan)
            ccols["rho_hat"].append(rho if linked else nan)
            ccols["det_t"].append(det_t)
            ccols["det_old"].append(o if linked else -1)
            ccols["track"].append(int(track[det_t]) if det_t >= 0 else -1)
    log.update(candidates=n_cand, no_det_t=no_det, detections=int(n), decision_times=len(frames),
               tracks=int(len(set(track.tolist()))))
    return {"cand": _finish(ccols, CAND_COLUMNS), "det": det, "log": log}


def _concat_tables(tables, order=None):
    tables = [t for t in tables if t is not None]
    if not tables:
        return {}
    cols = list(order) if order is not None else []
    if order is None:
        for t in tables:
            for c in t:
                if c not in cols:
                    cols.append(c)
    out = {}
    for c in cols:
        parts = []
        for t in tables:
            n = len(next(iter(t.values()))) if t else 0
            if c in t:
                parts.append(np.asarray(t[c]))
            elif c == "rec":
                parts.append(np.full(n, "", dtype=str))
            elif c in _INT:
                parts.append(np.full(n, -1, dtype=np.int64))
            else:
                parts.append(np.full(n, np.nan))
        out[c] = np.concatenate(parts) if parts else np.zeros(0)
    return out


def concat(estimates):
    """One estimate from several (one per shard of a cell): tables concatenated (det columns of other lags filled
    with nan), log counts summed. det_t and det_old keep their per-shard meaning (rows of that recording's det
    table, the column "det")."""
    ests = [e for e in estimates if e is not None]
    log = {}
    for e in ests:
        for k, v in (e.get("log") or {}).items():
            log[k] = log.get(k, 0) + int(v)
    return {"cand": _concat_tables([e["cand"] for e in ests], CAND_COLUMNS) if ests else {},
            "det": _concat_tables([e["det"] for e in ests]) if ests else {}, "log": log}


# --------------------------------------------------------------------------------------- joins, floor, diagnostics
def join_geometry(cand, geo, columns=("rho", "s", "speed", "dx", "dy", "d")):
    """Label geometry (analysis.label_geometry) of every candidate row, joined on (rec, t_idx, obj = row, k);
    missing rows give nan. Returns {column: (n,) float64} plus "has_geo" (bool)."""
    n = len(cand["k"]) if cand else 0
    key = {}
    if geo and len(geo.get("k", [])):
        for i, (r, t, row, k) in enumerate(zip(geo["rec"], geo["t_idx"], geo["row"], geo["k"])):
            key[(str(r), int(t), int(row), int(k))] = i
    idx = np.full(n, -1, dtype=np.int64)
    for i in range(n):
        idx[i] = key.get((str(cand["rec"][i]), int(cand["t_idx"][i]), int(cand["obj"][i]), int(cand["k"][i])), -1)
    has = idx >= 0
    if "has_disp" in (geo or {}):
        hd = np.zeros(n, bool)
        hd[has] = np.asarray(geo["has_disp"], dtype=bool)[idx[has]]
        has = has & hd
    out = {"has_geo": has}
    for c in columns:
        v = np.full(n, np.nan)
        if geo and c in geo and has.any():
            v[has] = np.asarray(geo[c], dtype=np.float64)[idx[has]]
        out[c] = v
    return out


def _size_bin(s, size_edges):
    """Bin of s among the edges (-inf, e0), [e0, e1), ..., [e_last, inf); nan gives -1."""
    s = np.asarray(s, dtype=np.float64)
    e = np.asarray(sorted(float(x) for x in (size_edges or [])), dtype=np.float64)
    b = np.searchsorted(e, s, side="right").astype(np.int64)
    return np.where(np.isfinite(s), b, -1)


def noise_floor(cand, geo, size_edges, train_recs, rho_max=0.05):
    """Noise floor of rho_hat per size bin: the mean rho_hat^2 of linked candidates of the training recordings whose
    label rho (same object, decision time and lag) is below rho_max, per bin of s_hat (edges size_edges, so
    len(size_edges) + 1 bins). A bin without such rows takes the floor of the nearest bin with rows (the smaller
    sizes on a tie); without any row every floor is 0 (nothing to remove). Returns {bin: floor}."""
    nb = len(list(size_edges or [])) + 1
    train = set(str(r) for r in train_recs)
    if not cand or not len(cand.get("k", [])):
        return {b: 0.0 for b in range(nb)}
    g = join_geometry(cand, geo, columns=("rho",))
    rh = np.asarray(cand["rho_hat"], dtype=np.float64)
    ok = np.asarray(cand["linked"], dtype=bool) & np.isfinite(rh) & g["has_geo"] & (g["rho"] < float(rho_max))
    ok &= np.asarray([str(r) in train for r in cand["rec"]], dtype=bool)
    sb = _size_bin(cand["s_hat"], size_edges)
    ok &= sb >= 0
    sums = np.bincount(sb[ok], weights=rh[ok] ** 2, minlength=nb)[:nb]
    cnt = np.bincount(sb[ok], minlength=nb)[:nb]
    have = np.nonzero(cnt > 0)[0]
    out = {}
    for b in range(nb):
        if cnt[b] > 0:
            out[b] = float(sums[b] / cnt[b])
        elif len(have):
            near = have[np.argmin(np.abs(have - b) * 2 + (have > b))]
            out[b] = float(sums[near] / cnt[near])
        else:
            out[b] = 0.0
    return out


def corrected_rho(rho_hat, s_hat, floor, size_edges):
    """sqrt(max(rho_hat^2 - floor[bin(s_hat)], 0)); floor is the dict of noise_floor (or a list by bin). nan
    rho_hat or s_hat gives nan."""
    rh = np.asarray(rho_hat, dtype=np.float64)
    sb = _size_bin(s_hat, size_edges)
    nb = len(list(size_edges or [])) + 1
    fl = np.asarray([float(floor[b]) for b in range(nb)], dtype=np.float64)
    f = np.where(sb >= 0, fl[np.clip(sb, 0, nb - 1)], np.nan)
    with np.errstate(invalid="ignore"):
        out = np.sqrt(np.maximum(rh ** 2 - f, 0.0))
    return np.where(np.isfinite(rh) & np.isfinite(f), out, np.nan)


def _avg_ranks(x):
    """Ranks 1..n with ties given their average rank."""
    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    _, first, inv, counts = np.unique(xs, return_index=True, return_inverse=True, return_counts=True)
    avg = first + (counts - 1) / 2.0 + 1.0
    r = np.empty(len(x), dtype=np.float64)
    r[order] = avg[inv]
    return r


def spearman(x, y):
    """Spearman rank correlation (average ranks for ties) of the finite pairs; nan with fewer than 3 pairs or no
    variation."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return float("nan")
    rx, ry = _avg_ranks(x[ok]), _avg_ranks(y[ok])
    rx -= rx.mean()
    ry -= ry.mean()
    den = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / den) if den > 0 else float("nan")


def _medians(values, groups):
    out = {}
    v = np.asarray(values, dtype=np.float64)
    g = np.asarray(groups)
    for gv in sorted(set(g.tolist())):
        m = (g == gv) & np.isfinite(v)
        out[str(gv)] = {"median": float(np.median(v[m])) if m.any() else float("nan"), "n": int(m.sum())}
    return out


def diagnostics(cand, geo, speed_edges, size_edges):
    """Diagnostics of rho_hat against label geometry (preregistration section 7, secondary).

    Candidates are joined with the label geometry on (rec, t_idx, obj = row, k). Returns {"link_rate_by_speed":
    {bin: {"n", "linked", "fallback", "rate"}} over label speed (px/ms, edges speed_edges), "no_geometry" (candidates
    without a label displacement), "spearman" (rho_hat against label rho, linked rows), "rel_err" and "angle_err_deg"
    (medians of |rho_hat - rho| / rho and of the angle between d_hat and the label displacement) by "speed", "size"
    (label s, edges size_edges) and "k", "rms_rel_err" (sqrt of the mean of |d_hat - d|^2 / s^2, overall and by k),
    "n_linked", "n"}."""
    n = len(cand["k"]) if cand else 0
    if not n:
        return {"n": 0, "n_linked": 0, "link_rate_by_speed": {}, "no_geometry": 0, "spearman": float("nan"),
                "rel_err": {}, "angle_err_deg": {}, "rms_rel_err": {"all": float("nan")}}
    g = join_geometry(cand, geo)
    linked = np.asarray(cand["linked"], dtype=bool)
    has = g["has_geo"]
    sp_bin = np.where(has, np.searchsorted(np.asarray(sorted(speed_edges), dtype=np.float64), g["speed"],
                                           side="right"), -1)
    rates = {}
    for b in sorted(set(sp_bin[has].tolist())):
        m = has & (sp_bin == b)
        nl = int((m & linked).sum())
        rates[str(int(b))] = {"n": int(m.sum()), "linked": nl, "fallback": int(m.sum()) - nl,
                              "rate": float(nl / m.sum()) if m.sum() else float("nan")}
    rh = np.asarray(cand["rho_hat"], dtype=np.float64)
    use = linked & has & np.isfinite(rh)
    rho = g["rho"]
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.where(use & (rho > 0), np.abs(rh - rho) / rho, np.nan)
        dxh, dyh = np.asarray(cand["dx_hat"], dtype=np.float64), np.asarray(cand["dy_hat"], dtype=np.float64)
        na = np.hypot(dxh, dyh) * np.hypot(g["dx"], g["dy"])
        cosang = np.where(na > 0, (dxh * g["dx"] + dyh * g["dy"]) / na, np.nan)
        ang = np.where(use, np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0))), np.nan)
        err2 = np.where(use & (g["s"] > 0), ((dxh - g["dx"]) ** 2 + (dyh - g["dy"]) ** 2) / g["s"] ** 2, np.nan)
    size_bin = _size_bin(g["s"], size_edges)
    kk = np.asarray(cand["k"]).astype(np.int64)
    groups = {"speed": sp_bin, "size": size_bin, "k": kk}
    rms = {"all": float(np.sqrt(np.nanmean(err2))) if np.isfinite(err2).any() else float("nan")}
    for k in sorted(set(kk.tolist())):
        m = (kk == k) & np.isfinite(err2)
        rms["k{}".format(k)] = float(np.sqrt(err2[m].mean())) if m.any() else float("nan")
    return {"n": int(n), "n_linked": int(linked.sum()), "link_rate_by_speed": rates,
            "no_geometry": int((~has).sum()), "spearman": spearman(rh[use], rho[use]),
            "rel_err": {name: _medians(rel, grp) for name, grp in groups.items()},
            "angle_err_deg": {name: _medians(ang, grp) for name, grp in groups.items()},
            "rms_rel_err": rms, "speed_edges": [float(x) for x in sorted(speed_edges)],
            "size_edges": [float(x) for x in sorted(size_edges or [])]}
