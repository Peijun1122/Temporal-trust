"""AP by frame age from stored probe shards: the AP protocol of the recovered-accuracy analysis (xcal/aprec.py,
xscripts/xap_run.py) and of the baselines (xcal/baselines.py, xscripts/xbase_run.py). This module does no I/O.

Per recording, ap_tables(sh, ks, st, scen) takes one shard as p11.schema.load_shard returns it (LAB_KEYS and DET_KEYS
name its label and detection arrays) and returns apeval.match_tables for the sync pass (age 0) and every probed lag
with a stored pass, on the decision times stored for every one of these passes (apeval.common_frames), and one table
per scenario of scenarios(): frame-rate divisor m in 1..4 and extra latency L in 0..1 frames, kept when every age
L..L+m-1 was probed; decision time t takes the pass of age L + (frame index of t mod m). settings(criteria, dataset)
gives the thresholds and the AP size filter (AP_FILTER) of a dataset; shard_ks lists the probed lags of a shard.

Across recordings, merge_tables merges the per-recording tables (exact: the same AP as one match_tables call over all
items in recording order) and ap_jackknife gives mAP and AP50 (apeval.ap_from_tables) with the leave-one-recording-out
values by zero weights. values_iv turns a full value and its leave-one-out values into a delete-one-recording
jackknife-t interval (p11.stats); clean_iv reduces such an interval to the keys IV_KEYS.

Units: px of the evaluation grid, ages in frame intervals; det_box and lab_box are xyxy. Python 3.8 compatible; numpy
and p11 only.
"""
import numpy as np

from p11 import apeval, schema, stats

SYNC = schema.ARMS["sync"]
LAG = schema.ARMS["lag"]
M_VALUES = (1, 2, 3, 4)
L_VALUES = (0, 1)
AP_METRICS = ("mAP", "AP50")
# AP size filters per dataset: PKU filters ground truth only, DSEC both sides
AP_FILTER = {"pku": dict(min_side=5.0, min_diag=0.0, filter_dets=False), "dsec": dict(min_side=10.0, min_diag=30.0),
             "dsec640": dict(min_side=20.0, min_diag=60.0)}  # DSEC-Det at 640 x 480: twice 10 and 30
IV_KEYS = ("est", "lo", "hi", "se", "df", "level", "R", "n_ok", "status")
LAB_KEYS = ("lab_us", "lab_t_idx", "lab_row", "lab_box", "lab_cls", "lab_track", "lab_track_probe", "lab_frame_us",
            "lab_frame_idx", "lab_eval", "lab_decision", "lab_ign_box", "lab_ign_t_idx")
DET_KEYS = ("det_t_idx", "det_box", "det_score", "det_cls", "det_arm", "det_k", "det_frames")


# --------------------------------------------------------------------------------------------- settings and meta
def settings(criteria, dataset):
    """Thresholds of the monitor for one dataset key (pku, dsec) from the criteria file (KeyError when one is
    missing). label_match_iou = label.association.fallback_iou (0.5, the IoU rule of version 1)."""
    lf, lab = criteria["label_free"], criteria["label"]
    st = lab["strata"][dataset]
    min_side = float(lab["min_side_px"][dataset])
    return dict(dataset=str(dataset), score_min=float(lf["score_min"]), dedupe_iou=float(lf["dedupe_iou"]),
                pass_match_iou=float(lf["partner_match"]["fallback_iou"]["lag"]),
                label_match_iou=float(lab["association"]["fallback_iou"]),
                min_side_px=min_side, fast_rho_int=float(st["fast_rho_per_interval"]), min_rho=float(lab["min_rho"]),
                level=float(criteria["statistics"]["level"]),
                ap_filter=dict(AP_FILTER.get(str(dataset), dict(min_side=min_side, min_diag=0.0))))


def _int_list(v):
    if v is None:
        return []
    if isinstance(v, str):
        v = [x for x in v.replace(" ", "").split(",") if x]
    try:
        return sorted(set(int(x) for x in v))
    except (TypeError, ValueError):
        return []


def shard_ks(sh):
    """Probed lags k >= 1: meta['ks'], else meta['plan']['ks'], else the lag passes of det_frames, else the lag rows."""
    meta = sh["meta"]
    for v in (meta.get("ks"), (meta.get("plan") or {}).get("ks")):
        ks = [k for k in _int_list(v) if k >= 1]
        if ks:
            return ks
    if "det_frames" in sh and len(sh["det_frames"]):
        fr = np.asarray(sh["det_frames"]).reshape(-1, 3)
        ks = sorted(set(int(k) for a, k in zip(fr[:, 1], fr[:, 2]) if int(a) == LAG and int(k) >= 1))
        if ks:
            return ks
    if "arm" in sh and len(sh["arm"]):
        arm, kk = np.asarray(sh["arm"]).astype(np.int64), np.asarray(sh["k"]).astype(np.int64)
        return sorted(set(int(k) for k in kk[(arm == LAG) & (kk >= 1)]))
    return []


def frame_index(sh):
    """Frame index of every label time: lab_frame_idx, else the nearest lab_frame_us entry, else the label index."""
    lab_us = np.asarray(sh["lab_us"]).astype(np.int64)
    if "lab_frame_idx" in sh and len(sh["lab_frame_idx"]) == len(lab_us):
        return np.asarray(sh["lab_frame_idx"]).astype(np.int64)
    if "lab_frame_us" in sh and len(sh["lab_frame_us"]):
        fu = np.asarray(sh["lab_frame_us"]).astype(np.int64)
        j = np.clip(np.searchsorted(fu, lab_us), 0, len(fu) - 1)
        jm = np.clip(j - 1, 0, len(fu) - 1)
        return np.where(np.abs(fu[jm] - lab_us) < np.abs(fu[j] - lab_us), jm, j).astype(np.int64)
    return np.arange(len(lab_us), dtype=np.int64)


def num_classes(sh):
    """Number of classes: meta['num_classes'] and every class index that occurs in lab_cls or det_cls."""
    n = int(sh["meta"].get("num_classes", 0) or 0)
    for key in ("lab_cls", "det_cls"):
        if key in sh and len(sh[key]):
            n = max(n, int(np.max(sh[key])) + 1)
    return max(n, 1)


# --------------------------------------------------------------------------------------------- frame-age scenarios
def scenarios(ages_available, m_values=M_VALUES, l_values=L_VALUES):
    """[(key 'm{m}_L{L}', m, L)] whose ages L..L+m-1 were all probed (age 0 = sync); with lags 1..K probed this is the
    rule L + m - 1 <= K."""
    av = set(int(a) for a in ages_available)
    out = []
    for m in m_values:
        for L in l_values:
            if all(a in av for a in range(int(L), int(L) + int(m))):
                out.append(("m{}_L{}".format(int(m), int(L)), int(m), int(L)))
    return out


# --------------------------------------------------------------------------------------------- AP
def ap_tables(sh, ks, st, scen):
    """Per-recording apeval.match_tables: 'age{a}' for age 0 (sync) and every probed lag with a stored pass, and one
    per scenario key (the item of pass a(t) at each decision time), on the decision times stored for every one of
    these passes. Returns (tables, info)."""
    tables = {}
    info = {"n_common_frames": 0, "ap_ages": [], "missing_passes": []}
    if "det_t_idx" not in sh or "det_frames" not in sh:
        return tables, info
    fr = np.asarray(sh["det_frames"]).reshape(-1, 3)
    present = set((int(a), int(k)) for _, a, k in fr)
    if (SYNC, 0) not in present:
        info["missing_passes"] = ["sync"]
        return tables, info
    ages = [0] + [int(k) for k in ks if (LAG, int(k)) in present]
    info["missing_passes"] = ["lag{}".format(k) for k in ks if (LAG, int(k)) not in present]
    passes = [("sync", 0)] + [("lag", a) for a in ages[1:]]
    common = apeval.common_frames([sh], passes)
    if not common:
        return tables, info
    C = num_classes(sh)
    items = {}
    for a, (arm, k) in zip(ages, passes):
        items[a] = dict((it["t_idx"], it) for it in apeval.image_items([sh], arm, k, frames=common,
                                                                         ap_filter=st["ap_filter"]))
    lab_us = np.asarray(sh["lab_us"]).astype(np.int64)
    times = sorted(set(t for _, t in common), key=lambda t: (int(lab_us[t]), t))
    for a in ages:
        tables["age{}".format(a)] = apeval.match_tables([items[a][t] for t in times], C)
    fidx = frame_index(sh)
    for key, m, L in scen:
        if any(a not in items for a in range(L, L + m)):
            continue
        sel = [L + int(fidx[t]) % m for t in times]
        tables[key] = apeval.match_tables([items[a][t] for a, t in zip(sel, times)], C)
    info.update(n_common_frames=len(times), ap_ages=ages, num_classes=C)
    return tables, info


def merge_tables(parts):
    """Merge per-recording apeval.match_tables outputs (in the wanted recording order) into one table. Detection keys
    are offset per part, so ties after the score keep the order recording, image, detection index, and AP equals one
    match_tables call over all items in the same recording order. None for no parts."""
    parts = [p for p in parts if p is not None]
    if not parts:
        return None
    thrs = np.asarray(parts[0]["thrs"], dtype=np.float64)
    recs, npos, dets, n_images = [], {}, {}, {}
    offset = 0
    for p in parts:
        if not np.array_equal(np.asarray(p["thrs"], dtype=np.float64), thrs):
            raise ValueError("merge_tables: IoU thresholds differ between parts")
        for r in p["recs"]:
            if r in n_images:
                raise ValueError("merge_tables: recording {} occurs in two parts".format(r))
            recs.append(r)
            n_images[r] = int(p["n_images"].get(r, 0))
        for key, n in p["npos"].items():
            npos[key] = npos.get(key, 0) + int(n)
        top = -1
        for key, d in p["dets"].items():
            if key in dets:
                raise ValueError("merge_tables: detections of {} occur in two parts".format(key))
            kk = np.asarray(d["key"], dtype=np.int64)
            dets[key] = {"score": d["score"], "key": kk + offset, "tp": d["tp"], "ign": d["ign"]}
            if len(kk):
                top = max(top, int(kk.max()))
        offset += top + 1
    return dict(thrs=thrs, num_classes=max(int(p["num_classes"]) for p in parts), recs=recs, npos=npos, dets=dets,
                n_images=n_images)


def ap_jackknife(tables):
    """mAP and AP50 (fractions) of merged tables with the leave-one-recording-out values (zero weights, exact)."""
    recs = sorted(tables["recs"])
    full = apeval.ap_from_tables(tables)
    loo = [apeval.ap_from_tables(tables, {r: 0.0}) for r in recs]
    return dict(recs=recs, full=dict((m, _f(full[m])) for m in AP_METRICS),
                loo=dict((m, [_f(x[m]) for x in loo]) for m in AP_METRICS), n_images=int(full["n_images"]),
                n_gt=float(full["n_gt"]))


# --------------------------------------------------------------------------------------------- intervals
def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def clean_iv(iv, n=None):
    """The p11.stats jackknife dict reduced to est, lo, hi, se, df, level, R, n_ok, status (+ why when not ok, + n)."""
    out = dict((k, iv.get(k)) for k in IV_KEYS)
    for k in ("est", "lo", "hi", "se"):
        out[k] = _f(out[k])
    if out.get("status") != "ok" and iv.get("why"):
        out["why"] = str(iv["why"])
    if n is not None:
        out["n"] = int(n)
    return out


def values_iv(full, loo, level=0.95, n=None):
    """Jackknife-t interval from a full-data value and its leave-one-out values."""
    return clean_iv(stats.jackknife_values(full, np.asarray(loo, dtype=np.float64), level=level), n=n)

