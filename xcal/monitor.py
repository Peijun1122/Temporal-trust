"""Exploratory monitor P2 of the xcal pilot, not a gate (xcal contract section 11, WP-C): confidence monitors of frame
staleness, AP by frame age, two-clock re-scoring and new-object recall, computed from stored probe shards.

Run through the script (this module does no I/O):
  python xscripts/xmon_run.py [--cells a,b] [--explore-config config/explore.yaml]
         [--criteria config/xcal_criteria.yaml] [--out DIR] [--workers N] [--recs a,b] [--registration DIR]
         [--no-registration-check]

Per recording, recording_summary(sh, dataset, criteria) takes one shard as p11.schema.load_shard returns it (keys
SHARD_KEYS) and returns picklable per-recording sums and match tables:
 1. Confidence monitors. Raw candidate rows (arm, k, obj, objness, cls_scores): every lag-k row (arm lag, k; on
    persistent cells the row of stream k) is paired with the sync row of the same (t_idx, obj). Signals: objectness
    (a pair with a nan objectness is skipped; CAFR has none), top normalized class probability max p / sum p, and the
    negative entropy sum p log p of the normalized class probabilities p / sum p. Detections: the score of a sync
    detection vs the score of its lag-k partner (sync detections with det_score >= score_min, class-agnostic
    de-duplication at dedupe_iou, greedy unique max-IoU matching to every detection of the lag-k pass at the lag IoU
    of the criteria, label_free.partner_match.fallback_iou.lag = 0.5: the IoU rule of contract version 1, kept for
    this non-gating monitor; the motion-gated partners of contract 3.2 version 2 need track speeds and are used by
    xcal/timing.py only). Paired AUROC per k = mean over pairs of 1[x_sync > x_lag] + 0.5 * 1[x_sync == x_lag]: 0.5 is a
    blind monitor, above 0.5 means the stale frame lowers the signal. Population: label-moving objects, i.e. pairs
    whose object has an analysis.measure() lag-k row with total rho >= min_rho (0.10); a detection pair reaches its
    object through the label matched to the sync detection (contract 3.6 label objects: lab_eval 1, min side >=
    min_side_px; greedy unique max IoU >= label.association.fallback_iou = 0.5, the version-1 label rule kept for
    this non-gating monitor; the motion-gated label association of contract 3.6 version 3 is xcal/timing.py's).
    Strata: all (= moving) and fast (moving and rho / k >=
    fast_rho_per_interval of the dataset). Extra signal det_score_or_miss: as det_score, but a sync detection without
    a lag-k partner enters with lag score 0.
 2. AP by frame age: apeval.image_items for (sync, 0) and (lag, k) on the decision times stored for every probed pass
    (apeval.common_frames), apeval.match_tables per recording. The caller merges the recordings (merge_tables, exact:
    same AP as one match_tables call over all items in recording order) and gets mAP and AP50 from
    apeval.ap_from_tables with a recording jackknife by zero weights (ap_jackknife).
 3. Two-clock re-scoring: scenarios (m, L), frame-rate divisor m in 1..4 and extra latency L in 0..1 frames, kept when
    every age L..L+m-1 was probed (the contract's L + m - 1 <= K for lags 1..K). Decision time t gets age
    a(t) = L + (lab_frame_idx[t] mod m), age 0 being the sync pass. Pooled mAP and AP50 over that mixture of passes,
    and the along-track lag in ms from measure() rows: -par / max(speed, 1e-9) of the lag row at k = a(t), and at
    age 0 -par_sync / max(speed, 1e-9) of the k = 1 row (the k = 1 geometry, as contract 3.6 does for age 0). The
    population is the same in every scenario: objects whose k = 1 row is moving (rho >= min_rho), so a ranking change
    reflects the clock, not a change of objects. lag_abs_ms = mean absolute lag (ranked), lag_ms = mean signed lag
    (positive = the box sits behind the label along the motion). Decision times per age are counted (age_counts):
    on stride-2 cells lab_frame_idx mod 2 is constant, so some mixtures degenerate; ages_missing shows it.
 4. New-object recall: label objects (contract 3.6 filter) whose track's first label time (analysis.recording_tracks;
    id -1 skipped) is later than lab_frame_us[lab_frame_idx[t] - k] + 2 ms. Recall at IoU >= 0.5 (the label IoU
    above) of the lag-k pass vs the sync pass at the decision times where both passes are stored: detections with
    det_score >= score_min, class-agnostic greedy unique max-IoU matching against every label object at t.
Across recordings, cell_summary gives delete-one-recording jackknife-t intervals (p11.stats, level from the criteria)
of ratios of per-recording sums (recordings without rows are left out, as p11.report does); rankings ranks the cells
per scenario by AP50 (higher first) and by lag_abs_ms (lower first, ties by cell name) and ranking_change reports the
changes relative to (m=1, L=0) on the cells ranked in both.

Units: px of the evaluation grid, ms, ages in frame intervals; det_box and lab_box are xyxy, the row box is cxcywh
(not used here). Python 3.8 compatible; numpy, the standard library and p11 only.
"""
import math

import numpy as np

from p11 import analysis as A
from p11 import apeval, schema, stats

EPS = 1e-9
CRITERIA_SCHEMA = "xcal.criteria.v2"  # the criteria version the monitor reads (xscripts/xmon_run.py checks it)
SYNC = schema.ARMS["sync"]
LAG = schema.ARMS["lag"]
ROW_SIGNALS = ("objectness", "top_prob", "neg_entropy")
DET_SIGNALS = ("det_score", "det_score_or_miss")
SIGNALS = ROW_SIGNALS + DET_SIGNALS
STRATA = ("all", "fast")
M_VALUES = (1, 2, 3, 4)
L_VALUES = (0, 1)
BASE_SCENARIO = "m1_L0"
NEW_OBJECT_TOL_US = 2000
AP_METRICS = ("mAP", "AP50")
# registration.ap_filter of config/analysis.yaml (frozen 2026-11-26): PKU filters ground truth only, DSEC both sides
AP_FILTER = {"pku": dict(min_side=5.0, min_diag=0.0, filter_dets=False), "dsec": dict(min_side=10.0, min_diag=30.0),
             "dsec640": dict(min_side=20.0, min_diag=60.0)}  # DSEC-Det at 640 x 480: twice 10 and 30
IV_KEYS = ("est", "lo", "hi", "se", "df", "level", "R", "n_ok", "status")
LAB_KEYS = ("lab_us", "lab_t_idx", "lab_row", "lab_box", "lab_cls", "lab_track", "lab_track_probe", "lab_frame_us",
            "lab_frame_idx", "lab_eval", "lab_decision", "lab_ign_box", "lab_ign_t_idx")
DET_KEYS = ("det_t_idx", "det_box", "det_score", "det_cls", "det_arm", "det_k", "det_frames")
SHARD_KEYS = tuple(schema.ROW_FIELDS) + tuple(schema.OPTIONAL_ROW_FIELDS) + ("cls_scores",) + LAB_KEYS + DET_KEYS
_EMPTY = np.zeros(0, np.int64)


# --------------------------------------------------------------------------------------------- settings and meta
def settings(criteria, dataset):
    """Thresholds of the monitor for one dataset key (pku, dsec) from the criteria file (schema CRITERIA_SCHEMA;
    KeyError when one is missing). label_match_iou = label.association.fallback_iou (0.5, the IoU rule of version 1)."""
    lf, lab = criteria["label_free"], criteria["label"]
    st = lab["strata"][dataset]
    min_side = float(lab["min_side_px"][dataset])
    return dict(dataset=str(dataset), score_min=float(lf["score_min"]), dedupe_iou=float(lf["dedupe_iou"]),
                pass_match_iou=float(lf["partner_match"]["fallback_iou"]["lag"]),
                label_match_iou=float(lab["association"]["fallback_iou"]),
                min_side_px=min_side, fast_rho_int=float(st["fast_rho_per_interval"]), min_rho=float(lab["min_rho"]),
                level=float(criteria["statistics"]["level"]),
                ap_filter=dict(AP_FILTER.get(str(dataset), dict(min_side=min_side, min_diag=0.0))))


def cell_role(criteria, cell):
    """'primary', 'negative_control' or 'exploratory' from the criteria's cells block; 'other' for any other cell."""
    cells = (criteria or {}).get("cells") or {}
    if cell in list((cells.get("primary") or {}).values()):
        return "primary"
    if cell in list(cells.get("negative_controls") or []):
        return "negative_control"
    if cell in list(cells.get("exploratory") or []):
        return "exploratory"
    return "other"


def shard_mode(meta):
    """Probe mode of a shard (step when absent, as p11.analysis assumes)."""
    m = meta.get("mode") if isinstance(meta, dict) else None
    return m if m in ("step", "persistent", "stateless") else "step"


def shard_stride(meta):
    """The probe's real stride: meta['stride'], else meta['plan']['stride'], else 1."""
    s = meta.get("stride")
    if s is None:
        s = (meta.get("plan") or {}).get("stride", 1)
    try:
        return int(s)
    except (TypeError, ValueError):
        return 1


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


def interval_ms(sh):
    """Frame interval in ms: meta['frame_interval_us'] / 1000, else the median spacing of lab_frame_us."""
    v = sh["meta"].get("frame_interval_us")
    if v:
        return float(v) / 1000.0
    if "lab_frame_us" in sh and len(sh["lab_frame_us"]) > 1:
        return float(np.median(np.diff(np.asarray(sh["lab_frame_us"], dtype=np.int64)))) / 1000.0
    return float("nan")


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


# --------------------------------------------------------------------------------------------- geometry and matching
def iou_matrix(a, b):
    """IoU of every box of a against every box of b (both xyxy px); 0 where the union is empty."""
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    ix = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0.0, None)
    iy = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0.0, None)
    inter = ix * iy
    area_a = np.clip(a[:, 2] - a[:, 0], 0.0, None) * np.clip(a[:, 3] - a[:, 1], 0.0, None)
    area_b = np.clip(b[:, 2] - b[:, 0], 0.0, None) * np.clip(b[:, 3] - b[:, 1], 0.0, None)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > EPS, inter / np.maximum(union, EPS), 0.0)


def greedy_match(iou, thr):
    """Greedy unique max-IoU matching: pairs (i, j) in descending IoU (ties by i, then j), each row and column used
    once, IoU >= thr. Returns two int64 arrays (rows, columns)."""
    iou = np.asarray(iou, dtype=np.float64)
    if iou.ndim != 2 or not iou.size:
        return _EMPTY, _EMPTY
    ia, ib = np.nonzero(iou >= thr)
    if not len(ia):
        return _EMPTY, _EMPTY
    order = np.lexsort((ib, ia, -iou[ia, ib]))
    used_a, used_b, pa, pb = set(), set(), [], []
    for q in order:
        i, j = int(ia[q]), int(ib[q])
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        pa.append(i)
        pb.append(j)
    return np.asarray(pa, np.int64), np.asarray(pb, np.int64)


def dedupe(boxes, scores, thr):
    """Class-agnostic de-duplication: greedy by score (descending, ties by index); a box whose IoU with a kept box is
    >= thr is dropped. Returns the kept positions in descending score."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    keep = []
    for q in np.argsort(-scores, kind="stable"):
        if keep and iou_matrix(boxes[q:q + 1], boxes[keep]).max() >= thr:
            continue
        keep.append(int(q))
    return np.asarray(keep, np.int64)


def pass_index(sh):
    """{t_idx: {(arm code, k): det row indices}} of every stored pass; det_frames passes without detections give an
    empty array, so a pass missing from the dict was not run."""
    P = {}
    if "det_t_idx" not in sh:
        return P
    if "det_frames" in sh:
        for t, a, k in np.asarray(sh["det_frames"]).reshape(-1, 3):
            P.setdefault(int(t), {}).setdefault((int(a), int(k)), _EMPTY)
    t = np.asarray(sh["det_t_idx"]).astype(np.int64).reshape(-1)
    if not len(t):
        return P
    a = np.asarray(sh["det_arm"]).astype(np.int64).reshape(-1)
    k = np.asarray(sh["det_k"]).astype(np.int64).reshape(-1)
    order = np.lexsort((np.arange(len(t)), k, a, t))
    ts, as_, ks = t[order], a[order], k[order]
    cut = np.nonzero((np.diff(ts) != 0) | (np.diff(as_) != 0) | (np.diff(ks) != 0))[0] + 1
    for s, e in zip(np.r_[0, cut], np.r_[cut, len(order)]):
        P.setdefault(int(ts[s]), {})[(int(as_[s]), int(ks[s]))] = order[s:e].astype(np.int64)
    return P


def decision_times(sh, P=None):
    """Decision times: label indices with a stored sync pass, ordered by (lab_us, t); without detections the t_idx of
    the sync rows."""
    P = pass_index(sh) if P is None else P
    lab_us = np.asarray(sh["lab_us"]).astype(np.int64)
    ts = [t for t, g in P.items() if (SYNC, 0) in g]
    if not ts and "t_idx" in sh and len(sh["t_idx"]):
        arm = np.asarray(sh["arm"]).astype(np.int64)
        ts = sorted(set(int(x) for x in np.asarray(sh["t_idx"])[arm == SYNC]))
    return sorted(ts, key=lambda t: (int(lab_us[t]), t))


def label_objects(sh, min_side):
    """{t_idx: label row indices into lab_*} of the label objects of contract 3.6: lab_eval == 1 (all when absent)
    and min(w, h) >= min_side px."""
    lt = np.asarray(sh["lab_t_idx"]).astype(np.int64).reshape(-1)
    box = np.asarray(sh["lab_box"], dtype=np.float64).reshape(-1, 4)
    ev = np.asarray(sh["lab_eval"]).astype(np.int64) if "lab_eval" in sh else np.ones(len(lt), np.int64)
    ok = (ev != 0) & (np.minimum(box[:, 2] - box[:, 0], box[:, 3] - box[:, 1]) >= float(min_side))
    out = {}
    for i in np.nonzero(ok)[0]:
        out.setdefault(int(lt[i]), []).append(int(i))
    return {t: np.asarray(v, np.int64) for t, v in out.items()}


def lag_rows_index(tab):
    """{(t_idx, obj, k): row} of the lag rows of an analysis.measure() table."""
    out = {}
    arm = np.asarray(tab["arm"]).astype(np.int64)
    t, obj, kk = (np.asarray(tab[c]).astype(np.int64) for c in ("t_idx", "obj", "k"))
    for i in np.nonzero(arm == LAG)[0]:
        out[(int(t[i]), int(obj[i]), int(kk[i]))] = int(i)
    return out


# --------------------------------------------------------------------------------------------- confidence monitors
def class_signals(cls_scores):
    """(top normalized class probability max p / sum p, negative entropy sum p log p of p / sum p) per row."""
    cs = np.asarray(cls_scores, dtype=np.float64)
    cs = cs.reshape(len(cs), -1)
    if not cs.shape[1]:
        nan = np.full(len(cs), np.nan)
        return nan, nan.copy()
    p = cs / np.maximum(cs.sum(1, keepdims=True), EPS)
    return p.max(1), np.sum(p * np.log(np.maximum(p, 1e-300)), axis=1)


def paired_indicator(x_sync, x_lag):
    """1[x_sync > x_lag] + 0.5 * 1[x_sync == x_lag] per pair (float64)."""
    xs = np.asarray(x_sync, dtype=np.float64)
    xl = np.asarray(x_lag, dtype=np.float64)
    return (xs > xl).astype(np.float64) + 0.5 * (xs == xl).astype(np.float64)


def _ind(xs, xl):
    return 1.0 if xs > xl else (0.5 if xs == xl else 0.0)


def _acc(sums, key, value):
    a = sums.setdefault(key, [0.0, 0])
    a[0] += float(value)
    a[1] += 1


def _strata(rho, k, st):
    """Strata of a measure() row at lag k: () when not moving, ('all',) or ('all', 'fast')."""
    if not (rho >= st["min_rho"]):
        return ()
    return ("all", "fast") if rho / max(k, 1) >= st["fast_rho_int"] else ("all",)


def row_confidence(sh, tab, ks, st):
    """Paired row signals: per-recording sums {'k{k}|{stratum}|{signal}': [sum of indicators, pairs]} and counts."""
    sums = {}
    diag = {"row_pairs": 0, "row_pairs_measured": 0, "row_pairs_moving": 0}
    if "t_idx" not in sh or not len(sh["t_idx"]):
        return sums, diag
    t = np.asarray(sh["t_idx"]).astype(np.int64)
    obj = np.asarray(sh["obj"]).astype(np.int64)
    arm = np.asarray(sh["arm"]).astype(np.int64)
    kk = np.asarray(sh["k"]).astype(np.int64)
    top, negent = class_signals(sh["cls_scores"])
    objn = np.asarray(sh["objness"], dtype=np.float64).reshape(-1)
    sync = {}
    for q in np.nonzero((arm == SYNC) & (kk == 0))[0]:
        sync[(int(t[q]), int(obj[q]))] = int(q)
    mi = lag_rows_index(tab)
    rho = np.asarray(tab["rho"], dtype=np.float64)
    kset = set(int(k) for k in ks)
    for q in np.nonzero(arm == LAG)[0]:
        k = int(kk[q])
        if k not in kset:
            continue
        q0 = sync.get((int(t[q]), int(obj[q])))
        if q0 is None:
            continue
        diag["row_pairs"] += 1
        i = mi.get((int(t[q]), int(obj[q]), k))
        if i is None:
            continue
        diag["row_pairs_measured"] += 1
        strata = _strata(rho[i], k, st)
        if not strata:
            continue
        diag["row_pairs_moving"] += 1
        vals = [("top_prob", top[q0], top[q]), ("neg_entropy", negent[q0], negent[q])]
        if np.isfinite(objn[q0]) and np.isfinite(objn[q]):
            vals.append(("objectness", objn[q0], objn[q]))
        for sig, xs, xl in vals:
            if not (np.isfinite(xs) and np.isfinite(xl)):
                continue
            v = _ind(xs, xl)
            for s in strata:
                _acc(sums, "k{}|{}|{}".format(k, s, sig), v)
    return sums, diag


def det_confidence(sh, tab, ks, st, P=None, labels=None):
    """Paired detection scores (contract 3.2 matching): per-recording sums {'k{k}|{stratum}|det_score...': [sum, n]}
    and counts. Only sync detections matched to a label object whose measure() lag-k row is moving enter."""
    sums = {}
    diag = {"n_sync_dets": 0, "n_dedup": 0, "n_label_matched": 0}
    for k in ks:
        diag.update({"n_det_pairs_k{}".format(k): 0, "n_det_misses_k{}".format(k): 0,
                     "n_det_moving_k{}".format(k): 0})
    if "det_t_idx" not in sh:
        return sums, diag
    P = pass_index(sh) if P is None else P
    labels = label_objects(sh, st["min_side_px"]) if labels is None else labels
    box = np.asarray(sh["det_box"], dtype=np.float64).reshape(-1, 4)
    score = np.asarray(sh["det_score"], dtype=np.float64).reshape(-1)
    lab_box = np.asarray(sh["lab_box"], dtype=np.float64).reshape(-1, 4)
    lab_row = np.asarray(sh["lab_row"]).astype(np.int64)
    mi = lag_rows_index(tab)
    rho = np.asarray(tab["rho"], dtype=np.float64)
    for t in decision_times(sh, P):
        g = P.get(t, {})
        if (SYNC, 0) not in g:
            continue
        s_idx = g[(SYNC, 0)]
        s_idx = s_idx[score[s_idx] >= st["score_min"]]
        diag["n_sync_dets"] += len(s_idx)
        if not len(s_idx):
            continue
        keep = s_idx[dedupe(box[s_idx], score[s_idx], st["dedupe_iou"])]
        diag["n_dedup"] += len(keep)
        L = labels.get(t, _EMPTY)
        if not len(L):
            continue
        ia, ib = greedy_match(iou_matrix(box[keep], lab_box[L]), st["label_match_iou"])
        diag["n_label_matched"] += len(ia)
        if not len(ia):
            continue
        for k in ks:
            pk = g.get((LAG, int(k)))
            if pk is None:  # pass not run at this decision time
                continue
            pa, pb = greedy_match(iou_matrix(box[keep], box[pk]), st["pass_match_iou"])
            partner = dict((int(x), int(pk[y])) for x, y in zip(pa, pb))
            for a_i, l_i in zip(ia, ib):
                i = mi.get((int(t), int(lab_row[L[l_i]]), int(k)))
                if i is None:
                    continue
                strata = _strata(rho[i], k, st)
                if not strata:
                    continue
                diag["n_det_moving_k{}".format(k)] += 1
                xs = score[keep[a_i]]
                q = partner.get(int(a_i))
                if q is not None:
                    diag["n_det_pairs_k{}".format(k)] += 1
                    v = _ind(xs, score[q])
                    for s in strata:
                        _acc(sums, "k{}|{}|det_score".format(k, s), v)
                        _acc(sums, "k{}|{}|det_score_or_miss".format(k, s), v)
                else:
                    diag["n_det_misses_k{}".format(k)] += 1
                    v = _ind(xs, 0.0)
                    for s in strata:
                        _acc(sums, "k{}|{}|det_score_or_miss".format(k, s), v)
    return sums, diag


# --------------------------------------------------------------------------------------------- two clocks
def scenarios(ages_available, m_values=M_VALUES, l_values=L_VALUES):
    """[(key 'm{m}_L{L}', m, L)] whose ages L..L+m-1 were all probed (age 0 = sync); with lags 1..K probed this is the
    contract's rule L + m - 1 <= K."""
    av = set(int(a) for a in ages_available)
    out = []
    for m in m_values:
        for L in l_values:
            if all(a in av for a in range(int(L), int(L) + int(m))):
                out.append(("m{}_L{}".format(int(m), int(L)), int(m), int(L)))
    return out


def scenario_order(keys):
    """Scenario keys in canonical order (m, then L); unknown keys last, by name."""
    rank = {}
    for m in M_VALUES:
        for L in L_VALUES:
            rank["m{}_L{}".format(m, L)] = len(rank)
    return sorted(set(keys), key=lambda x: (rank.get(x, len(rank)), x))


def ages_for(fidx, m, L):
    """Age a(t) = L + (frame index mod m) of each decision time (int64 array)."""
    return int(L) + np.asarray(fidx).astype(np.int64) % int(m)


def two_clock_lag(sh, tab, scen, st):
    """Per scenario key: [sum |lag|, sum lag, rows] in ms from measure() rows: the lag row at k = a(t), at age 0 the
    k = 1 row with par_sync. Population, the same for every scenario: objects (t_idx, obj) whose k = 1 lag row is
    moving (rho >= min_rho), so that every clock scores the same objects."""
    out = {}
    arm = np.asarray(tab["arm"]).astype(np.int64)
    lag = arm == LAG
    if not lag.any():
        return dict((key, [0.0, 0.0, 0]) for key, _, _ in scen)
    t = np.asarray(tab["t_idx"]).astype(np.int64)[lag]
    obj = np.asarray(tab["obj"]).astype(np.int64)[lag]
    k = np.asarray(tab["k"]).astype(np.int64)[lag]
    rho = np.asarray(tab["rho"], dtype=np.float64)[lag]
    par = np.asarray(tab["par"], dtype=np.float64)[lag]
    par0 = np.asarray(tab["par_sync"], dtype=np.float64)[lag]
    spd = np.maximum(np.asarray(tab["speed"], dtype=np.float64)[lag], EPS)
    code = t * (int(obj.max()) + 1) + obj
    pop = np.isin(code, code[(k == 1) & (rho >= st["min_rho"])])
    ft = frame_index(sh)[t]
    with np.errstate(all="ignore"):
        lag_age = -par / spd
        lag_0 = -par0 / spd
    for key, m, L in scen:
        a = ages_for(ft, m, L)
        sel = pop & (((a >= 1) & (k == a)) | ((a == 0) & (k == 1)))
        v = np.where(a >= 1, lag_age, lag_0)[sel]
        v = v[np.isfinite(v)]
        out[key] = [float(np.abs(v).sum()), float(v.sum()), int(len(v))]
    return out


def age_counts(sh, scen, P=None):
    """Per scenario key: {age: number of decision times} over the decision times of the shard."""
    ts = decision_times(sh, P)
    fidx = frame_index(sh)
    ft = fidx[np.asarray(ts, dtype=np.int64)] if ts else np.zeros(0, np.int64)
    out = {}
    for key, m, L in scen:
        a = ages_for(ft, m, L)
        out[key] = dict((int(x), int((a == x).sum())) for x in range(L, L + m))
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


# --------------------------------------------------------------------------------------------- new objects
def _recalled(box, score, det_idx, gt_boxes, score_min, thr):
    sel = det_idx[score[det_idx] >= score_min]
    hit = np.zeros(len(gt_boxes), bool)
    ia, _ = greedy_match(iou_matrix(gt_boxes, box[sel]), thr)
    hit[ia] = True
    return hit


def new_object_recall(sh, ks, st, tracks=None, P=None, labels=None):
    """Per lag: {'k{k}': [sync hits, lag hits, new objects]} and counts (see the module docstring, item 4)."""
    out = dict(("k{}".format(k), [0, 0, 0]) for k in ks)
    diag = {"new_objects_skipped_no_track": 0}
    if "det_t_idx" not in sh:
        return out, diag
    if tracks is None:
        tracks = A.recording_tracks(sh)[0]
    tracks = np.asarray(tracks).astype(np.int64)
    P = pass_index(sh) if P is None else P
    labels = label_objects(sh, st["min_side_px"]) if labels is None else labels
    lab_us = np.asarray(sh["lab_us"]).astype(np.int64)
    lt = np.asarray(sh["lab_t_idx"]).astype(np.int64)
    first = {}
    for tr, tu in zip(tracks.tolist(), lab_us[lt].tolist()):
        if tr >= 0 and (tr not in first or tu < first[tr]):
            first[tr] = tu
    frame_us = np.asarray(sh["lab_frame_us"]).astype(np.int64) if ("lab_frame_us" in sh and len(sh["lab_frame_us"])) \
        else lab_us
    fidx = frame_index(sh)
    box = np.asarray(sh["det_box"], dtype=np.float64).reshape(-1, 4)
    score = np.asarray(sh["det_score"], dtype=np.float64).reshape(-1)
    lab_box = np.asarray(sh["lab_box"], dtype=np.float64).reshape(-1, 4)
    thr, smin = st["label_match_iou"], st["score_min"]
    for t in decision_times(sh, P):
        g = P.get(t, {})
        L = labels.get(t, _EMPTY)
        if (SYNC, 0) not in g or not len(L):
            continue
        trl = tracks[L]
        diag["new_objects_skipped_no_track"] += int((trl < 0).sum())
        hs = None
        for k in ks:
            pk = g.get((LAG, int(k)))
            f = int(fidx[t]) - int(k)
            if pk is None or f < 0 or f >= len(frame_us):
                continue
            ref = int(frame_us[f]) + NEW_OBJECT_TOL_US
            new = np.asarray([tr >= 0 and first[tr] > ref for tr in trl.tolist()], dtype=bool)
            if not new.any():
                continue
            if hs is None:
                hs = _recalled(box, score, g[(SYNC, 0)], lab_box[L], smin, thr)
            hl = _recalled(box, score, pk, lab_box[L], smin, thr)
            acc = out["k{}".format(k)]
            acc[0] += int(hs[new].sum())
            acc[1] += int(hl[new].sum())
            acc[2] += int(new.sum())
    return out, diag


# --------------------------------------------------------------------------------------------- per recording
def recording_summary(sh, dataset, criteria):
    """Everything the monitor needs from one shard (no I/O): picklable dict with 'rec', 'meta', 'conf' (sums),
    'ap_tables', 'ap_info', 'age_counts', 'lag' (two-clock sums), 'recall' (sums) and 'diag'. Raises on a bad shard
    (analysis.measure raises AttachmentError on duplicate rows); the caller catches."""
    st = settings(criteria, dataset)
    meta = sh["meta"]
    rec = A.canonical_rec(meta["rec"])
    ks = shard_ks(sh)
    tab = A.measure(sh)
    P = pass_index(sh)
    labels = label_objects(sh, st["min_side_px"])
    conf, cdiag = row_confidence(sh, tab, ks, st)
    dsums, ddiag = det_confidence(sh, tab, ks, st, P, labels)
    conf.update(dsums)
    scen = scenarios([0] + list(ks))
    tables, apinfo = ap_tables(sh, ks, st, scen)
    lag = two_clock_lag(sh, tab, scen, st)
    counts = age_counts(sh, scen, P)
    tracks, track_src = A.recording_tracks(sh)
    recall, rdiag = new_object_recall(sh, ks, st, tracks, P, labels)
    diag = dict(cdiag)
    diag.update(ddiag)
    diag.update(rdiag)
    diag.update(measure_rows=int(len(tab["k"])), n_decisions=len(decision_times(sh, P)),
                n_common_frames=int(apinfo["n_common_frames"]))
    for k in ks:
        diag["n_new_k{}".format(k)] = int(recall["k{}".format(k)][2])
    return dict(rec=rec, meta=dict(interval_ms=interval_ms(sh), stride=shard_stride(meta), mode=shard_mode(meta),
                                   ks=[int(k) for k in ks], has_dets=bool("det_t_idx" in sh),
                                   num_classes=num_classes(sh)),
                conf=conf, ap_tables=tables, ap_info=apinfo, age_counts=counts, lag=lag, recall=recall,
                diag=diag, measure_skipped=dict(tab.get("_skipped") or {}), track_source=str(track_src))


# --------------------------------------------------------------------------------------------- across recordings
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


def ratio_iv(per_rec, level=0.95):
    """Jackknife-t interval over recordings of sum(num) / sum(n) from {rec: (num, n)}; recordings with n = 0 are left
    out."""
    recs = sorted(r for r, v in per_rec.items() if v is not None and float(v[1]) > 0)
    num = np.asarray([float(per_rec[r][0]) for r in recs], dtype=np.float64)
    n = np.asarray([float(per_rec[r][1]) for r in recs], dtype=np.float64)
    iv = stats.jackknife_t({"num": num, "n": n}, lambda m: m["num"] / m["n"], level=level)
    return clean_iv(iv, n=int(round(float(n.sum()))))


def diff_iv(per_rec, level=0.95):
    """Jackknife-t interval of (sum b - sum a) / sum n from {rec: (a, b, n)} (paired difference of two rates)."""
    recs = sorted(r for r, v in per_rec.items() if v is not None and float(v[2]) > 0)
    a = np.asarray([float(per_rec[r][0]) for r in recs], dtype=np.float64)
    b = np.asarray([float(per_rec[r][1]) for r in recs], dtype=np.float64)
    n = np.asarray([float(per_rec[r][2]) for r in recs], dtype=np.float64)
    iv = stats.jackknife_t({"a": a, "b": b, "n": n}, lambda m: (m["b"] - m["a"]) / m["n"], level=level)
    return clean_iv(iv, n=int(round(float(n.sum()))))


def values_iv(full, loo, level=0.95, n=None):
    """Jackknife-t interval from a full-data value and its leave-one-out values."""
    return clean_iv(stats.jackknife_values(full, np.asarray(loo, dtype=np.float64), level=level), n=n)


def table_keys(recs_out):
    """Keys of the per-recording AP tables in canonical order: ages ascending, then scenarios."""
    keys = set()
    for r in recs_out:
        keys |= set(r["ap_tables"])
    ages = sorted((k for k in keys if k.startswith("age")), key=lambda x: int(x[3:]))
    return ages + scenario_order(k for k in keys if not k.startswith("age"))


def cell_tables(recs_out):
    """{table key: merged tables} over the recordings (in the order given, which should be sorted by recording)."""
    return dict((key, merge_tables([r["ap_tables"].get(key) for r in recs_out])) for key in table_keys(recs_out))


def _sum_dicts(dicts):
    out = {}
    for d in dicts:
        for k, v in (d or {}).items():
            if isinstance(v, (bool, np.bool_)):
                continue
            if isinstance(v, (int, float, np.integer, np.floating)):
                out[k] = out.get(k, 0) + v
    return out


def cell_summary(recs_out, ap_results, dataset, criteria):
    """The cell section of xmon.json from the ok per-recording summaries (sorted by recording) and the ap_jackknife
    results per table key. Keys: confidence, ap_by_age, two_clock, new_object_recall, diag and the cell's meta."""
    st = settings(criteria, dataset)
    level = st["level"]
    if not recs_out:
        return dict(n_recordings=0, ks=[], confidence={}, ap_by_age={}, two_clock={}, new_object_recall={}, diag={})
    m0 = recs_out[0]["meta"]
    ks = list(m0["ks"])
    differ = [r["rec"] for r in recs_out if list(r["meta"]["ks"]) != ks or r["meta"]["stride"] != m0["stride"]
              or r["meta"]["mode"] != m0["mode"]]
    conf = {}
    for k in ks:
        kk = "k{}".format(k)
        conf[kk] = {}
        for s in STRATA:
            conf[kk][s] = dict((sig, ratio_iv(dict((r["rec"], r["conf"].get("{}|{}|{}".format(kk, s, sig)))
                                                  for r in recs_out), level)) for sig in SIGNALS)
    ap = {}
    base = ap_results.get("age0")
    for a in [0] + ks:
        res = ap_results.get("age{}".format(a))
        if res is None:
            ap[str(a)] = None
            continue
        d = dict((m, values_iv(res["full"][m], res["loo"][m], level)) for m in AP_METRICS)
        d.update(n_images=res["n_images"], n_gt=res["n_gt"], n_recordings=len(res["recs"]))
        if a > 0 and base is not None and list(base["recs"]) == list(res["recs"]):
            for m in AP_METRICS:
                d[m + "_minus_sync"] = values_iv(res["full"][m] - base["full"][m],
                                                 np.asarray(res["loo"][m]) - np.asarray(base["loo"][m]), level)
        ap[str(a)] = d
    tc = {}
    for key, m, L in scenarios([0] + ks):
        ages = list(range(L, L + m))
        counts = dict((a, 0) for a in ages)
        for r in recs_out:
            for a, n in (r["age_counts"].get(key) or {}).items():
                counts[int(a)] = counts.get(int(a), 0) + int(n)
        lag = dict((r["rec"], r["lag"].get(key)) for r in recs_out)
        d = dict(m=m, L=L, ages=ages, age_counts=dict((str(a), int(counts[a])) for a in ages),
                 ages_missing=[a for a in ages if counts[a] == 0],
                 lag_abs_ms=ratio_iv(dict((r, (v[0], v[2])) for r, v in lag.items() if v), level),
                 lag_ms=ratio_iv(dict((r, (v[1], v[2])) for r, v in lag.items() if v), level),
                 n_rows=int(sum(v[2] for v in lag.values() if v)))
        res = ap_results.get(key)
        if res is not None:
            for mm in AP_METRICS:
                d[mm] = values_iv(res["full"][mm], res["loo"][mm], level)
            d.update(n_images=res["n_images"], n_recordings_ap=len(res["recs"]))
        else:
            for mm in AP_METRICS:
                d[mm] = None
            d.update(n_images=0, n_recordings_ap=0)
        tc[key] = d
    nr = {}
    for k in ks:
        kk = "k{}".format(k)
        per = dict((r["rec"], r["recall"].get(kk)) for r in recs_out)
        nr[kk] = dict(n_new=int(sum(v[2] for v in per.values() if v)),
                      recall_sync=ratio_iv(dict((r, (v[0], v[2])) for r, v in per.items() if v), level),
                      recall_lag=ratio_iv(dict((r, (v[1], v[2])) for r, v in per.items() if v), level),
                      lag_minus_sync=diff_iv(per, level))
    diag = _sum_dicts([r["diag"] for r in recs_out])
    diag["measure_skipped"] = _sum_dicts([r["measure_skipped"] for r in recs_out])
    src = {}
    for r in recs_out:
        src[r["track_source"]] = src.get(r["track_source"], 0) + 1
    diag["track_source"] = src
    diag["recordings_with_other_ks_stride_or_mode"] = differ
    diag["missing_passes"] = sorted(set(p for r in recs_out for p in r["ap_info"].get("missing_passes", [])))
    return dict(n_recordings=len(recs_out), interval_ms=m0["interval_ms"], stride=m0["stride"], mode=m0["mode"], ks=ks,
                num_classes=max(int(r["meta"]["num_classes"]) for r in recs_out), confidence=conf, ap_by_age=ap,
                two_clock=tc, new_object_recall=nr, diag=diag)


# --------------------------------------------------------------------------------------------- rankings
def rank_cells(values, higher_better):
    """Rank cells by a value: {'order' (best first; ties by cell name), 'rank' {cell: 1..n}, 'values', 'unranked'
    (cells without a finite value)}."""
    fin = {}
    for c, v in values.items():
        x = _f(v)
        if math.isfinite(x):
            fin[c] = x
    order = sorted(fin, key=lambda c: ((-fin[c]) if higher_better else fin[c], c))
    return dict(order=order, rank=dict((c, i + 1) for i, c in enumerate(order)), values=fin,
                unranked=sorted(c for c in values if c not in fin), higher_better=bool(higher_better))


def ranking_change(base, new):
    """Changes of a ranking against the base ranking, on the cells ranked in both: changed (order differs),
    swapped_pairs [[a, b]] (a ahead of b in the base, behind it now), kendall_tau, moved {cell: [base position,
    position]} (positions among the common cells, 1 = best)."""
    common = [c for c in base["order"] if c in new["rank"]]
    now = [c for c in new["order"] if c in base["rank"]]
    pos0 = dict((c, i + 1) for i, c in enumerate(common))
    pos1 = dict((c, i + 1) for i, c in enumerate(now))
    swapped = [[a, b] for i, a in enumerate(common) for b in common[i + 1:] if pos1[a] > pos1[b]]
    n = len(common)
    npairs = n * (n - 1) // 2
    return dict(changed=bool(common != now), n_cells=n, base_order=common, order=now, swapped_pairs=swapped,
                kendall_tau=(1.0 - 2.0 * len(swapped) / npairs) if npairs else float("nan"),
                moved=dict((c, [pos0[c], pos1[c]]) for c in common if pos0[c] != pos1[c]))


def rankings(cell_docs):
    """(rankings, changes): per scenario key {'AP50': rank_cells(AP50 est, higher first), 'lag': rank_cells(lag_abs_ms
    est, lower first)} over the cells that have that scenario, and per scenario other than m1_L0 the ranking_change
    of each against m1_L0."""
    keys = scenario_order(k for d in cell_docs.values() for k in (d.get("two_clock") or {}))
    rk = {}
    for key in keys:
        ap, lag = {}, {}
        for c, d in sorted(cell_docs.items()):
            sc = (d.get("two_clock") or {}).get(key)
            if not sc:
                continue
            ap[c] = (sc.get("AP50") or {}).get("est", float("nan"))
            lag[c] = (sc.get("lag_abs_ms") or {}).get("est", float("nan"))
        rk[key] = {"AP50": rank_cells(ap, True), "lag": rank_cells(lag, False)}
    ch = {}
    if BASE_SCENARIO in rk:
        for key in keys:
            if key == BASE_SCENARIO:
                continue
            ch[key] = dict((m, ranking_change(rk[BASE_SCENARIO][m], rk[key][m])) for m in ("AP50", "lag"))
    return rk, ch
