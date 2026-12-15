"""Which decision times to probe and which frame variants to run at each one.

Every variant is one forward pass of the detector at decision time t with the same events; objects that share a
variant are read from the same pass. Shift vectors are quantized so that objects with the same vector share a pass.

Displacements never use the label at t, which is the reference of every centre error: the current centre of an object
is a least-squares line through its labels at up to two label times on each side of t, evaluated at t (now_centre).
The earlier centre at lag k = 1 is the value of the same line at t - Delta; at k >= 2 it is the label at t - k averaged
with its two neighbours when neither is t (old_centre). analysis.measure uses the same functions. Otherwise label
jitter at t would enter both the applied translation and the error, and a detector that responds to a translation
exactly as to the natural lag would appear to respond differently. Both estimators are linear in the label centres;
fit_weights returns their weights, from which the displacement noise per axis under label jitter sigma is
sigma^2 (a + b - 2c) (0.10 sigma^2 at k = 1 and 0.25 sigma^2 at k = 2 for regular labels).
"""
import hashlib

import numpy as np

from . import schema as _schema

DEFAULT = dict(
    ks=(1, 2, 3, 4),          # lags in frame intervals
    skip_first_us=500_000,    # first 0.5 s of each recording is not scored (PKU-DAVIS-SOD protocol of FAOD)
    stride=1,                 # use every stride-th eligible decision time
    tol_us=2_000,             # label time and frame time must agree within this tolerance
    min_box_px=5.0,           # objects narrower or lower than this are not read
    quant_px=1.0,             # shift vectors are rounded to this grid (evaluation pixels); hosts with frames at k
                              # times the label raster pass 1/k so that every translation moves whole frame pixels
    min_disp_px=2.0,          # shift arms only for objects that moved at least this far over the lag
    border_px=2.0,            # every translated box (shift and each translation control, with its own vector)
                              # must stay this far inside the image; tested per arm
    arms=("sync", "lag", "shift"),
    control_ks=(2,),          # lags at which the control arms (shift_rand, shift_cross, shift_away, paste_*) run
    max_variants=96,          # cap per decision time; dropped variants are counted in the plan log
    seed=20261124,
)


def decision_times(label_us, frame_us, kmax, skip_first_us=500_000, stride=1, tol_us=2_000):
    """Return [(label_index, sync_frame_index)] for label times that have a synchronous frame and kmax older frames."""
    label_us = np.asarray(label_us, dtype=np.int64)
    frame_us = np.asarray(frame_us, dtype=np.int64)
    if len(frame_us) == 0 or len(label_us) == 0:
        return []
    t0 = frame_us[0]
    out = []
    for i, t in enumerate(label_us):
        if t - t0 < skip_first_us:
            continue
        f = int(np.argmin(np.abs(frame_us - t)))
        if abs(int(frame_us[f]) - int(t)) > tol_us or f - kmax < 0:
            continue
        out.append((i, f))
    return out[::max(1, int(stride))]


def _quant(v, q):
    return float(np.round(v / q) * q)


def _rand_dir(seed, *keys):
    h = hashlib.sha256(("|".join(str(k) for k in (seed,) + keys)).encode()).digest()
    u = int.from_bytes(h[:8], "little") / 2.0 ** 64
    a = 2 * np.pi * u
    return np.cos(a), np.sin(a)


class TrackIndex:
    """Look up the box of a track at a label index."""

    def __init__(self, lab_t_idx, lab_track, lab_box):
        self.pos = {}
        for r in range(len(lab_t_idx)):
            tr = int(lab_track[r])
            if tr >= 0:
                self.pos[(int(lab_t_idx[r]), tr)] = lab_box[r]

    def box(self, label_index, track):
        return self.pos.get((int(label_index), int(track)))


def frame_interval_us(frame_us):
    """Median frame interval of a recording (microseconds)."""
    f = np.asarray(frame_us, dtype=np.int64)
    return float(np.median(np.diff(f))) if len(f) > 1 else 0.0


def _centre(b):
    return np.array([(b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0])


def _size(b):
    """sqrt(w h) of an x1 y1 x2 y2 box: the size function of apply_weights for fitted sizes."""
    return float(np.sqrt(max(float(b[2]) - float(b[0]), 1e-9) * max(float(b[3]) - float(b[1]), 1e-9)))


def _near(label_us, m, c, interval):
    """Label time m is a regular neighbour of label time c: strictly before (m < c) or after (m > c) it in time, and
    |m - c| label steps away within half an interval (repeated or backward frame times never qualify)."""
    if m < 0 or m >= len(label_us) or interval <= 0 or m == c:
        return False
    dt = float(label_us[m]) - float(label_us[c])
    if (m < c and dt >= 0) or (m > c and dt <= 0):
        return False
    return abs(dt) <= (abs(m - c) + 0.5) * interval


def _fit(tindex, label_us, track, idxs, t_eval):
    """Least-squares line through the track's centres at label times idxs, evaluated at t_eval."""
    ts = np.array([float(label_us[m]) for m in idxs])
    cs = np.stack([_centre(tindex.box(m, track)) for m in idxs])
    if len(idxs) == 1:
        return cs[0]
    A = np.stack([np.ones_like(ts), ts - t_eval], 1)
    coef = np.linalg.lstsq(A, cs, rcond=None)[0]
    return coef[0]


def _line_weights(label_us, idxs, t_eval):
    """Weights w with sum_m w_m c_m equal to the least-squares line through (t_m, c_m) evaluated at t_eval: the first
    row of (A^T A)^-1 A^T, A = [1, t_m - t_eval]. One label gives weight 1. Times are scaled by their spread, which
    leaves the weights unchanged and keeps the 2 x 2 system well conditioned."""
    n = len(idxs)
    if n == 1:
        return np.ones(1)
    dt = np.array([float(label_us[m]) for m in idxs]) - float(t_eval)
    scale = max(float(np.max(np.abs(dt))), 1.0)
    x = dt / scale
    A = np.stack([np.ones(n), x], 1)
    return np.linalg.solve(A.T @ A, A.T)[0]


def _now_labels(tindex, label_us, i, track, interval):
    """Label indices of the line of now_centre: i - 1 and i + 1 and, when both exist, i - 2 and i + 2 (the same
    number on each side, so the estimate stays centred on t). None if a side has no regular label."""
    if track is None or int(track) < 0:
        return None
    ok = lambda m: _near(label_us, m, i, interval) and tindex.box(m, track) is not None
    left = [m for m in (i - 1, i - 2) if ok(m)]
    right = [m for m in (i + 1, i + 2) if ok(m)]
    if not left or not right or left[0] != i - 1 or right[0] != i + 1:
        return None
    n = 2 if (len(left) == 2 and len(right) == 2) else 1
    return left[:n] + right[:n]


def now_centre(tindex, label_us, i, track, interval):
    """Centre of a track at label time i without its label at i: a line through its labels at i - 1, i + 1 and, when
    both exist, i - 2, i + 2 (the same number on each side, so the estimate stays centred on t). None if a side has
    no label."""
    idxs = _now_labels(tindex, label_us, i, track, interval)
    if idxs is None:
        return None
    return _fit(tindex, label_us, track, idxs, float(label_us[i]))


def _old_labels(tindex, label_us, j, track, i, interval, k):
    """(label indices, evaluation time) of the earlier-centre estimator, or None (see old_centre)."""
    if track is None or int(track) < 0 or j is None or j < 0 or j >= len(label_us) or tindex.box(j, track) is None:
        return None
    if j >= i or float(label_us[j]) >= float(label_us[i]):  # the earlier label must lie strictly before t
        return None
    if int(k) == 1:
        idxs = _now_labels(tindex, label_us, i, track, interval)
        if idxs is None:
            return None
        return idxs, float(label_us[j])
    nb = [m for m in (j - 1, j + 1) if m != i and m < i and _near(label_us, m, j, interval)
          and tindex.box(m, track) is not None]
    idxs = [j - 1, j, j + 1] if len(nb) == 2 else [j]
    return idxs, float(label_us[j])


def old_centre(tindex, label_us, j, track, i, interval, *, k):
    """Centre of a track at the earlier label time j (lag k, keyword only).

    k = 1: the value at t_j of the leave-t-out line that gives now_centre (the same labels), so the displacement noise
    per axis is 0.10 sigma^2 for regular labels. k >= 2: the label at j, averaged with its neighbours j - 1 and j + 1
    through a line evaluated at t_j when both are regular neighbours and neither is the decision time i; else the label
    at j. None if the track has no label at j, if j does not lie strictly before i, or (k = 1) if the line of
    now_centre does not exist."""
    sel = _old_labels(tindex, label_us, j, track, i, interval, k)
    if sel is None:
        return None
    idxs, t_eval = sel
    return _fit(tindex, label_us, track, idxs, t_eval)


def fit_weights(tindex, label_us, i, j, track, interval, *, k):
    """Label indices and least-squares evaluation weights of both centre estimators (lag k, keyword only).

    Returns {"now_idx": int64 (m,), "now_w": float64 (m,), "old_idx": int64 (m2,), "old_w": float64 (m2,),
    "a": sum(now_w^2), "b": sum(old_w^2), "c": sum over labels in both lists of now_w * old_w}, or None whenever
    now_centre or old_centre is None. sum(now_w * centre(box(now_idx))) equals now_centre, and the same for old.
    Under isotropic label jitter sigma per axis, the displacement d = c_now - c_old has noise variance
    sigma^2 (a + b - 2c) per axis."""
    now = _now_labels(tindex, label_us, i, track, interval)
    if now is None:
        return None
    sel = _old_labels(tindex, label_us, j, track, i, interval, k)
    if sel is None:
        return None
    old, t_old = sel
    now_w = _line_weights(label_us, now, float(label_us[i]))
    old_w = _line_weights(label_us, old, t_old)
    wo = {int(m): float(w) for m, w in zip(old, old_w)}
    c = float(sum(float(w) * wo[int(m)] for m, w in zip(now, now_w) if int(m) in wo))
    return {"now_idx": np.asarray(now, dtype=np.int64), "now_w": np.asarray(now_w, dtype=np.float64),
            "old_idx": np.asarray(old, dtype=np.int64), "old_w": np.asarray(old_w, dtype=np.float64),
            "a": float(np.sum(now_w ** 2)), "b": float(np.sum(old_w ** 2)), "c": c}


def apply_weights(tindex, idx, w, track, fn=None):
    """sum_m w_m fn(box_m) over the track's labels at label indices idx; fn defaults to the box centre.

    With fn = sqrt(w h) of the box (``_size``) this is the fitted size that analysis.measure uses for dlog_s_true."""
    f = _centre if fn is None else fn
    vals = [np.asarray(f(tindex.box(int(m), track)), dtype=np.float64) for m in idx]
    return np.asarray(sum(float(wm) * v for wm, v in zip(w, vals)), dtype=np.float64)


def label_index_at(label_us, target_us, tol_us):
    j = int(np.argmin(np.abs(np.asarray(label_us) - target_us)))
    return j if abs(int(label_us[j]) - int(target_us)) <= tol_us else None


def _count(log, what, arm, k, n=1):
    key = "{}_{}_k{}".format(what, arm, int(k))
    log[key] = log.get(key, 0) + int(n)


def build_variants(rec, i, f, label_us, frame_us, rows, boxes, tracks, tindex, img_hw, cfg=None):
    """Variants for decision label index i with synchronous frame f.

    rows: label rows of the objects at i; boxes (n,4) x1y1x2y2; tracks (n,) track ids (-1 unknown).
    Returns (variants, log) where each variant is a dict with keys arm, k, frame_index, shift, paste, rows (paste
    variants also stale_index). Base variants (sync; withheld and events_withheld when requested; lag k) are returned
    even when no object is readable (rows = [], log key no_readable), so the probe still stores their detections and
    anchors. Variants are ordered by schema.VARIANT_PRIORITY (stable within an arm) and the first max_variants are
    kept. Log: counts no_track, no_now, small_disp, border, no_readable, dropped (total), and flat keys
    planned_<arm>_k<k> (after the cap) and dropped_<arm>_k<k>.
    """
    cfg = dict(DEFAULT, **(cfg or {}))
    H, W = img_hw
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    keep = ((boxes[:, 2] - boxes[:, 0]) >= cfg["min_box_px"]) & ((boxes[:, 3] - boxes[:, 1]) >= cfg["min_box_px"])
    rows = [int(r) for r, k in zip(rows, keep) if k]
    boxes, tracks = boxes[keep], np.asarray(tracks).reshape(-1)[keep]
    variants, log = [], dict(dropped=0, no_track=0, no_now=0, small_disp=0, border=0, no_readable=0)
    interval = frame_interval_us(frame_us)
    arms = set(cfg["arms"])
    ks = [int(k) for k in cfg["ks"]]
    # base passes: always, also without readable objects
    variants.append(dict(arm="sync", k=0, frame_index=f, shift=(0.0, 0.0), paste=None, rows=list(rows)))
    if "withheld" in arms:
        variants.append(dict(arm="withheld", k=0, frame_index=-1, shift=(0.0, 0.0), paste=None, rows=list(rows)))
    if "events_withheld" in arms:
        variants.append(dict(arm="events_withheld", k=0, frame_index=f, shift=(0.0, 0.0), paste=None,
                             rows=list(rows)))
    if "lag" in arms:
        for k in ks:
            variants.append(dict(arm="lag", k=k, frame_index=f - k, shift=(0.0, 0.0), paste=None, rows=list(rows)))
    if not rows:
        log["no_readable"] += 1
    for k in (ks if rows else []):
        j = label_index_at(label_us, frame_us[f - k], cfg["tol_us"])
        if j is not None and (j >= i or float(label_us[j]) >= float(label_us[i])):
            j = None  # repeated or backward frame times: no earlier label
        groups = {}
        for r, b, tr in zip(rows, boxes, tracks):
            if tr < 0 or j is None:
                log["no_track"] += 1
                continue
            ob = tindex.box(j, tr)
            if ob is None:
                log["no_track"] += 1
                continue
            cn = now_centre(tindex, label_us, i, tr, interval)  # not the label at t (module docstring)
            if cn is None:
                log["no_now"] += 1
                continue
            co = old_centre(tindex, label_us, j, tr, i, interval, k=k)
            if co is None:  # k = 1 and the line of now_centre at t_j does not exist (cannot happen once cn exists)
                log["no_now"] += 1
                continue
            u = co - cn                      # translation that moves the object from its current to its old position
            mag = float(np.linalg.norm(u))
            if mag < cfg["min_disp_px"]:
                log["small_disp"] += 1
                continue
            cand = {"shift": u}
            if k in cfg["control_ks"]:
                if "shift_rand" in arms:
                    c, s = _rand_dir(cfg["seed"], rec, i, r, k)
                    cand["shift_rand"] = mag * np.array([c, s])
                if "shift_cross" in arms:
                    cand["shift_cross"] = np.array([-u[1], u[0]])
                if "shift_away" in arms:
                    cand["shift_away"] = -u
            for arm, vec in cand.items():
                if arm not in arms:
                    continue
                q = (_quant(vec[0], cfg["quant_px"]), _quant(vec[1], cfg["quant_px"]))
                nb = b + np.array([q[0], q[1], q[0], q[1]])
                m = cfg["border_px"]
                if nb[0] < m or nb[1] < m or nb[2] > W - m or nb[3] > H - m:
                    log["border"] += 1
                    continue
                groups.setdefault((arm, q), []).append(r)
            if k in cfg["control_ks"]:
                for arm in ("paste_disp", "paste_app"):
                    if arm in arms:
                        variants.append(dict(arm=arm, k=int(k), frame_index=f, stale_index=f - k, shift=(0.0, 0.0),
                                             paste=dict(box_now=b.tolist(), box_old=np.asarray(ob).tolist(),
                                                        disp=[float(u[0]), float(u[1])]),
                                             rows=[r]))
        for (arm, q), rs in sorted(groups.items()):
            variants.append(dict(arm=arm, k=int(k), frame_index=f, shift=q, paste=None, rows=rs))
    # priority order (stable within an arm), then the cap
    prio = _schema.VARIANT_PRIORITY
    variants = sorted(variants, key=lambda v: prio.get(v["arm"], len(prio)))
    cap = int(cfg["max_variants"])
    kept, dropped = variants[:cap], variants[cap:]
    log["dropped"] = len(dropped)
    for v in kept:
        _count(log, "planned", v["arm"], v["k"])
    for v in dropped:
        _count(log, "dropped", v["arm"], v["k"])
    return kept, log
