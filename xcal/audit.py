"""Label-timing audit P0 of the xcal pilot: pure numpy core (xcal contract section 10, version 2, WP-B).

Used by xscripts/xaudit_run.py (all file reading lives there). Self-test:
  P11_LOCAL_TEST=1 python tests/selftest_xaudit.py <new empty tmp dir>

Question: relative to the event clock, at what time do the labels of DSEC-Det and PKU-DAVIS-SOD describe the objects?
Estimator: the fraction of the events near a moving labelled object that lie inside its label box, as a function of a
time shift of the event window.
  B          label box (x1, y1, x2, y2) in event pixels at the label time t_l (absolute us, event clock)
  B+         same centre, width and height tripled (ENLARGE = 3; contract version 2, version 1 doubled them), clipped
             to the event raster [0, W] x [0, H]
  window     events with time in [t_l + delta - h, t_l + delta + h) (integer us, half open), h = 5 ms,
             delta = -100, -95, ..., +100 ms
  inside     an event at integer pixel (x, y) lies in a box when x1 <= x < x2 and y1 <= y < y2 (the rule of
             scripts/event_density.py: pixel range [ceil(x1), ceil(x2)) x [ceil(y1), ceil(y2)), clipped to the raster)
  N_in(delta), N_plus(delta)   events of the window inside B, inside B+
  F(delta) = sum N_in / sum N_plus   (totals over the boxes used: one recording, or the pooled recordings)
  delta_star = argmax F, refined by the vertex of the parabola through the maximum and its two neighbours
Sign: a label that describes the object at time t_l + x gives a peak at delta = +x (positive: the label shows the object
as it was x ms after its time stamp). Peak status: 'ok'; 'edge' (maximum at either end of the grid: the end value, no
refinement); 'flat' (max F - min F < 1e-6: nan); 'empty' (some window has no event in any B+, or no box: nan).
Interval: delete-one-recording jackknife-t (p11.stats.jackknife_values, level 0.95, R - 1 degrees of freedom) of
delta_star recomputed from the leave-one-out totals of the per-recording sums N_in(delta), N_plus(delta); recordings
without any event in B+ are left out. A leave-one-out peak at the grid end enters with the end value; a flat or empty
one is nan. The IV status is the peak status of the full data when that is not 'ok', else the jackknife status.
Why B+ is 3 x B (contract version 2; checked in the self-test): events on the outline of an object lie on the box
boundary, so at alignment about half of them fall inside B, and real event streams are dominated by the edges
perpendicular to the motion. With B+ = 2 x B, for a shift between w/2 and w (object width w along the motion) the
leading edge has left B+ while the trailing edge is still inside B, so only the trailing edge is counted, inside B and
B+ alike, and F climbs towards 1 there: a spurious maximum at |delta - x| between w / (2 |v|) and w / |v| that beats
the true one unless events inside the outline (texture) dominate (review 2026-11-27: a texture share of 0.1 put the
2x delta_star tens of ms off, while 3x recovered it within 3 ms). With B+ = 3 x B the leading edge leaves B+ exactly
when the trailing edge leaves B (shift w), so the edge events alone give a flat F over |delta - x| < w and the texture
events put the maximum at delta = x. peak_margin = (F_max - max F farther than 25 ms from the maximum) / (F_max -
F_min) reports how unique the peak is (near 0: a competing maximum); the factor stays a parameter (xaudit_run.py
--enlarge, default 3; --enlarge 2 reproduces the version-1 estimator).

Selection (section 10; the caller gives track ids: DSEC-Det track_id, PKU p11.assoc.associate on the labels): the
velocity of a label row is v = (c_next - c_prev) / (t_next - t_prev) (px/ms, c = box centre) from the previous and the
next label of the same track, both required and regular (0 < gap <= 1.5 frame intervals each); keep rows with
per-interval rho = |v| * T / sqrt(w * h) >= 0.25 (T = frame interval in ms), min side >= 10 event px and the box fully
inside the raster (B+ may be clipped), at every label time (or every N-th distinct label time), at most max_boxes per
recording: the kept rows with the smallest sha256 of '<rec>|<t_us>|<row>' (deterministic subsample). Labels that the
converter clipped (PKU: ERA-Flex prepare_sod clips the boxes to [0, W - 1] x [0, H - 1]) cannot leave the raster, so
for them 'fully inside' also excludes a box touching the clip limits (select_boxes clip=): such a box shows a truncated
object whose clipped edge does not move with it (a one-sided, biased F; review 2026-11-27). DSEC-Det tracks.npy boxes
are not clipped; boxes reaching beyond the raster fail the raster test.

Counting, per label time: sorted event times + searchsorted cut the events of all windows once and put each event in
the sub-bin between consecutive distinct window edges; one np.bincount count image per sub-bin over the union of the
B+ boxes of that label time; integral images (cumulative sums) give every box sum per sub-bin, and a window is the sum
of its sub-bins (exact; the default grid gives 42 sub-bins of 5 ms). The windows of injected label-time shifts x
(window centres x + delta: a label time shifted by +x ms) are counted in the same pass (offset_centers).

Decision for the DSEC-Det test split (section 10; xcal.gates recomputes it with the same rounding): n = round(delta /
50 ms) with Python's round; 'none' if n == 0 and the 95 percent interval lies inside (-25, 25) ms; 'offset' if n != 0
and the interval excludes 0; else 'inconclusive' (also when the statistic is missing, not 'ok' or not finite).

numpy and p11.stats only; Python 3.8 compatible; no I/O.
"""
import hashlib
import math

import numpy as np

from p11 import stats

SCHEMA = "xaudit.v1"
DELTA_MAX_MS = 100.0
DELTA_STEP_MS = 5.0
HALF_MS = 5.0
ENLARGE = 3.0  # contract version 2 (version 1: 2.0, which gives a spurious peak for edge-dominated events)
MIN_RHO = 0.25
MIN_SIDE_PX = 10.0
REGULAR_FRAMES = 1.5
MAX_BOXES = 4000
FLAT_TOL = 1e-6
MARGIN_EXCLUDE_MS = 25.0
LEVEL = 0.95
MIN_RECS = 3
FRAME_MS_DSEC = 50.0
HALF_FRAME_MS_DSEC = 25.0
INJECT_MS = (-50.0, -25.0, -10.0, 10.0, 25.0, 50.0)
INJECT_RECS = 10
PEAK_STATUSES = ("ok", "edge", "flat", "empty")
SELECT_DEFAULTS = dict(min_rho=MIN_RHO, min_side=MIN_SIDE_PX, regular=REGULAR_FRAMES, margin=0.0, every=1,
                       max_boxes=MAX_BOXES, enlarge=ENLARGE, clip=None)
FUNNEL = ("rows", "label_time_kept", "finite", "with_velocity", "fast", "min_side", "inside", "selected", "used")

# Static frame-label pairing per detector (contract section 10, from fact file F4 "Frame-label pairing ...").
PAIRING_TABLE = (
    dict(detector="ERA-Det", dataset="DSEC-Det", frame_for_label_at_t_i="i-1",
         source="ERA-Flex data/dsec_utils/dsec_data.py: pairs (i0, i1) of consecutive labelled images, events "
                "[t_i0, t_i1), image i0, labels of image i1 (get_tracks sync='back'); hosts/era/probe_era.py "
                "reference arm lag 1"),
    dict(detector="DAGr", dataset="DSEC-Det", frame_for_label_at_t_i="i-1",
         source="hosts/dagr/probe_dagr.py (DAGr sync='back'): event window [t_(i-1), t_i) with image i-1, labels "
                "of image i"),
    dict(detector="CAFR / FRN", dataset="DSEC-Det", frame_for_label_at_t_i="i",
         source="FRN DSEC loader: frame k, events (t_k - 50 ms, "
                "t_k], labels of image k (CSV name <seq>/left/<k:06d>.npz)"),
    dict(detector="FAOD (Align, Time Shift)", dataset="PKU-DAVIS-SOD", frame_for_label_at_t_i="i",
         source="FAOD config/dataset/base.yaml shift.label and shift.image: step j uses the event window ending at "
                "ts[j+1] with frame j+1 and the labels of frame j+1",
         note="FAOD Time Shift training shifts the frame index back by randint(1, 10) frames with probability 0.5 "
              "per sequence; its evaluation is paired"),
    dict(detector="ERA-Det", dataset="PKU-DAVIS-SOD", frame_for_label_at_t_i="i",
         source="ERA-Flex data/sod/dataset.py: paired j = i at test, events (t_i - 50 ms, t_i]"),
    dict(detector="CAFR / FRN", dataset="PKU-DAVIS-SOD", frame_for_label_at_t_i="i",
         source="FRN PKU-DAVIS-SOD loader: frame f with events (t_f - 50 ms, t_f] "
                "and the labels of frame f"),
)


# ------------------------------------------------------------------------------------------------ grids and boxes
def delta_grid(max_ms=DELTA_MAX_MS, step_ms=DELTA_STEP_MS):
    """Shift grid -max, -max + step, ..., +max (ms); max must be a multiple of step."""
    max_ms, step_ms = float(max_ms), float(step_ms)
    if not (step_ms > 0 and max_ms >= 0 and math.isfinite(max_ms)):
        raise ValueError("delta grid needs step > 0 and max >= 0, got max {} step {}".format(max_ms, step_ms))
    n = int(round(max_ms / step_ms))
    if abs(n * step_ms - max_ms) > 1e-9:
        raise ValueError("delta grid: max {} ms is not a multiple of the step {} ms".format(max_ms, step_ms))
    return np.arange(-n, n + 1, dtype=np.float64) * step_ms


def as_boxes(boxes):
    return np.asarray(boxes, dtype=np.float64).reshape(-1, 4)


def centres(boxes):
    """Box centres (n, 2) of xyxy boxes."""
    b = as_boxes(boxes)
    return np.stack([(b[:, 0] + b[:, 2]) / 2.0, (b[:, 1] + b[:, 3]) / 2.0], 1)


def sizes(boxes):
    """sqrt(w * h) of xyxy boxes (negative widths count as 0)."""
    b = as_boxes(boxes)
    return np.sqrt(np.clip(b[:, 2] - b[:, 0], 0.0, None) * np.clip(b[:, 3] - b[:, 1], 0.0, None))


def enlarge_boxes(boxes, hw, factor=ENLARGE):
    """B+: same centre, width and height times factor, clipped to the raster [0, W] x [0, H] (hw = (H, W))."""
    b = as_boxes(boxes)
    H, W = float(hw[0]), float(hw[1])
    c = centres(b)
    half_w = (b[:, 2] - b[:, 0]) * float(factor) / 2.0
    half_h = (b[:, 3] - b[:, 1]) * float(factor) / 2.0
    out = np.stack([c[:, 0] - half_w, c[:, 1] - half_h, c[:, 0] + half_w, c[:, 1] + half_h], 1)
    out[:, [0, 2]] = np.clip(out[:, [0, 2]], 0.0, W)
    out[:, [1, 3]] = np.clip(out[:, [1, 3]], 0.0, H)
    return out


def pixel_ranges(boxes, hw):
    """Integer pixel ranges [xa, xb) x [ya, yb) of the events inside xyxy boxes (x1 <= x < x2 and y1 <= y < y2 for
    integer pixels: xa = ceil(x1), xb = ceil(x2)), clipped to the raster hw = (H, W); (n, 4) int64 xa, ya, xb, yb."""
    b = as_boxes(boxes)
    H, W = int(hw[0]), int(hw[1])
    xa = np.clip(np.ceil(b[:, 0]), 0, W).astype(np.int64)
    xb = np.maximum(np.clip(np.ceil(b[:, 2]), 0, W).astype(np.int64), xa)
    ya = np.clip(np.ceil(b[:, 1]), 0, H).astype(np.int64)
    yb = np.maximum(np.clip(np.ceil(b[:, 3]), 0, H).astype(np.int64), ya)
    return np.stack([xa, ya, xb, yb], 1)


# ------------------------------------------------------------------------------------------------ counting
def window_edges(centers_ms, half_ms=HALF_MS):
    """Sub-bin edges (sorted distinct int64 us, relative to the label time) of the windows [c - h, c + h) and, per
    window, the index of its first edge and of its end edge: window w is the union of the sub-bins lo_idx[w] to
    hi_idx[w] - 1."""
    c = np.asarray(centers_ms, dtype=np.float64).reshape(-1)
    h = float(half_ms)
    if not (h > 0 and math.isfinite(h)):
        raise ValueError("half window must be positive, got {}".format(half_ms))
    if not c.size or not np.all(np.isfinite(c)):
        raise ValueError("window centres must be finite and non-empty")
    lo = np.round((c - h) * 1000.0).astype(np.int64)
    hi = np.round((c + h) * 1000.0).astype(np.int64)
    edges = np.unique(np.concatenate([lo, hi]))
    return edges, np.searchsorted(edges, lo), np.searchsorted(edges, hi)


def time_span_us(centers_ms, half_ms=HALF_MS):
    """(first, end) edge in us relative to the label time: the events of every window lie in
    [t_l + first, t_l + end)."""
    edges = window_edges(centers_ms, half_ms)[0]
    return int(edges[0]), int(edges[-1])


def _box_sums(sat, r, x0, y0):
    """Box sums per sub-bin from integral images sat (n_sub, ch + 1, cw + 1) of a crop at (x0, y0); r (k, 4) pixel
    ranges, clipped to the crop. Returns (n_sub, k)."""
    ch, cw = sat.shape[1] - 1, sat.shape[2] - 1
    xa = np.clip(r[:, 0] - x0, 0, cw)
    xb = np.clip(r[:, 2] - x0, 0, cw)
    ya = np.clip(r[:, 1] - y0, 0, ch)
    yb = np.clip(r[:, 3] - y0, 0, ch)
    return sat[:, yb, xb] - sat[:, ya, xb] - sat[:, yb, xa] + sat[:, ya, xa]


def _window_sums(s, lo_idx, hi_idx):
    """(C, k) window sums from (n_sub, k) sub-bin sums."""
    cs = np.zeros((s.shape[0] + 1,) + s.shape[1:], dtype=np.int64)
    np.cumsum(s, axis=0, out=cs[1:])
    return cs[hi_idx] - cs[lo_idx]


def count_windows(t, x, y, label_us, boxes, plus_boxes, centers_ms, half_ms, hw):
    """N_in and N_plus, (n, C) int64: events of window c (time in [t_l + c - h, t_l + c + h), us) inside box i and
    inside its enlarged box, for every box i (label time label_us[i], absolute us) and window centre c (ms).

    t, x, y: events (absolute us, integer event pixels) that cover every window of every box (the caller cuts them from
    the event file); unsorted input is sorted (stable). boxes and plus_boxes are xyxy event pixels; each box should lie
    inside its enlarged box (B is counted inside the crop of the B+ boxes of its label time). Events outside the raster
    lie in no box. Per label time: one count image per sub-bin (np.bincount) over the union of the B+ boxes, integral
    images, box sums, window sums (module text)."""
    t = np.asarray(t, dtype=np.int64).reshape(-1)
    x = np.asarray(x, dtype=np.int64).reshape(-1)
    y = np.asarray(y, dtype=np.int64).reshape(-1)
    if not (len(t) == len(x) == len(y)):
        raise ValueError("count_windows: t, x, y differ in length ({}, {}, {})".format(len(t), len(x), len(y)))
    lab = np.asarray(label_us, dtype=np.int64).reshape(-1)
    b = as_boxes(boxes)
    p = as_boxes(plus_boxes)
    n = len(lab)
    if len(b) != n or len(p) != n:
        raise ValueError("count_windows: {} label times, {} boxes, {} enlarged boxes".format(n, len(b), len(p)))
    if not (np.all(np.isfinite(b)) and np.all(np.isfinite(p))):
        raise ValueError("count_windows: boxes must be finite")
    edges, lo_idx, hi_idx = window_edges(centers_ms, half_ms)
    n_win = len(lo_idx)
    n_in = np.zeros((n, n_win), dtype=np.int64)
    n_plus = np.zeros((n, n_win), dtype=np.int64)
    if n == 0 or t.size == 0:
        return n_in, n_plus
    if t.size > 1 and np.any(np.diff(t) < 0):
        o = np.argsort(t, kind="stable")
        t, x, y = t[o], x[o], y[o]
    ri = pixel_ranges(b, hw)
    rp = pixel_ranges(p, hw)
    n_sub = len(edges) - 1
    order = np.argsort(lab, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(lab[order])) + 1)
    for g in groups:
        tl = int(lab[g[0]])
        a = int(np.searchsorted(t, tl + int(edges[0]), side="left"))
        e = int(np.searchsorted(t, tl + int(edges[-1]), side="left"))
        if e <= a:
            continue
        x0, x1 = int(rp[g, 0].min()), int(rp[g, 2].max())
        y0, y1 = int(rp[g, 1].min()), int(rp[g, 3].max())
        cw, ch = x1 - x0, y1 - y0
        if cw <= 0 or ch <= 0:
            continue
        xs, ys = x[a:e], y[a:e]
        m = (xs >= x0) & (xs < x1) & (ys >= y0) & (ys < y1)
        if not m.any():
            continue
        sub = np.searchsorted(edges, t[a:e][m] - tl, side="right") - 1
        flat = (sub * ch + (ys[m] - y0)) * cw + (xs[m] - x0)
        img = np.bincount(flat, minlength=n_sub * ch * cw).astype(np.int64, copy=False).reshape(n_sub, ch, cw)
        np.cumsum(img, axis=1, out=img)
        np.cumsum(img, axis=2, out=img)
        sat = np.zeros((n_sub, ch + 1, cw + 1), dtype=np.int64)
        sat[:, 1:, 1:] = img
        n_in[g] = _window_sums(_box_sums(sat, ri[g], x0, y0), lo_idx, hi_idx).T
        n_plus[g] = _window_sums(_box_sums(sat, rp[g], x0, y0), lo_idx, hi_idx).T
    return n_in, n_plus


def offset_centers(deltas_ms, offsets_ms=(0.0,)):
    """Window centres for label-time shifts: a label time shifted by +x ms has its windows at x + delta. Returns
    (centres_ms sorted distinct (rounded to 1 us), {x: index of x + delta in centres, in grid order}, sorted offsets
    with 0 included)."""
    d = np.asarray(deltas_ms, dtype=np.float64).reshape(-1)
    xs = sorted(set(float(v) for v in offsets_ms) | {0.0})
    cu = dict((xv, np.round((xv + d) * 1000.0).astype(np.int64)) for xv in xs)
    centres_us = np.unique(np.concatenate([cu[xv] for xv in xs]))
    index = dict((xv, np.searchsorted(centres_us, cu[xv])) for xv in xs)
    return centres_us.astype(np.float64) / 1000.0, index, xs


def offset_sums(n_in, n_plus, index, offsets):
    """Per-offset sums over the boxes: ((n_offsets, D) N_in, (n_offsets, D) N_plus) in the order of offsets."""
    n_in = np.asarray(n_in, dtype=np.int64)
    n_plus = np.asarray(n_plus, dtype=np.int64)
    if n_in.ndim != 2 or n_in.shape != n_plus.shape:
        raise ValueError("offset_sums: N_in {} and N_plus {} must be equal (n, C)".format(n_in.shape, n_plus.shape))
    si = np.stack([n_in[:, index[float(xv)]].sum(0) for xv in offsets]).astype(np.int64)
    sp = np.stack([n_plus[:, index[float(xv)]].sum(0) for xv in offsets]).astype(np.int64)
    return si, sp


# ------------------------------------------------------------------------------------------------ selection
def track_velocity(times_us, track, boxes, frame_ms, regular=REGULAR_FRAMES):
    """Central-difference velocity (n, 2) px/ms of every label row from the previous and the next label of the same
    track: v = (c_next - c_prev) / (t_next - t_prev); nan unless both neighbours exist with 0 < t - t_prev <= regular *
    frame_ms and 0 < t_next - t <= regular * frame_ms. Rows with track < 0 get nan. The current box never enters."""
    t = np.asarray(times_us, dtype=np.int64).reshape(-1)
    tr = np.asarray(track, dtype=np.int64).reshape(-1)
    c = centres(boxes)
    n = len(t)
    if len(tr) != n or len(c) != n:
        raise ValueError("track_velocity: {} times, {} track ids, {} boxes".format(n, len(tr), len(c)))
    v = np.full((n, 2), np.nan)
    if n < 3:
        return v
    order = np.lexsort((np.arange(n), t, tr))
    prv, cur, nxt = order[:-2], order[1:-1], order[2:]
    gap = float(regular) * float(frame_ms) * 1000.0
    dt1 = (t[cur] - t[prv]).astype(np.float64)
    dt2 = (t[nxt] - t[cur]).astype(np.float64)
    ok = (tr[cur] >= 0) & (tr[prv] == tr[cur]) & (tr[nxt] == tr[cur])
    ok &= (dt1 > 0) & (dt2 > 0) & (dt1 <= gap) & (dt2 <= gap)
    ok &= np.all(np.isfinite(c[prv]), 1) & np.all(np.isfinite(c[nxt]), 1)
    if ok.any():
        span_ms = (t[nxt[ok]] - t[prv[ok]]).astype(np.float64) / 1000.0
        v[cur[ok]] = (c[nxt[ok]] - c[prv[ok]]) / span_ms[:, None]
    return v


def every_mask(times_us, every=1):
    """Rows at every N-th distinct label time (time order, starting with the first)."""
    t = np.asarray(times_us, dtype=np.int64).reshape(-1)
    every = int(every)
    if every < 1:
        raise ValueError("every must be >= 1, got {}".format(every))
    if every == 1 or not len(t):
        return np.ones(len(t), dtype=bool)
    u = np.unique(t)
    return (np.searchsorted(u, t) % every) == 0


def hash_key(rec, t_us, row):
    """Deterministic 64-bit key of a label row: the first 16 hex digits of sha256('<rec>|<t_us>|<row>')."""
    s = "{}|{}|{}".format(rec, int(t_us), int(row)).encode("utf-8")
    return int(hashlib.sha256(s).hexdigest()[:16], 16)


def subsample(rec, times_us, rows, keep, max_boxes=MAX_BOXES):
    """keep capped at max_boxes rows: the kept rows with the smallest hash_key(rec, t, row) (max_boxes <= 0 or None:
    no cap)."""
    keep = np.asarray(keep, dtype=bool).reshape(-1).copy()
    idx = np.flatnonzero(keep)
    if max_boxes is None or int(max_boxes) <= 0 or len(idx) <= int(max_boxes):
        return keep
    t = np.asarray(times_us, dtype=np.int64).reshape(-1)
    r = np.asarray(rows, dtype=np.int64).reshape(-1)
    keys = np.array([hash_key(rec, t[i], r[i]) for i in idx], dtype=np.uint64)
    chosen = idx[np.lexsort((idx, keys))[:int(max_boxes)]]
    out = np.zeros(len(keep), dtype=bool)
    out[chosen] = True
    return out


def select_boxes(times_us, track, boxes, hw, frame_ms, min_rho=MIN_RHO, min_side=MIN_SIDE_PX, regular=REGULAR_FRAMES,
                 margin=0.0, every=1, clip=None):
    """Section 10 selection of label rows (boxes in event pixels). Returns dict(keep (n,) bool, v (n, 2) px/ms,
    rho (n,) per-interval rho (nan without velocity), funnel {name: count} in the order of FUNNEL up to 'selected').
    Fully inside: margin <= x1, margin <= y1, x2 <= W - margin, y2 <= H - margin; with clip = (x_max, y_max), the clip
    box [0, x_max] x [0, y_max] the label converter applied, a box touching it (x1 <= 0, y1 <= 0, x2 >= x_max or
    y2 >= y_max) shows a truncated object and is not fully inside either (module text)."""
    t = np.asarray(times_us, dtype=np.int64).reshape(-1)
    b = as_boxes(boxes)
    n = len(t)
    H, W = float(hw[0]), float(hw[1])
    w, h = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
    finite = np.all(np.isfinite(b), 1)
    v = track_velocity(t, track, b, frame_ms, regular)
    speed = np.sqrt(np.sum(v * v, 1))
    size = sizes(b)
    with np.errstate(divide="ignore", invalid="ignore"):
        rho = np.where(size > 0, speed * float(frame_ms) / np.where(size > 0, size, 1.0), np.nan)
    has_v = np.isfinite(speed)
    with np.errstate(invalid="ignore"):
        fast = has_v & np.isfinite(rho) & (rho >= float(min_rho))
        side = finite & (np.minimum(w, h) >= float(min_side))
        m = float(margin)
        inside = finite & (b[:, 0] >= m) & (b[:, 1] >= m) & (b[:, 2] <= W - m) & (b[:, 3] <= H - m)
        if clip is not None:
            cx, cy = float(clip[0]), float(clip[1])
            inside &= (b[:, 0] > 0.0) & (b[:, 1] > 0.0) & (b[:, 2] < cx) & (b[:, 3] < cy)
    funnel = dict(rows=int(n))
    k = every_mask(t, every)
    funnel["label_time_kept"] = int(k.sum())
    k = k & finite
    funnel["finite"] = int(k.sum())
    k = k & has_v
    funnel["with_velocity"] = int(k.sum())
    k = k & fast
    funnel["fast"] = int(k.sum())
    k = k & side
    funnel["min_side"] = int(k.sum())
    k = k & inside
    funnel["inside"] = int(k.sum())
    funnel["selected"] = int(k.sum())
    return dict(keep=k, v=v, rho=rho, funnel=funnel)


def prepare_boxes(rec, times_us, track, boxes, rows, hw, frame_ms, params=None):
    """Selection, deterministic cap and enlargement for one recording (params: SELECT_DEFAULTS keys). Returns
    dict(idx (rows used, sorted by (t, row)), label_us, boxes, plus, rho, funnel)."""
    p = dict(SELECT_DEFAULTS)
    p.update(params or {})
    t = np.asarray(times_us, dtype=np.int64).reshape(-1)
    r = np.asarray(rows, dtype=np.int64).reshape(-1)
    b = as_boxes(boxes)
    sel = select_boxes(t, track, b, hw, frame_ms, min_rho=p["min_rho"], min_side=p["min_side"],
                       regular=p["regular"], margin=p["margin"], every=p["every"], clip=p["clip"])
    keep = subsample(rec, t, r, sel["keep"], p["max_boxes"])
    idx = np.flatnonzero(keep)
    idx = idx[np.lexsort((r[idx], t[idx]))]
    funnel = dict(sel["funnel"])
    funnel["used"] = int(len(idx))
    return dict(idx=idx, label_us=t[idx], boxes=b[idx], plus=enlarge_boxes(b[idx], hw, p["enlarge"]),
                rho=sel["rho"][idx], funnel=funnel)


# ------------------------------------------------------------------------------------------------ curve and peak
def curve(n_in, n_plus):
    """F = N_in / N_plus (nan where N_plus == 0)."""
    a = np.asarray(n_in, dtype=np.float64)
    p = np.asarray(n_plus, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(p > 0, a / np.where(p > 0, p, 1.0), np.nan)


def _vertex(x0, x1, x2, y0, y1, y2):
    """Abscissa of the vertex of the parabola through three points (x0 < x1 < x2); x1 when they are collinear."""
    d1, d2 = x1 - x0, x1 - x2
    num = d1 * d1 * (y1 - y2) - d2 * d2 * (y1 - y0)
    den = d1 * (y1 - y2) - d2 * (y1 - y0)
    if den == 0 or not math.isfinite(den) or not math.isfinite(num):
        return float(x1)
    return float(x1 - 0.5 * num / den)


def peak(F, deltas_ms, flat_tol=FLAT_TOL):
    """(delta_star, status, index of the grid maximum) of a curve on the grid (module text: 'ok', 'edge', 'flat',
    'empty'). The first maximum wins ties; an interior maximum is refined by the three-point parabola."""
    f = np.asarray(F, dtype=np.float64).reshape(-1)
    d = np.asarray(deltas_ms, dtype=np.float64).reshape(-1)
    if f.size != d.size:
        raise ValueError("peak: curve of {} values on a grid of {}".format(f.size, d.size))
    if not f.size or not np.all(np.isfinite(f)):
        return float("nan"), "empty", -1
    if float(f.max() - f.min()) < float(flat_tol):
        return float("nan"), "flat", -1
    i = int(np.argmax(f))
    if i == 0 or i == f.size - 1:
        return float(d[i]), "edge", i
    return _vertex(d[i - 1], d[i], d[i + 1], f[i - 1], f[i], f[i + 1]), "ok", i


def peak_margin(F, deltas_ms, exclude_ms=MARGIN_EXCLUDE_MS, flat_tol=FLAT_TOL):
    """Uniqueness of the maximum of a curve: (F_max - max F at shifts farther than exclude_ms from the grid maximum) /
    (F_max - F_min). Near 0 when a second maximum as high as the first lies farther away; nan for an empty or flat
    curve or when no shift is that far."""
    f = np.asarray(F, dtype=np.float64).reshape(-1)
    d = np.asarray(deltas_ms, dtype=np.float64).reshape(-1)
    if not f.size or f.size != d.size or not np.all(np.isfinite(f)):
        return float("nan")
    span = float(f.max() - f.min())
    if span < float(flat_tol):
        return float("nan")
    i = int(np.argmax(f))
    far = np.abs(d - d[i]) > float(exclude_ms)
    if not far.any():
        return float("nan")
    return float((f[i] - f[far].max()) / span)


_WHY = {"edge": "maximum of F at the end of the delta grid", "flat": "F is flat (max - min < flat tolerance)",
        "empty": "no event in the enlarged boxes in at least one window (or no box)"}


def iv_delta(sums_in, sums_plus, deltas_ms, level=LEVEL, n_boxes=None, min_recs=MIN_RECS, flat_tol=FLAT_TOL):
    """Pooled delta_star with its delete-one-recording jackknife-t interval.

    sums_in, sums_plus: (R, D) per-recording sums over the boxes of N_in and N_plus on the grid deltas_ms. Returns
    (IV, F): IV = p11.stats.jackknife_values without theta_loo, plus jk_status, peak_status, peak_margin, n
    (= n_boxes), n_recordings, n_recordings_dropped (no event in any B+), loo_peak_status {status: count}; status =
    peak_status when that is not 'ok' (with why), else the jackknife status. F = the pooled curve (D,)."""
    d = np.asarray(deltas_ms, dtype=np.float64).reshape(-1)
    D = d.size
    A = np.asarray(sums_in, dtype=np.float64).reshape(-1, D)
    P = np.asarray(sums_plus, dtype=np.float64).reshape(-1, D)
    if A.shape != P.shape:
        raise ValueError("iv_delta: sums of shape {} and {}".format(A.shape, P.shape))
    use = P.sum(1) > 0
    A, P = A[use], P[use]
    R = int(A.shape[0])
    ta, tp = A.sum(0), P.sum(0)
    F = curve(ta, tp)
    est, pst, _ = peak(F, d, flat_tol)
    loo = np.full(R, np.nan)
    counts = dict((s, 0) for s in PEAK_STATUSES)
    for r in range(R):
        val, st, _ = peak(curve(ta - A[r], tp - P[r]), d, flat_tol)
        counts[st] += 1
        if st in ("ok", "edge"):
            loo[r] = val
    jk = stats.jackknife_values(est, loo, level=level, min_recs=min_recs)
    out = dict((k, v) for k, v in jk.items() if k != "theta_loo")
    out["jk_status"] = jk["status"]
    out["peak_status"] = pst
    out["peak_margin"] = peak_margin(F, d, flat_tol=flat_tol)
    if pst != "ok":
        out["status"] = pst
        out["why"] = _WHY[pst]
    out["n"] = None if n_boxes is None else int(n_boxes)
    out["n_recordings"] = R
    out["n_recordings_dropped"] = int((~use).sum())
    out["loo_peak_status"] = counts
    return out, F


def offset_key(x):
    """JSON key of an offset or age in ms: '-50', '10', '2.5'."""
    return "{:g}".format(float(x))


def injected_table(sums_by_offset, deltas_ms, offsets_ms, flat_tol=FLAT_TOL):
    """Injected label-time offsets: sums_by_offset = {x: (sums_in (R, D), sums_plus (R, D))} over the same recordings
    for x = 0 and every injected x. delta_star(x) is the peak of the pooled curve of offset x; expected = delta_star(0)
    - x; error = delta_star(x) - expected. Returns (table {offset_key: {offset_ms, delta_star, expected, error,
    status}}, summary {base_delta_star, base_status, max_abs_error (over offsets with both peaks 'ok'), n_ok,
    n_offsets})."""
    d = np.asarray(deltas_ms, dtype=np.float64).reshape(-1)
    D = d.size

    def _peak(xv):
        A, P = sums_by_offset[xv]
        A = np.asarray(A, dtype=np.float64).reshape(-1, D).sum(0)
        P = np.asarray(P, dtype=np.float64).reshape(-1, D).sum(0)
        return peak(curve(A, P), d, flat_tol)

    keys = dict((float(k), k) for k in sums_by_offset)
    if 0.0 not in keys:
        raise ValueError("injected_table: the sums of offset 0 are missing")
    base, bst, _ = _peak(keys[0.0])
    table = {offset_key(0.0): dict(offset_ms=0.0, delta_star=base, expected=base,
                                   error=0.0 if math.isfinite(base) else float("nan"), status=bst)}
    errs = []
    xs = sorted(set(float(v) for v in offsets_ms) - {0.0})
    for xv in xs:
        if xv not in keys:
            raise ValueError("injected_table: the sums of offset {} ms are missing".format(xv))
        val, st, _ = _peak(keys[xv])
        exp = base - xv
        err = val - exp
        table[offset_key(xv)] = dict(offset_ms=xv, delta_star=val, expected=exp, error=err, status=st)
        if st == "ok" and bst == "ok" and math.isfinite(err):
            errs.append(abs(err))
    summary = dict(base_delta_star=base, base_status=bst, max_abs_error=max(errs) if errs else float("nan"),
                   n_ok=len(errs), n_offsets=len(xs))
    return table, summary


# ------------------------------------------------------------------------------------------------ decision
def decision_rule(frame_ms=FRAME_MS_DSEC, half_ms=HALF_FRAME_MS_DSEC, level=LEVEL):
    return ("n = round(delta / {0:g} ms) (Python round); none if n == 0 and the {1:g} percent jackknife interval of "
            "delta lies inside (-{2:g}, {2:g}) ms; offset if n != 0 and the interval excludes 0; else inconclusive "
            "(also when the statistic is missing or its status is not ok)").format(frame_ms, 100.0 * level, half_ms)


def decide(iv, frame_ms=FRAME_MS_DSEC, half_ms=HALF_FRAME_MS_DSEC, level=LEVEL):
    """Decision of section 10 for the DSEC-Det test split from its IV of delta (ms). Returns dict(dsec_label_offset
    'none'|'offset'|'inconclusive', n_frames (int, None without a finite estimate), rule, reason, frame_ms,
    half_frame_ms)."""
    rule = decision_rule(frame_ms, half_ms, level)
    out = dict(dsec_label_offset="inconclusive", n_frames=None, rule=rule, reason="", frame_ms=float(frame_ms),
               half_frame_ms=float(half_ms))

    def _f(v):
        try:
            v = float(v)
        except (TypeError, ValueError):
            return float("nan")
        return v

    if not isinstance(iv, dict):
        out["reason"] = "no DSEC-Det test statistic (the test split was not audited or gave no box)"
        return out
    est, lo, hi = _f(iv.get("est")), _f(iv.get("lo")), _f(iv.get("hi"))
    if math.isfinite(est):
        out["n_frames"] = int(round(est / float(frame_ms)))
    st = iv.get("status")
    if st != "ok":
        out["reason"] = "delta status {}{}".format(st, " ({})".format(iv["why"]) if iv.get("why") else "")
        return out
    if not (math.isfinite(est) and math.isfinite(lo) and math.isfinite(hi)):
        out["reason"] = "delta or its interval is not finite"
        return out
    n = out["n_frames"]
    if n == 0 and lo > -float(half_ms) and hi < float(half_ms):
        out["dsec_label_offset"] = "none"
        out["reason"] = "n = 0 and the interval [{:.2f}, {:.2f}] ms lies inside (-{:g}, {:g}) ms".format(
            lo, hi, half_ms, half_ms)
    elif n != 0 and (lo > 0 or hi < 0):
        out["dsec_label_offset"] = "offset"
        out["reason"] = "n = {} and the interval [{:.2f}, {:.2f}] ms excludes 0".format(n, lo, hi)
    else:
        out["reason"] = "n = {}, interval [{:.2f}, {:.2f}] ms: neither rule holds".format(n, lo, hi)
    return out


def pairing_table():
    """Static frame-label pairing per detector (copies)."""
    return [dict(r) for r in PAIRING_TABLE]
