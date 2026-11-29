"""Self-test of the label-timing audit P0 (xcal contract sections 10 and 13, version 2, WP-B): xcal/audit.py and
xaudit_run.py.

Synthetic event streams: rectangles moving in separate horizontal lanes, whose four edges emit events over time and
whose interior emits texture events (40 percent), pixel = round(position + uniform jitter) (pixel centres at integer
coordinates, the convention of the box rule x1 <= x < x2), plus uniform background events; label boxes at the frame
times are stamped with a planted offset x (the label at t_l shows the object at t_l + x). Checks: window counts equal a
brute-force count; B+ (default 3 x B since contract version 2; 2 x B on request) and the window edges; the peak
statuses (ok with an exact parabolic vertex, edge, flat, empty); delta_star within 3 ms of the planted offsets 0, +50,
-25 (and +17 ms off the grid) with the jackknife interval containing the on-grid truths; edge status for offsets beyond
the grid; outline-only events (second maximum with the version-1 2x B+, unique peak with 3x); edge-dominated events
(only the edges perpendicular to the motion plus a texture share of 0.1: 3x recovers planted offsets 0 and -25 ms
within 3 ms, 2x does not); injected label-time shifts (one counting pass for all shifts equals shifted label times, and
delta_star(x) = delta_star(0) - x within 3 ms); the jackknife dict (keys, no theta_loo, recordings without events
left out, se from the leave-one-out peaks); the decision rule (none, offset, inconclusive); the selection (central
difference velocity, regular gaps, rho, min side, inside, every N, deterministic hash cap); Python 3.8 syntax and lazy
h5py in xaudit_run.py; py_compile of both files; the block reader of xaudit_run.py; and a full xaudit_run.py run on
synthetic PKU and DSEC folders (npz event files, --events-format npz, --no-registration-check, two pool workers,
one corrupt recording) plus its refusals. The core is loaded by file path (xcal/__init__.py belongs to WP-A); no h5py.

Run: P11_LOCAL_TEST=1 python tests/selftest_xaudit.py <new empty tmpdir>   (numpy only; no detector, no torch)
"""
import ast
import importlib.util
import json
import os
import py_compile
import subprocess
import sys

import numpy as np

CODE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, CODE)
from p11 import guard, stats  # noqa: E402

FAILS = []
AUDIT_PY = os.path.join(CODE, "xcal", "audit.py")
RUN_PY = os.path.join(CODE, "xscripts", "xaudit_run.py")
HW_PKU, HW_DSEC = (260, 346), (240, 320)


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + ("  ({})".format(info) if info else ""), flush=True)
    if not cond:
        FAILS.append(name)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------------------------------------ synthetic data
def obj_box(ob, t_us):
    """xyxy box (n, 4) of an object at times t_us."""
    dt = (np.asarray(t_us, dtype=np.float64) - ob["t0"]) / 1000.0
    cx = ob["cx0"] + ob["vx"] * dt
    cy = ob["cy0"] + ob["vy"] * dt
    return np.stack([cx - ob["w"] / 2.0, cy - ob["h"] / 2.0, cx + ob["w"] / 2.0, cy + ob["h"] / 2.0], -1)


def gen_events(rng, objs, span, hw, rate_edge, rate_tex, rate_bg, edges="all"):
    """Events of every object on its outline (rate_edge per ms; edges 'all': uniform along the four edges; 'perp': only
    the left and right edges, perpendicular to the horizontal motion, as real event cameras mostly fire) and inside it
    (texture, uniform in the box, rate_tex per ms), plus uniform background (rate_bg per ms over the raster); sorted by
    time."""
    H, W = hw
    t_lo, t_hi = span
    dur_ms = (t_hi - t_lo) / 1000.0
    ts, xs, ys = [], [], []
    for ob in objs:
        m = int(rng.poisson(rate_tex * dur_ms))
        tt = rng.integers(t_lo, t_hi, m)
        bb = obj_box(ob, tt)
        qx = bb[:, 0] + rng.uniform(0.0, 1.0, m) * ob["w"] + rng.uniform(-0.5, 0.5, m)
        qy = bb[:, 1] + rng.uniform(0.0, 1.0, m) * ob["h"] + rng.uniform(-0.5, 0.5, m)
        ts.append(tt)
        xs.append(np.floor(qx + 0.5).astype(np.int64))
        ys.append(np.floor(qy + 0.5).astype(np.int64))
        n = int(rng.poisson(rate_edge * dur_ms))
        t = rng.integers(t_lo, t_hi, n)
        b = obj_box(ob, t)
        w, h = float(ob["w"]), float(ob["h"])
        if edges == "perp":
            left = rng.random(n) < 0.5
            px = np.where(left, b[:, 0], b[:, 2]) + rng.uniform(-0.5, 0.5, n)
            py = b[:, 1] + rng.uniform(0.0, 1.0, n) * h + rng.uniform(-0.5, 0.5, n)
            ts.append(t)
            xs.append(np.floor(px + 0.5).astype(np.int64))
            ys.append(np.floor(py + 0.5).astype(np.int64))
            continue
        u = rng.uniform(0.0, 2.0 * (w + h), n)
        px, py = np.empty(n), np.empty(n)
        top = u < w
        right = (u >= w) & (u < w + h)
        bottom = (u >= w + h) & (u < 2 * w + h)
        left = u >= 2 * w + h
        px[top], py[top] = b[top, 0] + u[top], b[top, 1]
        px[right], py[right] = b[right, 2], b[right, 1] + (u[right] - w)
        px[bottom], py[bottom] = b[bottom, 2] - (u[bottom] - w - h), b[bottom, 3]
        px[left], py[left] = b[left, 0], b[left, 3] - (u[left] - 2 * w - h)
        px += rng.uniform(-0.5, 0.5, n)
        py += rng.uniform(-0.5, 0.5, n)
        ts.append(t)
        xs.append(np.floor(px + 0.5).astype(np.int64))
        ys.append(np.floor(py + 0.5).astype(np.int64))
    nb = int(rng.poisson(rate_bg * dur_ms))
    ts.append(rng.integers(t_lo, t_hi, nb))
    xs.append(rng.integers(0, W, nb))
    ys.append(rng.integers(0, H, nb))
    t, x, y = np.concatenate(ts), np.concatenate(xs), np.concatenate(ys)
    keep = (x >= 0) & (x < W) & (y >= 0) & (y < H)
    t, x, y = t[keep], x[keep], y[keep]
    o = np.argsort(t, kind="stable")
    return t[o].astype(np.int64), x[o], y[o]


def synth_rec(seed, hw, frame_us, n_frames, n_obj=3, t0_us=1000000, rate_edge=36.0, rate_tex=24.0, rate_bg=40.0,
              edges="all"):
    """One recording: objects in horizontal lanes (speed 0.16-0.22 px/ms, integer sizes 16-22 px, outline and texture
    events; edges as in gen_events), events over the label span +- 200 ms, label times t0 + i * frame."""
    rng = np.random.default_rng([20261127, int(seed)])
    H, W = hw
    span = (t0_us - 200000, t0_us + (n_frames - 1) * frame_us + 200000)
    dur_ms = (span[1] - span[0]) / 1000.0
    objs = []
    for o in range(n_obj):
        w, h = int(rng.integers(16, 23)), int(rng.integers(16, 23))
        v = float(rng.uniform(0.16, 0.22)) * (1.0 if rng.random() < 0.5 else -1.0)
        travel = abs(v) * dur_ms
        lo = w / 2.0 + 2.0 + (travel if v < 0 else 0.0)
        hi = W - w / 2.0 - 2.0 - (travel if v > 0 else 0.0)
        assert hi > lo, (lo, hi)
        cy = (o + 1.0) * H / (n_obj + 1.0) + float(rng.uniform(-3.0, 3.0))
        objs.append(dict(cx0=float(rng.uniform(lo, hi)), cy0=cy, vx=v, vy=0.0, w=w, h=h, t0=float(span[0]),
                         cls=o % 3))
    t, x, y = gen_events(rng, objs, span, hw, rate_edge, rate_tex, rate_bg, edges=edges)
    label_us = t0_us + np.arange(n_frames, dtype=np.int64) * int(frame_us)
    return dict(t=t, x=x, y=y, objs=objs, label_us=label_us, hw=hw, frame_ms=frame_us / 1000.0)


def label_table(rec, offset_ms):
    """Label rows (frame index, track, class, xyxy box) of every object at every label time; the box shows the object
    at label time + offset_ms."""
    fr, tr, cl, bx = [], [], [], []
    for i, tl in enumerate(rec["label_us"]):
        for o, ob in enumerate(rec["objs"]):
            fr.append(i)
            tr.append(o)
            cl.append(ob["cls"])
            bx.append(obj_box(ob, [tl + offset_ms * 1000.0])[0])
    return (np.asarray(fr, np.int64), np.asarray(tr, np.int64), np.asarray(cl, np.int64),
            np.asarray(bx, np.float64).reshape(-1, 4))


def core_sums(A, rec, name, offset_ms, deltas, offsets=(0.0,), params=None):
    """Per-recording (n_offsets, D) sums through the core: selection, cap, B+, one counting pass, offset sums."""
    fr, tr, _, bx = label_table(rec, offset_ms)
    times = rec["label_us"][fr]
    prep = A.prepare_boxes(name, times, tr, bx, np.arange(len(fr)), rec["hw"], rec["frame_ms"], params)
    centres, index, xs = A.offset_centers(deltas, offsets)
    n_in, n_plus = A.count_windows(rec["t"], rec["x"], rec["y"], prep["label_us"], prep["boxes"], prep["plus"],
                                   centres, A.HALF_MS, rec["hw"])
    si, sp = A.offset_sums(n_in, n_plus, index, xs)
    return si, sp, xs, prep


def brute_counts(t, x, y, label_us, boxes, centres, half_ms, hw):
    H, W = hw
    inr = (x >= 0) & (x < W) & (y >= 0) & (y < H)
    out = np.zeros((len(label_us), len(centres)), np.int64)
    for i in range(len(label_us)):
        b = boxes[i]
        inb = inr & (x >= b[0]) & (x < b[2]) & (y >= b[1]) & (y < b[3])
        for j, c in enumerate(centres):
            lo = int(label_us[i]) + int(round((c - half_ms) * 1000.0))
            hi = int(label_us[i]) + int(round((c + half_ms) * 1000.0))
            out[i, j] = int(np.sum(inb & (t >= lo) & (t < hi)))
    return out


# ------------------------------------------------------------------------------------------------ core checks
def check_counting(A):
    rng = np.random.default_rng(11)
    hw = (60, 80)
    n = 20000
    t = rng.integers(0, 1000000, n).astype(np.int64)
    x = rng.integers(-2, 83, n)
    y = rng.integers(-2, 63, n)
    label_us = np.array([300000, 300000, 300000, 450000, 450000, 620000, 700000, 700000], np.int64)
    boxes = np.array([[10.3, 5.5, 30.7, 25.2], [-3.0, 10.0, 15.0, 30.0], [70.5, 5.0, 85.0, 20.0],
                      [20.0, 20.0, 40.0, 40.0], [21.1, 22.9, 39.4, 41.6], [0.0, 0.0, 80.0, 60.0],
                      [55.5, 40.2, 70.1, 58.9], [5.0, 44.0, 17.0, 60.5]])
    plus = A.enlarge_boxes(boxes, hw)
    centres = np.array([-37.5, -10.0, 0.0, 3.3, 12.5, 40.0])
    half = 6.0
    o = rng.permutation(n)
    n_in, n_plus = A.count_windows(t[o], x[o], y[o], label_us, boxes, plus, centres, half, hw)
    bi = brute_counts(t, x, y, label_us, boxes, centres, half, hw)
    bp = brute_counts(t, x, y, label_us, plus, centres, half, hw)
    check("window counts inside B equal a brute-force count (8 boxes, 4 label times, unsorted events)",
          np.array_equal(n_in, bi), "{} cells differ".format(int(np.sum(n_in != bi))))
    check("window counts inside B+ equal a brute-force count", np.array_equal(n_plus, bp),
          "{} cells differ".format(int(np.sum(n_plus != bp))))
    e_in, e_pl = A.count_windows(t[:0], x[:0], y[:0], label_us, boxes, plus, centres, half, hw)
    check("no events give zero counts", e_in.sum() == 0 and e_pl.sum() == 0 and e_in.shape == (8, 6))
    two = [[10.0, 20.0, 30.0, 30.0], [-4.0, 250.0, 10.0, 258.0]]
    p2 = A.enlarge_boxes(two, HW_PKU, 2.0)
    check("B+ with factor 2 (version 1) doubles width and height about the centre and clips to the raster",
          np.allclose(p2, [[0.0, 15.0, 40.0, 35.0], [0.0, 246.0, 17.0, 260.0]]), str(p2.tolist()))
    p3 = A.enlarge_boxes(two, HW_PKU)
    check("B+ default (contract version 2): ENLARGE = 3, width and height tripled about the centre, clipped; the "
          "selection default uses it", A.ENLARGE == 3.0 and A.SELECT_DEFAULTS["enlarge"] == 3.0
          and np.allclose(p3, [[0.0, 10.0, 50.0, 40.0], [0.0, 242.0, 24.0, 260.0]]), str(p3.tolist()))
    deltas = A.delta_grid()
    edges, lo, hi = A.window_edges(deltas, A.HALF_MS)
    check("default grid: 41 shifts -100..+100 ms, 42 sub-bins of 5 ms, window = sub-bins [lo, hi)",
          len(deltas) == 41 and deltas[0] == -100 and deltas[-1] == 100 and len(edges) == 43 and
          np.all(np.diff(edges) == 5000) and np.all(hi - lo == 2) and edges[lo[20]] == -5000 and
          edges[hi[20]] == 5000)
    r = A.pixel_ranges([[10.0, 5.0, 20.0, 15.0], [10.2, 5.7, 19.9, 15.01]], (30, 30))
    check("pixel ranges follow x1 <= x < x2 for integer pixels", r.tolist() == [[10, 5, 20, 15], [11, 6, 20, 16]],
          str(r.tolist()))


def check_peak(A):
    d = A.delta_grid()
    f = 1.0 - 0.001 * (d - 7.3) ** 2
    v, st, _ = A.peak(f, d)
    check("peak: parabolic refinement recovers the vertex of a parabola (7.3 ms)", st == "ok" and abs(v - 7.3) < 1e-9,
          "{} {}".format(v, st))
    v, st, _ = A.peak(d.copy(), d)
    check("peak: maximum at +100 ms gives status edge and the end value", st == "edge" and v == 100.0)
    v, st, _ = A.peak(-d, d)
    check("peak: maximum at -100 ms gives status edge", st == "edge" and v == -100.0)
    v, st, _ = A.peak(np.full(len(d), 0.3) + 1e-8 * np.sin(d), d)
    check("peak: max - min < 1e-6 gives status flat and nan", st == "flat" and np.isnan(v))
    g = np.ones(len(d))
    g[3] = np.nan
    check("peak: a nan window gives status empty", A.peak(g, d)[1] == "empty")
    h = np.zeros(len(d))
    h[20] = h[21] = 1.0
    v, st, _ = A.peak(h, d)
    check("peak: a two-point plateau peaks at its midpoint", st == "ok" and abs(v - 2.5) < 1e-12, str(v))
    P = np.random.default_rng(3).integers(100, 1000, (4, len(d))) * 4
    iv, _ = A.iv_delta(P // 4, P, d)
    check("iv_delta: proportional sums (F constant) give status flat, est nan", iv["status"] == "flat" and
          np.isnan(iv["est"]), iv["status"])
    P2 = P.copy()
    P2[:, 5] = 0
    iv, _ = A.iv_delta(P2 // 4, P2, d)
    check("iv_delta: a window without events gives status empty", iv["status"] == "empty")


def check_planted(A, recs, deltas):
    for x0, ongrid in ((0.0, True), (50.0, True), (-25.0, True), (17.0, False)):
        rows = [core_sums(A, r, "rec{}".format(i), x0, deltas) for i, r in enumerate(recs)]
        S = np.stack([s[0][0] for s in rows])
        P = np.stack([s[1][0] for s in rows])
        nb = int(sum(len(s[3]["idx"]) for s in rows))
        iv, F = A.iv_delta(S, P, deltas, n_boxes=nb)
        err = iv["est"] - x0
        check("planted label offset {:+g} ms: delta_star within 3 ms, status ok".format(x0),
              iv["status"] == "ok" and abs(err) <= 3.0,
              "est {:.3f} [{:.3f}, {:.3f}] status {} R {} n {}".format(iv["est"], iv["lo"], iv["hi"], iv["status"],
                                                                      iv["R"], iv["n"]))
        if ongrid:
            check("planted label offset {:+g} ms: the jackknife interval contains the truth".format(x0),
                  iv["lo"] <= x0 <= iv["hi"], "[{:.3f}, {:.3f}]".format(iv["lo"], iv["hi"]))
        if x0 == 0.0:
            check("jackknife dict: stats keys, no theta_loo, n boxes, R recordings, df R-1, level 0.95",
                  all(k in iv for k in ("est", "lo", "hi", "se", "df", "level", "R", "n_ok", "status", "n")) and
                  "theta_loo" not in iv and iv["n"] == nb and iv["R"] == len(recs) and iv["df"] == len(recs) - 1 and
                  iv["level"] == 0.95 and iv["n_recordings"] == len(recs))
            ta, tp = S.sum(0).astype(float), P.sum(0).astype(float)
            loo = np.array([A.peak(A.curve(ta - S[r], tp - P[r]), deltas)[0] for r in range(len(recs))])
            R = len(recs)
            se = float(np.sqrt((R - 1) / R * np.sum((loo - loo.mean()) ** 2)))
            q = stats.t_ppf(0.975, R - 1)
            check("jackknife se and interval from the leave-one-recording-out peaks",
                  abs(iv["se"] - se) < 1e-12 and abs(iv["lo"] - (iv["est"] - q * se)) < 1e-9,
                  "{} vs {}".format(iv["se"], se))
            S0 = np.vstack([S, np.zeros((1, S.shape[1]), np.int64)])
            P0 = np.vstack([P, np.zeros((1, P.shape[1]), np.int64)])
            iv0, _ = A.iv_delta(S0, P0, deltas, n_boxes=nb)
            check("a recording without any event in B+ is left out of the jackknife",
                  iv0["R"] == len(recs) and iv0["n_recordings_dropped"] == 1 and iv0["est"] == iv["est"])
            check("per recording: every synthetic recording peaks within 3 ms of the truth",
                  all(abs(A.peak(A.curve(S[r], P[r]), deltas)[0]) <= 3.0 for r in range(len(recs))))
            check("peak margin of the pooled curve (outline + texture events) is clearly positive",
                  iv["peak_margin"] > 0.15, "{:.3f}".format(iv["peak_margin"]))
    for x0, end in ((115.0, 100.0), (-120.0, -100.0)):
        rows = [core_sums(A, r, "rec{}".format(i), x0, deltas) for i, r in enumerate(recs)]
        iv, _ = A.iv_delta(np.stack([s[0][0] for s in rows]), np.stack([s[1][0] for s in rows]), deltas)
        check("planted offset {:+g} ms beyond the grid: status edge at {:+g} ms".format(x0, end),
              iv["status"] == "edge" and iv["est"] == end and iv["peak_status"] == "edge",
              "{} {}".format(iv["status"], iv["est"]))


def check_outline_only(A, deltas):
    """Known property (xcal/audit.py): outline-only events (an untextured rectangle, events on all four edges) give a
    second maximum as high as the main one with the version-1 2x B+; 3x (the default) keeps the peak unique."""
    recs = [synth_rec(50 + i, HW_PKU, 40000, 20, rate_edge=60.0, rate_tex=0.0) for i in range(6)]
    res = {}
    for enl in (2.0, 3.0):
        rows = [core_sums(A, r, "edge{}".format(i), 0.0, deltas, params=dict(enlarge=enl)) for i, r in enumerate(recs)]
        F = A.curve(np.stack([s[0][0] for s in rows]).sum(0), np.stack([s[1][0] for s in rows]).sum(0))
        res[enl] = (A.peak(F, deltas), A.peak_margin(F, deltas))
    check("outline-only events, 2x B+ (version 1): a second maximum > 25 ms away nearly as high (peak margin < 0.1)",
          res[2.0][1] < 0.1, "margin {:.3f}, peak {}".format(res[2.0][1], res[2.0][0]))
    (v3, st3, _), m3 = res[3.0]
    check("outline-only events, 3x B+ (default): unique peak within 3 ms of the planted 0 ms (peak margin > 0.15)",
          st3 == "ok" and abs(v3) <= 3.0 and m3 > 0.15, "delta* {:.3f} margin {:.3f}".format(v3, m3))


def check_edge_dominated(A, deltas):
    """Why B+ is 3 x B (contract version 2): events only on the edges perpendicular to the motion (left and right
    edges of horizontally moving boxes) plus a texture share of 0.1 and background. With 2x, a shift between w/2 and
    w leaves only the trailing edge counted, inside B and B+ alike, so F peaks far from the planted offset; 3x recovers
    it. 8 recordings, pooled curve with the recording jackknife."""
    recs = [synth_rec(70 + i, HW_PKU, 40000, 20, rate_edge=54.0, rate_tex=6.0, edges="perp") for i in range(8)]
    for x0 in (0.0, -25.0):
        res = {}
        for enl in (2.0, 3.0):
            rows = [core_sums(A, r, "perp{}".format(i), x0, deltas, params=dict(enlarge=enl))
                    for i, r in enumerate(recs)]
            res[enl], _ = A.iv_delta(np.stack([s[0][0] for s in rows]), np.stack([s[1][0] for s in rows]), deltas)
        i3, i2 = res[3.0], res[2.0]
        txt = "3x {:+.2f} [{:+.2f}, {:+.2f}] {} margin {:.3f}; 2x {:+.2f} [{:+.2f}, {:+.2f}] {} margin {:.3f}".format(
            i3["est"], i3["lo"], i3["hi"], i3["status"], i3["peak_margin"], i2["est"], i2["lo"], i2["hi"],
            i2["status"], i2["peak_margin"])
        check("edge-dominated events (perpendicular edges, texture share 0.1), planted {:+g} ms: 3x B+ recovers it "
              "within 3 ms".format(x0), i3["status"] == "ok" and abs(i3["est"] - x0) <= 3.0, txt)
        check("edge-dominated events, planted {:+g} ms: 2x B+ (version 1) does not (spurious trailing-edge "
              "peak)".format(x0), not (i2["status"] == "ok" and abs(i2["est"] - x0) <= 3.0), txt)


def check_injection(A, recs, deltas):
    inject = [-50.0, -25.0, -10.0, 10.0, 25.0, 50.0]
    x0 = 10.0
    r0 = recs[0]
    fr, tr, _, bx = label_table(r0, x0)
    times = r0["label_us"][fr]
    prep = A.prepare_boxes("rec0", times, tr, bx, np.arange(len(fr)), r0["hw"], r0["frame_ms"])
    centres, index, xs = A.offset_centers(deltas, inject)
    n_in, n_plus = A.count_windows(r0["t"], r0["x"], r0["y"], prep["label_us"], prep["boxes"], prep["plus"], centres,
                                   A.HALF_MS, r0["hw"])
    s_in, s_pl = A.count_windows(r0["t"], r0["x"], r0["y"], prep["label_us"] + 25000, prep["boxes"], prep["plus"],
                                 deltas, A.HALF_MS, r0["hw"])
    check("one counting pass for all shifts equals counting with label times shifted by +25 ms",
          np.array_equal(n_in[:, index[25.0]], s_in) and np.array_equal(n_plus[:, index[25.0]], s_pl))
    check("offset centres: 61 distinct centres -150..+150 ms for the default injection",
          len(centres) == 61 and centres[0] == -150.0 and centres[-1] == 150.0 and xs == sorted(inject + [0.0]))
    rows = [core_sums(A, r, "rec{}".format(i), x0, deltas, offsets=inject) for i, r in enumerate(recs)]
    sums = {}
    for j, xv in enumerate(rows[0][2]):
        sums[xv] = (np.stack([s[0][j] for s in rows]), np.stack([s[1][j] for s in rows]))
    table, summ = A.injected_table(sums, deltas, inject)
    errs = dict((k, v["error"]) for k, v in table.items())
    check("injected offsets: base delta_star(0) within 3 ms of the planted +10 ms",
          summ["base_status"] == "ok" and abs(summ["base_delta_star"] - x0) <= 3.0, str(summ["base_delta_star"]))
    check("injected offsets: delta_star(x) = delta_star(0) - x within 3 ms for x = -50..+50",
          summ["n_ok"] == 6 and summ["max_abs_error"] <= 3.0 and
          sorted(table) == sorted(["-50", "-25", "-10", "0", "10", "25", "50"]),
          "max |error| {:.3f}; {}".format(summ["max_abs_error"], {k: round(v, 3) for k, v in errs.items()}))
    check("injected table arithmetic: expected = base - x and error = delta_star - expected",
          all(abs(v["expected"] - (summ["base_delta_star"] - v["offset_ms"])) < 1e-12 and
              abs(v["error"] - (v["delta_star"] - v["expected"])) < 1e-12 for v in table.values()))
    # shifts that are multiples of the 5 ms grid step re-index the same windows (error 0 by construction); shifts off
    # the grid count new windows, a genuine resampling check
    off = [-7.0, 12.0]
    rows = [core_sums(A, r, "rec{}".format(i), x0, deltas, offsets=off) for i, r in enumerate(recs)]
    sums = {}
    for j, xv in enumerate(rows[0][2]):
        sums[xv] = (np.stack([s[0][j] for s in rows]), np.stack([s[1][j] for s in rows]))
    table, summ = A.injected_table(sums, deltas, off)
    check("injected shifts off the grid (-7, +12 ms): delta_star(x) = delta_star(0) - x within 3 ms",
          summ["n_ok"] == 2 and summ["max_abs_error"] <= 3.0 and summ["max_abs_error"] > 0,
          "errors {}".format({k: round(v["error"], 3) for k, v in table.items()}))


def check_decision(A):
    def iv(est, lo, hi, status="ok"):
        return dict(est=est, lo=lo, hi=hi, status=status)

    cases = [
        ("none: n = 0 and the interval inside (-25, 25)", iv(2.0, -3.0, 7.0), "none", 0),
        ("offset: +1 frame, interval excludes 0", iv(52.0, 44.0, 60.0), "offset", 1),
        ("offset: -1 frame, interval excludes 0", iv(-48.0, -55.0, -41.0), "offset", -1),
        ("inconclusive: n = 0 but the interval reaches 25 ms", iv(10.0, -5.0, 26.0), "inconclusive", 0),
        ("inconclusive: n = 1 but the interval contains 0", iv(30.0, -5.0, 65.0), "inconclusive", 1),
        ("inconclusive: status edge", iv(100.0, 90.0, 110.0, "edge"), "inconclusive", 2),
        ("inconclusive: status insufficient", iv(1.0, float("nan"), float("nan"), "insufficient"), "inconclusive", 0),
        ("Python round: delta 25 ms gives n = 0 (then inconclusive)", iv(25.0, 20.0, 30.0), "inconclusive", 0),
    ]
    for name, d, want, n in cases:
        got = A.decide(d)
        check("decision " + name, got["dsec_label_offset"] == want and got["n_frames"] == n,
              "{} n {}".format(got["dsec_label_offset"], got["n_frames"]))
    got = A.decide(None)
    check("decision without a DSEC-Det test statistic is inconclusive with n_frames None",
          got["dsec_label_offset"] == "inconclusive" and got["n_frames"] is None and "round" in got["rule"])
    pt = A.pairing_table()
    check("pairing table: ERA-Det and DAGr pair label i with frame i-1, CAFR on DSEC-Det and PKU hosts with frame i",
          len(pt) >= 4 and all(set(("detector", "dataset", "frame_for_label_at_t_i", "source")) <= set(r) for r in pt)
          and [r["frame_for_label_at_t_i"] for r in pt if r["detector"] in ("ERA-Det", "DAGr") and
               r["dataset"] == "DSEC-Det"] == ["i-1", "i-1"] and
          all(r["frame_for_label_at_t_i"] == "i" for r in pt if r["dataset"] == "PKU-DAVIS-SOD"))


def check_selection(A):
    t = np.array([0, 40000, 80000, 120000, 200000, 240000, 280000, 0, 40000, 40000, 80000], np.int64)
    tr = np.array([0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1], np.int64)
    cx = np.array([10.0, 18.0, 26.0, 34.0, 50.0, 58.0, 66.0, 100.0, 101.0, 101.0, 102.0])
    b = np.stack([cx - 10, np.full(11, 50.0), cx + 10, np.full(11, 70.0)], 1)
    v = A.track_velocity(t, tr, b, 40.0)
    ok = np.isfinite(v[:, 0])
    check("velocity: central difference (c_next - c_prev) / (t_next - t_prev) in px/ms",
          abs(v[1, 0] - 0.2) < 1e-12 and abs(v[2, 0] - 0.2) < 1e-12 and abs(v[5, 0] - 0.2) < 1e-12 and v[1, 1] == 0)
    check("velocity: first and last rows, an 80 ms gap (> 1.5 frames) and same-time duplicates are unavailable",
          ok.tolist() == [False, True, True, False, False, True, False, False, False, False, False], str(ok.tolist()))
    sel = A.select_boxes(t, tr, b, HW_PKU, 40.0)
    check("selection: rho = |v| T / sqrt(w h) = 0.4 and kept rows have velocity, rho >= 0.25, side >= 10, inside",
          abs(sel["rho"][1] - 0.2 * 40.0 / 20.0) < 1e-12 and sel["keep"].tolist() == ok.tolist() and
          sel["funnel"]["with_velocity"] == 3 and sel["funnel"]["selected"] == 3)
    slow = A.select_boxes(t, tr, b, HW_PKU, 40.0, min_rho=0.5)
    small = A.select_boxes(t, tr, b, HW_PKU, 40.0, min_side=25.0)
    out = b.copy()
    out[2] = [340.0, 50.0, 360.0, 70.0]
    outside = A.select_boxes(t, tr, out, HW_PKU, 40.0)
    check("selection: rho, min side and fully-inside thresholds drop rows",
          slow["funnel"]["selected"] == 0 and small["funnel"]["selected"] == 0 and not outside["keep"][2] and
          bool(outside["keep"][5]) and outside["funnel"]["inside"] == outside["funnel"]["min_side"] - 1)
    # labels clipped by the converter (PKU: [0, 345] x [0, 259]): a middle box touching x2 = 345 or x1 = 0 shows a
    # truncated object; it passes the raster test but not 'fully inside' with clip = (W - 1, H - 1)
    tc = np.tile(np.array([0, 40000, 80000], np.int64), 3)
    trc = np.repeat(np.arange(3, dtype=np.int64), 3)
    bc = np.array([[max(x1, 0.0), 100.0, min(x1 + 20.0, 345.0), 120.0]
                   for x1 in (100.0, 110.0, 120.0, 315.0, 325.0, 335.0, -10.0, 0.0, 10.0)])
    no_clip = A.select_boxes(tc, trc, bc, HW_PKU, 40.0)
    clipped = A.select_boxes(tc, trc, bc, HW_PKU, 40.0, clip=(345.0, 259.0))
    prep = A.prepare_boxes("r", tc, trc, bc, np.arange(9), HW_PKU, 40.0, dict(clip=(345.0, 259.0)))
    check("selection: a box touching the converter's clip limits (x1 = 0, x2 = 345) is not fully inside with clip",
          no_clip["keep"].tolist() == [False, True, False] * 3 and
          clipped["keep"].tolist() == [False, True, False] + [False] * 6 and
          clipped["funnel"]["min_side"] == 3 and clipped["funnel"]["inside"] == 1 and prep["idx"].tolist() == [1],
          "{} {}".format(no_clip["keep"].tolist(), clipped["keep"].tolist()))
    tt = np.repeat(np.arange(10, dtype=np.int64) * 40000, 2)
    m = A.every_mask(tt, 3)
    check("every N: rows of every third distinct label time", m.tolist() == [i // 2 % 3 == 0 for i in range(20)])
    keep = np.ones(200, bool)
    tt = np.repeat(np.arange(100, dtype=np.int64) * 40000, 2)
    rows = np.arange(200)
    s1 = A.subsample("001_test_normal", tt, rows, keep, 50)
    s2 = A.subsample("001_test_normal", tt, rows, keep, 50)
    s3 = A.subsample("002_test_normal", tt, rows, keep, 50)
    keys = np.array([A.hash_key("001_test_normal", tt[i], rows[i]) for i in range(200)], dtype=np.uint64)
    want = np.zeros(200, bool)
    want[np.argsort(keys, kind="stable")[:50]] = True
    check("cap: deterministic, max_boxes rows with the smallest sha256 keys, depends on the recording",
          s1.sum() == 50 and np.array_equal(s1, s2) and np.array_equal(s1, want) and not np.array_equal(s1, s3) and
          A.subsample("x", tt, rows, keep, 0).sum() == 200)


def check_sources(tmp):
    for path in (AUDIT_PY, RUN_PY, os.path.abspath(__file__)):
        name = os.path.relpath(path, CODE).replace("\\", "/")
        with open(path, "rb") as f:
            src = f.read().decode("utf-8")
        try:
            ast.parse(src, feature_version=(3, 8))
            ok = True
        except SyntaxError as e:
            ok = False
            info = str(e)
        check("Python 3.8 syntax: " + name, ok, "" if ok else info)
        try:
            py_compile.compile(path, cfile=os.path.join(tmp, "_pyc", name + "c"), doraise=True)
            check("py_compile " + name, True)
        except py_compile.PyCompileError as e:
            check("py_compile " + name, False, str(e).splitlines()[-1])
        check("file starts with a docstring: " + name, isinstance(ast.get_docstring(ast.parse(src)), str))

    def top_imports(path):
        with open(path, "rb") as f:
            tree = ast.parse(f.read().decode("utf-8"))
        names = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                names |= set(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                names.add(node.module.split(".")[0])
        return names, tree

    heavy = {"h5py", "hdf5plugin", "torch", "scipy", "sklearn", "cv2", "matplotlib"}
    names, _ = top_imports(AUDIT_PY)
    check("xcal/audit.py imports only numpy, the standard library and p11",
          names <= {"hashlib", "math", "numpy", "p11"}, str(sorted(names)))
    names, tree = top_imports(RUN_PY)
    inner = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            inner |= set(a.name for a in node.names)
    check("xaudit_run.py: no module-level h5py/hdf5plugin/torch/scipy/cv2; h5py imported inside a function",
          not (names & heavy) and "h5py" in inner, str(sorted(names)))


def event_mapping(t, x, y, dtype_t=np.int64):
    """Arrays of an events.h5 / events_2x.h5 file: events/t relative to t_offset, ms_to_idx[m] = first event with
    t - t_offset >= m ms."""
    t = np.asarray(t, np.int64)
    off = int(t[0]) if len(t) else 0
    rel = t - off
    n_ms = int(rel[-1] // 1000 + 2) if len(rel) else 2
    ms = np.searchsorted(rel, np.arange(n_ms, dtype=np.int64) * 1000, side="left").astype(np.int64)
    return {"events_t": rel.astype(dtype_t), "events_x": np.asarray(x).astype(np.uint16),
            "events_y": np.asarray(y).astype(np.uint16), "events_p": np.ones(len(rel), np.uint8),
            "t_offset": np.asarray(off, np.int64), "ms_to_idx": ms}


def check_block_reader(A, run, recs, deltas):
    r = recs[1]
    fr, tr, _, bx = label_table(r, 0.0)
    prep = A.prepare_boxes("rec1", r["label_us"][fr], tr, bx, np.arange(len(fr)), r["hw"], r["frame_ms"])
    centres, index, xs = A.offset_centers(deltas, [-25.0, 25.0])
    ref_in, ref_pl = A.count_windows(r["t"], r["x"], r["y"], prep["label_us"], prep["boxes"], prep["plus"], centres,
                                     A.HALF_MS, r["hw"])
    m = event_mapping(r["t"], r["x"], r["y"])
    h5 = run._NpzEvents(m)
    n_in, n_pl, info = run.count_recording(h5, prep["label_us"], prep["boxes"], prep["plus"], centres, A.HALF_MS,
                                           r["hw"], block_us=150000)
    check("xaudit_run block reader (event_density window_slice/read_events, 150 ms blocks) equals one-pass counts",
          np.array_equal(n_in, ref_in) and np.array_equal(n_pl, ref_pl) and info["blocks"] > 3,
          "blocks {}".format(info["blocks"]))
    check("xaudit_run label clip: PKU [0, 345] x [0, 259] (ERA-Flex prepare_sod), DSEC-Det none",
          run.label_clip("pku", HW_PKU) == [345.0, 259.0] and run.label_clip("dsec", HW_DSEC) is None)


# ------------------------------------------------------------------------------------------------ end to end
def save_npy(path, arr):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "xb") as f:
        np.save(f, arr)


def write_pku(root, name, cond, seed, offset_ms, corrupt=False):
    d = os.path.join(root, "test", cond, name)
    os.makedirs(d, exist_ok=True)
    rec = synth_rec(seed, HW_PKU, 40000, 20)
    fr, _, cl, bx = label_table(rec, offset_ms)
    lab = np.concatenate([fr[:, None], cl[:, None], bx], 1).astype(np.float32)
    save_npy(os.path.join(d, "labels.npy"), lab)
    save_npy(os.path.join(d, "frames_t.npy"), rec["label_us"].astype(np.int64))
    if corrupt:
        with open(os.path.join(d, "events.h5"), "xb") as f:
            f.write(b"this is not an event file" * 10)
    else:
        guard.atomic_save_npz(os.path.join(d, "events.h5"), **event_mapping(rec["t"], rec["x"], rec["y"]))
    with open(os.path.join(d, "DONE"), "x") as f:
        f.write("")


def write_dsec(root, split, name, seed, offset_ms, extra_rows=0):
    d = os.path.join(root, split, name)
    rec = synth_rec(seed, HW_DSEC, 50000, 15)
    fr, tr, cl, bx = label_table(rec, offset_ms)
    dt = np.dtype([("t", "<u8"), ("x", "<f4"), ("y", "<f4"), ("w", "<f4"), ("h", "<f4"), ("class_id", "u1"),
                   ("class_confidence", "<f4"), ("track_id", "<u4")])
    n = len(fr) + extra_rows
    arr = np.zeros(n, dt)
    b640 = bx * 2.0
    arr["t"][:len(fr)] = rec["label_us"][fr]
    arr["x"][:len(fr)], arr["y"][:len(fr)] = b640[:, 0], b640[:, 1]
    arr["w"][:len(fr)], arr["h"][:len(fr)] = b640[:, 2] - b640[:, 0], b640[:, 3] - b640[:, 1]
    arr["class_id"][:len(fr)] = 2
    arr["class_confidence"] = 1.0
    arr["track_id"][:len(fr)] = tr
    for k in range(extra_rows):   # rows whose time is no image timestamp (a static box of its own track)
        i = len(fr) + k
        arr["t"][i] = rec["label_us"][k] + 1
        arr["x"][i], arr["y"][i], arr["w"][i], arr["h"][i] = 100.0, 100.0, 40.0, 40.0
        arr["track_id"][i] = 999
    save_npy(os.path.join(d, "object_detections", "left", "tracks.npy"), arr)
    os.makedirs(os.path.join(d, "images"), exist_ok=True)
    with open(os.path.join(d, "images", "timestamps.txt"), "x") as f:
        f.write("".join("{}\n".format(int(v)) for v in rec["label_us"]))
    guard.atomic_save_npz(os.path.join(d, "events", "left", "events_2x.h5"),
                          **event_mapping(rec["t"], rec["x"], rec["y"], np.uint32))


def run_script(args, env_extra=None, drop=()):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    env.update(env_extra or {})
    for k in drop:
        env.pop(k, None)
    r = subprocess.run([sys.executable, RUN_PY] + list(args), cwd=CODE, env=env, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, timeout=900)
    return r.returncode, r.stdout.decode("utf-8", "replace")


def no_nan(text):
    def bad(c):
        raise ValueError("non-JSON constant {}".format(c))
    return json.loads(text, parse_constant=bad)


def check_end_to_end(tmp):
    pku_root = os.path.join(tmp, "data", "PKU_SOD")
    dsec_root = os.path.join(tmp, "data", "DSEC")
    pku = [("001_test_normal", "normal", 101), ("002_test_normal", "normal", 102), ("003_test_low_light", "low_light",
           103), ("004_test_motion_blur", "motion_blur", 104)]
    for name, cond, seed in pku:
        write_pku(pku_root, name, cond, seed, 20.0)
    write_pku(pku_root, "005_test_normal", "normal", 105, 20.0, corrupt=True)
    os.makedirs(os.path.join(pku_root, "test", "normal", "006_test_normal"))   # no DONE: listed as missing
    test_seqs = [("interlaken_00_a", 201), ("thun_01_a", 202), ("zurich_city_12_a", 203)]
    train_seqs = [("zurich_city_00_a", 301), ("zurich_city_01_a", 302)]
    for name, seed in test_seqs:
        write_dsec(dsec_root, "test", name, seed, 0.0, extra_rows=3 if name == "thun_01_a" else 0)
    for name, seed in train_seqs:
        write_dsec(dsec_root, "train", name, seed, -50.0)
    out = os.path.join(tmp, "out_main")
    p11root = os.path.join(tmp, "p11root")
    os.makedirs(p11root)
    base = ["--pku-root", pku_root, "--dsec-root", dsec_root, "--events-format", "npz"]
    env = dict(P11_LOCAL_TEST="1", P11_ROOT=p11root)
    code, text = run_script(base + ["--dsec-split", "test,train", "--no-registration-check", "--workers", "2",
                                    "--out", out], env)
    check("xaudit_run.py on synthetic PKU and DSEC folders exits 0", code == 0, text[-1500:] if code else "")
    jpath = os.path.join(out, "xaudit.json")
    if not os.path.isfile(jpath):
        check("xaudit.json written", False, text[-1500:])
        return
    with open(jpath, "rb") as f:
        doc = no_nan(f.read().decode("utf-8"))
    check("xaudit.json: schema xaudit.v1 with config, pku, dsec_det, decision, pairing_table (no NaN tokens)",
          doc.get("schema") == "xaudit.v1" and all(k in doc for k in ("created", "config", "pku", "dsec_det",
                                                                       "decision", "pairing_table")))
    pk = doc["pku"]
    iv = pk["pooled"]
    check("PKU pooled delta_star within 3 ms of the planted +20 ms (4 recordings, jackknife ok)",
          iv["status"] == "ok" and abs(iv["est"] - 20.0) <= 3.0 and iv["R"] == 4 and iv["lo"] <= 20.0 <= iv["hi"],
          "est {} [{}, {}] {}".format(iv["est"], iv["lo"], iv["hi"], iv["status"]))
    check("PKU section keys: by_condition (3 conditions, 2 recordings -> insufficient), n_boxes, n_recordings",
          sorted(pk["by_condition"]) == ["low_light", "motion_blur", "normal"] and
          pk["by_condition"]["normal"]["status"] == "insufficient" and pk["n_recordings"] == 4 and pk["n_boxes"] > 0
          and pk["n_boxes"] == iv["n"])
    s = pk["injected_summary"] or {}
    check("PKU injected offsets on the first recordings: max |error| <= 3 ms, the corrupt recording excluded",
          sorted(pk["injected"]) == sorted(["-50", "-25", "-10", "0", "10", "25", "50"]) and
          s.get("n_ok") == 6 and s.get("max_abs_error") is not None and s["max_abs_error"] <= 3.0 and
          s.get("recordings") == [p[0] for p in pku], str(s))
    check("corrupt recording reported and excluded; recording without DONE listed as missing",
          pk["failed_recordings"] == ["005_test_normal"] and len(doc["failed_recordings"]) == 1 and
          "Traceback" in (doc["failed_recordings"][0].get("error") or "") and
          [m["rec"] for m in doc["missing_recordings"]] == ["006_test_normal"] and "[!]" in text)
    ds = doc["dsec_det"]
    te, trn = ds["test"], ds["train"]
    check("DSEC-Det test delta_star within 3 ms of the planted 0 ms (3 sequences)",
          te["status"] == "ok" and abs(te["est"]) <= 3.0 and te["R"] == 3,
          "est {} [{}, {}] {}".format(te["est"], te["lo"], te["hi"], te["status"]))
    check("DSEC-Det train split (--dsec-split test,train) estimated separately: within 3 ms of -50 ms",
          trn is not None and abs(trn["est"] + 50.0) <= 3.0 and trn["status"] == "insufficient", str(trn))
    check("DSEC per_sequence: 5 sequences with delta_star and n_boxes near the planted values",
          sorted(ds["per_sequence"]) == sorted([n for n, _ in test_seqs + train_seqs]) and
          all(abs(ds["per_sequence"][n]["delta_star"]) <= 3.0 for n, _ in test_seqs) and
          all(abs(ds["per_sequence"][n]["delta_star"] + 50.0) <= 3.0 for n, _ in train_seqs) and
          all(ds["per_sequence"][n]["n_boxes"] > 0 for n in ds["per_sequence"]))
    check("peak margins reported for the pooled statistics and every recording",
          all(isinstance(v.get("peak_margin"), float) and v["peak_margin"] > 0.1 for v in
              [iv, te] + list(pk["per_recording"].values()) + list(ds["per_sequence"].values())))
    tc = ds["timestamp_check"]
    check("DSEC timestamp check: 3 label rows without an image timestamp",
          tc["rows_without_image_timestamp"] == 3 and tc["label_rows"] == 5 * 15 * 3 + 3, str(tc))
    dec = doc["decision"]
    check("decision: dsec_label_offset none, n_frames 0", dec["dsec_label_offset"] == "none" and dec["n_frames"] == 0
          and "rule" in dec, str(dec))
    check("config records the grid, window, selection (B+ factor 3, the version-2 default), injection and criteria",
          doc["config"]["deltas_ms"][0] == -100 and doc["config"]["half_window_ms"] == 5.0 and
          doc["config"]["enlarge_factor"] == 3.0 and
          doc["config"]["min_rho_per_interval"] == 0.25 and doc["config"]["max_boxes"] == 4000 and
          doc["config"]["inject_ms"] == [-50.0, -25.0, -10.0, 10.0, 25.0, 50.0] and doc["config"]["dsec_frame_ms"] == 50
          and doc["config"]["workers"] == 2)
    md = os.path.join(out, "xaudit.md")
    with open(md, "rb") as f:
        mtxt = f.read().decode("utf-8")
    check("xaudit.md written with the decision, the injected table and the pairing table",
          "## Decision" in mtxt and "Injected label-time offsets" in mtxt and "Frame-label pairing" in mtxt)
    code, text = run_script(base + ["--no-registration-check", "--workers", "1", "--out", out], env)
    check("refuses a non-empty --out (nothing overwritten)", code == 1 and "[!]" in text and "not an empty" in text,
          text[-300:])
    code, text = run_script(base + ["--workers", "1", "--out", os.path.join(tmp, "out_reg")], env)
    check("refuses without a registration folder below P11_ROOT/explore/registration",
          code == 1 and "registration" in text and "[!]" in text and not os.path.exists(os.path.join(tmp, "out_reg")),
          text[-300:])
    os.makedirs(os.path.join(p11root, "explore", "registration", "xcal_20261127_000000"))   # incomplete: no SHA256SUMS
    code, text = run_script(base + ["--workers", "1", "--out", os.path.join(tmp, "out_badreg")], env)
    check("refuses when the newest registration does not verify (xcal.freeze.verify problems listed)",
          code == 1 and "does not verify" in text and "xcal_20261127_000000" in text and
          not os.path.exists(os.path.join(tmp, "out_badreg")), text[-300:])
    code, text = run_script(base + ["--no-registration-check", "--out", os.path.join(tmp, "out_x")],
                            {"P11_ROOT": p11root}, drop=("P11_LOCAL_TEST",))
    check("refuses --no-registration-check without P11_LOCAL_TEST=1", code == 1 and "P11_LOCAL_TEST" in text,
          text[-300:])
    code, text = run_script(["--datasets", "pku", "--pku-root", os.path.join(tmp, "nothing"), "--events-format", "npz",
                             "--no-registration-check", "--out", os.path.join(tmp, "out_y")], env)
    check("refuses when no recording is found", code == 1 and "no recording found" in text, text[-300:])
    crit_v1 = os.path.join(tmp, "criteria_v1_schema.yaml")
    with open(os.path.join(CODE, "config", "xcal_criteria.yaml"), "rb") as f:
        raw_crit = f.read()
    with open(crit_v1, "wb") as f:
        f.write(raw_crit.replace(b"schema: xcal.criteria.v2", b"schema: xcal.criteria.v1"))
    code, text = run_script(base + ["--criteria", crit_v1, "--no-registration-check", "--workers", "1", "--out",
                                    os.path.join(tmp, "out_v1crit")], env)
    check("refuses a criteria file of another schema (xcal.criteria.v1; contract version 3 reads xcal.criteria.v2)",
          code == 1 and "xcal.criteria.v2" in text and not os.path.exists(os.path.join(tmp, "out_v1crit")),
          text[-300:])
    code, text = run_script(base + ["--datasets", "dsec", "--recs", "thun_01_a,interlaken_00_a",
                                    "--no-registration-check", "--workers", "1", "--every", "2", "--out",
                                    os.path.join(tmp, "out_sub")], env)
    ok = code == 0
    if ok:
        with open(os.path.join(tmp, "out_sub", "xaudit.json"), "rb") as f:
            d2 = no_nan(f.read().decode("utf-8"))
        ok = (d2["pku"] is None and sorted(d2["dsec_det"]["per_sequence"]) == ["interlaken_00_a", "thun_01_a"] and
              d2["dsec_det"]["test"]["status"] == "insufficient" and d2["dsec_det"]["train"] is None and
              d2["decision"]["dsec_label_offset"] == "inconclusive" and d2["config"]["every"] == 2 and
              d2["dsec_det"]["selection"]["test"]["label_time_kept"] < d2["dsec_det"]["selection"]["test"]["rows"])
    check("--datasets dsec --recs --every 2: two sequences, train null, R < 3 gives an inconclusive decision", ok,
          text[-600:] if not ok else "")


def main(tmp):
    os.makedirs(tmp, exist_ok=True)
    if os.listdir(tmp):
        print("FAIL tmp folder {} is not empty (use a fresh folder)".format(tmp))
        print("SELFTEST xaudit FAILED: tmp")
        return 1
    A = load("xcal_audit_selftest", AUDIT_PY)
    run = load("xaudit_run_selftest", RUN_PY)
    deltas = A.delta_grid()
    check_counting(A)
    check_peak(A)
    recs = [synth_rec(i, HW_PKU, 40000, 20) for i in range(6)]
    check_planted(A, recs, deltas)
    check_outline_only(A, deltas)
    check_edge_dominated(A, deltas)
    check_injection(A, recs, deltas)
    check_decision(A)
    check_selection(A)
    check_sources(tmp)
    check_block_reader(A, run, recs, deltas)
    check_end_to_end(tmp)
    print("SELFTEST xaudit", "FAILED: " + ", ".join(FAILS) if FAILS else "ALL PASSED")
    return 1 if FAILS else 0


if __name__ == "__main__":
    os.environ.setdefault("P11_LOCAL_TEST", "1")
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "."))
