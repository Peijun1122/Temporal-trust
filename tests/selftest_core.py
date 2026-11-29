"""Self-test of the core library (WP01): shard schema p11.v2, variant plan, centre estimators, label jitter.

Run: P11_LOCAL_TEST=1 python tests/selftest_core.py <tmpdir>   (numpy only; no detector, no torch)
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from p11 import guard, jitter, plan, schema  # noqa: E402

FAILS = []


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  ({info})" if info else ""))
    if not cond:
        FAILS.append(name)


def raises(fn, exc):
    try:
        fn()
    except exc:
        return True
    except Exception:  # noqa: BLE001 - the wrong exception type is a failure of the check
        return False
    return False


def boxes_of(centres, size):
    c = np.asarray(centres, dtype=np.float64).reshape(-1, 2)
    return np.concatenate([c - size / 2.0, c + size / 2.0], 1)


def track_index(times, centres_by_track, size=20.0, missing=()):
    """Labels of several tracks at label times `times`; missing: set of (label index, track) left out."""
    t_idx, tracks, boxes = [], [], []
    for tr, cs in centres_by_track.items():
        for i in range(len(times)):
            if (i, tr) in missing or cs[i] is None:
                continue
            t_idx.append(i)
            tracks.append(tr)
            boxes.append(boxes_of(cs[i], size)[0])
    return plan.TrackIndex(np.asarray(t_idx), np.asarray(tracks), np.asarray(boxes)), \
        np.asarray(t_idx), np.asarray(tracks), np.asarray(boxes)


def line_at(ts, cs, t_eval):
    ts = np.asarray(ts, dtype=np.float64)
    cs = np.asarray(cs, dtype=np.float64)
    if len(ts) == 1:
        return cs[0]
    return np.array([np.polyval(np.polyfit(ts - t_eval, cs[:, a], 1), 0.0) for a in range(2)])


def test_canonical_passes():
    S = schema
    check("canonical passes step", S.canonical_passes(("sync", "lag", "shift"), (3, 1, 2, 2)) ==
          [("sync", 0), ("lag", 1), ("lag", 2), ("lag", 3)])
    check("canonical passes step withheld and events_withheld",
          S.canonical_passes(("events_withheld", "lag", "withheld", "sync", "shift_rand"), (1, 2), "step") ==
          [("sync", 0), ("lag", 1), ("lag", 2), ("withheld", 0), ("events_withheld", 0)])
    check("canonical passes stateless equals step",
          S.canonical_passes(("sync", "lag", "withheld"), (1, 2, 3), "stateless") ==
          S.canonical_passes(("sync", "lag", "withheld"), (1, 2, 3), "step"))
    check("canonical passes persistent with withheld",
          S.canonical_passes(("sync", "lag", "withheld"), (2, 1), "persistent") ==
          [("sync", 0), ("lag", 1), ("lag", 2), ("withheld", 0), ("withheld", 1), ("withheld", 2)])
    check("canonical passes persistent without withheld",
          S.canonical_passes(("sync", "lag"), (1, 2, 3, 4), "persistent") ==
          [("sync", 0)] + [("lag", k) for k in (1, 2, 3, 4)])
    check("canonical passes without lag", S.canonical_passes(("sync", "withheld"), (1, 2)) ==
          [("sync", 0), ("withheld", 0)])
    check("arm codes", S.arm_code("events_withheld") == 9 and S.arm_code(np.int8(3)) == 3 and
          raises(lambda: S.arm_code("nope"), KeyError) and raises(lambda: S.arm_code(42), ValueError))
    check("variant priority covers every arm", set(S.VARIANT_PRIORITY) == set(S.ARMS))


def make_writer(C=3, P_passes=None, kind="yolox"):
    w = schema.ShardWriter("core", "rec0_test_normal", num_classes=C, meta=dict(img_hw=[100, 120]))
    return w


def row(i, arm, k, **extra):
    r = dict(t_idx=i, t_us=1000 * i, obj=0, arm=schema.arm_code(arm), k=k, frame_us=1000 * (i - k),
             ref_us=1000 * (i - k) if k else -1, shift=(0.0, 0.0), cand=7, cand_level=0, box=[10, 10, 5, 5],
             objness=0.9, gR=np.nan)
    r.update(extra)
    return r


def test_writer(tmp):
    C = 3
    w = schema.ShardWriter("core", "rec0_test_normal", num_classes=C, meta=dict(img_hw=[100, 120], mode="step"))
    w.add([0.1, 0.8, 0.1], **row(5, "sync", 0))
    w.add([0.1, 0.7, 0.2], **row(5, "lag", 1, ev_support=1))
    w.add([0.2, 0.6, 0.2], **row(5, "events_withheld", 0, ev_support=0))
    check("add refuses unknown fields", raises(lambda: w.add([0.3, 0.3, 0.4], bogus=1, **row(6, "sync", 0)), KeyError))
    check("add refuses missing fields", raises(lambda: w.add([0.3, 0.3, 0.4], t_idx=1), KeyError))
    check("add refuses a wrong class count", raises(lambda: w.add([0.5, 0.5], **row(6, "sync", 0)), ValueError))
    check("add_dets needs arm and k", raises(lambda: w.add_dets(5, np.zeros((0, 4)), [], []), TypeError) and
          raises(lambda: w.add_dets(5, np.zeros((0, 4)), [], [], arm="lag"), TypeError))
    w.add_dets(5, [[1, 2, 30, 40], [5, 5, 9, 9]], [0.9, 0.3], [1, 0], arm="sync", k=0)
    w.add_dets(5, np.zeros((0, 4)), [], [], arm="lag", k=1)  # empty pass
    w.add_dets(5, [[2, 2, 31, 41]], [0.8], [1], arm=schema.ARMS["events_withheld"], k=0)
    passes = schema.canonical_passes(("sync", "lag", "events_withheld"), (1,), "step")
    P = len(passes)
    check("add_anchors before the layout raises",
          raises(lambda: w.add_anchors(5, [], [], np.zeros((0, P, 4)), np.zeros((0, P, C))), ValueError))
    grid = dict(strides=[8, 16, 32], grid_hw=[[13, 15], [7, 8], [4, 4]], level_offsets=[0, 195, 251])
    rule = dict(kind="yolox", conf=0.1, cmp=">=", nms=0.45, score="obj*cls_max", stored_score="cls_conf")
    w.set_anchor_layout(passes, rule, grid)
    w.set_anchor_layout(passes, dict(rule), dict(grid))  # same layout again: no change
    check("a different anchor layout raises",
          raises(lambda: w.set_anchor_layout(passes[:2], rule, grid), ValueError))
    rng = np.random.default_rng(1)
    N = 4
    box = rng.normal(50, 10, (N, P, 4))
    cl = rng.normal(0, 2, (N, P, C))
    ob = rng.normal(0, 2, (N, P))
    mask = np.ones((N, P), bool)
    mask[1, 2] = False
    check("YOLOX anchors without objectness raise",
          raises(lambda: w.add_anchors(5, np.arange(N), np.zeros(N), box, cl), ValueError))
    check("anchors with a wrong pass count raise",
          raises(lambda: w.add_anchors(5, np.arange(N), np.zeros(N), box[:, :2], cl[:, :2], ob[:, :2]), ValueError))
    w.add_anchors(5, [3, 17, 200, 252], [0, 0, 1, 2], box, cl, ob, mask)
    w.add_anchors(6, [], [], np.zeros((0, P, 4)), np.zeros((0, P, C)), np.zeros((0, P)))  # zero kept anchors
    labels = schema.make_labels([0, 1000, 2000, 3000, 4000, 5000, 6000],
                                [np.zeros((0, 4))] * 5 + [[[8, 8, 13, 13]], np.zeros((0, 4))],
                                [np.zeros(0)] * 5 + [[1], np.zeros(0)], None, frame_us=np.arange(7) * 1000,
                                per_label_ignore=[None] * 5 + [[[0, 0, 4, 4], [90, 90, 99, 99]], None])
    arrs = w.arrays(labels)
    p = os.path.join(tmp, "core_v2.npz")
    if os.path.exists(p):
        os.remove(p)
    guard.atomic_save_npz(p, **arrs)
    sh = schema.load_shard(p)
    m = sh["meta"]
    check("meta schema p11.v2 and anchor layout", m["schema"] == "p11.v2" and m["anchors"] is True and
          m["anchor_passes"] == [[0, 0], [1, 1], [9, 0]] and m["anchor_rule"]["kind"] == "yolox")
    check("ev_support column: given values and default -1", sh["ev_support"].dtype == np.int8 and
          sh["ev_support"].tolist() == [-1, 1, 0])
    check("det_frames lists every pass, also the empty one",
          sh["det_frames"].tolist() == [[5, 0, 0], [5, 1, 1], [5, 9, 0]] and len(sh["det_box"]) == 3 and
          sh["det_arm"].tolist() == [0, 0, 9] and sh["det_cls"].dtype == np.int16)
    check("anchor dtypes", sh["anc_box"].dtype == np.float32 and sh["anc_cls"].dtype == np.float16 and
          sh["anc_obj"].dtype == np.float16 and sh["anc_mask"].dtype == bool and sh["anc_flat"].dtype == np.int32
          and sh["anc_level"].dtype == np.int8 and sh["anc_t_idx"].dtype == np.int32)
    check("anchor shapes", sh["anc_box"].shape == (N, P, 4) and sh["anc_cls"].shape == (N, P, C) and
          sh["anc_obj"].shape == (N, P) and sh["anc_mask"].shape == (N, P) and sh["anc_t_idx"].tolist() == [5] * N)
    check("anc_frames holds the zero-anchor decision time", sh["anc_frames"].tolist() == [5, 6])
    check("anchor values round trip", np.allclose(sh["anc_box"], box.astype(np.float32)) and
          np.allclose(sh["anc_cls"].astype(np.float32), cl, atol=2e-3 * np.abs(cl).max()) and
          not sh["anc_mask"][1, 2] and sh["anc_mask"].sum() == N * P - 1)
    check("ignore regions stored", sh["lab_ign_box"].shape == (2, 4) and sh["lab_ign_t_idx"].tolist() == [5, 5])
    check("no ignore keys without ignore regions",
          "ign_box" not in schema.make_labels([0], [np.zeros((0, 4))], [np.zeros(0)], per_label_ignore=[None]))
    part = schema.load_shard(p, keys=["arm", "anc_box", "nonexistent"])
    check("load_shard(keys) loads only those arrays plus meta", sorted(part) == ["anc_box", "arm", "meta"] and
          part["meta"]["cell"] == "core")
    # empty anchor dump of a RetinaNet layout: correct empty shapes, no objectness key
    w2 = schema.ShardWriter("core", "rec1", num_classes=C)
    rrule = dict(kind="retinanet", conf=0.05, cmp=">", nms=0.5, score="cls", stored_score="cls")
    w2.set_anchor_layout([("sync", 0), ("withheld", 0)], rrule, dict(level_offsets=[0, 900], per_cell=9))
    check("RetinaNet anchors with objectness raise", raises(
        lambda: w2.add_anchors(1, [0], [0], np.zeros((1, 2, 4)), np.zeros((1, 2, C)), np.zeros((1, 2))), ValueError))
    w2.add_anchors(1, [], [], np.zeros((0, 2, 4)), np.zeros((0, 2, C)))
    a2 = w2.arrays(schema.make_labels([0, 1], [np.zeros((0, 4))] * 2, [np.zeros(0)] * 2))
    check("empty RetinaNet dump shapes", a2["anc_box"].shape == (0, 2, 4) and a2["anc_cls"].shape == (0, 2, C) and
          a2["anc_mask"].shape == (0, 2) and "anc_obj" not in a2 and a2["anc_frames"].tolist() == [1] and
          "det_frames" not in a2 and a2["ev_support"].shape == (0,))
    # a v1 shard (no anchors, no ev_support, schema p11.v1) still loads
    v1 = {k: v for k, v in arrs.items() if not k.startswith("anc_") and k != "ev_support"}
    meta1 = json.loads(str(arrs["meta"]))
    for k in ("anchor_passes", "anchor_rule", "anchor_grid", "anchors"):
        meta1.pop(k, None)
    meta1["schema"] = "p11.v1"
    v1["meta"] = np.asarray(json.dumps(meta1))
    p1 = os.path.join(tmp, "core_v1.npz")
    if os.path.exists(p1):
        os.remove(p1)
    guard.atomic_save_npz(p1, **v1)
    s1 = schema.load_shard(p1)
    check("v1 shard loads", s1["meta"]["schema"] == "p11.v1" and "ev_support" not in s1 and "anc_box" not in s1
          and len(s1["arm"]) == 3)


def test_estimators():
    iv = 40_000.0
    # regular label times; one track at constant velocity, one with uneven times, one with missing neighbours
    T = 12
    t_reg = np.arange(T) * iv
    t_unev = t_reg + np.array([0, 3, -4, 6, -2, 5, 0, -6, 4, -3, 2, 0]) * 1000.0
    rng = np.random.default_rng(3)
    cent = {0: [np.array([30.0, 40.0]) + np.array([2.0, -1.0]) * i + rng.normal(0, 0.7, 2) for i in range(T)],
            1: [np.array([80.0, 60.0]) + np.array([-1.5, 0.5]) * i + rng.normal(0, 0.7, 2) for i in range(T)]}
    ok_lfo, ok_old, ok_id, n_id = True, True, True, 0
    for times, missing in ((t_reg, ()), (t_unev, ()), (t_unev, {(9, 0), (4, 1)}), (t_reg, {(8, 0), (5, 1)})):
        ti, t_idx, tracks, boxes = track_index(times, cent, missing=missing)
        cc = {tr: {int(i): plan._centre(b) for i, tt, b in zip(t_idx, tracks, boxes) if tt == tr} for tr in cent}
        for tr in cent:
            for i in range(4, T - 2):
                for k in (1, 2, 3):
                    j = i - k
                    cn = plan.now_centre(ti, times, i, tr, iv)
                    co = plan.old_centre(ti, times, j, tr, i, iv, k=k)
                    fw = plan.fit_weights(ti, times, i, j, tr, iv, k=k)
                    if cn is None or co is None:
                        ok_id &= fw is None
                        continue
                    n_id += 1
                    now_idx = plan._now_labels(ti, times, i, tr, iv)
                    if k == 1:
                        want = line_at([times[m] for m in now_idx], [cc[tr][m] for m in now_idx], times[j])
                        ok_lfo &= bool(np.abs(co - want).max() < 1e-7)
                    else:
                        nb = [m for m in (j - 1, j + 1) if m in cc[tr] and plan._near(times, m, j, iv) and m != i]
                        idx = [j - 1, j, j + 1] if len(nb) == 2 else [j]
                        want = line_at([times[m] for m in idx], [cc[tr][m] for m in idx], times[j])
                        ok_old &= bool(np.abs(co - want).max() < 1e-7)
                    sn = sum(w * cc[tr][int(m)] for m, w in zip(fw["now_idx"], fw["now_w"]))
                    so = sum(w * cc[tr][int(m)] for m, w in zip(fw["old_idx"], fw["old_w"]))
                    ok_id &= bool(np.abs(sn - cn).max() < 1e-9 and np.abs(so - co).max() < 1e-9)
                    ok_id &= bool(np.allclose(plan.apply_weights(ti, fw["now_idx"], fw["now_w"], tr), cn, atol=1e-9))
    check("old_centre at k = 1 is the leave-t-out line at t_j", ok_lfo)
    check("old_centre at k >= 2 keeps the earlier rule", ok_old)
    check("fit_weights reproduce both centres (k = 1, 2, 3; uneven times, missing neighbours)", ok_id and n_id > 50,
          f"n={n_id}")
    check("old_centre needs k as a keyword", raises(lambda: plan.old_centre(ti, t_reg, 3, 0, 5, iv), TypeError))
    # symmetric case: displacement noise per axis a + b - 2c = 0.10 (k = 1) and 0.25 (k = 2)
    ti, *_ = track_index(t_reg, {0: [np.array([50.0, 50.0]) + np.array([1.0, 0.5]) * i for i in range(T)]})
    f1 = plan.fit_weights(ti, t_reg, 6, 5, 0, iv, k=1)
    f2 = plan.fit_weights(ti, t_reg, 6, 4, 0, iv, k=2)
    v1, v2 = f1["a"] + f1["b"] - 2 * f1["c"], f2["a"] + f2["b"] - 2 * f2["c"]
    check("a + b - 2c is 0.10 at k = 1 and 0.25 at k = 2", abs(v1 - 0.10) < 1e-12 and abs(v2 - 0.25) < 1e-12,
          f"{v1:.6f} {v2:.6f}")
    # Monte Carlo: per-axis variance of d at k = 1 under 1 px jitter is 0.10 (20,000 draws)
    n = 20_000
    rng = np.random.default_rng(11)
    base = np.array([60.0, 70.0]) + np.array([2.5, -1.0]) * np.arange(7)[:, None]
    jit = rng.normal(0, 1.0, (n, 7, 2))
    t_idx = np.tile(np.arange(7), n)
    tracks = np.repeat(np.arange(n), 7)
    cs = (base[None] + jit).reshape(-1, 2)
    ti = plan.TrackIndex(t_idx, tracks, boxes_of(cs, 20.0))
    tt = np.arange(7) * iv
    d = np.array([plan.now_centre(ti, tt, 4, tr, iv) - plan.old_centre(ti, tt, 3, tr, 4, iv, k=1)
                  for tr in range(n)])
    var = float(d.var(axis=0).mean())
    check("Monte Carlo: per-axis variance of d at k = 1 is 0.10 sigma^2", abs(var / 0.10 - 1) < 0.05, f"{var:.4f}")


def test_build_variants():
    hw = (120, 160)
    iv = 40_000
    T = 12
    times = np.arange(T) * iv
    cent = {tr: [np.array([40.0 + 30 * tr, 50.0]) + np.array([3.0, 1.0 - tr]) * i for i in range(T)] for tr in range(3)}
    ti, t_idx, tracks, boxes = track_index(times, cent)
    i, f = 8, 8
    at = np.nonzero(t_idx == i)[0]
    rows, bx, trk = np.arange(len(at)), boxes[at], tracks[at]
    tiny = bx.copy()
    tiny[:, 2] = tiny[:, 0] + 3.0
    cfg = dict(arms=("sync", "lag", "shift", "withheld", "events_withheld"), ks=(1, 2))
    vs, log = plan.build_variants("r", i, f, times, times, rows, tiny, trk, ti, hw, cfg)
    check("base variants without readable objects", [(v["arm"], v["k"]) for v in vs] ==
          [("sync", 0), ("withheld", 0), ("events_withheld", 0), ("lag", 1), ("lag", 2)] and
          all(v["rows"] == [] for v in vs) and log["no_readable"] == 1, str([(v["arm"], v["k"]) for v in vs]))
    ew = [v for v in vs if v["arm"] == "events_withheld"]
    check("events_withheld variant: synchronous frame, no shift, no paste",
          len(ew) == 1 and ew[0]["frame_index"] == f and ew[0]["shift"] == (0.0, 0.0) and ew[0]["paste"] is None)
    arms = ("sync", "lag", "shift", "withheld", "events_withheld", "shift_rand", "shift_cross", "shift_away",
            "paste_disp", "paste_app")
    cfg = dict(arms=arms, ks=(1, 2, 3), control_ks=(2,), max_variants=1000)
    full, flog = plan.build_variants("r", i, f, times, times, rows, bx, trk, ti, hw, cfg)
    prio = [schema.VARIANT_PRIORITY[v["arm"]] for v in full]
    check("variants in priority order", prio == sorted(prio) and full[0]["arm"] == "sync")
    n_base = sum(v["arm"] in schema.BASE_ARMS for v in full)
    n_shift = sum(v["arm"] == "shift" for v in full)
    n_ctl = sum(v["arm"] in schema.CONTROL_ARMS for v in full)
    check("all arms planned", n_base == 6 and n_shift >= 3 and n_ctl == 15, f"{n_base} {n_shift} {n_ctl}")
    capped, clog = plan.build_variants("r", i, f, times, times, rows, bx, trk, ti, hw,
                                       dict(cfg, max_variants=n_base + n_shift))
    dropped = {k: v for k, v in clog.items() if k.startswith("dropped_")}
    check("a small cap drops controls first and counts them per arm and k",
          all(v["arm"] not in schema.CONTROL_ARMS for v in capped) and clog["dropped"] == n_ctl and
          sum(dropped.values()) == n_ctl and set(k.rsplit("_k", 1)[0][len("dropped_"):] for k in dropped) ==
          set(schema.CONTROL_ARMS) and all(k.endswith("_k2") for k in dropped), str(dropped))
    planned = {k: v for k, v in clog.items() if k.startswith("planned_")}
    check("planned counts after the cap", sum(planned.values()) == len(capped) and planned["planned_lag_k3"] == 1)
    base_only, blog = plan.build_variants("r", i, f, times, times, rows, bx, trk, ti, hw, dict(cfg, max_variants=n_base))
    check("no base variant is dropped when the cap equals the base count",
          [(v["arm"], v["k"]) for v in base_only] == [(v["arm"], v["k"]) for v in full[:n_base]] and
          all(v["arm"] in schema.BASE_ARMS for v in base_only) and blog["dropped"] == len(full) - n_base)


def test_jitter():
    iv = 40_000.0
    rng = np.random.default_rng(5)
    n_tr, T = 200, 100
    t = np.arange(T) * iv
    t_idx, tracks, cs = [], [], []
    for tr in range(n_tr):
        p0, v0, a0 = rng.uniform(50, 250, 2), rng.normal(0, 2, 2), rng.normal(0, 0.05, 2)
        steps = np.arange(T)[:, None]
        c = p0 + v0 * steps + 0.5 * a0 * steps ** 2 + rng.normal(0, 1.0, (T, 2))
        t_idx.append(np.arange(T))
        tracks.append(np.full(T, tr))
        cs.append(c)
    t_idx, tracks, cs = np.concatenate(t_idx), np.concatenate(tracks), np.concatenate(cs)
    diffs = jitter.third_differences(t, t_idx, boxes_of(cs, 30.0), tracks, iv)
    sj = jitter.sigma_j(diffs)
    check("third differences: one per window of four", diffs.shape == (n_tr * (T - 3), 2), str(diffs.shape))
    check("sigma_j recovers 1.0 px within 5%", abs(sj["sigma_px"] - 1.0) < 0.05, f"{sj['sigma_px']:.4f}")
    check("sigma_j of nothing is nan", np.isnan(jitter.sigma_j(np.zeros((0, 2)))["sigma_px"]))
    # a gap (irregular neighbour) breaks the windows
    t_gap = t.copy()
    t_gap[50:] += iv  # label 50 is two intervals after label 49
    d_gap = jitter.third_differences(t_gap, t_idx, boxes_of(cs, 30.0), tracks, iv)
    check("an irregular neighbour breaks the windows", len(d_gap) == n_tr * ((50 - 3) + (50 - 3)), str(len(d_gap)))
    # static objects: jitter far below the motion threshold
    st_cs = np.concatenate([np.full((T, 2), 100.0) + rng.normal(0, 0.1, (T, 2)) for _ in range(20)])
    st = jitter.static_sigma(t, np.tile(np.arange(T), 20), boxes_of(st_cs, 30.0), np.repeat(np.arange(20), T), iv,
                             max_motion_px=1.0, min_len=5)
    check("static_sigma near the jitter of static tracks", st["n_windows"] > 0 and abs(st["sigma_px"] - 0.1) < 0.03,
          f"{st['sigma_px']:.4f} windows={st['n_windows']}")
    # kappa factor: noise-free labels give 1; jitter gives below 1
    d = np.array([3.0, 5.0, 8.0])
    a, b, c = np.full(3, 0.25), np.full(3, 0.35), np.full(3, 0.25)
    check("kappa factor of noise-free labels is 1", jitter.kappa_factor(d, a, b, c, 0.0) == 1.0)
    f = jitter.kappa_factor(d, a, b, c, 1.0)
    want = 1 - 3 * 0.1 * 3 / float((d ** 2).sum())
    check("kappa factor formula", abs(f - want) < 1e-12, f"{f:.6f}")
    check("kappa factor with sum d^2 = 0 is nan", np.isnan(jitter.kappa_factor([0.0], [0.2], [0.3], [0.1], 1.0)))
    # constant-velocity residual: zero for a straight track, large for a turning one
    T2 = 9
    tt = np.arange(T2) * iv
    straight = [np.array([40.0, 40.0]) + np.array([4.0, 2.0]) * i for i in range(T2)]
    turn = [np.array([40.0, 40.0]) + (np.array([8.0, 0.0]) * i if i <= 4 else
                                      np.array([32.0, 0.0]) + np.array([0.0, 8.0]) * (i - 4)) for i in range(T2)]
    ti, *_ = track_index(tt, {0: straight, 1: turn})
    r0 = jitter.cv_residual(ti, tt, 4, 0, iv)
    r1 = jitter.cv_residual(ti, tt, 4, 1, iv)
    check("cv residual near zero at constant velocity", r0 < 1e-9, f"{r0:.2e}")
    check("cv residual above 3 sigma on a turning track (sigma 1 px)", r1 > 3.0, f"{r1:.3f}")
    ti2, *_ = track_index(tt, {0: straight}, missing={(3, 0), (5, 0)})
    check("cv residual needs four labels", np.isnan(jitter.cv_residual(ti2, tt, 4, 0, iv)))


def main(tmp):
    os.makedirs(tmp, exist_ok=True)
    test_canonical_passes()
    test_writer(tmp)
    test_estimators()
    test_build_variants()
    test_jitter()
    print("SELFTEST core", "FAILED: " + ", ".join(FAILS) if FAILS else "ALL PASSED")
    return 1 if FAILS else 0


if __name__ == "__main__":
    os.environ.setdefault("P11_LOCAL_TEST", "1")
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "."))
