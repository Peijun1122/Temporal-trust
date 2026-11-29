"""Self-test of gate C (WP17, p11/gatec.py): class threshold, box threshold, the thresholded rule, C1, C2, sequence.

Synthetic shards (schema.ShardWriter, RetinaNet layout and host rule, as the CAFR cells): objects move horizontally on
separate lanes; the frame-used pass (lag k) puts the box at c - d_k (the old position), the frame-withheld pass keeps a
constant per-object offset, so event-estimated displacement is exact. Withheld detections are also stored at the first
decision times, so every candidate links back k frames (no unlinked ground truth).

  gc_pku   (PKU-like, ages 1..4) the frame-used class is wrong when total rho over the lag >= 0.40, the withheld class
           is right: per_output takes the class from the withheld pass in the bins from 0.40 up, so theta_cls = 0.40.
  gc_dsec  (DSEC-like, 13 recordings, ages 1..3) the withheld class is wrong; total rho stays below 0.40; the stale box
           fails IoU 0.75 from rho = 1/7 on, the withheld box (offset sigma 0.10 s) fails for some objects at every
           rho, so the best rule takes the box from the withheld pass from rho of about 0.143 on. The frame-used
           confidence varies per object in (0.55, 0.8) with the complementary other class, so any shared weight
           below 1 loses the class ranking (no shared weight gets both the class and the box).
  tables   PE6 route (i) rows with par_sync = 0 and |par_wh| = 0.143 s and lambda0 = 1, so rho*_pred is about 0.143.

Checks (WP17 specification): 1 class_threshold from synthetic single-fold fits (lowest edge with >= 3 of 4 votes; +inf
without) and end to end on gc_pku; 2 C1 passes with the fitted thresholds and fails with theta_box = 0 (the rule then
equals the fixed split); 3 c2 with a known gross cut of 25 ms: added 5 ms passes (net about 20 ms), added 20 ms fails;
4 sequence: PE4 failing skips C1 and C2; no accepted DSEC fine-tune fails C1; 5 py_compile of scripts/latency_bench.py
(never imported). Also: floor_of equals motion.noise_floor, rule_sources, join_candidates, JSON round trip.

Run: P11_LOCAL_TEST=1 python tests/selftest_gatec.py <tmpdir>   (numpy only; no detector, no torch)
"""
import json
import math
import os
import py_compile
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from p11 import gatec, gateb, motion, nms, probecommon, schema  # noqa: E402
from p11.schema import ARMS  # noqa: E402

CODE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
FAILS = []
DS_P, DS_D = "synthpku", "synthdsec"
INTERVAL = 50_000
PE6_EDGES = [0.12, 0.15, 0.19, 0.24, 0.30, 0.38, 0.48, 0.62, 0.85, 1.10, 1.60]
REG = {"min_rho": 0.10, "lambda_bin_edges": {DS_P: [0.15, 0.25, 0.40, 0.70], DS_D: [0.15, 0.25, 0.40, 0.70]},
       "pe6_bin_edges": {DS_P: PE6_EDGES, DS_D: PE6_EDGES},
       "strata": {DS_P: {"fast_rho_per_interval": 0.065, "small_size_px": 10},
                  DS_D: {"fast_rho_per_interval": 0.065, "small_size_px": 10}},
       "ap_filter": {DS_P: {"min_side": 5, "min_diag": 0}, DS_D: {"min_side": 5, "min_diag": 0}},
       "rho_hat": {"score_min": 0.3, "iou_link": 0.5, "noise_floor_rho": 0.05,
                   "size_bin_edges": {DS_P: [45.0], DS_D: [45.0]}},
       "shared_weights": [0.0, 0.25, 0.5, 0.75, 1.0], "ap75_gain_min": 1.0, "overall_ap_drop_max": 0.3,
       "c2_min_ms": 10.0, "min_objects": 20, "n_folds": 5, "seed": 20261124, "pe6_lambda0_max_shift": 0.2}
SPEC_C1 = {"alpha": 0.025, "naming": "none", "level": 0.95, "cell": "gc_dsec", "fallback": "gc_era",
           "class_threshold_cell": "gc_pku", "ks": [1, 2, 3], "requires": ["PE4"],
           "criteria": {"overall_ap_drop_max": "overall_ap_drop_max", "bins": "pe6_bin_edges"}}
SPEC_C2 = {"alpha": 0.025, "naming": "none", "level": 0.95, "cell": "c2cell", "k": 1, "requires": ["C1"],
           "criteria": {"lag_cut_min": "c2_min_ms"}, "secondary_cells": {}}


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + ("  ({})".format(info) if info else ""))
    if not cond:
        FAILS.append(name)


def _logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _cls_logits(p_true, cls, C, p_other=None):
    p = np.full(C, (1.0 - p_true) / max(C - 1, 1) if p_other is None else float(p_other))
    p[cls] = p_true
    return _logit(p)


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return [_jsonable(v) for v in o.tolist()]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


# ----------------------------------------------------------------------------------------------- synthetic shards
def make_shard(rec, rng, cell, ds, n_obj=8, T=20, C=2, sigma_w=0.10, p_f=0.8, p_w=0.1, p_sync=0.85,
               frame_noise=0.004, ks=(1, 2, 3), rho_int=None, cls_switch=None, p_bad=0.04, p_bad_other=0.02,
               p_f_other=0.02, p_f_range=None):
    """One RetinaNet recording (module docstring). rho_int: per-object rho per interval (default half fast in
    (0.07, 0.12), half slow in (0.01, 0.04)); cls_switch: total rho from which the frame-used pass loses the class
    (true class p_bad, the others p_bad_other: no score above the host threshold 0.05, so no false positive);
    p_f_other: the other classes of the synchronous and frame-used passes (None: 1 - p); p_f_range: per-object
    frame-used confidence drawn uniformly from this range (any mixing with the withheld class then breaks the class
    ranking of some objects)."""
    kmax = max(ks)
    H, W = 50 + 75 * n_obj, 700
    sizes = rng.uniform(36.0, 56.0, n_obj)
    pf_obj = rng.uniform(p_f_range[0], p_f_range[1], n_obj) if p_f_range is not None else np.full(n_obj, p_f)
    if rho_int is None:
        fast = np.zeros(n_obj, bool)
        fast[rng.permutation(n_obj)[:n_obj // 2]] = True
        rho_int = np.where(fast, rng.uniform(0.07, 0.12, n_obj), rng.uniform(0.01, 0.04, n_obj))
    rho_int = np.asarray(rho_int, dtype=np.float64)
    dirn = rng.choice([-1.0, 1.0], n_obj)
    vx = rho_int * sizes * dirn
    x0 = np.where(dirn > 0, 80.0, W - 80.0)
    y0 = 50.0 + 75.0 * np.arange(n_obj)
    off_w = rng.normal(0.0, sigma_w, (n_obj, 2)) * sizes[:, None]
    t_us = np.arange(T, dtype=np.int64) * INTERVAL

    def ctr(t):
        return np.stack([x0 + vx * t, y0], 1)

    boxes, cls_l, trk = [], [], []
    for t in range(T):
        c = ctr(t)
        boxes.append(np.concatenate([c - sizes[:, None] / 2, c + sizes[:, None] / 2], 1))
        cls_l.append(np.arange(n_obj) % C)
        trk.append(np.arange(n_obj))
    labels = schema.make_labels(t_us, boxes, cls_l, trk, frame_us=t_us)
    labels["frame_idx"] = np.arange(T, dtype=np.int32)
    labels["eval"] = np.ones(len(labels["t_idx"]), np.int8)
    dec = np.zeros(T, np.int8)
    dec[kmax:] = 1
    labels["decision"] = dec
    passes = schema.canonical_passes(("sync", "lag", "withheld"), ks, "stateless")
    rule = probecommon.anchor_rule("retinanet", 0.05, 0.5)
    grid = {"level_offsets": [0, 1], "per_cell": 9, "input_hw": [H, W]}
    meta = dict(host="synth", dataset=ds, img_hw=[H, W], plan_hw=[H, W], frame_interval_us=INTERVAL, mode="stateless",
                plan={"ks": list(ks)})
    w = schema.ShardWriter(cell, rec, num_classes=C, meta=meta)
    w.set_anchor_layout(passes, rule, grid)

    def withheld_box(c, o):
        s = sizes[o]
        cp = c[o] + off_w[o]
        return [cp[0], cp[1], s, s]

    for t in range(kmax):  # withheld detections at the first decision times: every candidate links back k frames
        c = ctr(t)
        bx = np.array([withheld_box(c, o) for o in range(n_obj)], np.float32)
        cl = np.array([_cls_logits(p_w, o % C, C) for o in range(n_obj)], np.float32)
        d = nms.retinanet_post(bx, cl, (H, W), conf=0.05, nms_thr=0.5)
        w.add_dets(t, d["box"], d["score"], d["cls"], arm="withheld", k=0)
    for t in range(kmax, T):
        c = ctr(t)
        entries = []
        for o in range(n_obj):
            s = sizes[o]
            cls = o % C
            bx, cl = [], []
            for arm, k in passes:
                po = None
                if arm == "sync":
                    cp = c[o] + rng.normal(0, frame_noise * s, 2)
                    p, po = p_sync, p_f_other
                elif arm == "lag":
                    d = c[o] - ctr(t - k)[o]
                    cp = c[o] - d + rng.normal(0, frame_noise * s, 2)
                    p, po = float(pf_obj[o]), p_f_other
                    if cls_switch is not None and rho_int[o] * k >= cls_switch:
                        p, po = p_bad, p_bad_other
                else:
                    cp = c[o] + off_w[o]
                    p = p_w
                bx.append([cp[0], cp[1], s, s])
                cl.append(_cls_logits(p, cls, C, po))
            entries.append((100 + o, 0, np.array(bx), np.array(cl)))
        fy = rng.uniform(30, H - 30)
        fcl = _logit(np.r_[0.25, np.full(C - 1, 0.02)])
        entries.append((900, 1, np.tile([680.0, fy, 16.0, 16.0], (len(passes), 1)), np.tile(fcl, (len(passes), 1))))
        n = len(entries)
        flat = np.array([e[0] for e in entries], np.int32)
        level = np.array([e[1] for e in entries], np.int8)
        box = np.array([e[2] for e in entries], np.float32).reshape(n, len(passes), 4)
        clsl = np.array([e[3] for e in entries], np.float16).astype(np.float32).reshape(n, len(passes), C)
        for pi, (arm, k) in enumerate(passes):
            d = nms.retinanet_post(box[:, pi], clsl[:, pi], (H, W), conf=0.05, nms_thr=0.5)
            w.add_dets(t, d["box"], d["score"], d["cls"], arm=arm, k=k)
        w.add_anchors(t, flat, level, box, clsl, None)
        for o in range(n_obj):
            for arm, pi in (("sync", 0), ("withheld", len(passes) - 1)):
                b = box[o, pi]
                w.add(np.full(C, 1.0 / C), t_idx=t, t_us=int(t_us[t]), obj=o, arm=schema.ARMS[arm], k=0,
                      frame_us=int(t_us[t]) if arm == "sync" else -1, ref_us=-1, shift=(0.0, 0.0), cand=100 + o,
                      cand_level=0, box=[float(x) for x in b], objness=float("nan"), gR=float("nan"))
    arrs = w.arrays(labels)
    sh = {k: v for k, v in arrs.items() if k != "meta"}
    sh["meta"] = json.loads(str(arrs["meta"]))
    return sh


def box_table(recs, seed, n_lag=90, n_shift=40, e_wh=0.143, lam0=1.0, s=40.0):
    """Measured-table rows for PE6 route (i): lag rows of moving objects with par_sync = 0 and |par_wh| = e_wh s,
    shift rows with par - par_sync = lam0 shift_par, |shift_par| = 0.15 s. rho*_pred is about e_wh / lam0."""
    rng = np.random.default_rng(seed)
    cols = {c: [] for c in ("rec", "t_idx", "obj", "k", "arm", "rho", "rho_int", "s", "d", "speed", "par",
                            "par_sync", "par_wh", "shift_par")}
    for r in recs:
        for i in range(n_lag + n_shift):
            lagrow = i < n_lag
            k = 1 + i % 3
            rho = float(rng.uniform(0.10, 0.60))
            d = rho * s
            sp = -0.15 * s
            vals = dict(rec=r, t_idx=i, obj=0, k=k, arm=ARMS["lag"] if lagrow else ARMS["shift"], rho=rho,
                        rho_int=rho / k, s=s, d=d, speed=d / (50.0 * k), par=-0.8 * d if lagrow else lam0 * sp,
                        par_sync=0.0, par_wh=(e_wh * s * (1 if i % 2 else -1)) if lagrow else float("nan"),
                        shift_par=float("nan") if lagrow else sp)
            for c, v in vals.items():
                cols[c].append(v)
    out = {c: np.asarray(v) for c, v in cols.items()}
    out["rec"] = out["rec"].astype(str)
    return out


def make_ctx(shards, tabs, cells, results=None, acceptance=None, completed=None, motion_tabs=None, latency=None):
    store, paths = {}, {}
    for cell, lst in shards.items():
        paths[cell] = []
        for sh in lst:
            p = "{}/{}.npz".format(cell, sh["meta"]["rec"])
            store[p] = sh
            paths[cell].append(p)

    def load(p, keys=None):
        sh = store[p]
        return {k: v for k, v in sh.items() if keys is None or k in keys or k == "meta"}

    ctx = {"reg": REG, "cfg": {"registration": REG}, "cells": cells, "paths": paths, "load": load, "tab": tabs,
           "acceptance": dict(acceptance or {}), "completed": dict(completed or {}), "results": dict(results or {}),
           "latency": latency, "out": None}
    if motion_tabs is not None:
        ctx["motion"] = motion_tabs
    return ctx


# ----------------------------------------------------------------------------------------------- test 1
def test_votes():
    edges = [0.0, 0.10, 0.15, 0.25, 0.40, 0.70, np.inf]
    fits = [{0: ("f", "f"), 1: ("f", "f"), 2: ("w", "w"), 3: ("w", "w")},
            {"0": ["f", "f"], "1": ["w", "f"], "2": ["f", "w"], "3": ["w", "w"]},
            {0: ("f", "f"), 1: ("f", "f"), 2: ("w", "f"), 3: ("w", "w")},
            {0: ("f", "w"), 1: ("w", "w"), 2: ("w", "w"), 3: ("f", "w")}]
    th, b, votes = gatec.votes_threshold(fits, edges, 6)
    check("class threshold: lowest edge with >= 3 of 4 votes for the withheld class", b == 2 and th == 0.15
          and votes[:4] == [0, 2, 3, 3], "theta {} bin {} votes {}".format(th, b, votes))
    fits2 = [{2: ("w", "w")}, {2: ("w", "w")}, {3: ("w", "f")}, {3: ("f", "f")}]
    th2, b2, v2 = gatec.votes_threshold(fits2, edges, 6)
    check("class threshold: +inf when no bin reaches three votes", th2 == math.inf and b2 is None, str(v2))
    th3, b3, _ = gatec.votes_threshold(fits2, edges, 6, min_votes=2)
    check("class threshold: min_votes is honoured", b3 == 2 and th3 == 0.15)
    # rule_sources: linked anchors by thresholds (box with the floor removed), unlinked by the age value
    model = gatec.fixed_model({"theta_cls": 0.4, "theta_box": 0.143, "floor": {0: 0.0016, 1: 0.0}, "size_edges": [45.0],
                               "age": {2: ["f", "w"]}}, ks=(1, 2))
    rh = np.array([0.10, 0.145, 0.145, 0.5, np.nan])
    sh = np.array([40.0, 40.0, 60.0, 40.0, 40.0])
    cw, bw = gatec.rule_sources(rh, sh, 2, model)
    check("rule_sources: the noise floor of the size bin is removed before theta_box",
          list(bw) == [False, False, True, True, True], str(bw))
    check("rule_sources: class threshold on the raw rho_hat; unlinked anchors take the age value",
          list(cw) == [False, False, False, True, False], str(cw))
    cw1, bw1 = gatec.rule_sources(rh, sh, 1, model)
    check("rule_sources: an age without a value keeps the frame-used pass", not cw1[4] and not bw1[4])


# ----------------------------------------------------------------------------------------------- test 2 and 4
def build_cells():
    shards = {}
    rho_cycle = [0.03, 0.085, 0.13, 0.21]
    shards["gc_pku"] = [make_shard("pku_r{}".format(i), np.random.default_rng([11, i]), "gc_pku", DS_P, n_obj=8,
                                   T=18, ks=(1, 2, 3, 4), rho_int=[rho_cycle[o % 4] for o in range(8)],
                                   cls_switch=0.40, p_w=0.6, sigma_w=0.02) for i in range(10)]
    shards["gc_dsec"] = [make_shard("dsec_r{}".format(i), np.random.default_rng([12, i]), "gc_dsec", DS_D, n_obj=8,
                                    T=20, ks=(1, 2, 3), p_f_other=None, p_f_range=(0.55, 0.8)) for i in range(13)]
    recs_p = [sh["meta"]["rec"] for sh in shards["gc_pku"]]
    recs_d = [sh["meta"]["rec"] for sh in shards["gc_dsec"]]
    tabs = {"gc_pku": box_table(recs_p, 31), "gc_dsec": box_table(recs_d, 32)}
    cells = {"gc_pku": {"dataset": DS_P, "host": "cafr", "mode": "stateless"},
             "gc_dsec": {"dataset": DS_D, "host": "cafr", "mode": "stateless"},
             "gc_era": {"dataset": DS_D, "host": "era", "mode": "step"}}
    return shards, tabs, cells


def test_class_threshold_e2e(ctx):
    ct = gatec.class_threshold(ctx, SPEC_C1)
    check("class_threshold end to end: theta_cls = 0.40 on gc_pku (four single-fold fits agree)",
          ct["theta"] == 0.40 and ct["bin"] == 4 and ct["votes"][4] == 4 and len(ct["fits"]) == 4,
          "theta {} votes {}".format(ct["theta"], ct["votes"]))
    folds = ct.get("folds") or {}
    check("class_threshold: the fits use folds 1 to 4 only (fold 0 held out)",
          sorted(ct["fits"]) == ["1", "2", "3", "4"] and len(set(folds.values())) == 5)


def test_box_threshold(ctx):
    bt = gatec.box_threshold(ctx, {"cell": "gc_dsec", "criteria": SPEC_C1["criteria"]})
    check("box_threshold: PE6 route (i) gives rho*_pred of about 0.143", abs(bt["theta"] - 0.142) < 0.008
          and bt["flag"] == "ok", "theta {:.4f} flag {}".format(bt["theta"], bt["flag"]))
    check("box_threshold: one value per fold fitted without that fold",
          len(bt["by_fold"]) == 5 and all(abs(v - 0.142) < 0.015 for v in bt["by_fold"].values()), str(bt["by_fold"]))
    tab = ctx["tab"]["gc_dsec"]
    th, fl, _ = gatec.box_threshold_fit(tab, [], PE6_EDGES, REG)
    check("box_threshold_fit: no training recording gives +inf (box from the frame-used pass)",
          th == math.inf and fl == "no_rows")
    flat = dict(tab, par_wh=np.where(np.isfinite(tab["par_wh"]), 0.9 * tab["s"], np.nan))
    th2, fl2, _ = gatec.box_threshold_fit(flat, sorted(set(tab["rec"].tolist())), PE6_EDGES, REG)
    check("box_threshold_fit: no crossing gives +inf", th2 == math.inf and fl2 == "none", fl2)


def test_floor(ctx):
    imgs = gateb.cell_images(ctx, "gc_dsec", (1, 2, 3))
    cand, geo = gatec.gt_tables(imgs)
    train = imgs.recs()[:9]
    ref = motion.noise_floor(cand, geo, [45.0], train, rho_max=0.05)
    mine = gatec.floor_of(gatec.floor_sums(imgs, [45.0], 0.05), train)
    check("floor_of from per-recording sums equals motion.noise_floor",
          sorted(ref) == sorted(mine) and all(abs(ref[b] - mine[b]) < 1e-15 for b in ref), "{} {}".format(ref, mine))
    ref2 = motion.noise_floor(cand, geo, [5.0, 45.0, 400.0], train, rho_max=0.05)
    mine2 = gatec.floor_of(gatec.floor_sums(imgs, [5.0, 45.0, 400.0], 0.05), train)
    check("floor_of fills empty size bins like motion.noise_floor", all(abs(ref2[b] - mine2[b]) < 1e-15 for b in ref2),
          "{} {}".format(ref2, mine2))


def test_c1(ctx):
    res = gatec.c1(ctx, SPEC_C1)
    det = res["detectors"].get("gate_c", {})
    d = det.get("detail", {})
    info = " ".join("{} est {:.2f} lo {:.2f}".format(k, d[k]["est"], d[k]["lo"]) for k in
                    ("vs_shared", "vs_fixed_split", "overall") if k in d)
    check("C1 passes with theta_cls frozen from PKU and theta_box from route (i)", res["pass"] and det["df"] == 12
          and res["cell"] == "gc_dsec", info)
    th = res["thresholds"]
    check("C1 reports theta_cls 0.40, theta_box about 0.143 and five fold rules",
          th["theta_cls"] == 0.40 and abs(th["theta_box"] - 0.142) < 0.008 and len(th["rule_by_fold"]) == 5,
          "{} {}".format(th["theta_cls"], th["theta_box"]))
    sec = res["secondary"]
    ok_sec = all(k in sec for k in ("pku_frozen", "displacement_vs_age", "rule_vs_fitted_per_output")) and \
        sec["pku_frozen"].get("vs_shared", {}).get("status") == "ok"
    check("C1 secondary: PKU-frozen thresholds, displacement vs age-only, rule vs fitted per-output", ok_sec,
          json.dumps(_jsonable({k: v.get("est") for k, v in sec.items() if isinstance(v, dict)})))
    rv = sec.get("rule_vs_fitted_per_output", {})
    check("the thresholded rule matches the per-output rule fitted on the DSEC folds (not more than 1 point worse, "
          "at most 2 points better: it switches at 0.142 instead of the bin edge 0.15)",
          rv.get("status") == "ok" and -1.0 <= rv["est"] <= 2.0, str(rv.get("est")))
    try:
        json.loads(json.dumps(_jsonable(res)))
        ok = True
    except (TypeError, ValueError) as e:
        ok = False
        print(e)
    check("C1 result is JSON-serializable", ok)
    bad = gatec.c1(ctx, dict(SPEC_C1, thresholds={"theta_box": 0.0}, secondary=False))
    bd = bad["detectors"]["gate_c"]["detail"]
    check("C1 fails with a wrong theta_box (0): the rule equals the fixed split",
          not bad["pass"] and not bd["vs_fixed_split"]["passed"] and abs(bd["vs_fixed_split"]["est"]) < 1e-9,
          "vs fixed split est {:.3g} lo {:.3g}".format(bd["vs_fixed_split"]["est"], bd["vs_fixed_split"]["lo"]))
    return res


def test_sequence(shards, tabs, cells):
    ctx = make_ctx(shards, tabs, cells, results={"PE4": {"pass": False}})
    r1 = gatec.c1(ctx, SPEC_C1)
    r2 = gatec.c2(ctx, SPEC_C2)
    check("sequence: PE4 failing skips C1 and C2", r1["status"] == "skipped_by_sequence" and not r1["pass"]
          and r2["status"] == "skipped_by_sequence" and not r2["pass"])
    ctx2 = make_ctx(shards, tabs, cells, results={"PE4": {"pass": True}}, acceptance={"gc_dsec": "fail"})
    r3 = gatec.c1(ctx2, SPEC_C1)
    check("no accepted DSEC fine-tune (no fallback shards): C1 status ok, pass False, with the registered note",
          r3["status"] == "ok" and not r3["pass"] and any("no accepted DSEC fine-tune" in n for n in r3["notes"]),
          str(r3["notes"]))
    ctx3 = make_ctx(dict(shards, gc_era=shards["gc_dsec"]), tabs, cells, results={"PE4": {"pass": True}},
                    acceptance={"gc_dsec": "fail", "gc_era": "fail"})
    cell, notes, fb = gatec.gate_c_cell(ctx3, SPEC_C1)
    check("the fallback must pass its own acceptance", cell is None and not fb)
    ctx4 = make_ctx(dict(shards, gc_era=shards["gc_dsec"]), tabs, cells, results={"PE4": {"pass": True}},
                    acceptance={"gc_dsec": "fail", "gc_era": "pass"})
    cell4, notes4, fb4 = gatec.gate_c_cell(ctx4, SPEC_C1)
    check("a failed CAFR DSEC-Det fine-tune moves gate C to the accepted fallback", cell4 == "gc_era" and fb4)


# ----------------------------------------------------------------------------------------------- test 3
def c2_inputs(n_rec=8, n_rows=40, cut_ms=25.0, seed=5):
    """Fast k = 1 rows whose frame-withheld box cuts the inherited latency by cut_ms (lambda 0.5 of a 50 ms frame
    age); every candidate is linked with rho_hat 0.5, so the rule (theta_box 0.1) switches every row."""
    rng = np.random.default_rng(seed)
    cols = {c: [] for c in ("rec", "t_idx", "obj", "k", "arm", "rho", "rho_int", "s", "d", "dt_ms", "speed", "par",
                            "par_sync", "par_wh")}
    cand = {c: [] for c in ("rec", "t_idx", "obj", "k", "linked", "rho_hat", "s_hat")}
    lam = cut_ms / 50.0
    for r in range(n_rec):
        rec = "c2_r{}".format(r)
        for i in range(n_rows):
            s = 40.0
            rho = float(rng.uniform(0.3, 0.6))
            d = rho * s
            speed = d / 50.0
            par_sync = float(rng.normal(0, 0.5))
            par = par_sync - lam * d
            par_wh = par_sync + float(rng.normal(0, 0.2))
            vals = dict(rec=rec, t_idx=i, obj=0, k=1, arm=ARMS["lag"], rho=rho, rho_int=rho, s=s, d=d, dt_ms=50.0,
                        speed=speed, par=par, par_sync=par_sync, par_wh=par_wh)
            for c, v in vals.items():
                cols[c].append(v)
            for c, v in dict(rec=rec, t_idx=i, obj=0, k=1, linked=True, rho_hat=0.5, s_hat=s).items():
                cand[c].append(v)
    tab = {c: np.asarray(v) for c, v in cols.items()}
    tab["rec"] = tab["rec"].astype(str)
    cnd = {c: np.asarray(v) for c, v in cand.items()}
    cnd["rec"] = cnd["rec"].astype(str)
    return tab, cnd


def test_c2():
    tab, cand = c2_inputs()
    cells = {"c2cell": {"dataset": DS_D, "host": "cafr", "mode": "stateless"}}
    results = {"C1": {"pass": True, "cell": "c2cell", "thresholds": {"theta_cls": math.inf}}}
    spec = dict(SPEC_C2, thresholds={"theta_box": 0.1, "floor": 0.0, "age": {1: ["f", "f"]}})
    ctx = make_ctx({}, {"c2cell": tab}, cells, results=results, motion_tabs={"c2cell": {"cand": cand}},
                   latency={"added_ms": {"median": 5.0, "p95": 9.0}})
    r = gatec.c2(ctx, spec)
    g = r.get("gross", {})
    net = r.get("net", {})
    check("C2: the gross cut equals the known 25 ms", abs(g.get("est", 0) - 25.0) < 0.3, str(g.get("est")))
    check("C2: added 5 ms gives a net cut of about 20 ms and passes (lower limit >= 10 ms)",
          r["pass"] and abs(net["est"] - 20.0) < 0.3 and net["lo"] >= 10.0 and r["detectors"]["gate_c"]["df"] == 7,
          "net {:.2f} lo {:.2f}".format(net.get("est", float("nan")), net.get("lo", float("nan"))))
    check("C2 reports the 95th-percentile variant", abs(r["net_p95"]["est"] - 16.0) < 0.3, str(r["net_p95"]))
    ctx["latency"] = {"added_ms": {"median": 20.0, "p95": 25.0}}
    r2 = gatec.c2(ctx, spec)
    check("C2: added 20 ms gives a net cut of about 5 ms and fails", not r2["pass"] and abs(r2["net"]["est"] - 5.0)
          < 0.3, str(r2["net"]["est"]))
    ctx["latency"] = None
    r3 = gatec.c2(ctx, spec)
    check("C2 without a latency measurement: insufficient, no pass", r3["status"] == "insufficient"
          and not r3["pass"])
    spec_hi = dict(spec, thresholds={"theta_box": 0.9, "floor": 0.0, "age": {1: ["f", "f"]}})
    ctx["latency"] = {"added_ms": {"median": 5.0, "p95": 9.0}}
    r4 = gatec.c2(ctx, spec_hi)
    check("C2: a rule that never switches cuts nothing and fails", not r4["pass"] and abs(r4["gross"]["est"]) < 1e-12)
    rows = {"rec": np.array(["a", "a", "b"]), "t_idx": np.array([1, 2, 1]), "obj": np.array([0, 0, 3]),
            "k": np.array([1, 1, 2])}
    cnd = {"rec": np.array(["b", "a", "a"]), "t_idx": np.array([1, 2, 1]), "obj": np.array([3, 0, 0]),
           "k": np.array([2, 1, 2])}
    check("join_candidates matches (rec, t_idx, obj, k)", list(gatec.join_candidates(rows, cnd)) == [-1, 1, 0])


# ----------------------------------------------------------------------------------------------- test 5
def test_latency_compile(tmp):
    path = os.path.join(CODE, "scripts", "latency_bench.py")
    if not os.path.isfile(path):  # the public repository ships without the FRN timing tool
        print("SKIP scripts/latency_bench.py compiles (not in this tree)")
        return
    try:
        py_compile.compile(path, doraise=True, cfile=os.path.join(tmp, "latency_bench.pyc"))
        ok = True
    except py_compile.PyCompileError as e:
        ok = False
        print(e)
    check("scripts/latency_bench.py compiles (never imported here: it needs torch and the FRN tree)", ok)


def main(tmp):
    os.makedirs(tmp, exist_ok=True)
    test_votes()
    shards, tabs, cells = build_cells()
    ctx = make_ctx(shards, tabs, cells, results={"PE4": {"pass": True}})
    test_class_threshold_e2e(ctx)
    test_box_threshold(ctx)
    test_floor(ctx)
    test_c1(ctx)
    test_sequence(shards, tabs, cells)
    test_c2()
    test_latency_compile(tmp)
    if FAILS:
        print("SELFTEST gatec FAILED: " + ", ".join(FAILS))
        return 1
    print("SELFTEST gatec ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else os.path.join("tmp_selftest", "gatec")))
