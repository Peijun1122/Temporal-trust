"""Self-test of the closed loop (WP18): p11/errmodel.py and scripts/closed_loop.py (numpy only; no detector).

Checks (WP18 specification): 1 pure lag tau gives exactly v tau of extra reaction distance (closed_loop's functions,
imported, no subprocess); 2 negative control: on the constant-bearing collision course the image displacement since
capture stays below 0.07 sizes up to 0.6 s before impact (and below min_rho over the whole window), so a rule that
switches only from min_rho on never switches and the gross difference is exactly 0 at every speed (the net
difference is minus the ego speed times the delay); 3 scale_lag recovers a known lambda_s; 4 error_model round trip
through JSON, recovery of the generating inputs and one jackknife replicate per recording; also the intrinsics reader,
the path distances, an end-to-end closed_loop.py run on the synthetic error model, and R1 (sim_endpoint) cases that
must pass, must fail, are skipped by the sequence or find no results.

Run: P11_LOCAL_TEST=1 python tests/selftest_closed_loop.py <tmpdir>
"""
import importlib.util
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from p11 import errmodel  # noqa: E402
from p11.schema import ARMS  # noqa: E402

CODE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
FAILS = []
DS = "synthdsec"
REG = {"min_rho": 0.10, "lambda_bin_edges": {DS: [0.15, 0.25, 0.40, 0.70]}, "sigma_j": {DS: 1.0},
       "bootstrap": 50, "seed": 20261124, "min_objects": 20}
LAM = [0.3, 0.5, 0.6, 0.7, 0.8, 0.9]      # per bin [0, .1) [.1, .15) [.15, .25) [.25, .4) [.4, .7) [.7, inf)
LAM_S, SD_SYNC, SD_F, SD_W = 0.6, 0.03, 0.05, 0.07
YAML = """# DSEC-style calibration (synthetic values for the self-test)
intrinsics:
  cam0:
    camera_matrix:
    - 553.4686750102932
    - 553.3994078799127
    - 319.2549055798058
    - 224.42568924540614
    distortion_coeffs: [-0.0848, 0.1734, 0.0003, 0.0004]
    resolution:
    - 640
    - 480
  camRect0:
    camera_matrix:
    - 569.7632987676102
    - 569.7632987676102
    - 335.0999870300293
    - 221.23667526245117
    resolution:
    - 640
    - 480
  camRect1:
    camera_matrix: [1150.8, 1150.8, 723.4, 570.8]
    resolution: [1440, 1080]
extrinsics:
  T_10: []
"""


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + ("  ({})".format(info) if info else ""))
    if not cond:
        FAILS.append(name)


def load_closed_loop():
    spec = importlib.util.spec_from_file_location("closed_loop", os.path.join(CODE, "scripts", "closed_loop.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ----------------------------------------------------------------------------------------------- test 1
def test_pure_lag(cl):
    check("closed_loop selftest(): pure lag tau gives v tau (exit 0)", cl.selftest(verbose=False) == 0)
    w1, n1 = cl.pure_lag_check(10.0, 0.04, 1, reps=8, seed=3)
    w2, n2 = cl.pure_lag_check(10.0, 0.043, -1, reps=8, seed=4)
    check("pure lag at a multiple of the output period and between two outputs: error < 1e-6 m",
          w1 < 1e-6 and w2 < 1e-6, "{:.2g} {:.2g}".format(w1, w2))
    cam = cl.TEST_CAMERA
    scn = cl.straight_crossing(10.0, 1.5, 1, t_enter=2.0)
    g = cl.geometry(scn, cam, 0.05, 4, np.random.default_rng(1))
    ages = g["t"] - g["tf"]
    check("frames every 50 ms, outputs every 10 ms: frame ages lie in [0, 50) ms",
          bool(np.all((ages >= -1e-12) & (ages < 0.05 + 1e-12))) and abs(np.median(np.diff(g["t"][0])) - 0.01) < 1e-12)


# ----------------------------------------------------------------------------------------------- test 2
def test_negative_control(cl):
    cam = cl.TEST_CAMERA
    edges = (0.0, 0.10, 0.15, 0.25, 0.40, 0.70)
    mdl = cl.constant_model(lam=0.7, lam_s=0.6, sigma_frame=0.05, sigma_withheld=0.07,
                            p_switch=[0.0, 1.0, 1.0, 1.0, 1.0, 1.0], edges=edges)
    early, whole = 0.0, 0.0
    for i, scn in enumerate(cl.control_grid()):
        g = cl.geometry(scn, cam, 0.05, 6, np.random.default_rng([5, i]))
        r = np.where(g["valid"], g["rho"], np.nan)
        whole = max(whole, float(np.nanmax(r)))
        far = g["t"] <= cl.SIM["control"]["impact_s"] - 0.6
        early = max(early, float(np.nanmax(np.where(far, r, np.nan))))
    check("collision course: displacement since capture below 0.07 sizes up to 0.6 s before impact",
          early < 0.07, "{:.4f}".format(early))
    check("collision course: below min_rho over the whole registered window", whole < 0.10, "{:.4f}".format(whole))
    delay = 0.03
    ctrl = cl.run_control(cl.control_grid(), cam, 0.05, 6, 11, mdl, delay)
    gross0 = all(v["diff_gross_m"] == 0.0 and v["switched_share"] == 0.0 for v in ctrl.values())
    check("negative control: the rule never switches and the gross difference is exactly 0 at every speed", gross0,
          json.dumps({k: [v["diff_gross_m"], v["switched_share"]] for k, v in ctrl.items()}))
    net_ok = all(abs(v["diff_net_m"] + v["speed_mps"] * delay) < 1e-9 + v["speed_mps"] * 0.0
                 for v in ctrl.values() if v["misses_frame"] == 0)
    check("negative control net of the delay: always frame minus rule = -v x delay", net_ok,
          json.dumps({k: [round(v["diff_net_m"], 4), round(-v["speed_mps"] * delay, 4)] for k, v in ctrl.items()}))
    check("negative control band is v x 10 ms", all(abs(v["band_m"] - v["speed_mps"] * 0.01) < 1e-12
                                                     for v in ctrl.values()) and len(ctrl) == 5)
    check("scale channel staleness cost reported (positive with lambda_s > 0)",
          all(v["scale_cost_m"] > 0 for v in ctrl.values()), str([round(v["scale_cost_m"], 3) for v in ctrl.values()]))


# ----------------------------------------------------------------------------------------------- test 3
def scale_table(seed=2, n_rec=7, n=400, lam_s=LAM_S):
    rng = np.random.default_rng(seed)
    cols = {c: [] for c in ("rec", "arm", "k", "rho", "s", "dlogw", "dlogh", "dlog_s_true")}
    for r in range(n_rec):
        g = rng.uniform(-0.25, 0.25, n)
        g[:20] = rng.uniform(-5e-4, 5e-4, 20)  # |g| < 1e-3: kept, no weight
        o = -lam_s * g + rng.normal(0, 0.01, n)
        cols["rec"] += ["s{}".format(r)] * n
        cols["arm"] += [ARMS["lag"]] * n
        cols["k"] += list(rng.integers(1, 4, n))
        cols["rho"] += list(rng.uniform(0.0, 1.0, n))
        cols["s"] += list(rng.uniform(20, 80, n))
        cols["dlogw"] += list(o + 0.01)
        cols["dlogh"] += list(o - 0.01)
        cols["dlog_s_true"] += list(g)
    t = {c: np.asarray(v) for c, v in cols.items()}
    t["rec"] = t["rec"].astype(str)
    return t


def test_scale_lag():
    tab = scale_table()
    edges = errmodel.full_edges(REG, DS)
    res = errmodel.scale_lag(tab, REG, edges)
    ok_bins = all(abs(b["est"] - LAM_S) < 0.02 and b["status"] == "ok" and b["lo"] < LAM_S < b["hi"]
                  for b in res["bins"])
    check("scale_lag recovers lambda_s = 0.6 in every bin, inside its jackknife interval", ok_bins,
          str([round(b["est"], 4) for b in res["bins"]]))
    p = res["pooled"]
    check("scale_lag pooled: 0.6, df = R - 1, rows with |g| < 1e-3 kept", abs(p["est"] - LAM_S) < 0.01 and
          p["df"] == 6 and p["n_small_g"] >= 140 and p["n"] == 7 * 400,
          str({k: p.get(k) for k in ("est", "df", "n", "n_small_g")}))
    res2 = errmodel.scale_lag(tab, REG, [0.15, 0.25, 0.40, 0.70])
    check("scale_lag accepts inner edges (adds [0, min_rho] and +inf)",
          len(res2["bins"]) == 6 and abs(res2["bins"][3]["est"] - res["bins"][3]["est"]) < 1e-12)
    bad = scale_table(seed=3, lam_s=0.0)
    r3 = errmodel.scale_lag(bad, REG, edges)
    check("scale_lag: no scale lag gives lambda_s about 0", abs(r3["pooled"]["est"]) < 0.01,
          str(r3["pooled"]["est"]))


# ----------------------------------------------------------------------------------------------- test 4
def em_inputs(seed=7, n_rec=8, n=360):
    """Measured lag rows and motion candidates generated from known inputs per bin (module constants)."""
    rng = np.random.default_rng(seed)
    edges = errmodel.full_edges(REG, DS)
    cols = {c: [] for c in ("rec", "t_idx", "obj", "k", "arm", "rho", "rho_int", "s", "d", "dt_ms", "speed", "par",
                            "par_sync", "par_lfo", "par_wh", "dlogw", "dlogh", "dlog_s_true", "a", "b", "c")}
    cand = {c: [] for c in ("rec", "t_idx", "obj", "k", "linked", "rho_hat", "s_hat")}
    sig = REG["sigma_j"][DS]
    a_w, b_w, c_w = 0.4, 0.4, 0.1
    for r in range(n_rec):
        rec = "em_r{}".format(r)
        for i in range(n):
            k = 1 + i % 3
            rho = float(rng.uniform(0.0, 0.9))
            s = float(rng.uniform(30.0, 80.0))
            d = rho * s
            b = int(errmodel.bin_index(rho, edges))
            lam = LAM[b]
            sync = float(rng.normal(0, SD_SYNC * s))
            par = sync - lam * d + float(rng.normal(0, SD_F * s))
            noise = math.sqrt(sig ** 2 * ((1 - lam) ** 2 * a_w + 2 * lam * (1 - lam) * c_w + lam ** 2 * b_w))
            lfo = par + float(rng.normal(0, noise))
            g = float(rng.uniform(-0.2, 0.2))
            o = -LAM_S * g + float(rng.normal(0, 0.01))
            vals = dict(rec=rec, t_idx=i, obj=0, k=k, arm=ARMS["lag"], rho=rho, rho_int=rho / k, s=s, d=d,
                        dt_ms=50.0 * k, speed=d / (50.0 * k), par=par, par_sync=sync, par_lfo=lfo,
                        par_wh=float(rng.normal(0, SD_W * s)) + float(rng.normal(0, sig)), dlogw=o, dlogh=o,
                        dlog_s_true=g, a=a_w, b=b_w, c=c_w)
            for c_, v in vals.items():
                cols[c_].append(v)
            linked = bool(rng.random() < 0.9)
            for c_, v in dict(rec=rec, t_idx=i, obj=0, k=k, linked=linked,
                              rho_hat=rho + float(rng.normal(0, 0.01)) if linked else float("nan"), s_hat=s).items():
                cand[c_].append(v)
    tab = {c: np.asarray(v) for c, v in cols.items()}
    tab["rec"] = tab["rec"].astype(str)
    cnd = {c: np.asarray(v) for c, v in cand.items()}
    cnd["rec"] = cnd["rec"].astype(str)
    return tab, cnd


def em_ctx(tmp, tab, cand):
    return {"reg": REG, "cfg": {"registration": REG}, "cells": {"emcell": {"dataset": DS, "mode": "stateless"}},
            "tab": {"emcell": tab}, "motion": {"emcell": {"cand": cand}}, "paths": {}, "load": None,
            "latency": {"added_ms": {"median": 30.0, "p95": 41.0}, "n": 200, "device": "synthetic"},
            "results": {}, "acceptance": {}, "completed": {}, "out": tmp}


EM_SPEC = {"cell": "emcell", "check_cells": [], "level": 0.95,
           "thresholds": {"theta_box": 0.2, "floor": 0.0, "age": {1: ["f", "f"], 2: ["f", "f"], 3: ["f", "f"]}}}


def test_error_model(tmp):
    tab, cand = em_inputs()
    ctx = em_ctx(tmp, tab, cand)
    res = errmodel.error_model(ctx, EM_SPEC)
    path = (res.get("files") or {}).get("emcell")
    check("error_model writes error_model_<cell>.json through the guard", res["status"] == "ok" and path is not None
          and os.path.isfile(path), str(res.get("notes")))
    em = errmodel.load(path)
    R, B = 8, 6
    shapes = all(np.asarray(em["sums"][k], dtype=float).shape == (R, B) for k in errmodel.SUM_NAMES)
    check("JSON round trip: recordings, (R, B) sums of every name, bootstrap count matrix (B x R)",
          em["recs"] == sorted("em_r{}".format(r) for r in range(R)) and shapes
          and np.asarray(em["bootstrap"]["counts"]).shape == (50, R)
          and np.all(np.asarray(em["bootstrap"]["counts"]).sum(1) == R))
    check("the digest of the file equals the digest of its content", em["digest"] == errmodel.digest(em)
          and em["digest"] == res["models"]["gate_c"]["digest"])
    full = errmodel.model_from_sums(em)
    same = all(np.allclose(np.asarray(res["models"]["gate_c"]["model"][k], dtype=float), full[k], equal_nan=True)
               for k in errmodel.MODEL_KEYS)
    check("model_from_sums of the loaded JSON equals the model returned by error_model", same)
    # the two lowest bins hold short displacements (d < 0.15 s), where the slope's sampling error is about 0.05
    lam_ok = np.allclose(full["lambda"][2:], LAM[2:], atol=0.03) and np.allclose(full["lambda"][:2], LAM[:2], atol=0.12)
    check("lambda(rho) per bin recovered from the sums", lam_ok, str(np.round(full["lambda"], 3)))
    check("lambda_s recovered", np.allclose(full["lambda_s"], LAM_S, atol=0.02), str(np.round(full["lambda_s"], 3)))
    sf_true = math.sqrt(SD_SYNC ** 2 + SD_F ** 2)
    check("frame residual spread in sizes recovered with the label-noise term removed",
          np.allclose(full["sigma_frame"], sf_true, atol=0.006), "{} vs {:.4f}".format(np.round(full["sigma_frame"], 4),
                                                                                    sf_true))
    check("withheld spread in sizes recovered with the label noise at t removed",
          np.allclose(full["sigma_withheld"], SD_W, atol=0.006), str(np.round(full["sigma_withheld"], 4)))
    ps = full["p_switch"]
    check("switching probability per bin: none below theta_box 0.2, about 0.9 (linked share) from 0.25 on",
          ps[0] == 0.0 and ps[1] == 0.0 and np.all(np.abs(ps[3:] - 0.9) < 0.05) and 0.2 < ps[2] < 0.7,
          str(np.round(ps, 3)))
    dels = errmodel.deletion_models(em)
    check("one jackknife replicate per recording, each without that recording", len(dels) == R
          and sorted(dels) == em["recs"] and sorted(em["n_switch_loo"]) == em["recs"]
          and all(np.isfinite(m["lambda"]).all() for m in dels.values()))
    keep = np.ones(R, bool)
    keep[0] = False
    m0 = errmodel.model_from_sums(em, keep=keep)
    sub = {k: v[np.asarray(tab["rec"]) != "em_r0"] for k, v in tab.items()}
    sums2, _ = errmodel.rec_bin_sums(sub, em["recs"][1:], errmodel.full_edges(REG, DS), 1.0)
    lam2 = -sums2["Ssd"].sum(0) / sums2["Sdd"].sum(0)
    check("a deletion replicate equals the sums recomputed without that recording",
          np.allclose(m0["lambda"], lam2, atol=1e-12) and np.allclose(dels["em_r0"]["lambda"], lam2, atol=1e-12))
    check("added compute time and frame interval recorded", em["added_ms"]["median"] == 30.0
          and abs(em["frame_interval_ms"] - 50.0) < 1e-9, str(em["added_ms"]))
    sl = em["scale_lag"]["pooled"]
    check("error model carries the scale lag with its jackknife interval", abs(sl["est"] - LAM_S) < 0.02
          and sl["df"] == R - 1)
    res2 = errmodel.error_model(ctx, EM_SPEC)
    check("the guard never overwrites an existing error-model file (noted, no crash)",
          res2["files"].get("emcell") is None and any("overwrite" in n for n in res2["notes"]))
    return path, em


def test_rule_integration(tmp):
    """error_model with the fitted gate C rule (no thresholds in the spec): tests.synth shards with anchors,
    detections and withheld rows, tables from analysis.measure, candidates from motion.estimate, policy images from
    gateb, the rule from gatec.rule_model cross-fitted by folds and refitted in every deletion."""
    from p11 import analysis, crossfit, gatec, gateb
    from tests import synth
    cell = "em_synth"
    shards = synth.synth_cell(cell, 6, 31, arms=("sync", "lag", "shift", "withheld"), ks=(1, 2, 3), with_dets=True,
                              with_anchors=True, give_tracks=True, n_obj=6, T=40, lam=0.6, sigma_e=1.0)
    store = {"{}/{}.npz".format(cell, sh["meta"]["rec"]): sh for sh in shards}

    def load(p, keys=None):
        sh = store[p]
        return {k: v for k, v in sh.items() if keys is None or k in keys or k == "meta"}

    tab = analysis.concat([analysis.measure(sh) for sh in shards])
    reg = dict(REG, lambda_bin_edges={DS: [0.15, 0.25, 0.40, 0.70]},
               pe6_bin_edges={DS: [0.12, 0.15, 0.19, 0.24, 0.30, 0.38, 0.48, 0.62]},
               strata={DS: {"fast_rho_per_interval": 0.05, "small_size_px": 10}},
               ap_filter={DS: {"min_side": 5, "min_diag": 0}},
               rho_hat={"score_min": 0.3, "iou_link": 0.5, "noise_floor_rho": 0.05, "size_bin_edges": {DS: [35.0]}},
               pe6_lambda0_max_shift=0.2)
    ctx = {"reg": reg, "cfg": {"registration": reg}, "cells": {cell: {"dataset": DS, "mode": "step"}},
           "tab": {cell: tab}, "paths": {cell: sorted(store)}, "load": load, "results": {}, "acceptance": {},
           "completed": {}, "latency": {"added_ms": {"median": 25.0, "p95": 30.0}}, "out": tmp}
    res = errmodel.error_model(ctx, {"cell": cell, "check_cells": [cell], "check_name": "em_check", "level": 0.95})
    files = res.get("files") or {}
    ok = res["status"] == "ok" and files.get(cell) and files.get("em_check")
    check("error_model with the fitted rule writes the gate C and the check models", bool(ok), str(res.get("notes")))
    if not ok:
        return
    em = errmodel.load(files[cell])
    nc, ns = np.asarray(em["sums"]["n_cand"]), np.asarray(em["sums"]["n_switch"])
    loo = em["n_switch_loo"]
    R = len(em["recs"])
    check("fitted rule: switch counts within the candidates, one refit per deleted recording",
          nc.sum() > 0 and np.all(ns <= nc) and sorted(loo) == em["recs"] and R == 6
          and all(np.asarray(loo[r])[em["recs"].index(r)].sum() == 0 for r in em["recs"]), "{} of {} switch".format(
              ns.sum(), nc.sum()))
    imgs = gateb.cell_images(ctx, cell, (1, 2, 3))
    fm = crossfit.fold_map(imgs.recs())
    r0 = em["recs"][0]
    train = tuple(r for r in imgs.recs() if fm[r] != fm[r0])
    model = gatec.rule_model(ctx, cell, train, {"ks": [1, 2, 3]}, float("inf"), imgs=imgs, folds=fm)
    rows = gatec.lag_rows(ctx, cell, reg, need=())
    sel = rows["has_cand"] & (rows["rec"] == r0)
    edges = errmodel.full_edges(reg, DS)
    b = errmodel.bin_index(rows["rho"][sel], edges)
    kk = rows["k"][sel].astype(int)
    cnt = np.zeros(len(edges) - 1)
    for k in sorted(set(kk.tolist())):
        m = kk == k
        _, bw = gatec.rule_sources(rows["rho_hat"][sel][m], rows["s_hat"][sel][m], k, model)
        np.add.at(cnt, b[m][bw], 1.0)
    check("fitted rule: the switch counts of a recording come from the rule fitted without its fold",
          np.array_equal(cnt, ns[0]), "{} {}".format(cnt, ns[0]))
    check("fitted rule: the error model records the fold rule source and the folds",
          "gatec.rule_model" in str(em["rule"].get("rule")) and len(em["rule"].get("folds", {})) == 6)


def test_intrinsics(cl, tmp):
    p = os.path.join(tmp, "cam_to_cam.yaml")
    with open(p, "w", encoding="utf-8") as f:
        f.write(YAML)
    cam = cl.read_intrinsics(p)
    ok = abs(cam["fx"] - 569.7632987676102) < 1e-9 and abs(cam["cy"] - 221.23667526245117) < 1e-9
    saved = sys.modules.get("yaml")
    sys.modules["yaml"] = None  # the reader's fallback without PyYAML
    try:
        cam2 = cl.read_intrinsics(p)
        cam3 = cl.read_intrinsics(p, "cam0")
    finally:
        if saved is None:
            del sys.modules["yaml"]
        else:
            sys.modules["yaml"] = saved
    ok2 = all(abs(cam2[k] - cam[k]) < 1e-9 for k in ("fx", "fy", "cx", "cy")) and abs(cam3["fx"] - 553.4686750102932) \
        < 1e-9
    check("intrinsics read from a DSEC cam_to_cam.yaml (camRect0), with and without PyYAML", ok and ok2)
    try:
        cl.read_intrinsics(p, "camRect1")
        bad = False
    except ValueError:
        bad = True
    check("intrinsics of a camera other than the 640 x 480 event camera are refused", bad)
    return p


def test_paths(cl):
    rng = np.random.default_rng(0)
    worst = 0.0
    for R in (8.0, 12.0):
        p = cl.TurnPath(R)
        for s_now in (-4.0, 0.0, 0.6 * p.L, p.L + 3.0):
            ss = np.linspace(s_now, p.L + 40.0, 80001)
            x, y, _, _ = p.pose(ss)
            P = rng.uniform(-25.0, 12.0, (200, 2))
            d = p.dist(P[:, 0], P[:, 1], np.full(200, s_now))
            dd = np.min(np.hypot(P[:, 0][:, None] - x[None, :], P[:, 1][:, None] - y[None, :]), 1)
            worst = max(worst, float(np.max(np.abs(d - dd))))
    check("turn path: analytic distance to the path ahead equals a dense polyline's (< 1 mm)", worst < 1e-3,
          "{:.2g}".format(worst))
    x, y, hx, hy = cl.TurnPath(10.0).pose(np.array([-1.0, 0.0, 0.5 * math.pi * 10.0, 0.5 * math.pi * 10.0 + 2.0]))
    check("turn path: continuous poses and unit headings at the joints",
          np.allclose([x[1], y[1], x[2], y[2], x[3], y[3]], [0, 0, -10, 10, -12, 10]) and np.allclose(hx ** 2 + hy ** 2, 1))


def test_end_to_end(cl, tmp, em_path, yaml_path):
    saved = json.loads(json.dumps(cl.SIM))
    try:
        cl.SIM["primary"].update(ego_speed_kmh=[15.0], turn_radius_m=[10.0], ped_speed_kmh=[5.0],
                                 entry_distance_m=[6.0, 8.0])
        cl.SIM["control"].update(ego_speed_kmh=[20.0, 40.0], ped_speed_kmh=[5.0])
        out = os.path.join(tmp, "cl_run")
        rc = cl.main(["--model", em_path, "--control-model", em_path, "--intrinsics", yaml_path, "--out", out,
                      "--reps", "4"])
        path = os.path.join(out, "closed_loop.json")
        ok = rc == 0 and os.path.isfile(path)
        res = json.load(open(path, encoding="utf-8")) if ok else {}
        check("closed_loop.py runs end to end on an error model and writes closed_loop.json", ok)
        if not ok:
            return None
        prim = res["primary"]
        check("closed_loop: one replicate per recording besides the full model, SIM and camera recorded",
              len(prim["theta_loo"]) == 8 and prim["recs"] == sorted("em_r{}".format(r) for r in range(8))
              and res["SIM"]["primary"]["entry_distance_m"] == [6.0, 8.0] and res["camera"]["camera"] == "camRect0")
        check("closed_loop: negative control by speed, kerb rates, sign check and the 150 ms secondary are reported",
              sorted(res["control"]["by_speed"]) == ["20", "40"] and "false_trigger_rate_rule" in res["kerb"]
              and res["sign_check"] is not None and abs(res["sign_check"]["est"] - prim["est"]) < 1e-12
              and res["secondary"]["interval_s"] == 0.15)
        rc2 = cl.main(["--model", em_path, "--intrinsics", yaml_path, "--out", out, "--reps", "4"])
        check("closed_loop.py never overwrites closed_loop.json", rc2 != 0)
        return res
    finally:
        cl.SIM.clear()
        cl.SIM.update(saved)


# ----------------------------------------------------------------------------------------------- R1
def fake_closed_loop(est=0.08, loo=None, rate_f=0.02, rate_r=0.01, gross=(0.0, 0.01), sign=0.05, digest="d1"):
    loo = list(loo if loo is not None else est + np.array([0.004, -0.003, 0.002, -0.002, 0.001, -0.001, 0.003, -0.004]))
    speeds = {"20": {"speed_mps": 20 / 3.6, "band_m": 20 / 3.6 * 0.01, "diff_gross_m": gross[0], "diff_net_m": -0.2,
                     "scale_cost_m": 0.05},
              "60": {"speed_mps": 60 / 3.6, "band_m": 60 / 3.6 * 0.01, "diff_gross_m": gross[1], "diff_net_m": -0.6,
                     "scale_cost_m": 0.15}}
    return {"model": {"cell": "emcell", "digest": digest},
            "primary": {"est": est, "theta_loo": loo, "n_runs": 28800, "misses_frame": 0, "misses_rule": 0},
            "kerb": {"false_trigger_rate_frame": rate_f, "false_trigger_rate_rule": rate_r, "n_runs": 28800},
            "control": {"by_speed": speeds}, "sign_check": None if sign is None else {"est": sign},
            "secondary": {"interval_s": 0.15, "est": 0.1}}


def test_r1(cl_res):
    spec = {"alpha": 0.025, "level": 0.95, "cell": "emcell", "requires": ["PE4", "C1"], "after": "C2"}
    ok_results = {"PE4": {"pass": True}, "C1": {"pass": True}, "C2": {"pass": True},
                  "EM": {"models": {"gate_c": {"digest": "d1"}}}}
    r = errmodel.sim_endpoint({"results": ok_results, "closed_loop": fake_closed_loop()}, spec)
    d = r["detectors"]["gate_c"]
    check("R1 passes when all four conditions hold (df = R - 1)", r["status"] == "ok" and r["pass"]
          and d["df"] == 7 and d["lo"] > 0 and all(d["detail"]["conditions"].values()), str(d["detail"]["conditions"]))
    cases = {"kerb false triggers above always frame": dict(rate_r=0.03),
             "negative control outside v x 10 ms": dict(gross=(0.0, 0.2)),
             "opposite sign with CAFR PKU-DAVIS-SOD": dict(sign=-0.01),
             "no sign-check model": dict(sign=None),
             "lower limit not above 0": dict(est=0.004, loo=[0.004 + x for x in (0.02, -0.02, 0.01, -0.01, 0.015,
                                                                                 -0.015, 0.0, 0.0)])}
    for name, kw in cases.items():
        rr = errmodel.sim_endpoint({"results": ok_results, "closed_loop": fake_closed_loop(**kw)}, spec)
        check("R1 fails: " + name, rr["status"] == "ok" and not rr["pass"])
    rs = errmodel.sim_endpoint({"results": {"PE4": {"pass": False}, "C1": {"pass": True}},
                                "closed_loop": fake_closed_loop()}, spec)
    check("R1 skipped by the sequence when PE4 fails", rs["status"] == "skipped_by_sequence" and not rs["pass"])
    rs2 = errmodel.sim_endpoint({"results": {"PE4": {"pass": True}, "C1": {"pass": False}},
                                 "closed_loop": fake_closed_loop()}, spec)
    check("R1 skipped by the sequence when C1 fails", rs2["status"] == "skipped_by_sequence")
    rn = errmodel.sim_endpoint({"results": ok_results, "closed_loop": None}, spec)
    check("R1 without closed-loop results: not_run", rn["status"] == "not_run" and not rn["pass"])
    rd = errmodel.sim_endpoint({"results": ok_results, "closed_loop": fake_closed_loop(digest="other")}, spec)
    check("R1 refuses results made from another error model", not rd["pass"] and rd["detectors"]["gate_c"]["detail"]
          ["stale_model"])
    if cl_res is not None:
        rr = errmodel.sim_endpoint({"results": {"PE4": {"pass": True}, "C1": {"pass": True}}, "closed_loop": cl_res},
                                   spec)
        check("R1 reads a real closed_loop.json (status ok, 8 recordings, four conditions evaluated)",
              rr["status"] == "ok" and rr["detectors"]["gate_c"]["n_recordings"] == 8
              and len(rr["detectors"]["gate_c"]["detail"]["conditions"]) == 4)
    try:
        json.loads(json.dumps(errmodel._jsonable(r)))
        ok = True
    except (TypeError, ValueError):
        ok = False
    check("R1 result is JSON-serializable", ok)


def main(tmp):
    os.makedirs(tmp, exist_ok=True)
    cl = load_closed_loop()
    test_pure_lag(cl)
    test_negative_control(cl)
    test_scale_lag()
    em_path, _ = test_error_model(tmp)
    test_rule_integration(os.path.join(tmp, "rule"))
    yaml_path = test_intrinsics(cl, tmp)
    test_paths(cl)
    res = test_end_to_end(cl, tmp, em_path, yaml_path)
    test_r1(res)
    if FAILS:
        print("SELFTEST closed_loop FAILED: " + ", ".join(FAILS))
        return 1
    print("SELFTEST closed_loop ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else os.path.join("tmp_selftest", "closed_loop")))
