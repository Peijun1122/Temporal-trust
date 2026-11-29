"""Self-test of the analysis tables (WP04): attachment of withheld and events-withheld rows (known offsets,
mismatches, persistent and step matching, v1 shards), measure_k0, estimator weights and fitted sizes, objects first
labelled after capture, label geometry with missing objects, and the unchanged statistics on synthetic shards.

Run: P11_LOCAL_TEST=1 python tests/selftest_analysis.py <tmpdir>   (numpy only; no detector, no torch)
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from p11 import analysis as A, plan, schema  # noqa: E402
from tests import synth  # noqa: E402

FAILS = []
IV = 40_000
# Every coordinate and offset below is a short dyadic fraction, and the directions of motion are (1, 0), (0, -1) and
# (-0.6, 0.8) with offsets in multiples of 1.25 along them, so the float32 boxes of the shard hold the intended values
# exactly and the known offsets can be checked to 1e-6.
LAM, LAM_S = 0.5, 0.25
P_ARM = {"sync": 0.8, "lag": 0.7, "shift": 0.8, "withheld": 0.5, "events_withheld": 0.75}
OBJECTS = [dict(start=(64.0, 64.0), vel=(3.0, 0.0), w=30.0, h=24.0),
           dict(start=(200.0, 200.0), vel=(0.0, -2.5), w=26.0, h=26.0),
           dict(start=(300.0, 80.0), vel=(-1.5, 2.0), w=34.0, h=20.0)]
DELTA = (1.5, -0.75, 2.5)   # withheld offset along each object's own direction of motion (persistent: + 1.25 k_w)
WH_PERP = 1.25              # withheld offset across the direction of motion
GAMMA = (-0.5, 0.75, 1.25)  # events-withheld offset along the direction of motion
EW_PERP = -0.625            # events-withheld offset across the direction of motion
DECISIONS = range(6, 15)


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


def unit(o):
    v = np.asarray(OBJECTS[o]["vel"] if o < len(OBJECTS) else (1.5, 1.0), dtype=np.float64)
    u = v / np.linalg.norm(v)
    return u, np.array([-u[1], u[0]])


def e0(o):
    return np.array([0.25 + 0.125 * o, -0.25 + 0.0625 * o])


def probs(p, cls, C=3):
    q = np.full(C, (1.0 - p) / (C - 1))
    q[cls] = p
    return q


def hand_shard(objects, spec, T=20, decisions=DECISIONS, mode="step", rec="h0_test_normal", tracks=True, v1=False,
               C=3):
    """Labels of `objects` (constant velocity, optional first frame and linear growth) and rows from spec(i, o, c_t)
    -> [(arm, k, cp, extra)]. Object o is label row o at every frame where the objects before it are present."""
    t_us = np.arange(T, dtype=np.int64) * IV
    pb, pc, pt = [], [], []
    for i in range(T):
        bb, cc, tt = [], [], []
        for o, ob in enumerate(objects):
            if ob.get("first", 0) <= i:
                c = np.asarray(ob["start"], float) + np.asarray(ob["vel"], float) * i
                g = 1.0 + ob.get("growth", 0.0) * i
                w, h = ob["w"] * g, ob["h"] * g
                bb.append([c[0] - w / 2, c[1] - h / 2, c[0] + w / 2, c[1] + h / 2])
                cc.append(o % C)
                tt.append(ob.get("track", o))
        pb.append(np.asarray(bb, dtype=np.float64).reshape(-1, 4))
        pc.append(np.asarray(cc))
        pt.append(np.asarray(tt))
    labels = schema.make_labels(t_us, pb, pc, pt if tracks else None, frame_us=t_us)
    labels["frame_idx"] = np.arange(T, dtype=np.int32)
    labels["eval"] = np.ones(len(labels["t_idx"]), dtype=np.int8)
    dec = np.zeros(T, dtype=np.int8)
    dec[list(decisions)] = 1
    labels["decision"] = dec
    w = schema.ShardWriter("hand", rec, num_classes=C, meta=dict(img_hw=[260, 346], frame_interval_us=IV, mode=mode))
    for i in decisions:
        at = np.nonzero(labels["t_idx"] == i)[0]
        for r, li in enumerate(at):
            b = labels["box"][li].astype(np.float64)
            c_t = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
            for arm, k, cp, ex in spec(i, r, c_t):
                row = dict(t_idx=i, t_us=int(t_us[i]), obj=r, arm=schema.ARMS[arm], k=k,
                           frame_us=-1 if arm == "withheld" else int(t_us[i - k] if arm == "lag" else t_us[i]),
                           ref_us=int(t_us[i - k]) if k > 0 else -1, shift=ex.get("shift", (0.0, 0.0)),
                           cand=ex.get("cand", 1000 + r), cand_level=0,
                           box=[cp[0], cp[1], b[2] - b[0], b[3] - b[1]], objness=ex.get("objness", 0.9), gR=np.nan)
                if "ev_support" in ex:
                    row["ev_support"] = ex["ev_support"]
                w.add(probs(ex.get("p", P_ARM[arm]), r % C), **row)
    arrs = w.arrays(labels)
    sh = {k: v for k, v in arrs.items() if k != "meta"}
    sh["meta"] = json.loads(str(arrs["meta"]))
    if v1:
        sh["meta"].pop("mode", None)
        sh["meta"]["schema"] = "p11.v1"
        sh.pop("ev_support", None)
    return sh


def value_spec(withheld_ks=(0,), with_ew=True, with_shift=True, ks=(1, 2, 3, 4), cand_bad=None, dup=None,
               wh_objects=None, ew_objects=None, ev_lag=None):
    def spec(i, o, c_t):
        u, n = unit(o)
        v = np.asarray(OBJECTS[o]["vel"], dtype=np.float64)
        base = c_t + e0(o)
        out = [("sync", 0, base, {})]
        for k in ks:
            out.append(("lag", k, base - LAM * v * k, {"ev_support": 1} if ev_lag is not None and o == ev_lag else {}))
            if with_shift:
                sv = -v * k
                out.append(("shift", k, base + LAM_S * sv, {"shift": tuple(sv)}))
        for kw in withheld_ks:
            if wh_objects is not None and o not in wh_objects:
                continue
            ex = {"cand": 999} if cand_bad == (i, o, kw) else {}
            out.append(("withheld", kw, base + (DELTA[o] + 1.25 * kw) * u + WH_PERP * n, ex))
            if dup == (i, o, kw):
                out.append(("withheld", kw, base + DELTA[o] * u, {}))
        if with_ew and (ew_objects is None or o in ew_objects):
            out.append(("events_withheld", 0, base + GAMMA[o] * u + EW_PERP * n, {}))
        return out
    return spec


def test_known_offsets():
    sh = hand_shard(OBJECTS, value_spec())
    tab = A.measure(sh)
    check("measure output has every column of MEASURE_COLUMNS", all(c in tab for c in A.MEASURE_COLUMNS) and
          tab["_mode"] == "step" and tab["_cell"] == "hand")
    n_exp = len(DECISIONS) * 3 * 4 * 2
    check("one row per decision time, object, lag and output arm", len(tab["k"]) == n_exp and
          set(tab["arm"].tolist()) == {schema.ARMS["lag"], schema.ARMS["shift"]}, f"{len(tab['k'])} vs {n_exp}")
    err = {}

    def upd(name, x):
        err[name] = max(err.get(name, 0.0), float(np.max(np.abs(x))) if np.size(x) else 0.0)
    for o in range(3):
        u, n = unit(o)
        sp = np.linalg.norm(OBJECTS[o]["vel"])
        m = tab["obj"] == o
        ps = e0(o) @ u
        k = tab["k"][m].astype(float)
        is_lag = tab["arm"][m] == schema.ARMS["lag"]
        par = np.where(is_lag, ps - LAM * sp * k, ps - LAM_S * sp * k)
        p_arm = np.where(is_lag, P_ARM["lag"], P_ARM["shift"])
        upd("par", tab["par"][m] - par)
        upd("par_sync", tab["par_sync"][m] - ps)
        upd("par_wh = par_sync + delta", tab["par_wh"][m] - (tab["par_sync"][m] + DELTA[o]))
        upd("perp_wh", tab["perp_wh"][m] - (e0(o) @ n + WH_PERP))
        upd("par_ew = par_sync + gamma", tab["par_ew"][m] - (tab["par_sync"][m] + GAMMA[o]))
        upd("perp_ew", tab["perp_ew"][m] - (e0(o) @ n + EW_PERP))
        upd("v_box analytic", tab["v_box"][m] - ((ps + DELTA[o]) ** 2 - par ** 2))
        upd("v0 analytic", tab["v0"][m] - ((ps + DELTA[o]) ** 2 - ps ** 2))
        upd("v_id analytic", tab["v_id"][m] - (-np.log(P_ARM["withheld"]) + np.log(p_arm)))
        upd("v_id0 analytic", tab["v_id0"][m] - (-np.log(P_ARM["withheld"]) + np.log(P_ARM["sync"])))
        upd("ce_ew", tab["ce_ew"][m] + np.log(P_ARM["events_withheld"]))
        upd("pres_wh", tab["pres_wh"][m] - 0.9)
        upd("d", tab["d"][m] - sp * k)
        s = np.sqrt(OBJECTS[o]["w"] * OBJECTS[o]["h"])
        upd("rho and rho_int", np.concatenate([tab["rho"][m] - sp * k / s, tab["rho_int"][m] - sp / s]))
        upd("dt_ms and speed", np.concatenate([tab["dt_ms"][m] - 40.0 * k, tab["speed"][m] - sp / 40.0]))
        upd("shift_par", np.where(is_lag, tab["shift_par"][m], tab["shift_par"][m] + sp * k))
        upd("cse", tab["cse"][m] - ((par ** 2) + (tab["perp"][m] ** 2)))
    for name, e in err.items():
        check(f"known offsets: {name}", e < 1e-6, f"max error {e:.2e}")
    check("t_us and t_idx", np.array_equal(tab["t_us"], tab["t_idx"] * IV))
    check("iou of an exact sync box is 1", np.allclose(hand_iou_sync(), 1.0))
    check("constant sizes give dlog_s_true 0 and cv_resid 0", np.allclose(tab["dlog_s_true"], 0.0, atol=1e-12) and
          np.nanmax(np.abs(tab["cv_resid"])) < 1e-9)
    check("ev_support absent in every row gives -1", np.all(tab["ev_support"] == -1))
    check("no skipped attachments", tab["_skipped"]["no_withheld"] == 0 and tab["_skipped"]["no_events_withheld"] == 0)
    return sh


def hand_iou_sync():
    sh = hand_shard(OBJECTS, lambda i, o, c: [("sync", 0, c, {}), ("lag", 1, c, {})])
    return A.measure(sh)["iou_sync"]


def test_mismatch():
    bad = hand_shard(OBJECTS, value_spec(cand_bad=(8, 1, 0)))
    check("a withheld row with another candidate raises AttachmentError",
          raises(lambda: A.measure(bad), A.AttachmentError) and raises(lambda: A.measure_k0(bad), A.AttachmentError))
    dup = hand_shard(OBJECTS, value_spec(dup=(9, 0, 0)))
    check("a duplicated withheld row raises AttachmentError", raises(lambda: A.measure(dup), A.AttachmentError))
    check("AttachmentError is a ValueError", issubclass(A.AttachmentError, ValueError))


def test_modes():
    spec = value_spec(withheld_ks=(0, 1, 2, 3, 4), with_ew=False, with_shift=False)
    pers = A.measure(hand_shard(OBJECTS, spec, mode="persistent"))
    step = A.measure(hand_shard(OBJECTS, spec, mode="step"))
    v1 = A.measure(hand_shard(OBJECTS, spec, mode="step", v1=True))
    ep, es, e1, e0p = 0.0, 0.0, 0.0, 0.0
    for o in range(3):
        u, _ = unit(o)
        ps = e0(o) @ u
        m = pers["obj"] == o
        ep = max(ep, np.abs(pers["par_wh"][m] - (pers["par_sync"][m] + DELTA[o] + 1.25 * pers["k"][m])).max())
        e0p = max(e0p, np.abs(pers["v0"][m] - ((ps + DELTA[o]) ** 2 - ps ** 2)).max())
        m = step["obj"] == o
        es = max(es, np.abs(step["par_wh"][m] - (step["par_sync"][m] + DELTA[o])).max())
        m = v1["obj"] == o
        e1 = max(e1, np.abs(v1["par_wh"][m] - (v1["par_sync"][m] + DELTA[o])).max())
    check("persistent: the withheld row of the row's own stream is attached (k_w = k)", ep < 1e-6, f"{ep:.2e}")
    check("persistent: V0 uses the withheld row of stream 0", e0p < 1e-6 and pers["_mode"] == "persistent")
    check("step: the withheld row with k = 0 is attached", es < 1e-6, f"{es:.2e}")
    check("a v1 shard without mode works as step", e1 < 1e-6 and v1["_mode"] == "step" and
          np.all(v1["ev_support"] == -1))
    check("persistent cells output lag rows only", set(pers["arm"].tolist()) == {schema.ARMS["lag"]} and
          np.isnan(pers["par_ew"]).all())


def test_k0_and_counts():
    sh = hand_shard(OBJECTS, value_spec(wh_objects=(0, 1), ew_objects=(0,), ev_lag=0))
    k0 = A.measure_k0(sh)
    n = len(DECISIONS) * 3
    check("measure_k0: one row per object with a sync row", len(k0["t_idx"]) == n and
          tuple(c for c in k0 if not c.startswith("_")) == A.K0_COLUMNS)
    e = {o: k0["obj"] == o for o in range(3)}
    check("measure_k0: nan where an arm is absent", np.isnan(k0["ex_wh"][e[2]]).all() and
          np.isfinite(k0["ex_wh"][e[0] | e[1]]).all() and np.isnan(k0["ex_ew"][e[1] | e[2]]).all() and
          np.isfinite(k0["ex_ew"][e[0]]).all())
    ok = True
    for o in range(3):
        u, nn = unit(o)
        ok &= np.allclose(k0["ex_sync"][e[o]], e0(o)[0]) and np.allclose(k0["ey_sync"][e[o]], e0(o)[1])
        ok &= np.allclose(k0["se_sync"][e[o]], e0(o) @ e0(o))
        if o < 2:
            ew = e0(o) + DELTA[o] * u + WH_PERP * nn
            ok &= np.allclose(k0["ex_wh"][e[o]], ew[0]) and np.allclose(k0["se_wh"][e[o]], ew @ ew)
    check("measure_k0: errors relative to the label at t", ok)
    check("measure_k0: cross-entropies", np.allclose(k0["ce_sync"], -np.log(0.8)) and
          np.allclose(k0["ce_wh"][e[0]], -np.log(0.5)) and np.allclose(k0["ce_ew"][e[0]], -np.log(0.75)))
    tab = A.measure(sh)
    nw = int((tab["obj"] == 2).sum())
    ne = int(((tab["obj"] == 1) | (tab["obj"] == 2)).sum())
    check("missing attachments are nan and counted", tab["_skipped"]["no_withheld"] == nw and
          tab["_skipped"]["no_events_withheld"] == ne and np.isnan(tab["v_box"][tab["obj"] == 2]).all() and
          np.isfinite(tab["v_box"][tab["obj"] == 0]).all(), str(tab["_skipped"]))
    lag0 = (tab["obj"] == 0) & (tab["arm"] == schema.ARMS["lag"])
    check("ev_support: given values and -1 elsewhere", np.all(tab["ev_support"][lag0] == 1) and
          np.all(tab["ev_support"][~lag0] == -1))
    # objects without a track id: no displacement, counted as no_now
    objs = [dict(OBJECTS[0]), dict(OBJECTS[1], track=-1), dict(OBJECTS[2])]
    t2 = A.measure(hand_shard(objs, value_spec(with_ew=False)))
    check("an object with track id -1 is skipped as no_now", not np.any(t2["obj"] == 1) and
          t2["_skipped"]["no_now"] == len(DECISIONS), str(t2["_skipped"]))
    # concat sums skip counts present in only some tables and keeps the first mode
    c = A.concat([tab, dict(t2, _skipped=dict(t2["_skipped"], extra_key=3), _mode="persistent")])
    check("concat sums _skipped keys and keeps the first _mode", c["_skipped"]["extra_key"] == 3 and
          c["_skipped"]["no_now"] == tab["_skipped"]["no_now"] + t2["_skipped"]["no_now"] and c["_mode"] == "step" and
          len(c["k"]) == len(tab["k"]) + len(t2["k"]))


def test_weights_and_sizes():
    sh = hand_shard(OBJECTS, value_spec(with_ew=False))
    tab = A.measure(sh)
    tr = sh["lab_track"]
    ti = plan.TrackIndex(sh["lab_t_idx"], tr, sh["lab_box"])
    ok, n = True, 0
    for q in range(len(tab["k"])):
        i, o, k = int(tab["t_idx"][q]), int(tab["obj"][q]), int(tab["k"][q])
        fw = plan.fit_weights(ti, sh["lab_us"], i, i - k, o, float(IV), k=k)
        ok &= abs(fw["a"] - tab["a"][q]) < 1e-12 and abs(fw["b"] - tab["b"][q]) < 1e-12 and \
            abs(fw["c"] - tab["c"][q]) < 1e-12
        n += 1
    check("columns a, b, c equal plan.fit_weights", ok and n > 0)
    k1 = tab["k"] == 1
    check("regular labels: a + b - 2c is 0.10 at k = 1 and 0.25 at k = 2",
          np.allclose((tab["a"] + tab["b"] - 2 * tab["c"])[k1], 0.10) and
          np.allclose((tab["a"] + tab["b"] - 2 * tab["c"])[tab["k"] == 2], 0.25))
    g = 0.02
    grow = [dict(OBJECTS[0], growth=g), dict(OBJECTS[1]), dict(OBJECTS[2], growth=-0.01)]
    tg = A.measure(hand_shard(grow, value_spec(with_ew=False)))
    m0, m2 = tg["obj"] == 0, tg["obj"] == 2
    want0 = np.log((1 + g * tg["t_idx"][m0]) / (1 + g * (tg["t_idx"][m0] - tg["k"][m0])))
    want2 = np.log((1 - 0.01 * tg["t_idx"][m2]) / (1 - 0.01 * (tg["t_idx"][m2] - tg["k"][m2])))
    check("dlog_s_true is log(s_t / s_old) for linearly growing boxes",
          np.allclose(tg["dlog_s_true"][m0], want0, atol=1e-6) and np.allclose(tg["dlog_s_true"][m2], want2, atol=1e-6)
          and np.allclose(tg["dlog_s_true"][tg["obj"] == 1], 0.0, atol=1e-12))
    # a turning track: the constant-velocity residual is large
    turn = [dict(OBJECTS[0]), dict(OBJECTS[1]), dict(OBJECTS[2])]
    sh_t = hand_shard(turn, value_spec(with_ew=False))
    box = sh_t["lab_box"].copy()
    sel = (sh_t["lab_track"] == 2) & (sh_t["lab_t_idx"] >= 10)
    box[sel, 1] += 10.0 * (sh_t["lab_t_idx"][sel] - 9)
    box[sel, 3] += 10.0 * (sh_t["lab_t_idx"][sel] - 9)
    sh_t["lab_box"] = box
    tt = A.measure(sh_t)
    m = (tt["obj"] == 2) & (tt["t_idx"] == 10)
    check("cv_resid is large around a turn and near 0 on straight tracks",
          np.all(tt["cv_resid"][m] > 3.0) and np.nanmax(np.abs(tt["cv_resid"][tt["obj"] == 0])) < 1e-9,
          f"{tt['cv_resid'][m][:1]}")


def test_new_objects_and_geometry():
    objs = OBJECTS + [dict(start=(150.0, 120.0), vel=(1.5, 1.0), w=22.0, h=28.0, first=10)]
    deltas = DELTA + (0.5,)

    def spec(i, o, c_t):
        v = np.asarray(objs[o]["vel"], dtype=np.float64)
        out = [("sync", 0, c_t + 0.1, {})]
        out += [("lag", k, c_t - LAM * v * k, {"p": 0.7 - 0.05 * k}) for k in (1, 2, 3, 4)]
        out.append(("withheld", 0, c_t + deltas[o], {}))
        return out
    sh = hand_shard(objs, spec)
    new = A.measure_new_objects(sh)
    got = sorted(zip(new["t_idx"].tolist(), new["k"].tolist()))
    want = sorted((i, k) for i in DECISIONS for k in (1, 2, 3, 4) if i >= 10 and k > i - 10)
    check("measure_new_objects: only objects first labelled after the capture of frame f - k", got == want and
          set(new["obj"].tolist()) == {3}, f"{got}")
    check("measure_new_objects: columns", tuple(c for c in new if not c.startswith("_")) == A.NEW_OBJECT_COLUMNS and
          np.allclose(new["ce_lag"], -np.log(0.7 - 0.05 * new["k"])) and np.allclose(new["ce_sync"], -np.log(0.8)))
    tab = A.measure(sh)
    check("measure skips these rows: no current centre at the first label, else no earlier position",
          tab["_skipped"]["no_now"] == 1 and tab["_skipped"]["no_old"] == len(want) - 4, str(tab["_skipped"]))
    g_all = A.label_geometry(sh, include_missing=True)
    g_disp = A.label_geometry(sh)
    miss = ~g_all["has_disp"]
    check("label_geometry: objects without an earlier position are counted with include_missing", int(miss.sum()) ==
          10 and len(g_all["k"]) == len(g_disp["k"]) + 10 and np.all(g_disp["has_disp"]), f"{int(miss.sum())}")
    check("label_geometry: has_disp false rows have nan geometry", np.isnan(g_all["rho"][miss]).all() and
          np.isnan(g_all["d"][miss]).all() and np.isfinite(g_all["s"][miss]).all())
    check("label_geometry: columns", tuple(c for c in g_all if not c.startswith("_")) == A.GEOMETRY_COLUMNS)
    ok = True
    for q in range(len(g_disp["k"])):
        o, k = int(g_disp["row"][q]), int(g_disp["k"][q])
        v = np.asarray(objs[o]["vel"], dtype=np.float64) * k
        ok &= np.allclose([g_disp["dx"][q], g_disp["dy"][q]], v) and abs(g_disp["speed"][q] -
                                                                        np.linalg.norm(v) / (40.0 * k)) < 1e-9
    check("label_geometry: displacement components and speed", ok)
    check("label_geometry: decisions_only", set(g_all["t_idx"].tolist()) == set(DECISIONS) and
          len(A.label_geometry(sh, decisions_only=False)["k"]) > len(g_disp["k"]))
    check("condition_of", [A.condition_of(x) for x in ("001_test_low_light", "a/b/002_test_motion_blur.npz",
                                                       "x_test_rain", "zurich_city_00_a")] ==
          ["low_light", "motion_blur", "", ""])


def old_rule_centre(ti, lab_us, j, tr, i, iv):
    """The earlier centre of the previous code at every lag: the label at j, averaged with j - 1 and j + 1 through a
    line at t_j when both are regular neighbours and neither is i; else the label at j."""
    if ti.box(j, tr) is None or j >= i:
        return None
    nb = [m for m in (j - 1, j + 1) if m != i and m < i and plan._near(lab_us, m, j, iv) and ti.box(m, tr) is not None]
    idx = [j - 1, j, j + 1] if len(nb) == 2 else [j]
    cs = np.array([[(ti.box(m, tr)[0] + ti.box(m, tr)[2]) / 2, (ti.box(m, tr)[1] + ti.box(m, tr)[3]) / 2]
                   for m in idx], dtype=np.float64)
    if len(idx) == 1:
        return cs[0]
    x = np.array([float(lab_us[m]) - float(lab_us[j]) for m in idx])
    A_ = np.stack([np.ones_like(x), x], 1)
    return np.linalg.lstsq(A_, cs, rcond=None)[0][0]


def test_legacy_statistics():
    """On synthetic shards without withheld rows, the rows and the statistics of the previous code (its estimators
    and formulas, computed here from the stored rows) agree with measure: exactly at k >= 2, where the estimators
    did not change, and to float32 label precision at k = 1 (noise-free labels: both estimators are exact there)."""
    shs = synth.synth_cell("legacy", 4, 21, arms=("sync", "lag", "shift"), give_tracks=True, T=60)
    tab = A.concat([A.measure(s) for s in shs])
    oracle = {c: [] for c in ("rec", "t_idx", "obj", "k", "arm", "d", "par", "par_sync", "speed")}
    for s in shs:
        rec = A.canonical_rec(s["meta"]["rec"])
        lab_us = s["lab_us"]
        iv = plan.frame_interval_us(s["lab_frame_us"])
        lab = {(int(t), int(r)): q for q, (t, r) in enumerate(zip(s["lab_t_idx"], s["lab_row"]))}
        ti = plan.TrackIndex(s["lab_t_idx"], s["lab_track"], s["lab_box"])
        rows = {}
        for q in range(len(s["arm"])):
            rows[(int(s["t_idx"][q]), int(s["obj"][q]), int(s["arm"][q]), int(s["k"][q]))] = q
        for (i, ob, arm, k), q in rows.items():
            if arm not in (schema.ARMS["lag"], schema.ARMS["shift"]) or k < 1:
                continue
            li = lab[(i, ob)]
            tr = int(s["lab_track"][li])
            j = plan.label_index_at(lab_us, int(s["ref_us"][q]), 2_000)
            c_now = plan.now_centre(ti, lab_us, i, tr, iv)
            c_old = old_rule_centre(ti, lab_us, j, tr, i, iv) if j is not None else None
            if c_now is None or c_old is None:
                continue
            dv = c_now - c_old
            dn = float(np.linalg.norm(dv))
            u = dv / dn
            b = s["lab_box"][li].astype(np.float64)
            c_t = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
            q0 = rows[(i, ob, 0, 0)]
            oracle["rec"].append(rec)
            oracle["t_idx"].append(i)
            oracle["obj"].append(ob)
            oracle["k"].append(k)
            oracle["arm"].append(arm)
            oracle["d"].append(dn)
            oracle["par"].append(float((s["box"][q, :2].astype(np.float64) - c_t) @ u))
            oracle["par_sync"].append(float((s["box"][q0, :2].astype(np.float64) - c_t) @ u))
            oracle["speed"].append(dn / ((int(s["t_us"][q]) - int(lab_us[j])) / 1000.0))
    orc = {c: np.asarray(v) for c, v in oracle.items()}
    key = lambda t: list(zip(t["rec"].tolist(), t["t_idx"].tolist(), t["obj"].tolist(), t["k"].tolist(),  # noqa
                             t["arm"].tolist()))
    km, ko = key(tab), key(orc)
    keys_ok = sorted(km) == sorted(ko)
    check("legacy rows: the same objects, lags and arms as the previous selection", keys_ok and len(km) > 1000,
          f"{len(km)} rows")
    if not keys_ok:
        return
    order = {kk: q for q, kk in enumerate(ko)}
    orc = {c: v[np.array([order[kk] for kk in km])] for c, v in orc.items()}  # aligned with tab
    k2 = tab["k"] >= 2
    exact = max(float(np.abs(tab[c][k2] - orc[c][k2]).max()) for c in ("d", "par", "par_sync", "speed"))
    near = max(float(np.abs(tab[c] - orc[c]).max()) for c in ("d", "par", "par_sync"))
    check("legacy rows at k >= 2 are identical", exact < 1e-9, f"{exact:.2e}")
    check("legacy rows at k = 1 agree to float32 label precision", near < 1e-4, f"{near:.2e}")

    def stats(t):
        lag = A.select(t, t["arm"] == schema.ARMS["lag"])
        shf = A.select(t, t["arm"] == schema.ARMS["shift"])
        s_ = lag["par"] - lag["par_sync"]
        lam = float(-(s_ * lag["d"]).sum() / (lag["d"] ** 2).sum())  # previous formulas, written out
        m1 = lag["k"] == 1
        lat = float(np.mean(-s_[m1] / lag["speed"][m1])) if m1.any() else float("nan")
        kl = {kk: q for q, kk in enumerate(zip(lag["rec"], lag["t_idx"], lag["obj"], lag["k"]))}
        num = den = 0.0
        for q, kk in enumerate(zip(shf["rec"], shf["t_idx"], shf["obj"], shf["k"])):
            if kk in kl:
                p = kl[kk]
                num += lag["par"][p] ** 2 - lag["par_sync"][p] ** 2
                den += shf["par"][q] ** 2 - shf["par_sync"][q] ** 2
        return lam, lat, num / den
    lam_o, lat_o, kap_o = stats(orc)
    lag = A.select(tab, A.arm_mask(tab, "lag"))
    shf = A.select(tab, A.arm_mask(tab, "shift"))
    lam_n = A.lag_fraction(lag)
    lat_n = A.inherited_latency_ms(A.select(lag, lag["k"] == 1))
    kap_n = A.kappa(lag, shf)[0]
    rel = lambda a, b: abs(a - b) / max(abs(b), 1e-12)  # noqa: E731
    check("lag fraction equals the previous code", rel(lam_n, lam_o) < 1e-6 and abs(lam_n - 0.4) < 0.03,
          f"{lam_n:.6f} vs {lam_o:.6f}")
    check("inherited latency equals the previous code", rel(lat_n, lat_o) < 1e-5, f"{lat_n:.6f} vs {lat_o:.6f} ms")
    check("kappa equals the previous code", rel(kap_n, kap_o) < 1e-6 and abs(kap_n - 1) < 0.1,
          f"{kap_n:.6f} vs {kap_o:.6f}")
    t2 = A.select(tab, k2)
    o2 = A.select(orc, k2)
    l2n, l2o = A.lag_fraction(A.select(t2, A.arm_mask(t2, "lag"))), stats(o2)[0]
    check("lag fraction at k >= 2 equals the previous code exactly", rel(l2n, l2o) < 1e-12, f"{l2n:.9f}")
    check("legacy rows carry no attachments", np.isnan(tab["par_wh"]).all() and np.isnan(tab["par_ew"]).all() and
          tab["_skipped"]["no_withheld"] == 0)


def main(tmp):
    os.makedirs(tmp, exist_ok=True)
    os.environ["P11_LOCAL_TEST"] = "1"
    test_known_offsets()
    test_mismatch()
    test_modes()
    test_k0_and_counts()
    test_weights_and_sizes()
    test_new_objects_and_geometry()
    test_legacy_statistics()
    print("SELFTEST analysis", "FAILED: " + ", ".join(FAILS) if FAILS else "ALL PASSED")
    return 1 if FAILS else 0


if __name__ == "__main__":
    os.environ.setdefault("P11_LOCAL_TEST", "1")
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "."))
