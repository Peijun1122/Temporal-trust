"""Self-test of the synthetic shards (WP03): format p11.v2, withheld rows per mode, detections of every base pass,
anchor dump consistent with the stored detections, determinism, measured tables without shards.

Run: P11_LOCAL_TEST=1 python tests/selftest_synth.py <tmpdir>   (numpy only; no detector, no torch)
"""
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from p11 import analysis as A, guard, schema  # noqa: E402
from tests import synth  # noqa: E402

FAILS = []

ALL_ARMS = ("sync", "lag", "shift", "shift_rand", "shift_cross", "shift_away", "paste_disp", "paste_app", "withheld",
            "events_withheld")
LABEL_DTYPES = {"lab_us": (np.int64, 1), "lab_t_idx": (np.int32, 1), "lab_row": (np.int32, 1),
                "lab_box": (np.float32, 2), "lab_cls": (np.int16, 1), "lab_track": (np.int64, 1),
                "lab_frame_us": (np.int64, 1), "lab_frame_idx": (np.int32, 1), "lab_eval": (np.int8, 1),
                "lab_decision": (np.int8, 1)}
DET_DTYPES = {"det_t_idx": np.int32, "det_box": np.float32, "det_score": np.float32, "det_cls": np.int16,
              "det_arm": np.int8, "det_k": np.int8, "det_frames": np.int32}


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  ({info})" if info else ""))
    if not cond:
        FAILS.append(name)


def same_array(a, b):
    """Equal shape, dtype and values; nan equals nan in float arrays."""
    a, b = np.asarray(a), np.asarray(b)
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    return bool(np.array_equal(a, b, equal_nan=True)) if a.dtype.kind == "f" else bool(np.array_equal(a, b))


def format_ok(sh, C):
    """Fields, dtypes and shapes of contract section 3; returns a list of problems."""
    bad = []
    n = len(sh["arm"])
    for k, (dt, shp) in schema.ROW_FIELDS.items():
        if k not in sh or sh[k].dtype != dt or sh[k].shape != (n,) + shp:
            bad.append(k)
    for k, (dt, shp, _) in schema.OPTIONAL_ROW_FIELDS.items():
        if k not in sh or sh[k].dtype != dt or sh[k].shape != (n,) + shp:
            bad.append(k)
    if sh["cls_scores"].dtype != np.float32 or sh["cls_scores"].shape != (n, C):
        bad.append("cls_scores")
    for k, (dt, nd) in LABEL_DTYPES.items():
        if k not in sh or sh[k].dtype != dt or sh[k].ndim != nd:
            bad.append(k)
    if sh["lab_box"].shape[1:] != (4,) or len(sh["lab_frame_idx"]) != len(sh["lab_us"]) or \
            len(sh["lab_decision"]) != len(sh["lab_us"]) or len(sh["lab_eval"]) != len(sh["lab_t_idx"]):
        bad.append("label shapes")
    if "det_frames" in sh:
        for k, dt in DET_DTYPES.items():
            if sh[k].dtype != dt:
                bad.append(k)
        if sh["det_box"].shape[1:] != (4,) or sh["det_frames"].shape[1:] != (3,):
            bad.append("det shapes")
    if sh["meta"].get("schema") != "p11.v2":
        bad.append("schema")
    return bad


def test_modes(tmp):
    root = os.path.join(tmp, "shards")
    if os.path.isdir(root):
        shutil.rmtree(root)
    C = 3
    for mode, arms in (("step", ALL_ARMS), ("stateless", ("sync", "lag", "shift", "withheld")),
                       ("persistent", ("sync", "lag", "withheld"))):
        shs = synth.synth_cell("synth_" + mode, 2, 11, mode=mode, arms=arms, with_dets=True, with_anchors=True,
                               T=40, give_tracks=(mode != "step"))
        paths = synth.write_shards(shs, root, "synth_" + mode)
        back = [schema.load_shard(p) for p in paths]
        probs = format_ok(back[0], C)
        check(f"{mode}: shard loads with the p11.v2 fields and dtypes", not probs and back[0]["meta"]["mode"] == mode,
              ", ".join(probs))
        same = all(same_array(back[0][k], shs[0][k]) for k in shs[0] if k != "meta")
        check(f"{mode}: written and loaded arrays are identical", same and back[0]["meta"]["cell"] == "synth_" + mode)
        arm_names = set(schema.ARM_NAMES[int(a)] for a in back[0]["arm"])
        want = set(arms) if mode != "persistent" else {"sync", "lag", "withheld"}
        check(f"{mode}: every planned arm has rows", arm_names == want, str(sorted(arm_names)))
        wk = sorted(set(back[0]["k"][back[0]["arm"] == schema.ARMS["withheld"]].tolist()))
        if mode == "persistent":
            check("persistent: withheld rows carry the stream lag", wk == [0, 1, 2, 3, 4], str(wk))
        else:
            check(f"{mode}: withheld rows carry k = 0", wk == [0], str(wk))
        if mode == "step":
            ew = back[0]["arm"] == schema.ARMS["events_withheld"]
            check("step: events_withheld rows carry k = 0 and the synchronous frame",
                  ew.any() and set(back[0]["k"][ew].tolist()) == {0} and
                  np.array_equal(back[0]["frame_us"][ew], back[0]["t_us"][ew]))
            wh = back[0]["arm"] == schema.ARMS["withheld"]
            check("step: withheld rows feed no frame", np.all(back[0]["frame_us"][wh] == -1))
    check("write_shards refuses to overwrite", raises_guard(lambda: synth.write_shards(shs, root, "synth_persistent")))
    names = [s["meta"]["rec"] for s in synth.synth_cell("c", 4, 1, T=30)]
    check("recording names carry the conditions in turn", names == ["rec0_test_normal", "rec1_test_low_light",
                                                                    "rec2_test_motion_blur", "rec3_test_normal"]
          and [A.condition_of(n) for n in names] == ["normal", "low_light", "motion_blur", "normal"], str(names))


def raises_guard(fn):
    try:
        fn()
    except guard.GuardError:
        return True
    return False


def test_dets_and_anchors():
    arms = ("sync", "lag", "withheld", "events_withheld", "shift")
    ks = (1, 2, 3)
    sh = synth.synth_recording("rec0_test_normal", np.random.default_rng(5), arms=arms, ks=ks, with_dets=True,
                               with_anchors=True, fp_per_frame=0, objness={"withheld": 0.1}, T=50)
    passes = schema.canonical_passes(arms, ks, "step")
    dec = np.nonzero(sh["lab_decision"])[0]
    want = {(int(t), schema.ARMS[a], int(k)) for t in dec for a, k in passes}
    got = {tuple(int(x) for x in r) for r in sh["det_frames"]}
    check("det_frames lists every base pass at every decision time", got == want and len(sh["det_frames"]) ==
          len(want), f"{len(got)} of {len(want)}")
    wh = sh["det_arm"] == schema.ARMS["withheld"]
    wh_frames = [r for r in sh["det_frames"] if r[1] == schema.ARMS["withheld"]]
    check("passes without detections are listed (withheld below the host threshold)",
          not wh.any() and len(wh_frames) == len(dec) and len(sh["det_box"]) > 0)
    check("translation arms store no detections", not np.any(sh["det_arm"] == schema.ARMS["shift"]))
    m = sh["meta"]
    P = len(passes)
    N = len(sh["anc_flat"])
    check("anchor arrays (N, P, 4), (N, P, C), (N, P)", sh["anc_box"].shape == (N, P, 4) and
          sh["anc_cls"].shape == (N, P, 3) and sh["anc_obj"].shape == (N, P) and sh["anc_mask"].shape == (N, P)
          and sh["anc_cls"].dtype == np.float16 and sh["anc_box"].dtype == np.float32 and N > 0)
    check("anchor_passes equals schema.canonical_passes", m["anchor_passes"] ==
          [[schema.ARMS[a], k] for a, k in passes] and m["anchor_rule"]["kind"] == "yolox")
    check("anchor frames are the decision times", sh["anc_frames"].tolist() == dec.tolist())
    lv = np.searchsorted(m["anchor_grid"]["level_offsets"], sh["anc_flat"], side="right") - 1
    check("anchor levels follow the level offsets", np.array_equal(lv, sh["anc_level"]))
    # replaying the stored (float16) anchors with the host rule gives the stored detections exactly
    ok, n_cmp = True, 0
    for t in dec:
        at = sh["anc_t_idx"] == t
        for pi, (a, k) in enumerate(passes):
            d = synth.yolox_post(sh["anc_box"][at, pi], sh["anc_obj"][at, pi], sh["anc_cls"][at, pi])
            sel = (sh["det_t_idx"] == t) & (sh["det_arm"] == schema.ARMS[a]) & (sh["det_k"] == k)
            ok &= np.array_equal(d["box"], sh["det_box"][sel]) and np.array_equal(d["score"], sh["det_score"][sel])
            ok &= np.array_equal(d["cls"], sh["det_cls"][sel].astype(np.int64))
            n_cmp += 1
    check("replay of the stored anchors reproduces the stored detections", ok, f"{n_cmp} passes")
    # detections are the label boxes moved like the arm's centre
    t = int(dec[3])
    rows = (sh["t_idx"] == t) & (sh["arm"] == 0)
    det = (sh["det_t_idx"] == t) & (sh["det_arm"] == 0)
    cxd = (sh["det_box"][det, 0] + sh["det_box"][det, 2]) / 2
    cxr = sh["box"][rows, 0]
    check("sync detections sit at the rows' predicted centres", all(np.min(np.abs(cxd - x)) < 1e-3 for x in cxr) and
          len(cxr) > 0)


def test_determinism():
    kw = dict(arms=("sync", "lag", "shift", "withheld"), with_dets=True, with_anchors=True, T=40, jitter_px=0.5)
    a = synth.synth_recording("rec0_test_normal", np.random.default_rng(9), **kw)
    b = synth.synth_recording("rec0_test_normal", np.random.default_rng(9), **kw)
    same = set(a) == set(b) and all(same_array(a[k], b[k]) for k in a if k != "meta") and a["meta"] == b["meta"]
    check("same seed gives identical arrays", same)
    c = synth.synth_recording("rec0_test_normal", np.random.default_rng(9), seed_offset=1, **kw)
    labels_same = all(same_array(a[k], c[k]) for k in a if k.startswith("lab_"))
    check("seed_offset keeps the labels and changes the detector noise", labels_same and
          not np.array_equal(a["box"], c["box"]) and np.array_equal(a["t_idx"], c["t_idx"]))
    d = synth.synth_recording("rec0_test_normal", np.random.default_rng(9), **dict(kw, with_dets=False,
                                                                                    with_anchors=False))
    check("rows do not depend on with_dets and with_anchors", np.array_equal(a["box"], d["box"]) and
          "det_frames" not in d and "anc_box" not in d)
    check("unknown parameters raise", _raises(lambda: synth.synth_recording("r", np.random.default_rng(0), lamda=1),
                                              TypeError))


def _raises(fn, exc):
    try:
        fn()
    except exc:
        return True
    except Exception:  # noqa: BLE001
        return False
    return False


def test_births():
    sh = synth.synth_recording("rec0_test_normal", np.random.default_rng(4), birth_frac=1.0, n_obj=8, T=60,
                               give_tracks=True)
    births = [o["birth"] for o in sh["meta"]["synth_truth"]["objects"]]
    first = {}
    for t, tr in zip(sh["lab_t_idx"], sh["lab_track"]):
        first.setdefault(int(tr), int(t))
    check("birth_frac delays the first label of an object", all(first[o] >= births[o] for o in first) and
          max(births) > 5, str(births))


def test_table():
    tab = synth.synth_table(6, 60, 3, arms=("sync", "lag", "shift", "shift_rand", "withheld", "events_withheld"),
                            lam=0.4)
    check("synth_table columns and dtypes", tuple(k for k in tab if not k.startswith("_")) == A.MEASURE_COLUMNS and
          tab["rec"].dtype.kind == "U" and tab["k"].dtype == np.int64 and tab["par"].dtype == np.float64 and
          tab["_mode"] == "step")
    lag = A.select(tab, A.arm_mask(tab, "lag"))
    lam = A.lag_fraction(lag)
    check("synth_table: lag fraction recovers lam", abs(lam - 0.4) < 0.02, f"{lam:.4f}")
    sh_ = A.select(tab, A.arm_mask(tab, "shift"))
    kap, _ = A.kappa(lag, sh_)
    check("synth_table: kappa near 1 when lam_shift = lam", abs(kap - 1) < 0.05, f"{kap:.4f}")
    check("synth_table: attached withheld and events-withheld columns", np.isfinite(tab["par_wh"]).all() and
          np.isfinite(tab["par_ew"]).all() and np.allclose(tab["v_box"], tab["par_wh"] ** 2 - tab["par"] ** 2))
    rnd = A.select(tab, A.arm_mask(tab, "shift_rand"))
    check("synth_table: controls only at the control lags", len(rnd["k"]) > 0 and set(rnd["k"].tolist()) == {2})
    t2 = synth.synth_table(3, 30, 3, arms=("sync", "lag"))
    check("synth_table: absent arms give nan", np.isnan(t2["par_wh"]).all() and np.isnan(t2["v0"]).all() and
          np.isnan(t2["par_ew"]).all() and set(t2["arm"].tolist()) == {schema.ARMS["lag"]})
    tp = synth.synth_table(3, 30, 3, mode="persistent", arms=("sync", "lag", "withheld", "shift"))
    v0_same = True
    for (r, t) in set(zip(tp["rec"], tp["t_idx"])):
        m = (tp["rec"] == r) & (tp["t_idx"] == t)
        v0_same &= np.allclose(tp["v0"][m], tp["v0"][m][0])
    check("persistent table: lag rows only, V0 from stream 0", set(tp["arm"].tolist()) == {schema.ARMS["lag"]} and
          v0_same and np.isfinite(tp["v_box"]).all())
    tj = synth.synth_table(4, 40, 2, jitter_px=1.0)
    k1 = tj["k"] == 1
    check("synth_table: estimator weights of regular labels", np.allclose(
        (tj["a"] + tj["b"] - 2 * tj["c"])[k1], 0.10) and np.allclose((tj["a"] + tj["b"] - 2 * tj["c"])[tj["k"] == 2],
                                                                      0.25))


def main(tmp):
    os.makedirs(tmp, exist_ok=True)
    os.environ["P11_LOCAL_TEST"] = "1"
    test_modes(tmp)
    test_dets_and_anchors()
    test_determinism()
    test_births()
    test_table()
    print("SELFTEST synth", "FAILED: " + ", ".join(FAILS) if FAILS else "ALL PASSED")
    return 1 if FAILS else 0


if __name__ == "__main__":
    os.environ.setdefault("P11_LOCAL_TEST", "1")
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "."))
