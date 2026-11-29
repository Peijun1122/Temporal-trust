"""Self-test of the event-estimated displacement (WP07, p11/motion.py).

Checks (WP07 specification): unbiased d_hat with an error variance of about 2 sigma^2 per axis at every age; fallback
counts for deleted and low-score detections; class-agnostic linking; no link without a withheld detection at IoU 0.5;
noise floor and corrected rho from training recordings only; Spearman 1 for a monotone relation; an end-to-end run on
tests.synth shards.

Run: P11_LOCAL_TEST=1 python tests/selftest_motion.py <tmpdir>   (numpy only; no detector, no torch)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from p11 import motion, schema  # noqa: E402
from p11 import analysis as A  # noqa: E402

FAILS = []
INTERVAL = 40_000


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  ({info})" if info else ""))
    if not cond:
        FAILS.append(name)


def make_shard(rec, rng, n_obj=12, T=110, noise=1.0, C=3, kmax=4, drop=(), low=(), far=(), cls_rng=None):
    """One recording of constant-velocity objects on separate horizontal lanes. Labels are the true boxes (track ids
    given); the withheld pass stores, at every frame, each object's true box shifted by N(0, noise^2) per axis with a
    random class (score 0.9); withheld rows (candidates) exist at frames >= kmax with the detection's box.
    drop: {(obj, frame)} detections left out; low: {(obj, frame)} detections with score 0.2; far: {(obj, frame)}
    withheld rows whose box lies where no detection is. Returns (shard dict, true centres (T, n, 2))."""
    H, W = 40 * n_obj + 40, 1200
    sizes = rng.uniform(26.0, 32.0, n_obj)
    speed = rng.uniform(1.0, 6.0, n_obj) * rng.choice([-1.0, 1.0], n_obj)
    vy = rng.uniform(-0.05, 0.05, n_obj)
    x0 = np.where(speed > 0, 40.0, W - 80.0)
    y0 = 40.0 + 40.0 * np.arange(n_obj)
    t_us = np.arange(T, dtype=np.int64) * INTERVAL
    ctr = np.stack([x0[None, :] + speed[None, :] * np.arange(T)[:, None],
                    y0[None, :] + vy[None, :] * np.arange(T)[:, None]], -1)
    boxes, cls_l, trk = [], [], []
    for i in range(T):
        b = np.concatenate([ctr[i] - sizes[:, None] / 2, ctr[i] + sizes[:, None] / 2], 1)
        boxes.append(b)
        cls_l.append(np.arange(n_obj) % C)
        trk.append(np.arange(n_obj))
    labels = schema.make_labels(t_us, boxes, cls_l, trk, frame_us=t_us)
    labels["frame_idx"] = np.arange(T, dtype=np.int32)
    labels["eval"] = np.ones(len(labels["t_idx"]), np.int8)
    labels["decision"] = np.ones(T, np.int8)
    meta = dict(host="synth", dataset="synth", img_hw=[H, W], frame_interval_us=INTERVAL, mode="step",
                plan={"ks": list(range(1, kmax + 1))})
    w = schema.ShardWriter("motion_test", rec, num_classes=C, meta=meta)
    crng = cls_rng if cls_rng is not None else rng
    for i in range(T):
        e = rng.normal(0.0, noise, (n_obj, 2))
        c = ctr[i] + e
        db = np.concatenate([c - sizes[:, None] / 2, c + sizes[:, None] / 2], 1)
        sc = np.full(n_obj, 0.9)
        keep = np.ones(n_obj, bool)
        for o in range(n_obj):
            if (o, i) in drop:
                keep[o] = False
            if (o, i) in low:
                sc[o] = 0.2
        dc = crng.integers(0, C, n_obj)
        w.add_dets(i, db[keep], sc[keep], dc[keep], arm="withheld", k=0)
        if i >= kmax:
            for o in range(n_obj):
                bx = [float(c[o, 0]), float(c[o, 1]), float(sizes[o]), float(sizes[o])]
                if (o, i) in far:
                    bx = [5.0, 5.0, 6.0, 6.0]
                w.add(np.full(C, 1.0 / C), t_idx=i, t_us=int(t_us[i]), obj=o, arm=schema.ARMS["withheld"], k=0,
                      frame_us=-1, ref_us=-1, shift=(0.0, 0.0), cand=o, cand_level=0, box=bx, objness=0.5,
                      gR=float("nan"))
    arrs = w.arrays(labels)
    sh = {k: v for k, v in arrs.items() if k != "meta"}
    import json
    sh["meta"] = json.loads(str(arrs["meta"]))
    return sh, ctr


def test_unbiased():
    errs = {k: [] for k in (1, 2, 3, 4)}
    linked = {k: [0, 0] for k in (1, 2, 3, 4)}
    for r in range(12):
        sh, ctr = make_shard("rec{}".format(r), np.random.default_rng([7, r]))
        est = motion.estimate(sh)
        c = est["cand"]
        for k in (1, 2, 3, 4):
            m = c["k"] == k
            linked[k][0] += int(c["linked"][m].sum())
            linked[k][1] += int(m.sum())
            t = c["t_idx"][m]
            o = c["obj"][m]
            d_true = ctr[t, o] - ctr[t - k, o]
            e = np.stack([c["dx_hat"][m], c["dy_hat"][m]], 1) - d_true
            errs[k].append(e[c["linked"][m]])
    for k in (1, 2, 3, 4):
        e = np.concatenate(errs[k])
        mean = e.mean(0)
        var = e.var(0)
        check("k={}: {} candidates, all linked".format(k, len(e)), linked[k][0] == linked[k][1] and len(e) >= 5000,
              "{}/{}".format(*linked[k]))
        check("k={}: mean of d_hat - d_true within 0.05 px".format(k), bool(np.all(np.abs(mean) < 0.05)),
              "mean {}".format(np.round(mean, 4)))
        check("k={}: per-axis error variance about 2 sigma^2 (no growth with k)".format(k),
              bool(np.all(np.abs(var / 2.0 - 1.0) < 0.1)), "var {}".format(np.round(var, 3)))


def test_fallback():
    rng = np.random.default_rng(11)
    S1 = {(0, 3), (1, 3), (2, 3)}           # earlier detection deleted: one fallback per lag (frames 3 + k)
    S2 = {(3, 2), (4, 2)}                   # score 0.2 at frame 2: one fallback per lag >= 2 (frames 2 + k >= 4)
    sh, _ = make_shard("recF", rng, drop=S1, low=S2)
    est = motion.estimate(sh)
    lg = est["log"]
    want = {1: 3, 2: 5, 3: 5, 4: 5}
    got = {k: lg["fallback_k{}".format(k)] for k in (1, 2, 3, 4)}
    check("fallback_k equals the deleted and low-score subsets", got == want, "got {} want {}".format(got, want))
    check("linked + fallback = candidates at every lag",
          all(lg["linked_k{}".format(k)] + lg["fallback_k{}".format(k)] == lg["candidates_k{}".format(k)]
              for k in (1, 2, 3, 4)))
    c = est["cand"]
    bad = (~c["linked"]) & np.isfinite(c["rho_hat"])
    check("unlinked candidates carry no rho_hat", not bad.any())
    sh0, _ = make_shard("recF", np.random.default_rng(11))
    lg0 = motion.estimate(sh0)["log"]
    check("without deletions nothing falls back", all(lg0["fallback_k{}".format(k)] == 0 for k in (1, 2, 3, 4)))
    # stride: decision times every second frame; the earlier frame at odd lags is not a decision time
    keep_t = np.arange(0, len(sh0["lab_us"]), 2)
    sh2 = dict(sh0)
    m = np.isin(sh0["det_t_idx"], keep_t)
    for key in ("det_t_idx", "det_box", "det_score", "det_cls", "det_arm", "det_k"):
        sh2[key] = sh0[key][m]
    fr = sh0["det_frames"]
    sh2["det_frames"] = fr[np.isin(fr[:, 0], keep_t)]
    rm = np.isin(sh0["t_idx"], keep_t)
    for key in ("t_idx", "t_us", "obj", "arm", "k", "frame_us", "ref_us", "shift", "cand", "cand_level", "box",
                "objness", "gR", "ev_support", "cls_scores"):
        sh2[key] = sh0[key][rm]
    lg2 = motion.estimate(sh2)["log"]
    check("stride 2: odd lags fall back, even lags link",
          lg2["fallback_k1"] == lg2["candidates_k1"] and lg2["fallback_k3"] == lg2["candidates_k3"]
          and lg2["fallback_k2"] == 0 and lg2["fallback_k4"] == 0, str({k: v for k, v in lg2.items()
                                                                         if k.startswith("fallback")}))


def test_class_agnostic():
    sh_a, _ = make_shard("recC", np.random.default_rng(5), cls_rng=np.random.default_rng(100))
    sh_b, _ = make_shard("recC", np.random.default_rng(5), cls_rng=np.random.default_rng(200))
    check("the two shards differ in detection classes only",
          not np.array_equal(sh_a["det_cls"], sh_b["det_cls"]) and np.array_equal(sh_a["det_box"], sh_b["det_box"]))
    ea, eb = motion.estimate(sh_a), motion.estimate(sh_b)
    check("class-agnostic linking: tracks unchanged by the classes", np.array_equal(ea["det"]["track"],
                                                                                   eb["det"]["track"]))
    same = all(np.array_equal(ea["cand"][c], eb["cand"][c], equal_nan=(ea["cand"][c].dtype.kind == "f"))
               for c in ("linked", "dx_hat", "dy_hat", "rho_hat", "det_t", "det_old"))
    check("class-agnostic linking: candidate estimates unchanged", same)


def test_no_overlap():
    sh, _ = make_shard("recN", np.random.default_rng(3), far={(5, 20)})
    est = motion.estimate(sh)
    c = est["cand"]
    m = (c["t_idx"] == 20) & (c["obj"] == 5)
    check("a withheld box without a detection at IoU 0.5 is not linked at any lag",
          m.sum() == 4 and not c["linked"][m].any() and np.all(c["det_t"][m] == -1) and np.all(np.isnan(c["s_hat"][m])))
    check("the log counts it once in no_det_t", est["log"]["no_det_t"] == 1)


def test_floor():
    cand = {"rec": np.array(["A", "A", "A", "A", "B", "A"]), "t_idx": np.array([1, 2, 3, 4, 5, 6]),
            "obj": np.zeros(6, np.int64), "k": np.ones(6, np.int64),
            "linked": np.array([True, True, True, True, True, False]),
            "rho_hat": np.array([0.1, 0.3, 0.2, 0.6, 0.9, np.nan]),
            "s_hat": np.array([10.0, 12.0, 50.0, 10.0, 30.0, 10.0])}
    geo = {"rec": np.array(["A", "A", "A", "A", "B", "A"]), "t_idx": np.array([1, 2, 3, 4, 5, 6]),
           "row": np.zeros(6, np.int64), "k": np.ones(6, np.int64),
           "rho": np.array([0.01, 0.04, 0.02, 0.5, 0.01, 0.01]), "has_disp": np.ones(6, bool)}
    edges = [20.0, 40.0]
    fl = motion.noise_floor(cand, geo, edges, ["A"], rho_max=0.05)
    want = {0: 0.05, 1: 0.05, 2: 0.04}
    check("noise floor per size bin from training rows below rho 0.05; empty bin takes the nearest (smaller)",
          set(fl) == {0, 1, 2} and all(abs(fl[b] - want[b]) < 1e-12 for b in want), str(fl))
    flb = motion.noise_floor(cand, geo, edges, ["B"], rho_max=0.05)
    check("floors use the training recordings only", all(abs(flb[b] - 0.81) < 1e-12 for b in (0, 1, 2)), str(flb))
    fl0 = motion.noise_floor(cand, geo, edges, ["C"], rho_max=0.05)
    check("no qualifying row: floor 0 everywhere", all(v == 0.0 for v in fl0.values()))
    cr = motion.corrected_rho([0.3, 0.1, np.nan, 0.3], [10.0, 50.0, 10.0, np.nan], fl, edges)
    check("corrected_rho = sqrt(max(rho_hat^2 - floor, 0)), nan stays nan",
          abs(cr[0] - np.sqrt(0.09 - 0.05)) < 1e-12 and cr[1] == 0.0 and np.isnan(cr[2]) and np.isnan(cr[3]),
          str(cr))


def test_diagnostics():
    rng = np.random.default_rng(9)
    n = 400
    rho = rng.uniform(0.05, 1.0, n)
    s = rng.uniform(20, 60, n)
    ang = rng.uniform(0, 2 * np.pi, n)
    d = rho * s
    linked = np.ones(n, bool)
    linked[:40] = False
    rh = np.where(linked, rho ** 2 + 0.1, np.nan)
    dxh = np.where(linked, d * np.cos(ang), np.nan)
    dyh = np.where(linked, d * np.sin(ang), np.nan)
    cand = {"rec": np.array(["R"] * n), "t_idx": np.arange(n), "obj": np.zeros(n, np.int64),
            "k": np.ones(n, np.int64), "linked": linked, "rho_hat": rh, "dx_hat": dxh, "dy_hat": dyh,
            "s_hat": s}
    geo = {"rec": np.array(["R"] * n), "t_idx": np.arange(n), "row": np.zeros(n, np.int64), "k": np.ones(n, np.int64),
           "rho": rho, "s": s, "speed": d / 40.0, "dx": d * np.cos(ang), "dy": d * np.sin(ang), "d": d,
           "has_disp": np.ones(n, bool)}
    dg = motion.diagnostics(cand, geo, speed_edges=[0.2, 0.5], size_edges=[30.0, 45.0])
    check("Spearman 1 for a monotone relation", abs(dg["spearman"] - 1.0) < 1e-12, "{:.6f}".format(dg["spearman"]))
    tot = sum(v["n"] for v in dg["link_rate_by_speed"].values())
    nl = sum(v["linked"] for v in dg["link_rate_by_speed"].values())
    check("link rate counts every candidate with geometry", tot == n and nl == n - 40, "{} {}".format(tot, nl))
    check("exact directions: zero angle error and zero RMS error",
          abs(dg["angle_err_deg"]["k"]["1"]["median"]) < 1e-5 and dg["rms_rel_err"]["all"] < 1e-12)
    check("Spearman with ties uses average ranks", abs(motion.spearman([1, 2, 2, 3], [1, 2, 2, 3]) - 1.0) < 1e-12
          and abs(motion.spearman([1, 2, 3, 4], [4, 3, 2, 1]) + 1.0) < 1e-12)


def test_synth_end_to_end():
    from tests import synth
    shards = synth.synth_cell("m_synth", 2, 13, arms=("sync", "lag", "withheld"), ks=(1, 2), with_dets=True,
                              sigma_e=0.5, n_obj=4, T=40)
    ests = [motion.estimate(sh) for sh in shards]
    tot = motion.concat(ests)
    n_wh = sum(int(((sh["arm"] == schema.ARMS["withheld"]) & (sh["k"] == 0)).sum()) for sh in shards)
    check("synth shards: one candidate per withheld row and lag", len(tot["cand"]["k"]) == 2 * n_wh,
          "{} vs {}".format(len(tot["cand"]["k"]), 2 * n_wh))
    rate = float(tot["cand"]["linked"].mean()) if len(tot["cand"]["k"]) else 0.0
    check("synth shards: most candidates link", rate > 0.8, "rate {:.3f}".format(rate))
    geo = A.concat([A.label_geometry(sh, ks=(1, 2)) for sh in shards])
    dg = motion.diagnostics(tot["cand"], geo, [0.02, 0.05], [30.0, 40.0])
    check("synth shards: rho_hat follows label rho (Spearman > 0.5)", dg["spearman"] > 0.5,
          "{:.3f}".format(dg["spearman"]))
    check("concat sums the log", tot["log"]["candidates_k1"] == sum(e["log"]["candidates_k1"] for e in ests))


def main(tmp):
    os.makedirs(tmp, exist_ok=True)
    test_unbiased()
    test_fallback()
    test_class_agnostic()
    test_no_overlap()
    test_floor()
    test_diagnostics()
    test_synth_end_to_end()
    print("SELFTEST motion", "FAILED: " + ", ".join(FAILS) if FAILS else "ALL PASSED")
    return 1 if FAILS else 0


if __name__ == "__main__":
    os.environ.setdefault("P11_LOCAL_TEST", "1")
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "."))
