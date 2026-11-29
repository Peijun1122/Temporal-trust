"""Self-test of the host-independent library on synthetic data (numpy only; no detector, no torch).

Run: P11_LOCAL_TEST=1 python tests/selftest_p11.py <tmpdir>
A synthetic 'detector' places boxes at c(t) - lam * d for the stale frame and at c(t) - lam_s * d for the shifted frame,
so the expected lag fraction is lam, the inherited latency lam * k * 40 ms, and kappa (lam / lam_s)^2 up to noise.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from p11 import analysis as A, assoc, candidates, frames, plan, report, schema, stats  # noqa: E402
from p11 import jitter as JIT  # noqa: E402

FAILS = []


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  ({info})" if info else ""))
    if not cond:
        FAILS.append(name)


def synth_recording(rec, rng, lam=0.4, lam_s=0.4, n_obj=6, T=75, interval=40_000, noise=0.3, hw=(260, 346)):
    H, W = hw
    t_us = np.arange(T) * interval
    starts = np.stack([rng.uniform(60, W - 60, n_obj), rng.uniform(60, H - 60, n_obj)], 1)
    vel = rng.normal(0, 1.5, (n_obj, 2))  # px per frame
    size = rng.uniform(20, 50, n_obj)
    boxes, cls, trk = [], [], []
    for i in range(T):
        c = starts + vel * i
        b = np.concatenate([c - size[:, None] / 2, c + size[:, None] / 2], 1)
        ok = (b[:, 0] > 2) & (b[:, 1] > 2) & (b[:, 2] < W - 2) & (b[:, 3] < H - 2)
        boxes.append(b[ok])
        cls.append(np.arange(n_obj)[ok] % 3)
        trk.append(np.arange(n_obj)[ok])
    labels = schema.make_labels(t_us, boxes, cls, None, frame_us=t_us)  # no track ids: association must recover
    true_track = np.concatenate(trk)
    w = schema.ShardWriter("synth", rec, num_classes=3, meta=dict(img_hw=list(hw), frame_interval_us=interval))
    tindex = plan.TrackIndex(labels["t_idx"], true_track, labels["box"])
    for i, f in plan.decision_times(t_us, t_us, kmax=4, skip_first_us=200_000):
        rows = np.nonzero(labels["t_idx"] == i)[0]
        b_now = labels["box"][rows]
        vs, _ = plan.build_variants(rec, i, f, t_us, t_us, labels["row"][rows], b_now, true_track[rows], tindex, hw,
                                    dict(arms=("sync", "lag", "shift", "shift_rand"), control_ks=(2,)))
        for v in vs:
            for r in v["rows"]:
                li = rows[r]
                gt = labels["box"][li]
                c = np.array([(gt[0] + gt[2]) / 2, (gt[1] + gt[3]) / 2])
                k = v["k"]
                if v["arm"] == "sync":
                    cp = c + rng.normal(0, noise, 2)
                else:
                    ob = tindex.box(i - k, true_track[li])
                    co = np.array([(ob[0] + ob[2]) / 2, (ob[1] + ob[3]) / 2])
                    d = c - co
                    if v["arm"] == "lag":
                        cp = c - lam * d + rng.normal(0, noise, 2)
                    elif v["arm"] == "shift":
                        cp = c - lam_s * d + rng.normal(0, noise, 2)
                    else:  # shift_rand: same magnitude, random direction
                        u = np.asarray(v["shift"])
                        cp = c + lam_s * u + rng.normal(0, noise, 2)
                wv, hv = gt[2] - gt[0], gt[3] - gt[1]
                p = np.array([0.1, 0.1, 0.1])
                p[labels["cls"][li]] = 0.8 if v["arm"] == "sync" else 0.78
                w.add(p, t_idx=i, t_us=t_us[i], obj=labels["row"][li], arm=schema.ARMS[v["arm"]], k=k,
                      frame_us=t_us[v["frame_index"]], ref_us=t_us[f - k] if k > 0 else -1,
                      shift=v["shift"], cand=0, cand_level=0, box=[cp[0], cp[1], wv, hv],
                      objness=0.9, gR=np.nan)
    return w.arrays(labels), labels, true_track


def jitter_kappa(rng, jitter=0.7, lam=0.4, n_rec=6, T=60, interval=40_000, hw=(260, 346)):
    """kappa for a detector that responds to the true displacement in the lag arm and to the applied translation in
    the shift arm by the same fraction lam, with Gaussian label jitter (px per axis).

    Returns (kappa, f, n): kappa on the moving rows (rho >= 0.10) common to the lag and shift arms, the label-only
    jitter factor f (p11.jitter.kappa_factor with the columns a, b, c of analysis.measure) over the same rows, and
    the number of common rows. For this shift-equivalent detector kappa / f is 1 up to Monte Carlo error and the
    small effects the factor leaves out: selection of rows on the measured displacement (min_disp_px, rho >= 0.10)
    and rounding of the applied translation to whole pixels (quant_px)."""
    H, W = hw
    tabs = []
    for r in range(n_rec):
        n_obj = 6
        t_us = np.arange(T) * interval
        starts = np.stack([rng.uniform(80, W - 80, n_obj), rng.uniform(70, H - 70, n_obj)], 1)
        vel = rng.normal(0, 2.0, (n_obj, 2))
        size = rng.uniform(20, 40, n_obj)
        true_c, boxes, cls, trk = [], [], [], []
        for i in range(T):
            c = starts + vel * i
            noisy = c + rng.normal(0, jitter, c.shape)
            b = np.concatenate([noisy - size[:, None] / 2, noisy + size[:, None] / 2], 1)
            true_c.append(c)
            boxes.append(b)
            cls.append(np.arange(n_obj) % 3)
            trk.append(np.arange(n_obj))
        labels = schema.make_labels(t_us, boxes, cls, trk, frame_us=t_us)
        w = schema.ShardWriter("jit", f"j{r}", num_classes=3, meta=dict(img_hw=list(hw), frame_interval_us=interval))
        tindex = plan.TrackIndex(labels["t_idx"], labels["track"], labels["box"])
        for i, f in plan.decision_times(t_us, t_us, kmax=4, skip_first_us=200_000):
            rows = np.nonzero(labels["t_idx"] == i)[0]
            vs, _ = plan.build_variants(f"j{r}", i, f, t_us, t_us, labels["row"][rows], labels["box"][rows],
                                        labels["track"][rows], tindex, hw, dict(arms=("sync", "lag", "shift")))
            for v in vs:
                for q in v["rows"]:
                    li = rows[q]
                    o = int(labels["track"][li])
                    c_true = true_c[i][o]
                    if v["arm"] == "sync":
                        cp = c_true
                    elif v["arm"] == "lag":
                        cp = c_true - lam * (true_c[i][o] - true_c[i - v["k"]][o])
                    else:  # the detector follows the translation it is shown
                        cp = c_true + lam * np.asarray(v["shift"], float)
                    p = np.array([0.1, 0.1, 0.1])
                    p[int(labels["cls"][li])] = 0.8
                    w.add(p, t_idx=i, t_us=t_us[i], obj=labels["row"][li], arm=schema.ARMS[v["arm"]], k=v["k"],
                          frame_us=t_us[v["frame_index"]], ref_us=t_us[f - v["k"]] if v["k"] > 0 else -1,
                          shift=v["shift"], cand=0, cand_level=0, box=[cp[0], cp[1], size[o], size[o]],
                          objness=0.9, gR=np.nan)
        arrs = w.arrays(labels)
        arrs["meta"] = np.asarray(str(arrs["meta"]))
        sh = {k: v for k, v in arrs.items()}
        import json as _json
        sh["meta"] = _json.loads(str(arrs["meta"]))
        tabs.append(A.measure(sh))
    tab = A.concat(tabs)
    m = tab["rho"] >= 0.10
    tab = A.select(tab, m)
    lag, shf = A.select(tab, A.arm_mask(tab, "lag")), A.select(tab, A.arm_mask(tab, "shift"))
    kap, n = A.kappa(lag, shf)
    il, _, _ = A.kappa_pairs(lag, shf)
    f = JIT.kappa_factor(lag["d"][il], lag["a"][il], lag["b"][il], lag["c"][il], jitter)
    return kap, f, n


def main(tmp):
    os.makedirs(tmp, exist_ok=True)
    rng = np.random.default_rng(0)
    # frames.translate
    img = np.arange(20, dtype=np.float32).reshape(4, 5)
    out, applied = frames.translate(img, 2, 1)
    check("translate moves content", out[1, 2] == img[0, 0] and out[3, 4] == img[2, 2], str(applied))
    out2, _ = frames.translate(img, -1, 0, scale=(2.0, 2.0))
    check("translate scales shift", out2[0, 0] == img[0, 2])
    # candidates
    cells, prim = candidates.yolox_cells([10, 10, 30, 30], [(33, 44), (17, 22), (9, 11)])
    check("yolox cells", cells[0][1:3] == (2, 2) and cells[1][1:3] == (1, 1) and prim == 0, str(cells))
    anchors = np.array([[0, 0, 10, 10], [8, 8, 32, 32], [50, 50, 60, 60]], float)
    i, iou = candidates.retinanet_anchor([10, 10, 30, 30], anchors)
    check("retinanet anchor", i == 1 and iou > 0.6, f"{i} {iou:.2f}")
    # synthetic shards and association
    shards, recs = [], []
    for r in range(6):
        arrs, labels, true_track = synth_recording(f"rec{r}", rng)
        p = os.path.join(tmp, f"rec{r}.npz")
        if os.path.exists(p):
            os.remove(p)
        np.savez_compressed(p, **arrs)
        shards.append(schema.load_shard(p))
        recs.append(f"rec{r}")
        if r == 0:
            v = assoc.validate(labels["us"], labels["t_idx"], labels["box"], labels["cls"], true_track)
            wrong = sum(b["wrong"] for b in v["bins"].values())
            links = sum(b["links"] for b in v["bins"].values())
            check("association switch rate", links > 0 and wrong / links < 0.02, f"{wrong}/{links}")
    tab = A.concat([A.measure(s) for s in shards])
    lag = A.select(tab, A.arm_mask(tab, "lag"))
    lam = A.lag_fraction(lag)
    check("lag fraction recovers 0.4", abs(lam - 0.4) < 0.03, f"{lam:.3f}")
    k1 = A.select(lag, lag["k"] == 1)
    lat = A.inherited_latency_ms(A.select(k1, k1["rho"] > 0.02))
    check("inherited latency near 16 ms at k=1", abs(lat - 16.0) < 2.5, f"{lat:.2f}")
    sh = A.select(tab, A.arm_mask(tab, "shift"))
    kap, n = A.kappa(lag, sh)
    check("kappa near 1 when lam == lam_s", abs(kap - 1) < 0.1, f"{kap:.3f} n={n}")
    reg = dict(fast_rho_per_interval=0.03, small_size_px=24, min_rho=0.02, smallest_latency_ms=10,
               identity_ce_max=0.05, kappa_margin=(0.8, 1.25))
    pl = stats.resample_plan(recs, B=200)
    gu = report.gate_u_cell(tab, reg, pl)
    check("gate U TOST passes on equal costs", gu.get("tost") is True, str(gu.get("kappa")))
    ga = report.gate_a(tab, reg, pl)
    check("gate A computes", "latency_ms" in ga, str(ga.get("latency_ms")))
    ctl = report.controls_cell(tab, reg, pl)
    check("random-direction control has low bias fraction", ctl.get("shift_rand", {}).get("arm_bias_fraction", 1) < 0.5,
          str(ctl.get("shift_rand", {}).get("arm_bias_fraction")))
    # kappa away from 1 when the shifted frame moves the box less
    shards2 = []
    for r in range(4):
        arrs, _, _ = synth_recording(f"q{r}", rng, lam=0.4, lam_s=0.2)
        p = os.path.join(tmp, f"q{r}.npz")
        if os.path.exists(p):
            os.remove(p)
        np.savez_compressed(p, **arrs)
        shards2.append(schema.load_shard(p))
    tab2 = A.concat([A.measure(s) for s in shards2])
    k2, _ = A.kappa(A.select(tab2, A.arm_mask(tab2, "lag")), A.select(tab2, A.arm_mask(tab2, "shift")))
    check("kappa near 4 when lam = 2 lam_s", abs(k2 - 4) < 0.6, f"{k2:.3f}")
    re = stats.random_effects(np.log([1.0, 1.05, 0.97]), [0.05, 0.06, 0.05])
    check("random effects", re["k"] == 3 and abs(re["mu"]) < 0.05, str(re))
    check("prediction interval uses t on k - 2 df", abs(re["q"] - 12.706) < 0.01, str(re.get("q")))
    # kappa in a bootstrap replicate: a recording drawn twice carries weight 2 (copies paired, not merged)
    lag_t, sh_t = A.select(tab, A.arm_mask(tab, "lag")), A.select(tab, A.arm_mask(tab, "shift"))
    sample = np.array(["rec0", "rec0", "rec1"])
    rl, rs = A.select(lag_t, stats._rows_for(lag_t["rec"], sample)), A.select(sh_t, stats._rows_for(sh_t["rec"], sample))
    kb, _ = A.kappa(rl, rs)

    def csum(t, rec):
        m = t["rec"] == rec
        return float((t["par"][m] ** 2 - t["par_sync"][m] ** 2).sum())

    def common(a, b, rec):  # the costs of the objects of rec present in both tables
        ka = {(a["t_idx"][i], a["obj"][i], a["k"][i]) for i in range(len(a["k"])) if a["rec"][i] == rec}
        kb_ = {(b["t_idx"][i], b["obj"][i], b["k"][i]) for i in range(len(b["k"])) if b["rec"][i] == rec}
        keep = ka & kb_
        sel = lambda t: A.select(t, np.array([t["rec"][i] == rec and (t["t_idx"][i], t["obj"][i], t["k"][i]) in keep
                                              for i in range(len(t["k"]))], bool))
        return sel(a), sel(b)
    a0, b0 = common(lag_t, sh_t, "rec0")
    a1, b1 = common(lag_t, sh_t, "rec1")
    want = (2 * csum(a0, "rec0") + csum(a1, "rec1")) / (2 * csum(b0, "rec0") + csum(b1, "rec1"))
    check("kappa weights a twice-drawn recording twice", abs(kb - want) < 1e-9, f"{kb:.6f} vs {want:.6f}")
    # label jitter: for a shift-equivalent detector, kappa divided by the label-only jitter factor f is 1 (E16 (3));
    # 24 recordings of 100 label times per jitter level keep the Monte Carlo error near 0.002 (fixed seeds)
    for jit_px, seed in ((0.7, 20261124), (1.5, 20261125)):
        kj, fj, nj = jitter_kappa(np.random.default_rng(seed), jitter=jit_px, n_rec=24, T=100)
        check(f"kappa / f within 0.02 of 1 with label jitter {jit_px} px", abs(kj / fj - 1) <= 0.02,
              f"kappa {kj:.4f} f {fj:.4f} ratio {kj / fj:.4f} n={nj}")
    # the sum bootstrap equals resampling the rows (same plan, same replicates)
    pl2 = stats.resample_plan(recs, B=60)
    lag_all = A.select(tab, A.arm_mask(tab, "lag"))
    b_rows = stats.bootstrap((lag_all,), A.lag_fraction, pl2)
    s_ = lag_all["par"] - lag_all["par_sync"]
    b_sums = stats.sum_bootstrap(stats.rec_sums(lag_all["rec"], pl2[0], sd=s_ * lag_all["d"], dd=lag_all["d"] ** 2),
                                 lambda m: -m["sd"] / m["dd"], pl2)
    check("sum bootstrap equals row resampling", all(abs(b_rows[q] - b_sums[q]) < 1e-9 for q in ("est", "lo", "hi", "se")),
          f"{b_rows['lo']:.6f}/{b_sums['lo']:.6f}")
    kr = stats.bootstrap((lag_t, sh_t), lambda a, b: A.kappa(a, b)[0], pl2, level=0.90)
    ku, _, _ = report._kappa_boot(lag_t, sh_t, pl2)
    check("kappa sum bootstrap equals row resampling", abs(kr["lo"] - ku["lo"]) < 1e-9 and abs(kr["hi"] - ku["hi"]) < 1e-9,
          f"{kr['lo']:.6f}/{ku['lo']:.6f}")
    pm = report.protocol_measures(tab, reg, pl2)
    check("protocol measures relative to lag 1 compute", any(k.startswith("k2_") for k in pm), str(list(pm)[:3]))
    con = report.contrast(tab, tab, reg, None, 1, "sync", 60, 1)
    check("contrast of a cell with itself is zero", abs(con["difference_a_minus_b"]["est"]) < 1e-12,
          str(con["difference_a_minus_b"]["est"]))
    # deterministic matcher agrees with exhaustive search
    from itertools import permutations
    ok = True
    for _ in range(50):
        c = rng.random((4, 5))
        r, kk = assoc._lsa(c)
        best = min(sum(c[i, p[i]] for i in range(4)) for p in permutations(range(5), 4))
        ok &= abs(c[r, kk].sum() - best) < 1e-12
    check("assignment is optimal", ok)
    # COCO-style AP: perfect detections give 1, boxes shifted by half their size give AP50 0 at IoU 0.5 for 1-D shift 0.5
    from p11 import apeval
    g = {0: (np.array([[10, 10, 30, 30], [50, 50, 90, 70]], float), np.array([0, 1])),
         1: (np.array([[5, 5, 25, 45]], float), np.array([0]))}
    d = dict(img=np.array([0, 0, 1]), box=np.array([[10, 10, 30, 30], [50, 50, 90, 70], [5, 5, 25, 45]], float),
             score=np.array([0.9, 0.8, 0.7]), cls=np.array([0, 1, 0]))
    r = apeval.coco_ap(g, d, 2)
    check("AP of perfect detections is 1", abs(r["mAP"] - 1) < 1e-9, str(r))
    d2 = dict(d, box=d["box"] + np.array([[10, 0, 10, 0], [20, 0, 20, 0], [10, 0, 10, 0]], float))
    r2 = apeval.coco_ap(g, d2, 2)
    check("AP drops for shifted boxes", r2["mAP"] < 0.5 and r2["AP50"] < 1.0, str(r2))
    print("SELFTEST p11", "FAILED: " + ", ".join(FAILS) if FAILS else "ALL PASSED")
    return 1 if FAILS else 0


if __name__ == "__main__":
    os.environ.setdefault("P11_LOCAL_TEST", "1")
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "."))
