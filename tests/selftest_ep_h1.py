"""Self-test of p11.ep_h1 (WP10, PE7: bias and not noise).

Run: P11_LOCAL_TEST=1 python tests/selftest_ep_h1.py <tmpdir>   (numpy only; no detector, no torch)

Shards go through p11.schema and p11.plan and are measured by p11.analysis.measure, so the label-noise weights a, b, c
come from the registered centre estimators. Pure translation uses a local builder in which the stale box is the
synchronous box moved back by lam times the true displacement (the same detector noise in both passes), which isolates
the label-noise correction; jumps, scatter and the random-direction control use tests.synth.
"""
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from p11 import analysis as A, ep_h1, plan, schema  # noqa: E402
from tests import synth  # noqa: E402

FAILS = []


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  ({info})" if info else ""))
    if not cond:
        FAILS.append(name)


REG = dict(min_rho=0.10, spread_ratio_max=1.10, bias_share_min=0.8, min_objects=20,
           lambda_bin_edges={"pku": [0.4, 0.8, 1.4]}, sigma_j={"pku": 1.0},
           strata={"pku": dict(fast_rho_per_interval=0.25, small_size_px=24)})


def translation_shards(seed, jitter, lam=0.4, noise=1.0, n_rec=12, n_obj=8, T=40, interval=40_000, hw=(800, 1000),
                       lam_ctrl=0.4, with_ctrl=True):
    """Objects at constant velocity (rho per interval 0.2 to 0.5, sizes 12 to 30 px), labels with Gaussian jitter
    (px per axis), given tracks. Detector: sync c + e, lag k c + e - lam (c(t) - c(t - k)) with the same e,
    shift_rand c + e + lam_ctrl q (q the planner's random translation)."""
    rng = np.random.default_rng(seed)
    H, W = hw
    out = []
    for r in range(n_rec):
        rec = "trans{}_test_normal".format(r)
        t_us = np.arange(T, dtype=np.int64) * interval
        size = rng.uniform(12, 30, n_obj)
        rel = rng.uniform(0.2, 0.5, n_obj)
        ang = rng.uniform(0, 2 * np.pi, n_obj)
        vel = (rel * size)[:, None] * np.stack([np.cos(ang), np.sin(ang)], 1)
        mid = np.array([W / 2.0, H / 2.0]) + rng.uniform(-40, 40, (n_obj, 2))
        starts = mid - vel * (T / 2.0)
        true_c = starts[None] + vel[None] * np.arange(T, dtype=float)[:, None, None]
        boxes, cls, trk = [], [], []
        for i in range(T):
            c = true_c[i] + rng.normal(0, jitter, (n_obj, 2))
            boxes.append(np.concatenate([c - size[:, None] / 2, c + size[:, None] / 2], 1))
            cls.append(np.arange(n_obj) % 3)
            trk.append(np.arange(n_obj))
        labels = schema.make_labels(t_us, boxes, cls, trk, frame_us=t_us)
        w = schema.ShardWriter("trans", rec, num_classes=3, meta=dict(img_hw=[H, W], frame_interval_us=interval))
        tindex = plan.TrackIndex(labels["t_idx"], labels["track"], labels["box"])
        arms = ("sync", "lag", "shift_rand") if with_ctrl else ("sync", "lag")
        for i, f in plan.decision_times(t_us, t_us, kmax=4, skip_first_us=200_000):
            rows = np.nonzero(labels["t_idx"] == i)[0]
            vs, _ = plan.build_variants(rec, i, f, t_us, t_us, labels["row"][rows], labels["box"][rows],
                                        labels["track"][rows], tindex, (H, W),
                                        dict(arms=arms, control_ks=(2,)))
            e = rng.normal(0, noise, (n_obj, 2))
            for v in vs:
                for q in v["rows"]:
                    li = rows[q]
                    o = int(labels["track"][li])
                    c = true_c[i][o] + e[o]
                    k = int(v["k"])
                    if v["arm"] == "lag":
                        c = c - lam * (true_c[i][o] - true_c[i - k][o])
                    elif v["arm"] == "shift_rand":
                        c = c + lam_ctrl * np.asarray(v["shift"], float)
                    p = np.array([0.1, 0.1, 0.1])
                    p[int(labels["cls"][li])] = 0.8
                    w.add(p, t_idx=i, t_us=t_us[i], obj=labels["row"][li], arm=schema.ARMS[v["arm"]], k=k,
                          frame_us=t_us[v["frame_index"]], ref_us=t_us[f - k] if k > 0 else -1, shift=v["shift"],
                          cand=0, cand_level=0, box=[c[0], c[1], size[o], size[o]], objness=0.9, gR=np.nan)
        arrs = w.arrays(labels)
        sh = {k: v for k, v in arrs.items() if k != "meta"}
        sh["meta"] = json.loads(str(arrs["meta"]))
        out.append(sh)
    return out


def delivered_case():
    """Three tracks moving 30 px per frame (size 20 px, so old and current boxes do not overlap); decision time 3;
    stored lag-1 detections: track 0 at its old box only, track 1 at both boxes, track 2 at its current box only."""
    T, iv = 6, 40_000
    lab_us = np.arange(T, dtype=np.int64) * iv
    t_idx, box, trk = [], [], []
    for t in range(T):
        for tr in range(3):
            x, y = 100.0 + 30.0 * t + 300.0 * tr, 100.0 + 50.0 * tr
            t_idx.append(t)
            box.append([x - 10, y - 10, x + 10, y + 10])
            trk.append(tr)
    box = np.asarray(box)

    def b(t, tr):
        return box[t * 3 + tr]
    dets = [b(2, 0), b(2, 1), b(3, 1), b(3, 2)]
    lag = schema.ARMS["lag"]
    return dict(lab_us=lab_us, lab_t_idx=np.asarray(t_idx), lab_row=np.asarray(trk), lab_box=box,
                lab_cls=np.zeros(len(trk), np.int64), lab_track=np.asarray(trk, np.int64), lab_frame_us=lab_us,
                lab_frame_idx=np.arange(T), lab_eval=np.ones(len(trk), np.int8),
                lab_decision=np.asarray([0, 0, 0, 1, 0, 0], np.int8), det_t_idx=np.full(4, 3),
                det_box=np.asarray(dets, np.float32), det_score=np.full(4, 0.9, np.float32),
                det_cls=np.zeros(4, np.int64), det_arm=np.full(4, lag), det_k=np.ones(4, np.int64),
                det_frames=np.asarray([[3, lag, 1]], np.int32), meta=dict(rec="del0_test_normal"))


def measure_all(shards):
    return A.concat([A.measure(s) for s in shards])


def direct(tab, reg, sigma, arm="lag"):
    """PE7 statistics computed row by row on the full data (no sums)."""
    m = (tab["arm"] == schema.ARMS[arm]) & (tab["rho"] >= reg["min_rho"])
    for c in ("par", "par_sync", "par_lfo", "par_sync_lfo", "d", "a", "b", "c"):
        m &= np.isfinite(tab[c])
    t = A.select(tab, m)
    s = t["par"] - t["par_sync"]
    d = t["d"]
    lam = -np.sum(s * d) / np.sum(d * d)
    beta = np.polyfit(d, -s, 1)[0]
    edges = np.asarray(reg["lambda_bin_edges"]["pku"])
    b = np.digitize(t["rho"], edges)
    num = den = cost = 0.0
    for key in sorted(set(zip(t["k"].tolist(), b.tolist()))):
        g = (t["k"] == key[0]) & (b == key[1])
        n = int(g.sum())
        if n < 10:
            continue
        lg = -np.sum(s[g] * d[g]) / np.sum(d[g] ** 2)
        r = t["par_lfo"][g] + lg * d[g]
        v_lag = np.var(r, ddof=1)
        n_lag = sigma ** 2 * np.mean((1 - lg) ** 2 * t["a"][g] + 2 * lg * (1 - lg) * t["c"][g] + lg ** 2 * t["b"][g])
        v_sync = np.var(t["par_sync_lfo"][g], ddof=1)
        n_sync = sigma ** 2 * np.mean(t["a"][g])
        num += n * (v_lag - n_lag)
        den += n * (v_sync - n_sync)
        cost += np.sum(t["par"][g] ** 2 - t["par_sync"][g] ** 2)
    return dict(lam=lam, beta=beta, R=math.sqrt(num / den), BF=1 - (num - den) / cost)


def rel_close(a, b, tol=1e-9):
    return bool(np.isfinite(a) and np.isfinite(b) and abs(a - b) <= tol * max(1.0, abs(a), abs(b)))


def ctx_of(tables, cells_ds="pku", completed=None):
    return dict(reg=REG, tab=tables, cells={c: dict(dataset=("dsec_det640" if "dsec" in c else cells_ds))
                                            for c in tables},
                completed=completed or {}, acceptance={})


SPEC = dict(id="PE7", alpha=0.025, level=0.95,
            detectors=dict(era=dict(cells=["era_pku_s0"]),
                           faod=dict(cells=["faod_pku_ts"], ks=[1], extra=dict(cells=["faod_pku_ts_persist"],
                                                                                ks=[2, 3, 4])),
                           cafr=dict(cells=["cafr_pku_s0", "cafr_pku_s1", "cafr_pku_s2"], pool="seeds",
                                     fallback=["cafr_dsecdet_ft"])),
            control_cells=dict(era=["era_pku_s0"], faod=["faod_pku_ts"], cafr=["cafr_pku_s0"],
                               cafr_fallback=["cafr_dsecdet_ft"]))


def main(tmp):
    os.makedirs(tmp, exist_ok=True)
    # 1. pure translation with label jitter 1.0 and 1.5 px: the corrected spread ratio is 1
    tabs = {}
    for jit, seed in ((1.0, 11), (1.5, 12)):
        tab = measure_all(translation_shards(seed, jit))
        tabs[jit] = tab
        reg = dict(REG, sigma_j={"pku": jit})
        bn = ep_h1.bias_noise(tab, reg, "pku", jit)
        R = bn["spread_ratio"]
        check(f"translation, jitter {jit} px: spread ratio within 1 +- 0.02", abs(R["est"] - 1) <= 0.02,
              f"R {R['est']:.4f} [{R['lo']:.4f}, {R['hi']:.4f}] n={bn['n_rows']} groups={bn['n_groups_used']}")
        check(f"translation, jitter {jit} px: pass_b", bn["pass_b"], f"hi {R['hi']:.4f}")
        check(f"translation, jitter {jit} px: bias share lower limit >= 0.8", bn["bias_share"]["lo"] >= 0.8,
              f"BF {bn['bias_share']['est']:.4f} lo {bn['bias_share']['lo']:.4f}")
        check(f"translation, jitter {jit} px: lambda and beta lower limits above 0",
              bn["lambda"]["lo"] > 0 and bn["beta"]["lo"] > 0 and bn["pass_a"],
              f"lambda {bn['lambda']['est']:.4f} beta {bn['beta']['est']:.4f}")
        bs = ep_h1.bias_share(tab, reg, "pku", jit)
        check(f"bias_share equals the bias_noise share (jitter {jit})", rel_close(bs["est"], bn["bias_share"]["est"])
              and bs["pass"], f"{bs['est']:.6f}")
        nocorr = ep_h1.bias_noise(tab, reg, "pku", 0.0)
        check(f"without the label-noise correction the ratio moves away from 1 (jitter {jit})",
              abs(nocorr["spread_ratio"]["est"] - 1) > abs(R["est"] - 1),
              f"uncorrected {nocorr['spread_ratio']['est']:.4f}")
        # 6. sums-based statistics equal the row computation on the full data
        dr = direct(tab, reg, jit)
        ok = all(rel_close(x, y) for x, y in ((dr["lam"], bn["lambda"]["est"]), (dr["beta"], bn["beta"]["est"]),
                                              (dr["R"], R["est"]), (dr["BF"], bn["bias_share"]["est"])))
        check(f"sums-based statistics equal the direct row computation (jitter {jit})", ok,
              f"R {dr['R']:.12f} vs {R['est']:.12f}")
    # 2. jumps and 3. scatter fail (b); 4. the random-direction control fails (b)
    base = dict(jitter_px=1.0, give_tracks=True, noise_px=0.5, arms=("sync", "lag", "shift", "shift_rand"),
                control_ks=(2,), n_obj=8, T=80)
    reg1 = dict(REG, sigma_j={"pku": 1.0})
    jump = measure_all(synth.synth_cell("jump", 8, 21, jump_frac=0.3, **base))
    bj = ep_h1.bias_noise(jump, reg1, "pku", 1.0)
    check("jumps (jump_frac 0.3): pass_b false", not bj["pass_b"],
          f"R {bj['spread_ratio']['est']:.3f} hi {bj['spread_ratio']['hi']:.3f}")
    scat = measure_all(synth.synth_cell("scat", 8, 22, scatter_px=1.0, **base))
    bsc = ep_h1.bias_noise(scat, reg1, "pku", 1.0)
    check("scatter (2 x noise): pass_b false", not bsc["pass_b"],
          f"R {bsc['spread_ratio']['est']:.3f} hi {bsc['spread_ratio']['hi']:.3f}")
    clean = measure_all(synth.synth_cell("clean", 8, 23, **base))
    ctl = ep_h1.bias_noise(clean, reg1, "pku", 1.0, arm="shift_rand")
    check("random-direction control (tests.synth) fails (b)", ctl["status"] == "ok" and not ctl["pass_b"],
          f"R {ctl['spread_ratio']['est']:.3f} lo {ctl['spread_ratio']['lo']:.3f}")
    check("random-direction bias share below 0.5", ep_h1.bias_share(clean, reg1, "pku", 1.0, arm="shift_rand")["est"]
          < 0.5)

    # 5. run: Holm naming with one detector insufficient (p = 1); control validity; fallback
    good = tabs[1.0]
    tiny = A.select(good, np.isin(good["rec"], ["trans0_test_normal"]) & (good["t_idx"] < 7))
    tables = dict(era_pku_s0=good, faod_pku_ts=good, faod_pku_ts_persist=good, cafr_pku_s0=tiny, cafr_pku_s1=tiny,
                  cafr_pku_s2=tiny)
    res = ep_h1.run(ctx_of(tables), SPEC)
    check("run: cafr with few objects is insufficient with p = 1",
          res["detectors"]["cafr"]["status"] == "insufficient" and res["naming"]["p"]["cafr"] == 1.0,
          str(res["detectors"]["cafr"]["status"]))
    check("run: Holm names era and faod, not cafr", res["naming"]["named"] == ["era", "faod"]
          or sorted(res["naming"]["named"]) == ["era", "faod"], str(res["naming"]["named"]))
    check("run: pass_all false with an insufficient detector", res["pass_all"] is False and res["pass"] is True)
    check("run: parts a and b carry their own naming", "a" in res["parts"] and "b" in res["parts"]
          and sorted(res["parts"]["a"]["naming"]["named"]) == ["era", "faod"])
    check("run: faod pools k = 1 of the step cell and k = 2..4 of the persistent cell",
          res["detectors"]["faod"]["cells"] == ["faod_pku_ts", "faod_pku_ts_persist"]
          and res["detectors"]["faod"]["n_objects"] > 0)
    check("run: the random-direction control fails (b) on era (validity ok)",
          res["detectors"]["era"]["detail"]["validity"] == "ok", res["detectors"]["era"]["detail"]["validity"])
    # a detector whose random-direction rows also pass (b): (b) counts as failed
    lag2 = A.select(good, (good["arm"] == schema.ARMS["lag"]) & (good["k"] == 2))
    fake = dict(lag2)
    fake["arm"] = np.full(len(lag2["k"]), schema.ARMS["shift_rand"], dtype=np.int64)
    nonctl = A.select(good, good["arm"] != schema.ARMS["shift_rand"])
    era_bad = A.concat([nonctl, fake])
    res2 = ep_h1.run(ctx_of(dict(tables, era_pku_s0=era_bad)), SPEC)
    e2 = res2["detectors"]["era"]
    check("control passing (b) makes (b) count as failed (p_b = 1, not named)",
          e2["detail"]["pass_b"] is False and e2["detail"]["p_b"] == 1.0 and e2["detail"]["pass_b_raw"] is True
          and "era" not in res2["naming"]["named"], e2["detail"]["validity"])
    # every CAFR seed missing: the fallback cell is used
    tables3 = dict(tables, cafr_dsecdet_ft=good)
    comp = dict(cafr_pku_s0=False, cafr_pku_s1=False, cafr_pku_s2=False)
    res3 = ep_h1.run(ctx_of(tables3, completed=comp), SPEC)
    c3 = res3["detectors"]["cafr"]
    check("CAFR seeds missing: fallback cafr_dsecdet_ft used", c3["detail"].get("fallback") is True
          and c3["cells"] == ["cafr_dsecdet_ft"], str(c3["cells"]))
    # era missing entirely: status missing and p = 1
    res4 = ep_h1.run(ctx_of({k: v for k, v in tables.items() if k != "era_pku_s0"}), SPEC)
    check("missing cell: status missing, p = 1", res4["detectors"]["era"]["status"] == "missing"
          and res4["naming"]["p"]["era"] == 1.0)
    # delivered boxes: jump back, duplicate and a lag pass that was not stored
    sh = delivered_case()
    cnt = ep_h1.delivered_shard(sh, (1, 2))
    check("delivered_shard: one jump back, one duplicate among three eligible objects",
          cnt[1] == dict(eligible=3, jump=1, duplicate=1, not_stored=0), str(cnt[1]))
    check("delivered_shard: objects whose lag pass was not stored are counted apart",
          cnt[2]["not_stored"] == 3 and cnt[2]["eligible"] == 0, str(cnt[2]))
    dctx = dict(reg=dict(REG, min_objects=2), paths=dict(era_pku_s0=["mem0"]), load=lambda p, keys=None: sh,
                cells=dict(era_pku_s0=dict(dataset="pku")), completed={}, acceptance={})
    dres = ep_h1.delivered(dctx, dict(id="SEC_PE7", detectors=dict(era=dict(cells=["era_pku_s0"], ks=[1])),
                                      criteria=dict(old_iou_max=0.3, match_iou=0.5, share_max=0.10)))
    de = dres["detectors"]["era"]
    check("delivered: share 2/3 above 10% -> boxes are candidate outputs",
          abs(de["est"] - 2 / 3) < 1e-12 and de["pass"] is False and dres["wording"]["boxes"] == "candidates",
          str(de["detail"]["counts"]))
    print("SELFTEST ep_h1", "FAILED: " + ", ".join(FAILS) if FAILS else "ALL PASSED")
    return 1 if FAILS else 0


if __name__ == "__main__":
    os.environ.setdefault("P11_LOCAL_TEST", "1")
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "."))
