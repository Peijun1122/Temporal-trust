"""Self-test of p11.ep_age (WP15): AP by frame age on shared decision times, the "averages hide" rule, "most objects"
and the low-displacement control (numpy only; no detector, no torch).

Run: P11_LOCAL_TEST=1 python tests/selftest_ep_age.py <tmpdir>

Synthetic recordings: a 6 x 10 grid of static 10-pixel objects (below the 100 detections per image of the COCO
protocol) and one fast object (4 pixels per frame interval, rho
per interval 0.4) moving along a free lane, labelled every 40 ms with track ids, all of class 0. Stored detections:
the synchronous pass puts every box on its label; a lag-k pass moves only the fast object's box back by lam * 4k
pixels (lam = 0.5: IoU 0.67 at k = 1, below 0.75), so overall mAP barely changes while fast AP75 drops to 0.
"""
import json
import os
import sys
import zlib

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from p11 import analysis as A  # noqa: E402
from p11 import apeval as AP  # noqa: E402
from p11 import ep_age as E  # noqa: E402
from p11 import plan, schema, stats  # noqa: E402
from p11.schema import ARMS  # noqa: E402
from tests import synth  # noqa: E402

FAILS = []
IV = 40_000


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + ("  ({})".format(info) if info else ""))
    if not cond:
        FAILS.append(name)


def make_rec(cell, rec, T=24, lam=0.5, v_fast=4.0, size=10.0, passes=(("sync", 0), ("lag", 1), ("lag", 2)),
             drop=(), n_flash=0, grid=(6, 10), fast_until=13, n_fp=0):
    """One shard (dict as schema.load_shard returns it). drop: decision label indices whose lag-1 pass is not
    stored. n_flash: objects labelled at one decision time only (no displacement). The fast object is labelled at
    label times 0 .. fast_until - 1 only (about 0.5% of the ground truth). n_fp: false positives per image with
    scores drawn per recording, identical in every pass."""
    t_us = np.arange(T, dtype=np.int64) * IV
    static = [(15.0 + 25.0 * i, 15.0 + 25.0 * j) for j in range(grid[0]) for i in range(grid[1])]
    boxes, cls, trk = [], [], []
    dec_lo, dec_hi = 5, T - 3
    fp_rng = np.random.default_rng(zlib.crc32(rec.encode("utf-8")))
    fps = {t: (np.stack([fp_rng.uniform(270, 330, n_fp), fp_rng.uniform(100, 240, n_fp)], 1),
               fp_rng.uniform(0.75, 0.95, n_fp)) for t in range(T)}
    for t in range(T):
        cs = list(static) + ([(20.0 + v_fast * t, 27.5)] if t < fast_until else [])
        ids = list(range(len(cs)))
        if dec_lo <= t <= dec_hi:
            for q in range(n_flash):
                cs.append((262.0 + 7.0 * (q % 10), 15.0 + 12.0 * (q // 10)))
                ids.append(10_000 + t * 1000 + q)
        c = np.asarray(cs)
        boxes.append(np.concatenate([c - size / 2, c + size / 2], 1))
        cls.append(np.zeros(len(cs), np.int64))
        trk.append(np.asarray(ids, np.int64))
    labels = schema.make_labels(t_us, boxes, cls, trk, frame_us=t_us)
    labels["frame_idx"] = np.arange(T, dtype=np.int32)
    labels["eval"] = np.ones(len(labels["t_idx"]), dtype=np.int8)
    dec = np.zeros(T, dtype=np.int8)
    dec[dec_lo:dec_hi + 1] = 1
    labels["decision"] = dec
    meta = dict(img_hw=[260, 346], plan_hw=[260, 346], frame_interval_us=IV, mode="step",
                stored_arms=[[ARMS[a], int(k)] for a, k in passes])
    w = schema.ShardWriter(cell, rec, num_classes=1, meta=meta)
    fast_id = len(static)
    for t in range(dec_lo, dec_hi + 1):
        rows = np.nonzero(labels["t_idx"] == t)[0]
        for a, k in passes:
            if (a, k) == ("lag", 1) and t in drop:
                continue
            bx = labels["box"][rows].astype(np.float64).copy()
            tr = labels["track"][rows]
            if a == "lag":
                f = tr == fast_id
                bx[f, 0] -= lam * v_fast * k
                bx[f, 2] -= lam * v_fast * k
            keep = tr < 10_000  # flash objects get no detection
            sc = 0.9 - 0.001 * np.minimum(tr[keep], fast_id)
            bx = bx[keep]
            if n_fp:
                c, s_fp = fps[t]
                bx = np.concatenate([bx, np.concatenate([c - size / 2, c + size / 2], 1)], 0)
                sc = np.concatenate([sc, s_fp])
            w.add_dets(t, bx, sc, np.zeros(len(sc), np.int64), arm=a, k=k)
    arrs = w.arrays(labels)
    out = {k: v for k, v in arrs.items() if k != "meta"}
    out["meta"] = json.loads(str(arrs["meta"]))
    return out


def lat_table(recs, lam_lat=0.5, v_fast=4.0, size=10.0, n_dec=17, seed=0, low_cost=0.0, ks=(1, 2)):
    """Measured rows: the fast object's lag rows (latency lam_lat * k * 40 ms) and slow objects with rho per interval
    0.05 whose lag cost is low_cost * s^2."""
    rng = np.random.default_rng(seed)
    cols = {c: [] for c in ("rec", "t_idx", "obj", "k", "arm", "d", "s", "rho", "rho_int", "speed", "par", "par_sync",
                            "par_ref1")}
    for rec in recs:
        for t in range(n_dec):
            for obj, rho_int in ((100, v_fast / size), (1, 0.05), (2, 0.05), (3, 0.05)):
                e0 = 0.2 * rng.normal()
                par = {}
                for k in ks:
                    d = rho_int * size * k
                    if obj == 100:
                        par[k] = e0 - lam_lat * d + 0.05 * rng.normal()
                    else:
                        par[k] = float(np.sqrt(e0 ** 2 + low_cost * size ** 2)) + 0.02 * rng.normal()
                for k in ks:
                    d = rho_int * size * k
                    vals = dict(rec=rec, t_idx=t, obj=obj, k=k, arm=ARMS["lag"], d=d, s=size, rho=rho_int * k,
                                rho_int=rho_int, speed=d / (k * IV / 1000.0), par=par[k], par_sync=e0,
                                par_ref1=par[1] if 1 in par else np.nan)
                    for c, v in vals.items():
                        cols[c].append(v)
    n = len(cols["rec"])
    tab = {}
    for c in A.MEASURE_COLUMNS:
        if c in cols:
            tab[c] = np.asarray(cols[c])
        elif c in ("t_idx", "obj", "cls", "k", "arm", "t_us", "ev_support"):
            tab[c] = np.zeros(n, np.int64)
        else:
            tab[c] = np.full(n, np.nan)
    tab["rec"] = np.asarray(tab["rec"], dtype=str)
    for c in ("t_idx", "obj", "k", "arm"):
        tab[c] = np.asarray(tab[c], dtype=np.int64)
    tab["_skipped"], tab["_cell"], tab["_mode"] = {}, "synth", "step"
    return tab


REG = dict(min_rho=0.10, min_objects=20, averages_hide_band=1.0, smallest_latency_ms=10.0, low_disp_band=0.10,
           most_objects_share=0.5, strata={"pku": {"fast_rho_per_interval": 0.25, "small_size_px": 24},
                                           "dsec_dagr": {"fast_rho_per_interval": 0.25, "small_size_px": 24}},
           ap_filter={"pku": {"min_side": 5, "min_diag": 0}, "dsec_dagr": {"min_side": 5, "min_diag": 0}})
SPEC = {"alpha": 0.05, "naming": "none", "level": 0.90, "cells": ["faod_pku_ts", "cafr_pku_s0"],
        "secondary_cells": ["dagr_dsec"], "must_hold_on": "faod_pku_ts", "label_cell": "era_pku_s0",
        "value_detectors": ["cafr", "era"],
        "criteria": {"band": "averages_hide_band", "latency_min": "smallest_latency_ms",
                     "most_objects_share": "most_objects_share", "low_disp_band": "low_disp_band"}}
SPEC_GATE = dict(SPEC, cells=["faod_pku_ts"], secondary_cells=[])
RECS = ["r{}_test_normal".format(i) for i in range(6)]


def mem_ctx(shards_by_cell, tabs, cells, results=None, completed=None, disk=None):
    store, paths = {}, {}
    for cell, shs in shards_by_cell.items():
        paths[cell] = []
        for sh in shs:
            p = "mem/{}/{}".format(cell, sh["meta"]["rec"])
            store[p] = sh
            paths[cell].append(p)
    if disk:
        paths.update(disk)

    def load(p, keys=None):
        if p in store:
            return store[p]
        return schema.load_shard(p, keys)

    comp = {c: True for c in cells}
    comp.update(completed or {})
    return {"cfg": {}, "reg": REG, "cells": cells, "tab": tabs, "paths": paths, "load": load, "acceptance": {},
            "completed": comp, "results": results or {}}


def brute_diff(shards, ref, pas, filt, metric="mAP"):
    frames = AP.common_frames(shards, [ref, pas])
    a = AP.ap_from_tables(AP.match_tables(AP.image_items(shards, pas[0], pas[1], frames=frames, ap_filter=filt), 1))
    b = AP.ap_from_tables(AP.match_tables(AP.image_items(shards, ref[0], ref[1], frames=frames, ap_filter=filt), 1))
    return 100.0 * (a[metric] - b[metric])


def main(tmp):
    os.makedirs(tmp, exist_ok=True)
    cells = {"faod_pku_ts": dict(dataset="pku", reference="sync", value_path=False),
             "cafr_pku_s0": dict(dataset="pku", reference="sync", value_path=True),
             "era_pku_s0": dict(dataset="pku", reference="sync", value_path=False),
             "dagr_dsec": dict(dataset="dsec_dagr", reference="lag1", value_path=False)}
    gate_shards = [make_rec("faod_pku_ts", r) for r in RECS]
    # the gate A cell is read from disk through schema.load_shard (keys as the analysis passes them)
    disk_paths = synth.write_shards(gate_shards, os.path.join(tmp, "dumps"), "faod_pku_ts")
    shards = {"cafr_pku_s0": [make_rec("cafr_pku_s0", r, drop=(8, 9) if r == RECS[0] else ()) for r in RECS],
              "era_pku_s0": [make_rec("era_pku_s0", r, n_flash=50, fast_until=24) for r in RECS],
              "dagr_dsec": [make_rec("dagr_dsec", r, passes=(("sync", 0), ("lag", 1), ("lag", 2), ("lag", 3)))
                            for r in RECS]}
    tabs = {"faod_pku_ts": lat_table(RECS), "cafr_pku_s0": lat_table(RECS, seed=1),
            "dagr_dsec": lat_table(RECS, seed=2, ks=(1, 2, 3))}
    pe6 = {"PE6": {"secondary": {"rho_loc_lower": {"cafr": 0.5, "era": 0.5}}}}
    ctx = mem_ctx(shards, tabs, cells, results=pe6, disk={"faod_pku_ts": disk_paths})

    # 1. averages hide on the gate A cell
    res = E.run(ctx, SPEC)
    g = res["cells"]["faod_pku_ts"]
    p1 = g["ap_by_age"]["passes"]["lag_k1"]
    dm, fa = p1["diff"]["mAP"], p1["diff"]["fast_AP75"]
    check("overall mAP difference small (90% interval within +-1 point)", -1.0 <= dm["lo"] and dm["hi"] <= 1.0
          and dm["est"] < 0, "{:.3f} [{:.3f}, {:.3f}]".format(dm["est"], dm["lo"], dm["hi"]))
    check("fast AP75 drop large", fa["est"] < -50, "{:.1f}".format(fa["est"]))
    check("fast latency at k = 1 near 20 ms, lower limit >= 10 ms", abs(p1["latency"]["est"] - 20) < 1
          and p1["latency"]["lo"] >= 10, str({k: p1["latency"][k] for k in ("est", "lo", "hi")}))
    check("S2 rule holds on the gate A cell; S2 passes", g["rule"]["hide"] and res["pass"] is True)
    check("word: no value path -> 'averages hide the localization cost'", g["rule"]["word"] == E.WORD_OTHER
          and res["cells"]["cafr_pku_s0"]["rule"]["word"] == E.WORD_VALUE)
    check("AP in points beside the differences", abs(p1["reference"]["mAP"] - 100) < 1e-9 and p1["value"]["mAP"] < 100
          and abs(p1["reference"]["fast_AP75"] - 100) < 1e-9 and abs(p1["value"]["fast_AP75"]) < 1e-9,
          str(p1["value"]))
    s4 = res["parts"]["S4"]
    check("S4 low-displacement control passes on the gate A cell", s4["pass"] is True and s4["cell"] == "faod_pku_ts",
          str({k: s4["result"]["low"].get(k) for k in ("est", "lo", "hi")}))
    check("S4 reported for every cell with the fast stratum beside it", set(s4["cells"]) >= {"faod_pku_ts",
                                                                                           "cafr_pku_s0"}
          and s4["result"]["fast"]["status"] == "ok")
    # must fail: latency below 10 ms
    ctx_f = mem_ctx(shards, dict(tabs, faod_pku_ts=lat_table(RECS, lam_lat=0.1)), cells, results=pe6,
                    disk={"faod_pku_ts": disk_paths})
    rf = E.run(ctx_f, SPEC_GATE)
    check("latency below 10 ms: rule fails, S2 fails", rf["cells"]["faod_pku_ts"]["rule"]["hide"] is False
          and rf["pass"] is False, str(rf["cells"]["faod_pku_ts"]["rule"]["latency"]))
    ctx_l = mem_ctx(shards, dict(tabs, faod_pku_ts=lat_table(RECS, low_cost=0.2)), cells, results=pe6,
                    disk={"faod_pku_ts": disk_paths})
    rl = E.run(ctx_l, SPEC_GATE)
    check("S4 fails when slow objects carry a size-normalized cost of 0.2", rl["parts"]["S4"]["pass"] is False)
    rm = E.run(mem_ctx(shards, tabs, cells, results=pe6, completed={"faod_pku_ts": False}), SPEC_GATE)
    check("missing gate A cell: S2 not passed", rm["pass"] is False and rm["cells"]["faod_pku_ts"]["status"]
          == "missing")

    # 2. common-frame intersection: a pass with fewer stored frames restricts both sides
    c1 = res["cells"]["cafr_pku_s0"]["ap_by_age"]["passes"]
    n_sync = sum(int(np.sum(sh["lab_decision"])) for sh in shards["cafr_pku_s0"])
    check("fewer lag-1 frames: both sides use the shared decision times", c1["lag_k1"]["frames"] == n_sync - 2
          and c1["lag_k1"]["n_images_ref"] == c1["lag_k1"]["n_images_pass"] == n_sync - 2
          and c1["lag_k2"]["frames"] == n_sync, "{} {} {} of {}".format(c1["lag_k1"]["frames"],
                                                                        c1["lag_k1"]["n_images_ref"],
                                                                        c1["lag_k1"]["n_images_pass"], n_sync))

    # 3. most objects: objects without a displacement count against the share
    s3 = res["parts"]["S3"]
    want = 61.0 / 111.0
    check("most objects: share counts objects without displacement as above", s3["status"] == "ok"
          and abs(s3["detectors"]["cafr"]["share"] - want) < 1e-9 and s3["pass"] is True,
          "{:.4f} vs {:.4f}".format(s3["detectors"]["cafr"]["share"], want))
    check("median rho and the share without displacement reported", abs(s3["share_without_displacement"] - 50 / 111)
          < 1e-9 and abs(s3["median_rho"]) < 1e-6 and abs(s3["median_rho_worst_case"]) < 1e-6,
          "{} {} {}".format(s3["share_without_displacement"], s3["median_rho"], s3["median_rho_worst_case"]))
    shards_many = dict(shards, era_pku_s0=[make_rec("era_pku_s0", r, n_flash=150, fast_until=24) for r in RECS])
    r3 = E.most_objects(mem_ctx(shards_many, tabs, cells, results=pe6), SPEC, 0.5)
    check("most objects: many objects without displacement make S3 fail", r3["pass"] is False
          and abs(r3["detectors"]["cafr"]["share"] - 61 / 211) < 1e-9)
    pe6_low = {"PE6": {"secondary": {"rho_loc_lower": {"cafr": 0.3, "era": float("nan")}}}}
    s3b = E.most_objects(mem_ctx(shards, tabs, cells, results=pe6_low), SPEC, 0.5)
    check("most objects: a missing detector threshold fails the intersection-union rule", s3b["pass"] is False
          and s3b["detectors"]["era"]["status"] == "missing" and "era" in s3b["missing"])
    check("most objects without a PE6 result: not run",
          E.most_objects(mem_ctx(shards, tabs, cells, results={}), SPEC, 0.5)["status"] == "not_run")

    # 4. paired jackknife of an AP difference equals the brute-force recomputation with each recording removed
    loaded = [schema.load_shard(p) for p in disk_paths]
    ref, pas = (ARMS["sync"], 0), (ARMS["lag"], 2)
    filt = REG["ap_filter"]["pku"]
    jk = g["ap_by_age"]["passes"]["lag_k2"]["diff"]["mAP"]
    recs = [A.canonical_rec(s["meta"]["rec"]) for s in loaded]
    loo = [brute_diff([s for s, r in zip(loaded, recs) if r != x], ref, pas, filt) for x in sorted(recs)]
    full = brute_diff(loaded, ref, pas, filt)
    want_jk = stats.jackknife_values(full, np.asarray(loo), level=0.90)
    check("jackknife leave-one-out values equal brute-force AP recomputation", np.allclose(jk["theta_loo"], loo,
                                                                                          atol=1e-9)
          and abs(jk["est"] - full) < 1e-9, "{} vs {}".format(np.round(jk["theta_loo"], 6), np.round(loo, 6)))
    check("jackknife interval equals the one from brute-force values", abs(jk["lo"] - want_jk["lo"]) < 1e-9
          and abs(jk["hi"] - want_jk["hi"]) < 1e-9)
    # a varying recording: drop frames of one recording so the deletions differ
    var = [make_rec("x", r, drop=tuple(range(5, 5 + i)), n_fp=3) for i, r in enumerate(RECS)]
    for s in var:
        s["meta"]["stored_arms"] = [[0, 0], [1, 1], [1, 2]]
    cv = mem_ctx({"cafr_pku_s0": var}, {"cafr_pku_s0": lat_table(RECS)}, cells, results=pe6)
    ab = E.ap_by_age(cv, "cafr_pku_s0", level=0.90)
    d1 = ab["passes"]["lag_k1"]["diff"]["mAP"]
    rr = [A.canonical_rec(s["meta"]["rec"]) for s in var]
    loo1 = [brute_diff([s for s, r in zip(var, rr) if r != x], ref, (ARMS["lag"], 1), filt) for x in sorted(rr)]
    check("paired jackknife with unequal recordings equals brute force", np.allclose(d1["theta_loo"], loo1, atol=1e-9)
          and d1["se"] > 0, "se {:.4f}".format(d1["se"]))

    # DAGr: exploratory with reference lag 1 (rule one interval beyond, k = 2; latency against the 50 ms frame)
    dg = res["secondary"]["dagr_dsec"]
    check("DAGr in secondary with reference lag 1 and the rule at k = 2", dg["reference"] == ["lag", 1]
          and dg["rule"]["k"] == 2 and "sync_k0" in dg["ap_by_age"]["passes"] and "lag_k1" not in
          dg["ap_by_age"]["passes"] and "exploratory" in dg["exploratory"])
    lat2 = dg["ap_by_age"]["passes"]["lag_k2"]["latency"]
    check("reference lag1 latency uses par_ref1 (20 ms at k = 2 minus 20 ms at k = 1)", lat2["reference"] == "par_ref1"
          and abs(lat2["est"] - 20) < 1.5, "{:.2f}".format(lat2["est"]))

    if FAILS:
        print("SELFTEST ep_age FAILED: " + ", ".join(FAILS))
        return 1
    print("SELFTEST ep_age ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else os.path.join("tmp_selftest", "ep_age")))
