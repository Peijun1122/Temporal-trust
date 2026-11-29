"""Self-test of xcal/monitor.py and xscripts/xmon_run.py (xcal contract sections 11 and 13, WP-C): paired AUROC and the
confidence signals, matching helpers, two-clock age assignment, scenario filtering and lag population, ranking-change
detection, new-object recall on a tiny hand shard (empty and missing passes, score and IoU thresholds, size and
lab_eval filters), the detection-score AUROC on edited synthetic shards (ties, higher lag scores, empty lag passes; step
and persistent), exact merging of per-recording AP tables, and xmon_run.py runs on synthetic shards (tests.synth with
detections) under --no-registration-check, including refusals, a corrupt shard and workers 1 vs 2.

Run: P11_LOCAL_TEST=1 python tests/selftest_xmon.py <tmpdir>   (numpy and PyYAML only; no detector, no torch)
Writes only below <tmpdir>; use a fresh folder every run (p11.guard never overwrites).
"""
import ast
import importlib
import importlib.util
import json
import os
import py_compile
import subprocess
import sys

import numpy as np
import yaml

CODE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, CODE)
from p11 import apeval, schema  # noqa: E402
from tests import synth  # noqa: E402

FILES = ("xcal/monitor.py", "xscripts/xmon_run.py", "tests/selftest_xmon.py")
FAILS = []


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + ("  ({})".format(info) if info else ""), flush=True)
    if not cond:
        FAILS.append(name)


def load_monitor():
    """xcal.monitor as a package import; by file path when xcal/__init__.py (WP-A) is not there."""
    try:
        return importlib.import_module("xcal.monitor")
    except ImportError:
        spec = importlib.util.spec_from_file_location("xcal_monitor", os.path.join(CODE, "xcal", "monitor.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod


M = load_monitor()
CRITERIA = yaml.safe_load(open(os.path.join(CODE, "config", "xcal_criteria.yaml"), encoding="utf-8"))


def close(a, b, tol=1e-12):
    return a is not None and b is not None and abs(float(a) - float(b)) <= tol


# --------------------------------------------------------------------------------------------- unit checks
def test_compile(tmp):
    ok, bad = True, []
    for rel in FILES:
        path = os.path.join(CODE, rel)
        try:
            py_compile.compile(path, cfile=os.path.join(tmp, "_pyc", rel.replace("/", "_") + "c"), doraise=True)
            with open(path, encoding="utf-8") as f:
                ast.parse(f.read(), feature_version=(3, 8))
        except Exception as e:  # noqa: BLE001
            ok = False
            bad.append("{}: {}".format(rel, e))
    check("py_compile and Python 3.8 grammar of the WP-C files", ok, "; ".join(bad))


def test_auroc():
    rng = np.random.default_rng(20261124)
    x = rng.normal(size=200)
    check("paired AUROC 0.5 for identical signals", float(M.paired_indicator(x, x).mean()) == 0.5)
    check("paired AUROC 1.0 for strictly lower lag signals", float(M.paired_indicator(x, x - 0.01).mean()) == 1.0)
    check("paired AUROC 0.0 for strictly higher lag signals", float(M.paired_indicator(x, x + 0.01).mean()) == 0.0)
    ind = M.paired_indicator([1.0, 0.0, 0.5, 2.0], [0.0, 1.0, 0.5, 1.0])
    check("paired indicator values 1, 0, 0.5", list(ind) == [1.0, 0.0, 0.5, 1.0] and float(ind.mean()) == 0.625)
    blind = M.ratio_iv(dict(("r{}".format(i), (0.5 * n, n)) for i, n in enumerate((10, 20, 30, 40))))
    perfect = M.ratio_iv(dict(("r{}".format(i), (float(n), n)) for i, n in enumerate((10, 20, 30, 40))))
    check("recording jackknife of the AUROC: blind 0.5, perfect 1.0, status ok",
          blind["est"] == 0.5 and perfect["est"] == 1.0 and blind["status"] == "ok" and perfect["n"] == 100
          and abs(blind["lo"] - 0.5) < 1e-12 and set(M.IV_KEYS) <= set(blind) and "theta_loo" not in blind)
    mixed = M.ratio_iv({"a": (8.0, 10), "b": (5.0, 10), "c": (9.0, 10), "z": (0.0, 0)})
    check("jackknife of a ratio of sums leaves out recordings without pairs",
          close(mixed["est"], 22.0 / 30.0) and mixed["R"] == 3 and mixed["n"] == 30)
    empty = M.ratio_iv({})
    check("no pairs: status insufficient, n 0", empty["status"] == "insufficient" and empty["n"] == 0)
    d = M.diff_iv({"a": (3, 1, 4), "b": (2, 2, 4), "c": (4, 0, 4)})
    check("paired difference of rates", close(d["est"], (3.0 - 9.0) / 12.0) and d["status"] == "ok")


def test_signals():
    top, ne = M.class_signals(np.array([[1.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0.8, 0.1, 0.1], [0.2, 0.2, 0.2]]))
    ok_top = np.allclose(top, [1.0, 1.0 / 3, 0.8, 1.0 / 3])
    ok_ne = np.allclose(ne, [0.0, -np.log(3), 0.8 * np.log(0.8) + 0.2 * np.log(0.1), -np.log(3)])
    check("top normalized probability max p / sum p and negative entropy sum p log p", ok_top and ok_ne)


def test_matching():
    a = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], float)
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [100, 100, 110, 110]], float)
    iou = M.iou_matrix(a, b)
    check("IoU matrix (identical 1, half shift 1/3, disjoint 0)",
          np.allclose(iou[0], [1.0, 1.0 / 3.0, 0.0]) and np.allclose(iou[1], 0.0))
    # one detection between two labels: the higher IoU wins and each box is used once
    lab = np.array([[0, 0, 10, 10], [6, 0, 16, 10]], float)
    det = np.array([[5, 0, 15, 10], [0, 0, 10, 10]], float)
    ia, ib = M.greedy_match(M.iou_matrix(lab, det), 0.3)
    check("greedy unique max-IoU matching", sorted(zip(ia.tolist(), ib.tolist())) == [(0, 1), (1, 0)])
    ia, ib = M.greedy_match(M.iou_matrix(lab, det[:1]), 0.3)
    check("greedy matching uses a detection once", list(zip(ia.tolist(), ib.tolist())) == [(1, 0)])
    keep = M.dedupe(np.array([[0, 0, 10, 10], [0, 0, 10, 9.5], [50, 50, 60, 60]], float), [0.5, 0.9, 0.4], 0.7)
    check("class-agnostic de-duplication keeps the higher score", keep.tolist() == [1, 2])


def test_scenarios():
    keys = lambda ages: [k for k, _, _ in M.scenarios(ages)]  # noqa: E731
    all8 = ["m1_L0", "m1_L1", "m2_L0", "m2_L1", "m3_L0", "m3_L1", "m4_L0", "m4_L1"]
    check("scenarios with lags 1..4: all eight (max age 4 = L + m - 1 allowed)", keys([0, 1, 2, 3, 4]) == all8)
    check("scenarios with lags 1..3: m4_L1 (age 4) dropped", keys([0, 1, 2, 3]) == all8[:7])
    check("scenarios with lag 1 only", keys([0, 1]) == ["m1_L0", "m1_L1", "m2_L0"])
    check("scenarios with lags 1, 2", keys([0, 1, 2]) == ["m1_L0", "m1_L1", "m2_L0", "m2_L1", "m3_L0"])
    check("scenario needs every age of its mixture (lag 2 missing)", keys([0, 1, 3]) == ["m1_L0", "m1_L1", "m2_L0"])
    check("age a(t) = L + frame index mod m", M.ages_for([5, 6, 7, 8], 3, 1).tolist() == [3, 1, 2, 3]
          and M.ages_for([5, 6, 7, 8], 1, 0).tolist() == [0, 0, 0, 0]
          and M.ages_for([5, 6, 7, 8], 2, 1).tolist() == [2, 1, 2, 1])
    check("scenario order canonical", M.scenario_order(["m2_L0", "m1_L1", "m1_L0"]) == ["m1_L0", "m1_L1", "m2_L0"])
    # two-clock lag on a hand table: objects moving at k = 1 only; age 0 uses par_sync of the k = 1 row
    sh = {"lab_us": np.array([400000, 440000], np.int64), "lab_frame_idx": np.array([10, 11], np.int32)}
    rows = [  # t, obj, k, rho, par, par_sync, speed
        (0, 0, 1, 0.20, -0.4, 0.1, 0.1), (0, 0, 2, 0.40, -1.2, 0.1, 0.1),
        (1, 0, 1, 0.20, -0.4, 0.1, 0.1), (1, 0, 2, 0.40, -1.2, 0.1, 0.1),
        (0, 1, 1, 0.05, -0.4, 0.1, 0.1), (0, 1, 2, 0.30, -9.0, 0.1, 0.1)]
    tab = dict(arm=np.full(len(rows), M.LAG, np.int64))
    for i, c in enumerate(("t_idx", "obj", "k", "rho", "par", "par_sync", "speed")):
        tab[c] = np.array([r[i] for r in rows], np.float64 if i >= 3 else np.int64)
    st = M.settings(CRITERIA, "pku")
    lag = M.two_clock_lag(sh, tab, M.scenarios([0, 1, 2]), st)
    want = {"m1_L0": [2.0, -2.0, 2], "m1_L1": [8.0, 8.0, 2], "m2_L0": [5.0, 3.0, 2], "m2_L1": [16.0, 16.0, 2]}
    ok = all(np.allclose(lag[k][:2], v[:2]) and lag[k][2] == v[2] for k, v in want.items())
    check("two-clock lag: row per age, age 0 from par_sync of k = 1, population moving at k = 1", ok, str(lag))


def test_rankings():
    nan = float("nan")
    r0 = M.rank_cells({"A": 0.9, "B": 0.8, "C": 0.7, "D": nan}, True)
    r1 = M.rank_cells({"A": 0.6, "B": 0.75, "C": 0.65}, True)
    check("rank_cells: higher first, non-finite unranked", r0["order"] == ["A", "B", "C"] and r0["unranked"] == ["D"]
          and r0["rank"] == {"A": 1, "B": 2, "C": 3})
    ch = M.ranking_change(r0, r1)
    check("ranking change detected with swapped pairs and Kendall tau",
          ch["changed"] and ch["swapped_pairs"] == [["A", "B"], ["A", "C"]] and close(ch["kendall_tau"], -1.0 / 3.0)
          and ch["moved"] == {"A": [1, 3], "B": [2, 1], "C": [3, 2]}, str(ch))
    same = M.ranking_change(r0, M.rank_cells({"A": 0.5, "B": 0.4, "C": 0.3, "E": 0.99}, True))
    check("unchanged order is not a change (cells ranked in both only)",
          not same["changed"] and same["swapped_pairs"] == [] and same["kendall_tau"] == 1.0 and same["n_cells"] == 3)
    lag = M.rank_cells({"A": 10.0, "B": 5.0}, False)
    rev = M.ranking_change(M.rank_cells({"A": 1.0, "B": 2.0}, False), lag)
    check("lag ranking lower first; a full reversal has tau -1", lag["order"] == ["B", "A"] and rev["changed"]
          and rev["kendall_tau"] == -1.0)
    check("ties ordered by cell name", M.rank_cells({"B": 1.0, "A": 1.0}, True)["order"] == ["A", "B"])
    iv = lambda x: {"est": x}  # noqa: E731
    docs = {"A": {"two_clock": {"m1_L0": {"AP50": iv(0.9), "lag_abs_ms": iv(2.0)},
                                "m1_L1": {"AP50": iv(0.7), "lag_abs_ms": iv(20.0)}}},
            "B": {"two_clock": {"m1_L0": {"AP50": iv(0.8), "lag_abs_ms": iv(3.0)},
                                "m1_L1": {"AP50": iv(0.75), "lag_abs_ms": iv(5.0)}}}}
    rk, chg = M.rankings(docs)
    check("rankings per scenario and changes relative to m1_L0",
          rk["m1_L0"]["AP50"]["order"] == ["A", "B"] and rk["m1_L1"]["AP50"]["order"] == ["B", "A"]
          and chg["m1_L1"]["AP50"]["changed"] and chg["m1_L1"]["lag"]["changed"] and "m1_L0" not in chg
          and rk["m1_L1"]["lag"]["order"] == ["B", "A"], json.dumps(chg))


def hand_shard(rec="hand_test_normal"):
    """8 frames at 40 ms with labels on every frame: A (track 0) from frame 0; B (track 1) first labelled at frame 6;
    C (track 2, 3x3 px, below the 5 px size filter) and D (track 3, lab_eval 0) also from frame 6. Decisions t = 6, 7.
    Passes: t = 6 sync (A, B), lag 1 (A, B at score 0.1, B shifted 20 px), lag 2 (A); lag 3 not run. t = 7 sync (A, B),
    lag 1 (A, B), lag 2 run but empty, lag 3 (A, B)."""
    T, iv = 8, 40000
    us = np.arange(T, dtype=np.int64) * iv
    A_ = lambda f: [50.0 + f, 50.0, 80.0 + f, 80.0]  # noqa: E731
    B_ = [150.0, 100.0, 180.0, 130.0]
    C_ = [250.0, 200.0, 253.0, 203.0]
    D_ = [300.0, 20.0, 330.0, 50.0]
    boxes, cls, trk, ev = [], [], [], []
    for f in range(T):
        b, c, tr, e = [A_(f)], [0], [0], [1]
        if f >= 6:
            b += [B_, C_, D_]
            c += [1, 2, 0]
            tr += [1, 2, 3]
            e += [1, 1, 0]
        boxes.append(np.array(b))
        cls.append(np.array(c))
        trk.append(np.array(tr))
        ev += e
    labels = schema.make_labels(us, boxes, cls, trk, frame_us=us)
    labels["frame_idx"] = np.arange(T, dtype=np.int32)
    labels["eval"] = np.array(ev, np.int8)
    dec = np.zeros(T, np.int8)
    dec[6:] = 1
    labels["decision"] = dec
    meta = dict(frame_interval_us=iv, mode="step", ks=[1, 2, 3], stride=1, img_hw=[260, 346], host="hand",
                dataset="pku")
    w = schema.ShardWriter("hand", rec, num_classes=3, meta=meta)
    Bs = [170.0, 100.0, 200.0, 130.0]
    passes = {6: [("sync", 0, [A_(6), B_], [0.9, 0.9]), ("lag", 1, [A_(5), B_, Bs], [0.9, 0.1, 0.9]),
                  ("lag", 2, [A_(4)], [0.9])],
              7: [("sync", 0, [A_(7), B_], [0.9, 0.9]), ("lag", 1, [A_(6), B_], [0.9, 0.9]), ("lag", 2, [], []),
                  ("lag", 3, [A_(4), B_], [0.9, 0.9])]}
    for t in (6, 7):
        for arm, k, b, s in passes[t]:
            w.add_dets(t, np.array(b, float).reshape(-1, 4), np.array(s, float), np.zeros(len(s), int), arm=arm, k=k)
    arrs = w.arrays(labels)
    sh = dict((k, v) for k, v in arrs.items() if k != "meta")
    sh["meta"] = json.loads(str(arrs["meta"]))
    return sh


def test_new_objects():
    sh = hand_shard()
    st = M.settings(CRITERIA, "pku")
    check("settings (criteria version 2): the monitor's label IoU is label.association.fallback_iou = 0.5, the "
          "version-1 label rule kept for this non-gating monitor; label.match_iou is gone",
          st["label_match_iou"] == 0.5 == CRITERIA["label"]["association"]["fallback_iou"]
          and "match_iou" not in CRITERIA["label"] and M.CRITERIA_SCHEMA == CRITERIA["schema"] == "xcal.criteria.v2")
    counts, diag = M.new_object_recall(sh, [1, 2, 3], st)
    want = {"k1": [1, 0, 1], "k2": [2, 0, 2], "k3": [1, 1, 1]}
    check("new-object recall counts on the hand shard (sync hits, lag hits, new objects)", counts == want,
          "{} vs {}".format(counts, want))
    st_low = dict(st, score_min=0.05)
    c_low, _ = M.new_object_recall(sh, [1], st_low)
    check("a lag detection below score_min does not count; above it, it does", c_low["k1"] == [1, 1, 1])
    st_iou = dict(st, label_match_iou=0.15, score_min=0.5)
    c_iou, _ = M.new_object_recall(sh, [1], st_iou)
    check("a shifted lag detection counts only when the IoU threshold allows it", c_iou["k1"] == [1, 1, 1])
    summ = M.recording_summary(sh, "pku", CRITERIA)
    check("recording_summary on a shard without rows: recall sums, no row pairs, AP on frames with every pass",
          summ["recall"] == want and summ["diag"]["row_pairs"] == 0 and summ["ap_info"]["n_common_frames"] == 1
          and summ["ap_info"]["ap_ages"] == [0, 1, 2, 3] and summ["meta"]["ks"] == [1, 2, 3], str(summ["ap_info"]))
    recs = dict(("r{}".format(i), counts["k2"]) for i in range(3))
    rs = M.ratio_iv(dict((r, (v[0], v[2])) for r, v in recs.items()))
    rl = M.ratio_iv(dict((r, (v[1], v[2])) for r, v in recs.items()))
    dd = M.diff_iv(recs)
    check("new-object recall jackknife over recordings: sync 1, lag 0, lag - sync -1",
          rs["est"] == 1.0 and rl["est"] == 0.0 and dd["est"] == -1.0 and dd["status"] == "ok" and dd["n"] == 6)
    scen = M.scenarios([0, 1])
    both = M.age_counts(sh, scen)
    even = M.age_counts(sh, scen, P={6: {(M.SYNC, 0): np.zeros(0, np.int64)}})
    check("age counts per scenario; decision frames of one parity (stride 2) leave an age empty",
          both["m2_L0"] == {0: 1, 1: 1} and even["m2_L0"] == {0: 1, 1: 0} and even["m1_L1"] == {1: 1})
    check("cell roles from the criteria", M.cell_role(CRITERIA, "x_cafr_fix2_s0") == "primary"
          and M.cell_role(CRITERIA, "era_pku_s0") == "negative_control"
          and M.cell_role(CRITERIA, "era_dsec_hr") == "exploratory" and M.cell_role(CRITERIA, "synA") == "other")


def test_det_cases():
    """Detection-score AUROC on edited synthetic shards (step and persistent): lag-1 scores equal to the sync score
    (ties: 0.5), lag-3 scores above it (0.0), every lag-2 detection removed while the passes stay stored in det_frames
    (empty passes: no det_score pair, every sync detection a miss with lag score 0 in det_score_or_miss: 1.0)."""
    from p11 import analysis as A
    st = M.settings(CRITERIA, "pku")
    res, info = {}, []
    for mode in ("step", "persistent"):
        tot = {}
        for sh in synth.synth_cell("dc", 3, 71, n_obj=8, T=40, arms=("sync", "lag"), ks=(1, 2, 3), with_dets=True,
                                   fp_per_frame=0, mode=mode):
            sh = dict(sh)
            a, k = sh["det_arm"].astype(int), sh["det_k"].astype(int)
            score = sh["det_score"].copy()
            score[(a == M.LAG) & (k == 1)] = score[a == M.SYNC][0]
            score[(a == M.LAG) & (k == 3)] = 0.95
            sh["det_score"] = score
            keep = ~((a == M.LAG) & (k == 2))
            for key in ("det_t_idx", "det_box", "det_score", "det_cls", "det_arm", "det_k"):
                sh[key] = sh[key][keep]
            sums, _ = M.det_confidence(sh, A.measure(sh), [1, 2, 3], st)
            for key, v in sums.items():
                acc = tot.setdefault(key, [0.0, 0])
                acc[0] += v[0]
                acc[1] += v[1]
        rate = dict((key, (v[0] / v[1], v[1])) for key, v in tot.items() if "|all|" in key)
        res[mode] = (rate.get("k1|all|det_score", (None, 0))[0] == 0.5 and rate["k1|all|det_score"][1] > 0
                     and "k2|all|det_score" not in rate and rate.get("k2|all|det_score_or_miss", (None, 0))[0] == 1.0
                     and rate.get("k3|all|det_score", (None, 0))[0] == 0.0)
        info.append("{}: {}".format(mode, dict((key, round(v[0], 3)) for key, v in sorted(rate.items()))))
    check("det-score AUROC: ties 0.5, higher lag score 0.0, empty lag passes only misses (step and persistent)",
          all(res.values()), "; ".join(info))


def test_robustness():
    """Persistent streams with per-stream withheld passes, step passes with withheld and events_withheld, rows without
    objectness (CAFR) and shards without detections."""
    st_ok = True
    info = []
    per = synth.synth_cell("per", 3, 51, n_obj=8, T=40, arms=("sync", "lag", "withheld"), ks=(1, 2), mode="persistent",
                           with_dets=True)
    ew = synth.synth_cell("ew", 3, 52, n_obj=8, T=40, arms=("sync", "lag", "withheld", "events_withheld"), ks=(1, 2),
                          mode="stateless", with_dets=True)
    for s in ew:
        s["objness"] = np.full_like(s["objness"], np.nan)
    nod = synth.synth_cell("nod", 3, 53, n_obj=8, T=40, arms=("sync", "lag"), ks=(1, 2), with_dets=False)
    docs = {}
    for name, shards in (("per", per), ("ew", ew), ("nod", nod)):
        outs = sorted([M.recording_summary(sh, "pku", CRITERIA) for sh in shards], key=lambda r: r["rec"])
        res = dict((k, M.ap_jackknife(v)) for k, v in M.cell_tables(outs).items() if v is not None)
        docs[name] = M.cell_summary(outs, res, "pku", CRITERIA)
    p, e, n = docs["per"], docs["ew"], docs["nod"]
    sig = lambda d, kk, s: d["confidence"][kk]["all"][s]  # noqa: E731
    st_ok &= p["mode"] == "persistent" and p["ap_by_age"]["2"] is not None and sig(p, "k2", "det_score")["est"] == 1.0
    info.append("persistent {}".format(sig(p, "k2", "det_score")["est"]))
    st_ok &= sig(e, "k2", "objectness")["n"] == 0 and sig(e, "k2", "top_prob")["est"] == 1.0
    info.append("nan objectness n={}".format(sig(e, "k2", "objectness")["n"]))
    st_ok &= all(v is None for v in n["ap_by_age"].values()) and sig(n, "k2", "det_score")["n"] == 0 \
        and sig(n, "k2", "top_prob")["est"] == 1.0 and n["two_clock"]["m1_L1"]["mAP"] is None \
        and n["two_clock"]["m1_L1"]["lag_ms"]["n"] > 0
    rk, _ = M.rankings({"nod": n})
    st_ok &= rk["m1_L0"]["AP50"]["unranked"] == ["nod"] and rk["m1_L0"]["lag"]["order"] == ["nod"]
    check("persistent streams, withheld / events_withheld passes, nan objectness and shards without detections",
          bool(st_ok), "; ".join(info))


def test_merge(tmp):
    shards = synth.synth_cell("mrg", 3, 41, n_obj=6, T=40, arms=("sync", "lag"), ks=(1, 2), with_dets=True)
    shards.sort(key=lambda s: s["meta"]["rec"])
    st = M.settings(CRITERIA, "pku")
    scen = M.scenarios([0, 1, 2])
    per = [M.ap_tables(sh, [1, 2], st, scen)[0] for sh in shards]
    passes = [("sync", 0), ("lag", 1), ("lag", 2)]
    common = apeval.common_frames(shards, passes)
    ok_all, info = True, []
    for key, (arm, k) in (("age0", ("sync", 0)), ("age2", ("lag", 2))):
        items = apeval.image_items(shards, arm, k, frames=common, ap_filter=st["ap_filter"])
        single = apeval.match_tables(items, 3)
        merged = M.merge_tables([p[key] for p in per])
        for w in (None, {single["recs"][1]: 0.0}):
            a1, a2 = apeval.ap_from_tables(single, w), apeval.ap_from_tables(merged, w)
            same = all(a1[m] == a2[m] for m in ("mAP", "AP50", "AP75")) and a1["per_class"] == a2["per_class"] \
                and a1["n_images"] == a2["n_images"] and a1["n_gt"] == a2["n_gt"]
            ok_all &= bool(same)
            info.append("{} {}: {:.6f} {:.6f}".format(key, "loo" if w else "full", a1["mAP"], a2["mAP"]))
    scores = np.concatenate([sh["det_score"][(sh["det_arm"] == 0) & (sh["det_score"] > 0.5)] for sh in shards])
    check("merged per-recording AP tables equal one match_tables call (also with ties and a zero weight)",
          ok_all and len(np.unique(scores)) == 1, "; ".join(info))
    mixed = M.merge_tables([p["m2_L0"] for p in per])
    check("scenario tables merge and score", np.isfinite(apeval.ap_from_tables(mixed)["mAP"]))


# --------------------------------------------------------------------------------------------- xmon_run.py
def run_xmon(args, env_root, local=True):
    env = dict(os.environ, P11_ROOT=env_root, PYTHONDONTWRITEBYTECODE="1")
    if local:
        env["P11_LOCAL_TEST"] = "1"
    else:
        env.pop("P11_LOCAL_TEST", None)
    p = subprocess.run([sys.executable, os.path.join(CODE, "xscripts", "xmon_run.py")] + args, cwd=CODE, env=env,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=1200)
    return p.returncode, p.stdout.decode("utf-8", "replace")


def test_xmon_run(tmp):
    root = os.path.join(tmp, "root")
    dumps = os.path.join(root, "explore", "dumps")
    synth.write_shards(synth.synth_cell("synA", 5, 31, n_obj=8, arms=("sync", "lag"), ks=(1, 2, 3, 4), lam=0.4,
                                        with_dets=True, birth_frac=0.3), dumps, "synA")
    synth.write_shards(synth.synth_cell("synB", 4, 32, n_obj=8, arms=("sync", "lag"), ks=(1, 2, 3, 4), lam=0.1,
                                        with_dets=True), dumps, "synB")
    synth.write_shards(synth.synth_cell("synD", 3, 33, n_obj=6, arms=("sync", "lag"), ks=(1, 2, 3), lam=0.4,
                                        with_dets=True), dumps, "synD")
    with open(os.path.join(dumps, "synB", "rec9_test_normal.npz"), "wb") as f:
        f.write(b"this is not an npz file")
    cfg = dict(schema="xcal.explore.v1", roots=dict(dumps="explore/dumps", results="explore/results",
                                                    registration="explore/registration"),
               analysis_cells=dict(synA=dict(dumps="explore/dumps", dataset="pku", host="synth"),
                                   synB=dict(dumps="explore/dumps", dataset="pku", host="synth"),
                                   synD=dict(dumps="explore/dumps", dataset="dsec", host="synth"),
                                   synE=dict(dumps="explore/dumps", dataset="pku", host="synth")))
    exp = os.path.join(tmp, "explore_test.yaml")
    with open(exp, "w", encoding="utf-8", newline="\n") as f:
        yaml.safe_dump(cfg, f, sort_keys=True)
    base = ["--explore-config", exp]

    rc, txt = run_xmon(base + ["--out", os.path.join(tmp, "out_noreg"), "--workers", "1"], root)
    check("xmon_run refuses without a registration", rc == 1 and "[!]" in txt and "registration" in txt, txt[-300:])
    rc, txt = run_xmon(base + ["--registration", os.path.join(tmp, "no_such_reg"), "--out",
                               os.path.join(tmp, "out_noreg2")], root)
    check("xmon_run refuses a missing --registration folder", rc == 1 and "no registration folder" in txt, txt[-300:])
    bad_reg = os.path.join(root, "explore", "registration", "xcal_20261127_000000")
    os.makedirs(bad_reg)
    rc, txt = run_xmon(base + ["--out", os.path.join(tmp, "out_badreg")], root)
    check("xmon_run refuses a registration that does not verify (newest xcal_* by default)",
          rc == 1 and "does not verify" in txt and not os.path.exists(os.path.join(tmp, "out_badreg")), txt[-300:])
    rc, txt = run_xmon(base + ["--no-registration-check", "--out", os.path.join(tmp, "out_nolocal")], root,
                       local=False)
    check("xmon_run refuses --no-registration-check without P11_LOCAL_TEST=1", rc == 1 and "[!]" in txt, txt[-300:])
    rc, txt = run_xmon(base + ["--no-registration-check", "--cells", "nosuch", "--out",
                               os.path.join(tmp, "out_unknown")], root)
    check("xmon_run refuses an unknown cell", rc == 1 and "unknown cells" in txt, txt[-300:])
    busy = os.path.join(tmp, "out_busy")
    os.makedirs(busy)
    with open(os.path.join(busy, "keep.txt"), "w") as f:
        f.write("x")
    rc, txt = run_xmon(base + ["--no-registration-check", "--cells", "synA", "--out", busy], root)
    check("xmon_run refuses a non-empty --out", rc == 1 and "not an empty folder" in txt, txt[-300:])
    crit_v1 = os.path.join(tmp, "criteria_v1_schema.yaml")
    with open(os.path.join(CODE, "config", "xcal_criteria.yaml"), "rb") as f:
        raw_crit = f.read()
    with open(crit_v1, "wb") as f:
        f.write(raw_crit.replace(b"schema: xcal.criteria.v2", b"schema: xcal.criteria.v1"))
    rc, txt = run_xmon(base + ["--no-registration-check", "--criteria", crit_v1, "--cells", "synA", "--out",
                               os.path.join(tmp, "out_v1crit")], root)
    check("xmon_run refuses criteria of another schema (xcal.criteria.v1; this code reads criteria version 2)",
          rc == 1 and "xcal.criteria.v2" in txt and not os.path.exists(os.path.join(tmp, "out_v1crit")), txt[-300:])

    out2 = os.path.join(tmp, "out_w2")
    rc, txt = run_xmon(base + ["--no-registration-check", "--cells", "synA,synB,synD", "--workers", "2", "--out",
                               out2], root)
    check("xmon_run (workers 2) on synthetic shards exits 0", rc == 0, txt[-1500:])
    out1 = os.path.join(tmp, "out_w1")
    rc1, txt1 = run_xmon(base + ["--no-registration-check", "--workers", "1", "--out", out1], root)
    check("xmon_run (workers 1, default cells) exits 0", rc1 == 0, txt1[-1500:])
    if rc != 0 or rc1 != 0:
        return
    with open(os.path.join(out2, "xmon.json"), encoding="utf-8") as f:
        d2 = json.load(f)
    with open(os.path.join(out1, "xmon.json"), encoding="utf-8") as f:
        d1 = json.load(f)
    check("xmon.md written", os.path.isfile(os.path.join(out2, "xmon.md")) and os.path.getsize(
        os.path.join(out2, "xmon.md")) > 500)
    top = ("schema", "created", "code_root", "registration", "criteria_sha256", "explore_config_sha256", "workers",
           "settings", "cells", "cells_skipped", "rankings", "ranking_changes")
    check("xmon.json top-level keys and schema", all(k in d2 for k in top) and d2["schema"] == "xmon.v1"
          and d2["registration"]["verified"] is False and d2["workers"] == 2)
    check("default cells: PKU cells with shards only (dsec cell and cell without shards left out)",
          sorted(d1["cells"]) == ["synA", "synB"] and "synE" in d1["cells_skipped"] and "synD" not in d1["cells"])
    same = all(d1["cells"][c] == d2["cells"][c] for c in ("synA", "synB"))
    check("workers 1 and workers 2 give identical cell results", same)
    A_, B_, D_ = d2["cells"]["synA"], d2["cells"]["synB"], d2["cells"]["synD"]
    keys = ("dataset", "host", "mode", "interval_ms", "stride", "ks", "n_recordings", "failed_recordings",
            "confidence", "ap_by_age", "two_clock", "new_object_recall", "diag")
    check("cell keys", all(k in A_ for k in keys), str(sorted(A_)))
    check("corrupt shard reported and excluded", len(B_["failed_recordings"]) == 1 and B_["n_recordings"] == 4
          and B_["failed_recordings"][0]["file"] == "rec9_test_normal.npz" and "[!]" in txt,
          str(B_["failed_recordings"]))
    # confidence monitors: the synthetic detector lowers the class probability with age and keeps objectness
    exact, n_ok, info = True, 0, []
    want = {"objectness": 0.5, "top_prob": 1.0, "neg_entropy": 1.0, "det_score": 1.0, "det_score_or_miss": 1.0}
    for cname in ("synA", "synB", "synD"):
        for kk, byst in d2["cells"][cname]["confidence"].items():
            for s, sig in byst.items():
                for name, iv in sig.items():
                    if iv["n"] > 0:
                        good = iv["est"] == want[name]
                        exact &= good
                        if not good:
                            info.append("{} {} {} {}: {}".format(cname, kk, s, name, iv["est"]))
                    n_ok += iv["status"] == "ok"
    check("paired AUROC on synthetic shards: objectness 0.5 (unchanged), class signals and det scores 1.0",
          exact and n_ok >= 20, "; ".join(info[:5]) + " ok={}".format(n_ok))
    ap = A_["ap_by_age"]
    check("AP by age: jackknife ok, mAP falls with frame age",
          all(ap[a]["mAP"]["status"] == "ok" for a in ap) and ap["0"]["mAP"]["est"] > ap["4"]["mAP"]["est"]
          and ap["4"]["mAP_minus_sync"]["est"] < 0, str({a: ap[a]["mAP"]["est"] for a in ap}))
    tc = A_["two_clock"]
    check("two-clock scenarios: eight for lags 1..4, seven for lags 1..3",
          list(tc) == ["m1_L0", "m1_L1", "m2_L0", "m2_L1", "m3_L0", "m3_L1", "m4_L0", "m4_L1"]
          and list(D_["two_clock"]) == ["m1_L0", "m1_L1", "m2_L0", "m2_L1", "m3_L0", "m3_L1", "m4_L0"])
    check("two-clock m1_L0 equals the sync AP and m1_L1 the age-1 AP",
          tc["m1_L0"]["mAP"]["est"] == ap["0"]["mAP"]["est"] and tc["m1_L1"]["AP50"]["est"] == ap["1"]["AP50"]["est"])
    check("two-clock age counts: m2_L0 mixes ages 0 and 1", all(v > 0 for v in tc["m2_L0"]["age_counts"].values())
          and tc["m2_L0"]["ages_missing"] == [], str(tc["m2_L0"]["age_counts"]))
    la, lb = tc["m1_L1"]["lag_ms"]["est"], B_["two_clock"]["m1_L1"]["lag_ms"]["est"]
    l0a, l0b = tc["m1_L0"]["lag_ms"]["est"], B_["two_clock"]["m1_L0"]["lag_ms"]["est"]
    check("two-clock lag: age 1 = lam * 40 ms (16 and 4 ms), age 0 near 0",
          14.0 <= la <= 18.0 and 2.0 <= lb <= 6.0 and abs(l0a) < 2.0 and abs(l0b) < 2.0,
          "{:.2f} {:.2f} {:.2f} {:.2f}".format(la, lb, l0a, l0b))
    check("ranking by lag at m1_L1: the low-trust cell first",
          d1["rankings"]["m1_L1"]["lag"]["order"] == ["synB", "synA"], str(d1["rankings"]["m1_L1"]["lag"]))
    check("ranking changes reported for every scenario except m1_L0",
          sorted(d1["ranking_changes"]) == sorted(k for k in tc if k != "m1_L0")
          and all("changed" in v["AP50"] and "changed" in v["lag"] for v in d1["ranking_changes"].values()))
    nr = A_["new_object_recall"]
    check("new-object recall on synthetic shards (detector sees new objects in every pass)",
          all(nr[k]["n_new"] > 0 and nr[k]["recall_sync"]["est"] >= 0.9 for k in nr)
          and all(abs(nr[k]["lag_minus_sync"]["est"]) <= 0.1 for k in nr), str({k: nr[k]["n_new"] for k in nr}))
    check("DSEC cell: ages 0..3 and its own AP filter", sorted(D_["ap_by_age"]) == ["0", "1", "2", "3"]
          and d2["settings"]["dsec"]["ap_filter"]["min_diag"] == 30.0)
    out3 = os.path.join(tmp, "out_recs")
    rc, txt = run_xmon(base + ["--no-registration-check", "--cells", "synA", "--recs",
                               "rec0_test_normal,rec2_test_motion_blur", "--workers", "1", "--out", out3], root)
    ok = rc == 0
    if ok:
        with open(os.path.join(out3, "xmon.json"), encoding="utf-8") as f:
            d3 = json.load(f)
        ok = d3["cells"]["synA"]["n_recordings"] == 2 and d3["recs_filter"] == ["rec0_test_normal",
                                                                                "rec2_test_motion_blur"] \
            and d3["cells"]["synA"]["confidence"]["k4"]["all"]["top_prob"]["status"] == "insufficient"
    check("--recs restricts the recordings (2 recordings: jackknife insufficient)", ok, txt[-600:])


def main(tmp):
    os.makedirs(tmp, exist_ok=True)
    test_compile(tmp)
    test_auroc()
    test_signals()
    test_matching()
    test_scenarios()
    test_rankings()
    test_new_objects()
    test_det_cases()
    test_robustness()
    test_merge(tmp)
    test_xmon_run(tmp)
    print("SELFTEST xmon", "FAILED: " + ", ".join(FAILS) if FAILS else "ALL PASSED", flush=True)
    return 1 if FAILS else 0


if __name__ == "__main__":
    os.environ.setdefault("P11_LOCAL_TEST", "1")
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "."))
