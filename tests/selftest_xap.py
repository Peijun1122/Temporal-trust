"""Self-test of the xap analysis (xcal/aprec.py, xscripts/xap_run.py; exploratory, not a gate): mAP and AP50 of
stale-frame detections before and after the label-free box correction, on synthetic shards with planted truths
(tests/xcal_synth.py). Checks:
  units   internal-delay sources and refusals, probed reference ages, the step-4 shift F(a, b_a) - F(mu, b_mu) against
          xcal.timing.prepare_eval and apply_model (mu 0, 2 and 1.25), the label-free shard view;
  pass 1  lam_sums_shard equals the lam_sums of xcal.timing.recording_stats (stride 2 with withheld passes, and
          persistent), and the age-0 tracks have the vA of the sync tracks;
  (a)     high trust (xcal_synth.HIGH_TRUST: lam 0.95, square boxes 18-26 px; planted 0 ms; per-frame rho 0.15-0.25,
          detection noise 0.2 px, stride 1, persistent streams, a 390 x 520 image so that the tracks are long): mAP at
          age 4 at least 20 points below the sync mAP, the correction recovers at least half of that loss, age 0 is
          unchanged, and the AP before the correction equals the AP by frame age of xcal.monitor on the
          same shards;
  (b)     low trust (lam 0.05, slow objects with per-frame rho 0.01-0.05, noise 0.5 px, stride 2): |mAP after - before|
          <= 0.5 points at every age;
  (c)     planted 80 ms (mu = 2, the scene of (a)): the correction moves ages 0, 1, 3, 4 toward age 2 (median distance
          to the nearest age-2 detection at the same decision time shrinks) and raises their mAP; age 2 unchanged;
  (d)     cross-fit: the folds are p11.crossfit.fold_map (2 folds, seed 20261124, as xcal.timing.correction_block),
          each recording's Lam equals xcal.timing.fit_model on the other fold, perturbing its own fold leaves it
          unchanged and perturbing the other fold changes it;
  (e)     no label use: permuted labels and deleted labels (emptied or removed) leave every corrected box and the
          label-free sums bit-identical;
  (f)     xap_run.py: refusals (no registration, a missing or unverified registration, --no-registration-check
          without P11_LOCAL_TEST=1, an unknown cell, criteria of another schema, a non-empty or existing --out), a run
          with workers 2 (default cells: every analysis cell with shards; the internal-delay sources criteria,
          explore config and default; a DSEC cell; a corrupt shard reported and excluded), one write of xap.json and
          xap.md (counted in-process with workers 1, identical results), and the CLI numbers equal the library's.
  (g)     variants (step 7): causal_slope is the least-squares slope of up to 4 earlier centres, equals vA with two,
          stops at a gap and has a smaller spread than vA on noisy tracks; in_support checks the a and mu terms;
          v1 repeats the top-level keys; on fast objects support equals v1 and smooth_support also recovers half of
          the age-4 loss; on slow objects support and smooth_support move only detections inside the support; low
          trust and label independence hold for every variant; xap.json (schema xap.v2) and xap.md carry the variants.
The x11 stage xap (dry-run command, token refusal) is checked in tests/selftest_x11.py.

Run: P11_LOCAL_TEST=1 python tests/selftest_xap.py <new empty tmpdir>   (numpy and PyYAML only; no detector, no torch)
Writes only below the tmp folder; fixed seeds; about three minutes on a laptop.
"""
import sys

sys.dont_write_bytecode = True  # the imports below never write __pycache__ into the code tree

import ast  # noqa: E402
import contextlib  # noqa: E402
import importlib.util  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import py_compile  # noqa: E402
import subprocess  # noqa: E402

import numpy as np  # noqa: E402
import yaml  # noqa: E402

CODE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, CODE)
from p11 import crossfit, guard, schema  # noqa: E402
from tests import xcal_synth  # noqa: E402
from xcal import aprec, monitor, timing  # noqa: E402

FILES = ("xcal/aprec.py", "xscripts/xap_run.py", "tests/selftest_xap.py")
XAP = os.path.join(CODE, "xscripts", "xap_run.py")
with open(os.path.join(CODE, "config", "xcal_criteria.yaml"), encoding="utf-8") as _f:
    CRIT = yaml.safe_load(_f)
S_PKU = aprec.settings(CRIT, "pku")
PARAMS, ST, LEVEL = S_PKU["params"], S_PKU["st"], S_PKU["level"]
SYNC, LAG = schema.ARMS["sync"], schema.ARMS["lag"]
LABEL_OBJECTS = ("lab_t_idx", "lab_row", "lab_box", "lab_cls", "lab_track", "lab_track_probe", "lab_eval",
                 "lab_decision", "lab_ign_box", "lab_ign_t_idx")
HT = dict(xcal_synth.HIGH_TRUST)
SCENE_A = dict(HT, rho_range=(0.15, 0.25), noise_px=0.2, stride=1, mode="persistent", arms=("sync", "lag"),
               hw=(390, 520))
SCENE_B = dict(lam=0.05, rho_range=(0.01, 0.05), noise_px=0.5, stride=2, mode="stateless", arms=("sync", "lag"))
FAILS = []


def check(name, cond, info=""):
    info = str(info) if info not in ("", None) else ""
    if cond and ("\n" in info or len(info) > 400):  # a passing check needs no long diagnostics
        info = ""
    print(("PASS " if cond else "FAIL ") + name + ("  ({})".format(info) if info else ""), flush=True)
    if not cond:
        FAILS.append(name)


def pts(x):
    return "n/a" if x is None or not np.isfinite(x) else "{:.1f}".format(100.0 * x)


# ----------------------------------------------------------------------------------------------- helpers
def analyse(shards, mu, settings=S_PKU):
    """The xap pipeline in-process (as xap_run.py wires it with a pool): pass 1, cross-fit, pass 2, merge, jackknife,
    cell summary. Returns (doc, lam_by_rec, fold models, pass-2 results)."""
    p = settings["params"]
    lam = dict((sh["meta"]["rec"], aprec.lam_sums_shard(sh, p)) for sh in shards)
    ks = sorted(set(k for r in lam.values() for k in r["meta"]["ks"]))
    lam_by_rec = dict((r, v["lam_sums"]) for r, v in lam.items())
    fm = aprec.fold_models(lam_by_rec, ks, p, settings["n_folds"], settings["seed"])
    outs = [aprec.recording_ap(sh, p, settings["st"], fm["by_rec"][sh["meta"]["rec"]]["Lam"], mu,
                               rec=sh["meta"]["rec"]) for sh in shards]
    ap = dict((key, monitor.ap_jackknife(t)) for key, t in aprec.merge_cell(outs).items())
    return aprec.cell_summary(outs, ap, mu, settings["level"]), lam_by_rec, fm, outs


def est(doc, age, metric="mAP", part="before"):
    iv = doc["ages"][str(age)][metric][part]
    return float("nan") if iv is None else iv["est"]


def test_compile(tmp):
    bad = []
    for rel in FILES:
        path = os.path.join(CODE, rel)
        try:
            py_compile.compile(path, cfile=os.path.join(tmp, "_pyc", rel.replace("/", "_") + "c"), doraise=True)
            with open(path, "rb") as f:
                raw = f.read()
            ast.parse(raw.decode("utf-8"), feature_version=(3, 8))
            if b"\r" in raw:
                bad.append("{}: CR line ending".format(rel))
            long_ = [i + 1 for i, ln in enumerate(raw.decode("utf-8").splitlines()) if len(ln) > 120]
            if long_:
                bad.append("{}: lines over 120 characters {}".format(rel, long_[:5]))
        except Exception as e:  # noqa: BLE001
            bad.append("{}: {}".format(rel, e))
    check("py_compile, Python 3.8 grammar, LF only and lines <= 120 characters of the xap files", not bad,
          "; ".join(bad))


# ----------------------------------------------------------------------------------------------- units
def test_units():
    crit = {"correction_internal_delay_frames": {"cA": 2, "cB": 1.25}}
    got = [aprec.internal_delay("cA", crit, {"internal_delay_frames": 1}),
           aprec.internal_delay("cB", crit, None),
           aprec.internal_delay("cC", crit, {"internal_delay_frames": 1}),
           aprec.internal_delay("cD", crit, {"dumps": "x"})]
    bad = 0
    for val in (-1, "x", float("nan")):
        try:
            aprec.internal_delay("cE", {}, {"internal_delay_frames": val})
        except ValueError:
            bad += 1
    check("internal delay: criteria first, then the explore config's internal_delay_frames, else 0; bad values "
          "refused", got == [(2.0, "criteria"), (1.25, "criteria"), (1.0, "explore_config"), (0.0, "default")]
          and bad == 3, got)
    ks = [1, 2, 3, 4]
    probs = [aprec.mu_problem(mu, k) for mu, k in ((0, ks), (2, ks), (1.25, ks), (4, ks), (5, ks), (2, [1, 3]),
                                                   (2.5, [1, 2]))]
    check("reference ages: mu 0, 2, 1.25, 4 usable with lags 1..4; 5, 2 without lag 2 and 2.5 without lag 3 refused",
          probs[:4] == [None] * 4 and all(isinstance(p, str) for p in probs[4:])
          and aprec.reference_age(2.0, [0, 1, 2]) == 2 and aprec.reference_age(1.25, [0, 1, 2]) is None, probs)
    # the step-4 shift against xcal.timing.prepare_eval and apply_model (kind 'table')
    rng = np.random.default_rng(20261127)
    T, edges, nb, n = 40.0, PARAMS["rho_bin_edges"], len(PARAMS["rho_bin_edges"]), 40
    worst = 0.0
    for mu in (0.0, 2.0, 1.25):
        Lam = rng.uniform(-0.5, 1.5, (5, nb))
        Lam[0] = 0.0
        vA = rng.normal(0.0, 0.2, (n, 2))
        s_hat = rng.uniform(8.0, 40.0, n)
        ages_all, A = timing.eval_ages(mu, [1, 2, 3, 4])
        cols = dict((c, []) for c in timing.EVAL_COLUMNS)
        for i in range(n):
            for a in ages_all:
                for c, v in (("t_idx", i), ("obj", 0), ("k", a), ("ckx", 0.0), ("cky", 0.0), ("c0x", 0.0),
                             ("c0y", 0.0), ("clabx", 0.0), ("claby", 0.0), ("ux", 1.0), ("uy", 0.0), ("speed", 1.0),
                             ("rho", 0.3), ("s", 20.0), ("fast", True), ("small", False), ("moving", True),
                             ("vAx", vA[i, 0]), ("vAy", vA[i, 1]), ("vSx", vA[i, 0]), ("vSy", vA[i, 1]),
                             ("s_hat", s_hat[i])):
                    cols[c].append(v)
        rows = dict((c, np.asarray(v)) for c, v in cols.items())
        prep = timing.prepare_eval(rows, mu, ages_all, A, T, edges)
        stamp = timing.apply_model({"kind": "table", "Lam": Lam}, prep)["stamp"]
        for a in A:
            dF, _, _ = aprec.frame_shift(Lam, a, mu, vA, s_hat, T, edges)
            want = stamp[ages_all.index(a)]
            worst = max(worst, abs(float(dF.sum() * T) - float(want)) / max(abs(float(want)), 1e-9))
    check("step-4 shift (F(a, b_a) - F(mu, b_mu)) T equals xcal.timing.apply_model on prepare_eval rows (mu 0, 2, "
          "1.25; bins included)", worst < 1e-12, "max relative difference {:.2e}".format(worst))
    sh = {"meta": {}, "lab_us": 1, "lab_box": 2, "lab_t_idx": 3, "det_box": 4, "arm": 5, "lab_frame_idx": 6}
    view = aprec.label_free_view(sh)
    check("label_free_view keeps meta, det_* and the decision clock only",
          sorted(view) == ["det_box", "lab_frame_idx", "lab_us", "meta"], sorted(view))
    test_variant_units()


def test_variant_units():
    from xcal import tracks
    T = 40.0
    pos = np.arange(8)
    c = np.stack([pos * 1.0, pos * 0.5], 1)  # 1 px and 0.5 px per frame
    t = pos * T
    vm = aprec.causal_slope(pos, np.zeros(8), c, t, 1, T)
    va = tracks.speeds(pos, np.zeros(8), c, t, 1, T)["vA"]
    check("(g) causal_slope: constant velocity read exactly from up to 4 earlier detections; nan with fewer than two; "
          "equal to vA with exactly two", np.allclose(vm[5], [1.0 / T, 0.5 / T]) and np.isnan(vm[:2]).all()
          and np.allclose(vm[2], va[2]) and np.allclose(vm[7], va[7]), str(vm[:3]))
    gap = np.array([0, 1, 2, 4, 5, 6])
    vg = aprec.causal_slope(gap, np.zeros(6), np.stack([gap * 1.0, gap * 0.0], 1), gap * T, 1, T)
    check("(g) causal_slope stops at a gap in the track (positions 0-2 and 4-6: none at position 4 or 5)",
          np.isnan(vg[3:5]).all() and np.isfinite(vg[2]).all() and np.isfinite(vg[5]).all(), str(vg))
    rng = np.random.default_rng(5)
    errs_m, errs_a = [], []
    for _ in range(300):
        cc = np.stack([pos * 2.0, pos * 0.0], 1) + rng.normal(0.0, 1.0, (8, 2))
        errs_m.append(aprec.causal_slope(pos, np.zeros(8), cc, t, 1, T)[6, 0] * T - 2.0)
        errs_a.append(tracks.speeds(pos, np.zeros(8), cc, t, 1, T)["vA"][6, 0] * T - 2.0)
    ratio = float(np.std(errs_m) / np.std(errs_a))
    check("(g) on tracks with 1 px centre noise the 4-point causal speed has under 0.6 of vA's spread (no bias)",
          ratio < 0.6 and abs(float(np.mean(errs_m))) < 0.1, "spread ratio {:.2f}".format(ratio))
    v = np.array([[0.015, 0.0], [0.015, 0.0], [np.nan, 0.0], [0.03, 0.0]])
    s = np.array([20.0, 20.0, 20.0, 20.0])  # |v| T / s = 0.03 per frame (0.06 for the last row)
    got = [aprec.in_support(4, 0, v, s, T, 0.10).tolist(), aprec.in_support(4, 2, v, s, T, 0.10).tolist(),
           aprec.in_support(0, 1, v, s, T, 0.10).tolist()]
    check("(g) in_support: 4 x 0.03 = 0.12 is inside, 2 x 0.03 = 0.06 for mu 2 is not, 1 x 0.06 for mu 1 at age 0 is "
          "not, no speed is never inside", got == [[True, True, False, True], [False, False, False, True],
                                                    [False, False, False, False]], got)
    bad = None
    try:
        aprec.state_of("nosuch")
    except ValueError as e:
        bad = str(e)
    check("(g) variant names: v1 -> after, support -> after_support, smooth_support -> after_smooth_support; others "
          "refused", [aprec.state_of(x) for x in aprec.VARIANTS] == ["after", "after_support", "after_smooth_support"]
          and bad is not None and aprec.STATES == ("before", "after", "after_support", "after_smooth_support"))


def test_pass1():
    shA = xcal_synth.synth_cell("xp1", 1, 61, **dict(HT, mu=2.0, b_w=1.5, noise_px=0.5, stride=2, mode="stateless",
                                                    T=90))[0]
    shB = xcal_synth.synth_cell("xp2", 1, 62, **dict(SCENE_A, T=90))[0]
    same, vA_same, info = True, True, []
    for sh in (shA, shB):
        ref = timing.recording_stats(sh, PARAMS, debug=True)
        mine = aprec.lam_sums_shard(sh, PARAMS)
        eq = sorted(ref["lam_sums"]) == sorted(mine["lam_sums"]) and all(
            ref["lam_sums"][k] == mine["lam_sums"][k] for k in ref["lam_sums"])
        same &= eq
        tr0, dbg = aprec.age_track(sh, PARAMS, 0), ref["_debug"]
        vA_same &= bool(np.array_equal(tr0["vA"], dbg["vA"], equal_nan=True) and np.array_equal(tr0["pos"], dbg["pos"])
                        and np.array_equal(tr0["t_idx"], dbg["t_idx"]) and np.array_equal(tr0["track"], dbg["track"]))
        info.append("{} keys, fast k1 n {}".format(len(mine["lam_sums"]), mine["lam_sums"]["k1|fast"][2]))
    check("pass 1: lam_sums_shard equals the lam_sums of xcal.timing.recording_stats exactly (stride 2 with "
          "withheld passes; persistent stride 1)", same, "; ".join(info))
    check("pass 1: the age-0 tracks (age_track) carry the vA of the sync tracks of xcal.timing", vA_same)


# ----------------------------------------------------------------------------------------------- (a) to (e)
def test_high_trust():
    shards = xcal_synth.synth_cell("xap_hi", 6, 21, mu=0.0, **SCENE_A)
    doc, lam_by_rec, fm, outs = analyse(shards, 0.0)
    a0, a4 = est(doc, 0), est(doc, 4)
    rf = doc["ages"]["4"]["mAP"]["recovered_fraction"]
    d4 = doc["ages"]["4"]["mAP"]["after_minus_before"]
    check("(a) high trust, planted 0 ms: mAP at age 4 clearly below the sync mAP (at least 20 points)",
          a0 - a4 >= 0.20, "sync {} age 4 {}".format(pts(a0), pts(a4)))
    check("(a) the correction recovers at least half of the age-4 mAP loss (recovered fraction >= 0.5, jackknife "
          "ok, after - before interval above 0)",
          rf is not None and rf["status"] == "ok" and rf["est"] >= 0.5 and d4["lo"] > 0,
          "age 4 mAP {} -> {} (recovered {:.3f} [{:.3f}, {:.3f}]); AP50 {} -> {}; recovered at ages 1-3 {}".format(
              pts(a4), pts(est(doc, 4, part="after")), rf["est"], rf["lo"], rf["hi"], pts(est(doc, 4, "AP50")),
              pts(est(doc, 4, "AP50", "after")),
              ["{:.3f}".format(doc["ages"][str(a)]["mAP"]["recovered_fraction"]["est"]) for a in (1, 2, 3)]))
    b0 = doc["ages"]["0"]
    check("(a) age 0 (= mu) is unchanged: zero shift, after equals before",
          b0["mAP"]["after"]["est"] == b0["mAP"]["before"]["est"] and b0["mean_shift_px"] == 0.0
          and b0["mAP"]["recovered_fraction"] is None)
    # the AP before the correction is the AP by frame age of xcal.monitor (ap_tables, merge_tables, ap_jackknife)
    tabs = [monitor.ap_tables(sh, monitor.shard_ks(sh), ST, monitor.scenarios([0, 1, 2, 3, 4]))[0] for sh in shards]
    same = True
    for a in range(5):
        res = monitor.ap_jackknife(monitor.merge_tables([t["age%d" % a] for t in tabs]))
        for m in monitor.AP_METRICS:
            iv = monitor.values_iv(res["full"][m], res["loo"][m], LEVEL)
            mine = doc["ages"][str(a)][m]["before"]
            same &= all(iv[k] == mine[k] for k in ("est", "lo", "hi", "se", "status"))
    check("(a) mAP and AP50 before the correction equal the AP by frame age of xcal.monitor (estimate and "
          "interval)", same)
    var4 = doc["ages"]["4"]["variants"]

    def same_iv(x, y):  # NaN-safe equality of interval dicts
        return json.dumps(x, sort_keys=True, default=str) == json.dumps(y, sort_keys=True, default=str)
    v1_same = all(same_iv(doc["ages"][a]["variants"]["v1"][m][part], doc["ages"][a][m][part]) for a in doc["ages"]
                  for m in ("mAP", "AP50") for part in ("after", "after_minus_before", "recovered_fraction"))
    sup_same = all(same_iv(doc["ages"][a]["variants"]["support"][m]["after"], doc["ages"][a][m]["after"])
                   for a in doc["ages"] for m in ("mAP", "AP50"))
    rs = var4["smooth_support"]["mAP"]["recovered_fraction"]
    check("(g) variant v1 repeats the top-level keys; on fast objects (rho per frame 0.15-0.25, all inside the "
          "support) support equals v1", v1_same and sup_same)
    check("(g) smooth_support also recovers at least half of the age-4 mAP loss",
          rs is not None and rs["status"] == "ok" and rs["est"] >= 0.5,
          "recovered v1 {:.3f}, smooth_support {:.3f}".format(var4["v1"]["mAP"]["recovered_fraction"]["est"],
                                                             rs["est"] if rs else float("nan")))
    return shards, doc, lam_by_rec, fm


def test_slow_support():
    sh = xcal_synth.synth_cell("xap_slow", 1, 71, mu=0.0, **dict(HT, rho_range=(0.01, 0.05), noise_px=0.5, stride=1,
                                                                 mode="persistent", arms=("sync", "lag"),
                                                                 hw=(390, 520), T=120))[0]
    nb = len(PARAMS["rho_bin_edges"])
    Lam = np.ones((5, nb))
    Lam[0] = 0.0
    e0, T = PARAMS["rho_bin_edges"][0], timing.interval_ms(aprec.label_free_view(sh))
    clock = aprec._clock(aprec.label_free_view(sh))
    trk = dict((a, aprec.age_track(sh, PARAMS, a, clock=clock)) for a in (1, 2, 3, 4))
    ok, info = True, []
    for a in (1, 4):
        S = trk[a]
        _, p1 = aprec.correct_boxes(sh, PARAMS, Lam, 0.0, [a], variant="v1", tracks=trk)
        _, ps = aprec.correct_boxes(sh, PARAMS, Lam, 0.0, [a], variant="support", tracks=trk)
        _, pm = aprec.correct_boxes(sh, PARAMS, Lam, 0.0, [a], variant="smooth_support", tracks=trk)
        rho_a = a * np.sqrt((S["vA"] ** 2).sum(1)) * T / S["s"]
        rho_m = a * np.sqrt((S["vM"] ** 2).sum(1)) * T / S["s"]
        hs, hm, h1 = ps[a]["has"], pm[a]["has"], p1[a]["has"]
        ok &= bool(np.all(rho_a[hs] >= e0) and np.all(rho_m[hm] >= e0) and hs.sum() < h1.sum()
                   and np.all(ps[a]["shift_px"][~hs] == 0.0) and np.array_equal(hs, h1 & (rho_a >= e0)))
        info.append("age {}: v1 moves {}, support {}, smooth_support {}".format(a, int(h1.sum()), int(hs.sum()),
                                                                                int(hm.sum())))
    check("(g) slow objects (rho per frame 0.01-0.05): support and smooth_support move only detections inside the "
          "support (a |v| T / s_hat >= the first rho bin edge), fewer than v1", ok, "; ".join(info))


def test_low_trust():
    shards = xcal_synth.synth_cell("xap_lo", 6, 41, mu=0.0, **SCENE_B)
    doc, _, fm, _ = analyse(shards, 0.0)
    diffs = dict((a, doc["ages"][a]["mAP"]["after_minus_before"]["est"]) for a in doc["ages"])
    lam_k4 = [round(float(m["Lam"][4].mean()), 3) for m in fm["models"].values()]
    check("(b) low trust (lam 0.05): |mAP after - before| <= 0.5 points at every age",
          len(diffs) == 5 and all(abs(v) <= 0.005 for v in diffs.values()),
          "after - before (points) {}; mean shift age 4 {:.2f} px; mean Lam[4] per fold {}; loss at age 4 {}".format(
              dict((a, round(100.0 * v, 2)) for a, v in diffs.items()), doc["ages"]["4"]["mean_shift_px"], lam_k4,
              pts(est(doc, 0) - est(doc, 4))))
    vd = dict((v, [doc["ages"][a]["variants"][v]["mAP"]["after_minus_before"]["est"] for a in doc["ages"]])
              for v in ("support", "smooth_support"))
    check("(g) low trust: |mAP after - before| <= 0.5 points at every age for support and smooth_support too",
          all(abs(x) <= 0.005 for xs in vd.values() for x in xs),
          dict((v, [round(100.0 * x, 2) for x in xs]) for v, xs in vd.items()))


def nearest_distance(c, t_idx, ref_by_t):
    out = np.full(len(c), np.nan)
    for i in range(len(c)):
        r = ref_by_t.get(int(t_idx[i]))
        if r is not None and len(r):
            out[i] = float(np.sqrt(((r - c[i]) ** 2).sum(1)).min())
    return out


def test_planted80():
    shards = xcal_synth.synth_cell("xap_mu2", 6, 24, mu=2.0, **SCENE_A)
    doc, _, fm, _ = analyse(shards, 2.0)
    dist = dict((a, ([], [])) for a in (0, 1, 3, 4))
    for sh in shards:
        Lam = fm["by_rec"][sh["meta"]["rec"]]["Lam"]
        box_after, per = aprec.correct_boxes(sh, PARAMS, Lam, 2.0, [0, 1, 2, 3, 4])
        db = np.asarray(sh["det_box"], dtype=np.float64)
        da = np.asarray(box_after, dtype=np.float64)
        sel2 = ((np.asarray(sh["det_arm"]) == LAG) & (np.asarray(sh["det_k"]) == 2)
                & (np.asarray(sh["det_score"]) >= PARAMS["score_min"]))
        c2 = (db[sel2, :2] + db[sel2, 2:]) / 2.0
        t2 = np.asarray(sh["det_t_idx"])[sel2]
        ref = dict((int(t), c2[t2 == t]) for t in np.unique(t2))
        for a in dist:
            p = per[a]
            rows = p["row"][p["has"]]
            tt = p["t_idx"][p["has"]]
            dist[a][0].append(nearest_distance((db[rows, :2] + db[rows, 2:]) / 2.0, tt, ref))
            dist[a][1].append(nearest_distance((da[rows, :2] + da[rows, 2:]) / 2.0, tt, ref))
    med = dict((a, (float(np.nanmedian(np.concatenate(b))), float(np.nanmedian(np.concatenate(f)))))
               for a, (b, f) in dist.items())
    check("(c) planted 80 ms (mu 2): the correction moves ages 0, 1, 3, 4 toward age 2 (median distance to the "
          "nearest age-2 detection shrinks to below a quarter)", all(af < 0.25 * bf for bf, af in med.values()),
          "; ".join("age {}: {:.2f} -> {:.2f} px".format(a, bf, af) for a, (bf, af) in sorted(med.items())))
    gains = dict((a, doc["ages"][str(a)]["mAP"]["after_minus_before"]) for a in (0, 1, 3, 4))
    check("(c) and raises their mAP (after - before interval above 0)", all(g["lo"] > 0 for g in gains.values()),
          "; ".join("age {}: {} -> {}".format(a, pts(est(doc, a)), pts(est(doc, a, part="after"))) for a in gains))
    b2 = doc["ages"]["2"]
    check("(c) age 2 (= mu) unchanged and the reference of the recovered fraction",
          b2["mAP"]["after"]["est"] == b2["mAP"]["before"]["est"] and b2["mean_shift_px"] == 0.0
          and all(doc["ages"][str(a)]["mAP"]["recovered_fraction"] is not None for a in (0, 1, 3, 4)),
          "recovered " + ", ".join("{}: {:.3f}".format(a, doc["ages"][str(a)]["mAP"]["recovered_fraction"]["est"])
                                   for a in (0, 1, 3, 4)))


def test_crossfit(lam_by_rec, fm):
    recs = sorted(lam_by_rec)
    ks = [1, 2, 3, 4]
    folds = crossfit.fold_map(recs, 2, 20261124)
    check("(d) folds: p11.crossfit.fold_map(recordings, 2, 20261124), the assignment of xcal.timing.correction_block "
          "(criteria statistics.crossfit)", fm["folds"] == folds and sorted(set(folds.values())) == [0, 1]
          and int(CRIT["statistics"]["crossfit"]["n_folds"]) == 2
          and int(CRIT["statistics"]["crossfit"]["seed"]) == 20261124, folds)
    own_ok, fit_ok, other_ok, train_ok = True, True, True, True

    def halved(v):
        return dict((k, [0.5 * x[0]] + list(x[1:])) for k, x in v.items())
    for r in recs:
        f = folds[r]
        other = tuple(x for x in recs if folds[x] != f)
        want = timing.fit_model("table", other, lam_by_rec, ks, 4, PARAMS)["Lam"]
        fit_ok &= bool(np.array_equal(fm["by_rec"][r]["Lam"], want))
        train_ok &= all(folds[x] != f for x in fm["train"][f])
        p_own = dict((x, halved(v) if folds[x] == f else v) for x, v in lam_by_rec.items())
        p_oth = dict((x, halved(v) if folds[x] != f else v) for x, v in lam_by_rec.items())
        own_ok &= bool(np.array_equal(aprec.fold_models(p_own, ks, PARAMS)["by_rec"][r]["Lam"], fm["by_rec"][r]["Lam"]))
        other_ok &= not np.allclose(aprec.fold_models(p_oth, ks, PARAMS)["by_rec"][r]["Lam"][1:],
                                    fm["by_rec"][r]["Lam"][1:])
    check("(d) each recording's Lam equals xcal.timing.fit_model('table') on the recordings of the other fold",
          fit_ok and train_ok)
    check("(d) perturbing the recording's own fold (itself included) leaves its Lam bit-identical; perturbing the "
          "other fold changes it", own_ok and other_ok)


def permuted_labels(sh, seed):
    """The label boxes, classes and track ids dealt to other label objects at random, the boxes jittered by 25 px."""
    rng = np.random.default_rng(seed)
    out = dict(sh)
    n = len(sh["lab_t_idx"])
    perm = rng.permutation(n)
    for key in ("lab_box", "lab_cls", "lab_track", "lab_track_probe"):
        if key in sh and len(sh[key]) == n:
            out[key] = np.asarray(sh[key])[perm]
    out["lab_box"] = np.asarray(out["lab_box"]) + rng.normal(0.0, 25.0, np.shape(out["lab_box"])).astype(np.float32)
    return out


def test_no_labels(shards, fm):
    sh = shards[0]
    Lam = fm["by_rec"][sh["meta"]["rec"]]["Lam"]
    variants = {"permuted": permuted_labels(sh, 7),
                "emptied": dict((k, (np.asarray(v)[:0] if k in LABEL_OBJECTS else v)) for k, v in sh.items()),
                "removed": dict((k, v) for k, v in sh.items() if k not in LABEL_OBJECTS)}
    base = dict((x, aprec.correct_boxes(sh, PARAMS, Lam, 0.0, [0, 1, 2, 3, 4], variant=x)) for x in aprec.VARIANTS)
    base_box, base_info = base["v1"]
    base_lam = aprec.lam_sums_shard(sh, PARAMS)["lam_sums"]
    same, info = True, []
    for name, v in variants.items():
        ok = True
        for x in aprec.VARIANTS:
            box, inf = aprec.correct_boxes(v, PARAMS, Lam, 0.0, [0, 1, 2, 3, 4], variant=x)
            ok &= bool(np.array_equal(box, base[x][0])) and box.dtype == base[x][0].dtype
            for a in base[x][1]:
                for key in ("row", "t_idx", "has", "shift_px", "dF"):
                    ok &= bool(np.array_equal(inf[a][key], base[x][1][a][key]))
        ok &= aprec.lam_sums_shard(v, PARAMS)["lam_sums"] == base_lam
        same &= ok
        info.append("{} {}".format(name, "same" if ok else "DIFFERENT"))
    moved = int(sum(base_info[a]["has"].sum() for a in base_info if a > 0))
    check("(e) no label use: permuted, emptied and removed labels leave every corrected box of every variant "
          "(bit-identical) and the label-free sums unchanged", same and moved > 0,
          "; ".join(info) + "; {} detections moved at ages 1-4".format(moved))
    tab0, _ = monitor.ap_tables(sh, [1, 2, 3, 4], ST, [])
    tab1, _ = monitor.ap_tables(variants["permuted"], [1, 2, 3, 4], ST, [])
    check("(e) control: the AP step does read the labels (the permuted labels change the AP tables)",
          tab0["age0"]["npos"] != tab1["age0"]["npos"] or not all(
              np.array_equal(tab0["age0"]["dets"][k]["tp"], tab1["age0"]["dets"][k]["tp"])
              for k in tab0["age0"]["dets"] if k in tab1["age0"]["dets"]))


# ----------------------------------------------------------------------------------------------- (f) CLI
def run_xap(args, root, local=True):
    env = dict(os.environ, P11_ROOT=root, PYTHONDONTWRITEBYTECODE="1")
    if local:
        env["P11_LOCAL_TEST"] = "1"
    else:
        env.pop("P11_LOCAL_TEST", None)
    p = subprocess.run([sys.executable, XAP] + args, cwd=CODE, env=env, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, timeout=1800)
    return p.returncode, p.stdout.decode("utf-8", "replace")


def load_xap_module():
    spec = importlib.util.spec_from_file_location("xap_run_under_test", XAP)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def strip_errors(cells):
    out = json.loads(json.dumps(cells))
    for d in out.values():
        for f in d.get("failed_recordings") or []:
            f.pop("error", None)
    return out


def test_cli(tmp):
    root = os.path.join(tmp, "root")
    dumps = os.path.join(root, "explore", "dumps")
    small = dict(T=100, n_obj=6)
    cells = {
        "synA": (xcal_synth.synth_cell("synA", 4, 51, mu=0.0, **dict(SCENE_A, **small)), "pku"),
        "x_cafr_fix2_s0": (xcal_synth.synth_cell("x_cafr_fix2_s0", 4, 52, **dict(
            HT, rho_range=(0.15, 0.25), noise_px=0.25, stride=2, mode="stateless", mu=2.0, b_w=1.5, **small)), "pku"),
        "synE": (xcal_synth.synth_cell("synE", 3, 53, mu=1.0, **dict(SCENE_A, **small)), "pku"),
        "era_dsec_hr": (xcal_synth.synth_cell("era_dsec_hr", 3, 54, mu=1.0, **dict(
            SCENE_A, ks=(1, 2, 3), interval_us=50000, dataset="dsec", **small)), "dsec"),
    }
    for cell, (shards, _) in cells.items():
        xcal_synth.write_shards(shards, dumps, cell)
    with open(os.path.join(dumps, "synA", "rec9_test_normal.npz"), "wb") as f:
        f.write(b"this is not an npz file")
    an = dict((c, dict(dumps="explore/dumps", dataset=ds, host="synth")) for c, (_, ds) in cells.items())
    an["synE"]["internal_delay_frames"] = 1
    an["synZ"] = dict(dumps="explore/dumps", dataset="pku", host="synth")
    cfg = dict(schema="xcal.explore.v1", roots=dict(dumps="explore/dumps", results="explore/results",
                                                    registration="explore/registration"), analysis_cells=an)
    exp = os.path.join(tmp, "explore_test.yaml")
    with open(exp, "w", encoding="utf-8", newline="\n") as f:
        yaml.safe_dump(cfg, f, sort_keys=True)
    base = ["--explore-config", exp]

    rc, txt = run_xap(base + ["--out", os.path.join(tmp, "out_noreg"), "--workers", "1"], root)
    check("(f) xap_run refuses without a registration, before reading any shard",
          rc == 1 and "[!]" in txt and "no registration folder" in txt and "sums done" not in txt
          and not os.path.exists(os.path.join(tmp, "out_noreg")), txt[-300:])
    rc, txt = run_xap(base + ["--registration", os.path.join(tmp, "no_such_reg"), "--out",
                              os.path.join(tmp, "out_noreg2")], root)
    check("(f) xap_run refuses a missing --registration folder", rc == 1 and "no registration folder" in txt,
          txt[-300:])
    bad_reg = os.path.join(root, "explore", "registration", "xcal_20261127_000000")
    os.makedirs(bad_reg)
    rc, txt = run_xap(base + ["--out", os.path.join(tmp, "out_badreg")], root)
    check("(f) xap_run refuses a registration that does not verify (newest xcal_* by default)",
          rc == 1 and "does not verify" in txt and not os.path.exists(os.path.join(tmp, "out_badreg")), txt[-300:])
    rc, txt = run_xap(base + ["--no-registration-check", "--out", os.path.join(tmp, "out_nolocal")], root,
                      local=False)
    check("(f) xap_run refuses --no-registration-check without P11_LOCAL_TEST=1", rc == 1 and "P11_LOCAL_TEST" in txt,
          txt[-300:])
    rc, txt = run_xap(base + ["--no-registration-check", "--cells", "nosuch", "--out",
                              os.path.join(tmp, "out_unknown")], root)
    check("(f) xap_run refuses an unknown cell", rc == 1 and "unknown cells" in txt, txt[-300:])
    crit_v1 = os.path.join(tmp, "criteria_v1_schema.yaml")
    with open(os.path.join(CODE, "config", "xcal_criteria.yaml"), "rb") as f:
        raw_crit = f.read()
    with open(crit_v1, "wb") as f:
        f.write(raw_crit.replace(b"schema: xcal.criteria.v2", b"schema: xcal.criteria.v1"))
    rc, txt = run_xap(base + ["--no-registration-check", "--criteria", crit_v1, "--out",
                              os.path.join(tmp, "out_v1crit")], root)
    check("(f) xap_run refuses criteria of another schema (xcal.criteria.v1)",
          rc == 1 and "xcal.criteria.v2" in txt and not os.path.exists(os.path.join(tmp, "out_v1crit")), txt[-300:])
    busy = os.path.join(tmp, "out_busy")
    os.makedirs(busy)
    with open(os.path.join(busy, "keep.txt"), "w") as f:
        f.write("x")
    rc, txt = run_xap(base + ["--no-registration-check", "--out", busy], root)
    check("(f) xap_run refuses a non-empty --out", rc == 1 and "not an empty folder" in txt, txt[-300:])

    out2 = os.path.join(tmp, "out_w2")
    rc, txt = run_xap(base + ["--no-registration-check", "--workers", "2", "--out", out2], root)
    check("(f) xap_run (workers 2, default cells) on synthetic shards exits 0", rc == 0, txt[-1500:])
    if rc != 0:
        return
    files = sorted(os.listdir(out2))
    with open(os.path.join(out2, "xap.json"), "rb") as f:
        raw2 = f.read()
    with open(os.path.join(out2, "xap.md"), "rb") as f:
        md2 = f.read()
    d2 = json.loads(raw2.decode("utf-8"))
    check("(f) the output folder holds exactly xap.json and xap.md (schema xap.v2, nan written as null)",
          files == ["xap.json", "xap.md"] and d2["schema"] == "xap.v2" and b"NaN" not in raw2
          and b"Infinity" not in raw2 and d2["registration"]["verified"] is False
          and d2["workers"] == 2 and d2["criteria_schema"] == "xcal.criteria.v2", files)
    check("(f) default cells: every analysis cell with shards (DSEC included); the cell without shards is skipped",
          sorted(d2["cells"]) == ["era_dsec_hr", "synA", "synE", "x_cafr_fix2_s0"] and "synZ" in d2["cells_skipped"],
          sorted(d2["cells"]))
    A_ = d2["cells"]["synA"]
    check("(f) a corrupt shard is reported with [!] and excluded (pass 1)",
          A_["n_shards"] == 5 and A_["n_recordings"] == 4 and len(A_["failed_recordings"]) == 1
          and A_["failed_recordings"][0]["file"] == "rec9_test_normal.npz"
          and A_["failed_recordings"][0]["phase"] == "lam_sums" and "failed and excluded" in txt,
          str(A_["failed_recordings"])[:300])
    idl = dict((c, d["internal_delay"]) for c, d in d2["cells"].items())
    check("(f) internal delay and its source: criteria (x_cafr_fix2_s0: 2, era_dsec_hr: 1), explore config (synE: "
          "1), default (synA: 0); reference ages 2, 1, 1, 0",
          (idl["x_cafr_fix2_s0"]["mu_frames"], idl["x_cafr_fix2_s0"]["source"], idl["x_cafr_fix2_s0"]["reference_age"])
          == (2.0, "criteria", 2) and (idl["era_dsec_hr"]["mu_frames"], idl["era_dsec_hr"]["source"]) == (1.0,
                                                                                                         "criteria")
          and (idl["synE"]["mu_frames"], idl["synE"]["source"], idl["synE"]["reference_age"]) == (1.0,
                                                                                                  "explore_config", 1)
          and (idl["synA"]["mu_frames"], idl["synA"]["source"], idl["synA"]["reference_age"]) == (0.0, "default", 0)
          and all(v["correction_available"] for v in idl.values()), idl)
    F = d2["cells"]["x_cafr_fix2_s0"]
    D = d2["cells"]["era_dsec_hr"]
    keys = ("dataset", "host", "role", "mode", "stride", "interval_ms", "ks", "n_recordings", "internal_delay",
            "crossfit", "ages", "failed_recordings", "diag")
    check("(f) cell keys, roles (primary x_cafr_fix2_s0, exploratory otherwise), DSEC ages 0..3 at 50 ms",
          all(k in F for k in keys) and F["role"] == "primary" and A_["role"] == "exploratory"
          and sorted(D["ages"]) == ["0", "1", "2", "3"] and D["interval_ms"] == 50.0 and D["dataset"] == "dsec"
          and sorted(F["crossfit"]["tables"]) == ["0", "1"] and F["crossfit"]["seed"] == 20261124, sorted(F))
    gain = dict((a, F["ages"][str(a)]["mAP"]["after_minus_before"]["est"]) for a in (0, 1, 3, 4))
    check("(f) x_cafr_fix2_s0 (planted 80 ms): age 2 unchanged, ages 0, 1, 3, 4 gain mAP",
          F["ages"]["2"]["mAP"]["after_minus_before"]["est"] == 0.0 and all(g > 0 for g in gain.values()),
          dict((a, round(100.0 * g, 1)) for a, g in gain.items()))
    md = md2.decode("utf-8")
    check("(f) xap.md: every cell, mu and its source, the per-age tables and the failed recording",
          all("## {}".format(c) in md for c in d2["cells"]) and "| age | detections | corrected |" in md
          and "| age | AP50 before |" in md and "(source: explore_config)" in md and "rec9_test_normal.npz" in md
          and "recovered (mAP)" in md)
    vk = all(sorted(blk["variants"]) == sorted(aprec.VARIANTS) and all(
        k in blk["variants"][v] for v in aprec.VARIANTS for k in ("n_corrected", "mean_shift_px", "mAP", "AP50"))
        for d in d2["cells"].values() for blk in d["ages"].values())
    check("(g) xap.json: every cell and age carries the three variants; xap.md has the variants table and the "
          "definitions name them", vk and "| age | variant | corrected |" in md and "smooth_support" in md
          and "smooth_support" in d2["definitions"]["variants"])
    rc, txt = run_xap(base + ["--no-registration-check", "--out", out2], root)
    with open(os.path.join(out2, "xap.json"), "rb") as f:
        again = f.read()
    check("(f) a second run into the same --out is refused and the files stay as they were",
          rc == 1 and "not an empty folder" in txt and again == raw2 and sorted(os.listdir(out2)) == files,
          txt[-200:])

    # in-process with workers 1: one write of each file, identical results
    mod = load_xap_module()
    calls = []
    real_write, real_root = guard.atomic_write_text, guard.P11_ROOT

    def counting(path, text, allow_existing=False):
        calls.append((os.path.basename(path), bool(allow_existing)))
        return real_write(path, text, allow_existing=allow_existing)
    out1 = os.path.join(tmp, "out_w1")
    buf = io.StringIO()
    guard.atomic_write_text, guard.P11_ROOT = counting, root
    try:
        with contextlib.redirect_stdout(buf):
            rc1 = mod.main(base + ["--no-registration-check", "--workers", "1", "--out", out1])
    finally:
        guard.atomic_write_text, guard.P11_ROOT = real_write, real_root
    ok1 = rc1 == 0 and os.path.isfile(os.path.join(out1, "xap.json"))
    d1 = None
    if ok1:
        with open(os.path.join(out1, "xap.json"), encoding="utf-8") as f:
            d1 = json.load(f)
    check("(f) xap.json and xap.md are written once each, never over an existing file (in-process run, workers 1)",
          ok1 and calls == [("xap.json", False), ("xap.md", False)], calls)
    check("(f) workers 1 and workers 2 give identical cell results",
          d1 is not None and strip_errors(d1["cells"]) == strip_errors(d2["cells"]))
    # the CLI numbers equal the library run on the same shards (synA without the corrupt shard)
    lib, _, _, _ = analyse(cells["synA"][0], 0.0)
    same = all(lib["ages"][a][m][part][k] == A_["ages"][a][m][part][k]
               for a in lib["ages"] for m in ("mAP", "AP50") for part in ("before", "after", "after_minus_before")
               for k in ("est", "lo", "hi"))
    check("(f) the CLI's mAP and AP50 (before, after, difference, intervals) equal the in-process library on the same "
          "shards", same, "synA age 4 mAP {} -> {}".format(pts(lib["ages"]["4"]["mAP"]["before"]["est"]),
                                                          pts(lib["ages"]["4"]["mAP"]["after"]["est"])))


def main(tmp):
    os.makedirs(tmp, exist_ok=True)
    os.environ["P11_LOCAL_TEST"] = "1"
    test_compile(tmp)
    test_units()
    test_pass1()
    shards, _, lam_by_rec, fm = test_high_trust()
    test_slow_support()
    test_low_trust()
    test_planted80()
    test_crossfit(lam_by_rec, fm)
    test_no_labels(shards, fm)
    test_cli(tmp)
    print("SELFTEST xap", "FAILED: " + ", ".join(FAILS) if FAILS else "ALL PASSED", flush=True)
    return 1 if FAILS else 0


if __name__ == "__main__":
    os.environ.setdefault("P11_LOCAL_TEST", "1")
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "."))
