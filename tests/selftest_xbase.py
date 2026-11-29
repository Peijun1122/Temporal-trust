"""Self-test of the xbase follow-up (xcal/baselines.py, xcal/pairstats.py, xscripts/xbase_run.py; exploratory, not a
gate): the label-free correction next to forecasting, a global trust, label oracles and a wrong internal delay, on
synthetic shards with planted truths (tests/xcal_synth.py). Checks:
  units   pairstats (exact sign and Wilcoxon p-values on hand-computed cases, the tie path, Holm, the t mean);
          constant tables, the global trust of known sums, the mu states, the states of a cell;
  (a)     high trust (lam 0.95, planted 0 ms, fast objects): v1 and xap give the same AP before and after (estimate
          and interval); lam1 is close to v1; the oracle trusts read lam 0.95 (label speed exact, label speed lam_L
          within 0.03; lam_A within 0.08); oracle_vel recovers at least as much as v1 (0.02 slack); per-recording mAP
          equals p11.apeval on the recording's own table; the label-free states move no box differently when the
          labels are permuted;
  (b)     fractional trust (lam 0.4, planted 0 ms, fast objects): lam1 overcorrects, so its age-4 mAP lies at least
          5 points below v1's and below the uncorrected mAP; v1 recovers at least 0.3 of the loss; global is within
          2 points of v1 (constant trust over k);
  (c)     planted 80 ms (mu = 2): lam1 leaves age 2 unchanged, lam1_naive moves it and lowers its mAP; the mu states
          -0.5 .. +0.5 exist, mu + 0.5 recovers less of the age-0 loss than mu; the fresher-frame cost before(2) -
          before(0) is positive with paired tests; the value without the largest recording is reported;
  (d)     evaluate_predictions on hand-made cell documents: supported, not supported and insufficient verdicts, Holm
          p-values attached;
  (e)     xbase_run.py: refusals (no registration, --no-registration-check without P11_LOCAL_TEST=1, an unknown cell,
          a non-empty --out, a malformed followup_xbase), a run with workers 2 (an alternative AP filter on one cell,
          a corrupt shard reported and excluded, predictions evaluated), xbase.json (schema xbase.v1, no NaN) and
          xbase.md written once, and its numbers equal the library's.
Run: P11_LOCAL_TEST=1 python tests/selftest_xbase.py <new empty tmpdir>   (numpy and PyYAML only; no detector)
Writes only below the tmp folder; fixed seeds.
"""
import sys

sys.dont_write_bytecode = True

import ast  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import py_compile  # noqa: E402
import subprocess  # noqa: E402

import numpy as np  # noqa: E402
import yaml  # noqa: E402

CODE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, CODE)
from p11 import apeval  # noqa: E402
from tests import xcal_synth  # noqa: E402
from xcal import aprec, baselines, monitor, pairstats  # noqa: E402

FILES = ("xcal/baselines.py", "xcal/pairstats.py", "xscripts/xbase_run.py", "tests/selftest_xbase.py")
XBASE = os.path.join(CODE, "xscripts", "xbase_run.py")
with open(os.path.join(CODE, "config", "xcal_criteria.yaml"), encoding="utf-8") as _f:
    CRIT = yaml.safe_load(_f)
S_PKU = aprec.settings(CRIT, "pku")
PARAMS, ST, LEVEL = S_PKU["params"], S_PKU["st"], S_PKU["level"]
HT = dict(xcal_synth.HIGH_TRUST)
SCENE_A = dict(HT, rho_range=(0.15, 0.25), noise_px=0.2, stride=1, mode="persistent", arms=("sync", "lag"),
               hw=(390, 520))
FAILS = []


def check(name, cond, info=""):
    info = str(info) if info not in ("", None) else ""
    if cond and ("\n" in info or len(info) > 400):
        info = ""
    print(("PASS " if cond else "FAIL ") + name + ("  ({})".format(info) if info else ""), flush=True)
    if not cond:
        FAILS.append(name)


def pts(x):
    return "n/a" if x is None or not np.isfinite(x) else "{:.1f}".format(100.0 * x)


def run_cell(shards, mu, settings=S_PKU, st_alt=None):
    """The xbase pipeline in-process (as xbase_run.py wires it): pass 1, cross-fit, globals, oracle trusts, pass 2,
    merge, jackknife, cell_doc. Returns (doc, outs, plan pieces, ap results)."""
    p = settings["params"]
    p1 = {}
    for sh in shards:
        r = aprec.lam_sums_shard(sh, p)
        ages, _ = aprec.ap_ages_frames(sh, monitor.shard_ks(sh))
        r["oracle_sums"], r["oracle_diag"] = baselines.oracle_sums(sh, p, mu, ages)
        r["speed_sums"] = baselines.speed_window_sums(sh, p, ages)
        p1[sh["meta"]["rec"]] = r
    ks = sorted(set(k for r in p1.values() for k in r["meta"]["ks"]))
    lam_by_rec = dict((r, v["lam_sums"]) for r, v in p1.items())
    fm = aprec.fold_models(lam_by_rec, ks, p, settings["n_folds"], settings["seed"])
    glob_ = baselines.fold_globals(lam_by_rec, fm, ks, p)
    trusts = baselines.oracle_trusts(dict((r, v["oracle_sums"]) for r, v in p1.items()), p)
    win = baselines.fold_windows(dict((r, v["speed_sums"]) for r, v in p1.items()), fm)
    states = baselines.states_for(mu, ks)
    mu_st = dict(baselines.mu_states(mu, ks))
    K, nb = max(ks), len(p["rho_bin_edges"])
    outs = []
    for sh in shards:
        rec = sh["meta"]["rec"]
        plan = {"Lam": np.asarray(fm["by_rec"][rec]["Lam"]), "mu": mu, "K": K, "nb": nb,
                "lam_bar": glob_["by_rec"][rec], "W": win["by_rec"][rec], "trusts": trusts, "mu_states": mu_st}
        outs.append(baselines.recording_ap(sh, p, settings["st"], plan, states, rec=rec, st_alt=st_alt))
    ap = dict((key, monitor.ap_jackknife(t)) for key, t in baselines.merge_states(outs).items())
    doc = baselines.cell_doc(outs, ap, mu, states, settings["level"])
    return doc, outs, dict(fm=fm, glob=glob_, trusts=trusts, states=states, lam_by_rec=lam_by_rec, ks=ks,
                           win=win), ap


def mval(doc, age, state=None, part="after"):
    blk = doc["ages"][str(age)]
    if state is None:
        iv = blk["before"]["mAP"]["pooled"]
    else:
        iv = blk["states"][state]["mAP"][part]
    return float("nan") if not iv else float(iv["est"])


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
    check("py_compile, Python 3.8 grammar, LF only and lines <= 120 characters of the xbase files", not bad,
          "; ".join(bad))


def test_units():
    s = pairstats.sign_test([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    s2 = pairstats.sign_test([1, -1, 2, 0.0, 3])
    check("units: sign test, 10 of 10 positive: p = 2 / 1024; zeros dropped (3+/1-: p = 0.625)",
          abs(s["p"] - 2.0 / 1024) < 1e-12 and s2["n_zero"] == 1 and abs(s2["p"] - 0.625) < 1e-12, (s, s2))
    w = pairstats.wilcoxon([1, 2, 3, 4, 5])
    w2 = pairstats.wilcoxon([1, -2, 3, 4, 5])
    w3 = pairstats.wilcoxon([1, 1, -1, 2, 2, 3])
    check("units: Wilcoxon exact, all of 1..5 positive: W+ 15, p = 2 / 32; one negative (rank 2): W+ 13, p = 6 / 32; "
          "tied |d| use the normal approximation",
          w["method"] == "exact" and w["w_plus"] == 15 and abs(w["p"] - 0.0625) < 1e-12
          and w2["w_plus"] == 13 and abs(w2["p"] - 6.0 / 32) < 1e-12 and w3["method"] == "normal"
          and 0 < w3["p"] <= 1, (w, w2, w3))
    h = pairstats.holm([0.01, 0.04, 0.03, None])
    check("units: Holm adjusts [0.01, 0.04, 0.03, nan] to [0.03, 0.06, 0.06, nan]",
          abs(h[0] - 0.03) < 1e-12 and abs(h[1] - 0.06) < 1e-12 and abs(h[2] - 0.06) < 1e-12 and math.isnan(h[3]), h)
    m = pairstats.mean_iv([1.0, 2.0, 3.0, float("nan")])
    check("units: mean_iv of 1, 2, 3 (nan dropped): mean 2, t interval 2 +- 4.303 x 0.577",
          m["n"] == 3 and abs(m["est"] - 2.0) < 1e-12 and abs((m["hi"] - 2.0) - 4.302652729911275 / math.sqrt(3))
          < 1e-6, m)
    t = baselines.const_table(0.7, 4, 5)
    lam_by_rec = {"r1": {"k1|moving": [3.0, 4.0, 10, 0, 0, 0], "k2|moving": [1.0, 2.0, 5, 0, 0, 0]},
                  "r2": {"k1|moving": [9.0, 1.0, 3, 0, 0, 0]}}
    g, n = baselines.global_lambda(lam_by_rec, ["r1"], [1, 2], PARAMS)
    g2, _ = baselines.global_lambda(lam_by_rec, ["r2"], [1, 2], PARAMS)
    check("units: const_table rows k >= 1 equal the value and row 0 is 0; global trust = sum num / sum den over k "
          "(4 / 6; num carries the estimator's sign), clipped to lambda_clip (9 -> 1.5)",
          t.shape == (5, 5) and np.all(t[0] == 0) and np.all(t[1:] == 0.7) and abs(g - 4.0 / 6.0) < 1e-12
          and n == 15 and g2 == PARAMS["lambda_clip"][1], (g, n, g2))
    ms0 = [s for s, _ in baselines.mu_states(0.0, [1, 2, 3, 4])]
    ms1 = [s for s, _ in baselines.mu_states(1.0, [1, 2, 3])]
    ms3 = [s for s, _ in baselines.mu_states(3.0, [1, 2, 3])]
    check("units: mu states keep mu + d >= 0 with probed floor and ceil ages",
          ms0 == ["v1_mu+0.25", "v1_mu+0.50"] and ms1 == ["v1_mu-0.50", "v1_mu-0.25", "v1_mu+0.25", "v1_mu+0.50"]
          and ms3 == ["v1_mu-0.50", "v1_mu-0.25"], (ms0, ms1, ms3))
    st0, st1 = baselines.states_for(0.0, [1, 2, 3, 4]), baselines.states_for(1.0, [1, 2, 3])
    check("units: lam1_naive only for mu > 0; the correctors come first, then the mu states",
          "lam1_naive" not in st0 and "lam1_naive" in st1 and st0[:7] == ["v1", "v1_lsw", "lam1", "global",
                                                                         "oracle_lam", "oracle_vel", "oracle_both"]
          and st1[-1] == "v1_mu+0.50", (st0, st1))


def permuted_labels(sh, seed):
    rng = np.random.default_rng(seed)
    out = dict(sh)
    n = len(sh["lab_box"])
    perm = rng.permutation(n)
    for k in ("lab_box", "lab_cls", "lab_track", "lab_row"):
        if k in sh and len(sh[k]) == n:
            out[k] = np.asarray(sh[k])[perm]
    return out


def test_high_trust():
    shards = xcal_synth.synth_cell("xb_hi", 6, 21, mu=0.0, **SCENE_A)
    doc, outs, pc, ap = run_cell(shards, 0.0)
    # xap on the same shards
    p = S_PKU["params"]
    xouts = [aprec.recording_ap(sh, p, ST, pc["fm"]["by_rec"][sh["meta"]["rec"]]["Lam"], 0.0, rec=sh["meta"]["rec"],
                                variants=("v1",)) for sh in shards]
    xap = dict((key, monitor.ap_jackknife(t)) for key, t in aprec.merge_cell(xouts).items())
    xdoc = aprec.cell_summary(xouts, xap, 0.0, LEVEL)
    same = True
    for a in range(5):
        for m in ("mAP", "AP50"):
            mine_b = doc["ages"][str(a)]["before"][m]["pooled"]
            mine_a = doc["ages"][str(a)]["states"]["v1"][m]["after"]
            ref_b, ref_a = xdoc["ages"][str(a)][m]["before"], xdoc["ages"][str(a)][m]["after"]
            same &= all(mine_b[k] == ref_b[k] for k in ("est", "lo", "hi", "status"))
            same &= all(mine_a[k] == ref_a[k] for k in ("est", "lo", "hi", "status"))
    check("(a) before and v1 after equal xap's AP (estimate and interval) at every age", same)
    d1 = mval(doc, 1, "lam1") - mval(doc, 1, "v1")
    rl = doc["ages"]["4"]["states"]["lam1"]["mAP"]["recovered_fraction"]["est"]
    check("(a) high trust (0.95): lam1 within 2 points of v1 at age 1 and recovers at least 0.4 of the age-4 loss "
          "(its 5 percent over-trust costs strict-IoU AP at age 4)", abs(d1) <= 0.02 and rl >= 0.4,
          "age 1 v1 {} lam1 {}; age 4 v1 {} lam1 {} (recovered {:.3f})".format(
              pts(mval(doc, 1, "v1")), pts(mval(doc, 1, "lam1")), pts(mval(doc, 4, "v1")), pts(mval(doc, 4, "lam1")),
              rl))
    tr = pc["trusts"]
    lamL = [tr[a]["lam_L"] for a in (1, 2, 3, 4)]
    lamA = [tr[a]["lam_A"] for a in (1, 2, 3, 4)]
    check("(a) oracle trusts read the planted 0.95: lam_L (exact label speeds) within 0.03, lam_A (causal vA) "
          "within 0.08", all(abs(x - 0.95) <= 0.03 for x in lamL) and all(abs(x - 0.95) <= 0.08 for x in lamA),
          "lam_L {} lam_A {}".format(["%.3f" % x for x in lamL], ["%.3f" % x for x in lamA]))
    rv = doc["ages"]["4"]["states"]["v1"]["mAP"]["recovered_fraction"]["est"]
    ro = doc["ages"]["4"]["states"]["oracle_vel"]["mAP"]["recovered_fraction"]["est"]
    rb = doc["ages"]["4"]["states"]["oracle_both"]["mAP"]["recovered_fraction"]["est"]
    check("(a) oracle_vel recovers at least as much of the age-4 loss as v1 (0.02 slack); oracle_both too",
          ro >= rv - 0.02 and rb >= rv - 0.02, "v1 {:.3f} oracle_vel {:.3f} oracle_both {:.3f}".format(rv, ro, rb))
    t0 = outs[0]["tables"]["v1"]["age3"]
    r0 = apeval.ap_from_tables(t0)
    check("(a) per-recording mAP and AP50 equal p11.apeval on the recording's own table",
          outs[0]["rec_ap"]["v1"][3]["mAP"] == float(r0["mAP"]) and outs[0]["rec_ap"]["v1"][3]["AP50"] ==
          float(r0["AP50"]))
    sh = shards[0]
    view = aprec.label_free_view(sh)
    clock = aprec._clock(view)
    tracks = dict((a, aprec.age_track(view, p, a, clock=clock)) for a in range(5))
    rec = sh["meta"]["rec"]
    plan = {"Lam": np.asarray(pc["fm"]["by_rec"][rec]["Lam"]), "mu": 0.0, "K": 4, "nb": len(p["rho_bin_edges"]),
            "lam_bar": pc["glob"]["by_rec"][rec], "trusts": pc["trusts"], "mu_states": {}}
    pl = permuted_labels(sh, 5)
    view2 = aprec.label_free_view(pl)
    tracks2 = dict((a, aprec.age_track(view2, p, a, clock=aprec._clock(view2))) for a in range(5))
    ok = True
    for s in ("v1", "lam1", "global"):
        b1, _ = baselines.state_boxes(sh, p, s, plan, list(range(5)), tracks)
        b2, _ = baselines.state_boxes(pl, p, s, plan, list(range(5)), tracks2)
        ok &= np.array_equal(b1, b2)
    bo1, _ = baselines.state_boxes(sh, p, "oracle_vel", plan, list(range(5)), tracks)
    bo2, _ = baselines.state_boxes(pl, p, "oracle_vel", plan, list(range(5)), tracks2)
    check("(a) v1, lam1 and global move every box identically when the labels are permuted (label-free); "
          "oracle_vel reads them", ok and not np.array_equal(bo1, bo2))
    return doc


def test_fractional():
    shards = xcal_synth.synth_cell("xb_mid", 6, 31, mu=0.0, **dict(SCENE_A, lam=0.4))
    doc, outs, pc, ap = run_cell(shards, 0.0)
    b4, v4, l4, g4 = mval(doc, 4), mval(doc, 4, "v1"), mval(doc, 4, "lam1"), mval(doc, 4, "global")
    rv = doc["ages"]["4"]["states"]["v1"]["mAP"]["recovered_fraction"]["est"]
    check("(b) fractional trust 0.4: lam1 overcorrects, its age-4 mAP at least 5 points below v1 and below the "
          "uncorrected mAP", l4 <= v4 - 0.05 and l4 < b4, "before {} v1 {} lam1 {}".format(pts(b4), pts(v4), pts(l4)))
    check("(b) v1 recovers at least 0.3 of the age-4 loss; global (constant trust over k) within 2 points of v1",
          rv >= 0.3 and abs(g4 - v4) <= 0.02, "recovered {:.3f}; global {} v1 {}".format(rv, pts(g4), pts(v4)))
    mv = doc["ages"]["4"]["states"]["lam1"]["mAP"]
    check("(b) lam1 carries minus_v1 (interval below 0), paired tests against before and v1, the equal-weight "
          "mean and the value without the largest recording",
          mv["minus_v1"]["hi"] < 0 and mv["paired_vs_v1"]["n"] == 6 and mv["paired_vs_before"]["sign"]["n"] >= 1
          and mv["equal_weight"]["status"] == "ok" and math.isfinite(mv["without_largest"]["after_minus_before"]),
          json.dumps(mv["minus_v1"], default=str))
    return doc


def test_speed_window():
    shards = xcal_synth.synth_cell("xb_noisy", 6, 61, mu=0.0, **dict(SCENE_A, noise_px=1.2))
    doc, outs, pc, ap = run_cell(shards, 0.0)
    ws = sorted(set(v[0] for v in pc["win"]["folds"].values()))
    r1 = doc["ages"]["4"]["states"]["v1"]["mAP"]["recovered_fraction"]["est"]
    rw = doc["ages"]["4"]["states"]["v1_lsw"]["mAP"]["recovered_fraction"]["est"]
    v, pred = baselines.causal_fit([0, 1, 2], [7, 7, 7], [[0, 0], [2, 1], [4, 2]], [0.0, 40.0, 80.0], 1, 40.0, 2)
    check("(c0) speed window: with m = 2 the slope is vA and the line hits c[n-1] + vA dt; on noisy constant-velocity "
          "tracks (noise 1.2 px) the label-free choice picks a window of at least 6 and v1_lsw recovers at least as "
          "much of the age-4 loss as v1 (0.02 slack)",
          np.allclose(v[2], [0.05, 0.025]) and np.allclose(pred[2], [4, 2]) and np.isnan(v[1]).all()
          and min(ws) >= 6 and rw >= r1 - 0.02, "windows {}; recovered v1 {:.3f}, v1_lsw {:.3f}".format(ws, r1, rw))


def test_planted80():
    shards = xcal_synth.synth_cell("xb_mu2", 6, 41, **dict(SCENE_A, mu=2.0))
    doc, outs, pc, ap = run_cell(shards, 2.0)
    b2, l2, n2 = mval(doc, 2), mval(doc, 2, "lam1"), mval(doc, 2, "lam1_naive")
    shift_l1 = doc["ages"]["2"]["states"]["lam1"]["mean_shift_px"]
    check("(c) mu = 2: lam1 does not move age 2; lam1_naive moves it and lowers its mAP by at least 5 points",
          (shift_l1 == 0.0 or not math.isfinite(shift_l1)) and abs(l2 - b2) < 1e-12 and n2 <= b2 - 0.05,
          "before {} lam1 {} naive {}".format(pts(b2), pts(l2), pts(n2)))
    have = all(s in doc["ages"]["0"]["states"] for s in ("v1_mu-0.50", "v1_mu-0.25", "v1_mu+0.25", "v1_mu+0.50"))
    r = doc["ages"]["0"]["states"]["v1"]["mAP"]["recovered_fraction"]["est"]
    rp = doc["ages"]["0"]["states"]["v1_mu+0.50"]["mAP"]["recovered_fraction"]["est"] if have else float("nan")
    check("(c) the mu states -0.5 .. +0.5 exist; mu + 0.5 recovers less of the age-0 loss than the planted mu",
          have and rp < r, "recovered mu {:.3f}, mu + 0.5 {:.3f}".format(r, rp))
    fc = doc["ages"]["0"].get("fresher_cost") or {}
    m = fc.get("mAP") or {}
    check("(c) the fresher-frame cost before(2) - before(0) is positive with its interval, paired tests and the "
          "value without the largest recording; no cost block at ages >= mu",
          m and m["pooled"]["est"] > 0 and m["paired"]["n"] == 6 and math.isfinite(m["without_largest"])
          and "fresher_cost" not in doc["ages"]["3"] and doc["largest_recording"] is not None,
          json.dumps(m.get("pooled"), default=str))
    return doc


def test_predictions():
    def blk(est, lo, hi, status="ok", p=0.01):
        iv = {"est": est, "lo": lo, "hi": hi, "status": status}
        pr = {"sign": {"n_pos": 1, "n_neg": 5}, "wilcoxon": {"p": p}}
        return {"mAP": {"after_minus_before": iv, "minus_v1": iv, "paired_vs_before": pr, "paired_vs_v1": pr}}

    def cell(mu, ages_states):
        return {"internal_delay": {"mu_frames": mu},
                "filters": {"default": {"ages": dict((str(a), {"states": st}) for a, st in ages_states.items())}}}
    neg = blk(-0.02, -0.03, -0.01)
    cells = {"mid1": cell(1.0, {1: {}, 2: {"lam1": neg}, 3: {"lam1": neg}}),
             "low0": cell(0.0, {1: {}, 2: {"lam1": neg}, 3: {"lam1": neg}, 4: {"lam1": blk(-0.01, -0.02, 0.005)}}),
             "hi0": cell(0.0, {1: {"lam1": blk(0.004, -0.01, 0.02)}, 2: {"lam1": blk(0.009, 0.0, 0.02)}})}
    spec = {"trust_classes": {"intermediate": ["mid1"], "low_trust": ["low0"], "frame_anchored": ["hi0"]},
            "mu1_cells": ["mid1"], "v1_vs_lam1_tolerance_points": 0.5}
    v = baselines.evaluate_predictions(cells, spec)
    check("(d) predictions: P1 supported (all below 0), P2 supported (3 of 3 below 0, 2 intervals below), P3 not "
          "supported (0.9 > 0.5 points), P4 insufficient (no lam1_naive at age 1), P5/P6 insufficient (no DAGr cell); "
          "Holm p-values attached",
          v["P1"]["supported"] is True and v["P2"]["supported"] is True and v["P3"]["supported"] is False
          and v["P4"]["supported"] is None and v["P5"]["supported"] is None and v["P6"]["supported"] is None
          and all("wilcoxon_p_holm" in c for c in v["P1"]["comparisons"]),
          json.dumps(dict((k, (x["supported"], x["why"])) for k, x in v.items())))


# ----------------------------------------------------------------------------------------------- (e) CLI
def run_xbase(args, root, local=True):
    env = dict(os.environ, P11_ROOT=root, PYTHONDONTWRITEBYTECODE="1")
    if local:
        env["P11_LOCAL_TEST"] = "1"
    else:
        env.pop("P11_LOCAL_TEST", None)
    p = subprocess.run([sys.executable, XBASE] + args, cwd=CODE, env=env, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, timeout=1800)
    return p.returncode, p.stdout.decode("utf-8", "replace")


def test_cli(tmp):
    root = os.path.join(tmp, "root")
    dumps = os.path.join(root, "explore", "dumps")
    small = dict(T=100, n_obj=6)
    cells = {
        "synA": (xcal_synth.synth_cell("synA", 4, 51, mu=0.0, **dict(SCENE_A, **small)), "pku"),
        "synD": (xcal_synth.synth_cell("synD", 4, 54, mu=1.0, **dict(
            SCENE_A, ks=(1, 2, 3), interval_us=50000, dataset="dsec", **small)), "dsec"),
    }
    for c, (shards, _) in cells.items():
        xcal_synth.write_shards(shards, dumps, c)
    with open(os.path.join(dumps, "synA", "rec9_test_normal.npz"), "wb") as f:
        f.write(b"this is not an npz file")
    an = dict((c, dict(dumps="explore/dumps", dataset=ds, host="synth")) for c, (_, ds) in cells.items())
    an["synD"]["internal_delay_frames"] = 1
    cfg = dict(schema="xcal.explore.v1", roots=dict(dumps="explore/dumps", results="explore/results",
                                                    registration="explore/registration"), analysis_cells=an)
    exp = os.path.join(tmp, "explore_test.yaml")
    with open(exp, "w", encoding="utf-8", newline="\n") as f:
        yaml.safe_dump(cfg, f, sort_keys=True)
    crit = json.loads(json.dumps(CRIT))
    crit["followup_xbase"] = dict(CRIT["followup_xbase"], trust_classes={"frame_anchored": ["synA"],
                                                                         "intermediate": [], "low_trust": []},
                                  mu1_cells=["synD"], dagr_cell="synD", dagr_filter="dsec_dagr",
                                  alt_ap_filters={"synD": {"name": "dsec_dagr", "min_side": 10, "min_diag": 15,
                                                           "strict": True, "filter_dets": False}},
                                  train_time_pairs=[["synA", "synA"]])
    crit_path = os.path.join(tmp, "criteria_test.yaml")
    with open(crit_path, "w", encoding="utf-8", newline="\n") as f:
        yaml.safe_dump(crit, f, sort_keys=False)
    base = ["--explore-config", exp, "--criteria", crit_path]
    rc, txt = run_xbase(base + ["--out", os.path.join(tmp, "out_noreg"), "--workers", "1"], root)
    check("(e) xbase_run refuses without a registration, before reading any shard",
          rc == 1 and "no registration folder" in txt and "pass 1 done" not in txt
          and not os.path.exists(os.path.join(tmp, "out_noreg")), txt[-300:])
    rc, txt = run_xbase(base + ["--no-registration-check", "--out", os.path.join(tmp, "out_nolocal")], root,
                        local=False)
    check("(e) xbase_run refuses --no-registration-check without P11_LOCAL_TEST=1",
          rc == 1 and "P11_LOCAL_TEST" in txt, txt[-300:])
    rc, txt = run_xbase(base + ["--no-registration-check", "--cells", "nosuch", "--out",
                                os.path.join(tmp, "out_unknown")], root)
    check("(e) xbase_run refuses an unknown cell", rc == 1 and "unknown cells" in txt, txt[-300:])
    bad = json.loads(json.dumps(crit))
    bad["followup_xbase"]["alt_ap_filters"] = {"synD": {"min_side": 10}}
    bad_path = os.path.join(tmp, "criteria_bad.yaml")
    with open(bad_path, "w", encoding="utf-8", newline="\n") as f:
        yaml.safe_dump(bad, f, sort_keys=False)
    rc, txt = run_xbase(["--explore-config", exp, "--criteria", bad_path, "--no-registration-check", "--out",
                         os.path.join(tmp, "out_bad")], root)
    check("(e) xbase_run refuses an alternative AP filter without a name", rc == 1 and "needs a name" in txt,
          txt[-300:])
    busy = os.path.join(tmp, "out_busy")
    os.makedirs(busy)
    with open(os.path.join(busy, "keep.txt"), "w") as f:
        f.write("x")
    rc, txt = run_xbase(base + ["--no-registration-check", "--out", busy], root)
    check("(e) xbase_run refuses a non-empty --out", rc == 1 and "not an empty folder" in txt, txt[-300:])
    out2 = os.path.join(tmp, "out_w2")
    rc, txt = run_xbase(base + ["--no-registration-check", "--workers", "2", "--out", out2], root)
    check("(e) xbase_run (workers 2) on synthetic shards exits 0", rc == 0, txt[-1500:])
    if rc != 0:
        return
    with open(os.path.join(out2, "xbase.json"), "rb") as f:
        raw = f.read()
    d = json.loads(raw.decode("utf-8"))
    files = sorted(os.listdir(out2))
    check("(e) the output folder holds exactly xbase.json and xbase.md (schema xbase.v1, nan written as null)",
          files == ["xbase.json", "xbase.md"] and d["schema"] == "xbase.v1" and b"NaN" not in raw
          and b"Infinity" not in raw, files)
    syd = d["cells"]["synD"]
    check("(e) synD carries the default and the dsec_dagr filter, lam1_naive (mu 1) and the mu states; synA lists "
          "the corrupt shard as a failed recording; predictions and train-time rows are written",
          sorted(syd["filters"]) == ["default", "dsec_dagr"] and "lam1_naive" in syd["states"]
          and "v1_mu-0.50" in syd["states"] and len(d["cells"]["synA"]["failed_recordings"]) == 1
          and sorted(d["predictions"]) == ["P1", "P2", "P3", "P4", "P5", "P6"]
          and len(d["train_time_references"]) >= 1, sorted(syd["filters"]))
    shards = [sh for sh in cells["synA"][0]]
    doc, _, _, _ = run_cell(shards, 0.0)
    cli = d["cells"]["synA"]["filters"]["default"]["ages"]["4"]["states"]["lam1"]["mAP"]["after"]["est"]
    mine = doc["ages"]["4"]["states"]["lam1"]["mAP"]["after"]["est"]
    check("(e) the CLI's lam1 age-4 mAP of synA equals the library's", abs(cli - mine) < 1e-12,
          "{} vs {}".format(cli, mine))
    with open(os.path.join(out2, "xbase.md"), encoding="utf-8") as f:
        md = f.read()
    check("(e) xbase.md has the predictions table, both filters of synD and the train-time table",
          "## Predictions" in md and "AP filter dsec_dagr" in md and "## Train-time references" in md)


def main(tmp):
    if os.environ.get("P11_LOCAL_TEST") != "1":
        print("[!] set P11_LOCAL_TEST=1 (local self-test)")
        return 2
    os.makedirs(tmp, exist_ok=True)
    if os.listdir(tmp):
        print("[!] {} is not empty".format(tmp))
        return 2
    test_compile(tmp)
    test_units()
    test_high_trust()
    test_fractional()
    test_speed_window()
    test_planted80()
    test_predictions()
    test_cli(tmp)
    print("\n{} failure(s)".format(len(FAILS)))
    for f in FAILS:
        print("  FAIL " + f)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "_xbase_tmp"))
