"""Self-test of the xcal timing package (xcal contract 2026-11-27, version 3, WP-A: xcal/tracks.py, xcal/timing.py,
xscripts/xcal_run.py; criteria version 2) on synthetic shards with planted truths (tests/xcal_synth.py): track and
matching helpers,
(1) label-free lambda_hat (iv) against a planted frame trust and the more biased backward-difference estimator,
(2) label lambda_lab equal to a direct analysis.measure computation, (3) internal delay mu_hat at 0 and 80 ms,
(4) correction R and rms reduction (and R = 0 with the model forced to zero), (5) a negative control,
(6) stride-2 tracking, (7) a full xcal_run.py run with a synthetic explore config, (8) a corrupt recording,
(9) the motion-gated partners of contract 3.2 version 2: hand-built cases (gate geometry, no pairing with an object
moving in parallel to the side or following in the same lane, the ambiguity margin, a missing own partner, a very slow
object, size gate, partner score, IoU fallback without vS, kmax of the withheld pass), high frame trust (lam 0.45,
square boxes moving in every direction, stride 2, noise 0.5 px, b_w 1.5 px, 6 recordings): lambda_hat fast within 8
percent at k = 1..4, mu_hat within 6 ms of 0 and 80 ms, a balanced panel that keeps at least half of the fast tracked
detections, while the version-1 IoU rule on the same detections truncates; and crowded lanes (same-size pairs 1 box
size apart in one lane, lam 0.45 and 0.1): lambda_hat within 5 and 10 percent, mu_hat within 6 ms, while margin 0
(a plain cheapest-first rule) pairs leaders with their followers' boxes; (10) contract version 3: hand-built cases of
the label association (a box leading 0.6 s_lab along the label motion, or lagging it, is associated while IoU >= 0.5
loses it; a side neighbour beyond perp_frac is refused; same-lane ambiguity is refused with no IoU fallback; labels
without motion use the IoU fallback; a moving label with no admissible box stays unmatched; a label without motion is
a rival; parallel lanes; the window scales with d1), lambda_lab_det against lambda_hat_sub on the rows of contract
3.4 B (lam 0.45 and 0.95, planted 0 and 80 ms, within 8 percent), and the high-trust cells of xcal_synth.HIGH_TRUST
(lam 0.95, readout truncated at 0.3 object sizes): association A keeps at least 90 percent of the fast labels that
IoU >= 0.5 loses (planted 80 ms, right object), the readout lambda_lab is truncated so that the version-1 G1 inputs
fail, mu_hat within 6 ms of 0 and 80 ms, lead_det within 15 percent of lam 80 ms (planted 80) and below 3 ms in
magnitude (planted 0) while the readout lead is truncated.

Run: P11_LOCAL_TEST=1 python tests/selftest_xcal.py <new empty tmpdir>   (numpy and PyYAML only; no detector, no torch)
Writes only below the tmp folder; fixed seeds; about three to four minutes on a laptop.
"""
import json
import os
import subprocess
import sys

import numpy as np
import yaml

CODE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, CODE)
from p11 import analysis, report, schema  # noqa: E402
from tests import xcal_synth  # noqa: E402
from xcal import timing, tracks  # noqa: E402

FAILS = []
SYNC, LAG, WH = schema.ARMS["sync"], schema.ARMS["lag"], schema.ARMS["withheld"]
with open(os.path.join(CODE, "config", "xcal_criteria.yaml"), "r", encoding="utf-8") as _f:
    CRIT = yaml.safe_load(_f)
PARAMS = timing.make_params(CRIT, "pku")
LEVEL = float(CRIT["statistics"]["level"])
REG = {"strata": {"pku": dict(CRIT["label"]["strata"]["pku"])}, "min_rho": float(CRIT["label"]["min_rho"])}


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + ("  ({})".format(info) if info else ""), flush=True)
    if not cond:
        FAILS.append(name)


def rel(a, b):
    a, b = float(a), float(b)
    return abs(a - b) / max(abs(b), 1e-300)


def cfg_of(mu_frames, role="primary"):
    return dict(dataset="pku", host="synth", role=role, mu_frames_config=mu_frames, params=PARAMS, level=LEVEL,
                n_folds=2, seed=20261124)


def analyse(shards, cell, debug=False):
    res = [timing.analyze_shard(sh, cell, PARAMS, debug=debug) for sh in shards]
    bad = [r for r in res if not r["ok"]]
    if bad:
        print(bad[0]["error"])
    return res


def iv_ok(iv):
    return isinstance(iv, dict) and all(k in iv for k in timing.IV_KEYS)


# ----------------------------------------------------------------------------------------------- helpers
def check_helpers():
    a = np.array([[0, 0, 10, 10], [20, 0, 30, 10]], float)
    b = np.array([[1, 0, 11, 10], [0, 0, 10, 10], [21, 0, 31, 10]], float)
    m = tracks.greedy_match(a, b, 0.5)
    check("helpers: greedy unique max-IoU matching", [(i, j) for i, j, _ in m] == [(0, 1), (1, 2)], str(m))
    m2 = tracks.greedy_match(a[:1], b[:1], 0.9)
    check("helpers: matching threshold", m2 == [], str(m2))
    boxes = np.array([[0, 0, 10, 10], [0.5, 0, 10.5, 10], [5, 0, 15, 10]], float)
    keep = tracks.dedupe(boxes, np.array([0.5, 0.9, 0.8]), 0.7)
    check("helpers: class-agnostic dedupe keeps the higher score", keep.tolist() == [1, 2], str(keep))
    gates = [tracks.track_gate(s, PARAMS["gate_by_stride"]) for s in (1, 2, 3, 5)]
    check("helpers: association gate by stride", np.allclose(gates, [0.75, 1.2, 1.65, 2.0]), str(gates))
    b = timing.rho_bins(np.array([0.05, 0.10, 0.1299, 0.13, 0.36, 5.0, np.nan]), PARAMS["rho_bin_edges"])
    check("helpers: total-rho bins", b.tolist() == [-1, 0, 0, 1, 4, 4, -1], str(b))
    # one track, positions 0..6, T = 40 ms, 2 px per frame along x, no noise
    pos = np.arange(7)
    t = pos * 40.0
    c = np.stack([100 + 2.0 * pos, 50 + 0 * pos], 1).astype(float)
    V = tracks.speeds(pos, np.zeros(7, np.int64), c, t, 1, 40.0)
    exp = np.array([0.05, 0.0])
    ok = (np.allclose(V["vA"][2:], exp) and np.isnan(V["vA"][:2]).all() and np.allclose(V["vB"][:5], exp)
          and np.isnan(V["vB"][5:]).all() and np.allclose(V["vS"][1:6], exp) and np.isnan(V["vS"][[0, 6]]).all())
    check("helpers: vA, vB, vS on a regular noiseless track", ok)
    c2 = c.copy()
    c2[3] += np.array([0.0, 1.0])  # a displaced current detection never enters its own speeds
    V2 = tracks.speeds(pos, np.zeros(7, np.int64), c2, t, 1, 40.0)
    check("helpers: the current detection is left out of its own vA, vB, vS",
          np.allclose(V2["vA"][3], exp) and np.allclose(V2["vB"][3], exp) and np.allclose(V2["vS"][3], exp)
          and not np.allclose(V2["vK"][3], exp))
    t3 = t.copy()
    t3[3] += 30.0  # 70 ms after position 2: irregular (> 1.5 T)
    V3 = tracks.speeds(pos, np.zeros(7, np.int64), c, t3, 1, 40.0)
    check("helpers: an irregular neighbour makes the estimates unavailable",
          np.isnan(V3["vA"][3]).all() and np.isnan(V3["vA"][4]).all() and np.isnan(V3["vB"][1]).all()
          and np.allclose(V3["vA"][6], exp), "vA(3)={} vA(4)={}".format(V3["vA"][3], V3["vA"][4]))
    zc = [timing.zero_crossing([0, 1, 2], m) for m in ([-1, 1, 3], [0.5, 1.5, 2.5], [-3, -2, -1], [1, 0.5, 0],
                                                       [-1, np.nan, 1], [-2, -1, 1])]
    check("helpers: zero crossing rules", np.allclose(zc[:3], [0.5, -0.5, 3.0]) and np.isnan(zc[3])
          and np.isnan(zc[4]) and abs(zc[5] - 1.5) < 1e-12, str(zc))


# ----------------------------------------------------------------------------------------------- checks 1-6
def backward_vs_iv(res, k):
    """iv and the backward-difference estimator (speed and direction from c[n] - c[n-1], so the current detection
    is in the speed) on identical rows: label-free moving at k, vA, vB, vS and vK available."""
    ni = di = nb = db = 0.0
    for r in res:
        g = r["_debug"]
        T = g["T"]
        u, spd = timing._unit(g["vS"])
        with np.errstate(all="ignore"):
            rho = spd * T / g["s_hat"]
        mov = np.isfinite(rho) & (k * rho >= PARAMS["moving_rho_total"])
        sk = ((g["ck"][k] - g["c0"]) * u).sum(1)
        DA, DB = k * T * (g["vA"] * u).sum(1), k * T * (g["vB"] * u).sum(1)
        uK, sK = timing._unit(g["vK"])
        s2, D2 = ((g["ck"][k] - g["c0"]) * uK).sum(1), k * T * sK
        m = mov & np.isfinite(sk) & np.isfinite(DA) & np.isfinite(DB) & np.isfinite(s2) & np.isfinite(D2)
        ni += float(-(sk[m] * DA[m]).sum())
        di += float((DA[m] * DB[m]).sum())
        nb += float(-(s2[m] * D2[m]).sum())
        db += float((D2[m] ** 2).sum())
    return ni / di, nb / db


def direct_lab(tables, k, stratum):
    """lambda_lab of lag-k rows in a label stratum (and moving) directly from analysis.measure tables of the full
    shards (tables = [analysis.measure(sh)]), with report.strata; returns (estimate, concatenated subset)."""
    num = den = 0.0
    subs = []
    for tab in tables:
        lag = analysis.select(tab, analysis.arm_mask(tab, "lag", k=k))
        st = report.strata(lag, REG, "pku")
        sub = analysis.select(lag, st[stratum] & st["moving"])
        s = sub["par"] - sub["par_sync"]
        num += float(-(s * sub["d"]).sum())
        den += float((sub["d"] ** 2).sum())
        subs.append(sub)
    return num / den, analysis.concat(subs)


def checks_estimators():
    # set A1: planted lam 0.4, noise 0.5 px, 8 recordings, speeds away from the stratum threshold and from the IoU
    # limit of the lag partners (see the WP-A notes on truncation)
    sh1 = xcal_synth.synth_cell("xa1", 8, 101, lam=0.4, mu=0.0, noise_px=0.5, rho_range=(0.115, 0.13),
                                size_range=(22.0, 30.0), aspect_range=(1.0, 1.0), arms=("sync", "lag"))
    r1 = analyse(sh1, "xa1", debug=True)
    c1 = timing.summarize_cell("xa1", r1, cfg_of(0.0))
    lam_iv = [c1["lambda_hat"]["iv"]["k%d" % k]["moving"]["est"] for k in (1, 2, 3, 4)]
    check("(1) iv lambda_hat within 5% of planted 0.4 at k = 1..4 (noise 0.5 px, 8 recordings)",
          all(abs(x - 0.4) <= 0.02 for x in lam_iv), "iv " + ", ".join("%.4f" % x for x in lam_iv))
    bv = [backward_vs_iv(r1, k) for k in (1, 2, 3, 4)]
    dev_iv = [abs(a - 0.4) for a, _ in bv]
    dev_bk = [abs(b - 0.4) for _, b in bv]
    check("(1) backward-difference estimator (current detection in the speed) is measurably more biased",
          np.mean(dev_bk) >= 2.0 * np.mean(dev_iv) and np.mean(dev_bk) >= 0.008 and max(dev_bk) >= 0.015,
          "same rows: iv " + ", ".join("%.4f" % a for a, _ in bv) + "; backward "
          + ", ".join("%.4f" % b for _, b in bv))
    check("(1) lambda_hat intervals are jackknife IVs with status ok",
          all(iv_ok(c1["lambda_hat"]["iv"]["k%d" % k]["moving"]) and
              c1["lambda_hat"]["iv"]["k%d" % k]["moving"]["status"] == "ok" for k in (1, 2, 3, 4)))

    # set A: planted lam 0.4, mu 0, withheld offset 1.5 px, broad speeds (0.05-0.32 per frame), stride 1
    shA = xcal_synth.synth_cell("xa", 8, 202, lam=0.4, mu=0.0, b_w=1.5, noise_px=0.5)
    rA = analyse(shA, "xa")
    cA = timing.summarize_cell("xa", rA, cfg_of(0.0))
    tabA = [analysis.measure(sh) for sh in shA]  # the full shards, every arm
    for k in (1, 2, 3, 4):
        for stratum in ("fast", "fast_or_small"):
            est, sub = direct_lab(tabA, k, stratum)
            num = sum(r["label_sums"]["k%d|%s" % (k, stratum)][0] for r in rA)
            den = sum(r["label_sums"]["k%d|%s" % (k, stratum)][1] for r in rA)
            iv = cA["lambda_lab"]["k%d" % k][stratum]
            jk = report._slope_jk(sub, LEVEL)
            check("(2) lambda_lab k{} {} equals the direct analysis.measure value (1e-9 relative)".format(k, stratum),
                  rel(num / den, est) < 1e-9 and rel(iv["est"], est) < 1e-9 and rel(iv["lo"], jk["lo"]) < 1e-9
                  and rel(iv["hi"], jk["hi"]) < 1e-9 and iv["n"] == jk["n"],
                  "worker %.12f direct %.12f; lo %.6f vs %.6f" % (num / den, est, iv["lo"], jk["lo"]))
        _, sub = direct_lab(tabA, k, "fast")
        mj = report.mean_jk(sub, -(sub["par"] - sub["par_sync"]) / np.maximum(sub["speed"], 1e-9), LEVEL)
        lat = cA["latency_lab_ms"]["k%d" % k]
        check("(2) inherited latency k{} equals report.mean_jk on measure rows".format(k),
              rel(lat["est"], mj["est"]) < 1e-9 and rel(lat["lo"], mj["lo"]) < 1e-9, "%.6f vs %.6f" % (
                  lat["est"], mj["est"]))
    _, sub = direct_lab(tabA, 1, "fast_or_small")
    ok = np.isfinite(sub["par_sync"]) & np.isfinite(sub["speed"])
    sub = analysis.select(sub, ok)
    mj = report.mean_jk(sub, -sub["par_sync"] / np.maximum(sub["speed"], 1e-9), LEVEL)
    check("(2) sync_lag_ms equals report.mean_jk(-par_sync / speed) on k = 1 fast_or_small moving rows",
          rel(cA["sync_lag_ms"]["est"], mj["est"]) < 1e-9 and rel(cA["sync_lag_ms"]["hi"], mj["hi"]) < 1e-9,
          "%.6f vs %.6f" % (cA["sync_lag_ms"]["est"], mj["est"]))
    fk = [cA["lambda_hat"]["iv"]["k%d" % k]["fast"]["est"] for k in (1, 2)]
    check("(1b) broad speeds: iv lambda_hat fast within 10% of 0.4 at k = 1, 2", all(abs(x - 0.4) <= 0.04 for x in fk),
          ", ".join("%.4f" % x for x in fk))
    info = [cA["lambda_hat"]["iv"]["k%d" % k]["fast"] for k in (3, 4)]
    print("INFO broad speeds, lam 0.4: iv fast k3 {:.4f} (n {}), k4 {:.4f} (n {}); lag partners k1..k4 {} "
          "(motion-gated partners, contract version 2; {} found by the IoU fallback without vS)".format(
              info[0]["est"], info[0]["n"], info[1]["est"], info[1]["n"],
              [cA["diag"]["n_pairs_k%d" % k] for k in (1, 2, 3, 4)], cA["diag"]["n_fallback_pairs"]))
    se = cA["stride_emulation"]
    check("(3.9) stride emulation present on a stride-1 cell, stride 2 within 5% of stride 1 at k = 1, 2",
          se is not None and all(rel(se["k%d" % k]["stride2"]["est"], se["k%d" % k]["stride1"]["est"]) < 0.05
                                 for k in (1, 2)),
          "" if se is None else ", ".join("k%d %.4f vs %.4f" % (k, se["k%d" % k]["stride1"]["est"],
                                                                 se["k%d" % k]["stride2"]["est"]) for k in (1, 2)))
    co = cA["correction"]
    check("(4) correction R >= 0.8 and rms_reduction > 0 (lam 0.4, mu 0)",
          co["R"]["est"] >= 0.8 and co["rms_reduction"]["est"] > 0 and co["R"]["status"] == "ok",
          "R %.4f [%.4f, %.4f], rms %.3f -> %.3f px, reduction %.4f, rows %d" % (
              co["R"]["est"], co["R"]["lo"], co["R"]["hi"], co["rms_px_before"], co["rms_px_after"],
              co["rms_reduction"]["est"], co["n_rows"]))
    z = timing.correction_block(rA, cA["ks"], 0.0, PARAMS, LEVEL, zero_model=True)
    check("(4) R within 0.1 of 0 with the model forced to zero", abs(z["R"]["est"]) <= 0.1
          and abs(z["rms_reduction"]["est"]) <= 1e-12, "R %.6f, rms reduction %.2e" % (z["R"]["est"],
                                                                                       z["rms_reduction"]["est"]))
    exp_b = {str(k): 0.4 * k * 40.0 for k in (1, 2, 3, 4)}
    bb = co["bias_ms_before"]
    check("(4) per-age bias before correction near lam k T (mu 0)", all(abs(bb[a] - exp_b[a]) <= 0.15 * exp_b[a]
                                                                        for a in exp_b),
          ", ".join("%s: %.2f (exp %.0f)" % (a, bb[a], exp_b[a]) for a in sorted(exp_b)))
    check("(4) transfer from ages 1-2 to ages 3-4 is reported", co["transfer"] is not None
          and co["transfer"]["ages"] == [3, 4] and iv_ok(co["transfer"]["R"]))

    # sets D and B: CAFR-like stateless stride 2 with the withheld pass, lam 0.15, b_w 1.5 px, mu 0 and 2 frames
    kw = dict(lam=0.15, b_w=1.5, noise_px=0.5, stride=2, rho_range=(0.22, 0.32), size_range=(15.0, 30.0),
              mode="stateless")
    rD = analyse(xcal_synth.synth_cell("xd", 8, 303, mu=0.0, **kw), "xd")
    shB = xcal_synth.synth_cell("xb", 8, 404, mu=2.0, **kw)
    rB = analyse(shB, "xb")
    cD = timing.summarize_cell("xd", rD, cfg_of(0.0))
    cB = timing.summarize_cell("xb", rB, cfg_of(2.0))
    for name, c, truth in (("0", cD, 0.0), ("80", cB, 80.0)):
        mu = c["internal_delay"]["mu_hat_ms"]
        lw = c["internal_delay"]["L_w_px"]
        check("(3) mu_hat within 5 ms of planted {} ms (interval 40 ms, b_w 1.5 px)".format(name),
              c["internal_delay"]["available"] and mu["status"] == "ok" and abs(mu["est"] - truth) <= 5.0,
              "mu_hat %.2f [%.2f, %.2f] ms, panel %d" % (mu["est"], mu["lo"], mu["hi"], c["internal_delay"]["n_panel"]))
        check("(3) clock check L_w near -b_w (planted {} ms)".format(name), abs(lw["est"] + 1.5) <= 0.2,
              "L_w %.3f px" % lw["est"])
    sl = cB["sync_lag_ms"]
    check("(3.4) sync lead of the 80 ms model near lam mu T = 12 ms", abs(-sl["est"] - 12.0) <= 2.0,
          "lead %.2f ms [%.2f, %.2f]" % (-sl["est"], -sl["hi"], -sl["lo"]))
    coB = cB["correction"]
    check("(4) correction with internal delay 2 frames: R >= 0.8, rms_reduction > 0, ages exclude 2",
          coB["R"]["est"] >= 0.8 and coB["rms_reduction"]["est"] > 0 and coB["ages"] == [0, 1, 3, 4],
          "R %.4f, rms reduction %.4f, ages %s" % (coB["R"]["est"], coB["rms_reduction"]["est"], coB["ages"]))
    cF = timing.summarize_cell("xb", rB, cfg_of(1.25))
    check("(3.7) fractional internal delay 1.25: all ages evaluated against the interpolated reference",
          cF["correction"]["ages"] == [0, 1, 2, 3, 4] and np.isfinite(cF["correction"]["R"]["est"]),
          "R %.4f" % cF["correction"]["R"]["est"])
    lamB = [(cB["lambda_hat"]["iv"]["k%d" % k]["fast"]["est"], cB["lambda_hat"]["iv"]["k%d" % k]["moving"]["est"])
            for k in (1, 2, 3, 4)]
    check("(6) stride-2 tracking: lambda_hat within 8% of planted 0.15 at k = 1..4 (fast and moving)",
          all(abs(a - 0.15) <= 0.012 and abs(b - 0.15) <= 0.012 for a, b in lamB),
          ", ".join("%.4f/%.4f" % ab for ab in lamB))
    check("(6) a stride-2 cell has no stride emulation", cB["stride_emulation"] is None and cB["stride"] == 2)

    # set C: negative control lam 0.02, persistent streams (lag k = stream k), no withheld pass
    rC = analyse(xcal_synth.synth_cell("xc", 8, 505, lam=0.02, mode="persistent", arms=("sync", "lag")), "xc")
    cC = timing.summarize_cell("xc", rC, cfg_of(0.0, "negative_control"))
    coC = cC["correction"]
    check("(5) negative control lam 0.02: rms_after <= 1.02 rms_before",
          coC["rms_px_after"] <= 1.02 * coC["rms_px_before"],
          "rms %.4f -> %.4f px" % (coC["rms_px_before"], coC["rms_px_after"]))
    check("(5) negative control: |pooled bias after| <= |before| + 0.5 ms",
          abs(coC["bias_pooled_ms_after"]) <= abs(coC["bias_pooled_ms_before"]) + 0.5,
          "%.3f -> %.3f ms" % (coC["bias_pooled_ms_before"], coC["bias_pooled_ms_after"]))
    lamC = cC["lambda_hat"]["iv"]["k1"]["fast"]["est"]
    check("(5) persistent streams: lambda_hat k1 near 0.02; no withheld pass, internal delay unavailable",
          abs(lamC - 0.02) <= 0.006 and cC["internal_delay"]["available"] is False and cC["mode"] == "persistent",
          "lambda_hat %.4f" % lamC)


# ----------------------------------------------------------------------------------------------- check 9
def sq(cx, cy, s=20.0):
    """Square xyxy box of side s centred at (cx, cy)."""
    return [cx - s / 2.0, cy - s / 2.0, cx + s / 2.0, cy + s / 2.0]


def hand_match(sync_boxes, vS, pass_boxes, k=4, kmax=None, scores=None, key=None, fallback=None, margin=None):
    """tracks.match_pass at one decision time: sync detections (score 0.8) and the candidate boxes of one pass;
    returns (candidate index or -1 per sync detection, via list). T = 40 ms. margin overrides the criteria
    ambiguity_margin (contrast checks only)."""
    n_s, n_p = len(sync_boxes), len(pass_boxes)
    det_box = np.asarray(list(sync_boxes) + list(pass_boxes), dtype=np.float64).reshape(-1, 4)
    det_score = np.asarray([0.8] * n_s + (list(scores) if scores is not None else [0.75] * n_p), dtype=np.float64)
    key = (LAG, k) if key is None else key
    P = {0: {(SYNC, 0): np.arange(n_s, dtype=np.int64), key: np.arange(n_s, n_s + n_p, dtype=np.int64)}}
    S = {"pos": np.zeros(n_s, dtype=np.int64), "box": det_box[:n_s], "c": tracks.centres(det_box[:n_s]),
         "s": tracks.sizes(det_box[:n_s]), "start": np.array([0, n_s], dtype=np.int64)}
    gate = dict(PARAMS["partner_match"])
    if margin is not None:
        gate["ambiguity_margin"] = float(margin)
    fb = gate["fallback_iou"]["lag"] if fallback is None else fallback
    rows, via = tracks.match_pass(P, np.array([0]), S, np.asarray(vS, dtype=np.float64).reshape(-1, 2), det_box,
                                  det_score, key, k if kmax is None else kmax, 40.0, gate, fb,
                                  PARAMS["partner_score_min"], PARAMS["dedupe_iou"])
    return [int(r) - n_s if r >= 0 else -1 for r in rows], via.tolist()


def check_motion_gate():
    """Hand-built cases of the motion-gated partner rule (contract 3.2, version 2). Objects of size 20 px move along
    +x with d_hat = |vS| T = 5 px per frame (vS = 0.125 px/ms, T = 40 ms; per-interval rho 0.25); a lag-4 box of frame
    trust 0.45 sits 0.45 * 4 * 5 = 9 px behind (IoU 0.38 with the sync box: the version-1 rule, IoU >= 0.5, drops it).
    Gate: |p| <= 10 px, -(1.25 * 4 * 5 + 10) = -35 px <= a <= 10 px, |log size ratio| <= log 1.6."""
    v = [0.125, 0.0]
    A, B, B8 = sq(100, 100), sq(100, 112), sq(100, 108)  # B: parallel 12 px (0.6 s) to the side; B8: 8 px (0.4 s)
    A4, B4, B84 = sq(91, 100), sq(91, 112), sq(91, 108)
    check("(9) version-1 IoU rule drops the lag-4 box of a fast object (IoU 0.38 < 0.5)",
          tracks.greedy_match([A], [A4], 0.5) == [] and abs(tracks.iou_matrix([A], [A4])[0, 0] - 220.0 / 580.0) < 1e-12)
    m1 = hand_match([A, B], [v, v], [B4, A4])
    check("(9) motion gate: each of two objects moving in parallel gets its own lag-4 box (via the gate)",
          m1 == ([1, 0], [1, 1]), str(m1))
    m2 = hand_match([A], [v], [B4])
    check("(9) no cross-object pairing: the lag-4 box of a parallel neighbour 0.6 s_hat to the side is not admitted, "
          "even as the only candidate", m2 == ([-1], [0]), str(m2))
    m3 = hand_match([A, B8], [v, v], [B84, A4])
    check("(9) a neighbour inside the perpendicular gate (0.4 s_hat): the cost order still pairs each object with its "
          "own lag box", m3 == ([1, 0], [1, 1]), str(m3))
    m4 = hand_match([A], [v], [sq(116, 100), sq(60, 100)])
    check("(9) along-track window: a box 16 px ahead (> 0.5 s_hat) and one 40 px behind (beyond 35 px) are not "
          "admitted", m4 == ([-1], [0]), str(m4))
    m5 = hand_match([A], [v], [sq(91, 100, 34.0)]) + hand_match([A], [v], [sq(91, 100, 30.0)])
    check("(9) size gate: a box 1.7 x larger is not admitted, one 1.5 x larger is", m5 == ([-1], [0], [0], [1]),
          str(m5))
    m6 = hand_match([A], [v], [A4], scores=[0.05]) + hand_match([A], [v], [A4], scores=[0.15])
    check("(9) partner candidates need det_score >= partner_score_min (0.1): 0.05 ignored, 0.15 used",
          m6 == ([-1], [0], [0], [1]), str(m6))
    nan = [np.nan, np.nan]
    m7 = hand_match([A], [nan], [sq(97.75, 100)], k=1) + hand_match([A], [nan], [A4])
    check("(9) without vS the IoU fallback applies (lag 0.5): the lag-1 box (IoU 0.80) via fallback, the lag-4 box "
          "(IoU 0.38) not", m7 == ([0], [2], [-1], [0]), str(m7))
    m8 = hand_match([A, sq(200, 100)], [v, nan], [A4, sq(200.5, 100)])
    check("(9) gate and fallback at one decision time: the sync detection with vS via the gate, the one without via "
          "the fallback", m8 == ([0, 1], [1, 2]), str(m8))
    W = sq(66, 100)  # 34 px behind: inside the withheld window of kmax = K = 4 (35 px), outside kmax = 1 (16.25 px)
    m9 = (hand_match([A], [v], [W], key=(WH, 0), kmax=4, fallback=0.3)
          + hand_match([A], [v], [W], key=(WH, 0), kmax=1, fallback=0.3))
    check("(9) the withheld pass uses kmax = K (largest probed lag): a box 34 px behind is admitted with K = 4, not "
          "with kmax 1", m9 == ([0], [1], [-1], [0]), str(m9))
    # ambiguity margin (0.25): a same-size object following 20 px (1 s_hat) behind in the same lane; its lag-4 box
    # (29 px behind the leader) is inside the leader's along-track window and costs the same as the leader's own
    Fw = sq(80, 100)
    A4f, F4 = sq(91, 100), sq(71, 100)
    m10 = hand_match([A, Fw], [v, v], [A4f, F4])
    check("(9) same-lane follower 1 s_hat behind: the leader (two equal-cost candidates) is ambiguous and gets no "
          "partner (via 3), the follower gets its own lag-4 box", m10 == ([-1, 1], [3, 1]), str(m10))
    vt = list(0.125 * np.array([29.0, -0.5]) / np.hypot(29.0, 0.5))  # leader direction through the follower's box
    A4n, F4n = sq(91, 101), sq(71, 100.5)
    m11 = hand_match([A, Fw], [vt, v], [A4n, F4n]) + hand_match([A, Fw], [vt, v], [A4n, F4n], margin=0.0)
    check("(9) noise favouring the follower's box (cost 0 vs 0.04 for the leader's own): margin 0.25 refuses the "
          "leader, while margin 0 (cheapest claimant wins, as a plain greedy rule) gives it the follower's box",
          m11 == ([-1, 1], [3, 1], [1, -1], [1, 3]), str(m11))
    m12 = hand_match([A, Fw], [v, v], [F4])
    check("(9) the leader's own lag box missing: leader and follower claim the follower's box at equal cost, so "
          "neither gets it (no cross-object pair)", m12 == ([-1, -1], [3, 3]), str(m12))
    nan2 = [np.nan, np.nan]
    m12b = (hand_match([A, Fw], [v, nan2], [F4])
            + hand_match([A, Fw], [v, nan2], [F4], key=(WH, 0), kmax=4, fallback=0.3))
    check("(9) the leader's own box missing and the follower without vS: the follower, moved with the leader, is a "
          "rival, so the leader gets nothing; the follower then takes its box only through the IoU fallback "
          "(IoU 0.38: not at lag 0.5, yes at withheld 0.3)", m12b == ([-1, -1], [3, 0], [-1, 0], [3, 2]), str(m12b))
    slow = [0.00125, 0.0]  # d_hat 0.05 px per frame: the window shrinks to -10.25 .. +10 px along the track
    m13 = hand_match([A], [slow], [sq(88, 100)]) + hand_match([A], [slow], [sq(99.9, 100), sq(108, 100)])
    check("(9) very slow object (d_hat ~ 0): a box 12 px behind is refused even at k = 4; its own box and a "
          "neighbour 8 px along the noisy direction are ambiguous", m13 == ([-1], [0], [-1], [3]), str(m13))


def fast_tracked(res, params):
    """Per recording: label-free fast (k = 1) sync detections with vS whose decision time stores, in every lag pass
    and the withheld pass, as many object detections (score >= 0.5: the synthetic false positives score 0.2) as the
    sync pass, i.e. every partner exists in truth (synthetic detections are never dropped here)."""
    out = []
    for r, sh in res:
        g = r["_debug"]
        _, spd = timing._unit(g["vS"])
        with np.errstate(all="ignore"):
            rho = spd * g["T"] / g["s_hat"]
        m = (np.isfinite(rho) & (rho >= params["fast_rho_int"]) & (rho >= params["moving_rho_total"])
             & np.isfinite(g["c0"]).all(1))
        P = tracks.pass_rows(sh)
        sc = np.asarray(sh["det_score"], dtype=np.float64)
        full = {}
        for t in g["seq"]:
            grp = P[int(t)]
            n0 = int((sc[grp.get((SYNC, 0), np.zeros(0, np.int64))] >= 0.5).sum())
            full[int(t)] = all(int((sc[grp.get(key, np.zeros(0, np.int64))] >= 0.5).sum()) == n0
                               for key in [(LAG, k) for k in r["meta"]["ks"]] + [(WH, 0)])
        m &= np.array([full[int(t)] for t in g["t_idx"]], dtype=bool)
        out.append(int(m.sum()))
    return out


def version1_partners(r, sh, params):
    """Partners of the version-1 rule on the same detections: greedy unique max IoU with the sync box, >= 0.5 for the
    lag passes and >= 0.3 for the withheld pass (match_pass with every vS unavailable takes the IoU fallback)."""
    g = r["_debug"]
    P = tracks.pass_rows(sh)
    det_box = np.asarray(sh["det_box"], dtype=np.float64).reshape(-1, 4)
    det_score = np.asarray(sh["det_score"], dtype=np.float64)
    S = tracks.sync_detections(P, g["seq"], det_box, det_score, params["score_min"], params["dedupe_iou"])
    nan_v = np.full((len(S["pos"]), 2), np.nan)
    det_c = tracks.centres(det_box)
    gate = params["partner_match"]

    def cent(key, kmax, fb):
        j, _ = tracks.match_pass(P, g["seq"], S, nan_v, det_box, det_score, key, kmax, g["T"], gate, fb,
                                 params["partner_score_min"], params["dedupe_iou"])
        c = np.full((len(j), 2), np.nan)
        c[j >= 0] = det_c[j[j >= 0]]
        return c
    ks = r["meta"]["ks"]
    ck = {k: cent((LAG, k), k, gate["fallback_iou"]["lag"]) for k in ks}
    return ck, cent((WH, 0), max(ks), gate["fallback_iou"]["withheld"])


def checks_high_trust():
    """(9) High frame trust with the motion-gated partners: square boxes moving in every direction (the case where the
    version-1 IoU rule truncated the lag pairs and emptied the balanced panel)."""
    kw = dict(lam=0.45, b_w=1.5, noise_px=0.5, stride=2, mode="stateless", aspect_range=(1.0, 1.0))
    for mu, truth, seed in ((0.0, 0.0, 707), (2.0, 80.0, 808)):
        sh = xcal_synth.synth_cell("xh", 6, seed, mu=mu, **kw)
        res = analyse(sh, "xh", debug=True)
        c = timing.summarize_cell("xh", res, cfg_of(mu))
        lam = [c["lambda_hat"]["iv"]["k%d" % k]["fast"]["est"] for k in (1, 2, 3, 4)]
        check("(9) lam 0.45, square boxes, all directions, stride 2, planted {:g} ms: iv lambda_hat fast within 8% of "
              "0.45 at k = 1..4".format(truth), all(abs(x - 0.45) <= 0.036 for x in lam),
              ", ".join("%.4f" % x for x in lam))
        mh = c["internal_delay"]["mu_hat_ms"]
        check("(9) ... mu_hat within 6 ms of the planted {:g} ms (b_w 1.5 px)".format(truth),
              c["internal_delay"]["available"] and mh["status"] == "ok" and abs(mh["est"] - truth) <= 6.0,
              "mu_hat %.2f [%.2f, %.2f] ms, L_w %.3f px" % (mh["est"], mh["lo"], mh["hi"],
                                                           c["internal_delay"]["L_w_px"]["est"]))
        check_trust_rows(c, 0.45, truth, "(10) lam 0.45, square boxes, stride 2, planted {:g} ms".format(truth))
        pairs = list(zip(res, sh))
        den = sum(fast_tracked(pairs, PARAMS))
        n_panel = c["internal_delay"]["n_panel"]
        check("(9) ... the balanced panel keeps at least half of the fast tracked detections whose partners all exist "
              "in truth", den > 200 and n_panel >= 0.5 * den, "panel %d of %d" % (n_panel, den))
        # the version-1 IoU rule on the same detections, for contrast
        num4 = den4 = 0.0
        panel1 = 0
        for r, s in pairs:
            g = r["_debug"]
            ck1, cw1 = version1_partners(r, s, PARAMS)
            ls = timing.lam_sums(g["c0"], ck1, g["vA"], g["vB"], g["vS"], g["s_hat"], g["T"], r["meta"]["ks"], PARAMS)
            num4 += ls["k4|fast"][0]
            den4 += ls["k4|fast"][1]
            panel1 += timing.delay_free_sums(g["c0"], ck1, cw1, g["vS"], g["s_hat"], g["T"], r["meta"]["ks"],
                                             PARAMS)[0][1]
        lam4_v1 = num4 / den4 if den4 > 0 else float("nan")
        check("(9) ... contrast: the version-1 IoU rule on the same detections truncates (lambda_hat fast k = 4 below "
              "0.8 * 0.45 or a panel below half of the fast tracked detections)",
              not (lam4_v1 >= 0.36) or panel1 < 0.5 * den,
              "version 1: lambda_hat k4 %.4f, panel %d of %d; version 2: %.4f, %d" % (lam4_v1, panel1, den, lam[3],
                                                                                  n_panel))


def convoy_lives(sep=1.0, n_groups=5, rho_range=(0.2, 0.32), size_range=(18.0, 26.0)):
    """Replacement of xcal_synth._lives (crowded lanes): pairs of same-size square objects moving together in one lane,
    the follower sep box sizes behind the leader; directions over the full circle."""
    def lives(P, rng):
        H, W = float(P["hw"][0]), float(P["hw"][1])
        T, C, mg = int(P["T"]), int(P["num_classes"]), float(P["margin_px"])
        out = []
        for slot in range(n_groups):
            f = 0
            while f < T:
                s = rng.uniform(*size_range)
                rho = rng.uniform(*rho_range)
                ang = rng.uniform(0.0, 2.0 * np.pi)
                u = np.array([np.cos(ang), np.sin(ang)])
                start = np.array([rng.uniform(mg, W - mg), rng.uniform(mg, H - mg)])
                v1 = rho * s * u
                members = [start, start - sep * s * u]
                ends = []
                for st in members:
                    g = f
                    while g < T and xcal_synth._inside(st + (g - f) * v1, s, s, W, H):
                        g += 1
                    ends.append(g)
                if ends[0] == f:
                    f += 1
                    continue
                for st, g in zip(members, ends):
                    if g > f:
                        out.append(dict(id=len(out), slot=slot, f0=f, f1=g, start=st, v1=v1, w=float(s), h=float(s),
                                        cls=len(out) % C, rho=float(rho), s=float(s)))
                f = max(ends)
        return out
    return lives


def checks_convoys():
    """(9) Crowded lanes: every object has a same-size follower or leader 1 s_hat away in its lane. The cost has no
    along-track term (it would bias s_k), so the follower's lag and withheld boxes cost the same as the leader's own;
    the ambiguity margin refuses such matches instead of deciding them by noise. Contrast: margin 0 (the cheapest
    claimant wins, as a plain greedy rule) pairs leaders with their followers' boxes."""
    p0 = dict(PARAMS, partner_match=dict(PARAMS["partner_match"], ambiguity_margin=0.0))
    orig = xcal_synth._lives
    for lam, seed in ((0.45, 909), (0.1, 910)):
        xcal_synth._lives = convoy_lives()
        try:
            sh = xcal_synth.synth_cell("xv", 6, seed, lam=lam, mu=0.0, b_w=1.5, noise_px=0.5, stride=2,
                                       mode="stateless")
        finally:
            xcal_synth._lives = orig
        got = {}
        for name, params in (("margin", PARAMS), ("zero", p0)):
            res = [timing.analyze_shard(s, "xv", params) for s in sh]
            got[name] = timing.summarize_cell("xv", res, dict(cfg_of(0.0), params=params))
        lam_m, lam_z = ([got[n]["lambda_hat"]["iv"]["k%d" % k]["fast"]["est"] for k in (1, 2, 3, 4)]
                        for n in ("margin", "zero"))
        mu_m, mu_z = (got[n]["internal_delay"]["mu_hat_ms"] for n in ("margin", "zero"))
        dg = got["margin"]["diag"]
        txt = "margin 0.25: lambda_hat %s, mu_hat %.2f ms, panel %d, ambiguous %d; margin 0: lambda_hat %s, mu_hat " \
              "%.2f ms" % (" ".join("%.4f" % x for x in lam_m), mu_m["est"], got["margin"]["internal_delay"]["n_panel"],
                           dg["n_ambiguous"], " ".join("%.4f" % x for x in lam_z), mu_z["est"])
        if lam == 0.45:
            check("(9) crowded lanes, lam 0.45: iv lambda_hat fast within 5% of 0.45 at k = 1..4 and mu_hat within "
                  "6 ms of the planted 0", all(abs(x - 0.45) <= 0.0225 for x in lam_m) and mu_m["status"] == "ok"
                  and abs(mu_m["est"]) <= 6.0 and dg["n_ambiguous"] > 0, txt)
            check("(9) ... contrast, margin 0: lambda_hat fast at k = 3 or 4 off by more than 10% or mu_hat off by "
                  "more than 6 ms", max(abs(x - 0.45) for x in lam_z[2:]) > 0.045 or not abs(mu_z["est"]) <= 6.0, txt)
        else:
            check("(9) crowded lanes, lam 0.1 (low frame trust): iv lambda_hat fast within 10% of 0.1 at k = 1..4",
                  all(abs(x - 0.1) <= 0.01 for x in lam_m) and dg["n_ambiguous"] > 0, txt)
            check("(9) ... contrast, margin 0: lambda_hat fast at k = 2..4 off by more than 50%",
                  max(abs(x - 0.1) for x in lam_z[1:]) > 0.05, txt)


# ----------------------------------------------------------------------------------------------- check 10
def check_trust_rows(c, lam, planted_ms, label):
    """Contract 3.4 B and C on a summarized cell: lambda_lab_det within 8 percent of lambda_hat_sub on the same rows
    at k = 1..4 (rows of B: at least 50 and at most the rows of lambda_hat fast), both within 8 percent of the planted
    lam, and lead_det = -sync_lag_det_ms within 15 percent of lam * planted_ms with the interval of sync_lag_det_ms
    below 0 (planted > 0), or below 3 ms in magnitude (planted 0)."""
    ks = (1, 2, 3, 4)
    sub = [c["lambda_hat_sub"]["k%d" % k] for k in ks]
    det = [c["lambda_lab_det"]["k%d" % k] for k in ks]
    nfast = [c["lambda_hat"]["iv"]["k%d" % k]["fast"]["n"] for k in ks]
    txt = "; ".join("k%d %.4f vs %.4f (rows %d of %d)" % (k, s["est"], d["est"], d["n"], nf)
                    for k, s, d, nf in zip(ks, sub, det, nfast))
    check("{}: lambda_lab_det within 8% of lambda_hat_sub on the same rows of contract 3.4 B at k = 1..4".format(label),
          all(s["status"] == "ok" and d["status"] == "ok" and abs(d["est"] - s["est"]) <= 0.08 * abs(s["est"])
              and s["n"] == d["n"] and 50 <= d["n"] <= nf for s, d, nf in zip(sub, det, nfast)), txt)
    check("{}: ... lambda_hat_sub and lambda_lab_det within 8% of the planted lam {:g}".format(label, lam),
          all(abs(x["est"] - lam) <= 0.08 * lam for x in sub + det), txt)
    sd = c["sync_lag_det_ms"]
    lead = -sd["est"]
    if planted_ms > 0:
        exp = lam * planted_ms
        good = sd["status"] == "ok" and abs(lead - exp) <= 0.15 * exp and sd["hi"] < 0
        what = "within 15% of lam x {:g} ms = {:g} ms, interval below 0".format(planted_ms, exp)
    else:
        good = sd["status"] == "ok" and abs(lead) < 3.0
        what = "below 3 ms in magnitude"
    check("{}: lead_det (contract 3.4 C) {}".format(label, what), good,
          "lead_det %.2f ms [%.2f, %.2f], rows %d; readout lead %.2f ms" % (
              lead, -sd["hi"], -sd["lo"], sd["n"], -c["sync_lag_ms"]["est"]))


def hand_assoc(lab_boxes, lab_d1, det_boxes, u=(1.0, 0.0), margin=None):
    """tracks.associate_labels at one decision time: labels (direction u, displacement lab_d1 per frame interval;
    nan = no motion) and sync detection boxes; returns (label index per detection or -1, via list, n_ambiguous).
    margin overrides the criteria ambiguity_margin."""
    det = np.asarray(det_boxes, dtype=np.float64).reshape(-1, 4)
    lab = np.asarray(lab_boxes, dtype=np.float64).reshape(-1, 4)
    d1 = np.asarray(lab_d1, dtype=np.float64).reshape(-1)
    uu = np.where(np.isfinite(d1)[:, None], np.asarray(u, dtype=np.float64)[None, :], np.nan)
    S = {"pos": np.zeros(len(det), dtype=np.int64), "box": det, "c": tracks.centres(det), "s": tracks.sizes(det),
         "start": np.array([0, len(det)], dtype=np.int64)}
    assoc = dict(PARAMS["label_association"])
    if margin is not None:
        assoc["ambiguity_margin"] = float(margin)
    m, via, n_amb = tracks.associate_labels(np.array([0]), S, {0: np.arange(len(lab))}, lab, uu, d1, assoc)
    return m.tolist(), via.tolist(), int(n_amb)


def check_label_association():
    """Hand-built cases of the label association (contract 3.6, version 3). Labels of size 20 px move along +x with
    d1 = 5 px per frame interval: window |a| <= 3 x 1.25 x 5 + 0.5 x 20 = 28.75 px, |p| <= 10 px, |log size ratio|
    <= log 1.6; cost = |p| / s_lab + |log size ratio|; margin 0.25."""
    A = sq(100, 100)
    lead = hand_assoc([A], [5.0], [sq(112, 100)]) + hand_assoc([A], [5.0], [sq(88, 100)])
    iou_v1 = tracks.match_labels(np.array([0]), {"pos": np.zeros(1, dtype=np.int64), "box": np.array([sq(112, 100)]),
                                                 "start": np.array([0, 1])}, {0: np.array([0])}, np.array([A]), 0.5)
    check("(10) association: a box leading the label by 0.6 s_lab along its motion (delayed model), or lagging it "
          "(stale model), is associated by the gate, while IoU >= 0.5 (IoU 0.25) loses it",
          lead == ([0], [1], 0, [0], [1], 0) and iou_v1.tolist() == [-1], "{} v1 {}".format(lead, iou_v1.tolist()))
    side = hand_assoc([A], [5.0], [sq(100, 112)])
    check("(10) association: a side neighbour 0.6 s_lab off the label's lane (beyond perp_frac 0.5) is refused, even "
          "as the only box", side == ([-1], [0], 0), str(side))
    lane = hand_assoc([A], [5.0], [sq(102, 100), sq(84, 100)])
    check("(10) association: same-lane ambiguity (its own box 2 px ahead, IoU 0.82, and a same-size box 16 px behind "
          "in the lane, equal cost) is refused, with no IoU fallback", lane == ([-1, -1], [0, 0], 1), str(lane))
    nan = float("nan")
    static = hand_assoc([A], [nan], [sq(102, 100)]) + hand_assoc([A], [0.0], [sq(112, 100)])
    check("(10) association: labels without motion (no k = 1 geometry, or d1 = 0) use the IoU fallback (0.5): IoU "
          "0.82 matched (via 2), IoU 0.25 not", static == ([0], [2], 0, [-1], [0], 0), str(static))
    none = hand_assoc([A], [5.0], [sq(140, 100), sq(100, 112), sq(100, 100, 34.0)])
    check("(10) association: a moving label without admissible box (40 px ahead, 12 px to the side, 1.7 x larger) "
          "stays unmatched", none == ([-1, -1, -1], [0, 0, 0], 0), str(none))
    rival = hand_assoc([A, sq(115, 100)], [5.0, nan], [sq(115, 100)])
    check("(10) association: a moving label does not take the box of a label without motion inside its window (that "
          "label is a rival, moved with the taker); the box then goes to its own label by the IoU fallback",
          rival == ([1], [2], 1), str(rival))
    par = hand_assoc([A, sq(100, 112)], [5.0, 5.0], [sq(110, 100), sq(110, 112)])
    check("(10) association: two labels moving in parallel lanes 0.6 s_lab apart each take their own leading box",
          par == ([0, 1], [1, 1], 0), str(par))
    slow = hand_assoc([A], [0.5], [sq(112, 100)])
    check("(10) association: the window scales with d1 (d1 0.5 px: 11.9 px, a box 12 px ahead is refused)",
          slow == ([-1], [0], 0), str(slow))


def assoc_contrast(r, sh, params, lam, mu):
    """Label association of contract 3.6 on one recording against the version-1 rule: (lost, kept, right) = fast
    labels (label geometry at k = 1: rho >= fast_lab and min_rho) at decision times that greedy IoU >= 0.5 leaves
    unmatched, how many of them association A matches, and how many of these to the right object (the detection
    within 3 px of c_lab + lam mu d1 u, the synthetic synchronous box)."""
    g = r["_debug"]
    P = tracks.pass_rows(sh)
    det_box = np.asarray(sh["det_box"], dtype=np.float64).reshape(-1, 4)
    S = tracks.sync_detections(P, g["seq"], det_box, np.asarray(sh["det_score"], dtype=np.float64),
                               params["score_min"], params["dedupe_iou"])
    lab_t = np.asarray(sh["lab_t_idx"]).astype(np.int64)
    lab_row = np.asarray(sh["lab_row"]).astype(np.int64)
    lab_box = np.asarray(sh["lab_box"], dtype=np.float64).reshape(-1, 4)
    side = np.minimum(lab_box[:, 2] - lab_box[:, 0], lab_box[:, 3] - lab_box[:, 1])
    ok = (np.asarray(sh["lab_eval"]) != 0) & (side >= params["min_side_px"])
    lab_by_t = {}
    for i in np.nonzero(ok)[0]:
        lab_by_t.setdefault(int(lab_t[i]), []).append(int(i))
    lab_by_t = {t: np.asarray(v, dtype=np.int64) for t, v in lab_by_t.items()}
    m_iou = tracks.match_labels(g["seq"], S, lab_by_t, lab_box, 0.5)
    iou_set = set(int(x) for x in m_iou[m_iou >= 0])
    a_map = {int(li): d for d, li in enumerate(g["label_match"]) if li >= 0}
    geo = analysis.label_geometry(sh, decisions_only=True, ks=(1,), include_missing=False)
    gk = {(int(t), int(rw)): i for i, (t, rw) in enumerate(zip(geo["t_idx"], geo["row"]))}
    seq = set(int(t) for t in g["seq"])
    clab = tracks.centres(lab_box)
    lost = kept = right = 0
    for li in np.nonzero(ok)[0]:
        gi = gk.get((int(lab_t[li]), int(lab_row[li])))
        if int(lab_t[li]) not in seq or gi is None or not geo["d"][gi] > 1e-9:
            continue
        rho = geo["rho"][gi]
        if not (rho >= params["fast_lab"] and rho >= params["min_rho"]) or int(li) in iou_set:
            continue
        lost += 1
        d = a_map.get(int(li))
        if d is None:
            continue
        kept += 1
        u = np.array([geo["dx"][gi], geo["dy"][gi]]) / geo["d"][gi]
        right += int(np.linalg.norm(S["c"][d] - (clab[li] + lam * mu * geo["d"][gi] * u)) <= 3.0)
    return lost, kept, right


def checks_high_trust_v2():
    """(10) High-trust cells (xcal_synth.HIGH_TRUST: lam 0.95, square boxes, rho 0.22-0.5 per frame, readout truncated
    at 0.3 object sizes), CAFR-like stateless stride 2 with the withheld pass, planted 0 and 80 ms, 6 recordings."""
    lam = xcal_synth.HIGH_TRUST["lam"]
    for mu, truth, seed in ((0.0, 0.0, 1707), (2.0, 80.0, 1808)):
        kw = dict(xcal_synth.HIGH_TRUST, mu=mu, b_w=1.5, noise_px=0.5, stride=2, mode="stateless")
        sh = xcal_synth.synth_cell("xt", 6, seed, **kw)
        res = analyse(sh, "xt", debug=True)
        c = timing.summarize_cell("xt", res, cfg_of(mu))
        tag = "(10) high trust (lam 0.95, readout cap 0.3 sizes), planted {:g} ms".format(truth)
        check_trust_rows(c, lam, truth, tag)
        mh = c["internal_delay"]["mu_hat_ms"]
        check(tag + ": mu_hat within 6 ms", mh["status"] == "ok" and abs(mh["est"] - truth) <= 6.0,
              "mu_hat %.2f [%.2f, %.2f] ms, panel %d, L_w %.3f px (rows %d)" % (
                  mh["est"], mh["lo"], mh["hi"], c["internal_delay"]["n_panel"], c["internal_delay"]["L_w_px"]["est"],
                  c["internal_delay"]["L_w_px"]["n"]))
        fails, txt = 0, []
        for k in (1, 2):
            hat = c["lambda_hat"]["iv"]["k%d" % k]["fast"]
            lab = c["lambda_lab"]["k%d" % k]["fast"]
            within = lab["est"] != 0 and abs(hat["est"] / lab["est"] - 1.0) <= 0.25
            in_ci = lab["lo"] <= hat["est"] <= lab["hi"]
            fails += int(not (within or in_ci) and lab["est"] < 0.5 * lam)
            txt.append("k%d lambda_hat %.3f vs readout lambda_lab %.3f [%.3f, %.3f]" % (k, hat["est"], lab["est"],
                                                                                       lab["lo"], lab["hi"]))
        check(tag + ": contrast, the readout lambda_lab is truncated (below lam / 2) and the version-1 G1 inputs "
              "(lambda_hat iv fast vs readout lambda_lab) fail the trust rule at k = 1 and 2", fails == 2,
              "; ".join(txt))
        if truth > 0:
            rl = -c["sync_lag_ms"]["est"]
            check(tag + ": contrast, the readout lead is truncated below 10 ms (version-1 G3 would fail for fix2)",
                  rl < 10.0, "readout lead %.2f ms, lead_det %.2f ms" % (rl, -c["sync_lag_det_ms"]["est"]))
            tot = [assoc_contrast(r, s, PARAMS, lam, mu) for r, s in zip(res, sh)]
            lost, kept, right = (sum(x[i] for x in tot) for i in range(3))
            check(tag + ": association A keeps at least 90% of the fast labels that IoU >= 0.5 loses, at the right "
                  "object", lost >= 200 and kept >= 0.9 * lost and right >= 0.99 * kept,
                  "IoU >= 0.5 loses %d fast labels; association A keeps %d (%.1f%%), %d at the right object" % (
                      lost, kept, 100.0 * kept / max(lost, 1), right))


# ----------------------------------------------------------------------------------------------- checks 7-8
E2E = {
    "x_cafr_fix0_s0": ("explore/dumps", dict(lam=0.15, mu=0.0, b_w=1.5, stride=2, rho_range=(0.22, 0.32),
                                             size_range=(15.0, 30.0), mode="stateless", T=120)),
    "x_cafr_fix2_s0": ("explore/dumps", dict(lam=0.15, mu=2.0, b_w=1.5, stride=2, rho_range=(0.22, 0.32),
                                             size_range=(15.0, 30.0), mode="stateless", T=120)),
    "x_faod_align_persist": ("explore/dumps", dict(lam=0.3, mode="persistent", arms=("sync", "lag"),
                                                   rho_range=(0.05, 0.3), T=100)),
    "faod_pku_ts_persist": ("dumps", dict(lam=0.02, mode="persistent", arms=("sync", "lag"), T=100)),
    "era_pku_s0": ("dumps", dict(lam=0.02, arms=("sync", "lag"), give_tracks=False, jitter_px=0.3, dup_prob=0.2,
                                 n_obj=2, p_drop=0.3, fp_per_frame=0, T=100)),
}
CELL_KEYS = ("dataset", "host", "mode", "interval_ms", "stride", "ks", "n_recordings", "failed_recordings", "role",
             "lambda_hat", "lambda_hat_sub", "lambda_lab_det", "sync_lag_det_ms", "lambda_lab", "latency_lab_ms",
             "sync_lag_ms", "internal_delay", "correction", "timing_card", "stride_emulation", "diag")
CORR_KEYS = ("mu_frames", "ages", "n_rows", "bias_ms_before", "bias_ms_after", "n_by_age", "R", "rms_px_before",
             "rms_px_after", "rms_reduction", "bias_pooled_ms_before", "bias_pooled_ms_after", "transfer")


def run_xcal(args, env):
    p = subprocess.run([sys.executable, os.path.join(CODE, "xscripts", "xcal_run.py")] + args, cwd=CODE, env=env,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=1200)
    return p.returncode, p.stdout.decode("utf-8", "replace")


def check_end_to_end(tmp):
    root = os.path.join(tmp, "p11root")
    shards_of = {}
    for seed, (cell, (dumps, kw)) in enumerate(sorted(E2E.items())):
        shards_of[cell] = xcal_synth.synth_cell(cell, 3, 600 + seed, **kw)
        xcal_synth.write_shards(shards_of[cell], os.path.join(root, dumps), cell)
    with open(os.path.join(root, "dumps", "era_pku_s0", "zz_corrupt_test_normal.npz"), "wb") as f:
        f.write(b"this is not an npz file" * 10)
    cfg = {"schema": "xcal.explore.v1", "roots": {"dumps": "explore/dumps", "results": "explore/results",
                                                  "registration": "explore/registration"},
           "analysis_cells": {c: {"dumps": d, "dataset": "pku", "host": "synth"} for c, (d, _) in E2E.items()}}
    cfg["analysis_cells"]["era_dsec_hr"] = {"dumps": "dumps", "dataset": "dsec", "host": "era"}  # no folder
    cfg_path = os.path.join(tmp, "explore_synth.yaml")
    with open(cfg_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("# synthetic explore config of tests/selftest_xcal.py\n" + yaml.safe_dump(cfg, sort_keys=True))
    env = dict(os.environ, P11_LOCAL_TEST="1", P11_ROOT=root, PYTHONDONTWRITEBYTECODE="1")
    out = os.path.join(tmp, "xcal_out")
    rc, text = run_xcal(["--explore-config", cfg_path, "--out", out, "--workers", "2", "--no-registration-check"], env)
    check("(7) xcal_run.py exits 0 on the synthetic dumps", rc == 0, "exit {}".format(rc))
    if rc != 0:
        print(text[-3000:])
        return
    with open(os.path.join(out, "xcal.json"), "r", encoding="utf-8") as f:
        raw = f.read()

    def no_const(x):
        raise ValueError("non-JSON constant {}".format(x))
    try:
        doc = json.loads(raw, parse_constant=no_const)
        strict = True
    except ValueError:
        doc, strict = json.loads(raw), False
    check("(7) xcal.json is strict JSON (nan and inf written as null)", strict)
    top = ("schema", "created", "code_root", "registration", "criteria_schema", "criteria_sha256",
           "explore_config_sha256", "workers", "cells")
    check("(7) xcal.json top-level keys (section 5; schema xcal.v2, criteria xcal.criteria.v2)",
          all(k in doc for k in top) and doc["schema"] == "xcal.v2" and doc["criteria_schema"] == "xcal.criteria.v2"
          and doc["workers"] == 2 and doc["registration"] == {"dir": None, "sha256sums_sha256": None,
                                                              "verified": False}
          and len(doc["criteria_sha256"]) == 64, str(sorted(doc)))
    cells = doc.get("cells", {})
    check("(7) default cells: every analysis cell with shards, not the empty one",
          sorted(cells) == sorted(E2E), str(sorted(cells)))
    miss = []
    for cell, c in cells.items():
        miss += ["{}.{}".format(cell, k) for k in CELL_KEYS if k not in c]
        miss += ["{}.correction.{}".format(cell, k) for k in CORR_KEYS if k not in c.get("correction", {})]
        for k in ("k1", "k2", "k3", "k4"):
            for est in ("iv", "sym"):
                blk = c["lambda_hat"][est][k]
                if not (iv_ok(blk["fast"]) and iv_ok(blk["moving"]) and len(blk["bins"]) == 5
                        and all(iv_ok(b) for b in blk["bins"])):
                    miss.append("{}.lambda_hat.{}.{}".format(cell, est, k))
            if not (iv_ok(c["lambda_lab"][k]["fast"]) and iv_ok(c["lambda_lab"][k]["fast_or_small"])
                    and iv_ok(c["latency_lab_ms"][k])):
                miss.append("{}.lambda_lab/latency.{}".format(cell, k))
            if not (iv_ok(c["lambda_hat_sub"][k]) and iv_ok(c["lambda_lab_det"][k])
                    and c["lambda_hat_sub"][k].get("n") == c["lambda_lab_det"][k].get("n")):
                miss.append("{}.lambda_hat_sub/lambda_lab_det.{}".format(cell, k))
        idl = c["internal_delay"]
        miss += ["{}.internal_delay.{}".format(cell, k) for k in ("available", "mu_frames_config", "L_w_px",
                                                                  "curve_px", "mu_hat_ms") if k not in idl]
        if not (iv_ok(c["sync_lag_ms"]) and iv_ok(c["sync_lag_det_ms"]) and iv_ok(c["correction"]["R"])
                and iv_ok(c["correction"]["rms_reduction"])):
            miss.append("{}.IVs".format(cell))
        miss += ["{}.timing_card.{}".format(cell, k) for k in ("lambda_lab_det", "sync_lead_det_ms", "lambda_lab",
                                                               "sync_lead_ms") if k not in c["timing_card"]]
        miss += ["{}.diag.{}".format(cell, k) for k in ("n_label_matched", "n_label_gate", "n_label_fallback",
                                                        "n_label_ambiguous", "n_sync_lag_det") if k not in c["diag"]]
        if c["ks"] != [1, 2, 3, 4] or c["interval_ms"] != 40.0:
            miss.append("{}.ks/interval".format(cell))
    check("(7) every cell has the section 5 keys and IV dicts", not miss, ", ".join(miss[:8]))
    roles = {c: cells[c]["role"] for c in cells}
    check("(7) roles from the criteria", roles == {"x_cafr_fix0_s0": "primary", "x_cafr_fix2_s0": "primary",
                                                   "x_faod_align_persist": "primary",
                                                   "faod_pku_ts_persist": "negative_control",
                                                   "era_pku_s0": "negative_control"}, str(roles))
    f0, f2 = cells["x_cafr_fix0_s0"], cells["x_cafr_fix2_s0"]
    m0, m2 = f0["internal_delay"]["mu_hat_ms"], f2["internal_delay"]["mu_hat_ms"]
    check("(7) end to end: mu_hat near 0 and 80 ms (3 recordings each)",
          m0["status"] == "ok" and m2["status"] == "ok" and abs(m0["est"]) <= 10 and abs(m2["est"] - 80) <= 10,
          "fix0 %.1f, fix2 %.1f ms" % (m0["est"], m2["est"]))
    check("(7) end to end: correction internal delay from the criteria (fix2: 2 frames, ages 0, 1, 3, 4)",
          f2["correction"]["mu_frames"] == 2.0 and f2["correction"]["ages"] == [0, 1, 3, 4]
          and f0["correction"]["ages"] == [1, 2, 3, 4], "{} {}".format(f2["correction"]["ages"],
                                                                      f0["correction"]["ages"]))
    lead2 = -f2["sync_lag_ms"]["est"]
    check("(7) end to end: sync lead of fix2 near 12 ms", 6.0 <= lead2 <= 18.0, "lead %.2f ms" % lead2)
    ld2, ld0 = -f2["sync_lag_det_ms"]["est"], -f0["sync_lag_det_ms"]["est"]
    check("(7) end to end: lead_det (detection boxes, contract 3.4 C) of fix2 near 12 ms, of fix0 near 0",
          6.0 <= ld2 <= 18.0 and abs(ld0) < 3.0 and f2["timing_card"]["sync_lead_det_ms"] == ld2,
          "fix2 %.2f ms, fix0 %.2f ms" % (ld2, ld0))
    al = cells["x_faod_align_persist"]
    la = al["lambda_hat"]["iv"]["k1"]["fast"]["est"]
    check("(7) persistent primary: lambda_hat k1 fast near 0.3, no withheld, stride emulation reported",
          abs(la - 0.3) <= 0.03 and al["internal_delay"]["available"] is False and al["stride_emulation"] is not None
          and al["mode"] == "persistent", "lambda_hat %.4f" % la)
    nc = cells["faod_pku_ts_persist"]["correction"]
    check("(7) negative control: rms_after <= 1.02 rms_before",
          nc["rms_px_after"] is not None and nc["rms_px_after"] <= 1.02 * nc["rms_px_before"],
          "%s -> %s" % (nc["rms_px_before"], nc["rms_px_after"]))
    era = cells["era_pku_s0"]
    paths = sorted(os.path.join(root, "dumps", "era_pku_s0", analysis.canonical_rec(sh["meta"]["rec"]) + ".npz")
                   for sh in shards_of["era_pku_s0"])
    full = [schema.load_shard(p) for p in paths]
    tabs = [analysis.measure(sh) for sh in full]
    bad = []
    for k in (1, 2, 3, 4):
        for stratum in ("fast", "fast_or_small"):
            est, _ = direct_lab(tabs, k, stratum)
            got = era["lambda_lab"]["k%d" % k][stratum]["est"]
            if got is None or rel(got, est) >= 1e-9:
                bad.append("k%d %s %s vs %.12f" % (k, stratum, got, est))
    check("(2) end to end (labels with jitter, no track ids): JSON lambda_lab equals analysis.measure", not bad,
          "; ".join(bad))
    dg = era["diag"]
    empty = sum(1 for sh in full for t in np.unique(sh["det_frames"][:, 0])
                if not ((sh["det_t_idx"] == t) & (sh["det_arm"] == 0)).any())
    check("(7) dedupe and empty passes: duplicates removed, empty sync passes kept as decision positions",
          dg["n_dedup"] < dg["n_sync_scored"] and empty > 0 and dg["n_decisions"] == sum(
              int(np.sum(sh["lab_decision"])) for sh in full),
          "scored %d, kept %d, empty sync passes %d" % (dg["n_sync_scored"], dg["n_dedup"], empty))
    fr = era["failed_recordings"]
    check("(8) a corrupt recording is reported, listed and excluded",
          era["n_recordings"] == 3 and len(fr) == 1 and fr[0]["rec"] == "zz_corrupt_test_normal"
          and "[!]" in text and "zz_corrupt_test_normal" in text, "failed {}".format(fr))
    with open(os.path.join(out, "xcal.md"), "r", encoding="utf-8") as f:
        md = f.read()
    check("(7) xcal.md names every cell and the failed recording",
          all("## {} ".format(c) in md for c in cells) and "zz_corrupt_test_normal" in md)
    check("(7) xcal.md: lambda_lab_det on the rows of B, the sync lag of the detection boxes, the label association "
          "and the readout columns labelled as the version-1 reference",
          "lambda_lab_det (rows of B)" in md and "Sync lag of the detection boxes (G3" in md
          and "Version-1 readout reference" in md and "Label association (contract 3.6)" in md)
    crit_v1 = os.path.join(tmp, "criteria_v1_schema.yaml")
    with open(os.path.join(CODE, "config", "xcal_criteria.yaml"), "rb") as f:
        raw_crit = f.read()
    with open(crit_v1, "wb") as f:
        f.write(raw_crit.replace(b"schema: xcal.criteria.v2", b"schema: xcal.criteria.v1"))
    rc7, t7 = run_xcal(["--explore-config", cfg_path, "--criteria", crit_v1, "--out", os.path.join(tmp, "o7"),
                        "--no-registration-check"], env)
    check("(7) criteria of another schema (xcal.criteria.v1) are refused: this code implements criteria version 2",
          rc7 == 1 and "xcal.criteria.v1" in t7 and "xcal.criteria.v2" in t7 and not os.path.exists(
              os.path.join(tmp, "o7")), "exit {}".format(rc7))
    # refusals
    rc2, t2 = run_xcal(["--explore-config", cfg_path, "--out", out, "--no-registration-check"], env)
    check("(7) a non-empty --out is refused", rc2 == 1 and "[!]" in t2, "exit {}".format(rc2))
    rc3, t3 = run_xcal(["--explore-config", cfg_path, "--out", os.path.join(tmp, "o3")], env)
    check("(7) without a registration the run is refused", rc3 == 1 and "[!]" in t3 and "registration" in t3,
          "exit {}".format(rc3))
    env4 = {k: v for k, v in env.items() if k != "P11_LOCAL_TEST"}
    rc4, t4 = run_xcal(["--explore-config", cfg_path, "--out", os.path.join(tmp, "o4"), "--no-registration-check"],
                       env4)
    check("(7) --no-registration-check needs P11_LOCAL_TEST=1", rc4 == 1 and "P11_LOCAL_TEST" in t4,
          "exit {}".format(rc4))
    rc5, t5 = run_xcal(["--explore-config", cfg_path, "--out", os.path.join(tmp, "o5"), "--cells", "nope",
                        "--no-registration-check"], env)
    check("(7) an unknown cell is refused", rc5 == 1 and "nope" in t5, "exit {}".format(rc5))
    o6 = os.path.join(tmp, "o6")
    rc6, t6 = run_xcal(["--explore-config", cfg_path, "--out", o6, "--cells", "era_pku_s0", "--recs",
                        "rec0_test_normal,rec2_test_motion_blur", "--workers", "1", "--no-registration-check"], env)
    doc6 = {}
    if rc6 == 0:
        with open(os.path.join(o6, "xcal.json"), "r", encoding="utf-8") as f:
            doc6 = json.load(f)
    c6 = (doc6.get("cells") or {}).get("era_pku_s0") or {}
    check("(7) --cells, --recs and --workers 1 (in-process) restrict the run", rc6 == 0 and list(doc6["cells"]) ==
          ["era_pku_s0"] and c6.get("n_recordings") == 2 and not c6.get("failed_recordings")
          and doc6["workers"] == 1, "exit {}, recordings {}".format(rc6, c6.get("n_recordings")))


def check_mu_sources():
    """Internal delay of the correction: the criteria value wins; a cell the criteria do not list takes
    internal_delay_frames of its explore analysis cell (follow-up cells of 2026-11-27); else mu = 0 (default)."""
    with open(os.path.join(CODE, "config", "xcal_criteria.yaml"), encoding="utf-8") as f:
        crit = yaml.safe_load(f)
    a = timing.cell_config("x_cafr_fix2_s0", crit, "pku", "cafr", analysis_cell={"internal_delay_frames": 0})
    b = timing.cell_config("x_dagr_dsec", crit, "dsec", "dagr", analysis_cell={"internal_delay_frames": 1})
    c = timing.cell_config("x_unlisted", crit, "pku", "cafr", analysis_cell={"dataset": "pku"})
    d = timing.cell_config("x_unlisted", crit, "pku", "cafr")
    check("(11) internal delay of the correction: criteria first, then the explore analysis cell, else default",
          (a["mu_frames_config"], a["mu_source"]) == (2.0, "criteria")
          and (b["mu_frames_config"], b["mu_source"]) == (1.0, "explore_config")
          and (c["mu_frames_config"], c["mu_source"]) == (None, "default")
          and (d["mu_frames_config"], d["mu_source"]) == (None, "default"),
          [(x["mu_frames_config"], x["mu_source"]) for x in (a, b, c, d)])


def main(tmp):
    os.makedirs(tmp, exist_ok=True)
    check_mu_sources()
    check_helpers()
    check_motion_gate()
    check_label_association()
    checks_estimators()
    checks_high_trust()
    checks_high_trust_v2()
    checks_convoys()
    check_end_to_end(tmp)
    print("SELFTEST xcal", "FAILED: " + ", ".join(FAILS) if FAILS else "ALL PASSED")
    return 1 if FAILS else 0


if __name__ == "__main__":
    os.environ.setdefault("P11_LOCAL_TEST", "1")
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "."))
