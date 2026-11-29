"""Self-test of p11.ep_gateu (WP14): kappa per cell with and without the jitter factor, testability, levels and
naming, S5, control ratios, the aligned cells and the forest plot (numpy only; no detector, no torch).

Run: P11_LOCAL_TEST=1 python tests/selftest_ep_gateu.py <tmpdir>

Synthetic cells come from tests.synth.synth_table: the lag arm pulls the box back by lam of the true displacement,
the shift arm follows the applied translation by lam_shift, so kappa is (lam / lam_shift)^2 up to noise; label jitter
enters the displacement estimators exactly as in analysis.measure.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from p11 import analysis as A  # noqa: E402
from p11 import ep_gateu as G  # noqa: E402
from p11 import jitter as JIT  # noqa: E402
from tests import synth  # noqa: E402

FAILS = []
ALL_ARMS = ("sync", "lag", "shift", "shift_rand", "shift_cross", "shift_away", "paste_disp", "paste_app")


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + ("  ({})".format(info) if info else ""))
    if not cond:
        FAILS.append(name)


def table(seed, n_rec=10, n_per=120, **kw):
    kw = dict(dict(lam=0.4, lam_shift=0.4, noise_px=0.3, arms=ALL_ARMS, control_ks=(2,), rho_range=(0.05, 0.4)), **kw)
    return synth.synth_table(n_rec, n_per, seed, **kw)


def reg_base(level_cap=None):
    f = {"pooled": 1.0, "k1": 1.0, "k2": 1.0, "k3": 1.0, "k4": 1.0}
    return dict(min_rho=0.10, min_objects=20, kappa_margin=[0.8, 1.25], testability_lambda_shift_min=0.10,
                paste_app_max=0.2, bias_share_min=0.8, spread_ratio_max=1.10,
                kappa_factor={"pku": dict(f), "dsec_det640": dict(f), "dsec_tomy": dict(f), "dsec_dagr": dict(f)},
                k1_excluded={"pku": False, "dsec_det640": False, "dsec_tomy": False, "dsec_dagr": False},
                sigma_j={"pku": 0.0, "dsec_det640": 0.0, "dsec_tomy": 0.0, "dsec_dagr": 0.0},
                lambda_bin_edges={"pku": [0.15, 0.25, 0.40, 0.70], "dsec_det640": [0.15, 0.25, 0.40, 0.70]},
                gate_u={"level_cap": level_cap}, seed=20261124)


CFG = {"combinations": {"era_pku": {"cells": ["era_pku_s0", "era_pku_ft"], "require_all": True},
                        "cafr_pku": {"cells": ["cafr_pku_s0"], "require_all": True},
                        "cafr_dsec": {"cells": ["cafr_dsecdet_ft"], "require_all": True}},
       "excluded": {"dagr_dsec": {"cells": ["dagr_dsec"], "reason": "lag-one pairing"}},
       "forest_only": ["cafr_dsec"],
       "aligned": ["faod_pku_align", "faod_pku_ts", "era_dsec_ctaa"]}
CELLS = {"era_pku_s0": dict(dataset="pku", pool=True), "era_pku_ft": dict(dataset="pku", pool=False),
         "cafr_pku_s0": dict(dataset="pku", pool=True), "cafr_dsecdet_ft": dict(dataset="dsec_det640", pool=True),
         "cafr_dsec": dict(dataset="dsec_tomy", pool=True),
         "dagr_dsec": dict(dataset="dsec_dagr", pool=False, exploratory="lag-one pairing: exploratory"),
         "faod_pku_align": dict(dataset="pku", pool=False), "faod_pku_ts": dict(dataset="pku", pool=False),
         "era_dsec_ctaa": dict(dataset="dsec", pool=False)}
SPEC = {"alpha": 0.05, "naming": "holm", "level": 0.90, "combinations": ["era_pku", "cafr_pku", "cafr_dsec"],
        "control_k": 2, "criteria": {"margin": "kappa_margin", "testability": "testability_lambda_shift_min",
                                     "paste_app_max": "paste_app_max", "bias_share_min": "bias_share_min",
                                     "factor": "kappa_factor", "level_cap": "gate_u"},
        "parts": {"S5": {"level": 0.90, "margin": "kappa_margin"}}}


def ctx_for(tabs, reg, completed=None):
    comp = {c: True for c in tabs}
    comp.update(completed or {})
    cells = {c: dict(CELLS[c]) for c in CELLS}
    return {"cfg": CFG, "reg": reg, "cells": cells, "tab": dict(tabs), "paths": {}, "acceptance": {},
            "completed": comp, "results": {}}


def main(tmp):
    os.makedirs(tmp, exist_ok=True)
    reg = reg_base()

    # 1. equal response to lag and shift: kappa near 1, TOST passes; lam = 2 lam_shift: kappa near 4, fails
    t1 = table(1)
    k1 = G.kappa_cell(t1, reg)
    check("equal response: kappa near 1", abs(k1["kappa"]["est"] - 1) < 0.1, str(k1["kappa"]))
    check("equal response: TOST passes with and without the factor", k1["tost"] and k1["tost_corrected"]
          and k1["p_tost"] <= 0.05, "p {:.2e}".format(k1["p_tost"]))
    check("kappa_cell returns the contract keys", all(k in k1 for k in (
        "status", "n", "n_recordings", "kappa", "kappa_corrected", "log_est", "log_se", "df", "factor", "p_tost",
        "p_tost_corrected", "tost", "tost_corrected", "per_k")) and sorted(k1["per_k"]) == [1, 2, 3, 4])
    t4 = table(2, lam=0.8, lam_shift=0.4)
    k4 = G.kappa_cell(t4, reg)
    check("lam = 2 lam_shift: kappa near 4, fails", abs(k4["kappa"]["est"] - 4) < 0.6 and not k4["tost"]
          and k4["p_tost"] > 0.05, "{:.3f}".format(k4["kappa"]["est"]))
    kx = G.kappa_cell(t1, dict(reg, k1_excluded={"pku": True}), ds="pku")
    check("k1_excluded drops k = 1", kx["ks"] == [2, 3, 4] and sorted(kx["per_k"]) == [2, 3, 4], str(kx["ks"]))
    small = A.select(t1, np.isin(t1["rec"], sorted(set(t1["rec"].tolist()))[:2]))
    ks_ = G.kappa_cell(small, reg)
    check("fewer than 3 recordings: insufficient, p = 1", ks_["status"] == "insufficient" and ks_["p_tost"] == 1.0)

    # 2. the jitter factor brings a jittered shift-equivalent cell back to 1 within 0.02
    for jit in (1.0, 1.5):
        tj = table(3, n_rec=30, n_per=300, jitter_px=jit, rho_range=(0.08, 0.3), sizes=(12.0, 24.0),
                   arms=("sync", "lag", "shift"))
        mv = lambda arm: A.select(tj, A.arm_mask(tj, arm) & (tj["rho"] >= 0.10))  # noqa: E731
        il, _, _ = A.kappa_pairs(mv("lag"), mv("shift"))
        lag = mv("lag")
        f = JIT.kappa_factor(lag["d"][il], lag["a"][il], lag["b"][il], lag["c"][il], jit)
        kj = G.kappa_cell(tj, reg, factor=f)
        kc, ku = kj["kappa_corrected"]["est"], kj["kappa"]["est"]
        check("jitter {} px: corrected kappa within 0.02 of 1 and closer to 1 than uncorrected".format(jit),
              abs(kc - 1) <= 0.02 and abs(kc - 1) < abs(ku - 1) and kj["tost_corrected"],
              "kappa {:.4f} f {:.4f} corrected {:.4f}".format(ku, f, kc))
    kf = G.kappa_cell(t1, reg, factor={"pooled": 0.5, "k1": 0.25, "k2": 0.5})
    check("factor mapping: pooled and per-k factors divide kappa",
          abs(kf["kappa_corrected"]["est"] - 2 * kf["kappa"]["est"]) < 1e-12
          and abs(kf["per_k"][1]["kappa_corrected"]["est"] - 4 * kf["per_k"][1]["kappa"]["est"]) < 1e-12
          and abs(kf["per_k"][3]["kappa_corrected"]["est"] - 2 * kf["per_k"][3]["kappa"]["est"]) < 1e-12)

    # 6. random-direction control: C_nat / C_arm near 2, reciprocal near 0.5
    cr = G.control_ratios(table(4, n_rec=12, n_per=300), reg)
    rnd = cr["arms"]["shift_rand"]
    check("random direction: C_nat / C_arm near 2", abs(rnd["est"] - 2) < 0.3, "{:.3f} [{:.3f}, {:.3f}]".format(
        rnd["est"], rnd["lo"], rnd["hi"]))
    check("random direction: reciprocal C_arm / C_nat near 0.5", abs(rnd["reciprocal"]["est"] - 0.5) < 0.08,
          "{:.3f}".format(rnd["reciprocal"]["est"]))
    check("control ratios carry intervals and the geometry note", np.isfinite(rnd["lo"]) and rnd["lo"] < rnd["est"]
          < rnd["hi"] and any("random direction" in n for n in cr["notes"]))

    # 3 and 4. levels, naming, testability, missing cells
    good = {"era_pku_s0": table(10), "era_pku_ft": table(11), "cafr_pku_s0": table(12),
            "cafr_dsecdet_ft": table(13, n_rec=13)}
    r = G.run(ctx_for(good, reg), SPEC)
    check("three equivalent combinations with paste and bias conditions: level 1", r["level"] == 1 and r["pass"]
          and r["X"] == 3 and r["n_named"] == 3, "level {} X {} named {} notes {}".format(
              r["level"], r["X"], r["naming"]["named"], r["notes"]))
    check("level 1 conditions reported: pooled paste_app upper limit <= 0.2, bias share >= 0.8",
          r["secondary"]["paste_app"]["pass"] and r["secondary"]["bias_share"]["pass"],
          "paste {} bias {}".format(r["secondary"]["paste_app"]["pooled"].get("hi"),
                                    {c: v.get("lo") for c, v in r["secondary"]["bias_share"]["cells"].items()}))
    s5 = r["parts"]["S5"]
    check("S5: displacement-only paste over shift pooled inside [0.8, 1.25]", s5["pass"] is True,
          "{:.3f} [{:.3f}, {:.3f}]".format(s5["est"], s5["lo"], s5["hi"]))
    check("combination p is the largest TOST p over cells and versions", abs(r["combinations"]["era_pku"]["p"] - max(
        max(v["kappa"]["p_tost"], v["kappa"]["p_tost_corrected"])
        for v in r["combinations"]["era_pku"]["cell_results"].values())) < 1e-15)
    one_bad = dict(good, cafr_dsecdet_ft=table(14, n_rec=13, lam=0.8))
    r2 = G.run(ctx_for(one_bad, reg), SPEC)
    check("one combination fails: level 2, two of three named", r2["level"] == 2 and r2["n_named"] == 2
          and "cafr_dsec" not in r2["naming"]["named"] and r2["wording"]["key"] == "level2", str(r2["naming"]))
    two_bad = dict(one_bad, cafr_pku_s0=table(15, lam=0.8))
    r3 = G.run(ctx_for(two_bad, reg), SPEC)
    check("two combinations fail: level 3", r3["level"] == 3 and r3["wording"]["key"] == "level3",
          str(r3["naming"]["named"]))
    rc = G.run(ctx_for(good, reg_base(level_cap=2)), SPEC)
    check("pilot cap: level 1 capped at 2", rc["level"] == 2 and rc["level_uncapped"] == 1
          and any("capped" in n for n in rc["notes"]))
    rm = G.run(ctx_for(good, reg, completed={"era_pku_ft": False}), SPEC)
    check("missing cell: combination stays in [X] with p = 1 (failure, not untestable)",
          rm["X"] == 3 and rm["combinations"]["era_pku"]["status"] == "missing"
          and rm["combinations"]["era_pku"]["p"] == 1.0 and rm["level"] == 2, "X {} level {}".format(rm["X"],
                                                                                                    rm["level"]))
    unt = dict(good, cafr_dsecdet_ft=table(16, n_rec=13, lam_shift=0.05, lam=0.05))
    ru = G.run(ctx_for(unt, reg), SPEC)
    tst = ru["combinations"]["cafr_dsec"]["cell_results"]["cafr_dsecdet_ft"]["testability"]
    check("untestable cell (lambda_shift 0.05): leaves [X]", ru["X"] == 2 and not ru["combinations"]["cafr_dsec"][
        "in_X"] and ru["combinations"]["cafr_dsec"]["text"] == G.UNTESTABLE_TEXT, "lambda_shift {:.3f}".format(
            tst["lambda_shift"]))
    check("untestable combination leaves the S5 pooling", "cafr_dsec" not in ru["parts"]["S5"]["entries"])
    check("testability from the shift arm passes for an ordinary cell",
          G.testability(good["cafr_pku_s0"], reg)["testable"] is True)

    # aligned cells and the Time Shift / Align ratio (secondary)
    ali = dict(good, faod_pku_ts=table(17, lam=0.2), faod_pku_align=table(18, lam=0.3))
    ra = G.run(ctx_for(ali, reg), SPEC)
    al = ra["secondary"]["aligned"]
    check("aligned PKU cells: direction consistent (upper limit of kappa below 1)",
          al["faod_pku_ts"]["consistent"] and al["faod_pku_align"]["consistent"] and "era_dsec_ctaa" not in al)
    tsa = ra["secondary"]["ratio_ts_align"]
    check("kappa(TS) / kappa(Align) <= 1 at k = 1", tsa["status"] == "ok" and tsa["pass_secondary"]
          and abs(tsa["est"] - (0.2 / 0.3) ** 2) < 0.15, "{:.3f} [{:.3f}, {:.3f}]".format(tsa["est"], tsa["lo"],
                                                                                         tsa["hi"]))
    tsb = G.ratio_ts_align(table(19, lam=0.4), table(20, lam=0.3), reg)
    check("kappa(TS) / kappa(Align) above 1 fails the secondary test", tsb["pass_secondary"] is False)

    # 5. forest: pool: false never pooled, kappa <= 0 listed and not pooled
    neg = table(21)
    lagm = A.arm_mask(neg, "lag")
    neg["par"] = np.where(lagm, 0.5 * neg["par_sync"], neg["par"])  # stale box closer to the label than sync
    kn = G.kappa_cell(neg, reg)
    check("kappa <= 0 reported as it is (no truncation) and fails", kn["kappa"]["est"] < 0 and not kn["tost"]
          and kn["p_tost"] == 1.0 and kn["kappa"]["scale"] == "linear", str(kn["kappa"]["est"]))
    fo_tabs = dict(good, cafr_dsec=table(22, n_rec=5), dagr_dsec=table(23, n_rec=13))
    cfx = ctx_for(fo_tabs, reg)
    fr = G.forest(cfx, SPEC)
    mem = fr["pooled"]["members"]
    check("forest: pooled members are the first cells of testable combinations with pool: true",
          sorted(mem) == ["cafr_dsecdet_ft", "cafr_pku_s0", "era_pku_s0"], str(mem))
    check("forest: every cell with shift rows listed, pool: false cells not pooled",
          {e["cell"] for e in fr["entries"]} >= {"era_pku_ft", "cafr_dsec", "dagr_dsec"}
          and not any(e["member"] for e in fr["entries"] if e["cell"] in ("era_pku_ft", "dagr_dsec", "cafr_dsec")))
    check("forest: random effects without a prediction interval", "pi_lo" not in fr["pooled"]
          and abs(fr["pooled"]["est"] - 1) < 0.1, str({k: fr["pooled"].get(k) for k in ("est", "lo", "hi", "k")}))
    cfx2 = ctx_for(dict(good, cafr_pku_s0=neg), reg)
    cfx2["cells"]["era_pku_s0"]["pool"] = False
    fr2 = G.forest(cfx2, SPEC)
    by = {e["cell"]: e for e in fr2["entries"]}
    check("forest: kappa <= 0 member listed with a note, not pooled", not by["cafr_pku_s0"]["member"]
          and "no truncation" in by["cafr_pku_s0"]["note"], by["cafr_pku_s0"]["note"])
    check("forest: a first cell with pool: false is not pooled", not by["era_pku_s0"]["member"]
          and fr2["pooled"]["members"] == ["cafr_dsecdet_ft"], str(fr2["pooled"]["members"]))
    rx = G.run(cfx, SPEC)
    check("excluded and forest-only cells reported as exploratory, outside the IUT",
          set(rx["secondary"]["exploratory"]) == {"dagr_dsec", "cafr_dsec"} and rx["X"] == 3
          and "dagr_dsec" not in rx["combinations"])

    if FAILS:
        print("SELFTEST ep_gateu FAILED: " + ", ".join(FAILS))
        return 1
    print("SELFTEST ep_gateu ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else os.path.join("tmp_selftest", "ep_gateu")))
