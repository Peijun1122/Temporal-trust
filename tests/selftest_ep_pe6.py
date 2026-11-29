"""Self-test of p11.ep_pe6 (WP13): observed and predicted localization thresholds, isotonic fit, bootstrap ratio
interval, rho_loc_lower, alpha-star panel and the blind precision helper (numpy only; no detector, no torch).

Run: P11_LOCAL_TEST=1 python tests/selftest_ep_pe6.py <tmpdir>

Synthetic model (size units, along-track, E08 code task): per object an error component common to both paths z_c,
path errors eps_E (events) and eps_R (frame), path biases bE and bR, label jitter j in pixels at t (the reference of all
errors), two object sizes. Frame withheld e_w = (z_c + eps_E + bE) s - j, events withheld e_r = (z_c + eps_R + bR) s - j,
synchronous e_s = (1 - lam0) e_w + lam0 e_r, so the synchronous box is shifted forward by b = (1 - lam0) bE + lam0 bR.
Stale frame at total rho over the lag: par_lag = e_s - pull lam0 d + noise (+ extra error); the shift arm translates
the synchronous frame by -d and the box follows by lam0.
"""
import contextlib
import io
import itertools
import json
import math
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from p11 import analysis as A  # noqa: E402
from p11 import ep_pe6 as P  # noqa: E402
from p11.schema import ARMS  # noqa: E402

FAILS = []
CODE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + ("  ({})".format(info) if info else ""))
    if not cond:
        FAILS.append(name)


def _table(cols):
    n = len(cols["rec"])
    out = {}
    for c in A.MEASURE_COLUMNS:
        if c in cols:
            out[c] = np.asarray(cols[c])
        elif c == "rec":
            out[c] = np.asarray([""] * n)
        elif c in ("t_idx", "obj", "cls", "k", "arm", "t_us", "ev_support"):
            out[c] = np.zeros(n, dtype=np.int64)
        else:
            out[c] = np.full(n, np.nan)
    out["rec"] = np.asarray(out["rec"], dtype=str)
    for c in ("t_idx", "obj", "cls", "k", "arm", "t_us", "ev_support"):
        out[c] = np.asarray(out[c], dtype=np.int64)
    out["_skipped"], out["_cell"], out["_mode"] = {}, "synth", "stateless"
    return out


def e08_table(seed, n_rec=44, n_obj=400, lam0=0.5, sE=0.10, sR=0.06, sC=0.04, jit_px=1.0, bE=0.06, bR=0.0,
              noise=0.01, extra_sd=0.0, pull=1.0, sizes=(20.0, 50.0), rho_int=(0.03, 0.35), ks=(1, 2, 3, 4)):
    rng = np.random.default_rng(seed)
    cols = {c: [] for c in ("rec", "t_idx", "obj", "k", "arm", "d", "s", "rho", "rho_int", "par", "par_sync",
                            "par_wh", "par_ew", "shift_par")}
    for r in range(n_rec):
        rec = "rec{:02d}_test_normal".format(r)
        for q in range(n_obj):
            s = float(sizes[q % len(sizes)])
            ri = rng.uniform(*rho_int)
            zc, ee, er = sC * rng.normal(), sE * rng.normal(), sR * rng.normal()
            j = jit_px * rng.normal()
            e_w = (zc + ee + bE) * s - j
            e_r = (zc + er + bR) * s - j
            e_s = (1 - lam0) * e_w + lam0 * e_r
            for k in ks:
                rho = ri * k
                d = rho * s
                lag = e_s - pull * lam0 * d + noise * s * rng.normal() + extra_sd * s * rng.normal()
                sh = e_s + lam0 * (-d) + noise * s * rng.normal()
                for arm, par, sp in (("lag", lag, 0.0), ("shift", sh, -d)):
                    cols["rec"].append(rec)
                    cols["t_idx"].append(q)
                    cols["obj"].append(0)
                    cols["k"].append(k)
                    cols["arm"].append(ARMS[arm])
                    cols["d"].append(d)
                    cols["s"].append(s)
                    cols["rho"].append(rho)
                    cols["rho_int"].append(ri)
                    cols["par"].append(par)
                    cols["par_sync"].append(e_s)
                    cols["par_wh"].append(e_w)
                    cols["par_ew"].append(e_r)
                    cols["shift_par"].append(sp)
    return _table(cols)


def phase0_edges(tab, min_rho=0.10):
    m = (tab["arm"] == ARMS["lag"]) & (tab["rho"] >= min_rho)
    q = np.quantile(tab["rho"][m], [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99])
    return [float(x) for x in q]


def reg_for(edges, B=400, coverage=True, demoted=False):
    return dict(min_rho=0.10, min_objects=20, kappa_margin=[0.8, 1.25], pe6_bin_edges={"pku": edges},
                pe6_lambda0_max_shift=0.2, pe6_coverage_ok={"pku": coverage}, pe6_demoted=demoted, bootstrap=B,
                seed=20261124)


SPEC = {"alpha": 0.05, "naming": "none", "level": 0.90,
        "detectors": {"cafr": {"cells": ["cafr_pku_s0"]}, "era": {"cells": ["era_pku_ft"]}},
        "descriptive": ["cafr_pku_s1"],
        "rho_loc_detectors": {"cafr": {"cells": ["cafr_pku_s0", "cafr_pku_s1"], "pool": "seeds"},
                              "era": {"cells": ["era_pku_ft"]}},
        "criteria": {"margin": "kappa_margin", "bins": "pe6_bin_edges", "lambda0_max_shift": "pe6_lambda0_max_shift",
                     "coverage": "pe6_coverage_ok", "demoted": "pe6_demoted", "bootstrap": "bootstrap"}}


def ctx_for(tabs, reg, completed=None, acceptance=None):
    cells = {c: {"dataset": "pku", "value_path": True} for c in tabs}
    comp = {c: True for c in tabs}
    comp.update(completed or {})
    return {"cfg": {}, "reg": reg, "cells": cells, "tab": dict(tabs), "paths": {}, "acceptance": acceptance or {},
            "completed": comp, "results": {}}


def closed_form(tab, lam0, min_rho=0.10):
    """E08 closed form that ignores the synchronous shift b: sqrt((2 - l)(mE - c)/l - (mR - c)) in size units."""
    m = P.value_rows(tab, "ii", min_rho)
    ew, er = tab["par_wh"][m] / tab["s"][m], tab["par_ew"][m] / tab["s"][m]
    mE, mR, c = np.mean(ew * ew), np.mean(er * er), np.mean(ew * er)
    d2 = (2 - lam0) * (mE - c) / lam0 - (mR - c)
    return math.sqrt(d2) if d2 > 0 else float("nan")


def brute_isotonic(y, w):
    """Exact weighted non-increasing least squares by enumerating block partitions (small n)."""
    n = len(y)
    best, best_sse = None, np.inf
    for cuts in itertools.product([0, 1], repeat=n - 1):
        blocks, start = [], 0
        for i, c in enumerate(cuts):
            if c:
                blocks.append((start, i + 1))
                start = i + 1
        blocks.append((start, n))
        means = [float(np.sum(w[a:b] * y[a:b]) / np.sum(w[a:b])) for a, b in blocks]
        if any(means[i] < means[i + 1] - 1e-15 for i in range(len(means) - 1)):
            continue
        fit = np.concatenate([np.full(b - a, mu) for (a, b), mu in zip(blocks, means)])
        sse = float(np.sum(w * (y - fit) ** 2))
        if sse < best_sse - 1e-15:
            best, best_sse = fit, sse
    return best


def no_crossing_table(n_rec=12, per_bin=20, s=30.0, special=True):
    """Explicit rows: observed curve crosses in the last bin only through one recording; predicted curve crosses in
    the last bin in every recording; lambda0 = 0.5 exactly from the shift rows."""
    centres = [0.15, 0.3, 0.5, 0.7, 0.9]
    cols = {c: [] for c in ("rec", "t_idx", "obj", "k", "arm", "d", "s", "rho", "rho_int", "par", "par_sync",
                            "par_wh", "par_ew", "shift_par")}
    t = 0
    for r in range(n_rec):
        rec = "nc{:02d}_test_normal".format(r)
        for bi, rho in enumerate(centres):
            for q in range(per_bin):
                tgt = 0.2 if bi < 4 else 0.4
                lag = 1.5 if (special and r == 0 and bi == 4) else 0.2
                rows = [("lag", lag * s, 0.0)]
                if bi == 0:
                    rows.append(("shift", 0.2 * s + 0.5 * (-rho * s), -rho * s))
                for arm, par, sp in rows:
                    t += 1
                    cols["rec"].append(rec)
                    cols["t_idx"].append(t)
                    cols["obj"].append(0)
                    cols["k"].append(1)
                    cols["arm"].append(ARMS[arm])
                    cols["d"].append(rho * s)
                    cols["s"].append(s)
                    cols["rho"].append(rho)
                    cols["rho_int"].append(rho)
                    cols["par"].append(par)
                    cols["par_sync"].append(0.2 * s)
                    cols["par_wh"].append(0.3 * s)
                    cols["par_ew"].append((2 * tgt + rho - 0.3) * s)
                    cols["shift_par"].append(sp)
    return _table(cols)


def main(tmp):
    os.makedirs(tmp, exist_ok=True)

    # 1. E08 code task: the per-object prediction recovers the observed threshold with a forward synchronous shift
    tab_a = e08_table(1)
    tab_b = e08_table(2)
    edges = phase0_edges(tab_a)
    reg = reg_for(edges)
    res = P.run(ctx_for({"cafr_pku_s0": tab_a, "era_pku_ft": tab_b, "cafr_pku_s1": e08_table(3)}, reg), SPEC)
    for name in ("cafr", "era"):
        d = res["detectors"][name]
        check("E08 synthetic {}: ratio within [0.9, 1.1]".format(name), 0.9 <= d["est"] <= 1.1,
              "ratio {:.3f} interval [{:.3f}, {:.3f}]".format(d["est"], d["lo"], d["hi"]))
        check("E08 synthetic {}: 90% interval inside [0.8, 1.25], pass".format(name), d["pass"] is True,
              "{} [{:.3f}, {:.3f}]".format(d["status"], d["lo"], d["hi"]))
        lam = float(np.mean(list(d["detail"]["lambda0"].values())))
        rho_obs = d["detail"]["routes"]["ii"]["rho_obs"]
        cf = closed_form(tab_a if name == "cafr" else tab_b, lam)
        check("E08 synthetic {}: closed form ignoring b misses (outside [0.9, 1.1])".format(name),
              not (0.9 <= cf / rho_obs <= 1.1), "closed {:.3f} / observed {:.3f} = {:.3f}".format(cf, rho_obs,
                                                                                               cf / rho_obs))
        check("E08 synthetic {}: lambda0 cross-fitted near 0.5".format(name), abs(lam - 0.5) < 0.01, "{:.4f}".format(lam))
    check("PE6 passes on both detectors, wording keep", res["pass"] is True and res["wording"]["key"] == "keep",
          str(res["wording"]))
    check("PE6 status ok with coverage and no demotion", res["status"] == "ok", res["status"])
    # curves() with the cross-fitted lambda0 reproduces the full-data estimate of run()
    lam_rec = P.lambda0_by_rec(tab_a, sorted(set(tab_a["rec"].tolist())))
    cv = P.curves(tab_a, edges, lam_rec, "ii")
    d = res["detectors"]["cafr"]["detail"]["routes"]["ii"]
    check("curves() equals run() full-data thresholds", abs(cv["rho_obs"] - d["rho_obs"]) < 1e-9
          and abs(cv["rho_pred"] - d["rho_pred"]) < 1e-9, "{:.6f} {:.6f}".format(cv["rho_pred"], d["rho_pred"]))
    check("lambda0() on all recordings near 0.5", abs(P.lambda0(tab_a, sorted(set(tab_a["rec"].tolist()))) - 0.5) < 0.01)
    # descriptive seed and rho_loc_lower
    desc = res["secondary"]["descriptive"]["cafr_pku_s1"]
    check("descriptive seed reports rho*_obs with an interval", desc["status"] == "ok" and desc["lo"] <= desc["est"]
          <= desc["hi"], str({k: desc.get(k) for k in ("est", "lo", "hi")}))
    low = res["secondary"]["rho_loc_lower"]
    check("rho_loc_lower: one finite value per value detector, below the estimate",
          set(low) == {"cafr", "era"} and all(np.isfinite(v) for v in low.values())
          and low["era"] <= res["secondary"]["rho_loc_detail"]["era"]["est"], str(low))
    check("rho_loc_lower() equals the endpoint's secondary entry",
          P.rho_loc_lower(ctx_for({"cafr_pku_s0": tab_a, "era_pku_ft": tab_b, "cafr_pku_s1": e08_table(3)}, reg),
                          SPEC) == low)

    # 2. a stale frame that adds error beyond the prediction, and one that pulls less (aligned detector)
    tab_x = e08_table(4, extra_sd=0.08)
    rx = P.run(ctx_for({"cafr_pku_s0": tab_x, "era_pku_ft": tab_b}, reg), SPEC)
    dx = rx["detectors"]["cafr"]
    check("added stale-frame error: ratio clearly below 1 and fails", dx["est"] < 0.85 and dx["pass"] is False,
          "ratio {:.3f} [{:.3f}, {:.3f}]".format(dx["est"], dx["lo"], dx["hi"]))
    check("one detector failing: PE6 fails, wording falls back", rx["pass"] is False
          and rx["wording"]["key"] == "measured", str(rx["wording"]))
    tab_w = e08_table(5, pull=0.6)
    rw = P.run(ctx_for({"cafr_pku_s0": tab_w, "era_pku_ft": tab_b}, reg), SPEC)
    dw = rw["detectors"]["cafr"]
    check("weaker natural pull (aligned): ratio clearly above 1 and fails", dw["est"] > 1.25 and dw["pass"] is False,
          "ratio {:.3f} [{:.3f}, {:.3f}]".format(dw["est"], dw["lo"], dw["hi"]))

    # 3. PAVA: non-increasing and equal to the brute-force isotonic fit
    rng = np.random.default_rng(7)
    ok_bf, ok_mono = True, True
    for _ in range(200):
        n = int(rng.integers(1, 7))
        y = rng.normal(0, 1, n)
        w = rng.uniform(0.2, 3.0, n)
        fit = P.isotonic_decreasing(y, w)
        ok_mono &= bool(np.all(np.diff(fit) <= 1e-12))
        ok_bf &= bool(np.allclose(fit, brute_isotonic(y, w), atol=1e-10))
    check("PAVA output non-increasing", ok_mono)
    check("PAVA equals brute-force isotonic regression (200 small cases)", ok_bf)
    f2 = P.isotonic_decreasing([1.0, np.nan, 3.0, 0.5], [1.0, 1.0, 1.0, 0.0])
    check("PAVA skips nan and zero-weight bins", np.isnan(f2[1]) and np.isnan(f2[3]) and f2[0] == f2[2] == 2.0,
          str(f2))
    check("first_crossing interpolates", P.first_crossing([1, 2, 3], [0.5, 0.1, -0.3]) == (2.25, "ok"))
    check("first_crossing below range", P.first_crossing([1, 2], [-0.1, -0.2]) == (1.0, "below_range"))
    check("first_crossing none", P.first_crossing([1, 2, np.nan], [0.1, 0.0, -1.0]) == (2.0, "none"))

    # 4. replicates without an observed crossing push the interval outside the margin
    tab_n = no_crossing_table()
    reg_n = reg_for([0.2, 0.4, 0.6, 0.8], B=600)
    spec_n = dict(SPEC, detectors={"cafr": {"cells": ["cafr_pku_s0"]}}, descriptive=[], rho_loc_detectors={})
    rn = P.run(ctx_for({"cafr_pku_s0": tab_n}, reg_n), spec_n)
    dn = rn["detectors"]["cafr"]
    share = dn["detail"]["routes"]["ii"]["flag_counts"]["obs"]["none"] / 600.0
    check("no-crossing replicates: estimate near 1 but interval upper limit infinite, fails",
          0.9 <= dn["est"] <= 1.1 and dn["hi"] == float("inf") and dn["pass"] is False,
          "est {:.3f} [{}, {}] no-crossing share {:.2f}".format(dn["est"], dn["lo"], dn["hi"], share))
    check("flagged replicate share reported", dn["detail"]["flag_share"] >= share > 0.2, str(dn["detail"]["flag_share"]))
    check("quantile keeps +inf between infinite replicates", P._quantile([1.0, np.inf, np.inf], 0.95) == np.inf
          and P._quantile([1.0, 2.0, 3.0], 0.5) == 2.0)

    # 5. projected_se returns a float and prints nothing
    fold0 = sorted(set(tab_a["rec"].tolist()))[:9]
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        se = P.projected_se(tab_a, edges, fold0, 44, B=300)
    check("projected_se returns a float", isinstance(se, float) and math.isfinite(se) and se > 0, repr(se))
    check("projected_se prints nothing", buf.getvalue() == "")
    with open(P.__file__, encoding="utf-8") as fh:
        src = fh.read()
    check("ep_pe6 has no print statement", "print(" not in src)

    # prerequisite, missing cell, demotion, coverage
    tab_v = e08_table(6, sE=0.03, sR=0.10, bE=0.0)  # frame-withheld error smaller than the synchronous error
    rv = P.run(ctx_for({"cafr_pku_s0": tab_v, "era_pku_ft": tab_b}, reg), SPEC)
    check("V0 lower limit not above 0: prerequisite_failed, detector fails",
          rv["detectors"]["cafr"]["status"] == "prerequisite_failed" and rv["detectors"]["cafr"]["pass"] is False
          and rv["pass"] is False, rv["detectors"]["cafr"]["status"])
    rm = P.run(ctx_for({"cafr_pku_s0": tab_a, "era_pku_ft": tab_b}, reg, acceptance={"era_pku_ft": "fail"}), SPEC)
    check("fine-tune failing acceptance is missing; PE6 not written", rm["detectors"]["era"]["status"] == "missing"
          and rm["pass"] is False and "era" in rm["wording"]["missing"], str(rm["notes"]))
    rm2 = P.run(ctx_for({"cafr_pku_s0": tab_a, "era_pku_ft": tab_b}, reg, completed={"cafr_pku_s0": False}), SPEC)
    check("cell that did not complete is missing", rm2["detectors"]["cafr"]["status"] == "missing"
          and rm2["pass"] is False)
    rd = P.run(ctx_for({"cafr_pku_s0": tab_a, "era_pku_ft": tab_b}, reg_for(edges, demoted=True)), SPEC)
    check("blind precision demotion: status secondary, rho_loc_lower still computed", rd["status"] == "secondary"
          and all(np.isfinite(v) for v in rd["secondary"]["rho_loc_lower"].values()))
    rc = P.run(ctx_for({"cafr_pku_s0": tab_a, "era_pku_ft": tab_b}, reg_for(edges, coverage=False)), SPEC)
    check("coverage rule false: status secondary with a note", rc["status"] == "secondary"
          and any("coverage" in n for n in rc["notes"]))

    # alpha-star panel: formula per bin, clipped to [0, 1]
    lam = P.lambda0_by_rec(tab_a, sorted(set(tab_a["rec"].tolist())))
    ast = P.alpha_star(tab_a, edges, lam)
    m = P.value_rows(tab_a, "ii") & (P._bins(tab_a["rho"], edges) == 3)
    e_e = tab_a["par_wh"][m] / tab_a["s"][m]
    e_f = tab_a["par_ew"][m] / tab_a["s"][m] - tab_a["rho"][m]
    want = (np.mean(e_e ** 2) - np.mean(e_e * e_f)) / (np.mean(e_e ** 2) + np.mean(e_f ** 2) - 2 * np.mean(e_e * e_f))
    check("alpha_star equals the bin formula", abs(ast["alpha_star"][3] - min(max(want, 0), 1)) < 1e-12,
          "{:.5f} vs {:.5f}".format(ast["alpha_star"][3], want))
    a_ok = [a for a in ast["alpha_star"] if a is not None and np.isfinite(a)]
    check("alpha_star within [0, 1] with lambda(rho) beside it", all(0 <= a <= 1 for a in a_ok)
          and len(ast["lambda"]) == len(edges) + 1)
    # without a synchronous shift (b = 0) the route (ii) threshold is where lambda0 = 2 alpha*(rho)
    tab_0 = e08_table(8, bE=0.0, n_obj=300)
    r0 = P.run(ctx_for({"cafr_pku_s0": tab_0, "era_pku_ft": tab_b}, reg_for(phase0_edges(tab_0), B=200)), SPEC)
    det0 = r0["detectors"]["cafr"]["detail"]
    a0 = det0["alpha_star"]
    rp = det0["routes"]["ii"]["rho_pred"]
    xs = np.asarray(a0["x"], float)
    two = np.asarray(a0["two_alpha_star"], float)
    lam_bar = float(np.mean(list(det0["lambda0"].values())))
    okx = np.isfinite(xs) & np.isfinite(two)
    two_at = float(np.interp(rp, xs[okx], two[okx]))
    check("b = 0: 2 alpha* equals lambda0 at the predicted threshold", abs(two_at - lam_bar) < 0.06,
          "2 alpha* {:.3f} (interpolated at rho_pred {:.3f}), lambda0 {:.3f}".format(two_at, rp, lam_bar))

    # scripts/make_figures.py writes the CSV through the guard (PNG skipped in the test)
    summ = {"endpoints": {"PE6": json.loads(json.dumps(res, default=lambda o: float(o) if isinstance(o, np.floating)
                                                      else (o.tolist() if isinstance(o, np.ndarray) else str(o))))}}
    sp = os.path.join(tmp, "summary.json")
    with open(sp, "w", encoding="utf-8") as fh:
        json.dump(summ, fh)
    out_dir = os.path.join(tmp, "figs")
    env = dict(os.environ, P11_LOCAL_TEST="1")
    pr = subprocess.run([sys.executable, os.path.join(CODE, "scripts", "make_figures.py"), "--summary", sp, "--out",
                         out_dir, "--no-png"], cwd=CODE, env=env, capture_output=True, text=True)
    csv_path = os.path.join(out_dir, "alpha_star_panel.csv")
    ok = pr.returncode == 0 and os.path.exists(csv_path)
    lines = open(csv_path, encoding="utf-8").read().strip().splitlines() if ok else []
    check("make_figures writes alpha_star_panel.csv", ok and lines[0] == "bin,rho,lambda,alpha_star,detector"
          and len(lines) == 1 + 2 * (len(edges) + 1), (pr.stderr or "")[-300:] + " {} lines".format(len(lines)))
    pr2 = subprocess.run([sys.executable, os.path.join(CODE, "scripts", "make_figures.py"), "--summary", sp, "--out",
                          out_dir, "--no-png"], cwd=CODE, env=env, capture_output=True, text=True)
    check("make_figures never overwrites an existing panel", pr2.returncode != 0)

    if FAILS:
        print("SELFTEST ep_pe6 FAILED: " + ", ".join(FAILS))
        return 1
    print("SELFTEST ep_pe6 ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else os.path.join("tmp_selftest", "ep_pe6")))
