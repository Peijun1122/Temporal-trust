"""Self-test of p11.report (WP16): gate A with jackknife intervals and fallbacks, the paired contrast (H6), lambda per
lag and total-rho bin, controls with the new bias share, strata, the descriptive outputs, the PE1 and H6 endpoint
wrappers, SIMEX of several statistics and compatibility with the minimal registration of tests/selftest_p11.py.

Run: P11_LOCAL_TEST=1 python tests/selftest_report.py <tmpdir>   (numpy only; no detector, no torch)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from p11 import analysis as A, report, schema, stats  # noqa: E402
from tests import synth  # noqa: E402

FAILS = []


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  ({info})" if info else ""))
    if not cond:
        FAILS.append(name)


REG = dict(min_rho=0.10, smallest_latency_ms=10.0, identity_ce_max=0.05, kappa_margin=[0.8, 1.25], min_objects=20,
           spread_ratio_max=1.10, bias_share_min=0.8, accel_k_sigma=3.0,
           strata={"pku": dict(fast_rho_per_interval=0.25, small_size_px=24)},
           lambda_bin_edges={"pku": [0.15, 0.25, 0.40, 0.70]}, pedestrian_class={"pku": 1},
           sparse_events_q25={"pku": 0.5}, gate_a=dict(stratum="fast", statistic="latency", passable=True))
MIN_REG = dict(fast_rho_per_interval=0.03, small_size_px=24, min_rho=0.02, smallest_latency_ms=10,
               identity_ce_max=0.05, kappa_margin=(0.8, 1.25))
ARMS = ("sync", "lag", "shift", "shift_rand", "shift_cross", "shift_away", "paste_disp", "paste_app")


def table(seed, lam=0.4, ce_noise=0.01, n_rec=10, n=300):
    t = synth.synth_table(n_rec, n, seed, lam=lam, arms=ARMS, control_ks=(2,))
    rng = np.random.default_rng(seed + 1000)
    t["ce"] = t["ce"] + rng.normal(0, ce_noise, len(t["k"]))
    t["ce_sync"] = t["ce_sync"] + rng.normal(0, ce_noise, len(t["k"]))
    return t


def finite(iv):
    return isinstance(iv, dict) and np.isfinite(iv.get("est", np.nan))


def main(tmp):
    os.makedirs(tmp, exist_ok=True)
    tab = table(1)
    # 1. gate A: latency recovered (lam 0.4 x 40 ms = 16 ms), identity bound, fallbacks
    ga = report.gate_a(tab, REG, None, "pku")
    check("gate A latency within 2.5 ms of 16 ms", abs(ga["latency_ms"]["est"] - 16.0) < 2.5,
          f"{ga['latency_ms']['est']:.2f} [{ga['latency_ms']['lo']:.2f}, {ga['latency_ms']['hi']:.2f}] n={ga['n']}")
    check("gate A passes with a small identity cost; p from the jackknife", ga["passed"] and ga["p"] < 0.025
          and ga["identity_ce"]["hi"] <= 0.05 and ga["latency_ms"]["df"] == 9, f"p {ga['p']:.2e}")
    check("gate A sensitivities: lambda x interval and synchronous lag",
          abs(ga["lambda_interval_ms"]["est"] - 16.0) < 2.5 and finite(ga["sync_lag_ms"]) and ga["interval_ms"] == 40.0)
    bad = dict(tab)
    bad["ce"] = tab["ce"] + 0.2
    gb = report.gate_a(bad, REG, None, "pku")
    check("gate A fails when the identity cost is 0.2 nats", not gb["passed"] and gb["p"] > 0.5)
    fb = report.gate_a(tab, dict(REG, gate_a=dict(stratum="fast_or_small", statistic="lambda_interval")), None, "pku")
    check("gate A fallback switches the stratum and the statistic",
          fb["stratum"] == "fast_or_small" and fb["statistic"] == "lambda_interval" and fb["n"] > ga["n"]
          and abs(fb["latency_ms"]["est"] - fb["lambda_interval_ms"]["est"]) < 1e-12
          and abs(fb["latency_ms"]["est"] - 16.0) < 2.5, f"n {fb['n']} vs {ga['n']}")
    few = report.gate_a(A.select(tab, tab["rec"] == tab["rec"][0]), REG, None, "pku")
    check("gate A with one recording: no pass", not few.get("passed"))
    # 2. contrast: a cell with itself, and a cell with a larger latency
    con0 = report.contrast(tab, tab, REG, "pku", 1, "sync")
    check("contrast of a cell with itself: exactly 0, leaves this bias",
          con0["difference_a_minus_b"]["est"] == 0.0 and con0["verdict"] == "leaves this bias")
    big = table(1, lam=0.6)
    con1 = report.contrast(big, tab, REG, "pku", 1, "sync")
    check("contrast with a larger latency: narrows, about 8 ms",
          con1["verdict"] == "narrows" and abs(con1["difference_a_minus_b"]["est"] - 8.0) < 2.0
          and con1["p"] < 0.025, f"{con1['difference_a_minus_b']['est']:.2f}")
    # 3. cell_measures: lambda per k and total-rho bin equals a direct computation
    recs = sorted(set(tab["rec"].tolist()))
    plan = stats.resample_plan(recs, B=50)
    cm = report.cell_measures(tab, REG, plan, "pku")
    lag = A.select(tab, A.arm_mask(tab, "lag"))
    edges = np.asarray(REG["lambda_bin_edges"]["pku"])
    ok, nchk = True, 0
    for k in (1, 2, 3, 4):
        for b in range(len(edges) + 1):
            m = (lag["k"] == k) & (lag["rho"] >= 0.10) & (np.digitize(lag["rho"], edges) == b)
            key = f"lambda_rho_k{k}_bin{b}"
            if m.sum() >= 5:
                s = lag["par"][m] - lag["par_sync"][m]
                want = -np.sum(s * lag["d"][m]) / np.sum(lag["d"][m] ** 2)
                ok &= key in cm and abs(cm[key]["lam"]["est"] - want) < 1e-12
                nchk += 1
    check("cell_measures lambda per k and total-rho bin equals the direct computation", ok and nchk >= 8,
          f"{nchk} bins")
    check("cell_measures keeps the per-k stratum keys", "k1_fast" in cm and "bias_fraction" in cm["k1_fast"]
          and "latency_ms" in cm["k1_fast"])
    # 4. controls_cell: keys unchanged, random-direction bias share below 0.5
    ctl = report.controls_cell(tab, REG, plan, "pku")
    keys_ok = all(all(x in ctl[a] for x in ("n", "lag_over_arm", "arm_cost", "arm_bias_fraction"))
                  for a in ("shift_rand", "shift_cross", "shift_away", "paste_disp", "paste_app"))
    check("controls_cell keeps its keys for every control arm", keys_ok, str(sorted(ctl)))
    check("controls_cell: random-direction bias share below 0.5", ctl["shift_rand"]["arm_bias_fraction"] < 0.5,
          f"{ctl['shift_rand']['arm_bias_fraction']:.3f}")
    check("controls_cell: identity cost and fast stratum reported",
          finite(ctl["paste_app"]["identity_cost"]) and "fast" in ctl["shift_rand"])
    # 5. descriptive outputs return finite numbers
    g = dict(tab)
    rng = np.random.default_rng(7)
    g["gR_sync"] = np.full(len(g["k"]), 0.5)
    g["gR"] = 0.5 - 0.1 * g["rho"] + rng.normal(0, 0.01, len(g["k"]))
    rc = report.recalibration(tab, REG, "pku")
    check("recalibration per k with jackknife intervals", finite(rc["lag_k1"]["lag_ms"])
          and finite(rc["lag_k2"]["sync_lag_ms"]) and "mean_par" in rc["lag_k1"])
    cd = report.conditions(tab, REG, "pku")
    check("conditions: lambda and lambda_shift per recording condition",
          sorted(cd) == ["low_light", "motion_blur", "normal"]
          and all(finite(cd[c]["lambda_"]) and finite(cd[c]["lambda_shift"]) for c in cd),
          str({c: round(cd[c]["lambda_"]["est"], 3) for c in cd}))
    rb = report.router_by_rho(g, REG, "pku")
    check("router_by_rho: finite gR differences per k and bin", rb and all(finite(v["d_gR"]) for v in rb.values()))
    check("router_by_rho: empty without router weights", report.router_by_rho(tab, REG, "pku") == {})
    ro = report.robustness(tab, REG, "pku")
    check("robustness per k: 1 - IoU, centre error, winsorized cost", all(
        finite(ro["k1"][x]) for x in ("d_one_minus_iou", "d_centre_sq_err", "dlogw", "cost", "cost_winsorized")))
    nn = len(tab["k"])
    tnew = dict(rec=tab["rec"], t_idx=tab["t_idx"], obj=tab["obj"], cls=tab["cls"], k=tab["k"], s=tab["s"],
                ce_lag=tab["ce"], ce_sync=tab["ce_sync"], pres_lag=tab["pres"], pres_sync=tab["pres_sync"],
                cse_lag=tab["cse"], cse_sync=tab["cse_sync"], iou_lag=tab["iou"], iou_sync=tab["iou_sync"])
    no = report.new_objects(tnew, REG, "pku")
    check("new_objects: identity and presence costs per k", finite(no["k1"]["identity_cost"])
          and finite(no["k1"]["presence_cost"]) and nn > 0)
    # strata: pedestrian, accel, sparse
    t2 = dict(tab)
    t2["cv_resid"] = np.where(np.arange(nn) % 10 == 0, 10.0, 0.1)
    dens = {(r, int(t), int(o)): (0.1 if i % 4 == 0 else 1.0)
            for i, (r, t, o) in enumerate(zip(tab["rec"], tab["t_idx"], tab["obj"]))}
    st = report.strata(t2, dict(REG, sigma_j={"pku": 1.0}), "pku", dens)
    check("strata: pedestrian, accel (cv_resid > 3 sigma_j), sparse, fast_or_small",
          st["pedestrian"].sum() == int((tab["cls"] == 1).sum()) and st["accel"].sum() == int(np.sum(np.arange(nn) % 10 == 0))
          and 0 < st["sparse"].sum() < nn and np.array_equal(st["fast_or_small"], st["fast"] | st["small"]))
    # 6. the minimal registration of tests/selftest_p11.py
    pl = stats.resample_plan(recs, B=30)
    try:
        report.strata(tab, MIN_REG)
        report.cell_measures(tab, MIN_REG, pl)
        report.gate_a(tab, MIN_REG, pl)
        report.controls_cell(tab, MIN_REG, pl)
        report.protocol_measures(tab, MIN_REG, pl)
        report.contrast(tab, tab, MIN_REG, None, 1, "sync", 60, 1)
        report.recalibration(tab)
        report.recalibration(tab, MIN_REG)
        report.conditions(tab, MIN_REG)
        report.router_by_rho(g, MIN_REG)
        report.robustness(tab, MIN_REG)
        report.new_objects(tnew, MIN_REG)
        report.gate_u_cell(tab, MIN_REG, pl)
        minimal_ok = True
    except Exception as e:  # noqa: BLE001 - any failure of the compatibility contract fails the check
        minimal_ok = False
        print("    exception:", repr(e))
    check("every function accepts the minimal registration of selftest_p11", minimal_ok)
    # endpoint wrappers: PE1 and H6
    ctx = dict(reg=REG, tab=dict(faod_pku_ts=tab, faod_pku_align=big, faod_pku_ts_persist=tab),
               cells={c: dict(dataset="pku") for c in ("faod_pku_ts", "faod_pku_align", "faod_pku_ts_persist")},
               cfg=dict(contrasts=[dict(a="faod_pku_align", b="faod_pku_ts", k=1, reference="sync", role="H6"),
                                   dict(a="faod_pku_ts", b="faod_pku_ts_persist", k=1, reference="sync",
                                        role="sensitivity")]),
               completed={}, acceptance={}, results={})
    pe1 = report.gate_a_endpoint(ctx, dict(id="PE1", cell="faod_pku_ts", sensitivity=["faod_pku_ts_persist"],
                                           alpha=0.025, level=0.95))
    keys = ("id", "status", "detectors", "naming", "pass", "pass_all", "n_named", "wording", "secondary", "notes")
    check("PE1 endpoint: contract keys, pass, persistent sensitivity", all(x in pe1 for x in keys) and pe1["pass"]
          and "faod_pku_ts_persist" in pe1["secondary"]["persistent"], str(pe1["wording"]))
    ctx["results"]["PE1"] = pe1
    h6 = report.h6_endpoint(ctx, dict(id="H6", contrast=dict(a="faod_pku_align", b="faod_pku_ts", k=1,
                                                              reference="sync"), alpha=0.025, level=0.95))
    check("H6 endpoint: narrows, without removing it from PE1, other contrasts in secondary",
          h6["pass"] and h6["wording"]["verdict"] == "narrows" and h6["wording"]["without_removing"] is True
          and any(k.startswith("faod_pku_ts-faod_pku_ts_persist") for k in h6["secondary"]), str(list(h6["secondary"])))
    ctx_np = dict(ctx, reg=dict(REG, gate_a=dict(stratum="fast", statistic="latency", passable=False)))
    pe1b = report.gate_a_endpoint(ctx_np, dict(id="PE1", cell="faod_pku_ts"))
    check("PE1 registered as not passable does not pass", pe1b["pass"] is False and pe1b["notes"])
    ctx_m = dict(ctx, completed=dict(faod_pku_ts=False))
    check("PE1 with a missing cell: not run, no pass", report.gate_a_endpoint(ctx_m, dict(cell="faod_pku_ts"))["pass"]
          is False)
    # SIMEX of several statistics: zero jitter gives the naive value exactly; with jitter the numbers are finite
    shards = synth.synth_cell("sx", 2, 5, n_obj=4, T=30, give_tracks=True, arms=("sync", "lag"))
    stat = {"lambda": lambda tabs: report._lambda_point(tabs["c"], REG)}
    sx0 = report.simex_multi({"c": shards}, 0.0, stat)
    check("simex_multi with sigma 0: corrected value equals the naive value",
          abs(sx0["lambda"]["simex"] - sx0["lambda"]["naive"]) < 1e-9 and sx0["lambda"]["reps"] == 20)
    sx1 = report.simex_multi({"c": shards, "d": shards}, 1.0, dict(stat, both=lambda tabs: report._lambda_point(
        tabs["c"], REG) - report._lambda_point(tabs["d"], REG)))
    check("simex_multi shares the jitter draw of a recording across cells (difference stays 0)",
          np.isfinite(sx1["lambda"]["simex"]) and abs(sx1["both"]["simex"]) < 1e-9
          and all(abs(v) < 1e-9 for v in sx1["both"]["by_zeta"].values()))
    # simex_secondary: lambda, the gate A latency and the H6 difference (both cells re-measured)
    sa = synth.synth_cell("faod_pku_align", 2, 9, n_obj=5, T=40, give_tracks=True, jitter_px=0.5, lam=0.6,
                          arms=("sync", "lag"), seed_offset=1)
    sb = synth.synth_cell("faod_pku_ts", 2, 9, n_obj=5, T=40, give_tracks=True, jitter_px=0.5, lam=0.4,
                          arms=("sync", "lag"))
    store = {"a{}".format(i): s for i, s in enumerate(sa)}
    store.update({"b{}".format(i): s for i, s in enumerate(sb)})
    ctx_sx = dict(ctx, reg=dict(REG, sigma_j={"pku": 0.5}), paths=dict(faod_pku_align=["a0", "a1"],
                                                                       faod_pku_ts=["b0", "b1"]),
                  load=lambda p, keys=None: store[p])
    sxs = report.simex_secondary(ctx_sx, "faod_pku_align", dict(what=["lambda", "latency", "h6"], contrast=dict(
        a="faod_pku_align", b="faod_pku_ts", k=1, reference="sync")))
    check("simex_secondary: lambda, latency and the H6 difference in one pass",
          sxs["status"] == "ok" and sorted(sxs["results"]) == ["h6_difference", "lambda", "latency"]
          and np.isfinite(sxs["results"]["lambda"]["naive"]) and sxs["results"]["lambda"]["reps"] == 20,
          str({k: round(v["naive"], 3) for k, v in sxs["results"].items()}))
    md = report.to_markdown(dict(cells=dict(c=dict(rows=1, gate_a=ga, recalibration=rc, robustness=ro)),
                                 contrasts={"a_vs_b": con1}, endpoints={"PE1": pe1, "H6": h6}))
    check("to_markdown renders cells, contrasts and endpoints", "## Endpoints" in md and "PE1" in md
          and "narrows" in md)
    print("SELFTEST report", "FAILED: " + ", ".join(FAILS) if FAILS else "ALL PASSED")
    return 1 if FAILS else 0


if __name__ == "__main__":
    os.environ.setdefault("P11_LOCAL_TEST", "1")
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "."))
