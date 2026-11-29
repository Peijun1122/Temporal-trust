"""Self-test of p11.ep_value (WP11: PE2 identity value by age, S1 title bound, PE8 window, quadrants).

Run: P11_LOCAL_TEST=1 python tests/selftest_ep_value.py <tmpdir>   (numpy only; no detector, no torch)

Measured tables (contract 4.2 columns) are built directly with known value profiles.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from p11 import analysis as A, ep_value, schema, stats  # noqa: E402

FAILS = []
LAG = schema.ARMS["lag"]


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  ({info})" if info else ""))
    if not cond:
        FAILS.append(name)


REG = dict(min_rho=0.10, identity_ce_max=0.05, min_objects=20,
           strata={"pku": dict(fast_rho_per_interval=0.25, small_size_px=24)},
           h4_bins={"pku": dict(edges=[0.1, 0.25, 0.5, 0.75, 1.0, 1.5], B=6)})


def make_table(cols, cell="synth"):
    n = len(cols["k"])
    tab = {}
    for c in A.MEASURE_COLUMNS:
        if c in cols:
            tab[c] = np.asarray(cols[c])
        elif c == "rec":
            tab[c] = np.asarray(["r"] * n)
        elif c in ("t_idx", "obj", "cls", "k", "arm", "t_us", "ev_support"):
            tab[c] = np.zeros(n, dtype=np.int64)
        else:
            tab[c] = np.full(n, np.nan)
    tab["_skipped"], tab["_cell"], tab["_mode"], tab["_track_source"] = {}, cell, "step", "synth"
    return tab


def value_table(seed, ks=(1, 2, 3, 4), n_rec=10, n_per=40, vid=(0.2, 0.15, -0.1, -0.2), vbox=None, rho=(0.3, 1.0),
                sd=0.05, ce_cost=None):
    """Lag rows per recording and k: rho uniform on ``rho`` (total), v_id ~ N(vid[k-1], sd), v_box from vbox(rho, k)
    (default 1), v_id0 = 0.3, ce - ce_sync ~ N(ce_cost, 0.01) when given."""
    rng = np.random.default_rng(seed)
    cols = {c: [] for c in ("rec", "t_idx", "obj", "k", "arm", "rho", "rho_int", "s", "d", "dt_ms", "v_id", "v_id0",
                            "v_box", "ce", "ce_sync", "cls")}
    for r in range(n_rec):
        for k in ks:
            rr = rng.uniform(rho[0], rho[1], n_per)
            s = rng.uniform(20, 40, n_per)
            cols["rec"] += ["rec{}_test_normal".format(r)] * n_per
            cols["t_idx"] += list(range(10, 10 + n_per))
            cols["obj"] += [0] * n_per
            cols["k"] += [k] * n_per
            cols["arm"] += [LAG] * n_per
            cols["rho"] += rr.tolist()
            cols["rho_int"] += (rr / k).tolist()
            cols["s"] += s.tolist()
            cols["d"] += (rr * s).tolist()
            cols["dt_ms"] += [40.0 * k] * n_per
            cols["v_id"] += rng.normal(vid[k - 1], sd, n_per).tolist()
            cols["v_id0"] += [0.3] * n_per
            vb = vbox(rr, k) if vbox is not None else np.ones(n_per)
            cols["v_box"] += (np.asarray(vb) + rng.normal(0, sd, n_per)).tolist()
            ce_sync = rng.uniform(0.1, 0.3, n_per)
            cols["ce_sync"] += ce_sync.tolist()
            cols["ce"] += (ce_sync + rng.normal(ce_cost if ce_cost is not None else 0.0, 0.01, n_per)).tolist()
            cols["cls"] += [0] * n_per
    return make_table(cols)


def ctx_of(tables, acceptance=None, completed=None):
    return dict(reg=REG, tab=tables, cells={c: dict(dataset="pku", mode="step") for c in tables},
                acceptance=acceptance or {}, completed=completed or {})


PE2 = dict(id="PE2", alpha=0.025, level=0.95, ks=[1, 2, 3, 4],
           detectors=dict(cafr=dict(cells=["cafr_pku_s0", "cafr_pku_s1", "cafr_pku_s2"], pool="seeds"),
                          era=dict(cells=["era_pku_ft"]), faod=dict(cells=["faod_pku_ts_ft"])))
S1 = dict(id="S1", alpha=0.025, level=0.95, k=1,
          detectors=dict(era=dict(cells=["era_pku_s0"]), faod=dict(cells=["faod_pku_ts"]),
                         cafr=dict(cells=["cafr_pku_s0", "cafr_pku_s1", "cafr_pku_s2"], pool="seeds")))
PE8 = dict(id="PE8", alpha=0.025, level=0.95,
           detectors=dict(cafr=dict(cells=["cafr_pku_s0", "cafr_pku_s1", "cafr_pku_s2"], pool="seeds"),
                          era=dict(cells=["era_pku_ft"]), faod=dict(cells=["faod_pku_ts_ft"])))


def main(tmp):
    os.makedirs(tmp, exist_ok=True)
    # 1. V_id positive at k = 1, 2, negative at k = 3: the graph stops at k = 2, up_to_ms 80; failing acceptance
    tabs = {c: value_table(i + 1) for i, c in enumerate(["cafr_pku_s0", "cafr_pku_s1", "cafr_pku_s2", "era_pku_ft",
                                                         "faod_pku_ts_ft"])}
    res = ep_value.identity_value(ctx_of(tabs, acceptance=dict(era_pku_ft="fail")), PE2)
    check("PE2: graph stops at k = 2 (x_common 2)", res["naming"]["x_common"] == 2,
          str(res["naming"]["rejected"]))
    check("PE2: up_to_ms == 80", res["wording"]["up_to_ms"] == 80.0, str(res["wording"]))
    check("PE2: era failing acceptance is missing and not named",
          res["detectors"]["era"]["status"] == "missing" and "era" not in res["naming"]["named"]
          and res["naming"]["p_by_k"]["era"] == [1.0] * 4, str(res["naming"]["named"]))
    check("PE2: cafr and faod named at k = 1", sorted(res["naming"]["named"]) == ["cafr", "faod"]
          and res["n_named"] == 2 and res["pass"] is True and res["pass_all"] is False)
    check("PE2: secondary ratio to V_id(0) and positive share reported",
          abs(res["secondary"]["cafr"][1]["share_positive"] - 1.0) < 1e-9
          and abs(res["secondary"]["cafr"][1]["ratio_to_k0"]["est"] - 0.2 / 0.3) < 0.03
          and res["secondary"]["cafr"][1]["ratio_to_k0"]["status"] == "ok")
    # all three present and positive at all ages: every detector reaches k = 4
    tabs_all = {c: value_table(i + 11, vid=(0.2, 0.2, 0.2, 0.2)) for i, c in enumerate(tabs)}
    res_all = ep_value.identity_value(ctx_of(tabs_all), PE2)
    check("PE2: positive at every age -> every detector reaches k = 4, up_to 160 ms",
          res_all["naming"]["x_common"] == 4 and res_all["wording"]["up_to_ms"] == 160.0 and res_all["pass_all"])
    # fewer than 20 fast objects: insufficient at every age
    slow = value_table(5, rho=(0.11, 0.2), n_rec=10, n_per=40)
    res_slow = ep_value.identity_value(ctx_of(dict(tabs_all, faod_pku_ts_ft=slow)), PE2)
    check("PE2: no fast objects -> insufficient, p = 1 at every age",
          res_slow["detectors"]["faod"]["status"] == "insufficient" and res_slow["naming"]["p_by_k"]["faod"] == [1.0] * 4)

    # 2. mean V_id negative while most objects lie in (-, -): PE2 fails, quadrants keep their difference
    rng = np.random.default_rng(3)
    n = 600
    quad = rng.choice(3, n, p=[0.6, 0.3, 0.1])  # 0: (-, -), 1: (+, -), 2: (-, +)
    vid = np.where(quad == 1, 0.5, np.where(quad == 0, -1.0, -0.2)) + rng.normal(0, 0.01, n)
    vbox = np.where(quad == 2, 1.0, -1.0) + rng.normal(0, 0.01, n)
    cols = dict(rec=np.asarray(["rec{}_test_normal".format(i % 10) for i in range(n)]), t_idx=np.arange(n),
                obj=np.zeros(n, int), k=np.ones(n, int), arm=np.full(n, LAG), rho=np.full(n, 0.5),
                rho_int=np.full(n, 0.5), s=np.full(n, 30.0), d=np.full(n, 15.0), dt_ms=np.full(n, 40.0), v_id=vid,
                v_box=vbox, v_id0=np.full(n, 0.3))
    qt = make_table(cols)
    res_q = ep_value.identity_value(ctx_of(dict(tabs_all, era_pku_ft=qt)), dict(PE2, ks=[1]))
    check("quadrant case: mean V_id negative, era not named", "era" not in res_q["naming"]["named"]
          and res_q["detectors"]["era"]["est"] < 0, f"{res_q['detectors']['era']['est']:.3f}")
    vq = ep_value.value_quadrants(qt)
    check("value_quadrants reports the off-diagonal difference (old test would pass)",
          vq["pooled"]["off_diagonal_difference"] > 0.1 and vq["pooled"]["mm"] > 0.5
          and abs(vq["pooled"]["off_diagonal_difference"] - vq["pooled"]["marginal_difference"]) < 1e-12,
          str(vq["pooled"]))

    # 3. S1 title bound: an insufficient cell (15 fast objects) makes pass_all false
    s1tabs = {c: value_table(i + 31, ks=(1,), ce_cost=0.01) for i, c in enumerate(
        ["era_pku_s0", "faod_pku_ts", "cafr_pku_s0", "cafr_pku_s1", "cafr_pku_s2"])}
    r1 = ep_value.identity_bound(ctx_of(s1tabs), S1)
    check("S1: all three pass with a small identity cost", r1["pass_all"] and r1["pass"],
          str({k: round(v["hi"], 4) for k, v in r1["detectors"].items()}))
    few = value_table(41, ks=(1,), n_rec=5, n_per=3, ce_cost=0.01)
    s1few = dict(s1tabs, faod_pku_ts=few)
    r2 = ep_value.identity_bound(ctx_of(s1few), S1)
    check("S1: 15 fast objects -> insufficient and pass_all false",
          r2["detectors"]["faod"]["status"] == "insufficient" and r2["detectors"]["faod"]["n_objects"] == 15
          and r2["pass_all"] is False and r2["naming"]["p"]["faod"] == 1.0)
    big = {c: value_table(i + 51, ks=(1,), ce_cost=0.2) for i, c in enumerate(s1tabs)}
    r3 = ep_value.identity_bound(ctx_of(big), S1)
    check("S1: identity cost 0.2 nats fails", not r3["pass_all"] and not r3["detectors"]["era"]["pass"])

    # 4. PE8 verdicts: holds, undetermined, refuted
    def h4_tabs(vbox, vid, seed):
        out = {}
        for i, c in enumerate(["cafr_pku_s0", "cafr_pku_s1", "cafr_pku_s2", "era_pku_ft", "faod_pku_ts_ft"]):
            t = value_table(seed + i, ks=(1, 2, 3, 4), n_rec=10, n_per=60, rho=(0.1, 2.0), vbox=vbox, vid=(0, 0, 0, 0))
            t["v_id"] = vid(t["rho"]) + np.random.default_rng(seed + 100 + i).normal(0, 0.05, len(t["k"]))
            out[c] = t
        return out
    win = h4_tabs(lambda r, k: np.where(r < 0.5, 1.0, -1.0), lambda r: np.full(len(r), 0.5), 60)
    rw = ep_value.h4(ctx_of(win), PE8)
    check("PE8: window above rho 0.5 -> holds on every detector", rw["pass_all"]
          and all(e["detail"]["verdict"] == "holds" for e in rw["detectors"].values()),
          str({k: e["detail"]["verdict"] for k, e in rw["detectors"].items()}))
    st = rw["detectors"]["era"]["detail"]["rho_star_loc"]
    check("PE8: rho*_loc located between the bins around 0.5", st["flag"] == "ok" and 0.3 < st["value"] < 0.9,
          str(st))
    und = h4_tabs(lambda r, k: np.ones(len(r)), lambda r: 0.5 * np.exp(-r), 70)
    ru = ep_value.h4(ctx_of(und), PE8)
    check("PE8: classification value decaying, never negative, localization positive -> undetermined",
          all(e["detail"]["verdict"] == "undetermined" for e in ru["detectors"].values()) and not ru["pass"])
    rev = h4_tabs(lambda r, k: np.ones(len(r)), lambda r: np.where(r < 0.5, 0.5, -0.5), 80)
    rr = ep_value.h4(ctx_of(rev), PE8)
    check("PE8: classification turns negative while localization stays positive -> refuted",
          all(e["detail"]["verdict"] == "refuted" for e in rr["detectors"].values()))
    # 5. Bonferroni p equals the hand computation
    cur = rw["detectors"]["cafr"]["detail"]["curves"]
    hand = min(1.0, min(6 * max(b["p_loc"], b["p_cls"]) for b in cur["bins"]))
    check("PE8: Bonferroni p equals min_b B max(p_loc, p_cls)", abs(rw["detectors"]["cafr"]["p"] - hand) < 1e-15
          and abs(stats.bonferroni_bins([0.01, 0.2], [0.001, 0.3], 6) - 0.06) < 1e-15,
          f"{rw['detectors']['cafr']['p']} vs {hand}")
    st_tab = value_table(90, n_rec=10, n_per=60, rho=(0.1, 2.0), ce_cost=0.02)
    rng = np.random.default_rng(91)
    st_tab["par_sync"] = rng.normal(0, 0.3, len(st_tab["k"]))
    st_tab["par"] = st_tab["par_sync"] - 0.4 * st_tab["d"]
    rs = ep_value.h4(ctx_of(dict(win, era_pku_s0=st_tab)), dict(PE8, staleness_cells=["era_pku_s0"]))
    sc = rs["secondary"]["staleness_cells"]["era_pku_s0"]
    check("PE8: staleness costs per bin for a detector without a withheld path (descriptive)",
          len(sc["bins"]) == 6 and all(np.isfinite(b["c_nat"]["est"]) and b["c_nat"]["est"] > 0 for b in sc["bins"])
          and abs(sc["bins"][2]["identity_cost"]["est"] - 0.02) < 0.01)
    rw_fail = ep_value.h4(ctx_of(win, acceptance=dict(faod_pku_ts_ft="fail")), PE8)
    check("PE8: a fine-tune failing acceptance is missing (p = 1) and pass_all false",
          rw_fail["detectors"]["faod"]["status"] == "missing" and rw_fail["naming"]["p"]["faod"] == 1.0
          and rw_fail["pass_all"] is False and rw_fail["pass"] is True)
    print("SELFTEST ep_value", "FAILED: " + ", ".join(FAILS) if FAILS else "ALL PASSED")
    return 1 if FAILS else 0


if __name__ == "__main__":
    os.environ.setdefault("P11_LOCAL_TEST", "1")
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "."))
