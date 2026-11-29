"""Self-test of p11.ep_h3 (WP12, PE3: displacement and not age).

Run: P11_LOCAL_TEST=1 python tests/selftest_ep_h3.py <tmpdir>   (numpy only; no detector, no torch)

Measured tables (contract 4.2 columns) are built directly: lag rows with par_sync = e0 and
par = e0 - lambda(k, s, rho) d + e, d = rho s.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from p11 import analysis as A, ep_h3, schema  # noqa: E402

FAILS = []
LAG = schema.ARMS["lag"]


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  ({info})" if info else ""))
    if not cond:
        FAILS.append(name)


H3B = dict(edges=[0.2, 0.35, 0.5], eligible=[[1, 1, 4], [2, 1, 4]], weights={1: 1.0, 2: 1.0}, merged_from=[])
REG = dict(min_rho=0.10, kappa_margin=[0.8, 1.25], min_objects=20, h3_bins={"pku": H3B},
           size_terciles={"pku": [25.0, 45.0]}, k1_excluded={"pku": False}, h3_demoted=False, sigma_j={"pku": 1.0})


def make_table(cols):
    n = len(cols["k"])
    tab = {}
    for c in A.MEASURE_COLUMNS:
        if c in cols:
            tab[c] = np.asarray(cols[c])
        elif c in ("t_idx", "obj", "cls", "k", "arm", "t_us", "ev_support"):
            tab[c] = np.zeros(n, dtype=np.int64)
        else:
            tab[c] = np.full(n, np.nan)
    tab["_skipped"], tab["_cell"], tab["_mode"], tab["_track_source"] = {}, "synth", "step", "synth"
    return tab


def h3_table(seed, lam_fn, ks=(1, 2, 3, 4), n_rec=12, n_per=150, rho_int=(0.05, 0.5), sizes=(10.0, 60.0),
             noise=0.3, scatter_fn=None):
    """Lag rows: rho per interval uniform on rho_int for every k (total rho = k rho_int), size uniform on sizes."""
    rng = np.random.default_rng(seed)
    cols = {c: [] for c in ("rec", "t_idx", "obj", "k", "arm", "rho", "rho_int", "s", "d", "par", "par_sync",
                            "shift_par", "dt_ms")}
    t = 0
    for r in range(n_rec):
        for k in ks:
            ri = rng.uniform(rho_int[0], rho_int[1], n_per)
            rho = k * ri
            s = rng.uniform(sizes[0], sizes[1], n_per)
            d = rho * s
            e0 = rng.normal(0, noise, n_per)
            el = rng.normal(0, noise, n_per)
            if scatter_fn is not None:
                el = el + scatter_fn(k, s) * rng.normal(0, 1, n_per)
            lam = lam_fn(k, s, rho)
            cols["rec"] += ["rec{}_test_normal".format(r)] * n_per
            cols["t_idx"] += list(range(t, t + n_per))
            t += n_per
            cols["obj"] += [0] * n_per
            cols["k"] += [k] * n_per
            cols["arm"] += [LAG] * n_per
            cols["rho"] += rho.tolist()
            cols["rho_int"] += ri.tolist()
            cols["s"] += s.tolist()
            cols["d"] += d.tolist()
            cols["par_sync"] += e0.tolist()
            cols["par"] += (e0 - lam * d + el).tolist()
            cols["shift_par"] += (-d).tolist()
            cols["dt_ms"] += [40.0 * k] * n_per
    return make_table(cols)


def ctx_of(tables, reg=None, value_path=False, k0=None):
    return dict(reg=reg or REG, tab=tables, k0=k0 or {},
                cells={c: dict(dataset="pku", value_path=value_path) for c in tables}, completed={}, acceptance={})


SPEC = dict(id="PE3", alpha=0.05, level=0.90,
            detectors=dict(era=dict(cells=["era_pku_s0"]), faod=dict(cells=["faod_pku_ts_persist"]),
                           cafr=dict(cells=["cafr_pku_s0", "cafr_pku_s1", "cafr_pku_s2"], pool="seeds")))
CELLS = ["era_pku_s0", "faod_pku_ts_persist", "cafr_pku_s0", "cafr_pku_s1", "cafr_pku_s2"]


def old_binning(tab, edges=(0.05, 0.15, 0.25, 0.35, 0.5)):
    """lambda per bin of rho per interval, lags pooled (the binning before this round)."""
    out = []
    ri = tab["rho"] / tab["k"]
    s = tab["par"] - tab["par_sync"]
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (ri >= lo) & (ri < hi)
        out.append(-np.sum(s[m] * tab["d"][m]) / np.sum(tab["d"][m] ** 2))
    return np.asarray(out)


def main(tmp):
    os.makedirs(tmp, exist_ok=True)
    # 1. lambda constant across ages at equal rho
    const = h3_table(1, lambda k, s, rho: 0.4)
    r1 = ep_h3.age_ratio(const, H3B, "lambda")
    check("constant lambda: ratio within [0.9, 1.1] and pass", 0.9 <= r1["est"] <= 1.1 and r1["pass"],
          f"{r1['est']:.3f} [{r1['lo']:.3f}, {r1['hi']:.3f}] p_tost {r1['p_tost']:.2e}")
    c1 = ep_h3.age_ratio(const, H3B, "cost")
    check("constant lambda: cost ratio passes too", c1["pass"], f"{c1['est']:.3f} [{c1['lo']:.3f}, {c1['hi']:.3f}]")
    res = ep_h3.run(ctx_of({c: h3_table(10 + i, lambda k, s, rho: 0.4) for i, c in enumerate(CELLS)}), SPEC)
    check("run: every detector named, verb 'sets this cost'", sorted(res["naming"]["named"]) == ["cafr", "era", "faod"]
          and res["wording"]["verb"] == "sets this cost" and res["wording"]["verb_a4"] == "decides when"
          and res["pass_all"], str(res["naming"]["named"]))
    check("run: detector p = max of the two TOST p-values",
          abs(res["detectors"]["era"]["p"] - max(res["detectors"]["era"]["detail"]["p_lambda"],
                                                 res["detectors"]["era"]["detail"]["p_cost"])) < 1e-15)
    # 2. a detector that discounts by age (lambda halves at k = 4)
    disc = h3_table(2, lambda k, s, rho: 0.4 * (1.0 - (k - 1) / 6.0))
    r2 = ep_h3.age_ratio(disc, H3B, "lambda")
    check("age discount: ratio near 0.5, pass false", abs(r2["est"] - 0.5) < 0.05 and not r2["pass"],
          f"{r2['est']:.3f}")
    old = old_binning(disc)
    check("age discount: the old rho/k binning (lags pooled) shows a flat lambda, the discount is mixed out",
          old.max() / old.min() < 1.1, "lambda by rho_int bin " + str(np.round(old, 3)))
    # 3. the cost ratio fails while the lambda ratio passes: "sets this pull"
    noisy = {c: h3_table(20 + i, lambda k, s, rho: 0.4, n_per=300,
                         scatter_fn=lambda k, s: (0.1 * s) if k == 4 else 0.0)
             for i, c in enumerate(CELLS)}
    r3 = ep_h3.run(ctx_of(noisy), SPEC)
    e3 = r3["detectors"]["era"]["detail"]
    check("added scatter at k = 4: lambda passes, cost fails",
          e3["lambda_ratio"]["pass"] and not e3["cost_ratio"]["pass"],
          f"lambda {e3['lambda_ratio']['est']:.3f}, cost {e3['cost_ratio']['est']:.3f}")
    check("wording 'sets this pull' when only lambda names detectors", r3["wording"]["verb"] == "sets this pull"
          and r3["naming"]["named"] == [] and sorted(r3["naming"]["named_lambda"]) == ["cafr", "era", "faod"],
          str(r3["wording"]["verb"]))
    # 4. eligibility list respected
    def lam4(k, s, rho):
        return np.where((k == 4) & (rho >= 0.5), 0.1, 0.4)
    elig = h3_table(3, lam4, rho_int=(0.05, 0.5))
    r4 = ep_h3.age_ratio(elig, H3B, "lambda")
    h3b_plus = dict(H3B, eligible=H3B["eligible"] + [[3, 2, 4]], weights={1: 1.0, 2: 1.0, 3: 1.0})
    r4b = ep_h3.age_ratio(elig, h3b_plus, "lambda")
    check("a bin absent from the eligible list does not enter", r4["pass"] and abs(r4["est"] - 1) < 0.1
          and abs(r4b["est"] - 1) > 0.2 and len(r4["per_bin"]) == 2,
          f"registered {r4['est']:.3f}, with bin 3 {r4b['est']:.3f}")
    # 5. size rule fails when lambda depends on size at equal rho
    big = h3_table(4, lambda k, s, rho: np.where(s > 45.0, 0.2, 0.4))
    sr = ep_h3.size_rule(big, None, H3B, [25.0, 45.0])
    check("size rule fails when lambda halves for the largest tercile", not sr["holds"]
          and sr["ratios"]["lambda_t0_over_t1"]["pass"] and not sr["ratios"]["lambda_t2_over_t1"]["pass"]
          and sr["passing_terciles"] == [0, 1], str({k: round(v["est"], 3) for k, v in sr["ratios"].items()}))
    ok = ep_h3.size_rule(const, None, H3B, [25.0, 45.0])
    check("size rule holds for a size-free lambda", ok["holds"], str({k: round(v["est"], 3)
                                                                       for k, v in ok["ratios"].items()}))
    # V0 / s^2 ratios from a k0 table: proportional to s^2 passes
    rng = np.random.default_rng(5)
    n = 3000
    s = rng.uniform(10, 60, n)
    k0 = dict(rec=np.asarray(["rec{}_test_normal".format(i % 12) for i in range(n)]), s=s,
              se_sync=np.full(n, 1.0), se_wh=1.0 + 0.02 * s ** 2 * rng.uniform(0.8, 1.2, n))
    v0 = ep_h3.size_rule(const, k0, H3B, [25.0, 45.0])
    check("size rule with V0 / s^2 from k0: ratios near 1 pass", v0["holds"] and "v0_t2_over_t1" in v0["ratios"],
          str({k: round(v["est"], 3) for k, v in v0["ratios"].items()}))
    k0b = dict(k0, se_wh=1.0 + 0.02 * s ** 3 * rng.uniform(0.8, 1.2, n))
    v0b = ep_h3.size_rule(const, k0b, H3B, [25.0, 45.0])
    check("size rule with V0 growing faster than s^2 fails", not v0b["holds"]
          and not v0b["ratios"]["v0_t2_over_t1"]["pass"])
    # demoted endpoint and k1_excluded handling
    res_d = ep_h3.run(ctx_of({c: h3_table(10 + i, lambda k, s, rho: 0.4) for i, c in enumerate(CELLS)},
                             reg=dict(REG, h3_demoted=True)), SPEC)
    check("h3_demoted: status secondary, no pass", res_d["status"] == "secondary" and res_d["pass"] is False)
    el, notes = ep_h3.eligible_list(H3B, k1_excluded=True)
    check("k1_excluded moves k_short to 2", [e[1] for e in el] == [2, 2] and len(notes) == 2)
    # SIMEX of the pooled log lambda ratio (secondary): runs on in-memory shards, 20 replicates per zeta
    from tests import synth
    shards = synth.synth_cell("era_pku_s0", 3, 7, n_obj=6, T=40, give_tracks=True, jitter_px=0.5,
                              arms=("sync", "lag"))
    store = {"m{}".format(i): s for i, s in enumerate(shards)}
    tab_sx = A.concat([A.measure(s) for s in shards])
    h3_wide = dict(edges=[0.15, 0.3], eligible=[[0, 1, 4], [1, 2, 4]], weights={0: 1.0, 1: 1.0})
    ctx_sx = dict(ctx_of(dict(era_pku_s0=tab_sx), reg=dict(REG, h3_bins={"pku": h3_wide})),
                  paths=dict(era_pku_s0=sorted(store)), load=lambda p, keys=None: store[p])
    rsx = ep_h3.run(ctx_sx, dict(SPEC, detectors=dict(era=dict(cells=["era_pku_s0"])), simex=True))
    sx = rsx["secondary"]["era"]["simex"]
    check("SIMEX of the pooled log lambda ratio runs (naive, simex, 20 replicates per zeta)",
          sx.get("reps") == 20 and "naive" in sx and len(sx.get("by_zeta", {})) == 4, str(sx.get("naive")))
    # missing cafr seeds and a missing era cell
    tabs = {c: h3_table(10 + i, lambda k, s, rho: 0.4) for i, c in enumerate(CELLS) if c != "era_pku_s0"}
    res_m = ep_h3.run(ctx_of(tabs), SPEC)
    check("missing era cell: status missing, p = 1, not pass_all",
          res_m["detectors"]["era"]["status"] == "missing" and res_m["naming"]["p"]["era"] == 1.0
          and not res_m["pass_all"])
    print("SELFTEST ep_h3", "FAILED: " + ", ".join(FAILS) if FAILS else "ALL PASSED")
    return 1 if FAILS else 0


if __name__ == "__main__":
    os.environ.setdefault("P11_LOCAL_TEST", "1")
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "."))
