"""Self-test of the statistics package (WP05): jackknife-t, p-values, naming rules, the PE2 graph, pooling,
cross-fitting and SIMEX.

Run: P11_LOCAL_TEST=1 python tests/selftest_stats.py <tmpdir>   (numpy only; no detector, no torch)
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from p11 import crossfit, simex, stats  # noqa: E402

FAILS = []


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  ({info})" if info else ""))
    if not cond:
        FAILS.append(name)


def raises(fn, exc):
    try:
        fn()
    except exc:
        return True
    except Exception:  # noqa: BLE001 - the wrong exception type is a failure of the check
        return False
    return False


def close(a, b, tol=1e-10):
    return bool(np.isfinite(a) and np.isfinite(b) and abs(a - b) <= tol * max(1.0, abs(a), abs(b)))


def ratio(t):
    return t["y"] / t["n"]


# ------------------------------------------------------------------------------------------------ 1 and 3
def test_jackknife_basics():
    rng = np.random.default_rng(1)
    R, n = 9, 10
    rows = rng.normal(2.0, 1.0, size=(R, n)) + rng.normal(0.0, 1.0, size=(R, 1))
    sums = {"y": rows.sum(1), "n": np.full(R, float(n))}
    jk = stats.jackknife_t(sums, ratio, level=0.95)
    means = rows.mean(1)
    sd = means.std(ddof=1)
    q = stats.t_ppf(0.975, R - 1)
    ok = (close(jk["est"], means.mean()) and close(jk["se"], sd / math.sqrt(R))
          and close(jk["lo"], means.mean() - q * sd / math.sqrt(R)) and close(jk["hi"], means.mean() + q * sd / math.sqrt(R)))
    check("jackknife of a mean of per-recording sums equals the classical t interval (equal counts)", ok,
          f"se {jk['se']:.6f} vs {sd / math.sqrt(R):.6f}")
    check("jackknife df = R - 1 and status ok", jk["df"] == R - 1 and jk["status"] == "ok" and jk["n_ok"] == R)

    # log scale
    jl = stats.jackknife_t(sums, ratio, level=0.90, log=True)
    q90 = stats.t_ppf(0.95, R - 1)
    check("log=True: interval exp(log_est -+ t log_se)",
          close(jl["lo"], math.exp(jl["log_est"] - q90 * jl["log_se"]))
          and close(jl["hi"], math.exp(jl["log_est"] + q90 * jl["log_se"])) and close(jl["est"], math.exp(jl["log_est"])))
    neg = stats.jackknife_t({"y": -np.abs(sums["y"]), "n": sums["n"]}, ratio, log=True)
    check("log=True with a non-positive statistic is insufficient", neg["status"] == "insufficient")
    two = stats.jackknife_t({"y": sums["y"][:2], "n": sums["n"][:2]}, ratio)
    check("fewer than 3 recordings are insufficient", two["status"] == "insufficient" and np.isnan(two["lo"]))
    # one leave-one-out value non-finite is tolerated, two are not
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    n_one = np.array([5.0, 0.0, 0.0, 0.0, 0.0])  # dropping recording 0 leaves n = 0
    one = stats.jackknife_t({"y": y, "n": n_one}, ratio)
    check("one non-finite leave-one-out value is tolerated (n_ok = R - 1)", one["status"] == "ok" and one["n_ok"] == 4)
    loo2 = stats.jackknife_values(1.0, [1.0, np.nan, np.nan, 2.0, 1.5])
    check("two non-finite leave-one-out values are insufficient", loo2["status"] == "insufficient")

    # 3. jackknife_fn equals jackknife_t for a sum-based statistic
    recs = ["r{:02d}".format(i) for i in range(R)]
    ys = dict(zip(recs, sums["y"]))
    ns = dict(zip(recs, sums["n"] * rng.uniform(0.5, 1.5, R)))
    sums2 = {"y": np.array([ys[r] for r in recs]), "n": np.array([ns[r] for r in recs])}
    a = stats.jackknife_t(sums2, ratio)
    b = stats.jackknife_fn(recs, lambda kept: sum(ys[r] for r in kept) / sum(ns[r] for r in kept))
    check("jackknife_fn equals jackknife_t for a ratio of sums",
          all(close(a[k], b[k]) for k in ("est", "lo", "hi", "se")) and b["recs"] == sorted(recs))


# ------------------------------------------------------------------------------------------------ 2 coverage
def test_coverage():
    rng = np.random.default_rng(20261124)
    nsim = 2000
    for R in (5, 13):
        hit = 0
        for _ in range(nsim):
            b = rng.normal(0.0, 1.0, size=(R, 1))
            rows = 3.0 + b + rng.normal(0.0, 1.0, size=(R, 10))
            jk = stats.jackknife_t({"y": rows.sum(1), "n": np.full(R, 10.0)}, ratio, level=0.90)
            hit += jk["lo"] <= 3.0 <= jk["hi"]
        cov = hit / nsim
        check(f"90% jackknife-t coverage at R = {R} within 0.90 +- 0.025", abs(cov - 0.90) <= 0.025, f"{cov:.3f}")
    # ratio of sums, lognormal recording sizes, R = 13
    R = 13
    recs = ["rec{:02d}".format(i) for i in range(R)]
    plan = stats.resample_plan(recs, B=1000, seed=7)
    hit_j = hit_b = 0
    for _ in range(nsim):
        n = np.maximum(1, np.round(rng.lognormal(3.0, 1.0, R)))
        eff = rng.normal(0.0, 0.5, R)
        y = np.array([np.sum(1.0 + eff[r] + rng.normal(0.0, 1.0, int(n[r]))) for r in range(R)])
        sums = {"y": y, "n": n}
        jk = stats.jackknife_t(sums, ratio, level=0.90)
        hit_j += jk["lo"] <= 1.0 <= jk["hi"]
        bs = stats.sum_bootstrap(sums, ratio, plan, level=0.90)
        hit_b += bs["lo"] <= 1.0 <= bs["hi"]
    cj, cb = hit_j / nsim, hit_b / nsim
    check("ratio of sums with lognormal sizes, R = 13: 90% jackknife-t coverage >= 0.85", cj >= 0.85, f"{cj:.3f}")
    print(f"INFO percentile-bootstrap coverage of the same ratio (not asserted): {cb:.3f}")


# ------------------------------------------------------------------------------------------------ 4, 5, 5b, 6
def test_naming():
    a = 0.025
    h = stats.holm({"era": a / 3, "faod": 0.0125, "cafr": 0.025}, a)
    check("holm names all three at the boundaries 0.0083, 0.0125, 0.025", h["named"] == ["era", "faod", "cafr"],
          str(h["named"]))
    check("holm thresholds 0.00833, 0.0125, 0.025",
          close(h["thresholds"]["era"], a / 3) and close(h["thresholds"]["faod"], a / 2)
          and close(h["thresholds"]["cafr"], a))
    h2 = stats.holm({"era": 0.0084, "faod": 0.001, "cafr": 0.02}, a)
    check("holm: 0.001, 0.0084, 0.02 all named", sorted(h2["named"]) == ["cafr", "era", "faod"])
    h3 = stats.holm({"era": 0.009, "faod": 0.010, "cafr": 0.011}, a)
    hb3 = stats.hochberg({"era": 0.009, "faod": 0.010, "cafr": 0.011}, a)
    check("holm stops at the first p above its bound (0.009 > 0.00833)", h3["named"] == [])
    check("hochberg steps up (0.011 <= 0.025 names all three)", sorted(hb3["named"]) == ["cafr", "era", "faod"])
    h4 = stats.holm({"era": 0.001, "faod": 0.004, "cafr": 1.0}, a)
    hb4 = stats.hochberg({"era": 0.001, "faod": 0.004, "cafr": 1.0}, a)
    check("missing detector with p = 1: holm and hochberg name the other two",
          h4["named"] == ["era", "faod"] and sorted(hb4["named"]) == ["era", "faod"])
    h5 = stats.holm({"era": float("nan"), "faod": 0.001}, a)
    check("nan reads as 1", h5["named"] == ["faod"] and h5["p"]["era"] == 1.0)
    hb6 = stats.hochberg({"x": 0.03, "y": 0.0126, "z": 0.0084}, a)
    check("hochberg names none when every step fails", hb6["named"] == [])

    g1 = stats.gate_b_rule({"era": 0.01, "cafr": 0.012, "faod": 1.0})
    g2 = stats.gate_b_rule({"era": 0.001, "cafr": 0.013, "faod": 1.0})
    g3 = stats.gate_b_rule({"era": 0.01, "cafr": 0.012})
    g4 = stats.gate_b_rule({"era": 0.02, "cafr": 0.024, "faod": 0.025})
    check("gate B passes with 2 p(2) = 0.024", g1["pass"] and close(g1["stat"], 0.024))
    check("gate B fails with 2 p(2) = 0.026", (not g2["pass"]) and close(g2["stat"], 0.026))
    check("gate B pads a missing detector with p = 1", g3["pass"] and len(g3["sorted"]) == 3)
    check("gate B passes with p(3) = 0.025", g4["pass"] and close(g4["stat"], 0.025))

    # 5. p_tost equals 0.05 when the 90% interval touches a margin
    est, se, df = 0.1, 0.04, 12
    lo = est - stats.t_ppf(0.95, df) * se
    p = stats.p_tost(est, se, df, lo, 5.0)
    check("p_tost = 0.05 when the 90% interval touches the lower margin", abs(p - 0.05) < 1e-9, f"{p:.12f}")
    hi = est + stats.t_ppf(0.95, df) * se
    p2 = stats.p_tost(est, se, df, -5.0, hi)
    check("p_tost = 0.05 when the 90% interval touches the upper margin", abs(p2 - 0.05) < 1e-9, f"{p2:.12f}")
    check("p-values without a usable SE are 1",
          stats.p_greater(1.0, 0.0, 5, 0.0) == 1.0 and stats.p_less(1.0, float("nan"), 5, 0.0) == 1.0)
    check("p_greater and p_less are complementary",
          close(stats.p_greater(0.3, 0.1, 8, 0.1) + stats.p_less(0.3, 0.1, 8, 0.1), 1.0))
    check("p_iut takes the largest component, nan as 1",
          stats.p_iut([0.01, 0.03]) == 0.03 and stats.p_iut([0.01, float("nan")]) == 1.0 and stats.p_iut([]) == 1.0)

    # 5b. PE2 graph
    third = a / 3
    check("0.012 is above the initial level 0.025/3", 0.012 > third)
    gs = stats.graph_sequence({"era": [0.001, 0.001, 0.001, 0.001], "cafr": [0.012, 0.001, 0.5, 1.0],
                               "faod": [0.012, 1.0, 1.0, 1.0]})
    check("graph: a detector rejecting all four ages passes its level on; 0.012 is then rejected",
          gs["named"] == ["era", "cafr", "faod"] and gs["reached"] == {"era": 4, "cafr": 2, "faod": 1},
          str(gs["reached"]))
    check("graph: x_common is the smallest reached age of the named detectors", gs["x_common"] == 1)
    gs2 = stats.graph_sequence({"era": [0.001, 0.001, 0.5, 1.0], "cafr": [0.012, 0.001, 0.5, 1.0],
                                "faod": [0.012, 1.0, 1.0, 1.0]})
    check("graph: no transfer before a rejection at k = 4 (a level stuck at k = 3 stays)",
          gs2["named"] == ["era"] and gs2["reached"]["era"] == 2 and gs2["x_common"] == 2)
    gs3 = stats.graph_sequence({"era": [0.001] * 4, "cafr": [0.001] * 4, "faod": [1.0] * 4})
    check("graph: a missing detector [1, 1, 1, 1] is never rejected",
          gs3["named"] == ["era", "cafr"] and not any(gs3["rejected"]["faod"]) and gs3["x_common"] == 4)
    gs4 = stats.graph_sequence({"era": [1.0] * 4, "cafr": [1.0] * 4, "faod": [float("nan")] * 4})
    check("graph: all p = 1 names nothing", gs4["named"] == [] and gs4["x_common"] == 0)
    rng = np.random.default_rng(3)
    agree = True
    for _ in range(300):
        ps = rng.uniform(0, 0.04, 3)
        hn = stats.holm(dict(zip("abc", ps)), a)["named"]
        gn = stats.graph_sequence({k: [p] for k, p in zip("abc", ps)}, a)["named"]
        agree &= sorted(hn) == sorted(gn)
    check("graph agrees with holm when the age sequence holds one age", agree)

    # 6. Bonferroni over bins, inverse-variance pool
    pb = stats.bonferroni_bins([0.01, 0.002, float("nan")], [0.001, 0.004, 0.0001], 3)
    check("bonferroni_bins: min_b B max(p_loc, p_cls) = 3 x 0.004", close(pb, 0.012))
    check("bonferroni_bins caps at 1", stats.bonferroni_bins([0.5], [0.6], 3) == 1.0)
    pool = stats.inverse_variance_pool([0.0, math.log(2.0)], [1.0, 1.0], level=0.90)
    z = 1.6448536269514722
    mu, se = math.log(2.0) / 2, math.sqrt(0.5)
    check("inverse_variance_pool on a hand-computed case",
          close(pool["est"], math.sqrt(2.0)) and close(pool["lo"], math.exp(mu - z * se), 1e-9)
          and close(pool["hi"], math.exp(mu + z * se), 1e-9) and pool["k"] == 2)
    pool2 = stats.inverse_variance_pool([0.1, 0.3, float("nan")], [0.1, 0.2, 0.1])
    w = np.array([100.0, 25.0])
    check("inverse_variance_pool weights 1/se^2 and drops non-finite entries",
          close(pool2["log_est"], float((w * np.array([0.1, 0.3])).sum() / w.sum())) and pool2["k"] == 2)
    lo, hi = stats.percentile_interval([1.0, 2.0, 3.0, np.nan, np.inf], 0.5)
    lo2, hi2 = stats.percentile_interval([1.0, 2.0, 3.0, np.inf], 0.5, keep_inf=True)
    check("percentile_interval uses finite values only (keep_inf keeps inf)",
          close(lo, 1.5) and close(hi, 2.5) and close(lo2, 1.75) and hi2 > 2.5)

    # 9. random effects without a prediction interval
    re1 = stats.random_effects([0.1, 0.2, 0.05], [0.05, 0.08, 0.06], prediction=False)
    re2 = stats.random_effects([0.1, 0.2, 0.05], [0.05, 0.08, 0.06])
    check("random_effects(prediction=False) has no pi_lo; the default keeps it",
          "pi_lo" not in re1 and "pi_lo" in re2 and close(re1["mu"], re2["mu"]) and re1["ci_lo"] < re1["mu"])


# ------------------------------------------------------------------------------------------------ 7 cross-fitting
def test_crossfit():
    recs = ["rec{:02d}".format(i) for i in range(13)]
    fm = crossfit.fold_map(recs)
    sizes = np.bincount(list(fm.values()))
    check("fold_map: five balanced folds", len(sizes) == 5 and sizes.max() - sizes.min() <= 1, str(sizes.tolist()))
    calls = []

    def fit(train):
        calls.append(tuple(train))
        return tuple(train)

    def apply(model, rec):
        return {"rec": rec, "train": model}

    res = crossfit.crossfit(recs, fit, apply, folds=fm)
    clean = all(r not in v["train"] and all(fm[t] != fm[r] for t in v["train"]) for r, v in res["by_rec"].items())
    check("crossfit: fit never sees a recording of the fold it is applied to", clean and len(res["by_rec"]) == 13)
    check("crossfit: one fit per distinct training set (memoized)", len(calls) == 5 and res["n_fit_calls"] == 5)
    ex = {"rec03", "rec07"}
    res2 = crossfit.crossfit(recs, fit, apply, folds=fm, exclude=ex)
    nowhere = all(r not in res2["by_rec"] for r in ex) and all(not (ex & set(t)) for t in res2["train"].values())
    check("crossfit: excluded recordings appear nowhere", nowhere and len(res2["by_rec"]) == 11)
    check("crossfit: membership fixed across deletions", res2["folds"] == res["folds"])
    calls.clear()
    jk = crossfit.crossfit_jackknife(recs, fit, apply, lambda r: float(len(r["by_rec"])), keep_models=True)
    check("crossfit_jackknife: every deletion refits with fixed folds (5 + 13 x 4 distinct fits)",
          len(calls) == 5 + 13 * 4 and jk["n_fits"] == 57 and len(jk["deletion_models"]) == 13, str(len(calls)))
    # a statistic of out-of-fold values: mean of per-recording values centred by the training mean
    vals = {r: float(i) for i, r in enumerate(recs)}
    jk2 = crossfit.crossfit_jackknife(recs, lambda tr: np.mean([vals[t] for t in tr]),
                                      lambda m, r: vals[r] - m,
                                      lambda res: float(np.mean(list(res["by_rec"].values()))))
    check("crossfit_jackknife returns a jackknife interval", jk2["status"] == "ok" and jk2["lo"] <= jk2["est"] <= jk2["hi"]
          and jk2["df"] == 12)


# ------------------------------------------------------------------------------------------------ 8 SIMEX
def test_simex():
    sigma2, theta, c = 1.7, 3.0, 0.4
    out = simex.simex(lambda z, rng: theta + c * (1.0 + z) * sigma2)
    check("simex recovers a bias proportional to (1 + zeta) sigma^2 exactly", close(out["simex"], theta, 1e-9),
          f"{out['simex']:.12f}")
    out2 = simex.simex(lambda z, rng: theta + 0.3 * (1.0 + z) ** 2)
    check("simex is exact for a quadratic in zeta", close(out2["simex"], theta, 1e-9))
    check("simex refuses fewer than 20 replicates", raises(lambda: simex.simex(lambda z, r: 0.0, reps=19), ValueError))
    rng = np.random.default_rng(0)
    box = np.tile(np.array([[10.0, 20.0, 30.0, 50.0]], np.float32), (20000, 1))
    jb = simex.jitter_boxes(box, 2.0, 0.5, rng)
    dx = jb[:, 0] - box[:, 0]
    check("jitter_boxes: rigid shift, sizes unchanged, variance zeta sigma^2",
          jb.dtype == np.float32 and np.allclose(jb[:, 2] - jb[:, 0], 20.0, atol=1e-4)
          and np.allclose(jb[:, 3] - jb[:, 1], 30.0, atol=1e-4) and abs(dx.var() - 2.0) < 0.1, f"var {dx.var():.3f}")
    noisy = simex.simex(lambda z, r: 1.0 + (1.0 + z) + r.normal(0, 0.01))
    check("simex with replicate noise stays close", abs(noisy["simex"] - 1.0) < 0.05 and noisy["reps"] == 20)


def main(tmp):
    os.makedirs(tmp, exist_ok=True)
    test_jackknife_basics()
    test_naming()
    test_crossfit()
    test_simex()
    test_coverage()
    print("SELFTEST stats", "FAILED: " + ", ".join(FAILS) if FAILS else "ALL PASSED")
    return 1 if FAILS else 0


if __name__ == "__main__":
    os.environ.setdefault("P11_LOCAL_TEST", "1")
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "."))
