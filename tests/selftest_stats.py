"""Self-test of the statistics package: jackknife-t and cross-fitting.

Run: P11_LOCAL_TEST=1 python tests/selftest_stats.py <tmpdir>   (numpy only; no detector, no torch)
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from p11 import crossfit, stats  # noqa: E402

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


# ------------------------------------------------------------------------------------------------ jackknife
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

    # jackknife_fn equals jackknife_t for a sum-based statistic
    recs = ["r{:02d}".format(i) for i in range(R)]
    ys = dict(zip(recs, sums["y"]))
    ns = dict(zip(recs, sums["n"] * rng.uniform(0.5, 1.5, R)))
    sums2 = {"y": np.array([ys[r] for r in recs]), "n": np.array([ns[r] for r in recs])}
    a = stats.jackknife_t(sums2, ratio)
    b = stats.jackknife_fn(recs, lambda kept: sum(ys[r] for r in kept) / sum(ns[r] for r in kept))
    check("jackknife_fn equals jackknife_t for a ratio of sums",
          all(close(a[k], b[k]) for k in ("est", "lo", "hi", "se")) and b["recs"] == sorted(recs))


# ------------------------------------------------------------------------------------------------ coverage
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
    hit_j = 0
    for _ in range(nsim):
        n = np.maximum(1, np.round(rng.lognormal(3.0, 1.0, R)))
        eff = rng.normal(0.0, 0.5, R)
        y = np.array([np.sum(1.0 + eff[r] + rng.normal(0.0, 1.0, int(n[r]))) for r in range(R)])
        sums = {"y": y, "n": n}
        jk = stats.jackknife_t(sums, ratio, level=0.90)
        hit_j += jk["lo"] <= 1.0 <= jk["hi"]
    cj = hit_j / nsim
    check("ratio of sums with lognormal sizes, R = 13: 90% jackknife-t coverage >= 0.85", cj >= 0.85, f"{cj:.3f}")


# ------------------------------------------------------------------------------------------------ cross-fitting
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


def main(tmp):
    os.makedirs(tmp, exist_ok=True)
    test_jackknife_basics()
    test_crossfit()
    test_coverage()
    print("SELFTEST stats", "FAILED: " + ", ".join(FAILS) if FAILS else "ALL PASSED")
    return 1 if FAILS else 0


if __name__ == "__main__":
    os.environ.setdefault("P11_LOCAL_TEST", "1")
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "."))
