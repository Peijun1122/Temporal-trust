"""Self-test of the confirmatory verdict (xcal/confirm.py, xscripts/xconfirm_run.py; criteria block confirm_v3) on
hand-made xcal and xbase documents (numpy-free). Checks: the exact Kendall tau-b permutation test (perfectly
decreasing values: tau-b -0.907, p = 1 / 25200 for planted frames 0,0,1,1,1,2,2,3,3,3); a document that meets every rule
gives CONFIRMED with E5-E7 passing; one failing core check (an E2 R below 0.5, an E4 fix0 lead of 8 ms, an E3 mAP drop
of 2 points) gives NOT_CONFIRMED; a missing cell gives INSUFFICIENT; the runner writes confirm.json and confirm.md and
refuses unverified inputs without the local flag.
Run: P11_LOCAL_TEST=1 python tests/selftest_confirm.py <new empty tmpdir>
"""
import sys

sys.dont_write_bytecode = True

import ast  # noqa: E402
import copy  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import subprocess  # noqa: E402

import yaml  # noqa: E402

CODE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, CODE)
from xcal import confirm  # noqa: E402

FILES = ("xcal/confirm.py", "xscripts/xconfirm_run.py", "tests/selftest_confirm.py")
with open(os.path.join(CODE, "config", "xcal_criteria.yaml"), encoding="utf-8") as _f:
    CRIT = yaml.safe_load(_f)
BLK = CRIT["confirm_v3"]
FAILS = []


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + ("  ({})".format(info) if (info and not cond) else ""), flush=True)
    if not cond:
        FAILS.append(name)


def iv(est, lo=None, hi=None, n=500):
    lo = est - 0.1 * abs(est) - 0.01 if lo is None else lo
    hi = est + 0.1 * abs(est) + 0.01 if hi is None else hi
    return {"est": est, "lo": lo, "hi": hi, "se": 0.01, "df": 43, "level": 0.95, "R": 44, "n_ok": 44, "status": "ok",
            "n": n}


def good_docs():
    cells, xb = {}, {}
    planted = BLK["planted_frames"]
    mu_all = dict(planted, **BLK["mixed"])
    for c, mu in mu_all.items():
        fixed = c in planted
        k = planted.get(c, 0)
        lead = 1.0 if (fixed and k == 0) else 20.0
        cells[c] = {"lambda_hat_sub": {"k1": iv(0.9), "k2": iv(0.92)},
                    "lambda_lab_det": {"k1": iv(0.95), "k2": iv(0.96)},
                    "lambda_hat": {"iv": {"k1": {"fast": iv(1.0 - 0.3 * k + 0.001 * len(c))}}},
                    "correction": {"mu_frames": float(mu), "R": iv(0.9, 0.8, 1.0), "rms_reduction": iv(0.5, 0.4, 0.6),
                                   "rms_px_before": 4.0, "rms_px_after": 3.9, "bias_pooled_ms_before": 10.0,
                                   "bias_pooled_ms_after": 2.0, "n_rows": 1000},
                    "sync_lag_det_ms": iv(-lead, -lead - 3.0, -lead + 3.0 if lead > 5 else 2.0),
                    "internal_delay": {"available": True, "mu_hat_ms": iv(40.0 * k + 5.0)}}
        ages = {}
        for a in range(5):
            ages[str(a)] = {"states": {"v1": {"mAP": {"after_minus_before": iv(-0.004)}},
                                       "v1_lsw": {"mAP": {"minus_v1": iv(0.01)}}}}
        xb[c] = {"filters": {"default": {"ages": ages}}}
    return {"cells": cells}, {"cells": xb}


def test_compile():
    bad = []
    for rel in FILES:
        raw = open(os.path.join(CODE, rel), "rb").read()
        try:
            ast.parse(raw.decode("utf-8"), feature_version=(3, 8))
        except SyntaxError as e:
            bad.append("{}: {}".format(rel, e))
        if b"\r" in raw:
            bad.append(rel + ": CR")
        long_ = [i + 1 for i, ln in enumerate(raw.decode("utf-8").splitlines()) if len(ln) > 120]
        if long_:
            bad.append("{}: long lines {}".format(rel, long_[:5]))
    check("Python 3.8 grammar, LF only and lines <= 120 characters of the confirm files", not bad, "; ".join(bad))


def test_logic():
    tau, p = confirm.kendall_exact_less([0, 0, 1, 1, 1, 2, 2, 3, 3, 3], [10, 9, 8, 7, 6, 5, 4, 3, 2, 1])
    check("exact Kendall test: perfectly decreasing values give tau-b -37 / sqrt(37 x 45) (8 tied pairs in the "
          "planted frames) and p = 1 / 25200", abs(tau + 37.0 / (37.0 * 45.0) ** 0.5) < 1e-12
          and abs(p - 1.0 / 25200) < 1e-12, (tau, p))
    xc, xb = good_docs()
    r = confirm.evaluate(xc, xb, CRIT)
    check("a document meeting every rule: CONFIRMED, and E5, E6, E7 pass", r["verdict"] == "CONFIRMED"
          and all(r["status"][k] == "pass" for k in ("E5", "E6", "E7")), r["status"])
    bad1 = copy.deepcopy(xc)
    bad1["cells"]["x_cafr_fix1_s0_st1"]["correction"]["R"] = iv(0.4, 0.3, 0.5)
    bad2 = copy.deepcopy(xc)
    bad2["cells"]["x_cafr_fix0_s1_st1"]["sync_lag_det_ms"] = iv(-8.0, -10.0, -6.0)
    xb3 = copy.deepcopy(xb)
    xb3["cells"]["x_cafr_fix3_s0_st1"]["filters"]["default"]["ages"]["4"]["states"]["v1"]["mAP"][
        "after_minus_before"] = iv(-0.02)
    r1, r2, r3 = (confirm.evaluate(bad1, xb, CRIT), confirm.evaluate(bad2, xb, CRIT),
                  confirm.evaluate(xc, xb3, CRIT))
    check("one failing core check gives NOT_CONFIRMED (E2 R 0.4; E4 fix0 lead 8 ms; E3 mAP -2 points)",
          (r1["verdict"], r1["status"]["E2"], r2["verdict"], r2["status"]["E4"], r3["verdict"], r3["status"]["E3"])
          == ("NOT_CONFIRMED", "fail", "NOT_CONFIRMED", "fail", "NOT_CONFIRMED", "fail"),
          (r1["status"], r2["status"], r3["status"]))
    gone = copy.deepcopy(xc)
    del gone["cells"]["x_cafr_fix1_s2_st1"]
    r4 = confirm.evaluate(gone, xb, CRIT)
    check("a missing cell gives INSUFFICIENT", r4["verdict"] == "INSUFFICIENT", r4["status"])
    return xc, xb


def test_cli(tmp, xc, xb):
    os.makedirs(tmp, exist_ok=True)
    pa, pb = os.path.join(tmp, "xcal.json"), os.path.join(tmp, "xbase.json")
    json.dump(xc, open(pa, "w", encoding="utf-8"))
    json.dump(xb, open(pb, "w", encoding="utf-8"))
    env = dict(os.environ, P11_ROOT=os.path.join(tmp, "root"), P11_LOCAL_TEST="1", PYTHONDONTWRITEBYTECODE="1")
    run = os.path.join(CODE, "xscripts", "xconfirm_run.py")
    p1 = subprocess.run([sys.executable, run, "--xcal", pa, "--xbase", pb, "--out", os.path.join(tmp, "o1")], cwd=CODE,
                        env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    p2 = subprocess.run([sys.executable, run, "--xcal", pa, "--xbase", pb, "--out", os.path.join(tmp, "o2"),
                         "--allow-unverified"], cwd=CODE, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    t2 = p2.stdout.decode("utf-8", "replace")
    ok2 = p2.returncode == 0 and sorted(os.listdir(os.path.join(tmp, "o2"))) == ["confirm.json", "confirm.md"]
    check("runner: unverified inputs refused without --allow-unverified; with it confirm.json and confirm.md, verdict "
          "CONFIRMED", p1.returncode == 1 and ok2 and "verdict CONFIRMED" in t2, t2[-400:])


def main(tmp):
    if os.environ.get("P11_LOCAL_TEST") != "1":
        print("[!] set P11_LOCAL_TEST=1")
        return 2
    test_compile()
    xc, xb = test_logic()
    test_cli(tmp, xc, xb)
    print("SELFTEST confirm", "FAILED: " + ", ".join(FAILS) if FAILS else "ALL PASSED", flush=True)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "_confirm_tmp"))
