"""Self-test of the frame-trust law (xcal/law.py, xscripts/xlaw_run.py; criteria block law_v1) on synthetic shards.
Checks: E[L^2] of fixed and mixed schedules; the M1 and M2 predictions of a one-bin histogram equal the formula;
fit_sigma recovers the sigma that generated synthetic trusts; row_hist pooled over recordings gives exactly the
label-free lambda_hat (k = 1, fast) of aprec.lam_sums_shard; the runner writes xlaw.json and xlaw.md.
Run: P11_LOCAL_TEST=1 python tests/selftest_law.py <new empty tmpdir>   (numpy and PyYAML only)
"""
import sys

sys.dont_write_bytecode = True

import ast  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import subprocess  # noqa: E402

import numpy as np  # noqa: E402
import yaml  # noqa: E402

CODE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, CODE)
from tests import xcal_synth  # noqa: E402
from xcal import aprec, law  # noqa: E402

FILES = ("xcal/law.py", "xscripts/xlaw_run.py", "tests/selftest_law.py")
with open(os.path.join(CODE, "config", "xcal_criteria.yaml"), encoding="utf-8") as _f:
    CRIT = yaml.safe_load(_f)
PARAMS = aprec.settings(CRIT, "pku")["params"]
SCENE = dict(xcal_synth.HIGH_TRUST, rho_range=(0.15, 0.25), noise_px=0.2, stride=1, mode="persistent",
             arms=("sync", "lag"), hw=(390, 520), T=100, n_obj=6)
FAILS = []


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + ("  ({})".format(info) if (info and not cond) else ""), flush=True)
    if not cond:
        FAILS.append(name)


def test_units():
    bad = []
    for rel in FILES:
        raw = open(os.path.join(CODE, rel), "rb").read()
        try:
            ast.parse(raw.decode("utf-8"), feature_version=(3, 8))
        except SyntaxError as e:
            bad.append("{}: {}".format(rel, e))
        if b"\r" in raw or any(len(x) > 120 for x in raw.decode("utf-8").splitlines()):
            bad.append(rel + ": CR or a line over 120 characters")
    check("Python 3.8 grammar, LF only and lines <= 120 characters of the law files", not bad, bad)
    check("E[L^2]: fixed age 2 gives 4; the registered mixture gives 3.75",
          law.el2([2], [1.0]) == 4.0 and abs(law.el2([0, 1, 2, 3, 4], [0.5] + [0.125] * 4) - 3.75) < 1e-12)
    n = len(law.R_EDGES)
    h = {"w": np.zeros(n), "num": np.zeros(n), "n": np.zeros(n)}
    i = int(np.searchsorted(law.R_EDGES, 0.3, side="right") - 1)
    h["w"][i] = 5.0
    r = law.r_centres()[i]
    p2, p1 = law.predict(h, 1.0, 0.2, "M2"), law.predict(h, 1.0, 0.2, "M1")
    want = 1.0 / (1.0 + r ** 2 / 0.04)
    check("one-bin histogram: M2 and M1 both equal 1 / (1 + E[L^2] r^2 / sigma^2)",
          abs(p2 - want) < 1e-12 and abs(p1 - want) < 1e-12, (p2, p1, want))
    cells = []
    for e2 in (0.0, 1.0, 3.75, 4.0, 9.0):
        cells.append((h, e2, law.predict(h, e2, 0.15, "M2")))
    s, rmse = law.fit_sigma(cells, "M2")
    check("fit_sigma recovers sigma 0.15 from trusts the model generated (grid resolution 1.2 percent)",
          abs(s - 0.15) / 0.15 < 0.012 and rmse < 1e-3, (s, rmse))


def test_rows():
    shards = xcal_synth.synth_cell("xlaw_a", 3, 11, mu=0.0, **SCENE)
    hs, num, den = [], 0.0, 0.0
    for sh in shards:
        hs.append(law.row_hist(sh, PARAMS, 1))
        v = aprec.lam_sums_shard(sh, PARAMS)["lam_sums"]["k1|fast"]
        num, den = num + v[0], den + v[1]
    got = law.observed(law.pool(hs))
    check("row_hist pooled over recordings gives exactly the label-free lambda_hat (k = 1, fast) of lam_sums_shard",
          abs(got - num / den) < 1e-9, (got, num / den))
    return shards


def test_cli(tmp, shards):
    root = os.path.join(tmp, "root")
    dumps = os.path.join(root, "explore", "dumps")
    xcal_synth.write_shards(shards, dumps, "xlaw_a")
    low = xcal_synth.synth_cell("xlaw_b", 3, 12, mu=0.0, **dict(SCENE, lam=0.3))
    xcal_synth.write_shards(low, dumps, "xlaw_b")
    an = dict((c, dict(dumps="explore/dumps", dataset="pku", host="synth")) for c in ("xlaw_a", "xlaw_b"))
    cfg = dict(schema="xcal.explore.v1", roots=dict(dumps="explore/dumps", results="explore/results",
                                                    registration="explore/registration"), analysis_cells=an)
    exp = os.path.join(tmp, "explore_test.yaml")
    yaml.safe_dump(cfg, open(exp, "w", encoding="utf-8", newline="\n"))
    crit = json.loads(json.dumps(CRIT))
    crit["law_v1"] = {"k": 1, "schedules": {"xlaw_a": [[0], [1.0]], "xlaw_b": [[1], [1.0]]},
                      "fit_cells": ["xlaw_a", "xlaw_b"], "groups": {"xlaw_a": "a", "xlaw_b": "b"}}
    cp = os.path.join(tmp, "criteria_test.yaml")
    yaml.safe_dump(crit, open(cp, "w", encoding="utf-8", newline="\n"), sort_keys=False)
    env = dict(os.environ, P11_ROOT=root, P11_LOCAL_TEST="1", PYTHONDONTWRITEBYTECODE="1")
    out = os.path.join(tmp, "out")
    p = subprocess.run([sys.executable, os.path.join(CODE, "xscripts", "xlaw_run.py"), "--explore-config", exp,
                        "--criteria", cp, "--no-registration-check", "--workers", "2", "--out", out], cwd=CODE, env=env,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    txt = p.stdout.decode("utf-8", "replace")
    ok = p.returncode == 0 and sorted(os.listdir(out)) == ["xlaw.json", "xlaw.md"]
    d = json.load(open(os.path.join(out, "xlaw.json"), encoding="utf-8")) if ok else {}
    cells = (d.get("result") or {}).get("cells") or {}
    check("runner: xlaw.json and xlaw.md written; both cells with lambda_hat, a fitted sigma and leave-one-out "
          "predictions", ok and sorted(cells) == ["xlaw_a", "xlaw_b"] and cells["xlaw_a"]["lambda_hat"] > 0.8
          and cells["xlaw_b"]["lambda_hat"] < 0.5 and d["result"]["models"]["M2"]["sigma"] is not None,
          txt[-500:])


def main(tmp):
    if os.environ.get("P11_LOCAL_TEST") != "1":
        print("[!] set P11_LOCAL_TEST=1")
        return 2
    os.makedirs(tmp, exist_ok=True)
    test_units()
    shards = test_rows()
    test_cli(tmp, shards)
    print("SELFTEST law", "FAILED: " + ", ".join(FAILS) if FAILS else "ALL PASSED", flush=True)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "_law_tmp"))
