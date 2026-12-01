"""Self-test of analysis C3 (xcal/c3.py, xscripts/xc3_run.py, hosts/unitr/probe_unitr_lss.py,
hosts/unitr/acceptance_lss.py; 2026-12-01, queue v19) on synthetic shards (built by tests/selftest_c1.py): a "UniTR+LSS"
set whose camera trust is 0.30 for objects with few LiDAR points and 0.05 for many, and a "UniTR" set with a flat camera
trust of 0.01, with the same scene names. Checks: Python 3.8 grammar, LF and lines of at most 120 characters of the C3
files; block c3_unitr_lss names the seven arms for unitr_lss with the match, rows and strata of c2_unitr, endpoints C3-1
to C3-8, and the freeze lists the LSS probe; the LSS probe runs probe_unitr.main with unitr+lss.yaml and the same
options; the LSS acceptance judges against mAP 70.5 and NDS 73.3; paired() pairs scenes by name and recovers the
sparse-minus-dense difference of each model and between them; C3-1 and C3-2 decide the verdict (SUPPORTED with the
shift, NOT_SUPPORTED when UniTR+LSS is flat too); C3-2 to C3-8 are C2-3, C2-1, C2-2, C2-4, C2-5, C2-6 and C2-7; the
metric workers of xc2_run.py run in spawned processes when xc3_run.py loads them (an evaluation that cannot run is
reported per job); the runner writes xc3.json and xc3.md (--skip-metric), by default below explore/results/xc3_<time>,
and refuses a block that is not c3_*, missing UniTR shards and shards whose arms are not the block's.
Run: P11_LOCAL_TEST=1 python tests/selftest_c3.py <new empty tmpdir>   (numpy and PyYAML only)
"""
import sys

sys.dont_write_bytecode = True

import ast  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import subprocess  # noqa: E402

import numpy as np  # noqa: E402
import yaml  # noqa: E402

CODE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, CODE)
sys.path.insert(0, os.path.join(CODE, "tests"))
sys.path.insert(0, os.path.join(CODE, "hosts", "unitr"))
from xcal import c1 as C  # noqa: E402
from xcal import c2 as C2  # noqa: E402
from xcal import c3 as C3  # noqa: E402
from xcal import freeze  # noqa: E402
import acceptance_lss  # noqa: E402
import probe_unitr  # noqa: E402
import probe_unitr_lss  # noqa: E402
import selftest_c1 as T1  # noqa: E402

FILES = ("xcal/c3.py", "xscripts/xc3_run.py", "hosts/unitr/probe_unitr_lss.py", "hosts/unitr/acceptance_lss.py",
         "tests/selftest_c3.py")
_CRIT = yaml.safe_load(open(os.path.join(CODE, "config", "xcal_criteria.yaml"), encoding="utf-8"))
SPEC = _CRIT["c3_unitr_lss"]
ARMS = ["sync", "cam1", "cam2", "cam3", "lidar2", "lidar5", "both3_5"]
FAILS = []

_spec = importlib.util.spec_from_file_location("xc3_run_under_test", os.path.join(CODE, "xscripts", "xc3_run.py"))
X3 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(X3)


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + ("  ({})".format(info) if (info and not cond) else ""), flush=True)
    if not cond:
        FAILS.append(name)


def trust_lss(arm, npts):
    if arm.startswith("cam"):
        return 0.30 if npts < 10 else 0.05
    return {"lidar2": 0.9, "lidar5": 0.9, "both3_5": 1.0}.get(arm, 0.0)


def trust_flat(arm, npts):
    if arm.startswith("cam"):
        return 0.01
    return {"lidar2": 0.97, "lidar5": 0.97, "both3_5": 0.98}.get(arm, 0.0)


def test_units(tmp):
    bad = []
    for rel in FILES:
        raw = open(os.path.join(CODE, rel), "rb").read()
        try:
            ast.parse(raw.decode("utf-8"), feature_version=(3, 8))
        except SyntaxError as e:
            bad.append("{}: {}".format(rel, e))
        if b"\r" in raw or any(len(x) > 120 for x in raw.decode("utf-8").splitlines()):
            bad.append(rel + ": CR or a line over 120 characters")
    check("Python 3.8 grammar, LF only and lines <= 120 characters of the C3 files", not bad, bad)
    v = _CRIT["c2_unitr"]
    check("block c3_unitr_lss: seven arms for unitr_lss, match, rows and strata of c2_unitr, endpoints C3-1 to C3-8; "
          "the freeze lists the LSS probe",
          SPEC["arms"] == {"unitr_lss": ARMS} and all(SPEC[k] == v[k] for k in ("match", "rows", "strata"))
          and sorted(SPEC["endpoints"]) == ["C3-{}".format(i) for i in range(1, 9)]
          and "hosts/unitr/probe_unitr_lss.py" in freeze.FROZEN_FIXED, SPEC.get("arms"))
    seen, keep = {}, (probe_unitr.main, probe_unitr.CONFIG)

    def stub(argv=None):
        seen.update(config=probe_unitr.CONFIG, argv=argv)
        return 0

    probe_unitr.main = stub
    try:
        rc = probe_unitr_lss.main(["--ckpt", "x.pth", "--part", "1/2"])
    finally:
        probe_unitr.main, probe_unitr.CONFIG = keep
    check("LSS probe: probe_unitr.main with cfgs/nuscenes_models/unitr+lss.yaml and the options as given",
          rc == 0 and seen == {"config": "cfgs/nuscenes_models/unitr+lss.yaml", "argv": ["--ckpt", "x.pth", "--part",
                                                                                     "1/2"]}, seen)
    path = os.path.join(tmp, "metrics_summary.json")
    rows = []
    for m, n in ((0.7045, 0.7312), (0.6930, 0.7300)):
        json.dump({"mean_ap": m, "nd_score": n, "tp_errors": {}}, open(path, "w"))
        out = os.path.join(tmp, "acceptance_lss.json")
        rc = acceptance_lss.main(["--out", out, path])
        rows.append((rc, json.load(open(out))))
    ok = (rows[0][0] == 0 and rows[0][1]["passed"] and rows[0][1]["mAP"]["published"] == 70.5
          and rows[0][1]["NDS"]["published"] == 73.3 and rows[1][0] == 1 and not rows[1][1]["mAP"]["ok"])
    check("LSS acceptance: mAP 70.5 and NDS 73.3 within 1 point (70.45 / 73.12 pass, 69.30 fails)", ok, rows)


def test_paired():
    lss = T1.synth(21, ARMS, trust_lss)
    base = T1.synth(22, ARMS, trust_flat)
    res = C.model_result(lss, SPEC, ARMS, 0.95)
    pair = C3.paired(lss, base, SPEC, 0.95)
    smd = pair["cam3_sparse_minus_dense"]
    check("paired: UniTR+LSS's cam3 sparse-minus-dense near 0.25, UniTR's near 0, their difference above 0",
          0.15 < smd["lss"]["est"] < 0.35 and abs(smd["base"]["est"]) < 0.05 and smd["diff"]["lo"] > 0
          and pair["scenes"] == 8, smd)
    check("paired: camera trust of UniTR+LSS above UniTR's on cam1 to cam3 (difference intervals above 0)",
          all(pair[a]["diff"]["lo"] > 0 and abs(pair[a]["base"]["est"] - 0.01) < 0.02 for a in C3.CAMS),
          dict((a, pair[a]["diff"]) for a in C3.CAMS))
    ep = C3.endpoints_c3(res, {}, SPEC, pair)
    c2 = C2.endpoints_c2(res, {}, SPEC)["endpoints"]
    same = all(json.dumps(ep["endpoints"][new], sort_keys=True, default=str) ==
               json.dumps(c2[old], sort_keys=True, default=str) for old, new in C3.FROM_C2)
    check("endpoints: C3-1 and C3-2 pass and decide the verdict (SUPPORTED); C3-2 to C3-8 are C2-3, C2-1, C2-2, "
          "C2-4, C2-5, C2-6 and C2-7",
          ep["verdict"] == "SUPPORTED" and ep["endpoints"]["C3-1"]["passed"] and ep["endpoints"]["C3-2"]["passed"]
          and same and sorted(ep["endpoints"]) == ["C3-{}".format(i) for i in range(1, 9)]
          and not ep["endpoints"]["C3-7"]["passed"], json.dumps(ep, default=str)[:800])
    flat = T1.synth(23, ARMS, trust_flat)
    ep0 = C3.endpoints_c3(C.model_result(flat, SPEC, ARMS, 0.95), {}, SPEC, C3.paired(flat, base, SPEC, 0.95))
    check("endpoints: a UniTR+LSS as flat as UniTR fails C3-1 and C3-2 (NOT_SUPPORTED)",
          ep0["verdict"] == "NOT_SUPPORTED" and not ep0["endpoints"]["C3-1"]["passed"]
          and not ep0["endpoints"]["C3-2"]["passed"], json.dumps(ep0["endpoints"]["C3-1"], default=str)[:400])
    fewer = [sc for sc in base if sc["scene"] != "scene03"]
    check("paired: scenes paired by name (one UniTR scene missing: 7 pairs)",
          C3.paired(lss, fewer, SPEC, 0.95)["scenes"] == 7)


def test_metric_workers(tmp):
    jobs = {"unitr_lss|sync|before": ([np.zeros((1, 9), np.float32)], [np.ones(1, np.float32)],
                                      [np.zeros(1, np.int16)], 0)}
    out = os.path.join(tmp, "metric_out")
    os.makedirs(out)
    try:
        metrics, failed = X3.X2.run_metrics(jobs, ["tok0"], out, os.path.join(tmp, "no_nuscenes"), "", 1)
        ok, info = metrics == {} and list(failed) == ["unitr_lss|sync|before"] and "Error" in failed[
            "unitr_lss|sync|before"], failed
    except Exception as e:  # noqa: BLE001
        ok, info = False, "{}: {}".format(type(e).__name__, e)
    check("metric workers of xc2_run.py run in spawned processes under xc3_run.py; an evaluation that cannot run is "
          "reported per job", ok, info)


def run_cli(args, env):
    p = subprocess.run([sys.executable, os.path.join(CODE, "xscripts", "xc3_run.py")] + args, cwd=CODE, env=env,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return p.returncode, p.stdout.decode("utf-8", "replace")


def test_cli(tmp):
    lss, base = os.path.join(tmp, "lss"), os.path.join(tmp, "unitr")
    T1.write_shards(T1.synth(31, ARMS, trust_lss), lss)
    T1.write_shards(T1.synth(32, ARMS, trust_flat), base)
    acc = os.path.join(tmp, "acceptance_v19.json")
    json.dump({"mAP": {"measured": 70.6, "published": 70.5}, "NDS": {"measured": 73.2, "published": 73.3},
               "passed": True}, open(acc, "w"))
    env = dict(os.environ, P11_LOCAL_TEST="1", PYTHONDONTWRITEBYTECODE="1", P11_ROOT=os.path.join(tmp, "root"))
    out = os.path.join(tmp, "out")
    rc, txt = run_cli(["--shards", lss, "--base", base, "--no-registration-check", "--skip-metric", "--out", out,
                       "--acceptance", acc], env)
    ok = rc == 0 and os.path.isdir(out) and sorted(os.listdir(out)) == ["xc3.json", "xc3.md"]
    d = json.load(open(os.path.join(out, "xc3.json"), encoding="utf-8")) if ok else {}
    md = open(os.path.join(out, "xc3.md"), encoding="utf-8").read() if ok else ""
    r = d.get("result") or {}
    check("runner: xc3.json (schema xc3.v1, block c3_unitr_lss) with UniTR+LSS's arms, the paired comparison, C3-1 "
          "to C3-8 and verdict SUPPORTED",
          ok and d.get("schema") == "xc3.v1" and d.get("block") == "c3_unitr_lss"
          and sorted((r.get("models") or {}).get("unitr_lss") or {}) == sorted(ARMS[1:])
          and (r.get("paired") or {}).get("scenes") == 8 and r.get("verdict") == "SUPPORTED"
          and sorted(r.get("endpoints") or {}) == ["C3-{}".format(i) for i in range(1, 9)], txt[-800:])
    check("runner: the report has the verdict, the paired table, UniTR+LSS's arm and speed tables and the acceptance",
          "Verdict (C3-1 and C3-2): **SUPPORTED**" in md and "## UniTR+LSS against UniTR" in md
          and "| cam3: 1 to 9 LiDAR points minus 200 or more |" in md and "## UniTR+LSS (" in md
          and "### UniTR+LSS by speed" in md and "| lidar5 | >12 |" in md and "mAP 70.6 and NDS 73.2" in md
          and "## unitr (" not in md, md[:900])
    res_dir = os.path.join(tmp, "root", "explore", "results")
    rc, txt = run_cli(["--shards", lss, "--base", base, "--no-registration-check", "--skip-metric"], env)
    got = sorted(x for x in (os.listdir(res_dir) if os.path.isdir(res_dir) else []) if x.startswith("xc3_"))
    check("runner without --out writes explore/results/xc3_<time>",
          rc == 0 and len(got) == 1 and sorted(os.listdir(os.path.join(res_dir, got[0]))) == ["xc3.json", "xc3.md"],
          txt[-600:])
    bad = [(["--block", "c2_unitr"], "out_block"), (["--base", os.path.join(tmp, "nothing")], "out_base")]
    few = os.path.join(tmp, "few_arms")
    T1.write_shards(T1.synth(33, ["sync", "cam1", "lidar2"], trust_lss), few)
    rcs = []
    for extra, name in bad:
        args = ["--shards", lss, "--base", base] + extra
        rc, txt = run_cli(args + ["--no-registration-check", "--skip-metric", "--out", os.path.join(tmp, name)], env)
        rcs.append((rc, os.path.exists(os.path.join(tmp, name))))
    rc, txt = run_cli(["--shards", few, "--base", base, "--no-registration-check", "--skip-metric", "--out",
                       os.path.join(tmp, "out_few")], env)
    rcs.append((rc, os.path.exists(os.path.join(tmp, "out_few"))))
    check("runner refuses a block that is not c3_*, missing UniTR shards and shards whose arms are not the block's "
          "(exit code 2, nothing written)", rcs == [(2, False)] * 3, rcs)


def main(tmp):
    if os.environ.get("P11_LOCAL_TEST") != "1":
        print("[!] set P11_LOCAL_TEST=1")
        return 2
    os.makedirs(tmp, exist_ok=True)
    test_units(tmp)
    test_paired()
    test_metric_workers(tmp)
    test_cli(tmp)
    print("SELFTEST c3", "FAILED: " + ", ".join(FAILS) if FAILS else "ALL PASSED", flush=True)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "_c3_tmp"))
