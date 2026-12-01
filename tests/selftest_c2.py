"""Self-test of analysis C2 (xcal/c2.py, xscripts/xc2_run.py; 2026-12-01, queue v18b) on synthetic shards with known
trust (built by tests/selftest_c1.py). Checks: Python 3.8 grammar, LF and lines of at most 120 characters of the C2
files; block c2_unitr names the seven arms of hosts/unitr/make_variants_unitr.py for unitr with the match, rows and
strata of c1_v2; the probe's classes are those of xcal/c1.py and the freeze lists both UniTR host scripts; C2-1 to C2-4,
C2-6 and C2-7 are C1-1 to C1-4, C1-6 and C1-7; C2-5 holds when the cam3 and lidar5 label trusts add up to one within
0.10 and enters the verdict, C2-6 and C2-7 do not; UniTR's det_annos carry 1-based labels, class names and tokens; the
devkit summary is shortened to mAP, NDS and the errors; the runner writes xc2.json and xc2.md (--skip-metric), by
default below explore/results/xc2_<time>, and refuses a block that is not c2_* and shards whose arms are not the
block's.
Run: P11_LOCAL_TEST=1 python tests/selftest_c2.py <new empty tmpdir>   (numpy and PyYAML only)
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
from xcal import freeze  # noqa: E402
import make_variants_unitr  # noqa: E402
import probe_unitr  # noqa: E402
import selftest_c1 as T1  # noqa: E402

FILES = ("xcal/c2.py", "xscripts/xc2_run.py", "tests/selftest_c2.py")
_CRIT = yaml.safe_load(open(os.path.join(CODE, "config", "xcal_criteria.yaml"), encoding="utf-8"))
SPEC = _CRIT["c2_unitr"]
ARMS = ["sync", "cam1", "cam2", "cam3", "lidar2", "lidar5", "both3_5"]
FAILS = []

_spec = importlib.util.spec_from_file_location("xc2_run_under_test", os.path.join(CODE, "xscripts", "xc2_run.py"))
X2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(X2)


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + ("  ({})".format(info) if (info and not cond) else ""), flush=True)
    if not cond:
        FAILS.append(name)


def trust(lidar=0.9, both=1.0):
    def f(arm, npts):
        if arm.startswith("cam"):
            return 0.30 if npts < 10 else 0.05
        return {"lidar2": lidar, "lidar5": lidar, "both3_5": both}.get(arm, 0.0)
    return f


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
    check("Python 3.8 grammar, LF only and lines <= 120 characters of the C2 files", not bad, bad)
    v2 = _CRIT["c1_v2"]
    check("block c2_unitr: the seven arms of make_variants_unitr.py for unitr, match, rows and strata of c1_v2, "
          "endpoints C2-1 to C2-7",
          SPEC["arms"] == {"unitr": ARMS} and make_variants_unitr.ARMS.split(",") == ARMS
          and all(SPEC[k] == v2[k] for k in ("match", "rows", "strata"))
          and sorted(SPEC["endpoints"]) == ["C2-{}".format(i) for i in range(1, 8)], SPEC.get("arms"))
    check("the probe's classes are those of xcal/c1.py; the freeze lists both UniTR host scripts",
          probe_unitr.CLASSES == C.CLASSES and {"hosts/unitr/make_variants_unitr.py", "hosts/unitr/probe_unitr.py"}
          <= set(freeze.FROZEN_FIXED))
    res = C.model_result(T1.synth(11, ARMS, trust()), SPEC, ARMS, 0.95)
    metrics = {"lidar2|before": {"NDS": 0.60}, "lidar2|lam": {"NDS": 0.62}, "lidar5|before": {"NDS": 0.55},
               "lidar5|lam": {"NDS": 0.60}}
    ep = C2.endpoints_c2(res, metrics, SPEC)
    base = C.endpoints(res, {}, {"fusion": metrics}, SPEC)["endpoints"]
    same = all(json.dumps(ep["endpoints"][new], sort_keys=True, default=str) ==
               json.dumps(base[old], sort_keys=True, default=str) for old, new in C2.FROM_C1)
    check("C2-1 to C2-4, C2-6 and C2-7 are C1-1 to C1-4, C1-6 and C1-7 on UniTR's result",
          same and sorted(ep["endpoints"]) == ["C2-{}".format(i) for i in range(1, 8)], sorted(ep["endpoints"]))
    e5 = ep["endpoints"]["C2-5"]
    check("C2-5: camera (cam3) and LiDAR (lidar5) label trust add up to one within 0.10; verdict SUPPORTED",
          e5["passed"] and abs(e5["cam3_plus_lidar5"] - 1.0) <= 0.10 and abs(e5["cam3"] + e5["lidar5"] -
                                                                           e5["cam3_plus_lidar5"]) < 1e-12
          and np.isfinite(e5["cam3_plus_lidar5_label_free"]) and ep["verdict"] == "SUPPORTED"
          and all(ep["endpoints"][k]["passed"] for k in C2.CORE), json.dumps(ep, default=str)[:900])
    no_metric = C2.endpoints_c2(res, {}, SPEC)
    check("C2-6 needs NDS and stays out of the verdict (no metrics: C2-6 fails, verdict SUPPORTED)",
          not no_metric["endpoints"]["C2-6"]["passed"] and no_metric["verdict"] == "SUPPORTED")
    low = C.model_result(T1.synth(12, ARMS, trust(lidar=0.75, both=0.85)), SPEC, ARMS, 0.95)
    epl = C2.endpoints_c2(low, metrics, SPEC)
    failing = [k for k in C2.CORE if not epl["endpoints"][k]["passed"]]
    check("C2-5 enters the verdict: LiDAR trust 0.75 keeps C2-1 to C2-4 but the shares add up to about 0.86 "
          "(NOT_SUPPORTED)", failing == ["C2-5"] and epl["verdict"] == "NOT_SUPPORTED",
          (failing, epl["endpoints"]["C2-5"]))


def test_helpers():
    off = np.array([0, 3, 3, 5])
    boxes = np.arange(45, dtype=np.float32).reshape(5, 9)
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5], np.float32)
    labels = np.array([0, 8, -1, 9, 10], np.int16)
    an = X2.det_annos(off, boxes, scores, labels, ["a", "b", "c"])
    ok = (len(an) == 3 and an[0]["name"].tolist() == ["car", "pedestrian"] and an[0]["pred_labels"].tolist() == [1, 9]
          and np.array_equal(an[0]["boxes_lidar"], boxes[:2]) and np.allclose(an[0]["score"], [0.9, 0.8])
          and an[1]["boxes_lidar"].shape == (0, 9) and an[1]["metadata"] == {"token": "b"}
          and an[2]["name"].tolist() == ["traffic_cone"] and an[2]["pred_labels"].tolist() == [10]
          and np.array_equal(an[2]["boxes_lidar"], boxes[3:4]))
    check("det_annos: per keyframe the boxes, scores, 1-based labels, class names and token; unknown labels dropped",
          ok, an)
    s = {"mean_ap": 0.70, "nd_score": 0.73, "mean_dist_aps": {"car": 0.87, "pedestrian": 0.85},
         "tp_errors": {"trans_err": 0.30, "scale_err": 0.25, "orient_err": 0.30, "vel_err": 0.25, "attr_err": 0.18}}
    short = X2.summary_short(s)
    check("summary: mAP, NDS, mATE to mAAE and the per-class AP of the devkit summary",
          short == {"mAP": 0.70, "NDS": 0.73, "mATE": 0.30, "mASE": 0.25, "mAOE": 0.30, "mAVE": 0.25, "mAAE": 0.18,
                    "car_AP": 0.87, "pedestrian_AP": 0.85}, short)
    tok = X2.tokens_by_index([{"tokens": np.array(["x", "y"]), "sample_idx": np.array([0, 2])}], 3)
    check("tokens by val index from the shards (None where no shard holds the keyframe)", tok == ["x", None, "y"], tok)


def run_cli(args, env):
    p = subprocess.run([sys.executable, os.path.join(CODE, "xscripts", "xc2_run.py")] + args, cwd=CODE, env=env,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return p.returncode, p.stdout.decode("utf-8", "replace")


def test_cli(tmp):
    shards = os.path.join(tmp, "unitr")
    T1.write_shards(T1.synth(13, ARMS, trust()), shards)
    acc = os.path.join(tmp, "acceptance.json")
    json.dump({"mAP": {"measured": 70.2, "published": 70.1}, "NDS": {"measured": 73.1, "published": 73.0},
               "passed": True}, open(acc, "w"))
    env = dict(os.environ, P11_LOCAL_TEST="1", PYTHONDONTWRITEBYTECODE="1", P11_ROOT=os.path.join(tmp, "root"))
    out = os.path.join(tmp, "out")
    rc, txt = run_cli(["--shards", shards, "--no-registration-check", "--skip-metric", "--out", out, "--acceptance",
                       acc], env)
    ok = rc == 0 and os.path.isdir(out) and sorted(os.listdir(out)) == ["xc2.json", "xc2.md"]
    d = json.load(open(os.path.join(out, "xc2.json"), encoding="utf-8")) if ok else {}
    md = open(os.path.join(out, "xc2.md"), encoding="utf-8").read() if ok else ""
    r = d.get("result") or {}
    models = r.get("models") or {}
    check("runner: xc2.json (schema xc2.v1, block c2_unitr) and xc2.md with UniTR's six stale arms, C2-1 to C2-7 "
          "and a verdict",
          ok and d.get("schema") == "xc2.v1" and d.get("block") == "c2_unitr" and sorted(models) == ["unitr"]
          and sorted(models["unitr"]) == sorted(ARMS[1:]) and sorted(r["endpoints"]) == ["C2-{}".format(i) for i in
                                                                                       range(1, 8)]
          and r["verdict"] in ("SUPPORTED", "NOT_SUPPORTED") and len(models["unitr"]["lidar5"]["lambda_lab_by_speed"])
          == 4, txt[-800:])
    check("runner: the report has the arm table, the speed bins and the acceptance of the synchronous setting",
          "## unitr" in md and "### unitr by speed" in md and "| lidar5 | >12 |" in md and "mAP 70.2 and NDS 73.1" in md
          and (d.get("acceptance") or {}).get("passed") is True, md[:600])
    res_dir = os.path.join(tmp, "root", "explore", "results")
    rc, txt = run_cli(["--shards", shards, "--no-registration-check", "--skip-metric"], env)
    got = sorted(x for x in (os.listdir(res_dir) if os.path.isdir(res_dir) else []) if x.startswith("xc2_"))
    check("runner without --out writes explore/results/xc2_<time>",
          rc == 0 and len(got) == 1 and sorted(os.listdir(os.path.join(res_dir, got[0]))) == ["xc2.json", "xc2.md"],
          txt[-600:])
    rc, txt = run_cli(["--shards", shards, "--block", "c1_v2", "--no-registration-check", "--skip-metric", "--out",
                       os.path.join(tmp, "out_bad")], env)
    check("runner refuses a block that is not c2_* (exit code 2, nothing written)",
          rc == 2 and not os.path.exists(os.path.join(tmp, "out_bad")), txt[-400:])
    few = os.path.join(tmp, "few_arms")
    T1.write_shards(T1.synth(14, ["sync", "cam1", "lidar2"], trust()), few)
    rc, txt = run_cli(["--shards", few, "--no-registration-check", "--skip-metric", "--out",
                       os.path.join(tmp, "out_few")], env)
    check("runner refuses shards whose arms are not the block's (exit code 2, nothing written)",
          rc == 2 and not os.path.exists(os.path.join(tmp, "out_few")), txt[-400:])
    rc, txt = run_cli(["--shards", shards, "--no-registration-check", "--out", os.path.join(tmp, "out_x")],
                      dict(env, P11_LOCAL_TEST="0"))
    check("runner refuses --no-registration-check without P11_LOCAL_TEST=1", rc == 2, txt[-300:])


def main(tmp):
    if os.environ.get("P11_LOCAL_TEST") != "1":
        print("[!] set P11_LOCAL_TEST=1")
        return 2
    os.makedirs(tmp, exist_ok=True)
    test_units()
    test_helpers()
    test_cli(tmp)
    print("SELFTEST c2", "FAILED: " + ", ".join(FAILS) if FAILS else "ALL PASSED", flush=True)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "_c2_tmp"))
