"""Self-test of analysis C1 (xcal/c1.py, xscripts/xc1_run.py) on synthetic BEVFusion shards with known trust.
Scenes with a moving ego; objects with constant velocities; the sync boxes are the labels plus noise and each arm moves
them by lambda_true (-v age) (camera trust 0.30 for objects with few LiDAR points and 0.05 for many, LiDAR trust 0.90,
both together 1.0). Checks: lambda_lab and the label-free lambda_hat recover the trusts; camera trust is higher where
LiDAR is sparse; the lambda_hat correction removes most of the LiDAR-stale centre error while forecasting with trust 1
worsens the camera-stale one; the endpoints run; the runner writes xc1.json and xc1.md (--skip-metric). Blocks: c1_v1
keeps its keys (no speed bins); c1_v2 equals c1_v1 with the displacement-aware arm radius and adds speed bins that
recover the trust per bin; the runners take --block (xc1_v2_<time>, xc1_sens_v2_<time>) and refuse a wrong block.
Run: P11_LOCAL_TEST=1 python tests/selftest_c1.py <new empty tmpdir>   (numpy and PyYAML only)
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
from xcal import c1 as C  # noqa: E402

FILES = ("xcal/c1.py", "xscripts/xc1_run.py", "xscripts/xc1_sens_run.py", "tests/selftest_c1.py",
         "hosts/bevfusion/make_variants.py", "hosts/bevfusion/probe_bevfusion.py")
_CRIT = yaml.safe_load(open(os.path.join(CODE, "config", "xcal_criteria.yaml"), encoding="utf-8"))
SPEC, SPEC2 = _CRIT["c1_v1"], _CRIT["c1_v2"]
CRIT_SENS, CRIT_SENS2 = _CRIT["c1_sens_v1"], _CRIT["c1_sens_v2"]
FAILS = []


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + ("  ({})".format(info) if (info and not cond) else ""), flush=True)
    if not cond:
        FAILS.append(name)


def synth(seed, arms, trust, n_scenes=8, n_kf=10, n_obj=14):
    """Scenes in the shard format of probe_bevfusion.py. trust(arm, npts) -> lambda_true."""
    rng = np.random.RandomState(seed)
    ages = {"sync": (0.0, 0.0), "cam1": (0.083, 0.0), "cam2": (0.167, 0.0), "cam3": (0.25, 0.0), "lidar2": (0.0, 0.1),
            "lidar5": (0.0, 0.25), "both3_5": (0.25, 0.25)}
    scenes = []
    for s in range(n_scenes):
        pos = rng.uniform(-30, 30, (n_obj, 2))
        theta = rng.uniform(0, 2 * np.pi, n_obj)
        vel = rng.uniform(2, 12, (n_obj, 1)) * np.stack([np.cos(theta), np.sin(theta)], 1)
        lab = np.where(rng.rand(n_obj) < 0.7, 0, 8)
        npts = rng.choice([5, 30, 100, 300], n_obj)
        d = dict(tokens=[], sample_idx=[], timestamp=[], lidar2global=[], ages=[], pred_boxes=[], pred_scores=[],
                 pred_labels=[], pred_kf=[], pred_arm=[], gt_boxes=[], gt_labels=[], gt_npts=[], gt_kf=[])
        for k in range(n_kf):
            t = 0.5 * k
            ego = np.array([6.0 * t, 1.0 * t])
            l2g = np.eye(4)
            l2g[:2, 3] = ego
            g_xy = pos + vel * t - ego
            d["tokens"].append("s{}k{}".format(s, k))
            d["sample_idx"].append(s * n_kf + k)
            d["timestamp"].append(1000.0 * s + t)
            d["lidar2global"].append(l2g)
            d["ages"].append([ages[a] for a in arms])
            gb = np.zeros((n_obj, 9))
            gb[:, :2], gb[:, 3:6], gb[:, 7:9] = g_xy, (4.5, 1.9, 1.6), vel
            d["gt_boxes"].append(gb)
            d["gt_labels"].append(lab)
            d["gt_npts"].append(npts)
            d["gt_kf"].append(np.full(n_obj, k))
            sync_xy = g_xy + rng.normal(0, 0.05, g_xy.shape)
            for ai, arm in enumerate(arms):
                age = C.arm_age(arm, ages[arm])
                lam = np.array([trust(arm, n) for n in npts])
                xy = sync_xy + (lam[:, None] * (-vel * age) if arm != "sync" else 0) + rng.normal(0, 0.03, g_xy.shape)
                pb = np.zeros((n_obj + 3, 9))
                pb[:n_obj, :2], pb[:n_obj, 3:6] = xy, (4.5, 1.9, 1.6)
                pb[:n_obj, 7:9] = vel + rng.normal(0, 0.3, vel.shape)
                pb[n_obj:, :2] = rng.uniform(-50, 50, (3, 2))
                d["pred_boxes"].append(pb)
                d["pred_scores"].append(np.r_[np.full(n_obj, 0.9), np.full(3, 0.1)])
                d["pred_labels"].append(np.r_[lab, [0, 8, 0]])
                d["pred_kf"].append(np.full(n_obj + 3, k))
                d["pred_arm"].append(np.full(n_obj + 3, ai))
        sc = dict(scene="scene{:02d}".format(s), arms=list(arms), ckpt="synthetic.pth")
        for key in ("tokens", "sample_idx", "timestamp", "lidar2global", "ages"):
            sc[key] = np.array(d[key])
        for key in ("pred_boxes", "pred_scores", "pred_labels", "pred_kf", "pred_arm", "gt_boxes", "gt_labels",
                    "gt_npts", "gt_kf"):
            sc[key] = np.concatenate(d[key])
        sc["ages"] = sc["ages"].astype(np.float32)
        scenes.append(sc)
    return scenes


def trust_fusion(arm, npts):
    if arm.startswith("cam"):
        return 0.30 if npts < 10 else 0.05
    return {"lidar2": 0.9, "lidar5": 0.9, "both3_5": 1.0}.get(arm, 0.0)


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
    check("Python 3.8 grammar, LF only and lines <= 120 characters of the C1 files", not bad, bad)
    arms = ["sync", "cam1", "cam2", "cam3", "lidar2", "lidar5", "both3_5"]
    fus = C.model_result(synth(1, arms, trust_fusion), SPEC, arms, 0.95)
    lam = dict((a, fus[a]["lambda_lab"]["est"]) for a in arms[1:])
    hat = dict((a, fus[a]["lambda_hat"]["est"]) for a in arms[1:])
    check("lambda_lab recovers the LiDAR and joint trusts (0.90, 1.00 within 0.05)",
          abs(lam["lidar5"] - 0.9) < 0.05 and abs(lam["both3_5"] - 1.0) < 0.05, lam)
    check("camera trust lies between its sparse and dense values (0.05 to 0.30)", 0.05 < lam["cam3"] < 0.30, lam)
    check("label-free lambda_hat agrees with lambda_lab within 0.06 on every arm",
          all(abs(hat[a] - lam[a]) < 0.06 for a in hat), (hat, lam))
    smd = fus["cam3"]["sparse_minus_dense"]
    check("camera trust is higher for objects with few LiDAR points (interval above 0)", smd["lo"] > 0.1, smd)
    r5, r3 = fus["lidar5"]["centre_reduction_lam"], fus["cam3"]["centre_reduction_forecast"]
    check("the lambda_hat correction removes most of the LiDAR-stale centre error; forecasting worsens cam3",
          r5["est"] > 0.5 and r3["hi"] < 0, (r5, r3))
    # c1_sens_v1: a radius that grows with |v| age keeps the fast objects the fixed 2 m radius loses at 250 ms
    sens = dict(SPEC, match=dict(SPEC["match"], arm_disp_factor=1.2))
    fs = C.model_result(synth(1, arms, trust_fusion), sens, arms, 0.95)
    r2, rd = fus["lidar5"]["rows_lab"], fs["lidar5"]["rows_lab"]
    check("displacement-aware matching keeps more stale-LiDAR rows and still recovers the trust 0.90",
          rd > r2 and abs(fs["lidar5"]["lambda_lab"]["est"] - 0.9) < 0.05, (r2, rd, fs["lidar5"]["lambda_lab"]))
    check("c1_v1 gives no speed bins (its results keep the keys of queues v12 to v16)",
          not any(k.endswith("_by_speed") or k.endswith("_by_speed_m") for a in arms[1:] for k in fus[a]))
    # c1_v2: c1_v1 with the displacement-aware arm radius and speed bins
    f2 = C.model_result(synth(1, arms, trust_fusion), SPEC2, arms, 0.95)
    same = all(f2[a][k] == fs[a][k] for a in arms[1:] for k in ("lambda_lab", "rows_lab", "lambda_hat", "rows_iv",
                                                                  "centre_rms_m", "centre_rows"))
    check("c1_v2 equals c1_v1 with arm_disp_factor 1.2 (lambda_lab, lambda_hat, rows and centre errors)", same)
    d5, nb = f2["lidar5"], len(SPEC2["strata"]["speed_edges_mps"])
    rows = d5["rows_lab_by_speed"]
    full = [b for b in range(nb) if rows[b] >= 30]
    lab = [d5["lambda_lab_by_speed"][b]["est"] for b in full]
    hat = [d5["lambda_hat_by_speed"][b]["est"] for b in full if d5["rows_iv_by_speed"][b] >= 30]
    disp = [d5["disp_rms_by_speed_m"][b] for b in full]
    red = [d5["centre_reduction_lam_by_speed"][b]["est"] for b in full]
    cb, tot = d5["centre_rms_by_speed"], dict((st, d5["centre_rms_m"][st] ** 2 * d5["centre_rows"])
                                              for st in ("before", "lam"))
    adds = sum(x["rows"] for x in cb) == d5["centre_rows"] and all(
        abs(sum(x[st] ** 2 * x["rows"] for x in cb if x["rows"]) - tot[st]) < 1e-6 * max(1.0, tot[st]) for st in tot)
    check("speed bins (c1_v2): lambda_lab and lambda_hat recover 0.90 in every filled bin, the displacement grows with "
          "speed, the correction lowers the centre error in every bin (most above 4 m/s), the bins add up to the "
          "totals, no rows above 12 m/s",
          len(full) == 3 and all(abs(x - 0.9) < 0.06 for x in lab) and len(hat) == 3
          and all(abs(x - 0.9) < 0.08 for x in hat) and disp == sorted(disp) and all(x > 0.3 for x in red)
          and all(x > 0.5 for x in red[1:]) and adds and rows[-1] == 0 and sum(rows) == d5["rows_lab"],
          (rows, lab, hat, disp, red, adds))
    lid = C.model_result(synth(2, ["sync", "lidar2", "lidar5"], lambda a, n: 1.0 if a != "sync" else 0.0), SPEC,
                         ["sync", "lidar2", "lidar5"], 0.95)
    ep = C.endpoints(fus, lid, {"fusion": {"lidar2|before": {"NDS": 0.6}, "lidar2|lam": {"NDS": 0.65}}}, SPEC)
    check("endpoints run and give C1-2, C1-3 and C1-5 on the synthetic trusts",
          ep["endpoints"]["C1-2"]["passed"] and ep["endpoints"]["C1-3"]["passed"] and ep["endpoints"]["C1-5"]["passed"]
          and ep["verdict"] in ("SUPPORTED", "NOT_SUPPORTED"), json.dumps(ep, default=str)[:600])
    return arms


def write_shards(scenes, folder):
    os.makedirs(folder, exist_ok=True)
    for sc in scenes:
        meta = dict(scene=sc["scene"], arms=sc["arms"], ckpt=sc["ckpt"])
        arrays = dict((k, v) for k, v in sc.items() if k not in ("scene", "arms", "ckpt"))
        arrays["tokens"] = np.array(sc["tokens"])
        np.savez(os.path.join(folder, sc["scene"] + ".npz"), meta=np.array(json.dumps(meta)), **arrays)


def test_cli(tmp):
    fusion = synth(3, ["sync", "cam1", "cam3", "lidar2", "lidar5", "both3_5"], trust_fusion)
    write_shards(fusion, os.path.join(tmp, "fusion"))
    write_shards(synth(4, ["sync", "lidar2", "lidar5"], lambda a, n: 1.0 if a != "sync" else 0.0),
                 os.path.join(tmp, "lidar"))
    out = os.path.join(tmp, "out")
    env = dict(os.environ, P11_LOCAL_TEST="1", PYTHONDONTWRITEBYTECODE="1", P11_ROOT=os.path.join(tmp, "root"))
    p = subprocess.run([sys.executable, os.path.join(CODE, "xscripts", "xc1_run.py"), "--fusion",
                        os.path.join(tmp, "fusion"), "--lidar", os.path.join(tmp, "lidar"), "--no-registration-check",
                        "--skip-metric", "--out", out], cwd=CODE, env=env, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT)
    txt = p.stdout.decode("utf-8", "replace")
    ok = p.returncode == 0 and os.path.isdir(out) and sorted(os.listdir(out)) == ["xc1.json", "xc1.md"]
    d = json.load(open(os.path.join(out, "xc1.json"), encoding="utf-8")) if ok else {}
    models = (d.get("result") or {}).get("models") or {}
    check("runner: xc1.json and xc1.md written with both models and a verdict",
          ok and sorted(models) == ["fusion", "lidar"] and d["result"]["verdict"] in ("SUPPORTED", "NOT_SUPPORTED"),
          txt[-800:])
    check("runner, default block: c1_v1 without speed bins",
          ok and d.get("block") == "c1_v1" and "lambda_lab_by_speed" not in models["fusion"]["lidar5"])
    res_dir = os.path.join(tmp, "root", "explore", "results")
    p = subprocess.run([sys.executable, os.path.join(CODE, "xscripts", "xc1_run.py"), "--fusion",
                        os.path.join(tmp, "fusion"), "--lidar", os.path.join(tmp, "lidar"), "--block", "c1_v2",
                        "--no-registration-check", "--skip-metric"], cwd=CODE, env=env, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT)
    txt = p.stdout.decode("utf-8", "replace")
    got = sorted(x for x in (os.listdir(res_dir) if os.path.isdir(res_dir) else []) if x.startswith("xc1_v2_"))
    ok = p.returncode == 0 and len(got) == 1 and sorted(os.listdir(os.path.join(res_dir, got[0]))) == [
        "xc1.json", "xc1.md"]
    d = json.load(open(os.path.join(res_dir, got[0], "xc1.json"), encoding="utf-8")) if ok else {}
    md = open(os.path.join(res_dir, got[0], "xc1.md"), encoding="utf-8").read() if ok else ""
    l5 = (((d.get("result") or {}).get("models") or {}).get("fusion") or {}).get("lidar5") or {}
    check("runner --block c1_v2: writes explore/results/xc1_v2_<time> with the speed bins in json and md",
          ok and d.get("block") == "c1_v2" and len(l5.get("lambda_lab_by_speed") or []) == 4
          and "### fusion by speed" in md and "| lidar5 | >12 |" in md, txt[-800:])
    p = subprocess.run([sys.executable, os.path.join(CODE, "xscripts", "xc1_run.py"), "--fusion",
                        os.path.join(tmp, "fusion"), "--lidar", os.path.join(tmp, "lidar"), "--block", "c1_sens_v2",
                        "--no-registration-check", "--skip-metric", "--out", os.path.join(tmp, "out_bad")], cwd=CODE,
                       env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    check("runner refuses a block that is not c1_vN (exit code 2, nothing written)",
          p.returncode == 2 and not os.path.exists(os.path.join(tmp, "out_bad")), p.stdout.decode("utf-8", "replace"))
    out2 = os.path.join(tmp, "out_sens")
    p = subprocess.run([sys.executable, os.path.join(CODE, "xscripts", "xc1_sens_run.py"), "--fusion",
                        os.path.join(tmp, "fusion"), "--lidar", os.path.join(tmp, "lidar"), "--no-registration-check",
                        "--out", out2], cwd=CODE, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    txt = p.stdout.decode("utf-8", "replace")
    ok = p.returncode == 0 and os.path.isdir(out2) and sorted(os.listdir(out2)) == ["xc1_sens.json", "xc1_sens.md"]
    d = json.load(open(os.path.join(out2, "xc1_sens.json"), encoding="utf-8")) if ok else {}
    names = sorted(((d.get("result") or {}).get("variants") or {}))
    check("sensitivity runner: xc1_sens.json and xc1_sens.md with the three variants of c1_sens_v1, no speed bins",
          ok and names == sorted(v["name"] for v in CRIT_SENS["variants"]) and d.get("block") == "c1_sens_v1"
          and "lambda_lab_by_speed" not in d["result"]["variants"]["frozen_2m"]["models"]["fusion"]["lidar5"],
          txt[-800:])
    p = subprocess.run([sys.executable, os.path.join(CODE, "xscripts", "xc1_sens_run.py"), "--fusion",
                        os.path.join(tmp, "fusion"), "--lidar", os.path.join(tmp, "lidar"), "--block", "c1_sens_v2",
                        "--no-registration-check"], cwd=CODE, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    txt = p.stdout.decode("utf-8", "replace")
    got = sorted(x for x in (os.listdir(res_dir) if os.path.isdir(res_dir) else []) if x.startswith("xc1_sens_v2_"))
    ok = p.returncode == 0 and len(got) == 1 and sorted(os.listdir(os.path.join(res_dir, got[0]))) == [
        "xc1_sens.json", "xc1_sens.md"]
    d = json.load(open(os.path.join(res_dir, got[0], "xc1_sens.json"), encoding="utf-8")) if ok else {}
    md = open(os.path.join(res_dir, got[0], "xc1_sens.md"), encoding="utf-8").read() if ok else ""
    check("sensitivity runner --block c1_sens_v2: writes explore/results/xc1_sens_v2_<time> with the variants",
          ok and d.get("block") == "c1_sens_v2" and d.get("base") == "c1_v1"
          and sorted(d["result"]["variants"]) == sorted(v["name"] for v in CRIT_SENS2["variants"])
          and "## by speed" in md, txt[-800:])
    if ok:
        v = d["result"]["variants"]
        f2 = v["frozen_2m"]["models"]["fusion"]["lidar5"]["centre_rms_by_speed"]
        fd = v["disp_2m_plus_1.2va"]["models"]["fusion"]["lidar5"]["centre_rms_by_speed"]
        sp = v["frozen_2m"]["models"]["fusion"]["lidar5"].get("lambda_lab_by_speed") or []
        check("speed bins: lambda_lab and centre errors per label-speed bin; the 2 m radius keeps fewer fast rows",
              len(sp) == len(CRIT_SENS2["speed_edges_mps"]) and f2[-2]["rows"] < fd[-2]["rows"], (f2, fd))


def main(tmp):
    if os.environ.get("P11_LOCAL_TEST") != "1":
        print("[!] set P11_LOCAL_TEST=1")
        return 2
    os.makedirs(tmp, exist_ok=True)
    test_units(tmp)
    test_cli(tmp)
    print("SELFTEST c1", "FAILED: " + ", ".join(FAILS) if FAILS else "ALL PASSED", flush=True)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "_c1_tmp"))
