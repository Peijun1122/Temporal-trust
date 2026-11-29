"""Acceptance of the BEVFusion checkpoints on nuScenes val (analysis C, queue v11, 2026-11-29).

Reads mAP and NDS from the tools/test.py logs (the nuScenes devkit prints "mAP: 0.xxxx" and "NDS: 0.xxxx"; mmengine
logs "NuScenes metric/pred_instances_3d_NuScenes/mAP: 0.xxxx") and compares them with the values of mmdetection3d's
projects/BEVFusion README: LiDAR-only mAP 64.9, NDS 69.6; LiDAR-camera mAP 68.6, NDS 71.4. A model passes when both are
within 1.0 point. Usage: acceptance.py --out acceptance.json lidar_cam=<log> lidar=<log>. Standard library only.
"""
import argparse
import json
import re
import sys

PUBLISHED = {"lidar": {"map": 64.9, "nds": 69.6}, "lidar_cam": {"map": 68.6, "nds": 71.4}}
TOL = 1.0
PATTERNS = {"map": (r"^mAP:\s*([0-9.]+)\s*$", r"NuScenes metric/pred_instances_3d_NuScenes/mAP:\s*([0-9.]+)"),
            "nds": (r"^NDS:\s*([0-9.]+)\s*$", r"NuScenes metric/pred_instances_3d_NuScenes/NDS:\s*([0-9.]+)")}


def read(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            txt = f.read()
    except OSError as e:
        return {"map": None, "nds": None, "error": str(e)}
    out = {}
    for key, pats in PATTERNS.items():
        out[key] = None
        for p in pats:
            m = re.findall(p, txt, flags=re.M)
            if m:
                out[key] = round(100.0 * float(m[-1]), 2)
                break
    return out


def fmt(x):
    return "n/a" if x is None else "{:.2f}".format(x)


def main():
    ap = argparse.ArgumentParser(description="BEVFusion acceptance on nuScenes val")
    ap.add_argument("--out", required=True)
    ap.add_argument("logs", nargs="+", help="name=log with name lidar or lidar_cam")
    a = ap.parse_args()
    models, ok_all = {}, True
    for item in a.logs:
        name, path = item.split("=", 1)
        r = read(path)
        pub = PUBLISHED.get(name)
        ok = pub is not None and all(r.get(k) is not None and abs(r[k] - pub[k]) <= TOL for k in ("map", "nds"))
        r.update(published=pub, tolerance=TOL, passed=ok, log=path)
        models[name] = r
        ok_all = ok_all and ok
        print("{:10s} mAP {} (published {}), NDS {} (published {}): {}".format(
            name, fmt(r["map"]), pub["map"] if pub else "?", fmt(r["nds"]), pub["nds"] if pub else "?",
            "pass" if ok else "FAIL"), flush=True)
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(dict(schema="p11.bevfusion_acceptance.v1", models=models, passed=ok_all), f, indent=1)
    print("acceptance:", "PASSED" if ok_all else "NOT PASSED")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
