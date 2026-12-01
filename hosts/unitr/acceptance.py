"""Acceptance of the UniTR setup (2026-12-01): mAP and NDS of UniTR's own evaluation on the nuScenes validation set
(synchronous inputs) against the values its README publishes for tools/cfgs/nuscenes_models/unitr.yaml.

  python acceptance.py --out <acceptance.json> <metrics_summary.json or a folder that holds one>

Passed when both values lie within TOL points of the published ones (as in the BEVFusion acceptance of queue v11).
Standard library only; exit code 0 when passed, 1 otherwise.
"""
import argparse
import glob
import json
import os
import sys

PUBLISHED = {"mAP": 70.1, "NDS": 73.0}   # UniTR README, nuScenes val, unitr.yaml
TOL = 1.0


def find_summary(path):
    """metrics_summary.json itself, or the newest one below a folder."""
    if os.path.isfile(path):
        return path
    found = glob.glob(os.path.join(path, "**", "metrics_summary.json"), recursive=True)
    if not found:
        raise SystemExit("[!] no metrics_summary.json below {}".format(path))
    return max(found, key=os.path.getmtime)


def judge(summary, published=None, tol=TOL):
    """{'mAP': {...}, 'NDS': {...}, 'passed': bool} from the devkit summary (mean_ap and nd_score in 0..1)."""
    published = published or PUBLISHED
    got = {"mAP": 100.0 * float(summary["mean_ap"]), "NDS": 100.0 * float(summary["nd_score"])}
    rows = dict((k, dict(measured=round(got[k], 2), published=published[k], diff=round(got[k] - published[k], 2),
                         ok=abs(got[k] - published[k]) <= tol)) for k in ("mAP", "NDS"))
    return dict(rows, tol=tol, passed=all(r["ok"] for r in rows.values()))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("summary")
    a = ap.parse_args(argv)
    path = find_summary(a.summary)
    res = judge(json.load(open(path, encoding="utf-8")))
    res["summary"] = os.path.abspath(path)
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    for k in ("mAP", "NDS"):
        r = res[k]
        print("{:4s} measured {:6.2f}  published {:5.1f}  diff {:+5.2f}  {}".format(
            k, r["measured"], r["published"], r["diff"], "ok" if r["ok"] else "OUTSIDE {} points".format(res["tol"])))
    print("acceptance", "PASSED" if res["passed"] else "NOT PASSED", "->", a.out)
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
