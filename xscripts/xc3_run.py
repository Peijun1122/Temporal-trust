"""Analysis C3 (2026-12-01): does a camera path into the bird's-eye-view map make a camera-LiDAR detector lean on the
camera where LiDAR is sparse? UniTR+LSS (shards of hosts/unitr/probe_unitr_lss.py) against UniTR (the shards of
analysis C2), judged by the criteria block c3_unitr_lss (frozen and time-stamped before the probes).

  python xscripts/xc3_run.py --shards <UniTR+LSS shard dir> --base <UniTR shard dir of C2> [--block c3_unitr_lss]
                             [--registration DIR] [--out DIR] [--workers N] [--acceptance FILE]
                             [--skip-metric] [--no-registration-check]
  (--skip-metric and --no-registration-check only with P11_LOCAL_TEST=1)

Trust, strata and centre errors of UniTR+LSS: xcal/c1.py; the paired comparison with UniTR and the endpoints:
xcal/c3.py. nuScenes mAP and NDS of UniTR+LSS for every arm and correction state: UniTR's own evaluation with the
helpers of xscripts/xc2_run.py, one process per evaluation (run with the UniTR environment); a keyframe without the
history an arm needs keeps its sync boxes, as in C1 and C2. --acceptance adds queue v19's acceptance of UniTR+LSS to the
report. Writes xc3.json (schema xc3.v1) and xc3.md below $P11_ROOT/explore/results/xc3_<time> unless --out is given.
"""
import argparse
import datetime
import importlib.util
import json
import math
import os
import sys
import time

import numpy as np
import yaml

CODE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, CODE)
from p11 import guard  # noqa: E402
from xcal import c1 as C  # noqa: E402
from xcal import c2 as C2  # noqa: E402
from xcal import c3 as C3  # noqa: E402


def _load(name, rel):
    """A script of xscripts/ as a module, registered in sys.modules under name, so that the spawned metric workers find
    its functions (each worker imports the main script again, which loads it again under the same name)."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, os.path.join(CODE, *rel.split("/")))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


X2 = _load("xc2_run_helpers", "xscripts/xc2_run.py")   # shard loader, evaluation jobs, metric workers, report


def say(msg):
    print("[xc3] " + msg, flush=True)


def to_markdown(doc):
    r = doc["result"]

    def f(x):
        return "n/a" if x is None or (isinstance(x, float) and not math.isfinite(x)) else "{:.3f}".format(x)

    def ci(j):
        j = j or {}
        return "{} [{}, {}]".format(f(j.get("est")), f(j.get("lo")), f(j.get("hi")))

    out = ["# xc3: does a camera path into the bird's-eye-view map make the fusion lean on the camera where LiDAR is "
           "sparse? (analysis C3, block {})".format(doc["block"]), "",
           "Created {}; registration {} (verified {}); criteria sha256 `{}`; UniTR shards {}.".format(
               doc["created"], (doc["registration"] or {}).get("dir"), (doc["registration"] or {}).get("verified"),
               doc["criteria_sha256"], doc.get("base_shards")), "",
           "Verdict (C3-1 and C3-2): **{}**".format(r["verdict"]), ""]
    for k, v in r["endpoints"].items():
        out.append("- {}: {} {}".format(k, "pass" if v["passed"] else "FAIL",
                                       json.dumps(dict((a, b) for a, b in v.items() if a != "passed"),
                                                  default=str)[:400]))
    acc = doc.get("acceptance") or {}
    if acc:
        out += ["", "Acceptance of UniTR+LSS (queue v19, UniTR's tools/test.py): mAP {} and NDS {} (published {} and "
                "{}).".format((acc.get("mAP") or {}).get("measured"), (acc.get("NDS") or {}).get("measured"),
                              (acc.get("mAP") or {}).get("published"), (acc.get("NDS") or {}).get("published"))]
    pr = r["paired"]
    out += ["", "## UniTR+LSS against UniTR (camera trust, paired over {} scenes)".format(pr.get("scenes")), "",
            "| quantity | UniTR+LSS | UniTR | difference |", "|---|---|---|---|"]
    for arm in C3.CAMS:
        d = pr.get(arm) or {}
        out.append("| lambda_lab {} | {} | {} | {} |".format(arm, ci(d.get("lss")), ci(d.get("base")),
                                                             ci(d.get("diff"))))
    d = pr.get("cam3_sparse_minus_dense") or {}
    out.append("| cam3: 1 to 9 LiDAR points minus 200 or more | {} | {} | {} |".format(
        ci(d.get("lss")), ci(d.get("base")), ci(d.get("diff"))))
    shaped = dict(doc, acceptance=None,
                  spec_used=dict(doc["spec_used"], ckpt={C2.MODEL: doc["spec_used"]["ckpt"].get(C3.MODEL, "")}),
                  result=dict(r, models={C2.MODEL: r["models"][C3.MODEL]}, ages={C2.MODEL: r["ages"][C3.MODEL]},
                              endpoints={}, verdict=""))
    body = X2.to_markdown(shaped)   # the per-arm, strata, speed and metric tables of analysis C2
    body = body[body.index("\n## {} (".format(C2.MODEL)) + 1:]
    body = body.replace("## {} (".format(C2.MODEL), "## UniTR+LSS (", 1).replace(
        "### {} by speed".format(C2.MODEL), "### UniTR+LSS by speed", 1)
    return "\n".join(out) + "\n\n" + body


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--shards", required=True, help="UniTR+LSS shards (probe_unitr_lss.py)")
    p.add_argument("--base", required=True, help="UniTR shards of analysis C2")
    p.add_argument("--block", default="c3_unitr_lss", help="criteria block c3_* (default c3_unitr_lss)")
    p.add_argument("--explore-config", default="config/explore.yaml")
    p.add_argument("--criteria", default="config/xcal_criteria.yaml")
    p.add_argument("--registration", default="")
    p.add_argument("--no-registration-check", action="store_true")
    p.add_argument("--skip-metric", action="store_true")
    p.add_argument("--out", default="")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--data", default="/root/autodl-tmp/paper11/data/nuscenes")
    p.add_argument("--unitr", default="/root/autodl-tmp/paper11/third_party/UniTR")
    p.add_argument("--acceptance", default="", help="acceptance.json of queue v19 (reported, not judged)")
    a = p.parse_args(argv)
    if (a.no_registration_check or a.skip_metric) and os.environ.get("P11_LOCAL_TEST") != "1":
        say("[!] --no-registration-check and --skip-metric are allowed only with P11_LOCAL_TEST=1")
        return 2
    exp_path, crit_path = X2.XB.resolve(a.explore_config), X2.XB.resolve(a.criteria)
    if exp_path is None or crit_path is None:
        say("[!] config not found")
        return 2
    criteria = yaml.safe_load(open(crit_path, encoding="utf-8"))
    explore = yaml.safe_load(open(exp_path, encoding="utf-8"))
    spec = criteria.get(a.block)
    if not (a.block.startswith("c3_") and isinstance(spec, dict) and C3.MODEL in (spec.get("arms") or {})):
        say("[!] --block must name a c3_* block of the criteria with arms for {}, not {}".format(C3.MODEL, a.block))
        return 2
    reg, rc = X2.XB.check_registration(a, explore.get("roots") or {}, crit_path, exp_path)
    if rc is not None:
        return rc
    level = float(criteria["statistics"]["level"])
    out = a.out or os.path.join(guard.P11_ROOT, "explore", "results", "xc3_" + time.strftime("%Y%m%d_%H%M%S"))
    if os.path.exists(out) and (not os.path.isdir(out) or os.listdir(out)):
        say("[!] {} exists and is not an empty folder".format(out))
        return 2
    lss, base = X2.X1.load_scenes(a.shards), X2.X1.load_scenes(a.base)
    if not lss or not base:
        say("[!] no shards in {}".format(a.shards if not lss else a.base))
        return 2
    arms, want = list(lss[0]["arms"]), list(spec["arms"][C3.MODEL])
    if any(list(sc["arms"]) != arms for sc in lss) or sorted(arms) != sorted(want):
        say("[!] the UniTR+LSS shards hold the arms {}, block {} names {}".format(arms, a.block, want))
        return 2
    if any(arm not in sc["arms"] for sc in base for arm in C3.CAMS):
        say("[!] the UniTR shards of {} lack a camera arm of {}".format(a.base, C3.CAMS))
        return 2
    out = guard.makedirs(out)
    say("{}: {} scenes, {} keyframes, arms {}; UniTR: {} scenes".format(
        C3.MODEL, len(lss), sum(len(s["tokens"]) for s in lss), arms, len(base)))
    t0 = time.time()
    res = C.model_result(lss, spec, arms, level)
    ages = {}
    for arm in arms:
        col = arms.index(arm)
        v = np.concatenate([s["ages"][:, col, :] for s in lss])
        v = v[np.all(np.isfinite(v), axis=1)]
        ages[arm] = dict(cam_ms=1e3 * float(np.median(v[:, 0])) if len(v) else None,
                         lidar_ms=1e3 * float(np.median(v[:, 1])) if len(v) else None, n=int(len(v)))
    pair = C3.paired(lss, base, spec, level)
    say("trust and paired comparison done ({:.0f} s; {} scenes paired)".format(time.time() - t0, pair["scenes"]))
    metrics, failed, fallback = {}, {}, {}
    if not a.skip_metric:
        n_samples = 1 + max(int(s["sample_idx"].max()) for s in lss)
        tokens = X2.tokens_by_index(lss, n_samples)
        lost = sum(t is None for t in tokens)
        if lost:
            failed["all"] = "{} of {} keyframes have no shard; the nuScenes evaluation needs every one".format(
                lost, n_samples)
            say("[!] " + failed["all"])
        else:
            jobs = X2.X1.eval_jobs(C3.MODEL, lss, res, n_samples)
            fallback = dict((j, v[3]) for j, v in jobs.items())
            flat, failed = X2.run_metrics(jobs, tokens, out, os.path.abspath(a.data), os.path.abspath(a.unitr),
                                          a.workers)
            for job, m in flat.items():
                _, arm, st = job.split("|")
                metrics["{}|{}".format(arm, st)] = m
    ep = C3.endpoints_c3(res, metrics, spec, pair)
    acc = None
    if a.acceptance:
        try:
            acc = json.load(open(a.acceptance, encoding="utf-8"))
        except (OSError, ValueError) as e:
            say("[!] acceptance {} not read ({})".format(a.acceptance, e))
    doc = X2.XB._jsonable(dict(
        schema=C3.SCHEMA, block=a.block, created=datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        registration=reg, criteria_sha256=X2.XB.sha256_file(crit_path), base_shards=os.path.abspath(a.base),
        spec_used=dict(spec, ckpt={C3.MODEL: os.path.basename(lss[0].get("ckpt") or ""),
                                   C2.MODEL: os.path.basename(base[0].get("ckpt") or "")}), acceptance=acc,
        result=dict(models={C3.MODEL: res}, ages={C3.MODEL: ages}, paired=pair,
                    metrics=dict(("{}|{}".format(C3.MODEL, k), v) for k, v in metrics.items()),
                    metric_failed=failed, fallback=fallback, endpoints=ep["endpoints"], verdict=ep["verdict"])))
    with open(os.path.join(out, "xc3.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(doc, fh, indent=1)
    with open(os.path.join(out, "xc3.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(to_markdown(doc))
    say("block {}: verdict {}; written {}".format(a.block, ep["verdict"], out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
