"""Sensitivity of analysis C1 to the matching radius (criteria block c1_sens_v1, 2026-11-29, queue v16; c1_sens_v2,
the same variants with speed bins, queue v17).

  python xscripts/xc1_sens_run.py --fusion <shard dir> --lidar <shard dir> [--block c1_sens_vN] [--registration DIR]
                                  [--out DIR] [--no-registration-check]  (the last for P11_LOCAL_TEST=1 only)

The label readout lambda_lab and the centre errors of c1_v1 match each arm's boxes to the labels within 2 m; a box that
follows a stale input is displaced by up to |v| age, so fast objects can drop out of the stale-LiDAR rows while the
label-free rows use a gate that grows with |v| age. For every variant of c1_sens_v1 (base radius, growth factor of the
arm radius per metre of |v| age) this recomputes trust, rows and centre errors of both models from the same shards
(xcal/c1.py; numpy, no nuScenes metric) and the endpoints that do not need the metric (C1-6 is not re-evaluated: the
nuScenes metric does its own matching and does not depend on this radius). Every variant is the block's base (c1_v1)
with the variant's radius; with speed_edges_mps the results are also given per speed bin (xcal/c1.py). The C1 verdicts
stay those of c1_v1 and c1_v2. Writes xc1_sens.json (schema xc1_sens.v1) and xc1_sens.md below
$P11_ROOT/explore/results/xc1_sens_<time> (c1_sens_v1) or xc1_sens_vN_<time> (c1_sens_vN).
"""
import argparse
import copy
import datetime
import importlib.util
import json
import math
import os
import sys
import time

import yaml

CODE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, CODE)
from p11 import guard  # noqa: E402
from xcal import c1 as C  # noqa: E402

_spec = importlib.util.spec_from_file_location("xc1_run_helpers", os.path.join(CODE, "xscripts", "xc1_run.py"))
R1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R1)
XB = R1.XB


def say(msg):
    print("[xc1-sens] " + msg, flush=True)


def fmt(x):
    return "n/a" if x is None or (isinstance(x, float) and not math.isfinite(x)) else "{:.3f}".format(x)


def ci(j):
    j = j or {}
    return "{} [{}, {}]".format(fmt(j.get("est")), fmt(j.get("lo")), fmt(j.get("hi")))


def to_markdown(doc):
    out = ["# xc1_sens: sensitivity of analysis C1 to the matching radius ({}, base {})".format(
        doc.get("block", "c1_sens_v1"), doc.get("base", "c1_v1")), "",
           "Created {}; registration {} (verified {}); criteria sha256 `{}`. The C1 verdicts stay those of c1_v1 and "
           "c1_v2; C1-6 is not re-evaluated here (the nuScenes metric does its own matching).".format(
               doc["created"], (doc["registration"] or {}).get("dir"), (doc["registration"] or {}).get("verified"),
               doc["criteria_sha256"]), ""]
    variants = doc["result"]["variants"]
    names = list(variants)
    for model in ("fusion", "lidar"):
        arms = [a for a in (variants[names[0]]["models"].get(model) or {})]
        out += ["## {}".format(model), "",
                "| arm | " + " | ".join("{} lambda_lab (rows)".format(n) for n in names) + " | lambda_hat |",
                "|---|" + "---|" * len(names) + "---|"]
        for arm in arms:
            cells = []
            for n in names:
                d = variants[n]["models"][model][arm]
                cells.append("{} ({})".format(ci(d.get("lambda_lab")), d.get("rows_lab")))
            out.append("| {} | {} | {} |".format(arm, " | ".join(cells),
                                                ci(variants[names[0]]["models"][model][arm].get("lambda_hat"))))
        out += ["", "| arm | " + " | ".join("{} centre RMS before / lam (rows), reduction lam".format(n) for n in names)
                + " |", "|---|" + "---|" * len(names)]
        for arm in arms:
            cells = []
            for n in names:
                d = variants[n]["models"][model][arm]
                rms = d.get("centre_rms_m") or {}
                cells.append("{} / {} ({}), {}".format(fmt(rms.get("before")), fmt(rms.get("lam")),
                                                       d.get("centre_rows"), ci(d.get("centre_reduction_lam"))))
            out.append("| {} | {} |".format(arm, " | ".join(cells)))
        out.append("")
    edges = (doc.get("sens") or {}).get("speed_edges_mps") or []
    if edges:
        lab = ["{}-{}".format(x, y) for x, y in zip(edges, edges[1:])] + [">{}".format(edges[-1])]
        out += ["## by speed (m/s: {}; lambda_lab and centre errors by label speed; lambda_hat by the speed of the "
                "velocity head, the same in every variant)".format(", ".join(lab)), ""]
        for model in ("fusion", "lidar"):
            out += ["### {}".format(model), "",
                    "| arm | variant | lambda_lab per bin | rows per bin | displacement RMS m per bin "
                    "| centre RMS m before / lam per bin | reduction lam per bin |", "|---|---|---|---|---|---|---|"]
            for arm in (variants[names[0]]["models"].get(model) or {}):
                for n in names:
                    d = variants[n]["models"][model][arm]
                    out.append("| {} | {} | {} | {} | {} | {} | {} |".format(
                        arm, n, ", ".join(ci(x) for x in d.get("lambda_lab_by_speed") or []),
                        ", ".join(str(x) for x in d.get("rows_lab_by_speed") or []),
                        ", ".join(fmt(x) for x in d.get("disp_rms_by_speed_m") or []),
                        ", ".join("{} / {}".format(fmt(x.get("before")), fmt(x.get("lam")))
                                  for x in d.get("centre_rms_by_speed") or []),
                        ", ".join(ci(x) for x in d.get("centre_reduction_lam_by_speed") or [])))
                d0 = variants[names[0]]["models"][model][arm]
                out.append("| {} | lambda_hat | {} | {} | | | |".format(
                    arm, ", ".join(ci(x) for x in d0.get("lambda_hat_by_speed") or []),
                    ", ".join(str(x) for x in d0.get("rows_iv_by_speed") or [])))
            out.append("")
    out += ["## endpoints per variant (C1-6 not re-evaluated)", ""]
    for n in names:
        ep = variants[n]["endpoints"]
        out.append("- {}: {}".format(n, ", ".join("{} {}".format(k, "pass" if v.get("passed") else (
            "n/a" if v.get("not_evaluated") else "FAIL")) for k, v in ep.items())))
    return "\n".join(out) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--fusion", required=True)
    p.add_argument("--lidar", required=True)
    p.add_argument("--block", default="c1_sens_v1", help="criteria block c1_sens_vN (default c1_sens_v1)")
    p.add_argument("--explore-config", default="config/explore.yaml")
    p.add_argument("--criteria", default="config/xcal_criteria.yaml")
    p.add_argument("--registration", default="")
    p.add_argument("--no-registration-check", action="store_true")
    p.add_argument("--out", default="")
    a = p.parse_args(argv)
    if a.no_registration_check and os.environ.get("P11_LOCAL_TEST") != "1":
        say("[!] --no-registration-check is allowed only with P11_LOCAL_TEST=1")
        return 2
    exp_path, crit_path = XB.resolve(a.explore_config), XB.resolve(a.criteria)
    if exp_path is None or crit_path is None:
        say("[!] config not found")
        return 2
    criteria = yaml.safe_load(open(crit_path, encoding="utf-8"))
    explore = yaml.safe_load(open(exp_path, encoding="utf-8"))
    sens = criteria.get(a.block)
    if not (a.block.startswith("c1_sens_v") and a.block[9:].isdigit() and isinstance(sens, dict)):
        say("[!] --block must name a c1_sens_vN block of the criteria, not {}".format(a.block))
        return 2
    base = str(sens.get("base", "c1_v1"))
    spec = criteria.get(base)
    if not isinstance(spec, dict):
        say("[!] the criteria have no block {} (base of {})".format(base, a.block))
        return 2
    reg, rc = XB.check_registration(a, explore.get("roots") or {}, crit_path, exp_path)
    if rc is not None:
        return rc
    level = float(criteria["statistics"]["level"])
    tag = "xc1_sens_" if a.block == "c1_sens_v1" else "xc1_sens_{}_".format(a.block[8:])
    out = a.out or os.path.join(guard.P11_ROOT, "explore", "results", tag + time.strftime("%Y%m%d_%H%M%S"))
    if os.path.exists(out) and (not os.path.isdir(out) or os.listdir(out)):
        say("[!] {} exists and is not an empty folder".format(out))
        return 2
    out = guard.makedirs(out)
    models = dict(fusion=R1.load_scenes(a.fusion), lidar=R1.load_scenes(a.lidar))
    for name, sc in models.items():
        if not sc:
            say("[!] no shards for {}".format(name))
            return 2
    variants = {}
    for v in sens["variants"]:
        sv = copy.deepcopy(spec)
        sv["match"].update(center_dist_m=float(v["center_dist_m"]), arm_disp_factor=float(v["arm_disp_factor"]))
        if sens.get("speed_edges_mps"):
            sv["strata"]["speed_edges_mps"] = [float(x) for x in sens["speed_edges_mps"]]
        t0 = time.time()
        res = dict((name, C.model_result(sc, sv, sc[0]["arms"], level)) for name, sc in models.items())
        ep = C.endpoints(res["fusion"], res["lidar"], {}, sv)["endpoints"]
        ep["C1-6"] = dict(passed=None, not_evaluated=True, note="nuScenes metric unchanged by the matching radius")
        variants[str(v["name"])] = dict(match=dict(center_dist_m=sv["match"]["center_dist_m"],
                                                   arm_disp_factor=sv["match"]["arm_disp_factor"]),
                                        models=res, endpoints=ep)
        say("{}: done in {:.0f} s; fusion lidar5 lambda_lab {} ({} rows)".format(
            v["name"], time.time() - t0, fmt((res["fusion"].get("lidar5") or {}).get("lambda_lab", {}).get("est")),
            (res["fusion"].get("lidar5") or {}).get("rows_lab")))
    doc = XB._jsonable(dict(schema="xc1_sens.v1", block=a.block, base=base, created=datetime.datetime.now().astimezone(
        ).isoformat(timespec="seconds"), registration=reg, criteria_sha256=XB.sha256_file(crit_path), sens=sens,
        result=dict(variants=variants)))
    with open(os.path.join(out, "xc1_sens.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(doc, fh, indent=1)
    with open(os.path.join(out, "xc1_sens.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(to_markdown(doc))
    say("block {}: written {}".format(a.block, out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
