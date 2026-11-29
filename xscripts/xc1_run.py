"""Analysis C1 (2026-11-29): BEVFusion's trust in each sensor under stale inputs, from the shards of
hosts/bevfusion/probe_bevfusion.py, judged by the criteria block c1_v1 (frozen and time-stamped before the probes) or,
with --block c1_v2, by c1_v2 (arm boxes matched within 2 m + 1.2 |v| age, speed bins; frozen before it is computed).

  python xscripts/xc1_run.py --fusion <shard dir> --lidar <shard dir> [--block c1_vN] [--registration DIR] [--out DIR]
                             [--workers N] [--skip-metric] [--no-registration-check]  (the last two: P11_LOCAL_TEST=1)

Trust and centre errors: xcal/c1.py (numpy). nuScenes mAP and NDS of every arm and correction state: mmdet3d's
NuScenesMetric with the nuScenes devkit, one process per evaluation (run with the BEVFusion environment). A keyframe
without the history an arm needs (start of a scene) keeps its sync boxes in that arm's evaluation; the count is
reported. Writes xc1.json (schema xc1.v1) and xc1.md below $P11_ROOT/explore/results/xc1_<time> (block c1_v1) or
xc1_vN_<time> (block c1_vN) unless --out is given.
"""
import argparse
import contextlib
import datetime
import glob
import importlib.util
import io
import json
import math
import multiprocessing
import os
import sys
import time

import numpy as np
import yaml

CODE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, CODE)
from p11 import guard  # noqa: E402
from xcal import c1 as C  # noqa: E402

_spec = importlib.util.spec_from_file_location("xbase_run_helpers", os.path.join(CODE, "xscripts", "xbase_run.py"))
XB = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(XB)


def say(msg):
    print("[xc1] " + msg, flush=True)


def load_scenes(folder):
    out = []
    for p in sorted(glob.glob(os.path.join(folder, "*.npz"))):
        if os.path.basename(p).startswith("."):
            continue
        with np.load(p, allow_pickle=False) as z:
            d = dict((k, z[k]) for k in z.files)
        meta = json.loads(str(d.pop("meta")))
        d.update(scene=meta["scene"], arms=list(meta["arms"]), ckpt=meta.get("ckpt"))
        out.append(d)
    return out


def eval_jobs(name, scenes, res, n_samples):
    """{job: (boxes list, scores list, labels list, n_fallback)} per val index for the sync arm and each stale arm in
    the
    states before, lam (cross-fitted lambda_hat) and forecast."""
    arms = scenes[0]["arms"] if scenes else []
    jobs = {}
    for arm in arms:
        states = ["before"] if arm == "sync" else ["before", "lam", "forecast"]
        for st in states:
            B, S, L = [None] * n_samples, [None] * n_samples, [None] * n_samples
            fallback = 0
            for f_idx, sc in enumerate(scenes):
                fold = f_idx % 2
                a, s0 = sc["arms"].index(arm), sc["arms"].index("sync")
                lam = 0.0
                if st == "lam":
                    lam = res.get(arm, {}).get("lambda_hat_folds", [0.0, 0.0])[fold]
                    lam = lam if math.isfinite(lam) else 0.0
                elif st == "forecast":
                    lam = 1.0
                for k, idx in enumerate(sc["sample_idx"]):
                    ok = np.all(np.isfinite(sc["ages"][k, a]))
                    use = a if ok else s0
                    fallback += 0 if ok else 1
                    m = (sc["pred_kf"] == k) & (sc["pred_arm"] == use)
                    age = C.arm_age(arm, sc["ages"][k, a]) if ok else 0.0
                    B[int(idx)] = C.corrected(sc["pred_boxes"][m], age, lam if ok else 0.0)
                    S[int(idx)] = sc["pred_scores"][m]
                    L[int(idx)] = sc["pred_labels"][m]
            for i in range(n_samples):   # keyframes of scenes without a shard: no boxes (counted as fallback)
                if B[i] is None:
                    B[i], S[i], L[i] = np.zeros((0, 9), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int16)
                    fallback += 1
            jobs["{}|{}|{}".format(name, arm, st)] = (B, S, L, fallback)
    return jobs


def _eval_worker(args):
    job, path, data_root, ann_file, log = args
    with open(log, "w", encoding="utf-8") as fh, contextlib.redirect_stdout(fh), contextlib.redirect_stderr(fh):
        try:
            import torch
            from mmdet3d.evaluation.metrics import NuScenesMetric
            from mmdet3d.structures import LiDARInstance3DBoxes
            z = np.load(path, allow_pickle=False)
            off, boxes, scores, labels = z["offsets"], z["boxes"], z["scores"], z["labels"]
            results = []
            for i in range(len(off) - 1):
                b, e = int(off[i]), int(off[i + 1])
                results.append(dict(pred_instances_3d=dict(
                    bboxes_3d=LiDARInstance3DBoxes(torch.from_numpy(boxes[b:e].copy()), box_dim=9),
                    scores_3d=torch.from_numpy(scores[b:e].copy()),
                    labels_3d=torch.from_numpy(labels[b:e].astype(np.int64))),
                    pred_instances=dict(), sample_idx=i))
            prefix = os.path.splitext(path)[0] + "_json"
            metric = NuScenesMetric(data_root=data_root, ann_file=ann_file, metric="bbox", jsonfile_prefix=prefix)
            metric.dataset_meta = dict(classes=list(C.CLASSES), version="v1.0-trainval")
            m = metric.compute_metrics(results)
            short = dict((k.split("/")[-1], float(v)) for k, v in m.items())
            import shutil
            shutil.rmtree(prefix, ignore_errors=True)   # the result json of a full val run is about 200 MB
            return job, short, None
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            return job, None, "{}: {}".format(type(e).__name__, e)


def run_metrics(jobs, out, data_root, ann_file, workers):
    tmp = guard.makedirs(os.path.join(out, "metric_jobs"))
    tasks = []
    for job, (B, S, L, _) in jobs.items():
        off = np.concatenate([[0], np.cumsum([len(x) for x in S])]).astype(np.int64)
        path = os.path.join(tmp, job.replace("|", "__") + ".npz")
        np.savez(path, offsets=off, boxes=np.concatenate(B).astype(np.float32),
                 scores=np.concatenate(S).astype(np.float32), labels=np.concatenate(L).astype(np.int16))
        tasks.append((job, path, data_root, ann_file, path[:-4] + ".log"))
    metrics, failed = {}, {}
    ctx = multiprocessing.get_context("spawn")
    # one evaluation per process: mmengine's logger keeps the stream of the first job's redirected stdout, which the
    # next job in the same process would write to after it was closed (v12: "I/O operation on closed file")
    with ctx.Pool(max(1, min(workers, len(tasks))), maxtasksperchild=1) as pool:
        for job, m, err in pool.imap_unordered(_eval_worker, tasks):
            if err:
                failed[job] = err
                say("[!] metric {} failed: {}".format(job, err))
            else:
                metrics[job] = m
                say("metric {}: mAP {:.4f}, NDS {:.4f}".format(job, m.get("mAP", float("nan")),
                                                               m.get("NDS", float("nan"))))
    for p in glob.glob(os.path.join(tmp, "*.npz")):
        os.remove(p)
    return metrics, failed


def to_markdown(doc):
    r = doc["result"]
    out = ["# xc1: trust of BEVFusion in each sensor under stale inputs (analysis C1, block {})".format(
        doc.get("block", "c1_v1")), "",
           "Created {}; registration {} (verified {}); criteria sha256 `{}`.".format(
               doc["created"], (doc["registration"] or {}).get("dir"), (doc["registration"] or {}).get("verified"),
               doc["criteria_sha256"]), "",
           "Verdict (C1-1 to C1-4): **{}**".format(r["verdict"]), ""]
    for k, v in r["endpoints"].items():
        out.append("- {}: {} {}".format(k, "pass" if v["passed"] else "FAIL",
                                       json.dumps(dict((a, b) for a, b in v.items() if a != "passed"),
                                                  default=str)[:400]))

    def f(x):
        return "n/a" if x is None or (isinstance(x, float) and not math.isfinite(x)) else "{:.3f}".format(x)

    def ci(j):
        j = j or {}
        return "{} [{}, {}]".format(f(j.get("est")), f(j.get("lo")), f(j.get("hi")))

    for model in ("fusion", "lidar"):
        res = r["models"].get(model) or {}
        out += ["", "## {} ({})".format(model, doc["spec_used"]["ckpt"].get(model, "")), "",
                "| arm | age cam ms | age LiDAR ms | lambda_lab | rows | lambda_hat | rows | folds | centre RMS m "
                "before / lam / forecast | reduction lam | reduction forecast |",
                "|---|---|---|---|---|---|---|---|---|---|---|"]
        ages = r["ages"].get(model) or {}
        for arm, d in res.items():
            a = ages.get(arm) or {}
            rms = d.get("centre_rms_m") or {}
            out.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} / {} / {} | {} | {} |".format(
                arm, f(a.get("cam_ms")), f(a.get("lidar_ms")), ci(d.get("lambda_lab")), d.get("rows_lab"),
                ci(d.get("lambda_hat")), d.get("rows_iv"), ", ".join(f(x) for x in d.get("lambda_hat_folds") or []),
                f(rms.get("before")), f(rms.get("lam")), f(rms.get("forecast")), ci(d.get("centre_reduction_lam")),
                ci(d.get("centre_reduction_forecast"))))
        for arm, d in res.items():
            out.append("- {} lambda_lab by LiDAR points {}: {}; by distance {}: {}; car / pedestrian / other: {}"
                       .format(arm, doc["spec_used"]["strata"]["npts_edges"],
                               ", ".join(ci(x) for x in d.get("lambda_lab_by_npts") or []),
                doc["spec_used"]["strata"]["dist_edges_m"], ", ".join(ci(x) for x in d.get("lambda_lab_by_dist") or []),
                ", ".join(ci(x) for x in d.get("lambda_lab_by_cls") or [])))
        edges = doc["spec_used"]["strata"].get("speed_edges_mps")
        if edges:
            lab = ["{}-{}".format(x, y) for x, y in zip(edges, edges[1:])] + [">{}".format(edges[-1])]
            out += ["", "### {} by speed (m/s; lambda_lab and centre errors by label speed, lambda_hat by the speed of "
                    "the velocity head)".format(model), "",
                    "| arm | speed | lambda_lab | rows | displacement RMS m | lambda_hat | rows "
                    "| centre RMS m before / lam (rows) | reduction lam |", "|---|---|---|---|---|---|---|---|---|"]

            def at(d, key, b):
                v = d.get(key) or []
                return v[b] if b < len(v) else None

            for arm, d in res.items():
                for b, name in enumerate(lab):
                    c = at(d, "centre_rms_by_speed", b) or {}
                    out.append("| {} | {} | {} | {} | {} | {} | {} | {} / {} ({}) | {} |".format(
                        arm, name, ci(at(d, "lambda_lab_by_speed", b)), at(d, "rows_lab_by_speed", b),
                        f(at(d, "disp_rms_by_speed_m", b)), ci(at(d, "lambda_hat_by_speed", b)),
                        at(d, "rows_iv_by_speed", b), f(c.get("before")), f(c.get("lam")), c.get("rows"),
                        ci(at(d, "centre_reduction_lam_by_speed", b))))
    if r["metrics"]:
        out += ["", "## nuScenes metrics (fallback keyframes keep their sync boxes)", "",
                "| job | mAP | NDS | mATE | mAVE | fallback keyframes |", "|---|---|---|---|---|---|"]
        for job in sorted(r["metrics"]):
            m = r["metrics"][job]
            out.append("| {} | {} | {} | {} | {} | {} |".format(job, f(m.get("mAP")), f(m.get("NDS")), f(m.get("mATE")),
                                                              f(m.get("mAVE")), r["fallback"].get(job)))
    return "\n".join(out) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--fusion", required=True)
    p.add_argument("--lidar", required=True)
    p.add_argument("--block", default="c1_v1", help="criteria block c1_vN (default c1_v1)")
    p.add_argument("--explore-config", default="config/explore.yaml")
    p.add_argument("--criteria", default="config/xcal_criteria.yaml")
    p.add_argument("--registration", default="")
    p.add_argument("--no-registration-check", action="store_true")
    p.add_argument("--skip-metric", action="store_true")
    p.add_argument("--out", default="")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--data", default="/root/autodl-tmp/paper11/data/nuscenes")
    a = p.parse_args(argv)
    if (a.no_registration_check or a.skip_metric) and os.environ.get("P11_LOCAL_TEST") != "1":
        say("[!] --no-registration-check and --skip-metric are allowed only with P11_LOCAL_TEST=1")
        return 2
    exp_path, crit_path = XB.resolve(a.explore_config), XB.resolve(a.criteria)
    if exp_path is None or crit_path is None:
        say("[!] config not found")
        return 2
    criteria = yaml.safe_load(open(crit_path, encoding="utf-8"))
    explore = yaml.safe_load(open(exp_path, encoding="utf-8"))
    spec = criteria.get(a.block)
    if not (a.block.startswith("c1_v") and a.block[4:].isdigit() and isinstance(spec, dict)):
        say("[!] --block must name a c1_vN block of the criteria, not {}".format(a.block))
        return 2
    reg, rc = XB.check_registration(a, explore.get("roots") or {}, crit_path, exp_path)
    if rc is not None:
        return rc
    level = float(criteria["statistics"]["level"])
    tag = "xc1_" if a.block == "c1_v1" else "xc1_{}_".format(a.block[3:])
    out = a.out or os.path.join(guard.P11_ROOT, "explore", "results", tag + time.strftime("%Y%m%d_%H%M%S"))
    if os.path.exists(out) and (not os.path.isdir(out) or os.listdir(out)):
        say("[!] {} exists and is not an empty folder".format(out))
        return 2
    out = guard.makedirs(out)
    models = dict(fusion=load_scenes(a.fusion), lidar=load_scenes(a.lidar))
    for name, sc in models.items():
        if not sc:
            say("[!] no shards for {}".format(name))
            return 2
        say("{}: {} scenes, {} keyframes, arms {}".format(name, len(sc), sum(len(s["tokens"]) for s in sc),
                                                           sc[0]["arms"]))
    t0 = time.time()
    res, ages, ckpts = {}, {}, {}
    for name, sc in models.items():
        res[name] = C.model_result(sc, spec, sc[0]["arms"], level)
        ckpts[name] = os.path.basename(sc[0].get("ckpt") or "")
        ages[name] = {}
        for arm in sc[0]["arms"]:
            col = sc[0]["arms"].index(arm)
            v = np.concatenate([s["ages"][:, col, :] for s in sc])
            v = v[np.all(np.isfinite(v), axis=1)]
            ages[name][arm] = dict(cam_ms=1e3 * float(np.median(v[:, 0])) if len(v) else None,
                                   lidar_ms=1e3 * float(np.median(v[:, 1])) if len(v) else None, n=int(len(v)))
        say("{} trust done ({:.0f} s)".format(name, time.time() - t0))
    metrics, failed, fallback = {}, {}, {}
    if not a.skip_metric:
        n_samples = 1 + max(int(s["sample_idx"].max()) for sc in models.values() for s in sc)
        jobs = {}
        for name, sc in models.items():
            jobs.update(eval_jobs(name, sc, res[name], n_samples))
        fallback = dict((j, v[3]) for j, v in jobs.items())
        flat, failed = run_metrics(jobs, out, os.path.abspath(a.data),
                                   os.path.join(os.path.abspath(a.data), "nuscenes_infos_val.pkl"), a.workers)
        for job, m in flat.items():
            model, arm, st = job.split("|")
            metrics.setdefault(model, {})["{}|{}".format(arm, st)] = m
    ep = C.endpoints(res.get("fusion", {}), res.get("lidar", {}), metrics, spec)
    flat_metrics = dict(("{}|{}".format(mo, k), v) for mo, d in metrics.items() for k, v in d.items())
    doc = XB._jsonable(dict(
        schema=C.SCHEMA, block=a.block, created=datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        registration=reg,
        criteria_sha256=XB.sha256_file(crit_path), spec_used=dict(spec, ckpt=ckpts),
        result=dict(models=res, ages=ages, metrics=flat_metrics, metric_failed=failed,
                    fallback=dict((k, v) for k, v in fallback.items()), endpoints=ep["endpoints"],
                    verdict=ep["verdict"])))
    with open(os.path.join(out, "xc1.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(doc, fh, indent=1)
    with open(os.path.join(out, "xc1.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(to_markdown(doc))
    say("block {}: verdict {}; written {}".format(a.block, ep["verdict"], out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
