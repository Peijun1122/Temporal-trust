"""Analysis C2: UniTR's trust in each sensor under stale inputs, from the shards of
hosts/unitr/probe_unitr.py, judged by the criteria block c2_unitr (frozen and time-stamped before the probes).

  python xscripts/xc2_run.py --shards <shard dir> [--block c2_unitr] [--registration DIR] [--out DIR] [--workers N]
                             [--acceptance FILE] [--skip-metric] [--no-registration-check]
  (--skip-metric and --no-registration-check only with P11_LOCAL_TEST=1)

Trust and centre errors: xcal/c1.py with the endpoints of xcal/c2.py (numpy). nuScenes mAP and NDS of every arm and
correction state: UniTR's own evaluation (pcdet's nuscenes_utils.transform_det_annos_to_nusc_annos and the devkit's
NuScenesEval with detection_cvpr_2019, as UniTR's NuScenesDataset.evaluation), one process per evaluation (run with the
UniTR environment). A keyframe without the history an arm needs (start of a scene) keeps its sync boxes in that arm's
evaluation, as in C1; the count is reported. --acceptance adds the acceptance of the synchronous setting
(hosts/unitr/acceptance.py) to the report. Writes xc2.json (schema xc2.v1) and xc2.md below
$P11_ROOT/explore/results/xc2_<time> unless --out is given.
"""
import argparse
import contextlib
import datetime
import importlib.util
import json
import math
import multiprocessing
import os
import shutil
import sys
import time
import traceback

import numpy as np
import yaml

CODE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, CODE)
from p11 import guard  # noqa: E402
from xcal import c1 as C  # noqa: E402
from xcal import c2 as C2  # noqa: E402


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(CODE, *rel.split("/")))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


XB = _load("xbase_run_helpers", "xscripts/xbase_run.py")   # registration check, json helpers
X1 = _load("xc1_run_helpers", "xscripts/xc1_run.py")       # shard loader and the evaluation jobs of C1


def say(msg):
    print("[xc2] " + msg, flush=True)


def tokens_by_index(scenes, n_samples):
    """Sample token per val index from the shards; None where no shard holds the keyframe."""
    tok = [None] * n_samples
    for sc in scenes:
        for t, i in zip(sc["tokens"], sc["sample_idx"]):
            tok[int(i)] = str(t)
    return tok


def det_annos(off, boxes, scores, labels, tokens, classes=C.CLASSES):
    """UniTR's det_annos (as its generate_prediction_dicts makes them) of one evaluation: per val index the boxes
    (x, y, z centre, dx, dy, dz, heading, vx, vy; keyframe LiDAR frame), scores, 1-based labels, class names and the
    sample token. Labels outside the classes are dropped."""
    names = np.array(classes)
    out = []
    for i, tok in enumerate(tokens):
        b, e = int(off[i]), int(off[i + 1])
        lab = np.asarray(labels[b:e], dtype=np.int64)
        keep = (lab >= 0) & (lab < len(classes))
        out.append(dict(name=names[lab[keep]], score=np.asarray(scores[b:e], dtype=np.float32)[keep],
                        boxes_lidar=np.asarray(boxes[b:e], dtype=np.float32)[keep], pred_labels=lab[keep] + 1,
                        metadata=dict(token=str(tok))))
    return out


def summary_short(s):
    """mAP, NDS, the five true-positive errors and the per-class AP (0..1) of the devkit's metrics summary."""
    out = dict(mAP=float(s["mean_ap"]), NDS=float(s["nd_score"]))
    tp = s.get("tp_errors") or {}
    for key, name in (("trans_err", "mATE"), ("scale_err", "mASE"), ("orient_err", "mAOE"), ("vel_err", "mAVE"),
                      ("attr_err", "mAAE")):
        if key in tp:
            out[name] = float(tp[key])
    for cls, v in (s.get("mean_dist_aps") or {}).items():
        out["{}_AP".format(cls)] = float(v)
    return out


def _eval_worker(args):
    job, path, data_root, unitr, log = args
    work = os.path.splitext(path)[0] + "_eval"
    with open(log, "w", encoding="utf-8") as fh, contextlib.redirect_stdout(fh), contextlib.redirect_stderr(fh):
        try:
            if unitr and os.path.isdir(unitr) and unitr not in sys.path:
                sys.path.insert(0, unitr)
            from nuscenes.eval.detection.config import config_factory
            from nuscenes.eval.detection.evaluate import NuScenesEval
            from nuscenes.nuscenes import NuScenes
            from pcdet.datasets.nuscenes import nuscenes_utils
            with np.load(path, allow_pickle=False) as z:
                annos = det_annos(z["offsets"], z["boxes"], z["scores"], z["labels"], [str(t) for t in z["tokens"]])
            nusc = NuScenes(version="v1.0-trainval", dataroot=data_root, verbose=False)
            res = nuscenes_utils.transform_det_annos_to_nusc_annos(annos, nusc)
            res["meta"] = dict(use_camera=True, use_lidar=True, use_radar=False, use_map=False, use_external=False)
            os.makedirs(work, exist_ok=True)
            res_path = os.path.join(work, "results_nusc.json")
            with open(res_path, "w") as f:
                json.dump(res, f)
            ev = NuScenesEval(nusc, config=config_factory("detection_cvpr_2019"), result_path=res_path,
                              eval_set="val", output_dir=work, verbose=False)
            return job, summary_short(ev.main(plot_examples=0, render_curves=False)), None
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            return job, None, "{}: {}".format(type(e).__name__, e)
        finally:
            shutil.rmtree(work, ignore_errors=True)   # the result json of a full val run is about 300 MB


def run_metrics(jobs, tokens, out, data_root, unitr, workers):
    tmp = guard.makedirs(os.path.join(out, "metric_jobs"))
    tasks = []
    for job, (B, S, L, _) in jobs.items():
        off = np.concatenate([[0], np.cumsum([len(x) for x in S])]).astype(np.int64)
        path = os.path.join(tmp, job.replace("|", "__") + ".npz")
        np.savez(path, offsets=off, boxes=np.concatenate(B).astype(np.float32),
                 scores=np.concatenate(S).astype(np.float32), labels=np.concatenate(L).astype(np.int16),
                 tokens=np.array(tokens))
        tasks.append((job, path, data_root, unitr, path[:-4] + ".log"))
    metrics, failed = {}, {}
    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(max(1, min(workers, len(tasks))), maxtasksperchild=1) as pool:   # one evaluation per process
        for job, m, err in pool.imap_unordered(_eval_worker, tasks):
            if err:
                failed[job] = err
                say("[!] metric {} failed: {}".format(job, err))
            else:
                metrics[job] = m
                say("metric {}: mAP {:.4f}, NDS {:.4f}".format(job, m["mAP"], m["NDS"]))
    for path in [t[1] for t in tasks]:
        if os.path.exists(path):
            os.remove(path)
    return metrics, failed


def to_markdown(doc):
    r = doc["result"]
    out = ["# xc2: trust of UniTR in each sensor under stale inputs (analysis C2, block {})".format(doc["block"]), "",
           "Created {}; registration {} (verified {}); criteria sha256 `{}`.".format(
               doc["created"], (doc["registration"] or {}).get("dir"), (doc["registration"] or {}).get("verified"),
               doc["criteria_sha256"]), "",
           "Verdict (C2-1 to C2-5): **{}**".format(r["verdict"]), ""]
    for k, v in r["endpoints"].items():
        out.append("- {}: {} {}".format(k, "pass" if v["passed"] else "FAIL",
                                       json.dumps(dict((a, b) for a, b in v.items() if a != "passed"),
                                                  default=str)[:400]))

    def f(x):
        return "n/a" if x is None or (isinstance(x, float) and not math.isfinite(x)) else "{:.3f}".format(x)

    def ci(j):
        j = j or {}
        return "{} [{}, {}]".format(f(j.get("est")), f(j.get("lo")), f(j.get("hi")))

    model = C2.MODEL
    res, ages, strata = r["models"].get(model) or {}, r["ages"].get(model) or {}, doc["spec_used"]["strata"]
    out += ["", "## {} ({})".format(model, doc["spec_used"]["ckpt"].get(model, "")), "",
            "| arm | age cam ms | age LiDAR ms | lambda_lab | rows | lambda_hat | rows | folds | centre RMS m "
            "before / lam / forecast | reduction lam | reduction forecast |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for arm, d in res.items():
        a = ages.get(arm) or {}
        rms = d.get("centre_rms_m") or {}
        out.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} / {} / {} | {} | {} |".format(
            arm, f(a.get("cam_ms")), f(a.get("lidar_ms")), ci(d.get("lambda_lab")), d.get("rows_lab"),
            ci(d.get("lambda_hat")), d.get("rows_iv"), ", ".join(f(x) for x in d.get("lambda_hat_folds") or []),
            f(rms.get("before")), f(rms.get("lam")), f(rms.get("forecast")), ci(d.get("centre_reduction_lam")),
            ci(d.get("centre_reduction_forecast"))))
    for arm, d in res.items():
        out.append("- {} lambda_lab by LiDAR points {}: {}; by distance {}: {}; car / pedestrian / other: {}".format(
            arm, strata["npts_edges"], ", ".join(ci(x) for x in d.get("lambda_lab_by_npts") or []),
            strata["dist_edges_m"], ", ".join(ci(x) for x in d.get("lambda_lab_by_dist") or []),
            ", ".join(ci(x) for x in d.get("lambda_lab_by_cls") or [])))
    edges = strata.get("speed_edges_mps")
    if edges:
        lab = ["{}-{}".format(x, y) for x, y in zip(edges, edges[1:])] + [">{}".format(edges[-1])]
        out += ["", "### {} by speed (m/s; lambda_lab and centre errors by label speed, lambda_hat by the speed of the "
                "velocity head)".format(model), "",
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
    acc = doc.get("acceptance") or {}
    if acc:
        out += ["", "Acceptance of the synchronous setting (UniTR's tools/test.py): mAP {} and NDS {} "
                "(published {} and {}).".format((acc.get("mAP") or {}).get("measured"),
                                                (acc.get("NDS") or {}).get("measured"),
                                                (acc.get("mAP") or {}).get("published"),
                                                (acc.get("NDS") or {}).get("published"))]
    if r["metrics"] or r["metric_failed"]:
        out += ["", "## nuScenes metrics (UniTR's evaluation; fallback keyframes keep their sync boxes)", "",
                "| job | mAP | NDS | mATE | mAVE | fallback keyframes |", "|---|---|---|---|---|---|"]
        for job in sorted(r["metrics"]):
            m = r["metrics"][job]
            out.append("| {} | {} | {} | {} | {} | {} |".format(job, f(m.get("mAP")), f(m.get("NDS")), f(m.get("mATE")),
                                                              f(m.get("mAVE")), r["fallback"].get(job)))
        for job, err in sorted(r["metric_failed"].items()):
            out.append("- {} failed: {}".format(job, err))
    return "\n".join(out) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--shards", required=True)
    p.add_argument("--block", default="c2_unitr", help="criteria block c2_* (default c2_unitr)")
    p.add_argument("--explore-config", default="config/explore.yaml")
    p.add_argument("--criteria", default="config/xcal_criteria.yaml")
    p.add_argument("--registration", default="")
    p.add_argument("--no-registration-check", action="store_true")
    p.add_argument("--skip-metric", action="store_true")
    p.add_argument("--out", default="")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--data", default="/root/autodl-tmp/paper11/data/nuscenes")
    p.add_argument("--unitr", default="/root/autodl-tmp/paper11/third_party/UniTR")
    p.add_argument("--acceptance", default="", help="acceptance.json of the synchronous setting (reported, not judged)")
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
    if not (a.block.startswith("c2_") and isinstance(spec, dict) and C2.MODEL in (spec.get("arms") or {})):
        say("[!] --block must name a c2_* block of the criteria with arms for {}, not {}".format(C2.MODEL, a.block))
        return 2
    reg, rc = XB.check_registration(a, explore.get("roots") or {}, crit_path, exp_path)
    if rc is not None:
        return rc
    level = float(criteria["statistics"]["level"])
    out = a.out or os.path.join(guard.P11_ROOT, "explore", "results", "xc2_" + time.strftime("%Y%m%d_%H%M%S"))
    if os.path.exists(out) and (not os.path.isdir(out) or os.listdir(out)):
        say("[!] {} exists and is not an empty folder".format(out))
        return 2
    scenes = X1.load_scenes(a.shards)
    if not scenes:
        say("[!] no shards in {}".format(a.shards))
        return 2
    arms, want = list(scenes[0]["arms"]), list(spec["arms"][C2.MODEL])
    if any(list(sc["arms"]) != arms for sc in scenes) or sorted(arms) != sorted(want):
        say("[!] the shards hold the arms {}, block {} names {}".format(arms, a.block, want))
        return 2
    out = guard.makedirs(out)
    say("{}: {} scenes, {} keyframes, arms {}".format(C2.MODEL, len(scenes), sum(len(s["tokens"]) for s in scenes),
                                                      arms))
    t0 = time.time()
    res = C.model_result(scenes, spec, arms, level)
    ages = {}
    for arm in arms:
        col = arms.index(arm)
        v = np.concatenate([s["ages"][:, col, :] for s in scenes])
        v = v[np.all(np.isfinite(v), axis=1)]
        ages[arm] = dict(cam_ms=1e3 * float(np.median(v[:, 0])) if len(v) else None,
                         lidar_ms=1e3 * float(np.median(v[:, 1])) if len(v) else None, n=int(len(v)))
    say("trust done ({:.0f} s)".format(time.time() - t0))
    metrics, failed, fallback = {}, {}, {}
    if not a.skip_metric:
        n_samples = 1 + max(int(s["sample_idx"].max()) for s in scenes)
        tokens = tokens_by_index(scenes, n_samples)
        lost = sum(t is None for t in tokens)
        if lost:
            failed["all"] = "{} of {} keyframes have no shard; the nuScenes evaluation needs every one".format(
                lost, n_samples)
            say("[!] " + failed["all"])
        else:
            jobs = X1.eval_jobs(C2.MODEL, scenes, res, n_samples)
            fallback = dict((j, v[3]) for j, v in jobs.items())
            flat, failed = run_metrics(jobs, tokens, out, os.path.abspath(a.data), os.path.abspath(a.unitr),
                                       a.workers)
            for job, m in flat.items():
                _, arm, st = job.split("|")
                metrics["{}|{}".format(arm, st)] = m
    ep = C2.endpoints_c2(res, metrics, spec)
    acc = None
    if a.acceptance:
        try:
            acc = json.load(open(a.acceptance, encoding="utf-8"))
        except (OSError, ValueError) as e:
            say("[!] acceptance {} not read ({})".format(a.acceptance, e))
    doc = XB._jsonable(dict(
        schema=C2.SCHEMA, block=a.block, created=datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        registration=reg, criteria_sha256=XB.sha256_file(crit_path),
        spec_used=dict(spec, ckpt={C2.MODEL: os.path.basename(scenes[0].get("ckpt") or "")}), acceptance=acc,
        result=dict(models={C2.MODEL: res}, ages={C2.MODEL: ages},
                    metrics=dict(("{}|{}".format(C2.MODEL, k), v) for k, v in metrics.items()),
                    metric_failed=failed, fallback=fallback, endpoints=ep["endpoints"], verdict=ep["verdict"])))
    with open(os.path.join(out, "xc2.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(doc, fh, indent=1)
    with open(os.path.join(out, "xc2.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(to_markdown(doc))
    say("block {}: verdict {}; written {}".format(a.block, ep["verdict"], out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
