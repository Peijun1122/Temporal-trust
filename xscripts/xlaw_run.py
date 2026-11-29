"""Frame-trust law (criteria block law_v1; xcal/law.py): fit lambda = 1 / (1 + E[L^2] r^2 / sigma^2) on the CAFR PKU
schedule cells and predict the label-free trust of every cell with a known training schedule. Exploratory.

Run (from the code root, base python): python xscripts/xlaw_run.py [--cells a,b] [--explore-config ...]
  [--criteria ...] [--out DIR] [--workers N] [--registration DIR] [--no-registration-check]
Arguments, registration check and output rules as xscripts/xbase_run.py (whose helpers it loads). Writes xlaw.json
(schema xlaw.v1) and xlaw.md. Status lines '[xlaw]'.
"""
import datetime
import importlib.util
import json
import multiprocessing
import os
import sys
import time
import traceback

import numpy as np
import yaml

CODE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, CODE)
from p11 import analysis as A  # noqa: E402
from p11 import guard, schema  # noqa: E402
from xcal import aprec as AP  # noqa: E402
from xcal import law as L  # noqa: E402

_spec = importlib.util.spec_from_file_location("xbase_run_helpers", os.path.join(CODE, "xscripts", "xbase_run.py"))
XB = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(XB)
TAG = "[xlaw]"


def say(msg):
    print("{} {}".format(TAG, msg), flush=True)


def refuse(msg):
    print("{} [!] {}".format(TAG, msg), flush=True)
    return 1


def _task(t):
    cell, path, params, k = t
    try:
        sh = schema.load_shard(path, keys=AP.FREE_KEYS)
        return cell, A.canonical_rec(str(sh["meta"]["rec"])), L.row_hist(sh, params, k), None
    except Exception:
        return cell, os.path.basename(path), None, traceback.format_exc()


def to_markdown(doc):
    out = ["# Frame-trust law (law_v1, exploratory)", "", "Created {}.".format(doc["created"]), ""]
    for m, v in doc["result"]["models"].items():
        out.append("- {}: sigma {:.4f}, fit RMSE {:.3f}, leave-one-schedule-out RMSE {:.3f}, R2 {:.3f}".format(
            m, v["sigma"], v["fit_rmse"], v["loso_rmse"], v["loso_r2"] if v["loso_r2"] is not None else float("nan")))
    out += ["", "| cell | E[L^2] | rows | lambda_hat | M2 (all) | M2 (leave out) | M1 | trust by rho bin |",
            "|---|---|---|---|---|---|---|---|"]
    for c, d in doc["result"]["cells"].items():
        def f(x):
            return "n/a" if x is None else "{:.3f}".format(x)
        out.append("| {} | {} | {} | {} | {} | {} | {} | {} |".format(
            c, f(d["e_l2"]), int(d["rows"]), f(d["lambda_hat"]), f(d["pred_M2"]), f(d.get("pred_M2_loso")),
            f(d["pred_M1"]), ", ".join(f(x) for x in d["lambda_by_rho_bin"])))
    return "\n".join(out) + "\n"


def main(argv=None):
    a = XB.parse_args(argv)
    if a.no_registration_check and os.environ.get("P11_LOCAL_TEST") != "1":
        return refuse("--no-registration-check is allowed only with P11_LOCAL_TEST=1")
    exp_path, crit_path = XB.resolve(a.explore_config), XB.resolve(a.criteria)
    if exp_path is None or crit_path is None:
        return refuse("config not found")
    explore = yaml.safe_load(open(exp_path, encoding="utf-8"))
    criteria = yaml.safe_load(open(crit_path, encoding="utf-8"))
    spec = criteria.get("law_v1")
    if not isinstance(spec, dict):
        return refuse("the criteria have no law_v1 block")
    reg, rc = XB.check_registration(a, explore.get("roots") or {}, crit_path, exp_path)
    if rc is not None:
        return rc
    an = explore["analysis_cells"]
    schedules = dict((c, (list(v[0]), list(v[1]))) for c, v in (spec.get("schedules") or {}).items())
    want = [c.strip() for c in a.cells.split(",") if c.strip()] if a.cells else sorted(schedules)
    cells = []
    for c in want:
        if c not in an or c not in schedules:
            continue
        folder = os.path.join(guard.P11_ROOT, str(an[c].get("dumps", "explore/dumps")), c)
        paths = XB.shard_paths(folder)
        if paths:
            cells.append((c, str(an[c]["dataset"]), paths))
        else:
            say("{}: no shards, skipped".format(c))
    if not cells:
        return refuse("no cell of law_v1 with shards")
    k = int(spec.get("k", 1))
    sets = dict((ds, AP.settings(criteria, ds)) for ds in set(d for _, d, _ in cells))
    out = a.out or os.path.join(guard.P11_ROOT, "explore", "results", "xlaw_" + time.strftime("%Y%m%d_%H%M%S"))
    if os.path.exists(out) and (not os.path.isdir(out) or os.listdir(out)):
        return refuse("{} exists and is not an empty folder".format(out))
    out = guard.makedirs(out)
    tasks = [(c, p, sets[d]["params"], k) for c, d, paths in cells for p in paths]
    workers = a.workers or XB.default_workers()
    hists, failed = dict((c, []) for c, _, _ in cells), []
    pool = multiprocessing.Pool(min(workers, len(tasks))) if workers > 1 and len(tasks) > 1 else None
    try:
        it = pool.imap(_task, tasks, chunksize=1) if pool else map(_task, tasks)
        for cell, rec, h, err in it:
            if err:
                failed.append({"cell": cell, "rec": rec, "error": err.strip().splitlines()[-1]})
                say("[!] {}/{} failed: {}".format(cell, rec, failed[-1]["error"]))
            else:
                hists[cell].append(h)
    finally:
        if pool:
            pool.close()
            pool.join()
    pooled = dict((c, L.pool(h)) for c, h in hists.items() if h)
    groups = dict((c, str(g)) for c, g in (spec.get("groups") or {}).items())
    res = L.evaluate(pooled, schedules, [c for c in spec.get("fit_cells") or [] if c in pooled], groups)
    doc = XB._jsonable(dict(schema=L.SCHEMA, created=datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
                            registration=reg, criteria_sha256=XB.sha256_file(crit_path), spec=spec, result=res,
                            failed=failed))
    guard.atomic_write_text(os.path.join(out, "xlaw.json"), json.dumps(doc, indent=1, allow_nan=False) + "\n")
    guard.atomic_write_text(os.path.join(out, "xlaw.md"), to_markdown(doc))
    for m, v in res["models"].items():
        say("{}: sigma {:.4f}, leave-one-schedule-out RMSE {:.3f}".format(m, v["sigma"], v["loso_rmse"]))
    say("wrote {}: xlaw.json, xlaw.md".format(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
