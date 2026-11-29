"""Run the exploratory monitor P2 of the xcal pilot (not a gate) and write xmon.json and xmon.md (xcal contract
section 11, WP-C). The statistics are defined in xcal/monitor.py.

Run (from the code root, base python; x11.sh STAGE=xmon runs it in the background):
  python xscripts/xmon_run.py [--cells a,b] [--explore-config config/explore.yaml]
         [--criteria config/xcal_criteria.yaml] [--out DIR] [--workers N] [--recs a,b] [--registration DIR]
         [--no-registration-check]
--cells       analysis cells of explore.yaml (analysis_cells); default: every PKU analysis cell whose shard folder
              $P11_ROOT/<dumps>/<cell>/ holds *.npz shards. A named cell without shards is skipped with [!].
--explore-config, --criteria   default config/explore.yaml and config/xcal_criteria.yaml; a relative path is tried
              against the current folder, then the code root. The criteria must be schema xcal.criteria.v2
              (xcal.monitor.CRITERIA_SCHEMA, contract version 3); another version is refused.
--out         default $P11_ROOT/<roots.results>/xmon_<YYYYmmdd_HHMMSS>; an existing non-empty folder is refused.
--workers     processes over recordings and AP jobs; default min(32, cpu_count - 4), at least 1; 1 runs in-process.
--recs        optional comma list of canonical recording names (all recordings by default).
--registration DIR   registration folder; default the newest $P11_ROOT/<roots.registration>/xcal_*. Unless
              --no-registration-check (allowed only with P11_LOCAL_TEST=1) it is verified with
              xcal.freeze.verify(DIR, code root); a missing folder or any problem is refused with [!] and exit 1.
Each shard is read once in a worker (p11.schema.load_shard with xcal.monitor.SHARD_KEYS) and summarised by
xcal.monitor.recording_summary; a worker never raises: a failing recording (corrupt file, duplicate rows, duplicate
recording name) is reported with [!], excluded and listed under failed_recordings. Per cell the per-recording AP
tables are merged (exact) and mAP / AP50 get a recording jackknife (zero weights) in the same worker pool.
Writes xmon.json (schema xmon.v1; floats as plain JSON numbers, nan and inf as null) and xmon.md (English tables)
through p11.guard, never over an existing file. Status lines start with '[xmon]'; refusals '[xmon] [!] ...', exit 1.
Exit 0 when the files are written, also when some recordings failed.
"""
import argparse
import datetime
import glob
import hashlib
import importlib.util
import json
import math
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

TAG = "[xmon]"
SCHEMA = "xmon.v1"


def say(msg):
    print("{} {}".format(TAG, msg), flush=True)


def warn(msg):
    print("{} [!] {}".format(TAG, msg), flush=True)


def refuse(msg):
    warn(msg)
    return 1


def _load_xcal(name):
    """xcal.<name> as a package import; by file path when the package import fails (xcal/__init__.py missing)."""
    try:
        return importlib.import_module("xcal." + name)
    except ImportError:
        spec = importlib.util.spec_from_file_location("xcal_" + name, os.path.join(CODE, "xcal", name + ".py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod


M = _load_xcal("monitor")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve(path):
    """An absolute path as given; a relative one against the current folder, then the code root; None if missing."""
    if os.path.isabs(path):
        return path if os.path.isfile(path) else None
    for base in (os.getcwd(), CODE):
        p = os.path.join(base, path)
        if os.path.isfile(p):
            return os.path.abspath(p)
    return None


def default_workers():
    return max(1, min(32, (os.cpu_count() or 5) - 4))


def shard_paths(folder):
    """Sorted *.npz shards of a cell folder; hidden temp files (leading '.') are skipped."""
    return sorted(p for p in glob.glob(os.path.join(folder, "*.npz")) if not os.path.basename(p).startswith("."))


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--cells", default="", help="comma list of explore.yaml analysis cells (default: PKU cells with "
                                                "shards)")
    p.add_argument("--explore-config", default="config/explore.yaml")
    p.add_argument("--criteria", default="config/xcal_criteria.yaml")
    p.add_argument("--out", default="")
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--recs", default="", help="comma list of canonical recording names")
    p.add_argument("--registration", default="")
    p.add_argument("--no-registration-check", action="store_true")
    return p.parse_args(argv)


# --------------------------------------------------------------------------------------------- registration
def check_registration(a, roots, crit_path, exp_path):
    """(info, None) or (None, exit code). info: {dir, sha256sums_sha256, verified, criteria_matches_registration,
    explore_config_matches_registration}."""
    info = dict(dir=None, sha256sums_sha256=None, verified=False, criteria_matches_registration=None,
                explore_config_matches_registration=None)
    if a.no_registration_check:
        warn("registration not checked (--no-registration-check, P11_LOCAL_TEST=1)")
        return info, None
    freeze = _load_xcal("freeze")
    reg_root = os.path.join(guard.P11_ROOT, roots.get("registration", "explore/registration"))
    reg = a.registration or freeze.newest(reg_root)
    if not reg or not os.path.isdir(reg):
        return None, refuse("no registration folder ({}): freeze the criteria first (x11.sh STAGE=xfreeze, then "
                            "xstamp)".format(a.registration or os.path.join(reg_root, "xcal_*")))
    reg = os.path.abspath(reg)
    ok, problems = freeze.verify(reg, CODE)
    if not ok:
        for pr in problems:
            warn("registration {}: {}".format(os.path.basename(reg), pr))
        return None, refuse("registration {} does not verify against {} ({} problem(s)); no analysis "
                            "run".format(reg, CODE, len(problems)))
    info.update(dir=reg, verified=True)
    sums = os.path.join(reg, "SHA256SUMS")
    if os.path.isfile(sums):
        info["sha256sums_sha256"] = sha256_file(sums)
    for key, path, name in (("criteria_matches_registration", crit_path, "xcal_criteria.yaml"),
                            ("explore_config_matches_registration", exp_path, "explore.yaml")):
        frozen = os.path.join(reg, name)
        same = os.path.isfile(frozen) and sha256_file(frozen) == sha256_file(path)
        info[key] = bool(same)
        if not same:
            warn("{} differs from the frozen copy {}".format(path, frozen))
    say("registration {} verified (SHA256SUMS sha256 {})".format(reg, info["sha256sums_sha256"]))
    return info, None


# --------------------------------------------------------------------------------------------- cells
def select_cells(a, analysis_cells):
    """([(cell, dataset, host, folder, paths)], skipped {cell: reason}) or (None, exit code)."""
    def folder_of(cell):
        c = analysis_cells[cell] or {}
        return os.path.join(guard.P11_ROOT, str(c.get("dumps", "explore/dumps")), cell)

    recs = set(x.strip() for x in a.recs.split(",") if x.strip()) if a.recs else None
    names = [c.strip() for c in a.cells.split(",") if c.strip()] if a.cells else None
    if names is not None:
        unknown = [c for c in names if c not in analysis_cells]
        if unknown:
            return None, refuse("unknown cells {}; analysis cells in the explore config: {}".format(
                unknown, sorted(analysis_cells)))
    else:
        names = sorted(c for c in analysis_cells if str((analysis_cells[c] or {}).get("dataset")) == "pku")
    out, skipped = [], {}
    for cell in names:
        c = analysis_cells[cell] or {}
        folder = folder_of(cell)
        paths = shard_paths(folder)
        if recs is not None:
            paths = [p for p in paths if A.canonical_rec(p) in recs]
        if not paths:
            skipped[cell] = "no shards in {}".format(folder) + (" for --recs" if recs is not None else "")
            if a.cells:
                warn("{}: {}".format(cell, skipped[cell]))
            continue
        ds = str(c.get("dataset"))
        out.append((cell, ds, str(c.get("host", "")), folder, paths))
    if not out:
        return None, refuse("no analysis cell with shards ({})".format("; ".join(
            "{}: {}".format(k, v) for k, v in sorted(skipped.items())) or "no cells"))
    return (out, skipped), None


# --------------------------------------------------------------------------------------------- workers
def _recording_task(task):
    """Worker: load one shard and summarise it; never raises."""
    cell, path, dataset, criteria = task
    t0 = time.time()
    try:
        sh = schema.load_shard(path, keys=M.SHARD_KEYS)
        res = M.recording_summary(sh, dataset, criteria)
        res.update(ok=True, error=None)
    except Exception:  # a worker reports, the parent excludes the recording
        res = dict(ok=False, error=traceback.format_exc(), rec=A.canonical_rec(path))
    res.update(cell=cell, path=path, file=os.path.basename(path), seconds=time.time() - t0)
    return res


def _ap_task(job):
    """Worker: AP and leave-one-recording-out AP of merged tables; never raises."""
    cell, key, tables = job
    try:
        return cell, key, M.ap_jackknife(tables), None
    except Exception:
        return cell, key, None, traceback.format_exc()


def _imap(pool, fn, tasks):
    if pool is None:
        for t in tasks:
            yield fn(t)
    else:
        for r in pool.imap(fn, tasks, chunksize=1):
            yield r


def _last_line(text):
    lines = [x for x in str(text).strip().splitlines() if x.strip()]
    return lines[-1] if lines else str(text)


# --------------------------------------------------------------------------------------------- output
def _jsonable(o):
    if isinstance(o, dict):
        return dict((str(k), _jsonable(v)) for k, v in o.items())
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        x = float(o)
        return x if math.isfinite(x) else None
    return o


def _num(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _fiv(iv, nd=3, scale=1.0, show_n=True):
    """'est [lo, hi] n=..' of an interval dict (after _jsonable); 'n/a' without an estimate."""
    if not iv:
        return "n/a"
    est = _num(iv.get("est"))
    tail = " n={}".format(iv["n"]) if show_n and iv.get("n") is not None else ""
    if est is None:
        return "n/a" + tail
    s = "{:.{}f}".format(est * scale, nd)
    lo, hi = _num(iv.get("lo")), _num(iv.get("hi"))
    if iv.get("status") == "ok" and lo is not None and hi is not None:
        s += " [{:.{}f}, {:.{}f}]".format(lo * scale, nd, hi * scale, nd)
    else:
        s += " (insufficient)"
    return s + tail


def to_markdown(doc):
    L = ["# xmon: exploratory monitor P2 of the xcal pilot (not a gate)", ""]
    reg = doc["registration"]
    L.append("Created {}; code root `{}`; workers {}.".format(doc["created"], doc["code_root"], doc["workers"]))
    if reg.get("verified"):
        L.append("Registration `{}` verified (SHA256SUMS sha256 `{}`).".format(reg["dir"], reg["sha256sums_sha256"]))
    else:
        L.append("Registration not checked (local test run).")
    L.append("Criteria sha256 `{}`; explore config sha256 `{}`.".format(doc["criteria_sha256"],
                                                                        doc["explore_config_sha256"]))
    L += ["", "Paired AUROC = mean over pairs of 1[x_sync > x_lag] + 0.5 * 1[x_sync = x_lag] (0.5 = blind; above 0.5 "
          "= the stale frame lowers the signal); moving objects (label rho over the lag >= 0.10), fast = rho / k >= "
          "the dataset's fast threshold. AP in points (x100). Lag in ms (positive = box behind the label along the "
          "motion; population: objects moving at k = 1). Intervals: delete-one-recording jackknife-t, level {}."
          .format(doc["settings_level"]), ""]
    L += ["## Cells", "", "| cell | role | dataset | host | mode | stride | ks | interval ms | recordings | failed |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for cell, d in doc["cells"].items():
        L.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
            cell, d.get("role"), d.get("dataset"), d.get("host"), d.get("mode"), d.get("stride"), d.get("ks"),
            d.get("interval_ms"), d.get("n_recordings"), len(d.get("failed_recordings") or [])))
    for cell, d in doc["cells"].items():
        L += ["", "## {}".format(cell), ""]
        if not d.get("n_recordings"):
            L.append("No recording could be read.")
            continue
        L += ["### Confidence monitors (paired AUROC)", "",
              "| k | stratum | " + " | ".join(M.SIGNALS) + " |", "|---|---|" + "---|" * len(M.SIGNALS)]
        for kk, byst in d["confidence"].items():
            for s, sig in byst.items():
                L.append("| {} | {} | {} |".format(kk, s, " | ".join(_fiv(sig.get(x)) for x in M.SIGNALS)))
        L += ["", "### AP by frame age (points)", "", "| age | mAP | AP50 | mAP - sync | AP50 - sync | images |",
              "|---|---|---|---|---|---|"]
        for a, ap in d["ap_by_age"].items():
            if not ap:
                L.append("| {} | n/a | n/a | | | |".format(a))
                continue
            L.append("| {} | {} | {} | {} | {} | {} |".format(
                a, _fiv(ap.get("mAP"), 1, 100.0), _fiv(ap.get("AP50"), 1, 100.0),
                _fiv(ap.get("mAP_minus_sync"), 1, 100.0) if ap.get("mAP_minus_sync") else "",
                _fiv(ap.get("AP50_minus_sync"), 1, 100.0) if ap.get("AP50_minus_sync") else "", ap.get("n_images")))
        L += ["", "### Two-clock scenarios (age = L + frame index mod m)", "",
              "| scenario | decision times per age | mAP | AP50 | lag_abs_ms | lag_ms | rows | note |",
              "|---|---|---|---|---|---|---|---|"]
        for key, sc in d["two_clock"].items():
            note = "ages {} never occur".format(sc["ages_missing"]) if sc.get("ages_missing") else ""
            L.append("| {} | {} | {} | {} | {} | {} | {} | {} |".format(
                key, ", ".join("{}: {}".format(a, n) for a, n in sc["age_counts"].items()),
                _fiv(sc.get("mAP"), 1, 100.0), _fiv(sc.get("AP50"), 1, 100.0), _fiv(sc.get("lag_abs_ms"), 2),
                _fiv(sc.get("lag_ms"), 2, show_n=False), sc.get("n_rows"), note))
        L += ["", "### New-object recall (first labelled after the lag-k frame)", "",
              "| k | new objects | recall sync | recall lag | lag - sync |", "|---|---|---|---|---|"]
        for kk, r in d["new_object_recall"].items():
            L.append("| {} | {} | {} | {} | {} |".format(kk, r["n_new"], _fiv(r["recall_sync"], show_n=False),
                                                          _fiv(r["recall_lag"], show_n=False),
                                                          _fiv(r["lag_minus_sync"], show_n=False)))
        dg = d.get("diag") or {}
        L += ["", "Diagnostics: " + ", ".join("{} {}".format(k, v) for k, v in sorted(dg.items())
                                              if not isinstance(v, (dict, list)))]
        if dg.get("measure_skipped"):
            L.append("measure() skipped: " + ", ".join("{} {}".format(k, v)
                                                       for k, v in sorted(dg["measure_skipped"].items())))
        if dg.get("missing_passes"):
            L.append("Passes missing in some recordings: {}".format(dg["missing_passes"]))
        if dg.get("recordings_with_other_ks_stride_or_mode"):
            L.append("Recordings with other ks, stride or mode: {}".format(
                dg["recordings_with_other_ks_stride_or_mode"]))
    L += ["", "## Rankings per scenario", "", "AP50: higher first; lag: lag_abs_ms, lower first. Changes are relative "
          "to {} on the cells ranked in both.".format(M.BASE_SCENARIO), "",
          "| scenario | by AP50 | changed | by lag | changed |", "|---|---|---|---|---|"]
    for key, rk in doc["rankings"].items():
        ch = doc["ranking_changes"].get(key) or {}

        def cfmt(c):
            if not c:
                return "base" if key == M.BASE_SCENARIO else ""
            if not c.get("changed"):
                return "no"
            return "yes: swapped {}".format("; ".join("{} / {}".format(x, y) for x, y in c.get("swapped_pairs", [])))
        L.append("| {} | {} | {} | {} | {} |".format(key, " > ".join(rk["AP50"]["order"]) or "n/a",
                                                     cfmt(ch.get("AP50")), " < ".join(rk["lag"]["order"]) or "n/a",
                                                     cfmt(ch.get("lag"))))
    failed = [(c, f) for c, d in doc["cells"].items() for f in (d.get("failed_recordings") or [])]
    if failed:
        L += ["", "## Failed recordings (excluded)", ""]
        for c, f in failed:
            L.append("- {}/{}: {}".format(c, f.get("file"), f.get("error_last_line")))
    if doc.get("cells_skipped"):
        L += ["", "## Skipped cells", ""]
        for c, why in sorted(doc["cells_skipped"].items()):
            L.append("- {}: {}".format(c, why))
    return "\n".join(L) + "\n"


# --------------------------------------------------------------------------------------------- main
def main(argv=None):
    t_start = time.time()
    a = parse_args(argv)
    if a.workers is not None and a.workers < 1:
        return refuse("--workers must be at least 1")
    workers = a.workers or default_workers()
    if a.no_registration_check and os.environ.get("P11_LOCAL_TEST") != "1":
        return refuse("--no-registration-check is allowed only with P11_LOCAL_TEST=1 (local tests)")
    exp_path, crit_path = resolve(a.explore_config), resolve(a.criteria)
    if exp_path is None:
        return refuse("explore config {} not found".format(a.explore_config))
    if crit_path is None:
        return refuse("criteria file {} not found".format(a.criteria))
    try:
        with open(exp_path, encoding="utf-8") as f:
            explore = yaml.safe_load(f)
        with open(crit_path, encoding="utf-8") as f:
            criteria = yaml.safe_load(f)
    except (OSError, yaml.YAMLError) as e:
        return refuse("cannot read the configs: {}".format(e))
    if not isinstance(explore, dict) or not isinstance(explore.get("analysis_cells"), dict):
        return refuse("{} has no analysis_cells mapping".format(exp_path))
    if not isinstance(criteria, dict):
        return refuse("{} is not a YAML mapping".format(crit_path))
    if criteria.get("schema") != M.CRITERIA_SCHEMA:
        return refuse("{} is schema {!r}; the monitor reads {} only (contract version 3)".format(
            crit_path, criteria.get("schema"), M.CRITERIA_SCHEMA))
    analysis_cells = explore["analysis_cells"]
    roots = explore.get("roots") or {}
    reg, rc = check_registration(a, roots, crit_path, exp_path)
    if rc is not None:
        return rc
    sel, rc = select_cells(a, analysis_cells)
    if rc is not None:
        return rc
    cells, skipped = sel
    datasets = sorted(set(ds for _, ds, _, _, _ in cells))
    try:
        sets = dict((ds, M.settings(criteria, ds)) for ds in datasets)
    except (KeyError, TypeError, ValueError) as e:
        return refuse("the criteria lack a key the monitor reads ({!r}) for datasets {}".format(e, datasets))
    out = a.out or os.path.join(guard.P11_ROOT, roots.get("results", "explore/results"),
                                "xmon_" + time.strftime("%Y%m%d_%H%M%S"))
    if os.path.exists(out) and (not os.path.isdir(out) or os.listdir(out)):
        return refuse("{} exists and is not an empty folder; choose a new --out".format(out))
    try:
        out = guard.makedirs(out)
    except guard.GuardError as e:
        return refuse(str(e))
    say("cells {}; {} recording(s); workers {}; out {}".format(
        ", ".join(c for c, _, _, _, _ in cells), sum(len(p) for _, _, _, _, p in cells), workers, out))

    tasks = [(cell, p, ds, criteria) for cell, ds, _, _, paths in cells for p in paths]
    pool = None
    if workers > 1 and len(tasks) > 1:
        pool = multiprocessing.Pool(processes=min(workers, len(tasks)))
    try:
        per_cell = dict((c, {"ok": [], "failed": []}) for c, _, _, _, _ in cells)
        for res in _imap(pool, _recording_task, tasks):
            slot = per_cell[res["cell"]]
            if res["ok"] and any(r["rec"] == res["rec"] for r in slot["ok"]):
                res = dict(res, ok=False, error="duplicate recording {} (another shard of this cell has the same "
                                                "canonical name)".format(res["rec"]))
            if res["ok"]:
                slot["ok"].append(res)
                say("{}/{} done ({:.1f} s)".format(res["cell"], res["rec"], res["seconds"]))
            else:
                slot["failed"].append(res)
                warn("{}/{}: failed and excluded: {}".format(res["cell"], res["file"], _last_line(res["error"])))
        jobs = []
        for cell, _, _, _, _ in cells:
            per_cell[cell]["ok"].sort(key=lambda r: r["rec"])
            for key, tables in M.cell_tables(per_cell[cell]["ok"]).items():
                if tables is not None:
                    jobs.append((cell, key, tables))
            for r in per_cell[cell]["ok"] + per_cell[cell]["failed"]:
                r["ap_tables"] = {}  # merged into jobs; per-recording copies are no longer needed
        ap_res = dict((c, {}) for c, _, _, _, _ in cells)
        for cell, key, res, err in _imap(pool if len(jobs) > 1 else None, _ap_task, jobs):
            if err is not None:
                warn("{}: AP of {} failed: {}".format(cell, key, _last_line(err)))
                continue
            ap_res[cell][key] = res
        del jobs
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    cell_docs = {}
    for cell, ds, host, folder, paths in cells:
        ok, failed = per_cell[cell]["ok"], per_cell[cell]["failed"]
        doc = dict(dataset=ds, host=host, role=M.cell_role(criteria, cell), shards_dir=folder, n_shards=len(paths))
        doc.update(M.cell_summary(ok, ap_res[cell], ds, criteria))
        doc["failed_recordings"] = [dict(file=f["file"], rec=f.get("rec"), error_last_line=_last_line(f["error"]),
                                         error="\n".join(str(f["error"]).strip().splitlines()[-20:]))
                                    for f in failed]
        if not ok:
            warn("{}: no recording could be read".format(cell))
        cell_docs[cell] = doc
    rk, ch = M.rankings(dict((c, d) for c, d in cell_docs.items() if d.get("n_recordings")))
    level = sets[datasets[0]]["level"]
    result = dict(schema=SCHEMA, created=datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
                  code_root=CODE, registration=reg, criteria=crit_path, criteria_sha256=sha256_file(crit_path),
                  explore_config=exp_path, explore_config_sha256=sha256_file(exp_path), workers=workers,
                  recs_filter=sorted(set(x.strip() for x in a.recs.split(",") if x.strip())) if a.recs else None,
                  settings=sets, settings_level=level,
                  definitions=dict(
                      auroc="mean over pairs of 1[x_sync > x_lag] + 0.5 * 1[x_sync == x_lag]; 0.5 = blind",
                      signals=dict(objectness="row objectness (pairs with nan skipped)",
                                   top_prob="row max p / sum p", neg_entropy="row sum p log p of p / sum p",
                                   det_score="score of the sync detection vs its lag-k partner (contract 3.2)",
                                   det_score_or_miss="as det_score; a sync detection without partner has lag score 0"),
                      population="moving: measure() lag-k row rho >= min_rho; fast: also rho / k >= fast_rho_int",
                      two_clock="age a(t) = L + (lab_frame_idx[t] mod m); lag = -par / max(speed, 1e-9) of the k = "
                                "a(t) row, age 0: -par_sync / max(speed, 1e-9) of the k = 1 row; objects moving at "
                                "k = 1",
                      new_objects="track first label time > lab_frame_us[lab_frame_idx[t] - k] + 2 ms; recall at IoU "
                                  ">= label.association.fallback_iou (0.5), det_score >= score_min, class-agnostic "
                                  "unique matching"),
                  cells=cell_docs, cells_skipped=skipped, rankings=rk, ranking_changes=ch,
                  seconds=time.time() - t_start)
    doc = _jsonable(result)
    try:
        guard.atomic_write_text(os.path.join(out, "xmon.json"), json.dumps(doc, indent=1, allow_nan=False) + "\n")
        guard.atomic_write_text(os.path.join(out, "xmon.md"), to_markdown(doc))
    except guard.GuardError as e:
        return refuse(str(e))
    n_failed = sum(len(per_cell[c]["failed"]) for c in per_cell)
    say("wrote {}: xmon.json, xmon.md ({} cell(s), {} failed recording(s), {:.0f} s)".format(
        out, len(cell_docs), n_failed, time.time() - t_start))
    return 0


if __name__ == "__main__":
    sys.exit(main())
