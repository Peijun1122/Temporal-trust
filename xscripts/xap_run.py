"""Run the xap analysis of the xcal pilot (exploratory, not a gate) and write xap.json and xap.md: mAP and AP50 of
stale-frame detections (the lag-a pass: frames that are always a frames old) before and after the label-free box
correction, their difference and the recovered fraction (definitions in xcal/aprec.py).

Run (from the code root, base python; x11.sh STAGE=xap runs it in the background):
  python xscripts/xap_run.py [--cells a,b] [--explore-config config/explore.yaml]
         [--criteria config/xcal_criteria.yaml] [--out DIR] [--workers N] [--registration DIR]
         [--no-registration-check]
--cells       analysis cells of explore.yaml (analysis_cells); default: every analysis cell whose shard folder
              $P11_ROOT/<dumps>/<cell>/ holds *.npz shards. A named cell without shards is skipped with [!].
--explore-config, --criteria   default config/explore.yaml and config/xcal_criteria.yaml; a relative path is tried
              against the current folder, then the code root. The criteria must be schema xcal.criteria.v2
              (xcal.aprec.CRITERIA_SCHEMA, contract version 3); another version is refused.
--out         default $P11_ROOT/<roots.results>/xap_<YYYYmmdd_HHMMSS>; an existing non-empty folder is refused.
--workers     processes over recordings and AP jobs; default min(32, cpu_count - 4), at least 1; 1 runs in-process.
--registration DIR   registration folder; default the newest $P11_ROOT/<roots.registration>/xcal_*. Unless
              --no-registration-check (allowed only with P11_LOCAL_TEST=1) it is verified with
              xcal.freeze.verify(DIR, code root) before any shard is read; a missing folder or any problem is refused
              with [!] and exit 1.
Internal delay mu of a cell (frames): criteria correction_internal_delay_frames[cell], else the explore config's
analysis_cells.<cell>.internal_delay_frames, else 0; the source is recorded. Pass 1 reads every shard in a worker with
the keys of xcal.aprec.FREE_KEYS (no label object) and returns its label-free lambda sums; the parent fits the
cross-fitted frame-trust tables of every cell (xcal.aprec.fold_models: folds and seed of the criteria's
statistics.crossfit). Pass 2 reads every shard again (xcal.aprec.AP_KEYS), corrects every probed age with the table of
its fold and returns the AP tables of xcal.monitor before and after. Per cell, state and age the tables are merged and
mAP / AP50 get the recording jackknife in the same pool. A worker never raises: a failing recording (corrupt file,
duplicate recording name, ...) is reported with [!], excluded and listed under failed_recordings with its pass (a
recording that fails in pass 2 has entered the other fold's frame-trust table already).
Writes xap.json (schema xap.v2: per age also the variants of step 7; floats as plain JSON numbers, nan and inf as
null) and xap.md (English tables) once through p11.guard, never over an existing file. Status lines start with
'[xap]'; refusals '[xap] [!] ...', exit 1.
Exit 0 when the files are written, also when some recordings failed.
"""
import argparse
import datetime
import glob
import hashlib
import importlib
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
from xcal import aprec as AP  # noqa: E402
from xcal import monitor as M  # noqa: E402
from xcal import timing as TM  # noqa: E402

TAG = "[xap]"


def say(msg):
    print("{} {}".format(TAG, msg), flush=True)


def warn(msg):
    print("{} [!] {}".format(TAG, msg), flush=True)


def refuse(msg):
    warn(msg)
    return 1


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
    p.add_argument("--cells", default="", help="comma list of explore.yaml analysis cells (default: every cell with "
                                                "shards)")
    p.add_argument("--explore-config", default="config/explore.yaml")
    p.add_argument("--criteria", default="config/xcal_criteria.yaml")
    p.add_argument("--out", default="")
    p.add_argument("--workers", type=int, default=None)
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
    try:
        freeze = importlib.import_module("xcal.freeze")
    except Exception as e:  # noqa: BLE001 - no freeze module means no verification
        return None, refuse("xcal/freeze.py cannot be loaded ({}: {}): no verified registration".format(
            type(e).__name__, e))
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
    names = [c.strip() for c in a.cells.split(",") if c.strip()] if a.cells else None
    if names is not None:
        unknown = [c for c in names if c not in analysis_cells]
        if unknown:
            return None, refuse("unknown cells {}; analysis cells in the explore config: {}".format(
                unknown, sorted(analysis_cells)))
    else:
        names = sorted(analysis_cells)
    out, skipped = [], {}
    for cell in names:
        c = analysis_cells[cell] or {}
        folder = os.path.join(guard.P11_ROOT, str(c.get("dumps", "explore/dumps")), cell)
        paths = shard_paths(folder)
        if not paths:
            skipped[cell] = "no shards in {}".format(folder)
            if a.cells:
                warn("{}: {}".format(cell, skipped[cell]))
            continue
        out.append((cell, str(c.get("dataset")), str(c.get("host", "")), folder, paths))
    if not out:
        return None, refuse("no analysis cell with shards ({})".format("; ".join(
            "{}: {}".format(k, v) for k, v in sorted(skipped.items())) or "no cells"))
    return (out, skipped), None


# --------------------------------------------------------------------------------------------- workers
def _lam_task(task):
    """Worker of pass 1: the label-free lambda sums of one shard (keys without labels); never raises."""
    cell, path, params = task
    t0 = time.time()
    try:
        sh = schema.load_shard(path, keys=AP.FREE_KEYS)
        res = AP.lam_sums_shard(sh, params)
        res.update(ok=True, error=None, rec=A.canonical_rec(str(sh["meta"]["rec"])))
    except Exception:  # a worker reports, the parent excludes the recording
        res = dict(ok=False, error=traceback.format_exc(), rec=A.canonical_rec(path))
    res.update(cell=cell, path=path, file=os.path.basename(path), seconds=time.time() - t0, phase="lam_sums")
    return res


def _ap_task(task):
    """Worker of pass 2: correction and AP tables before and after of one shard; never raises."""
    cell, path, rec, params, st, Lam, mu = task
    t0 = time.time()
    try:
        sh = schema.load_shard(path, keys=AP.AP_KEYS)
        res = AP.recording_ap(sh, params, st, Lam, mu, rec=rec)
        res.update(ok=True, error=None)
    except Exception:
        res = dict(ok=False, error=traceback.format_exc(), rec=rec)
    res.update(cell=cell, path=path, file=os.path.basename(path), seconds=time.time() - t0, phase="ap")
    return res


def _jk_task(job):
    """Worker: AP and leave-one-recording-out AP of merged tables (xcal.monitor.ap_jackknife); never raises."""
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


def _one(values):
    vals = sorted(set(values))
    return vals[0] if len(vals) == 1 else vals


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


def _fiv(iv, nd=1, scale=100.0):
    """'est [lo, hi]' of an interval dict (after _jsonable), scaled (AP points by default); 'n/a' without one."""
    if not iv:
        return "n/a"
    est = _num(iv.get("est"))
    if est is None:
        return "n/a"
    s = "{:.{}f}".format(est * scale, nd)
    lo, hi = _num(iv.get("lo")), _num(iv.get("hi"))
    if iv.get("status") == "ok" and lo is not None and hi is not None:
        s += " [{:.{}f}, {:.{}f}]".format(lo * scale, nd, hi * scale, nd)
    else:
        s += " (insufficient)"
    return s


def _fnum(x, nd=2):
    x = _num(x)
    return "n/a" if x is None else "{:.{}f}".format(x, nd)


def _frac(rf):
    if not rf:
        return ""
    if rf.get("status") == "n/a":
        return "n/a"
    return _fiv(rf, 2, 1.0)


def to_markdown(doc):
    L = ["# xap: AP recovery of the label-free box correction on stale frames (xcal pilot, exploratory, not a gate)",
         ""]
    reg = doc["registration"]
    L.append("Created {}; code root `{}`; workers {}.".format(doc["created"], doc["code_root"], doc["workers"]))
    if reg.get("verified"):
        L.append("Registration `{}` verified (SHA256SUMS sha256 `{}`).".format(reg["dir"], reg["sha256sums_sha256"]))
    else:
        L.append("Registration not checked (local test run).")
    L.append("Criteria sha256 `{}`; explore config sha256 `{}`.".format(doc["criteria_sha256"],
                                                                        doc["explore_config_sha256"]))
    L += ["", "A detector runs on frames that are always a frames old (the lag-a pass; persistent shards: stream a; "
          "age 0 = the synchronous pass). The age-a detections are tracked label-free (xcal/tracks.py, criteria "
          "label_free) and every detection with a causal speed vA moves by (F(a, b_a) - F(mu, b_mu)) T vA, F(k, b) = "
          "Lam[k][b] k, with the frame-trust table Lam fitted label-free on the other fold (cross-fit of "
          "xcal/timing.py). mAP (COCO, IoU 0.50:0.95) and AP50 in points, with the protocol of xmon's AP by frame age; "
          "intervals: delete-one-recording jackknife-t, level {} (Lam held at its full-data cross-fit). Recovered = "
          "(after - before) / (before at age mu - before) for ages a != mu, shown when that gap is at least {:.1f} "
          "points. Detections: age-a detections on the evaluated decision times; corrected: the tracked ones with vA, "
          "which the correction moves (by zero at age mu); shift: their mean |shift| in px; stamp: their mean "
          "(F(a, b_a) - F(mu, b_mu)) T in ms. The per-age tables are variant v1 (version 1). Variants (fixed before "
          "any run of them): support corrects only inside the support of the frame-trust table (x |vA| T / s_hat at "
          "least the first rho bin edge for x = a and x = mu above 0); smooth_support also replaces vA by the causal "
          "least-squares speed over up to {} earlier detections of the track.".format(
              doc["level"], 100.0 * AP.MIN_GAP, AP.SMOOTH_POINTS), ""]
    L += ["## Cells", "", "| cell | role | dataset | host | mode | stride | ks | mu (frames) | mu source | recordings "
          "| failed |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for cell, d in doc["cells"].items():
        idl = d.get("internal_delay") or {}
        L.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
            cell, d.get("role"), d.get("dataset"), d.get("host"), d.get("mode"), d.get("stride"), d.get("ks"),
            _fnum(idl.get("mu_frames"), 2), idl.get("source"), d.get("n_recordings"),
            len(d.get("failed_recordings") or [])))
    for cell, d in doc["cells"].items():
        idl = d.get("internal_delay") or {}
        L += ["", "## {}".format(cell), ""]
        L.append("Role {}; internal delay mu = {} frames (source: {}); reference age {}.{}".format(
            d.get("role"), _fnum(idl.get("mu_frames"), 2), idl.get("source"),
            idl.get("reference_age") if idl.get("reference_age") is not None else "none (fractional or unprobed mu)",
            "" if idl.get("correction_available") else " No correction: {}.".format(idl.get("why"))))
        if not d.get("n_recordings"):
            L.append("")
            L.append("No recording could be analysed.")
            continue
        cf = d.get("crossfit") or {}
        for f, t in sorted((cf.get("tables") or {}).items()):
            L.append("")
            L.append("Frame-trust table of fold {} ({} recording(s) corrected with it; fitted on {} recording(s) of "
                     "the other fold); rows k, columns rho bins 0..{}, training rows in parentheses:".format(
                         f, sum(1 for v in (cf.get("folds") or {}).values() if str(v) == str(f)), len(t["train"]),
                         len(t["Lam"][0]) - 1 if t["Lam"] else 0))
            L.append("")
            for k in range(1, len(t["Lam"])):
                L.append("- k{}: {}".format(k, ", ".join("{:.3f} ({})".format(v, n) for v, n in zip(
                    t["Lam"][k], t["train_rows"][k]))))
        L += ["", "| age | detections | corrected | shift px | stamp ms | mAP before | mAP after | mAP after - before "
              "| recovered (mAP) |", "|---|---|---|---|---|---|---|---|---|"]
        for a, blk in d["ages"].items():
            m = blk.get("mAP") or {}
            L.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                a, blk.get("n_dets"), blk.get("n_corrected"), _fnum(blk.get("mean_shift_px"), 2),
                _fnum(blk.get("mean_stamp_ms"), 1), _fiv(m.get("before")), _fiv(m.get("after")),
                _fiv(m.get("after_minus_before")), _frac(m.get("recovered_fraction"))))
        L += ["", "| age | AP50 before | AP50 after | AP50 after - before | recovered (AP50) | images | recordings |",
              "|---|---|---|---|---|---|---|"]
        for a, blk in d["ages"].items():
            m = blk.get("AP50") or {}
            L.append("| {} | {} | {} | {} | {} | {} | {} |".format(
                a, _fiv(m.get("before")), _fiv(m.get("after")), _fiv(m.get("after_minus_before")),
                _frac(m.get("recovered_fraction")), blk.get("n_images"), blk.get("n_recordings")))
        if any(blk.get("variants") for blk in d["ages"].values()):
            L += ["", "Variants (v1 = the tables above; support and smooth_support fixed before any run of them):", "",
                  "| age | variant | corrected | shift px | mAP after - before | recovered (mAP) | AP50 after - before "
                  "| recovered (AP50) |", "|---|---|---|---|---|---|---|---|"]
            for a, blk in d["ages"].items():
                for v in AP.VARIANTS:
                    e = (blk.get("variants") or {}).get(v)
                    if not e:
                        continue
                    m, p = e.get("mAP") or {}, e.get("AP50") or {}
                    L.append("| {} | {} | {} | {} | {} | {} | {} | {} |".format(
                        a, v, e.get("n_corrected"), _fnum(e.get("mean_shift_px"), 2), _fiv(m.get("after_minus_before")),
                        _frac(m.get("recovered_fraction")), _fiv(p.get("after_minus_before")),
                        _frac(p.get("recovered_fraction"))))
        dg = d.get("diag") or {}
        if dg:
            L += ["", "Diagnostics (pass 1, label-free sync tracks): " + ", ".join(
                "{} {}".format(k, v) for k, v in sorted(dg.items()) if not isinstance(v, (dict, list)))]
        for note in d.get("notes") or []:
            L.append("Note: {}".format(note))
    failed = [(c, f) for c, d in doc["cells"].items() for f in (d.get("failed_recordings") or [])]
    if failed:
        L += ["", "## Failed recordings (excluded)", ""]
        for c, f in failed:
            L.append("- {}/{} (pass {}): {}".format(c, f.get("file"), f.get("phase"), f.get("error_last_line")))
    if doc.get("cells_skipped"):
        L += ["", "## Skipped cells", ""]
        for c, why in sorted(doc["cells_skipped"].items()):
            L.append("- {}: {}".format(c, why))
    return "\n".join(L) + "\n"


def _failed_entry(f):
    return dict(file=f["file"], rec=f.get("rec"), phase=f.get("phase"), error_last_line=_last_line(f["error"]),
                error="\n".join(str(f["error"]).strip().splitlines()[-20:]))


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
    if criteria.get("schema") != AP.CRITERIA_SCHEMA:
        return refuse("{} is schema {!r}; xap reads {} only (contract version 3)".format(
            crit_path, criteria.get("schema"), AP.CRITERIA_SCHEMA))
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
        sets = dict((ds, AP.settings(criteria, ds)) for ds in datasets)
        mus = dict((cell, AP.internal_delay(cell, criteria, analysis_cells.get(cell))) for cell, _, _, _, _ in cells)
    except (KeyError, TypeError, ValueError) as e:
        return refuse("the configs lack a key xap reads or hold a bad value ({!r}) for datasets {}".format(
            e, datasets))
    out = a.out or os.path.join(guard.P11_ROOT, roots.get("results", "explore/results"),
                                "xap_" + time.strftime("%Y%m%d_%H%M%S"))
    if os.path.exists(out) and (not os.path.isdir(out) or os.listdir(out)):
        return refuse("{} exists and is not an empty folder; choose a new --out".format(out))
    try:
        out = guard.makedirs(out)
    except guard.GuardError as e:
        return refuse(str(e))
    say("cells {}; {} recording(s); workers {}; out {}".format(
        ", ".join(c for c, _, _, _, _ in cells), sum(len(p) for _, _, _, _, p in cells), workers, out))

    meta_of = dict((cell, (ds, host, folder, paths)) for cell, ds, host, folder, paths in cells)
    per_cell = dict((c, {"lam": [], "ap": [], "failed": []}) for c in meta_of)
    plan, ap_res = {}, dict((c, {}) for c in meta_of)
    tasks = [(cell, p, sets[ds]["params"]) for cell, ds, _, _, paths in cells for p in paths]
    pool = None
    if workers > 1 and len(tasks) > 1:
        pool = multiprocessing.Pool(processes=min(workers, len(tasks)))
    try:
        # pass 1: label-free lambda sums
        for res in _imap(pool, _lam_task, tasks):
            slot = per_cell[res["cell"]]
            if res["ok"] and any(r["rec"] == res["rec"] for r in slot["lam"]):
                res = dict(res, ok=False, error="duplicate recording {} (another shard of this cell has the same "
                                                "canonical name)".format(res["rec"]))
            if res["ok"]:
                slot["lam"].append(res)
                say("{}/{}: label-free sums done ({:.1f} s)".format(res["cell"], res["rec"], res["seconds"]))
            else:
                slot["failed"].append(res)
                warn("{}/{}: failed and excluded (pass 1): {}".format(res["cell"], res["file"],
                                                                      _last_line(res["error"])))
        # cross-fitted frame-trust tables per cell
        tasks2 = []
        for cell, (ds, _, _, _) in meta_of.items():
            ok = sorted(per_cell[cell]["lam"], key=lambda r: r["rec"])
            per_cell[cell]["lam"] = ok
            s = sets[ds]
            ks = sorted(set(int(k) for r in ok for k in r["meta"]["ks"]))
            mu, src = mus[cell]
            why = AP.mu_problem(mu, ks) if ok else "no recording passed pass 1"
            lam_by_rec = dict((r["rec"], r["lam_sums"]) for r in ok)
            fm = AP.fold_models(lam_by_rec, ks, s["params"], s["n_folds"], s["seed"]) if ok else None
            plan[cell] = dict(ks=ks, mu=mu, source=src, why=why, fm=fm, lam_by_rec=lam_by_rec)
            if why is not None:
                warn("{}: no correction ({}); AP before the correction only".format(cell, why))
            for r in ok:
                Lam = None if (why is not None) else np.asarray(fm["by_rec"][r["rec"]]["Lam"], dtype=np.float64)
                tasks2.append((cell, r["path"], r["rec"], s["params"], s["st"], Lam, mu))
        # pass 2: correction and AP tables
        for res in _imap(pool if len(tasks2) > 1 else None, _ap_task, tasks2):
            slot = per_cell[res["cell"]]
            if res["ok"]:
                slot["ap"].append(res)
                say("{}/{}: AP tables done ({:.1f} s)".format(res["cell"], res["rec"], res["seconds"]))
            else:
                slot["failed"].append(res)
                warn("{}/{}: failed and excluded (pass 2): {}".format(res["cell"], res["file"],
                                                                      _last_line(res["error"])))
        jobs = []
        for cell in meta_of:
            per_cell[cell]["ap"].sort(key=lambda r: r["rec"])
            for key, tables in AP.merge_cell(per_cell[cell]["ap"]).items():
                jobs.append((cell, key, tables))
            for r in per_cell[cell]["ap"]:
                for key in [k for k in r if k.startswith("tables_")]:
                    r[key] = {}  # merged into jobs; per-recording copies not needed
        for cell, key, res, err in _imap(pool if len(jobs) > 1 else None, _jk_task, jobs):
            if err is not None:
                warn("{}: AP of {} {} failed: {}".format(cell, key[0], key[1], _last_line(err)))
                continue
            ap_res[cell][key] = res
        del jobs
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    cell_docs = {}
    for cell, (ds, host, folder, paths) in meta_of.items():
        s, p = sets[ds], plan[cell]
        lam_ok, ap_ok, failed = per_cell[cell]["lam"], per_cell[cell]["ap"], per_cell[cell]["failed"]
        ref = AP.reference_age(p["mu"], sorted(set(int(x) for r in ap_ok for x in r["ages"])))
        doc = dict(dataset=ds, host=host, role=TM.cell_role(cell, criteria), shards_dir=folder, n_shards=len(paths),
                   n_recordings=len(ap_ok), n_recordings_lam=len(lam_ok),
                   mode=_one([r["meta"]["mode"] for r in lam_ok]) if lam_ok else None,
                   stride=_one([r["meta"]["stride"] for r in lam_ok]) if lam_ok else None,
                   interval_ms=float(np.median([r["meta"]["interval_ms"] for r in lam_ok])) if lam_ok else None,
                   ks=p["ks"],
                   internal_delay=dict(mu_frames=p["mu"], source=p["source"], reference_age=ref,
                                       correction_available=p["why"] is None, why=p["why"]),
                   crossfit=None, ages={}, diag={}, notes=[])
        if p["fm"] is not None:
            doc["crossfit"] = dict(n_folds=s["n_folds"], seed=s["seed"],
                                   **AP.crossfit_report(p["fm"], p["lam_by_rec"], p["ks"], s["params"]))
        if ap_ok:
            doc["ages"] = AP.cell_summary(ap_ok, ap_res[cell], p["mu"], s["level"])["ages"]
        doc["diag"] = TM.diag_sum([dict(diag=r["diag"]) for r in lam_ok])
        if any(f.get("phase") == "ap" for f in failed):
            doc["notes"].append("a recording that failed in pass 2 entered the other fold's frame-trust table")
        doc["failed_recordings"] = [_failed_entry(f) for f in failed]
        if not ap_ok:
            warn("{}: no recording could be analysed".format(cell))
        cell_docs[cell] = doc
    level = sets[datasets[0]]["level"]
    result = dict(schema=AP.SCHEMA, created=datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
                  code_root=CODE, registration=reg, criteria=crit_path, criteria_schema=criteria.get("schema"),
                  criteria_sha256=sha256_file(crit_path), explore_config=exp_path,
                  explore_config_sha256=sha256_file(exp_path), workers=workers, level=level,
                  settings=dict((ds, dict(params=v["params"], ap_filter=v["st"]["ap_filter"], n_folds=v["n_folds"],
                                          seed=v["seed"], level=v["level"])) for ds, v in sets.items()),
                  definitions=dict(
                      scenario="the lag-a pass (persistent shards: stream a; a = 0 the synchronous pass): a detector "
                               "on frames that are always a frames old",
                      tracks="age-a detections, det_score >= score_min, class-agnostic de-duplication at dedupe_iou, "
                             "xcal.tracks link and speeds over the decision sequence (contract 3.1); vA causal",
                      frame_trust="Lam[k][b] = xcal.timing.fit_model('table') from the label-free lam_sums of the "
                                  "other fold (p11.crossfit, criteria statistics.crossfit); F(k, b) = Lam[k][b] k",
                      correction="c_hat = c + (F(a, b_a) - F(mu, b_mu)) T vA for detections with vA, box size kept; "
                                 "b_x = bin of x |vA| T / s_hat; no label is read",
                      ap="xcal.monitor.ap_tables before and after, merged per cell (xcal.monitor.merge_tables); "
                         "xcal.monitor.ap_jackknife (delete-one-recording jackknife-t, zero weights; Lam held at "
                         "its full-data cross-fit)",
                      recovered_fraction="(AP_after(a) - AP_before(a)) / (AP_before(mu) - AP_before(a)) for a != mu "
                                         "(integer probed mu) when AP_before(mu) - AP_before(a) >= 0.5 points",
                      variants="v1: the correction above (version 1; the per-age mAP and AP50 keys); support: only "
                               "detections whose frame-trust entries lie in the fitted support (x |vA| T / s_hat >= "
                               "the first rho bin edge for x = a and x = mu above 0; rows below it never enter the "
                               "fit); smooth_support: support with vM, the causal least-squares speed over up to {} "
                               "earlier detections of the track (n-1 ...; vA with two), in place of vA (per age: "
                               "variants)".format(AP.SMOOTH_POINTS),
                      mu_source="criteria correction_internal_delay_frames, else explore analysis_cells "
                                "internal_delay_frames, else 0"),
                  cells=cell_docs, cells_skipped=skipped, seconds=time.time() - t_start)
    doc = _jsonable(result)
    try:
        guard.atomic_write_text(os.path.join(out, "xap.json"), json.dumps(doc, indent=1, allow_nan=False) + "\n")
        guard.atomic_write_text(os.path.join(out, "xap.md"), to_markdown(doc))
    except guard.GuardError as e:
        return refuse(str(e))
    n_failed = sum(len(per_cell[c]["failed"]) for c in per_cell)
    say("wrote {}: xap.json, xap.md ({} cell(s), {} failed recording(s), {:.0f} s)".format(
        out, len(cell_docs), n_failed, time.time() - t_start))
    return 0


if __name__ == "__main__":
    sys.exit(main())
