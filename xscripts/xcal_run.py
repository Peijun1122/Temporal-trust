"""Label-free temporal calibration of the pilot cells (xcal contract 2026-11-27, version 3, sections 4 and 5; WP-A): per
cell the label-free frame trust lambda_hat against the label-referenced lambda_lab_det of the detection boxes on the
same rows, the sync lag of the detection boxes (sync_lag_det_ms), the version-1 readout reference (lambda_lab,
inherited latency, sync_lag_ms), the event-referenced internal delay mu_hat, the cross-fitted box correction (R, rms
reduction), the timing card and the stride-2 emulation. Implements criteria version 2 (schema xcal.criteria.v2).

Run (from the code root, base python; xscripts/x11.sh STAGE=xcal starts it in the background):
  python xscripts/xcal_run.py [--cells a,b,...] [--explore-config config/explore.yaml]
         [--criteria config/xcal_criteria.yaml] [--out DIR] [--workers N] [--recs a,b]
         [--registration DIR] [--no-registration-check]
Inputs: --cells = names from explore.yaml analysis_cells (default: every analysis cell whose shard folder
$P11_ROOT/<dumps>/<cell>/ exists and holds *.npz files); shards are only read. --recs keeps only these canonical
recording names in every cell. A relative --explore-config or --criteria path is tried against the current folder,
then the code root.
Registration: unless --no-registration-check (allowed only with P11_LOCAL_TEST=1, for local self-tests), the newest
$P11_ROOT/explore/registration/xcal_* folder (or --registration) must pass xcal.freeze.verify(reg_dir, code_root);
otherwise the run refuses before reading any shard.
Work: one task per recording in a multiprocessing pool (--workers N, default min(32, cpu_count - 4), at least 1;
--workers 1 runs in this process). A worker loads its shard once and returns sufficient statistics (contract section
4); the parent computes every interval and the 2-fold cross-fit (xcal/timing.py). A failed recording is reported with
'[xcal] [!]', excluded, and listed under failed_recordings.
Output: --out (default $P11_ROOT/explore/results/xcal_<YYYYmmdd_HHMMSS>; an existing non-empty folder is refused)
receives xcal.json (schema xcal.v2, contract section 5; nan and inf written as null) and xcal.md (tables per cell),
each written once through p11.guard, never over an existing file.
Criteria: the file must be schema xcal.criteria.v2 (xcal.timing.CRITERIA_SCHEMA); another version is refused, because
this code implements only criteria version 2 (the version-1 verdict comes from the frozen version-1 code tree).
Exit codes: 0 written (also when some recordings failed); 1 refusal (arguments, configs, registration, --out).
"""
import argparse
import datetime
import glob
import hashlib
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
from p11.analysis import canonical_rec  # noqa: E402
from xcal import timing  # noqa: E402

TAG = "[xcal]"
SCHEMA = "xcal.v2"


def say(msg):
    print("{} {}".format(TAG, msg), flush=True)


def warn(msg):
    print("{} [!] {}".format(TAG, msg), flush=True)


def refuse(msg):
    warn(msg)
    return 1


def default_workers():
    return max(1, min(32, (os.cpu_count() or 1) - 4))


def resolve(path):
    """Absolute path of a config argument: as given when absolute or existing, else relative to the code root."""
    if os.path.isabs(path) or os.path.exists(path):
        return os.path.abspath(path)
    return os.path.join(CODE, path)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def registration_check(a):
    """Registration info {dir, sha256sums_sha256, verified} and None, or None and the exit code of a refusal."""
    if a.no_registration_check:
        if os.environ.get("P11_LOCAL_TEST") != "1":
            return None, refuse("--no-registration-check is allowed only with P11_LOCAL_TEST=1 (local self-tests); "
                                "on the server freeze and verify the criteria first (STAGE=xfreeze)")
        warn("registration check skipped (--no-registration-check with P11_LOCAL_TEST=1): these results are not "
             "covered by a registration")
        return {"dir": None, "sha256sums_sha256": None, "verified": False}, None
    try:
        from xcal import freeze  # lazy: WP-G's module, needed only here
    except Exception as e:  # ImportError or an error inside the module
        return None, refuse("xcal.freeze cannot be imported ({}): the registration cannot be verified".format(e))
    reg_root = os.path.join(guard.P11_ROOT, "explore", "registration")
    reg = os.path.abspath(a.registration) if a.registration else freeze.newest(reg_root)
    if reg is None:
        return None, refuse("no registration folder below {}: freeze first (python xscripts/xfreeze.py, then bash "
                            "xscripts/xstamp.sh <dir>)".format(reg_root))
    if not os.path.isdir(reg):
        return None, refuse("registration folder {} not found".format(reg))
    ok, problems = freeze.verify(reg, CODE)
    if not ok:
        for p in list(problems)[:20]:
            warn("registration: {}".format(p))
        return None, refuse("registration {} does not verify against {} ({} problem(s)): the frozen code or configs "
                            "changed".format(reg, CODE, len(problems)))
    sums = os.path.join(reg, "SHA256SUMS")
    say("registration {} verified".format(reg))
    return {"dir": reg, "sha256sums_sha256": sha256_file(sums) if os.path.isfile(sums) else None,
            "verified": True}, None


def shard_paths(folder):
    """Sorted shard files of a cell folder (hidden temp files of p11.guard skipped)."""
    if not os.path.isdir(folder):
        return []
    return sorted(p for p in glob.glob(os.path.join(folder, "*.npz")) if not os.path.basename(p).startswith("."))


def cell_folder(entry, cell):
    d = str((entry or {}).get("dumps", "dumps"))
    root = d if os.path.isabs(d) else os.path.join(guard.P11_ROOT, d)
    return os.path.join(root, cell)


def run_tasks(tasks, workers):
    """Worker results of every task (sorted by cell, then recording); a pool when workers > 1."""
    results, n, t0 = [], len(tasks), time.time()
    step = max(1, n // 20)

    def progress(i):
        if (i + 1) % step == 0 or i + 1 == n:
            say("{}/{} recordings done ({:.0f} s)".format(i + 1, n, time.time() - t0))

    if workers <= 1 or n <= 1:
        for i, t in enumerate(tasks):
            results.append(timing.worker(t))
            progress(i)
    else:
        with multiprocessing.Pool(processes=min(workers, n)) as pool:
            for i, r in enumerate(pool.imap_unordered(timing.worker, tasks, chunksize=1)):
                results.append(r)
                progress(i)
    results.sort(key=lambda r: (str(r.get("cell")), str(r.get("rec"))))
    return results


def jsonable(x):
    """Plain JSON values: numpy scalars and arrays converted, nan and inf as None, keys as strings."""
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        v = float(x)
        return v if math.isfinite(v) else None
    return x


# ----------------------------------------------------------------------------------------------- markdown
def _f(x, nd=3):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "n/a"
    return "{:.{}f}".format(v, nd) if math.isfinite(v) else "n/a"


def _iv(iv, nd=3):
    if not isinstance(iv, dict):
        return "n/a"
    s = _f(iv.get("est"), nd)
    if iv.get("status") == "ok":
        s += " [{}, {}]".format(_f(iv.get("lo"), nd), _f(iv.get("hi"), nd))
    else:
        s += " ({})".format(iv.get("status"))
    if iv.get("n") is not None:
        s += " n={}".format(iv["n"])
    return s


def _neg(iv):
    """-est of an IV dict (a lead from a lag), None when missing."""
    v = (iv or {}).get("est")
    return -v if isinstance(v, (int, float)) else None


def render_md(doc):
    """xcal.md: per cell lambda_hat vs lambda_lab_det per k (G1 rows), the sync lag of the detection boxes (G3), the
    version-1 readout reference, internal delay, correction, timing card, stride emulation, diagnostics and failed
    recordings."""
    L = ["# xcal: label-free temporal calibration (exploratory pilot)", "",
         "- created: {}".format(doc.get("created")), "- code root: {}".format(doc.get("code_root")),
         "- registration: {} (verified {})".format((doc.get("registration") or {}).get("dir"),
                                                  (doc.get("registration") or {}).get("verified")),
         "- criteria: {} (sha256 {})".format(doc.get("criteria_schema"), doc.get("criteria_sha256")),
         "- explore config sha256: {}".format(doc.get("explore_config_sha256")),
         "- workers: {}".format(doc.get("workers")), "",
         "Intervals: recording-level delete-one jackknife-t, level {}. lambda > 0 = box toward the old position; "
         "lead = -sync lag (positive = synchronous box ahead of the label). Gate statistics of criteria version 2: "
         "lambda_hat against lambda_lab_det on the same rows (G1, contract 3.4 B) and sync_lag_det_ms (G3, contract "
         "3.4 C), both on the detection boxes of label-associated sync detections (contract 3.6). The readout "
         "columns are the version-1 reference: the probes' prediction-blind readout at the cell or anchor of the "
         "current label, truncated at large displacement.".format((doc.get("settings") or {}).get("level")), ""]
    for cell, c in (doc.get("cells") or {}).items():
        L += ["## {} ({}, {}, host {}, mode {}, stride {}, interval {} ms, lags {})".format(
            cell, c.get("role"), c.get("dataset"), c.get("host"), c.get("mode"), c.get("stride"),
            _f(c.get("interval_ms"), 1), c.get("ks")), "",
            "Recordings: {}; failed: {}".format(c.get("n_recordings"), len(c.get("failed_recordings") or [])), ""]
        L += ["| k | lambda_hat iv (rows of B) | lambda_lab_det (rows of B) | lambda_hat iv fast | "
              "lambda_hat iv moving | lambda_hat sym fast |", "|---|---|---|---|---|---|"]
        lh = (c.get("lambda_hat") or {})
        kks = sorted((lh.get("iv") or {}).keys(), key=lambda s: int(s[1:]))
        for kk in kks:
            iv = (lh.get("iv") or {}).get(kk, {})
            sy = (lh.get("sym") or {}).get(kk, {})
            L.append("| {} | {} | {} | {} | {} | {} |".format(
                kk[1:], _iv((c.get("lambda_hat_sub") or {}).get(kk)), _iv((c.get("lambda_lab_det") or {}).get(kk)),
                _iv(iv.get("fast")), _iv(iv.get("moving")), _iv(sy.get("fast"))))
        L.append("")
        L.append("lambda_hat iv per total-rho bin: " + "; ".join(
            "{}: {}".format(kk, ", ".join(_f((b or {}).get("est")) for b in (v.get("bins") or [])))
            for kk, v in sorted((lh.get("iv") or {}).items(), key=lambda kv: int(kv[0][1:]))))
        sd = c.get("sync_lag_det_ms") or {}
        L += ["", "Sync lag of the detection boxes (G3; label-associated, k = 1 label geometry, fast_or_small and "
                  "moving): {} ms; lead_det {} ms".format(_iv(sd, 2), _f(_neg(sd), 2))]
        L += ["", "Version-1 readout reference (p11.analysis.measure rows; not a gate statistic of criteria "
                  "version 2):",
              "", "| k | readout lambda_lab fast | readout lambda_lab fast_or_small | readout latency (fast) ms |",
              "|---|---|---|---|"]
        for kk in sorted((c.get("lambda_lab") or {}).keys(), key=lambda s: int(s[1:])):
            lab = c["lambda_lab"][kk]
            L.append("| {} | {} | {} | {} |".format(kk[1:], _iv(lab.get("fast")), _iv(lab.get("fast_or_small")),
                                                    _iv((c.get("latency_lab_ms") or {}).get(kk), 2)))
        sl = c.get("sync_lag_ms") or {}
        L += ["", "Readout sync lag (version-1 reference, k = 1, fast_or_small and moving): {} ms; lead {} ms".format(
            _iv(sl, 2), _f(_neg(sl), 2))]
        idl = c.get("internal_delay") or {}
        if idl.get("available"):
            L += ["Internal delay: mu_hat {} ms (configured {} frames); L_w {} px; panel rows {}; curve m(k) px: {}"
                  .format(_iv(idl.get("mu_hat_ms"), 1), idl.get("mu_frames_config"), _iv(idl.get("L_w_px"), 3),
                          idl.get("n_panel"), ", ".join("{}: {}".format(k, _f(v)) for k, v in
                                                        (idl.get("curve_px") or {}).items()))]
        else:
            L += ["Internal delay: no withheld pass (configured {} frames)".format(idl.get("mu_frames_config"))]
        co = c.get("correction") or {}
        L += ["", "Correction (internal delay {} frames, ages {}, rows {}): R {}; rms {} -> {} px, reduction {}; "
              "pooled bias {} -> {} ms".format(co.get("mu_frames"), co.get("ages"), co.get("n_rows"),
                                               _iv(co.get("R")), _f(co.get("rms_px_before")),
                                               _f(co.get("rms_px_after")), _iv(co.get("rms_reduction")),
                                               _f(co.get("bias_pooled_ms_before"), 2),
                                               _f(co.get("bias_pooled_ms_after"), 2))]
        if co.get("why"):
            L.append("Correction not computed: {}".format(co["why"]))
        L += ["", "| age | n | bias before ms | bias after ms |", "|---|---|---|---|"]
        for a in co.get("ages") or []:
            a = str(a)
            L.append("| {} | {} | {} | {} |".format(a, (co.get("n_by_age") or {}).get(a),
                                                    _f((co.get("bias_ms_before") or {}).get(a), 2),
                                                    _f((co.get("bias_ms_after") or {}).get(a), 2)))
        tr = co.get("transfer")
        if tr:
            L += ["", "Transfer (Lam from ages 1-2, ages {}): R {}; rms reduction {}".format(
                tr.get("ages"), _iv(tr.get("R")), _iv(tr.get("rms_reduction")))]
        tc = c.get("timing_card") or {}
        idc = tc.get("internal_delay") or {}
        L += ["", "Timing card: internal delay {} ms ({}); lambda_lab_det {}; sync lead (detection boxes) {} ms; "
              "sync lead (readout, version-1 reference) {} ms; lag per extra frame {} ms; stamps ms {}".format(
                  _f(idc.get("ms"), 1), idc.get("source"),
                  ", ".join("{} {}".format(k, _f(v)) for k, v in (tc.get("lambda_lab_det") or {}).items()),
                  _f(tc.get("sync_lead_det_ms"), 2), _f(tc.get("sync_lead_ms"), 2),
                  _f(tc.get("lag_per_extra_frame_ms"), 2),
                  ", ".join("{}: {}".format(k, _f(v, 2)) for k, v in (tc.get("stamps") or {}).items()))]
        se = c.get("stride_emulation")
        if se:
            L += ["Stride emulation (iv, fast): " + "; ".join(
                "{}: stride 1 {} vs stride 2 {}".format(k, _iv(v.get("stride1")), _iv(v.get("stride2")))
                for k, v in se.items())]
        dg = c.get("diag") or {}
        L += ["", "Label association (contract 3.6): {} sync detections associated, {} by the motion gate, {} by the "
                  "IoU fallback of labels without motion; {} labels with motion left without detection by the "
                  "ambiguity margin".format(dg.get("n_label_matched"), dg.get("n_label_gate"),
                                            dg.get("n_label_fallback"), dg.get("n_label_ambiguous"))]
        L += ["", "Diagnostics: " + ", ".join("{} {}".format(k, v) for k, v in dg.items() if not isinstance(v, dict))]
        for k, v in dg.items():
            if isinstance(v, dict):
                L.append("- {}: {}".format(k, ", ".join("{} {}".format(a, b) for a, b in v.items())))
        for note in c.get("notes") or []:
            L.append("- note: {}".format(note))
        for fr in c.get("failed_recordings") or []:
            L.append("- [!] failed recording {}: {}".format(fr.get("rec"), fr.get("error")))
        L.append("")
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cells", default="", help="comma list of explore.yaml analysis_cells (default: all with shards)")
    ap.add_argument("--explore-config", default="config/explore.yaml")
    ap.add_argument("--criteria", default="config/xcal_criteria.yaml")
    ap.add_argument("--out", default=None, help="new or empty folder (default $P11_ROOT/explore/results/xcal_<stamp>)")
    ap.add_argument("--workers", type=int, default=None, help="processes (default min(32, cpu_count - 4))")
    ap.add_argument("--recs", default="", help="comma list of canonical recording names to keep")
    ap.add_argument("--registration", default=None, help="registration folder (default: newest explore/registration)")
    ap.add_argument("--no-registration-check", action="store_true",
                    help="skip the registration check (only with P11_LOCAL_TEST=1)")
    a = ap.parse_args(argv)

    exp_path, crit_path = resolve(a.explore_config), resolve(a.criteria)
    for what, p in (("explore config", exp_path), ("criteria", crit_path)):
        if not os.path.isfile(p):
            return refuse("{} {} not found".format(what, p))
    try:
        with open(exp_path, "r", encoding="utf-8") as f:
            explore = yaml.safe_load(f)
        with open(crit_path, "r", encoding="utf-8") as f:
            criteria = yaml.safe_load(f)
    except Exception as e:  # yaml.YAMLError, UnicodeDecodeError
        return refuse("a config does not parse: {}".format(e))
    if not isinstance(explore, dict) or not isinstance(explore.get("analysis_cells"), dict):
        return refuse("{} has no analysis_cells mapping".format(exp_path))
    if not isinstance(criteria, dict) or not all(k in criteria for k in ("label_free", "label", "statistics")):
        return refuse("{} lacks label_free, label or statistics".format(crit_path))
    if criteria.get("schema") != timing.CRITERIA_SCHEMA:
        return refuse("{} is schema {!r}; this code implements {} only (contract version 3)".format(
            crit_path, criteria.get("schema"), timing.CRITERIA_SCHEMA))

    reg, code = registration_check(a)
    if code:
        return code
    workers = default_workers() if a.workers is None else int(a.workers)
    if workers < 1:
        return refuse("--workers must be at least 1")

    acells = explore["analysis_cells"]
    if a.cells.strip():
        names = [c.strip() for c in a.cells.split(",") if c.strip()]
        unknown = [c for c in names if c not in acells]
        if unknown:
            return refuse("cells not in {} analysis_cells: {}".format(exp_path, ", ".join(unknown)))
        names = list(dict.fromkeys(names))
    else:
        names = [c for c in sorted(acells) if shard_paths(cell_folder(acells[c], c))]
        if not names:
            return refuse("no analysis cell of {} has shards below {}".format(exp_path, guard.P11_ROOT))
    recs_keep = set(x.strip() for x in a.recs.split(",") if x.strip()) or None

    out = os.path.abspath(a.out) if a.out else os.path.join(guard.P11_ROOT, "explore", "results",
                                                            "xcal_" + time.strftime("%Y%m%d_%H%M%S"))
    if os.path.exists(out) and (not os.path.isdir(out) or os.listdir(out)):
        return refuse("{} exists and is not an empty folder: choose another --out (xcal.json is never "
                      "overwritten)".format(out))

    cfgs, tasks = {}, []
    for cell in names:
        entry = acells[cell] or {}
        dataset, host = str(entry.get("dataset", "pku")), str(entry.get("host", ""))
        try:
            cfgs[cell] = timing.cell_config(cell, criteria, dataset, host, analysis_cell=entry)
        except (KeyError, TypeError, ValueError) as e:
            return refuse("criteria lack a setting for cell {} (dataset {}): {!r}".format(cell, dataset, e))
        folder = cell_folder(entry, cell)
        paths = shard_paths(folder)
        if recs_keep is not None:
            paths = [p for p in paths if canonical_rec(p) in recs_keep]
        if not paths:
            warn("{}: no shard in {}{}".format(cell, folder, " after --recs" if recs_keep else ""))
        tasks += [{"path": p, "cell": cell, "params": cfgs[cell]["params"]} for p in paths]
        say("{}: {} shard(s) in {} (role {}, dataset {}, internal delay for the correction {} frames)".format(
            cell, len(paths), folder, cfgs[cell]["role"], dataset, cfgs[cell]["mu_frames_config"]))
    if not tasks:
        return refuse("no shard to analyse")
    say("{} recording(s) in {} cell(s), {} worker(s)".format(len(tasks), len(names), min(workers, len(tasks))))

    results = run_tasks(tasks, workers)
    doc = {"schema": SCHEMA, "created": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
           "code_root": CODE, "registration": reg, "criteria_schema": criteria.get("schema"),
           "criteria_sha256": sha256_file(crit_path),
           "explore_config_sha256": sha256_file(exp_path), "workers": int(workers),
           "settings": {"criteria": crit_path, "explore_config": exp_path, "p11_root": guard.P11_ROOT,
                        "level": float(criteria["statistics"]["level"]),
                        "recs": sorted(recs_keep) if recs_keep else None,
                        "params": {c: cfgs[c]["params"] for c in names}},
           "cells": {}}
    for cell in names:
        res = [r for r in results if r.get("cell") == cell]
        seen = set()
        for r in res:  # a recording name may occur once per cell (its folds and jackknife key)
            if r.get("ok") and r["rec"] in seen:
                r.update(ok=False, error="duplicate recording name {} in cell {}".format(r["rec"], cell))
            seen.add(r.get("rec"))
        for r in res:
            if not r.get("ok"):
                warn("{}: recording {} failed and is excluded: {}".format(cell, r.get("rec"),
                                                                         timing._last_line(r.get("error"))))
        t0 = time.time()
        doc["cells"][cell] = timing.summarize_cell(cell, res, cfgs[cell])
        c = doc["cells"][cell]
        lh = (c.get("lambda_hat_sub") or {}).get("k1") or {}
        ll = (c.get("lambda_lab_det") or {}).get("k1") or {}
        sl = c.get("sync_lag_det_ms") or {}
        say("{}: {} recording(s), {} failed; k1 lambda_hat {} vs lambda_lab_det {} (rows {}); lead_det {} ms; "
            "mu_hat {} ms; R {} ({:.1f} s)".format(
                cell, c["n_recordings"], len(c["failed_recordings"]), _f(lh.get("est")), _f(ll.get("est")),
                ll.get("n"), _f(-sl["est"] if isinstance(sl.get("est"), float) else None, 1),
                _f(c["internal_delay"]["mu_hat_ms"].get("est"), 1), _f(c["correction"]["R"].get("est")),
                time.time() - t0))
    clean = jsonable(doc)
    guard.makedirs(out)
    guard.atomic_write_text(os.path.join(out, "xcal.json"), json.dumps(clean, indent=1, allow_nan=False) + "\n")
    guard.atomic_write_text(os.path.join(out, "xcal.md"), render_md(clean))
    say("wrote {}: xcal.json, xcal.md".format(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
