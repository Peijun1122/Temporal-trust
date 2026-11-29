"""Run the xbase follow-up of the xcal pilot (exploratory, not a gate) and write xbase.json and xbase.md: the
label-free correction of xap (v1) next to constant-velocity forecasting (lam1, lam1_naive), one global frame trust,
label oracles of the trust and the speed, and a wrong internal delay, with per-recording paired tests, the
recording-equal-weight mean, the value without the largest recording, the cost of a fresher-than-trained frame, an
alternative AP filter (DAGr's own) and the verdicts of the predictions frozen in the criteria block followup_xbase.
Definitions: xcal/baselines.py.

Run (from the code root, base python; x11.sh STAGE=xbase runs it in the background):
  python xscripts/xbase_run.py [--cells a,b] [--explore-config config/explore.yaml]
         [--criteria config/xcal_criteria.yaml] [--out DIR] [--workers N] [--registration DIR]
         [--no-registration-check]
Arguments as xscripts/xap_run.py (registration verified with xcal.freeze.verify before any shard is read;
--no-registration-check only with P11_LOCAL_TEST=1). --out default $P11_ROOT/<roots.results>/xbase_<time>.
Pass 1 reads every shard with the keys of xcal.aprec.AP_KEYS and returns its label-free lambda sums (computed on the
label-free view, as xap) and the label sums of the oracle trusts; the parent fits per cell the cross-fitted v1
tables (xcal.aprec.fold_models), the cross-fitted global trust and the in-sample oracle trusts. Pass 2 reads every
shard again and returns the AP tables before and after every state (and under the alternative AP filter of the cell,
criteria followup_xbase alt_ap_filters), and per-recording mAP and AP50. Per cell, state and age the tables are
merged and get the recording jackknife in the same pool. A worker never raises: a failing recording is reported with
[!], excluded and listed under failed_recordings.
Writes xbase.json (schema xbase.v1; nan and inf as null) and xbase.md once through p11.guard, never over an existing
file. Status lines start with '[xbase]'; refusals '[xbase] [!] ...', exit 1. Exit 0 when the files are written.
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
from xcal import baselines as B  # noqa: E402
from xcal import monitor as M  # noqa: E402
from xcal import timing as TM  # noqa: E402

TAG = "[xbase]"
ALT_KEYS = ("min_side", "min_diag", "strict", "filter_dets")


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
    return sorted(p for p in glob.glob(os.path.join(folder, "*.npz")) if not os.path.basename(p).startswith("."))


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--cells", default="")
    p.add_argument("--explore-config", default="config/explore.yaml")
    p.add_argument("--criteria", default="config/xcal_criteria.yaml")
    p.add_argument("--out", default="")
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--registration", default="")
    p.add_argument("--no-registration-check", action="store_true")
    return p.parse_args(argv)


# --------------------------------------------------------------------------------------------- registration, cells
def check_registration(a, roots, crit_path, exp_path):
    """(info, None) or (None, exit code), as xscripts/xap_run.py."""
    info = dict(dir=None, sha256sums_sha256=None, verified=False, criteria_matches_registration=None,
                explore_config_matches_registration=None)
    if a.no_registration_check:
        warn("registration not checked (--no-registration-check, P11_LOCAL_TEST=1)")
        return info, None
    try:
        freeze = importlib.import_module("xcal.freeze")
    except Exception as e:  # noqa: BLE001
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


def select_cells(a, analysis_cells):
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


def followup_spec(criteria):
    """The followup_xbase block of the criteria (an empty dict when missing) and the alternative AP filters
    {cell: (name, filter dict)}; ValueError for a malformed filter."""
    spec = criteria.get("followup_xbase") or {}
    if not isinstance(spec, dict):
        raise ValueError("followup_xbase is not a mapping")
    alts = {}
    for cell, f in (spec.get("alt_ap_filters") or {}).items():
        if not isinstance(f, dict) or not f.get("name"):
            raise ValueError("followup_xbase.alt_ap_filters.{} needs a name and the filter keys".format(cell))
        alts[str(cell)] = (str(f["name"]), dict((k, f[k]) for k in ALT_KEYS if k in f))
    return spec, alts


# --------------------------------------------------------------------------------------------- workers
def _pass1(task):
    """Label-free lambda sums (label-free view) and oracle label sums of one shard; never raises."""
    cell, path, params, mu, assoc_iou = task
    t0 = time.time()
    try:
        sh = schema.load_shard(path, keys=AP.AP_KEYS)
        res = AP.lam_sums_shard(sh, params)
        ages, _ = AP.ap_ages_frames(sh, M.shard_ks(sh))
        res["oracle_sums"], res["oracle_diag"] = B.oracle_sums(sh, params, mu, ages, assoc_iou=assoc_iou)
        res["speed_sums"] = B.speed_window_sums(sh, params, ages)
        res.update(ok=True, error=None, rec=A.canonical_rec(str(sh["meta"]["rec"])))
    except Exception:
        res = dict(ok=False, error=traceback.format_exc(), rec=A.canonical_rec(path))
    res.update(cell=cell, path=path, file=os.path.basename(path), seconds=time.time() - t0, phase="pass1")
    return res


def _pass2(task):
    """AP tables before and after every state (and under the alternative filter) of one shard; never raises."""
    cell, path, rec, params, st, st_alt, plan, states = task
    t0 = time.time()
    try:
        sh = schema.load_shard(path, keys=AP.AP_KEYS)
        res = B.recording_ap(sh, params, st, plan, states, rec=rec, st_alt=st_alt)
        res.update(ok=True, error=None)
    except Exception:
        res = dict(ok=False, error=traceback.format_exc(), rec=rec)
    res.update(cell=cell, path=path, file=os.path.basename(path), seconds=time.time() - t0, phase="pass2")
    return res


def _jk_task(job):
    cell, filt, key, tables = job
    try:
        return cell, filt, key, M.ap_jackknife(tables), None
    except Exception:
        return cell, filt, key, None, traceback.format_exc()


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


def _fnum(x, nd=2, scale=1.0):
    x = _num(x)
    return "n/a" if x is None else "{:.{}f}".format(x * scale, nd)


def _frac(rf):
    if not rf:
        return ""
    if rf.get("status") == "n/a":
        return "n/a"
    return _fiv(rf, 2, 1.0)


def _sign(p):
    s = (p or {}).get("sign") or {}
    w = (p or {}).get("wilcoxon") or {}
    if not s:
        return "n/a"
    return "{}+/{}- p {}".format(s.get("n_pos"), s.get("n_neg"), _fnum(w.get("p"), 3))


def to_markdown(doc):
    L = ["# xbase: baselines and ceilings of the label-free box correction (xcal pilot follow-up, exploratory, "
         "not a gate)", ""]
    reg = doc["registration"]
    L.append("Created {}; code root `{}`; workers {}.".format(doc["created"], doc["code_root"], doc["workers"]))
    if reg.get("verified"):
        L.append("Registration `{}` verified (SHA256SUMS sha256 `{}`).".format(reg["dir"], reg["sha256sums_sha256"]))
    else:
        L.append("Registration not checked (local test run).")
    L.append("Criteria sha256 `{}`; explore config sha256 `{}`.".format(doc["criteria_sha256"],
                                                                        doc["explore_config_sha256"]))
    L += ["", "States (definitions in xcal/baselines.py): v1 = the frozen xap correction; lam1 = constant-velocity "
          "forecasting with full frame trust and the training clock, c + (a - mu) T vA; lam1_naive = the same "
          "without the training clock, c + a T vA; global = one label-free trust per cell; oracle_lam, oracle_vel, "
          "oracle_both = label oracles of the trust, the speed and both (ceilings, they read labels); v1_mu<d> = v1 "
          "with the internal delay off by d frames. mAP (COCO, IoU 0.50:0.95) in points; intervals: delete-one-"
          "recording jackknife-t, level {}. Recovered = (after - before) / (before at age mu - before). Paired: per "
          "recording, sign counts and the two-sided Wilcoxon signed-rank p. eq.w. = mean of per-recording mAP "
          "differences; w/o largest = the pooled difference without the recording with the most AP decision "
          "times.".format(doc["level"]), ""]
    preds = doc.get("predictions") or {}
    if preds:
        L += ["## Predictions (criteria followup_xbase, frozen before the first run)", "",
              "| prediction | supported | why | statement |", "|---|---|---|---|"]
        for name, v in preds.items():
            sup = v.get("supported")
            L.append("| {} | {} | {} | {} |".format(name, "insufficient" if sup is None else ("yes" if sup else "no"),
                                                   v.get("why"), v.get("statement")))
        for name, v in preds.items():
            L += ["", "{} comparisons:".format(name), ""]
            for c in v.get("comparisons") or []:
                L.append("- {} age {} {} vs {} ({}): {} [{}, {}]; sign {}; Wilcoxon p {} (Holm {})".format(
                    c.get("cell"), c.get("age"), c.get("state", "before(mu) - before(0)"), c.get("against", "-"),
                    c.get("filter"), _fnum(c.get("est_points")), _fnum(c.get("lo_points")),
                    _fnum(c.get("hi_points")), c.get("sign"), _fnum(c.get("wilcoxon_p"), 3),
                    _fnum(c.get("wilcoxon_p_holm"), 3)))
    for cell, d in doc["cells"].items():
        idl = d.get("internal_delay") or {}
        L += ["", "## {}".format(cell), ""]
        L.append("Dataset {}, host {}, stride {}, ks {}; internal delay mu = {} frames ({}); trust class {}.".format(
            d.get("dataset"), d.get("host"), d.get("stride"), d.get("ks"), _fnum(idl.get("mu_frames")),
            idl.get("source"), d.get("trust_class")))
        if not d.get("n_recordings"):
            L.append("No recording could be analysed.")
            continue
        g = d.get("global_trust") or {}
        L.append("Global trust per fold: {}. Oracle trusts (in-sample): {}.".format(
            ", ".join("fold {} {:.3f} ({} rows)".format(f, v[0], v[1]) for f, v in sorted(g.items())) or "n/a",
            ", ".join("a{} lam_A {} (n {}), lam_L {} (n {})".format(a, _fnum(t.get("lam_A"), 3), t.get("n_A"),
                                                                   _fnum(t.get("lam_L"), 3), t.get("n_L"))
                      for a, t in sorted((d.get("oracle_trusts") or {}).items(), key=lambda x: int(x[0])))
            or "n/a"))
        for fname, fd in (d.get("filters") or {}).items():
            L += ["", "### AP filter {} ({}); largest recording {}".format(
                fname, json.dumps((d.get("ap_filters") or {}).get(fname)), fd.get("largest_recording")), ""]
            L += ["| age | state | corrected | mAP after - before | recovered | minus v1 | paired vs before | "
                  "eq.w. after - before | w/o largest |", "|---|---|---|---|---|---|---|---|---|"]
            for a, blk in (fd.get("ages") or {}).items():
                bm = (blk.get("before") or {}).get("mAP") or {}
                L.append("| {} | before | | {} (mAP) | | | | eq.w. {} | w/o largest {} |".format(
                    a, _fiv(bm.get("pooled")), _fiv(bm.get("equal_weight")), _fnum(bm.get("without_largest"), 1,
                                                                                    100.0)))
                for s, e in (blk.get("states") or {}).items():
                    m = e.get("mAP") or {}
                    wl = m.get("without_largest") or {}
                    L.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                        a, s, e.get("n_corrected"), _fiv(m.get("after_minus_before")),
                        _frac(m.get("recovered_fraction")), _fiv(m.get("minus_v1")), _sign(m.get("paired_vs_before")),
                        _fiv(m.get("equal_weight_minus_before")), _fnum(wl.get("after_minus_before"), 1, 100.0)))
            fc = [(a, blk["fresher_cost"]) for a, blk in (fd.get("ages") or {}).items() if blk.get("fresher_cost")]
            if fc:
                L += ["", "Cost of a frame fresher than the training clock, before(mu) - before(a):", ""]
                for a, c in fc:
                    m = c.get("mAP") or {}
                    L.append("- age {}: mAP {}; paired {}; w/o largest {}".format(
                        a, _fiv(m.get("pooled")), _sign(m.get("paired")), _fnum(m.get("without_largest"), 1, 100.0)))
    refs = doc.get("train_time_references") or []
    if refs:
        L += ["", "## Train-time references (mAP before / after, points)", "",
              "| pair | age | corrected detector | before | v1 | oracle_both | retrained detector (before) |",
              "|---|---|---|---|---|---|---|"]
        for r in refs:
            L.append("| {} | {} | {} | {} | {} | {} | {} |".format(r["pair"], r["age"], r["post_hoc_cell"],
                                                                 _fnum(r["before"], 1, 100.0), _fnum(r["v1"], 1, 100.0),
                                                                 _fnum(r["oracle_both"], 1, 100.0),
                                                                 _fnum(r["retrained"], 1, 100.0)))
    failed = [(c, f) for c, d in doc["cells"].items() for f in (d.get("failed_recordings") or [])]
    if failed:
        L += ["", "## Failed recordings (excluded)", ""]
        for c, f in failed:
            L.append("- {}/{} ({}): {}".format(c, f.get("file"), f.get("phase"), f.get("error_last_line")))
    if doc.get("cells_skipped"):
        L += ["", "## Skipped cells", ""]
        for c, why in sorted(doc["cells_skipped"].items()):
            L.append("- {}: {}".format(c, why))
    return "\n".join(L) + "\n"


def _failed_entry(f):
    return dict(file=f["file"], rec=f.get("rec"), phase=f.get("phase"), error_last_line=_last_line(f["error"]),
                error="\n".join(str(f["error"]).strip().splitlines()[-20:]))


def train_time_references(cells, spec):
    """Rows comparing a post-hoc corrected detector with a retrained one at the same ages (criteria followup_xbase
    train_time_pairs: [[post_hoc_cell, retrained_cell], ...]), pooled mAP of the default filter."""
    rows = []
    for pair in spec.get("train_time_pairs") or []:
        ph, rt = str(pair[0]), str(pair[1])
        a_ph = ((cells.get(ph) or {}).get("filters") or {}).get("default") or {}
        a_rt = ((cells.get(rt) or {}).get("filters") or {}).get("default") or {}
        for a in sorted(set(a_ph.get("ages") or {}) & set(a_rt.get("ages") or {}), key=int):
            bp, br = a_ph["ages"][a], a_rt["ages"][a]

            def after(state):
                iv = ((((bp.get("states") or {}).get(state) or {}).get("mAP") or {}).get("after")) or {}
                return iv.get("est")
            rows.append({"pair": "{} vs {}".format(ph, rt), "age": int(a), "post_hoc_cell": ph,
                         "before": (((bp.get("before") or {}).get("mAP") or {}).get("pooled") or {}).get("est"),
                         "v1": after("v1"), "oracle_both": after("oracle_both"),
                         "retrained": (((br.get("before") or {}).get("mAP") or {}).get("pooled") or {}).get("est")})
    return rows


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
        return refuse("{} is schema {!r}; xbase reads {} only".format(crit_path, criteria.get("schema"),
                                                                      AP.CRITERIA_SCHEMA))
    try:
        spec, alts = followup_spec(criteria)
    except ValueError as e:
        return refuse(str(e))
    if not spec:
        warn("the criteria have no followup_xbase block: no predictions, no alternative AP filter")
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
        return refuse("the configs lack a key xbase reads or hold a bad value ({!r}) for datasets {}".format(
            e, datasets))
    assoc_iou = float((spec.get("oracle") or {}).get("assoc_iou", B.ASSOC_IOU))
    out = a.out or os.path.join(guard.P11_ROOT, roots.get("results", "explore/results"),
                                "xbase_" + time.strftime("%Y%m%d_%H%M%S"))
    if os.path.exists(out) and (not os.path.isdir(out) or os.listdir(out)):
        return refuse("{} exists and is not an empty folder; choose a new --out".format(out))
    try:
        out = guard.makedirs(out)
    except guard.GuardError as e:
        return refuse(str(e))
    say("cells {}; {} recording(s); workers {}; out {}".format(
        ", ".join(c for c, _, _, _, _ in cells), sum(len(p) for _, _, _, _, p in cells), workers, out))

    meta_of = dict((cell, (ds, host, folder, paths)) for cell, ds, host, folder, paths in cells)
    per_cell = dict((c, {"p1": [], "p2": [], "failed": []}) for c in meta_of)
    plan_of, ap_res = {}, dict((c, {"default": {}, "alt": {}}) for c in meta_of)
    tasks = [(cell, p, sets[ds]["params"], mus[cell][0], assoc_iou) for cell, ds, _, _, paths in cells
             for p in paths]
    pool = None
    if workers > 1 and len(tasks) > 1:
        pool = multiprocessing.Pool(processes=min(workers, len(tasks)))
    try:
        for res in _imap(pool, _pass1, tasks):
            slot = per_cell[res["cell"]]
            if res["ok"] and any(r["rec"] == res["rec"] for r in slot["p1"]):
                res = dict(res, ok=False, error="duplicate recording {}".format(res["rec"]))
            if res["ok"]:
                slot["p1"].append(res)
                say("{}/{}: pass 1 done ({:.1f} s)".format(res["cell"], res["rec"], res["seconds"]))
            else:
                slot["failed"].append(res)
                warn("{}/{}: failed and excluded (pass 1): {}".format(res["cell"], res["file"],
                                                                      _last_line(res["error"])))
        tasks2 = []
        for cell, (ds, _, _, _) in meta_of.items():
            ok = sorted(per_cell[cell]["p1"], key=lambda r: r["rec"])
            per_cell[cell]["p1"] = ok
            s = sets[ds]
            ks = sorted(set(int(k) for r in ok for k in r["meta"]["ks"]))
            mu, src = mus[cell]
            why = AP.mu_problem(mu, ks) if ok else "no recording passed pass 1"
            lam_by_rec = dict((r["rec"], r["lam_sums"]) for r in ok)
            fm = AP.fold_models(lam_by_rec, ks, s["params"], s["n_folds"], s["seed"]) if ok else None
            glob_ = B.fold_globals(lam_by_rec, fm, ks, s["params"]) if ok else None
            trusts = B.oracle_trusts(dict((r["rec"], r["oracle_sums"]) for r in ok), s["params"]) if ok else {}
            win = B.fold_windows(dict((r["rec"], r["speed_sums"]) for r in ok), fm) if ok else None
            states = B.states_for(mu, ks) if why is None else []
            mu_st = dict(B.mu_states(mu, ks)) if why is None else {}
            alt = alts.get(cell)
            st_alt = dict(s["st"], ap_filter=alt[1]) if alt else None
            plan_of[cell] = dict(ks=ks, mu=mu, source=src, why=why, fm=fm, glob=glob_, trusts=trusts, states=states,
                                 alt=alt, lam_by_rec=lam_by_rec, win=win)
            if why is not None:
                warn("{}: no correction ({}); AP before the correction only".format(cell, why))
            K = max(ks) if ks else 0
            nb = len(s["params"]["rho_bin_edges"])
            for r in ok:
                plan = None
                if why is None:
                    plan = {"Lam": np.asarray(fm["by_rec"][r["rec"]]["Lam"], dtype=np.float64), "mu": mu, "K": K,
                            "nb": nb, "lam_bar": glob_["by_rec"][r["rec"]], "W": win["by_rec"][r["rec"]],
                            "trusts": trusts,
                            "mu_states": mu_st,
                            "assoc_iou": assoc_iou}
                tasks2.append((cell, r["path"], r["rec"], s["params"], s["st"], st_alt, plan, states))
        for res in _imap(pool if len(tasks2) > 1 else None, _pass2, tasks2):
            slot = per_cell[res["cell"]]
            if res["ok"]:
                slot["p2"].append(res)
                say("{}/{}: pass 2 done ({:.1f} s)".format(res["cell"], res["rec"], res["seconds"]))
            else:
                slot["failed"].append(res)
                warn("{}/{}: failed and excluded (pass 2): {}".format(res["cell"], res["file"],
                                                                      _last_line(res["error"])))
        jobs = []
        for cell in meta_of:
            per_cell[cell]["p2"].sort(key=lambda r: r["rec"])
            for key, tables in B.merge_states(per_cell[cell]["p2"]).items():
                jobs.append((cell, "default", key, tables))
            if plan_of[cell]["alt"]:
                for key, tables in B.merge_states(per_cell[cell]["p2"], alt=True).items():
                    jobs.append((cell, "alt", key, tables))
            for r in per_cell[cell]["p2"]:
                r["tables"], r["tables_alt"] = {}, {}
        for cell, filt, key, res, err in _imap(pool if len(jobs) > 1 else None, _jk_task, jobs):
            if err is not None:
                warn("{}: AP of {} {} {} failed: {}".format(cell, filt, key[0], key[1], _last_line(err)))
                continue
            ap_res[cell][filt][key] = res
        del jobs
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    classes = spec.get("trust_classes") or {}
    cls_of = dict((c, k) for k, v in classes.items() for c in (v or []))
    cell_docs = {}
    for cell, (ds, host, folder, paths) in meta_of.items():
        s, p = sets[ds], plan_of[cell]
        p1, p2, failed = per_cell[cell]["p1"], per_cell[cell]["p2"], per_cell[cell]["failed"]
        ref = AP.reference_age(p["mu"], sorted(set(int(x) for r in p2 for x in r["ages"])))
        doc = dict(dataset=ds, host=host, role=TM.cell_role(cell, criteria), trust_class=cls_of.get(cell),
                   shards_dir=folder, n_shards=len(paths), n_recordings=len(p2), n_recordings_pass1=len(p1),
                   mode=_one([r["meta"]["mode"] for r in p1]) if p1 else None,
                   stride=_one([r["meta"]["stride"] for r in p1]) if p1 else None,
                   interval_ms=float(np.median([r["meta"]["interval_ms"] for r in p1])) if p1 else None,
                   ks=p["ks"], states=p["states"],
                   internal_delay=dict(mu_frames=p["mu"], source=p["source"], reference_age=ref,
                                       correction_available=p["why"] is None, why=p["why"]),
                   global_trust=dict((str(f), list(v)) for f, v in ((p["glob"] or {}).get("folds") or {}).items()),
                   oracle_trusts=dict((str(a), v) for a, v in (p["trusts"] or {}).items()),
                   speed_window=dict((str(f), {"W": v[0], "mean_error": dict((str(w), e) for w, e in v[1].items())})
                                     for f, v in ((p["win"] or {}).get("folds") or {}).items()),
                   oracle_diag={}, ap_filters={"default": s["st"]["ap_filter"]}, filters={}, notes=[])
        for r in p1:
            for a_, dg in (r.get("oracle_diag") or {}).items():
                acc = doc["oracle_diag"].setdefault(str(a_), {"n_tracked": 0, "n_associated": 0, "n_v_lab": 0})
                for k in acc:
                    acc[k] += int(dg.get(k, 0))
        if p2:
            doc["filters"]["default"] = B.cell_doc(p2, ap_res[cell]["default"], p["mu"], p["states"], s["level"])
            if p["alt"]:
                name, filt = p["alt"]
                doc["ap_filters"][name] = filt
                doc["filters"][name] = B.cell_doc(p2, ap_res[cell]["alt"], p["mu"], p["states"], s["level"],
                                                  alt=True)
        if any(f.get("phase") == "pass2" for f in failed):
            doc["notes"].append("a recording that failed in pass 2 entered the other fold's frame-trust table")
        doc["failed_recordings"] = [_failed_entry(f) for f in failed]
        if not p2:
            warn("{}: no recording could be analysed".format(cell))
        cell_docs[cell] = doc
    level = sets[datasets[0]]["level"]
    jdocs = _jsonable(cell_docs)
    preds = B.evaluate_predictions(jdocs, spec) if spec.get("trust_classes") else {}
    result = dict(schema=B.SCHEMA, created=datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
                  code_root=CODE, registration=reg, criteria=crit_path, criteria_schema=criteria.get("schema"),
                  criteria_sha256=sha256_file(crit_path), explore_config=exp_path,
                  explore_config_sha256=sha256_file(exp_path), workers=workers, level=level,
                  followup_spec=spec, predictions=preds, train_time_references=train_time_references(jdocs, spec),
                  definitions=dict(states="xcal/baselines.py module docstring", correction_v1="xcal/aprec.py",
                                   paired="xcal/pairstats.py"),
                  cells=jdocs, cells_skipped=skipped, seconds=time.time() - t_start)
    doc = _jsonable(result)
    try:
        guard.atomic_write_text(os.path.join(out, "xbase.json"), json.dumps(doc, indent=1, allow_nan=False) + "\n")
        guard.atomic_write_text(os.path.join(out, "xbase.md"), to_markdown(doc))
    except guard.GuardError as e:
        return refuse(str(e))
    n_failed = sum(len(per_cell[c]["failed"]) for c in per_cell)
    say("wrote {}: xbase.json, xbase.md ({} cell(s), {} failed recording(s), {:.0f} s)".format(
        out, len(cell_docs), n_failed, time.time() - t_start))
    for name, v in preds.items():
        sup = v.get("supported")
        say("prediction {}: {} ({})".format(name, "insufficient" if sup is None else ("supported" if sup else
                                                                                   "not supported"), v.get("why")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
