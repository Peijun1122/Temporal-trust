"""Analysis of the probe shards: per-cell summaries, the registered endpoints and the claim table (CPU only).

python scripts/analyze.py --dumps $P11_ROOT/dumps --out $P11_ROOT/results/<tag>_<time> [--cells a,b]
    [--config config/analysis.yaml] [--cells-config config/cells.yaml] [--pilot FILE] [--latency FILE]
    [--closed-loop DIR] [--density DIR] [--accept-root DIR] [--counts DIR] [--endpoints all|id,...] [--B N]

Context of the endpoints (contract 10.20): cfg, reg, cells (analysis view), lazy mappings tab (analysis.measure), k0
(measure_k0), new (measure_new_objects) and motion (motion.estimate per shard, concatenated) that raise KeyError for a
cell without shards, paths, load (schema.load_shard), density (cell -> {(rec, t_idx, obj): events per box pixel} from
scripts/event_density.py output of the cell's count cell, empty without), acceptance (cell -> "pass", "fail" or
"none" from <accept-root>/<cell>/ACCEPTANCE.json; a cell without a rule, or with a report-only rule, is "none"; a cell
whose rule has a reference but no verdict file counts as "fail", staleness costs only), completed (shards for every
recording of the cell's dataset, taken from the count-only shards of its count cell or else from every cell of the
dataset, and, for cells trained in this study, the exported weights with their dropout sidecar, read from the server
path or from the shards' meta; the DAGr cell is not completed when its reference reproduction failed), results,
pilot, latency, closed_loop and out.

Blind cells (cells.<cell>.blind): before any table of the cell is built, the registered manifest
($P11_ROOT/<registration.blind.<cell>.manifest>) is verified against this code tree (p11.manifest.verify). A missing
or mismatching manifest leaves the cell out with [!]: its tables do not exist and every endpoint that names it treats
it as missing. After the first successful analysis $P11_ROOT/registration/blind_first_analysis_<cell>.json (time,
manifest digest, output folder) is written once through the guard; later runs print when the cell was analysed.

Endpoints: cfg["endpoints"] in file order, p11.<module>.<function>(ctx, spec) with spec["id"] set; an entry whose
"requires" did not pass is not called and gets status "skipped_by_sequence"; an exception is logged with its
traceback in endpoints_errors.txt and the endpoint gets status "not_run" (never a silent pass). Then
p11.ep_gateu.forest (pooling by combination, no truncation, pool: false honoured) and the claim table
(p11.claims.evaluate). Outputs in --out (a new folder; files are never overwritten): summary.json (cells, endpoints,
claims, registration, recording sets, acceptance, completion, blind checks, code hashes), summary.md
(report.to_markdown and claims.to_markdown), endpoints.json, claims.json, claims.md and the files endpoints write
through ctx["out"] (error_model_<cell>.json).
"""
import argparse
import glob
import hashlib
import importlib
import json
import os
import sys
import time
import traceback
from collections.abc import Mapping

import numpy as np
import yaml

CODE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, CODE)
from p11 import analysis as A, assoc, claims, ep_gateu, guard, manifest, motion, report, schema, stats  # noqa: E402

LAB_KEYS = ("lab_us", "lab_t_idx", "lab_row", "lab_box", "lab_cls", "lab_track", "lab_track_probe", "lab_frame_us",
            "lab_frame_idx", "lab_eval", "lab_decision", "lab_ign_box", "lab_ign_t_idx")
MEASURE_KEYS = tuple(schema.ROW_FIELDS) + tuple(schema.OPTIONAL_ROW_FIELDS) + ("cls_scores",) + LAB_KEYS
MOTION_KEYS = MEASURE_KEYS + ("det_t_idx", "det_box", "det_score", "det_cls", "det_arm", "det_k", "det_frames")
CONTRACT_KEYS = ("id", "status", "naming", "pass", "pass_all", "n_named", "wording", "secondary", "notes")


def say(msg):
    print("[analyze] " + msg, flush=True)


def _jsonable(o):
    if isinstance(o, (dict, Mapping)):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set, frozenset)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return None if not np.isfinite(o) else float(o)
    if o is None or isinstance(o, str):
        return o
    return str(o)


class Lazy(Mapping):
    """cell -> value computed on first access and kept; a cell outside `keys` raises KeyError. `in` never computes."""

    def __init__(self, keys, fn):
        self._keys = list(keys)
        self._fn = fn
        self._cache = {}

    def __getitem__(self, key):
        if key not in self._keys:
            raise KeyError(key)
        if key not in self._cache:
            self._cache[key] = self._fn(key)
        return self._cache[key]

    def __contains__(self, key):
        return key in self._keys

    def __iter__(self):
        return iter(self._keys)

    def __len__(self):
        return len(self._keys)


class DensityMap(Mapping):
    """cell -> {(rec, t_idx, obj): density} read from <root>/<count cell>/<rec>.npz; {} for a cell without data."""

    def __init__(self, root, count_cell_of, cells):
        self._root, self._cc, self._cells, self._cache = root, count_cell_of, list(cells), {}

    def _files(self, cell):
        if not self._root:
            return []
        d = os.path.join(self._root, self._cc.get(cell, cell))
        return [f for f in sorted(glob.glob(os.path.join(d, "*.npz"))) if not os.path.basename(f).startswith(".")]

    def __getitem__(self, cell):
        cc = self._cc.get(cell, cell)
        if cc not in self._cache:
            out = {}
            for f in self._files(cell):
                rec = A.canonical_rec(f)
                with np.load(f, allow_pickle=False) as z:
                    for t, r, d in zip(z["t_idx"], z["row"], z["density"]):
                        out[(rec, int(t), int(r))] = float(d)
            self._cache[cc] = out
        return self._cache[cc]

    def __contains__(self, cell):
        return bool(self._files(cell))

    def __iter__(self):
        return iter([c for c in self._cells if c in self])

    def __len__(self):
        return len(list(iter(self)))


def shard_paths(root, cell):
    return [f for f in sorted(glob.glob(os.path.join(root, cell, "*.npz"))) if not os.path.basename(f).startswith(".")]


def _yaml(path):
    if not path or not os.path.isfile(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _json(path):
    if not path:
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# --------------------------------------------------------------------------------------------- acceptance, completion
def acceptance_map(cells, cells_yaml, accept_root):
    out, notes = {}, []
    for cell in cells:
        rule = (cells_yaml.get(cell) or {}).get("acceptance")
        path = os.path.join(accept_root, cell, "ACCEPTANCE.json") if accept_root else ""
        if path and os.path.isfile(path):
            v = (_json(path) or {}).get("verdict")
            out[cell] = v if v in ("pass", "fail", "none") else "fail"
            if out[cell] != v:
                notes.append("[!] {}: ACCEPTANCE.json verdict {!r} read as fail".format(cell, v))
        elif not rule or (rule.get("reference_cell") is None and rule.get("ref_value") is None):
            out[cell] = "none"
        else:
            out[cell] = "fail"
            notes.append("[!] {}: acceptance rule but no {}: counted as failed (staleness costs only)".format(
                cell, path or "accept root"))
    return out, notes


def trained_ok(cell, c_yaml, paths, load):
    """Training finished: the exported weights and their sidecar on the server, a final.pt (with DONE.json beside it
    when the wrapper writes one) of a CAFR run folder, or a dropout sidecar in the meta of every shard (the probe read
    the sidecar of the exported weights)."""
    for p in c_yaml.get("ckpt") or []:
        p = str(p)
        if os.path.isfile(p) and os.path.isfile(p + ".p11_dropout.json"):
            return True, "exported weights with sidecar"
        if os.path.basename(p) == "final.pt" and os.path.isfile(p):
            return True, "final.pt" + (" and DONE.json" if os.path.isfile(os.path.join(os.path.dirname(p),
                                                                                       "DONE.json")) else "")
    metas = [load(p, keys=[])["meta"] for p in paths]
    if metas and all(isinstance(m.get("dropout"), dict) for m in metas):
        return True, "dropout sidecar in the shards' meta"
    return False, "no finished training found"


def completed_map(cells, paths, cells_yaml, ana_cells, counts_root, acceptance, load):
    out, info = {}, {}
    have = {c: set(A.canonical_rec(p) for p in paths.get(c, [])) for c in cells}
    by_ds = {}
    for c in cells:
        by_ds.setdefault((ana_cells.get(c) or {}).get("dataset"), set()).update(have[c])
    for c in cells:
        cy = cells_yaml.get(c) or {}
        cc = cy.get("count_cell") or c
        univ = set(A.canonical_rec(p) for p in shard_paths(counts_root, cc)) if counts_root else set()
        src = "count cell {}".format(cc)
        if not univ:
            univ, src = by_ds.get((ana_cells.get(c) or {}).get("dataset"), set()), "cells of the dataset"
        done = bool(have[c]) and univ <= have[c]
        why = "" if done else ("no shards" if not have[c] else "missing recordings {}".format(sorted(univ - have[c])[:5]))
        if done and cy.get("training"):
            ok, why2 = trained_ok(c, cy, paths.get(c, []), load)
            done, why = ok, why2
        if done and (cy.get("acceptance") or {}).get("ref_value") is not None and acceptance.get(c) == "fail":
            done, why = False, "reference reproduction failed (missing cell)"
        out[c] = bool(done)
        info[c] = dict(completed=bool(done), recordings=len(have[c]), universe=len(univ), universe_source=src, why=why)
    return out, info


# --------------------------------------------------------------------------------------------- blind cells
def manifest_path(reg, cell):
    m = ((reg.get("blind") or {}).get(cell) or {}).get("manifest") or \
        "registration/blind_manifest_{}.json".format(cell)
    return m if os.path.isabs(m) else os.path.join(guard.P11_ROOT, m)


def blind_check(reg, cell):
    path = manifest_path(reg, cell)
    if not os.path.isfile(path):
        return False, dict(status="no manifest", path=path)
    v = manifest.verify(_json(path), CODE)
    return bool(v["ok"]), dict(v, status="verified" if v["ok"] else "mismatch", path=path)


def first_analysis_record(cell, info, out_dir):
    path = os.path.join(guard.P11_ROOT, "registration", "blind_first_analysis_{}.json".format(cell))
    if os.path.exists(path):
        prev = _json(path) or {}
        say("the blind cell {} was analysed before, at {} (output {})".format(cell, prev.get("time"), prev.get("out")))
        return dict(prev, first=False, path=path)
    rec = dict(cell=cell, time=time.strftime("%Y-%m-%d %H:%M:%S"), manifest_sha256=info.get("manifest_sha256"),
               manifest=info.get("path"), out=os.path.abspath(out_dir))
    guard.makedirs(os.path.dirname(path))
    guard.atomic_write_text(path, json.dumps(rec, indent=1))
    say("first analysis of the blind cell {} recorded in {}".format(cell, path))
    return dict(rec, first=True, path=path)


# --------------------------------------------------------------------------------------------- endpoints
def result_stub(eid, spec, status, why):
    return {"id": eid, "status": status, "detectors": {},
            "naming": {"method": spec.get("naming", "none"), "alpha": spec.get("alpha"), "named": [], "p": {}},
            "pass": False, "pass_all": False, "n_named": 0, "wording": {}, "secondary": {}, "notes": [why]}


def normalize(r, eid, spec):
    """Contract keys (9.3) present on every result; a result that is not a dict becomes not_run."""
    if not isinstance(r, dict):
        return result_stub(eid, spec, "not_run", "the endpoint returned {}".format(type(r).__name__))
    r = dict(r)
    r.setdefault("id", eid)
    r.setdefault("status", "ok")
    r.setdefault("naming", {"method": spec.get("naming", "none"), "alpha": spec.get("alpha"), "named": [], "p": {}})
    r.setdefault("pass", False)
    r.setdefault("pass_all", False)
    r.setdefault("n_named", len((r.get("naming") or {}).get("named") or []))
    for k in ("wording", "secondary"):
        r.setdefault(k, {})
    r.setdefault("notes", [])
    if not any(k in r for k in ("detectors", "combinations", "cells")):
        r["detectors"] = {}
    return r


def run_endpoints(ctx, cfg, selected, errors):
    results = ctx["results"]
    for eid, spec0 in (cfg.get("endpoints") or {}).items():
        if selected and eid not in selected:
            continue
        spec = dict(spec0 or {})
        spec.setdefault("id", eid)
        req = [str(x) for x in (spec.get("requires") or [])]
        failed = [x for x in req if not (x in results and bool(results[x].get("pass")))]
        t0 = time.time()
        if failed:
            results[eid] = result_stub(eid, spec, "skipped_by_sequence", "requires {} to pass".format(", ".join(failed)))
            say("{}: skipped by the testing sequence (requires {})".format(eid, ", ".join(failed)))
            continue
        try:
            fn = getattr(importlib.import_module("p11." + str(spec["module"])), str(spec["function"]))
            r = normalize(fn(ctx, spec), eid, spec)
        except Exception as e:  # noqa: BLE001  an endpoint never passes silently
            errors.append("{}: {}.{}\n{}".format(eid, spec.get("module"), spec.get("function"), traceback.format_exc()))
            r = result_stub(eid, spec, "not_run", "exception: {}: {}".format(type(e).__name__, e))
            say("[!] {}: {} ({}); see endpoints_errors.txt".format(eid, type(e).__name__, e))
        results[eid] = r
        say("{}: status {}, pass {} ({:.0f} s)".format(eid, r.get("status"), r.get("pass"), time.time() - t0))
    return results


# --------------------------------------------------------------------------------------------- per cell
def describe_cell(ctx, cell, B, seed, cell_errors):
    c = ctx["cells"][cell]
    ds = c.get("dataset")
    tab = ctx["tab"][cell]
    s = dict(rows=int(len(tab["k"])), shards=len(ctx["paths"][cell]), skipped=tab.get("_skipped"),
             track_source=tab.get("_track_sources"), reference=c.get("reference", "sync"))
    recs = sorted({A.canonical_rec(p) for p in ctx["paths"][cell]})
    plan = stats.resample_plan(recs, B=B, seed=seed)
    reg = ctx["reg"]
    density = ctx["density"][cell]

    def part(name, fn):
        try:
            s[name] = fn()
        except Exception as e:  # noqa: BLE001
            cell_errors.append("{} {}: {}\n{}".format(cell, name, e, traceback.format_exc()))
            s[name] = dict(status="error", why="{}: {}".format(type(e).__name__, e))
    part("thresholds", lambda: report.thresholds(reg, ds))
    part("measures", lambda: report.cell_measures(tab, reg, plan, ds, density=density))
    if c.get("gate_a"):
        part("gate_a", lambda: report.gate_a(tab, reg, plan, ds))
    part("controls", lambda: report.controls_cell(tab, reg, plan, ds))
    if c.get("reference") == "lag1":
        part("protocol", lambda: report.protocol_measures(tab, reg, plan, ds))
    if c.get("recalibration") or c.get("reference") == "lag1":
        part("recalibration", lambda: report.recalibration(tab, reg, ds))
    part("conditions", lambda: report.conditions(tab, reg, ds))
    if c.get("host") == "era":
        part("router_by_rho", lambda: report.router_by_rho(tab, reg, ds))
    part("robustness", lambda: report.robustness(tab, reg, ds))
    part("new_objects", lambda: report.new_objects(ctx["new"][cell], reg, ds))
    part("gate_u", lambda: report.gate_u_cell(tab, reg, plan))
    if c.get("reference") == "lag1" and isinstance(s.get("gate_u"), dict):
        s["gate_u"]["exploratory"] = "synchronous reference, outside the training pairing; not pooled"
    if c.get("exploratory"):
        s["exploratory"] = c.get("exploratory")
    val = []
    for p in ctx["paths"][cell]:
        sh = ctx["load"](p, keys=["lab_us", "lab_t_idx", "lab_box", "lab_cls", "lab_track"])
        if len(sh["lab_track"]) and (np.asarray(sh["lab_track"]) >= 0).any():
            val.append(assoc.validate(sh["lab_us"], sh["lab_t_idx"], sh["lab_box"], sh["lab_cls"], sh["lab_track"]))
    if val:
        agg = {}
        for v in val:
            for b, d in v["bins"].items():
                a = agg.setdefault(b, {})
                for kk, vv in d.items():
                    a[kk] = a.get(kk, 0) + vv
        s["association_validation"] = dict(edges=val[0]["edges"], bins=agg)
    return s


# --------------------------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dumps", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cells", default="")
    ap.add_argument("--config", default=os.path.join(CODE, "config", "analysis.yaml"))
    ap.add_argument("--cells-config", default="", help="default: cells.yaml beside --config")
    ap.add_argument("--pilot", default="")
    ap.add_argument("--latency", default="")
    ap.add_argument("--closed-loop", default="", help="folder with closed_loop.json of scripts/closed_loop.py")
    ap.add_argument("--density", default="", help="scripts/event_density.py output root (one folder per count cell)")
    ap.add_argument("--accept-root", default=os.path.join(guard.P11_ROOT, "accept"))
    ap.add_argument("--counts", default=os.path.join(guard.P11_ROOT, "phase0", "counts"),
                    help="count-only shards: the recording set of each dataset")
    ap.add_argument("--endpoints", default="all")
    ap.add_argument("--B", type=int, default=0)
    a = ap.parse_args(argv)
    t_start = time.time()
    if os.path.isdir(a.out) and os.listdir(a.out):
        say("[!] {} exists and is not empty: pick a new --out (results are never overwritten)".format(a.out))
        return 1
    cfg = _yaml(a.config)
    reg = cfg["registration"]
    cells_yaml = (_yaml(a.cells_config or os.path.join(os.path.dirname(os.path.abspath(a.config)), "cells.yaml"))
                  .get("cells") or {})
    ana_cells = cfg.get("cells") or {}
    B = int(a.B or reg.get("bootstrap", 2000))
    seed = int(reg.get("seed", 20261124))
    want = [c for c in a.cells.split(",") if c] or list(ana_cells)
    unknown = [c for c in want if c not in ana_cells]
    if unknown:
        say("[!] unknown cells {}; the analysis view has {}".format(unknown, list(ana_cells)))
        return 1
    notes, blind = [], {}
    acceptance, acc_notes = acceptance_map(list(ana_cells), cells_yaml, a.accept_root)
    notes += acc_notes
    for n in acc_notes:
        say(n)
    paths = {}
    for cell in want:
        ps = shard_paths(a.dumps, cell)
        if not ps:
            say("{}: no shards".format(cell))
            continue
        if (ana_cells.get(cell) or {}).get("blind"):
            ok, info = blind_check(reg, cell)
            blind[cell] = info
            if not ok:
                say("[!] blind cell {} skipped: manifest {} ({}); its endpoints treat it as missing".format(
                    cell, info.get("path"), info.get("status")))
                notes.append("blind cell {} not analysed: manifest {}".format(cell, info.get("status")))
                continue
        rule = (cells_yaml.get(cell) or {}).get("acceptance") or {}
        if rule.get("ref_value") is not None and acceptance.get(cell) != "pass":
            # a reference reproduction comes before any arm is read (preregistration section 4): no table, no record
            say("[!] {} skipped: its reference reproduction has not passed (acceptance {}); it is a missing "
                "cell".format(cell, acceptance.get(cell)))
            notes.append("{} not analysed: reference reproduction {}".format(cell, acceptance.get(cell)))
            if cell in blind:
                blind[cell]["status"] = "reference reproduction not passed"
            continue
        paths[cell] = ps
    guard.makedirs(a.out)
    load = schema.load_shard
    cells = list(paths)
    count_cell_of = {c: (cells_yaml.get(c) or {}).get("count_cell") or c for c in ana_cells}
    completed, completion = completed_map(list(ana_cells), paths, cells_yaml, ana_cells, a.counts, acceptance, load)
    rho_hat = dict(reg.get("rho_hat") or {})

    def measured(fn):
        def build(cell):
            tabs = [fn(load(p, keys=MEASURE_KEYS)) for p in paths[cell]]
            out = A.concat(tabs)
            out["_track_sources"] = sorted({str(t.get("_track_source")) for t in tabs})
            return out
        return build

    def motion_of(cell):
        return motion.concat([motion.estimate(load(p, keys=MOTION_KEYS), rho_hat) for p in paths[cell]])

    ctx = dict(cfg=cfg, reg=reg, cells=ana_cells, tab=Lazy(cells, measured(A.measure)),
               k0=Lazy(cells, measured(A.measure_k0)), new=Lazy(cells, measured(A.measure_new_objects)),
               motion=Lazy(cells, motion_of), paths=paths, load=load,
               density=DensityMap(a.density, count_cell_of, cells), acceptance=acceptance, completed=completed,
               results={}, pilot=_json(a.pilot), latency=_json(a.latency),
               closed_loop=_json(os.path.join(a.closed_loop, "closed_loop.json")) if a.closed_loop else None,
               out=os.path.abspath(a.out))
    summary = dict(cells={}, registration=reg, datasets={}, acceptance=acceptance, completion=completion, blind=blind,
                   inputs=dict(dumps=os.path.abspath(a.dumps), pilot=a.pilot or None, latency=a.latency or None,
                               closed_loop=a.closed_loop or None, density=a.density or None,
                               accept_root=a.accept_root, counts=a.counts), notes=notes)
    cell_errors, errors = [], []
    recs_by_ds = {}
    for cell in cells:
        t0 = time.time()
        try:
            summary["cells"][cell] = describe_cell(ctx, cell, B, seed, cell_errors)
        except Exception as e:  # noqa: BLE001
            cell_errors.append("{}: {}\n{}".format(cell, e, traceback.format_exc()))
            summary["cells"][cell] = dict(status="error", why="{}: {}".format(type(e).__name__, e))
        recs_by_ds.setdefault(ana_cells[cell]["dataset"], {})[cell] = {A.canonical_rec(p) for p in paths[cell]}
        say("{}: described in {:.0f} s".format(cell, time.time() - t0))
    for ds, by_cell in recs_by_ds.items():
        union = set().union(*by_cell.values())
        inter = set.intersection(*by_cell.values())
        summary["datasets"][ds] = dict(cells=sorted(by_cell), recordings_union=len(union), recordings_common=len(inter),
                                       recordings=sorted(union),
                                       missing={c: sorted(union - r) for c, r in by_cell.items() if union - r})
    summary["contrasts"] = {}
    for con in cfg.get("contrasts") or []:
        x, y = con["a"], con["b"]
        if x in cells and y in cells:
            try:
                summary["contrasts"]["{}_vs_{}".format(x, y)] = dict(report.contrast(
                    ctx["tab"][x], ctx["tab"][y], reg, ana_cells[x]["dataset"], int(con["k"]),
                    con.get("reference", "sync")), a=x, b=y, role=con.get("role"))
            except Exception as e:  # noqa: BLE001
                cell_errors.append("contrast {}-{}: {}\n{}".format(x, y, e, traceback.format_exc()))
    if "faod_pku_align" in cells and "faod_pku_ts" in cells:
        try:
            summary["faod_ts_split"] = report.faod_ts_split(ctx["tab"]["faod_pku_align"], ctx["tab"]["faod_pku_ts"])
        except Exception as e:  # noqa: BLE001
            cell_errors.append("faod_ts_split: {}\n{}".format(e, traceback.format_exc()))
    selected = set() if a.endpoints in ("", "all") else {x for x in a.endpoints.split(",") if x}
    results = run_endpoints(ctx, cfg, selected, errors)
    if "p11.gateb" in sys.modules:  # the gate B endpoints are done: free their cached image builds
        sys.modules["p11.gateb"].clear_cache()
    try:
        summary["forest"] = ep_gateu.forest(ctx, dict((cfg.get("endpoints") or {}).get("PE5") or {}))
    except Exception as e:  # noqa: BLE001
        errors.append("forest: {}\n{}".format(e, traceback.format_exc()))
        summary["forest"] = dict(status="not_run", why="{}: {}".format(type(e).__name__, e))
    rows = claims.evaluate(cfg.get("claims") or [], results, reg)
    code_hashes = {}
    for p in sorted(glob.glob(os.path.join(CODE, "p11", "*.py"))) + sorted(glob.glob(os.path.join(CODE, "config",
                                                                                                    "*.yaml"))):
        code_hashes[os.path.relpath(p, CODE).replace(os.sep, "/")] = sha256_file(p)
    for path in (a.config, a.cells_config):
        if path and os.path.isfile(path):
            code_hashes["used:" + os.path.abspath(path)] = sha256_file(path)
    summary.update(endpoints=results, claims=rows, code_sha256=code_hashes,
                   endpoint_errors=[e.splitlines()[0] for e in errors],
                   cell_errors=[e.splitlines()[0] for e in cell_errors],
                   created=time.strftime("%Y-%m-%d %H:%M:%S"), seconds=round(time.time() - t_start, 1))
    js = _jsonable(summary)
    out = a.out
    guard.atomic_write_text(os.path.join(out, "endpoints.json"), json.dumps(js["endpoints"], indent=1))
    guard.atomic_write_text(os.path.join(out, "claims.json"), json.dumps(js["claims"], indent=1))
    guard.atomic_write_text(os.path.join(out, "claims.md"), claims.to_markdown(rows))
    guard.atomic_write_text(os.path.join(out, "summary.json"), json.dumps(js, indent=1))
    guard.atomic_write_text(os.path.join(out, "summary.md"), report.to_markdown(js) + "\n" + claims.to_markdown(rows))
    if errors or cell_errors:
        guard.atomic_write_text(os.path.join(out, "endpoints_errors.txt"), "\n\n".join(errors + cell_errors) + "\n")
        say("[!] {} endpoint and {} cell errors: {}".format(len(errors), len(cell_errors),
                                                          os.path.join(out, "endpoints_errors.txt")))
    for cell, info in blind.items():
        if cell in paths and completed.get(cell):
            first_analysis_record(cell, info, out)
        elif cell in paths:
            say("[!] blind cell {} not completed ({}): no first-analysis record written".format(
                cell, completion.get(cell, {}).get("why")))
    say("wrote {}: summary.json, summary.md, endpoints.json, claims.json, claims.md ({:.0f} s)".format(
        out, time.time() - t_start))
    return 0


if __name__ == "__main__":
    sys.exit(main())
