"""Acceptance of a fine-tuned cell against its reference weights, and of the blind DAGr cell against its published mAP.

Comparison mode (ERA-Det and FAOD dropout fine-tunes, the CAFR DSEC-Det fine-tune; preregistration section 4):
  python scripts/acceptance.py --cell era_pku_ft --accept-root $P11_ROOT/accept --ref-root $P11_ROOT/phase0/sync \
      --ref-cell era_pku_s0 --metric mAP --max-drop 1.0 [--out FILE]
  Reads the sync-only shards with detections of the fine-tuned weights (<accept-root>/<cell>/) and of the reference
  weights (<ref-root>/<ref-cell>/), keeps the recordings and decision times stored in both (canonical recording and
  label index; a mismatch is reported), computes AP with the dataset's registration.ap_filter and passes when the
  point estimate of AP_ft - AP_ref is at least -max_drop points (one-sided reading). The paired delete-one-recording
  jackknife interval of the difference is reported, not used for the verdict.
Report-only mode (CAFR PKU-DAVIS-SOD seeds, no released weights): --ref-cell none; the verdict is "none".
Reference-value mode (blind DAGr cell; reads only detections and labels):
  python scripts/acceptance.py --cell dagr_dsec --ref-value 41.9 --arm lag --k 1 --tolerance 1.0 [--dumps DIR]
  mAP of the stored lag-1 detections of the full cell with the dsec_dagr AP filter; pass when |mAP - 41.9| <= 1.0.

Settings not given on the command line come from cells.<cell>.acceptance (config/cells.yaml). The verdict JSON goes
to <accept-root>/<cell>/ACCEPTANCE.json unless --out names another file; it is written through the write guard and
never overwritten (delete it by hand to rerun). Exit 0 on pass or report only, 2 on failure, 1 on an input error.
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import yaml

CODE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, CODE)
from p11 import apeval, guard, schema, stats  # noqa: E402

KEYS = ("det_t_idx", "det_box", "det_score", "det_cls", "det_arm", "det_k", "det_frames", "lab_us", "lab_t_idx",
        "lab_row", "lab_box", "lab_cls", "lab_ign_box", "lab_ign_t_idx")
METRICS = ("mAP", "AP50", "AP75")
NONE_NAMES = ("", "none", "null")


def load_cell(root, cell):
    files = [f for f in sorted(glob.glob(os.path.join(root, cell, "*.npz"))) if not os.path.basename(f).startswith(".")]
    return [schema.load_shard(f, keys=KEYS) for f in files]


def num_classes(shards):
    n = 0
    for s in shards:
        n = max(n, int(s["meta"].get("num_classes", 0) or 0))
    return n


def points(tables, metric, weights=None):
    return 100.0 * float(apeval.ap_from_tables(tables, weights)[metric])


def _interval(jk):
    return {k: jk.get(k) for k in ("est", "lo", "hi", "se", "df", "level", "R", "n_ok", "status")}


def compare(ft, ref, metric, max_drop, ap_filter, level=0.95):
    """AP of both runs on their common frames, the difference in points and its paired jackknife interval."""
    fr_ft = apeval.common_frames(ft, [("sync", 0)])
    fr_ref = apeval.common_frames(ref, [("sync", 0)])
    common = fr_ft & fr_ref
    recs_ft = sorted({r for r, _ in fr_ft})
    recs_ref = sorted({r for r, _ in fr_ref})
    out = dict(frames=len(common), frames_ft=len(fr_ft), frames_ref=len(fr_ref),
               frames_only_ft=len(fr_ft - fr_ref), frames_only_ref=len(fr_ref - fr_ft),
               recs_only_ft=sorted(set(recs_ft) - set(recs_ref)), recs_only_ref=sorted(set(recs_ref) - set(recs_ft)))
    out["frames_mismatch"] = bool(out["frames_only_ft"] or out["frames_only_ref"])
    if not common:
        return out
    nc = max(num_classes(ft), num_classes(ref))
    t_ft = apeval.match_tables(apeval.image_items(ft, "sync", 0, frames=common, ap_filter=ap_filter), nc)
    t_ref = apeval.match_tables(apeval.image_items(ref, "sync", 0, frames=common, ap_filter=ap_filter), nc)
    recs = sorted({r for r, _ in common})

    def diff(kept):
        keep = set(kept)
        w = {r: (1.0 if r in keep else 0.0) for r in recs}
        return points(t_ft, metric, w) - points(t_ref, metric, w)

    ap_ft, ap_ref = points(t_ft, metric), points(t_ref, metric)
    jk = stats.jackknife_fn(recs, diff, level=level)
    d = ap_ft - ap_ref
    out.update(ap_ft=ap_ft, ap_ref=ap_ref, diff=d, interval=_interval(jk), recordings=len(recs), recording_list=recs,
               max_drop=float(max_drop), rule="AP_ft - AP_ref >= -max_drop on the point estimate (points)")
    out["pass"] = bool(np.isfinite(d) and d >= -float(max_drop))
    return out


def report_only(ft, metric, ap_filter, level=0.95):
    fr = apeval.common_frames(ft, [("sync", 0)])
    out = dict(frames=len(fr), rule="report only: no reference weights")
    if not fr:
        return out
    tables = apeval.match_tables(apeval.image_items(ft, "sync", 0, frames=fr, ap_filter=ap_filter), num_classes(ft))
    recs = sorted({r for r, _ in fr})
    jk = stats.jackknife_fn(recs, lambda kept: points(tables, metric, {r: float(r in set(kept)) for r in recs}),
                            level=level)
    out.update(ap_ft=points(tables, metric), interval=_interval(jk), recordings=len(recs), recording_list=recs)
    return out


def reference_value(shards, arm, k, ref_value, tolerance, ap_filter, level=0.95):
    """mAP (points) of the stored (arm, k) detections of the full cell against a published value."""
    items = apeval.image_items(shards, arm, k, ap_filter=ap_filter)
    out = dict(frames=len(items), arm=arm, k=int(k), ref_value=float(ref_value), tolerance=float(tolerance),
               rule="|mAP - ref_value| <= tolerance (points)")
    if not items:
        return out
    tables = apeval.match_tables(items, num_classes(shards))
    recs = sorted({it["rec"] for it in items})
    m = points(tables, "mAP")
    jk = stats.jackknife_fn(recs, lambda kept: points(tables, "mAP", {r: float(r in set(kept)) for r in recs}),
                            level=level)
    out.update(map=m, diff=m - float(ref_value), interval=_interval(jk), recordings=len(recs), recording_list=recs)
    out["pass"] = bool(np.isfinite(m) and abs(m - float(ref_value)) <= float(tolerance))
    return out


def _cfg(path):
    try:
        with open(path, encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except OSError:
        return {}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Acceptance of a fine-tuned cell or of the blind DAGr cell")
    ap.add_argument("--cell", required=True)
    ap.add_argument("--accept-root", default=None, help="default $P11_ROOT/accept")
    ap.add_argument("--ref-root", default=None, help="folder of the reference cell's sync-only shards")
    ap.add_argument("--ref-cell", default=None, help="reference cell; 'none' for report only")
    ap.add_argument("--metric", default=None, choices=METRICS)
    ap.add_argument("--max-drop", type=float, default=None)
    ap.add_argument("--ref-value", type=float, default=None, help="published mAP (reference-value mode)")
    ap.add_argument("--arm", default=None)
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--tolerance", type=float, default=None)
    ap.add_argument("--dumps", default=None, help="reference-value mode: folder of <cell>/*.npz (default "
                                                   "$P11_ROOT/dumps)")
    ap.add_argument("--dataset", default=None, help="strata key of the AP filter (default cells.<cell>.dataset)")
    ap.add_argument("--level", type=float, default=0.95)
    ap.add_argument("--out", default=None, help="default <accept-root>/<cell>/ACCEPTANCE.json")
    ap.add_argument("--cells-config", default=os.path.join(CODE, "config", "cells.yaml"))
    ap.add_argument("--analysis-config", default=os.path.join(CODE, "config", "analysis.yaml"))
    a = ap.parse_args(argv)

    cells = (_cfg(a.cells_config).get("cells") or {})
    cell_cfg = cells.get(a.cell) or {}
    acc = cell_cfg.get("acceptance") or {}
    reg = (_cfg(a.analysis_config).get("registration") or {})
    ds = a.dataset or cell_cfg.get("dataset")
    if ds is None:
        print("[!] acceptance: no dataset for cell {} (pass --dataset)".format(a.cell))
        return 1
    ap_filter = (reg.get("ap_filter") or {}).get(ds, {}) or {}
    accept_root = a.accept_root or os.path.join(guard.P11_ROOT, "accept")
    out_path = a.out or os.path.join(accept_root, a.cell, "ACCEPTANCE.json")
    ref_value = a.ref_value if a.ref_value is not None else acc.get("ref_value")
    explicit_ref = a.ref_cell is not None
    res = dict(cell=a.cell, dataset=ds, ap_filter=ap_filter, level=a.level,
               created=time.strftime("%Y-%m-%d %H:%M:%S"))

    if ref_value is not None and not explicit_ref:
        arm = a.arm or acc.get("arm", "lag")
        k = a.k if a.k is not None else int(acc.get("k", 1))
        tol = a.tolerance if a.tolerance is not None else float(acc.get("tolerance", 1.0))
        dumps = a.dumps or os.path.join(guard.P11_ROOT, "dumps")
        shards = load_cell(dumps, a.cell)
        if not shards:
            print("[!] acceptance: no shards of {} under {}".format(a.cell, dumps))
            return 1
        r = reference_value(shards, arm, k, ref_value, tol, ap_filter, a.level)
        res.update(r, mode="reference_value", dumps=os.path.abspath(dumps), metric="mAP")
        if "pass" not in r:
            print("[!] acceptance: no stored {} k={} frames in {}".format(arm, k, a.cell))
            return 1
        line = "[acceptance] {}: mAP {:.2f} vs published {:.2f} (tolerance {:.2f}) over {} recordings, {} frames".format(
            a.cell, r["map"], ref_value, tol, r["recordings"], r["frames"])
    else:
        ref_cell = a.ref_cell if explicit_ref else acc.get("reference_cell")
        metric = a.metric or acc.get("metric") or "mAP"
        ft = load_cell(accept_root, a.cell)
        if not ft:
            print("[!] acceptance: no shards of {} under {}".format(a.cell, accept_root))
            return 1
        res.update(metric=metric, accept_root=os.path.abspath(accept_root))
        if ref_cell is None or str(ref_cell).strip().lower() in NONE_NAMES:
            r = report_only(ft, metric, ap_filter, a.level)
            res.update(r, mode="report_only", ref_cell=None)
            res["pass"] = None
            res["verdict"] = "none"
            line = "[acceptance] {}: report only, sync {} {:.2f} over {} frames".format(
                a.cell, metric, r.get("ap_ft", float("nan")), r.get("frames", 0))
        else:
            ref_root = a.ref_root
            if ref_root is None:
                rr = acc.get("reference_root") or "phase0/sync"
                ref_root = rr if os.path.isabs(rr) else os.path.join(guard.P11_ROOT, rr)
            max_drop = a.max_drop if a.max_drop is not None else float(acc.get("max_drop", 1.0))
            ref = load_cell(ref_root, ref_cell)
            if not ref:
                print("[!] acceptance: no shards of the reference {} under {}".format(ref_cell, ref_root))
                return 1
            r = compare(ft, ref, metric, max_drop, ap_filter, a.level)
            res.update(r, mode="compare", ref_cell=ref_cell, ref_root=os.path.abspath(ref_root))
            if "pass" not in r:
                print("[!] acceptance: {} and {} share no decision time ({} and {} frames)".format(
                    a.cell, ref_cell, r["frames_ft"], r["frames_ref"]))
                return 1
            iv = r["interval"]
            line = ("[acceptance] {}: {} {:.2f} vs {} {:.2f}, difference {:+.2f} points (95% jackknife {:+.2f} to "
                    "{:+.2f}), at most {:.1f} below allowed, {} recordings, {} frames").format(
                a.cell, metric, r["ap_ft"], ref_cell, r["ap_ref"], r["diff"], iv["lo"], iv["hi"], max_drop,
                r["recordings"], r["frames"])
            if r["frames_mismatch"]:
                line += "; frames only in {}: {}, only in {}: {} (recordings {} / {})".format(
                    a.cell, r["frames_only_ft"], ref_cell, r["frames_only_ref"], r["recs_only_ft"], r["recs_only_ref"])
    if res.get("verdict") != "none":
        res["verdict"] = "pass" if res["pass"] else "fail"
    print(line + " -> {}".format(res["verdict"].upper()))
    try:
        guard.atomic_write_text(out_path, json.dumps(res, indent=1, sort_keys=True, default=str))
    except guard.GuardError as e:
        print("[!] acceptance: {} (a verdict exists; delete it by hand to rerun)".format(e))
        return 1
    print("[acceptance] wrote {}".format(out_path))
    return 2 if res["verdict"] == "fail" else 0


if __name__ == "__main__":
    sys.exit(main())
