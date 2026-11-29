"""Blinded precision check on fold 0 of the first trained cell (preregistration section 5, "Cells trained after
registration"; plan E08, E17): standard errors only, never an estimate.

python scripts/precision_check.py --dumps $P11_ROOT/dumps --cell cafr_pku_s0 --fold 0 --n-total 44 \
    --out $P11_ROOT/results/precision_<time>

The author names the first trained cell (cafr_pku_s0 or era_pku_ft, whichever finishes first). Fold membership is
p11.folds.assign over every recording of the dataset (the count-only shards of the cell's count cell under --counts,
default $P11_ROOT/phase0/counts, together with the cell's own shards), with registration.n_folds and seed. On the
fold's recordings:
  PE6     projected SE of log(rho*_obs / rho*_pred), route (ii): p11.ep_pe6.projected_se (recording bootstrap on the
          fold, lambda0 cross-fitted inside it, times sqrt(n_fold / n_total)); above registration.pe6_se_max (0.07),
          or not computable, PE6 becomes secondary (registration.pe6_demoted = true, written once)
  PE2     jackknife SE of the mean identity value at k = 1 over moving lag rows, times sqrt(n_fold / n_total)
  PE4     proxy: jackknife SE of the fast-stratum AP75 of always using the frame (the stored lag-pass detections at
          k = 1..4, each decision time at each age one image, ground truth outside the stratum ignored), times sqrt(2)
          and sqrt(n_fold / n_total), in points
precision.json holds these standard errors, the thresholds and the decision; the printed lines hold the same. No
estimate, mean or ratio leaves this script.
"""
import argparse
import glob
import json
import math
import os
import sys
import time

import numpy as np
import yaml

CODE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, CODE)
from p11 import analysis as A, apeval, ep_pe6, folds, guard, schema, stats  # noqa: E402

NAN = float("nan")


def shard_paths(root, cell):
    return [f for f in sorted(glob.glob(os.path.join(root, cell, "*.npz"))) if not os.path.basename(f).startswith(".")]


def se_only(r):
    """The standard error of a jackknife result (nan unless its status is ok)."""
    return float(r["se"]) if r.get("status") == "ok" and math.isfinite(float(r.get("se", NAN))) else NAN


def h2_se(tab, min_rho):
    """Jackknife SE of the mean v_id over moving lag rows at k = 1 (fold recordings)."""
    m = (np.asarray(tab["arm"]).astype(np.int64) == schema.ARMS["lag"]) & (np.asarray(tab["k"]) == 1)
    m &= np.asarray(tab["rho"], float) >= min_rho
    v = np.asarray(tab["v_id"], float)
    m &= np.isfinite(v)
    rec = np.asarray(tab["rec"]).astype(str)[m]
    recs = sorted(set(rec.tolist()))
    if len(recs) < 3:
        return NAN, int(m.sum()), len(recs)
    sums = stats.rec_sums(rec, recs, x=v[m], n=np.ones(int(m.sum())))
    return se_only(stats.jackknife_t(sums, lambda t: t["x"] / t["n"])), int(m.sum()), len(recs)


def pe4_proxy_se(shards, ks, fast_thr, ap_filter):
    """Jackknife SE (points) of the fast-stratum AP75 of the stored lag-pass detections (always using the frame)."""
    items = []
    for k in ks:
        fast = {}
        for sh in shards:
            rec = A.canonical_rec(sh["meta"]["rec"])
            g = A.label_geometry(sh, decisions_only=True, ks=(int(k),))
            for t, r, rho in zip(g["t_idx"], g["row"], g["rho"]):
                fast[(rec, int(t), int(r))] = bool(rho / float(k) >= fast_thr)

        def keep(rec, t, rows, _fast=fast):
            return np.asarray([_fast.get((rec, int(t), int(r)), False) for r in rows], dtype=bool)
        items += apeval.image_items(shards, "lag", int(k), keep_fn=keep, ap_filter=ap_filter)
    recs = sorted({it["rec"] for it in items})
    if len(recs) < 3:
        return NAN, len(recs)
    nc = max(int(s["meta"].get("num_classes", 0) or 0) for s in shards)
    tables = apeval.match_tables(items, nc, iou_thrs=(0.75,))

    def ap(kept):
        w = {r: (1.0 if r in set(kept) else 0.0) for r in recs}
        return 100.0 * float(apeval.ap_from_tables(tables, w)["AP75"])
    return se_only(stats.jackknife_fn(recs, ap)), len(recs)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dumps", required=True)
    ap.add_argument("--cell", required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--n-total", type=int, default=0, help="recordings of the dataset (default: the fold universe)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--counts", default=os.path.join(guard.P11_ROOT, "phase0", "counts"))
    ap.add_argument("--config", default=os.path.join(CODE, "config", "analysis.yaml"))
    ap.add_argument("--cells-config", default=os.path.join(CODE, "config", "cells.yaml"))
    ap.add_argument("--se-max", type=float, default=None, help="default registration.pe6_se_max")
    ap.add_argument("--B", type=int, default=0, help="bootstrap replicates of PE6 (default registration.bootstrap)")
    a = ap.parse_args(argv)
    with open(a.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    reg = cfg["registration"]
    cells_yaml = {}
    if os.path.isfile(a.cells_config):
        with open(a.cells_config, encoding="utf-8") as f:
            cells_yaml = (yaml.safe_load(f) or {}).get("cells") or {}
    ds = ((cfg.get("cells") or {}).get(a.cell) or {}).get("dataset")
    if ds is None:
        print("[precision] [!] {} is not a cell of {}".format(a.cell, a.config))
        return 1
    count_cell = (cells_yaml.get(a.cell) or {}).get("count_cell") or a.cell
    have = {A.canonical_rec(p): p for p in shard_paths(a.dumps, a.cell)}
    universe = set(have) | {A.canonical_rec(p) for p in shard_paths(a.counts, count_cell)}
    if not have:
        print("[precision] [!] no shard of {} under {}".format(a.cell, a.dumps))
        return 1
    n_folds, seed = int(reg.get("n_folds", 5)), int(reg.get("seed", 20261124))
    fm = folds.assign(sorted(universe), n_folds, seed)
    fold_recs = sorted(r for r, f in fm.items() if f == a.fold)
    present = [r for r in fold_recs if r in have]
    n_total = int(a.n_total or len(universe))
    se_max = float(a.se_max if a.se_max is not None else reg.get("pe6_se_max", 0.07))
    B = int(a.B or reg.get("bootstrap", 2000))
    min_rho = float(reg.get("min_rho", 0.10))
    shards = [schema.load_shard(have[r]) for r in present]
    res = dict(cell=a.cell, dataset=ds, fold=a.fold, n_folds=n_folds, recordings_fold=fold_recs,
               recordings_missing=sorted(set(fold_recs) - set(present)), n_fold=len(present), n_total=n_total,
               created=time.strftime("%Y-%m-%d %H:%M:%S"))
    scale = math.sqrt(len(present) / float(n_total)) if (present and n_total) else NAN
    tab = A.concat([A.measure(s) for s in shards]) if shards else None
    edges = ((reg.get("pe6_bin_edges") or {}).get(ds)) or []
    pe6_se = NAN
    pe6_status = "ok"
    if tab is None or not edges:
        pe6_status = "no fold shards" if tab is None else "no registered pe6_bin_edges for {}".format(ds)
    else:
        pe6_se = float(ep_pe6.projected_se(tab, edges, present, n_total, B=B, seed=seed,
                                           max_rel_shift=float(reg.get("pe6_lambda0_max_shift", 0.2)),
                                           min_rho=min_rho))
        if not math.isfinite(pe6_se):
            pe6_status = "not computable"
    demoted = bool(not (math.isfinite(pe6_se) and pe6_se <= se_max))
    res["pe6"] = dict(se_projected=pe6_se if math.isfinite(pe6_se) else None, se_max=se_max, demoted=demoted,
                      status=pe6_status, B=B, rule="secondary above se_max or when not computable")
    h2, n_h2, r_h2 = h2_se(tab, min_rho) if tab is not None else (NAN, 0, 0)
    res["h2_k1"] = dict(se_fold=h2 if math.isfinite(h2) else None,
                        se_projected=h2 * scale if math.isfinite(h2 * scale) else None, n_rows=n_h2,
                        n_recordings=r_h2)
    th = ((reg.get("strata") or {}).get(ds) or {}).get("fast_rho_per_interval")
    ks = sorted(set(int(k) for k in np.asarray(tab["k"]).tolist())) if tab is not None and len(tab["k"]) else []
    if th is not None and shards and ks:
        se4, r4 = pe4_proxy_se(shards, ks, float(th), (reg.get("ap_filter") or {}).get(ds))
    else:
        se4, r4 = NAN, 0
    proj4 = math.sqrt(2.0) * se4 * scale
    res["pe4_proxy"] = dict(se_fold_points=se4 if math.isfinite(se4) else None,
                            se_projected_points=proj4 if math.isfinite(proj4) else None, n_recordings=r4, ks=ks,
                            rule="sqrt(2) x the fold's fast-stratum AP75 SE of always using the frame, projected")
    res["pe6_demoted"] = demoted
    guard.makedirs(a.out)
    path = guard.atomic_write_text(os.path.join(a.out, "precision.json"), json.dumps(res, indent=1, default=float))

    def f(x):
        return "n/a" if x is None else "{:.4f}".format(x)
    print("[precision] {} fold {}: {} of {} fold recordings present, {} recordings in all".format(
        a.cell, a.fold, len(present), len(fold_recs), n_total))
    print("[precision] PE6 projected SE {} (max {}): {}".format(f(res["pe6"]["se_projected"]), se_max,
                                                               "PE6 secondary (pe6_demoted: true)" if demoted
                                                               else "PE6 stays primary"))
    print("[precision] PE2 at k = 1: SE {} on the fold, projected {}".format(f(res["h2_k1"]["se_fold"]),
                                                                          f(res["h2_k1"]["se_projected"])))
    print("[precision] PE4 proxy: SE {} points on the fold, projected difference SE {} points".format(
        f(res["pe4_proxy"]["se_fold_points"]), f(res["pe4_proxy"]["se_projected_points"])))
    print("[precision] wrote {}".format(path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
