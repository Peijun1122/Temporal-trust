"""Pilot projection (after the registration): the projected jackknife standard error of log kappa for the full cell.
Kappa itself is neither shown nor written.

python scripts/pilot_check.py --dumps $P11_ROOT/dumps --cell era_pku_s0 --recs r1,r2,... --n-total 44 --se-max 0.07 \
    --out $P11_ROOT/results/pilot_<time>

The delete-one-recording jackknife SE of log kappa on the pilot recordings (p11.ep_gateu.kappa_cell, the PE5
definition: moving objects common to the lag and shift arms, lags pooled, k = 1 left out when registered as excluded)
is projected to all recordings by sqrt(n_pilot / n_total). Above --se-max (preregistration: 0.07) gate U is capped at
level 2 (registration.gate_u.level_cap = 2, written once after the pilot); a projection that cannot be computed is
treated the same way. No probe stops: the exit code is 0 whenever pilot.json is written (1 on an input error). The run
time per decision time is projected to the full cell as well.
"""
import argparse
import glob
import json
import math
import os
import sys

import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from p11 import analysis as A, ep_gateu, guard, schema  # noqa: E402

# measured-table inputs only (no anchors, no detections)
KEYS = tuple(schema.ROW_FIELDS) + tuple(schema.OPTIONAL_ROW_FIELDS) + (
    "cls_scores", "lab_us", "lab_t_idx", "lab_row", "lab_box", "lab_cls", "lab_track", "lab_track_probe",
    "lab_frame_us", "lab_frame_idx", "lab_eval", "lab_decision")


def projection(se, n_pilot, n_total):
    """se * sqrt(n_pilot / n_total); nan when either is unusable."""
    try:
        se = float(se)
    except (TypeError, ValueError):
        return float("nan")
    if not (math.isfinite(se) and n_total and n_pilot):
        return float("nan")
    return se * math.sqrt(float(n_pilot) / float(n_total))


def level_cap(projected, se_max):
    """2 above se_max or when the projection is not finite, else None."""
    return 2 if not (math.isfinite(projected) and projected <= se_max) else None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dumps", required=True)
    ap.add_argument("--cell", required=True)
    ap.add_argument("--recs", required=True, help="comma list of the pilot recordings")
    ap.add_argument("--n-total", type=int, required=True)
    ap.add_argument("--se-max", type=float, default=0.07)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=os.path.join(os.path.dirname(__file__), "..", "config", "analysis.yaml"))
    ap.add_argument("--B", type=int, default=0, help="accepted for compatibility; the jackknife needs no replicates")
    a = ap.parse_args(argv)
    with open(a.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    reg = cfg["registration"]
    ds = ((cfg.get("cells") or {}).get(a.cell) or {}).get("dataset")
    want = {A.canonical_rec(r) for r in a.recs.split(",") if r}
    files = [f for f in sorted(glob.glob(os.path.join(a.dumps, a.cell, "*.npz")))
             if not os.path.basename(f).startswith(".") and A.canonical_rec(f) in want]
    if not files:
        print("[pilot] [!] no shard of {} for the pilot recordings under {}".format(a.cell, a.dumps))
        return 1
    shards = [schema.load_shard(f, keys=KEYS) for f in files]
    recs = sorted({A.canonical_rec(s["meta"]["rec"]) for s in shards})
    missing = sorted(want - set(recs))
    tab = A.concat([A.measure(s) for s in shards])
    kc = ep_gateu.kappa_cell(tab, reg, ds=ds)
    se = float(kc.get("log_se", float("nan")))
    proj = projection(se, len(recs), a.n_total)
    cap = level_cap(proj, a.se_max)
    secs = sum(float(s["meta"].get("seconds", 0) or 0) for s in shards)
    decs = sum(int(s["meta"].get("decision_count", 0) or 0) for s in shards)
    per_dec = secs / max(decs, 1)
    res = dict(cell=a.cell, dataset=ds, recordings=recs, pilot_recordings=len(recs), missing_recordings=missing,
               n_total=a.n_total, common_objects=int(kc.get("n", 0)), status=kc.get("status"), ks=kc.get("ks"),
               se_log_kappa_pilot=se if math.isfinite(se) else None,
               se_log_kappa_projected=proj if math.isfinite(proj) else None, se_max=a.se_max, level_cap=cap,
               seconds=secs, decision_times=decs, seconds_per_decision=per_dec,
               projected_hours_full_cell=per_dec * decs * a.n_total / max(len(recs), 1) / 3600.0,
               note="projection only: kappa is not computed for display; a projected SE above se_max (or none) caps "
                    "gate U at level 2 and stops no probe")
    if cap == 2 and not math.isfinite(proj):
        res["note_cap"] = "the projection could not be computed (status {}): gate U capped at level 2".format(
            kc.get("status"))
    guard.makedirs(a.out)
    path = os.path.join(a.out, "pilot.json")
    guard.atomic_write_text(path, json.dumps(res, indent=1, default=float))
    print("[pilot] PROJECTION {}: SE(log kappa) {} on {} pilot recordings ({} common objects), projected to {} "
          "recordings {} (limit {})".format(a.cell, "n/a" if not math.isfinite(se) else "{:.4f}".format(se),
                                            len(recs), res["common_objects"], a.n_total,
                                            "n/a" if not math.isfinite(proj) else "{:.4f}".format(proj), a.se_max))
    print("[pilot] gate U level cap: {}; projected full cell {:.1f} h; wrote {}".format(
        "2 (registration.gate_u.level_cap)" if cap == 2 else "none", res["projected_hours_full_cell"], path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
