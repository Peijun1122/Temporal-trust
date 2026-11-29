"""Anchor replay check of one cell: offline host post-processing of the stored anchors must reproduce at least 99% of
the stored post-NMS detections of every base pass (contract 3.4, E02 supplement). It runs in the single-recording
try of each value cell after acceptance, not in STAGE=try.

python scripts/anchor_check.py --dumps $P11_ROOT/dumps --cell era_pku_ft [--recs a,b] --out FILE

Reads only the det_* and anc_* arrays (and meta) of the cell's shards, writes the JSON result through the write guard
(never over an existing file), prints one line per pass and exits 0 when every pass reaches 99%, 2 otherwise
(1 when the cell has no shard with anchors).
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from p11 import guard, nms, schema  # noqa: E402
from p11.analysis import canonical_rec  # noqa: E402

KEYS = ("det_t_idx", "det_box", "det_score", "det_cls", "det_arm", "det_k", "det_frames",
        "anc_t_idx", "anc_flat", "anc_level", "anc_box", "anc_cls", "anc_obj", "anc_mask", "anc_frames")


def shard_paths(dumps, cell, recs=None):
    files = [f for f in sorted(glob.glob(os.path.join(dumps, cell, "*.npz"))) if not os.path.basename(f).startswith(".")]
    if recs:
        want = set(canonical_rec(r) for r in recs)
        files = [f for f in files if canonical_rec(os.path.basename(f)) in want]
    return files


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dumps", required=True, help="folder that holds <cell>/<recording>.npz")
    ap.add_argument("--cell", required=True)
    ap.add_argument("--recs", default="", help="comma-separated recordings (default: every shard of the cell)")
    ap.add_argument("--out", required=True, help="JSON result (written through the guard, never overwritten)")
    ap.add_argument("--iou-min", type=float, default=0.9)
    ap.add_argument("--score-tol", type=float, default=0.02)
    ap.add_argument("--min-fraction", type=float, default=0.99)
    a = ap.parse_args(argv)
    recs = [r for r in a.recs.split(",") if r.strip()]
    files = shard_paths(a.dumps, a.cell, recs)
    shards = [schema.load_shard(f, keys=KEYS) for f in files]
    with_anchors = [s for s in shards if "anc_frames" in s]
    if not with_anchors:
        print("[!] anchor_check: no shard with anchors for cell {} under {} ({} shards read)".format(
            a.cell, a.dumps, len(shards)))
        return 1
    res = nms.reproduce_check(with_anchors, iou_min=a.iou_min, score_tol=a.score_tol, min_fraction=a.min_fraction)
    res.update(cell=a.cell, dumps=os.path.abspath(a.dumps), recordings=[s["meta"].get("rec") for s in with_anchors],
               rule=with_anchors[0]["meta"].get("anchor_rule"))
    for key, d in sorted(res["passes"].items()):
        print("[anchor_check] {} {}: {} of {} stored detections reproduced ({:.4f}), {} replayed, {} frames".format(
            a.cell, key, d["matched"], d["stored"], d["fraction"], d["replayed"], d["frames"]))
    print("[anchor_check] {}: overall {:.4f} over {} frames of {} shards -> {}".format(
        a.cell, res["fraction"], res["frames"], res["shards"], "PASS" if res["pass"] else "FAIL"))
    guard.atomic_write_text(a.out, json.dumps(res, indent=1, sort_keys=True, default=str))
    print("[anchor_check] wrote {}".format(a.out))
    return 0 if res["pass"] else 2


if __name__ == "__main__":
    sys.exit(main())
