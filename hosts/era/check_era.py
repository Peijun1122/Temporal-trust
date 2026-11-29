"""Checks of ERA-Det probe shards against the evaluated model (base environment, CPU only).

python hosts/era/check_era.py --dumps $P11_ROOT/dumps --cell era_pku_s0 [--dump-npz <test_sod --dump file>]

1. State checks recorded by the probe for each recording: all rows of one batch share the new recurrent state
   (state_rows_maxdiff), and the event-only warm-up gives the state of the full forward (state_warm_maxdiff).
2. AP of the stored protocol-input detections against the labels of the probed decision times: the sync arm on PKU
   (paired protocol), lag 1 on DSEC (frame at the window start). Evaluated APs of the same checkpoints: sod_era_s0
   29.85, era_flex_hr_s0 64.65, era_flex_s0 58.78, era_flex_no_ctaa_s0 59.61. The probed subset, the simplified COCO
   code (p11.apeval) and fp16 batch effects give small differences; a gap of several points means a wiring error.
3. --dump-npz (test_sod.py --dump of the same checkpoint, every 5th labelled frame): the probe's sync detections are
   matched to the dumped detections of the same (recording, t), same class, greedy by IoU >= 0.5. The dump scores
   boxes by p_obj * p_cls and the shards by p_cls (the evaluator's ranking), so only boxes and classes are compared.
The AP is gated only when the shards cover the whole test split at stride 1; on the try stage's single recording it is
information, and PASS rests on the state checks and the dump match. Weights fine-tuned in this study (a dropout
sidecar in meta["dropout"]) have no evaluated reference here: their AP is checked by scripts/acceptance.py.
4. The base passes whose detections the shards store (meta["stored_arms"]) are listed; shards with anchors are checked
   by scripts/anchor_check.py (the replay of the host post-processing, contract section 3.4).
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from p11 import apeval, schema  # noqa: E402
from p11.candidates import iou_xyxy  # noqa: E402

REFERENCE_AP = {"sod_era": 29.85, "era_flex_hr": 64.65, "era_flex": 58.78, "era_flex_no_ctaa": 59.61}


def compare_dump(shards, dump_path):
    z = np.load(dump_path, allow_pickle=False)
    seq, t, npred, pred = z["seq"], z["t"], z["npred"], z["pred"]
    off = np.concatenate([[0], np.cumsum(npred)])
    ref = {(str(seq[i]), int(t[i])): pred[off[i]:off[i + 1]] for i in range(len(seq))}
    n_frames = n_ref = n_match = 0
    ious = []
    for s in shards:
        if "det_t_idx" not in s:
            continue
        rec = s["meta"]["rec"]
        sel = (s["det_arm"] == 0) & (s["det_k"] == 0) if "det_arm" in s else np.ones(len(s["det_t_idx"]), bool)
        frames = sorted(set(int(ti) for ti, a, k in s["det_frames"] if a == 0 and k == 0)) \
            if "det_frames" in s else sorted(set(s["det_t_idx"][sel].tolist()))
        for ti in frames:
            key = (rec, int(s["lab_us"][ti]))
            if key not in ref:
                continue
            n_frames += 1
            r = ref[key]
            m = sel & (s["det_t_idx"] == ti)
            pb, ps, pc = s["det_box"][m], s["det_score"][m], s["det_cls"][m].astype(int)
            n_ref += len(r)
            used = np.zeros(len(pb), bool)
            for j in np.argsort(-r[:, 4]):
                cand = np.nonzero((pc == int(r[j, 5])) & ~used)[0]
                if not len(cand):
                    continue
                iou = iou_xyxy(r[j, :4][None], pb[cand])[0]
                b = int(np.argmax(iou))
                if iou[b] >= 0.5:
                    used[cand[b]] = True
                    n_match += 1
                    ious.append(float(iou[b]))
    return dict(frames_compared=n_frames, dumped_detections=n_ref, matched=n_match,
                matched_fraction=n_match / max(n_ref, 1), mean_iou=float(np.mean(ious)) if ious else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dumps", required=True)
    ap.add_argument("--cell", required=True)
    ap.add_argument("--dump-npz", default="")
    a = ap.parse_args()
    files = [f for f in sorted(glob.glob(os.path.join(a.dumps, a.cell, "*.npz"))) if not os.path.basename(f).startswith(".")]
    if not files:
        sys.exit(f"[check_era] no shards in {a.dumps}/{a.cell}")
    shards = [schema.load_shard(f) for f in files]
    meta = shards[0]["meta"]
    out = dict(cell=a.cell, recipe=meta.get("recipe"), shards=len(shards), state={})
    worst_rows = max((s["meta"].get("log", {}).get("state_rows_maxdiff", 0.0) for s in shards), default=0.0)
    worst_warm = max((s["meta"].get("log", {}).get("state_warm_maxdiff", 0.0) for s in shards), default=0.0)
    out["state"] = dict(rows_maxdiff=worst_rows, warm_maxdiff=worst_warm)
    stored = meta.get("stored_arms") or []
    out["stored_arms"] = ["{} k{}".format(schema.ARM_NAMES.get(int(a), a), int(kk)) for a, kk in stored]
    out["anchors"] = sum(1 for s in shards if s["meta"].get("anchors"))
    nc = int(meta["num_classes"])
    dsec = meta.get("dataset") == "dsec"
    # the protocol arm, also when the shards hold several lags: sync on PKU, lag 1 on DSEC
    arm, k = (1, 1) if dsec else (0, 0)
    flt = dict(min_side=10.0, min_diag=30.0) if dsec else {}
    r = apeval.shard_ap(shards, nc, arm=arm, k=k, **flt)
    fine_tuned = meta.get("dropout") is not None
    out["protocol_ap"] = dict(arm="lag" if dsec else "sync", k=k, mAP=None if r is None else 100 * r["mAP"],
                              AP50=None if r is None else 100 * r["AP50"],
                              reference=None if fine_tuned else REFERENCE_AP.get(meta.get("recipe")))
    if dsec:  # the synchronous frame is outside the DSEC training protocol; reported for information
        r0 = apeval.shard_ap(shards, nc, arm=0, k=0, **flt)
        out["sync_ap_info"] = None if r0 is None else 100 * r0["mAP"]
    if a.dump_npz:
        out["dump_match"] = compare_dump(shards, a.dump_npz)
    print(json.dumps(out, indent=1, default=float))
    print("[check_era] stored base passes with detections: "
          + (", ".join(out["stored_arms"]) if out["stored_arms"] else "none (run without --dets)"))
    if fine_tuned:
        print("[check_era] dropout fine-tune: no evaluated reference AP here; scripts/acceptance.py checks its AP")
    if out["anchors"]:
        print(f"[check_era] {out['anchors']} shards hold anchors: python scripts/anchor_check.py --dumps {a.dumps} "
              f"--cell {a.cell} --out <file> (the stored anchors must reproduce >= 99% of every pass's detections)")
    # rows with zeroed events (events_withheld) are left out of state_rows_maxdiff by the probe
    ok = (worst_rows < 1e-2 and worst_warm < 5e-2)
    pa, ref = out["protocol_ap"]["mAP"], out["protocol_ap"]["reference"]
    full = {"pku": 44, "dsec": 13}.get(meta.get("dataset"))
    whole = full is not None and len(shards) == full and all(int(s["meta"].get("stride", 0)) == 1 for s in shards)
    if pa is not None and ref is not None:
        print(f"[check_era] protocol AP {pa:.2f} vs evaluated {ref:.2f}"
              + ("" if whole else " (a subset of the test split: information, not gated)"))
        if whole:
            ok &= abs(pa - ref) < 1.5
    if "dump_match" in out:
        ok &= out["dump_match"]["frames_compared"] > 0 and out["dump_match"]["matched_fraction"] > 0.95
    print("[check_era]", "PASS" if ok else "LOOK AT THE NUMBERS ABOVE")


if __name__ == "__main__":
    main()
