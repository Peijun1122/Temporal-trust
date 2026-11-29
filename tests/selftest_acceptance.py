"""Self-test of the acceptance checks (WP27): scripts/acceptance.py on synthetic sync-only shards.

Identical detections pass with a difference of 0; boxes shifted by half their width fail; a recording missing from one
run leaves the common recordings; the reference-value mode passes and fails around its tolerance; report only gives
the verdict "none"; an existing verdict is never overwritten.

Run: P11_LOCAL_TEST=1 python tests/selftest_acceptance.py <tmpdir>   (numpy only; no detector, no torch)
"""
import json
import os
import subprocess
import sys

import numpy as np
import yaml

CODE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, CODE)
from p11 import apeval, guard, schema  # noqa: E402

SCRIPT = os.path.join(CODE, "scripts", "acceptance.py")
FAILS = []


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  ({info})" if info else ""))
    if not cond:
        FAILS.append(name)


def make_shard(root, cell, rec, seed, shift_frac=0.0, arm="sync", k=0, n_t=25, C=3):
    """Labels at n_t decision times and post-NMS detections of one pass: near copies of the labels plus false
    positives; shift_frac moves every detected box by that fraction of its width."""
    rng = np.random.default_rng(seed)
    label_us = 600_000 + np.arange(n_t) * 40_000
    boxes, cls = [], []
    for _ in range(n_t):
        n = int(rng.integers(1, 5))
        cx, cy = rng.uniform(30, 300, n), rng.uniform(30, 220, n)
        w, h = rng.uniform(12, 60, n), rng.uniform(12, 60, n)
        boxes.append(np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1))
        cls.append(rng.integers(0, C, n))
    wr = schema.ShardWriter(cell, rec, C, meta={"img_hw": [260, 346], "mode": "step"})
    for t in range(n_t):
        gb = boxes[t]
        db = gb + rng.normal(0, 1.0, gb.shape)
        if shift_frac:
            width = db[:, 2] - db[:, 0]
            db = db + np.stack([width, np.zeros(len(db)), width, np.zeros(len(db))], 1) * shift_frac
        ds = rng.uniform(0.5, 1.0, len(gb))
        fp = int(rng.integers(0, 3))
        fpb = np.stack([rng.uniform(0, 300, fp), rng.uniform(0, 200, fp)], 1)
        fpb = np.concatenate([fpb, fpb + 20], 1)
        wr.add_dets(t, np.concatenate([db, fpb]), np.concatenate([ds, rng.uniform(0.1, 0.6, fp)]),
                    np.concatenate([cls[t], rng.integers(0, C, fp)]), arm=arm, k=k)
    labels = schema.make_labels(label_us, boxes, cls, frame_us=label_us)
    path = os.path.join(root, cell, rec + ".npz")
    guard.atomic_save_npz(path, **wr.arrays(labels))
    return path


def run(args):
    env = dict(os.environ, P11_LOCAL_TEST="1")
    r = subprocess.run([sys.executable, SCRIPT] + args, cwd=CODE, env=env, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT)
    text = r.stdout.decode("utf-8", "replace")
    return r.returncode, text


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main(tmp):
    os.makedirs(tmp, exist_ok=True)
    acc, ref = os.path.join(tmp, "accept"), os.path.join(tmp, "phase0", "sync")
    recs = ["rec{:02d}".format(i) for i in range(5)]
    for i, r in enumerate(recs):
        make_shard(acc, "era_pku_ft", r, 100 + i)          # fine-tuned run: same detections as the reference
        make_shard(ref, "era_pku_s0", r, 100 + i)
        make_shard(acc, "era_pku_ft_s1", r, 100 + i, shift_frac=0.5)  # every box shifted by half its width
        if r != "rec04":
            make_shard(acc, "era_pku_ft_s2", r, 100 + i)    # one recording missing
        make_shard(acc, "cafr_pku_s0", r, 200 + i)
    base = ["--accept-root", acc, "--ref-root", ref, "--ref-cell", "era_pku_s0", "--metric", "mAP", "--max-drop", "1.0"]

    out1 = os.path.join(tmp, "v_identical.json")
    c, text = run(["--cell", "era_pku_ft", "--out", out1] + base)
    v = load(out1) if os.path.exists(out1) else {}
    check("identical detections: difference 0, pass, exit 0", c == 0 and v.get("verdict") == "pass"
          and abs(v.get("diff", 1.0)) < 1e-9 and v.get("recordings") == 5, text.strip().splitlines()[-2:])
    check("the jackknife interval of the difference is reported",
          v.get("interval", {}).get("status") == "ok" and v["interval"]["df"] == 4)
    check("the dataset AP filter comes from the configuration (pku: population rule, 5 px, ground truth only)",
          v.get("dataset") == "pku" and v.get("ap_filter") == {"min_side": 5, "min_diag": 0, "filter_dets": False})

    out2 = os.path.join(tmp, "v_shifted.json")
    c, text = run(["--cell", "era_pku_ft_s1", "--out", out2] + base)
    v2 = load(out2) if os.path.exists(out2) else {}
    check("boxes shifted by half their width: large drop, fail, exit 2",
          c == 2 and v2.get("verdict") == "fail" and v2.get("diff", 0.0) < -20.0, "{:.1f}".format(v2.get("diff", 0.0)))

    out3 = os.path.join(tmp, "v_missing.json")
    c, text = run(["--cell", "era_pku_ft_s2", "--out", out3] + base)
    v3 = load(out3) if os.path.exists(out3) else {}
    check("a recording missing from one run: common recordings only, mismatch reported",
          c == 0 and v3.get("recordings") == 4 and v3.get("recs_only_ref") == ["rec04"] and v3.get("frames_mismatch"))

    c, text = run(["--cell", "era_pku_ft", "--out", out1] + base)
    check("an existing verdict is never overwritten (exit 1)", c == 1 and "delete it by hand" in text)

    out4 = os.path.join(tmp, "v_report.json")
    c, text = run(["--cell", "cafr_pku_s0", "--accept-root", acc, "--ref-cell", "none", "--metric", "mAP",
                   "--out", out4])
    v4 = load(out4) if os.path.exists(out4) else {}
    check("report only: verdict none, exit 0", c == 0 and v4.get("verdict") == "none" and v4.get("pass") is None
          and v4.get("ap_ft", 0) > 50)

    default_out = os.path.join(acc, "era_pku_ft_s2", "ACCEPTANCE.json")
    c, text = run(["--cell", "era_pku_ft_s2"] + base)
    check("the verdict goes to <accept-root>/<cell>/ACCEPTANCE.json by default", c == 0 and os.path.exists(default_out))

    # reference-value mode (blind DAGr cell): lag-1 detections of the full cell
    dumps = os.path.join(tmp, "dumps")
    for i, r in enumerate(recs):
        make_shard(dumps, "dagr_dsec", r, 300 + i, arm="lag", k=1)
    with open(os.path.join(CODE, "config", "analysis.yaml"), encoding="utf-8") as f:
        flt = yaml.safe_load(f)["registration"]["ap_filter"]["dsec_dagr"]
    shards = [schema.load_shard(os.path.join(dumps, "dagr_dsec", r + ".npz")) for r in recs]
    m = 100.0 * apeval.shard_ap(shards, 3, arm="lag", k=1, min_side=flt["min_side"], min_diag=flt["min_diag"],
                                strict=flt["strict"], filter_dets=flt["filter_dets"])["mAP"]
    out5, out6 = os.path.join(tmp, "v_dagr_pass.json"), os.path.join(tmp, "v_dagr_fail.json")
    c5, t5 = run(["--cell", "dagr_dsec", "--ref-value", "{:.6f}".format(m + 0.9), "--arm", "lag", "--k", "1",
                  "--tolerance", "1.0", "--dumps", dumps, "--out", out5])
    c6, t6 = run(["--cell", "dagr_dsec", "--ref-value", "{:.6f}".format(m + 1.1), "--arm", "lag", "--k", "1",
                  "--tolerance", "1.0", "--dumps", dumps, "--out", out6])
    v5 = load(out5) if os.path.exists(out5) else {}
    check("reference-value mode passes 0.9 points from the published value", c5 == 0 and v5.get("verdict") == "pass"
          and abs(v5.get("map", 0.0) - m) < 1e-6 and v5.get("dataset") == "dsec_dagr", t5.strip().splitlines()[-2:])
    check("reference-value mode fails 1.1 points from the published value", c6 == 2)
    out7 = os.path.join(tmp, "v_dagr_cfg.json")
    c7, t7 = run(["--cell", "dagr_dsec", "--dumps", dumps, "--out", out7])
    v7 = load(out7) if os.path.exists(out7) else {}
    check("reference-value settings come from cells.yaml (41.9, lag 1, tolerance 1.0)",
          v7.get("mode") == "reference_value" and v7.get("ref_value") == 41.9 and v7.get("tolerance") == 1.0
          and v7.get("arm") == "lag" and v7.get("k") == 1, t7.strip().splitlines()[-1:])
    print("SELFTEST acceptance", "FAILED: " + ", ".join(FAILS) if FAILS else "ALL PASSED")
    return 1 if FAILS else 0


if __name__ == "__main__":
    os.environ.setdefault("P11_LOCAL_TEST", "1")
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "."))
