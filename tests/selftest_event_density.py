"""Self-test of the event density of labelled boxes (WP30): scripts/event_density.py on synthetic event arrays.

Counts and densities equal a brute-force count (fractional corners, boxes over the raster edge); the window
(t - 50 ms, t] excludes t = lo and includes t = hi; the 640 x 480 label grids are halved onto the 320 x 240 event
raster; the summary holds the quartiles of the evaluated objects' densities; a recording without an event file is
listed with its reason; a second run reads the existing outputs back and never overwrites the summary.

Run: P11_LOCAL_TEST=1 python tests/selftest_event_density.py <tmpdir>   (numpy only; no h5py, no detector)
"""
import contextlib
import importlib.util
import json
import os
import sys

import numpy as np

CODE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, CODE)
from p11 import guard, schema  # noqa: E402

FAILS = []


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  ({info})" if info else ""))
    if not cond:
        FAILS.append(name)


def load_script():
    spec = importlib.util.spec_from_file_location("event_density", os.path.join(CODE, "scripts", "event_density.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def event_file(t_abs, x, y, t_offset):
    """A mapping with the keys of an events.h5 / events_2x.h5 file (sorted events, millisecond index)."""
    order = np.argsort(t_abs, kind="stable")
    t_rel = (np.asarray(t_abs, np.int64)[order] - int(t_offset)).astype(np.int64)
    n_ms = int(t_rel.max() // 1000 + 3) if len(t_rel) else 3
    ms = np.searchsorted(t_rel, np.arange(n_ms, dtype=np.int64) * 1000, side="left").astype(np.int64)
    return {"events/t": t_rel, "events/x": np.asarray(x, np.int64)[order], "events/y": np.asarray(y, np.int64)[order],
            "events/p": np.ones(len(t_rel), np.int8), "t_offset": np.asarray(int(t_offset), np.int64),
            "ms_to_idx": ms}


def count_shard(root, cell, rec, label_us, boxes, decisions, evalf=None, meta=None):
    """A count-only shard: labels, lab_decision and lab_eval, no rows."""
    labels = schema.make_labels(label_us, boxes, [np.zeros(len(b), np.int64) for b in boxes], frame_us=label_us)
    labels["decision"] = np.zeros(len(label_us), np.int8)
    labels["decision"][list(decisions)] = 1
    labels["eval"] = np.ones(len(labels["t_idx"]), np.int8) if evalf is None else np.asarray(evalf, np.int8)
    labels["frame_idx"] = np.arange(len(label_us), dtype=np.int32)
    w = schema.ShardWriter(cell, rec, 3, meta=dict(meta or {}, count_only=True))
    return guard.atomic_save_npz(os.path.join(root, cell, rec + ".npz"), **w.arrays(labels))


def main(tmp):
    os.makedirs(tmp, exist_ok=True)
    ed = load_script()
    rng = np.random.default_rng(7)

    # 1. counting equals brute force (fractional corners, boxes over the edge, events beyond the raster)
    x = rng.integers(0, 346, 5000)
    y = rng.integers(0, 260, 5000)
    x[:20] = 350  # beyond the raster width
    boxes = np.stack([rng.uniform(-5, 300, 40), rng.uniform(-5, 220, 40)], 1)
    boxes = np.concatenate([boxes, boxes + rng.uniform(1, 80, (40, 2))], 1)
    boxes[0] = [10.0, 10.0, 10.0, 30.0]      # zero width
    boxes[1] = [340.2, 100.0, 352.0, 120.5]  # over the right edge
    boxes[2] = [3.0, 4.0, 7.0, 9.0]          # integer corners
    c1 = ed.count_in_boxes(x, y, boxes, (260, 346))
    c2 = ed.count_brute(x, y, boxes)
    check("summed-area counts equal a brute-force count (40 boxes, 5,000 events)", np.array_equal(c1, c2),
          "{} differ".format(int(np.sum(c1 != c2))))
    check("an empty event set gives zero counts", np.array_equal(ed.count_in_boxes([], [], boxes, (260, 346)),
                                                                 np.zeros(len(boxes), np.int64)))

    # 2. window: lo < t <= hi, offset clock, millisecond index
    off = 1_000_000
    t_dec = off + 700_000
    lo = t_dec - 50_000
    ev_t = np.array([lo, lo + 1, t_dec - 1, t_dec, t_dec + 1, lo - 3000, t_dec + 40_000])
    ev_x = np.full(len(ev_t), 20)
    ev_y = np.full(len(ev_t), 20)
    h5 = event_file(ev_t, ev_x, ev_y, off)
    a, b = ed.window_slice(h5["ms_to_idx"], len(h5["events/t"]), off, lo, t_dec)
    t, _, _ = ed.read_events(h5, a, b)
    inside = t[(t > lo) & (t <= t_dec)]
    check("the millisecond index covers every event of (lo, hi]", sorted(inside.tolist()) == [lo + 1, t_dec - 1, t_dec])
    root = os.path.join(tmp, "counts")
    label_us = np.array([off + 660_000, t_dec, off + 740_000], np.int64)
    bx = [np.array([[10.0, 10.0, 30.0, 30.0]]), np.array([[10.0, 10.0, 30.0, 30.0], [100.0, 100.0, 110.0, 105.0]]),
          np.array([[10.0, 10.0, 30.0, 30.0]])]
    p = count_shard(root, "era_pku_s0", "rec0_test_normal", label_us, bx, [1])
    sh = schema.load_shard(p)
    arrays, info = ed.process_recording(h5, sh, "pku", 50_000)
    check("the window excludes t = lo and includes t = hi (3 events in the box, none in the empty box)",
          arrays["n_events"].tolist() == [3, 0] and arrays["t_idx"].tolist() == [1, 1] and arrays["row"].tolist() ==
          [0, 1], str(arrays["n_events"].tolist()))
    check("area and density: 20 x 20 box gives 3 / 400; 10 x 5 box area 50",
          np.allclose(arrays["area_px"], [400.0, 50.0]) and np.allclose(arrays["density"], [3 / 400.0, 0.0]))
    check("only the probed decision time is counted", info["decision_times"] == 1)
    arrays2, _ = ed.process_recording(h5, sh, "pku", 50_000, block_us=1)
    check("block size does not change the counts", all(np.array_equal(arrays[k], arrays2[k]) for k in arrays))

    # 3. 640 x 480 label grids: boxes halved onto the 320 x 240 raster
    pts_x = np.array([50, 59, 60, 49, 55, 55])  # in, in, out (x = 60), out (x = 49), out (y = 45), in
    pts_y = np.array([40, 44, 42, 42, 45, 44])
    h5b = event_file(np.full(6, t_dec), pts_x, pts_y, off)
    p2 = count_shard(os.path.join(tmp, "counts640"), "cafr_dsecdet_ft", "zurich_city_13_a", label_us[1:2],
                     [np.array([[100.0, 80.0, 120.0, 90.0]])], [0])
    a640, _ = ed.process_recording(h5b, schema.load_shard(p2), "dsec_det640", 50_000)
    check("dsec_det640 boxes are halved (x in [50, 60), y in [40, 45): 3 of 6 events; area 10 x 5)",
          a640["n_events"].tolist() == [3] and np.allclose(a640["area_px"], [50.0]), str(a640["n_events"].tolist()))
    a320, _ = ed.process_recording(h5b, schema.load_shard(p2), "dsec", 50_000)
    check("dsec (320 x 215 labels) boxes stay at scale 1", a320["n_events"].tolist() == [0]
          and np.allclose(a320["area_px"], [200.0]))

    # 4. end to end with a fake opener: summary quartiles, missing recording, rerun
    ev_root = os.path.join(tmp, "PKU_SOD")
    files = {}
    dens_expected = []
    shards_root = os.path.join(tmp, "counts_e2e")
    for r in range(4):
        rec = "rec{}_test_normal".format(r)
        n_t = 30
        lus = off + 600_000 + np.arange(n_t, dtype=np.int64) * 40_000
        bxs = []
        for _ in range(n_t):
            n = int(rng.integers(1, 4))
            c = np.stack([rng.uniform(20, 320, n), rng.uniform(20, 230, n)], 1)
            s = rng.uniform(6, 30, (n, 2))
            bxs.append(np.concatenate([c - s / 2, c + s / 2], 1))
        n_lab = sum(len(b) for b in bxs)
        evalf = (rng.random(n_lab) > 0.2).astype(np.int8)
        count_shard(shards_root, "era_pku_s0", rec, lus, bxs, range(5, n_t), evalf=evalf, meta={"condition": "normal"})
        if r == 3:
            continue  # no event file for this recording
        n_ev = 60_000
        et = rng.integers(off + 400_000, off + 600_000 + n_t * 40_000, n_ev)
        files[rec] = event_file(et, rng.integers(0, 346, n_ev), rng.integers(0, 260, n_ev), off)
        path = os.path.join(ev_root, "test", "normal", rec, "events.h5")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        open(path, "wb").close()
        shard = schema.load_shard(os.path.join(shards_root, "era_pku_s0", rec + ".npz"))
        arr, _ = ed.process_recording(files[rec], shard, "pku")
        dens_expected.append(arr["density"][arr["eval"].astype(bool)])

    def opener(path):
        rec = os.path.basename(os.path.dirname(path))
        return contextlib.nullcontext(files[rec])

    out = os.path.join(tmp, "density", "era_pku_s0")
    s = ed.run(shards_root, "era_pku_s0", ev_root, "pku", out, opener=opener, log=lambda *a: None)
    de = np.concatenate(dens_expected)
    check("summary quartiles equal the numpy quartiles of the evaluated densities",
          np.isclose(s["quartiles"]["q25"], np.quantile(de, 0.25)) and np.isclose(s["quartiles"]["q75"],
                                                                                    np.quantile(de, 0.75)))
    check("a recording without an event file is listed with its reason and has no output",
          [m["rec"] for m in s["missing"]] == ["rec3_test_normal"] and "no event file" in s["missing"][0]["reason"]
          and not os.path.exists(os.path.join(out, "rec3_test_normal.npz")))
    check("per-recording outputs and summary.json exist", all(os.path.exists(os.path.join(out, "rec{}_test_normal.npz"
                                                                                       .format(r))) for r in range(3))
          and os.path.exists(os.path.join(out, "summary.json")))
    with open(os.path.join(out, "summary.json"), encoding="utf-8") as f:
        sj = json.load(f)
    check("summary records the window, the dataset and the event-file sizes",
          sj["window_us"] == 50_000 and sj["dataset"] == "pku" and all("events_bytes" in r for r in sj["recordings"]))
    s2 = ed.run(shards_root, "era_pku_s0", ev_root, "pku", out, opener=opener, log=lambda *a: None)
    later = [f for f in os.listdir(out) if f.startswith("summary_")]
    check("a rerun reads the outputs back (same quartiles) and writes summary_<time>.json, not over summary.json",
          np.isclose(s2["quartiles"]["q25"], s["quartiles"]["q25"]) and len(later) == 1
          and all(r["status"] == "exists" for r in s2["recordings"]))
    print("SELFTEST event_density", "FAILED: " + ", ".join(FAILS) if FAILS else "ALL PASSED")
    return 1 if FAILS else 0


if __name__ == "__main__":
    os.environ.setdefault("P11_LOCAL_TEST", "1")
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "."))
