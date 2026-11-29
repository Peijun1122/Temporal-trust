"""Event density inside the labelled boxes, for the sparse-events stratum (preregistration P0-8; plan E02 (c)).

python scripts/event_density.py --shards $P11_ROOT/phase0/counts --cell era_pku_s0 \
    --events-root /root/autodl-tmp/PKU_SOD --dataset pku --out $P11_ROOT/phase0/density/era_pku_s0 [--window-us 50000]

For every probed decision time of the cell's count-only shards (lab_decision) and every label row at that time: the
number of events inside the ground-truth box over (t - window, t], the box area in event pixels (at least 1) and the
density n / area. The index (recording, label index, label row) equals the label indexing of every cell whose count
cell this is (config/cells.yaml count_cell), so the analysis joins the densities to its rows on (rec, t_idx, obj).

Event files (read only; the layout of ERA-Flex's conversions):
  pku                      <events-root>/test/<condition>/<rec>/events.h5; 346 x 260 raster, boxes at scale 1
  dsec, dsec_dagr          <events-root>/<folder>/<seq>/events/left/events_2x.h5 with <folder> test (the DSEC-Det
                           test recordings) or train (the five sequences of CAFR's Tomy labels lie in DSEC's train
                           folder); 320 x 240 raster whose rows y < 215 hold the 320 x 215 label grid, boxes at scale 1
  dsec_det640, dsec_tomy   the same files; boxes of the 640 x 480 label grids scaled by 0.5
Both layouts hold events/{t, x, y, p}, t_offset and ms_to_idx (ms_to_idx[m]: first event with t - t_offset >= m ms).
The window reader is the one of ERA-Flex data/sod/dataset.py (_events): lo < t <= hi in absolute microseconds. A
recording whose event file is missing is listed with the reason and gets no output.

Counting: per recording one pass over the decision times in time order; the events of a block of consecutive
windows are read once through the millisecond index, each window is cut from the block by its time stamps, and the
events of a window are counted in every box at once with a summed-area table of the event raster (an event at
integer pixel (x, y) lies in the box when x1 <= x < x2 and y1 <= y < y2, box corners in event pixels).

Outputs (through p11.guard, never over an existing file): <out>/<rec>.npz with t_idx, row, n_events, area_px,
density and eval (lab_eval of the row; 1 when the shard has none); a recording whose npz exists is not counted
again. <out>/summary.json (summary_<time>.json when summary.json exists) with the dataset, the window, the
recordings, their event-file sizes, the missing recordings with reasons, the object counts and the quartiles of the
density over the evaluated objects (q25 is the sparse-events threshold of P0-8, read by scripts/phase0_counts.py).

h5py and hdf5plugin (the DSEC files are compressed) are imported inside main only; the counting functions are
numpy only, so the self-test runs them on synthetic arrays.
"""
import argparse
import contextlib
import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from p11 import guard, schema  # noqa: E402
from p11.analysis import CONDITIONS, canonical_rec, condition_of  # noqa: E402

WINDOW_US = 50_000
BLOCK_US = 2_000_000  # events of consecutive windows spanning at most this time are read in one slice
# event raster (H, W) and the factor from label pixels to event pixels, per strata key
DATASETS = {
    "pku": dict(layout="pku", hw=(260, 346), scale=1.0),
    "dsec": dict(layout="dsec", hw=(240, 320), scale=1.0),
    "dsec_dagr": dict(layout="dsec", hw=(240, 320), scale=1.0),
    "dsec_det640": dict(layout="dsec", hw=(240, 320), scale=0.5),
    "dsec_tomy": dict(layout="dsec", hw=(240, 320), scale=0.5),
}
SHARD_KEYS = ("lab_us", "lab_t_idx", "lab_row", "lab_box", "lab_eval", "lab_decision")
OUT_KEYS = ("t_idx", "row", "n_events", "area_px", "density", "eval")


# --------------------------------------------------------------------------------------------- pure counting
def window_slice(ms_to_idx, n_events, t_offset, lo, hi):
    """Index range [a, b) of the events that can lie in lo < t <= hi (absolute us), from the millisecond index; the
    caller still cuts the slice by time (ERA-Flex data/sod/dataset.py _events)."""
    ms = np.asarray(ms_to_idx).reshape(-1)
    n_ms = len(ms)
    if hi <= lo:
        return 0, 0
    m0 = (int(lo) - int(t_offset)) // 1000
    m1 = (int(hi) - int(t_offset)) // 1000 + 1
    a = int(n_events) if m0 >= n_ms else int(ms[max(m0, 0)])
    b = int(n_events) if m1 >= n_ms else (int(ms[m1]) if m1 > 0 else 0)
    return a, max(a, b)


def read_events(h5, a, b):
    """(t, x, y) of the events [a, b) of an event file (h5py.File or a mapping of numpy arrays with the same keys);
    t in absolute microseconds."""
    off = int(np.asarray(h5["t_offset"][()]).reshape(-1)[0])
    t = np.asarray(h5["events/t"][a:b]).astype(np.int64) + off
    x = np.asarray(h5["events/x"][a:b]).astype(np.int64)
    y = np.asarray(h5["events/y"][a:b]).astype(np.int64)
    return t, x, y


def count_in_boxes(x, y, boxes, hw):
    """Events per box: x1 <= x < x2 and y1 <= y < y2 for integer event pixels (x, y), boxes (n, 4) x1 y1 x2 y2 in
    event pixels. Summed-area table of the raster hw = (H, W), extended when an event lies beyond it; events with a
    negative coordinate lie in no box."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    if not len(boxes):
        return np.zeros(0, dtype=np.int64)
    x = np.asarray(x, dtype=np.int64).reshape(-1)
    y = np.asarray(y, dtype=np.int64).reshape(-1)
    ok = (x >= 0) & (y >= 0)
    x, y = x[ok], y[ok]
    H, W = int(hw[0]), int(hw[1])
    if x.size:
        W = max(W, int(x.max()) + 1)
        H = max(H, int(y.max()) + 1)
    hist = np.bincount(y * W + x, minlength=H * W).reshape(H, W) if x.size else np.zeros((H, W), np.int64)
    sat = np.zeros((H + 1, W + 1), dtype=np.int64)
    sat[1:, 1:] = hist.cumsum(0).cumsum(1)
    xa = np.clip(np.ceil(boxes[:, 0]), 0, W).astype(np.int64)
    xb = np.maximum(np.clip(np.ceil(boxes[:, 2]), 0, W).astype(np.int64), xa)
    ya = np.clip(np.ceil(boxes[:, 1]), 0, H).astype(np.int64)
    yb = np.maximum(np.clip(np.ceil(boxes[:, 3]), 0, H).astype(np.int64), ya)
    return sat[yb, xb] - sat[ya, xb] - sat[yb, xa] + sat[ya, xa]


def count_brute(x, y, boxes):
    """The same count by direct comparison (self-test reference)."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    x = np.asarray(x, dtype=np.float64).reshape(1, -1)
    y = np.asarray(y, dtype=np.float64).reshape(1, -1)
    m = (x >= boxes[:, 0:1]) & (x < boxes[:, 2:3]) & (y >= boxes[:, 1:2]) & (y < boxes[:, 3:4])
    return m.sum(1).astype(np.int64)


def event_boxes(lab_box, dataset):
    """Label boxes in event pixels (the 640 x 480 label grids are halved)."""
    return np.asarray(lab_box, dtype=np.float64).reshape(-1, 4) * float(DATASETS[dataset]["scale"])


def box_area(boxes):
    """Box area in event pixels, at least 1."""
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    return np.maximum((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]), 1.0)


def process_recording(h5, sh, dataset, window_us=WINDOW_US, block_us=BLOCK_US):
    """Counts of one recording: h5 is the opened event file, sh the count-only shard (labels and lab_decision).
    Returns ({t_idx, row, n_events, area_px, density, eval}, info)."""
    hw = DATASETS[dataset]["hw"]
    lab_us = np.asarray(sh["lab_us"], dtype=np.int64)
    t_idx = np.asarray(sh["lab_t_idx"]).astype(np.int64)
    rows = np.asarray(sh["lab_row"]).astype(np.int64)
    boxes = event_boxes(sh["lab_box"], dataset)
    evalf = np.asarray(sh["lab_eval"]).astype(np.int8) if "lab_eval" in sh else np.ones(len(t_idx), np.int8)
    dec = np.nonzero(np.asarray(sh["lab_decision"]))[0] if "lab_decision" in sh else np.arange(len(lab_us))
    order = sorted((int(li) for li in dec), key=lambda li: (int(lab_us[li]), li))
    by_t = {}
    for q in range(len(t_idx)):
        by_t.setdefault(int(t_idx[q]), []).append(q)
    ms = np.asarray(h5["ms_to_idx"][()]).astype(np.int64).reshape(-1)
    n_ev = int(h5["events/t"].shape[0])
    off = int(np.asarray(h5["t_offset"][()]).reshape(-1)[0])
    out = {k: [] for k in OUT_KEYS}
    info = dict(decision_times=len(order), blocks=0, events_read=0, unsorted_blocks=0, events_total=n_ev)
    i = 0
    while i < len(order):
        lo0 = int(lab_us[order[i]]) - int(window_us)
        j = i
        while j + 1 < len(order) and int(lab_us[order[j + 1]]) - lo0 <= int(block_us):
            j += 1
        hi1 = int(lab_us[order[j]])
        a, b = window_slice(ms, n_ev, off, lo0, hi1)
        t, x, y = read_events(h5, a, b)
        info["blocks"] += 1
        info["events_read"] += int(b - a)
        ordered = t.size < 2 or bool(np.all(np.diff(t) >= 0))
        if not ordered:
            info["unsorted_blocks"] += 1
        for li in order[i:j + 1]:
            q = by_t.get(li, [])
            if not q:
                continue
            hi = int(lab_us[li])
            lo = hi - int(window_us)
            if ordered:
                s0, s1 = np.searchsorted(t, lo, side="right"), np.searchsorted(t, hi, side="right")
                xs, ys = x[s0:s1], y[s0:s1]
            else:
                m = (t > lo) & (t <= hi)
                xs, ys = x[m], y[m]
            q = np.asarray(q, dtype=np.int64)
            n = count_in_boxes(xs, ys, boxes[q], hw)
            area = box_area(boxes[q])
            out["t_idx"].append(np.full(len(q), li, dtype=np.int32))
            out["row"].append(rows[q].astype(np.int32))
            out["n_events"].append(n.astype(np.int64))
            out["area_px"].append(area.astype(np.float64))
            out["density"].append((n / area).astype(np.float64))
            out["eval"].append(evalf[q].astype(np.int8))
        i = j + 1
    dtypes = dict(t_idx=np.int32, row=np.int32, n_events=np.int64, area_px=np.float64, density=np.float64,
                  eval=np.int8)
    arrays = {k: (np.concatenate(v).astype(dtypes[k]) if v else np.zeros(0, dtypes[k])) for k, v in out.items()}
    return arrays, info


def quartiles(values):
    """{q25, q50, q75} of the finite values (nan when there are none)."""
    v = np.asarray(values, dtype=np.float64).reshape(-1)
    v = v[np.isfinite(v)]
    if not v.size:
        return dict(q25=float("nan"), q50=float("nan"), q75=float("nan"))
    return dict(q25=float(np.quantile(v, 0.25)), q50=float(np.quantile(v, 0.5)), q75=float(np.quantile(v, 0.75)))


# --------------------------------------------------------------------------------------------- files
def event_file(events_root, dataset, rec, meta=None):
    """(path or None, paths tried) of a recording's event file (module text)."""
    name = canonical_rec(rec)
    names = [name] if name == str(rec) else [str(rec), name]
    tried = []
    if DATASETS[dataset]["layout"] == "pku":
        conds = []
        cond = (meta or {}).get("condition") if isinstance(meta, dict) else None
        for c in (cond, condition_of(name)) + tuple(CONDITIONS):
            if c and c not in conds:
                conds.append(c)
        for nm in names:
            for c in conds:
                p = os.path.join(events_root, "test", c, nm, "events.h5")
                tried.append(p)
                if os.path.isfile(p):
                    return p, tried
        return None, tried
    for nm in names:
        for folder in ("test", "train"):
            p = os.path.join(events_root, folder, nm, "events", "left", "events_2x.h5")
            tried.append(p)
            if os.path.isfile(p):
                return p, tried
    return None, tried


def shard_paths(root, cell):
    return [f for f in sorted(glob.glob(os.path.join(root, cell, "*.npz"))) if not os.path.basename(f).startswith(".")]


def _load_out(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in OUT_KEYS if k in z.files}


def run(shards_root, cell, events_root, dataset, out, window_us=WINDOW_US, opener=None, log=print):
    """Count every recording of the cell (module text); returns the summary dict, written to <out>. opener(path)
    returns a context manager that yields the opened event file (h5py.File in main)."""
    if dataset not in DATASETS:
        raise ValueError("unknown dataset {!r}; known {}".format(dataset, sorted(DATASETS)))
    paths = shard_paths(shards_root, cell)
    if not paths:
        raise FileNotFoundError("no count-only shards of {} under {}".format(cell, shards_root))
    guard.makedirs(out)
    recs, missing, dens_eval, dens_all = [], [], [], []
    n_obj = n_eval = 0
    for p in paths:
        sh = schema.load_shard(p, keys=SHARD_KEYS)
        rec = canonical_rec(sh["meta"].get("rec", os.path.basename(p)))
        target = os.path.join(out, rec + ".npz")
        ev_path, tried = event_file(events_root, dataset, sh["meta"].get("rec", rec), sh["meta"])
        entry = dict(rec=rec, events_file=ev_path, events_bytes=os.path.getsize(ev_path) if ev_path else None)
        if os.path.exists(target):
            arrays = _load_out(target)
            entry.update(status="exists", decision_times=int(len(np.unique(arrays.get("t_idx", np.zeros(0))))))
            log("[density] {}: {} exists, read back".format(rec, target))
        elif ev_path is None:
            missing.append(dict(rec=rec, reason="no event file; tried {}".format(tried)))
            log("[density] [!] {}: no event file (tried {})".format(rec, tried[:2]))
            continue
        else:
            t0 = time.time()
            with opener(ev_path) as h5:
                arrays, info = process_recording(h5, sh, dataset, window_us)
            guard.atomic_save_npz(target, **arrays)
            entry.update(status="counted", seconds=round(time.time() - t0, 1), **info)
            log("[density] {}: {} decision times, {} objects, {} events read, {:.1f} s".format(
                rec, info["decision_times"], len(arrays["row"]), info["events_read"], time.time() - t0))
        entry["objects"] = int(len(arrays.get("row", [])))
        recs.append(entry)
        d = np.asarray(arrays.get("density", np.zeros(0)), dtype=np.float64)
        e = np.asarray(arrays.get("eval", np.ones(len(d), np.int8))).astype(bool)
        n_obj += len(d)
        n_eval += int(e.sum())
        dens_all.append(d)
        dens_eval.append(d[e])
    de = np.concatenate(dens_eval) if dens_eval else np.zeros(0)
    da = np.concatenate(dens_all) if dens_all else np.zeros(0)
    summary = dict(cell=cell, dataset=dataset, window_us=int(window_us), events_root=os.path.abspath(events_root),
                   layout=DATASETS[dataset], recordings=recs, missing=missing, n_recordings=len(recs),
                   objects=int(n_obj), objects_eval=int(n_eval), quartiles=quartiles(de),
                   quartiles_all_objects=quartiles(da), population="evaluated objects (lab_eval) at the probed "
                   "decision times; density = events in the box over (t - window, t] per box pixel (event raster)",
                   events_bytes_total=int(sum(r["events_bytes"] or 0 for r in recs)),
                   created=time.strftime("%Y-%m-%d %H:%M:%S"))
    name = "summary.json"
    if os.path.exists(os.path.join(out, name)):
        name = "summary_{}.json".format(time.strftime("%Y%m%d_%H%M%S"))
    path = guard.atomic_write_text(os.path.join(out, name), json.dumps(summary, indent=1, default=float))
    log("[density] {} ({}): {} recordings, {} missing, {} evaluated objects, q25 {:.4g} events per pixel; wrote "
        "{}".format(cell, dataset, len(recs), len(missing), n_eval, summary["quartiles"]["q25"], path))
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--shards", required=True, help="folder that holds <cell>/<recording>.npz (count-only shards)")
    ap.add_argument("--cell", required=True)
    ap.add_argument("--events-root", required=True, help="dataset root with the raw event files (read only)")
    ap.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    ap.add_argument("--out", required=True, help="output folder (written through the guard)")
    ap.add_argument("--window-us", type=int, default=WINDOW_US)
    a = ap.parse_args(argv)
    import h5py
    try:
        import hdf5plugin  # noqa: F401  (registers the compression filters of the DSEC event files)
    except ImportError:
        print("[density] note: hdf5plugin is not importable; compressed DSEC event files cannot be read")
    try:
        run(a.shards, a.cell, a.events_root, a.dataset, a.out, a.window_us,
            opener=lambda p: contextlib.closing(h5py.File(p, "r")))
    except (FileNotFoundError, ValueError, guard.GuardError) as e:
        print("[density] [!] {}".format(e))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
