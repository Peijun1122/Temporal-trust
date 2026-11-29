"""Label-timing audit P0: when do the DSEC-Det and PKU-DAVIS-SOD labels describe the objects? (xcal contract 10,
version 2, WP-B)

Run (from the code root, base python with h5py and hdf5plugin; x11.sh STAGE=xaudit runs it in the background):
  python xscripts/xaudit_run.py [--datasets pku,dsec] [--pku-root /root/autodl-tmp/PKU_SOD]
         [--dsec-root /root/autodl-tmp/DSEC] [--dsec-split test | test,train] [--every N] [--max-boxes 4000]
         [--inject=-50,-25,-10,10,25,50] [--inject-recs 10] [--recs a,b] [--workers N] [--out DIR]
         [--criteria config/xcal_criteria.yaml] [--registration DIR] [--no-registration-check]
         [--enlarge 3] [--delta-max 100 --delta-step 5 --half-window 5 --min-rho 0.25 --min-side 10 --border-margin 0]
  (write --inject=... with '=': its value starts with '-'; --inject none switches the injection check off.)
Estimator, selection, statuses and decision rule: xcal/audit.py (pure numpy core). In short: for every selected label
box B at its label time t_l (moving: per-interval rho >= 0.25, velocity from the previous and next label of the same
track) and every shift delta = -100..+100 ms (step 5), count the events of [t_l + delta - 5 ms, t_l + delta + 5 ms)
inside B and inside B+ (B tripled about its centre, clipped; contract version 2); F(delta) = sum N_in / sum N_plus;
delta_star = parabolic peak of F; a label describing the object at t_l + x peaks at delta = +x. Interval:
delete-one-recording jackknife-t (level from the criteria file, 0.95). peak_margin (0..1, near 0: a competing maximum)
is reported with every delta_star. Version 1 doubled B; with 2 x B, events on the edges perpendicular to the motion give
a spurious maximum at |delta - x| between w / (2 |v|) and w / |v| (see xcal/audit.py); --enlarge 2 reproduces the
version-1 estimator as a sensitivity run.

Data (read only; fact file F4):
  PKU   <pku-root>/test/<condition>/<seq>/ with DONE, events.h5 (346 x 260 raster, gzip; events/t relative to t_offset,
        ms_to_idx), labels.npy (rows frame_index, class, x1, y1, x2, y2 in 346 x 260 px, boxes clipped to [0, W] x
        [0, H] as ERA-Flex's test reader does) and frames_t.npy (int64 us on the event clock). Label time = frame time;
        tracks: p11.assoc.associate on the label boxes (class-aware, gate 0.75, max_log_size_ratio log 1.6, max_gap 2).
        The conversion clipped the boxes to [0, 345] x [0, 259]: a box touching these limits shows a truncated object
        and does not count as fully inside (xcal.audit.select_boxes clip=).
  DSEC  <dsec-root>/<split>/<seq>/ with events/left/events_2x.h5 (320 x 240, Blosc: hdf5plugin), object_detections/
        left/tracks.npy (t, x, y, w, h top-left and size in the 640 x 480 grid, x 0.5 to event pixels; track_id) and
        images/timestamps.txt. --dsec-split test (13 sequences) or test,train (adds the 47 train+val sequences of the
        train folder). Every label row keeps its own time t; rows whose t is no image timestamp are counted.
Events are read with scripts/event_density.py's window_slice and read_events (loaded by file path): blocks of label
times spanning at most 2 s are read once through ms_to_idx (window_slice(lo - 1, hi - 1) gives lo <= t < hi in integer
us) and cut by time. Injected offsets (validation): on the first --inject-recs PKU recordings in sorted order every
label time is also shifted by +x ms; expected delta_star(x) = delta_star(0) - x; the windows of all shifts are counted
in the same pass (a shift that is a multiple of the 5 ms grid step re-indexes the same windows, so its error is 0 by
construction and the check tests signs and indexing; off-grid shifts such as --inject=-12,7,27 resample).
Recordings run in a multiprocessing pool (--workers, default min(32, cpu_count - 4), at least 1; 1 runs in process),
largest event files first; a recording that fails is reported with '[!]', excluded and listed with its traceback.

Registration: unless --no-registration-check (allowed only with P11_LOCAL_TEST=1), the newest
$P11_ROOT/explore/registration/xcal_* (or --registration) must verify with xcal.freeze.verify against the code root.
Outputs (through p11.guard, never over an existing file): --out (default $P11_ROOT/explore/results/xaudit_<stamp>)
gets xaudit.json (schema xaudit.v1: config, pku {pooled, by_condition, n_boxes, n_recordings, injected, ...},
dsec_det {test, train, per_sequence, timestamp_check, ...}, decision {dsec_label_offset, n_frames, rule}, pairing_table;
nan as null) and xaudit.md. Refusals ('[xaudit] [!] ...', exit 1): registration missing or not verified; a criteria
file that does not parse or is not schema xcal.criteria.v2 (contract version 3); a non-empty --out; no recording found;
bad arguments; --no-registration-check or --events-format npz (synthetic npz event files of the self-test) without
P11_LOCAL_TEST=1. Exit 0 otherwise, also when some recordings failed.
"""
import argparse
import contextlib
import datetime
import hashlib
import importlib.util
import json
import math
import multiprocessing
import os
import sys
import time
import traceback

import numpy as np

CODE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, CODE)
from p11 import assoc, guard  # noqa: E402
from p11.analysis import CONDITIONS, canonical_rec  # noqa: E402

TAG = "[xaudit]"
CRITERIA_SCHEMA = "xcal.criteria.v2"  # the criteria version read for the DSEC rule and the level (contract version 3)
PKU_ROOT = "/root/autodl-tmp/PKU_SOD"
DSEC_ROOT = "/root/autodl-tmp/DSEC"
DATASETS = ("pku", "dsec")
DSEC_SPLITS = ("test", "train")
ED_KEYS = {"pku": "pku", "dsec": "dsec_det640"}   # scripts/event_density.py DATASETS keys: raster hw and box scale
FRAME_MS_DEFAULT = {"pku": 40.0, "dsec": 50.0}
ASSOC = dict(gate=0.75, max_log_size_ratio=float(np.log(1.6)), max_gap=2)
BLOCK_US = 2000000
# Label clip of the converter (xcal.audit.select_boxes clip=): ERA-Flex prepare_sod clips the PKU boxes to
# [0, W - 1] x [0, H - 1] = [0, 345] x [0, 259], so a PKU box touching these limits shows a truncated object and is not
# 'fully inside'; DSEC-Det tracks.npy boxes are not clipped (boxes beyond the raster fail the raster test).
LABEL_CLIP = {"pku": True, "dsec": False}


def label_clip(dataset, hw):
    """(x_max, y_max) of the converter's label clip box for a dataset key, or None (labels not clipped)."""
    return [float(hw[1]) - 1.0, float(hw[0]) - 1.0] if LABEL_CLIP.get(dataset) else None


def _load_by_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_audit():
    """xcal.audit as a package import; by file path when the package import fails."""
    try:
        from xcal import audit as mod
        return mod
    except ImportError:
        return _load_by_path("xcal_audit", os.path.join(CODE, "xcal", "audit.py"))


audit = _load_audit()
_ED = []


def _event_density():
    """scripts/event_density.py (window_slice, read_events, DATASETS), loaded once per process by file path."""
    if not _ED:
        _ED.append(_load_by_path("event_density", os.path.join(CODE, "scripts", "event_density.py")))
    return _ED[0]


def say(msg):
    print("{} {}".format(TAG, msg), flush=True)


def refuse(msg):
    print("{} [!] {}".format(TAG, msg), flush=True)
    return 1


# ------------------------------------------------------------------------------------------------ event files
class _NpzEvents(object):
    """Event file stored as an npz archive (synthetic self-test data): keys events_t, events_x, events_y, events_p,
    t_offset, ms_to_idx, served under the h5 names (events/t, ...), each array read once."""

    def __init__(self, z):
        self._z = z
        self._cache = {}

    def __getitem__(self, key):
        k = str(key).replace("/", "_")
        if k not in self._cache:
            self._cache[k] = self._z[k]
        return self._cache[k]


@contextlib.contextmanager
def open_events(path, fmt):
    """Opened event file: h5py.File (hdf5plugin imported first for the Blosc DSEC files), or _NpzEvents for 'npz'."""
    if fmt == "npz":
        z = np.load(path, allow_pickle=False)
        if not hasattr(z, "files"):
            raise ValueError("{} is not an npz archive".format(path))
        try:
            yield _NpzEvents(z)
        finally:
            z.close()
        return
    try:
        import hdf5plugin  # noqa: F401  (registers the Blosc filter of events_2x.h5)
    except ImportError:
        pass
    import h5py
    f = h5py.File(path, "r")
    try:
        yield f
    finally:
        f.close()


def count_recording(h5, label_us, boxes, plus, centers_ms, half_ms, hw, block_us=BLOCK_US):
    """N_in, N_plus (n, C) for one recording: blocks of label times spanning at most block_us are read once (event
    window [first label + first edge, last label + end edge), integer us) and counted with xcal.audit.count_windows."""
    ed = _event_density()
    lab = np.asarray(label_us, dtype=np.int64).reshape(-1)
    boxes = audit.as_boxes(boxes)
    plus = audit.as_boxes(plus)
    n, n_win = len(lab), len(np.asarray(centers_ms).reshape(-1))
    n_in = np.zeros((n, n_win), dtype=np.int64)
    n_plus = np.zeros((n, n_win), dtype=np.int64)
    ms = np.asarray(h5["ms_to_idx"][()], dtype=np.int64).reshape(-1)
    n_ev = int(h5["events/t"].shape[0])
    off = int(np.asarray(h5["t_offset"][()]).reshape(-1)[0])
    info = dict(events_total=n_ev, blocks=0, events_read=0, events_used=0, unsorted_blocks=0)
    if n == 0:
        return n_in, n_plus, info
    e0, e1 = audit.time_span_us(centers_ms, half_ms)
    H, W = int(hw[0]), int(hw[1])
    uniq = np.unique(lab)
    i = 0
    while i < len(uniq):
        j = i
        while j + 1 < len(uniq) and int(uniq[j + 1]) - int(uniq[i]) <= int(block_us):
            j += 1
        lo, hi = int(uniq[i]) + e0, int(uniq[j]) + e1
        a, b = ed.window_slice(ms, n_ev, off, lo - 1, hi - 1)
        t, x, y = ed.read_events(h5, a, b)
        info["blocks"] += 1
        info["events_read"] += int(b - a)
        if t.size > 1 and bool(np.any(np.diff(t) < 0)):
            info["unsorted_blocks"] += 1
        m = (t >= lo) & (t < hi) & (x >= 0) & (x < W) & (y >= 0) & (y < H)
        info["events_used"] += int(m.sum())
        sel = np.flatnonzero((lab >= uniq[i]) & (lab <= uniq[j]))
        ni, npl = audit.count_windows(t[m], x[m], y[m], lab[sel], boxes[sel], plus[sel], centers_ms, half_ms, hw)
        n_in[sel] = ni
        n_plus[sel] = npl
        i = j + 1
    return n_in, n_plus, info


# ------------------------------------------------------------------------------------------------ labels
def _frame_ms(times_us, default):
    """Median positive interval between distinct frame times, in ms (default without two distinct times)."""
    u = np.unique(np.asarray(times_us, dtype=np.int64).reshape(-1))
    d = np.diff(u)
    return float(np.median(d)) / 1000.0 if d.size else float(default)


def read_pku_labels(files, hw):
    """PKU label rows of the ERA-Flex conversion: times (frame times), p11.assoc track ids, boxes xyxy in event pixels
    (346 x 260, clipped to [0, W] x [0, H]; degenerate and out-of-range rows dropped), row indices of labels.npy."""
    ft = np.asarray(np.load(files["frames_t"], allow_pickle=False), dtype=np.int64).reshape(-1)
    raw = np.asarray(np.load(files["labels"], allow_pickle=False), dtype=np.float64)
    lab = raw.reshape(-1, 6) if raw.size else np.zeros((0, 6))
    n_raw = len(lab)
    rows = np.arange(n_raw, dtype=np.int64)
    H, W = float(hw[0]), float(hw[1])
    ok = np.all(np.isfinite(lab), 1)
    fi = np.where(ok, lab[:, 0], -1.0)
    ok &= (fi >= 0) & (fi < len(ft)) & (fi == np.floor(fi))
    b = np.where(ok[:, None], lab[:, 2:6], 0.0)
    b[:, [0, 2]] = np.clip(b[:, [0, 2]], 0.0, W)
    b[:, [1, 3]] = np.clip(b[:, [1, 3]], 0.0, H)
    ok &= (b[:, 2] > b[:, 0]) & (b[:, 3] > b[:, 1])
    fi = fi[ok].astype(np.int64)
    cls = lab[ok, 1].astype(np.int64)
    b, rows = b[ok], rows[ok]
    times = ft[fi] if len(fi) else np.zeros(0, np.int64)
    uf = np.unique(fi)
    if len(fi):
        track = assoc.associate(ft[uf], np.searchsorted(uf, fi), b, cls, **ASSOC).astype(np.int64)
    else:
        track = np.zeros(0, np.int64)
    frame_ms = _frame_ms(ft, FRAME_MS_DEFAULT["pku"])
    info = dict(label_rows=int(n_raw), label_rows_dropped=int(n_raw - len(fi)), label_times=int(len(uf)),
                frames=int(len(ft)), tracks=int(len(np.unique(track))), frame_ms=frame_ms)
    return dict(times_us=times, track=track, boxes=b, rows=rows, frame_ms=frame_ms, info=info)


def read_dsec_labels(files, scale):
    """DSEC-Det label rows of tracks.npy: their own times t, track_id, boxes (x, y, x + w, y + h) * scale in event
    pixels (rows with a non-finite or empty box dropped), row indices; plus the image-timestamp check."""
    tr = np.load(files["tracks"], allow_pickle=False)
    names = tr.dtype.names or ()
    miss = [k for k in ("t", "x", "y", "w", "h", "track_id") if k not in names]
    if miss:
        raise ValueError("{} lacks the fields {}".format(files["tracks"], miss))
    tr = tr.reshape(-1)
    t = tr["t"].astype(np.int64)
    x, y = tr["x"].astype(np.float64), tr["y"].astype(np.float64)
    w, h = tr["w"].astype(np.float64), tr["h"].astype(np.float64)
    boxes = np.stack([x, y, x + w, y + h], 1) * float(scale)
    track = tr["track_id"].astype(np.int64)
    rows = np.arange(len(t), dtype=np.int64)
    ts = np.loadtxt(files["timestamps"], dtype=np.int64, ndmin=1).reshape(-1)
    no_ts = int((~np.isin(t, ts)).sum())
    with np.errstate(invalid="ignore"):
        ok = np.all(np.isfinite(boxes), 1) & (w > 0) & (h > 0)
    frame_ms = _frame_ms(ts, FRAME_MS_DEFAULT["dsec"])
    info = dict(label_rows=int(len(t)), label_rows_dropped=int((~ok).sum()), rows_without_image_timestamp=no_ts,
                label_times=int(len(np.unique(t))), images=int(len(ts)), tracks=int(len(np.unique(track))),
                frame_ms=frame_ms)
    return dict(times_us=t[ok], track=track[ok], boxes=boxes[ok], rows=rows[ok], frame_ms=frame_ms, info=info)


# ------------------------------------------------------------------------------------------------ worker
def audit_recording(task):
    """One recording (pool worker; never raises): labels, selection, counting for every offset of the task.
    Returns a picklable dict with ok, error, offsets, sums_in and sums_plus ((n_offsets, D) int64), n_boxes, funnel,
    info, frame_ms, seconds."""
    t0 = time.time()
    res = dict(rec=task["rec"], dataset=task["dataset"], group=task["group"], ok=False, error=None,
               offsets=[float(v) for v in task["offsets"]], sums_in=None, sums_plus=None, n_boxes=0,
               n_boxes_with_events=0, funnel={}, info={}, frame_ms=None, seconds=0.0)
    try:
        p = task["params"]
        hw = tuple(int(v) for v in p["hw"])
        if task["dataset"] == "pku":
            lab = read_pku_labels(task["files"], hw)
        else:
            lab = read_dsec_labels(task["files"], p["scale"])
        prep = audit.prepare_boxes(task["rec"], lab["times_us"], lab["track"], lab["boxes"], lab["rows"], hw,
                                   lab["frame_ms"], p["select"])
        centers, index, xs = audit.offset_centers(p["deltas_ms"], task["offsets"])
        with open_events(task["files"]["events"], p["events_format"]) as h5:
            n_in, n_plus, info = count_recording(h5, prep["label_us"], prep["boxes"], prep["plus"], centers,
                                                 p["half_ms"], hw, p["block_us"])
        si, sp = audit.offset_sums(n_in, n_plus, index, xs)
        res.update(ok=True, offsets=xs, sums_in=si, sums_plus=sp, n_boxes=int(len(prep["idx"])),
                   n_boxes_with_events=int((n_plus.sum(1) > 0).sum()), funnel=prep["funnel"],
                   frame_ms=lab["frame_ms"])
        inf = dict(lab["info"])
        inf.update(info)
        res["info"] = inf
    except Exception:  # noqa: BLE001 - a worker reports every failure instead of raising
        res["error"] = traceback.format_exc()
    res["seconds"] = round(time.time() - t0, 2)
    return res


def _sums_at(r, offset=0.0):
    i = r["offsets"].index(float(offset))
    return np.asarray(r["sums_in"][i], dtype=np.int64), np.asarray(r["sums_plus"][i], dtype=np.int64)


def run_tasks(tasks, workers, deltas):
    results = []

    def _report(r):
        if not r["ok"]:
            last = (r["error"] or "").strip().splitlines()
            say("[!] {} {}: failed ({})".format(r["dataset"], r["rec"], last[-1] if last else "no error text"))
            return
        si, sp = _sums_at(r)
        ds, st, _ = audit.peak(audit.curve(si, sp), deltas)
        say("{} {}: {} boxes, delta* {} ms ({}), {:.1f} s".format(r["dataset"], r["rec"], r["n_boxes"],
                                                                 _fmt(ds), st, r["seconds"]))

    n = max(1, min(int(workers), len(tasks)))
    if n == 1:
        for t in tasks:
            r = audit_recording(t)
            _report(r)
            results.append(r)
    else:
        with multiprocessing.Pool(processes=n) as pool:
            for r in pool.imap_unordered(audit_recording, tasks, chunksize=1):
                _report(r)
                results.append(r)
    results.sort(key=lambda r: (r["dataset"], r["group"], r["rec"]))
    return results


# ------------------------------------------------------------------------------------------------ discovery
def discover_pku(root):
    """Converted PKU test recordings (folders with DONE) -> (found, missing)."""
    found, missing = [], []
    for cond in CONDITIONS:
        d = os.path.join(root, "test", cond)
        if not os.path.isdir(d):
            continue
        for s in sorted(os.listdir(d)):
            p = os.path.join(d, s)
            if not os.path.isdir(p):
                continue
            rec = canonical_rec(s)
            if not os.path.exists(os.path.join(p, "DONE")):
                missing.append(dict(dataset="pku", rec=rec, reason="no DONE marker in {}".format(p)))
                continue
            files = dict(events=os.path.join(p, "events.h5"), labels=os.path.join(p, "labels.npy"),
                         frames_t=os.path.join(p, "frames_t.npy"))
            lack = [os.path.basename(f) for f in files.values() if not os.path.isfile(f)]
            if lack:
                missing.append(dict(dataset="pku", rec=rec, reason="missing {} in {}".format(", ".join(lack), p)))
                continue
            found.append(dict(dataset="pku", rec=rec, group=cond, dir=p, files=files))
    found.sort(key=lambda r: r["rec"])
    return found, missing


def discover_dsec(root, splits):
    """DSEC sequences with events_2x.h5, tracks.npy and timestamps.txt per split -> (found, missing)."""
    found, missing = [], []
    for split in splits:
        d = os.path.join(root, split)
        if not os.path.isdir(d):
            missing.append(dict(dataset="dsec", rec=split, reason="no folder {}".format(d)))
            continue
        for s in sorted(os.listdir(d)):
            p = os.path.join(d, s)
            if not os.path.isdir(p):
                continue
            files = dict(events=os.path.join(p, "events", "left", "events_2x.h5"),
                         tracks=os.path.join(p, "object_detections", "left", "tracks.npy"),
                         timestamps=os.path.join(p, "images", "timestamps.txt"))
            lack = [os.path.relpath(f, p) for f in files.values() if not os.path.isfile(f)]
            if lack:
                missing.append(dict(dataset="dsec", rec=s, reason="missing {} in {}".format(", ".join(lack), p)))
                continue
            found.append(dict(dataset="dsec", rec=s, group=split, dir=p, files=files))
    found.sort(key=lambda r: (DSEC_SPLITS.index(r["group"]), r["rec"]))
    return found, missing


# ------------------------------------------------------------------------------------------------ helpers
def _num(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return float("nan")
    return v


def _fmt(v, nd=2, sign=True):
    v = _num(v)
    if not math.isfinite(v):
        return "nan"
    return ("{:+.%df}" % nd).format(v) if sign else ("{:.%df}" % nd).format(v)


def jsonable(o):
    """Plain JSON types; nan and inf become None."""
    if isinstance(o, dict):
        return dict((str(k), jsonable(v)) for k, v in o.items())
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        f = float(o)
        return f if math.isfinite(f) else None
    return o


def read_criteria(arg):
    """DSEC decision constants and the interval level from the criteria file (defaults 50 ms, 25 ms, 0.95). A file
    that exists must be schema CRITERIA_SCHEMA (ValueError otherwise; contract version 3)."""
    path = os.path.join(CODE, "config", "xcal_criteria.yaml") if arg is None else (
        os.path.abspath(arg) if (os.path.isabs(arg) or os.path.exists(arg)) else os.path.join(CODE, arg))
    out = dict(path=path, sha256=None, frame_ms=audit.FRAME_MS_DSEC, half_frame_ms=audit.HALF_FRAME_MS_DSEC,
               level=audit.LEVEL, note="")
    if not os.path.isfile(path):
        out["note"] = "criteria file not found: defaults used"
        return out
    import yaml
    with open(path, "rb") as f:
        data = f.read()
    crit = yaml.safe_load(data.decode("utf-8")) or {}
    if not isinstance(crit, dict) or crit.get("schema") != CRITERIA_SCHEMA:
        raise ValueError("{} is schema {!r}; xaudit reads {} only".format(
            path, crit.get("schema") if isinstance(crit, dict) else None, CRITERIA_SCHEMA))
    dsec = crit.get("dsec") or {}
    st = crit.get("statistics") or {}
    out.update(sha256=hashlib.sha256(data).hexdigest(), frame_ms=float(dsec.get("frame_ms", out["frame_ms"])),
               half_frame_ms=float(dsec.get("half_frame_ms", out["half_frame_ms"])),
               level=float(st.get("level", out["level"])))
    return out


def check_registration(arg):
    """(registration dict, None) when the newest (or given) registration verifies, else (None, refusal text)."""
    try:
        from xcal import freeze
    except ImportError:
        freeze = _load_by_path("xcal_freeze", os.path.join(CODE, "xcal", "freeze.py"))
    root = os.path.join(guard.P11_ROOT, "explore", "registration")
    reg = os.path.abspath(arg) if arg else freeze.newest(root)
    if reg is None:
        return None, ("no registration folder below {}: freeze first (x11.sh STAGE=xfreeze, then STAGE=xstamp), or "
                      "use --no-registration-check with P11_LOCAL_TEST=1 for local tests".format(root))
    if not os.path.isdir(reg):
        return None, "registration folder {} not found".format(reg)
    ok, problems = freeze.verify(reg, CODE)
    if not ok:
        for p in problems[:20]:
            print("{} [!]   {}".format(TAG, p), flush=True)
        return None, ("registration {} does not verify against {} ({} problem(s)): the frozen code or configs "
                      "changed; restore them or freeze again with --supersede".format(reg, CODE, len(problems)))
    sums = os.path.join(reg, "SHA256SUMS")
    return dict(dir=reg, sha256sums_sha256=freeze.sha256_file(sums) if os.path.isfile(sums) else None,
                verified=True), None


def _parse_floats(text, what):
    text = (text or "").strip()
    if not text or text.lower() == "none":
        return []
    vals = []
    for s in text.split(","):
        s = s.strip()
        if not s:
            continue
        v = float(s)
        if not math.isfinite(v):
            raise ValueError("{}: {} is not finite".format(what, s))
        vals.append(v)
    return vals


def parse_args(argv):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--datasets", default="pku,dsec", help="comma list of pku, dsec (default both)")
    ap.add_argument("--pku-root", default=PKU_ROOT, help="ERA-Flex PKU conversion (holds test/<condition>/<seq>/)")
    ap.add_argument("--dsec-root", default=DSEC_ROOT, help="DSEC root (holds test/<seq>/ and train/<seq>/)")
    ap.add_argument("--dsec-split", default="test", help="test (default) or test,train")
    ap.add_argument("--every", type=int, default=1, help="use every N-th distinct label time (default 1: all)")
    ap.add_argument("--max-boxes", type=int, default=audit.MAX_BOXES,
                    help="cap of boxes per recording, deterministic hash subsample (0: no cap)")
    ap.add_argument("--inject", default=",".join("{:g}".format(v) for v in audit.INJECT_MS),
                    help="injected label-time offsets in ms on the first --inject-recs PKU recordings; write "
                         "--inject=-50,... with '='; 'none' switches the check off")
    ap.add_argument("--inject-recs", type=int, default=audit.INJECT_RECS)
    ap.add_argument("--delta-max", type=float, default=audit.DELTA_MAX_MS, help="shift grid -max..+max ms")
    ap.add_argument("--delta-step", type=float, default=audit.DELTA_STEP_MS)
    ap.add_argument("--half-window", type=float, default=audit.HALF_MS, help="half window h in ms")
    ap.add_argument("--min-rho", type=float, default=audit.MIN_RHO, help="per-interval rho threshold")
    ap.add_argument("--min-side", type=float, default=audit.MIN_SIDE_PX, help="minimum box side in event pixels")
    ap.add_argument("--border-margin", type=float, default=0.0,
                    help="boxes must lie this many event pixels inside the raster (default 0: fully inside)")
    ap.add_argument("--enlarge", type=float, default=audit.ENLARGE,
                    help="B+ = B with width and height times this factor (default 3, contract section 10 version 2; "
                         "2 is the version-1 estimator, which gives a spurious peak for edge-dominated events, see "
                         "xcal/audit.py)")
    ap.add_argument("--recs", default="", help="comma list of recording names (default all)")
    ap.add_argument("--workers", type=int, default=None, help="default min(32, cpu_count - 4), at least 1")
    ap.add_argument("--out", default=None, help="output folder (default $P11_ROOT/explore/results/xaudit_<stamp>)")
    ap.add_argument("--criteria", default=None, help="criteria file (default <code>/config/xcal_criteria.yaml)")
    ap.add_argument("--registration", default=None,
                    help="registration folder (default newest $P11_ROOT/explore/registration/xcal_*)")
    ap.add_argument("--no-registration-check", action="store_true", help="only with P11_LOCAL_TEST=1")
    ap.add_argument("--events-format", choices=("h5", "npz"), default="h5",
                    help="npz: synthetic event files of the self-test (only with P11_LOCAL_TEST=1)")
    return ap.parse_args(argv)


# ------------------------------------------------------------------------------------------------ aggregation
def _stack(recs, offset, D):
    if not recs:
        return np.zeros((0, D)), np.zeros((0, D))
    pairs = [_sums_at(r, offset) for r in recs]
    return (np.stack([p[0] for p in pairs]).astype(np.float64), np.stack([p[1] for p in pairs]).astype(np.float64))


def _curve_dict(A, P, F, deltas):
    return dict(delta_ms=[float(v) for v in deltas], F=[float(v) for v in F],
                n_in=[float(v) for v in A.sum(0)], n_plus=[float(v) for v in P.sum(0)])


def _funnel_sum(recs):
    out = dict((k, 0) for k in audit.FUNNEL)
    for r in recs:
        for k in audit.FUNNEL:
            out[k] += int(r["funnel"].get(k, 0))
    return out


def _per_rec(r, deltas, extra):
    si, sp = _sums_at(r)
    F = audit.curve(si, sp)
    ds, st, _ = audit.peak(F, deltas)
    d = dict(delta_star=ds, status=st, peak_margin=audit.peak_margin(F, deltas), n_boxes=r["n_boxes"],
             n_boxes_with_events=r["n_boxes_with_events"], frame_ms=r["frame_ms"],
             label_rows=r["info"].get("label_rows"), seconds=r["seconds"])
    d.update(extra)
    return d


def pku_section(results, failed, deltas, level, inject):
    D = len(deltas)
    recs = sorted([r for r in results if r["dataset"] == "pku"], key=lambda r: r["rec"])
    A, P = _stack(recs, 0.0, D)
    nb = int(sum(r["n_boxes"] for r in recs))
    pooled, F = audit.iv_delta(A, P, deltas, level=level, n_boxes=nb)
    by_cond = {}
    for c in CONDITIONS:
        sub = [r for r in recs if r["group"] == c]
        Ac, Pc = _stack(sub, 0.0, D)
        by_cond[c] = audit.iv_delta(Ac, Pc, deltas, level=level, n_boxes=sum(r["n_boxes"] for r in sub))[0]
    sec = dict(pooled=pooled, by_condition=by_cond, n_boxes=nb, n_recordings=len(recs),
               curve=_curve_dict(A, P, F, deltas),
               per_recording=dict((r["rec"], _per_rec(r, deltas, dict(condition=r["group"]))) for r in recs),
               injected={}, injected_summary=None, selection=_funnel_sum(recs),
               failed_recordings=sorted(f["rec"] for f in failed if f["dataset"] == "pku"))
    inj = [r for r in recs if len(r["offsets"]) > 1]
    if inject and inj:
        xs = sorted(set(float(v) for v in inject) | {0.0})
        sums = {}
        for xv in xs:
            sums[xv] = _stack(inj, xv, D)
        table, summary = audit.injected_table(sums, deltas, inject)
        summary.update(recordings=[r["rec"] for r in inj], n_boxes=int(sum(r["n_boxes"] for r in inj)),
                       offsets_ms=[float(v) for v in sorted(set(float(v) for v in inject))])
        sec["injected"] = table
        sec["injected_summary"] = summary
    return sec


def dsec_section(results, failed, deltas, level, splits):
    D = len(deltas)
    recs = [r for r in results if r["dataset"] == "dsec"]
    sec = dict(test=None, train=None, per_sequence={}, timestamp_check={}, curve={}, n_boxes={}, n_recordings={},
               selection={}, failed_recordings=sorted(f["rec"] for f in failed if f["dataset"] == "dsec"))
    tot_rows = tot_no = 0
    by_split = {}
    for split in DSEC_SPLITS:
        if split not in splits:
            continue
        sub = sorted([r for r in recs if r["group"] == split], key=lambda r: r["rec"])
        A, P = _stack(sub, 0.0, D)
        nb = int(sum(r["n_boxes"] for r in sub))
        iv, F = audit.iv_delta(A, P, deltas, level=level, n_boxes=nb)
        sec[split] = iv
        sec["curve"][split] = _curve_dict(A, P, F, deltas)
        sec["n_boxes"][split] = nb
        sec["n_recordings"][split] = len(sub)
        sec["selection"][split] = _funnel_sum(sub)
        rows = int(sum(int(r["info"].get("label_rows", 0)) for r in sub))
        no = int(sum(int(r["info"].get("rows_without_image_timestamp", 0)) for r in sub))
        by_split[split] = dict(label_rows=rows, rows_without_image_timestamp=no, sequences=len(sub))
        tot_rows += rows
        tot_no += no
        for r in sub:
            sec["per_sequence"][r["rec"]] = _per_rec(r, deltas, dict(
                split=split, rows_without_image_timestamp=r["info"].get("rows_without_image_timestamp")))
    sec["timestamp_check"] = dict(label_rows=tot_rows, rows_without_image_timestamp=tot_no, by_split=by_split)
    return sec


# ------------------------------------------------------------------------------------------------ report
def _iv_row(name, iv):
    if not isinstance(iv, dict):
        return "| {} | - | - | not audited | - | - | - |".format(name)
    return "| {} | {} | [{}, {}] | {} | {} | {} | {} |".format(
        name, _fmt(iv.get("est")), _fmt(iv.get("lo")), _fmt(iv.get("hi")), iv.get("status"),
        _fmt(iv.get("peak_margin"), 3, sign=False), iv.get("n_recordings"), iv.get("n"))


def render_md(doc):
    L = []
    cfg = doc["config"]
    reg = doc["registration"]
    L.append("# xaudit: label timing against the event clock (P0)")
    L.append("")
    L.append("Created {}; code root {}; registration {} ({}).".format(
        doc["created"], doc["code_root"], reg.get("dir") or "none",
        "verified" if reg.get("verified") else "not checked"))
    L.append("")
    L.append("Estimator: for each selected moving label box B at label time t_l and shift delta, N_in and N_plus count "
             "the events of [t_l + delta - {h:g} ms, t_l + delta + {h:g} ms) inside B and inside B+ (width and height "
             "of B times {e:g} about its centre, clipped); F(delta) = sum N_in / sum N_plus; delta* = parabolic peak "
             "of F. delta* > 0: the label shows the object as it was delta* ms after its time stamp. Interval: "
             "delete-one-recording jackknife-t, level {lv:g}.".format(h=cfg["half_window_ms"],
                                                                     e=cfg["enlarge_factor"], lv=cfg["level"]))
    L.append("")
    dec = doc["decision"]
    L.append("## Decision (DSEC-Det test split)")
    L.append("")
    L.append("- dsec_label_offset: **{}** (n_frames {})".format(dec["dsec_label_offset"], dec["n_frames"]))
    L.append("- reason: {}".format(dec["reason"]))
    L.append("- rule: {}".format(dec["rule"]))
    L.append("")
    head = "| set | delta* ms | {:g}% interval ms | status | peak margin | recordings | boxes |".format(
        100 * cfg["level"])
    pku = doc.get("pku")
    if pku:
        L.append("## PKU-DAVIS-SOD (test split)")
        L.append("")
        L.append(head)
        L.append("|---|---|---|---|---|---|---|")
        L.append(_iv_row("pooled", pku["pooled"]))
        for c in CONDITIONS:
            L.append(_iv_row(c, pku["by_condition"].get(c)))
        L.append("")
        if pku.get("injected_summary"):
            s = pku["injected_summary"]
            L.append("### Injected label-time offsets ({} recordings, {} boxes)".format(len(s["recordings"]),
                                                                                    s["n_boxes"]))
            L.append("")
            L.append("| offset ms | delta* ms | expected ms | error ms | status |")
            L.append("|---|---|---|---|---|")
            for k in sorted(pku["injected"], key=lambda k: float(k)):
                e = pku["injected"][k]
                L.append("| {} | {} | {} | {} | {} |".format(k, _fmt(e["delta_star"]), _fmt(e["expected"]),
                                                             _fmt(e["error"]), e["status"]))
            L.append("")
            L.append("max |error| = {} ms over {} of {} offsets.".format(_fmt(s["max_abs_error"], sign=False),
                                                                        s["n_ok"], s["n_offsets"]))
            L.append("")
        L.append("### Per recording")
        L.append("")
        L.append("| recording | condition | boxes | delta* ms | status | peak margin |")
        L.append("|---|---|---|---|---|---|")
        for rec in sorted(pku["per_recording"]):
            e = pku["per_recording"][rec]
            L.append("| {} | {} | {} | {} | {} | {} |".format(rec, e["condition"], e["n_boxes"], _fmt(e["delta_star"]),
                                                              e["status"], _fmt(e["peak_margin"], 3, sign=False)))
        L.append("")
    ds = doc.get("dsec_det")
    if ds:
        L.append("## DSEC-Det")
        L.append("")
        L.append(head)
        L.append("|---|---|---|---|---|---|---|")
        for split in DSEC_SPLITS:
            L.append(_iv_row(split, ds.get(split)))
        L.append("")
        tc = ds["timestamp_check"]
        L.append("Label timestamps: {} label rows, {} without an image timestamp.".format(
            tc["label_rows"], tc["rows_without_image_timestamp"]))
        L.append("")
        L.append("### Per sequence")
        L.append("")
        L.append("| sequence | split | boxes | delta* ms | status | peak margin | rows without image timestamp |")
        L.append("|---|---|---|---|---|---|---|")
        for seq in sorted(ds["per_sequence"]):
            e = ds["per_sequence"][seq]
            L.append("| {} | {} | {} | {} | {} | {} | {} |".format(
                seq, e["split"], e["n_boxes"], _fmt(e["delta_star"]), e["status"],
                _fmt(e["peak_margin"], 3, sign=False), e["rows_without_image_timestamp"]))
        L.append("")
    curves = []
    if pku:
        curves.append(("PKU pooled", pku["curve"]))
    if ds:
        for split in DSEC_SPLITS:
            if split in ds["curve"]:
                curves.append(("DSEC " + split, ds["curve"][split]))
    if curves:
        L.append("## Curves F(delta)")
        L.append("")
        L.append("| delta ms | " + " | ".join(c[0] for c in curves) + " |")
        L.append("|---|" + "---|" * len(curves))
        for i, dv in enumerate(cfg["deltas_ms"]):
            L.append("| {:g} | ".format(dv) + " | ".join(_fmt(c[1]["F"][i], 5, sign=False) for c in curves) + " |")
        L.append("")
    L.append("## Frame-label pairing per detector (static)")
    L.append("")
    L.append("| detector | dataset | frame for the label at t_i | source |")
    L.append("|---|---|---|---|")
    for r in doc["pairing_table"]:
        src = r["source"] + ("; " + r["note"] if r.get("note") else "")
        L.append("| {} | {} | {} | {} |".format(r["detector"], r["dataset"], r["frame_for_label_at_t_i"], src))
    L.append("")
    L.append("## Selection funnel")
    L.append("")
    fun = []
    if pku:
        fun.append(("PKU", pku["selection"]))
    if ds:
        for split in DSEC_SPLITS:
            if split in ds["selection"]:
                fun.append(("DSEC " + split, ds["selection"][split]))
    if fun:
        L.append("| step | " + " | ".join(f[0] for f in fun) + " |")
        L.append("|---|" + "---|" * len(fun))
        for k in audit.FUNNEL:
            L.append("| {} | ".format(k) + " | ".join(str(f[1].get(k, 0)) for f in fun) + " |")
        L.append("")
    L.append("## Failed and missing recordings")
    L.append("")
    if not doc["failed_recordings"] and not doc["missing_recordings"]:
        L.append("None.")
    for f in doc["failed_recordings"]:
        last = (f.get("error") or "").strip().splitlines()
        L.append("- failed: {} {}: {}".format(f["dataset"], f["rec"], last[-1] if last else ""))
    for m in doc["missing_recordings"]:
        L.append("- missing: {} {}: {}".format(m["dataset"], m["rec"], m["reason"]))
    L.append("")
    return "\n".join(L)


# ------------------------------------------------------------------------------------------------ main
def main(argv=None):
    a = parse_args(argv)
    local = os.environ.get("P11_LOCAL_TEST") == "1"
    if a.no_registration_check and not local:
        return refuse("--no-registration-check is allowed only with P11_LOCAL_TEST=1")
    if a.events_format == "npz" and not local:
        return refuse("--events-format npz (synthetic event files) is allowed only with P11_LOCAL_TEST=1")
    datasets = [s.strip() for s in a.datasets.split(",") if s.strip()]
    splits = [s.strip() for s in a.dsec_split.split(",") if s.strip()]
    bad = [s for s in datasets if s not in DATASETS] + [s for s in splits if s not in DSEC_SPLITS]
    if bad or not datasets:
        return refuse("unknown --datasets / --dsec-split values {} (datasets {}, splits {})".format(
            bad, DATASETS, DSEC_SPLITS))
    try:
        deltas = audit.delta_grid(a.delta_max, a.delta_step)
        audit.window_edges(deltas, a.half_window)
        inject = _parse_floats(a.inject, "--inject")
    except ValueError as e:
        return refuse(str(e))
    if a.every < 1 or a.inject_recs < 0 or not (a.min_rho >= 0 and a.min_side >= 0 and a.border_margin >= 0):
        return refuse("--every must be >= 1; --inject-recs, --min-rho, --min-side, --border-margin >= 0")
    if not (a.enlarge >= 1.0 and math.isfinite(a.enlarge)):
        return refuse("--enlarge must be a finite factor >= 1")
    workers = a.workers if a.workers is not None else max(1, min(32, (os.cpu_count() or 5) - 4))
    if workers < 1:
        return refuse("--workers must be >= 1")
    if a.no_registration_check:
        reg = dict(dir=None, sha256sums_sha256=None, verified=False)
        say("[!] registration check skipped (--no-registration-check, P11_LOCAL_TEST=1)")
    else:
        reg, err = check_registration(a.registration)
        if err:
            return refuse(err)
        say("registration {} verified".format(reg["dir"]))
    try:
        crit = read_criteria(a.criteria)
    except Exception as e:  # noqa: BLE001 - yaml, decoding and schema errors refuse the run
        return refuse("criteria file refused (does not parse or is not {}): {}".format(CRITERIA_SCHEMA, e))
    if crit["note"]:
        say("[!] {}".format(crit["note"]))
    out = os.path.abspath(a.out) if a.out else os.path.join(
        guard.P11_ROOT, "explore", "results", "xaudit_" + time.strftime("%Y%m%d_%H%M%S"))
    if os.path.exists(out) and (not os.path.isdir(out) or os.listdir(out)):
        return refuse("{} exists and is not an empty folder".format(out))
    if a.events_format == "h5":
        if importlib.util.find_spec("h5py") is None:
            return refuse("h5py is not importable: use the base python (/root/miniconda3/bin/python)")
        if "dsec" in datasets and importlib.util.find_spec("hdf5plugin") is None:
            say("[!] hdf5plugin is not importable: the Blosc-compressed DSEC event files cannot be read")
    ed = _event_density()
    grids = dict((k, dict(hw=[int(v) for v in ed.DATASETS[ED_KEYS[k]]["hw"]],
                          scale=float(ed.DATASETS[ED_KEYS[k]]["scale"]))) for k in DATASETS)
    found, missing = [], []
    if "pku" in datasets:
        if os.path.isdir(os.path.join(a.pku_root, "test")):
            f, m = discover_pku(a.pku_root)
            found += f
            missing += m
        else:
            say("[!] no PKU test folder below {}".format(a.pku_root))
    if "dsec" in datasets:
        f, m = discover_dsec(a.dsec_root, splits)
        found += f
        missing += m
    wanted = set(canonical_rec(s.strip()) for s in a.recs.split(",") if s.strip())
    if wanted:
        names = set(r["rec"] for r in found)
        for w in sorted(wanted - names):
            say("[!] --recs {}: no such recording".format(w))
        found = [r for r in found if r["rec"] in wanted]
    for m in missing:
        say("[!] {} {}: skipped ({})".format(m["dataset"], m["rec"], m["reason"]))
    if not found:
        return refuse("no recording found (PKU root {}, DSEC root {}, datasets {}, splits {})".format(
            a.pku_root, a.dsec_root, ",".join(datasets), ",".join(splits)))
    try:
        out = guard.makedirs(out)
    except guard.GuardError as e:
        return refuse(str(e))
    select = dict(min_rho=a.min_rho, min_side=a.min_side, regular=audit.REGULAR_FRAMES, margin=a.border_margin,
                  every=a.every, max_boxes=a.max_boxes, enlarge=float(a.enlarge))
    pku_names = sorted(r["rec"] for r in found if r["dataset"] == "pku")
    inject_set = set(pku_names[:a.inject_recs]) if inject else set()
    tasks = []
    for r in found:
        offsets = [0.0] + (list(inject) if (r["dataset"] == "pku" and r["rec"] in inject_set) else [])
        hw = grids[r["dataset"]]["hw"]
        params = dict(hw=hw, scale=grids[r["dataset"]]["scale"],
                      deltas_ms=[float(v) for v in deltas], half_ms=float(a.half_window),
                      select=dict(select, clip=label_clip(r["dataset"], hw)),
                      block_us=BLOCK_US, events_format=a.events_format)
        tasks.append(dict(dataset=r["dataset"], rec=r["rec"], group=r["group"], files=r["files"], offsets=offsets,
                          params=params))
    # largest event files first (pool load balance); results are sorted by (dataset, group, recording) afterwards
    tasks.sort(key=lambda t: (-os.path.getsize(t["files"]["events"]), t["dataset"], t["rec"]))
    say("{} recording(s) ({}), {} worker(s); out {}".format(
        len(tasks), ", ".join("{} {}".format(sum(1 for t in tasks if t["dataset"] == k), k) for k in datasets),
        min(workers, len(tasks)), out))
    t0 = time.time()
    results = run_tasks(tasks, workers, deltas)
    ok = [r for r in results if r["ok"]]
    failed = [dict(dataset=r["dataset"], rec=r["rec"], group=r["group"], error=r["error"])
              for r in results if not r["ok"]]
    level = crit["level"]
    config = dict(
        datasets=datasets, pku_root=os.path.abspath(a.pku_root), pku_split="test",
        dsec_root=os.path.abspath(a.dsec_root), dsec_splits=splits, deltas_ms=[float(v) for v in deltas],
        half_window_ms=float(a.half_window), window="[t_l + delta - h, t_l + delta + h), integer us, half open",
        box_rule="an event at integer pixel (x, y) lies in (x1, y1, x2, y2) when x1 <= x < x2 and y1 <= y < y2",
        enlarge_factor=float(a.enlarge), min_rho_per_interval=float(a.min_rho), min_side_px=float(a.min_side),
        regular_gap_frames=audit.REGULAR_FRAMES, border_margin_px=float(a.border_margin),
        label_clip=dict((k, label_clip(k, grids[k]["hw"])) for k in DATASETS),
        label_clip_rule="a box touching the converter's clip box [0, x_max] x [0, y_max] is truncated, not fully "
                        "inside (PKU: ERA-Flex prepare_sod clips to [0, W - 1] x [0, H - 1]; DSEC-Det: not clipped)",
        every=int(a.every),
        max_boxes=int(a.max_boxes), subsample="smallest sha256 of '<rec>|<t_us>|<row>'",
        inject_ms=[float(v) for v in inject], inject_recordings=int(a.inject_recs),
        assoc=dict(ASSOC, class_aware=True, used_for="pku"), level=float(level), flat_tolerance=audit.FLAT_TOL,
        dsec_frame_ms=crit["frame_ms"], dsec_half_frame_ms=crit["half_frame_ms"], criteria=crit["path"],
        criteria_sha256=crit["sha256"], events_format=a.events_format, workers=int(min(workers, len(tasks))),
        recs=sorted(wanted) if wanted else None, event_grids=grids, block_us=BLOCK_US,
        frame_ms_from="median interval of the distinct frame times per recording (PKU frames_t.npy, DSEC "
                      "images/timestamps.txt)", seconds=round(time.time() - t0, 1))
    doc = dict(schema=audit.SCHEMA, created=datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
               code_root=CODE, registration=reg, config=config)
    doc["pku"] = pku_section(ok, failed, deltas, level, inject) if "pku" in datasets else None
    doc["dsec_det"] = dsec_section(ok, failed, deltas, level, splits) if "dsec" in datasets else None
    test_iv = doc["dsec_det"]["test"] if doc["dsec_det"] else None
    doc["decision"] = audit.decide(test_iv, crit["frame_ms"], crit["half_frame_ms"], level)
    doc["pairing_table"] = audit.pairing_table()
    doc["failed_recordings"] = failed
    doc["missing_recordings"] = missing
    try:
        text = json.dumps(jsonable(doc), indent=1, allow_nan=False)
        guard.atomic_write_text(os.path.join(out, "xaudit.json"), text)
        guard.atomic_write_text(os.path.join(out, "xaudit.md"), render_md(jsonable(doc)))
    except guard.GuardError as e:
        return refuse(str(e))
    if doc["pku"]:
        iv = doc["pku"]["pooled"]
        say("PKU pooled delta* = {} ms [{}, {}] ({}; {} recordings, {} boxes)".format(
            _fmt(iv["est"]), _fmt(iv["lo"]), _fmt(iv["hi"]), iv["status"], iv["n_recordings"], iv["n"]))
        s = doc["pku"]["injected_summary"]
        if s:
            say("PKU injected offsets: max |error| {} ms over {} of {} offsets (base delta* {} ms, {} "
                "recordings)".format(_fmt(s["max_abs_error"], sign=False), s["n_ok"], s["n_offsets"],
                                     _fmt(s["base_delta_star"]), len(s["recordings"])))
    if doc["dsec_det"]:
        for split in DSEC_SPLITS:
            iv = doc["dsec_det"].get(split)
            if isinstance(iv, dict):
                say("DSEC-Det {} delta* = {} ms [{}, {}] ({}; {} sequences, {} boxes)".format(
                    split, _fmt(iv["est"]), _fmt(iv["lo"]), _fmt(iv["hi"]), iv["status"], iv["n_recordings"],
                    iv["n"]))
    dec = doc["decision"]
    say("DECISION dsec_label_offset = {} (n_frames {}): {}".format(dec["dsec_label_offset"], dec["n_frames"],
                                                                  dec["reason"]))
    if failed:
        say("[!] {} recording(s) failed and were excluded: {}".format(
            len(failed), ", ".join("{} {}".format(f["dataset"], f["rec"]) for f in failed)))
    say("wrote {}: xaudit.json, xaudit.md".format(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
