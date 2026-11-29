"""DAGr frame-variant probe on the DSEC-Det test split (blind exploratory cell dagr_dsec), inference only.

DAGr (github.com/uzh-rpg/dagr at 0b1d3170) pairs the event window [t_(i-1), t_i), which ends at the label time t_i,
with the previous image i - 1 in training and evaluation. Its reference arm is therefore lag 1: the synchronous frame i
lies outside its training pairing, its kappa is exploratory and the cell is outside the PE5 set (contract 7.3,
preregistration section 4). DAGr keeps no state across samples, so every decision time is a stateless forward.

Decision times and labels are DAGr's own test pairs and ground-truth filter: tracks.npy scaled by 1/2, cropped to
[0, 319] x [0, 214], classes car (car, bus, truck) and pedestrian, kept when w > 10, h > 10 and diagonal > 15 (strict:
DAGr's filter_small_bboxes with the min_bbox_height 10 and min_bbox_diag 15 of run_test.py); a pair (i - 1, i) needs a
kept box in both images; a decision also needs frame i - k >= 0 for every lag (else the pair is skipped and counted).

Event input, identical in every row of a forward: the window [t_(i-1), t_i) of events/left/events_2x.h5 read by
dsec-det's io at 1 ms resolution, preprocessed as DAGr (rows y < 215, t = 1e6 + t - t_last, polarity 2p - 1), DAGr's
to_data, the test crop to [0, 319] x [0, 214] and format_data (pos and t divided by 320, 215 and 1e6, the frame by
255; buffers.py imports the COCO evaluator, so its three statements are reimplemented here). Frames come from
images/left/distorted_215x320.npy (BGR uint8), which holds the crop and INTER_CUBIC resize of DAGr's own reader.

Arms: sync (frame i), lag k (frame i - k, k = 1..3; lag 1 is DAGr's pairing), shift and the controls at k = 2 by
p11.plan.build_variants with p11.frames at scale 1 and a 1-pixel shift grid. DAGr runs no withheld or events_withheld
arm (p11.probecommon.check_arms): the released model was never trained without a frame.

Every forward carries exactly K rows (--batch-k, also the batch_size of the model: DAGr sizes its pooling grid and its
dense buffers at first use): Batch.from_data_list([event data] * K) with the K variant frames; padding rows repeat the
synchronous frame and are dropped. Readout: a forward hook on model.head (decoded output (K, 175, 7): cx, cy, w, h,
objectness, car and pedestrian probabilities) at the prediction-blind YOLOX cell of each ground-truth box (strides 22
and 43, grids 10 x 14 and 5 x 7, flat offsets 0 and 140); event support from hooks on head.cls_pred1 and
head.cls_pred2 (dense GNN maps: 1 when the map is non-zero at the primary cell, 0 for a frame-only prediction).
--dets stores DAGr's own post-NMS detections (score obj x c, kept when obj x c x c >= 0.001, class-wise NMS 0.65) of
every base pass at every decision time, also without a readable object. --count-only needs neither torch nor events.

Blind rule: scripts/p11.py probes dagr_dsec only after $P11_ROOT/registration/blind_manifest_dagr_dsec.json exists
and verifies; this file is part of that manifest. Reference reproduction after the cell: scripts/acceptance.py --cell
dagr_dsec --ref-value 41.9 --arm lag --k 1 (registered tolerance 1.0 point); a failed reproduction leaves the cell
unanalysed.

Compatibility: the environment of setup_env.sh runs torch 2.8 and torch_geometric 2.6.1, newer than DAGr's pinned
torch 1.11 and the torch_geometric <= 2.3 its code needs. Before the first forward, Dagr applies three run-time patches
(COMPAT; the clone stays at its pinned commit): DAGr's Cartesian edge attributes (a RecursionError under
torch_geometric >= 2.4), torch_geometric 2.3.1's CSR segment sum in the message passing (2.6 sums with CUDA atomics in
run-dependent order), and torch 1.11's TF32 defaults for float32 matmuls. check_compat tests them on synthetic CPU
data with the real libraries; the signature records COMPAT and the manifest the details.

Server usage through scripts/p11.sh (arguments of config/cells.yaml); a manual run goes to a scratch cell:
  GPUS=0 bash hosts/dagr/run_dagr.sh --cell dagr_try --ckpt /root/autodl-tmp/paper11/weights/dagr/dagr_s_50.pth \\
      --data /root/autodl-tmp/DSEC --out /root/autodl-tmp/paper11/try --max-recs 1 --stride 20 --dets
"""
import argparse
import hashlib
import json
import os
import random
import sys
import time

P11_CODE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if P11_CODE not in sys.path:
    sys.path.insert(0, P11_CODE)

import numpy as np  # noqa: E402

from p11 import candidates, frames as P11F, guard, plan, probecommon, schema  # noqa: E402

P11_ROOT = guard.P11_ROOT
HEIGHT, WIDTH = 215, 320       # DAGr input: cropped_height 430 // scale 2, DSEC width 640 // 2
SCALE = 2
TIME_WINDOW = 1_000_000        # DSEC.time_window (us): normalizer of the event times
GRID_HW = ((10, 14), (5, 7))   # head grids (pooling_dim_at_output 5x7, two scales)
STRIDES = (22, 43)             # ceil(215 / 10), ceil(215 / 5): one decoding stride for both axes
N_ANCHORS = 175                # 140 + 35 cells, one prediction per cell
GT_MIN_SIDE, GT_MIN_DIAG = 10.0, 15.0   # run_test.py min_bbox_height, min_bbox_diag (strict comparisons)
# DSEC-Det classes pedestrian, rider, car, bus, truck, bicycle, motorcycle, train -> DAGr car 0, pedestrian 1
CLASS_MAP = np.array([1, -1, 0, 0, 0, -1, -1, -1], dtype=np.int64)
CLASS_NAMES = ("car", "pedestrian")
HOST_CONF, HOST_NMS = 0.001, 0.65       # DAGR.conf_threshold, DAGR.nms_threshold (dagr.py L16-L17)
FRAME_CACHE = "images/left/distorted_215x320.npy"
EVENT_FILE = "events/left/events_2x.h5"
TRACKS_FILE = "object_detections/left/tracks.npy"
TIMESTAMPS_FILE = "images/timestamps.txt"
PINNED = {"dagr": "0b1d3170bb47827d02036fb1e05a19f9d7dd3241",
          "dsec-det": "81e381dc0fc1b1a540a604a970a37de038abb83b",
          "YOLOX": "618fd8c08b2bc5fac9ffbb19a3b7e039ea0d5b9a"}
RUN_TEST_SEED = 42             # scripts/run_test.py seeds torch_geometric, torch, numpy and random with 42
PAIRING = "window [t_(i-1), t_i) with image i-1 in DAGr's training and evaluation"
# run-time patches for torch_geometric 2.6.1 and torch 2.8 (apply_compat); the signature records this string
COMPAT = ("pyg-2.6.1/torch-2.8 v2: cartesian_pyg231, reduce_pyg231, tf32_torch111, lut_chunked, grid_rowsafe, "
          "cluster_perm_fixed, pool_mean_fixed_order, to_dense_last_wins, sample_rowwise, cudnn_deterministic")
COMPAT_NODET = ("pyg-2.6.1/torch-2.8 v2 without determinism patches (--no-det, diagnostic): cartesian_pyg231, "
                "reduce_pyg231, tf32_torch111, lut_chunked")
DET_PATCHES = ("grid_rowsafe", "cluster_perm_fixed", "pool_mean_fixed_order", "to_dense_last_wins", "sample_rowwise",
               "cudnn_deterministic")
TF32_ENV = ("NVIDIA_TF32_OVERRIDE", "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE")


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cell", required=True)
    ap.add_argument("--ckpt", required=True, help="dagr_s_50.pth (DAGr-S with a ResNet-50 frame branch)")
    ap.add_argument("--data", required=True, help="DSEC root with test/<sequence> (prepared by ERA-Flex)")
    ap.add_argument("--out", required=True, help="dump root; shards go to <out>/<cell>/<recording>.npz")
    ap.add_argument("--dagr-root", default=os.path.join(P11_ROOT, "ext", "dagr"), help="DAGr clone (setup_env.sh)")
    ap.add_argument("--config", default="", help="DAGr config (default <dagr-root>/config/dagr-s-dsec.yaml)")
    ap.add_argument("--img-net", default="resnet50", help="frame backbone of the checkpoint (README: resnet50)")
    ap.add_argument("--recs", default="all", help="comma-separated sequence names, or all")
    ap.add_argument("--max-recs", type=int, default=0)
    ap.add_argument("--part", default="0/1", help="i/N: this process takes recordings i, i+N, i+2N, ...")
    ap.add_argument("--stride", type=int, default=1, help="probe every stride-th decision time")
    ap.add_argument("--ks", default="1,2,3")
    ap.add_argument("--arms", default="sync,lag,shift")
    ap.add_argument("--control-ks", default="2")
    ap.add_argument("--max-variants", type=int, default=plan.DEFAULT["max_variants"])
    ap.add_argument("--batch-k", type=int, default=8, help="rows of every forward (the model's fixed batch size)")
    ap.add_argument("--dets", action="store_true", help="store DAGr's post-NMS detections of every base pass")
    ap.add_argument("--count-only", action="store_true",
                    help="phase 0: labels, pairs and planned variants only; no model, no events, no torch")
    ap.add_argument("--diag", action="store_true",
                    help="once per recording: a forward with K identical rows compared module by module, written to "
                         "diag_rows_<recording>.json in the cell folder")
    ap.add_argument("--no-det", action="store_true",
                    help="diagnostic only: leave out the determinism patches (DAGr's own order-dependent sums)")
    ap.add_argument("--gpu", type=int, default=0)
    return ap.parse_args(argv)


# ----------------------------------------------------------------------------------------------- DAGr's labels
def gt_filter(w, h):
    """DAGr's filter_small_bboxes(w, h, 10, 15): diagonal > 15, w > 10 and h > 10, all strict (float32)."""
    w = np.asarray(w, dtype=np.float32)
    h = np.asarray(h, dtype=np.float32)
    return (np.sqrt(h ** 2 + w ** 2) > GT_MIN_DIAG) & (w > GT_MIN_SIDE) & (h > GT_MIN_SIDE)


def dagr_tracks(tracks):
    """DAGr's view of tracks.npy rows (filter_tracks, preprocess_detections): x, y, w, h divided by 2, corners clipped
    to [0, 319] x [0, 214], classes mapped (-1 dropped). Returns float32 x1, y1, x2, y2, w, h, int64 t, cls, track and
    the kept mask (class kept and gt_filter)."""
    t = np.asarray(tracks["t"]).astype(np.int64)
    s = np.float32(SCALE)
    x = np.asarray(tracks["x"], dtype=np.float32) / s
    y = np.asarray(tracks["y"], dtype=np.float32) / s
    w = np.asarray(tracks["w"], dtype=np.float32) / s
    h = np.asarray(tracks["h"], dtype=np.float32) / s
    x1 = np.clip(x, 0, WIDTH - 1).astype(np.float32)
    y1 = np.clip(y, 0, HEIGHT - 1).astype(np.float32)
    x2 = np.clip(x + w, 0, WIDTH - 1).astype(np.float32)
    y2 = np.clip(y + h, 0, HEIGHT - 1).astype(np.float32)
    w2, h2 = x2 - x1, y2 - y1
    cid = np.asarray(tracks["class_id"]).astype(np.int64)
    cls = np.full(len(cid), -1, dtype=np.int64)
    ok = (cid >= 0) & (cid < len(CLASS_MAP))
    cls[ok] = CLASS_MAP[cid[ok]]
    track = np.asarray(tracks["track_id"]).astype(np.int64) if "track_id" in tracks.dtype.names \
        else np.full(len(t), -1, dtype=np.int64)
    keep = (cls > -1) & gt_filter(w2, h2)
    return dict(t=t, x1=x1, y1=y1, x2=x2, y2=y2, w=w2, h=h2, cls=cls, track=track, keep=keep)


def construct_pairs(indices):
    """DAGr's construct_pairs(indices, 2): sorted indices, pairs (k, k + 1) of consecutive values."""
    idx = np.unique(np.asarray(indices, dtype=np.int64).reshape(-1))
    if len(idx) < 2:
        return np.zeros((0, 2), dtype=np.int64)
    ok = np.diff(idx) == 1
    return np.stack([idx[:-1][ok], idx[1:][ok]], 1)


def rows_by_image(image_ts, t):
    """Track rows of each image, matched by equal timestamps (dsec-det's compute_img_idx_to_track_idx)."""
    order = np.argsort(t, kind="stable")
    ts = t[order]
    lo = np.searchsorted(ts, image_ts, "left")
    hi = np.searchsorted(ts, image_ts, "right")
    return [order[a:b] for a, b in zip(lo, hi)]


def dagr_labels(image_ts, tracks):
    """Labels of every image with a kept box (in image order) and DAGr's test pairs.

    Returns dict(lab_frames, boxes (x1 y1 x2 y2 float32), cls, track, evalf, pairs (P, 2) image indices). Every
    stored box passes DAGr's track mask, so it serves as an earlier position and is evaluated (evalf = 1)."""
    image_ts = np.asarray(image_ts, dtype=np.int64).reshape(-1)
    d = dagr_tracks(tracks)
    lab_frames, boxes, cls, trk, evalf = [], [], [], [], []
    for i, rows in enumerate(rows_by_image(image_ts, d["t"])):
        rows = rows[d["keep"][rows]]
        if not len(rows):
            continue
        lab_frames.append(i)
        boxes.append(np.stack([d["x1"][rows], d["y1"][rows], d["x2"][rows], d["y2"][rows]], 1).astype(np.float32))
        cls.append(d["cls"][rows])
        trk.append(d["track"][rows])
        evalf.append(gt_filter(d["w"][rows], d["h"][rows]).astype(np.int8))
    return dict(lab_frames=lab_frames, boxes=boxes, cls=cls, track=trk, evalf=evalf, pairs=construct_pairs(lab_frames))


def decision_pairs(pairs, kmax, stride=1):
    """DAGr's pairs (i - 1, i) whose later image has frames i - k >= 0 for k <= kmax, every stride-th; and the number
    of pairs skipped for want of older frames."""
    keep = [(int(a), int(b)) for a, b in np.asarray(pairs).reshape(-1, 2) if int(b) - int(kmax) >= 0]
    skipped = int(len(np.asarray(pairs).reshape(-1, 2)) - len(keep))
    return keep[::max(1, int(stride))], skipped


def event_window(image_ts, i):
    """The event window of the decision at image i: [t_(i-1), t_i) (dsec-det sync="back", get_events(i - 1))."""
    if i < 1:
        raise IndexError("no window before the first image")
    return int(image_ts[i - 1]), int(image_ts[i])


# ----------------------------------------------------------------------------------------------- DAGr's events
def preprocess_events(ev, height=HEIGHT):
    """DAGr's DSEC.preprocess_events (dsec_data.py L141-L147) on numpy arrays x, y, t, p: rows y < height, times
    1e6 + t - t_last when events remain, polarity 2p - 1 as int8 of shape (N, 1)."""
    y = np.asarray(ev["y"])
    mask = y < height
    out = {k: np.asarray(v)[mask] for k, v in ev.items()}
    if len(out["t"]) > 0:
        out["t"] = 1_000_000 + out["t"] - out["t"][-1]
    out["p"] = 2 * out["p"].reshape((-1, 1)).astype("int8") - 1
    return out


def test_crop(ev, height=HEIGHT, width=WIDTH):
    """DAGr's test transform Crop([0, 0], [1, 1]) after init_transforms(height, width): events with 0 <= x <= width - 1
    and 0 <= y <= height - 1 stay (inclusive bounds). Returns the cropped dict and the number of events removed."""
    x = np.asarray(ev["x"]).astype(np.int64)
    y = np.asarray(ev["y"]).astype(np.int64)
    m = (x >= 0) & (x <= width - 1) & (y >= 0) & (y <= height - 1)
    n_out = int((~m).sum())
    if not n_out:
        return ev, 0
    return {k: np.asarray(v)[m] for k, v in ev.items()}, n_out


def read_events(path, t0, t1):
    """Events of [t0, t1) through dsec-det's io (1 ms resolution via ms_to_idx, t plus t_offset as int64)."""
    import hdf5plugin  # noqa: F401  registers the HDF5 compression filters before the file is opened
    from dsec_det.io import extract_from_h5_by_timewindow
    ev = extract_from_h5_by_timewindow(path, t0, t1)
    return {k: np.asarray(ev[k]) for k in ("x", "y", "t", "p")}


# ----------------------------------------------------------------------------------------------- readout helpers
def candidate(gt_box):
    """Prediction-blind YOLOX cells of a ground-truth box on DAGr's two levels: [(level, gy, gx, flat)] with flat
    offsets 0 and 140, and the primary level (default size edges, capped at level 1)."""
    return candidates.yolox_cells(gt_box, GRID_HW, STRIDES)


def readout(head, row, cells):
    """box (L, 4) cx cy w h, objectness (L,), class probabilities (L, C) of batch row `row` at the cells, from the
    decoded head output (K, 175, 5 + C)."""
    L = len(cells)
    C = head.shape[2] - 5
    box = np.zeros((L, 4), np.float32)
    obj = np.zeros(L, np.float32)
    cls = np.zeros((L, C), np.float32)
    for lv, _, _, flat in cells:
        v = head[row, flat]
        box[lv] = v[:4]
        obj[lv] = v[4]
        cls[lv] = v[5:5 + C]
    return box, obj, cls


def ev_support(gnn, row, cells, prim):
    """1 when the dense GNN map of the primary level is non-zero at the primary cell (an event node fell into its
    voxel), 0 when it is zero there (the prediction comes from the frame alone), -1 without the map."""
    lv, gy, gx, _ = cells[prim]
    g = gnn.get(lv) if gnn else None
    if g is None:
        return -1
    return int(np.any(g[row, :, gy, gx] != 0))


def pad_rows(frames, pad, K):
    """The K frames of one forward: frames (1..K of them) followed by copies of pad; returns (rows, number real)."""
    n = len(frames)
    if n < 1 or n > K:
        raise ValueError("a forward takes 1 to {} frames, got {}".format(K, n))
    return list(frames) + [pad] * (K - n), n


def make_frame(v, sync_np, get_frame):
    """HWC uint8 frame of variant v at scale 1 and the shift applied (pixels); None if a paste fails."""
    arm = v["arm"]
    if arm == "sync":
        return sync_np, (0.0, 0.0)
    if arm == "lag":
        return get_frame(v["frame_index"]), (0.0, 0.0)
    if arm in schema.TRANSLATION_ARMS:
        return P11F.translate(sync_np, v["shift"][0], v["shift"][1], scale=(1.0, 1.0))
    if arm in schema.PASTE_ARMS:
        stale = get_frame(v["stale_index"])
        fn = P11F.paste_displacement if arm == "paste_disp" else P11F.paste_appearance
        return fn(sync_np, stale, v["paste"]["box_now"], v["paste"]["box_old"], scale=(1.0, 1.0),
                  disp=v["paste"].get("disp")), (0.0, 0.0)
    raise ValueError("DAGr runs no {} arm".format(arm))


# ----------------------------------------------------------------------------------------------- recordings
class DagrRecording:
    """One DSEC-Det test sequence as DAGr's test dataset sees it (labels, pairs) with the frame cache and events."""

    def __init__(self, name, frame_us, tracks, seq_dir=None):
        self.name, self.dir = name, seq_dir
        self.frame_us = np.asarray(frame_us, dtype=np.int64).reshape(-1)
        d = dagr_labels(self.frame_us, tracks)
        self.lab_frames, self.boxes, self.cls = d["lab_frames"], d["boxes"], d["cls"]
        self.tracks, self.evalf, self.pairs = d["track"], d["evalf"], d["pairs"]
        self.label_us = self.frame_us[self.lab_frames] if self.lab_frames else np.zeros(0, np.int64)
        self.img_hw = (HEIGHT, WIDTH)
        self._frames = None

    @classmethod
    def load(cls, seq_dir):
        frame_us = np.genfromtxt(os.path.join(seq_dir, TIMESTAMPS_FILE), dtype="int64").reshape(-1)
        tracks = np.load(os.path.join(seq_dir, TRACKS_FILE))
        return cls(os.path.basename(os.path.normpath(seq_dir)), frame_us, tracks, seq_dir)

    def frame(self, j):
        if j < 0:
            raise IndexError("negative frame index on a memory map would wrap around")
        if self._frames is None:
            self._frames = np.load(os.path.join(self.dir, FRAME_CACHE), mmap_mode="r")
            if self._frames.shape[1:] != (HEIGHT, WIDTH, 3) or len(self._frames) != len(self.frame_us):
                raise ValueError("{}: frame cache of shape {}, expected ({}, {}, {}, 3)".format(
                    self.name, self._frames.shape, len(self.frame_us), HEIGHT, WIDTH))
        return np.array(self._frames[j])

    def events(self, i):
        t0, t1 = event_window(self.frame_us, i)
        ev = preprocess_events(read_events(os.path.join(self.dir, EVENT_FILE), t0, t1))
        ev, n_out = test_crop(ev)
        return ev, n_out, t0, t1


def split_file(dagr_root, allow_era=False):
    """DAGr's src/dagr/data/dsec_split.yaml; for a count-only run before setup_env.sh has cloned DAGr, ERA-Flex's copy
    (data/dsec_utils/dsec_split.yaml lists the same 13 test sequences)."""
    paths = [os.path.join(dagr_root, "src", "dagr", "data", "dsec_split.yaml")]
    if allow_era:
        paths.append(os.path.join(os.environ.get("ERA_ROOT", "/root/ERA-Flex"), "data", "dsec_utils",
                                  "dsec_split.yaml"))
    for p in paths:
        if os.path.exists(p):
            return p
    raise SystemExit("[!] no dsec_split.yaml at {}: run hosts/dagr/setup_env.sh".format(" or ".join(paths)))


def split_sequences(path, data):
    """The 13 test sequences of a dsec_split.yaml below <data>/test, sorted by first image time as dsec-det's DSECDet
    sorts them."""
    import yaml
    with open(path, encoding="utf-8") as f:
        names = list(yaml.safe_load(f)["test"])
    dirs = []
    for n in names:
        d = os.path.join(data, "test", n)
        if not os.path.isdir(d):
            raise SystemExit("[!] DAGr test sequence {} is missing below {}/test".format(n, data))
        dirs.append(d)
    first = [int(np.genfromtxt(os.path.join(d, TIMESTAMPS_FILE), dtype="int64").reshape(-1)[0]) for d in dirs]
    return [d for _, d in sorted(zip(first, dirs))]


def git_head(repo):
    """Commit checked out in a clone (detached HEAD or a branch ref), or None."""
    try:
        with open(os.path.join(repo, ".git", "HEAD"), encoding="utf-8") as f:
            head = f.read().strip()
    except OSError:
        return None
    if not head.startswith("ref: "):
        return head
    ref = head[5:]
    try:
        with open(os.path.join(repo, ".git", ref), encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        pass
    try:
        with open(os.path.join(repo, ".git", "packed-refs"), encoding="utf-8") as f:
            for line in f:
                if line.strip().endswith(" " + ref):
                    return line.split()[0]
    except OSError:
        pass
    return None


def event_digest(seq_dirs):
    """SHA-256 over the sorted 'sequence sha256' lines of the event files, cached below $P11_ROOT/cache under a key of
    (name, size, mtime) so a changed file gives a new cache file (never overwritten)."""
    items = []
    for d in seq_dirs:
        p = os.path.join(d, EVENT_FILE)
        st = os.stat(p)
        items.append((os.path.basename(os.path.normpath(d)), p, int(st.st_size), int(st.st_mtime_ns)))
    items.sort()
    key = hashlib.sha256("\n".join("{} {} {}".format(n, s, m) for n, _, s, m in items).encode()).hexdigest()[:16]
    cache = os.path.join(P11_ROOT, "cache", "dagr_event_sha256_{}.json".format(key))
    if os.path.exists(cache):
        with open(cache, encoding="utf-8") as f:
            sums = json.load(f)["sha256"]
    else:
        sums = {}
        for n, p, _, _ in items:
            print("[dagr] SHA-256 of {} ...".format(p), flush=True)
            sums[n] = probecommon.sha256_file(p)
        try:
            guard.atomic_write_text(cache, json.dumps(dict(file=EVENT_FILE, sha256=sums, key=key,
                                                           created=time.strftime("%Y-%m-%d %H:%M:%S")), indent=1))
        except guard.GuardError:  # another process wrote the same cache meanwhile
            pass
    lines = "\n".join("{} {}".format(n, sums[n]) for n, _, _, _ in items)
    return hashlib.sha256(lines.encode()).hexdigest(), sums


# ----------------------------------------------------------------------------------------------- compatibility
# DAGr pins torch 1.11, and its code needs torch_geometric <= 2.3 (it pins no version); setup_env.sh installs torch 2.8
# and torch_geometric 2.6.1. An audit of both library versions along the inference path (2026-11-27) found three
# differences. Dagr applies one patch for each before the first forward; the DAGr clone stays at its pinned commit.
# 1. Crash: DAGr's components.Cartesian (an nn.Module) runs T.Cartesian.__call__(self, data). torch_geometric 2.4 moved
#    the body to forward(), and BaseTransform.__call__ = self.forward(copy.copy(data)) re-enters DAGr's forward
#    (RecursionError). Patch cartesian_pyg231: DAGr's forward with the 2.3.1 body inlined (same operations, in place).
# 2. Silent: torch_geometric 2.6 sums the messages of every spline convolution with scatter_add_ (CUDA atomics, float
#    sums in run-dependent order) unless torch's deterministic mode is on; 2.3.1 called torch_scatter.segment_csr
#    whenever the CSR pointer is given. Patch reduce_pyg231: the 2.3.1 Aggregation.reduce.
# 3. Silent: torch 1.11 ran float32 cuBLAS matmuls in TF32 on sm_80+ GPUs by default (cuDNN as well); torch 1.12 and
#    later run them in full float32. Patch tf32_torch111: torch 1.11's defaults (they reach the einsum and the linear
#    layers of every spline convolution).
# The other calls on the path read the same in both versions: message passing over SparseTensor, collation, pooling,
# the frame branch, head decoding, NMS, the EMA copy and checkpoint loading.
def cartesian_forward_pyg231(torch):
    """DAGr's components.Cartesian.forward with torch_geometric 2.3.1's Cartesian.__call__ inlined: edge attributes
    (pos[row] - pos[col]) / (2 max) + 0.5 written in place on data, which is returned; DAGr's zero-edge branch."""
    def forward(self, data):
        if data.edge_index.shape[1] > 0:
            (row, col), pos, pseudo = data.edge_index, data.pos, data.edge_attr
            cart = pos[row] - pos[col]
            cart = cart.view(-1, 1) if cart.dim() == 1 else cart
            if self.norm and cart.numel() > 0:
                max_value = cart.abs().max() if self.max is None else self.max
                cart = cart / (2 * max_value) + 0.5
            if pseudo is not None and self.cat:
                pseudo = pseudo.view(-1, 1) if pseudo.dim() == 1 else pseudo
                data.edge_attr = torch.cat([pseudo, cart.type_as(pseudo)], dim=-1)
            else:
                data.edge_attr = cart
            return data
        data.edge_attr = torch.zeros((0, 3), dtype=data.x.dtype, device=data.x.device)
        return data
    forward.p11_compat = "cartesian_pyg231"
    return forward


def reduce_pyg231(aggr_base):
    """torch_geometric 2.3.1's Aggregation.reduce: PyG's segment (torch_scatter.segment_csr for sums) whenever the CSR
    pointer is given, else scatter by index. The helpers are looked up in aggr_base at every call; the attribute
    segment_calls counts the segment reductions."""
    def p11_reduce(self, x, index=None, ptr=None, dim_size=None, dim=-2, reduce="sum"):
        if ptr is not None:
            p11_reduce.segment_calls += 1
            ptr = aggr_base.expand_left(ptr, dim, dims=x.dim())
            return aggr_base.segment(x, ptr, reduce=reduce)
        if index is None:
            raise RuntimeError("Aggregation.reduce needs index or ptr")
        return aggr_base.scatter(x, index, dim, dim_size, reduce)
    p11_reduce.p11_compat = "reduce_pyg231"
    p11_reduce.segment_calls = 0
    return p11_reduce


def apply_compat(torch, comp, aggr_base, pyg_typing, net=None, environ=None):
    """Check what the three patches rely on, then apply them (a second call changes nothing); returns the record for
    the manifest. comp: dagr.model.layers.components; aggr_base: torch_geometric.nn.aggr.base; pyg_typing:
    torch_geometric.typing; net: dagr.model.networks.net (its Cartesian must be the class that is patched)."""
    environ = os.environ if environ is None else environ
    lacking = ["torch_geometric.nn.aggr.base." + n for n in ("Aggregation", "expand_left", "segment", "scatter")
               if not hasattr(aggr_base, n)]
    if not hasattr(comp, "Cartesian"):
        lacking.append("dagr.model.layers.components.Cartesian")
    if lacking:
        raise SystemExit("[!] compatibility patches: {} missing".format(", ".join(lacking)))
    if net is not None and getattr(net, "Cartesian", comp.Cartesian) is not comp.Cartesian:
        raise SystemExit("[!] compatibility patches: dagr.model.networks.net holds another Cartesian class")
    for flag, lib in (("WITH_TORCH_SCATTER", "torch_scatter"), ("WITH_TORCH_SPARSE", "torch_sparse")):
        if not getattr(pyg_typing, flag, False):
            raise SystemExit("[!] torch_geometric cannot use {} ({} is False); DAGr's message passing needs it "
                             "(hosts/dagr/setup_env.sh)".format(lib, flag))
    if str(environ.get("NVIDIA_TF32_OVERRIDE", "")).strip() == "0":
        raise SystemExit("[!] NVIDIA_TF32_OVERRIDE=0 turns TF32 off below torch, against DAGr's torch 1.11 defaults: "
                         "unset it")
    if getattr(comp.Cartesian.forward, "p11_compat", None) != "cartesian_pyg231":
        comp.Cartesian.forward = cartesian_forward_pyg231(torch)
    if getattr(aggr_base.Aggregation.reduce, "p11_compat", None) != "reduce_pyg231":
        aggr_base.Aggregation.reduce = reduce_pyg231(aggr_base)
    torch.backends.cuda.matmul.allow_tf32 = True   # torch 1.11's default; = torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True         # the default of torch 1.11 and 2.8 alike
    return dict(compat=COMPAT, patches=["cartesian_pyg231", "reduce_pyg231", "tf32_torch111"],
                tf32=dict(matmul=bool(torch.backends.cuda.matmul.allow_tf32),
                          cudnn=bool(torch.backends.cudnn.allow_tf32)),
                env={k: environ.get(k) for k in TF32_ENV})


LUT_CHUNK_BYTES = 2 * 1024 ** 3  # message_lut_chunked: at most this many bytes of gathered edge weights at a time


def message_lut_chunked(torch, max_bytes=LUT_CHUNK_BYTES):
    """DAGr's MySplineConv.message_lut (spline_conv.py L39-47) with the per-edge weight gather done in chunks of edges:
    the same LUT indices, the same gather and the same einsum for every edge, so the messages are the same (the einsum
    of a chunk may pick another kernel, a float-rounding difference); without chunking when all edges fit in max_bytes.
    DAGr gathers an N x C_in x C_out tensor at once, which needed 41 GB for the 8 rows of one dense DSEC window."""
    def message_lut(self, x_j, edge_attr):
        m = self.attr_remapping_matrix
        dx_index = (edge_attr[:, 0] * m[0, 0] + m[0, -1] + 1e-3).long()
        dy_index = (edge_attr[:, 1] * m[1, 1] + m[1, -1] + 1e-3).long()
        n = int(dx_index.shape[0])
        cin, cout = int(self.lut_weights.shape[-2]), int(self.lut_weights.shape[-1])
        step = max(1, int(max_bytes) // max(1, cin * cout * self.lut_weights.element_size()))
        if n <= step:
            return torch.einsum("nio,ni->no", self.lut_weights[dx_index, dy_index], x_j)
        out = x_j.new_empty((n, cout))
        for a in range(0, n, step):
            b = min(n, a + step)
            out[a:b] = torch.einsum("nio,ni->no", self.lut_weights[dx_index[a:b], dy_index[a:b]], x_j[a:b])
        return out
    message_lut.p11_compat = "lut_chunked"
    return message_lut


# ---- determinism: every batch row computed exactly as in a forward of that row alone, in a fixed order
# The v5 trial gave different outputs for two rows with identical inputs (head 1.38, dense GNN maps 0.13). DAGr's
# Pooling.forward (pooling.py L51-97) clusters [x, y, t, batch] on a grid whose time axis has one cell (size 1, end
# 0.9999999): the last event of every window has t = 1.0 exactly (t = time_window + t - t_last over time_window),
# gets time index 1, and torch_cluster's linear index turns that into the next row's cell at the same x, y; the merged
# node's row is then whichever member consecutive_cluster's scatter_ race keeps. Positions and the mean-pooled features
# of pool4 are averaged with float atomics (order-dependent sums) before round_to_pixel and to_dense floor them;
# to_dense writes nodes that share a cell in an undefined order; and the 5-D grid_sample of the frame features reads
# the batch plane at 2 b / (B - 1) - 1, which is not exact for the inner rows and mixes a trace of the neighbours. In
# a batch of 8 different samples, as in DAGr's own evaluation, the same mechanisms couple neighbouring samples.
def grid_cluster_rowsafe(grid_cluster):
    """Pooling's grid_cluster with the batch coordinate doubled: an event at t = 1.0 lands in a slot private to its
    row (between this row's cells and the next row's), so every row gets the clusters, and the cluster order within
    the row, of a forward of that row alone (torch_cluster's index is sum_d floor((p_d - start_d) / size_d) times the
    product of the earlier dimensions' cell counts; the batch axis is the last one)."""
    def rowsafe(pos, size, start=None, end=None):
        pos = pos.clone()
        pos[:, -1] = pos[:, -1] * 2
        if end is not None:
            end = end.clone()
            end[-1] = end[-1] * 2 + 1
        return grid_cluster(pos, size, start, end)
    rowsafe.p11_compat = "grid_rowsafe"
    return rowsafe


def consecutive_cluster_fixed(torch):
    """DAGr's consecutive_cluster (pooling.py L12-16) with a fixed representative per cluster, its last member, in
    place of the scatter_ whose duplicate-index race keeps any member (Pooling gathers only batch with it)."""
    def consecutive_cluster(src):
        unique, inv, counts = torch.unique(src, sorted=True, return_inverse=True, return_counts=True)
        idx = torch.arange(inv.size(0), dtype=inv.dtype, device=inv.device)
        perm = torch.full((unique.size(0),), -1, dtype=inv.dtype, device=inv.device).scatter_reduce(
            0, inv, idx, reduce="amax", include_self=True)
        return unique, inv, perm, counts
    consecutive_cluster.p11_compat = "cluster_perm_fixed"
    return consecutive_cluster


def mean_fixed_order(torch):
    """torch_geometric 2.6.1's scatter mean (utils/_scatter.py L77-85: float zeros, the members added, a count of
    ones clamped at 1, the sum divided by the count; dim_size = largest index + 1 unless given) with the members of
    every index added one at a time in ascending input order: index_put_ with accumulate=True, which on CUDA always
    sorts the index stably and sums each index's rows serially, and on the CPU loops serially. That is one of the
    orders the reference's float atomics can produce, and identical rows give identical bits at any batch position."""
    def mean(src, index, dim_size=None):
        index = index.reshape(-1).long()
        size = (int(index.max()) + 1 if index.numel() else 0) if dim_size is None else int(dim_size)
        out = src.new_zeros((size,) + tuple(src.shape[1:]))
        count = src.new_zeros(size)
        if index.numel():
            out.index_put_((index,), src, accumulate=True)
            count.index_put_((index,), src.new_ones(index.numel()), accumulate=True)
        count = count.clamp(min=1)
        return out / count.view((-1,) + (1,) * (src.dim() - 1)).expand_as(out)
    return mean


def pool_pos_fixed(mean):
    """torch_geometric's pool_pos(cluster, pos) = scatter(pos, cluster, dim=0, reduce='mean') in a fixed order."""
    def pool_pos(cluster, pos):
        return mean(pos, cluster)
    pool_pos.p11_compat = "pool_mean_fixed_order"
    return pool_pos


def avg_pool_x_fixed(mean):
    """torch_geometric's _avg_pool_x(cluster, x, size=None) = scatter(x, cluster, dim=0, dim_size=size,
    reduce='mean') in a fixed order."""
    def _avg_pool_x(cluster, x, size=None):
        return mean(x, cluster, size)
    _avg_pool_x.p11_compat = "pool_mean_fixed_order"
    return _avg_pool_x


def to_dense_last_wins(torch):
    """DAGr's spline_conv.to_dense (L80-107) with one change: when nodes of a batch row share a dense cell, the node
    with the largest index is written (what index_put gives on the CPU) instead of whichever write the CUDA kernel
    happens to do last."""
    def to_dense(self, x, pos, pooling, batch=None, batch_size=None):
        if hasattr(self, "batch_size"):
            B = self.batch_size
        elif batch_size is not None:
            self.batch_size = batch_size
            B = batch_size
        elif batch is None:
            batch = torch.zeros(size=(len(x),), dtype=torch.long, device=x.device)
            B = 1
            self.batch_size = B
        else:
            B = batch.max().item() + 1
            self.batch_size = B
        if not hasattr(self, "dense"):
            W, H = (1 / pooling[:2] + 1e-3).long()
            C = x.shape[-1]
            self.dense = torch.zeros(size=(B, C, H, W), dtype=x.dtype, device=x.device)
        est_x, est_y = (pos[:, :2] / pooling[:2]).t().long()
        self.dense = self.dense.detach()
        self.dense.zero_()
        dense = self.dense[:B] if B < self.dense.shape[0] else self.dense
        b = batch.long()
        nb, hh, ww = int(dense.shape[0]), int(dense.shape[2]), int(dense.shape[3])
        flat = (b * hh + est_y) * ww + est_x
        idx = torch.arange(flat.numel(), dtype=torch.long, device=flat.device)
        last = torch.full((nb * hh * ww,), -1, dtype=torch.long, device=flat.device).scatter_reduce(
            0, flat, idx, reduce="amax", include_self=True)
        keep = last[flat] == idx
        dense[b[keep], :, est_y[keep], est_x[keep]] = x[keep]
        return dense
    to_dense.p11_compat = "to_dense_last_wins"
    return to_dense


def sample_rowwise(torch):
    """DAGr's net._sample_features (L204-221) without interpolation across batch rows: the bilinear sample of every
    node is taken from its own row's feature map (a 4-D grid_sample per row, align_corners=True), as in a forward of
    that row alone; the 5-D original reads the batch plane at 2 b / (B - 1) - 1, inexact for the inner rows."""
    def _sample_features(x, y, b, image_feat, width, height, batch_size, image_sample_mode):
        x = 2 * x / (width - 1) - 1
        y = 2 * y / (height - 1) - 1
        bi = b.long()
        out = image_feat.new_zeros((x.shape[0], image_feat.shape[1]))
        for r in torch.unique(bi).tolist():
            m = bi == r
            grid = torch.stack((x[m], y[m]), dim=-1).view(1, 1, -1, 2)
            s = torch.nn.functional.grid_sample(image_feat[int(r):int(r) + 1], grid, mode=image_sample_mode,
                                                align_corners=True)
            out[m] = s.view(image_feat.shape[1], -1).t()
        return out
    _sample_features.p11_compat = "sample_rowwise"
    return _sample_features


def apply_lut(torch, spline_mod):
    """Patch MySplineConv.message_lut with message_lut_chunked before cache_luts binds it (init_lut sets
    self.message = self.message_lut). Returns the patch name."""
    if getattr(spline_mod.MySplineConv.message_lut, "p11_compat", None) != "lut_chunked":
        spline_mod.MySplineConv.message_lut = message_lut_chunked(torch)
    return "lut_chunked"


def apply_det(torch, pooling_mod, spline_mod, net_mod):
    """Apply the determinism patches (a second call changes nothing); returns their names (DET_PATCHES). The names
    are module attributes that DAGr looks up at call time: pooling.grid_cluster, consecutive_cluster, pool_pos and
    _avg_pool_x (imported by name in pooling.py), spline_conv.to_dense (called by SplineConvToDense.to_dense) and
    net._sample_features (called by net.sample_features)."""
    lacking = [m + "." + n for m, mod, names in (
        ("pooling", pooling_mod, ("grid_cluster", "consecutive_cluster", "pool_pos", "_avg_pool_x")),
        ("spline_conv", spline_mod, ("to_dense",)), ("net", net_mod, ("_sample_features",)))
        for n in names if not hasattr(mod, n)]
    if lacking:
        raise SystemExit("[!] determinism patches: DAGr lacks {}".format(", ".join(lacking)))
    mean = mean_fixed_order(torch)
    todo = (("grid_rowsafe", pooling_mod, "grid_cluster", lambda old: grid_cluster_rowsafe(old)),
            ("cluster_perm_fixed", pooling_mod, "consecutive_cluster", lambda old: consecutive_cluster_fixed(torch)),
            ("pool_mean_fixed_order", pooling_mod, "pool_pos", lambda old: pool_pos_fixed(mean)),
            ("pool_mean_fixed_order", pooling_mod, "_avg_pool_x", lambda old: avg_pool_x_fixed(mean)),
            ("to_dense_last_wins", spline_mod, "to_dense", lambda old: to_dense_last_wins(torch)),
            ("sample_rowwise", net_mod, "_sample_features", lambda old: sample_rowwise(torch)))
    for name, mod, attr, make in todo:
        old = getattr(mod, attr)
        if getattr(old, "p11_compat", None) != name:
            setattr(mod, attr, make(old))
    # cuDNN keeps its TF32 math but drops engines flagged nondeterministic (benchmark stays off: one engine per shape)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    return list(DET_PATCHES)


def check_det(torch, pooling_mod, spline_mod, net_mod, grid_cluster):
    """Synthetic CPU test of the determinism patches with the real libraries, before the model is built (private
    generator): row-safe clusters give every row the clusters of that row alone, also with events at t = 1.0;
    consecutive_cluster keeps torch.unique's result and takes the last member; the fixed-order means equal the
    reference formula and give identical bits for identical segments at different offsets; to_dense writes the last
    node of a shared cell; the row-wise samples equal grid_sample on the row's own map and do not change with
    another row's map."""
    g = torch.Generator().manual_seed(1)
    n = 40
    one = torch.rand(n, 3, generator=g) * 0.98
    one[-3:, 2] = 1.0  # the last events of the window
    pos = torch.cat([torch.cat([one, torch.full((n, 1), float(r))], 1) for r in range(3)])
    size = torch.tensor([0.25, 0.25, 1.0, 1.0])
    start = torch.zeros(4)
    end = torch.tensor([0.9999999, 0.9999999, 0.9999999, 2.0])
    batched = pooling_mod.consecutive_cluster(pooling_mod.grid_cluster(pos, size, start, end))[1]
    alone = pooling_mod.consecutive_cluster(pooling_mod.grid_cluster(
        torch.cat([one, torch.zeros(n, 1)], 1), size, start, torch.tensor([0.9999999, 0.9999999, 0.9999999, 0.0])))[1]
    rows = [batched[r * n:(r + 1) * n] - batched[r * n:(r + 1) * n].min() for r in range(3)]
    raw = consecutive_cluster_fixed(torch)(grid_cluster(pos, size, start, end))[1]
    mixed = any(int(raw[r * n:(r + 1) * n].max()) >= int(raw[(r + 1) * n:(r + 2) * n].min()) for r in range(2))
    if not all(torch.equal(x, alone - alone.min()) for x in rows) or not mixed:
        raise SystemExit("[!] grid_rowsafe: rows do not get the clusters of the row alone (or the test does not show "
                         "the overflow into the next row without the patch)")
    src = torch.tensor([5, 3, 5, 9, 3, 3])
    u, inv, perm, cnt = pooling_mod.consecutive_cluster(src)
    if not (torch.equal(u, torch.tensor([3, 5, 9])) and torch.equal(perm, torch.tensor([5, 2, 3]))
            and torch.equal(cnt, torch.tensor([3, 2, 1])) and torch.equal(u[inv], src)):
        raise SystemExit("[!] cluster_perm_fixed: not torch.unique's clusters with the last member as representative")
    vals = torch.tensor([1e8, 1.0, -1e8, 3.0, 0.5], dtype=torch.float32)
    seg = torch.cat([vals, torch.tensor([7.0]), vals]).view(-1, 1)
    idx = torch.tensor([0] * 5 + [1] + [2] * 5)
    m = pooling_mod.pool_pos(idx, seg)
    ref = torch.stack([seg[idx == k].sum(0) / (idx == k).sum() for k in range(3)])
    ints = torch.arange(12, dtype=torch.float32).view(6, 2)
    m2 = pooling_mod._avg_pool_x(torch.tensor([0, 0, 2, 2, 2, 0]), ints, 4)
    want2 = torch.tensor([[(0 + 2 + 10) / 3, (1 + 3 + 11) / 3], [0.0, 0.0], [6.0, 7.0], [0.0, 0.0]])
    if not (torch.equal(m[0], m[2]) and torch.allclose(m, ref, atol=1.0) and torch.allclose(m2, want2)
            and tuple(m2.shape) == (4, 2)):
        raise SystemExit("[!] pool_mean_fixed_order: not the reference mean, or identical segments differ")
    holder = type("Holder", (), {})()
    xs = torch.arange(8, dtype=torch.float32).view(4, 2)
    pd = torch.tensor([[0.1, 0.1], [0.1, 0.1], [0.6, 0.1], [0.1, 0.6]])
    dense = spline_mod.to_dense(holder, xs, pd, torch.tensor([0.5, 0.5]), torch.tensor([0, 0, 0, 1]), batch_size=2)
    if not (torch.equal(dense[0, :, 0, 0], xs[1]) and torch.equal(dense[0, :, 0, 1], xs[2])
            and torch.equal(dense[1, :, 1, 0], xs[3]) and float(dense[1, :, 0, 0].abs().sum()) == 0.0):
        raise SystemExit("[!] to_dense_last_wins: a shared cell does not hold the last node")
    feat = torch.rand(3, 2, 5, 7, generator=g)
    px, py = torch.rand(9, generator=g) * 6, torch.rand(9, generator=g) * 4
    b = torch.tensor([0, 0, 1, 1, 1, 2, 2, 2, 2]).float()
    s1 = net_mod._sample_features(px, py, b, feat, 7, 5, 3, "bilinear")
    feat2 = feat.clone()
    feat2[0] += 1.0
    s2 = net_mod._sample_features(px, py, b, feat2, 7, 5, 3, "bilinear")
    own = torch.nn.functional.grid_sample(feat[1:2], torch.stack((2 * px[2:5] / 6 - 1, 2 * py[2:5] / 4 - 1), -1).view(
        1, 1, -1, 2), mode="bilinear", align_corners=True).view(2, -1).t()
    if not (torch.equal(s1[2:], s2[2:]) and torch.allclose(s1[2:5], own, atol=1e-6)):
        raise SystemExit("[!] sample_rowwise: a row's samples depend on another row or differ from its own map")
    if not (torch.backends.cudnn.deterministic and not torch.backends.cudnn.benchmark):
        raise SystemExit("[!] cudnn_deterministic: cuDNN is not in deterministic mode")


def check_compat(torch, T, comp, aggr_base, sum_aggr, Data):
    """Synthetic CPU test of the patches with the real libraries before the model is built (a private generator leaves
    the global random streams alone): DAGr's Cartesian edits in place and equals torch_geometric's own Cartesian bit
    for bit, its zero-edge branch is DAGr's, and a sum aggregation takes the segment path when given the CSR pointer
    and the scatter path otherwise, both with exact sums."""
    g = torch.Generator().manual_seed(0)
    pos = torch.rand(6, 3, generator=g)
    ei = torch.tensor([[0, 1, 2, 3, 4], [1, 2, 3, 4, 5]])
    m = comp.Cartesian(norm=True, cat=False, max_value=0.03125)
    d = Data(x=torch.zeros(6, 1), pos=pos, edge_index=ei)
    if m(d) is not d or tuple(d.edge_attr.shape) != (5, 3):
        raise SystemExit("[!] DAGr Cartesian patch: not an in-place edit of shape (5, 3)")
    ref = T.Cartesian(norm=True, cat=False, max_value=0.03125)(Data(pos=pos, edge_index=ei)).edge_attr
    if not torch.equal(d.edge_attr, ref):
        raise SystemExit("[!] DAGr Cartesian patch: differs from torch_geometric's Cartesian")
    e = Data(x=torch.zeros(2, 1), pos=pos[:2], edge_index=torch.zeros((2, 0), dtype=torch.long))
    if m(e) is not e or tuple(e.edge_attr.shape) != (0, 3):
        raise SystemExit("[!] DAGr Cartesian patch: zero-edge branch changed")
    x = torch.arange(12, dtype=torch.float32).view(6, 2)
    index = torch.tensor([0, 0, 1, 1, 1, 2])
    ptr = torch.tensor([0, 2, 5, 6])
    want = torch.tensor([[2.0, 4.0], [18.0, 21.0], [10.0, 11.0]])
    red = aggr_base.Aggregation.reduce
    n0 = getattr(red, "segment_calls", 0)
    agg = sum_aggr()
    if not torch.equal(agg(x, index, ptr=ptr, dim_size=3), want) or getattr(red, "segment_calls", 0) != n0 + 1:
        raise SystemExit("[!] sum aggregation patch: the CSR pointer did not give the segment path with exact sums")
    if not torch.equal(agg(x, index, dim_size=3), want) or getattr(red, "segment_calls", 0) != n0 + 1:
        raise SystemExit("[!] sum aggregation patch: the scatter path by index changed")


def row_summary(torch, out, K, name, limit=8):
    """Row 0 against row K - 1 in one module output. A graph object (a batch vector over its nodes): node and edge
    counts of the two rows, and the largest differences of x, pos and edge_attr when the counts agree (None when the
    shapes differ). A floating tensor with leading dimension K: the largest difference. Tuples and lists element by
    element (the first `limit`). Anything else gives nothing. Returns a list of records of plain numbers and strings."""
    recs = []

    def maxdiff(a, b):
        if tuple(a.shape) != tuple(b.shape):
            return None
        if a.numel() == 0:
            return 0.0
        return float((a.double() - b.double()).abs().max())

    def visit(o, label):
        if torch.is_tensor(o):
            if o.dim() >= 1 and o.shape[0] == K and o.is_floating_point():
                recs.append(dict(module=label, kind="dense", d=maxdiff(o[0], o[K - 1])))
            return
        if isinstance(o, (tuple, list)):
            for i, e in enumerate(list(o)[:limit]):
                visit(e, "{}[{}]".format(label, i))
            return
        b = getattr(o, "batch", None)
        if not (torch.is_tensor(b) and b.dim() == 1):
            return
        m0, m1 = b == 0, b == K - 1
        rec = dict(module=label, kind="graph", n0=int(m0.sum()), n1=int(m1.sum()))
        for key in ("x", "pos"):
            v = getattr(o, key, None)
            if torch.is_tensor(v) and v.dim() >= 1 and v.shape[0] == b.shape[0]:
                rec["d_" + key] = maxdiff(v[m0], v[m1]) if rec["n0"] == rec["n1"] else None
        ei = getattr(o, "edge_index", None)
        if torch.is_tensor(ei) and ei.dim() == 2 and ei.shape[0] == 2:
            sb = b[ei[0]]
            e0, e1 = sb == 0, sb == K - 1
            rec["e0"], rec["e1"] = int(e0.sum()), int(e1.sum())
            ea = getattr(o, "edge_attr", None)
            if torch.is_tensor(ea) and ea.dim() >= 1 and ea.shape[0] == ei.shape[1]:
                rec["d_edge_attr"] = maxdiff(ea[e0], ea[e1]) if rec["e0"] == rec["e1"] else None
        recs.append(rec)

    visit(out, name)
    return recs


def diverges(rec, tol=0.0):
    """True when a row_summary record shows rows 0 and K - 1 apart: different node or edge counts, shapes that differ,
    or a difference above tol."""
    if rec.get("kind") == "graph":
        if rec["n0"] != rec["n1"] or rec.get("e0") != rec.get("e1"):
            return True
        return any(k in rec and (rec[k] is None or rec[k] > tol) for k in ("d_x", "d_pos", "d_edge_attr"))
    if rec.get("kind") == "dense":
        return rec["d"] is None or rec["d"] > tol
    return False


# ----------------------------------------------------------------------------------------------- model
def format_data(data):
    """DAGr's utils/buffers.format_data: normalizer (width, height, time_window) of the first graph, image / 255,
    t appended to pos as a third column, x as float, pos divided by the normalizer."""
    import torch
    normalizer = torch.stack([data.width[0], data.height[0], data.time_window[0]], dim=-1)
    if hasattr(data, "image"):
        data.image = data.image.float() / 255.0
    data.pos = torch.cat([data.pos, data.t.view((-1, 1))], dim=-1)
    data.t = None
    data.x = data.x.float()
    data.pos = data.pos / normalizer
    return data


class Dagr:
    """DAGr-S built and loaded as scripts/run_test.py does, with hooks on the head and the dense GNN maps."""

    def __init__(self, args, K, outdir):
        import torch
        import torchvision
        import torch_geometric
        import torch_geometric.nn.aggr.base as aggr_base
        import torch_geometric.transforms as T
        import torch_geometric.typing as pyg_typing
        from torch_geometric.data import Data
        from torch_geometric.nn.aggr import SumAggregation
        from dagr.utils.args import FLAGS
        import torch_cluster
        import torch_scatter
        import dagr.model.layers.components as dagr_components
        import dagr.model.layers.pooling as dagr_pooling
        import dagr.model.layers.spline_conv as dagr_spline
        import dagr.model.networks.net as dagr_net
        from dagr.model.networks.dagr import DAGR
        from dagr.model.networks.ema import ModelEMA

        # torch_geometric 2.6.1 and torch 2.8 patches (section compatibility), tested on synthetic CPU data before use
        self.compat = apply_compat(torch, dagr_components, aggr_base, pyg_typing, net=dagr_net)
        check_compat(torch, T, dagr_components, aggr_base, SumAggregation, Data)
        self.compat["patches"].append(apply_lut(torch, dagr_spline))
        if getattr(args, "no_det", False):
            self.compat["compat"] = COMPAT_NODET
        else:
            self.compat["patches"] += apply_det(torch, dagr_pooling, dagr_spline, dagr_net)
            check_det(torch, dagr_pooling, dagr_spline, dagr_net, torch_cluster.grid_cluster)
            self.compat["compat"] = COMPAT
        self.compat["alloc_conf"] = os.environ.get("PYTORCH_CUDA_ALLOC_CONF")
        self.compat["lut_chunk_bytes"] = LUT_CHUNK_BYTES
        self.compat["versions"] = dict(
            torch=torch.__version__, cuda=torch.version.cuda, torchvision=torchvision.__version__,
            torch_geometric=torch_geometric.__version__,
            torch_scatter=getattr(sys.modules.get("torch_scatter"), "__version__", None),
            torch_sparse=getattr(sys.modules.get("torch_sparse"), "__version__", None),
            torch_cluster=getattr(sys.modules.get("torch_cluster"), "__version__", None))
        self.reduce_fn = aggr_base.Aggregation.reduce
        self.segment_calls_last = -1
        torch_geometric.seed_everything(RUN_TEST_SEED)
        torch.manual_seed(RUN_TEST_SEED)
        np.random.seed(RUN_TEST_SEED)
        random.seed(RUN_TEST_SEED)
        # DAGr's flags as README's test command gives them (--use_image is a store_true flag: the yaml cannot set it)
        argv = ["run_test.py", "--config", args.config, "--use_image", "--img_net", args.img_net,
                "--checkpoint", args.ckpt, "--batch_size", str(K), "--dataset_directory", args.data,
                "--output_directory", outdir]
        saved = sys.argv
        try:
            sys.argv = argv
            fl = FLAGS()
        finally:
            sys.argv = saved
        if int(fl.batch_size) != K or str(fl.img_net) != args.img_net or not fl.use_image:
            raise SystemExit("[!] DAGr flags: batch_size {}, img_net {}, use_image {}".format(
                fl.batch_size, fl.img_net, fl.use_image))
        # net.py builds the frame backbone by name with pretrained=True; the checkpoint overwrites every weight, so a
        # constructor without the ImageNet download takes its place (torchvision >= 0.13 also renamed the keyword)
        ctor = getattr(torchvision.models, args.img_net)
        setattr(dagr_net, args.img_net, lambda *a, **k: ctor(weights=None))
        self.torch = torch
        self.K = K
        model = DAGR(fl, height=HEIGHT, width=WIDTH).cuda()
        ema = ModelEMA(model)
        ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        ema.ema.load_state_dict(ck["ema"])
        ema.ema.cache_luts(radius=fl.radius, height=HEIGHT, width=WIDTH)
        self.net = ema.ema
        self.net.eval()
        self.flags = {k: (str(v) if not isinstance(v, (int, float, bool, str, type(None))) else v)
                      for k, v in sorted(vars(fl).items())}
        conf, nms = float(self.net.conf_threshold), float(self.net.nms_threshold)
        if abs(conf - HOST_CONF) > 1e-12 or abs(nms - HOST_NMS) > 1e-12:
            raise SystemExit("[!] DAGr thresholds {} and {}; the registered host rule is {} and {}".format(
                conf, nms, HOST_CONF, HOST_NMS))
        self.store = {}
        head = self.net.head

        def keep(key):
            def hook(mod, inp, out):
                o = out[0] if isinstance(out, (tuple, list)) else out
                # clone: postprocess_network_output edits the head output in place, and the dense GNN maps are views
                # of a buffer that the frame branch adds to in place and the next call overwrites
                self.store[key] = o.detach().float().clone()
            return hook
        head.register_forward_hook(keep("head"))
        head.cls_pred1.register_forward_hook(keep(("gnn", 0)))
        if int(getattr(head, "num_scales", 1)) > 1:
            head.cls_pred2.register_forward_hook(keep(("gnn", 1)))
        self.checked_shapes = False

    def event_data(self, ev, t0, t1, sync_np):
        """DAGr's to_data of one decision time (its image is replaced by the variant frames of every forward). to_data
        leaves y and p as numpy arrays, which collate to Python lists that DAGr never reads; they are deleted (None
        deletes a key), because a one-event window gives K edges, and torch_geometric's ToSparseTensor (2.3.1 alike)
        then takes a list of length K for an edge attribute and fails to permute it. No sequence name is attached."""
        from dagr.data.utils import to_data
        image = self.torch.from_numpy(np.ascontiguousarray(sync_np)).permute(2, 0, 1).unsqueeze(0)
        data = to_data(x=ev["x"], y=ev["y"], t=ev["t"], p=ev["p"], t0=t0, t1=t1, width=WIDTH, height=HEIGHT,
                       time_window=TIME_WINDOW, image=image)
        data.y = None
        data.p = None
        return data

    def forward(self, data, frames):
        """K frames (HWC uint8) with the same events: decoded head (K, 175, 7), dense GNN maps {level: (K, C, H, W)},
        and DAGr's detections per row ({"boxes" xyxy, "scores", "labels"} as numpy)."""
        torch = self.torch
        from torch_geometric.data import Batch
        if len(frames) != self.K:
            raise ValueError("every forward carries exactly {} rows".format(self.K))
        batch = Batch.from_data_list([data] * self.K)
        batch.image = torch.from_numpy(np.stack([np.ascontiguousarray(f.transpose(2, 0, 1)) for f in frames]))
        batch = format_data(batch.to("cuda"))
        self.store.clear()
        n0 = self.reduce_fn.segment_calls
        with torch.no_grad():
            ret = self.net(batch, reset=True, return_targets=False)
        self.segment_calls_last = self.reduce_fn.segment_calls - n0  # segment sums of this forward (patch 2 in use)
        dets = ret  # DAGR.forward returns [detections] (one dict per row), targets appended only when requested
        if isinstance(dets, (list, tuple)) and dets and isinstance(dets[0], (list, tuple)):
            dets = dets[0]
        if len(dets) != self.K:
            raise SystemExit("[!] DAGr returned {} detection sets for {} rows".format(len(dets), self.K))
        head = self.store["head"].cpu().numpy()
        gnn = {lv: self.store[("gnn", lv)].cpu().numpy() for lv in (0, 1) if ("gnn", lv) in self.store}
        if not self.checked_shapes:
            want = [(self.K, h, w) for h, w in GRID_HW[:len(gnn)]]
            got = [(g.shape[0], g.shape[2], g.shape[3]) for _, g in sorted(gnn.items())]
            if head.shape[:2] != (self.K, N_ANCHORS) or got != want:
                raise SystemExit("[!] DAGr outputs head {} and GNN maps {}; the readout expects ({}, {}, 7) and "
                                 "{}".format(head.shape, got, self.K, N_ANCHORS, want))
            self.checked_shapes = True
        out = []
        for d in dets:
            out.append({k: d[k].detach().float().cpu().numpy() if k != "labels" else d[k].detach().cpu().numpy()
                        for k in ("boxes", "scores", "labels")})
        return head, gnn, out

    def diagnose_rows(self, data, frame):
        """Diagnostic: one forward with all K rows identical (the synchronous frame), with a hook on every module that
        compares row 0 with row K - 1 (row_summary) in forward order, then the same forward again. Returns a JSON-safe
        record: the first module where the rows part (first_apart: at all; first_apart_big: by more than 1e-4), every
        record that shows a difference (at most 80), and the row and repeat differences of the head and the GNN maps."""
        K, recs, handles = self.K, [], []

        def make(name):
            def hook(mod, inp, out):
                try:
                    recs.extend(row_summary(self.torch, out, K, name))
                except Exception as e:  # noqa: BLE001  a diagnostic never stops the probe
                    recs.append(dict(module=name, kind="error", error=repr(e)[:200]))
            return hook
        for name, mod in self.net.named_modules():
            if name:
                handles.append(mod.register_forward_hook(make(name)))
        try:
            h1, g1, _ = self.forward(data, [frame] * K)
        finally:
            for h in handles:
                h.remove()
        h2, g2, _ = self.forward(data, [frame] * K)
        apart = [r for r in recs if diverges(r)]
        big = [r for r in apart if diverges(r, 1e-4)]
        return dict(
            hooks=len(handles), records=len(recs), records_apart=len(apart),
            first_apart=apart[0] if apart else None, first_apart_big=big[0] if big else None,
            apart=apart[:80], errors=[r for r in recs if r.get("kind") == "error"][:10],
            head_row_maxdiff=[float(np.abs(h1[r] - h1[0]).max()) for r in range(K)],
            gnn_row_maxdiff=[max([float(np.abs(g[r] - g[0]).max()) for g in g1.values()] or [float("nan")])
                             for r in range(K)],
            head_repeat_maxdiff=float(np.abs(h2 - h1).max()),
            gnn_repeat_maxdiff=max([float(np.abs(g2[lv] - g1[lv]).max()) for lv in g1] or [float("nan")]))


# ----------------------------------------------------------------------------------------------- one recording
def build_labels(rec, ks, stride):
    """Label arrays, track index and decision times {image i: label index} of a recording; the counts of DAGr pairs."""
    lab = schema.make_labels(rec.label_us, rec.boxes, rec.cls, rec.tracks, frame_us=rec.frame_us)
    lab["frame_idx"] = np.asarray(rec.lab_frames, dtype=np.int32)
    lab["eval"] = np.concatenate(rec.evalf).astype(np.int8) if rec.evalf else np.zeros(0, np.int8)
    tindex = plan.TrackIndex(lab["t_idx"], lab["track"], lab["box"])
    pos = {f: li for li, f in enumerate(rec.lab_frames)}
    pairs, skipped = decision_pairs(rec.pairs, max(ks), stride)
    dec = {i: pos[i] for _, i in pairs}
    lab["decision"] = np.zeros(len(rec.label_us), np.int8)
    lab["decision"][list(dec.values())] = 1
    return lab, tindex, dec, dict(pairs=int(len(rec.pairs)), pairs_skipped_kmax=skipped)


def probe_recording(model, rec, args, cfg_plan, run):
    """Count-only (model None) or probe one recording; returns (writer, labels, logs)."""
    ks = list(cfg_plan["ks"])
    K = int(args.batch_k)
    lab, tindex, dec, counts = build_labels(rec, ks, args.stride)
    meta = dict(img_hw=[HEIGHT, WIDTH], plan_hw=[HEIGHT, WIDTH], frame_interval_us=int(plan.frame_interval_us(
        rec.frame_us)), class_names=list(CLASS_NAMES), strides=list(STRIDES), grid_hw=[list(g) for g in GRID_HW],
        num_levels=2, host="dagr", dataset="dsec_dagr", ckpt=args.ckpt, mode="stateless", fill="edge",
        track_source="given", image_scale=1, protocol_k=1, reference="lag1", pairing=PAIRING,
        decision_count=len(dec), stride=args.stride, ks=ks, plan=cfg_plan, stored_arms=run["stored_arms"],
        dropout=None, blank_frame=None, host_post=run["host_post"], count_only=bool(args.count_only),
        gt_filter=dict(min_side=GT_MIN_SIDE, min_diag=GT_MIN_DIAG, strict=True, grid=[WIDTH, HEIGHT]),
        frame_cache=FRAME_CACHE, event_file=EVENT_FILE, batch_k=K, **counts)
    w = schema.ShardWriter(args.cell, rec.name, num_classes=len(CLASS_NAMES), num_levels=2, meta=meta)
    logs = dict(variants=0, forwards=0, rows=0, dropped=0, no_track=0, no_now=0, small_disp=0, border=0,
                no_readable=0, paste_none=0, no_events=0, events_cropped=0, padding_rows=0)

    def plan_at(i, li):
        rows = np.nonzero((lab["t_idx"] == li) & (lab["eval"] == 1))[0]
        variants, vlog = plan.build_variants(rec.name, li, i, rec.label_us, rec.frame_us, lab["row"][rows],
                                             lab["box"][rows], lab["track"][rows], tindex, rec.img_hw, cfg_plan)
        for k_, v_ in vlog.items():
            logs[k_] = logs.get(k_, 0) + v_
        return {int(lab["row"][g]): int(g) for g in rows}, variants

    if model is None:
        for i, li in sorted(dec.items()):
            plan_at(i, li)
        return w, lab, logs

    checked = False
    for i, li in sorted(dec.items()):
        rowpos, variants = plan_at(i, li)
        sync_np = rec.frame(i)
        built = []
        for v in variants:
            if not v["rows"] and not args.dets:
                continue  # nothing to read and nothing to store
            img, applied = make_frame(v, sync_np, rec.frame)
            if img is None:
                logs["paste_none"] += 1
                probecommon.log_add(logs, "paste_none", v["arm"], v["k"])
                continue
            fidx = v["frame_index"] if v["arm"] == "lag" else i
            built.append((v, img, applied, fidx))
        if not built:
            continue
        if built[0][0]["arm"] != "sync":  # every variant reads the rows of the synchronous one or a subset
            raise RuntimeError("{} t_idx {}: row 0 is {}, not sync".format(rec.name, li, built[0][0]["arm"]))
        ev, n_out, t0, t1 = rec.events(i)
        logs["events_cropped"] += n_out
        if len(ev["t"]) == 0:
            logs["no_events"] += 1
            continue
        data = model.event_data(ev, t0, t1, sync_np)
        if getattr(args, "diag", False) and not checked:
            # once per recording: K identical rows compared module by module (diag_rows_<recording>.json)
            dg = model.diagnose_rows(data, sync_np)
            logs["forwards"] += 2
            first = dg["first_apart_big"] or dg["first_apart"]
            logs["diag_first_apart"] = first["module"] if first else ""
            logs["diag_head_row_maxdiff"] = max(dg["head_row_maxdiff"])
            logs["diag_head_repeat_maxdiff"] = dg["head_repeat_maxdiff"]
            try:
                guard.atomic_write_text(os.path.join(args.out, args.cell, "diag_rows_{}.json".format(rec.name)),
                                        json.dumps(dict(recording=rec.name, t_idx=int(li), **dg), indent=1,
                                                   default=str))
            except guard.GuardError as e:
                print("[dagr] note: diagnostic not written ({})".format(e), flush=True)
        for b0 in range(0, len(built), K):
            chunk = built[b0:b0 + K]
            rows_k, n = pad_rows([x[1] for x in chunk], sync_np, K)
            head, gnn, dets = model.forward(data, rows_k)
            logs["forwards"] += 1
            logs["padding_rows"] += K - n
            if not checked:
                checked = True
                # segment sums in the first forward: above 0 when the CSR path of patch 2 runs in the model
                logs["check_segment_calls"] = int(getattr(model, "segment_calls_last", -1))
                # identical inputs must give identical outputs: the synchronous frame in row 0 and in row K - 1
                # (padding, or an extra forward when the chunk is full), the same rows forwarded again, and the rows
                # in reverse order (each row then sits in another batch position)
                if n < K:
                    h2, g2 = head, gnn
                else:
                    h2, g2, _ = model.forward(data, rows_k[:K - 1] + [sync_np])
                    logs["forwards"] += 1
                logs["check_head_rows_maxdiff"] = float(np.abs(h2[0] - h2[K - 1]).max())
                logs["check_gnn_rows_maxdiff"] = max(
                    [float(np.abs(g[0] - g[K - 1]).max()) for g in g2.values()] or [float("nan")])
                h3, g3, _ = model.forward(data, rows_k)
                h4, g4, _ = model.forward(data, rows_k[::-1])
                logs["forwards"] += 2
                logs["check_head_repeat_maxdiff"] = float(np.abs(h3 - head).max())
                logs["check_gnn_repeat_maxdiff"] = max(
                    [float(np.abs(g3[lv] - gnn[lv]).max()) for lv in gnn] or [float("nan")])
                logs["check_head_reverse_maxdiff"] = float(np.abs(h4[::-1] - head).max())
                logs["check_gnn_reverse_maxdiff"] = max(
                    [float(np.abs(g4[lv][::-1] - gnn[lv]).max()) for lv in gnn] or [float("nan")])
            for vi, (v, _, applied, fidx) in enumerate(chunk):
                logs["variants"] += 1
                k = int(v["k"])
                probecommon.log_add(logs, "run", v["arm"], k)
                for r in v["rows"]:
                    lr = rowpos[r]
                    cells, prim = candidate(lab["box"][lr])
                    box, obj, cls = readout(head, vi, cells)
                    w.add(cls[prim], box_all=box, obj_all=obj, cls_all=cls,
                          t_idx=li, t_us=int(rec.frame_us[i]), obj=int(lab["row"][lr]), arm=schema.ARMS[v["arm"]],
                          k=k, frame_us=int(rec.frame_us[fidx]), ref_us=int(rec.frame_us[i - k]) if k > 0 else -1,
                          shift=applied, cand=int(cells[prim][3]), cand_level=int(prim), box=box[prim],
                          objness=float(obj[prim]), gR=float("nan"), ev_support=ev_support(gnn, vi, cells, prim))
                    logs["rows"] += 1
                if args.dets and v["arm"] in schema.BASE_ARMS:
                    d = dets[vi]
                    w.add_dets(li, d["boxes"].reshape(-1, 4), d["scores"].reshape(-1),
                               d["labels"].reshape(-1).astype(np.int64), arm=v["arm"], k=k)
    return w, lab, logs


# ----------------------------------------------------------------------------------------------- main
def run_settings(args):
    """Permitted arms, lags, base passes and the checks of the arguments that need no model."""
    arms = probecommon.check_arms(args.arms.split(","), "dagr", None)
    ks = tuple(int(k) for k in args.ks.split(",") if k)
    control_ks = tuple(int(k) for k in args.control_ks.split(",") if k)
    if not ks or max(ks) > 3 or min(ks) < 1:
        sys.exit("[!] --ks {}: DSEC lags are 1 to 3 frames".format(args.ks))
    if control_ks and max(control_ks) > max(ks):
        sys.exit("[!] --control-ks {} beyond the largest lag {}".format(args.control_ks, max(ks)))
    if int(args.batch_k) < 1:
        sys.exit("[!] --batch-k must be at least 1")
    passes = schema.canonical_passes(arms, ks, "stateless")
    if args.max_variants < len(passes):
        sys.exit("[!] --max-variants {} is below the {} base passes of this cell".format(args.max_variants,
                                                                                         len(passes)))
    return arms, ks, control_ks, passes


def main(argv=None):
    args = parse(argv)
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(args.gpu))
    # torch reads this at its first CUDA allocation (torch is imported later, in Dagr): the v5 probe failed with 31 GB
    # reserved but fragmented next to a 41 GB request
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    part_i, part_n = (int(x) for x in args.part.split("/"))
    arms, ks, control_ks, passes = run_settings(args)
    args.config = args.config or os.path.join(args.dagr_root, "config", "dagr-s-dsec.yaml")
    cfg_plan = dict(plan.DEFAULT, ks=ks, arms=arms, control_ks=control_ks, max_variants=int(args.max_variants),
                    quant_px=1.0, min_box_px=GT_MIN_SIDE)
    run = dict(stored_arms=[[schema.arm_code(a), int(k)] for a, k in passes] if args.dets else [],
               host_post=dict(conf=HOST_CONF, nms=HOST_NMS, cmp=">=", score="obj*cls_max", mask="obj*cls_max^2",
                              nms_kind="class-wise (coordinate offset)", stored_score="obj*cls_max"))
    split = split_file(args.dagr_root, allow_era=bool(args.count_only))
    seq_dirs = split_sequences(split, args.data)
    head = git_head(args.dagr_root)
    if not args.count_only and head != PINNED["dagr"]:
        sys.exit("[!] {} is at commit {}, not the pinned {}: run setup_env.sh".format(args.dagr_root, head,
                                                                                      PINNED["dagr"]))
    outdir = guard.makedirs(os.path.join(args.out, args.cell))
    have_ckpt = os.path.exists(args.ckpt)
    if not have_ckpt and not args.count_only:
        sys.exit("[!] no checkpoint at {}: setup_env.sh downloads it".format(args.ckpt))
    ckpt_bytes = os.path.getsize(args.ckpt) if have_ckpt else None
    ckpt_sha = probecommon.sha256_file(args.ckpt) if have_ckpt else None
    marker = os.path.join(P11_ROOT, "envs", "dagr", "P11_DAGR_ENV")
    env_sha = probecommon.sha256_file(marker) if os.path.exists(marker) else None
    cfg_sha = probecommon.sha256_file(args.config) if os.path.exists(args.config) else None
    ev_digest, ev_sums = (None, None) if args.count_only else event_digest(seq_dirs)
    with open(__file__, "rb") as f:
        code_hash = hashlib.sha256(f.read()).hexdigest()
    # one design per cell: everything that changes rows or detections (not recs, part, gpu, max_recs)
    signature = probecommon.json_signature(
        host="dagr", dataset="dsec_dagr", ckpt=os.path.realpath(args.ckpt), ckpt_bytes=ckpt_bytes,
        ckpt_sha256=ckpt_sha, data=os.path.realpath(args.data), config=os.path.basename(args.config),
        config_sha256=cfg_sha, img_net=args.img_net, dagr_commit=head, host_post=run["host_post"],
        gt_filter=[GT_MIN_SIDE, GT_MIN_DIAG, "strict"], frame_cache=FRAME_CACHE, event_file=EVENT_FILE,
        event_digest=ev_digest, batch_k=int(args.batch_k), plan=cfg_plan, stored_arms=run["stored_arms"],
        mode="stateless", stride=args.stride, dets=bool(args.dets), count_only=bool(args.count_only),
        env_marker_sha256=env_sha, precision="fp32 tensors; TF32 cuBLAS matmuls and cuDNN convolutions (torch 1.11 "
        "defaults)", compat=COMPAT_NODET if getattr(args, "no_det", False) else COMPAT, anchors=False,
        split=split.replace("\\", "/").split("/")[-4:])
    probecommon.check_cell(outdir, signature, "dagr")
    model = None
    if not args.count_only:
        model = Dagr(args, int(args.batch_k), outdir)
    manifest = dict(args=vars(args), adapter_sha256=code_hash, plan=cfg_plan, ckpt_size=ckpt_bytes,
                    ckpt_sha256=ckpt_sha, event_sha256=ev_sums, dagr_commit=head, pinned=PINNED,
                    flags=None if model is None else model.flags, reference="lag1", pairing=PAIRING,
                    torch=None if model is None else model.torch.__version__,
                    compat=None if model is None else model.compat, started=time.strftime("%Y-%m-%d %H:%M:%S"),
                    host="dagr", signature=signature)
    guard.atomic_write_text(
        os.path.join(outdir, "manifest_{}_p{}_{}.json".format(time.strftime("%Y%m%d_%H%M%S"), part_i, os.getpid())),
        json.dumps(manifest, indent=1, default=str))
    want = None if args.recs == "all" else set(args.recs.split(","))
    done = 0
    for n, d in enumerate(seq_dirs):
        name = os.path.basename(os.path.normpath(d))
        if want is not None and name not in want:
            continue
        if n % part_n != part_i:
            continue
        if args.max_recs and done >= args.max_recs:
            break
        path = os.path.join(outdir, name + ".npz")
        if os.path.exists(path):
            print("[dagr] {}: shard exists, skipped".format(name), flush=True)
            done += 1
            continue
        t0 = time.time()
        rec = DagrRecording.load(d)
        w, lab, logs = probe_recording(model, rec, args, cfg_plan, run)
        w.meta["log"] = logs
        w.meta["seconds"] = round(time.time() - t0, 1)
        guard.atomic_save_npz(path, **w.arrays(lab))
        done += 1
        print("[dagr] {}: {} rows, {} decisions, {:.0f} s, log {}".format(
            name, len(w), w.meta["decision_count"], time.time() - t0, json.dumps(logs)), flush=True)
    print("[dagr] finished {} part {}: {} recordings".format(args.cell, args.part, done), flush=True)


if __name__ == "__main__":
    main()
