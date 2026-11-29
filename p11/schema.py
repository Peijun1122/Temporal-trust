"""Shard format shared by all host adapters and the analysis (p11.v2; readers accept p11.v1 shards).

One shard per (cell, recording): ``<P11_ROOT>/dumps/<cell>/<recording>.npz``. A cell is one detector-weights-dataset
combination, like ``era_pku_s0`` or ``faod_pku_ts``. Each row of a shard is one ground-truth object at one decision
time under one arm (frame variant). All coordinates are pixels of the cell's evaluation grid (``meta['img_hw']``),
boxes are x1, y1, x2, y2 for ground truth and cx, cy, w, h for predictions.

Labels of the recording are stored in the same shard (``lab_*`` arrays) so that the analysis can associate objects
over time without reading the dataset again. Base passes (sync, lag, withheld, events_withheld) can also store their
post-NMS detections (``det_*``) and, on cells with an in-distribution withheld path, the anchors that the host's own
post-processing can turn into a detection in some pass or in any stitched or logit-mixed output (``anc_*``).
"""
import json

import numpy as np

SCHEMA_VERSION = "p11.v2"

ARMS = {
    "sync": 0,        # synchronous frame (frame time == decision time, or the host's reference frame)
    "lag": 1,         # frame captured k frame intervals earlier
    "shift": 2,       # synchronous frame translated toward each object's earlier position by its displacement
    "withheld": 3,    # frame withheld through the detector's trained frame-absent path
    "shift_rand": 4,  # control: synchronous frame translated in a random direction, same magnitude
    "paste_disp": 5,  # control: fresh object crop pasted at the old box (displacement only)
    "paste_app": 6,   # control: stale object crop pasted into the current box (appearance only)
    "shift_cross": 7, # control: translation perpendicular to the motion, same magnitude
    "shift_away": 8,  # control: translation away from the old position, same magnitude
    "events_withheld": 9,  # synchronous frame with an all-zero event tensor at the decision step (dropout sidecar)
}
ARM_NAMES = {v: k for k, v in ARMS.items()}

# whole-frame passes: their post-NMS detections are stored with --dets and they feed the anchor dump
BASE_ARMS = ("sync", "lag", "withheld", "events_withheld")
TRANSLATION_ARMS = ("shift", "shift_rand", "shift_cross", "shift_away")
PASTE_ARMS = ("paste_disp", "paste_app")
CONTROL_ARMS = ("shift_rand", "shift_cross", "shift_away", "paste_disp", "paste_app")
# order in which p11.plan.build_variants keeps variants under the cap (stable within an arm)
VARIANT_PRIORITY = {"sync": 0, "withheld": 1, "events_withheld": 2, "lag": 3, "shift": 4, "shift_rand": 5,
                    "shift_cross": 6, "shift_away": 7, "paste_disp": 8, "paste_app": 9}

ROW_FIELDS = {
    # name: (dtype, trailing shape)
    "t_idx": (np.int32, ()),        # index into the recording's label times (decision time)
    "t_us": (np.int64, ()),         # decision time in microseconds
    "obj": (np.int32, ()),          # row of the object among the labels at t_idx (see lab_*)
    "arm": (np.int8, ()),
    "k": (np.int8, ()),             # lag in frame intervals that defines the arm (0 for sync)
    "frame_us": (np.int64, ()),     # timestamp of the frame actually fed (-1 if withheld)
    "ref_us": (np.int64, ()),       # timestamp of the frame k intervals before t (defines the displacement; -1 if k=0)
    "shift": (np.float32, (2,)),    # (dx, dy) applied to the frame, evaluation-grid pixels
    "cand": (np.int32, ()),         # flat index of the prediction-blind candidate (host-specific meaning)
    "cand_level": (np.int8, ()),    # pyramid level of the primary candidate (-1 if not applicable)
    "box": (np.float32, (4,)),      # predicted cx, cy, w, h at the primary candidate
    "objness": (np.float32, ()),    # objectness at the primary candidate (nan if the head has none)
    "gR": (np.float32, ()),         # frame weight of a fusion router at the candidate (nan if not available)
}
# optional row fields: (dtype, trailing shape, default when a row does not set it)
OPTIONAL_ROW_FIELDS = {
    "ev_support": (np.int8, (), -1),  # 1 the candidate cell has event support, 0 frame only, -1 not applicable
}


def arm_code(arm):
    """Integer code of an arm given by name or by code. KeyError for an unknown name, ValueError for an unknown code."""
    if isinstance(arm, str):
        if arm not in ARMS:
            raise KeyError("unknown arm {!r}; known arms {}".format(arm, sorted(ARMS)))
        return int(ARMS[arm])
    if isinstance(arm, (bool, np.bool_)):
        raise ValueError("unknown arm code {!r}".format(arm))
    try:
        code = int(arm)
    except (TypeError, ValueError):
        raise ValueError("unknown arm code {!r}".format(arm))
    if code != arm or code not in ARM_NAMES:
        raise ValueError("unknown arm code {!r}; known codes {}".format(arm, sorted(ARM_NAMES)))
    return code


def canonical_passes(arms, ks, mode="step"):
    """Base passes of a cell in canonical order: [(arm_name, k)] (contract section 2.3).

    step and stateless: sync, lag k (ascending), withheld (k = 0), events_withheld (k = 0);
    persistent: sync (stream 0), lag k (stream k), withheld on stream 0 and on every stream k.
    The synchronous pass always comes first (every probe runs it). Other base arms appear only when listed in
    ``arms``; arms outside BASE_ARMS are ignored, and events_withheld has no persistent pass. This order is the pass
    axis of the anchor arrays and the order of meta["stored_arms"].
    """
    names = set(ARM_NAMES[arm_code(a)] for a in arms)
    if mode not in ("step", "stateless", "persistent"):
        raise ValueError("unknown mode {!r}".format(mode))
    kk = sorted(set(int(k) for k in ks))
    if any(k < 1 for k in kk):
        raise ValueError("lags must be >= 1, got {}".format(kk))
    out = [("sync", 0)]
    if "lag" in names:
        out += [("lag", k) for k in kk]
    if "withheld" in names:
        out.append(("withheld", 0))
        if mode == "persistent":
            out += [("withheld", k) for k in kk]
    if "events_withheld" in names and mode != "persistent":
        out.append(("events_withheld", 0))
    return out


class ShardWriter:
    """Collect rows, detections and anchors for one (cell, recording); ``arrays`` gives the arrays to save."""

    def __init__(self, cell, rec, num_classes, num_levels=0, meta=None):
        self.cell, self.rec, self.C, self.L = cell, rec, int(num_classes), int(num_levels)
        self.meta = dict(meta or {})
        self.rows = {k: [] for k in ROW_FIELDS}
        self.opt = {k: [] for k in OPTIONAL_ROW_FIELDS}
        self.opt_set = {k: False for k in OPTIONAL_ROW_FIELDS}
        self.cls = []
        self.box_all, self.obj_all, self.cls_all = [], [], []
        self.dets = None
        self.anc_layout = None
        self.anc = None

    def add(self, cls_scores, box_all=None, obj_all=None, cls_all=None, **row):
        extra = set(row) - set(ROW_FIELDS) - set(OPTIONAL_ROW_FIELDS)
        if extra:
            raise KeyError(f"unknown row fields {sorted(extra)}; per-object extras go into lab_* arrays")
        for k in ROW_FIELDS:
            if k not in row:
                raise KeyError(f"missing field {k}")
        cs = np.asarray(cls_scores, dtype=np.float32).reshape(-1)
        if cs.shape[0] != self.C:
            raise ValueError(f"expected {self.C} class scores, got {cs.shape[0]}")
        for k in ROW_FIELDS:
            self.rows[k].append(row[k])
        for k, (_, _, default) in OPTIONAL_ROW_FIELDS.items():
            if k in row:
                self.opt[k].append(row[k])
                self.opt_set[k] = True
            else:
                self.opt[k].append(default)
        self.cls.append(cs)
        if self.L:
            self.box_all.append(np.asarray(box_all, dtype=np.float32).reshape(self.L, 4))
            self.obj_all.append(np.asarray(obj_all, dtype=np.float32).reshape(self.L))
            self.cls_all.append(np.asarray(cls_all, dtype=np.float32).reshape(self.L, self.C))

    def add_dets(self, t_idx, boxes_xyxy, scores, cls, *, arm, k):
        """Post-NMS detections of one base pass (arm, k) at one decision time, for AP and the anchor replay.

        Call it once per decision time and base pass, also with no detections, so that the empty frame enters
        det_frames. ``arm`` and ``k`` have no default: a silent synchronous label on a lag pass is the error this
        signature prevents.
        """
        if self.dets is None:
            self.dets = dict(t_idx=[], box=[], score=[], cls=[], arm=[], k=[], frames=[])
        a = arm_code(arm)
        b = np.asarray(boxes_xyxy, dtype=np.float32).reshape(-1, 4)
        s = np.asarray(scores, dtype=np.float32).reshape(-1)
        c = np.asarray(cls).reshape(-1).astype(np.int16)
        if len(s) != len(b) or len(c) != len(b):
            raise ValueError(f"add_dets: {len(b)} boxes, {len(s)} scores, {len(c)} classes")
        self.dets["t_idx"].append(np.full(len(b), int(t_idx), dtype=np.int32))
        self.dets["box"].append(b)
        self.dets["score"].append(s)
        self.dets["cls"].append(c)
        self.dets["arm"].append(np.full(len(b), a, dtype=np.int8))
        self.dets["k"].append(np.full(len(b), int(k), dtype=np.int8))
        self.dets["frames"].append((int(t_idx), a, int(k)))

    def set_anchor_layout(self, passes, rule, grid):
        """Declare the anchor dump of this shard: base passes (canonical order), the host rule and the head grid.

        Call once, before add_anchors; a second call with the same layout does nothing, another layout raises."""
        layout = dict(passes=[[arm_code(a), int(k)] for a, k in passes], rule=dict(rule), grid=dict(grid))
        if not layout["passes"]:
            raise ValueError("set_anchor_layout: no passes")
        if rule.get("kind") not in ("yolox", "retinanet"):
            raise ValueError("set_anchor_layout: rule kind must be 'yolox' or 'retinanet', got {!r}".format(
                rule.get("kind")))
        canon = json.loads(json.dumps(layout, sort_keys=True, default=_json_default))
        if self.anc_layout is not None:
            if canon != self.anc_layout:
                raise ValueError("set_anchor_layout: a different layout was set before for this shard")
            return
        self.anc_layout = canon
        self.anc = dict(t_idx=[], flat=[], level=[], box=[], cls=[], obj=[], mask=[], frames=[])
        self.meta["anchor_passes"] = canon["passes"]
        self.meta["anchor_rule"] = canon["rule"]
        self.meta["anchor_grid"] = canon["grid"]
        self.meta["anchors"] = True

    def add_anchors(self, t_idx, flat, level, box, cls_logit, obj_logit=None, mask=None):
        """Kept anchors of one decision time: flat (N,), level (N,), box (N, P, 4) cx cy w h, cls_logit (N, P, C),
        obj_logit (N, P) (YOLOX only), mask (N, P) pass present (default all True). N = 0 still records the time."""
        if self.anc_layout is None:
            raise ValueError("add_anchors before set_anchor_layout")
        P, C = len(self.anc_layout["passes"]), self.C
        flat = np.asarray(flat).reshape(-1)
        n = len(flat)
        level = np.asarray(level).reshape(-1)
        box = np.asarray(box, dtype=np.float32)
        cl = np.asarray(cls_logit, dtype=np.float32)
        if level.shape != (n,):
            raise ValueError(f"add_anchors: level shape {level.shape}, expected ({n},)")
        if box.shape != (n, P, 4):
            raise ValueError(f"add_anchors: box shape {box.shape}, expected ({n}, {P}, 4)")
        if cl.shape != (n, P, C):
            raise ValueError(f"add_anchors: cls_logit shape {cl.shape}, expected ({n}, {P}, {C})")
        kind = self.anc_layout["rule"]["kind"]
        if kind == "yolox":
            if obj_logit is None:
                raise ValueError("add_anchors: a YOLOX rule needs obj_logit")
            ob = np.asarray(obj_logit, dtype=np.float32)
            if ob.shape != (n, P):
                raise ValueError(f"add_anchors: obj_logit shape {ob.shape}, expected ({n}, {P})")
        else:
            if obj_logit is not None:
                raise ValueError("add_anchors: a RetinaNet rule has no objectness; pass obj_logit=None")
            ob = None
        if mask is None:
            m = np.ones((n, P), dtype=bool)
        else:
            m = np.asarray(mask, dtype=bool)
            if m.shape != (n, P):
                raise ValueError(f"add_anchors: mask shape {m.shape}, expected ({n}, {P})")
        self.anc["t_idx"].append(np.full(n, int(t_idx), dtype=np.int32))
        self.anc["flat"].append(flat.astype(np.int32))
        self.anc["level"].append(level.astype(np.int8))
        self.anc["box"].append(box)
        self.anc["cls"].append(cl.astype(np.float16))
        if ob is not None:
            self.anc["obj"].append(ob.astype(np.float16))
        self.anc["mask"].append(m)
        self.anc["frames"].append(int(t_idx))

    def __len__(self):
        return len(self.cls)

    def _anchor_arrays(self):
        P, C = len(self.anc_layout["passes"]), self.C
        a = self.anc

        def cat(xs, dt, shp):
            return np.concatenate(xs).astype(dt) if xs else np.zeros((0,) + shp, dt)
        out = {
            "anc_t_idx": cat(a["t_idx"], np.int32, ()),
            "anc_flat": cat(a["flat"], np.int32, ()),
            "anc_level": cat(a["level"], np.int8, ()),
            "anc_box": cat(a["box"], np.float32, (P, 4)),
            "anc_cls": cat(a["cls"], np.float16, (P, C)),
            "anc_mask": cat(a["mask"], bool, (P,)),
            "anc_frames": np.asarray(a["frames"], dtype=np.int32).reshape(-1),
        }
        if self.anc_layout["rule"]["kind"] == "yolox":
            out["anc_obj"] = cat(a["obj"], np.float16, (P,))
        return out

    def arrays(self, labels):
        out = {}
        n = len(self.cls)
        for k, (dt, shp) in ROW_FIELDS.items():
            out[k] = np.asarray(self.rows[k], dtype=dt).reshape((n,) + shp)
        for k, (dt, shp, _) in OPTIONAL_ROW_FIELDS.items():
            out[k] = np.asarray(self.opt[k], dtype=dt).reshape((n,) + shp)
        out["cls_scores"] = np.asarray(self.cls, dtype=np.float32).reshape(n, self.C)
        if self.L:
            out["box_all"] = np.asarray(self.box_all, dtype=np.float32).reshape(n, self.L, 4)
            out["obj_all"] = np.asarray(self.obj_all, dtype=np.float32).reshape(n, self.L)
            out["cls_all"] = np.asarray(self.cls_all, dtype=np.float32).reshape(n, self.L, self.C)
        for k, v in labels.items():
            out["lab_" + k] = v
        dets = self.dets
        if dets and dets["frames"]:
            out["det_t_idx"] = np.concatenate(dets["t_idx"])
            out["det_box"] = np.concatenate(dets["box"]).reshape(-1, 4)
            out["det_score"] = np.concatenate(dets["score"])
            out["det_cls"] = np.concatenate(dets["cls"])
            out["det_arm"] = np.concatenate(dets["arm"])
            out["det_k"] = np.concatenate(dets["k"])
            # (t_idx, arm, k) of every pass whose detections were stored, including passes without detections
            out["det_frames"] = np.asarray(dets["frames"], dtype=np.int32).reshape(-1, 3)
        if self.anc_layout is not None:
            out.update(self._anchor_arrays())
        meta = dict(self.meta, cell=self.cell, rec=self.rec, num_classes=self.C, num_levels=self.L,
                    arms=ARMS, schema=SCHEMA_VERSION, anchors=self.anc_layout is not None)
        out["meta"] = np.asarray(json.dumps(meta, default=_json_default))
        return out


def _json_default(o):
    """numpy scalars and arrays in meta and layouts become plain JSON values."""
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    return str(o)


def make_labels(label_us, per_label_boxes, per_label_cls, per_label_track=None, frame_us=None,
                per_label_ignore=None):
    """Flatten per-label-time ground truth into lab_* arrays.

    label_us: (T,) decision/label times. per_label_boxes[i]: (n_i, 4) x1y1x2y2; per_label_cls[i]: (n_i,);
    per_label_track[i]: (n_i,) track ids or None (filled with -1). frame_us: (F,) all frame timestamps of the recording.
    per_label_ignore[i]: (m_i, 4) x1y1x2y2 ignore regions at label time i or None; the keys ign_box (M, 4) and
    ign_t_idx (M,) are written only when at least one ignore region exists.
    """
    t_idx, boxes, cls, track, row = [], [], [], [], []
    for i, b in enumerate(per_label_boxes):
        b = np.asarray(b, dtype=np.float32).reshape(-1, 4)
        c = np.asarray(per_label_cls[i]).reshape(-1)
        tr = np.full(len(b), -1, dtype=np.int64) if per_label_track is None or per_label_track[i] is None \
            else np.asarray(per_label_track[i], dtype=np.int64).reshape(-1)
        t_idx.append(np.full(len(b), i, dtype=np.int32))
        row.append(np.arange(len(b), dtype=np.int32))
        boxes.append(b)
        cls.append(c.astype(np.int16))
        track.append(tr)
    cat = lambda xs, dt, shp: np.concatenate(xs).astype(dt) if xs else np.zeros((0,) + shp, dt)
    out = {
        "us": np.asarray(label_us, dtype=np.int64),
        "t_idx": cat(t_idx, np.int32, ()),
        "row": cat(row, np.int32, ()),
        "box": cat(boxes, np.float32, (4,)),
        "cls": cat(cls, np.int16, ()),
        "track": cat(track, np.int64, ()),
    }
    if frame_us is not None:
        out["frame_us"] = np.asarray(frame_us, dtype=np.int64)
    if per_label_ignore is not None:
        ib, it = [], []
        for i, g in enumerate(per_label_ignore):
            if g is None:
                continue
            g = np.asarray(g, dtype=np.float32).reshape(-1, 4)
            if len(g):
                ib.append(g)
                it.append(np.full(len(g), i, dtype=np.int32))
        if ib:
            out["ign_box"] = np.concatenate(ib).astype(np.float32)
            out["ign_t_idx"] = np.concatenate(it).astype(np.int32)
    return out


def load_shard(path, keys=None):
    """Arrays of a shard plus its parsed meta. ``keys``: names to load besides meta (absent names are skipped);
    None loads every array. The npz is opened without pickle."""
    with np.load(path, allow_pickle=False) as z:
        names = z.files if keys is None else [k for k in keys if k in z.files and k != "meta"]
        d = {k: z[k] for k in names if k != "meta"}
        d["meta"] = json.loads(str(z["meta"]))
    return d
