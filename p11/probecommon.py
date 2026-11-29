"""Helpers shared by the probes (hosts/*/probe_*.py) and the dropout training wrappers (hosts/*/train_*.py).

numpy only and Python 3.8 compatible, so every probe environment can import it and the laptop can test it. The probes
and the wrappers must agree bit for bit on the dropout sidecar, the blank frame, the training dropout rule, the anchor
rule of the dump and the cell signature; each is defined here once.

Dropout sidecar ``<ckpt>.p11_dropout.json``: weights trained in this study with frame and event dropout carry it.
ERA-Det and FAOD run the withheld and events_withheld arms only with a valid sidecar; CAFR runs withheld always (FRN's
trained blank path) and events_withheld only with a sidecar; DAGr runs neither (contract section 5).
"""
import glob
import hashlib
import json
import os
import sys
import time

import numpy as np

from . import guard, schema

DROPOUT_SCHEMA = "p11.dropout.v1"
# ERA-Det blank frame in the BGR order in which frames reach the network: ERA-Flex PIXEL_MEAN [123.675, 116.280,
# 103.530] (RGB order, config/model/rnndet.yaml L40) reversed, because models/detection/recurrent_backbone/
# maxvit_rnn.py flips the BGR input to RGB (L61-L63) before (x - mean) / std (L114). The blank frame therefore
# normalizes to exactly zero. The values are not integers, so a batch holding a blank frame is float32.
ERA_BLANK_BGR = (103.530, 116.280, 123.675)

HOSTS = ("era", "faod", "cafr", "dagr")
SIDECAR_HOSTS = ("era", "faod", "cafr")
REQUIRED_KEYS = ("schema", "host", "p_frame", "p_events", "exclusive", "blank_frame", "blank_events")


def sidecar_path(ckpt):
    return str(ckpt) + ".p11_dropout.json"


def validate_sidecar(d, host):
    """Return d when it is a valid dropout sidecar for ``host``; else raise ValueError naming the first problem."""
    if not isinstance(d, dict):
        raise ValueError("sidecar: not a JSON object")
    for k in REQUIRED_KEYS:
        if k not in d:
            raise ValueError("sidecar: missing key {!r}".format(k))
    if d["schema"] != DROPOUT_SCHEMA:
        raise ValueError("sidecar: schema {!r}, expected {!r}".format(d["schema"], DROPOUT_SCHEMA))
    if d["host"] not in SIDECAR_HOSTS:
        raise ValueError("sidecar: host {!r} is not one of {}".format(d["host"], SIDECAR_HOSTS))
    if host is not None and d["host"] != host:
        raise ValueError("sidecar: written for host {!r}, used by host {!r}".format(d["host"], host))
    for k in ("p_frame", "p_events"):
        v = d[k]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v) or not (0.0 <= v <= 0.5):
            raise ValueError("sidecar: {} = {!r} outside [0, 0.5]".format(k, v))
    if d["exclusive"] is not True:
        raise ValueError("sidecar: exclusive must be true (never both inputs dropped at one step)")
    bf = d["blank_frame"]
    if not isinstance(bf, dict) or bf.get("kind") not in ("fill", "zeros_after_norm"):
        raise ValueError("sidecar: blank_frame.kind must be 'fill' or 'zeros_after_norm', got {!r}".format(
            bf.get("kind") if isinstance(bf, dict) else bf))
    if bf["kind"] == "fill":
        vals = bf.get("values")
        if not isinstance(vals, (list, tuple)) or len(vals) != 3:
            raise ValueError("sidecar: blank_frame.values must hold 3 values")
        for v in vals:
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v):
                raise ValueError("sidecar: blank_frame.values must be finite numbers, got {!r}".format(vals))
    if d["blank_events"] != "zeros":
        raise ValueError("sidecar: blank_events must be 'zeros', got {!r}".format(d["blank_events"]))
    ss = d.get("stale_schedule")
    if ss is not None:
        if not isinstance(ss, dict) or "lags" not in ss or "probs" not in ss or len(ss["lags"]) != len(ss["probs"]):
            raise ValueError("sidecar: stale_schedule must be null or {lags: [...], probs: [...]} of equal length")
        if abs(float(sum(ss["probs"])) - 1.0) > 1e-6 or any(float(p) < 0 for p in ss["probs"]):
            raise ValueError("sidecar: stale_schedule.probs must be non-negative and sum to 1")
    return d


def read_sidecar(ckpt, host=None):
    """The validated sidecar of a checkpoint, or None when the file is missing (an invalid file raises)."""
    p = sidecar_path(ckpt)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        d = json.load(f)
    return validate_sidecar(d, host if host is not None else d.get("host"))


def write_sidecar(ckpt, fields):
    """Validate the sidecar fields and write them next to the checkpoint (guarded, never overwrites). Returns the
    path. ``created`` is filled in when absent."""
    d = dict(fields)
    d.setdefault("schema", DROPOUT_SCHEMA)
    d.setdefault("created", time.strftime("%Y-%m-%d %H:%M:%S"))
    validate_sidecar(d, d.get("host"))
    text = json.dumps(d, indent=1, sort_keys=True, default=_json_default)
    return guard.atomic_write_text(sidecar_path(ckpt), text)


def sidecar_sha256(ckpt):
    """SHA-256 of the sidecar file (enters the cell signature), or None without a sidecar."""
    p = sidecar_path(ckpt)
    return sha256_file(p) if os.path.exists(p) else None


def blank_frame(sidecar, hw, channels=3):
    """The blank frame of training and probe: kind fill gives float32 (H, W, C) filled per channel; kind
    zeros_after_norm gives None (the CAFR probe builds its zero tensor after normalization itself)."""
    bf = sidecar["blank_frame"] if (isinstance(sidecar, dict) and "blank_frame" in sidecar) else sidecar
    if bf["kind"] == "zeros_after_norm":
        return None
    vals = np.asarray(bf["values"], dtype=np.float32).reshape(-1)
    if len(vals) != channels:
        raise ValueError("blank frame: {} values for {} channels".format(len(vals), channels))
    H, W = int(hw[0]), int(hw[1])
    return np.broadcast_to(vals, (H, W, channels)).astype(np.float32)


def _die(msg):
    raise SystemExit("[!] " + msg)


def check_arms(arms, host, sidecar):
    """The arm tuple with sync first, or SystemExit (text starting with '[!]') when an arm is not allowed.

    era, faod: withheld and events_withheld need a sidecar. cafr: withheld always, events_withheld needs a sidecar.
    dagr: neither. A sidecar written for another host is refused."""
    if host not in HOSTS:
        _die("unknown host {!r}; known hosts {}".format(host, HOSTS))
    names = []
    for a in arms:
        a = str(a).strip()
        if not a:
            continue
        if a not in schema.ARMS:
            _die("--arms: unknown arm {!r}; choose from {}".format(a, sorted(schema.ARMS)))
        if a not in names:
            names.append(a)
    if sidecar is not None:
        try:
            validate_sidecar(sidecar, host)
        except ValueError as e:
            _die(str(e))
    need = []
    if host in ("era", "faod"):
        need = [a for a in ("withheld", "events_withheld") if a in names]
    elif host == "cafr":
        need = [a for a in ("events_withheld",) if a in names]
    elif host == "dagr":
        bad = [a for a in ("withheld", "events_withheld") if a in names]
        if bad:
            _die("--arms {}: DAGr was never trained without a frame or without events; these arms are not "
                 "run".format(",".join(bad)))
    if need and sidecar is None:
        _die("--arms {}: the {} weights carry no dropout sidecar (<ckpt>.p11_dropout.json); these arms run only "
             "on weights trained with frame and event dropout".format(",".join(need), host))
    return tuple(["sync"] + [a for a in names if a != "sync"])


def dropout_plan(seed, step, tidx, batch, p_frame=0.15, p_events=0.15):
    """Training dropout rule for one time index of one batch: u = default_rng([seed, step, tidx]).random(batch);
    frame rows u < p_frame, event rows p_frame <= u < p_frame + p_events (never both). Returns two bool arrays."""
    if p_frame + p_events > 1.0:
        raise ValueError("p_frame + p_events must not exceed 1")
    u = np.random.default_rng([int(seed), int(step), int(tidx)]).random(int(batch))
    frame_rows = u < p_frame
    event_rows = (u >= p_frame) & (u < p_frame + p_events)
    return frame_rows, event_rows


def is_base(variant):
    arm = variant["arm"] if isinstance(variant, dict) else variant
    if not isinstance(arm, str):
        arm = schema.ARM_NAMES[schema.arm_code(arm)]
    return arm in schema.BASE_ARMS


def event_mask(variants):
    """float32 (n,): 0.0 for events_withheld variants (all-zero event tensor), 1.0 for every other variant."""
    return np.asarray([0.0 if v["arm"] == "events_withheld" else 1.0 for v in variants], dtype=np.float32)


def anchor_rule(kind, conf, nms):
    """Host post-processing rule of the anchor dump (meta["anchor_rule"])."""
    if kind not in ("yolox", "retinanet"):
        raise ValueError("anchor_rule: kind must be 'yolox' or 'retinanet', got {!r}".format(kind))
    yolox = kind == "yolox"
    return {"kind": kind, "conf": float(conf), "cmp": ">=" if yolox else ">", "nms": float(nms),
            "score": "obj*cls_max" if yolox else "cls", "stored_score": "cls_conf" if yolox else "cls"}


def _sigmoid(x):
    """Sigmoid of fp32 logits: clipped to [-60, 60], evaluated in float64 and rounded once to float32, so the value
    is the correctly rounded probability and does not depend on the float32 exp of the platform."""
    x = np.clip(np.asarray(x, dtype=np.float32).astype(np.float64), -60.0, 60.0)
    return (1.0 / (1.0 + np.exp(-x))).astype(np.float32)


def select_anchors(rule, cls_logit, obj_logit=None):
    """Anchors to dump, bool (A,), from the fp32 logits of the passes present at this decision time.

    cls_logit (P, A, C), obj_logit (P, A). YOLOX: (max_p sig(obj)) * (max_{p,c} sig(cls)) >= conf; RetinaNet:
    max_{p,c} sig(cls) > conf. The product of maxima, not "passes in one pass", is required: a stitched output (class
    from one pass, objectness or box from another) or a convex mix of logits never exceeds it, because sigmoid is
    monotone and a convex mix of logits is at most their maximum. The stored set is then complete for every policy of
    gate B, the stitching decomposition and gate C (contract 3.4)."""
    cl = np.asarray(cls_logit, dtype=np.float32)
    if cl.ndim != 3:
        raise ValueError("select_anchors: cls_logit must be (P, A, C), got shape {}".format(cl.shape))
    cls_max = _sigmoid(cl).max(axis=(0, 2)) if cl.shape[0] and cl.shape[2] else np.zeros(cl.shape[1], np.float32)
    if rule["kind"] == "yolox":
        if obj_logit is None:
            raise ValueError("select_anchors: a YOLOX rule needs obj_logit")
        ob = np.asarray(obj_logit, dtype=np.float32)
        if ob.shape != cl.shape[:2]:
            raise ValueError("select_anchors: obj_logit shape {} does not match {}".format(ob.shape, cl.shape[:2]))
        obj_max = _sigmoid(ob).max(axis=0) if ob.shape[0] else np.zeros(cl.shape[1], np.float32)
        return (obj_max * cls_max) >= np.float32(rule["conf"])
    return cls_max > np.float32(rule["conf"])


class AnchorCollector:
    """Collect the base passes of one decision time and dump the anchors the host rule can turn into a detection.

    The collector keeps one decision time in memory: begin(t_idx), add_pass(...) for every present pass, end()."""

    def __init__(self, writer, passes, rule, grid):
        self.writer = writer
        self.passes = [(schema.arm_code(a), int(k)) for a, k in passes]
        self.rule = dict(rule)
        self.grid = dict(grid)
        self.offsets = np.asarray(self.grid["level_offsets"], dtype=np.int64).reshape(-1)
        writer.set_anchor_layout([(a, k) for a, k in self.passes], self.rule, self.grid)
        self.t_idx = None
        self.buf = {}

    def begin(self, t_idx):
        self.t_idx = int(t_idx)
        self.buf = {}

    def add_pass(self, arm, k, box, cls_logit, obj_logit=None):
        """All A anchors of one pass: box (A, 4) cx cy w h, cls_logit (A, C), obj_logit (A,) (YOLOX)."""
        if self.t_idx is None:
            raise ValueError("AnchorCollector.add_pass before begin")
        key = (schema.arm_code(arm), int(k))
        if key not in self.passes:
            raise ValueError("AnchorCollector: pass {} is not in the layout {}".format(key, self.passes))
        if key in self.buf:
            raise ValueError("AnchorCollector: pass {} added twice at t_idx {}".format(key, self.t_idx))
        b = np.asarray(box, dtype=np.float32)
        c = np.asarray(cls_logit, dtype=np.float32)
        o = None if obj_logit is None else np.asarray(obj_logit, dtype=np.float32).reshape(-1)
        if b.ndim != 2 or b.shape[1] != 4 or c.ndim != 2 or c.shape[0] != b.shape[0]:
            raise ValueError("AnchorCollector: box {} and cls_logit {} do not match".format(b.shape, c.shape))
        if o is not None and o.shape[0] != b.shape[0]:
            raise ValueError("AnchorCollector: obj_logit {} does not match box {}".format(o.shape, b.shape))
        if self.buf:
            a0 = next(iter(self.buf.values()))[0].shape[0]
            if b.shape[0] != a0:
                raise ValueError("AnchorCollector: {} anchors in this pass, {} in an earlier one".format(
                    b.shape[0], a0))
        self.buf[key] = (b, c, o)

    def end(self):
        """Select, stack and hand the kept anchors to the writer (also when none is kept); clears the buffer."""
        if self.t_idx is None:
            raise ValueError("AnchorCollector.end before begin")
        P = len(self.passes)
        C = self.writer.C
        yolox = self.rule["kind"] == "yolox"
        present = [p for p in self.passes if p in self.buf]
        if present:
            A = self.buf[present[0]][0].shape[0]
            cl = np.stack([self.buf[p][1] for p in present])
            if yolox:
                if any(self.buf[p][2] is None for p in present):
                    raise ValueError("AnchorCollector: a YOLOX rule needs obj_logit in every pass")
                ob = np.stack([self.buf[p][2] for p in present])
            else:
                ob = None
            keep = np.nonzero(select_anchors(self.rule, cl, ob))[0]
        else:
            A, keep = 0, np.zeros(0, dtype=np.int64)
        n = len(keep)
        box = np.zeros((n, P, 4), np.float32)
        cls = np.zeros((n, P, C), np.float32)
        obj = np.zeros((n, P), np.float32) if yolox else None
        mask = np.zeros((n, P), bool)
        for pi, p in enumerate(self.passes):
            if p not in self.buf:
                continue
            b, c, o = self.buf[p]
            box[:, pi] = b[keep]
            cls[:, pi] = c[keep]
            if yolox:
                obj[:, pi] = o[keep]
            mask[:, pi] = True
        level = np.searchsorted(self.offsets, keep, side="right") - 1 if n else np.zeros(0, np.int64)
        self.writer.add_anchors(self.t_idx, keep.astype(np.int32), level.astype(np.int8), box, cls,
                                obj if yolox else None, mask)
        self.t_idx = None
        self.buf = {}
        return n


def log_add(log, what, arm, k, n=1):
    """Increment the flat log key '<what>_<arm>_k<k>' (arm names contain underscores: parse with rsplit('_k', 1))."""
    key = "{}_{}_k{}".format(what, arm, int(k))
    log[key] = log.get(key, 0) + int(n)
    return log


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    return str(o)


def json_signature(**fields):
    """The JSON round trip of the settings that change rows, detections or anchors (keys sorted)."""
    return json.loads(json.dumps(fields, sort_keys=True, default=str))


def check_cell(outdir, signature, tag):
    """Exit when an earlier manifest in outdir (manifest_*.json) was written with another signature: one cell holds
    one design. Unreadable manifests are skipped with a note."""
    for path in sorted(glob.glob(os.path.join(outdir, "manifest_*.json"))):
        try:
            with open(path, encoding="utf-8") as f:
                earlier = json.load(f).get("signature")
        except (OSError, ValueError, AttributeError) as e:
            print("[{}] note: skipped unreadable manifest {} ({})".format(tag, path, e), file=sys.stderr)
            continue
        if earlier is not None and earlier != signature:
            if isinstance(earlier, dict) and isinstance(signature, dict):
                diff = sorted(k for k in set(signature) | set(earlier) if earlier.get(k) != signature.get(k))
            else:
                diff = ["signature"]
            raise SystemExit("[!] {}: {} was written with other settings ({}): use another --cell, or move the "
                             "folder of this cell away".format(tag, path, ", ".join(diff)))
