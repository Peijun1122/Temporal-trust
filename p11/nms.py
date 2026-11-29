"""Host post-processing in numpy: thresholds and NMS of ERA-Det and FAOD (YOLOX), FRN (RetinaNet) and DAGr.

Policy AP (PE4, gate C, the stitching decomposition) applies each detector's own threshold and NMS to the anchors
that the probes store (contract 3.4); ``replay`` runs that post-processing on one stored pass and
``reproduce_check`` verifies that it reproduces the stored post-NMS detections (E02 supplement: at least 99% of the
detections of every base pass).

Sources of the rules:
  YOLOX (ERA-Det, FAOD): keep obj * max_c cls >= conf (0.1), class-wise NMS (0.45) on obj * cls_conf, stored score
    cls_conf (ERA-Flex models/detection/yolox/postprocess.py; FAOD models/detection/yolox/utils/boxes.py L32-L68);
  RetinaNet (FRN): corners clipped as FRN's ClipBoxes, per class score > 0.05, NMS 0.5 per class, classes in order and
    inside a class by descending score (as FRN's box decoding does);
  DAGr: score obj * c with c the best class probability, kept when obj * c * c >= 0.001, class-wise NMS 0.65 (DAGr
    dagr.py L16-L17, model/utils.py L62-L108).
NMS follows torchvision: greedy in descending score, a box is suppressed when its IoU with a kept box is strictly
greater than the threshold. Boxes and scores stay in float32 when they arrive in float32, as on the host.

numpy only, Python 3.8 compatible.
"""
import numpy as np

from . import schema


def _ftype(a):
    return np.float32 if a.dtype in (np.float16, np.float32) else np.float64


def sigmoid(x):
    """Logistic function in float32 for float16/float32 input (float64 otherwise)."""
    x = np.asarray(x)
    dt = _ftype(x) if np.issubdtype(x.dtype, np.floating) else np.float64
    x = x.astype(dt)
    with np.errstate(over="ignore"):
        return (dt(1.0) / (dt(1.0) + np.exp(-x))).astype(dt)


def cxcywh_to_xyxy(b):
    """(n, 4) cx, cy, w, h -> x1, y1, x2, y2 in the input's float type (float16 becomes float32)."""
    b = np.asarray(b)
    dt = _ftype(b) if np.issubdtype(b.dtype, np.floating) else np.float64
    b = b.astype(dt).reshape(-1, 4)
    half_w, half_h = b[:, 2] / dt(2), b[:, 3] / dt(2)
    return np.stack([b[:, 0] - half_w, b[:, 1] - half_h, b[:, 0] + half_w, b[:, 1] + half_h], 1).astype(dt)


def nms(boxes_xyxy, scores, thr):
    """Indices of the kept boxes in descending score (stable for ties); suppression when IoU > thr."""
    b = np.asarray(boxes_xyxy)
    dt = _ftype(b) if np.issubdtype(b.dtype, np.floating) else np.float64
    b = b.astype(dt).reshape(-1, 4)
    s = np.asarray(scores).reshape(-1)
    n = len(b)
    if n == 0:
        return np.zeros(0, np.int64)
    if len(s) != n:
        raise ValueError("nms: {} boxes and {} scores".format(n, len(s)))
    order = np.argsort(-s.astype(np.float64), kind="stable")
    x1, y1, x2, y2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    thr = dt(thr)
    suppressed = np.zeros(n, bool)
    keep = []
    zero = dt(0)
    for i in order:
        if suppressed[i]:
            continue
        keep.append(i)
        w = np.maximum(np.minimum(x2[i], x2) - np.maximum(x1[i], x1), zero)
        h = np.maximum(np.minimum(y2[i], y2) - np.maximum(y1[i], y1), zero)
        inter = w * h
        with np.errstate(divide="ignore", invalid="ignore"):
            iou = inter / (areas[i] + areas - inter)
        suppressed |= iou > thr  # nan (two empty boxes) never suppresses, as in torchvision
    return np.asarray(keep, dtype=np.int64)


def batched_nms(boxes_xyxy, scores, groups, thr):
    """NMS within each group (class); the kept indices of all groups merged in descending score (stable)."""
    b = np.asarray(boxes_xyxy).reshape(-1, 4)
    s = np.asarray(scores).reshape(-1)
    g = np.asarray(groups).reshape(-1)
    if len(b) == 0:
        return np.zeros(0, np.int64)
    keep = []
    for gv in np.unique(g):
        idx = np.nonzero(g == gv)[0]
        keep.append(idx[nms(b[idx], s[idx], thr)])
    keep = np.concatenate(keep)
    return keep[np.lexsort((keep, -s[keep].astype(np.float64)))]


def _empty(dt=np.float32, obj=False):
    out = {"box": np.zeros((0, 4), dt), "score": np.zeros(0, dt), "cls": np.zeros(0, np.int64),
           "index": np.zeros(0, np.int64)}
    if obj:
        out["obj"] = np.zeros(0, dt)
        out["rank"] = np.zeros(0, dt)
    return out


def yolox_post(box, obj_logit, cls_logit, conf=0.1, nms_thr=0.45):
    """YOLOX post-processing of A anchors: box (A, 4) cx cy w h, obj_logit (A,), cls_logit (A, C).

    Probabilities by sigmoid; cls_conf, cls = max, argmax over classes; keep obj * cls_conf >= conf; class-wise NMS on
    obj * cls_conf. Returns {"box" (n, 4) x1 y1 x2 y2, "score" (cls_conf, the score ERA-Det and FAOD store), "cls",
    "obj", "rank" (obj * cls_conf), "index" (anchor rows)} in descending rank."""
    box = np.asarray(box)
    cl = np.asarray(cls_logit)
    A = len(box)
    if A == 0:
        return _empty(obj=True)
    cl = cl.reshape(A, -1)
    obj = sigmoid(np.asarray(obj_logit).reshape(A))
    cls_p = sigmoid(cl)
    dt = cls_p.dtype.type
    cls_conf = cls_p.max(1)
    cls_idx = cls_p.argmax(1)
    rank = (obj * cls_conf).astype(cls_p.dtype)
    idx = np.nonzero(rank >= dt(conf))[0]
    if not len(idx):
        return _empty(cls_p.dtype.type, obj=True)
    xyxy = cxcywh_to_xyxy(box[idx])
    keep = batched_nms(xyxy, rank[idx], cls_idx[idx], nms_thr)
    sel = idx[keep]
    return {"box": xyxy[keep], "score": cls_conf[sel], "cls": cls_idx[sel].astype(np.int64), "obj": obj[sel],
            "rank": rank[sel], "index": sel.astype(np.int64)}


def retinanet_post(box, cls_logit, hw, conf=0.05, nms_thr=0.5):
    """FRN (RetinaNet) post-processing of A anchors: box (A, 4) cx cy w h, cls_logit (A, C), hw = (H, W) of the
    clipping frame. Corners clipped (x1, y1 >= 0; x2 <= W; y2 <= H); per class c: anchors with sigmoid > conf, NMS on
    the clipped boxes; outputs class by class, inside a class by descending score. Returns {"box", "score", "cls",
    "index"}."""
    box = np.asarray(box)
    A = len(box)
    if A == 0:
        return _empty()
    p = sigmoid(np.asarray(cls_logit).reshape(A, -1))
    dt = p.dtype.type
    xyxy = cxcywh_to_xyxy(box).astype(p.dtype)
    H, W = float(hw[0]), float(hw[1])
    xyxy[:, 0] = np.maximum(xyxy[:, 0], dt(0))
    xyxy[:, 1] = np.maximum(xyxy[:, 1], dt(0))
    xyxy[:, 2] = np.minimum(xyxy[:, 2], dt(W))
    xyxy[:, 3] = np.minimum(xyxy[:, 3], dt(H))
    out_b, out_s, out_c, out_i = [], [], [], []
    for c in range(p.shape[1]):
        idx = np.nonzero(p[:, c] > dt(conf))[0]
        if not len(idx):
            continue
        keep = idx[nms(xyxy[idx], p[idx, c], nms_thr)]
        out_b.append(xyxy[keep])
        out_s.append(p[keep, c])
        out_c.append(np.full(len(keep), c, np.int64))
        out_i.append(keep)
    if not out_b:
        return _empty(p.dtype.type)
    return {"box": np.concatenate(out_b, 0), "score": np.concatenate(out_s), "cls": np.concatenate(out_c),
            "index": np.concatenate(out_i).astype(np.int64)}


def dagr_post(box, obj_prob, cls_prob, conf=0.001, nms_thr=0.65):
    """DAGr post-processing: box (A, 4) cx cy w h, obj_prob (A,), cls_prob (A, C) probabilities. c = best class
    probability; score = obj * c; kept when obj * c * c >= conf (DAGr multiplies the class probability twice in its
    mask); class-wise NMS on obj * c. Returns {"box", "score" (obj * c), "cls", "obj", "index"}."""
    box = np.asarray(box)
    A = len(box)
    if A == 0:
        return _empty(obj=True)
    cp = np.asarray(cls_prob)
    dt = _ftype(cp) if np.issubdtype(cp.dtype, np.floating) else np.float64
    cp = cp.astype(dt).reshape(A, -1)
    obj = np.asarray(obj_prob).astype(dt).reshape(A)
    c = cp.max(1)
    ci = cp.argmax(1)
    score = (obj * c).astype(dt)
    idx = np.nonzero((score * c).astype(dt) >= dt(conf))[0]
    if not len(idx):
        return _empty(dt, obj=True)
    xyxy = cxcywh_to_xyxy(box[idx]).astype(dt)
    keep = batched_nms(xyxy, score[idx], ci[idx], nms_thr)
    sel = idx[keep]
    return {"box": xyxy[keep], "score": score[sel], "cls": ci[sel].astype(np.int64), "obj": obj[sel],
            "rank": score[sel], "index": sel.astype(np.int64)}


_CMP = {"yolox": ">=", "retinanet": ">"}


def post_for_rule(rule, box, cls_logit, obj_logit=None, hw=None):
    """Post-processing named by an anchor rule (meta["anchor_rule"], probecommon.anchor_rule): kind yolox,
    retinanet or dagr (logits through sigmoid); float16 logits are cast to float32 first. A rule whose comparison
    differs from its kind's host rule raises ValueError."""
    kind = rule.get("kind")
    if kind in _CMP and rule.get("cmp", _CMP[kind]) != _CMP[kind]:
        raise ValueError("post_for_rule: a {} rule compares with {!r}, the host uses {!r}".format(
            kind, rule.get("cmp"), _CMP[kind]))
    cl = np.asarray(cls_logit)
    if cl.dtype == np.float16:
        cl = cl.astype(np.float32)
    ob = None if obj_logit is None else np.asarray(obj_logit)
    if ob is not None and ob.dtype == np.float16:
        ob = ob.astype(np.float32)
    bx = np.asarray(box)
    if bx.dtype == np.float16:
        bx = bx.astype(np.float32)
    if kind == "yolox":
        if ob is None:
            raise ValueError("post_for_rule: a YOLOX rule needs objectness logits")
        return yolox_post(bx, ob, cl, conf=float(rule["conf"]), nms_thr=float(rule["nms"]))
    if kind == "retinanet":
        if hw is None:
            raise ValueError("post_for_rule: a RetinaNet rule needs the clipping size hw")
        return retinanet_post(bx, cl, hw, conf=float(rule["conf"]), nms_thr=float(rule["nms"]))
    if kind == "dagr":
        if ob is None:
            raise ValueError("post_for_rule: a DAGr rule needs objectness logits")
        return dagr_post(bx, sigmoid(ob), sigmoid(cl), conf=float(rule["conf"]), nms_thr=float(rule["nms"]))
    raise ValueError("post_for_rule: unknown rule kind {!r}".format(kind))


# --------------------------------------------------------------------------------------------- replay and check
def _clip_hw(meta):
    grid = meta.get("anchor_grid") or {}
    hw = grid.get("input_hw") or meta.get("img_hw")
    return None if hw is None else (float(hw[0]), float(hw[1]))


def replay(sh, t_idx, pass_index, _rows=None):
    """Host post-processing of one stored pass (index into meta["anchor_passes"]) at one decision time, from the
    shard's anchors (anc_* arrays) and meta["anchor_rule"]. RetinaNet boxes are clipped at
    meta["anchor_grid"]["input_hw"] (else meta["img_hw"]). Returns the dict of the post function with "index" as
    anchor rows of the shard and "flat" the head's flat anchor index."""
    meta = sh["meta"]
    rule = meta["anchor_rule"]
    rows = np.nonzero(np.asarray(sh["anc_t_idx"]) == int(t_idx))[0] if _rows is None else _rows
    rows = rows[np.asarray(sh["anc_mask"])[rows, pass_index]]
    box = np.asarray(sh["anc_box"])[rows, pass_index]
    cls = np.asarray(sh["anc_cls"])[rows, pass_index]
    obj = np.asarray(sh["anc_obj"])[rows, pass_index] if "anc_obj" in sh else None
    out = post_for_rule(rule, box, cls, obj, _clip_hw(meta))
    out["index"] = rows[out["index"]].astype(np.int64)
    out["flat"] = np.asarray(sh["anc_flat"])[out["index"]].astype(np.int64)
    return out


def _iou(a, b):
    from .candidates import iou_xyxy
    return iou_xyxy(a, b)


def _match_count(sb, ss, sc, rb, rs, rc, iou_min, score_tol):
    """Stored detections matched to replayed ones (same class, IoU >= iou_min, |score difference| <= score_tol),
    greedy in descending stored score, each replayed detection used once (the one of highest IoU)."""
    if not len(sb) or not len(rb):
        return 0
    ious = _iou(sb, rb)
    # identical boxes match also when clipping left them without area (FRN keeps such boxes)
    same = np.abs(np.asarray(sb, np.float64)[:, None, :] - np.asarray(rb, np.float64)[None, :, :]).max(2) <= 1e-3
    ious = np.where(same, 1.0, ious)
    used = np.zeros(len(rb), bool)
    n = 0
    for i in np.argsort(-np.asarray(ss, dtype=np.float64), kind="stable"):
        ok = (~used) & (rc == sc[i]) & (np.abs(rs.astype(np.float64) - float(ss[i])) <= score_tol) & \
             (ious[i] >= iou_min)
        if ok.any():
            j = int(np.argmax(np.where(ok, ious[i], -1.0)))
            used[j] = True
            n += 1
    return n


def reproduce_check(shards, iou_min=0.9, score_tol=0.02, min_fraction=0.99):
    """Offline post-processing of the stored anchors against the stored detections of the same pass and time.

    For every anchor frame (anc_frames) and every pass of meta["anchor_passes"] with a det_frames entry at that time,
    the stored detections are matched to the replayed ones (same class, IoU >= iou_min, |score difference| <=
    score_tol, greedy by stored score). Returns {"passes": {"<arm>_k<k>": {"stored", "matched", "replayed",
    "frames", "fraction"}}, "stored", "matched", "fraction", "frames", "shards", "pass"}; pass requires every pass
    with stored detections to reach min_fraction (0.99) and at least one checked frame."""
    per = {}
    n_frames = n_shards = 0
    for sh in shards:
        if "anc_frames" not in sh or "det_frames" not in sh or "anchor_passes" not in sh["meta"]:
            continue
        n_shards += 1
        passes = [(int(a), int(k)) for a, k in sh["meta"]["anchor_passes"]]
        fr = np.asarray(sh["det_frames"]).reshape(-1, 3)
        stored_frames = set((int(t), int(a), int(k)) for t, a, k in fr)
        det_groups = {}
        dt_, da, dk = (np.asarray(sh[x]).astype(np.int64) for x in ("det_t_idx", "det_arm", "det_k"))
        for i in range(len(dt_)):
            det_groups.setdefault((int(dt_[i]), int(da[i]), int(dk[i])), []).append(i)
        anc_t = np.asarray(sh["anc_t_idx"]).astype(np.int64)
        order = np.argsort(anc_t, kind="stable")
        ts = anc_t[order]
        for t in sorted(set(int(x) for x in np.asarray(sh["anc_frames"]).reshape(-1))):
            a0, a1 = np.searchsorted(ts, t, "left"), np.searchsorted(ts, t, "right")
            rows = np.sort(order[a0:a1])
            checked = False
            for pi, (a, k) in enumerate(passes):
                if (t, a, k) not in stored_frames:
                    continue
                checked = True
                di = np.asarray(det_groups.get((t, a, k), []), dtype=np.int64)
                sb = np.asarray(sh["det_box"])[di].reshape(-1, 4)
                ss = np.asarray(sh["det_score"])[di].reshape(-1)
                sc = np.asarray(sh["det_cls"])[di].astype(np.int64).reshape(-1)
                rp = replay(sh, t, pi, _rows=rows)
                m = _match_count(sb, ss, sc, rp["box"], rp["score"], rp["cls"], iou_min, score_tol)
                key = "{}_k{}".format(schema.ARM_NAMES.get(a, str(a)), k)
                d = per.setdefault(key, {"stored": 0, "matched": 0, "replayed": 0, "frames": 0})
                d["stored"] += int(len(di))
                d["matched"] += int(m)
                d["replayed"] += int(len(rp["box"]))
                d["frames"] += 1
            n_frames += int(checked)
    for d in per.values():
        d["fraction"] = float(d["matched"] / d["stored"]) if d["stored"] else float("nan")
    stored = sum(d["stored"] for d in per.values())
    matched = sum(d["matched"] for d in per.values())
    ok = n_frames > 0 and all((not d["stored"]) or d["fraction"] >= min_fraction for d in per.values())
    return {"passes": per, "stored": int(stored), "matched": int(matched),
            "fraction": float(matched / stored) if stored else float("nan"), "frames": int(n_frames),
            "shards": int(n_shards), "min_fraction": float(min_fraction), "iou_min": float(iou_min),
            "score_tol": float(score_tol), "pass": bool(ok)}
