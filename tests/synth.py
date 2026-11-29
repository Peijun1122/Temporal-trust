"""Synthetic shards in the p11.v2 format for the self-tests (numpy only; no detector, no torch).

A synthetic recording holds n_obj objects at constant velocity, labelled once per frame. A synthetic detector reads
each object at its prediction-blind candidate under every variant that p11.plan.build_variants plans, and rows,
labels, detections and anchors go through p11.schema.ShardWriter, so the tests exercise the real planner and writer.

Detector model: the centre of the box at the candidate, with c the true centre at the decision time t, d_k = c(t) -
c(t - k intervals) the true displacement over lag k, u the unit direction of motion, e ~ N(0, noise_px^2) per axis.

  sync                         c + e
  lag k                        c - lam d_k + e + N(0, scatter_px^2); with probability jump_frac c - d_k + e
  shift and the translations   c + lam_shift q + e, with q the translation applied to the frame
  paste_disp                   c + lam_shift disp + e (fresh crop at the old box: displacement only)
  paste_app                    c + e (stale crop in the current box: appearance only)
  withheld                     c + bias_wh u + N(0, sigma_e^2) per axis (persistent cells: one draw per stream)
  events_withheld              c + N(0, sigma_r^2) per axis

Class probabilities at the candidate: p_true of the arm on the true class (lag by k; paste_app takes the lag value at
its k, the other translations the sync value), the remainder spread evenly over the other classes. Objectness: the
arm's value times (1 - 0.001 (object % 50)), so that no two objects share a ranking score in the host's NMS.
Box size: the label's width and height.

Labels never use the detector's random stream: geometry and label jitter come from the generator passed in, detector
noise from a stream derived from it and seed_offset. Two cells built from one seed with different seed_offset share
their recordings and labels and differ only in detector noise (like two training seeds of one detector).

Detections and anchors (YOLOX layout, strides 8, 16, 32, host rule conf 0.1 and class-wise NMS 0.45): at every
decision time and base pass the anchor set holds the label-centre cell of each object on every level (the primary
level by size carries the detection; the other levels have objectness 0.05), fp_per_frame false positives (score 0.2,
objectness 0.9, class 0) and 20 background anchors below the threshold in every pass. Logits are rounded to float16
as the dump stores them, and the stored detections are the host rule applied to exactly these anchors (yolox_post),
so a replay of the stored anchors reproduces them. A real dump keeps only anchors that can pass the rule; the
background anchors test that a replay ignores the others.
"""
import json
import os

import numpy as np

from p11 import analysis as _A
from p11 import candidates, guard, plan, probecommon, schema

CONDITIONS = ("normal", "low_light", "motion_blur")
STRIDES = (8, 16, 32)
SKIP_FIRST_US = 200_000
YOLOX_CONF, YOLOX_NMS = 0.1, 0.45
N_BACKGROUND = 20
P_TRUE = {"sync": 0.8, "lag": [0.78, 0.76, 0.74, 0.72], "withheld": 0.6, "events_withheld": 0.8}
OBJNESS = {"default": 0.9, "withheld": 0.75}

DEFAULTS = dict(
    n_obj=6, T=80, interval_us=40_000, hw=(260, 346), num_classes=3, jitter_px=0.0, give_tracks=False,
    arms=("sync", "lag", "shift", "shift_rand"), ks=(1, 2, 3, 4), control_ks=(2,), mode="step",
    lam=0.4, lam_shift=None, noise_px=0.3, scatter_px=0.0, jump_frac=0.0, sigma_e=2.0, bias_wh=0.0, sigma_r=1.0,
    p_true=None, with_dets=False, with_anchors=False, seed_offset=0,
    # extensions beyond the WP03 table (defaults keep the table's behaviour)
    objness=None,          # {arm: objectness}, "default" for the rest
    fp_per_frame=1,        # false positives per decision time in every base pass (with_dets, with_anchors)
    birth_frac=0.0,        # share of objects first labelled at a later frame (first labelled after capture)
    max_variants=96,       # cap of plan.build_variants
    cell="synth",          # meta["cell"]
)
TABLE_DEFAULTS = dict(rho_range=(0.02, 0.4), sizes=(20.0, 50.0))


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    return x


def _params(kw, defaults):
    unknown = set(kw) - set(defaults)
    if unknown:
        raise TypeError("unknown synthetic parameters {}".format(sorted(unknown)))
    P = dict(defaults, **kw)
    if P["mode"] not in ("step", "persistent", "stateless"):
        raise ValueError("mode must be step, persistent or stateless, got {!r}".format(P["mode"]))
    P["lam_shift"] = float(P["lam"]) if P["lam_shift"] is None else float(P["lam_shift"])
    ptrue = dict(P_TRUE)
    ptrue.update(P["p_true"] or {})
    P["p_true"] = ptrue
    objn = dict(OBJNESS)
    objn.update(P["objness"] or {})
    P["objness"] = objn
    P["ks"] = tuple(sorted(set(int(k) for k in P["ks"])))
    P["control_ks"] = tuple(int(k) for k in P["control_ks"])
    arms = ["sync"] + [str(a) for a in P["arms"] if str(a) != "sync"]
    for a in arms:
        schema.arm_code(a)  # unknown names raise KeyError
    if P["mode"] == "persistent":  # streams: sync and lag, withheld per stream; no translation arms
        arms = [a for a in arms if a in ("sync", "lag", "withheld")]
    P["arms"] = tuple(dict.fromkeys(arms))
    return P


def p_true_of(ptrue, arm, k):
    """True-class probability of an arm (lag and paste_app by k)."""
    if arm in ("lag", "paste_app"):
        v = ptrue["lag"]
        if isinstance(v, (list, tuple)):
            return float(v[min(max(int(k), 1), len(v)) - 1])
        return float(v)
    if arm in ptrue:
        return float(ptrue[arm])
    return float(ptrue["sync"])


def class_probs(ptrue, arm, k, cls, C):
    p = np.full(C, (1.0 - p_true_of(ptrue, arm, k)) / max(C - 1, 1), dtype=np.float64)
    p[int(cls)] = p_true_of(ptrue, arm, k)
    return p


def objness_of(objn, arm, obj):
    return float(objn.get(arm, objn["default"])) * (1.0 - 0.001 * (int(obj) % 50))


def _logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _sig(x):
    x = np.clip(np.asarray(x, dtype=np.float64), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x))


def cxcywh_to_xyxy(b):
    b = np.asarray(b, dtype=np.float32).reshape(-1, 4)
    return np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1)


def _iou_one(b, bs):
    ix = np.clip(np.minimum(b[2], bs[:, 2]) - np.maximum(b[0], bs[:, 0]), 0, None)
    iy = np.clip(np.minimum(b[3], bs[:, 3]) - np.maximum(b[1], bs[:, 1]), 0, None)
    inter = ix * iy
    area = (b[2] - b[0]) * (b[3] - b[1]) + (bs[:, 2] - bs[:, 0]) * (bs[:, 3] - bs[:, 1]) - inter
    return inter / np.maximum(area, 1e-9)


def yolox_post(box, obj_logit, cls_logit, conf=YOLOX_CONF, nms_thr=YOLOX_NMS):
    """The ERA-Det and FAOD rule on one pass: keep obj x max_c cls >= conf, class-wise greedy NMS at nms_thr on
    obj x cls. Returns {"index", "box" (xyxy float32), "score" (class confidence, the stored score), "cls"} in
    descending ranking score."""
    box = np.asarray(box, dtype=np.float32).reshape(-1, 4)
    obj = _sig(np.asarray(obj_logit, dtype=np.float32).reshape(-1))
    cl = np.asarray(cls_logit, dtype=np.float32)
    cl = _sig(cl if cl.ndim == 2 else cl.reshape(len(box), -1))
    cc = cl.max(1) if cl.shape[1] else np.zeros(len(box))
    cp = cl.argmax(1) if cl.shape[1] else np.zeros(len(box), np.int64)
    rank = obj * cc
    cand = np.nonzero(rank >= conf)[0]
    order = cand[np.argsort(-rank[cand], kind="stable")]
    xyxy = cxcywh_to_xyxy(box).astype(np.float64)
    keep = []
    for q in order:
        same = [p for p in keep if cp[p] == cp[q]]
        if same and np.any(_iou_one(xyxy[q], xyxy[same]) > nms_thr):
            continue
        keep.append(int(q))
    keep = np.asarray(keep, dtype=np.int64)
    return {"index": keep, "box": xyxy[keep].astype(np.float32).reshape(-1, 4),
            "score": cc[keep].astype(np.float32), "cls": cp[keep].astype(np.int64)}


def grid_layout(hw, strides=STRIDES):
    H, W = int(hw[0]), int(hw[1])
    grid_hw = [[-(-H // s), -(-W // s)] for s in strides]
    off = [0]
    for gh, gw in grid_hw:
        off.append(off[-1] + gh * gw)
    return {"strides": list(strides), "grid_hw": grid_hw, "level_offsets": off[:-1], "num_anchors": off[-1]}


def _unit(v):
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    out = np.where(n > 1e-12, v / np.maximum(n, 1e-12), 0.0)
    if out.ndim == 2:
        out[n[:, 0] <= 1e-12] = (1.0, 0.0)
    return out


def _base_centres(P, passes, c, vel, drng):
    """Centres of every object at t under every base pass, drawn in canonical pass order (always all draws)."""
    nt = len(c)
    u = _unit(vel)
    out = {}
    for arm, k in passes:
        e = drng.normal(0.0, 1.0, (nt, 2))
        if arm == "sync":
            cp = c + P["noise_px"] * e
        elif arm == "lag":
            dk = vel * k
            sc = drng.normal(0.0, 1.0, (nt, 2))
            jump = drng.random(nt) < P["jump_frac"]
            cp = c - P["lam"] * dk + P["noise_px"] * e + P["scatter_px"] * sc
            cp[jump] = (c - dk + P["noise_px"] * e)[jump]
        elif arm == "withheld":
            cp = c + P["bias_wh"] * u + P["sigma_e"] * e
        elif arm == "events_withheld":
            cp = c + P["sigma_r"] * e
        else:
            raise ValueError("not a base pass: {}".format(arm))
        out[(arm, int(k))] = cp
    return out


def _frame_anchors(P, passes, grid, lab_boxes, objs, cls_t, cent, xrng, C):
    """Anchors of one decision time: flat (N,), level (N,), box (N, P, 4), cls (N, P, C) and obj (N, P) logits
    (float16-rounded, as float32)."""
    H, W = int(P["hw"][0]), int(P["hw"][1])
    offs = grid["level_offsets"]
    nP = len(passes)
    claims = {}
    for r, b in enumerate(lab_boxes):
        cells, prim = candidates.yolox_cells(b, grid["grid_hw"], strides=grid["strides"])
        score = objness_of(P["objness"], "sync", objs[r]) * p_true_of(P["p_true"], "sync", 0)
        for lv, _gy, _gx, flat in cells:
            key = (0 if lv == prim else 1, -score, r)
            if flat not in claims or key < claims[flat][0]:
                claims[flat] = (key, r, lv, lv == prim)
    entries = []
    for flat, (_, r, lv, prim) in claims.items():
        w, h = float(lab_boxes[r][2] - lab_boxes[r][0]), float(lab_boxes[r][3] - lab_boxes[r][1])
        bx = np.zeros((nP, 4))
        cl = np.zeros((nP, C))
        ob = np.zeros(nP)
        for pi, (arm, k) in enumerate(passes):
            cp = cent[(arm, k)][r]
            bx[pi] = (cp[0], cp[1], w, h)
            cl[pi] = _logit(class_probs(P["p_true"], arm, k, cls_t[r], C))
            ob[pi] = _logit(objness_of(P["objness"], arm, objs[r]) if prim else 0.05)
        entries.append((flat, lv, bx, cl, ob))
    used = set(claims)
    level0 = grid["grid_hw"][0][0] * grid["grid_hw"][0][1]
    for _ in range(int(P["fp_per_frame"])):  # false positive: the same box in every pass
        cx, cy = xrng.uniform(20, W - 20), xrng.uniform(20, H - 20)
        w, h = xrng.uniform(16, 30), xrng.uniform(16, 30)
        gx = min(int(cx // grid["strides"][0]), grid["grid_hw"][0][1] - 1)
        gy = min(int(cy // grid["strides"][0]), grid["grid_hw"][0][0] - 1)
        flat = gy * grid["grid_hw"][0][1] + gx
        while flat in used:
            flat = int(xrng.integers(0, level0))
        used.add(flat)
        cl = np.full(C, _logit(0.02))
        cl[0] = _logit(0.2)
        entries.append((flat, 0, np.tile([cx, cy, w, h], (nP, 1)), np.tile(cl, (nP, 1)), np.full(nP, _logit(0.9))))
    total = grid["num_anchors"]
    n_bg = 0
    while n_bg < N_BACKGROUND:  # background anchors below the threshold in every pass
        flat = int(xrng.integers(0, total))
        if flat in used:
            continue
        used.add(flat)
        lv = int(np.searchsorted(offs, flat, side="right") - 1)
        bx = np.stack([xrng.uniform(0, W, nP), xrng.uniform(0, H, nP), xrng.uniform(8, 40, nP),
                       xrng.uniform(8, 40, nP)], 1)
        entries.append((flat, lv, bx, np.full((nP, C), _logit(0.05)), np.full(nP, _logit(0.05))))
        n_bg += 1
    entries.sort(key=lambda e: e[0])
    n = len(entries)
    flat = np.array([e[0] for e in entries], dtype=np.int32)
    level = np.array([e[1] for e in entries], dtype=np.int8)
    box = np.array([e[2] for e in entries], dtype=np.float32).reshape(n, nP, 4)
    cls = np.array([e[3] for e in entries], dtype=np.float16).astype(np.float32).reshape(n, nP, C)
    obj = np.array([e[4] for e in entries], dtype=np.float16).astype(np.float32).reshape(n, nP)
    return flat, level, box, cls, obj


def synth_recording(rec, rng, **kw):
    """One synthetic shard (dict of arrays plus parsed meta, as schema.load_shard returns it). Keywords: DEFAULTS;
    meta["synth_truth"] records every parameter and the objects' starts, velocities, sizes, classes and births."""
    P = _params(kw, DEFAULTS)
    mode, arms, ks = P["mode"], P["arms"], P["ks"]
    H, W = int(P["hw"][0]), int(P["hw"][1])
    C, T, iv, n = int(P["num_classes"]), int(P["T"]), int(P["interval_us"]), int(P["n_obj"])
    t_us = np.arange(T, dtype=np.int64) * iv
    # geometry and labels: the generator passed in
    starts = np.stack([rng.uniform(60, W - 60, n), rng.uniform(60, H - 60, n)], 1)
    vel = rng.normal(0.0, 1.5, (n, 2))
    size = rng.uniform(20.0, 50.0, n)
    aspect = rng.uniform(0.8, 1.25, n)
    wh = np.stack([size * aspect, size / aspect], 1)
    born = rng.random(n) < float(P["birth_frac"])
    first_dec = int(np.ceil(SKIP_FIRST_US / max(iv, 1)))
    birth = np.where(born, rng.integers(first_dec, max(first_dec + 1, T // 2), n), 0)
    jit = rng.normal(0.0, 1.0, (T, n, 2)) * float(P["jitter_px"])
    base_seed = int(rng.integers(0, 2 ** 62))
    drng = np.random.default_rng([base_seed, int(P["seed_offset"])])
    xrng = np.random.default_rng([base_seed, int(P["seed_offset"]), 1])
    true_c = starts[None] + vel[None] * np.arange(T, dtype=np.float64)[:, None, None]
    boxes, cls_l, trk = [], [], []
    for i in range(T):
        bt = np.concatenate([true_c[i] - wh / 2, true_c[i] + wh / 2], 1)
        ok = (bt[:, 0] > 2) & (bt[:, 1] > 2) & (bt[:, 2] < W - 2) & (bt[:, 3] < H - 2) & (i >= birth)
        idx = np.nonzero(ok)[0]
        lc = true_c[i, idx] + jit[i, idx]
        boxes.append(np.concatenate([lc - wh[idx] / 2, lc + wh[idx] / 2], 1))
        cls_l.append(idx % C)
        trk.append(idx)
    labels = schema.make_labels(t_us, boxes, cls_l, trk if P["give_tracks"] else None, frame_us=t_us)
    true_track = np.concatenate(trk).astype(np.int64) if trk else np.zeros(0, np.int64)
    kmax = max(ks) if ks else 0
    decisions = plan.decision_times(t_us, t_us, kmax=kmax, skip_first_us=SKIP_FIRST_US)
    labels["frame_idx"] = np.arange(T, dtype=np.int32)
    labels["eval"] = np.ones(len(labels["t_idx"]), dtype=np.int8)
    dec = np.zeros(T, dtype=np.int8)
    for i, _ in decisions:
        dec[i] = 1
    labels["decision"] = dec
    tindex = plan.TrackIndex(labels["t_idx"], true_track, labels["box"])
    plan_arms = tuple(a for a in arms if not (mode == "persistent" and a == "withheld"))
    cfg = dict(plan.DEFAULT, arms=plan_arms, ks=ks, control_ks=P["control_ks"], max_variants=int(P["max_variants"]),
               skip_first_us=SKIP_FIRST_US)
    passes = schema.canonical_passes(arms, ks, mode)
    grid = grid_layout((H, W))
    rule = probecommon.anchor_rule("yolox", YOLOX_CONF, YOLOX_NMS)
    extras = bool(P["with_dets"]) or bool(P["with_anchors"])
    truth = dict(_jsonable({k: v for k, v in P.items()}), base_seed=base_seed,
                 objects=[dict(start=starts[o].tolist(), vel=vel[o].tolist(), w=float(wh[o, 0]), h=float(wh[o, 1]),
                               cls=int(o % C), birth=int(birth[o])) for o in range(n)])
    has_dropout_arms = any(a in arms for a in ("withheld", "events_withheld"))
    meta = dict(host="synth", dataset="synth", img_hw=[H, W], plan_hw=[H, W], frame_interval_us=iv, mode=mode,
                plan=_jsonable(cfg), stored_arms=[[schema.arm_code(a), int(k)] for a, k in passes] if P["with_dets"]
                else [], dropout=({"schema": probecommon.DROPOUT_SCHEMA, "host": "synth", "p_frame": 0.15,
                                   "p_events": 0.15} if has_dropout_arms else None),
                blank_frame=None, host_post=(dict(conf=YOLOX_CONF, nms=YOLOX_NMS, cmp=">=", score="obj*cls_max")
                                             if P["with_dets"] else None),
                count_only=False, seconds=0.0, decision_count=len(decisions), synth_truth=truth)
    w = schema.ShardWriter(P["cell"], rec, num_classes=C, meta=meta)
    if P["with_anchors"]:
        w.set_anchor_layout(passes, rule, {k: grid[k] for k in ("strides", "grid_hw", "level_offsets")})
    log = {}
    n_rows = 0
    n_var = 0
    nan = float("nan")
    for i, f in decisions:
        rows_at = np.nonzero(labels["t_idx"] == i)[0]
        objs = true_track[rows_at]
        lab_boxes = labels["box"][rows_at].astype(np.float64)
        cls_t = labels["cls"][rows_at].astype(np.int64)
        c = true_c[i, objs] if len(objs) else np.zeros((0, 2))
        v_obj = vel[objs] if len(objs) else np.zeros((0, 2))
        cent = _base_centres(P, passes, c, v_obj, drng)
        cand, lev = [], []
        for b in lab_boxes:
            cells, prim = candidates.yolox_cells(b, grid["grid_hw"], strides=grid["strides"])
            cand.append(cells[prim][3])
            lev.append(prim)
        vs, vlog = plan.build_variants(rec, i, f, t_us, t_us, labels["row"][rows_at], lab_boxes, objs, tindex,
                                       (H, W), cfg)
        if mode == "persistent" and "withheld" in arms:
            rows_sync = list(vs[0]["rows"]) if vs and vs[0]["arm"] == "sync" else []
            wh_vs = [dict(arm="withheld", k=int(kw_), frame_index=-1, shift=(0.0, 0.0), paste=None,
                          rows=list(rows_sync)) for kw_ in (0,) + tuple(ks)]
            vs = vs[:1] + wh_vs + vs[1:]
            for v in wh_vs:
                probecommon.log_add(vlog, "planned", "withheld", v["k"])
        for key, val in vlog.items():
            log[key] = log.get(key, 0) + int(val)
        n_var += len(vs)
        for v in vs:
            arm, k = v["arm"], int(v["k"])
            code = schema.ARMS[arm]
            fi = int(v["frame_index"])
            probecommon.log_add(log, "run", arm, k)
            for r in v["rows"]:
                r = int(r)
                li = rows_at[r]
                o = int(objs[r])
                if (arm, k) in cent:
                    cp = cent[(arm, k)][r]
                else:
                    e = drng.normal(0.0, P["noise_px"], 2)
                    if arm in schema.TRANSLATION_ARMS:
                        cp = c[r] + P["lam_shift"] * np.asarray(v["shift"], dtype=np.float64) + e
                    elif arm == "paste_disp":
                        cp = c[r] + P["lam_shift"] * np.asarray(v["paste"]["disp"], dtype=np.float64) + e
                    else:  # paste_app: appearance only
                        cp = c[r] + e
                b = lab_boxes[r]
                w.add(class_probs(P["p_true"], arm, k, cls_t[r], C), t_idx=i, t_us=int(t_us[i]),
                      obj=int(labels["row"][li]), arm=code, k=k, frame_us=int(t_us[fi]) if fi >= 0 else -1,
                      ref_us=int(t_us[f - k]) if k > 0 else -1, shift=tuple(float(x) for x in v["shift"]),
                      cand=int(cand[r]), cand_level=int(lev[r]),
                      box=[float(cp[0]), float(cp[1]), float(b[2] - b[0]), float(b[3] - b[1])],
                      objness=objness_of(P["objness"], arm, o), gR=nan)
                n_rows += 1
        if extras:
            flat, level, abox, acls, aobj = _frame_anchors(P, passes, grid, lab_boxes, objs, cls_t, cent, xrng, C)
            if P["with_dets"]:
                for pi, (arm, k) in enumerate(passes):
                    d = yolox_post(abox[:, pi], aobj[:, pi], acls[:, pi])
                    w.add_dets(i, d["box"], d["score"], d["cls"], arm=arm, k=k)
            if P["with_anchors"]:
                w.add_anchors(i, flat, level, abox, acls, aobj, np.ones((len(flat), len(passes)), dtype=bool))
    log.update(variants=log.get("variants", 0) + n_var, forwards=n_var, rows=n_rows)
    w.meta["log"] = log
    arrs = w.arrays(labels)
    out = {k: v for k, v in arrs.items() if k != "meta"}
    out["meta"] = json.loads(str(arrs["meta"]))
    return out


def rec_name(i):
    return "rec{}_test_{}".format(int(i), CONDITIONS[int(i) % len(CONDITIONS)])


def synth_cell(cell, n_rec, seed, **kw):
    """Shards of n_rec recordings named rec0_test_normal, rec1_test_low_light, rec2_test_motion_blur, rec3_... (the
    conditions in turn). Recording i draws its geometry from default_rng([seed, i])."""
    kw = dict(kw)
    kw["cell"] = cell
    return [synth_recording(rec_name(i), np.random.default_rng([int(seed), i]), **kw) for i in range(int(n_rec))]


def write_shards(shards, root, cell):
    """Write shards to <root>/<cell>/<rec>.npz through guard.atomic_save_npz (callers set P11_LOCAL_TEST=1 off the
    server); an existing file is never overwritten (guard.GuardError). Returns the paths."""
    paths = []
    for sh in shards:
        meta = dict(sh["meta"], cell=cell)
        arrays = {k: v for k, v in sh.items() if k != "meta"}
        arrays["meta"] = np.asarray(json.dumps(meta))
        p = os.path.join(root, cell, _A.canonical_rec(meta["rec"]) + ".npz")
        paths.append(guard.atomic_save_npz(p, **arrays))
    return paths


def _regular_weights(ks, interval):
    """plan.fit_weights of a track with regular labels (offsets relative to the decision label) per lag."""
    T, i = 16, 10
    times = np.arange(T, dtype=np.int64) * int(interval)
    boxes = np.array([[10.0 * m, 0.0, 10.0 * m + 20.0, 20.0] for m in range(T)])
    ti = plan.TrackIndex(np.arange(T), np.zeros(T, np.int64), boxes)
    out = {}
    for k in ks:
        fw = plan.fit_weights(ti, times, i, i - k, 0, float(interval), k=k)
        out[k] = dict(now=(fw["now_idx"] - i, fw["now_w"]), old=(fw["old_idx"] - i, fw["old_w"]),
                      a=fw["a"], b=fw["b"], c=fw["c"])
    return out


def _sq_iou(e, s):
    """IoU of two s x s squares whose centres differ by e."""
    ox, oy = np.clip(s - np.abs(e[0]), 0, None), np.clip(s - np.abs(e[1]), 0, None)
    inter = ox * oy
    return float(inter / max(2 * s * s - inter, 1e-12))


def synth_table(n_rec, n_per_rec, seed, **kw):
    """A measured table (analysis.MEASURE_COLUMNS) drawn from the detector model above without shards.

    Each recording (names as synth_cell) holds n_per_rec object instances with size uniform on ``sizes`` and a
    displacement of rho_per_interval * s per frame interval in a random direction, rho_per_interval uniform on
    ``rho_range``. Label jitter enters exactly as in measure: the labels around t that the centre estimators use
    (plan.fit_weights on regular labels) and the label at t, the reference of the errors. Rows: lag and shift per k
    and the controls at control_ks for the arms listed (persistent mode: lag only); withheld (per stream lag on
    persistent cells) and events-withheld rows are attached as in analysis.measure. Not modelled: gR, cv_resid (nan);
    sizes do not change (dlogw, dlogh, dlog_s_true are 0); ev_support -1."""
    allowed = dict(DEFAULTS, **TABLE_DEFAULTS)
    P = _params(kw, allowed)
    mode, arms, ks = P["mode"], P["arms"], P["ks"]
    C, iv = int(P["num_classes"]), int(P["interval_us"])
    lam, lam_s, nz = float(P["lam"]), float(P["lam_shift"]), float(P["noise_px"])
    jit = float(P["jitter_px"])
    wts = _regular_weights(ks, iv)
    offs = sorted(set([0] + [int(m) for k in ks for m in np.concatenate([wts[k]["now"][0], wts[k]["old"][0]])]))
    pos = {m: q for q, m in enumerate(offs)}
    out_arms = []
    if "lag" in arms:
        out_arms.append("lag")
    if mode != "persistent":
        out_arms += [a for a in ("shift",) if a in arms]
        ctl = [a for a in schema.CONTROL_ARMS if a in arms]
    else:
        ctl = []
    ce = lambda arm, k: -float(np.log(p_true_of(P["p_true"], arm, k)))  # noqa: E731
    pres = lambda arm: float(P["objness"].get(arm, P["objness"]["default"]))  # noqa: E731
    has_wh, has_ew = "withheld" in arms, ("events_withheld" in arms and mode != "persistent")
    cols = {c: [] for c in _A.MEASURE_COLUMNS}
    nan = float("nan")
    for r in range(int(n_rec)):
        rng = np.random.default_rng([int(seed), r])
        rec = rec_name(r)
        s_all = rng.uniform(P["sizes"][0], P["sizes"][1], n_per_rec)
        rho_all = rng.uniform(P["rho_range"][0], P["rho_range"][1], n_per_rec)
        ang = rng.uniform(0, 2 * np.pi, n_per_rec)
        cls_all = rng.integers(0, C, n_per_rec)
        eps_all = rng.normal(0.0, 1.0, (n_per_rec, len(offs), 2)) * jit
        base_seed = int(rng.integers(0, 2 ** 62))
        drng = np.random.default_rng([base_seed, int(P["seed_offset"])])
        for q in range(n_per_rec):
            s, cls = float(s_all[q]), int(cls_all[q])
            vel = rho_all[q] * s * np.array([np.cos(ang[q]), np.sin(ang[q])])
            u_true = _unit(vel)
            eps = eps_all[q]
            eps_t = eps[pos[0]]
            # detector errors relative to the true centre (2-D), one draw per arm and lag
            e_sync = nz * drng.normal(0, 1, 2)
            e_lag = {}
            for k in ks:  # the same draws whatever scatter_px and jump_frac are
                en = nz * drng.normal(0, 1, 2)
                sc = P["scatter_px"] * drng.normal(0, 1, 2)
                jump = drng.random() < P["jump_frac"]
                e_lag[k] = (-vel * k + en) if jump else (-lam * vel * k + en + sc)
            wh_keys = ((0,) + tuple(ks)) if mode == "persistent" else (0,)
            e_wh = {kw_: P["bias_wh"] * u_true + P["sigma_e"] * drng.normal(0, 1, 2) for kw_ in wh_keys}
            e_ew = P["sigma_r"] * drng.normal(0, 1, 2)
            t_idx = 10 + q
            for k in ks:
                wk = wts[k]
                n_now = sum(wm * eps[pos[int(m)]] for m, wm in zip(wk["now"][0], wk["now"][1]))
                n_old = sum(wm * eps[pos[int(m)]] for m, wm in zip(wk["old"][0], wk["old"][1]))
                d_hat = vel * k + n_now - n_old
                dn = float(np.linalg.norm(d_hat))
                if dn < 1e-9:
                    continue
                u = d_hat / dn
                nh = np.array([-u[1], u[0]])
                row_arms = list(out_arms) + (ctl if k in P["control_ks"] else [])
                for arm in row_arms:
                    if arm == "lag":
                        e, q_shift = e_lag[k], np.zeros(2)
                    else:
                        if arm in ("shift", "paste_disp"):
                            q_shift = -d_hat
                        elif arm == "shift_rand":
                            phi = drng.uniform(0, 2 * np.pi)
                            q_shift = dn * np.array([np.cos(phi), np.sin(phi)])
                        elif arm == "shift_cross":
                            q_shift = dn * nh
                        elif arm == "shift_away":
                            q_shift = d_hat
                        else:  # paste_app
                            q_shift = np.zeros(2)
                        e = lam_s * q_shift + nz * drng.normal(0, 1, 2)
                    ea, e0 = e - eps_t, e_sync - eps_t  # errors relative to the label at t
                    par, par_sync = float(ea @ u), float(e0 @ u)
                    c_ce = ce(arm, k) if arm in ("lag", "paste_app") else ce("sync", 0)
                    row = dict(rec=rec, t_idx=t_idx, obj=0, cls=cls, k=k, arm=schema.ARMS[arm], t_us=t_idx * iv,
                               d=dn, s=s, rho=dn / s, rho_int=dn / s / k, dt_ms=k * iv / 1000.0,
                               speed=dn / (k * iv / 1000.0), par=par, perp=float(ea @ nh), par_sync=par_sync,
                               perp_sync=float(e0 @ nh), dlogw=0.0, dlogh=0.0, ce=c_ce, ce_sync=ce("sync", 0),
                               pres=pres(arm), pres_sync=pres("sync"), par_lfo=float((e - n_now) @ u),
                               par_sync_lfo=float((e_sync - n_now) @ u), gR=nan, gR_sync=nan,
                               shift_par=float(q_shift @ u), a=wk["a"], b=wk["b"], c=wk["c"], dlog_s_true=0.0,
                               cv_resid=nan, iou=_sq_iou(ea, s), iou_sync=_sq_iou(e0, s), cse=float(ea @ ea),
                               cse_sync=float(e0 @ e0), ev_support=-1)
                    if "lag" in arms and 1 in e_lag:
                        e1 = e_lag[1] - eps_t
                        row.update(par_ref1=float(e1 @ u), perp_ref1=float(e1 @ nh), ce_ref1=ce("lag", 1))
                    else:
                        row.update(par_ref1=nan, perp_ref1=nan, ce_ref1=nan)
                    if has_wh:
                        ew_k = e_wh[k if mode == "persistent" else 0] - eps_t  # contract 4.1: k_w = k or 0
                        ew_0 = e_wh[0] - eps_t
                        par_wh = float(ew_k @ u)
                        row.update(par_wh=par_wh, perp_wh=float(ew_k @ nh), ce_wh=ce("withheld", 0),
                                   pres_wh=pres("withheld"), v_box=par_wh ** 2 - par ** 2,
                                   v0=float(ew_0 @ u) ** 2 - par_sync ** 2, v_id=ce("withheld", 0) - c_ce,
                                   v_id0=ce("withheld", 0) - ce("sync", 0))
                    else:
                        row.update(par_wh=nan, perp_wh=nan, ce_wh=nan, pres_wh=nan, v_box=nan, v0=nan, v_id=nan,
                                   v_id0=nan)
                    if has_ew:
                        ee = e_ew - eps_t
                        row.update(par_ew=float(ee @ u), perp_ew=float(ee @ nh), ce_ew=ce("events_withheld", 0),
                                   pres_ew=pres("events_withheld"))
                    else:
                        row.update(par_ew=nan, perp_ew=nan, ce_ew=nan, pres_ew=nan)
                    for col in _A.MEASURE_COLUMNS:
                        cols[col].append(row[col])
    return _A._finish(cols, _A.MEASURE_COLUMNS, {"_skipped": {}, "_track_source": "synth", "_cell": P["cell"],
                                                  "_mode": mode})
