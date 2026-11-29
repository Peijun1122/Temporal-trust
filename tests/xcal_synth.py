"""Synthetic p11.v2 shards with planted timing truths for the xcal self-test (WP-A helper of tests/selftest_xcal.py;
not a self-test itself; numpy only, no detector, no torch).

Use (the self-test imports it; nothing runs on import):
    from tests import xcal_synth
    shards = xcal_synth.synth_cell("x_cafr_fix2_s0", 8, 7, lam=0.25, mu=2, b_w=1.5, stride=2)
    paths = xcal_synth.write_shards(shards, root, "x_cafr_fix2_s0")   # p11.guard; P11_LOCAL_TEST=1 off the server

Scene. n_obj object slots per recording; each slot holds a sequence of constant-velocity objects ("lives"): a life
starts at a uniform interior point with size s (sqrt(w h), uniform on size_range, aspect on aspect_range: w = s a,
h = s / a), a per-frame displacement v1 = rho s (cos a, sin a) with rho uniform on rho_range and an angle a uniform on
angle_range (radians; default the full circle), and ends when its box leaves the image (2 px margin); the slot then
starts a new life. Labels exist at every frame (label index = frame
index, PKU-like); the label box of a visible life is centred at x + j, j ~ N(0, jitter_px^2) per axis; lab_track =
life id with give_tracks, else -1 (p11.analysis then associates the labels itself). Decision times: plan.decision_times
(skip_first_us, kmax = max(ks)), every stride-th; meta['stride'] = stride.

Detector model (contract section 13), x = true centre at the decision frame, u = v1 / |v1|, per-axis noise:
  fused box at frame age k (sync k = 0; lag k; persistent mode: stream k)   x - lam_k (k - mu) v1 + N(0, noise_px^2)
  withheld (persistent: one independent draw per stream)                    x + b_w u + N(0, noise_wh_px^2)
  events_withheld (step and stateless only)                                 x + N(0, noise_ew_px^2)
lam is a number or a list over k = 1..K (age 0 uses the k = 1 entry); mu is the internal delay in frames; b_w the
withheld clock offset in px along the motion. Candidate rows (the probes' prediction-blind readout that
analysis.measure reads) use the same base centres as the detections (box = centre with the label w and h, as
tests/synth.py does), unless readout_cap is set: then a readout row follows its pass's displacement from the true
centre (frame shift lam_k (k - mu) v1, or b_w u) only while that displacement is at most readout_cap object sizes
(s = sqrt(w h)); beyond it the readout stays at the current position (true centre plus the same noise draw), as a real
probe's readout at the cell or anchor of the current label does when the detector places the object at the old
position through another cell. The det_* boxes always follow fully. Detections of every base pass at every decision
time go through ShardWriter.add_dets (empty passes included): each visible object is dropped with probability p_drop,
gets a cross-class duplicate (offset 0.3 px, half the score) with probability dup_prob, and fp_per_frame false
positives (score fp_score, class 0, the same box in every pass) are added. Scores per arm (SCORES or score=) minus
0.001 (life % 50) break ties.

HIGH_TRUST: preset of the high-frame-trust cells of contract version 3 (lam 0.95, square boxes of 18-26 px, per-frame
rho 0.22-0.5, readout truncated at 0.3 object sizes): with mu = 2 the synchronous box leads the label by
1.9 rho s, i.e. 0.42 to 0.95 object sizes, so greedy IoU >= 0.5 with the label loses it, and the readout lambda_lab
and sync lag are truncated while the det_* boxes follow.

Truths in meta['synth_truth']: every parameter, base_seed, lives (start, v1, w, h, cls, f0, f1), lambda_lab_expected
per k ((lam_k (k - mu) + lam_0 mu) / k; the detection boxes, and the readout without readout_cap), mu_ms, sync_lead_ms
(lam_0 mu T), b_w, L_w_expected_px (-b_w), interval_ms.
"""
import json
import os

import numpy as np

from p11 import analysis as _A
from p11 import candidates, guard, plan, schema

CONDITIONS = ("normal", "low_light", "motion_blur")
STRIDES = (8, 16, 32)
SCORES = {"sync": 0.8, "lag": 0.75, "withheld": 0.6, "events_withheld": 0.8}
DEFAULTS = dict(
    n_obj=8, T=150, interval_us=40_000, hw=(260, 346), num_classes=3, stride=1, ks=(1, 2, 3, 4), mode="step",
    arms=("sync", "lag", "withheld", "events_withheld"), size_range=(10.0, 25.0), aspect_range=(0.8, 1.25),
    rho_range=(0.05, 0.32), angle_range=(0.0, 2.0 * np.pi), margin_px=30.0, lam=0.4, mu=0.0, b_w=0.0, noise_px=0.5,
    noise_wh_px=None,
    noise_ew_px=None, jitter_px=0.0, p_drop=0.0, fp_per_frame=1, fp_score=0.2, dup_prob=0.0, score=None,
    give_tracks=True, skip_first_us=200_000, min_box_px=5.0, cell="xsynth", dataset="pku", host="synth",
    readout_cap=None,
)
HIGH_TRUST = dict(lam=0.95, rho_range=(0.22, 0.5), size_range=(18.0, 26.0), aspect_range=(1.0, 1.0), readout_cap=0.3)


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


def _params(kw):
    unknown = set(kw) - set(DEFAULTS)
    if unknown:
        raise TypeError("unknown synthetic parameters {}".format(sorted(unknown)))
    P = dict(DEFAULTS, **kw)
    if P["mode"] not in ("step", "persistent", "stateless"):
        raise ValueError("mode must be step, persistent or stateless, got {!r}".format(P["mode"]))
    P["ks"] = tuple(sorted(set(int(k) for k in P["ks"])))
    if not P["ks"] or P["ks"][0] < 1:
        raise ValueError("ks must be lags >= 1")
    if isinstance(P["lam"], (list, tuple)):
        if len(P["lam"]) < max(P["ks"]):
            raise ValueError("a per-k lam needs one value for every k = 1..{}".format(max(P["ks"])))
        P["lam"] = [float(x) for x in P["lam"]]
    else:
        P["lam"] = float(P["lam"])
    arms = ["sync"] + [str(a) for a in P["arms"] if str(a) != "sync"]
    for a in arms:
        if a not in schema.BASE_ARMS:
            raise ValueError("xcal_synth makes base passes only, got arm {!r}".format(a))
    if P["mode"] == "persistent":
        arms = [a for a in arms if a in ("sync", "lag", "withheld")]
    P["arms"] = tuple(dict.fromkeys(arms))
    P["noise_wh_px"] = float(P["noise_px"] if P["noise_wh_px"] is None else P["noise_wh_px"])
    P["noise_ew_px"] = float(P["noise_px"] if P["noise_ew_px"] is None else P["noise_ew_px"])
    if P["readout_cap"] is not None:
        P["readout_cap"] = float(P["readout_cap"])
        if not P["readout_cap"] >= 0.0:
            raise ValueError("readout_cap must be None or >= 0 (object sizes), got {!r}".format(P["readout_cap"]))
    sc = dict(SCORES)
    sc.update(P["score"] or {})
    P["score"] = sc
    return P


def lam_of(P, k):
    """Frame trust at age k (age 0 uses the k = 1 value of a per-k list)."""
    lam = P["lam"]
    if isinstance(lam, list):
        return float(lam[max(int(k), 1) - 1])
    return float(lam)


def _inside(c, w, h, W, H, m=2.0):
    return (c[0] - w / 2 > m) and (c[1] - h / 2 > m) and (c[0] + w / 2 < W - m) and (c[1] + h / 2 < H - m)


def _lives(P, rng):
    """Object lives of one recording (geometry stream)."""
    H, W = float(P["hw"][0]), float(P["hw"][1])
    T, C, mg = int(P["T"]), int(P["num_classes"]), float(P["margin_px"])
    lives = []
    for slot in range(int(P["n_obj"])):
        f = 0
        while f < T:
            s = rng.uniform(*P["size_range"])
            asp = rng.uniform(*P["aspect_range"])
            w, h = s * asp, s / asp
            rho = rng.uniform(*P["rho_range"])
            ang = rng.uniform(float(P["angle_range"][0]), float(P["angle_range"][1]))
            v1 = rho * s * np.array([np.cos(ang), np.sin(ang)])
            start = np.array([rng.uniform(mg, W - mg), rng.uniform(mg, H - mg)])
            g = f
            while g < T and _inside(start + (g - f) * v1, w, h, W, H):
                g += 1
            if g == f:
                f += 1
                continue
            lives.append(dict(id=len(lives), slot=slot, f0=f, f1=g, start=start, v1=v1, w=float(w), h=float(h),
                              cls=len(lives) % C, rho=float(rho), s=float(s)))
            f = g
    return lives


def synth_recording(rec, rng, **kw):
    """One synthetic shard (dict of arrays plus parsed meta, as schema.load_shard returns it)."""
    P = _params(kw)
    mode, arms, ks = P["mode"], P["arms"], P["ks"]
    H, W = int(P["hw"][0]), int(P["hw"][1])
    C, T, iv = int(P["num_classes"]), int(P["T"]), int(P["interval_us"])
    t_us = np.arange(T, dtype=np.int64) * iv
    lives = _lives(P, rng)
    jit_seed = int(rng.integers(0, 2 ** 62))
    base_seed = int(rng.integers(0, 2 ** 62))
    jrng = np.random.default_rng([jit_seed, 0])
    drng = np.random.default_rng([base_seed, 1])
    xrng = np.random.default_rng([base_seed, 2])
    # labels at every frame: visible lives in id order
    vis = [[] for _ in range(T)]
    for L in lives:
        for f in range(L["f0"], L["f1"]):
            vis[f].append(L["id"])
    boxes, cls_l, trk, true_c = [], [], [], []
    for f in range(T):
        ids = vis[f]
        xs = np.array([lives[i]["start"] + (f - lives[i]["f0"]) * lives[i]["v1"] for i in ids]).reshape(-1, 2)
        wh = np.array([[lives[i]["w"], lives[i]["h"]] for i in ids]).reshape(-1, 2)
        lc = xs + jrng.normal(0.0, 1.0, xs.shape) * float(P["jitter_px"])
        boxes.append(np.concatenate([lc - wh / 2, lc + wh / 2], 1))
        cls_l.append(np.array([lives[i]["cls"] for i in ids], dtype=np.int64))
        trk.append(np.array(ids, dtype=np.int64))
        true_c.append(xs)
    labels = schema.make_labels(t_us, boxes, cls_l, trk if P["give_tracks"] else None, frame_us=t_us)
    decisions = plan.decision_times(t_us, t_us, kmax=max(ks), skip_first_us=int(P["skip_first_us"]),
                                    stride=int(P["stride"]))
    labels["frame_idx"] = np.arange(T, dtype=np.int32)
    labels["eval"] = np.ones(len(labels["t_idx"]), dtype=np.int8)
    dec = np.zeros(T, dtype=np.int8)
    for i, _ in decisions:
        dec[i] = 1
    labels["decision"] = dec
    passes = schema.canonical_passes(arms, ks, mode)
    grid_hw = [[-(-H // s), -(-W // s)] for s in STRIDES]
    lam0 = lam_of(P, 0)
    mu, b_w = float(P["mu"]), float(P["b_w"])
    truth = dict(_jsonable(P), base_seed=base_seed, interval_ms=iv / 1000.0,
                 lives=[dict(id=L["id"], start=L["start"].tolist(), v1=L["v1"].tolist(), w=L["w"], h=L["h"],
                             cls=L["cls"], f0=L["f0"], f1=L["f1"], rho=L["rho"], s=L["s"]) for L in lives],
                 lambda_lab_expected={str(k): (lam_of(P, k) * (k - mu) + lam0 * mu) / k for k in ks},
                 mu_ms=mu * iv / 1000.0, sync_lead_ms=lam0 * mu * iv / 1000.0, b_w=b_w, L_w_expected_px=-b_w)
    meta = dict(host=P["host"], dataset=P["dataset"], img_hw=[H, W], plan_hw=[H, W], frame_interval_us=iv, mode=mode,
                stride=int(P["stride"]), ks=list(ks),
                plan=dict(ks=list(ks), arms=list(arms), stride=int(P["stride"]),
                          skip_first_us=int(P["skip_first_us"]), tol_us=2000, min_box_px=float(P["min_box_px"])),
                stored_arms=[[schema.arm_code(a), int(k)] for a, k in passes],
                host_post=dict(conf=0.1, nms=0.45, cmp=">=", score="synth"), dropout=None, blank_frame=None,
                count_only=False, seconds=0.0, decision_count=len(decisions), synth_truth=truth)
    w = schema.ShardWriter(P["cell"], rec, num_classes=C, meta=meta)
    nan = float("nan")
    for i, f in decisions:
        rows_at = np.nonzero(labels["t_idx"] == i)[0]
        ids = trk[i]
        n = len(ids)
        x = true_c[i]
        v1 = np.array([lives[j]["v1"] for j in ids]).reshape(-1, 2)
        nrm = np.linalg.norm(v1, axis=1, keepdims=True)
        u = np.where(nrm > 1e-12, v1 / np.maximum(nrm, 1e-12), 0.0)
        lab_boxes = labels["box"][rows_at].astype(np.float64)
        s_obj = np.array([np.sqrt(lives[j]["w"] * lives[j]["h"]) for j in ids]).reshape(-1)
        cent, readout = {}, {}
        for arm, k in passes:  # always the same draws, whatever the parameters
            e = drng.normal(0.0, 1.0, (n, 2))
            if arm == "sync":
                b0, nz = x - lam0 * (0.0 - mu) * v1, P["noise_px"] * e
            elif arm == "lag":
                b0, nz = x - lam_of(P, k) * (k - mu) * v1, P["noise_px"] * e
            elif arm == "withheld":
                b0, nz = x + b_w * u, P["noise_wh_px"] * e
            else:
                b0, nz = x, P["noise_ew_px"] * e
            cent[(arm, k)] = b0 + nz
            readout[(arm, k)] = cent[(arm, k)]
            if P["readout_cap"] is not None and n:
                far = np.linalg.norm(b0 - x, axis=1) > P["readout_cap"] * s_obj
                readout[(arm, k)] = np.where(far[:, None], x + nz, cent[(arm, k)])
        cand, lev = [], []
        for b in lab_boxes:
            cells, prim = candidates.yolox_cells(b, grid_hw, strides=STRIDES)
            cand.append(cells[prim][3])
            lev.append(prim)
        readable = [r for r in range(n) if (lab_boxes[r, 2] - lab_boxes[r, 0]) >= P["min_box_px"]
                    and (lab_boxes[r, 3] - lab_boxes[r, 1]) >= P["min_box_px"]]
        for arm, k in passes:
            code = schema.ARMS[arm]
            if arm == "lag":
                fi = max(0, f - k) if mode == "persistent" else f - k
            elif arm == "withheld":
                fi = -1
            else:
                fi = f
            p = np.full(C, 0.1 / max(C - 1, 1))
            for r in readable:
                cp = readout[(arm, k)][r]
                b = lab_boxes[r]
                pr = p.copy()
                pr[int(labels["cls"][rows_at[r]])] = 0.9
                w.add(pr, t_idx=i, t_us=int(t_us[i]), obj=int(labels["row"][rows_at[r]]), arm=code, k=int(k),
                      frame_us=int(t_us[fi]) if fi >= 0 else -1, ref_us=int(t_us[f - k]) if k > 0 else -1,
                      shift=(0.0, 0.0), cand=int(cand[r]), cand_level=int(lev[r]),
                      box=[float(cp[0]), float(cp[1]), float(b[2] - b[0]), float(b[3] - b[1])],
                      objness=0.9, gR=nan)
        fps = []
        for _ in range(int(P["fp_per_frame"])):  # false positives: the same box in every pass
            cx, cy = xrng.uniform(20, W - 20), xrng.uniform(20, H - 20)
            fw, fh = xrng.uniform(16, 30), xrng.uniform(16, 30)
            fps.append([cx - fw / 2, cy - fh / 2, cx + fw / 2, cy + fh / 2])
        for arm, k in passes:
            drop = drng.random(n) < float(P["p_drop"])
            dup = drng.random(n) < float(P["dup_prob"])
            bx, sc, cl = [], [], []
            for r in range(n):
                if drop[r]:
                    continue
                cp = cent[(arm, k)][r]
                hw_ = np.array([lives[ids[r]]["w"], lives[ids[r]]["h"]]) / 2.0
                s0 = P["score"][arm] - 0.001 * (int(ids[r]) % 50)
                c0 = int(lives[ids[r]]["cls"])
                bx.append(np.concatenate([cp - hw_, cp + hw_]))
                sc.append(s0)
                cl.append(c0)
                if dup[r]:
                    cq = cp + 0.3
                    bx.append(np.concatenate([cq - hw_, cq + hw_]))
                    sc.append(0.5 * s0)
                    cl.append((c0 + 1) % C)
            for fb in fps:
                bx.append(np.asarray(fb, dtype=np.float64))
                sc.append(float(P["fp_score"]))
                cl.append(0)
            w.add_dets(i, np.asarray(bx, dtype=np.float32).reshape(-1, 4), np.asarray(sc, dtype=np.float32),
                       np.asarray(cl, dtype=np.int64), arm=arm, k=int(k))
    arrs = w.arrays(labels)
    out = {k: v for k, v in arrs.items() if k != "meta"}
    out["meta"] = json.loads(str(arrs["meta"]))
    return out


def rec_name(i):
    return "rec{}_test_{}".format(int(i), CONDITIONS[int(i) % len(CONDITIONS)])


def synth_cell(cell, n_rec, seed, **kw):
    """Shards of n_rec recordings rec0_test_normal, rec1_test_low_light, ...; recording i draws from
    default_rng([seed, i])."""
    kw = dict(kw)
    kw["cell"] = cell
    return [synth_recording(rec_name(i), np.random.default_rng([int(seed), i]), **kw) for i in range(int(n_rec))]


def write_shards(shards, root, cell):
    """Write shards to <root>/<cell>/<canonical rec>.npz through guard.atomic_save_npz (never overwrites; set
    P11_LOCAL_TEST=1 off the server). Returns the paths."""
    paths = []
    for sh in shards:
        meta = dict(sh["meta"], cell=cell)
        arrays = {k: v for k, v in sh.items() if k != "meta"}
        arrays["meta"] = np.asarray(json.dumps(meta))
        p = os.path.join(root, cell, _A.canonical_rec(meta["rec"]) + ".npz")
        paths.append(guard.atomic_save_npz(p, **arrays))
    return paths
