"""Analysis C1 (2026-11-29): the trust of BEVFusion in each sensor when one input is stale (nuScenes val; criteria
blocks c1_v1 and c1_v2; xscripts/xc1_run.py; the shards come from hosts/bevfusion/probe_bevfusion.py).

Per keyframe and arm the probe stores BEVFusion's boxes in the keyframe LiDAR frame. With D the displacement the stale
input implies for an object (D = -v age; v its velocity, age the age of the stale sensor in seconds) and s the shift of
its detection between the arm and the sync input, the trust in the stale sensor is lambda = sum(s . D) / sum(D . D):
1 when the detection follows the stale input fully, 0 when it ignores it.
- label readout lambda_lab: rows are labelled moving objects (|v_gt| >= v_min) detected in both inputs (class-aware
  greedy centre matching within center_dist_m, highest score first; the arm's boxes within center_dist_m +
  arm_disp_factor |v_gt| age when the block sets arm_disp_factor, as c1_v2 does); D from the label velocity.
- label-free lambda_hat (instrumental variables, as contract 3.3 of xcal): rows are confident moving sync detections
  (score >= score_min, |v_head| >= v_min) with a partner in the arm (same class, nearest centre within
  gate_m + gate_disp_factor |v_head| age, each partner used once); D_A from the detector's velocity head, D_B from the
  track to the previous keyframe (sync detections in the global frame, same class, nearest to the position the head
  predicts, within track_gate_m); lambda_hat = sum(s . D_A) / sum(D_A . D_B).
Intervals: delete-one-scene jackknife-t (p11.stats.jackknife_t). Corrections move every box of an arm forward by
lambda v_arm age (v_arm: the arm's own velocity head): state 'lam' uses lambda_hat cross-fitted over two scene folds,
'forecast' uses 1. Centre errors of moving labelled objects measure them without the metric. With
strata.speed_edges_mps (c1_v2) lambda_lab, its displacement, the centre errors and lambda_hat (binned by the speed of
the velocity head) are also given per speed bin. numpy only, Python 3.8.
"""
import math

import numpy as np

from p11 import stats as _st

SCHEMA = "xc1.v1"
CLASSES = ("car", "truck", "construction_vehicle", "bus", "trailer", "barrier", "motorcycle", "bicycle", "pedestrian",
           "traffic_cone")
NAN = float("nan")


def arm_kind(arm):
    if arm == "sync":
        return "sync"
    for k in ("cam", "lidar", "both"):
        if arm.startswith(k):
            return k
    raise ValueError(arm)


def arm_age(arm, ages):
    """Age in seconds of the stale input of an arm from (age_cam, age_lidar)."""
    k = arm_kind(arm)
    if k == "cam":
        return float(ages[0])
    if k == "lidar":
        return float(ages[1])
    if k == "both":
        return 0.5 * float(ages[0] + ages[1])
    return 0.0


def greedy_match(pxy, pscore, plabel, gxy, glabel, thr):
    """Index of the matched prediction per ground-truth object (-1: none): predictions by descending score, each to the
    nearest unmatched object of its class within thr metres (a number, or one radius per object)."""
    gm = np.full(len(gxy), -1, dtype=np.int64)
    if len(pxy) == 0 or len(gxy) == 0:
        return gm
    radius = np.broadcast_to(np.asarray(thr, dtype=np.float64), (len(gxy),))
    d = np.sqrt(((pxy[:, None, :] - gxy[None, :, :]) ** 2).sum(-1))
    d = np.where(plabel[:, None] == glabel[None, :], d, np.inf)
    taken = np.zeros(len(gxy), dtype=bool)
    for p in np.argsort(-pscore, kind="stable"):
        row = np.where(taken, np.inf, d[p])
        g = int(np.argmin(row))
        if row[g] <= radius[g]:
            gm[g] = p
            taken[g] = True
    return gm


def split_preds(sc, score_floor):
    """{(keyframe, arm index): (boxes, scores, labels)} of a scene's predictions with score >= score_floor."""
    keep = sc["pred_scores"] >= score_floor
    kf, arm = sc["pred_kf"][keep], sc["pred_arm"][keep]
    b, s, l = sc["pred_boxes"][keep], sc["pred_scores"][keep], sc["pred_labels"][keep].astype(np.int64)
    out = {}
    if len(kf) == 0:
        return out
    key = kf.astype(np.int64) * 1000 + arm.astype(np.int64)
    order = np.argsort(key, kind="stable")
    key, b, s, l = key[order], b[order], s[order], l[order]
    cuts = np.flatnonzero(np.diff(key)) + 1
    for ks, bs, ss, ls in zip(np.split(key, cuts), np.split(b, cuts), np.split(s, cuts), np.split(l, cuts)):
        out[(int(ks[0] // 1000), int(ks[0] % 1000))] = (bs, ss, ls)
    return out


def _bin(x, edges):
    """Bin index of x for edges e0 < e1 < ...: i with e_i <= x < e_(i+1), the last bin open; -1 below e0."""
    i = int(np.searchsorted(np.asarray(edges, dtype=float), x, side="right")) - 1
    return i


def scene_sums(sc, spec, arms_eval):
    """Per-scene sums of one model's scene: lambda_lab, lambda_hat, strata and centre errors per arm. lam_fold: the
    cross-fitted lambda_hat per arm for the scene's fold (None during the first pass)."""
    r = spec["rows"]
    thr, vmin = float(spec["match"]["center_dist_m"]), float(r["v_min_mps"])
    # arm boxes may be matched within a radius that grows with the stale displacement |v| age (c1_v2; 0 in c1_v1)
    kd = float(spec["match"].get("arm_disp_factor", 0.0))
    speed_edges = spec["strata"].get("speed_edges_mps")   # speed bins of c1_v2 and c1_sens_v2 (absent in c1_v1)
    smin, floor = float(r["score_min"]), float(r.get("match_score_floor", 0.05))
    npts_edges, dist_edges = spec["strata"]["npts_edges"], spec["strata"]["dist_edges_m"]
    arms = list(sc["arms"])
    P = split_preds(sc, floor)
    sync_id = arms.index("sync")
    out = {}
    for arm in arms_eval:
        if arm not in arms or arm == "sync":
            continue
        a = arms.index(arm)
        nsb = len(speed_edges or [])
        z = dict(lab_num=0.0, lab_den=0.0, lab_n=0, iv_num=0.0, iv_den=0.0, iv_n=0,
                 npts_num=np.zeros(len(npts_edges)), npts_den=np.zeros(len(npts_edges)),
                 dist_num=np.zeros(len(dist_edges)), dist_den=np.zeros(len(dist_edges)),
                 cls_num=np.zeros(3), cls_den=np.zeros(3), err=[],
                 spd_num=np.zeros(nsb), spd_den=np.zeros(nsb), spd_n=np.zeros(nsb),
                 ivs_num=np.zeros(nsb), ivs_den=np.zeros(nsb), ivs_n=np.zeros(nsb))
        n_kf = len(sc["tokens"])
        for k in range(n_kf):
            ages = sc["ages"][k, a]
            if not np.all(np.isfinite(ages)):
                continue
            age = arm_age(arm, ages)
            sb, ss_, sl = P.get((k, sync_id), (np.zeros((0, 9)), np.zeros(0), np.zeros(0, dtype=np.int64)))
            ab, as_, al = P.get((k, a), (np.zeros((0, 9)), np.zeros(0), np.zeros(0, dtype=np.int64)))
            # label readout and centre errors
            gm_mask = sc["gt_kf"] == k
            gb, gl, gn = sc["gt_boxes"][gm_mask], sc["gt_labels"][gm_mask].astype(np.int64), sc["gt_npts"][gm_mask]
            valid = gl >= 0
            gb, gl, gn = gb[valid], gl[valid], gn[valid]
            if len(gb):
                v = gb[:, 7:9].astype(np.float64)
                speed = np.sqrt((v ** 2).sum(1))
                ms = greedy_match(sb[:, :2], ss_, sl, gb[:, :2], gl, thr)
                ma = greedy_match(ab[:, :2], as_, al, gb[:, :2], gl, thr + kd * speed * age if kd else thr)
                for g in np.flatnonzero((speed >= vmin) & (ma >= 0)):
                    D = -v[g] * age
                    pa = ab[ma[g], :2].astype(np.float64)
                    sbin = _bin(speed[g], speed_edges) if speed_edges else -1
                    z["err"].append((pa - gb[g, :2], ab[ma[g], 7:9].astype(np.float64) * age, sbin))
                    if ms[g] < 0:
                        continue
                    s = pa - sb[ms[g], :2]
                    num, den = float(s @ D), float(D @ D)
                    z["lab_num"] += num
                    z["lab_den"] += den
                    z["lab_n"] += 1
                    b = _bin(gn[g], npts_edges)
                    if b >= 0:
                        z["npts_num"][b] += num
                        z["npts_den"][b] += den
                    b = _bin(math.hypot(gb[g, 0], gb[g, 1]), dist_edges)
                    if 0 <= b < len(dist_edges) - 1:
                        z["dist_num"][b] += num
                        z["dist_den"][b] += den
                    if sbin >= 0:
                        z["spd_num"][sbin] += num
                        z["spd_den"][sbin] += den
                        z["spd_n"][sbin] += 1
                    c = 0 if gl[g] == 0 else (1 if gl[g] == CLASSES.index("pedestrian") else 2)
                    z["cls_num"][c] += num
                    z["cls_den"][c] += den
            # label-free instrumental-variable rows
            if k == 0 or len(sb) == 0 or len(ab) == 0:
                continue
            pb, ps, pl = P.get((k - 1, sync_id), (np.zeros((0, 9)), np.zeros(0), np.zeros(0, dtype=np.int64)))
            dt = float(sc["timestamp"][k] - sc["timestamp"][k - 1])
            if len(pb) == 0 or not (0.05 < dt < 1.5):
                continue
            T = np.linalg.inv(sc["lidar2global"][k]) @ sc["lidar2global"][k - 1]
            prev_xy = pb[:, :2].astype(np.float64) @ T[:2, :2].T + T[:2, 3]
            used = np.zeros(len(ab), dtype=bool)
            for i in np.argsort(-ss_, kind="stable"):
                vh = sb[i, 7:9].astype(np.float64)
                if ss_[i] < smin or math.hypot(vh[0], vh[1]) < vmin:
                    continue
                c = sb[i, :2].astype(np.float64)
                same = (al == sl[i]) & ~used
                if not same.any():
                    continue
                d = np.where(same, np.sqrt(((ab[:, :2] - c) ** 2).sum(1)), np.inf)
                j = int(np.argmin(d))
                if d[j] > float(r["gate_m"]) + float(r["gate_disp_factor"]) * math.hypot(vh[0], vh[1]) * age:
                    continue
                pred = c - vh * dt
                dp = np.where(pl == sl[i], np.sqrt(((prev_xy - pred) ** 2).sum(1)), np.inf)
                q = int(np.argmin(dp))
                if dp[q] > float(r["track_gate_m"]):
                    continue
                used[j] = True
                vt = (c - prev_xy[q]) / dt
                s = ab[j, :2].astype(np.float64) - c
                DA, DB = -vh * age, -vt * age
                num, den = float(s @ DA), float(DA @ DB)
                z["iv_num"] += num
                z["iv_den"] += den
                z["iv_n"] += 1
                b = _bin(math.hypot(vh[0], vh[1]), speed_edges) if speed_edges else -1
                if b >= 0:
                    z["ivs_num"][b] += num
                    z["ivs_den"][b] += den
                    z["ivs_n"][b] += 1
        out[arm] = z
    return out


def _ratio(per_scene, num, den, level):
    sums = {"n": [p[num] for p in per_scene], "d": [p[den] for p in per_scene]}
    return _st.jackknife_t(sums, lambda t: t["n"] / t["d"], level=level)


def _strip(j):
    return dict((k, j.get(k)) for k in ("est", "lo", "hi", "se", "R", "status"))


def model_result(scenes, spec, arms_eval, level):
    """Per arm: lambda_lab and lambda_hat with intervals, strata, cross-fitted lambda_hat per fold and centre errors."""
    per = [scene_sums(sc, spec, arms_eval) for sc in scenes]
    folds = np.arange(len(scenes)) % 2
    res = {}
    for arm in arms_eval:
        rows = [p[arm] for p in per if arm in p]
        if not rows:
            continue
        fold_rows = [[p[arm] for p, f in zip(per, folds) if arm in p and f == g] for g in (0, 1)]
        lam_fold = []
        for g in (0, 1):
            other = fold_rows[1 - g]
            num, den = sum(x["iv_num"] for x in other), sum(x["iv_den"] for x in other)
            lam_fold.append(num / den if den > 0 else NAN)
        d = dict(lambda_lab=_strip(_ratio(rows, "lab_num", "lab_den", level)),
                 rows_lab=int(sum(x["lab_n"] for x in rows)),
                 lambda_hat=_strip(_ratio(rows, "iv_num", "iv_den", level)), rows_iv=int(sum(x["iv_n"] for x in rows)),
                 lambda_hat_folds=lam_fold)
        for key, edges in (("npts", spec["strata"]["npts_edges"]), ("dist", spec["strata"]["dist_edges_m"]),
                           ("cls", [0, 1, 2])):
            nb = len(edges) - (1 if key == "dist" else 0)
            d["lambda_lab_by_" + key] = [_strip(_st.jackknife_t(
                {"n": [x[key + "_num"][b] for x in rows], "d": [x[key + "_den"][b] for x in rows]},
                lambda t: t["n"] / t["d"], level=level)) for b in range(nb)]
        # centre errors of moving labelled objects: before, lambda_hat (cross-fitted) and forecast
        sse = dict((st, []) for st in ("before", "lam", "forecast"))
        cnt = []
        for p, f in zip(per, folds):
            if arm not in p:
                continue
            e = p[arm]["err"]
            lam = lam_fold[f] if math.isfinite(lam_fold[f]) else 0.0
            sse["before"].append(sum(float(x[0] @ x[0]) for x in e))
            sse["lam"].append(sum(float((x[0] + lam * x[1]) @ (x[0] + lam * x[1])) for x in e))
            sse["forecast"].append(sum(float((x[0] + x[1]) @ (x[0] + x[1])) for x in e))
            cnt.append(len(e))
        d["centre_rms_m"] = dict((st, math.sqrt(sum(v) / max(1, sum(cnt)))) for st, v in sse.items())
        edges = spec["strata"].get("speed_edges_mps")
        if edges:   # per speed bin (c1_v2.speed_report; descriptive)
            nb = len(edges)

            def by_bin(num, den):
                return [_strip(_st.jackknife_t({"n": [x[num][b] for x in rows], "d": [x[den][b] for x in rows]},
                                               lambda t: t["n"] / t["d"], level=level)) for b in range(nb)]

            d["lambda_lab_by_speed"] = by_bin("spd_num", "spd_den")
            d["rows_lab_by_speed"] = [int(sum(x["spd_n"][b] for x in rows)) for b in range(nb)]
            d["disp_rms_by_speed_m"] = [math.sqrt(sum(x["spd_den"][b] for x in rows) / n) if n else NAN
                                        for b, n in enumerate(d["rows_lab_by_speed"])]
            d["lambda_hat_by_speed"] = by_bin("ivs_num", "ivs_den")   # bins of the velocity head's speed
            d["rows_iv_by_speed"] = [int(sum(x["ivs_n"][b] for x in rows)) for b in range(nb)]
            sb, sl, sn = [], [], []   # per scene and bin: squared centre errors before and after, rows
            for p, f in zip(per, folds):
                if arm not in p:
                    continue
                lam = lam_fold[f] if math.isfinite(lam_fold[f]) else 0.0
                eb, el, en = np.zeros(nb), np.zeros(nb), np.zeros(nb)
                for e0, e1, b in p[arm]["err"]:
                    if b >= 0:
                        eb[b] += float(e0 @ e0)
                        el[b] += float((e0 + lam * e1) @ (e0 + lam * e1))
                        en[b] += 1
                sb.append(eb)
                sl.append(el)
                sn.append(en)
            tb, tl, tn = np.sum(sb, 0), np.sum(sl, 0), np.sum(sn, 0)
            d["centre_rms_by_speed"] = [dict(before=math.sqrt(tb[b] / tn[b]) if tn[b] else NAN,
                                             lam=math.sqrt(tl[b] / tn[b]) if tn[b] else NAN, rows=int(tn[b]))
                                        for b in range(nb)]
            d["centre_reduction_lam_by_speed"] = [_strip(_st.jackknife_t(
                {"a": [x[b] for x in sl], "b": [x[b] for x in sb]}, lambda t: 1.0 - np.sqrt(t["a"] / t["b"]),
                level=level)) for b in range(nb)]
        d["centre_rows"] = int(sum(cnt))
        for st in ("lam", "forecast"):
            d["centre_reduction_" + st] = _strip(_st.jackknife_t(
                {"a": sse[st], "b": sse["before"]}, lambda t: 1.0 - np.sqrt(t["a"] / t["b"]), level=level))
        res[arm] = d
    if "cam3" in res and "lambda_lab_by_npts" in res["cam3"]:
        rows = [p["cam3"] for p in per if "cam3" in p]
        last = len(spec["strata"]["npts_edges"]) - 1
        res["cam3"]["sparse_minus_dense"] = _strip(_st.jackknife_t(
            {"n0": [x["npts_num"][0] for x in rows], "d0": [x["npts_den"][0] for x in rows],
             "n1": [x["npts_num"][last] for x in rows], "d1": [x["npts_den"][last] for x in rows]},
            lambda t: t["n0"] / t["d0"] - t["n1"] / t["d1"], level=level))
    return res


def corrected(boxes, age, lam):
    """Boxes moved forward by lam * v * age (v: their own velocity columns 7 and 8)."""
    out = np.array(boxes, dtype=np.float32, copy=True)
    if len(out) and lam:
        out[:, :2] += float(lam) * float(age) * out[:, 7:9]
    return out


def endpoints(fus, lid, metrics, spec):
    """C1-1 to C1-7 of the frozen criteria from the model results and the nuScenes metrics
    {model: {arm|state: {...}}}."""
    e = {}

    def est(model, arm, key="lambda_lab"):
        try:
            v = model[arm][key]["est"]
            return float(v) if v is not None else NAN
        except (KeyError, TypeError):
            return NAN

    stale = [a for a in fus if a != "sync"]
    rows = []
    for arm in stale:
        lh, ll = est(fus, arm, "lambda_hat"), est(fus, arm)
        rows.append(dict(arm=arm, lambda_hat=lh, lambda_lab=ll, ok=bool(abs(lh - ll) <= max(0.10, 0.25 * abs(ll)))))
    e["C1-1"] = dict(passed=bool(rows) and all(r["ok"] for r in rows), rows=rows)
    lid_ok = all(est(fus, a) >= 0.7 for a in ("lidar2", "lidar5"))
    cam_ok = all(est(fus, a) <= 0.3 for a in ("cam1", "cam2", "cam3"))
    e["C1-2"] = dict(passed=bool(lid_ok and cam_ok), lidar=[est(fus, a) for a in ("lidar2", "lidar5")],
                     camera=[est(fus, a) for a in ("cam1", "cam2", "cam3")])
    smd = (fus.get("cam3") or {}).get("sparse_minus_dense") or {}
    e["C1-3"] = dict(passed=bool(smd.get("lo") is not None and smd["lo"] > 0), sparse_minus_dense=smd)
    comb = est(fus, "cam3") + est(fus, "lidar5") - est(fus, "both3_5")
    e["C1-4"] = dict(passed=bool(abs(comb) <= 0.15), cam3_plus_lidar5_minus_both=comb)
    ref = [est(lid, a) for a in ("lidar2", "lidar5")]
    e["C1-5"] = dict(passed=bool(all(x >= 0.85 for x in ref) and all(r >= est(fus, a) for r, a in
                                                                      zip(ref, ("lidar2", "lidar5")))), lidar_only=ref)
    c6 = []
    for arm in ("lidar2", "lidar5"):
        red = (fus.get(arm) or {}).get("centre_reduction_lam") or {}
        m = (metrics.get("fusion") or {})
        nds_b, nds_a = (m.get(arm + "|before") or {}).get("NDS"), (m.get(arm + "|lam") or {}).get("NDS")
        c6.append(dict(arm=arm, reduction=red, nds_before=nds_b, nds_lam=nds_a,
                       ok=bool(red.get("lo") is not None and red["lo"] > 0 and nds_b is not None and nds_a is not None
                               and nds_a > nds_b)))
    e["C1-6"] = dict(passed=all(x["ok"] for x in c6), rows=c6)
    f = (fus.get("cam3") or {})
    rf, rl = f.get("centre_reduction_forecast") or {}, f.get("centre_reduction_lam") or {}
    e["C1-7"] = dict(passed=bool(rf.get("hi") is not None and rf["hi"] < 0 and rl.get("est") is not None
                                 and abs(rl["est"]) < 0.05), forecast=rf, lam=rl)
    core = all(e[k]["passed"] for k in ("C1-1", "C1-2", "C1-3", "C1-4"))
    return dict(endpoints=e, verdict="SUPPORTED" if core else "NOT_SUPPORTED")
