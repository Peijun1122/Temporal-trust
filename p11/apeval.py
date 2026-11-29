"""COCO-style AP (IoU 0.50:0.95, 101-point interpolation, at most 100 detections per image) in numpy.

coco_ap and shard_ap check that a probe's synchronous arm reproduces its host's accuracy; the hosts' own evaluators
remain the reference for any number reported in the paper. The table functions serve the AP-based endpoints:

  image_items     one item per stored base pass at one decision time (det_frames), with ground truth after the
                  dataset's size filter, a per-object keep flag (stratum) and ignore regions;
  match_tables    greedy COCO matching per image, class and IoU threshold, done once; ground truth outside the
                  stratum and ignore regions absorb the detections matched to them at IoU >= 0.5;
  ap_from_tables  AP from the matched tables with per-recording weights (bootstrap counts, jackknife deletions,
                  0 removes a recording), so resampling never repeats the matching;
  common_frames   decision times stored for several passes (paired AP differences on shared decision times);
  stratum_ap75_se the Phase-0 and PE4 stratum AP75 with its recording-bootstrap standard error.

numpy only, Python 3.8 compatible.
"""
from math import erf, sqrt

import numpy as np

from . import schema
from .candidates import iou_xyxy

COCO_THRS = np.round(np.linspace(0.5, 0.95, 10), 2)
REC_PTS = np.linspace(0, 1, 101)


def coco_ap(gt, dets, num_classes, iou_thrs=None, max_dets=100):
    """gt: dict img -> (boxes (n,4) x1y1x2y2, cls (n,)); dets: dict with img (m,), box (m,4), score (m,), cls (m,).

    Returns dict(mAP, AP50, AP75, per_class) with per_class AP averaged over IoU thresholds.
    """
    if iou_thrs is None:
        iou_thrs = np.round(np.linspace(0.5, 0.95, 10), 2)
    imgs = sorted(gt)
    # keep at most max_dets per image (highest scores)
    keep = np.zeros(len(dets["score"]), bool)
    for im in set(dets["img"].tolist()):
        idx = np.nonzero(dets["img"] == im)[0]
        idx = idx[np.argsort(-dets["score"][idx], kind="stable")][:max_dets]
        keep[idx] = True
    D = {k: v[keep] for k, v in dets.items()}
    per_class = {}
    ap_t = np.full((num_classes, len(iou_thrs)), np.nan)
    rec_pts = np.linspace(0, 1, 101)
    for c in range(num_classes):
        npos = sum(int((gt[im][1] == c).sum()) for im in imgs)
        if npos == 0:
            continue
        di = np.nonzero(D["cls"] == c)[0]
        di = di[np.argsort(-D["score"][di], kind="stable")]
        for ti, thr in enumerate(iou_thrs):
            matched = {im: np.zeros(int((gt[im][1] == c).sum()), bool) for im in imgs}
            gtb = {im: gt[im][0][gt[im][1] == c] for im in imgs}
            tp = np.zeros(len(di))
            for n, j in enumerate(di):
                im = D["img"][j]
                g = gtb.get(im)
                if g is None or len(g) == 0:
                    continue
                ious = iou_xyxy(D["box"][j][None], g)[0]
                ious[matched[im]] = -1
                best = int(np.argmax(ious))
                if ious[best] >= thr:
                    matched[im][best] = True
                    tp[n] = 1
            ctp = np.cumsum(tp)
            cfp = np.cumsum(1 - tp)
            rec = ctp / npos
            prec = ctp / np.maximum(ctp + cfp, 1e-12)
            # monotone precision envelope
            for k in range(len(prec) - 2, -1, -1):
                prec[k] = max(prec[k], prec[k + 1])
            q = np.zeros(len(rec_pts))
            inds = np.searchsorted(rec, rec_pts, side="left")
            for r, ii in enumerate(inds):
                if ii < len(prec):
                    q[r] = prec[ii]
            ap_t[c, ti] = q.mean()
        per_class[c] = float(np.nanmean(ap_t[c]))
    valid = ~np.isnan(ap_t[:, 0])
    if not valid.any():
        return dict(mAP=np.nan, AP50=np.nan, AP75=np.nan, per_class=per_class)
    i50 = int(np.argmin(np.abs(iou_thrs - 0.5)))
    i75 = int(np.argmin(np.abs(iou_thrs - 0.75)))
    return dict(mAP=float(np.nanmean(ap_t[valid])), AP50=float(np.nanmean(ap_t[valid, i50])),
                AP75=float(np.nanmean(ap_t[valid, i75])), per_class=per_class)


# --------------------------------------------------------------------------------------------- size filter
def size_ok(box, min_side=0.0, min_diag=0.0, strict=False):
    """Boxes (x1, y1, x2, y2) that pass a size filter: width and height >= min_side and diagonal >= min_diag;
    strict=True uses > (DAGr's filter: width > 10, height > 10, diagonal > 15)."""
    box = np.asarray(box)
    if not np.issubdtype(box.dtype, np.floating):
        box = box.astype(np.float64)
    box = box.reshape(-1, 4)
    w, h = box[:, 2] - box[:, 0], box[:, 3] - box[:, 1]
    d = np.sqrt(w ** 2 + h ** 2)
    if strict:
        return (w > min_side) & (h > min_side) & (d > min_diag)
    return (w >= min_side) & (h >= min_side) & (d >= min_diag)


def _size_ok(box, min_side, min_diag):
    """Alias of size_ok (non-strict), kept for existing imports."""
    return size_ok(box, min_side, min_diag)


def _filter(ap_filter):
    """(min_side, min_diag, strict, filter_dets) from a registration.ap_filter entry (None or {} = no filter)."""
    f = dict(ap_filter or {})
    return (float(f.get("min_side", 0.0) or 0.0), float(f.get("min_diag", 0.0) or 0.0), bool(f.get("strict", False)),
            bool(f.get("filter_dets", True)))


def _canon(rec):
    from .analysis import canonical_rec  # run-time import, as p11.folds does
    return canonical_rec(rec)


def _groups(t):
    """{value: row indices in row order} of an integer array."""
    t = np.asarray(t).reshape(-1)
    if not len(t):
        return {}
    order = np.argsort(t, kind="stable")
    ts = t[order]
    cuts = np.nonzero(np.diff(ts))[0] + 1
    return {int(ts[s[0]]): s for s in [order[a:b] for a, b in zip(np.r_[0, cuts], np.r_[cuts, len(ts)])]}


# --------------------------------------------------------------------------------------------- items and matching
def image_items(shards, arm, k, frames=None, keep_fn=None, ap_filter=None):
    """One item per stored frame (t_idx, arm, k) of det_frames, also with zero detections.

    Ground truth: labels at t_idx that pass the size filter of ``ap_filter`` ({min_side, min_diag, strict,
    filter_dets}; filter_dets=False keeps detections of every size, DAGr). gt_keep = keep_fn(rec, t_idx, gt_row)
    (default all True); ground truth with keep False is ignored, not counted. ign_box: lab_ign_box at t_idx.
    frames: optional set of (canonical rec, t_idx). Shards without det_frames (p11.v1) give their synchronous
    detections at the decision times with rows or detections, as shard_ap did.

    item: {"rec", "t_idx", "arm", "k", "gt_box", "gt_cls", "gt_row", "gt_keep", "ign_box", "det_box", "det_score",
    "det_cls"}."""
    code, k = schema.arm_code(arm), int(k)
    min_side, min_diag, strict, filter_dets = _filter(ap_filter)
    items = []
    for s in shards:
        if "det_t_idx" not in s:
            continue
        rec = _canon(s["meta"]["rec"])
        if "det_frames" in s:
            fr = np.asarray(s["det_frames"]).reshape(-1, 3)
            tset = []
            seen = set()
            for t, a, kk in fr:
                if int(a) == code and int(kk) == k and int(t) not in seen:
                    seen.add(int(t))
                    tset.append(int(t))
            dsel = np.nonzero((np.asarray(s["det_arm"]) == code) & (np.asarray(s["det_k"]) == k))[0]
        elif (code, k) == (0, 0):  # p11.v1: synchronous detections only
            tset = sorted(set(np.asarray(s["det_t_idx"]).tolist()) | set(np.asarray(s["t_idx"]).tolist()))
            dsel = np.arange(len(s["det_t_idx"]))
        else:
            continue
        if not tset:
            continue
        lab_t = np.asarray(s["lab_t_idx"])
        lab_by_t = _groups(lab_t)
        ign_by_t = _groups(s["lab_ign_t_idx"]) if "lab_ign_t_idx" in s else {}
        det_by_t = {t: dsel[ix] for t, ix in _groups(np.asarray(s["det_t_idx"])[dsel]).items()}
        empty = np.zeros(0, np.int64)
        for t in tset:
            if frames is not None and (rec, t) not in frames:
                continue
            li = lab_by_t.get(t, empty)
            gb = np.asarray(s["lab_box"])[li].reshape(-1, 4)
            gc = np.asarray(s["lab_cls"])[li].astype(int)
            gr = np.asarray(s["lab_row"])[li].astype(int) if "lab_row" in s else np.arange(len(li))
            ok = size_ok(gb, min_side, min_diag, strict)
            gb, gc, gr = gb[ok], gc[ok], gr[ok]
            gk = np.ones(len(gb), bool) if keep_fn is None else np.asarray(keep_fn(rec, t, gr), dtype=bool).reshape(-1)
            if gk.shape != (len(gb),):
                raise ValueError("image_items: keep_fn returned {} flags for {} boxes".format(gk.shape, len(gb)))
            ii = ign_by_t.get(t, empty)
            ib = np.asarray(s["lab_ign_box"])[ii].reshape(-1, 4) if len(ii) else np.zeros((0, 4), np.float32)
            di = det_by_t.get(t, empty)
            db = np.asarray(s["det_box"])[di].reshape(-1, 4)
            ds = np.asarray(s["det_score"])[di].astype(np.float64)
            dc = np.asarray(s["det_cls"])[di].astype(int)
            if filter_dets and len(db):
                okd = size_ok(db, min_side, min_diag, strict)
                db, ds, dc = db[okd], ds[okd], dc[okd]
            items.append(dict(rec=rec, t_idx=int(t), arm=code, k=k, gt_box=gb, gt_cls=gc, gt_row=gr, gt_keep=gk,
                              ign_box=ib, det_box=db, det_score=ds, det_cls=dc))
    return items


def match_tables(items, num_classes, iou_thrs=COCO_THRS, max_dets=100, ignore_iou=0.5):
    """Greedy COCO matching, once per image, class and IoU threshold.

    Per item the max_dets highest-scoring detections are kept (None or 0 keeps all). Per class and threshold, the
    detections in descending score (ties by detection index) are matched to the unmatched kept ground truth of
    highest IoU >= threshold; otherwise a detection whose IoU with a non-kept ground truth of its class or with an
    ignore region reaches ignore_iou is ignored; otherwise it is a false positive.

    Returns tables {"thrs", "num_classes", "recs" (order of first appearance), "npos" {(rec, c): kept ground
    truth}, "dets" {(rec, c): {"score", "key", "tp" (n, T), "ign" (n, T)}}, "n_images" {rec: items}}. The key orders
    ties after the score: recording order, image order, detection index."""
    thrs = np.asarray(iou_thrs, dtype=np.float64).reshape(-1)
    T = len(thrs)
    C = int(num_classes)
    rank = {}
    for it in items:
        rank.setdefault(it["rec"], len(rank))
    order = sorted(range(len(items)), key=lambda i: (rank[items[i]["rec"]], i))
    stride = max([len(it["det_score"]) for it in items] + [0]) + 1
    npos = {}
    acc = {}
    n_images = {r: 0 for r in rank}
    tt = np.arange(T)
    for ordinal, i in enumerate(order):
        it = items[i]
        rec = it["rec"]
        n_images[rec] += 1
        ds = np.asarray(it["det_score"], dtype=np.float64).reshape(-1)
        nd = len(ds)
        if max_dets and nd > max_dets:
            keep = np.sort(np.argsort(-ds, kind="stable")[:int(max_dets)])
        else:
            keep = np.arange(nd)
        db = np.asarray(it["det_box"]).reshape(-1, 4)[keep]
        dc = np.asarray(it["det_cls"]).reshape(-1).astype(int)[keep]
        ds = ds[keep]
        gb = np.asarray(it["gt_box"]).reshape(-1, 4)
        gc = np.asarray(it["gt_cls"]).reshape(-1).astype(int)
        gk = np.asarray(it.get("gt_keep", np.ones(len(gc), bool)), dtype=bool).reshape(-1)
        ib = np.asarray(it.get("ign_box", np.zeros((0, 4)))).reshape(-1, 4)
        classes = sorted(c for c in (set(gc.tolist()) | set(dc.tolist())) if 0 <= c < C)
        for c in classes:
            gm = gc == c
            g_keep = gb[gm & gk]
            npos[(rec, c)] = npos.get((rec, c), 0) + int(len(g_keep))
            di = np.nonzero(dc == c)[0]
            if not len(di):
                continue
            di = di[np.argsort(-ds[di], kind="stable")]
            boxes = db[di]
            n = len(di)
            other = np.concatenate([gb[gm & ~gk].reshape(-1, 4), ib], 0)
            ign_hit = (iou_xyxy(boxes, other).max(1) >= ignore_iou) if len(other) else np.zeros(n, bool)
            tp = np.zeros((n, T), bool)
            if len(g_keep):
                ious = iou_xyxy(boxes, g_keep)
                matched = np.zeros((T, len(g_keep)), bool)
                for q in range(n):
                    m_iou = np.where(matched, -1.0, ious[q][None, :])
                    best = m_iou.argmax(1)
                    hit = m_iou[tt, best] >= thrs
                    matched[tt[hit], best[hit]] = True
                    tp[q] = hit
            ign = ~tp & ign_hit[:, None]
            a = acc.setdefault((rec, c), {"score": [], "key": [], "tp": [], "ign": []})
            a["score"].append(ds[di])
            a["key"].append(ordinal * stride + keep[di].astype(np.int64))
            a["tp"].append(tp)
            a["ign"].append(ign)
    dets = {key: {"score": np.concatenate(v["score"]), "key": np.concatenate(v["key"]).astype(np.int64),
                  "tp": np.concatenate(v["tp"], 0), "ign": np.concatenate(v["ign"], 0)} for key, v in acc.items()}
    return dict(thrs=thrs, num_classes=C, recs=list(rank), npos=npos, dets=dets, n_images=n_images)


def _prepare(tables):
    """Per class: every recording's detections merged and sorted once by (score descending, key)."""
    recs = list(tables["recs"])
    ridx = {r: i for i, r in enumerate(recs)}
    C, T = int(tables["num_classes"]), len(tables["thrs"])
    npos = np.zeros((len(recs), C))
    for (r, c), n in tables["npos"].items():
        if r in ridx and 0 <= c < C:
            npos[ridx[r], c] += n
    cls = {}
    for c in range(C):
        parts = [(ridx[r], v) for (r, cc), v in tables["dets"].items() if cc == c and r in ridx]
        if not parts:
            cls[c] = dict(rec=np.zeros(0, np.int64), tp=np.zeros((0, T), bool), ign=np.zeros((0, T), bool))
            continue
        score = np.concatenate([v["score"] for _, v in parts])
        key = np.concatenate([v["key"] for _, v in parts])
        rec = np.concatenate([np.full(len(v["score"]), i, np.int64) for i, v in parts])
        o = np.lexsort((key, -score))
        cls[c] = dict(rec=rec[o], tp=np.concatenate([v["tp"] for _, v in parts], 0)[o],
                      ign=np.concatenate([v["ign"] for _, v in parts], 0)[o])
    return dict(recs=recs, npos=npos, cls=cls, thrs=np.asarray(tables["thrs"], dtype=np.float64), C=C, T=T,
                n_images=np.asarray([tables["n_images"].get(r, 0) for r in recs], dtype=np.int64))


def _interp_ap(ctp, cfp, npos):
    if not len(ctp):
        return 0.0
    rec = ctp / npos
    prec = ctp / np.maximum(ctp + cfp, 1e-12)
    env = np.maximum.accumulate(prec[::-1])[::-1]
    inds = np.searchsorted(rec, REC_PTS, side="left")
    q = np.where(inds < len(env), env[np.minimum(inds, len(env) - 1)], 0.0)
    return float(q.mean())


def _ap_prepared(prep, w):
    w = np.asarray(w, dtype=np.float64)
    C, T, thrs = prep["C"], prep["T"], prep["thrs"]
    ap = np.full((C, T), np.nan)
    pos_w = w > 0
    gt = prep["npos"] * w[:, None]
    for c in range(C):
        P = float(gt[:, c].sum())
        if P <= 0:
            continue
        d = prep["cls"][c]
        wd = w[d["rec"]]
        live = wd > 0
        for t in range(T):
            m = live & ~d["ign"][:, t]
            wt = wd[m]
            tp = d["tp"][m, t]
            ap[c, t] = _interp_ap(np.cumsum(wt * tp), np.cumsum(wt * ~tp), P)
    valid = ~np.isnan(ap[:, 0]) if T else np.zeros(C, bool)
    per_class = {c: float(np.nanmean(ap[c])) for c in range(C) if valid[c]}
    out = dict(mAP=np.nan, AP50=np.nan, AP75=np.nan, per_class=per_class,
               n_images=int(prep["n_images"][pos_w].sum()), n_gt=float(gt.sum()),
               classes=[c for c in range(C) if valid[c]])
    if valid.any():
        out["mAP"] = float(np.nanmean(ap[valid]))
        for name, x in (("AP50", 0.5), ("AP75", 0.75)):
            j = int(np.argmin(np.abs(thrs - x)))
            if abs(thrs[j] - x) < 1e-6:
                out[name] = float(np.nanmean(ap[valid, j]))
    return out


def ap_from_tables(tables, rec_weights=None):
    """COCO AP from matched tables with per-recording weights (integer or real; missing = 1; 0 removes the recording).

    A detection of a recording with weight w adds w to the cumulative TP or FP count at once; the ground truth of the
    recording counts w times. This equals AP on the data set in which the recording appears w times, provided the
    copies of each detection are adjacent in the order: inside a run of identical entries precision moves
    monotonically (up along a run of true positives, down along a run of false positives at constant recall), so
    the precision envelope and its 101-point samples depend only on the end of each run, which is the point the
    weighted count gives. Returns {"mAP", "AP50", "AP75" (fractions; points are x100), "per_class", "n_images" (items
    of recordings with positive weight), "n_gt" (weighted kept ground truth), "classes"}."""
    prep = _prepare(tables)
    rw = rec_weights or {}
    w = np.asarray([float(rw.get(r, 1.0)) for r in prep["recs"]], dtype=np.float64)
    return _ap_prepared(prep, w)


def common_frames(shards, arm_ks):
    """{(canonical rec, t_idx)} stored in det_frames for every (arm, k) of arm_ks (arm by name or code); the shards of
    one cell."""
    want = [(schema.arm_code(a), int(k)) for a, k in arm_ks]
    out = set()
    for s in shards:
        if "det_frames" not in s or not want:
            continue
        rec = _canon(s["meta"]["rec"])
        fr = np.asarray(s["det_frames"]).reshape(-1, 3)
        sets = [set(int(t) for t, a, kk in fr if int(a) == code and int(kk) == k) for code, k in want]
        out |= {(rec, t) for t in set.intersection(*sets)}
    return out


def shard_ap(shards, num_classes, arm=0, k=0, min_side=0.0, min_diag=0.0, frames=None, strict=False,
             filter_dets=True):
    """AP of the detections of one base pass (det_* arrays) against the labels at the same decision times.

    min_side / min_diag drop small boxes from both sides, as the DSEC-Det evaluator does (10 and 30 there); strict
    uses >, filter_dets=False keeps detections of every size (DAGr). frames restricts to a set of (canonical rec,
    t_idx). Detections matched to an ignore region (lab_ign_box) at IoU >= 0.5 are dropped. Same numbers as the
    earlier coco_ap assembly for shards without ignore regions."""
    items = image_items(shards, arm, k, frames=frames,
                        ap_filter=dict(min_side=min_side, min_diag=min_diag, strict=strict, filter_dets=filter_dets))
    if not items:
        return None
    return ap_from_tables(match_tables(items, num_classes))


# --------------------------------------------------------------------------------------------- stratum AP75
def _phi(x):
    return 0.5 * (1 + erf(x / sqrt(2)))


def _num_classes(shards):
    n = 0
    for s in shards:
        n = max(n, int(s["meta"].get("num_classes", 0) or 0))
        for key in ("lab_cls", "det_cls"):
            if key in s and len(s[key]):
                n = max(n, int(np.max(s[key])) + 1)
    return n


def stratum_ap75_se(sh_list, err_by_rec, fast, small, B, seed, max_dets=None):
    """Recording-bootstrap SE of AP75 of the stored sync detections on the fast and fast-or-small strata.

    err_by_rec: {canonical rec: table with t_idx, row, rho, s} (objects with a displacement at k = 1). Ground truth
    outside the stratum is ignored: a detection that matches no stratum object at IoU >= 0.75 and overlaps an ignored
    object of its class at IoU >= 0.5 is dropped. Matching is done once (match_tables); bootstrap replicates
    re-weight the recordings by their counts (ap_from_tables). max_dets=None keeps every detection, as the Phase-0
    version did. Numbers equal that version whenever no two detections of a class share a score (it ordered ties by
    bootstrap-sample order, this one by recording order)."""
    from . import stats  # run-time import keeps apeval importable on its own

    res = {}
    shs = [sh for sh in sh_list if "det_t_idx" in sh and _canon(sh["meta"]["rec"]) in err_by_rec]
    nc = _num_classes(shs)
    for sname in ("fast", "fast_or_small"):
        strat = {}
        for rec, e in err_by_rec.items():
            d = {}
            for t, r, rho, s in zip(e["t_idx"], e["row"], e["rho"], e["s"]):
                d[(int(t), int(r))] = bool((rho >= fast) or (sname == "fast_or_small" and s < small))
            strat[rec] = d

        def keep_fn(rec, t, rows, _strat=strat):
            d = _strat.get(rec, {})
            return np.asarray([d.get((int(t), int(r)), False) for r in rows], dtype=bool)

        items = image_items(shs, 0, 0, keep_fn=keep_fn, ap_filter={"filter_dets": False})
        recs = sorted({it["rec"] for it in items if len(it["gt_cls"]) or len(it["det_cls"])})
        if not recs:
            continue
        tables = match_tables(items, nc, iou_thrs=(0.75,), max_dets=max_dets, ignore_iou=0.5)
        prep = _prepare(tables)
        idx = {r: i for i, r in enumerate(prep["recs"])}
        plan = stats.resample_plan(recs, B=B, seed=seed)
        counts = stats.plan_counts(plan)
        cols = np.asarray([idx[r] for r in plan[0]], dtype=np.int64)
        est = _ap_prepared(prep, np.ones(len(prep["recs"])))["AP75"]
        vals = []
        for b in range(counts.shape[0]):
            w = np.zeros(len(prep["recs"]))
            w[cols] = counts[b]
            vals.append(_ap_prepared(prep, w)["AP75"])
        vals = np.asarray(vals, dtype=float)
        vals = vals[np.isfinite(vals)]
        se = float(np.std(vals, ddof=1)) if len(vals) > 10 else float("nan")
        r = dict(ap75=est, se=se, recordings=len(recs), positives=int(sum(tables["npos"].values())))
        if np.isfinite(se) and se > 0:
            r["power_1pt_difference"] = _phi(0.01 / (sqrt(2.0) * se) - 1.96)
        res[sname] = r
    return res
