"""Self-test of AP tables and NMS replay (WP06): weighted AP equals replication, table AP equals coco_ap, stratum AP
equals the Phase-0 version, numpy NMS equals torchvision's rule, host thresholds at their edges, anchor replay.

Run: P11_LOCAL_TEST=1 python tests/selftest_apnms.py <tmpdir>   (numpy only; no detector, no torch)
"""
import json
import os
import subprocess
import sys
from math import erf, sqrt

import numpy as np

CODE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, CODE)
from p11 import apeval, guard, nms, probecommon, schema, stats  # noqa: E402
from p11.analysis import canonical_rec  # noqa: E402
from p11.candidates import iou_xyxy  # noqa: E402

FAILS = []


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  ({info})" if info else ""))
    if not cond:
        FAILS.append(name)


def close(a, b, tol=1e-12):
    if isinstance(a, float) and isinstance(b, float) and np.isnan(a) and np.isnan(b):
        return True
    return bool(abs(a - b) <= tol)


# ------------------------------------------------------------------------------------------------ helpers
def rand_boxes(rng, n, W=300, H=200, smin=6, smax=60):
    cx, cy = rng.uniform(0, W, n), rng.uniform(0, H, n)
    w, h = rng.uniform(smin, smax, n), rng.uniform(smin, smax, n)
    return np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)


def jitter(rng, b, px):
    return b + rng.normal(0, px, b.shape)


def coco_inputs(rng, n_img, C, tie_scores=False):
    """gt dict and dets dict for coco_ap, plus the equivalent items (one recording)."""
    gt, dets, items = {}, dict(img=[], box=[], score=[], cls=[]), []
    for im in range(n_img):
        ng = int(rng.integers(0, 6))
        gb = rand_boxes(rng, ng)
        gc = rng.integers(0, C, ng)
        gt[im] = (gb, gc)
        nd = int(rng.integers(0, 9))
        src = rng.integers(0, max(ng, 1), nd)
        db = np.where(ng > 0, 0, 1) * rand_boxes(rng, nd) + (jitter(rng, gb[src], 4.0) if ng else 0.0)
        dc = np.where(rng.random(nd) < 0.8, gc[src] if ng else rng.integers(0, C, nd), rng.integers(0, C, nd))
        ds = np.round(rng.random(nd), 1) if tie_scores else rng.random(nd)
        for j in range(nd):
            dets["img"].append(im)
            dets["box"].append(db[j])
            dets["score"].append(ds[j])
            dets["cls"].append(dc[j])
        items.append(dict(rec="r0", t_idx=im, arm=0, k=0, gt_box=gb, gt_cls=gc, gt_row=np.arange(ng),
                          gt_keep=np.ones(ng, bool), ign_box=np.zeros((0, 4)), det_box=db.reshape(-1, 4),
                          det_score=ds.astype(float), det_cls=dc.astype(int)))
    d = dict(img=np.asarray(dets["img"], int), box=np.asarray(dets["box"], float).reshape(-1, 4),
             score=np.asarray(dets["score"], float), cls=np.asarray(dets["cls"], int))
    return gt, d, items


def save(tmp, cell, rec, arrays):
    path = os.path.join(tmp, cell, rec + ".npz")
    guard.atomic_save_npz(path, **arrays)
    return path


def make_shard(tmp, cell, rec, rng, n_t=30, C=3, arms=(("sync", 0),), ign=False, dets_px=3.0):
    """Shard with labels and post-NMS detections of the given passes at every decision time (no rows)."""
    label_us = 600_000 + np.arange(n_t) * 40_000
    boxes, cls, track, ignore = [], [], [], []
    for t in range(n_t):
        n = int(rng.integers(1, 5))
        boxes.append(rand_boxes(rng, n, smin=4, smax=50))
        cls.append(rng.integers(0, C, n))
        track.append(np.arange(n))
        ignore.append(rand_boxes(rng, 1) if (ign and t % 3 == 0) else None)
    w = schema.ShardWriter(cell, rec, C, meta={"img_hw": [200, 300], "mode": "step"})
    for t in range(n_t):
        for arm, k in arms:
            gb = boxes[t]
            nd = int(rng.integers(0, 7))
            src = rng.integers(0, len(gb), nd)
            db = jitter(rng, gb[src], dets_px * (1 + k))
            ds = rng.random(nd)
            dc = np.where(rng.random(nd) < 0.85, cls[t][src], rng.integers(0, C, nd))
            if ign and ignore[t] is not None:
                db = np.concatenate([db, ignore[t] + 0.5])
                ds = np.concatenate([ds, [0.99]])
                dc = np.concatenate([dc, [0]])
            w.add_dets(t, db, ds, dc, arm=arm, k=k)
    labels = schema.make_labels(label_us, boxes, cls, track, frame_us=label_us,
                                per_label_ignore=ignore if ign else None)
    path = save(tmp, cell, rec, w.arrays(labels))
    return schema.load_shard(path)


# ------------------------------------------------------------------------------------------------ old versions
def old_shard_ap(shards, num_classes, arm=0, k=0, min_side=0.0, min_diag=0.0):
    """The shard_ap of the round before this one (coco_ap assembly), kept here as the reference."""
    gt, dets = {}, dict(img=[], box=[], score=[], cls=[])
    for s in shards:
        rec = s["meta"]["rec"]
        fr = s["det_frames"]
        tset = sorted(set(int(t) for t, a, kk in fr if a == arm and kk == k))
        sel = (s["det_arm"] == arm) & (s["det_k"] == k)
        for ti in tset:
            m = s["lab_t_idx"] == ti
            b, c = s["lab_box"][m], s["lab_cls"][m].astype(int)
            keep = apeval._size_ok(b, min_side, min_diag)
            gt[(rec, ti)] = (b[keep], c[keep])
        db = s["det_box"]
        sel = sel & apeval._size_ok(db, min_side, min_diag) if len(db) else sel
        for j in np.nonzero(sel)[0]:
            dets["img"].append((rec, int(s["det_t_idx"][j])))
            dets["box"].append(s["det_box"][j])
            dets["score"].append(float(s["det_score"][j]))
            dets["cls"].append(int(s["det_cls"][j]))
    keys = {kk: i for i, kk in enumerate(sorted(gt))}
    g2 = {keys[kk]: v for kk, v in gt.items()}
    d2 = dict(img=np.asarray([keys.get(kk, -1) for kk in dets["img"]]),
              box=np.asarray(dets["box"], dtype=np.float64).reshape(-1, 4),
              score=np.asarray(dets["score"], dtype=np.float64), cls=np.asarray(dets["cls"], dtype=int))
    ok = d2["img"] >= 0
    d2 = {kk: v[ok] for kk, v in d2.items()}
    return apeval.coco_ap(g2, d2, num_classes)


def old_stratum_ap75_se(sh_list, err_by_rec, fast, small, B, seed):
    """scripts/phase0_counts.py stratum_ap75_se before this round, verbatim apart from names."""
    def phi(x):
        return 0.5 * (1 + erf(x / sqrt(2)))
    res = {}
    for sname in ("fast", "fast_or_small"):
        entries, npos = {}, {}
        for sh in sh_list:
            if "det_t_idx" not in sh:
                continue
            rec = canonical_rec(sh["meta"]["rec"])
            e = err_by_rec.get(rec)
            if e is None:
                continue
            strat = {}
            for t, r, rho, s in zip(e["t_idx"], e["row"], e["rho"], e["s"]):
                strat[(int(t), int(r))] = (rho >= fast) or (sname == "fast_or_small" and s < small)
            frames = sorted(set(int(t) for t, a, k in sh["det_frames"] if a == 0 and k == 0))
            for ti in frames:
                m = sh["lab_t_idx"] == ti
                gb, gc, gr = sh["lab_box"][m], sh["lab_cls"][m].astype(int), sh["lab_row"][m]
                keep = np.array([strat.get((ti, int(r)), False) for r in gr], bool)
                dm = (sh["det_t_idx"] == ti) & (sh["det_arm"] == 0) & (sh["det_k"] == 0)
                db, ds, dc = sh["det_box"][dm], sh["det_score"][dm], sh["det_cls"][dm].astype(int)
                for c in set(gc.tolist()) | set(dc.tolist()):
                    g_keep = gb[(gc == c) & keep]
                    g_ign = gb[(gc == c) & ~keep]
                    npos.setdefault((rec, c), 0)
                    npos[(rec, c)] += len(g_keep)
                    di = np.nonzero(dc == c)[0]
                    di = di[np.argsort(-ds[di], kind="stable")]
                    used = np.zeros(len(g_keep), bool)
                    for j in di:
                        iou_k = iou_xyxy(db[j][None], g_keep)[0] if len(g_keep) else np.zeros(0)
                        if len(iou_k):
                            iou_k = np.where(used, -1, iou_k)
                        best = int(np.argmax(iou_k)) if len(iou_k) else -1
                        if best >= 0 and iou_k[best] >= 0.75:
                            used[best] = True
                            entries.setdefault((rec, c), []).append((float(ds[j]), 1))
                            continue
                        if len(g_ign) and iou_xyxy(db[j][None], g_ign)[0].max() >= 0.5:
                            continue
                        entries.setdefault((rec, c), []).append((float(ds[j]), 0))
        classes = sorted({c for (_, c) in npos})
        recs = sorted({r for (r, _) in npos})
        if not recs:
            continue

        def ap(sample):
            aps = []
            for c in classes:
                sc, tp, P = [], [], 0
                for r in sample:
                    P += npos.get((r, c), 0)
                    for s_, t_ in entries.get((r, c), []):
                        sc.append(s_)
                        tp.append(t_)
                if P == 0:
                    continue
                o = np.argsort(-np.asarray(sc), kind="stable")
                tp_ = np.asarray(tp, float)[o]
                ctp, cfp = np.cumsum(tp_), np.cumsum(1 - tp_)
                rec_ = ctp / P
                prec = ctp / np.maximum(ctp + cfp, 1e-12)
                prec = np.maximum.accumulate(prec[::-1])[::-1] if len(prec) else prec
                pts = np.linspace(0, 1, 101)
                idx = np.searchsorted(rec_, pts, side="left")
                aps.append(float(np.mean([prec[i] if i < len(prec) else 0.0 for i in idx])))
            return float(np.mean(aps)) if aps else float("nan")

        plan = stats.resample_plan(recs, B=B, seed=seed)
        est = ap(plan[0])
        vals = np.asarray([ap(sm) for sm in plan[1]])
        vals = vals[np.isfinite(vals)]
        se = float(np.std(vals, ddof=1)) if len(vals) > 10 else float("nan")
        r = dict(ap75=est, se=se, recordings=len(recs), positives=int(sum(npos.values())))
        if np.isfinite(se) and se > 0:
            r["power_1pt_difference"] = phi(0.01 / (sqrt(2.0) * se) - 1.96)
        res[sname] = r
    return res


# ------------------------------------------------------------------------------------------------ tests
def test_weights_equal_replication():
    rng = np.random.default_rng(11)
    items = []
    for r in range(4):
        _, _, it = coco_inputs(rng, 6, 3, tie_scores=True)
        for x in it:
            x["rec"] = "rec{}".format(r)
        items += it
    tables = apeval.match_tables(items, 3)
    w = {"rec0": 2, "rec1": 0, "rec2": 3, "rec3": 1}
    rep = dict(thrs=tables["thrs"], num_classes=3, recs=[], npos={}, dets={}, n_images={})
    for r in tables["recs"]:
        for j in range(w[r]):
            name = "{}#{}".format(r, j)
            rep["recs"].append(name)
            rep["n_images"][name] = tables["n_images"][r]
            for (rr, c), n in tables["npos"].items():
                if rr == r:
                    rep["npos"][(name, c)] = n
            for (rr, c), v in tables["dets"].items():
                if rr == r:
                    rep["dets"][(name, c)] = v
    a = apeval.ap_from_tables(tables, w)
    b = apeval.ap_from_tables(rep)
    check("weighted AP equals AP on replicated recordings (ties, copies adjacent)",
          all(close(a[k], b[k]) for k in ("mAP", "AP50", "AP75")) and a["n_images"] == 6 * 3,
          "{:.6f} vs {:.6f}".format(a["mAP"], b["mAP"]))
    z = apeval.ap_from_tables(tables, {"rec0": 1, "rec1": 1, "rec2": 1, "rec3": 1})
    full = apeval.ap_from_tables(tables)
    check("missing weights default to 1", close(z["mAP"], full["mAP"]))


def test_tables_equal_coco():
    from p11 import apeval as A
    g = {0: (np.array([[10, 10, 30, 30], [50, 50, 90, 70]], float), np.array([0, 1])),
         1: (np.array([[5, 5, 25, 45]], float), np.array([0]))}
    d = dict(img=np.array([0, 0, 1]), box=np.array([[10, 10, 30, 30], [50, 50, 90, 70], [5, 5, 25, 45]], float),
             score=np.array([0.9, 0.8, 0.7]), cls=np.array([0, 1, 0]))
    d2 = dict(d, box=d["box"] + np.array([[10, 0, 10, 0], [20, 0, 20, 0], [10, 0, 10, 0]], float))

    def items_of(gt, dd):
        out = []
        for im in sorted(gt):
            m = dd["img"] == im
            out.append(dict(rec="r", t_idx=im, gt_box=gt[im][0], gt_cls=gt[im][1], gt_keep=np.ones(len(gt[im][1]), bool),
                            ign_box=np.zeros((0, 4)), det_box=dd["box"][m], det_score=dd["score"][m],
                            det_cls=dd["cls"][m]))
        return out
    ok = True
    for dd in (d, d2):
        r1 = A.coco_ap(g, dd, 2)
        r2 = A.ap_from_tables(A.match_tables(items_of(g, dd), 2))
        ok &= all(close(r1[k], r2[k]) for k in ("mAP", "AP50", "AP75"))
    check("match_tables + ap_from_tables equal coco_ap on the perfect and shifted cases", ok)
    rng = np.random.default_rng(5)
    ok = True
    for _ in range(25):
        gt, dd, _ = coco_inputs(rng, 8, 3)
        r1 = A.coco_ap(gt, dd, 3)
        r2 = A.ap_from_tables(A.match_tables(items_of(gt, dd), 3))
        ok &= all(close(r1[k], r2[k]) for k in ("mAP", "AP50", "AP75"))
        ok &= all(close(r1["per_class"][c], r2["per_class"][c]) for c in r1["per_class"])
    check("tables equal coco_ap on 25 random image sets", ok)
    # max_dets: 120 detections in one image, the lowest 20 are cut
    gt = {0: (np.array([[0, 0, 10, 10]], float), np.array([0]))}
    sc = np.linspace(0.99, 0.01, 120)
    dd = dict(img=np.zeros(120, int), box=np.tile([[50, 50, 60, 60]], (120, 1)).astype(float), score=sc,
              cls=np.zeros(120, int))
    dd["box"][-1] = [0, 0, 10, 10]  # the only true positive has the lowest score: cut by max_dets 100
    r1 = A.coco_ap(gt, dd, 1)
    r2 = A.ap_from_tables(A.match_tables(items_of(gt, dd), 1))
    check("at most 100 detections per image, as coco_ap", close(r1["mAP"], r2["mAP"]) and r2["mAP"] == 0.0)


def test_shard_ap(tmp):
    rng = np.random.default_rng(21)
    arms = (("sync", 0), ("lag", 1), ("lag", 2))
    shards = [make_shard(tmp, "apcell", "rec{:02d}".format(i), rng, arms=arms) for i in range(4)]
    ok = True
    for arm, k in ((0, 0), (1, 1), (1, 2)):
        for flt in ({}, {"min_side": 10, "min_diag": 30}):
            r1 = old_shard_ap(shards, 3, arm=arm, k=k, **flt)
            r2 = apeval.shard_ap(shards, 3, arm=arm, k=k, **flt)
            ok &= all(close(r1[x], r2[x]) for x in ("mAP", "AP50", "AP75"))
    check("shard_ap equals the earlier coco_ap assembly (three passes, with and without the size filter)", ok)
    fr = apeval.common_frames(shards, [("sync", 0), ("lag", 2)])
    check("common_frames: decision times stored for both passes", len(fr) == 4 * 30 and ("rec00", 5) in fr)
    sub = {x for x in fr if x[1] < 10}
    it = apeval.image_items(shards, "sync", 0, frames=sub)
    check("image_items: one item per stored frame, frames restriction honoured", len(it) == 4 * 10
          and all(x["t_idx"] < 10 for x in it))
    check("size_ok: strict uses >", bool(apeval.size_ok([[0, 0, 10, 10]], 10, 0)[0])
          and not bool(apeval.size_ok([[0, 0, 10, 10]], 10, 0, strict=True)[0]))
    # ignore regions: detections on them are dropped
    rng = np.random.default_rng(4)
    sh_i = [make_shard(tmp, "igncell", "rec{:02d}".format(i), rng, ign=True, dets_px=0.0) for i in range(2)]
    with_ign = apeval.shard_ap(sh_i, 3)
    no_ign = [dict(s) for s in sh_i]
    for s in no_ign:
        s.pop("lab_ign_box")
        s.pop("lab_ign_t_idx")
    without = apeval.shard_ap(no_ign, 3)
    check("ignore regions absorb the detections placed on them", with_ign["mAP"] > without["mAP"] + 0.05,
          "{:.3f} vs {:.3f}".format(with_ign["mAP"], without["mAP"]))
    dagr_like = apeval.shard_ap(shards, 3, min_side=10, min_diag=15, strict=True, filter_dets=False)
    check("filter_dets=False keeps small detections (lower AP with the same ground truth)",
          dagr_like["mAP"] <= apeval.shard_ap(shards, 3, min_side=10, min_diag=15, strict=True)["mAP"] + 1e-12)


def test_stratum(tmp):
    # hand case: one object in the stratum, one outside; the outside one draws the top-scoring detection
    gb = np.array([[10, 10, 40, 40], [100, 100, 130, 130]], float)
    item = dict(rec="r", t_idx=0, gt_box=gb, gt_cls=np.array([0, 0]), gt_keep=np.array([True, False]),
                ign_box=np.zeros((0, 4)), det_box=np.array([[10, 10, 40, 40], [102, 100, 132, 130]], float),
                det_score=np.array([0.9, 0.95]), det_cls=np.array([0, 0]))
    t = apeval.match_tables([item], 1, iou_thrs=(0.75,))
    keep_all = dict(item, gt_keep=np.array([True]), gt_box=gb[:1], gt_cls=np.array([0]))
    t2 = apeval.match_tables([keep_all], 1, iou_thrs=(0.75,))
    a1, a2 = apeval.ap_from_tables(t)["AP75"], apeval.ap_from_tables(t2)["AP75"]
    check("stratum AP: ground truth outside the stratum and the detection matched to it do not count",
          close(a1, 1.0) and a2 < 0.6, "{:.3f} vs {:.3f}".format(a1, a2))
    # equality with the Phase-0 version on synthetic shards (continuous scores, no ties)
    rng = np.random.default_rng(8)
    shards = [make_shard(tmp, "stcell", "rec{:02d}".format(i), rng, n_t=25) for i in range(7)]
    err = {}
    for s in shards:
        rec = canonical_rec(s["meta"]["rec"])
        n = len(s["lab_t_idx"])
        pick = rng.random(n) < 0.8
        err[rec] = dict(t_idx=s["lab_t_idx"][pick], row=s["lab_row"][pick], rho=rng.uniform(0, 1, pick.sum()),
                        s=rng.uniform(5, 50, pick.sum()))
    old = old_stratum_ap75_se(shards, err, 0.5, 20.0, 60, 20261124)
    new = apeval.stratum_ap75_se(shards, err, 0.5, 20.0, 60, 20261124)
    ok = set(old) == set(new) == {"fast", "fast_or_small"}
    for s in old:
        for key in ("ap75", "se", "recordings", "positives", "power_1pt_difference"):
            ok &= key in new[s] and close(float(old[s][key]), float(new[s][key]), 1e-12)
    check("stratum_ap75_se equals the Phase-0 version (estimate, SE, counts, power)", ok,
          "fast {:.6f}/{:.6f}".format(old["fast"]["ap75"], new["fast"]["ap75"]))


def brute_nms(b, s, thr):
    order = np.argsort(-s, kind="stable")
    keep = []
    for i in order:
        if all(iou_xyxy(b[i][None], b[j][None])[0, 0] <= thr for j in keep):
            keep.append(i)
    return np.asarray(keep, int)


def edge_logit(p):
    """A float32 logit near logit(p) and its float32 probability: a threshold equal to that probability sits exactly
    on the anchor (the host compares float32 values with the threshold cast to float32)."""
    x = np.float32(np.log(p / (1 - p)))
    return x, float(nms.sigmoid(np.asarray([x], np.float32))[0])


def test_nms():
    rng = np.random.default_rng(2)
    ok = True
    for thr in (0.3, 0.45, 0.5, 0.65):
        for _ in range(40):
            b = rand_boxes(rng, 30, W=80, H=80, smin=5, smax=40)
            s = rng.random(30)
            ok &= np.array_equal(nms.nms(b, s, thr), brute_nms(b, s, thr))
    check("nms equals the brute-force torchvision rule on random boxes", ok)
    b = np.array([[0, 0, 2, 1], [0, 0, 1, 1]], float)  # IoU exactly 0.5
    check("nms suppresses only above the threshold (IoU 0.5 at threshold 0.5 keeps both)",
          len(nms.nms(b, [0.9, 0.8], 0.5)) == 2 and len(nms.nms(b, [0.9, 0.8], 0.49)) == 1)
    bb = np.array([[0, 0, 10, 10], [1, 0, 11, 10], [0, 0, 10, 10]], float)
    kept = nms.batched_nms(bb, np.array([0.9, 0.8, 0.85]), np.array([0, 0, 1]), 0.5)
    check("batched_nms suppresses within a class only, merged by score", kept.tolist() == [0, 2])

    # YOLOX keeps an anchor whose obj x cls_conf equals the threshold (>=); RetinaNet drops a score equal to it (>)
    l01, c01 = edge_logit(0.1)
    l005, c005 = edge_logit(0.05)
    check("edge probabilities near 0.1 and 0.05", abs(c01 - 0.1) < 1e-6 and abs(c005 - 0.05) < 1e-6)
    big = np.float32(30.0)  # sigmoid(30) == 1.0 in float32, so obj x cls_conf is the class probability itself
    box = np.array([[20, 20, 10, 10], [60, 60, 10, 10], [61, 60, 10, 10], [20, 20, 10, 10]], np.float32)
    obj = np.array([big, big, big, -big], np.float32)
    cls = np.array([[l01, -9.0], [3.0, -9.0], [2.0, -9.0], [3.0, -9.0]], np.float32)
    out = nms.yolox_post(box, obj, cls, conf=c01, nms_thr=0.45)
    lower = np.nextafter(l01, np.float32(-np.inf))
    cls_low = cls.copy()
    cls_low[0, 0] = lower
    out_low = nms.yolox_post(box, obj, cls_low, conf=c01, nms_thr=0.45)
    check("yolox_post keeps obj x cls_conf equal to conf (>=, about 0.1), suppresses within the class",
          sorted(out["index"].tolist()) == [0, 1] and np.allclose(out["box"][out["index"] == 0], [[15, 15, 25, 25]]))
    check("yolox_post drops the anchor one float below the threshold", sorted(out_low["index"].tolist()) == [1])
    check("yolox_post score is the class confidence", np.isclose(out["score"][out["index"] == 1][0], nms.sigmoid(
        np.float32(3.0))))
    cls2 = cls.copy()
    cls2[2] = [-9.0, 2.0]  # other class: no suppression
    out2 = nms.yolox_post(box, obj, cls2, conf=c01, nms_thr=0.45)
    check("yolox_post NMS is class-wise", sorted(out2["index"].tolist()) == [0, 1, 2])
    rbox = np.array([[5, 5, 20, 20], [95, 50, 20, 20], [50, 50, 10, 10]], np.float32)
    rcls = np.array([[3.0, -9.0], [-9.0, 3.0], [l005, -9.0]], np.float32)
    rout = nms.retinanet_post(rbox, rcls, (100, 100), conf=c005, nms_thr=0.5)
    check("retinanet_post drops a score equal to conf (>, about 0.05)", sorted(rout["index"].tolist()) == [0, 1])
    rcls_up = rcls.copy()
    rcls_up[2, 0] = np.nextafter(l005, np.float32(np.inf))
    rout_up = nms.retinanet_post(rbox, rcls_up, (100, 100), conf=c005, nms_thr=0.5)
    check("retinanet_post keeps the anchor one float above the threshold", sorted(rout_up["index"].tolist()) == [0, 1, 2])
    check("retinanet_post clips corners (x1, y1 >= 0; x2 <= W)",
          np.allclose(rout["box"][rout["index"] == 0], [[0, 0, 15, 15]])
          and np.allclose(rout["box"][rout["index"] == 1], [[85, 40, 100, 60]]))
    check("retinanet_post outputs class by class", rout["cls"].tolist() == [0, 1])
    # DAGr quirk
    dbox = np.array([[20, 20, 10, 10], [60, 60, 10, 10]], np.float32)
    dout = nms.dagr_post(dbox, np.array([0.005, 0.01], np.float32), np.array([[0.4, 0.1], [0.5, 0.2]], np.float32))
    check("DAGr: obj x c = 0.002 with obj x c x c = 0.0008 is dropped; obj x c = 0.005 kept with that score",
          dout["index"].tolist() == [1] and np.isclose(dout["score"][0], 0.005))
    rule = probecommon.anchor_rule("yolox", 0.05, 0.45)
    pf = nms.post_for_rule(rule, box, cls.astype(np.float16), obj.astype(np.float16))
    check("post_for_rule casts float16 logits and dispatches on the kind", sorted(pf["index"].tolist()) == [0, 1])
    bad = dict(rule, cmp=">")
    try:
        nms.post_for_rule(bad, box, cls, obj)
        refused = False
    except ValueError:
        refused = True
    check("post_for_rule refuses a rule whose comparison is not the host's", refused)


def make_anchor_shard(tmp, cell, rec, rng, kind="yolox", n_t=8, A=90, C=2):
    label_us = 600_000 + np.arange(n_t) * 40_000
    boxes = [rand_boxes(rng, 3, W=300, H=200, smin=10, smax=50) for _ in range(n_t)]
    cls = [rng.integers(0, C, 3) for _ in range(n_t)]
    w = schema.ShardWriter(cell, rec, C, meta={"img_hw": [200, 300], "mode": "step"})
    passes = schema.canonical_passes(["sync", "lag", "withheld"], [1, 2], "step")
    if kind == "yolox":
        rule = probecommon.anchor_rule("yolox", 0.1, 0.45)
        grid = {"strides": [8], "grid_hw": [[9, 10]], "level_offsets": [0, A], "input_hw": [200, 300]}
    else:
        rule = probecommon.anchor_rule("retinanet", 0.05, 0.5)
        grid = {"level_offsets": [0, A], "per_cell": 9, "grid_hw": [[2, 5]], "input_hw": [200, 300]}
    coll = probecommon.AnchorCollector(w, passes, rule, grid)
    hw = (200, 300)
    for t in range(n_t):
        coll.begin(t)
        for arm, k in passes:
            if arm == "lag" and t < k:
                continue
            src = rng.integers(0, 3, A)
            xyxy = jitter(rng, boxes[t][src], 6.0)
            cx, cy = (xyxy[:, 0] + xyxy[:, 2]) / 2, (xyxy[:, 1] + xyxy[:, 3]) / 2
            bw, bh = np.abs(xyxy[:, 2] - xyxy[:, 0]) + 2, np.abs(xyxy[:, 3] - xyxy[:, 1]) + 2
            if kind != "yolox":
                cx = cx - 40 * (rng.random(A) < 0.1)  # some boxes leave the frame: clipping matters
            box = np.stack([cx, cy, bw, bh], 1).astype(np.float32)
            cl = rng.normal(-2.0, 2.0, (A, C)).astype(np.float16).astype(np.float32)
            ob = rng.normal(-1.0, 2.0, A).astype(np.float16).astype(np.float32) if kind == "yolox" else None
            host = nms.post_for_rule(rule, box, cl, ob, hw)
            w.add_dets(t, host["box"], host["score"], host["cls"], arm=arm, k=k)
            coll.add_pass(arm, k, box, cl, ob)
        coll.end()
    labels = schema.make_labels(label_us, boxes, cls, frame_us=label_us)
    arrays = w.arrays(labels)
    return save(tmp, cell, rec, arrays), arrays


def test_replay(tmp):
    rng = np.random.default_rng(13)
    dumps = os.path.join(tmp, "dumps")
    paths = [make_anchor_shard(dumps, "anc_yolox", "rec{:02d}".format(i), rng)[0] for i in range(2)]
    paths += [make_anchor_shard(dumps, "anc_retina", "rec{:02d}".format(i), rng, kind="retinanet")[0]
              for i in range(2)]
    y = [schema.load_shard(p) for p in paths[:2]]
    r = [schema.load_shard(p) for p in paths[2:]]
    ry, rr = nms.reproduce_check(y), nms.reproduce_check(r)
    check("reproduce_check: YOLOX anchors reproduce every stored detection", ry["pass"] and ry["fraction"] == 1.0
          and ry["stored"] > 50 and set(ry["passes"]) == {"sync_k0", "lag_k1", "lag_k2", "withheld_k0"},
          "{} stored, {}".format(ry["stored"], sorted(ry["passes"])))
    check("reproduce_check: RetinaNet anchors (clipped) reproduce every stored detection",
          rr["pass"] and rr["fraction"] == 1.0 and rr["stored"] > 50, "{} stored".format(rr["stored"]))
    one = nms.replay(y[0], 3, 0)
    m = (y[0]["det_t_idx"] == 3) & (y[0]["det_arm"] == 0)
    check("replay of one pass returns the stored detections and anchor flat indices",
          len(one["box"]) == int(m.sum()) and np.allclose(np.sort(one["score"]), np.sort(y[0]["det_score"][m]))
          and len(one["flat"]) == len(one["box"]))
    # tests.synth shards with anchors (WP03)
    try:
        from tests import synth
        sy = synth.synth_cell("synth_anc", 2, 7, with_dets=True, with_anchors=True, T=30)
        rs = nms.reproduce_check(sy)
        sy_bad = [dict(s) for s in sy]
        sy_bad[0]["det_box"] = sy[0]["det_box"].copy()
        sy_bad[0]["det_box"][0] += 50.0
        rs_bad = nms.reproduce_check(sy_bad)
        check("reproduce_check on tests.synth shards with anchors: fraction 1.0; one perturbed box lowers it",
              rs["pass"] and rs["fraction"] == 1.0 and rs["stored"] > 0 and rs_bad["fraction"] < 1.0,
              "{} stored, perturbed {:.4f}".format(rs["stored"], rs_bad["fraction"]))
    except Exception as e:  # noqa: BLE001 - an interface change of tests.synth is a failure of this check
        check("reproduce_check on tests.synth shards with anchors", False, repr(e))
    # a perturbed stored detection lowers the fraction below 1
    p, arrays = make_anchor_shard(dumps, "anc_bad", "rec00", np.random.default_rng(13))
    bad = dict(arrays)
    bad["det_box"] = arrays["det_box"].copy()
    hit = (arrays["det_t_idx"] <= 1) & (arrays["det_arm"] == 0)  # every sync detection of two decision times
    bad["det_box"][hit] += 40.0
    os.remove(p)
    save(dumps, "anc_bad", "rec00", bad)
    rb = nms.reproduce_check([schema.load_shard(os.path.join(dumps, "anc_bad", "rec00.npz"))])
    check("a perturbed stored detection lowers the reproduced fraction below 1", rb["fraction"] < 1.0)
    # the command line
    env = dict(os.environ, P11_LOCAL_TEST="1")
    script = os.path.join(CODE, "scripts", "anchor_check.py")
    out_ok = os.path.join(tmp, "anchor_ok.json")
    c1 = subprocess.run([sys.executable, script, "--dumps", dumps, "--cell", "anc_yolox", "--out", out_ok],
                        cwd=CODE, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    res = json.load(open(out_ok, encoding="utf-8")) if os.path.exists(out_ok) else {}
    check("anchor_check.py exits 0 on a reproduced cell and writes the JSON", c1.returncode == 0 and res.get("pass"),
          c1.stdout.decode("utf-8", "replace").strip().splitlines()[-1] if c1.stdout else "")
    out_bad = os.path.join(tmp, "anchor_bad.json")
    c2 = subprocess.run([sys.executable, script, "--dumps", dumps, "--cell", "anc_bad", "--out", out_bad],
                        cwd=CODE, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    check("anchor_check.py exits 2 when a pass falls below 99%", c2.returncode == 2)
    c3 = subprocess.run([sys.executable, script, "--dumps", dumps, "--cell", "anc_yolox", "--recs", "rec01", "--out",
                         os.path.join(tmp, "anchor_one.json")], cwd=CODE, env=env, stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT)
    one = json.load(open(os.path.join(tmp, "anchor_one.json"), encoding="utf-8"))
    check("anchor_check.py --recs restricts the recordings", c3.returncode == 0 and one["shards"] == 1)


def main(tmp):
    os.makedirs(tmp, exist_ok=True)
    test_weights_equal_replication()
    test_tables_equal_coco()
    test_shard_ap(tmp)
    test_stratum(tmp)
    test_nms()
    test_replay(tmp)
    print("SELFTEST apnms", "FAILED: " + ", ".join(FAILS) if FAILS else "ALL PASSED")
    return 1 if FAILS else 0


if __name__ == "__main__":
    os.environ.setdefault("P11_LOCAL_TEST", "1")
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "."))
