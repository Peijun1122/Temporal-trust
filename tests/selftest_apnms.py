"""Self-test of the AP tables: weighted AP equals replication, table AP equals a direct COCO-style AP (coco_ap
below, the reference), image items with size filters and ignore regions, stratum AP.

Run: P11_LOCAL_TEST=1 python tests/selftest_apnms.py <tmpdir>   (numpy only; no detector, no torch)
"""
import os
import sys

import numpy as np

CODE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, CODE)
from p11 import apeval, guard, schema  # noqa: E402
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


# ------------------------------------------------------------------------------------------------ references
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


def shard_ap(shards, num_classes, arm=0, k=0, min_side=0.0, min_diag=0.0, strict=False, filter_dets=True):
    """AP of the detections of one base pass through image_items, match_tables and ap_from_tables."""
    items = apeval.image_items(shards, arm, k, ap_filter=dict(min_side=min_side, min_diag=min_diag, strict=strict,
                                                              filter_dets=filter_dets))
    return apeval.ap_from_tables(apeval.match_tables(items, num_classes)) if items else None


def old_shard_ap(shards, num_classes, arm=0, k=0, min_side=0.0, min_diag=0.0):
    """AP of one base pass assembled directly for coco_ap (reference of shard_ap)."""
    gt, dets = {}, dict(img=[], box=[], score=[], cls=[])
    for s in shards:
        rec = s["meta"]["rec"]
        fr = s["det_frames"]
        tset = sorted(set(int(t) for t, a, kk in fr if a == arm and kk == k))
        sel = (s["det_arm"] == arm) & (s["det_k"] == k)
        for ti in tset:
            m = s["lab_t_idx"] == ti
            b, c = s["lab_box"][m], s["lab_cls"][m].astype(int)
            keep = apeval.size_ok(b, min_side, min_diag)
            gt[(rec, ti)] = (b[keep], c[keep])
        db = s["det_box"]
        sel = sel & apeval.size_ok(db, min_side, min_diag) if len(db) else sel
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
    return coco_ap(g2, d2, num_classes)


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
        r1 = coco_ap(g, dd, 2)
        r2 = apeval.ap_from_tables(apeval.match_tables(items_of(g, dd), 2))
        ok &= all(close(r1[k], r2[k]) for k in ("mAP", "AP50", "AP75"))
    check("match_tables + ap_from_tables equal coco_ap on the perfect and shifted cases", ok)
    rng = np.random.default_rng(5)
    ok = True
    for _ in range(25):
        gt, dd, _ = coco_inputs(rng, 8, 3)
        r1 = coco_ap(gt, dd, 3)
        r2 = apeval.ap_from_tables(apeval.match_tables(items_of(gt, dd), 3))
        ok &= all(close(r1[k], r2[k]) for k in ("mAP", "AP50", "AP75"))
        ok &= all(close(r1["per_class"][c], r2["per_class"][c]) for c in r1["per_class"])
    check("tables equal coco_ap on 25 random image sets", ok)
    # max_dets: 120 detections in one image, the lowest 20 are cut
    gt = {0: (np.array([[0, 0, 10, 10]], float), np.array([0]))}
    sc = np.linspace(0.99, 0.01, 120)
    dd = dict(img=np.zeros(120, int), box=np.tile([[50, 50, 60, 60]], (120, 1)).astype(float), score=sc,
              cls=np.zeros(120, int))
    dd["box"][-1] = [0, 0, 10, 10]  # the only true positive has the lowest score: cut by max_dets 100
    r1 = coco_ap(gt, dd, 1)
    r2 = apeval.ap_from_tables(apeval.match_tables(items_of(gt, dd), 1))
    check("at most 100 detections per image, as coco_ap", close(r1["mAP"], r2["mAP"]) and r2["mAP"] == 0.0)


def test_shard_ap(tmp):
    rng = np.random.default_rng(21)
    arms = (("sync", 0), ("lag", 1), ("lag", 2))
    shards = [make_shard(tmp, "apcell", "rec{:02d}".format(i), rng, arms=arms) for i in range(4)]
    ok = True
    for arm, k in ((0, 0), (1, 1), (1, 2)):
        for flt in ({}, {"min_side": 10, "min_diag": 30}):
            r1 = old_shard_ap(shards, 3, arm=arm, k=k, **flt)
            r2 = shard_ap(shards, 3, arm=arm, k=k, **flt)
            ok &= all(close(r1[x], r2[x]) for x in ("mAP", "AP50", "AP75"))
    check("table AP of image_items equals the direct coco_ap assembly (three passes, with and without the size "
          "filter)", ok)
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
    with_ign = shard_ap(sh_i, 3)
    no_ign = [dict(s) for s in sh_i]
    for s in no_ign:
        s.pop("lab_ign_box")
        s.pop("lab_ign_t_idx")
    without = shard_ap(no_ign, 3)
    check("ignore regions absorb the detections placed on them", with_ign["mAP"] > without["mAP"] + 0.05,
          "{:.3f} vs {:.3f}".format(with_ign["mAP"], without["mAP"]))
    dagr_like = shard_ap(shards, 3, min_side=10, min_diag=15, strict=True, filter_dets=False)
    check("filter_dets=False keeps small detections (lower AP with the same ground truth)",
          dagr_like["mAP"] <= shard_ap(shards, 3, min_side=10, min_diag=15, strict=True)["mAP"] + 1e-12)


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


def main(tmp):
    os.makedirs(tmp, exist_ok=True)
    test_weights_equal_replication()
    test_tables_equal_coco()
    test_shard_ap(tmp)
    test_stratum(tmp)
    print("SELFTEST apnms", "FAILED: " + ", ".join(FAILS) if FAILS else "ALL PASSED")
    return 1 if FAILS else 0


if __name__ == "__main__":
    os.environ.setdefault("P11_LOCAL_TEST", "1")
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "."))
