"""Gate B (PE4, H7): per-output frame decisions from event-estimated displacement, and the stitching decomposition.

PE4 (preregistration section 7). PKU-DAVIS-SOD, frame ages of one to four intervals pooled; every decision time at
every age is one image. Policies act per anchor on the stored frame-used pass (lag k) and frame-withheld pass
(withheld, 0 on step and stateless cells, withheld, k on persistent cells) of the anchor dump (contract 3.4) and are
followed by the detector's own threshold and NMS (p11.nms.post_for_rule with the cell's anchor rule):

  always_frame  class, objectness and box of the frame-used pass;
  never_frame   all three from the frame-withheld pass;
  per_output    per bin, the class and the box each come from one pass, value (cls_src, box_src) in {f, w}^2; YOLOX
                objectness follows the box, and on the RetinaNet head presence is the class score, so it follows the
                class;
  shared        per bin, one weight w of registration.shared_weights (weight of the frame-used pass) mixes class and
                objectness logits, box centres and log width and height of both passes; w = 1 is always_frame and
                w = 0 never_frame, exactly;
  fixed_split   class from the frame-used pass, box (and YOLOX objectness) from the frame-withheld pass.

Bins: rho_hat bins with edges [0, min_rho] + lambda_bin_edges + [inf] (rho_bins), ages pooled. An anchor takes the
rho_hat of the withheld detection (p11.motion det table, score >= 0.3) whose box has the highest IoU (>= 0.5) with the
anchor's box in the withheld pass of that table; ground truth takes the rho_hat of its candidate row. Anchors and ground
truth without an estimate at their age fall in the age bin n_rho + k - 1: the age-only rule, the same per-output
selection fitted per frame age (preregistration section 6).

Fitting (fit): per bin, every candidate value is applied to all anchors of the training images and scored by AP75 on
the ground truth of that bin; other ground truth is ignored and detections matched to it at IoU >= 0.5 are dropped.
The best value wins; ties go to the value closest to always-frame. Bins without training ground truth keep
always-frame. Evaluation (evaluate, jackknife_effects): the images of each fold use the values fitted on the other
four folds; the five folds form one set of AP tables. Fast stratum: label rho per interval at the image's age >= the
registered fast threshold (objects without a label displacement are not fast); overall: all ground truth after the
dataset's AP filter.

Criteria per detector (run): against shared and fixed_split, fast-stratum AP75 difference >= 1.0 point and lower
one-sided 97.5% jackknife limit > 0; overall mAP lower 95% limit >= -0.3 points against always_frame; refit within
every deletion (crossfit.crossfit_jackknife with fold membership fixed). p = max of the three one-sided p-values, 1 when
a point estimate is below 1.0, when the detector is missing or when its sample is insufficient. Gate B passes iff
min(2 p(2), p(3)) <= 0.025 (stats.gate_b_rule, Hochberg). ERA-Det is the mean over its accepted fine-tunes, CAFR over
its completed seeds, FAOD uses its persistent streams; one deletion removes the recording from every cell used.

Stitching (secondary, plan E15 (5)): at k = 0, 1, 2 (k = 0 takes the synchronous pass as frame-used), every
combination of the sources of class, objectness and box (YOLOX, 2^3) or class and box (RetinaNet, 2^2); main effect of
a factor = mean over the other factors' levels of AP(factor = f) - AP(factor = w), with jackknife intervals. Predicted:
in the fast stratum at k >= 1 the class term is positive and the box term negative.

Speed: per cell the uniform outputs of the seven distinct actions are post-processed once per image and matched once at
IoU 0.75 against every bin, so a fit for any training set is an argmax over recording-weighted AP sums with no new NMS.
Cross-fitted outputs are memoized per image and per-anchor action vector, so deletions that reproduce the full-data fit
cost no new NMS. Anchors stay as views of the loaded shard arrays (fp32 boxes, fp16 logits cast at use).

numpy only, Python 3.8 compatible.
"""
import itertools
import json

import numpy as np

from . import analysis as _A
from . import apeval, crossfit, motion, nms, stats
from .candidates import iou_xyxy
from .schema import ARMS

POLICIES = ("always_frame", "never_frame", "per_output", "shared", "fixed_split")
PER_OUTPUT_VALUES = (("f", "f"), ("f", "w"), ("w", "f"), ("w", "w"))   # tie order: closest to always-frame first
SHARED_WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
CONSTANT = {"always_frame": ("f", "f"), "never_frame": ("w", "w"), "fixed_split": ("f", "w")}
ALWAYS_VALUE = {"per_output": ("f", "f"), "shared": 1.0, "always_frame": ("f", "f"), "never_frame": ("w", "w"),
                "fixed_split": ("f", "w")}
FIT_IOU = 0.75
IGNORE_IOU = 0.5
MAX_DETS = 100
KEY_STRIDE = 1 << 20
FAST_THRS = (0.75,)
TIE_TOL = 1e-12
STRATA = ("overall", "fast")
LOAD_KEYS = ("anc_t_idx", "anc_flat", "anc_level", "anc_box", "anc_cls", "anc_obj", "anc_mask", "anc_frames",
             "det_t_idx", "det_box", "det_score", "det_cls", "det_arm", "det_k", "det_frames",
             "lab_us", "lab_t_idx", "lab_row", "lab_box", "lab_cls", "lab_track", "lab_track_probe", "lab_frame_us",
             "lab_frame_idx", "lab_eval", "lab_decision", "lab_ign_box", "lab_ign_t_idx",
             "t_idx", "obj", "arm", "k", "box", "cand")
PE4_STATS = {
    "shared": [(1.0, "per_output", "fast", "AP75"), (-1.0, "shared", "fast", "AP75")],
    "fixed_split": [(1.0, "per_output", "fast", "AP75"), (-1.0, "fixed_split", "fast", "AP75")],
    "overall": [(1.0, "per_output", "overall", "mAP"), (-1.0, "always_frame", "overall", "mAP")],
}
_SYNC, _LAG, _WH = ARMS["sync"], ARMS["lag"], ARMS["withheld"]
_BUILDS = [0]


# --------------------------------------------------------------------------------------------- bins and settings
def rho_bins(reg, ds):
    """Edges of the PE4 rho_hat bins: [0, min_rho] + registration.lambda_bin_edges[ds] (the Phase-0 quintiles of total
    rho among moving objects, lags pooled) + [inf]. Bin 0 lies below min_rho; age bins follow the rho bins."""
    min_rho = float(reg.get("min_rho", 0.10))
    lam = reg.get("lambda_bin_edges") or {}
    inner = lam.get(ds) if isinstance(lam, dict) else lam
    if inner is None:
        raise KeyError("rho_bins: registration.lambda_bin_edges has no entry {!r}".format(ds))
    inner = sorted(set(float(e) for e in inner if np.isfinite(float(e)) and float(e) > min_rho))
    return np.asarray([0.0, min_rho] + inner + [np.inf], dtype=np.float64)


def _rho_bin(rho, edges):
    """Bin index of finite rho >= 0 among the edges ([e_b, e_b+1)); -1 for nan."""
    rho = np.asarray(rho, dtype=np.float64)
    n = len(edges) - 1
    b = np.clip(np.searchsorted(edges, rho, side="right") - 1, 0, n - 1)
    return np.where(np.isfinite(rho), b, -1).astype(np.int64)


def _crit(spec, reg, name, default):
    """Criterion value: spec["criteria"][name] names a registration key or holds a number; else registration[name]."""
    crit = dict(spec.get("criteria") or {}) if isinstance(spec, dict) else {}
    v = crit.get(name, name)
    if isinstance(v, str):
        return reg[v] if v in reg else reg.get(name, default)
    return v if v is not None else default


def _spec_ks(spec, default):
    ks = spec.get("ks") if isinstance(spec, dict) else None
    return tuple(sorted(set(int(k) for k in (ks if ks else default))))


def _rule_key(rule):
    return json.dumps(dict(rule), sort_keys=True, default=str)


def _same_rule(a, b):
    return (a.get("kind") == b.get("kind") and abs(float(a.get("conf", 0)) - float(b.get("conf", 0))) < 1e-9 and
            abs(float(a.get("nms", 0)) - float(b.get("nms", 0))) < 1e-9 and a.get("cmp") == b.get("cmp"))


def _clip_hw(meta):
    grid = meta.get("anchor_grid") or {}
    hw = grid.get("input_hw") or meta.get("img_hw")
    return None if hw is None else (float(hw[0]), float(hw[1]))


def _ap_filter(reg, ds):
    f = dict((reg.get("ap_filter") or {}).get(ds) or {})
    return (float(f.get("min_side", 0.0) or 0.0), float(f.get("min_diag", 0.0) or 0.0), bool(f.get("strict", False)),
            bool(f.get("filter_dets", True)))


# --------------------------------------------------------------------------------------------- images
class ImageSet(list):
    """The policy images of one cell (a list of image dicts) with their shared settings and caches.

    Attributes: cell, dataset, edges (rho_hat bin edges), n_rho, n_bins (n_rho + max age), ks, rule (anchor rule),
    num_classes, kind ("yolox" | "retinanet"), fast_thr, mode, counts, build (identity of the build that made the
    images; subsets and age-only copies keep it), cache (fit tables)."""

    def __init__(self, items=(), **attrs):
        list.__init__(self, items)
        self.cell = attrs.get("cell")
        self.dataset = attrs.get("dataset")
        self.edges = np.asarray(attrs.get("edges", [0.0, np.inf]), dtype=np.float64)
        self.n_rho = int(attrs.get("n_rho", len(self.edges) - 1))
        self.n_bins = int(attrs.get("n_bins", self.n_rho))
        self.ks = tuple(attrs.get("ks", ()))
        self.rule = attrs.get("rule")
        self.num_classes = int(attrs.get("num_classes", 0))
        self.kind = attrs.get("kind")
        self.fast_thr = attrs.get("fast_thr")
        self.mode = attrs.get("mode")
        self.counts = dict(attrs.get("counts") or {})
        self.build = attrs.get("build", 0)
        self.cache = {}

    def settings(self):
        return dict(cell=self.cell, dataset=self.dataset, edges=self.edges, n_rho=self.n_rho, n_bins=self.n_bins,
                    ks=self.ks, rule=self.rule, num_classes=self.num_classes, kind=self.kind, fast_thr=self.fast_thr,
                    mode=self.mode, counts=self.counts, build=self.build)

    def recs(self):
        return sorted(set(im["rec"] for im in self))


def subset(images, keep):
    """ImageSet of the images for which keep(img) is true (same settings and image dicts, fresh caches)."""
    st = images.settings() if isinstance(images, ImageSet) else {}
    return ImageSet([im for im in images if keep(im)], **st)


def age_only(images):
    """The age-only rule: copies of the images whose anchors and ground truth all sit in their age bin n_rho + k - 1
    (k >= 1); anchors, boxes and logits are shared with the originals."""
    st = images.settings()
    out = []
    for im in images:
        k = int(im["k"])
        ab = n = None
        if k >= 1:
            ab = np.full(len(im["anc_bin"]), images.n_rho + k - 1, dtype=np.int64)
            n = np.full(len(im["gt_bin"]), images.n_rho + k - 1, dtype=np.int64)
        out.append(dict(im, anc_bin=ab if ab is not None else im["anc_bin"],
                        gt_bin=n if n is not None else im["gt_bin"]))
    return ImageSet(out, **st)


def _cell_cfg(ctx, cell):
    cells = ctx["cells"] if "cells" in ctx else {}
    return dict(cells[cell]) if cell in cells else {}


def _split_by_rec(m):
    out = {}
    for name in ("cand", "det"):
        tab = m.get(name) or {}
        if "rec" not in tab or not len(tab["rec"]):
            continue
        recs = np.asarray(tab["rec"]).astype(str)
        for r in sorted(set(recs.tolist())):
            sel = np.nonzero(recs == r)[0]
            out.setdefault(r, {})[name] = {c: np.asarray(v)[sel] for c, v in tab.items()}
    return out


def _motion_source(ctx, cell):
    """Per-recording motion tables from ctx["motion"][cell] ({"cand", "det", "log"} or a list of per-shard
    estimates); None when the context has none for this cell."""
    if "motion" not in ctx:
        return None
    try:
        m = ctx["motion"][cell]
    except KeyError:
        return None
    if isinstance(m, (list, tuple)):
        m = motion.concat(m)
    if not isinstance(m, dict) or "cand" not in m or "det" not in m:
        return None
    return _split_by_rec(m)


def _groups(values):
    """{value: sorted row indices} of an integer array."""
    v = np.asarray(values).astype(np.int64).reshape(-1)
    out = {}
    if not len(v):
        return out
    order = np.argsort(v, kind="stable")
    vs = v[order]
    cuts = np.nonzero(np.diff(vs))[0] + 1
    for a, b in zip(np.r_[0, cuts], np.r_[cuts, len(vs)]):
        out[int(vs[a])] = order[a:b]
    return out


def build_images(ctx, cell, ks, rule=None):
    """PolicyImage dicts of one cell (an ImageSet), one per (recording, decision time with an anchor record, k in ks).

    Image keys: uid, build, cell, rec, t_idx, k, C, n_bins, rule, hw, filter (AP size filter of the dataset), box_f,
    box_w (A, 4) cx cy w h, cls_f, cls_w (A, C) logits, obj_f, obj_w (A,) logits or None (RetinaNet), anc_bin, anc_rho_hat,
    anc_det (row of the withheld detection linked to the anchor, -1 none), anc_dx, anc_dy (d_hat at k), anc_s_hat,
    gt_box (G, 4) x1 y1 x2 y2, gt_cls, gt_row, gt_bin, gt_fast, gt_rho (label rho at k), gt_rho_hat, gt_linked,
    gt_s_hat, gt_dhat (G, 2) (the candidate's d_hat), gt_s, gt_speed (px/ms), gt_dlab (G, 2) (label size, speed and
    displacement at k), ign_box. k = 0 takes the synchronous pass as frame-used (stitching); its bins are -1 and its
    fast flag uses the label displacement over one interval. An image needs both passes stored at that decision time
    (det_frames); anchors whose mask lacks either pass are dropped and counted. Anchors link to the withheld
    detections through their box in the pass (withheld, 0), the pass of the motion table (stream 0 on persistent
    cells)."""
    reg = ctx["reg"]
    ccfg = _cell_cfg(ctx, cell)
    ds = ccfg.get("dataset")
    edges = rho_bins(reg, ds)
    n_rho = len(edges) - 1
    ks = tuple(sorted(set(int(k) for k in ks)))
    kpos = tuple(k for k in ks if k >= 1)
    kmax = max(kpos) if kpos else 1
    n_bins = n_rho + kmax
    fast_thr = float(reg["strata"][ds]["fast_rho_per_interval"])
    apf = _ap_filter(reg, ds)
    rh_cfg = dict(reg.get("rho_hat") or {})
    mcfg = {"score_min": float(rh_cfg.get("score_min", 0.3)), "iou_link": float(rh_cfg.get("iou_link", 0.5))}
    iou_link = mcfg["iou_link"]
    mot = _motion_source(ctx, cell)
    paths = list(ctx["paths"][cell]) if cell in ctx["paths"] else []
    _BUILDS[0] += 1
    build = _BUILDS[0]
    counts = {"shards": 0, "shards_without_anchors": 0, "no_withheld_pass": 0, "missing_pass": 0,
              "pass_not_stored": 0, "anchors_masked": 0, "recordings": 0}
    for k in ks:
        for key in ("images", "anchors", "anchors_linked", "gt", "gt_linked", "gt_fast"):
            counts["{}_k{}".format(key, k)] = 0
    images = []
    C_all, kind, mode_all = 0, None, ccfg.get("mode")
    empty_i = np.zeros(0, np.int64)
    geo_ks = tuple(sorted(set(kpos) | ({1} if 0 in ks else set())))
    for path in paths:
        sh = ctx["load"](path, keys=list(LOAD_KEYS))
        counts["shards"] += 1
        meta = sh["meta"]
        if "anc_t_idx" not in sh or "anchor_passes" not in meta:
            counts["shards_without_anchors"] += 1
            continue
        rec = _A.canonical_rec(meta["rec"])
        mode = meta.get("mode") or mode_all or "step"
        passes = [(int(a), int(k)) for a, k in meta["anchor_passes"]]
        pidx = {p: i for i, p in enumerate(passes)}
        srule = dict(meta["anchor_rule"])
        if rule is None:
            rule = srule
        elif not _same_rule(rule, srule):
            raise ValueError("build_images: {} has anchor rule {} in {}, the cell's rule is {}".format(
                cell, srule, rec, rule))
        kind = rule["kind"]
        C = int(meta.get("num_classes") or np.asarray(sh["anc_cls"]).shape[-1])
        C_all = max(C_all, C)
        hw = _clip_hw(meta)
        pl = pidx.get((_WH, 0))
        if pl is None:
            counts["no_withheld_pass"] += 1
            continue
        counts["recordings"] += 1
        # event-estimated displacement of this recording
        est = mot.get(rec) if mot is not None else None
        if est is None or "det" not in est:
            est = motion.estimate(sh, dict(mcfg, ks=kpos or (1,)))
        det = est.get("det") or {}
        nd = len(det.get("t_idx", []))
        det_xyxy = np.stack([np.asarray(det[c], dtype=np.float64) for c in ("x1", "y1", "x2", "y2")], 1) if nd \
            else np.zeros((0, 4))
        det_by_t = _groups(det["t_idx"]) if nd else {}
        nanv = np.full(nd, np.nan)
        rho_k = {k: np.asarray(det.get("rho_hat_k{}".format(k), nanv), dtype=np.float64) for k in kpos}
        dx_k = {k: np.asarray(det.get("dx_hat_k{}".format(k), nanv), dtype=np.float64) for k in kpos}
        dy_k = {k: np.asarray(det.get("dy_hat_k{}".format(k), nanv), dtype=np.float64) for k in kpos}
        s_det = np.asarray(det.get("s_hat", nanv), dtype=np.float64)
        cand = est.get("cand") or {}
        cmap = {}
        nan = float("nan")
        for i in range(len(cand.get("k", []))):
            rh = float(cand["rho_hat"][i])
            ok = bool(cand["linked"][i]) and np.isfinite(rh)
            cmap[(int(cand["t_idx"][i]), int(cand["obj"][i]), int(cand["k"][i]))] = (
                rh if ok else nan, float(cand["s_hat"][i]), float(cand["dx_hat"][i]) if ok else nan,
                float(cand["dy_hat"][i]) if ok else nan)
        # label geometry: the fast stratum and the label rho of the ground truth
        geo = _A.label_geometry(sh, decisions_only=True, ks=geo_ks) if geo_ks else {}
        gmap = {}
        for i in range(len(geo.get("k", []))):
            if bool(geo["has_disp"][i]):
                gmap[(int(geo["t_idx"][i]), int(geo["row"][i]), int(geo["k"][i]))] = (
                    float(geo["rho"][i]), float(geo["s"][i]), float(geo["speed"][i]), float(geo["dx"][i]),
                    float(geo["dy"][i]))
        # anchors, labels, ignore regions and stored passes
        anc_t = np.asarray(sh["anc_t_idx"]).astype(np.int64)
        order = np.argsort(anc_t, kind="stable")
        ts = anc_t[order]
        contiguous = bool(np.array_equal(order, np.arange(len(order))))
        a_box, a_cls = sh["anc_box"], sh["anc_cls"]
        a_obj = sh["anc_obj"] if "anc_obj" in sh else None
        a_mask = np.asarray(sh["anc_mask"], dtype=bool) if "anc_mask" in sh else np.ones(a_box.shape[:2], bool)
        stored = None
        if "det_frames" in sh:
            stored = set((int(a), int(b), int(c)) for a, b, c in np.asarray(sh["det_frames"]).reshape(-1, 3))
        lab_by_t = _groups(sh["lab_t_idx"])
        ign_by_t = _groups(sh["lab_ign_t_idx"]) if "lab_ign_t_idx" in sh else {}
        lab_box = np.asarray(sh["lab_box"], dtype=np.float64)
        lab_cls = np.asarray(sh["lab_cls"]).astype(np.int64)
        lab_row = np.asarray(sh["lab_row"]).astype(np.int64) if "lab_row" in sh else None
        for t in sorted(set(int(x) for x in np.asarray(sh["anc_frames"]).reshape(-1))):
            a0, a1 = int(np.searchsorted(ts, t, "left")), int(np.searchsorted(ts, t, "right"))
            rows = np.arange(a0, a1) if contiguous else np.sort(order[a0:a1])
            A = len(rows)
            li = lab_by_t.get(t, empty_i)
            gb = lab_box[li].reshape(-1, 4)
            gc = lab_cls[li]
            gr = lab_row[li] if lab_row is not None else np.arange(len(li), dtype=np.int64)
            okg = apeval.size_ok(gb, apf[0], apf[1], apf[2])
            gb, gc, gr = gb[okg], gc[okg], gr[okg]
            ii = ign_by_t.get(t, empty_i)
            ib = np.asarray(sh["lab_ign_box"], dtype=np.float64)[ii].reshape(-1, 4) if len(ii) else np.zeros((0, 4))
            # link every anchor to a withheld detection once (independent of k)
            link = np.full(A, -1, dtype=np.int64)
            dts = det_by_t.get(t, empty_i)
            if A and len(dts):
                bl = nms.cxcywh_to_xyxy(np.asarray(a_box[rows, pl]))
                ious = iou_xyxy(bl, det_xyxy[dts])
                best = ious.argmax(1)
                bi = ious[np.arange(A), best]
                link = np.where(bi >= iou_link, dts[best], -1).astype(np.int64)
            for k in ks:
                pf = pidx.get((_SYNC, 0) if k == 0 else (_LAG, k))
                kw = k if (mode == "persistent" and k >= 1) else 0
                pw = pidx.get((_WH, kw))
                if pf is None or pw is None:
                    counts["missing_pass"] += 1
                    continue
                if stored is not None and ((t,) + passes[pf] not in stored or (t, _WH, kw) not in stored):
                    counts["pass_not_stored"] += 1
                    continue
                keep = a_mask[rows, pf] & a_mask[rows, pw] if A else np.zeros(0, bool)
                if A and keep.all():
                    sel = slice(a0, a1) if contiguous else rows
                    lk = link
                else:
                    counts["anchors_masked"] += int((~keep).sum())
                    sel = rows[keep]
                    lk = link[keep]
                box_f, box_w = a_box[sel, pf], a_box[sel, pw]
                cls_f, cls_w = a_cls[sel, pf], a_cls[sel, pw]
                obj_f = a_obj[sel, pf] if a_obj is not None else None
                obj_w = a_obj[sel, pw] if a_obj is not None else None
                na = len(lk)
                has = lk >= 0
                lki = np.where(has, lk, 0)
                if k >= 1 and nd:
                    rh = np.where(has, rho_k[k][lki], np.nan)
                    adx = np.where(has, dx_k[k][lki], np.nan)
                    ady = np.where(has, dy_k[k][lki], np.nan)
                else:
                    rh = np.full(na, np.nan)
                    adx = np.full(na, np.nan)
                    ady = np.full(na, np.nan)
                own = np.sqrt(np.clip(np.asarray(box_w[:, 2], np.float64), 0, None) *
                              np.clip(np.asarray(box_w[:, 3], np.float64), 0, None)) if na else np.zeros(0)
                a_s = np.where(has, s_det[lki], own) if nd else own
                if k >= 1:
                    linked_a = np.isfinite(rh)
                    a_bin = np.where(linked_a, _rho_bin(rh, edges), n_rho + k - 1)
                else:
                    linked_a = np.zeros(na, bool)
                    a_bin = np.full(na, -1)
                G = len(gr)
                g_rh = np.full(G, np.nan)
                g_sh = np.full(G, np.nan)
                g_dh = np.full((G, 2), np.nan)
                g_rho = np.full(G, np.nan)
                g_geo = np.full((G, 4), np.nan)   # label s, speed (px/ms), dx, dy
                g_fast = np.zeros(G, bool)
                kk = k if k >= 1 else 1
                for j in range(G):
                    if k >= 1:
                        cv = cmap.get((t, int(gr[j]), k))
                        if cv is not None:
                            g_rh[j], g_sh[j], g_dh[j, 0], g_dh[j, 1] = cv
                    gv = gmap.get((t, int(gr[j]), kk))
                    if gv is not None:
                        g_rho[j] = gv[0]
                        g_geo[j] = gv[1:]
                        g_fast[j] = gv[0] / kk >= fast_thr
                g_link = np.isfinite(g_rh)
                if k >= 1:
                    g_bin = np.where(g_link, _rho_bin(g_rh, edges), n_rho + k - 1)
                else:
                    g_bin = np.full(G, -1)
                images.append(dict(
                    uid=len(images), build=build, cell=cell, rec=rec, t_idx=int(t), k=int(k), C=C, n_bins=n_bins,
                    rule=rule, hw=hw,
                    filter=apf, box_f=box_f, box_w=box_w, cls_f=cls_f, cls_w=cls_w, obj_f=obj_f, obj_w=obj_w,
                    anc_bin=np.asarray(a_bin, dtype=np.int64), anc_rho_hat=rh, anc_det=lk, anc_dx=adx, anc_dy=ady,
                    anc_s_hat=a_s, gt_box=gb, gt_cls=gc, gt_row=gr, gt_bin=np.asarray(g_bin, dtype=np.int64),
                    gt_fast=g_fast, gt_rho=g_rho, gt_rho_hat=g_rh, gt_linked=g_link, gt_s_hat=g_sh, gt_dhat=g_dh,
                    gt_s=g_geo[:, 0], gt_speed=g_geo[:, 1], gt_dlab=g_geo[:, 2:4], ign_box=ib))
                counts["images_k{}".format(k)] += 1
                counts["anchors_k{}".format(k)] += int(na)
                counts["anchors_linked_k{}".format(k)] += int(linked_a.sum())
                counts["gt_k{}".format(k)] += int(G)
                counts["gt_linked_k{}".format(k)] += int(g_link.sum()) if k >= 1 else 0
                counts["gt_fast_k{}".format(k)] += int(g_fast.sum())
    return ImageSet(images, cell=cell, dataset=ds, edges=edges, n_rho=n_rho, n_bins=n_bins, ks=ks, rule=rule,
                    num_classes=C_all, kind=kind, fast_thr=fast_thr, mode=mode_all, counts=counts, build=build)


_IMAGES = {}


def cell_images(ctx, cell, ks):
    """build_images cached per (analysis context, cell, ks), so PE4, the stitching decomposition, the secondary
    analyses and gate C share one build."""
    key = (id(ctx), cell, tuple(sorted(set(int(k) for k in ks))))
    hit = _IMAGES.get(key)
    if hit is not None and hit[0] is ctx:
        return hit[1]
    imgs = build_images(ctx, cell, key[2])
    _IMAGES[key] = (ctx, imgs)
    return imgs


def clear_cache():
    """Drop every cached image build (and with it the fit tables)."""
    _IMAGES.clear()
    _LIST_CACHE.clear()


# --------------------------------------------------------------------------------------------- actions and mixing
def value_action(policy, value):
    """(w_cls, w_obj, w_box) of a policy value, 1 meaning the frame-used pass and 0 the frame-withheld pass.
    per_output and the constant policies take (cls_src, box_src) in {f, w}^2 (objectness follows the box); shared
    takes the weight w of the frame-used pass for all three."""
    if policy == "shared":
        w = float(value)
        return (w, w, w)
    cs, bs = value
    wc = 1.0 if cs == "f" else 0.0
    wb = 1.0 if bs == "f" else 0.0
    return (wc, wb, wb)


def anchor_actions(img, policy, params):
    """Per-anchor weights (w_cls, w_obj, w_box), float32 (A,), of a policy with per-bin params ({bin: value}); bins
    missing from params take the always-frame value; the constant policies ignore params."""
    if policy not in POLICIES:
        raise ValueError("unknown policy {!r}; policies {}".format(policy, POLICIES))
    bins = np.asarray(img["anc_bin"])
    A = len(bins)
    if policy in CONSTANT:
        a = value_action(policy, CONSTANT[policy])
        return tuple(np.full(A, x, dtype=np.float32) for x in a)
    default = ALWAYS_VALUE[policy]
    out = [np.empty(A, dtype=np.float32) for _ in range(3)]
    for b in np.unique(bins):
        v = params.get(int(b), default) if params else default
        m = bins == b
        for arr, x in zip(out, value_action(policy, v)):
            arr[m] = x
    return tuple(out)


def _wvec(w, n):
    w = np.asarray(w, dtype=np.float32).reshape(-1)
    if w.size == 1:
        return np.full(n, w[0], dtype=np.float32)
    if w.size != n:
        raise ValueError("{} weights for {} anchors".format(w.size, n))
    return w


def _mix(a_f, a_w, w):
    """w a_f + (1 - w) a_w per anchor in float32; anchors with w exactly 1 or 0 take a_f or a_w unchanged."""
    a_f = np.asarray(a_f, dtype=np.float32)
    a_w = np.asarray(a_w, dtype=np.float32)
    if not len(w) or bool((w == 1).all()):
        return a_f
    if bool((w == 0).all()):
        return a_w
    wb = w.reshape((-1,) + (1,) * (a_f.ndim - 1))
    out = wb * a_f + (np.float32(1) - wb) * a_w
    return np.where(wb == 1, a_f, np.where(wb == 0, a_w, out)).astype(np.float32)


def _mix_box(b_f, b_w, w):
    """Box mixing: centres w c_f + (1 - w) c_w, log width and height mixed the same way (exact at w = 1 and 0)."""
    b_f = np.asarray(b_f, dtype=np.float32).reshape(-1, 4)
    b_w = np.asarray(b_w, dtype=np.float32).reshape(-1, 4)
    if not len(w) or bool((w == 1).all()):
        return b_f
    if bool((w == 0).all()):
        return b_w
    ctr = _mix(b_f[:, :2], b_w[:, :2], w)
    tiny = np.float32(1e-6)
    with np.errstate(divide="ignore", invalid="ignore"):
        ls = _mix(np.log(np.maximum(b_f[:, 2:], tiny)), np.log(np.maximum(b_w[:, 2:], tiny)), w)
    wb = w.reshape(-1, 1)
    sz = np.where(wb == 1, b_f[:, 2:], np.where(wb == 0, b_w[:, 2:], np.exp(ls).astype(np.float32)))
    return np.concatenate([ctr, sz.astype(np.float32)], 1)


def mixed_outputs(img, w_cls, w_obj, w_box, box_f=None, box_w=None):
    """(box (A, 4) cx cy w h, class logits (A, C), objectness logits (A,) or None) of an image under per-anchor
    weights of the frame-used pass; box_f and box_w replace the stored boxes (box correction)."""
    A = len(img["anc_bin"])
    wc, wo, wb = _wvec(w_cls, A), _wvec(w_obj, A), _wvec(w_box, A)
    bf = img["box_f"] if box_f is None else box_f
    bw = img["box_w"] if box_w is None else box_w
    cls = _mix(img["cls_f"], img["cls_w"], wc)
    obj = None if img.get("obj_f") is None else _mix(img["obj_f"], img["obj_w"], wo)
    return _mix_box(bf, bw, wb), cls, obj


def post(img, w_cls, w_obj, w_box, rule=None, hw=None, box_f=None, box_w=None):
    """The host's threshold and NMS on the mixed outputs: dict of nms.post_for_rule ("box" x1 y1 x2 y2, "score",
    "cls", "index" anchor rows of the image)."""
    box, cls, obj = mixed_outputs(img, w_cls, w_obj, w_box, box_f, box_w)
    return nms.post_for_rule(img["rule"] if rule is None else rule, box, cls, obj, img.get("hw") if hw is None else hw)


def apply(img, policy, params, rule, hw):
    """Detections of one image under a policy with per-bin params, after the host's own post-processing (dict as
    the nms post functions return it)."""
    wc, wo, wb = anchor_actions(img, policy, params)
    return post(img, wc, wo, wb, rule, hw)


# --------------------------------------------------------------------------------------------- matching
def _det_arrays(img, dets):
    """(box, score float64, cls) of post-processed detections after the dataset's size filter (filter_dets)."""
    db = np.asarray(dets["box"]).reshape(-1, 4)
    ds = np.asarray(dets["score"]).astype(np.float64).reshape(-1)
    dc = np.asarray(dets["cls"]).astype(np.int64).reshape(-1)
    min_side, min_diag, strict, filter_dets = img["filter"]
    if filter_dets and len(db):
        ok = apeval.size_ok(db, min_side, min_diag, strict)
        db, ds, dc = db[ok], ds[ok], dc[ok]
    return db, ds, dc


def _keep(img, stratum):
    G = len(img["gt_cls"])
    if stratum == "overall":
        return np.ones(G, bool)
    if stratum == "fast":
        return np.asarray(img["gt_fast"], dtype=bool)
    if stratum.startswith("bin"):
        return np.asarray(img["gt_bin"]) == int(stratum[3:])
    raise ValueError("unknown stratum {!r}".format(stratum))


def _thrs(stratum):
    return apeval.COCO_THRS if stratum == "overall" else np.asarray(FAST_THRS, dtype=np.float64)


def _image_partial(img, db, ds, dc, stratum):
    """Matched detections of one image for one stratum (apeval.match_tables on the single item), keys offset by the
    image uid so that tables of many images keep COCO's tie order."""
    item = dict(rec=img["rec"], t_idx=img["t_idx"], k=img["k"], gt_box=img["gt_box"], gt_cls=img["gt_cls"],
                gt_row=img["gt_row"], gt_keep=_keep(img, stratum), ign_box=img["ign_box"], det_box=db,
                det_score=ds, det_cls=dc)
    tb = apeval.match_tables([item], int(img["C"]), iou_thrs=_thrs(stratum), max_dets=MAX_DETS,
                             ignore_iou=IGNORE_IOU)
    base = np.int64(int(img["uid"]) * KEY_STRIDE)
    dets = {int(c): (v["score"], v["key"] + base, v["tp"], v["ign"]) for (_, c), v in tb["dets"].items()}
    npos = {int(c): int(n) for (_, c), n in tb["npos"].items() if n}
    return npos, dets


def _image_bins_partial(img, db, ds, dc):
    """Matched detections of one image at IoU 0.75 for every bin at once (strata "bin<b>"): ("bins", {class: ground
    truth per bin}, {class: (score, key, tp (n, n_bins), ign (n, n_bins))}), the matching of _match_bins."""
    nb = int(img["n_bins"])
    C = int(img["C"])
    gc = np.asarray(img["gt_cls"]).astype(np.int64)
    gbin = np.asarray(img["gt_bin"]).astype(np.int64)
    ok = (gbin >= 0) & (gbin < nb)
    npos = {}
    for c in sorted(set(int(x) for x in gc[ok].tolist())):
        if 0 <= c < C:
            npos[c] = np.bincount(gbin[ok & (gc == c)], minlength=nb)[:nb]
    base = np.int64(int(img["uid"]) * KEY_STRIDE)
    dets = {}
    for c, kidx, score, tp, ign in _match_bins(db, ds, dc, img["gt_box"], gc, gbin, img["ign_box"], nb, C):
        dets[int(c)] = (score, base + kidx.astype(np.int64), tp, ign)
    return ("bins", npos, dets)


def _tables(parts_by_rec, stratum, C):
    """apeval tables from {rec: [per-image partials]} (recordings in the given order); strata "bin<b>" read column b
    of the multi-bin partials."""
    npos, acc, nimg = {}, {}, {}
    recs = list(parts_by_rec)
    b = int(stratum[3:]) if stratum.startswith("bin") else None
    for r in recs:
        parts = parts_by_rec[r]
        nimg[r] = len(parts)
        for part in parts:
            if b is not None:
                _, pn, pd = part
                for c, arr in pn.items():
                    n = int(arr[b]) if b < len(arr) else 0
                    if n:
                        npos[(r, c)] = npos.get((r, c), 0) + n
                for c, v in pd.items():
                    acc.setdefault((r, c), []).append((v[0], v[1], v[2][:, b:b + 1], v[3][:, b:b + 1]))
                continue
            pn, pd = part
            for c, n in pn.items():
                npos[(r, c)] = npos.get((r, c), 0) + n
            for c, v in pd.items():
                acc.setdefault((r, c), []).append(v)
    dets = {}
    for key, vs in acc.items():
        dets[key] = {"score": np.concatenate([v[0] for v in vs]), "key": np.concatenate([v[1] for v in vs]),
                     "tp": np.concatenate([v[2] for v in vs], 0), "ign": np.concatenate([v[3] for v in vs], 0)}
    return {"thrs": _thrs(stratum), "num_classes": int(C), "recs": recs, "npos": npos, "dets": dets,
            "n_images": nimg}


def _vec_key(w):
    w = np.asarray(w, dtype=np.float32)
    if not len(w):
        return ("u", None)
    if bool((w == w[0]).all()):
        return ("u", float(w[0]))
    return w.tobytes()


class _EvalCache:
    """Per-image post-processed detections and matched partials, memoized by (build, uid, per-anchor actions)."""

    def __init__(self):
        self.memo = {}

    def image(self, img, wc, wo, wb, box_f=None, box_key=None, strata=STRATA, rule=None):
        A = len(img["anc_bin"])
        wc, wo, wb = _wvec(wc, A), _wvec(wo, A), _wvec(wb, A)
        if box_f is not None and box_key is None:
            box_key = np.asarray(box_f, dtype=np.float32).tobytes()
        key = (img["build"], img["uid"], _vec_key(wc), _vec_key(wo) if img.get("obj_f") is not None else None,
               _vec_key(wb), box_key if box_f is not None else None, _rule_key(rule) if rule else None)
        e = self.memo.get(key)
        if e is None:
            e = {"_dets": _det_arrays(img, post(img, wc, wo, wb, rule=rule, box_f=box_f))}
            self.memo[key] = e
        for s in strata:
            if s.startswith("bin"):
                if "bins" not in e:
                    e["bins"] = _image_bins_partial(img, e["_dets"][0], e["_dets"][1], e["_dets"][2])
                continue
            if s not in e:
                e[s] = _image_partial(img, e["_dets"][0], e["_dets"][1], e["_dets"][2], s)
        return e

    @staticmethod
    def part(e, stratum):
        """The partial of a memo entry for a stratum ("bin<b>" shares the multi-bin partial)."""
        return e["bins"] if stratum.startswith("bin") else e[stratum]


# --------------------------------------------------------------------------------------------- fit tables
REC_PTS = apeval.REC_PTS


def _interp(ctp, cfp, npos):
    """101-point interpolated AP of cumulative weighted TP and FP counts (as apeval)."""
    if not len(ctp):
        return 0.0
    rec = ctp / npos
    prec = ctp / np.maximum(ctp + cfp, 1e-12)
    env = np.maximum.accumulate(prec[::-1])[::-1]
    inds = np.searchsorted(rec, REC_PTS, side="left")
    q = np.where(inds < len(env), env[np.minimum(inds, len(env) - 1)], 0.0)
    return float(q.mean())


def _match_bins(db, ds, dc, gb, gc, gbin, ib, n_bins, C, thr=FIT_IOU, ignore_iou=IGNORE_IOU, max_dets=MAX_DETS):
    """COCO matching of one image at one IoU threshold, once per bin (the ground truth of the bin kept, all other
    ground truth and ignore regions absorbing detections at IoU >= ignore_iou), as apeval.match_tables would do with
    gt_keep = (gt_bin == b) for every b. Returns [(class, kept detection indices sorted by score, scores, tp (n,
    n_bins), ign (n, n_bins))]."""
    nd = len(ds)
    if max_dets and nd > max_dets:
        keep = np.sort(np.argsort(-ds, kind="stable")[:int(max_dets)])
    else:
        keep = np.arange(nd)
    db, dc, ds = db[keep], dc[keep], ds[keep]
    gb = np.asarray(gb, dtype=np.float64).reshape(-1, 4)
    gc = np.asarray(gc).astype(np.int64).reshape(-1)
    gbin = np.asarray(gbin).astype(np.int64).reshape(-1)
    ib = np.asarray(ib, dtype=np.float64).reshape(-1, 4)
    out = []
    for c in sorted(set(int(x) for x in dc.tolist())):
        if not 0 <= c < C:
            continue
        di = np.nonzero(dc == c)[0]
        di = di[np.argsort(-ds[di], kind="stable")]
        boxes = db[di]
        n = len(di)
        gm = gc == c
        Gb = gbin[gm]
        ious = iou_xyxy(boxes, gb[gm]) if gm.any() else np.zeros((n, 0))
        reg_hit = (iou_xyxy(boxes, ib).max(1) >= ignore_iou) if len(ib) else np.zeros(n, bool)
        any_hit = reg_hit | ((ious.max(1) >= ignore_iou) if ious.shape[1] else np.zeros(n, bool))
        tp = np.zeros((n, n_bins), bool)
        ign = np.repeat(any_hit[:, None], n_bins, 1)
        for b in sorted(set(int(x) for x in Gb.tolist())):
            if not 0 <= b < n_bins:
                continue
            kb = Gb == b
            ik = ious[:, kb]
            other = ious[:, ~kb]
            oth = reg_hit | ((other.max(1) >= ignore_iou) if other.shape[1] else np.zeros(n, bool))
            matched = np.zeros(ik.shape[1], bool)
            hit = np.zeros(n, bool)
            for q in range(n):
                m_iou = np.where(matched, -1.0, ik[q])
                j = int(np.argmax(m_iou))
                if m_iou[j] >= thr:
                    matched[j] = True
                    hit[q] = True
            tp[:, b] = hit
            ign[:, b] = ~hit & oth
        out.append((c, keep[di], ds[di], tp, ign))
    return out


class _FitTable:
    """Uniform-action detections of every image, matched at IoU 0.75 against the ground truth of every bin."""

    def __init__(self, images, action, n_bins, rule, ks):
        imgs = [im for im in images if int(im["k"]) in ks]
        self.recs, self.ridx = [], {}
        for im in imgs:
            if im["rec"] not in self.ridx:
                self.ridx[im["rec"]] = len(self.recs)
                self.recs.append(im["rec"])
        C = max([int(im["C"]) for im in imgs] + [int(getattr(images, "num_classes", 0) or 0), 1])
        self.C, self.n_bins = C, int(n_bins)
        self.npos = np.zeros((len(self.recs), C, self.n_bins))
        parts = {}
        wc, wo, wb = action
        for im in imgs:
            r = self.ridx[im["rec"]]
            gc = np.asarray(im["gt_cls"]).astype(np.int64)
            gbin = np.asarray(im["gt_bin"]).astype(np.int64)
            ok = (gbin >= 0) & (gbin < self.n_bins) & (gc >= 0) & (gc < C)
            np.add.at(self.npos, (r, gc[ok], gbin[ok]), 1.0)
            db, ds, dc = _det_arrays(im, post(im, wc, wo, wb, rule=rule))
            base = int(im["uid"]) * KEY_STRIDE
            for c, kidx, score, tp, ign in _match_bins(db, ds, dc, im["gt_box"], gc, gbin, im["ign_box"],
                                                       self.n_bins, C):
                p = parts.setdefault(c, {"score": [], "key": [], "rec": [], "tp": [], "ign": []})
                p["score"].append(score)
                p["key"].append(base + kidx.astype(np.int64))
                p["rec"].append(np.full(len(score), r, dtype=np.int64))
                p["tp"].append(tp)
                p["ign"].append(ign)
        self.cls = {}
        for c, p in parts.items():
            score = np.concatenate(p["score"])
            key = np.concatenate(p["key"])
            o = np.lexsort((key, -score))
            self.cls[c] = {"rec": np.concatenate(p["rec"])[o], "tp": np.concatenate(p["tp"], 0)[o],
                           "ign": np.concatenate(p["ign"], 0)[o]}

    def weights(self, recs):
        w = np.zeros(len(self.recs), dtype=np.float64)
        for r in recs:
            i = self.ridx.get(r)
            if i is not None:
                w[i] = 1.0
        return w

    def ap(self, b, w):
        """AP75 (fraction) on the ground truth of bin b with per-recording weights w; nan without ground truth."""
        vals = []
        for c in range(self.C):
            P = float((self.npos[:, c, b] * w).sum())
            if P <= 0:
                continue
            d = self.cls.get(c)
            if d is None:
                vals.append(0.0)
                continue
            wd = w[d["rec"]]
            m = (wd > 0) & ~d["ign"][:, b]
            wt = wd[m]
            tp = d["tp"][m, b]
            vals.append(_interp(np.cumsum(wt * tp), np.cumsum(wt * ~tp), P))
        return float(np.mean(vals)) if vals else float("nan")

    def npos_bin(self, b, w):
        return float((self.npos[:, :, b].sum(1) * w).sum())


_LIST_CACHE = {}


def _cache_of(images):
    c = getattr(images, "cache", None)
    if c is not None:
        return c
    hit = _LIST_CACHE.get(id(images))
    if hit is None or hit[0] is not images:
        hit = (images, {})
        _LIST_CACHE[id(images)] = hit
    return hit[1]


def fit_table(images, action, rule, n_bins, ks):
    """The _FitTable of one uniform action (w_cls, w_obj, w_box), cached on the image set."""
    cache = _cache_of(images)
    rule = rule if rule is not None else getattr(images, "rule", None) or images[0]["rule"]
    key = ("fit", _rule_key(rule), int(n_bins), tuple(ks), tuple(float(x) for x in action))
    t = cache.get(key)
    if t is None:
        t = _FitTable(images, action, n_bins, rule, set(ks))
        cache[key] = t
    return t


def candidates(policy, values=None):
    """Candidate values of a fitted policy in tie order (closest to always-frame first)."""
    if policy == "per_output":
        return PER_OUTPUT_VALUES
    if policy == "shared":
        return tuple(sorted(set(float(v) for v in (values if values is not None else SHARED_WEIGHTS)),
                            reverse=True))
    raise ValueError("policy {!r} has no fitted values".format(policy))


def fit(images, train_recs, policy, rule, n_bins, ks, values=None):
    """Per-bin values of a policy fitted on the training recordings: {bin: value} for bins 0..n_bins-1.

    per_output: value (cls_src, box_src); shared: weight w (values: the candidate weights, default
    registration.shared_weights of the contract); the constant policies return their value in every bin. Per bin,
    every candidate is applied to all anchors of the training images (k in ks) and scored by AP75 on the bin's ground
    truth; the best wins, ties go to the candidate closest to always-frame, bins without training ground truth keep
    always-frame. Images of other recordings never enter: their weight is 0."""
    if policy not in POLICIES:
        raise ValueError("unknown policy {!r}".format(policy))
    n_bins = int(n_bins)
    if policy in CONSTANT:
        return {b: CONSTANT[policy] for b in range(n_bins)}
    cands = candidates(policy, values)
    ks = tuple(sorted(set(int(k) for k in ks)))
    train = set(train_recs)
    default = ALWAYS_VALUE[policy]
    tabs = [(v, fit_table(images, value_action(policy, v), rule, n_bins, ks)) for v in cands]
    w = tabs[0][1].weights(train)
    params = {}
    for b in range(n_bins):
        best, best_ap = None, -np.inf
        for v, t in tabs:
            ap = t.ap(b, w)
            if np.isfinite(ap) and ap > best_ap + TIE_TOL:
                best, best_ap = v, ap
        params[b] = best if best is not None else default
    return params


def evaluate(images, params_by_fold, folds, policy, rule):
    """Cross-fitted outputs of a policy: every image of a recording in fold f uses params_by_fold[f]. Returns
    {"overall": apeval tables (COCO thresholds, all ground truth), "fast": tables (IoU 0.75, fast ground truth kept),
    "n_images", "recs"}; AP via apeval.ap_from_tables (fractions; points are x100)."""
    cache = _EvalCache()
    parts = {"overall": {}, "fast": {}}
    n = 0
    C = 0
    for img in images:
        f = folds.get(img["rec"]) if folds is not None else None
        if f is None or f not in params_by_fold:
            continue
        wc, wo, wb = anchor_actions(img, policy, params_by_fold[f])
        e = cache.image(img, wc, wo, wb, strata=STRATA, rule=rule)
        for s in STRATA:
            parts[s].setdefault(img["rec"], []).append(e[s])
        C = max(C, int(img["C"]))
        n += 1
    recs = sorted(parts["fast"])
    return {"overall": _tables({r: parts["overall"][r] for r in recs}, "overall", C),
            "fast": _tables({r: parts["fast"][r] for r in recs}, "fast", C), "n_images": n, "recs": recs}


# --------------------------------------------------------------------------------------------- variants and jackknife
def _freeze(model):
    if model is None:
        return None
    if isinstance(model, dict):
        return tuple(sorted((str(k), _freeze(v)) for k, v in model.items()))
    if isinstance(model, (list, tuple)):
        return tuple(_freeze(v) for v in model)
    if isinstance(model, np.ndarray):
        return ("nd", model.dtype.str, model.shape, model.tobytes())
    if isinstance(model, (float, np.floating)):
        return float(model)
    if isinstance(model, (int, np.integer)):
        return int(model)
    return model


def model_key(model):
    """Hashable key of a fitted model (dicts, tuples, arrays, numbers), for the variant memo of jackknife_effects."""
    return _freeze(model)


def spec_ks(spec, default):
    """Sorted distinct ages of an endpoint spec ("ks"), default when absent."""
    return _spec_ks(spec, default)


def policy_variant(policy, values=None, ks=None):
    """A variant for jackknife_effects: a policy fitted per training set (fit) and applied per anchor."""
    if policy not in POLICIES:
        raise ValueError("unknown policy {!r}".format(policy))

    def fit_fn(cell, imgs, train):
        if policy in CONSTANT:
            return None
        return fit(imgs, train, policy, imgs.rule, imgs.n_bins, ks if ks is not None else imgs.ks, values=values)

    def actions_fn(img, model):
        wc, wo, wb = anchor_actions(img, policy, model)
        return wc, wo, wb, None, None

    return {"fit": fit_fn, "actions": actions_fn, "key": _freeze, "policy": policy}


def action_variant(action):
    """A constant variant: the uniform action (w_cls, w_obj, w_box) on every anchor (no fitting)."""
    wc, wo, wb = (float(x) for x in action)
    return {"fit": lambda cell, imgs, train: None, "actions": lambda img, model: (wc, wo, wb, None, None),
            "key": _freeze, "policy": None}


class _Prepared:
    """AP of one stratum from tables prepared once; a deletion sets the recording's weight to 0, which equals the
    tables without it (apeval.ap_from_tables). Falls back to ap_from_tables with weights when apeval has no
    prepared form."""

    def __init__(self, tables):
        self.tables = tables
        prep, app = getattr(apeval, "_prepare", None), getattr(apeval, "_ap_prepared", None)
        self.prep = prep(tables) if (prep is not None and app is not None) else None

    def ap(self, recs):
        if self.prep is not None:
            w = np.asarray([1.0 if r in recs else 0.0 for r in self.prep["recs"]], dtype=np.float64)
            return apeval._ap_prepared(self.prep, w)
        return apeval.ap_from_tables(self.tables, {r: (1.0 if r in recs else 0.0) for r in self.tables["recs"]})


def _strata_of(terms):
    out = {}
    for _, v, s, _ in terms:
        out.setdefault(v, set()).add(s)
    return out


def jackknife_effects(images_by_cell, variants, stat_terms, level=0.95, recs=None, folds=None, min_recs=3,
                      trace=None):
    """Cross-fitted policy statistics with refit jackknife intervals (crossfit.crossfit_jackknife).

    images_by_cell: {cell: ImageSet}; the recordings are those common to the cells (and in recs), the folds
    crossfit.fold_map of them unless given. variants: {name: {"fit": fn(cell, images, train_tuple) -> model,
    "actions": fn(img, model) -> (w_cls, w_obj, w_box, box_f or None, box_key), "key": fn(model) -> hashable}}.
    stat_terms: {name: [(coef, variant, stratum, metric)]}, stratum "overall" | "fast" | "bin<b>", metric "mAP" |
    "AP50" | "AP75"; a statistic is the mean over cells of 100 * sum(coef * AP). Every deletion removes the recording
    from every cell and refits every variant on the remaining training recordings with fold membership fixed.
    trace (a list) receives (rec, fold, train tuple) for every application of a fitted model.

    Returns {"stats": {name: jackknife dict (est, lo, hi, se, df, level, status, theta_loo, ...)}, "ap": {cell:
    {variant: {stratum: AP dict}}} (full cross-fit), "fits": {cell: {variant: [model of fold 0..4]}}, "folds",
    "recs", "n_fits"}."""
    cells = list(images_by_cell)
    if not cells:
        raise ValueError("jackknife_effects: no cells")
    common = set(images_by_cell[cells[0]].recs())
    for c in cells[1:]:
        common &= set(images_by_cell[c].recs())
    if recs is not None:
        common &= set(recs)
    common = sorted(common)
    fm = dict(folds) if folds is not None else crossfit.fold_map(common)
    fm = {r: fm[r] for r in common}
    needed = {}
    for terms in stat_terms.values():
        for v, ss in _strata_of(terms).items():
            needed.setdefault(v, set()).update(ss)
    for v in needed:
        if v not in variants:
            raise KeyError("jackknife_effects: a statistic names the unknown variant {!r}".format(v))
    use = {v: variants[v] for v in variants if v in needed}
    by_rec = {}
    for c in cells:
        g = {}
        for im in images_by_cell[c]:
            if im["rec"] in fm:
                g.setdefault(im["rec"], []).append(im)
        by_rec[c] = g
    ecache = _EvalCache()
    fit_memo, apply_memo, ap_memo, base_prep = {}, {}, {}, {}

    def fit_all(train):
        key = tuple(train)
        m = fit_memo.get(key)
        if m is None:
            m = {"train": key, "fits": {c: {v: use[v]["fit"](c, images_by_cell[c], key) for v in use} for c in cells}}
            fit_memo[key] = m
        return m

    def apply_all(model, rec):
        if trace is not None:
            trace.append((rec, fm[rec], model["train"]))
        out = {}
        for c in cells:
            oc = {}
            for v, spec in use.items():
                mdl = model["fits"][c][v]
                mk = (c, v, rec, spec["key"](mdl))
                res = apply_memo.get(mk)
                if res is None:
                    res = {s: [] for s in needed[v]}
                    for img in by_rec[c].get(rec, ()):
                        wc, wo, wb, bf, bkey = spec["actions"](img, mdl)
                        e = ecache.image(img, wc, wo, wb, box_f=bf, box_key=bkey, strata=needed[v])
                        for s in needed[v]:
                            res[s].append(_EvalCache.part(e, s))
                    apply_memo[mk] = res
                oc[v] = res
            out[c] = oc
        return out

    def ap_value(br, c, v, s):
        pairs = {r: id(br[r][c][v]) for r in br}
        sig = (c, v, s, tuple(sorted(pairs.items())))
        a = ap_memo.get(sig)
        if a is None:
            base = base_prep.get((c, v, s))
            if base is not None and all(base[0].get(r) == pid for r, pid in pairs.items()):
                a = base[1].ap(set(pairs))
            else:
                tables = _tables({r: br[r][c][v][s] for r in sorted(br)}, s, images_by_cell[c].num_classes)
                if base is None:
                    prep = _Prepared(tables)
                    base_prep[(c, v, s)] = (pairs, prep)
                    a = prep.ap(set(pairs))
                else:
                    a = apeval.ap_from_tables(tables)
            ap_memo[sig] = a
        return a

    def make_stat(terms):
        def stat(res):
            br = res["by_rec"]
            if not br:
                return float("nan")
            vals = []
            for c in cells:
                tot = 0.0
                for coef, v, s, metric in terms:
                    tot += float(coef) * float(ap_value(br, c, v, s)[metric])
                vals.append(100.0 * tot)
            return float(np.mean(vals))
        return stat

    out_stats, full = {}, None
    for name, terms in stat_terms.items():
        jk = crossfit.crossfit_jackknife(common, fit_all, apply_all, make_stat(terms), level=level, folds=fm,
                                         min_recs=min_recs)
        fr = jk.pop("full_results", None)
        full = fr if fr is not None else full
        jk.pop("folds", None)
        out_stats[name] = jk
    ap_full = {}
    if full:
        for c in cells:
            ap_full[c] = {}
            for v in use:
                ap_full[c][v] = {s: {key: val for key, val in ap_value(full, c, v, s).items() if key != "per_class"}
                                 for s in sorted(needed[v])}
    fits = {c: {v: [] for v in use} for c in cells}
    for f in sorted(set(fm.values())):
        train = tuple(r for r in common if fm[r] != f)
        m = fit_memo.get(train)
        for c in cells:
            for v in use:
                fits[c][v].append(m["fits"][c][v] if m is not None else None)
    return {"stats": out_stats, "ap": ap_full, "fits": fits, "folds": fm, "recs": common, "n_fits": len(fit_memo)}


# --------------------------------------------------------------------------------------------- PE4
def usable_cells(ctx, cells, pool=None):
    """Cells of a detector that enter PE4 (contract 7.7): produced (ctx["completed"], shards present) and not failed
    at acceptance (ctx["acceptance"] "pass" or "none"). Returns (cells, notes)."""
    out, notes = [], []
    for c in cells:
        paths = list(ctx["paths"][c]) if ("paths" in ctx and c in ctx["paths"]) else []
        done = bool(ctx["completed"][c]) if ("completed" in ctx and c in ctx["completed"]) else bool(paths)
        acc = ctx["acceptance"][c] if ("acceptance" in ctx and c in ctx["acceptance"]) else "none"
        if not done or not paths:
            notes.append("{}: missing (not produced)".format(c))
            continue
        if acc not in ("pass", "none"):
            notes.append("{}: acceptance {}, missing for PE4".format(c, acc))
            continue
        out.append(c)
    return out, notes


def _shared_values(spec, reg):
    v = _crit(spec, reg, "shared_weights", SHARED_WEIGHTS)
    return tuple(float(x) for x in v)


def _json_params(params):
    if params is None:
        return None
    return {str(b): (list(v) if isinstance(v, (list, tuple)) else float(v)) for b, v in sorted(params.items())}


def _clean_jk(jk):
    keys = ("est", "lo", "hi", "se", "df", "level", "n_ok", "status", "R", "why", "theta_loo", "n_fits")
    return {k: jk[k] for k in keys if k in jk}


def detector_effects(ctx, cells, spec, trace=None):
    """The three PE4 differences of one detector, in points, with refit jackknife intervals.

    shared = AP75_fast(per_output) - AP75_fast(shared); fixed_split = AP75_fast(per_output) - AP75_fast(fixed_split);
    overall = mAP(per_output) - mAP(always_frame); each the mean over the cells given (all usable), one deletion
    removing the recording from every cell. Returns {"stats", "ap", "fits", "recs", "n_recordings", "n_objects"
    (fewest fast ground-truth instances over the cells), "counts", "cells", "folds"}."""
    reg = ctx["reg"]
    ks = _spec_ks(spec, (1, 2, 3, 4))
    level = float(spec.get("level", 0.95))
    values = _shared_values(spec, reg)
    images = {}
    for c in cells:
        im = cell_images(ctx, c, ks)
        if len(im):
            images[c] = im
    if not images:
        return {"stats": {}, "ap": {}, "fits": {}, "recs": [], "n_recordings": 0, "n_objects": 0, "counts": {},
                "cells": [], "folds": {}}
    variants = {"per_output": policy_variant("per_output", ks=ks),
                "shared": policy_variant("shared", values=values, ks=ks),
                "fixed_split": policy_variant("fixed_split"), "always_frame": policy_variant("always_frame")}
    jk = jackknife_effects(images, variants, PE4_STATS, level=level, trace=trace)
    recs = set(jk["recs"])
    n_fast = {c: int(sum(int(np.sum(im["gt_fast"])) for im in images[c] if im["rec"] in recs)) for c in images}
    fits = {c: {v: [_json_params(p) for p in jk["fits"][c][v]] for v in ("per_output", "shared")} for c in images}
    return {"stats": jk["stats"], "ap": jk["ap"], "fits": fits, "fits_raw": jk["fits"], "recs": jk["recs"],
            "n_recordings": len(jk["recs"]), "n_objects": min(n_fast.values()) if n_fast else 0,
            "n_fast_by_cell": n_fast, "counts": {c: images[c].counts for c in images}, "cells": list(images),
            "folds": jk["folds"]}


def _component(jk, theta0, kind, gain_min, drop_max):
    ok = jk.get("status") == "ok"
    est, lo = jk.get("est", np.nan), jk.get("lo", np.nan)
    p = stats.p_greater(est, jk.get("se"), jk.get("df"), theta0) if ok else 1.0
    if kind == "overall":
        passed = ok and np.isfinite(lo) and lo >= -drop_max
    else:
        passed = ok and np.isfinite(lo) and lo > 0 and np.isfinite(est) and est >= gain_min
    out = _clean_jk(jk)
    out.update(theta0=float(theta0), p=float(p), passed=bool(passed))
    return out


def _detector_entry(eff, gain_min, drop_max, min_objects, level, notes):
    comps = {"shared": _component(eff["stats"]["shared"], 0.0, "gain", gain_min, drop_max),
             "fixed_split": _component(eff["stats"]["fixed_split"], 0.0, "gain", gain_min, drop_max),
             "overall": _component(eff["stats"]["overall"], -drop_max, "overall", gain_min, drop_max)}
    insufficient = (eff["n_recordings"] < 3 or eff["n_objects"] < min_objects or
                    any(cp.get("status") != "ok" for cp in comps.values()))
    below = any(not (np.isfinite(comps[k].get("est", np.nan)) and comps[k]["est"] >= gain_min)
                for k in ("shared", "fixed_split"))
    p_raw = max(cp["p"] for cp in comps.values())
    p_det = 1.0 if (insufficient or below) else float(p_raw)
    bind = max(("shared", "fixed_split", "overall"), key=lambda k: (comps[k]["p"], -("shared", "fixed_split",
                                                                                      "overall").index(k)))
    b = comps[bind]
    passed = (not insufficient) and all(cp["passed"] for cp in comps.values())
    if eff["n_objects"] < min_objects:
        notes.append("fewer than {} fast ground-truth instances".format(min_objects))
    per_cell = {}
    for c, ap in (eff.get("ap") or {}).items():
        try:
            per_cell[c] = {
                "shared": 100.0 * (ap["per_output"]["fast"]["AP75"] - ap["shared"]["fast"]["AP75"]),
                "fixed_split": 100.0 * (ap["per_output"]["fast"]["AP75"] - ap["fixed_split"]["fast"]["AP75"]),
                "overall": 100.0 * (ap["per_output"]["overall"]["mAP"] - ap["always_frame"]["overall"]["mAP"]),
                "per_output_fast_AP75": 100.0 * ap["per_output"]["fast"]["AP75"],
                "per_output_mAP": 100.0 * ap["per_output"]["overall"]["mAP"]}
        except KeyError:
            continue
    return {"status": "insufficient" if insufficient else "ok", "est": b.get("est"), "lo": b.get("lo"),
            "hi": b.get("hi"), "level": float(level), "se": b.get("se"), "df": b.get("df"), "p": p_det,
            "pass": bool(passed), "n_objects": int(eff["n_objects"]), "n_recordings": int(eff["n_recordings"]),
            "cells": list(eff["cells"]),
            "detail": {"binding": bind, "shared": comps["shared"], "fixed_split": comps["fixed_split"],
                       "overall": comps["overall"], "p_components": {k: comps[k]["p"] for k in comps},
                       "p_max_components": float(p_raw), "point_below_gain_min": bool(below),
                       "per_cell": per_cell, "ap": eff["ap"], "fits": eff["fits"], "counts": eff["counts"],
                       "n_fast_by_cell": eff.get("n_fast_by_cell", {}), "recordings": list(eff["recs"]),
                       "notes": notes}}


def _missing_entry(cells, notes, level):
    return {"status": "missing", "est": float("nan"), "lo": float("nan"), "hi": float("nan"), "level": float(level),
            "se": float("nan"), "df": 0, "p": 1.0, "pass": False, "n_objects": 0, "n_recordings": 0, "cells": [],
            "detail": {"notes": notes, "requested_cells": list(cells)}}


def _requires_failed(ctx, spec):
    req = list(spec.get("requires") or []) if isinstance(spec, dict) else []
    res = ctx["results"] if "results" in ctx else {}
    return [r for r in req if not (r in res and bool(res[r].get("pass")))]


def run(ctx, spec):
    """PE4 (gate B) endpoint result (contract 9.3)."""
    reg = ctx["reg"]
    alpha = float(spec.get("alpha", 0.025))
    level = float(spec.get("level", 0.95))
    gain_min = float(_crit(spec, reg, "ap75_gain_min", 1.0))
    drop_max = float(_crit(spec, reg, "overall_ap_drop_max", 0.3))
    min_objects = int(reg.get("min_objects", 20))
    notes = []
    failed = _requires_failed(ctx, spec)
    if failed:
        return {"id": "PE4", "status": "skipped_by_sequence", "detectors": {}, "naming": {"method": "hochberg",
                "alpha": alpha, "named": [], "p": {}}, "pass": False, "pass_all": False, "n_named": 0,
                "wording": {}, "secondary": {}, "notes": ["requires {} to pass".format(", ".join(failed))]}
    res = ctx["results"] if "results" in ctx else {}
    if "PE1" in res and not bool(res["PE1"].get("pass")):
        notes.append("PE1 (gatekeeper) did not pass: PE4 is reported but not confirmatory")
    dets, pvals, fits = {}, {}, {}
    for name, dspec in (spec.get("detectors") or {}).items():
        cells_req = list(dspec.get("cells") or [])
        cells, cnotes = usable_cells(ctx, cells_req, dspec.get("pool"))
        if not cells:
            entry = _missing_entry(cells_req, cnotes, level)
        else:
            eff = detector_effects(ctx, cells, spec)
            if not eff["cells"]:
                entry = _missing_entry(cells_req, cnotes + ["no anchor images"], level)
            else:
                entry = _detector_entry(eff, gain_min, drop_max, min_objects, level, cnotes)
                for c, fv in eff["fits"].items():
                    fits[c] = fv["per_output"]
        if name == "faod":
            entry["detail"]["note_memory"] = ("FAOD's frame-withheld pass carries frame memory: its rho_hat and PE4 "
                                              "values are reported separately")
        dets[name] = entry
        pvals[name] = entry["p"]
    gb = stats.gate_b_rule(pvals, alpha)
    named = [n for n in gb["hochberg"]["named"] if n in dets]
    produced = any(d["status"] != "missing" for d in dets.values())
    if not produced:
        notes.append("every PE4 detector is missing: gate B fails")
    return {"id": "PE4", "status": "ok" if produced else "not_run", "detectors": dets,
            "naming": {"method": "hochberg", "alpha": alpha, "named": named, "p": dict(pvals)},
            "pass": bool(gb["pass"]), "pass_all": bool(dets) and all(d["pass"] for d in dets.values()),
            "n_named": len(named), "gate_b": {"stat": gb["stat"], "sorted": gb["sorted"], "pass": bool(gb["pass"])},
            "wording": {"gate_b": "pass" if gb["pass"] else "fail", "named": named},
            "secondary": {}, "fits": fits, "notes": notes}


# --------------------------------------------------------------------------------------------- stitching
def main_effects(ap_by_combo, factors):
    """Symmetric factorial main effects: for factor j, the mean over the levels of the other factors of
    AP(j = f) - AP(j = w). ap_by_combo: {tuple of "f"/"w" per factor: value}."""
    F = len(factors)
    out = {}
    for j, name in enumerate(factors):
        diffs = []
        for others in itertools.product("fw", repeat=F - 1):
            hi = tuple(others[:j]) + ("f",) + tuple(others[j:])
            lo = tuple(others[:j]) + ("w",) + tuple(others[j:])
            diffs.append(float(ap_by_combo[hi]) - float(ap_by_combo[lo]))
        out[name] = float(np.mean(diffs))
    return out


def _combo_name(combo, factors):
    return "_".join("{}{}".format(f[0], s) for f, s in zip(factors, combo))


def _combo_action(combo, kind):
    if kind == "yolox":
        c, o, b = combo
        return (1.0 if c == "f" else 0.0, 1.0 if o == "f" else 0.0, 1.0 if b == "f" else 0.0)
    c, b = combo
    wb = 1.0 if b == "f" else 0.0
    return (1.0 if c == "f" else 0.0, wb, wb)


def stitching(ctx, spec):
    """Stitching decomposition (secondary, plan E15 (5)): per detector (cells pooled as in PE4) and k in spec ks
    (default 0, 1, 2), AP of every source combination and the main effects of class, objectness (YOLOX) and box on
    fast-stratum AP75 and overall mAP, with jackknife intervals over recordings (no fitting)."""
    ks = _spec_ks(spec, (0, 1, 2))
    level = float(spec.get("level", 0.95))
    out = {}
    notes = []
    for name, dspec in (spec.get("detectors") or {}).items():
        cells, cnotes = usable_cells(ctx, list(dspec.get("cells") or []), dspec.get("pool"))
        images = {}
        for c in cells:
            im = cell_images(ctx, c, ks)
            if len(im):
                images[c] = im
        if not images:
            out[name] = {"status": "missing", "notes": cnotes}
            continue
        kind = images[next(iter(images))].kind
        factors = ("class", "objectness", "box") if kind == "yolox" else ("class", "box")
        combos = list(itertools.product("fw", repeat=len(factors)))
        F = len(factors)
        per_k = {}
        for k in ks:
            sub = {c: subset(images[c], lambda im, kk=k: int(im["k"]) == kk) for c in images}
            sub = {c: v for c, v in sub.items() if len(v)}
            if not sub:
                per_k["k{}".format(k)] = {"status": "missing"}
                continue
            variants = {_combo_name(cb, factors): action_variant(_combo_action(cb, kind)) for cb in combos}
            terms = {}
            for stratum, metric in (("fast", "AP75"), ("overall", "mAP")):
                for j, fac in enumerate(factors):
                    terms["{}_{}".format(fac, stratum)] = [
                        ((1.0 if cb[j] == "f" else -1.0) / 2 ** (F - 1), _combo_name(cb, factors), stratum, metric)
                        for cb in combos]
            jk = jackknife_effects(sub, variants, terms, level=level)
            table = {}
            for cb in combos:
                nm = _combo_name(cb, factors)
                vals_f = [100.0 * jk["ap"][c][nm]["fast"]["AP75"] for c in jk["ap"]]
                vals_o = [100.0 * jk["ap"][c][nm]["overall"]["mAP"] for c in jk["ap"]]
                table[nm] = {"fast_AP75": float(np.mean(vals_f)), "overall_mAP": float(np.mean(vals_o))}
            eff = {key: _clean_jk(v) for key, v in jk["stats"].items()}
            entry = {"status": "ok", "effects": eff, "combos": table, "factors": list(factors),
                     "n_recordings": len(jk["recs"])}
            if k >= 1:
                cl, bx = eff["class_fast"].get("est", np.nan), eff["box_fast"].get("est", np.nan)
                entry["prediction"] = {"class_fast_positive": bool(np.isfinite(cl) and cl > 0),
                                       "box_fast_negative": bool(np.isfinite(bx) and bx < 0),
                                       "holds": bool(np.isfinite(cl) and np.isfinite(bx) and cl > 0 and bx < 0)}
            per_k["k{}".format(k)] = entry
        out[name] = {"status": "ok", "cells": list(images), "kind": kind, "by_k": per_k, "notes": cnotes}
    return {"id": "STITCH", "status": "ok", "detectors": out,
            "naming": {"method": "none", "alpha": None, "named": [], "p": {}}, "pass": False, "pass_all": False,
            "n_named": 0, "wording": {"prediction": "fast stratum, k >= 1: class term > 0 and box term < 0"},
            "secondary": {}, "notes": notes}
