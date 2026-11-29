"""Self-test of gate B (WP08, p11/gateb.py): PE4 policies, fits, cross-fitted refit jackknife, gate B rule, stitching.

Synthetic shards (schema.ShardWriter, the real anchor layout and host rule): objects move horizontally on separate
lanes; the frame-used pass puts the box at c - lam d_k (lam = 1: the old position) with the correct class, the
frame-withheld pass keeps a constant per-object offset (so event-estimated displacement is exact) with a wrong class
(C = 2). Below rho of about 0.14 the stale box still passes IoU 0.75, above it only the withheld box can; no shared
weight gets both the class (w >= 0.75) and the box (w <= 0.25).

Checks (WP08 specification): 1 per-output fit picks (f, w) in high bins and (f, f) in low bins and beats shared and
fixed split by more than 1 point with a jackknife lower limit above 0; age bins for unlinked anchors and ground truth;
2 frame always better: per-output equals always-frame and gate B fails; 3 shared w = 1 and w = 0 reproduce always and
never frame exactly; 4 fold discipline (instrumented fit); 5 refit jackknife equals a naive loop built on apeval only;
6 gate_b_rule integration with a missing FAOD; 7 stitching main effects against hand-computed contrasts; a RetinaNet
smoke run.

Run: P11_LOCAL_TEST=1 python tests/selftest_gateb.py <tmpdir>   (numpy only; no detector, no torch)
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from p11 import apeval, crossfit, gateb, nms, probecommon, schema, stats  # noqa: E402

FAILS = []
DS = "synthpku"
INTERVAL = 40_000
REG = {"min_rho": 0.10, "lambda_bin_edges": {DS: [0.15, 0.25, 0.40, 0.70]},
       "strata": {DS: {"fast_rho_per_interval": 0.065, "small_size_px": 10}},
       "ap_filter": {DS: {"min_side": 5, "min_diag": 0}}, "rho_hat": {"score_min": 0.3, "iou_link": 0.5},
       "shared_weights": [0.0, 0.25, 0.5, 0.75, 1.0], "ap75_gain_min": 1.0, "overall_ap_drop_max": 0.3,
       "min_objects": 20, "n_folds": 5, "seed": 20261124}
SPEC = {"alpha": 0.025, "naming": "hochberg", "level": 0.95, "ks": [1, 2, 3, 4], "policy": "per_output",
        "criteria": {"ap75_gain_min": "ap75_gain_min", "overall_ap_drop_max": "overall_ap_drop_max",
                     "shared_weights": "shared_weights"}}


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  ({info})" if info else ""))
    if not cond:
        FAILS.append(name)


def _logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _cls_logits(p_true, cls, C):
    p = np.full(C, (1.0 - p_true) / max(C - 1, 1))
    p[cls] = p_true
    return _logit(p)


def make_shard(rec, rng, cell, n_obj=8, T=30, C=2, lam=1.0, sigma_w=0.10, p_f=0.8, p_w=0.1, p_sync=0.85,
               frame_noise=0.005, kind="yolox", ks=(1, 2, 3, 4), n_fast=None, fast_range=(0.07, 0.12),
               slow_range=(0.01, 0.04), same_rho=None):
    """One recording (see the module docstring). same_rho: every object moves at this rho per interval."""
    kmax = max(ks)
    H, W = 50 + 75 * n_obj, 700
    sizes = rng.uniform(36.0, 56.0, n_obj)
    nf = n_obj // 2 if n_fast is None else n_fast
    fast = np.zeros(n_obj, bool)
    fast[rng.permutation(n_obj)[:nf]] = True
    rho_int = np.where(fast, rng.uniform(*fast_range, n_obj), rng.uniform(*slow_range, n_obj))
    if same_rho is not None:
        rho_int = np.full(n_obj, float(same_rho))
    dirn = rng.choice([-1.0, 1.0], n_obj)
    vx = rho_int * sizes * dirn
    x0 = np.where(dirn > 0, 80.0, W - 80.0)
    y0 = 50.0 + 75.0 * np.arange(n_obj)
    off_w = rng.normal(0.0, sigma_w, (n_obj, 2)) * sizes[:, None]
    jit = 1.0 - 0.003 * np.arange(n_obj)
    t_us = np.arange(T, dtype=np.int64) * INTERVAL

    def ctr(t):
        return np.stack([x0 + vx * t, y0], 1)

    boxes, cls_l, trk = [], [], []
    for t in range(T):
        c = ctr(t)
        boxes.append(np.concatenate([c - sizes[:, None] / 2, c + sizes[:, None] / 2], 1))
        cls_l.append(np.arange(n_obj) % C)
        trk.append(np.arange(n_obj))
    labels = schema.make_labels(t_us, boxes, cls_l, trk, frame_us=t_us)
    labels["frame_idx"] = np.arange(T, dtype=np.int32)
    labels["eval"] = np.ones(len(labels["t_idx"]), np.int8)
    dec = np.zeros(T, np.int8)
    dec[kmax:] = 1
    labels["decision"] = dec
    passes = schema.canonical_passes(("sync", "lag", "withheld"), ks, "step")
    if kind == "yolox":
        rule = probecommon.anchor_rule("yolox", 0.1, 0.45)
        grid = {"strides": [8, 16, 32], "grid_hw": [[-(-H // s), -(-W // s)] for s in (8, 16, 32)],
                "level_offsets": [0, 1, 2]}
    else:
        rule = probecommon.anchor_rule("retinanet", 0.05, 0.5)
        grid = {"level_offsets": [0, 1], "per_cell": 9, "input_hw": [H, W]}
    meta = dict(host="synth", dataset=DS, img_hw=[H, W], plan_hw=[H, W], frame_interval_us=INTERVAL, mode="step",
                plan={"ks": list(ks)})
    w = schema.ShardWriter(cell, rec, num_classes=C, meta=meta)
    w.set_anchor_layout(passes, rule, grid)
    for t in range(kmax, T):
        c = ctr(t)
        entries = []
        for o in range(n_obj):
            s = sizes[o]
            cls = o % C
            bx, cl, ob = [], [], []
            for arm, k in passes:
                if arm == "sync":
                    cp = c[o] + rng.normal(0, frame_noise * s, 2)
                    p, q = p_sync, 0.9
                elif arm == "lag":
                    d = c[o] - ctr(t - k)[o]
                    cp = c[o] - lam * d + rng.normal(0, frame_noise * s, 2)
                    p, q = p_f, 0.9
                else:
                    cp = c[o] + off_w[o]
                    p, q = p_w, 0.75
                bx.append([cp[0], cp[1], s, s])
                cl.append(_cls_logits(p, cls, C))
                ob.append(_logit(q * jit[o]))
            entries.append((100 + o, 0, np.array(bx), np.array(cl), np.array(ob)))
            entries.append((300 + o, 1, np.array(bx), np.array(cl), _logit(np.full(len(passes), 0.3 * jit[o]))))
        fy = rng.uniform(30, H - 30)
        fcl = _logit(np.r_[0.25, np.full(C - 1, 0.02)])
        entries.append((900, 0, np.tile([680.0, fy, 16.0, 16.0], (len(passes), 1)), np.tile(fcl, (len(passes), 1)),
                        np.full(len(passes), _logit(0.9))))
        entries.sort(key=lambda e: e[0])
        n = len(entries)
        flat = np.array([e[0] for e in entries], np.int32)
        level = np.array([e[1] for e in entries], np.int8)
        box = np.array([e[2] for e in entries], np.float32).reshape(n, len(passes), 4)
        clsl = np.array([e[3] for e in entries], np.float16).astype(np.float32).reshape(n, len(passes), C)
        objl = np.array([e[4] for e in entries], np.float16).astype(np.float32).reshape(n, len(passes))
        for pi, (arm, k) in enumerate(passes):
            if kind == "yolox":
                d = nms.yolox_post(box[:, pi], objl[:, pi], clsl[:, pi], conf=0.1, nms_thr=0.45)
            else:
                d = nms.retinanet_post(box[:, pi], clsl[:, pi], (H, W), conf=0.05, nms_thr=0.5)
            w.add_dets(t, d["box"], d["score"], d["cls"], arm=arm, k=k)
        w.add_anchors(t, flat, level, box, clsl, objl if kind == "yolox" else None)
        for o in range(n_obj):
            r = [e[0] for e in entries].index(100 + o)
            for arm, pi in (("sync", 0), ("withheld", len(passes) - 1)):
                b = box[r, pi]
                w.add(np.full(C, 1.0 / C), t_idx=t, t_us=int(t_us[t]), obj=o, arm=schema.ARMS[arm], k=0,
                      frame_us=int(t_us[t]) if arm == "sync" else -1, ref_us=-1, shift=(0.0, 0.0), cand=100 + o,
                      cand_level=0, box=[float(x) for x in b], objness=0.9, gR=float("nan"))
    arrs = w.arrays(labels)
    sh = {k: v for k, v in arrs.items() if k != "meta"}
    sh["meta"] = json.loads(str(arrs["meta"]))
    return sh


def make_cell(cell, n_rec, seed, **kw):
    return [make_shard("{}_r{}".format(cell, i), np.random.default_rng([seed, i]), cell, **kw) for i in range(n_rec)]


def make_ctx(cells, tmp, acceptance=None, completed=None):
    store, paths = {}, {}
    for cell, shards in cells.items():
        paths[cell] = []
        for sh in shards:
            p = "{}/{}.npz".format(cell, sh["meta"]["rec"])
            store[p] = sh
            paths[cell].append(p)

    def load(p, keys=None):
        sh = store[p]
        return {k: v for k, v in sh.items() if keys is None or k in keys or k == "meta"}

    return {"reg": REG, "cfg": {"registration": REG},
            "cells": {c: {"dataset": DS, "host": "synth", "mode": "step"} for c in cells},
            "paths": paths, "load": load, "acceptance": dict(acceptance or {}), "completed": dict(completed or {}),
            "results": {}, "out": tmp}


# ----------------------------------------------------------------------------------------------------- test 1
def test_per_output_wins(ctx):
    imgs = gateb.cell_images(ctx, "gb_good", (1, 2, 3, 4))
    n_rec, n_obj, n_dec = 12, 8, 26
    cnt = imgs.counts
    check("images: one per recording, decision time and age", all(cnt["images_k{}".format(k)] == n_rec * n_dec
                                                                  for k in (1, 2, 3, 4)), str(cnt))
    ok_gt = all(cnt["gt_k{}".format(k)] - cnt["gt_linked_k{}".format(k)] == n_rec * n_obj * k for k in (1, 2, 3, 4))
    check("ground truth without an estimate at its age (first k decision times) sits in the age bin", ok_gt,
          str({k: cnt["gt_k{}".format(k)] - cnt["gt_linked_k{}".format(k)] for k in (1, 2, 3, 4)}))
    ok_an = all(cnt["anchors_k{}".format(k)] - cnt["anchors_linked_k{}".format(k)] == n_rec * (2 * n_obj * k + n_dec)
                for k in (1, 2, 3, 4))
    check("unlinked anchors (first k times, and false positives below score 0.3) use the age bin", ok_an)
    age_ok = all(np.all(im["gt_bin"][~im["gt_linked"]] == imgs.n_rho + im["k"] - 1) for im in imgs)
    check("age bin index n_rho + k - 1", age_ok and imgs.n_rho == 6 and imgs.n_bins == 10)
    params = gateb.fit(imgs, imgs.recs(), "per_output", imgs.rule, imgs.n_bins, imgs.ks)
    check("per-output fit: (f, w) in the high bins", params[3] == ("f", "w") and params[4] == ("f", "w"), str(params))
    check("per-output fit: (f, f) in the lowest bin", params[0] == ("f", "f"), str(params))
    eff = gateb.detector_effects(ctx, ["gb_good"], SPEC)
    sh_, fx = eff["stats"]["shared"], eff["stats"]["fixed_split"]
    check("per_output beats shared by > 1 point on fast AP75, lower 97.5% limit > 0",
          sh_["status"] == "ok" and sh_["est"] > 1.0 and sh_["lo"] > 0,
          "est {:.2f} lo {:.2f}".format(sh_["est"], sh_["lo"]))
    check("per_output beats fixed split by > 1 point on fast AP75, lower 97.5% limit > 0",
          fx["status"] == "ok" and fx["est"] > 1.0 and fx["lo"] > 0, "est {:.2f} lo {:.2f}".format(fx["est"], fx["lo"]))
    ov = eff["stats"]["overall"]
    check("overall mAP against always-frame: lower 95% limit >= -0.3", ov["lo"] >= -0.3,
          "est {:.2f} lo {:.2f}".format(ov["est"], ov["lo"]))
    check("five fold fits are reported per cell", len(eff["fits"]["gb_good"]["per_output"]) == 5)
    check("df = R - 1", sh_["df"] == n_rec - 1)
    return imgs


# ----------------------------------------------------------------------------------------------------- test 2
def test_frame_always_better(tmp):
    cells = {"gb_frame": make_cell("gb_frame", 8, 21, n_obj=6, T=24, lam=0.0, sigma_w=0.3)}
    ctx = make_ctx(cells, tmp)
    imgs = gateb.cell_images(ctx, "gb_frame", (1, 2, 3, 4))
    eff = gateb.detector_effects(ctx, ["gb_frame"], SPEC)
    po = eff["fits"]["gb_frame"]["per_output"]
    have = set()
    for im in imgs:
        have.update(int(b) for b in im["gt_bin"])
    all_ff = all(fold[str(b)] == ["f", "f"] for fold in po for b in have)
    check("frame always better: per-output picks (f, f) in every bin with ground truth", all_ff)
    ap = eff["ap"]["gb_frame"]
    check("frame always better: per-output mAP equals always-frame mAP",
          abs(ap["per_output"]["overall"]["mAP"] - ap["always_frame"]["overall"]["mAP"]) < 1e-12)
    spec = dict(SPEC, detectors={d: {"cells": ["gb_frame"]} for d in ("era", "cafr", "faod")})
    res = gateb.run(ctx, spec)
    check("frame always better: every detector p = 1 (point estimate below 1.0) and gate B fails",
          not res["pass"] and all(d["p"] == 1.0 for d in res["detectors"].values())
          and res["detectors"]["era"]["detail"]["point_below_gain_min"])


# ----------------------------------------------------------------------------------------------------- test 3
def test_shared_exact(imgs):
    ok1 = ok0 = True
    for im in imgs[::7]:
        a = gateb.apply(im, "always_frame", None, im["rule"], im["hw"])
        s1 = gateb.apply(im, "shared", {b: 1.0 for b in range(imgs.n_bins)}, im["rule"], im["hw"])
        n = gateb.apply(im, "never_frame", None, im["rule"], im["hw"])
        s0 = gateb.apply(im, "shared", {b: 0.0 for b in range(imgs.n_bins)}, im["rule"], im["hw"])
        for key in ("box", "score", "cls", "index"):
            ok1 &= np.array_equal(a[key], s1[key])
            ok0 &= np.array_equal(n[key], s0[key])
        bm, cm, om = gateb.mixed_outputs(im, 1.0, 1.0, 1.0)
        ok1 &= np.array_equal(bm, np.asarray(im["box_f"], np.float32)) and np.array_equal(
            cm, np.asarray(im["cls_f"], np.float32))
    check("shared w = 1 reproduces always_frame detections exactly", ok1)
    check("shared w = 0 reproduces never_frame detections exactly", ok0)
    im = imgs[5]
    b, c, o = gateb.mixed_outputs(im, 0.5, 0.5, 0.5)
    bf, bw = np.asarray(im["box_f"], np.float64), np.asarray(im["box_w"], np.float64)
    want_c = 0.5 * (bf[:, :2] + bw[:, :2])
    want_s = np.sqrt(bf[:, 2:] * bw[:, 2:])
    check("w = 0.5 mixes centres linearly and sizes geometrically", np.allclose(b[:, :2], want_c, atol=1e-3)
          and np.allclose(b[:, 2:], want_s, rtol=1e-5))


# ----------------------------------------------------------------------------------------------------- test 4
def test_fold_discipline(tmp):
    cells = {"gb_fold": make_cell("gb_fold", 10, 31, n_obj=5, T=18)}
    ctx = make_ctx(cells, tmp)
    calls = []
    orig = gateb.fit

    def spy(images, train_recs, policy, rule, n_bins, ks, values=None):
        calls.append((tuple(sorted(train_recs)), policy))
        return orig(images, train_recs, policy, rule, n_bins, ks, values=values)

    trace = []
    gateb.fit = spy
    try:
        eff = gateb.detector_effects(ctx, ["gb_fold"], SPEC, trace=trace)
    finally:
        gateb.fit = orig
    fm = eff["folds"]
    bad = [(r, f) for r, f, train in trace if any(fm[x] == f for x in train)]
    check("every applied model was fitted without its evaluation fold ({} applications)".format(len(trace)),
          len(trace) > 0 and not bad)
    check("the instrumented fit ran for every training set (5 folds + deletions)",
          len(set(c[0] for c in calls)) == 5 + 4 * len(fm) and all(len(c[0]) < len(fm) for c in calls),
          "{} training sets".format(len(set(c[0] for c in calls))))
    imgs = gateb.cell_images(ctx, "gb_fold", (1, 2, 3, 4))
    recs = imgs.recs()
    same = True
    for train in (tuple(r for r in recs if fm[r] != 0), tuple(r for r in recs if fm[r] not in (0,) and r != recs[3])):
        full = gateb.fit(imgs, train, "per_output", imgs.rule, imgs.n_bins, imgs.ks)
        only = gateb.fit(gateb.subset(imgs, lambda im, tr=set(train): im["rec"] in tr), train, "per_output",
                         imgs.rule, imgs.n_bins, imgs.ks)
        same &= full == only
        full_s = gateb.fit(imgs, train, "shared", imgs.rule, imgs.n_bins, imgs.ks, values=REG["shared_weights"])
        only_s = gateb.fit(gateb.subset(imgs, lambda im, tr=set(train): im["rec"] in tr), train, "shared",
                           imgs.rule, imgs.n_bins, imgs.ks, values=REG["shared_weights"])
        same &= full_s == only_s
    check("a fit on all images equals the fit on the training images alone", same)


# ----------------------------------------------------------------------------------------------------- test 5
def _filtered(im, d):
    db = np.asarray(d["box"]).reshape(-1, 4)
    ds = np.asarray(d["score"]).astype(np.float64)
    dc = np.asarray(d["cls"]).astype(int)
    f = REG["ap_filter"][DS]
    ok = apeval.size_ok(db, f["min_side"], f["min_diag"])
    return db[ok], ds[ok], dc[ok]


def _item(im, d, keep):
    db, ds, dc = _filtered(im, d)
    return dict(rec=im["rec"], t_idx=im["t_idx"], k=im["k"], gt_box=im["gt_box"], gt_cls=im["gt_cls"],
                gt_row=im["gt_row"], gt_keep=keep, ign_box=im["ign_box"], det_box=db, det_score=ds, det_cls=dc)


def _naive_tables(imgs):
    """apeval match tables per (uniform action, bin) over every image: the independent fit reference."""
    acts = {}
    for v in gateb.PER_OUTPUT_VALUES:
        acts[("per_output", v)] = gateb.value_action("per_output", v)
    for w in REG["shared_weights"]:
        acts[("shared", float(w))] = gateb.value_action("shared", w)
    dets = {}
    for key, a in acts.items():
        dets[key] = [gateb.post(im, *a) for im in imgs]
    tabs = {}
    for key in acts:
        for b in range(imgs.n_bins):
            items = [_item(im, d, im["gt_bin"] == b) for im, d in zip(imgs, dets[key])]
            tabs[(key, b)] = apeval.match_tables(items, 2, iou_thrs=(0.75,))
    return tabs


def _naive_fit(tabs, imgs, recs_all, train, policy):
    cands = gateb.PER_OUTPUT_VALUES if policy == "per_output" else tuple(sorted(REG["shared_weights"], reverse=True))
    wts = {r: (1.0 if r in train else 0.0) for r in recs_all}
    out = {}
    for b in range(imgs.n_bins):
        best, best_ap = None, -np.inf
        for v in cands:
            ap = apeval.ap_from_tables(tabs[((policy, v if policy == "per_output" else float(v)), b)], wts)["AP75"]
            if np.isfinite(ap) and ap > best_ap + 1e-12:
                best, best_ap = v, ap
        out[b] = best if best is not None else gateb.ALWAYS_VALUE[policy]
    return out


def _naive_ap(imgs, recs_in, folds, params_by_fold, policy, stratum):
    items = []
    for im in imgs:
        if im["rec"] not in recs_in:
            continue
        d = gateb.apply(im, policy, params_by_fold[folds[im["rec"]]], im["rule"], im["hw"])
        keep = np.ones(len(im["gt_cls"]), bool) if stratum == "overall" else im["gt_fast"]
        items.append(_item(im, d, keep))
    thrs = apeval.COCO_THRS if stratum == "overall" else (0.75,)
    a = apeval.ap_from_tables(apeval.match_tables(items, 2, iou_thrs=thrs))
    return a["mAP"] if stratum == "overall" else a["AP75"]


def test_naive_jackknife(tmp):
    cells = {"gb_tiny": make_cell("gb_tiny", 5, 41, n_obj=5, T=16, ks=(1, 2))}
    ctx = make_ctx(cells, tmp)
    spec = dict(SPEC, ks=[1, 2])
    imgs = gateb.cell_images(ctx, "gb_tiny", (1, 2))
    eff = gateb.detector_effects(ctx, ["gb_tiny"], spec)
    tabs = _naive_tables(imgs)
    recs = imgs.recs()
    w = {r: 1.0 for r in recs}
    w[recs[1]] = 0.0
    same_ap = True
    for (key, b), tb in list(tabs.items())[::5]:
        ft = gateb.fit_table(imgs, gateb.value_action(*key), imgs.rule, imgs.n_bins, imgs.ks)
        a_ref = apeval.ap_from_tables(tb, w)["AP75"]
        a_fit = ft.ap(b, ft.weights([r for r in recs if w[r] > 0]))
        same_ap &= (np.isnan(a_ref) and np.isnan(a_fit)) or abs(a_ref - a_fit) < 1e-12
    check("fit tables reproduce apeval's recording-weighted AP75 per bin", same_ap)
    folds = crossfit.fold_map(recs)

    def naive_stats(recs_in):
        out = {}
        pbf = {"per_output": {}, "shared": {}}
        for f in sorted(set(folds[r] for r in recs_in)):
            train = [r for r in recs_in if folds[r] != f]
            pbf["per_output"][f] = _naive_fit(tabs, imgs, recs, set(train), "per_output")
            pbf["shared"][f] = {b: float(v) for b, v in _naive_fit(tabs, imgs, recs, set(train), "shared").items()}
        cst = {f: None for f in pbf["per_output"]}
        po_f = _naive_ap(imgs, recs_in, folds, pbf["per_output"], "per_output", "fast")
        out["shared"] = 100 * (po_f - _naive_ap(imgs, recs_in, folds, pbf["shared"], "shared", "fast"))
        out["fixed_split"] = 100 * (po_f - _naive_ap(imgs, recs_in, folds, cst, "fixed_split", "fast"))
        out["overall"] = 100 * (_naive_ap(imgs, recs_in, folds, pbf["per_output"], "per_output", "overall")
                                - _naive_ap(imgs, recs_in, folds, cst, "always_frame", "overall"))
        return out

    raw = eff["fits_raw"]["gb_tiny"]["per_output"]
    ev = gateb.evaluate(imgs, {f: raw[f] for f in range(len(raw))}, eff["folds"], "per_output", imgs.rule)
    a_ev = apeval.ap_from_tables(ev["fast"])["AP75"]
    a_jk = eff["ap"]["gb_tiny"]["per_output"]["fast"]["AP75"]
    check("evaluate() with the five fold fits equals the engine's full cross-fit (fast AP75)",
          abs(a_ev - a_jk) < 1e-12 and ev["n_images"] == len(imgs), "{:.6f} vs {:.6f}".format(a_ev, a_jk))
    jb = gateb.jackknife_effects({"gb_tiny": imgs}, {"af": gateb.policy_variant("always_frame")},
                                 {"b{}".format(b): [(1.0, "af", "bin{}".format(b), "AP75")] for b in (0, 2, 7)})
    same_b = True
    for b in (0, 2, 7):
        items = [_item(im, gateb.apply(im, "always_frame", None, im["rule"], im["hw"]), im["gt_bin"] == b)
                 for im in imgs]
        ref = 100 * apeval.ap_from_tables(apeval.match_tables(items, 2, iou_thrs=(0.75,)))["AP75"]
        got = jb["stats"]["b{}".format(b)]["est"]
        same_b &= (np.isnan(ref) and np.isnan(got)) or abs(ref - got) < 1e-9
    check("bin-restricted AP75 from the multi-bin partials equals apeval with gt_keep = bin", same_b)
    from p11 import motion
    shards = cells["gb_tiny"]
    mot = motion.concat([motion.estimate(sh, dict(REG["rho_hat"], ks=(1, 2))) for sh in shards])
    ctx_m = dict(ctx, motion={"gb_tiny": mot})
    imgs_m = gateb.build_images(ctx_m, "gb_tiny", (1, 2))
    same = len(imgs_m) == len(imgs) and all(
        np.array_equal(a["anc_bin"], b["anc_bin"]) and np.array_equal(a["gt_bin"], b["gt_bin"])
        and np.array_equal(a["anc_rho_hat"], b["anc_rho_hat"], equal_nan=True) for a, b in zip(imgs, imgs_m))
    check("motion tables from the context (motion.concat) give the same bins as per-shard estimates", same)
    full = naive_stats(set(recs))
    loo = [naive_stats(set(recs) - {r}) for r in recs]
    ok = True
    info = []
    for name in ("shared", "fixed_split", "overall"):
        jk = eff["stats"][name]
        d_full = abs(jk["est"] - full[name])
        d_loo = max(abs(a - b[name]) for a, b in zip(jk["theta_loo"], loo))
        ok &= d_full < 1e-9 and d_loo < 1e-9
        info.append("{} {:.2e}/{:.2e}".format(name, d_full, d_loo))
    check("refit jackknife equals the naive loop (every deletion refitted from scratch)", ok, "; ".join(info))


# ----------------------------------------------------------------------------------------------------- test 6
def _fake(est_g, se_g, est_f=None, se_f=None, n=10):
    def jk(est, se):
        q = stats.t_ppf(0.975, n - 1)
        return {"status": "ok", "est": est, "lo": est - q * se, "hi": est + q * se, "se": se, "df": n - 1,
                "level": 0.95, "n_ok": n, "theta_loo": [est] * n}
    est_f = est_g if est_f is None else est_f
    se_f = se_g if se_f is None else se_f
    return {"stats": {"shared": jk(est_g, se_g), "fixed_split": jk(est_f, se_f), "overall": jk(0.5, 0.1)},
            "ap": {}, "fits": {}, "recs": ["r{}".format(i) for i in range(n)], "n_recordings": n, "n_objects": 500,
            "counts": {}, "cells": [], "folds": {}}


def test_gate_b_rule(tmp):
    ctx = {"reg": REG, "cells": {}, "paths": {"era_c": ["x"], "cafr_c": ["y"], "faod_c": ["z"]},
           "load": None, "acceptance": {"era_c": "pass", "faod_c": "pass"},
           "completed": {"era_c": True, "cafr_c": True, "faod_c": False}, "results": {}}
    spec = dict(SPEC, detectors={"era": {"cells": ["era_c"], "pool": "mean_accepted"},
                                 "cafr": {"cells": ["cafr_c"], "pool": "mean_completed"},
                                 "faod": {"cells": ["faod_c"]}})
    plan = {}
    orig = gateb.detector_effects

    def fake(ctx_, cells, spec_, trace=None):
        e = plan[cells[0]]
        e["cells"] = list(cells)
        return e

    gateb.detector_effects = fake
    try:
        plan.update(era_c=_fake(5.0, 1.0), cafr_c=_fake(5.0, 1.0))
        r1 = gateb.run(ctx, spec)
        plan.update(era_c=_fake(2.4, 1.0), cafr_c=_fake(5.0, 1.0))
        r2 = gateb.run(ctx, spec)
        plan.update(era_c=_fake(0.9, 0.05), cafr_c=_fake(5.0, 1.0))
        r3 = gateb.run(ctx, spec)
    finally:
        gateb.detector_effects = orig
    fa = r1["detectors"]["faod"]
    check("missing FAOD (training not completed): status missing, p = 1", fa["status"] == "missing" and fa["p"] == 1.0)
    check("gate B passes when both others reach 2 p(2) <= 0.025", r1["pass"] and r1["naming"]["method"] == "hochberg"
          and sorted(r1["naming"]["named"]) == ["cafr", "era"], str(r1["gate_b"]))
    p_era = r2["detectors"]["era"]["p"]
    check("gate B fails when 2 p(2) > 0.025 with FAOD missing", (not r2["pass"]) and 0.0125 < p_era <= 0.025
          and r2["naming"]["named"] == ["cafr"], "p_era {:.4f} stat {:.4f}".format(p_era, r2["gate_b"]["stat"]))
    check("a point estimate below 1.0 sets the detector's p to 1", r3["detectors"]["era"]["p"] == 1.0
          and not r3["pass"])
    ctx_f = dict(ctx, acceptance={"era_c": "fail", "faod_c": "pass"})
    plan.update(era_c=_fake(5.0, 1.0), cafr_c=_fake(5.0, 1.0))
    gateb.detector_effects = fake
    try:
        r4 = gateb.run(ctx_f, spec)
    finally:
        gateb.detector_effects = orig
    check("a fine-tune that failed acceptance is missing for PE4", r4["detectors"]["era"]["status"] == "missing"
          and not r4["pass"])
    check("result is JSON-serializable", _jsonable_ok(r1))


def _jsonable_ok(obj):
    def conv(o):
        if isinstance(o, dict):
            return {str(k): conv(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [conv(v) for v in o]
        if isinstance(o, (np.floating, float)):
            return None if not np.isfinite(o) else float(o)
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.bool_):
            return bool(o)
        return o
    try:
        json.dumps(conv(obj))
        return True
    except (TypeError, ValueError):
        return False


# ----------------------------------------------------------------------------------------------------- test 7
def test_stitching(tmp):
    rng = np.random.default_rng(4)
    vals = {cb: float(rng.uniform(0, 1)) for cb in __import__("itertools").product("fw", repeat=3)}
    eff = gateb.main_effects(vals, ("class", "objectness", "box"))
    hand = {}
    for j, name in enumerate(("class", "objectness", "box")):
        f = np.mean([v for cb, v in vals.items() if cb[j] == "f"])
        w = np.mean([v for cb, v in vals.items() if cb[j] == "w"])
        hand[name] = f - w
    check("stitching main effects equal the hand-computed 2^3 contrasts",
          all(abs(eff[n] - hand[n]) < 1e-12 for n in hand), str(eff))
    vals2 = {("f", "f"): 0.7, ("f", "w"): 0.5, ("w", "f"): 0.2, ("w", "w"): 0.4}
    eff2 = gateb.main_effects(vals2, ("class", "box"))
    check("2^2 contrasts: class 0.3, box 0.0", abs(eff2["class"] - 0.3) < 1e-12 and abs(eff2["box"] - 0.0) < 1e-12)
    cells = {"gb_st": make_cell("gb_st", 5, 51, n_obj=5, T=16, ks=(1, 2))}
    ctx = make_ctx(cells, tmp)
    spec = {"level": 0.95, "ks": [0, 1, 2], "detectors": {"era": {"cells": ["gb_st"]}}}
    res = gateb.stitching(ctx, spec)
    d = res["detectors"]["era"]
    ok = d["status"] == "ok" and set(d["by_k"]) == {"k0", "k1", "k2"}
    consistent = True
    for kk in ("k0", "k1", "k2"):
        e = d["by_k"][kk]
        tab = {tuple(nm.split("_")[i][1] for i in range(3)): v["fast_AP75"] for nm, v in e["combos"].items()}
        me = gateb.main_effects(tab, ("class", "objectness", "box"))
        consistent &= all(abs(me[f] - e["effects"]["{}_fast".format(f)]["est"]) < 1e-9 for f in me)
    check("stitching run: effects at k = 0, 1, 2 equal the main effects of its combination table", ok and consistent)
    check("stitching prediction (fast stratum, k >= 1): class term > 0, box term < 0",
          d["by_k"]["k2"]["prediction"]["holds"], str({k: v.get("prediction") for k, v in d["by_k"].items()}))


def test_retinanet(tmp):
    cells = {"gb_ret": make_cell("gb_ret", 6, 61, n_obj=6, T=18, kind="retinanet")}
    ctx = make_ctx(cells, tmp)
    imgs = gateb.cell_images(ctx, "gb_ret", (1, 2, 3, 4))
    ok = imgs.kind == "retinanet" and imgs[0]["obj_f"] is None and imgs[0]["hw"] is not None
    params = gateb.fit(imgs, imgs.recs(), "per_output", imgs.rule, imgs.n_bins, imgs.ks)
    check("RetinaNet cell: images without objectness, per-output (f, w) in the high bins",
          ok and params[3] == ("f", "w"), str(params))
    eff = gateb.detector_effects(ctx, ["gb_ret"], SPEC)
    check("RetinaNet cell: PE4 effects computed", all(eff["stats"][k]["status"] == "ok" for k in eff["stats"]))


def main(tmp):
    os.makedirs(tmp, exist_ok=True)
    good = {"gb_good": make_cell("gb_good", 12, 11)}
    ctx = make_ctx(good, tmp)
    imgs = test_per_output_wins(ctx)
    test_shared_exact(imgs)
    test_frame_always_better(tmp)
    test_fold_discipline(tmp)
    test_naive_jackknife(tmp)
    test_gate_b_rule(tmp)
    test_stitching(tmp)
    test_retinanet(tmp)
    print("SELFTEST gateb", "FAILED: " + ", ".join(FAILS) if FAILS else "ALL PASSED")
    return 1 if FAILS else 0


if __name__ == "__main__":
    os.environ.setdefault("P11_LOCAL_TEST", "1")
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "."))
