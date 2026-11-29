"""Self-test of the gate B secondary analyses (WP09, p11/gateb_secondary.py).

Images are built directly in the PolicyImage format of p11.gateb (no shards): objects with exact event-estimated
displacement d, a frame-used box at c - lam d with the correct class and a frame-withheld box with a constant per-object
offset and a wrong class (C = 2).

Checks (WP09 specification): 1 correction C with the true lambda0 recovers the fresh box and beats always-frame;
2 the oracle is never below per_output on the training data; 3 IRLS recovers known logistic coefficients; 4 with
identical speeds inside each age the age-only rule equals the displacement rule; a run() smoke test with the learned
selector, the oracle, the age-only rule and the gain per bin.

Run: P11_LOCAL_TEST=1 python tests/selftest_gateb_secondary.py <tmpdir>   (numpy only; no detector, no torch)
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from p11 import apeval, gateb, probecommon, schema  # noqa: E402
from p11 import gateb_secondary as gs  # noqa: E402

FAILS = []
DS = "synthpku"
REG = {"min_rho": 0.10, "lambda_bin_edges": {DS: [0.15, 0.25, 0.40, 0.70]},
       "strata": {DS: {"fast_rho_per_interval": 0.065, "small_size_px": 10}},
       "ap_filter": {DS: {"min_side": 5, "min_diag": 0}}, "rho_hat": {"score_min": 0.3, "iou_link": 0.5},
       "shared_weights": [0.0, 0.25, 0.5, 0.75, 1.0], "ap75_gain_min": 1.0, "overall_ap_drop_max": 0.3,
       "min_objects": 20, "n_folds": 5, "seed": 20261124, "pe6_lambda0_max_shift": 0.2}
_BUILD = [500000]


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  ({info})" if info else ""))
    if not cond:
        FAILS.append(name)


def _logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def make_images(seed, cell="sec", n_rec=10, n_t=12, n_obj=6, ks=(1, 2, 3, 4), lam=0.6, sigma_w=0.08, same_rho=None,
                C=2, p_f=0.8, p_w=0.1):
    edges = gateb.rho_bins(REG, DS)
    n_rho = len(edges) - 1
    rule = probecommon.anchor_rule("yolox", 0.1, 0.45)
    _BUILD[0] += 1
    build = _BUILD[0]
    imgs = []
    for r in range(n_rec):
        rng = np.random.default_rng([seed, r])
        rec = "{}_r{}".format(cell, r)
        s = rng.uniform(40.0, 60.0, n_obj)
        fast = rng.random(n_obj) < 0.5
        rho_int = np.where(fast, rng.uniform(0.07, 0.12, n_obj), rng.uniform(0.01, 0.04, n_obj))
        if same_rho is not None:
            rho_int = np.full(n_obj, float(same_rho))
        th = rng.uniform(0, 2 * np.pi, n_obj)
        u = np.stack([np.cos(th), np.sin(th)], 1)
        off = rng.normal(0.0, sigma_w, (n_obj, 2)) * s[:, None]
        jit = 1.0 - 0.003 * np.arange(n_obj)
        for t in range(n_t):
            c = np.stack([rng.uniform(150, 550, n_obj), 60.0 + 90.0 * np.arange(n_obj)], 1)
            for k in ks:
                d = (rho_int * k * s)[:, None] * u
                rho = rho_int * k
                bf = np.concatenate([c - lam * d + rng.normal(0, 0.003, (n_obj, 2)) * s[:, None], np.stack([s, s], 1)],
                                    1)
                bw = np.concatenate([c + off, np.stack([s, s], 1)], 1)
                cf = np.zeros((n_obj, C))
                cw = np.zeros((n_obj, C))
                for o in range(n_obj):
                    pf = np.full(C, (1 - p_f) / (C - 1))
                    pf[o % C] = p_f
                    pw = np.full(C, (1 - p_w) / (C - 1))
                    pw[o % C] = p_w
                    cf[o], cw[o] = _logit(pf), _logit(pw)
                fp_box = np.array([[680.0, 30.0 + 10.0 * t, 16.0, 16.0]])
                fp_cls = _logit(np.r_[0.25, np.full(C - 1, 0.02)])[None]
                box_f = np.concatenate([bf, fp_box]).astype(np.float32)
                box_w = np.concatenate([bw, fp_box]).astype(np.float32)
                cls_f = np.concatenate([cf, fp_cls]).astype(np.float16)
                cls_w = np.concatenate([cw, fp_cls]).astype(np.float16)
                obj_f = np.r_[_logit(0.9 * jit), _logit(0.9)].astype(np.float16)
                obj_w = np.r_[_logit(0.75 * jit), _logit(0.9)].astype(np.float16)
                rb = gateb._rho_bin(rho, edges)
                anc_bin = np.r_[rb, n_rho + k - 1]
                gt = np.concatenate([c - s[:, None] / 2, c + s[:, None] / 2], 1)
                imgs.append(dict(
                    uid=len(imgs), build=build, cell=cell, rec=rec, t_idx=t, k=k, C=C, n_bins=n_rho + max(ks),
                    rule=rule, hw=(700.0, 720.0),
                    filter=(5.0, 0.0, False, True), box_f=box_f, box_w=box_w, cls_f=cls_f, cls_w=cls_w, obj_f=obj_f,
                    obj_w=obj_w, anc_bin=anc_bin, anc_rho_hat=np.r_[rho, np.nan], anc_det=np.r_[np.arange(n_obj), -1],
                    anc_dx=np.r_[d[:, 0], np.nan], anc_dy=np.r_[d[:, 1], np.nan], anc_s_hat=np.r_[s, 16.0],
                    gt_box=gt, gt_cls=np.arange(n_obj) % C, gt_row=np.arange(n_obj), gt_bin=rb,
                    gt_fast=rho_int >= REG["strata"][DS]["fast_rho_per_interval"], gt_rho=rho, gt_rho_hat=rho,
                    gt_linked=np.ones(n_obj, bool), gt_s_hat=s, gt_dhat=d, gt_s=s, gt_speed=np.hypot(*d.T) / (40.0 * k),
                    gt_dlab=d, ign_box=np.zeros((0, 4)),
                    _truth=dict(c=c, d=d, off=off, lam=lam)))
    return gateb.ImageSet(imgs, cell=cell, dataset=DS, edges=edges, n_rho=n_rho, n_bins=n_rho + max(ks), ks=tuple(ks),
                          rule=rule, num_classes=C, kind="yolox", fast_thr=0.065, mode="step", build=build)


def ap_of(imgs, acts_fn, stratum):
    items = []
    for im in imgs:
        wc, wo, wb = acts_fn(im)[:3]
        d = gateb.post(im, wc, wo, wb)
        db, ds_, dc = np.asarray(d["box"]), np.asarray(d["score"], np.float64), np.asarray(d["cls"])
        keep = np.ones(len(im["gt_cls"]), bool) if stratum == "overall" else im["gt_fast"]
        items.append(dict(rec=im["rec"], t_idx=im["t_idx"], k=im["k"], gt_box=im["gt_box"], gt_cls=im["gt_cls"],
                          gt_row=im["gt_row"], gt_keep=keep, ign_box=im["ign_box"], det_box=db, det_score=ds_,
                          det_cls=dc))
    a = apeval.ap_from_tables(apeval.match_tables(items, 2, iou_thrs=apeval.COCO_THRS if stratum == "overall"
                                                  else (0.75,)))
    return a["mAP"] if stratum == "overall" else a["AP75"]


def test_correction():
    imgs = make_images(1, lam=0.6)
    worst = 0.0
    for im in imgs[::9]:
        cb = gs.corrected_box(im, 0.6)
        c = im["_truth"]["c"]
        worst = max(worst, float(np.abs(cb[:-1, :2] - c).max() / 60.0))
        check_fp = np.array_equal(cb[-1], np.asarray(im["box_f"])[-1])
        if not check_fp:
            worst = np.inf
    check("correction C with the true lambda0 moves the stale box onto the fresh one (unlinked anchors unchanged)",
          worst < 0.01, "largest error {:.4f} sizes".format(worst))
    cv = gs.correction_variant(lambda cell, train: 0.6)
    jk = gateb.jackknife_effects({"sec": imgs}, {"C": cv, "always_frame": gateb.policy_variant("always_frame")},
                                 {"c_minus_always": [(1.0, "C", "fast", "AP75"), (-1.0, "always_frame", "fast",
                                                                                  "AP75")]})
    e = jk["stats"]["c_minus_always"]
    check("correction C beats always-frame on fast AP75 (lower limit > 0)", e["est"] > 1.0 and e["lo"] > 0,
          "est {:.2f} lo {:.2f}".format(e["est"], e["lo"]))
    check("C recovers the fresh boxes: fast AP75 near 100", 100 * jk["ap"]["sec"]["C"]["fast"]["AP75"] > 99.0,
          "{:.2f}".format(100 * jk["ap"]["sec"]["C"]["fast"]["AP75"]))
    sc = gs.sc_variant(lambda cell, train: 0.6)
    jk2 = gateb.jackknife_effects({"sec": imgs}, {"S+C": sc, "per_output": gateb.policy_variant("per_output")},
                                  {"sc": [(1.0, "S+C", "fast", "AP75"), (-1.0, "per_output", "fast", "AP75")]})
    check("S + C runs with refits (refit jackknife ok)", jk2["stats"]["sc"]["status"] == "ok")
    check("rounded lambda0 is reused across deletions", jk2["fits"]["sec"]["S+C"][0]["lam"] == 0.6)


def test_oracle():
    imgs = make_images(2, lam=1.0, sigma_w=0.09)
    recs = imgs.recs()
    params = gateb.fit(imgs, recs, "per_output", imgs.rule, imgs.n_bins, imgs.ks)
    po = {s: ap_of(imgs, lambda im: gateb.anchor_actions(im, "per_output", params), s) for s in ("fast", "overall")}
    orc = {s: ap_of(imgs, gs.oracle_actions, s) for s in ("fast", "overall")}
    check("oracle is never below per_output on the training data (fast AP75)", orc["fast"] >= po["fast"] - 1e-12,
          "oracle {:.4f} per_output {:.4f}".format(orc["fast"], po["fast"]))
    check("oracle is never below per_output on the training data (overall mAP)",
          orc["overall"] >= po["overall"] - 1e-12, "oracle {:.4f} per_output {:.4f}".format(orc["overall"],
                                                                                            po["overall"]))
    im = imgs[0]
    wc, wo, wb = gs.oracle_actions(im)
    check("oracle: class from the frame-used pass (higher true-class probability), FP anchor keeps always-frame",
          np.all(wc == 1.0) and wb[-1] == 1.0 and np.array_equal(wo, wb))


def test_irls():
    rng = np.random.default_rng(3)
    n = 40000
    X = np.column_stack([np.ones(n), rng.normal(0, 1, (n, 3))])
    beta = np.array([-0.5, 1.2, -0.8, 0.3])
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-X @ beta))).astype(float)
    b = gs.irls(X, y)
    check("IRLS recovers known logistic coefficients", bool(np.all(np.abs(b - beta) < 0.08)), str(np.round(b, 3)))
    F = gs.features([0.5, np.nan], [20.0, 30.0], 2)
    check("selector features: [1, log rho_hat, log s_hat, k, unlinked]",
          np.allclose(F[0], [1, np.log(0.5), np.log(20.0), 2, 0]) and np.allclose(F[1], [1, 0, np.log(30.0), 2, 1]))
    sep = np.r_[np.zeros(50), np.ones(50)]
    Xs = np.column_stack([np.ones(100), np.r_[rng.normal(-3, 0.1, 50), rng.normal(3, 0.1, 50)]])
    bs = gs.irls(Xs, sep)
    check("IRLS stays finite on separable data (L2 penalty)", bool(np.all(np.isfinite(bs))), str(np.round(bs, 2)))


def test_age_vs_displacement():
    imgs = make_images(4, same_rho=0.12)
    v = {"per_output": gateb.policy_variant("per_output"), "age_only": gs.age_variant()}
    jk = gateb.jackknife_effects({"sec": imgs}, v, {"d": [(1.0, "per_output", "fast", "AP75"),
                                                          (-1.0, "age_only", "fast", "AP75")]})
    e = jk["stats"]["d"]
    loo = np.asarray(e["theta_loo"])
    check("identical speeds within each age: age-only equals the displacement rule",
          abs(e["est"]) < 0.5 and bool(np.all(np.abs(loo) < 0.5)), "est {:.3g}".format(e["est"]))
    p_d = gateb.fit(imgs, imgs.recs(), "per_output", imgs.rule, imgs.n_bins, imgs.ks)
    a = gateb.age_only(imgs)
    p_a = gateb.fit(a, a.recs(), "per_output", a.rule, a.n_bins, a.ks)
    same = all(p_d[[1, 2, 3, 4][k - 1]] == p_a[imgs.n_rho + k - 1] for k in (1, 2, 3, 4))
    check("the displacement bins of the four ages fit the same sources as the age bins", same,
          "{} vs {}".format(p_d, p_a))


def _tab_from(imgs):
    cols = {c: [] for c in ("rec", "t_idx", "obj", "k", "arm", "par", "par_wh", "ce", "ce_wh", "par_ew")}
    for im in imgs:
        tr = im["_truth"]
        for o in range(len(im["gt_row"])):
            d = tr["d"][o]
            u = d / max(np.hypot(*d), 1e-9)
            cols["rec"].append(im["rec"])
            cols["t_idx"].append(im["t_idx"])
            cols["obj"].append(o)
            cols["k"].append(im["k"])
            cols["arm"].append(schema.ARMS["lag"])
            cols["par"].append(float(-tr["lam"] * d @ u))
            cols["par_wh"].append(float(tr["off"][o] @ u))
            cols["ce"].append(float(-np.log(0.8)))
            cols["ce_wh"].append(float(-np.log(0.1)))
            cols["par_ew"].append(np.nan)
    tab = {c: np.asarray(v) for c, v in cols.items()}
    tab["rec"] = tab["rec"].astype(str)
    return tab


def test_run_smoke():
    imgs = make_images(5, lam=1.0)
    rows = gs.selector_rows(imgs, _tab_from(imgs))
    lv = gs.learned_variant({"sec": rows})
    model = lv["fit"]("sec", imgs, tuple(imgs.recs()))
    im4 = [im for im in imgs if im["k"] == 4][0]
    im1 = [im for im in imgs if im["k"] == 1][0]
    wc, wo, wb = lv["actions"](im4, model)[:3]
    wc1, _, wb1 = lv["actions"](im1, model)[:3]
    fast_obj = np.nonzero(im4["gt_rho"] > 0.3)[0]
    slow_obj = np.nonzero(im1["gt_rho"] < 0.03)[0]
    check("learned selector: class from the frame-used pass, box from the withheld pass at large rho_hat",
          np.all(wc[:-1] == 1.0) and np.all(wc1[:-1] == 1.0) and len(fast_obj) > 0 and np.all(wb[fast_obj] == 0.0)
          and (len(slow_obj) == 0 or np.all(wb1[slow_obj] == 1.0)),
          "wb(k=4) {} wb(k=1) {}".format(wb, wb1))
    ctx = {"reg": REG, "cells": {"sec": {"dataset": DS, "mode": "step"}}, "paths": {"sec": ["x"]},
           "completed": {"sec": True}, "acceptance": {"sec": "pass"}, "tab": {"sec": _tab_from(imgs)},
           "results": {}}
    orig = gateb.cell_images
    gateb.cell_images = lambda ctx_, cell, ks: imgs
    try:
        res = gs.run(ctx, {"level": 0.95, "ks": [1, 2, 3, 4], "detectors": {"era": {"cells": ["sec"]}}})
    finally:
        gateb.cell_images = orig
    d = res["detectors"]["era"]
    need = {"disp_minus_age", "oracle_minus_age", "oracle_minus_disp", "learned_minus_disp", "gain_bin3"}
    check("run: status ok with the oracle, learned, age-only and gain-per-bin statistics",
          res["status"] == "ok" and need <= set(d["effects"]), str(sorted(d["effects"])))
    check("run: the two preregistered readings are reported",
          "age_only_reaches_oracle" in d["rule"] and "displacement_reaches_learned" in d["rule"], str(d["rule"]))
    check("run: gain in a high bin is positive (withheld box better there)", d["effects"]["gain_bin3"]["est"] > 0,
          str(d["effects"]["gain_bin3"]))
    check("run: RMS error of d_hat is zero for exact estimates", d["correction"]["rms_rel_err"] < 1e-9)
    check("run: ep_pe6-dependent parts are reported as not run when ep_pe6 or shift rows are missing",
          ("C" not in d["variants"]) and (any("ep_pe6" in n for n in res["notes"]) or
                                          any("shift rows" in n for n in d["notes"])))
    check("run: result is JSON-serializable", _jsonable_ok(res))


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


def test_alpha_bins():
    a, full = gs.alpha_bins({"alpha_star": [0.9, 0.5, 0.2], "edges": [0.1, 0.3, 0.6, 1.0]}, [0.1, 0.3, 0.6, 1.0])
    check("alpha_bins: n values on n + 1 edges", list(full) == [0.1, 0.3, 0.6, 1.0] and list(a) == [0.9, 0.5, 0.2])
    a2, full2 = gs.alpha_bins([1.2, 0.5, -0.1], [0.3, 0.6])
    check("alpha_bins: open bins on both sides, alpha clipped to [0, 1]",
          np.isinf(full2[0]) and np.isinf(full2[-1]) and list(a2) == [1.0, 0.5, 0.0])
    im = make_images(6, n_rec=1, n_t=1)[0]
    model = {"alpha": np.array([0.9, 0.5, 0.2]), "edges": np.array([0.1, 0.3, 0.6, 1.0]), "floor": {0: 0.0},
             "size_edges": []}
    w = gs.alpha_actions(im, model)
    rc = im["anc_rho_hat"]
    want = np.where(np.isfinite(rc) & (rc >= 0.1), np.where(rc < 0.3, 0.9, np.where(rc < 0.6, 0.5, 0.2)), 1.0)
    check("alpha* actions: bin of the corrected rho_hat, 1 below the first edge and for unlinked anchors",
          np.allclose(w, want), "{} vs {}".format(w, want))


def main(tmp):
    os.makedirs(tmp, exist_ok=True)
    test_correction()
    test_oracle()
    test_irls()
    test_age_vs_displacement()
    test_alpha_bins()
    test_run_smoke()
    print("SELFTEST gateb_secondary", "FAILED: " + ", ".join(FAILS) if FAILS else "ALL PASSED")
    return 1 if FAILS else 0


if __name__ == "__main__":
    os.environ.setdefault("P11_LOCAL_TEST", "1")
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "."))
