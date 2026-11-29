"""Frame-trust law of the xcal follow-up (criteria block law_v1; xscripts/xlaw_run.py; exploratory analysis A,
2026-11-29).

Hypothesis: a detector trained on frames L intervals older than its labels treats the frame position as a cue whose
error includes the training displacement L r s (r = per-interval object displacement over the object size s). An
inverse-variance (least-squares) fuser of the frame cue and an event cue with noise sigma s then puts the weight
  lambda(r) = 1 / (1 + E[L^2] r^2 / sigma^2)                                               (M2, per object)
on the frame; M1 is the global version 1 / (1 + E[L^2] <r^2> / sigma^2). E[L^2] = sum_L p_L L^2 of the training
schedule (fixed age L: L^2; the registered mixture 0 with p 0.5, else 1-4: 3.75). sigma (dimensionless) is fitted.
The label-free trust it is compared with is the iv estimator of contract 3.3 at k = 1 on the fast rows,
lambda_hat = sum(-s_k D_A) / sum(D_A D_B), so the prediction weights each row as the estimator does:
  lambda_pred = sum_i w_i lambda(r_i) / sum_i w_i,  w_i = D_A,i D_B,i,  r_i = |vS| T / s_hat.
Per recording, row_hist accumulates over the fast iv rows at k = 1 the sums of w and of -s_k D_A in fine r bins
(R_EDGES, last bin open) and, per total-rho bin of the criteria, the iv sums (trust by displacement over size).
numpy only (and xcal), Python 3.8 compatible.
"""
import math

import numpy as np

from . import aprec as _ap
from . import timing as _tm
from . import tracks as _tr

SCHEMA = "xlaw.v1"
R_EDGES = np.linspace(0.0, 2.0, 401)
NAN = float("nan")


def el2(lags, probs):
    """E[L^2] of a training schedule."""
    return float(sum(float(p) * float(l) ** 2 for l, p in zip(lags, probs)))


def row_hist(sh, params, k=1):
    """Fast iv rows at lag k of one recording (label-free, as aprec.lam_sums_shard builds them): {'w', 'num', 'n'}
    per r bin (len(R_EDGES) bins, the last open) and {'bin_num', 'bin_den', 'bin_n'} per total-rho bin."""
    view = _ap.label_free_view(sh)
    det_box, det_score = _ap._det_arrays(view)
    P, seq, T, stride, lab_us = _ap._clock(view)
    S, V = _ap._track(P, seq, det_box, det_score, lab_us, T, stride, params)
    gate = params["partner_match"]
    j, _ = _tr.match_pass(P, seq, S, V["vS"], det_box, det_score, (_ap.LAG, k), k, T, gate,
                         gate["fallback_iou"]["lag"], params["partner_score_min"], params["dedupe_iou"])
    det_c = _tr.centres(det_box)
    ck = np.full((len(S["pos"]), 2), np.nan)
    ck[j >= 0] = det_c[j[j >= 0]]
    rows = _tm.lam_rows(S["c"], {k: ck}, V["vA"], V["vB"], V["vS"], S["s"], T, [k], params)[k]
    with np.errstate(all="ignore"):
        r = np.sqrt((np.asarray(V["vS"], dtype=np.float64) ** 2).sum(1)) * T / np.asarray(S["s"], dtype=np.float64)
    ok = rows["iv_ok"] & rows["fast"] & np.isfinite(r)
    w = rows["DA"][ok] * rows["DB"][ok]
    num = -rows["sk"][ok] * rows["DA"][ok]
    b = np.clip(np.searchsorted(R_EDGES, r[ok], side="right") - 1, 0, len(R_EDGES) - 1)
    nbins = len(R_EDGES)
    out = {"w": np.bincount(b, weights=w, minlength=nbins), "num": np.bincount(b, weights=num, minlength=nbins),
           "n": np.bincount(b, minlength=nbins).astype(np.float64)}
    nb = len(params["rho_bin_edges"])
    out["bin_num"], out["bin_den"], out["bin_n"] = np.zeros(nb), np.zeros(nb), np.zeros(nb)
    m = rows["iv_ok"] & rows["moving"]
    for bi in range(nb):
        s = m & (rows["bin"] == bi)
        out["bin_num"][bi] = float(-(rows["sk"][s] * rows["DA"][s]).sum())
        out["bin_den"][bi] = float((rows["DA"][s] * rows["DB"][s]).sum())
        out["bin_n"][bi] = float(s.sum())
    return out


def pool(hists):
    """Sum of row_hist results (recordings of one cell)."""
    keys = ("w", "num", "n", "bin_num", "bin_den", "bin_n")
    return dict((k, np.sum([np.asarray(h[k], dtype=np.float64) for h in hists], axis=0)) for k in keys)


def r_centres():
    c = 0.5 * (R_EDGES[:-1] + R_EDGES[1:])
    return np.append(c, R_EDGES[-1] + 0.5 * (R_EDGES[1] - R_EDGES[0]))


def observed(h):
    """lambda_hat (iv, k = 1, fast) of pooled sums; nan without a positive denominator."""
    den = float(np.sum(h["w"]))
    return float(np.sum(h["num"]) / den) if den > 0 else NAN


def predict(h, e2, sigma, model="M2"):
    """lambda_pred of pooled sums for a schedule with E[L^2] = e2 and noise sigma (module docstring)."""
    w, r = np.asarray(h["w"], dtype=np.float64), r_centres()
    W = float(w.sum())
    if not (W > 0) or not (sigma > 0):
        return NAN
    if model == "M1":
        return 1.0 / (1.0 + e2 * float((w * r ** 2).sum() / W) / sigma ** 2)
    return float((w / (1.0 + e2 * r ** 2 / sigma ** 2)).sum() / W)


def fit_sigma(cells, model="M2", grid=None):
    """sigma minimising sum over cells of (lambda_pred - lambda_hat)^2; cells = [(hist, e2, lambda_hat)]. Returns
    (sigma, rmse)."""
    grid = np.logspace(-2.5, 1.0, 701) if grid is None else grid
    best, bs = None, NAN
    for s in grid:
        err = [(predict(h, e2, s, model) - lo) ** 2 for h, e2, lo in cells if math.isfinite(lo)]
        if not err:
            continue
        v = float(np.mean(err))
        if best is None or v < best:
            best, bs = v, float(s)
    return bs, (math.sqrt(best) if best is not None else NAN)


def evaluate(pooled, schedules, fit_cells, groups):
    """Fit and predictions. pooled {cell: pooled hist}; schedules {cell: (lags, probs)}; fit_cells: cells the law is
    fitted on; groups {cell: group name} for the leave-one-group-out predictions. Returns a JSON-ready dict."""
    out = {"cells": {}, "models": {}}
    for model in ("M1", "M2"):
        fit = [(pooled[c], el2(*schedules[c]), observed(pooled[c])) for c in fit_cells if c in pooled]
        sigma, rmse = fit_sigma(fit, model)
        loso = {}
        for g in sorted(set(groups.get(c) for c in fit_cells if c in pooled)):
            train = [(pooled[c], el2(*schedules[c]), observed(pooled[c])) for c in fit_cells
                     if c in pooled and groups.get(c) != g]
            s_g, _ = fit_sigma(train, model)
            for c in fit_cells:
                if c in pooled and groups.get(c) == g:
                    loso[c] = predict(pooled[c], el2(*schedules[c]), s_g, model)
        obs = [observed(pooled[c]) for c in loso]
        pred = [loso[c] for c in loso]
        ss_res = float(sum((p - o) ** 2 for p, o in zip(pred, obs)))
        mo = float(np.mean(obs)) if obs else NAN
        ss_tot = float(sum((o - mo) ** 2 for o in obs))
        out["models"][model] = {"sigma": sigma, "fit_rmse": rmse, "loso_rmse": math.sqrt(ss_res / len(obs)) if obs
                                else NAN, "loso_r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else NAN, "loso": loso}
    s2 = out["models"]["M2"]["sigma"]
    for c, h in sorted(pooled.items()):
        e2 = el2(*schedules[c]) if c in schedules else NAN
        bins = [float(n / d) if d > 0 else NAN for n, d in zip(h["bin_num"], h["bin_den"])]
        out["cells"][c] = {"e_l2": e2, "lambda_hat": observed(h), "rows": float(np.sum(h["n"])),
                           "pred_M1": (predict(h, e2, out["models"]["M1"]["sigma"], "M1") if math.isfinite(e2)
                                       else NAN),
                           "pred_M2": predict(h, e2, s2, "M2") if math.isfinite(e2) else NAN,
                           "pred_M2_loso": out["models"]["M2"]["loso"].get(c), "fit": c in fit_cells,
                           "lambda_by_rho_bin": bins, "rows_by_rho_bin": [float(x) for x in h["bin_n"]],
                           "mean_r_weighted": float((h["w"] * r_centres()).sum() / h["w"].sum())
                           if float(h["w"].sum()) > 0 else NAN}
    return out
