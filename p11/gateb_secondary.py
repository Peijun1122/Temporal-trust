"""Gate B secondary analyses (plan E09 secondary and E07.9; preregistration section 7, "Secondary analyses of the
per-output rule"). Nothing here changes the PE4 result.

  C and S + C    box translation correction: the frame-used box centre moves forward by lambda0 * d_hat, with d_hat of
                 the anchor's linked withheld detection at this age and lambda0 cross-fitted from shift rows
                 (ep_pe6.lambda0, rounded to 0.01 so that deletions which leave it unchanged reuse their outputs);
                 unlinked anchors are not corrected. C keeps the frame-used class; S + C is per_output in which box
                 source f means the corrected box. Predicted to win when the RMS error of the displacement estimate
                 lies below the localization threshold; the outcome shapes only the Methods and Discussion text.
  gain per bin   per_output minus always_frame AP75 on the ground truth of each rho_hat bin, PE6 thresholds beside
                 the bins (predicted positive between rho*_loc and rho*_cls and zero outside).
  oracle         every anchor matched to ground truth (IoU >= 0.5 in either pass) takes the class from the pass with
                 the higher true-class probability and the box from the pass with the smaller centre error; the other
                 anchors keep always-frame. Upper bound only.
  learned        logistic selectors (numpy IRLS, L2 penalty 1e-3 on the slopes) fitted on the training folds' lag rows
                 with withheld columns: box target par_wh^2 < par^2, class target ce_wh < ce; features [1, log rho_hat,
                 log s_hat, k, unlinked] with [1, 0, log s_hat, k, 1] for unlinked rows; applied per anchor through
                 its linked detection; threshold 0.5 (YOLOX objectness follows the box).
  alpha*         box = alpha* box_f + (1 - alpha*) box_w (centres linear, sizes in log space as in the shared policy),
                 alpha* of the bin of the noise-floor-corrected rho_hat from ep_pe6.alpha_star on the training folds;
                 class and objectness from the frame-used pass; unlinked anchors keep the frame-used box.
  age-only       per_output fitted on age bins only (gateb.age_only). Preregistered reading: an age-only rule within 1.0
                 fast-stratum AP75 point of the oracle counts against the displacement claim, and a displacement rule
                 within 1.0 point of the learned selector supports it; neither changes the claim table.

Every difference is in points with a refit jackknife interval (gateb.jackknife_effects: PE4 folds, PE4 pooling of
cells, refit in every deletion).

numpy only, Python 3.8 compatible.
"""
import numpy as np

from . import analysis as _A
from . import gateb, motion
from .candidates import iou_xyxy
from .schema import ARMS

L2 = 1e-3
WITHIN_POINTS = 1.0
LAMBDA0_ROUND = 0.01
VARIANTS = ("per_output", "always_frame", "age_only", "oracle", "learned", "C", "S+C", "alpha")


def _ep_pe6():
    try:
        from . import ep_pe6
    except ImportError:
        return None
    return ep_pe6


# --------------------------------------------------------------------------------------------- learned selector
def irls(X, y, l2=L2, max_iter=100, tol=1e-10):
    """Logistic regression by iteratively reweighted least squares: maximizes the log likelihood minus l2/2 times the
    squared slopes (the first column, the intercept, is not penalized). Returns the coefficients."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    n, p = X.shape
    beta = np.zeros(p)
    pen = np.full(p, float(l2))
    pen[0] = 0.0
    for _ in range(int(max_iter)):
        mu = 1.0 / (1.0 + np.exp(-np.clip(X @ beta, -30.0, 30.0)))
        W = mu * (1.0 - mu)
        g = X.T @ (y - mu) - pen * beta
        H = (X * W[:, None]).T @ X + np.diag(pen) + 1e-12 * np.eye(p)
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, g, rcond=None)[0]
        beta = beta + step
        if float(np.max(np.abs(step))) < tol:
            break
    return beta


def features(rho_hat, s_hat, k):
    """Selector features [1, log rho_hat, log s_hat, k, unlinked]; unlinked rows (rho_hat not finite) take 0 for
    log rho_hat. rho_hat and s_hat are floored at 1e-3 before the log."""
    rh = np.asarray(rho_hat, dtype=np.float64).reshape(-1)
    s = np.asarray(s_hat, dtype=np.float64).reshape(-1)
    k = np.broadcast_to(np.asarray(k, dtype=np.float64).reshape(-1), rh.shape)
    linked = np.isfinite(rh)
    lr = np.where(linked, np.log(np.maximum(np.where(linked, rh, 1.0), 1e-3)), 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        ls = np.log(np.maximum(s, 1e-3))
    return np.stack([np.ones_like(rh), lr, ls, k, (~linked).astype(np.float64)], 1)


def _sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def selector_rows(imgs, tab):
    """Training rows of the learned selector per recording: {rec: (X, y_box, y_cls)}. Lag rows of the measured table
    with finite par, par_wh, ce and ce_wh, joined on (rec, t_idx, obj, k) with the features of the image's ground
    truth (its candidate's rho_hat and s_hat); rows without s_hat are left out."""
    if tab is None or not len(tab.get("k", [])):
        return {}
    lag = np.asarray(tab["arm"]) == ARMS["lag"]
    ok = lag & np.isfinite(tab["par"]) & np.isfinite(tab["par_wh"]) & np.isfinite(tab["ce"]) & \
        np.isfinite(tab["ce_wh"])
    tgt = {}
    for i in np.nonzero(ok)[0]:
        key = (str(tab["rec"][i]), int(tab["t_idx"][i]), int(tab["obj"][i]), int(tab["k"][i]))
        tgt[key] = (float(tab["par_wh"][i] ** 2 < tab["par"][i] ** 2), float(tab["ce_wh"][i] < tab["ce"][i]))
    rows = {}
    for im in imgs:
        k = int(im["k"])
        if k < 1:
            continue
        for j in range(len(im["gt_row"])):
            t = tgt.get((im["rec"], int(im["t_idx"]), int(im["gt_row"][j]), k))
            if t is None or not np.isfinite(im["gt_s_hat"][j]):
                continue
            rows.setdefault(im["rec"], []).append((im["gt_rho_hat"][j], im["gt_s_hat"][j], k, t[0], t[1]))
    out = {}
    for r, lst in rows.items():
        a = np.asarray(lst, dtype=np.float64)
        out[r] = (features(a[:, 0], a[:, 1], a[:, 2]), a[:, 3], a[:, 4])
    return out


def learned_variant(rows_by_cell, l2=L2, min_rows=10):
    """Variant of the learned selector; rows_by_cell: {cell: selector_rows(...)}. Without enough training rows the
    model is None and every anchor keeps always-frame."""

    def fit_fn(cell, imgs, train):
        R = rows_by_cell.get(cell) or {}
        parts = [R[r] for r in train if r in R]
        if not parts:
            return None
        X = np.concatenate([p[0] for p in parts], 0)
        if len(X) < min_rows:
            return None
        yb = np.concatenate([p[1] for p in parts])
        yc = np.concatenate([p[2] for p in parts])
        return {"box": irls(X, yb, l2), "cls": irls(X, yc, l2)}

    def actions_fn(img, model):
        A = len(img["anc_bin"])
        if model is None or A == 0:
            return 1.0, 1.0, 1.0, None, None
        F = features(img["anc_rho_hat"], img["anc_s_hat"], np.full(A, float(img["k"])))
        wb = np.where(_sig(F @ model["box"]) >= 0.5, 0.0, 1.0).astype(np.float32)
        wc = np.where(_sig(F @ model["cls"]) >= 0.5, 0.0, 1.0).astype(np.float32)
        return wc, wb, wb, None, None

    return {"fit": fit_fn, "actions": actions_fn, "key": gateb.model_key}


# --------------------------------------------------------------------------------------------- oracle
def _xyxy(b):
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    return np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1)


def oracle_actions(img):
    """Per-anchor weights of the per-output oracle (1 frame-used, 0 frame-withheld); YOLOX objectness follows the
    box. Ties keep the frame-used pass."""
    A = len(img["anc_bin"])
    wc = np.ones(A, dtype=np.float32)
    wb = np.ones(A, dtype=np.float32)
    gt = np.asarray(img["gt_box"], dtype=np.float64).reshape(-1, 4)
    if A == 0 or not len(gt):
        return wc, wb, wb
    bf, bw = _xyxy(img["box_f"]), _xyxy(img["box_w"])
    i_f, i_w = iou_xyxy(bf, gt), iou_xyxy(bw, gt)
    best_f, best_w = i_f.max(1), i_w.max(1)
    g = np.where(best_w > best_f, i_w.argmax(1), i_f.argmax(1))
    m = np.maximum(best_f, best_w) >= 0.5
    c = np.asarray(img["gt_cls"]).astype(np.int64)[g]
    C = np.asarray(img["cls_f"]).shape[1]
    c = np.clip(c, 0, C - 1)
    ar = np.arange(A)
    pf = np.asarray(img["cls_f"], dtype=np.float64)[ar, c]
    pw = np.asarray(img["cls_w"], dtype=np.float64)[ar, c]
    cg = np.stack([(gt[g, 0] + gt[g, 2]) / 2, (gt[g, 1] + gt[g, 3]) / 2], 1)
    ef = np.hypot(*(np.asarray(img["box_f"], dtype=np.float64)[:, :2] - cg).T)
    ew = np.hypot(*(np.asarray(img["box_w"], dtype=np.float64)[:, :2] - cg).T)
    wc[m & (pw > pf)] = 0.0
    wb[m & (ew < ef)] = 0.0
    return wc, wb, wb


def oracle_variant():
    memo = {}

    def actions_fn(img, model):
        key = (img["build"], img["uid"])
        a = memo.get(key)
        if a is None:
            a = oracle_actions(img)
            memo[key] = a
        return a[0], a[1], a[2], None, None

    return {"fit": lambda cell, imgs, train: None, "actions": actions_fn, "key": gateb.model_key}


# --------------------------------------------------------------------------------------------- age-only
def age_variant(ks=None):
    """per_output fitted on age bins only; every anchor of an image takes the value of its age bin."""
    sets = {}

    def fit_fn(cell, imgs, train):
        key = (imgs.build, cell, len(imgs))
        a = sets.get(key)
        if a is None:
            a = gateb.age_only(imgs)
            sets[key] = a
        params = gateb.fit(a, train, "per_output", a.rule, a.n_bins, ks if ks is not None else a.ks)
        return {"n_rho": int(a.n_rho), "params": params}

    def actions_fn(img, model):
        k = int(img["k"])
        v = model["params"].get(model["n_rho"] + k - 1, ("f", "f")) if k >= 1 else ("f", "f")
        wc, wo, wb = gateb.value_action("per_output", v)
        return wc, wo, wb, None, None

    return {"fit": fit_fn, "actions": actions_fn, "key": gateb.model_key}


# --------------------------------------------------------------------------------------------- correction and alpha*
def corrected_box(img, lam):
    """Frame-used boxes with centres moved forward by lam * d_hat (anchors with a finite d_hat at this age)."""
    b = np.array(img["box_f"], dtype=np.float32).reshape(-1, 4)
    dx = np.asarray(img["anc_dx"], dtype=np.float64)
    dy = np.asarray(img["anc_dy"], dtype=np.float64)
    ok = np.isfinite(dx) & np.isfinite(dy)
    b[ok, 0] = (b[ok, 0] + lam * dx[ok]).astype(np.float32)
    b[ok, 1] = (b[ok, 1] + lam * dy[ok]).astype(np.float32)
    return b


def _round(x, step):
    if x is None or not np.isfinite(float(x)):
        return None
    return float(np.round(float(x) / step) * step)


def correction_variant(lambda0_fn, round_to=LAMBDA0_ROUND):
    """Policy C: always-frame class and objectness with the corrected frame-used box. lambda0_fn(cell, train) ->
    float or None (None: the variant keeps always-frame)."""

    def fit_fn(cell, imgs, train):
        return _round(lambda0_fn(cell, train), round_to)

    def actions_fn(img, lam):
        if lam is None:
            return 1.0, 1.0, 1.0, None, None
        return 1.0, 1.0, 1.0, corrected_box(img, lam), ("corr", lam)

    return {"fit": fit_fn, "actions": actions_fn, "key": gateb.model_key}


def sc_variant(lambda0_fn, ks=None, round_to=LAMBDA0_ROUND):
    """Policy S + C: per_output fitted on images whose frame-used box is the corrected box."""
    sets = {}

    def corrected_set(imgs, lam):
        key = (imgs.build, imgs.cell, len(imgs), lam)
        cs = sets.get(key)
        if cs is None:
            cs = gateb.ImageSet([dict(im, box_f=corrected_box(im, lam)) for im in imgs], **imgs.settings())
            sets[key] = cs
        return cs

    def fit_fn(cell, imgs, train):
        lam = _round(lambda0_fn(cell, train), round_to)
        if lam is None:
            return None
        cs = corrected_set(imgs, lam)
        return {"lam": lam, "params": gateb.fit(cs, train, "per_output", cs.rule, cs.n_bins,
                                                ks if ks is not None else cs.ks)}

    def actions_fn(img, model):
        if model is None:
            return 1.0, 1.0, 1.0, None, None
        wc, wo, wb = gateb.anchor_actions(img, "per_output", model["params"])
        return wc, wo, wb, corrected_box(img, model["lam"]), ("corr", model["lam"])

    return {"fit": fit_fn, "actions": actions_fn, "key": gateb.model_key}


def alpha_bins(res, edges):
    """(alpha per bin, full bin edges) from an ep_pe6.alpha_star result: {"alpha_star" | "alpha": [...], "edges"
    | "bin_edges": [...]} or a plain list. len(alpha) == len(edges) - 1 reads bins [e_i, e_i+1);
    len(alpha) == len(edges) + 1 adds open bins below and above; len(alpha) == len(edges) leaves the last bin open."""
    a, e = None, edges
    if isinstance(res, dict):
        a = res.get("alpha_star", res.get("alpha"))
        e = res.get("edges", res.get("bin_edges", edges))
        if a is None and isinstance(res.get("bins"), (list, tuple)):
            a = [b.get("alpha_star", b.get("alpha")) if isinstance(b, dict) else b for b in res["bins"]]
    elif isinstance(res, (list, tuple, np.ndarray)):
        a = res
    if a is None:
        raise ValueError("alpha_bins: no alpha values in the alpha_star result")
    a = np.asarray([np.nan if v is None else float(v) for v in np.asarray(a, dtype=object).reshape(-1)])
    e = [float(x) for x in e]
    if len(a) == len(e) - 1:
        full = e
    elif len(a) == len(e) + 1:
        full = [-np.inf] + e + [np.inf]
    elif len(a) == len(e):
        full = e + [np.inf]
    else:
        raise ValueError("alpha_bins: {} alpha values for {} edges".format(len(a), len(e)))
    return np.clip(a, 0.0, 1.0), np.asarray(full, dtype=np.float64)


def alpha_actions(img, model):
    """Box weight of the frame-used pass per anchor: alpha* of the bin of the corrected rho_hat; 1 for unlinked
    anchors and below the first bin; the last bin's alpha* above the last edge."""
    A = len(img["anc_bin"])
    if model is None or A == 0:
        return np.ones(A, dtype=np.float32)
    rc = motion.corrected_rho(img["anc_rho_hat"], img["anc_s_hat"], model["floor"], model["size_edges"])
    a, full = model["alpha"], model["edges"]
    b = np.searchsorted(full, rc, side="right") - 1
    w = np.ones(A, dtype=np.float64)
    ok = np.isfinite(rc) & (b >= 0)
    bb = np.clip(b, 0, len(a) - 1)
    val = a[bb]
    w = np.where(ok & np.isfinite(val), val, w)
    return w.astype(np.float32)


def alpha_variant(alpha_fn):
    """alpha_fn(cell, train) -> {"alpha", "edges", "floor", "size_edges"} or None (always-frame)."""

    def actions_fn(img, model):
        return 1.0, 1.0, alpha_actions(img, model), None, None

    return {"fit": lambda cell, imgs, train: alpha_fn(cell, train), "actions": actions_fn, "key": gateb.model_key}


# --------------------------------------------------------------------------------------------- tables from images
def gt_tables(imgs):
    """Candidate-like and geometry-like tables of the images' ground truth (ages >= 1), for motion.noise_floor and
    motion.diagnostics."""
    cols = {c: [] for c in ("rec", "t_idx", "obj", "k", "linked", "rho_hat", "s_hat", "dx_hat", "dy_hat", "rho", "s",
                            "speed", "dx", "dy", "has_disp")}
    for im in imgs:
        k = int(im["k"])
        if k < 1:
            continue
        G = len(im["gt_row"])
        cols["rec"] += [im["rec"]] * G
        cols["t_idx"] += [int(im["t_idx"])] * G
        cols["obj"] += [int(x) for x in im["gt_row"]]
        cols["k"] += [k] * G
        cols["linked"] += [bool(x) for x in im["gt_linked"]]
        cols["rho_hat"] += [float(x) for x in im["gt_rho_hat"]]
        cols["s_hat"] += [float(x) for x in im["gt_s_hat"]]
        cols["dx_hat"] += [float(x) for x in im["gt_dhat"][:, 0]]
        cols["dy_hat"] += [float(x) for x in im["gt_dhat"][:, 1]]
        cols["rho"] += [float(x) for x in im["gt_rho"]]
        cols["s"] += [float(x) for x in im["gt_s"]]
        cols["speed"] += [float(x) for x in im["gt_speed"]]
        cols["dx"] += [float(x) for x in im["gt_dlab"][:, 0]]
        cols["dy"] += [float(x) for x in im["gt_dlab"][:, 1]]
        cols["has_disp"] += [bool(np.isfinite(x)) for x in im["gt_rho"]]
    arr = {c: np.asarray(v) for c, v in cols.items()}
    arr["rec"] = arr["rec"].astype(str)
    cand = {c: arr[c] for c in ("rec", "t_idx", "obj", "k", "linked", "rho_hat", "s_hat", "dx_hat", "dy_hat")}
    geo = {c: arr[c] for c in ("rec", "t_idx", "k", "rho", "s", "speed", "dx", "dy", "has_disp")}
    geo["row"] = arr["obj"]
    geo["d"] = np.hypot(arr["dx"].astype(float), arr["dy"].astype(float)) if len(arr["dx"]) else np.zeros(0)
    return cand, geo


# --------------------------------------------------------------------------------------------- sources and PE6
def _has_rows(ctx, cell, need):
    if not cell or "tab" not in ctx:
        return False
    try:
        tab = ctx["tab"][cell]
    except KeyError:
        return False
    if tab is None or not len(tab.get("k", [])):
        return False
    if need == "shift":
        return bool((np.asarray(tab["arm"]) == ARMS["shift"]).any())
    return bool(np.isfinite(np.asarray(tab.get("par_ew", [np.nan]), dtype=np.float64)).any())


def source_cell(ctx, det, cells, spec, need):
    """Cell whose rows give lambda0 (need "shift") or alpha* (need "events_withheld") for a detector: the cell named
    in spec["lambda0_cells"] or spec["alpha_cells"], else the first of the detector's cells with such rows, else the
    cells of spec["source_fallback"][det] (default faod: faod_pku_ts, the released weights of the FAOD fine-tune)."""
    key = "lambda0_cells" if need == "shift" else "alpha_cells"
    named = (spec.get(key) or {}).get(det)
    fb = (spec.get("source_fallback") or {"faod": ["faod_pku_ts"]}).get(det, [])
    for c in ([named] if named else []) + list(cells) + list(fb):
        if _has_rows(ctx, c, need):
            return c
    return None


def lambda0_fit(ctx, cell, train, reg):
    """lambda0 from the shift rows of the training recordings (ep_pe6.lambda0); None without ep_pe6 or rows."""
    pe6 = _ep_pe6()
    if pe6 is None or cell is None:
        return None
    try:
        v = pe6.lambda0(ctx["tab"][cell], list(train), max_rel_shift=float(reg.get("pe6_lambda0_max_shift", 0.2)))
    except KeyError:
        return None
    return float(v) if v is not None and np.isfinite(float(v)) else None


class _RecMap(dict):
    """{rec: lambda0}, also callable as rec -> lambda0."""

    def __call__(self, rec):
        return self[rec]


def alpha_fit(ctx, cell_a, cell_l, train, reg, ds, gt_cand, gt_geo):
    """alpha* per PE6 bin on the training recordings (ep_pe6.alpha_star with the training lambda0) and the rho_hat
    noise floor of the training recordings (motion.noise_floor). None without ep_pe6 or rows."""
    pe6 = _ep_pe6()
    if pe6 is None or cell_a is None:
        return None
    lam = lambda0_fit(ctx, cell_l, train, reg)
    if lam is None:
        return None
    tab = ctx["tab"][cell_a]
    sub = _A.select(tab, np.isin(np.asarray(tab["rec"]).astype(str), list(train)))
    edges = list((reg.get("pe6_bin_edges") or {}).get(ds) or [])
    res = pe6.alpha_star(sub, edges, _RecMap((r, lam) for r in train))
    a, full = alpha_bins(res, edges)
    rh = dict(reg.get("rho_hat") or {})
    se = list((rh.get("size_bin_edges") or {}).get(ds) or [])
    floor = motion.noise_floor(gt_cand, gt_geo, se, train, rho_max=float(rh.get("noise_floor_rho", 0.05)))
    return {"alpha": a, "edges": full, "floor": floor, "size_edges": se, "lambda0": lam}


def pe6_thresholds(ctx, det):
    """PE6 thresholds of a detector from ctx["results"]["PE6"] (observed threshold and the lower limit used by
    "most objects"), for display beside the bins; {} when PE6 has not run."""
    res = ctx["results"]["PE6"] if ("results" in ctx and "PE6" in ctx["results"]) else None
    if not isinstance(res, dict):
        return {}
    out = {}
    d = (res.get("detectors") or {}).get(det) or {}
    detail = d.get("detail") or {}
    for key in ("rho_star_obs", "rho_star_pred", "thresholds"):
        if key in detail:
            out[key] = detail[key]
    rl = (res.get("secondary") or {}).get("rho_loc_lower") or {}
    if isinstance(rl, dict) and det in rl:
        out["rho_loc_lower"] = rl[det]
    return out


def _scalar(v):
    if isinstance(v, dict):
        for key in ("est", "value", "obs", "rho_star_obs", "lo"):
            if key in v:
                return _scalar(v[key])
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if np.isfinite(f) else None


# --------------------------------------------------------------------------------------------- run
def _terms(n_bins, have):
    t = {}
    if "age_only" in have:
        t["disp_minus_age"] = [(1.0, "per_output", "fast", "AP75"), (-1.0, "age_only", "fast", "AP75")]
    if "oracle" in have and "age_only" in have:
        t["oracle_minus_age"] = [(1.0, "oracle", "fast", "AP75"), (-1.0, "age_only", "fast", "AP75")]
    if "oracle" in have:
        t["oracle_minus_disp"] = [(1.0, "oracle", "fast", "AP75"), (-1.0, "per_output", "fast", "AP75")]
    if "learned" in have:
        t["learned_minus_disp"] = [(1.0, "learned", "fast", "AP75"), (-1.0, "per_output", "fast", "AP75")]
    for v in ("C", "S+C", "alpha"):
        if v in have:
            t["{}_minus_disp_fast".format(v)] = [(1.0, v, "fast", "AP75"), (-1.0, "per_output", "fast", "AP75")]
            t["{}_minus_disp_overall".format(v)] = [(1.0, v, "overall", "mAP"), (-1.0, "per_output", "overall", "mAP")]
    if "C" in have:
        t["C_minus_always_fast"] = [(1.0, "C", "fast", "AP75"), (-1.0, "always_frame", "fast", "AP75")]
    for b in range(n_bins):
        t["gain_bin{}".format(b)] = [(1.0, "per_output", "bin{}".format(b), "AP75"),
                                     (-1.0, "always_frame", "bin{}".format(b), "AP75")]
    return t


def _brief(jk):
    keys = ("est", "lo", "hi", "se", "df", "level", "n_ok", "status", "why")
    return {k: jk[k] for k in keys if k in jk}


def run(ctx, spec):
    """Secondary gate B analyses per detector (the PE4 detectors and pooling); returns a contract 9.3 style dict
    with status "ok" or "not_run". Parts of spec["parts"] (default all of VARIANTS) can be left out."""
    reg = ctx["reg"]
    ks = gateb.spec_ks(spec, (1, 2, 3, 4))
    level = float(spec.get("level", 0.95))
    parts = set(spec.get("parts") or VARIANTS)
    notes = []
    if _ep_pe6() is None:
        notes.append("p11.ep_pe6 is not available: C, S + C and alpha* are not run")
    out = {}
    for det, dspec in (spec.get("detectors") or {}).items():
        cells, cnotes = gateb.usable_cells(ctx, list(dspec.get("cells") or []), dspec.get("pool"))
        images = {}
        for c in cells:
            im = gateb.cell_images(ctx, c, ks)
            if len(im):
                images[c] = im
        if not images:
            out[det] = {"status": "missing", "notes": cnotes}
            continue
        first = next(iter(images))
        ds = images[first].dataset
        n_bins = images[first].n_bins
        variants = {"per_output": gateb.policy_variant("per_output", ks=ks),
                    "always_frame": gateb.policy_variant("always_frame")}
        dnotes = list(cnotes)
        if "age_only" in parts:
            variants["age_only"] = age_variant(ks)
        if "oracle" in parts:
            variants["oracle"] = oracle_variant()
        if "learned" in parts:
            rows = {}
            for c in images:
                tab = None
                if "tab" in ctx:
                    try:
                        tab = ctx["tab"][c]
                    except KeyError:
                        tab = None
                rows[c] = selector_rows(images[c], tab)
            if any(rows.values()):
                variants["learned"] = learned_variant(rows)
            else:
                dnotes.append("learned selector: no lag rows with withheld columns")
        gtc = {c: gt_tables(images[c]) for c in images}
        lam_src = source_cell(ctx, det, list(images), spec, "shift")
        alpha_src = source_cell(ctx, det, list(images), spec, "events_withheld")
        if _ep_pe6() is not None and lam_src is not None:
            lfn = (lambda cell, train, _s=lam_src: lambda0_fit(ctx, _s, train, reg))
            if "C" in parts:
                variants["C"] = correction_variant(lfn)
            if "S+C" in parts:
                variants["S+C"] = sc_variant(lfn, ks)
            if "alpha" in parts and alpha_src is not None:
                variants["alpha"] = alpha_variant(
                    lambda cell, train, _a=alpha_src, _l=lam_src, _g=gtc: alpha_fit(ctx, _a, _l, train, reg, ds,
                                                                                    _g[cell][0], _g[cell][1]))
            elif "alpha" in parts:
                dnotes.append("alpha*: no cell with events-withheld rows for this detector")
        elif lam_src is None:
            dnotes.append("C, S + C, alpha*: no cell with shift rows for this detector")
        terms = _terms(n_bins, set(variants))
        jk = gateb.jackknife_effects(images, variants, terms, level=level)
        eff = {name: _brief(v) for name, v in jk["stats"].items()}
        pe6 = pe6_thresholds(ctx, det)
        diag = {}
        for c in images:
            cand, geo = gtc[c]
            sp = geo["speed"][np.isfinite(geo["speed"])]
            sp_edges = [float(x) for x in np.quantile(sp, [0.25, 0.5, 0.75])] if len(sp) >= 4 else [0.1]
            se = list(((reg.get("rho_hat") or {}).get("size_bin_edges") or {}).get(ds) or [])
            diag[c] = motion.diagnostics(cand, geo, sp_edges, se)
        rms = [diag[c]["rms_rel_err"]["all"] for c in diag if np.isfinite(diag[c]["rms_rel_err"]["all"])]
        rms_v = float(np.mean(rms)) if rms else float("nan")
        thr = _scalar(pe6.get("rho_star_obs")) if pe6 else None
        if thr is None and pe6:
            thr = _scalar(pe6.get("rho_loc_lower"))
        rule = {}
        if "oracle_minus_age" in eff:
            e = eff["oracle_minus_age"].get("est", np.nan)
            rule["age_only_reaches_oracle"] = bool(np.isfinite(e) and e <= WITHIN_POINTS)
            rule["age_only_reading"] = ("age-only within {:.1f} point of the oracle: counts against the displacement "
                                        "claim".format(WITHIN_POINTS) if rule["age_only_reaches_oracle"] else
                                        "age-only more than {:.1f} point below the oracle".format(WITHIN_POINTS))
        if "learned_minus_disp" in eff:
            e = eff["learned_minus_disp"].get("est", np.nan)
            rule["displacement_reaches_learned"] = bool(np.isfinite(e) and e <= WITHIN_POINTS)
            rule["displacement_reading"] = (
                "displacement rule within {:.1f} point of the learned selector: supports the displacement claim".format(
                    WITHIN_POINTS) if rule["displacement_reaches_learned"] else
                "displacement rule more than {:.1f} point below the learned selector".format(WITHIN_POINTS))
        edges = [float(x) for x in images[first].edges]
        gain = {b: eff.get("gain_bin{}".format(b)) for b in range(n_bins)}
        bins = [{"bin": b, "lo_edge": edges[b] if b < len(edges) - 1 else None,
                 "hi_edge": edges[b + 1] if b < len(edges) - 1 else None,
                 "age": (b - (len(edges) - 1) + 1) if b >= len(edges) - 1 else None, "gain": gain[b]}
                for b in range(n_bins)]
        out[det] = {"status": "ok", "cells": list(images), "variants": sorted(variants), "effects": eff,
                    "gain_by_bin": bins, "pe6_thresholds": pe6, "rule": rule,
                    "correction": {"rms_rel_err": rms_v, "observed_threshold": thr,
                                   "rms_below_threshold": (bool(rms_v < thr) if (thr is not None and np.isfinite(rms_v))
                                                           else None),
                                   "lambda0_cell": lam_src, "alpha_cell": alpha_src},
                    "diagnostics": diag, "n_recordings": len(jk["recs"]), "notes": dnotes}
    status = "ok" if any(v.get("status") == "ok" for v in out.values()) else "not_run"
    return {"id": "SEC_B", "status": status, "detectors": out,
            "naming": {"method": "none", "alpha": None, "named": [], "p": {}}, "pass": False, "pass_all": False,
            "n_named": 0, "wording": {}, "secondary": {}, "notes": notes}
