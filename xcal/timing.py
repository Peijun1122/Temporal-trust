"""Per-recording timing statistics and per-cell estimates of the xcal pilot: label-free frame trust lambda_hat, the
label-referenced frame trust lambda_lab_det and sync lag sync_lag_det_ms of the detection boxes (G1 and G3 statistics
of criteria version 2), the version-1 readout reference (lambda_lab, inherited latency, sync_lag_ms), event-referenced
internal delay mu_hat, the cross-fitted box correction, the timing card and the stride-2 emulation (xcal contract
2026-11-27, version 3, sections 3.3-3.9 and 4; WP-A).

Library module, no I/O beyond reading one shard in ``worker``; xscripts/xcal_run.py drives it:

    params = timing.make_params(criteria, dataset)                       # criteria = parsed config/xcal_criteria.yaml
    res = timing.worker({"path": shard_npz, "cell": cell, "params": params})   # one recording; never raises
    entry = timing.summarize_cell(cell, results_of_the_cell, timing.cell_config(cell, criteria, dataset, host))

Per recording (``worker`` / ``analyze_shard``, contract section 4) the sufficient statistics are returned, so the
parent computes every interval and the 2-fold cross-fit cheaply:
  lam_sums[key] = [num_iv, den_iv, n_iv, num_sym, den_sym, n_sym] for key k<k>|fast, k<k>|moving, k<k>|bin<b>
  lam_sums_emul2  the same on the even decision positions with the stride-2 gate (section 3.9; stride-1 shards only)
  label_det_sums  k<k>|fast [num_iv_sub, den_iv_sub, num_lab, den_lab, n] on the rows of lam_sums k<k>|fast whose
                  sync detection is label-associated to a label with geometry at k (contract 3.4 B), and sync_lag
                  [sum_ms, n] of the label-associated sync detections (contract 3.4 C)
  label_sums      version-1 readout reference from p11.analysis.measure rows: k<k>|fast and k<k>|fast_or_small
                  [num, den, n]; lat|k<k>|fast and sync_lag [sum, n]
  delay_sums      None without the withheld pass, else {m_free: {age: [sum_px, n]}, L_w: [sum_px, n]}
  eval_rows       label-associated evaluation rows (section 3.6) of the objects that are in the population (label
                  fast_or_small and moving) at some age 0..K, every age whose partner exists (geometry nan and strata
                  false where the label geometry of that age is missing), columns EVAL_COLUMNS (contract columns plus
                  obj, the label row at t_idx, which joins the ages of one object for the reference age)
  diag            counts (n_pairs_k<k> and n_wh_pairs: all partners; n_fallback_pairs (all passes),
                  n_fallback_pairs_k<k>, n_fallback_wh_pairs: partners found by the IoU fallback of sync detections
                  without vS; n_ambiguous (all passes), n_ambiguous_k<k>, n_ambiguous_wh: sync detections with vS and
                  admissible candidates left without partner by the ambiguity margin of the motion gate; n_panel:
                  balanced-panel rows of mu_hat; label association: n_label_matched = n_label_gate (motion gate) +
                  n_label_fallback (IoU fallback of labels without motion), n_label_ambiguous (labels with motion left
                  without detection by the margin))
Every num already carries the minus sign of its estimator, so each ratio is num / den.

Definitions and signs (section 3). T = meta frame_interval_us / 1000 (ms); centres c in evaluation-grid px; speeds
v in px/ms; u_hat = vS / |vS|; rho_hat_int = |vS| T / s_hat with s_hat = sqrt(w h) of the sync detection.
  partners c_k (lag-k pass, persistent shards: stream k) and c_w (pass (withheld, 0)): contract 3.2 version 2, the
  motion gate of xcal/tracks.py match_pass (criteria partner_score_min, partner_match; kmax = k for the lag-k pass, K
  for the withheld pass; ambiguous gate matches, cost differences below ambiguity_margin, get no partner); sync
  detections without vS use the IoU fallback (fallback_iou lag / withheld)
  s_k = (c_k - c_0) . u_hat (px, negative = lag-k box behind along the motion); D_A,B,S = k T (vA,B,S . u_hat)
  moving: k rho_hat_int >= moving_rho_total; fast: rho_hat_int >= fast_rho_int and moving; bin b of k rho_hat_int on
  rho_bin_edges ([0.10, 0.13) = 0, ..., [0.36, inf) = 4); rows below the first edge never enter a fit
  lambda_hat (iv) = -sum s_k D_A / sum D_A D_B; (sym) = -sum s_k D_S / sum D_S^2; > 0 = box toward the old position
  label association (contract 3.6, version 3): xcal/tracks.py associate_labels with criteria label.association
  (motion gate around the label direction at k = 1, two-sided along-track window, ambiguity margin; labels without
  motion: greedy IoU >= fallback_iou on the detections the gate left)
  lambda_hat_sub, lambda_lab_det (contract 3.4 B) on the rows of lam_sums k<k>|fast whose sync detection is
  label-associated to label i with geometry at (t, row_i, k), d_k > EPS: lambda_hat_sub = -sum s_k D_A / sum D_A D_B
  (s_k, D_A, D_B as for lambda_hat), lambda_lab_det = -sum s_lab d_k / sum d_k^2 with s_lab = (c_k - c_0) . u_k,
  u_k = label direction over k intervals, d_k = label displacement over k intervals (px)
  sync_lag_det_ms (contract 3.4 C) = mean -((c_0 - c_lab) . u_1) / max(speed_1, 1e-9) over label-associated sync
  detections whose label has k = 1 geometry (d > EPS), label strata fast_or_small and moving at k = 1; lead_det =
  -sync_lag_det_ms (positive = the synchronous box runs ahead of the label)
  version-1 readout reference (the probes' prediction-blind readout at the cell or anchor of the current label,
  truncated at large displacement): lambda_lab = -sum (par - par_sync) d / sum d^2 on p11.analysis.measure lag rows
  (label strata fast: rho / k >= fast_rho_per_interval, small: s < small_size_px, both with moving: rho >= min_rho),
  as report._slope_jk; inherited latency (ms) = mean -(par - par_sync) / max(speed, 1e-9), k, label fast stratum;
  sync_lag_ms = mean -par_sync / max(speed, 1e-9) on k = 1 rows, fast_or_small and moving
  internal delay: balanced panel of label-free fast (k = 1) detections with a withheld partner (pass (withheld, 0),
  stream 0 on persistent shards) and a lag partner at every probed k; m_free(k) = mean -(c_k - c_w) . u_hat (c_0 at
  k = 0); L_w = mean -(c_w - c_lab) . u_lab over label-associated detections, label fast and moving at k = 1;
  m(k) = m_free(k) + L_w; kstar = zero crossing (first segment with m(a) <= 0 < m(b); m(0) > 0: first segment;
  all <= 0: last segment; slope <= 0 or not finite: insufficient); mu_hat_ms = kstar T
  correction: Lam[k][b] = num_iv / den_iv of k<k>|bin<b> on the training recordings (n_iv < min_bin_rows or den <= 0:
  pooled k<k>|moving, unusable: 0), clipped to lambda_clip, Lam[0] = 0; F(k, b) = Lam[k][b] k, linear between the
  neighbouring integer ages for a fractional age; with the causal speed vA: b_k = bin of k |vA| T / s_hat,
  b_m = bin of mu |vA| T / s_hat (a value below the first edge uses bin 0: its correction scales with |vA| and is
  small), c_hat_k = c_k + (F(k, b_k) - F(mu, b_m)) T vA; rows without vA stay uncorrected. Reference age mu (c_mu;
  fractional mu: linear interpolation of the neighbouring ages). S(k) = sum -(c_k - c_mu) . u_lab / speed_lab (ms),
  R = 1 - sum_k |S_after(k)| / sum_k |S_before(k)|, RMS = sqrt(mean ((c_k - c_lab) . u_lab)^2) (px),
  rms_reduction = 1 - RMS_after / RMS_before, over ages A = {0..K} minus {mu} (all ages for fractional mu), label
  population fast_or_small and moving at the row's own age (age 0 uses the k = 1 geometry), reference present.
  Cross-fit: p11.crossfit.crossfit_jackknife(n_folds, seed from the criteria), refit in every deletion.
Intervals: recording-level delete-one jackknife-t (p11.stats) at the criteria level; a recording enters a ratio or
mean only when it has at least one row of that key. IV = {est, lo, hi, se, df, level, R, n_ok, status[, why], n}.
numpy only (and p11), Python 3.8 compatible.
"""
import math
import traceback

import numpy as np

from p11 import analysis as _A
from p11 import crossfit as _cf
from p11 import schema as _schema
from p11 import stats as _S

from . import tracks as _tr

EPS = 1e-9
NAN = float("nan")
SYNC, LAG, WH, EW = (_schema.ARMS[a] for a in ("sync", "lag", "withheld", "events_withheld"))
LAB_KEYS = ("lab_us", "lab_t_idx", "lab_row", "lab_box", "lab_cls", "lab_track", "lab_track_probe", "lab_frame_us",
            "lab_frame_idx", "lab_eval", "lab_decision")
DET_KEYS = ("det_t_idx", "det_box", "det_score", "det_cls", "det_arm", "det_k", "det_frames")
ROW_KEYS = tuple(_schema.ROW_FIELDS) + tuple(_schema.OPTIONAL_ROW_FIELDS) + ("cls_scores",)
LOAD_KEYS = ROW_KEYS + LAB_KEYS + DET_KEYS
EVAL_INT = ("t_idx", "obj", "k")
EVAL_FLOAT = ("ckx", "cky", "c0x", "c0y", "clabx", "claby", "ux", "uy", "speed", "rho", "s", "vAx", "vAy", "vSx",
              "vSy", "s_hat")
EVAL_BOOL = ("fast", "small", "moving")
EVAL_COLUMNS = EVAL_INT + EVAL_FLOAT + EVAL_BOOL
IV_KEYS = ("est", "lo", "hi", "se", "df", "level", "R", "n_ok", "status")
LAM_COLS = {"iv": (0, 1, 2), "sym": (3, 4, 5)}
TRUST_COLS = {"lambda_hat_sub": (0, 1, 4), "lambda_lab_det": (2, 3, 4)}  # columns of label_det_sums k<k>|fast
CRITERIA_SCHEMA = "xcal.criteria.v2"  # the criteria version this module implements (xscripts/xcal_run.py checks it)


# ----------------------------------------------------------------------------------------------- parameters
def partner_settings(lf):
    """(partner_score_min, partner_match) of the criteria label_free block (contract 3.2, version 2), values as
    floats; ValueError for a mode other than motion_gate or a negative ambiguity_margin, KeyError for a missing key."""
    pm = lf["partner_match"]
    mode = str(pm["mode"])
    if mode != "motion_gate":
        raise ValueError("label_free.partner_match.mode must be motion_gate, got {!r}".format(mode))
    fb = pm["fallback_iou"]
    gate = dict(mode=mode, perp_frac=float(pm["perp_frac"]), ahead_frac=float(pm["ahead_frac"]),
                behind_slack=float(pm["behind_slack"]), max_log_size_ratio=float(pm["max_log_size_ratio"]),
                ambiguity_margin=float(pm["ambiguity_margin"]),
                fallback_iou={"lag": float(fb["lag"]), "withheld": float(fb["withheld"])})
    if not gate["ambiguity_margin"] >= 0.0:
        raise ValueError("label_free.partner_match.ambiguity_margin must be >= 0, got {!r}".format(
            pm["ambiguity_margin"]))
    return float(lf["partner_score_min"]), gate


def association_settings(lb):
    """The criteria label.association block (contract 3.6, version 3) with float values; ValueError for a mode other
    than motion_gate or a negative ambiguity_margin, KeyError for a missing key."""
    la = lb["association"]
    mode = str(la["mode"])
    if mode != "motion_gate":
        raise ValueError("label.association.mode must be motion_gate, got {!r}".format(mode))
    out = dict(mode=mode, perp_frac=float(la["perp_frac"]), window_frames=float(la["window_frames"]),
               slack=float(la["slack"]), static_frac=float(la["static_frac"]),
               max_log_size_ratio=float(la["max_log_size_ratio"]), ambiguity_margin=float(la["ambiguity_margin"]),
               fallback_iou=float(la["fallback_iou"]))
    if not out["ambiguity_margin"] >= 0.0:
        raise ValueError("label.association.ambiguity_margin must be >= 0, got {!r}".format(la["ambiguity_margin"]))
    return out


def make_params(criteria, dataset):
    """Flat parameter dict of one dataset from the parsed criteria (label_free and label blocks)."""
    lf, lb = criteria["label_free"], criteria["label"]
    st = lb["strata"][dataset]
    partner_score_min, partner_match = partner_settings(lf)
    return dict(
        dataset=str(dataset), score_min=float(lf["score_min"]), dedupe_iou=float(lf["dedupe_iou"]),
        gate_by_stride={int(k): float(v) for k, v in dict(lf["track_gate_by_stride"]).items()},
        max_log_size_ratio=float(lf["max_log_size_ratio"]), max_gap=int(lf["max_gap"]),
        partner_score_min=partner_score_min, partner_match=partner_match,
        fast_rho_int=float(lf["fast_rho_int"]), moving_rho_total=float(lf["moving_rho_total"]),
        rho_bin_edges=[float(e) for e in lf["rho_bin_edges"]], min_bin_rows=int(lf["min_bin_rows"]),
        lambda_clip=[float(x) for x in lf["lambda_clip"]],
        label_association=association_settings(lb), min_side_px=float(lb["min_side_px"][dataset]),
        fast_lab=float(st["fast_rho_per_interval"]), small_lab=float(st["small_size_px"]), min_rho=float(lb["min_rho"]))


def cell_role(cell, criteria):
    """'primary', 'negative_control' or 'exploratory' (cells the criteria do not list count as exploratory)."""
    cells = criteria.get("cells") or {}
    if cell in set((cells.get("primary") or {}).values()):
        return "primary"
    if cell in set(cells.get("negative_controls") or []):
        return "negative_control"
    return "exploratory"


def cell_config(cell, criteria, dataset, host, analysis_cell=None):
    """The cfg of summarize_cell: dataset, host, role, configured internal delay (frames, None when not listed) and
    its source, params, level and the cross-fit settings of the criteria. The internal delay comes from the criteria
    correction_internal_delay_frames[cell]; for a cell the criteria do not list (an exploratory follow-up cell), from
    analysis_cell['internal_delay_frames'] of the explore config when given (the rule of xcal.aprec.internal_delay)."""
    mu_map = criteria.get("correction_internal_delay_frames") or {}
    mu, src = mu_map.get(cell), "criteria"
    if mu is None and isinstance(analysis_cell, dict) and analysis_cell.get("internal_delay_frames") is not None:
        mu, src = analysis_cell["internal_delay_frames"], "explore_config"
    if mu is None:
        src = "default"
    cf = (criteria.get("statistics") or {}).get("crossfit") or {}
    return dict(dataset=str(dataset), host=str(host), role=cell_role(cell, criteria),
                mu_frames_config=None if mu is None else float(mu), mu_source=src,
                params=make_params(criteria, dataset), level=float(criteria["statistics"]["level"]),
                n_folds=int(cf.get("n_folds", 2)), seed=int(cf.get("seed", 20261124)))


# ----------------------------------------------------------------------------------------------- shard helpers
def interval_ms(sh):
    """Frame interval T in ms: meta frame_interval_us / 1000, else the median spacing of lab_frame_us."""
    v = sh["meta"].get("frame_interval_us")
    if v is not None and float(v) > 0:
        return float(v) / 1000.0
    f = np.asarray(sh.get("lab_frame_us", []), dtype=np.int64)
    if len(f) > 1:
        return float(np.median(np.diff(f))) / 1000.0
    raise ValueError("shard has no frame interval (meta frame_interval_us, lab_frame_us)")


def shard_mode(meta):
    """Probe mode; shards without a valid 'mode' are step shards (as p11.analysis treats them)."""
    m = meta.get("mode") if isinstance(meta, dict) else None
    return m if m in ("step", "persistent", "stateless") else "step"


def shard_stride(sh, seq):
    """(stride, source): meta['stride'] (the probe's real stride), else the median frame-index step of the decision
    sequence, else 1."""
    s = sh["meta"].get("stride")
    try:
        s = int(s)
    except (TypeError, ValueError):
        s = None
    if s is not None and s >= 1:
        return s, "meta"
    if len(seq) > 1:
        lab_us = np.asarray(sh["lab_us"]).astype(np.int64)
        if "lab_frame_idx" in sh:
            f = np.asarray(sh["lab_frame_idx"]).astype(np.int64)[seq]
        elif "lab_frame_us" in sh:
            f = np.searchsorted(np.asarray(sh["lab_frame_us"]).astype(np.int64), lab_us[seq])
        else:
            f = np.asarray(seq, dtype=np.int64)
        d = np.diff(f)
        d = d[d > 0]
        if len(d):
            return max(1, int(round(float(np.median(d))))), "inferred"
    return 1, "default"


def _sync_lag_view(sh):
    """The shard with its candidate rows restricted to the sync and lag arms (labels and detections unchanged).
    measure() gives identical lag rows on it (a lag row depends only on itself, its sync row, the labels and the
    tracks) and skips the shift and control arms that the label sums do not use."""
    arm = np.asarray(sh["arm"]).astype(np.int64)
    m = (arm == SYNC) | (arm == LAG)
    if bool(m.all()):
        return sh
    out = dict(sh)
    n = len(arm)
    for key in ROW_KEYS + ("box_all", "obj_all", "cls_all"):
        if key in sh and len(sh[key]) == n:
            out[key] = np.asarray(sh[key])[m]
    return out


def _unit(v):
    """(unit vectors, norms) of (n, 2) vectors; nan rows where the norm is 0 or not finite."""
    v = np.asarray(v, dtype=np.float64).reshape(-1, 2)
    spd = np.sqrt((v ** 2).sum(1))
    good = np.isfinite(spd) & (spd > 0)
    u = np.full(v.shape, np.nan)
    u[good] = v[good] / spd[good, None]
    return u, spd


def rho_bins(x, edges):
    """Bin index of total rho values on the criteria edges: [e0, e1) = 0, ..., [e_last, inf) = last; -1 below the
    first edge or not finite."""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    b = np.full(len(x), -1, dtype=np.int64)
    fin = np.isfinite(x)
    b[fin] = np.searchsorted(np.asarray(edges, dtype=np.float64), x[fin], side="right") - 1
    return b


# ----------------------------------------------------------------------------------------------- per recording
def lam_rows(c0, ck, vA, vB, vS, s_hat, T, ks, params):
    """Per-detection quantities of the label-free lambda estimators (contract 3.3), per lag k: {k: {sk, DA, DB, DS
    (px), moving, fast (label-free strata), bin (total-rho bin, -1 below the first edge), iv_ok, sy_ok}}. lam_sums
    sums them; contract 3.4 B uses the same rows (fast & iv_ok)."""
    edges = np.asarray(params["rho_bin_edges"], dtype=np.float64)
    u, spd = _unit(vS)
    s_hat = np.asarray(s_hat, dtype=np.float64)
    with np.errstate(all="ignore"):
        rho_int = spd * T / s_hat
    out = {}
    for k in ks:
        with np.errstate(all="ignore"):
            sk = ((np.asarray(ck[k]) - c0) * u).sum(1)
            DA = k * T * (np.asarray(vA) * u).sum(1)
            DB = k * T * (np.asarray(vB) * u).sum(1)
            DS = k * T * spd
            tot = k * rho_int
            moving = np.isfinite(tot) & (tot >= params["moving_rho_total"])
            fast = moving & (rho_int >= params["fast_rho_int"])
        out[k] = dict(sk=sk, DA=DA, DB=DB, DS=DS, moving=moving, fast=fast, bin=rho_bins(tot, edges),
                      iv_ok=moving & np.isfinite(sk) & np.isfinite(DA) & np.isfinite(DB),
                      sy_ok=moving & np.isfinite(sk) & np.isfinite(DS))
    return out


def lam_sums(c0, ck, vA, vB, vS, s_hat, T, ks, params, rows=None):
    """Label-free lambda sums of one recording (contract 3.3): {key: [num_iv, den_iv, n_iv, num_sym, den_sym, n_sym]}
    for k<k>|fast, k<k>|moving and k<k>|bin<b>; num = -sum s_k D (the estimator's sign included). rows = lam_rows of
    the same arguments (computed when None)."""
    nb = len(params["rho_bin_edges"])
    rows = lam_rows(c0, ck, vA, vB, vS, s_hat, T, ks, params) if rows is None else rows
    out = {}
    for k in ks:
        R = rows[k]
        sk, DA, DB, DS = R["sk"], R["DA"], R["DB"], R["DS"]
        masks = [("k%d|fast" % k, R["fast"]), ("k%d|moving" % k, R["moving"])]
        masks += [("k%d|bin%d" % (k, bi), R["moving"] & (R["bin"] == bi)) for bi in range(nb)]
        for key, m in masks:
            a, s = R["iv_ok"] & m, R["sy_ok"] & m
            out[key] = [float(-(sk[a] * DA[a]).sum()), float((DA[a] * DB[a]).sum()), int(a.sum()),
                        float(-(sk[s] * DS[s]).sum()), float((DS[s] ** 2).sum()), int(s.sum())]
    return out


def delay_free_sums(c0, ck, cw, vS, s_hat, T, ks, params):
    """Label-free offset sums of the balanced panel (contract 3.5): {age: [sum -(c_age - c_w) . u_hat, n]} for ages
    0..K (c_0 at age 0), over label-free fast (k = 1) detections with vS, a withheld partner and a lag partner at
    every probed k."""
    u, spd = _unit(vS)
    with np.errstate(all="ignore"):
        rho_int = spd * T / np.asarray(s_hat, dtype=np.float64)
    m = (np.isfinite(rho_int) & (rho_int >= params["moving_rho_total"]) & (rho_int >= params["fast_rho_int"])
         & np.isfinite(u).all(1) & np.isfinite(cw).all(1) & np.isfinite(c0).all(1))
    for k in ks:
        m &= np.isfinite(ck[k]).all(1)
    out = {0: [float((-((c0[m] - cw[m]) * u[m]).sum(1)).sum()), int(m.sum())]}
    for k in ks:
        out[int(k)] = [float((-((ck[k][m] - cw[m]) * u[m]).sum(1)).sum()), int(m.sum())]
    return out


def label_sums(tab, ks, params):
    """Label sums of one recording from p11.analysis.measure lag rows (contract 3.4)."""
    out = {}
    arm = np.asarray(tab["arm"]).astype(np.int64)
    k = np.asarray(tab["k"]).astype(np.int64)
    rho = np.asarray(tab["rho"], dtype=np.float64)
    s = np.asarray(tab["s"], dtype=np.float64)
    lag = (arm == LAG) & (k >= 1)
    with np.errstate(all="ignore"):
        fast = rho / np.maximum(k.astype(np.float64), 1.0) >= params["fast_lab"]
        small = s < params["small_lab"]
        moving = rho >= params["min_rho"]
        shift = np.asarray(tab["par"], dtype=np.float64) - np.asarray(tab["par_sync"], dtype=np.float64)
        d = np.asarray(tab["d"], dtype=np.float64)
        num, den = -shift * d, d * d
        fin = np.isfinite(num) & np.isfinite(den)
        speed = np.asarray(tab["speed"], dtype=np.float64)
        lat = -shift / np.maximum(speed, EPS)
        par_sync = np.asarray(tab["par_sync"], dtype=np.float64)
        sl = -par_sync / np.maximum(speed, EPS)
    for kk in ks:
        base = lag & (k == kk)
        for name, st in (("fast", fast), ("fast_or_small", fast | small)):
            m = base & st & moving & fin
            out["k%d|%s" % (kk, name)] = [float(num[m].sum()), float(den[m].sum()), int(m.sum())]
        m = base & fast & moving & np.isfinite(lat)
        out["lat|k%d|fast" % kk] = [float(lat[m].sum()), int(m.sum())]
    m = lag & (k == 1) & (fast | small) & moving & np.isfinite(par_sync) & np.isfinite(speed) & np.isfinite(sl)
    out["sync_lag"] = [float(sl[m].sum()), int(m.sum())]
    return out


def _empty_eval():
    out = {c: np.zeros(0, dtype=np.int64) for c in EVAL_INT}
    out.update({c: np.zeros(0, dtype=np.float64) for c in EVAL_FLOAT})
    out.update({c: np.zeros(0, dtype=bool) for c in EVAL_BOOL})
    return out


def label_part(sh, seq, S, ck, cw, V, ks, params, rows_by_k=None):
    """Label association, evaluation rows, the clock check L_w, the detection-based label frame trust and the
    detection-based sync lag of one recording (contract 3.4 B and C, 3.5, 3.6; version 3). rows_by_k = lam_rows of
    the same detections (computed when None). Returns {"rows": eval rows, "Lw": [sum_px, n], "trust": {k<k>|fast:
    [num_iv_sub, den_iv_sub, num_lab, den_lab, n]}, "sync_lag": [sum_ms, n], "n_label_matched", "n_label_gate",
    "n_label_fallback", "n_label_ambiguous", "n_geometry"}."""
    lab_t = np.asarray(sh["lab_t_idx"]).astype(np.int64)
    lab_row = np.asarray(sh["lab_row"]).astype(np.int64)
    lab_box = np.asarray(sh["lab_box"], dtype=np.float64).reshape(-1, 4)
    lab_eval = np.asarray(sh["lab_eval"]).astype(np.int64) if "lab_eval" in sh else np.ones(len(lab_t), np.int64)
    side = np.minimum(lab_box[:, 2] - lab_box[:, 0], lab_box[:, 3] - lab_box[:, 1])
    ok = (lab_eval != 0) & (side >= params["min_side_px"])
    lab_by_t = {}
    for i in np.nonzero(ok)[0]:
        lab_by_t.setdefault(int(lab_t[i]), []).append(int(i))
    lab_by_t = {t: np.asarray(v, dtype=np.int64) for t, v in lab_by_t.items()}
    # k = 1 is always computed: the association, L_w, the sync lag (3.4 C) and age 0 need it
    geo = _A.label_geometry(sh, decisions_only=True, ks=tuple(sorted({1} | {int(k) for k in ks})),
                            include_missing=False)
    gidx = {(int(t), int(r), int(k)): i for i, (t, r, k) in enumerate(zip(geo["t_idx"], geo["row"], geo["k"]))}
    gdx, gdy, gd = geo["dx"], geo["dy"], geo["d"]
    grho, gs, gspeed = geo["rho"], geo["s"], geo["speed"]
    # label motion at k = 1 (direction u and displacement d1 per frame interval) for the association
    lab_u = np.full((len(lab_t), 2), np.nan)
    lab_d1 = np.full(len(lab_t), np.nan)
    for i in np.nonzero(ok)[0]:
        gi = gidx.get((int(lab_t[i]), int(lab_row[i]), 1))
        if gi is not None and gd[gi] > EPS:
            lab_u[i] = (gdx[gi] / gd[gi], gdy[gi] / gd[gi])
            lab_d1[i] = gd[gi]
    match, via, n_amb = _tr.associate_labels(seq, S, lab_by_t, lab_box, lab_u, lab_d1, params["label_association"])
    clab_all = _tr.centres(lab_box)
    fast_lab, small_lab, min_rho = params["fast_lab"], params["small_lab"], params["min_rho"]
    cols = {c: [] for c in EVAL_COLUMNS}
    lw_sum, lw_n = 0.0, 0
    sl_sum, sl_n = 0.0, 0
    ages = [0] + [int(k) for k in ks]
    c0, vA, vS, s_hat = S["c"], V["vA"], V["vS"], S["s"]
    for d in np.nonzero(match >= 0)[0]:
        d = int(d)
        li = int(match[d])
        t, row = int(S["t_idx"][d]), int(lab_row[li])
        clab = clab_all[li]
        cand, in_pop = [], False
        for k in ages:
            c_k = c0[d] if k == 0 else ck[k][d]
            if not np.isfinite(c_k).all():
                continue
            kg = max(k, 1)
            gi = gidx.get((t, row, kg))
            if gi is not None and gd[gi] > EPS:
                ux, uy = gdx[gi] / gd[gi], gdy[gi] / gd[gi]
                rho, s, spd = float(grho[gi]), float(gs[gi]), float(gspeed[gi])
                fast, small, moving = rho / kg >= fast_lab, s < small_lab, rho >= min_rho
            else:
                ux = uy = rho = s = spd = NAN
                fast = small = moving = False
            in_pop = in_pop or ((fast or small) and moving)
            cand.append((k, c_k, ux, uy, spd, rho, s, fast, small, moving))
        gi1 = gidx.get((t, row, 1))
        if gi1 is not None and gd[gi1] > EPS:
            rho1, s1, spd1 = float(grho[gi1]), float(gs[gi1]), float(gspeed[gi1])
            u1 = np.array([gdx[gi1], gdy[gi1]]) / gd[gi1]
            if np.isfinite(cw[d]).all() and rho1 >= fast_lab and rho1 >= min_rho:  # clock check L_w (3.5)
                lw_sum += float(-((cw[d] - clab) @ u1))
                lw_n += 1
            if (rho1 >= fast_lab or s1 < small_lab) and rho1 >= min_rho and np.isfinite(spd1):  # sync lag (3.4 C)
                sl_sum += float(-((c0[d] - clab) @ u1) / max(spd1, EPS))
                sl_n += 1
        if not in_pop:
            continue
        for (k, c_k, ux, uy, spd, rho, s, fast, small, moving) in cand:
            for name, v in (("t_idx", t), ("obj", row), ("k", k), ("ckx", c_k[0]), ("cky", c_k[1]),
                            ("c0x", c0[d, 0]), ("c0y", c0[d, 1]), ("clabx", clab[0]), ("claby", clab[1]),
                            ("ux", ux), ("uy", uy), ("speed", spd), ("rho", rho), ("s", s), ("fast", fast),
                            ("small", small), ("moving", moving), ("vAx", vA[d, 0]), ("vAy", vA[d, 1]),
                            ("vSx", vS[d, 0]), ("vSy", vS[d, 1]), ("s_hat", s_hat[d])):
                cols[name].append(v)
    rows = _empty_eval()
    if cols["k"]:
        for c in EVAL_INT:
            rows[c] = np.asarray(cols[c], dtype=np.int64)
        for c in EVAL_FLOAT:
            rows[c] = np.asarray(cols[c], dtype=np.float64)
        for c in EVAL_BOOL:
            rows[c] = np.asarray(cols[c], dtype=bool)
    # contract 3.4 B: the rows of lam_sums k<k>|fast whose sync detection is associated to a label with geometry at k
    if rows_by_k is None:
        rows_by_k = lam_rows(c0, ck, vA, V["vB"], vS, s_hat, interval_ms(sh), ks, params)
    trust = {}
    for k in ks:
        R = rows_by_k[k]
        acc = [0.0, 0.0, 0.0, 0.0, 0]
        for d in np.nonzero(R["fast"] & R["iv_ok"] & (match >= 0))[0]:
            gi = gidx.get((int(S["t_idx"][d]), int(lab_row[int(match[d])]), int(k)))
            if gi is None or not gd[gi] > EPS:
                continue
            uk = np.array([gdx[gi], gdy[gi]]) / gd[gi]
            s_lab = float((ck[k][d] - c0[d]) @ uk)
            acc[0] += float(-R["sk"][d] * R["DA"][d])
            acc[1] += float(R["DA"][d] * R["DB"][d])
            acc[2] += float(-s_lab * gd[gi])
            acc[3] += float(gd[gi] ** 2)
            acc[4] += 1
        trust["k%d|fast" % k] = acc
    return {"rows": rows, "Lw": [float(lw_sum), int(lw_n)], "trust": trust, "sync_lag": [float(sl_sum), int(sl_n)],
            "n_label_matched": int((match >= 0).sum()), "n_label_gate": int((via == 1).sum()),
            "n_label_fallback": int((via == 2).sum()), "n_label_ambiguous": int(n_amb),
            "n_geometry": int(len(geo["k"])), "match": match, "via": via}


def recording_stats(sh, params, debug=False):
    """Sufficient statistics of one recording (contract section 4 minus rec, cell, ok, error). Raises on bad input;
    analyze_shard and worker catch. debug=True adds '_debug' with the per-detection arrays."""
    meta = sh["meta"]
    missing = [k for k in DET_KEYS if k not in sh]
    if missing:
        raise ValueError("shard has no {} (probe run without --dets?): xcal needs the stored passes".format(
            ", ".join(missing)))
    T = interval_ms(sh)
    mode = shard_mode(meta)
    P = _tr.pass_rows(sh)
    seq = _tr.decision_sequence(sh, P)
    if not len(seq):
        raise ValueError("no sync pass stored in det_frames")
    ks = sorted({int(k) for g in P.values() for (a, k) in g if a == LAG and k >= 1})
    if not ks:
        raise ValueError("no lag pass stored in det_frames")
    stride, stride_src = shard_stride(sh, seq)
    has_wh = any((WH, 0) in P[int(t)] for t in seq)
    lab_us = np.asarray(sh["lab_us"]).astype(np.int64)
    det_box = np.asarray(sh["det_box"], dtype=np.float64).reshape(-1, 4)
    det_score = np.asarray(sh["det_score"], dtype=np.float64).reshape(-1)
    det_c = _tr.centres(det_box)
    S = _tr.sync_detections(P, seq, det_box, det_score, params["score_min"], params["dedupe_iou"])
    S["track"] = _tr.link(lab_us[seq], S["pos"], S["box"], _tr.track_gate(stride, params["gate_by_stride"]),
                          params["max_log_size_ratio"], params["max_gap"])
    t_det = lab_us[S["t_idx"]].astype(np.float64) / 1000.0
    V = _tr.speeds(S["pos"], S["track"], S["c"], t_det, stride, T)
    D = len(S["pos"])
    K = max(ks)
    gate = params["partner_match"]
    fb_lag, fb_wh = gate["fallback_iou"]["lag"], gate["fallback_iou"]["withheld"]

    def partner(key, kmax, fallback_iou, S_, seq_, vS_):
        """Partner centres (nan rows: none), number of partners, number found by the IoU fallback, number of sync
        detections left without partner by an ambiguity of the motion gate (contract 3.2)."""
        j, via = _tr.match_pass(P, seq_, S_, vS_, det_box, det_score, key, kmax, T, gate, fallback_iou,
                                params["partner_score_min"], params["dedupe_iou"])
        c = np.full((len(S_["pos"]), 2), np.nan)
        c[j >= 0] = det_c[j[j >= 0]]
        return c, int((j >= 0).sum()), int((via == 2).sum()), int((via == 3).sum())

    ck, n_pairs, n_fb, n_amb = {}, {}, {}, {}
    for k in ks:
        ck[k], n_pairs[k], n_fb[k], n_amb[k] = partner((LAG, k), k, fb_lag, S, seq, V["vS"])
    if has_wh:
        cw, n_wh, n_fb_wh, n_amb_wh = partner((WH, 0), K, fb_wh, S, seq, V["vS"])
    else:
        cw, n_wh, n_fb_wh, n_amb_wh = np.full((D, 2), np.nan), 0, 0, 0
    c0, s_hat = S["c"], S["s"]
    rows_k = lam_rows(c0, ck, V["vA"], V["vB"], V["vS"], s_hat, T, ks, params)
    lam = lam_sums(c0, ck, V["vA"], V["vB"], V["vS"], s_hat, T, ks, params, rows=rows_k)
    emul, n_tracks2 = None, 0
    if stride == 1:  # section 3.9: tracks, speeds and the motion-gated partners rebuilt on the even positions
        keep, S2, seq2 = _tr.even_subsequence(S, seq)
        tr2 = _tr.link(lab_us[seq2], S2["pos"], S2["box"], _tr.track_gate(2, params["gate_by_stride"]),
                       params["max_log_size_ratio"], params["max_gap"])
        V2 = _tr.speeds(S2["pos"], tr2, S2["c"], t_det[keep], 2, T)
        ck2 = {k: partner((LAG, k), k, fb_lag, S2, seq2, V2["vS"])[0] for k in ks}
        emul = lam_sums(c0[keep], ck2, V2["vA"], V2["vB"], V2["vS"], s_hat[keep], T, ks, params)
        n_tracks2 = int(len(set(tr2.tolist())))
    lab = label_part(sh, seq, S, ck, cw, V, ks, params, rows_by_k=rows_k)
    delay = None
    if has_wh:
        delay = {"m_free": delay_free_sums(c0, ck, cw, V["vS"], s_hat, T, ks, params), "L_w": lab["Lw"]}
    det_sums = dict(lab["trust"])
    det_sums["sync_lag"] = lab["sync_lag"]
    tab = _A.measure(_sync_lag_view(sh))
    labs = label_sums(tab, ks, params)
    fin = lambda v: int(np.isfinite(v).all(1).sum())  # noqa: E731
    diag = {"n_decisions": int(len(seq)), "n_sync_dets": int(S["n_all"]), "n_sync_scored": int(S["n_scored"]),
            "n_dedup": int(D), "n_tracks": int(len(set(S["track"].tolist()))), "n_with_vA": fin(V["vA"]),
            "n_with_vB": fin(V["vB"]), "n_with_vS": fin(V["vS"]), "n_wh_pairs": int(n_wh),
            "n_label_matched": int(lab["n_label_matched"]), "n_label_gate": int(lab["n_label_gate"]),
            "n_label_fallback": int(lab["n_label_fallback"]), "n_label_ambiguous": int(lab["n_label_ambiguous"]),
            "n_eval_rows": int(len(lab["rows"]["k"])), "n_sync_lag_det": int(lab["sync_lag"][1]),
            "n_geometry_rows": int(lab["n_geometry"]), "n_measure_rows": int(len(tab["k"])),
            "n_panel": int(delay["m_free"][0][1]) if delay else 0, "n_Lw": int(lab["Lw"][1]),
            "n_tracks_emul2": n_tracks2, "measure_skipped": dict(tab.get("_skipped") or {}),
            "track_source": {str(tab.get("_track_source")): 1}, "stride_source": {stride_src: 1},
            "n_fallback_pairs": int(sum(n_fb.values()) + n_fb_wh), "n_fallback_wh_pairs": int(n_fb_wh),
            "n_ambiguous": int(sum(n_amb.values()) + n_amb_wh), "n_ambiguous_wh": int(n_amb_wh)}
    for k in ks:
        diag["n_pairs_k%d" % k] = int(n_pairs[k])
        diag["n_fallback_pairs_k%d" % k] = int(n_fb[k])
        diag["n_ambiguous_k%d" % k] = int(n_amb[k])
        diag["n_trust_rows_k%d" % k] = int(lab["trust"]["k%d|fast" % k][4])
    out = {"meta": {"interval_ms": float(T), "stride": int(stride), "mode": mode, "ks": [int(k) for k in ks],
                    "has_withheld": bool(has_wh), "dataset": params["dataset"]},
           "lam_sums": lam, "lam_sums_emul2": emul, "label_det_sums": det_sums, "label_sums": labs,
           "delay_sums": delay, "eval_rows": lab["rows"], "diag": diag}
    if debug:
        out["_debug"] = {"pos": S["pos"], "t_idx": S["t_idx"], "track": S["track"], "c0": c0, "s_hat": s_hat,
                         "ck": ck, "cw": cw, "vA": V["vA"], "vB": V["vB"], "vS": V["vS"], "vK": V["vK"], "T": T,
                         "seq": seq, "label_match": lab["match"], "label_via": lab["via"]}
    return out


def _failed(rec, cell, text):
    return {"rec": rec, "cell": cell, "ok": False, "error": text, "meta": None, "lam_sums": None,
            "lam_sums_emul2": None, "label_det_sums": None, "label_sums": None, "delay_sums": None, "eval_rows": None,
            "diag": None}


def analyze_shard(sh, cell, params, debug=False):
    """recording_stats plus rec (canonical), cell, ok, error; never raises (ok False with the traceback text)."""
    rec = _A.canonical_rec(str((sh.get("meta") or {}).get("rec", "?")))
    try:
        out = recording_stats(sh, params, debug=debug)
    except Exception:
        return _failed(rec, cell, traceback.format_exc())
    out.update(rec=rec, cell=cell, ok=True, error=None)
    return out


def worker(task):
    """multiprocessing worker: task {'path', 'cell', 'params'}; loads the shard once (LOAD_KEYS) and returns the
    contract section 4 dict; never raises."""
    rec = _A.canonical_rec(task.get("path", "?"))
    cell = task.get("cell")
    try:
        sh = _schema.load_shard(task["path"], keys=LOAD_KEYS)
    except Exception:
        return _failed(rec, cell, traceback.format_exc())
    return analyze_shard(sh, cell, task["params"])


# ----------------------------------------------------------------------------------------------- intervals
def _num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return NAN
    return v


def clean_iv(iv, n=None, why=None):
    """The contract IV: p11.stats jackknife dict reduced to IV_KEYS (plus why when given or insufficient) and n."""
    out = {"est": _num(iv.get("est")), "lo": _num(iv.get("lo")), "hi": _num(iv.get("hi")), "se": _num(iv.get("se")),
           "df": int(iv.get("df") or 0), "level": _num(iv.get("level")), "R": int(iv.get("R") or 0),
           "n_ok": int(iv.get("n_ok") or 0), "status": str(iv.get("status", "insufficient"))}
    w = why or iv.get("why")
    if w:
        out["why"] = str(w)
    if n is not None:
        out["n"] = int(n)
    return out


def none_iv(level, why, n=0):
    """An insufficient IV without data."""
    return clean_iv(_S.jackknife_values(NAN, np.zeros(0), level=level), n=n, why=why)


def ratio_iv(results, field, key, cols, level):
    """Jackknife-t of sum num / sum den over the recordings with at least one row of field[key] (cols = positions
    of num, den, n in the per-recording list)."""
    i_num, i_den, i_n = cols
    num, den, n = [], [], 0
    for r in results:
        v = (r.get(field) or {}).get(key)
        if v is None or int(v[i_n]) <= 0:
            continue
        num.append(float(v[i_num]))
        den.append(float(v[i_den]))
        n += int(v[i_n])
    if not num:
        return none_iv(level, "no rows", 0)
    iv = _S.jackknife_t({"num": np.asarray(num), "den": np.asarray(den)}, lambda m: m["num"] / m["den"], level=level)
    return clean_iv(iv, n=n)


def mean_iv(results, field, key, level):
    """Jackknife-t of sum x / n over the recordings with at least one row of field[key] = [sum, n]."""
    s, c = [], []
    for r in results:
        v = (r.get(field) or {}).get(key)
        if v is None or int(v[1]) <= 0:
            continue
        s.append(float(v[0]))
        c.append(float(v[1]))
    if not s:
        return none_iv(level, "no rows", 0)
    iv = _S.jackknife_t({"s": np.asarray(s), "n": np.asarray(c)}, lambda m: m["s"] / m["n"], level=level)
    return clean_iv(iv, n=int(sum(c)))


# ----------------------------------------------------------------------------------------------- internal delay
def zero_crossing(ages, m):
    """kstar (frames) of the offset curve m over ages (contract 3.5); nan when undefined. With consecutive integer
    ages the segment (a, b) gives kstar = a - m(a) / (m(b) - m(a)); other spacings interpolate the same way."""
    a = np.asarray(ages, dtype=np.float64)
    m = np.asarray(m, dtype=np.float64)
    if len(a) < 2 or len(m) != len(a) or not np.isfinite(m).all():
        return NAN
    if m[0] > 0:
        seg = 0
    else:
        seg = None
        for i in range(len(a) - 1):
            if m[i] <= 0 < m[i + 1]:
                seg = i
                break
        if seg is None:
            seg = len(a) - 2
    slope = (m[seg + 1] - m[seg]) / (a[seg + 1] - a[seg])
    if not np.isfinite(slope) or slope <= 0:
        return NAN
    return float(a[seg] - m[seg] / slope)


def delay_block(results, ks, T, mu_cfg, level):
    """internal_delay entry of a cell (contract 3.5, section 5)."""
    out = {"available": False, "mu_frames_config": mu_cfg, "L_w_px": none_iv(level, "no withheld pass"),
           "curve_px": {}, "mu_hat_ms": none_iv(level, "no withheld pass"), "m_free_px": {}, "n_panel": 0}
    wh = [r for r in results if r.get("delay_sums")]
    if not wh:
        return out
    out["available"] = True
    ages = [0] + [int(k) for k in ks]
    recs, Sk, Nk, Sw, Nw = [], {a: [] for a in ages}, {a: [] for a in ages}, [], []
    for r in wh:
        mf = r["delay_sums"].get("m_free") or {}
        lw = r["delay_sums"].get("L_w") or [0.0, 0]
        got = {a: mf.get(a, mf.get(str(a), [0.0, 0])) for a in ages}
        if sum(int(v[1]) for v in got.values()) + int(lw[1]) == 0:
            continue
        recs.append(r["rec"])
        for a in ages:
            Sk[a].append(float(got[a][0]))
            Nk[a].append(float(got[a][1]))
        Sw.append(float(lw[0]))
        Nw.append(float(lw[1]))
    if not recs:
        out["mu_hat_ms"] = none_iv(level, "no panel rows and no clock-check rows")
        out["L_w_px"] = none_iv(level, "no clock-check rows")
        return out
    Sk = {a: np.asarray(v) for a, v in Sk.items()}
    Nk = {a: np.asarray(v) for a, v in Nk.items()}
    Sw, Nw = np.asarray(Sw), np.asarray(Nw)
    pos = {r: i for i, r in enumerate(recs)}

    def curve(idx):
        with np.errstate(all="ignore"):
            lw = Sw[idx].sum() / Nw[idx].sum()
            return np.array([Sk[a][idx].sum() / Nk[a][idx].sum() for a in ages]) + lw

    def mu_of(kept):
        return zero_crossing(ages, curve([pos[r] for r in kept])) * T

    full_idx = list(range(len(recs)))
    m_full = curve(full_idx)
    kstar = zero_crossing(ages, m_full)
    with np.errstate(all="ignore"):
        out["m_free_px"] = {str(a): float(Sk[a].sum() / Nk[a].sum()) for a in ages}
    out["curve_px"] = {str(a): float(m_full[i]) for i, a in enumerate(ages)}
    out["n_panel"] = int(Nk[0].sum())
    why = None
    if not np.isfinite(kstar):
        why = ("zero crossing undefined: no panel rows" if Nk[0].sum() == 0 else
               "zero crossing undefined: no clock-check rows" if Nw.sum() == 0 else
               "zero crossing undefined: slope of the used segment <= 0 or curve not finite")
    out["kstar_frames"] = kstar
    out["mu_hat_ms"] = clean_iv(_S.jackknife_fn(recs, mu_of, level=level), n=int(Nk[0].sum()), why=why)
    sel = Nw > 0
    if sel.any():
        iv = _S.jackknife_t({"s": Sw[sel], "n": Nw[sel]}, lambda m: m["s"] / m["n"], level=level)
        out["L_w_px"] = clean_iv(iv, n=int(Nw.sum()))
    else:
        out["L_w_px"] = none_iv(level, "no clock-check rows")
    return out


# ----------------------------------------------------------------------------------------------- correction
def _ref_ages(mu):
    """(floor, ceil, weight) of the reference age mu: c_mu = (1 - w) c_floor + w c_ceil."""
    mu = float(mu)
    if abs(mu - round(mu)) < 1e-9:
        a = int(round(mu))
        return a, a, 0.0
    fl = int(math.floor(mu))
    return fl, fl + 1, float(mu - fl)


def eval_ages(mu, ks):
    """(ages_all, A): ages 0 and the probed lags; A = ages_all minus {mu} for an integer mu, else all ages."""
    ages_all = [0] + sorted(int(k) for k in ks)
    fl, ce, w = _ref_ages(mu)
    A = [a for a in ages_all if not (w == 0.0 and a == fl)]
    return ages_all, A


def prepare_eval(rows, mu, ages_all, A, T, edges):
    """Fixed per-row quantities of the correction evaluation of one recording; None when no row enters (contract
    3.7: ages in A, label population at the row's own age, reference c_mu present, label direction and speed)."""
    if rows is None or not len(rows["k"]):
        return None
    k = np.asarray(rows["k"], dtype=np.int64)
    n = len(k)
    ck = np.stack([rows["ckx"], rows["cky"]], 1).astype(np.float64)
    c0 = np.stack([rows["c0x"], rows["c0y"]], 1).astype(np.float64)
    fl, ce, w = _ref_ages(mu)
    t_idx = np.asarray(rows["t_idx"], dtype=np.int64)
    obj = np.asarray(rows["obj"], dtype=np.int64)
    look = {(int(t_idx[i]), int(obj[i]), int(k[i])): i for i in range(n)}

    def centre_at(age):
        if age == 0:
            return c0
        out = np.full((n, 2), np.nan)
        for i in range(n):
            j = look.get((int(t_idx[i]), int(obj[i]), age))
            if j is not None:
                out[i] = ck[j]
        return out

    cref = centre_at(fl) if w == 0.0 else (1.0 - w) * centre_at(fl) + w * centre_at(ce)
    u = np.stack([rows["ux"], rows["uy"]], 1).astype(np.float64)
    spd = np.asarray(rows["speed"], dtype=np.float64)
    pop = (np.asarray(rows["fast"], bool) | np.asarray(rows["small"], bool)) & np.asarray(rows["moving"], bool)
    ok = (np.isin(k, np.asarray(A, dtype=np.int64)) & pop & np.isfinite(cref).all(1) & np.isfinite(u).all(1)
          & np.isfinite(spd) & (spd > 0) & np.isfinite(ck).all(1))
    if not ok.any():
        return None
    k = k[ok]
    vA = np.stack([rows["vAx"], rows["vAy"]], 1).astype(np.float64)[ok]
    s_hat = np.asarray(rows["s_hat"], dtype=np.float64)[ok]
    vn = np.sqrt((vA ** 2).sum(1))
    has = np.isfinite(vn) & np.isfinite(s_hat) & (s_hat > 0)
    nb = len(edges)
    with np.errstate(all="ignore"):
        bk = np.clip(rho_bins(k * vn * T / s_hat, edges), 0, nb - 1)
        bm = np.clip(rho_bins(float(mu) * vn * T / s_hat, edges), 0, nb - 1)
    age_pos = {a: i for i, a in enumerate(ages_all)}
    return {"k": k, "ai": np.asarray([age_pos[int(a)] for a in k], dtype=np.int64), "ck": ck[ok], "cref": cref[ok],
            "clab": np.stack([rows["clabx"], rows["claby"]], 1).astype(np.float64)[ok], "u": u[ok], "spd": spd[ok],
            "vA": np.where(has[:, None], vA, 0.0), "has": has, "bk": bk, "bm": bm, "T": float(T), "mu": float(mu),
            "fl": fl, "ce": ce, "w": w, "n_ages": len(ages_all)}


def fit_model(kind, train, sums_by_rec, ks, K, params):
    """Correction model from the label-free lambda sums of the training recordings (contract 3.7): kind 'table'
    (Lam[k][b]), 'transfer' (Lp[b] pooled over k = 1, 2) or 'zero' (no correction)."""
    nb = len(params["rho_bin_edges"])
    lo, hi = params["lambda_clip"]
    tot = {}
    for r in train:
        for key, v in (sums_by_rec.get(r) or {}).items():
            tot[key] = tot.get(key, np.zeros(6)) + np.asarray(v, dtype=np.float64)

    def usable(v):
        return v is not None and v[2] > 0 and v[1] > 0 and np.isfinite(v[0] / v[1])

    def pick(v, pooled):
        if v is not None and v[2] >= params["min_bin_rows"] and v[1] > 0 and np.isfinite(v[0] / v[1]):
            return float(np.clip(v[0] / v[1], lo, hi))
        return float(np.clip(pooled, lo, hi))

    model = {"kind": kind, "train": tuple(train), "Lam": np.zeros((K + 1, nb)), "Lp": np.zeros(nb)}
    if kind == "table":
        for k in ks:
            pv = tot.get("k%d|moving" % k)
            pooled = pv[0] / pv[1] if usable(pv) else 0.0
            for b in range(nb):
                model["Lam"][k, b] = pick(tot.get("k%d|bin%d" % (k, b)), pooled)
    elif kind == "transfer":
        def add(keys):
            vs = [tot[x] for x in keys if x in tot]
            return np.sum(vs, axis=0) if vs else None
        pv = add(["k1|moving", "k2|moving"])
        pooled = pv[0] / pv[1] if usable(pv) else 0.0
        for b in range(nb):
            model["Lp"][b] = pick(add(["k1|bin%d" % b, "k2|bin%d" % b]), pooled)
    return model


def apply_model(model, prep):
    """Per-age sums of one recording under a correction model: S_before, S_after (ms), n, e2_before, e2_after
    (px^2), stamp (sum of (F(k, b_k) - F(mu, b_m)) T over corrected rows, ms) and n_corr; arrays over ages_all."""
    if prep is None:
        return None
    k, bk, bm, T, mu = prep["k"], prep["bk"], prep["bm"], prep["T"], prep["mu"]
    kind = model["kind"]
    if kind == "table":
        L = model["Lam"]
        fl, ce, w = prep["fl"], prep["ce"], prep["w"]
        Fk = L[k, bk] * k
        Fm = (1.0 - w) * L[fl, bm] * fl + w * L[ce, bm] * ce
        delta = (Fk - Fm) * T
    elif kind == "transfer":
        Lp = model["Lp"]
        delta = (Lp[bk] * k - Lp[bm] * mu) * T
    else:
        delta = np.zeros(len(k))
    delta = np.where(prep["has"], delta, 0.0)
    ck, cref, clab, u, spd = prep["ck"], prep["cref"], prep["clab"], prep["u"], prep["spd"]
    c_hat = ck + delta[:, None] * prep["vA"]
    before = -((ck - cref) * u).sum(1) / spd
    after = -((c_hat - cref) * u).sum(1) / spd
    eb = ((ck - clab) * u).sum(1) ** 2
    ea = ((c_hat - clab) * u).sum(1) ** 2
    ai, nA = prep["ai"], prep["n_ages"]
    bc = lambda wts: np.bincount(ai, weights=wts, minlength=nA).astype(np.float64)  # noqa: E731
    return {"S_before": bc(before), "S_after": bc(after), "n": bc(np.ones(len(k))), "e2_before": bc(eb),
            "e2_after": bc(ea), "stamp": bc(np.where(prep["has"], delta, 0.0)),
            "n_corr": bc(prep["has"].astype(np.float64))}


def _totals(by_rec, n_ages):
    keys = ("S_before", "S_after", "n", "e2_before", "e2_after", "stamp", "n_corr")
    tot = {key: np.zeros(n_ages) for key in keys}
    for r in sorted(by_rec):
        v = by_rec[r]
        if v is None:
            continue
        for key in keys:
            tot[key] = tot[key] + v[key]
    return tot


def _stat_R(tot, idx):
    sb = float(np.abs(tot["S_before"][idx]).sum())
    sa = float(np.abs(tot["S_after"][idx]).sum())
    return 1.0 - sa / sb if sb > 0 else NAN


def _rms(tot, idx):
    n = float(tot["n"][idx].sum())
    if n <= 0:
        return NAN, NAN
    return math.sqrt(float(tot["e2_before"][idx].sum()) / n), math.sqrt(float(tot["e2_after"][idx].sum()) / n)


def _stat_rms(tot, idx):
    rb, ra = _rms(tot, idx)
    return 1.0 - ra / rb if (np.isfinite(rb) and rb > 0) else NAN


def correction_block(results, ks, mu, params, level, n_folds=2, seed=20261124, zero_model=False):
    """correction entry of a cell (contract 3.7, section 5), plus 'stamps_ms', 'bias_ms_all' (every age, B(mu) = 0
    for an integer mu) for the timing card. zero_model=True forces Lam = 0 (self-test of the R statistic)."""
    ks = sorted(int(k) for k in ks)
    K = max(ks) if ks else 0
    mu = float(mu)
    ages_all, A = eval_ages(mu, ks)
    fl, ce, w = _ref_ages(mu)
    edges = list(params["rho_bin_edges"])
    out = {"mu_frames": mu, "ages": A, "n_rows": 0, "bias_ms_before": {}, "bias_ms_after": {}, "n_by_age": {},
           "R": none_iv(level, "no evaluation rows"), "rms_px_before": NAN, "rms_px_after": NAN,
           "rms_reduction": none_iv(level, "no evaluation rows"), "bias_pooled_ms_before": NAN,
           "bias_pooled_ms_after": NAN, "transfer": None, "stamps_ms": {}, "bias_ms_all": {}}
    ok = sorted([r for r in results if r.get("ok")], key=lambda r: r["rec"])
    if not ok:
        return out
    if mu < 0 or ce > K or (ce != 0 and ce not in ks) or (fl != 0 and fl not in ks):
        why = "internal delay {:g} frames is not a probed age (lags {})".format(mu, ks)
        out["R"] = none_iv(level, why)
        out["rms_reduction"] = none_iv(level, why)
        out["why"] = why
        return out
    preps = {r["rec"]: prepare_eval(r.get("eval_rows"), mu, ages_all, A, r["meta"]["interval_ms"], edges)
             for r in ok}
    sums = {r["rec"]: r.get("lam_sums") or {} for r in ok}
    recs = [r["rec"] for r in ok]
    fit_cache, app_cache = {}, {}

    def fitter(kind):
        def fit(train):
            key = (kind, tuple(train))
            if key not in fit_cache:
                fit_cache[key] = fit_model(kind, train, sums, ks, K, params)
            return fit_cache[key]
        return fit

    def apply(model, rec):
        key = (model["kind"], model["train"], rec)
        if key not in app_cache:
            app_cache[key] = apply_model(model, preps.get(rec))
        return app_cache[key]

    nA = len(ages_all)
    idxA = [ages_all.index(a) for a in A]
    kind = "zero" if zero_model else "table"
    fit = fitter(kind)
    cf = dict(level=level, n_folds=int(n_folds), seed=int(seed))
    jR = _cf.crossfit_jackknife(recs, fit, apply, lambda res: _stat_R(_totals(res["by_rec"], nA), idxA), **cf)
    jM = _cf.crossfit_jackknife(recs, fit, apply, lambda res: _stat_rms(_totals(res["by_rec"], nA), idxA), **cf)
    tot = _totals(jR["full_results"], nA)
    n_rows = int(tot["n"][idxA].sum())
    out["n_rows"] = n_rows
    out["R"] = clean_iv(jR, n=n_rows)
    out["rms_reduction"] = clean_iv(jM, n=n_rows)
    rb, ra = _rms(tot, idxA)
    out["rms_px_before"], out["rms_px_after"] = rb, ra
    with np.errstate(all="ignore"):
        nsum = float(tot["n"][idxA].sum())
        out["bias_pooled_ms_before"] = float(tot["S_before"][idxA].sum() / nsum) if nsum > 0 else NAN
        out["bias_pooled_ms_after"] = float(tot["S_after"][idxA].sum() / nsum) if nsum > 0 else NAN
        for a in A:
            i = ages_all.index(a)
            n = float(tot["n"][i])
            out["n_by_age"][str(a)] = int(n)
            out["bias_ms_before"][str(a)] = float(tot["S_before"][i] / n) if n > 0 else NAN
            out["bias_ms_after"][str(a)] = float(tot["S_after"][i] / n) if n > 0 else NAN
            nc = float(tot["n_corr"][i])
            out["stamps_ms"][str(a)] = float(tot["stamp"][i] / nc) if nc > 0 else NAN
        for a in ages_all:
            out["bias_ms_all"][str(a)] = (0.0 if (w == 0.0 and a == fl) else out["bias_ms_before"].get(str(a), NAN))
    # transfer (exploratory): Lam pooled over ages 1 and 2, applied to ages 3..K
    tA = [a for a in A if a >= 3]
    if not zero_model and 1 in ks and 2 in ks and tA:
        idxT = [ages_all.index(a) for a in tA]
        fitT = fitter("transfer")
        tR = _cf.crossfit_jackknife(recs, fitT, apply, lambda res: _stat_R(_totals(res["by_rec"], nA), idxT), **cf)
        tM = _cf.crossfit_jackknife(recs, fitT, apply, lambda res: _stat_rms(_totals(res["by_rec"], nA), idxT), **cf)
        nT = int(_totals(tR["full_results"], nA)["n"][idxT].sum())
        out["transfer"] = {"ages": tA, "R": clean_iv(tR, n=nT), "rms_reduction": clean_iv(tM, n=nT)}
    return out


# ----------------------------------------------------------------------------------------------- per cell
def _lag_per_frame(bias_all):
    """Mean over consecutive probed ages of (B(b) - B(a)) / (b - a), before correction (ms per extra frame)."""
    ages = sorted(int(a) for a in bias_all)
    vals = []
    for a, b in zip(ages[:-1], ages[1:]):
        x, y = bias_all[str(a)], bias_all[str(b)]
        if np.isfinite(x) and np.isfinite(y):
            vals.append((y - x) / (b - a))
    return float(np.mean(vals)) if vals else NAN


def diag_sum(results):
    """Key-wise sums of the per-recording diag counts (nested dicts summed key-wise)."""
    tot = {}
    for r in results:
        for key, v in sorted((r.get("diag") or {}).items()):
            if isinstance(v, dict):
                sub = tot.setdefault(key, {})
                for kk, vv in sorted(v.items()):
                    sub[kk] = sub.get(kk, 0) + int(vv)
            else:
                tot[key] = tot.get(key, 0) + int(v)
    return tot


def _one(values):
    vals = sorted(set(values))
    return vals[0] if len(vals) == 1 else vals


def summarize_cell(cell, results, cfg):
    """One 'cells' entry of xcal.json (contract section 5) from all worker results of a cell (failed ones included,
    they are listed and excluded). cfg from cell_config."""
    level, params = cfg["level"], cfg["params"]
    ok = sorted([r for r in results if r.get("ok")], key=lambda r: r["rec"])
    failed = sorted([r for r in results if not r.get("ok")], key=lambda r: str(r.get("rec")))
    notes = []
    ks = sorted({int(k) for r in ok for k in r["meta"]["ks"]})
    if ok and len({tuple(r["meta"]["ks"]) for r in ok}) > 1:
        notes.append("recordings differ in their probed lags; the union {} is used".format(ks))
    ivs = [float(r["meta"]["interval_ms"]) for r in ok]
    T = float(np.median(ivs)) if ivs else NAN
    if ivs and max(ivs) - min(ivs) > 1.0:
        notes.append("frame intervals differ across recordings ({:.3f}-{:.3f} ms); the median is used for mu_hat"
                     .format(min(ivs), max(ivs)))
    mu_cfg = cfg.get("mu_frames_config")
    mu = 0.0 if mu_cfg is None else float(mu_cfg)
    if mu_cfg is None:
        notes.append("cell not in criteria correction_internal_delay_frames: the correction uses mu = 0")
    elif cfg.get("mu_source") == "explore_config":
        notes.append("cell not in criteria correction_internal_delay_frames: the correction uses mu = {:g} frames "
                     "from the explore config (analysis_cells internal_delay_frames)".format(mu))
    out = {"dataset": cfg["dataset"], "host": cfg["host"],
           "mode": _one([r["meta"]["mode"] for r in ok]) if ok else None,
           "interval_ms": T, "stride": _one([r["meta"]["stride"] for r in ok]) if ok else None, "ks": ks,
           "n_recordings": len(ok),
           "failed_recordings": [{"rec": str(r.get("rec")), "error": _last_line(r.get("error")),
                                  "traceback": str(r.get("error") or "")[-4000:]} for r in failed],
           "role": cfg["role"]}
    lam_hat = {}
    for est, cols in sorted(LAM_COLS.items()):
        blk = {}
        for k in ks:
            blk["k%d" % k] = {"fast": ratio_iv(ok, "lam_sums", "k%d|fast" % k, cols, level),
                              "moving": ratio_iv(ok, "lam_sums", "k%d|moving" % k, cols, level),
                              "bins": [ratio_iv(ok, "lam_sums", "k%d|bin%d" % (k, b), cols, level)
                                       for b in range(len(params["rho_bin_edges"]))]}
        lam_hat[est] = blk
    out["lambda_hat"] = lam_hat
    # G1 and G3 statistics of criteria version 2 (contract 3.4 B and C): detection boxes, label-associated
    for name, cols in sorted(TRUST_COLS.items()):
        out[name] = {"k%d" % k: ratio_iv(ok, "label_det_sums", "k%d|fast" % k, cols, level) for k in ks}
    out["sync_lag_det_ms"] = mean_iv(ok, "label_det_sums", "sync_lag", level)
    # version-1 readout reference (p11.analysis.measure rows: the probes' readout at the current label's cell)
    out["lambda_lab"] = {"k%d" % k: {"fast": ratio_iv(ok, "label_sums", "k%d|fast" % k, (0, 1, 2), level),
                                     "fast_or_small": ratio_iv(ok, "label_sums", "k%d|fast_or_small" % k, (0, 1, 2),
                                                               level)} for k in ks}
    out["latency_lab_ms"] = {"k%d" % k: mean_iv(ok, "label_sums", "lat|k%d|fast" % k, level) for k in ks}
    out["sync_lag_ms"] = mean_iv(ok, "label_sums", "sync_lag", level)
    out["internal_delay"] = delay_block(ok, ks, T, mu_cfg, level)
    corr = correction_block(ok, ks, mu, params, level, cfg.get("n_folds", 2), cfg.get("seed", 20261124))
    stamps, bias_all = corr.pop("stamps_ms"), corr.pop("bias_ms_all")
    out["correction"] = corr
    idl = out["internal_delay"]
    mh = idl["mu_hat_ms"]
    if idl["available"] and mh["status"] == "ok" and np.isfinite(mh["est"]):
        delay_card = {"ms": mh["est"], "frames": mh["est"] / T if T > 0 else NAN, "source": "mu_hat"}
    elif mu_cfg is not None:
        delay_card = {"ms": mu * T, "frames": mu, "source": "config" if not idl["available"] else
                      "config (mu_hat {})".format(mh["status"])}
    else:
        delay_card = {"ms": NAN, "frames": NAN, "source": "none"}
    iv_blk = lam_hat.get("iv", {})
    out["timing_card"] = {
        "internal_delay": delay_card,
        "frame_trust": {kk: {"fast": v["fast"]["est"], "moving": v["moving"]["est"],
                             "bins": [b["est"] for b in v["bins"]]} for kk, v in iv_blk.items()},
        "lambda_lab_det": {kk: v["est"] for kk, v in out["lambda_lab_det"].items()},
        "sync_lead_det_ms": -out["sync_lag_det_ms"]["est"],
        "lambda_lab": {kk: v["fast"]["est"] for kk, v in out["lambda_lab"].items()},
        "inherited_latency_ms": {kk: v["est"] for kk, v in out["latency_lab_ms"].items()},
        "sync_lead_ms": -out["sync_lag_ms"]["est"],
        "lag_per_extra_frame_ms": _lag_per_frame(bias_all),
        "stamps": stamps,
    }
    if ok and all(int(r["meta"]["stride"]) == 1 for r in ok) and any(r.get("lam_sums_emul2") for r in ok):
        out["stride_emulation"] = {"k%d" % k: {"stride1": iv_blk["k%d" % k]["fast"],
                                               "stride2": ratio_iv(ok, "lam_sums_emul2", "k%d|fast" % k, (0, 1, 2),
                                                                   level)} for k in ks}
    else:
        out["stride_emulation"] = None
    out["diag"] = diag_sum(ok)
    out["notes"] = notes
    return out


def _last_line(text):
    lines = [x for x in str(text or "").splitlines() if x.strip()]
    return lines[-1].strip() if lines else ""
