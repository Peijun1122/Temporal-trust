"""AP recovery of the label-free box correction on stale frames (xap; exploratory analysis of the xcal pilot, not a
gate): how much detection accuracy (mAP, AP50) the cross-fitted correction of xcal/timing.py recovers when a detector
runs on frames that are always a frames old.

Run through the script (this module does no I/O):
  python xscripts/xap_run.py [--cells a,b] [--explore-config config/explore.yaml]
         [--criteria config/xcal_criteria.yaml] [--out DIR] [--workers N] [--registration DIR]
         [--no-registration-check]

Scenario: a detector runs on a stream whose frames are always a frames old, the lag-a pass of a shard (persistent
shards: stream a; a = 0 is the synchronous pass). Per analysis cell, recording and probed age a in {0} + ks:
 1. Detections: the age-a pass of det_* (det_arm, det_k), the selection of the AP by frame age of xcal.monitor.
 2. Tracks: the age-a detections with det_score >= score_min, de-duplicated class-agnostically at dedupe_iou and linked
    over the decision sequence of contract 3.1 (decision times with the sync pass, ordered by (lab_us, t); a decision
    time without the age-a pass has no detection there) with track_gate_by_stride, max_log_size_ratio and max_gap:
    xcal.tracks.sync_detections, link and speeds on the age-a pass, exactly as the sync tracks are built (age_track).
    vA = (c[n-1] - c[n-2]) / (t[n-1] - t[n-2]) px/ms with the regularity rule of contract 3.1.
 3. Frame trust: Lam[k][b] = xcal.timing.fit_model('table', ...) from the label-free lambda sums lam_sums of contract
    3.3 (key k<k>|bin<b>; below min_bin_rows rows or den <= 0 the pooled k<k>|moving value, unusable: 0; clipped to
    lambda_clip; Lam[0] = 0) of the recordings of the OTHER fold: p11.crossfit.crossfit over the sorted recordings of
    the cell with the fold assignment and seed of xcal.timing.correction_block (criteria statistics.crossfit n_folds,
    seed; p11.crossfit.fold_map). lam_sums_shard computes the sums as xcal.timing.recording_stats does (sync tracks,
    leave-current-out speeds, motion-gated lag partners of contract 3.2). F(k, b) = Lam[k][b] k, F(0, b) = 0, linear
    between the neighbouring integer ages for a fractional age (xcal.timing.apply_model, kind 'table').
 4. Correction: every age-a detection with vA gets the centre c_hat = c + (F(a, b_a) - F(mu, b_mu)) T vA with its box
    size kept; b_a = bin of a |vA| T / s_hat and b_mu = bin of mu |vA| T / s_hat on rho_bin_edges (xcal.timing.rho_bins;
    below the first edge: bin 0), s_hat = sqrt(w h) of the detection, T = frame interval (ms). Detections without vA
    stay as they are. mu (frames) = criteria correction_internal_delay_frames[cell], else the explore config's
    analysis_cells[cell].internal_delay_frames, else 0 (internal_delay returns the source). Steps 1-4 never read a label
    object: they run on label_free_view(sh) (meta, det_* and the decision clock lab_us, lab_frame_us, lab_frame_idx).
 5. AP: xcal.monitor.ap_tables (decision times stored for every probed pass, apeval.image_items with the dataset's AP
    filter, apeval.match_tables) on the shard, and on the shard with the corrected det_box; per cell
    xcal.monitor.merge_tables over the recordings in sorted order (merge_cell) and xcal.monitor.ap_jackknife: mAP and
    AP50 with the delete-one-recording jackknife-t of xmon (zero weights, xcal.monitor.values_iv), and the jackknife of
    after - before from the paired leave-one-out values. The jackknife holds each recording's Lam at the full-data
    cross-fit (no refit per deletion: one recording moves a table pooled over the other fold by a small amount, and a
    refit would repeat the AP matching of half the recordings for every deletion).
 6. Recovered fraction, for a != mu when mu is a probed integer age: (AP_after(a) - AP_before(a)) /
    (AP_before(mu) - AP_before(a)), only when AP_before(mu) - AP_before(a) >= 0.5 points (MIN_GAP; else status n/a);
    its jackknife interval needs that gap in every deletion.
 7. Variants of step 4 (version 2, fixed before any run of it, 2026-11-27): 'v1' is steps 1-4 above (the frozen
    version 1, bit-identical). 'support' corrects only detections whose frame-trust entries lie inside the support of
    the fitted table: x |vA| T / s_hat >= the first rho bin edge for x = a and x = mu when above 0, because rows below
    that edge never enter the fit (xcal.timing: "rows below the first edge never enter a fit"); version 1 used the
    bin-0 value there. 'smooth_support' is 'support' with vM, the causal least-squares speed over up to SMOOTH_POINTS
    earlier detections of the track (n-1, n-2, ...; consecutive and regular as in xcal.tracks.speeds; equal to vA
    with two), in place of vA in the bins and the shift: vA, built as an instrument with noise independent of vB, has
    the noise of one centre difference, and the shift multiplies it by about a frames. Steps 5 and 6 run per variant.

Library calls (xscripts/xap_run.py drives them with a process pool; tests/selftest_xap.py in-process):
    s = aprec.settings(criteria, dataset)                     # params, st, n_folds, seed, level
    mu, source = aprec.internal_delay(cell, criteria, analysis_cells[cell])
    r1 = aprec.lam_sums_shard(sh, s["params"])                # pass 1 per recording (label-free)
    fm = aprec.fold_models({rec: r1["lam_sums"]}, ks, s["params"], s["n_folds"], s["seed"])
    r2 = aprec.recording_ap(sh, s["params"], s["st"], fm["by_rec"][rec]["Lam"], mu)   # pass 2 per recording
    merged = aprec.merge_cell([r2, ...]); ap = {key: xcal.monitor.ap_jackknife(t) for key, t in merged.items()}
    doc = aprec.cell_summary([r2, ...], ap, mu, s["level"])
Units: px of the evaluation grid, ms, ages in frame intervals; det_box xyxy; AP values are fractions (points = x100).
numpy only (and p11, xcal), Python 3.8 compatible.
"""
import math

import numpy as np

from p11 import analysis as _A
from p11 import apeval
from p11 import crossfit as _cf
from p11 import schema as _schema

from . import monitor as _mon
from . import timing as _tm
from . import tracks as _tr

CRITERIA_SCHEMA = _tm.CRITERIA_SCHEMA  # criteria version 2 (xcal.criteria.v2), as xcal_run.py and xmon_run.py read
SCHEMA = "xap.v2"
SYNC, LAG = _schema.ARMS["sync"], _schema.ARMS["lag"]
CLOCK_KEYS = ("lab_us", "lab_frame_us", "lab_frame_idx")  # decision clock: times of the label indices, not labels
FREE_KEYS = tuple(_tm.DET_KEYS) + CLOCK_KEYS  # the only shard keys steps 1-4 read (with meta)
AP_KEYS = tuple(_mon.DET_KEYS) + tuple(_mon.LAB_KEYS)  # pass 2: steps 1-4 and the AP tables of xcal.monitor
AP_METRICS = _mon.AP_METRICS
VARIANTS = ("v1", "support", "smooth_support")  # step 7
SMOOTH_POINTS = 4  # smooth_support: at most this many earlier detections in the causal least-squares speed
STATES = ("before", "after") + tuple("after_" + v for v in VARIANTS[1:])


def state_of(variant):
    """The table state of a variant's corrected boxes: 'after' for v1 (version 1's name), else 'after_<variant>'."""
    if variant not in VARIANTS:
        raise ValueError("unknown xap variant {!r} (one of {})".format(variant, ", ".join(VARIANTS)))
    return "after" if variant == "v1" else "after_" + variant
MIN_GAP = 0.005  # 0.5 AP points (AP values are fractions)
NAN = float("nan")


# ----------------------------------------------------------------------------------------------- settings
def settings(criteria, dataset):
    """Per dataset: params (xcal.timing.make_params), st (xcal.monitor.settings), n_folds and seed of the cross-fit
    (criteria statistics.crossfit, the defaults of xcal.timing.cell_config) and the interval level. KeyError or
    ValueError for a missing or bad criteria key."""
    cf = (criteria.get("statistics") or {}).get("crossfit") or {}
    return dict(params=_tm.make_params(criteria, dataset), st=_mon.settings(criteria, dataset),
                n_folds=int(cf.get("n_folds", 2)), seed=int(cf.get("seed", 20261124)),
                level=float(criteria["statistics"]["level"]))


def internal_delay(cell, criteria, analysis_cell=None):
    """(mu in frames, source) of a cell: criteria correction_internal_delay_frames[cell] ('criteria'), else the explore
    config's analysis_cells[cell].internal_delay_frames ('explore_config'), else 0 ('default'). ValueError for a value
    that is not a finite number >= 0."""
    table = (criteria or {}).get("correction_internal_delay_frames") or {}
    if table.get(cell) is not None:
        val, src = table[cell], "criteria"
    elif isinstance(analysis_cell, dict) and analysis_cell.get("internal_delay_frames") is not None:
        val, src = analysis_cell["internal_delay_frames"], "explore_config"
    else:
        return 0.0, "default"
    try:
        mu = float(val)
    except (TypeError, ValueError):
        raise ValueError("internal delay of {} ({}) is not a number: {!r}".format(cell, src, val))
    if not (math.isfinite(mu) and mu >= 0.0):
        raise ValueError("internal delay of {} ({}) must be a finite number >= 0, got {!r}".format(cell, src, val))
    return mu, src


def mu_problem(mu, ks):
    """None when the correction can refer to age mu with the probed lags ks, else the reason (the rule of
    xcal.timing.correction_block: mu >= 0, its floor and ceil ages probed, age 0 being the sync pass)."""
    ks = sorted(set(int(k) for k in ks))
    K = max(ks) if ks else 0
    fl, ce, _ = _tm._ref_ages(mu)
    if mu < 0 or ce > K or (ce != 0 and ce not in ks) or (fl != 0 and fl not in ks):
        return "internal delay {:g} frames is not a probed age (lags {})".format(float(mu), ks)
    return None


def reference_age(mu, ages):
    """The integer age mu when it is one of the probed ages (the recovered fraction refers to it), else None."""
    mu = float(mu)
    a = int(round(mu))
    return a if abs(mu - a) < 1e-9 and a in set(int(x) for x in ages) else None


# ----------------------------------------------------------------------------------------------- steps 1-4
def label_free_view(sh):
    """The shard as steps 1-4 see it: meta, det_* and the decision clock (lab_us, lab_frame_us, lab_frame_idx). Every
    label object (lab_box, lab_cls, lab_row, lab_t_idx, lab_track, lab_eval, lab_ign_*, ...) and every candidate row
    is left out, so nothing downstream can read a label."""
    return dict((k, sh[k]) for k in ("meta",) + FREE_KEYS if k in sh)


def pass_key(age):
    """(arm code, k) of the age-a pass: (sync, 0) for a = 0, else (lag, a) (persistent shards: stream a)."""
    return (SYNC, 0) if int(age) == 0 else (LAG, int(age))


def _clock(sh):
    """(P, seq, T, stride, lab_us) of a label-free shard view (contract 3.1 notation)."""
    P = _tr.pass_rows(sh)
    seq = _tr.decision_sequence(sh, P)
    if not len(seq):
        raise ValueError("no sync pass stored in det_frames")
    return P, seq, _tm.interval_ms(sh), _tm.shard_stride(sh, seq)[0], np.asarray(sh["lab_us"]).astype(np.int64)


def _det_arrays(sh):
    missing = [k for k in _tm.DET_KEYS if k not in sh]
    if missing:
        raise ValueError("shard has no {} (probe run without --dets?): xap needs the stored passes".format(
            ", ".join(missing)))
    return (np.asarray(sh["det_box"], dtype=np.float64).reshape(-1, 4),
            np.asarray(sh["det_score"], dtype=np.float64).reshape(-1))


def _track(P, seq, det_box, det_score, lab_us, T, stride, params):
    """De-duplicated detections of the (SYNC, 0) entries of P, their track ids and speeds (contract 3.1)."""
    S = _tr.sync_detections(P, seq, det_box, det_score, params["score_min"], params["dedupe_iou"])
    S["track"] = _tr.link(lab_us[seq], S["pos"], S["box"], _tr.track_gate(stride, params["gate_by_stride"]),
                          params["max_log_size_ratio"], params["max_gap"])
    t_det = lab_us[S["t_idx"]].astype(np.float64) / 1000.0
    return S, _tr.speeds(S["pos"], S["track"], S["c"], t_det, stride, T)


def lam_sums_shard(sh, params):
    """Pass 1 of one recording (step 3 input): the label-free lambda sums of contract 3.3, computed on
    label_free_view(sh) exactly as xcal.timing.recording_stats computes its lam_sums (sync tracks and speeds, the
    motion-gated lag partners of contract 3.2, xcal.timing.lam_sums). Returns {'lam_sums': {key: [num_iv, den_iv,
    n_iv, num_sym, den_sym, n_sym]}, 'meta': {interval_ms, stride, mode, ks}, 'diag': counts}. Raises on a bad shard
    (the caller catches)."""
    sh = label_free_view(sh)
    det_box, det_score = _det_arrays(sh)
    P, seq, T, stride, lab_us = _clock(sh)
    ks = sorted({int(k) for g in P.values() for (a, k) in g if a == LAG and k >= 1})
    if not ks:
        raise ValueError("no lag pass stored in det_frames")
    S, V = _track(P, seq, det_box, det_score, lab_us, T, stride, params)
    det_c = _tr.centres(det_box)
    gate = params["partner_match"]
    ck, diag = {}, {"n_decisions": int(len(seq)), "n_sync_dets": int(S["n_all"]), "n_dedup": int(len(S["pos"])),
                    "n_tracks": int(len(set(S["track"].tolist()))),
                    "n_with_vA": int(np.isfinite(V["vA"]).all(1).sum())}
    for k in ks:
        j, _ = _tr.match_pass(P, seq, S, V["vS"], det_box, det_score, (LAG, k), k, T, gate,
                              gate["fallback_iou"]["lag"], params["partner_score_min"], params["dedupe_iou"])
        c = np.full((len(S["pos"]), 2), np.nan)
        c[j >= 0] = det_c[j[j >= 0]]
        ck[k] = c
        diag["n_pairs_k%d" % k] = int((j >= 0).sum())
    lam = _tm.lam_sums(S["c"], ck, V["vA"], V["vB"], V["vS"], S["s"], T, ks, params)
    meta = {"interval_ms": float(T), "stride": int(stride), "mode": _tm.shard_mode(sh["meta"]),
            "ks": [int(k) for k in ks]}
    return {"lam_sums": lam, "meta": meta, "diag": diag}


def causal_slope(pos, track, c, t_ms, stride, interval_ms, m=SMOOTH_POINTS):
    """Step 7 (smooth_support): per detection the least-squares speed (px/ms) of the centres over the earlier
    detections n-1, n-2, ... of its track: at most m of them, consecutive in the decision sequence, every pair regular
    in time by the rule of xcal.tracks.speeds (|dt| <= (|dn| + 0.5) stride T, same sign, both non-zero); the
    detection itself is never used. Rows with fewer than two such detections are nan; with exactly two it equals vA."""
    pos = np.asarray(pos, dtype=np.int64).reshape(-1)
    track = np.asarray(track, dtype=np.int64).reshape(-1)
    c = np.asarray(c, dtype=np.float64).reshape(-1, 2)
    t = np.asarray(t_ms, dtype=np.float64).reshape(-1)
    D = len(pos)
    out = np.full((D, 2), np.nan)
    if not D:
        return out
    lim = float(stride) * float(interval_ms)
    idx = dict(((int(tr), int(p)), d) for d, (tr, p) in enumerate(zip(track, pos)))

    def reg(i, j):
        dp = int(pos[i]) - int(pos[j])
        dt = float(t[i] - t[j])
        if dp == 0 or dt == 0.0 or (dp > 0) != (dt > 0.0):
            return False
        return abs(dt) <= (abs(dp) + 0.5) * lim

    for d in range(D):
        tr, n = int(track[d]), int(pos[d])
        ids = []
        for back in range(1, int(m) + 1):
            q = idx.get((tr, n - back))
            if q is None or not all(reg(q, r) for r in ids):
                break
            ids.append(q)
        if len(ids) < 2:
            continue
        tq = t[ids] - t[ids].mean()
        den = float((tq ** 2).sum())
        if den > 0.0:
            out[d] = (tq[:, None] * (c[ids] - c[ids].mean(0))).sum(0) / den
    return out


def in_support(age, mu, v, s_hat, T, edge0):
    """Step 7 (support): True where every frame-trust entry of the step-4 shift lies inside the support of the fitted
    table, x |v| T / s_hat >= edge0 (the first rho bin edge) for x = age and x = mu when above 0; False without a
    finite speed or size."""
    v = np.asarray(v, dtype=np.float64).reshape(-1, 2)
    s = np.asarray(s_hat, dtype=np.float64).reshape(-1)
    vn = np.sqrt((v ** 2).sum(1))
    ok = np.isfinite(vn) & np.isfinite(s) & (s > 0)
    with np.errstate(all="ignore"):
        for x in (float(age), float(mu)):
            if x > 0:
                ok &= (x * vn * float(T) / s) >= float(edge0)
    return ok


def age_track(sh, params, age, clock=None):
    """Step 2: label-free tracks of the age-a detections, built as the sync tracks are (xcal.tracks.sync_detections,
    link, speeds) with the age-a pass in place of the sync pass, over the decision sequence of contract 3.1. Returns
    the dict of xcal.tracks.sync_detections (pos, t_idx, row = det row, box, score, c, s, start) plus 'track', 'vA'
    (px/ms, nan rows without a causal speed) and 'vM' (causal_slope, step 7). clock = _clock(label_free_view(sh))
    when given."""
    sh = label_free_view(sh)
    det_box, det_score = _det_arrays(sh)
    P, seq, T, stride, lab_us = _clock(sh) if clock is None else clock
    key = pass_key(age)
    Pa = dict((int(t), {(SYNC, 0): P[int(t)][key]} if key in P[int(t)] else {}) for t in seq)
    S, V = _track(Pa, seq, det_box, det_score, lab_us, T, stride, params)
    S["vA"] = V["vA"]
    S["vM"] = causal_slope(S["pos"], S["track"], S["c"], lab_us[S["t_idx"]].astype(np.float64) / 1000.0, stride, T)
    return S


def frame_shift(Lam, age, mu, vA, s_hat, T, edges):
    """Step 4 per detection: (F(age, b_age) - F(mu, b_mu), b_age, b_mu) with F(k, b) = Lam[k][b] k, the fractional mu
    interpolated between floor and ceil, b_x = bin of x |vA| T / s_hat on edges (below the first edge or not finite:
    bin 0), as xcal.timing.prepare_eval and apply_model (kind 'table') compute them. The centre shift is
    (F(age, b_age) - F(mu, b_mu)) T vA px."""
    Lam = np.asarray(Lam, dtype=np.float64)
    vA = np.asarray(vA, dtype=np.float64).reshape(-1, 2)
    s_hat = np.asarray(s_hat, dtype=np.float64).reshape(-1)
    nb = len(edges)
    vn = np.sqrt((vA ** 2).sum(1))
    with np.errstate(all="ignore"):
        ba = np.clip(_tm.rho_bins(int(age) * vn * T / s_hat, edges), 0, nb - 1)
        bm = np.clip(_tm.rho_bins(float(mu) * vn * T / s_hat, edges), 0, nb - 1)
    fl, ce, w = _tm._ref_ages(mu)
    Fa = Lam[int(age), ba] * int(age)
    Fm = (1.0 - w) * Lam[fl, bm] * fl + w * Lam[ce, bm] * ce
    return Fa - Fm, ba, bm


def correct_boxes(sh, params, Lam, mu, ages, variant="v1", tracks=None):
    """Steps 1-4 (step 7 for the variant) of one recording on label_free_view(sh). Returns (det_box after the
    correction: a copy in the dtype of det_box in which the rows of every corrected age-a detection are moved by the
    step-4 shift, box size kept; every other row unchanged, {age: {'row' (det rows of the tracked detections), 't_idx',
    'has' (corrected: speed present, and inside the support for support and smooth_support), 'shift_px' (n, 2), 'dF'
    (F(a, b_a) - F(mu, b_mu), 0 where not corrected)}}). tracks = {age: age_track(...)} reuses tracks already built."""
    state_of(variant)
    sh = label_free_view(sh)
    clock = _clock(sh)
    T = clock[2]
    det_box = np.asarray(sh["det_box"])
    out4 = np.array(det_box, copy=True).reshape(-1, 4)  # keeps the dtype of det_box: untouched rows stay bit-equal
    base = np.asarray(det_box, dtype=np.float64).reshape(-1, 4)
    edges = params["rho_bin_edges"]
    info = {}
    for a in ages:
        S = tracks[int(a)] if tracks is not None else age_track(sh, params, a, clock=clock)
        vA = S["vM"] if variant == "smooth_support" else S["vA"]
        s_hat = S["s"]
        has = np.isfinite(vA).all(1) & np.isfinite(s_hat) & (s_hat > 0)
        if variant != "v1":
            has &= in_support(a, mu, vA, s_hat, T, edges[0])
        dF, _, _ = frame_shift(Lam, a, mu, vA, s_hat, T, edges)
        dF = np.where(has, dF, 0.0)
        shift = (dF * T)[:, None] * np.where(has[:, None], vA, 0.0)
        rows = S["row"]
        if has.any():
            out4[rows[has]] = base[rows[has]] + np.concatenate([shift[has], shift[has]], 1)
        info[int(a)] = {"row": rows, "t_idx": S["t_idx"], "has": has, "shift_px": shift, "dF": dF}
    return out4.reshape(det_box.shape), info


# ----------------------------------------------------------------------------------------------- pass 2 (step 5)
def ap_ages_frames(sh, ks):
    """(ages, decision times) of xcal.monitor.ap_tables: age 0 and every probed lag whose pass is stored, and the
    decision times stored for every one of these passes (apeval.common_frames)."""
    if "det_t_idx" not in sh or "det_frames" not in sh:
        return [], set()
    fr = np.asarray(sh["det_frames"]).reshape(-1, 3)
    present = set((int(a), int(k)) for _, a, k in fr)
    if (SYNC, 0) not in present:
        return [], set()
    ages = [0] + [int(k) for k in ks if (LAG, int(k)) in present]
    passes = [("sync", 0)] + [("lag", a) for a in ages[1:]]
    return ages, set(t for _, t in apeval.common_frames([sh], passes))


def recording_ap(sh, params, st, Lam, mu, rec=None, variants=VARIANTS):
    """Pass 2 of one recording: the AP tables of xcal.monitor.ap_tables before and after the correction of every
    variant (steps 1-5 and 7; the age-a tracks are built once) and per variant and age the counts on the AP decision
    times: n_dets (age-a detections), n_tracked (tracked: score >= score_min, de-duplicated), n_corrected (moved),
    sum_shift_px (sum of |shift|) and sum_stamp_ms (sum of (F(a, b_a) - F(mu, b_mu)) T over the corrected ones). Lam
    None: no correction (every tables_after* None). Returns {'rec', 'ages', 'tables_before', 'tables_after' (v1),
    'tables_after_<variant>' (the others), 'counts' (v1), 'counts_variants' ({variant: counts}), 'ap_info'}; raises on
    a bad shard (the caller catches)."""
    rec = _A.canonical_rec(str(sh["meta"]["rec"])) if rec is None else rec
    variants = [v for v in VARIANTS if v in set(variants)]
    ks = _mon.shard_ks(sh)
    ages, times = ap_ages_frames(sh, ks)
    before, info = _mon.ap_tables(sh, ks, st, [])
    tarr = np.asarray(sorted(times), dtype=np.int64)
    det_t = np.asarray(sh["det_t_idx"]).astype(np.int64).reshape(-1)
    arm = np.asarray(sh["det_arm"]).astype(np.int64).reshape(-1)
    kk = np.asarray(sh["det_k"]).astype(np.int64).reshape(-1)
    in_ap = np.isin(det_t, tarr)
    out = {"rec": rec, "ages": [int(a) for a in ages], "tables_before": before, "ap_info": info,
           "counts_variants": {}}
    base = {}
    for a in ages:
        code, k = pass_key(a)
        base[int(a)] = {"n_dets": int(((arm == code) & (kk == k) & in_ap).sum()), "n_tracked": 0,
                        "n_corrected": 0, "sum_shift_px": 0.0, "sum_stamp_ms": 0.0}
    for v in variants:
        out["counts_variants"][v] = dict((a, dict(c)) for a, c in base.items())
        out["tables_" + state_of(v)] = None
    if Lam is not None and ages:
        view = label_free_view(sh)
        clock = _clock(view)
        T = clock[2]
        tracks = dict((int(a), age_track(view, params, a, clock=clock)) for a in ages)
        for v in variants:
            box_after, per = correct_boxes(sh, params, Lam, mu, ages, variant=v, tracks=tracks)
            out["tables_" + state_of(v)], _ = _mon.ap_tables(dict(sh, det_box=box_after), ks, st, [])
            for a in ages:
                p = per[int(a)]
                sel = np.isin(np.asarray(p["t_idx"], dtype=np.int64), tarr)
                hs = sel & p["has"]
                out["counts_variants"][v][int(a)].update(
                    n_tracked=int(sel.sum()), n_corrected=int(hs.sum()),
                    sum_shift_px=float(np.sqrt((p["shift_px"][hs] ** 2).sum(1)).sum()),
                    sum_stamp_ms=float(p["dF"][hs].sum() * T))
    out["tables_after"] = out.get("tables_after")
    out["counts"] = out["counts_variants"].get("v1") or dict((a, dict(c)) for a, c in base.items())
    return out


# ----------------------------------------------------------------------------------------------- per cell
def fold_models(lam_by_rec, ks, params, n_folds=2, seed=20261124):
    """Step 3: cross-fitted frame-trust tables. p11.crossfit.crossfit over the sorted recordings with fit(train) =
    xcal.timing.fit_model('table', train, lam_by_rec, ks, K, params) and the fold assignment of
    xcal.timing.correction_block (p11.crossfit.fold_map(recordings, n_folds, seed)). Returns {'by_rec': {rec: model of
    its fold}, 'folds': {rec: fold}, 'train': {fold: training recordings}, 'models': {fold: model}}; model['Lam'] is
    the (K + 1, number of bins) table of the recordings of that fold, fitted on the other folds only."""
    recs = sorted(lam_by_rec)
    ks = sorted(set(int(k) for k in ks))
    K = max(ks) if ks else 0

    def fit(train):
        return _tm.fit_model("table", train, lam_by_rec, ks, K, params)
    res = _cf.crossfit(recs, fit, lambda model, rec: model, n_folds=int(n_folds), seed=int(seed))
    return {"by_rec": res["by_rec"], "folds": res["folds"], "train": res["train"], "models": res["models"]}


def crossfit_report(fm, lam_by_rec, ks, params):
    """The cross-fit of a cell for xap.json: folds, per fold the training recordings, the table Lam (rows k = 0..K,
    columns bins) and the training rows n_iv of every k<k>|bin<b> key (bins below min_bin_rows use the pooled
    k<k>|moving value)."""
    nb = len(params["rho_bin_edges"])
    out = {"folds": dict((r, int(f)) for r, f in sorted(fm["folds"].items())), "tables": {}}
    for f, model in sorted(fm["models"].items()):
        train = list(fm["train"][f])
        rows = [[int(sum(int((lam_by_rec.get(r) or {}).get("k%d|bin%d" % (k, b), [0, 0, 0])[2]) for r in train))
                 for b in range(nb)] for k in range(int(max(ks)) + 1 if ks else 1)]
        out["tables"][str(f)] = {"train": train, "Lam": np.asarray(model["Lam"]).tolist(), "train_rows": rows}
    return out


def merge_cell(recs_out):
    """{(state, age): merged tables} of a cell: xcal.monitor.merge_tables over the recordings in sorted order, for the
    states 'before' and 'after' and every age (None parts of a missing pass left out)."""
    recs_out = sorted(recs_out, key=lambda r: r["rec"])
    ages = sorted(set(int(a) for r in recs_out for a in r["ages"]))
    out = {}
    for state in STATES:
        for a in ages:
            merged = _mon.merge_tables([(r.get("tables_" + state) or {}).get("age%d" % a) for r in recs_out])
            if merged is not None:
                out[(state, a)] = merged
    return out


def _insufficient(est, level, R, why):
    return _mon.clean_iv(dict(est=est, lo=NAN, hi=NAN, se=NAN, df=max(int(R) - 1, 0), level=float(level), R=int(R),
                              n_ok=0, status="insufficient", why=why))


def recovered_fraction(before, after, ref, metric, level, min_gap=MIN_GAP):
    """Step 6 for one metric from ap_jackknife results (fractions): est = (after - before) / (ref - before) with ref =
    AP_before(mu), status n/a (est nan) when ref - before < min_gap (0.5 points); the jackknife interval comes from the
    paired leave-one-out values and needs the gap >= min_gap in every deletion. 'gap' = ref - before."""
    gap = float(ref["full"][metric]) - float(before["full"][metric])
    if not (math.isfinite(gap) and gap >= min_gap):
        return {"est": NAN, "status": "n/a", "gap": gap,
                "why": "AP_before(mu) - AP_before(a) = {:.2f} points, below {:.1f}".format(100.0 * gap,
                                                                                          100.0 * min_gap)}
    est = (float(after["full"][metric]) - float(before["full"][metric])) / gap
    R = len(before["recs"])
    if not (list(before["recs"]) == list(after["recs"]) == list(ref["recs"])):
        iv = _insufficient(est, level, R, "the ages differ in their recordings")
    else:
        g = np.asarray(ref["loo"][metric], dtype=np.float64) - np.asarray(before["loo"][metric], dtype=np.float64)
        if not bool(np.all(np.isfinite(g) & (g >= min_gap))):
            iv = _insufficient(est, level, R, "the gap falls below {:.1f} points when a recording is left out".format(
                100.0 * min_gap))
        else:
            d = np.asarray(after["loo"][metric], dtype=np.float64) - np.asarray(before["loo"][metric],
                                                                                dtype=np.float64)
            iv = _mon.values_iv(est, d / g, level)
    iv["gap"] = gap
    return iv


def metric_block(before, after, ref, metric, level):
    """One metric of one age: {'before', 'after', 'after_minus_before', 'recovered_fraction'} (IVs of
    xcal.monitor.values_iv, fractions; None where a part is missing; recovered_fraction only with ref)."""
    out = {"before": None, "after": None, "after_minus_before": None, "recovered_fraction": None}
    if before is not None:
        out["before"] = _mon.values_iv(before["full"][metric], before["loo"][metric], level)
    if after is not None:
        out["after"] = _mon.values_iv(after["full"][metric], after["loo"][metric], level)
    if before is not None and after is not None and list(before["recs"]) == list(after["recs"]):
        out["after_minus_before"] = _mon.values_iv(
            float(after["full"][metric]) - float(before["full"][metric]),
            np.asarray(after["loo"][metric], dtype=np.float64) - np.asarray(before["loo"][metric], dtype=np.float64),
            level)
    if ref is not None and before is not None and after is not None:
        out["recovered_fraction"] = recovered_fraction(before, after, ref, metric, level)
    return out


def cell_summary(recs_out, ap_results, mu, level):
    """The per-age part of a cell of xap.json from the pass-2 results of its recordings and the ap_jackknife results
    {(state, age): result}: {'reference_age', 'ages': {age: {n_dets, n_tracked, n_corrected, mean_shift_px,
    mean_stamp_ms (mean (F(a, b_a) - F(mu, b_mu)) T over the corrected detections), n_images, n_gt, n_recordings, mAP
    and AP50: metric_block (variant v1, the keys of version 1), variants: {variant: {n_corrected, mean_shift_px,
    mean_stamp_ms, mAP, AP50}} for every variant with tables}}}."""
    recs_out = sorted(recs_out, key=lambda r: r["rec"])
    ages = sorted(set(int(a) for r in recs_out for a in r["ages"]))
    ref_age = reference_age(mu, ages)
    out = {"reference_age": ref_age, "ages": {}}
    for a in ages:
        cnt = {"n_dets": 0, "n_tracked": 0, "n_corrected": 0, "sum_shift_px": 0.0, "sum_stamp_ms": 0.0}
        for r in recs_out:
            c = (r.get("counts") or {}).get(a) or (r.get("counts") or {}).get(str(a)) or {}
            for key in cnt:
                cnt[key] += c.get(key, 0)
        nc = cnt["n_corrected"]
        blk = {"n_dets": int(cnt["n_dets"]), "n_tracked": int(cnt["n_tracked"]), "n_corrected": int(nc),
               "mean_shift_px": cnt["sum_shift_px"] / nc if nc else NAN,
               "mean_stamp_ms": cnt["sum_stamp_ms"] / nc if nc else NAN}
        b, af = ap_results.get(("before", a)), ap_results.get(("after", a))
        ref = ap_results.get(("before", ref_age)) if (ref_age is not None and a != ref_age) else None
        blk.update(n_images=int(b["n_images"]) if b else 0, n_gt=float(b["n_gt"]) if b else 0.0,
                   n_recordings=len(b["recs"]) if b else 0)
        for m in AP_METRICS:
            blk[m] = metric_block(b, af, ref, m, level)
        blk["variants"] = {}
        for v in VARIANTS:
            if not any(v in (r.get("counts_variants") or {}) for r in recs_out):
                continue
            cv = {"n_corrected": 0, "sum_shift_px": 0.0, "sum_stamp_ms": 0.0}
            for r in recs_out:
                cr = (r.get("counts_variants") or {}).get(v) or {}
                c = cr.get(a) or cr.get(str(a)) or {}
                for key in cv:
                    cv[key] += c.get(key, 0)
            n = cv["n_corrected"]
            ent = {"n_corrected": int(n), "mean_shift_px": cv["sum_shift_px"] / n if n else NAN,
                   "mean_stamp_ms": cv["sum_stamp_ms"] / n if n else NAN}
            av = ap_results.get((state_of(v), a))
            for m in AP_METRICS:
                ent[m] = metric_block(b, av, ref, m, level)
            blk["variants"][v] = ent
        out["ages"][str(a)] = blk
    return out
