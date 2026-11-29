"""Baselines and ceilings of the label-free box correction (xbase; follow-up of 2026-11-27, exploratory, not a gate).

xap (xcal/aprec.py) measures how much mAP the label-free correction recovers when a detector runs on frames that are
always a frames old. xbase puts that correction next to the alternatives a referee asks for, on the same stored
shards, the same label-free tracks (aprec.age_track) and the same AP protocol (xcal.monitor.ap_tables):
  v1          the frozen xap correction (aprec.correct_boxes, variant v1): c + (F(a, b_a) - F(mu, b_mu)) T vA
  v1_lsw      v1 with a better label-free speed (added for v8): vW, the least-squares slope of the centres of up to W
              earlier detections of the track (n-1, ..., n-W; consecutive and regular as in xcal.tracks.speeds; the
              detection itself never enters), in place of vA in the bins and the shift. W is chosen per cell from
              SPEED_WINDOWS by the smallest mean one-step prediction error ((c[n] - line of the W earlier centres at
              t_n) / s_hat)^2 over the tracked detections of every age (label-free), on the recordings of the other
              fold (cross-fitted as the table). W = 2 gives vA; W = 4 the speed of aprec's smooth_support.
  lam1        constant-velocity forecasting with full frame trust, the assumption of streaming perception, and the
              training clock mu: c + (a - mu) T vA (aprec.correct_boxes with Lam = 1 for k >= 1)
  lam1_naive  the same forecast without the training clock: c + a T vA (mu taken as 0); only cells with mu > 0
  global      one label-free frame trust per cell instead of the table: c + lam_bar (a - mu) T vA, lam_bar =
              sum num_iv / sum den_iv of the k<k>|moving label-free sums of the other fold (cross-fitted as v1),
              clipped to lambda_clip
  oracle_lam  frame trust from labels (a ceiling): c + lam_A(a) (a - mu) T vA with lam_A(a) = -sum o.w / sum w.w over
              the label-associated, moving, tracked age-a detections of all recordings of the cell (in-sample),
              o = c - c_lab (current label centre), w = (a - mu) T vA
  oracle_vel  v1's label-free table, with the label velocity v_lab in place of vA (bins and shift) where the
              detection is label-associated and v_lab exists; vA elsewhere (a ceiling of the speed estimate)
  oracle_both lam_L(a) (a - mu) T v, v = v_lab where associated (else vA), lam_L fitted as lam_A with v_lab
  v1_mu<d>    v1 with the internal delay mu + d in the shift (d in MU_OFFSETS, kept when mu + d >= 0 and its
              floor and ceil ages are probed); the recovered fraction still refers to age mu: the sensitivity of the
              correction to an error of the one-time clock check
Only v1, v1_lsw, lam1, lam1_naive, global and the v1_mu states are label-free (they run on aprec.label_free_view); the
three oracle states read labels and are ceilings, never a method.

Label association of the oracles (associate): per decision time, the tracked age-a detections and the label objects
at that time (lab_eval when stored) are matched greedily one to one on max(IoU(det, label now), IoU(det, label of the
same track at the frame time t - a T)) >= oracle assoc_iou (default ASSOC_IOU), so frame-anchored and event-anchored
boxes both find their object. Label tracks: p11.analysis.recording_tracks (given ids, else the probe's association,
else a fresh one). v_lab of a label at time t: (c(t) - c(t')) / (t - t') with t' the label time of the same track
closest to t - n T (n = max(1, ceil(max(a, mu)))) inside [t - (n + 0.5) T, t - 0.5 T]; none there: no v_lab.

Per recording (recording_ap): the AP tables of xcal.monitor.ap_tables for 'before' and every state (and the same
under an alternative AP filter, e.g. DAGr's own), per-recording mAP and AP50 (p11.apeval.ap_from_tables of the
recording alone) and counts. Per cell the parent merges the tables, runs xcal.monitor.ap_jackknife and calls
cell_doc, which adds to the xap blocks (aprec.metric_block) the difference to v1, per-recording paired tests
(xcal.pairstats: sign test, Wilcoxon), the recording-equal-weight mean, the value without the recording that holds
the most AP images, and for ages below an integer mu the cost of the fresher frame (before(mu) - before(a)).
evaluate_predictions applies the predictions of the criteria block followup_xbase (frozen before the first run).
Units: px of the evaluation grid, ms, ages in frame intervals; AP values are fractions (points = x100).
numpy only (and p11, xcal), Python 3.8 compatible.
"""
import math

import numpy as np

from p11 import analysis as _A
from p11 import apeval

from . import aprec as _ap
from . import monitor as _mon
from . import pairstats as _ps
from . import timing as _tm
from . import tracks as _tr

SCHEMA = "xbase.v1"
CORRECTORS = ("v1", "v1_lsw", "lam1", "lam1_naive", "global", "oracle_lam", "oracle_vel", "oracle_both")
LABEL_FREE = ("v1", "v1_lsw", "lam1", "lam1_naive", "global")
SPEED_WINDOWS = (2, 3, 4, 6, 8, 12)
ORACLES = ("oracle_lam", "oracle_vel", "oracle_both")
MU_OFFSETS = (-0.5, -0.25, 0.25, 0.5)
ASSOC_IOU = 0.3
AP_METRICS = _mon.AP_METRICS
NAN = float("nan")


def mu_state(d):
    """Name of the mu-sensitivity state of offset d: 'v1_mu-0.50', 'v1_mu+0.25', ..."""
    return "v1_mu{:+.2f}".format(float(d))


def mu_states(mu, ks):
    """[(state, mu + d)] of the offsets in MU_OFFSETS that keep mu + d >= 0 with probed floor and ceil ages."""
    out = []
    for d in MU_OFFSETS:
        m = float(mu) + float(d)
        if m >= 0.0 and _ap.mu_problem(m, ks) is None:
            out.append((mu_state(d), m))
    return out


def states_for(mu, ks):
    """The states of a cell in report order: the correctors (lam1_naive only with mu > 0), then the mu states."""
    st = [c for c in CORRECTORS if not (c == "lam1_naive" and float(mu) <= 0.0)]
    return st + [s for s, _ in mu_states(mu, ks)]


# ----------------------------------------------------------------------------------------------- tables
def const_table(value, K, nb):
    """Frame-trust table with every k >= 1 entry equal to value (row 0 = 0): F(k, b) = value k."""
    t = np.full((int(K) + 1, int(nb)), float(value))
    t[0] = 0.0
    return t


def global_lambda(lam_by_rec, train, ks, params):
    """lam_bar of the recordings in train: sum num_iv / sum den_iv of their k<k>|moving sums over the probed k,
    clipped to lambda_clip; 0 when the denominator is not positive. Returns (lam_bar, rows)."""
    num = den = 0.0
    n = 0
    for r in train:
        for k in ks:
            v = (lam_by_rec.get(r) or {}).get("k%d|moving" % int(k))
            if v is None:
                continue
            num += float(v[0])
            den += float(v[1])
            n += int(v[2])
    if not (den > 0 and math.isfinite(num / den)):
        return 0.0, n
    lo, hi = params["lambda_clip"]
    return float(np.clip(num / den, lo, hi)), n


def fold_globals(lam_by_rec, fm, ks, params):
    """Cross-fitted lam_bar: {'by_rec': {rec: lam_bar of its fold}, 'folds': {fold: (lam_bar, training rows)}} with the
    folds and training recordings of aprec.fold_models."""
    folds = {}
    for f, train in fm["train"].items():
        folds[f] = global_lambda(lam_by_rec, list(train), ks, params)
    return {"by_rec": dict((r, folds[f][0]) for r, f in fm["folds"].items()), "folds": folds}


# ----------------------------------------------------------------------------------------------- labels
def label_series(sh):
    """Label tracks of a shard: (track id per label row, {track: (times_us sorted, centres)}, label time per row)."""
    tr, _src = _A.recording_tracks(sh)
    tr = np.asarray(tr, dtype=np.int64).reshape(-1)
    lab_us = np.asarray(sh["lab_us"]).astype(np.int64)
    t_idx = np.asarray(sh["lab_t_idx"]).astype(np.int64).reshape(-1)
    times = lab_us[t_idx] if len(t_idx) else np.zeros(0, np.int64)
    cen = _tr.centres(np.asarray(sh["lab_box"], dtype=np.float64).reshape(-1, 4))
    series = {}
    for i in np.flatnonzero(tr >= 0):
        series.setdefault(int(tr[i]), []).append(int(i))
    out = {}
    for k, rows in series.items():
        rows = sorted(rows, key=lambda i: (int(times[i]), i))
        out[k] = (times[rows], cen[rows], np.asarray(rows, dtype=np.int64))
    return tr, out, times


def _nearest(times, target, lo, hi):
    """Index of the entry of sorted times closest to target inside [lo, hi], or -1."""
    if not len(times):
        return -1
    j = int(np.searchsorted(times, target))
    best, bd = -1, None
    for q in (j - 1, j, j + 1):
        if 0 <= q < len(times) and lo <= times[q] <= hi:
            dq = abs(int(times[q]) - int(target))
            if bd is None or dq < bd:
                best, bd = q, dq
    return best


def label_velocity(series, track, t_us, c_now, n_back, T_us):
    """v_lab (px/ms) of a label of track at time t_us (centre c_now) from the label of the same track closest to
    t_us - n_back T inside [t_us - (n_back + 0.5) T, t_us - 0.5 T]; nan without one."""
    s = series.get(int(track))
    if s is None:
        return np.full(2, np.nan)
    times, cen, _ = s
    q = _nearest(times, t_us - n_back * T_us, t_us - (n_back + 0.5) * T_us, t_us - 0.5 * T_us)
    if q < 0:
        return np.full(2, np.nan)
    dt = (float(t_us) - float(times[q])) / 1000.0
    return (np.asarray(c_now, dtype=np.float64) - cen[q]) / dt if dt > 0 else np.full(2, np.nan)


def associate(sh, S, age, mu, T, assoc_iou=ASSOC_IOU, labels=None):
    """Oracle association of the tracked age-a detections S (aprec.age_track) to label objects (module docstring).
    Returns {'lab': label row per detection (-1 none), 'v_lab' (n, 2) px/ms (nan without), 'c_lab' (n, 2)}.
    labels = label_series(sh) reuses a computed series."""
    n = len(S["t_idx"])
    out = {"lab": np.full(n, -1, np.int64), "v_lab": np.full((n, 2), np.nan), "c_lab": np.full((n, 2), np.nan)}
    if not n or "lab_box" not in sh or not len(sh["lab_box"]):
        return out
    tr, series, ltimes = label_series(sh) if labels is None else labels
    lab_box = np.asarray(sh["lab_box"], dtype=np.float64).reshape(-1, 4)
    lab_t = np.asarray(sh["lab_t_idx"]).astype(np.int64).reshape(-1)
    keep = np.ones(len(lab_t), bool)
    if "lab_eval" in sh and len(np.asarray(sh["lab_eval"]).reshape(-1)) == len(lab_t):
        keep = np.asarray(sh["lab_eval"]).reshape(-1).astype(bool)
    lab_us = np.asarray(sh["lab_us"]).astype(np.int64)
    T_us = float(T) * 1000.0
    n_back = max(1, int(math.ceil(max(float(age), float(mu)) - 1e-9)))
    cen = _tr.centres(lab_box)
    by_t = {}
    for i in np.flatnonzero(keep):
        by_t.setdefault(int(lab_t[i]), []).append(int(i))
    det_t = np.asarray(S["t_idx"]).astype(np.int64)
    det_box = np.asarray(S["box"], dtype=np.float64).reshape(-1, 4)
    for t in np.unique(det_t):
        d_idx = np.flatnonzero(det_t == t)
        l_idx = np.asarray(by_t.get(int(t), []), dtype=np.int64)
        if not len(l_idx):
            continue
        t_now = int(lab_us[int(t)])
        now = lab_box[l_idx]
        old = np.full((len(l_idx), 4), np.nan)
        if int(age) > 0:
            for j, i in enumerate(l_idx):
                s = series.get(int(tr[i]))
                if s is None:
                    continue
                q = _nearest(s[0], t_now - int(age) * T_us, t_now - (int(age) + 0.5) * T_us,
                             t_now - (int(age) - 0.5) * T_us)
                if q >= 0:
                    old[j] = lab_box[s[2][q]]
        m = _tr.iou_matrix(det_box[d_idx], now)
        ok_old = np.isfinite(old).all(1)
        if ok_old.any():
            m_old = np.zeros_like(m)
            m_old[:, ok_old] = _tr.iou_matrix(det_box[d_idx], old[ok_old])
            m = np.maximum(m, m_old)
        pairs = []
        for a in range(m.shape[0]):
            for b in range(m.shape[1]):
                if m[a, b] >= assoc_iou:
                    pairs.append((-float(m[a, b]), a, b))
        used_d, used_l = set(), set()
        for _, a, b in sorted(pairs):
            if a in used_d or b in used_l:
                continue
            used_d.add(a)
            used_l.add(b)
            d, i = int(d_idx[a]), int(l_idx[b])
            out["lab"][d] = i
            out["c_lab"][d] = cen[i]
            if tr[i] >= 0:
                out["v_lab"][d] = label_velocity(series, tr[i], t_now, cen[i], n_back, T_us)
    return out


def oracle_sums(sh, params, mu, ages, tracks=None, assoc_iou=ASSOC_IOU):
    """Per age a != mu the label sums of the oracle trusts over the associated, moving, tracked age-a detections:
    {age: [num_A, den_A, n_A, num_L, den_L, n_L]} with num = -sum o.w, den = sum w.w, o = c - c_lab and w = (a - mu)
    T v (v = vA for A, v_lab for L); moving: |w| / s_hat >= moving_rho_total. Also the association counts."""
    view = _ap.label_free_view(sh)
    clock = _ap._clock(view)
    T = clock[2]
    labels = label_series(sh)
    out, diag = {}, {}
    for a in ages:
        if abs(float(a) - float(mu)) < 1e-9:
            continue
        S = tracks[int(a)] if tracks is not None else _ap.age_track(view, params, a, clock=clock)
        asc = associate(sh, S, a, mu, T, assoc_iou, labels=labels)
        has = asc["lab"] >= 0
        o = S["c"] - asc["c_lab"]
        row = np.zeros(6)
        for col, v in ((0, S["vA"]), (3, asc["v_lab"])):
            w = (float(a) - float(mu)) * T * np.asarray(v, dtype=np.float64)
            with np.errstate(all="ignore"):
                mov = np.sqrt((w ** 2).sum(1)) / S["s"] >= params["moving_rho_total"]
            sel = has & np.isfinite(w).all(1) & np.isfinite(o).all(1) & mov
            row[col] = -float((o[sel] * w[sel]).sum())
            row[col + 1] = float((w[sel] * w[sel]).sum())
            row[col + 2] = int(sel.sum())
        out[int(a)] = row.tolist()
        diag[int(a)] = {"n_tracked": int(len(has)), "n_associated": int(has.sum()),
                        "n_v_lab": int(np.isfinite(asc["v_lab"]).all(1).sum())}
    return out, diag


def oracle_trusts(sums_by_rec, params):
    """In-sample oracle trusts of a cell: {age: {'lam_A', 'lam_L', 'n_A', 'n_L'}} from the pooled sums (nan when a
    denominator is not positive or fewer than min_bin_rows rows); finite values are clipped to lambda_clip."""
    tot = {}
    for sums in sums_by_rec.values():
        for a, v in (sums or {}).items():
            tot[int(a)] = tot.get(int(a), np.zeros(6)) + np.asarray(v, dtype=np.float64)
    lo, hi = params["lambda_clip"]
    out = {}
    for a, v in sorted(tot.items()):
        ent = {}
        for name, c in (("A", 0), ("L", 3)):
            ok = v[c + 1] > 0 and v[c + 2] >= params["min_bin_rows"] and math.isfinite(v[c] / v[c + 1])
            ent["lam_" + name] = float(np.clip(v[c] / v[c + 1], lo, hi)) if ok else NAN
            ent["n_" + name] = int(v[c + 2])
        out[int(a)] = ent
    return out


# ----------------------------------------------------------------------------------------------- speed window
def causal_fit(pos, track, c, t_ms, stride, interval_ms, m):
    """Per detection the least-squares line of the centres of up to m earlier detections of its track (n-1, n-2,
    ...; consecutive, every pair regular in time by the rule of xcal.tracks.speeds; the detection itself never
    enters): (slope (n, 2) px/ms, the line's value at the detection's time (n, 2)); nan with fewer than two such
    detections. With m = 2 the slope is vA and the value is c[n-1] + vA (t_n - t_(n-1))."""
    pos = np.asarray(pos, dtype=np.int64).reshape(-1)
    track = np.asarray(track, dtype=np.int64).reshape(-1)
    c = np.asarray(c, dtype=np.float64).reshape(-1, 2)
    t = np.asarray(t_ms, dtype=np.float64).reshape(-1)
    D = len(pos)
    slope, pred = np.full((D, 2), np.nan), np.full((D, 2), np.nan)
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
        tm = t[ids].mean()
        tq = t[ids] - tm
        den = float((tq ** 2).sum())
        if den > 0.0:
            cm = c[ids].mean(0)
            slope[d] = (tq[:, None] * (c[ids] - cm)).sum(0) / den
            pred[d] = cm + slope[d] * (t[d] - tm)
    return slope, pred


def speed_window_sums(sh, params, ages, tracks=None, windows=SPEED_WINDOWS):
    """Label-free one-step prediction errors of one recording: {W: [sum ((c - line at t) / s_hat)^2, n]} over the
    tracked detections of every age that have at least two regular earlier detections (the same rows for every W)."""
    view = _ap.label_free_view(sh)
    clock = _ap._clock(view)
    T, stride, lab_us = clock[2], clock[3], clock[4]
    out = dict((int(w), [0.0, 0]) for w in windows)
    for a in ages:
        S = tracks[int(a)] if tracks is not None else _ap.age_track(view, params, a, clock=clock)
        t_ms = lab_us[S["t_idx"]].astype(np.float64) / 1000.0
        base, errs = None, {}
        for w in windows:
            _, pred = causal_fit(S["pos"], S["track"], S["c"], t_ms, stride, T, w)
            ok = np.isfinite(pred).all(1) & np.isfinite(S["s"]) & (S["s"] > 0)
            base = ok if base is None else (base & ok)
            with np.errstate(all="ignore"):
                errs[int(w)] = (((S["c"] - pred) / S["s"][:, None]) ** 2).sum(1)
        for w in windows:
            sel = base & np.isfinite(errs[int(w)])
            out[int(w)][0] += float(errs[int(w)][sel].sum())
            out[int(w)][1] += int(sel.sum())
    return out


def fold_windows(sums_by_rec, fm, windows=SPEED_WINDOWS):
    """Cross-fitted speed window: per fold the W of the smallest mean error on its training recordings (ties: the
    smaller W; no rows: 2, i.e. vA). Returns {'by_rec': {rec: W}, 'folds': {fold: (W, {W: mean error})}}."""
    folds = {}
    for f, train in fm["train"].items():
        mean = {}
        for w in windows:
            num = sum(float(((sums_by_rec.get(r) or {}).get(int(w)) or [0.0, 0])[0]) for r in train)
            n = sum(int(((sums_by_rec.get(r) or {}).get(int(w)) or [0.0, 0])[1]) for r in train)
            mean[int(w)] = num / n if n else float("inf")
        best = min(windows, key=lambda w: (mean[int(w)], int(w)))
        folds[f] = (int(best) if math.isfinite(mean[int(best)]) else 2, mean)
    return {"by_rec": dict((r, folds[f][0]) for r, f in fm["folds"].items()), "folds": folds}


def lsw_boxes(sh, params, Lam, mu, ages, W, tracks):
    """det_box after v1_lsw (v1's table with the window speed vW) and its per-age info (aprec.correct_boxes form)."""
    view = _ap.label_free_view(sh)
    clock = _ap._clock(view)
    T, stride, lab_us = clock[2], clock[3], clock[4]
    det_box = np.asarray(sh["det_box"])
    out4 = np.array(det_box, copy=True).reshape(-1, 4)
    base = np.asarray(det_box, dtype=np.float64).reshape(-1, 4)
    info = {}
    for a in ages:
        S = tracks[int(a)]
        v, _ = causal_fit(S["pos"], S["track"], S["c"], lab_us[S["t_idx"]].astype(np.float64) / 1000.0, stride, T,
                          int(W))
        has = np.isfinite(v).all(1) & np.isfinite(S["s"]) & (S["s"] > 0)
        dF, _, _ = _ap.frame_shift(Lam, a, mu, v, S["s"], T, params["rho_bin_edges"])
        dF = np.where(has, dF, 0.0)
        shift = (dF * T)[:, None] * np.where(has[:, None], v, 0.0)
        _move(out4, base, S["row"], shift, has)
        info[int(a)] = {"row": S["row"], "t_idx": S["t_idx"], "has": has, "shift_px": shift, "dF": dF}
    return out4.reshape(det_box.shape), info


# ----------------------------------------------------------------------------------------------- corrections
def _move(out4, base, rows, shift, has):
    if has.any():
        out4[rows[has]] = base[rows[has]] + np.concatenate([shift[has], shift[has]], 1)


def oracle_boxes(sh, params, Lam, mu, ages, kind, trusts, tracks, assoc_iou=ASSOC_IOU):
    """det_box after an oracle correction (kind oracle_lam, oracle_vel or oracle_both; module docstring) and per age
    {'row', 't_idx', 'has', 'shift_px', 'dF'} as aprec.correct_boxes returns them (dF = shift factor in frames)."""
    view = _ap.label_free_view(sh)
    T = _ap._clock(view)[2]
    det_box = np.asarray(sh["det_box"])
    out4 = np.array(det_box, copy=True).reshape(-1, 4)
    base = np.asarray(det_box, dtype=np.float64).reshape(-1, 4)
    edges = params["rho_bin_edges"]
    labels = label_series(sh) if kind != "oracle_lam" else None
    info = {}
    for a in ages:
        S = tracks[int(a)]
        n = len(S["row"])
        dF = np.zeros(n)
        v = np.asarray(S["vA"], dtype=np.float64)
        if kind != "oracle_lam":
            asc = associate(sh, S, a, mu, T, assoc_iou, labels=labels)
            use = (asc["lab"] >= 0) & np.isfinite(asc["v_lab"]).all(1)
            v = np.where(use[:, None], asc["v_lab"], v)
        has = np.isfinite(v).all(1) & np.isfinite(S["s"]) & (S["s"] > 0)
        if kind == "oracle_vel":
            dF, _, _ = _ap.frame_shift(Lam, a, mu, v, S["s"], T, edges)
        else:
            lam = (trusts.get(int(a)) or {}).get("lam_A" if kind == "oracle_lam" else "lam_L", NAN)
            if abs(float(a) - float(mu)) < 1e-9 or not math.isfinite(lam):
                has = np.zeros(n, bool)
            else:
                dF = np.full(n, lam * (float(a) - float(mu)))
        dF = np.where(has, dF, 0.0)
        shift = (dF * T)[:, None] * np.where(has[:, None], v, 0.0)
        _move(out4, base, S["row"], shift, has)
        info[int(a)] = {"row": S["row"], "t_idx": S["t_idx"], "has": has, "shift_px": shift, "dF": dF}
    return out4.reshape(det_box.shape), info


def state_boxes(sh, params, state, plan, ages, tracks):
    """det_box after the correction of one state and its per-age info. plan: {'Lam' (v1 table of the recording's
    fold), 'mu', 'K', 'nb', 'lam_bar' (global, of the recording's fold), 'W' (speed window of the recording's
    fold), 'trusts' (oracle_trusts), 'mu_states' ({state: mu'})}."""
    mu, K, nb = float(plan["mu"]), int(plan["K"]), int(plan["nb"])
    if state == "v1":
        return _ap.correct_boxes(sh, params, plan["Lam"], mu, ages, "v1", tracks)
    if state == "v1_lsw":
        return lsw_boxes(sh, params, plan["Lam"], mu, ages, plan.get("W", 2), tracks)
    if state == "lam1":
        return _ap.correct_boxes(sh, params, const_table(1.0, K, nb), mu, ages, "v1", tracks)
    if state == "lam1_naive":
        return _ap.correct_boxes(sh, params, const_table(1.0, K, nb), 0.0, ages, "v1", tracks)
    if state == "global":
        return _ap.correct_boxes(sh, params, const_table(plan["lam_bar"], K, nb), mu, ages, "v1", tracks)
    if state in ORACLES:
        return oracle_boxes(sh, params, plan["Lam"], mu, ages, state, plan.get("trusts") or {}, tracks,
                            plan.get("assoc_iou", ASSOC_IOU))
    if state in (plan.get("mu_states") or {}):
        return _ap.correct_boxes(sh, params, plan["Lam"], plan["mu_states"][state], ages, "v1", tracks)
    raise ValueError("unknown xbase state {!r}".format(state))


def _rec_ap(tables, ages):
    out = {}
    for a in ages:
        t = (tables or {}).get("age%d" % a)
        if t is None:
            out[int(a)] = {m: NAN for m in AP_METRICS}
            continue
        r = apeval.ap_from_tables(t)
        out[int(a)] = dict((m, float(r[m])) for m in AP_METRICS)
    return out


def recording_ap(sh, params, st, plan, states, rec=None, st_alt=None):
    """Pass 2 of one recording: AP tables (xcal.monitor.ap_tables) before and after every state, the same under
    st_alt (an alternative AP filter) when given, per-recording mAP and AP50 and per state and age the counts
    n_dets, n_tracked, n_corrected, sum_shift_px. plan None: 'before' only. Raises on a bad shard (the caller
    catches)."""
    rec = _A.canonical_rec(str(sh["meta"]["rec"])) if rec is None else rec
    ks = _mon.shard_ks(sh)
    ages, times = _ap.ap_ages_frames(sh, ks)
    tarr = np.asarray(sorted(times), dtype=np.int64)
    out = {"rec": rec, "ages": [int(a) for a in ages], "tables": {}, "tables_alt": {}, "rec_ap": {},
           "rec_ap_alt": {}, "counts": {}}
    before, info = _mon.ap_tables(sh, ks, st, [])
    out["tables"]["before"] = before
    out["rec_ap"]["before"] = _rec_ap(before, ages)
    out["ap_info"] = info
    if st_alt is not None:
        b2, _ = _mon.ap_tables(sh, ks, st_alt, [])
        out["tables_alt"]["before"] = b2
        out["rec_ap_alt"]["before"] = _rec_ap(b2, ages)
    if plan is None or not ages:
        return out
    view = _ap.label_free_view(sh)
    clock = _ap._clock(view)
    tracks = dict((int(a), _ap.age_track(view, params, a, clock=clock)) for a in ages)
    det_t = np.asarray(sh["det_t_idx"]).astype(np.int64).reshape(-1)
    arm = np.asarray(sh["det_arm"]).astype(np.int64).reshape(-1)
    kk = np.asarray(sh["det_k"]).astype(np.int64).reshape(-1)
    in_ap = np.isin(det_t, tarr)
    for s in states:
        box, per = state_boxes(sh, params, s, plan, ages, tracks)
        tab, _ = _mon.ap_tables(dict(sh, det_box=box), ks, st, [])
        out["tables"][s] = tab
        out["rec_ap"][s] = _rec_ap(tab, ages)
        if st_alt is not None:
            t2, _ = _mon.ap_tables(dict(sh, det_box=box), ks, st_alt, [])
            out["tables_alt"][s] = t2
            out["rec_ap_alt"][s] = _rec_ap(t2, ages)
        cnt = {}
        for a in ages:
            code, k = _ap.pass_key(a)
            p = per[int(a)]
            sel = np.isin(np.asarray(p["t_idx"], dtype=np.int64), tarr)
            hs = sel & p["has"]
            cnt[int(a)] = {"n_dets": int(((arm == code) & (kk == k) & in_ap).sum()), "n_tracked": int(sel.sum()),
                           "n_corrected": int(hs.sum()),
                           "sum_shift_px": float(np.sqrt((p["shift_px"][hs] ** 2).sum(1)).sum())}
        out["counts"][s] = cnt
    return out


# ----------------------------------------------------------------------------------------------- per cell
def merge_states(recs_out, alt=False):
    """{(state, age): merged tables} over the recordings in sorted order (xcal.monitor.merge_tables)."""
    recs_out = sorted(recs_out, key=lambda r: r["rec"])
    key = "tables_alt" if alt else "tables"
    states = []
    for r in recs_out:
        for s in r.get(key) or {}:
            if s not in states:
                states.append(s)
    ages = sorted(set(int(a) for r in recs_out for a in r["ages"]))
    out = {}
    for s in states:
        for a in ages:
            merged = _mon.merge_tables([((r.get(key) or {}).get(s) or {}).get("age%d" % a) for r in recs_out])
            if merged is not None:
                out[(s, a)] = merged
    return out


def _diff_iv(x, y, metric, level):
    """Jackknife interval of y - x (merged ap_jackknife results on the same recordings), None otherwise."""
    if x is None or y is None or list(x["recs"]) != list(y["recs"]):
        return None
    return _mon.values_iv(float(y["full"][metric]) - float(x["full"][metric]),
                          np.asarray(y["loo"][metric], dtype=np.float64) - np.asarray(x["loo"][metric],
                                                                                     dtype=np.float64), level)


def _rec_values(recs_out, state, age, metric, alt=False):
    key = "rec_ap_alt" if alt else "rec_ap"
    out = []
    for r in sorted(recs_out, key=lambda q: q["rec"]):
        v = ((r.get(key) or {}).get(state) or {}).get(int(age))
        out.append(NAN if v is None else float(v.get(metric, NAN)))
    return np.asarray(out, dtype=np.float64)


def _loo_entry(res, idx, metric):
    if res is None or idx is None or idx >= len(res["loo"][metric]):
        return NAN
    return float(res["loo"][metric][idx])


def largest_recording(recs_out, ap_results):
    """(name, index in the jackknife's sorted recordings) of the recording with the most AP decision times
    (ap_info n_common_frames; ties: the first name), or (None, None)."""
    b = ap_results.get(("before", 0))
    if not b or not recs_out:
        return None, None
    best, bn = None, -1
    for r in sorted(recs_out, key=lambda q: q["rec"]):
        n = int((r.get("ap_info") or {}).get("n_common_frames", 0))
        if n > bn:
            best, bn = r["rec"], n
    recs = list(b["recs"])
    return (best, recs.index(best)) if best in recs else (None, None)


def cell_doc(recs_out, ap_results, mu, states, level, alt=False):
    """The per-age blocks of a cell (one AP filter): {'reference_age', 'largest_recording', 'ages': {age: {n_images,
    n_gt, n_recordings, 'before': {metric: IV}, 'states': {state: {counts, metric: {aprec.metric_block keys,
    'minus_v1', 'paired_vs_before', 'paired_vs_v1', 'equal_weight', 'equal_weight_minus_before', 'loo_largest'}}},
    'fresher_cost' (ages below an integer mu: before(mu) - before(a), interval and paired tests)}}}."""
    recs_out = sorted(recs_out, key=lambda r: r["rec"])
    ages = sorted(set(int(a) for r in recs_out for a in r["ages"]))
    ref_age = _ap.reference_age(mu, ages)
    big, bi = largest_recording(recs_out, ap_results)
    out = {"reference_age": ref_age, "largest_recording": big, "ages": {}}
    for a in ages:
        b = ap_results.get(("before", a))
        ref = ap_results.get(("before", ref_age)) if (ref_age is not None and a != ref_age) else None
        blk = {"n_images": int(b["n_images"]) if b else 0, "n_gt": float(b["n_gt"]) if b else 0.0,
               "n_recordings": len(b["recs"]) if b else 0, "before": {}, "states": {}}
        for m in AP_METRICS:
            blk["before"][m] = {"pooled": _mon.values_iv(b["full"][m], b["loo"][m], level) if b else None,
                                "equal_weight": _ps.mean_iv(_rec_values(recs_out, "before", a, m, alt), level),
                                "without_largest": _loo_entry(b, bi, m)}
        if ref is not None and ref_age is not None and a < ref_age:
            fc = {}
            for m in AP_METRICS:
                fc[m] = {"pooled": _diff_iv(b, ref, m, level),
                         "paired": _ps.paired(_rec_values(recs_out, "before", a, m, alt),
                                              _rec_values(recs_out, "before", ref_age, m, alt), level),
                         "without_largest": _loo_entry(ref, bi, m) - _loo_entry(b, bi, m)}
            blk["fresher_cost"] = fc
        v1 = ap_results.get(("v1", a))
        for s in states:
            af = ap_results.get((s, a))
            if af is None:
                continue
            cnt = {"n_dets": 0, "n_tracked": 0, "n_corrected": 0, "sum_shift_px": 0.0}
            for r in recs_out:
                c = ((r.get("counts") or {}).get(s) or {}).get(a) or {}
                for key in cnt:
                    cnt[key] += c.get(key, 0)
            ent = {"n_corrected": int(cnt["n_corrected"]), "n_tracked": int(cnt["n_tracked"]),
                   "mean_shift_px": cnt["sum_shift_px"] / cnt["n_corrected"] if cnt["n_corrected"] else NAN}
            for m in AP_METRICS:
                mb = _ap.metric_block(b, af, ref, m, level)
                rb = _rec_values(recs_out, "before", a, m, alt)
                rs = _rec_values(recs_out, s, a, m, alt)
                mb["minus_v1"] = _diff_iv(v1, af, m, level) if s != "v1" else None
                mb["paired_vs_before"] = _ps.paired(rb, rs, level)
                mb["paired_vs_v1"] = (_ps.paired(_rec_values(recs_out, "v1", a, m, alt), rs, level)
                                      if s != "v1" else None)
                mb["equal_weight"] = _ps.mean_iv(rs, level)
                mb["equal_weight_minus_before"] = _ps.mean_iv(rs - rb, level)
                wl = {"after_minus_before": _loo_entry(af, bi, m) - _loo_entry(b, bi, m)}
                if ref is not None:
                    g = _loo_entry(ref, bi, m) - _loo_entry(b, bi, m)
                    wl["recovered_fraction"] = (wl["after_minus_before"] / g if (math.isfinite(g) and g >=
                                                                                _ap.MIN_GAP) else NAN)
                mb["without_largest"] = wl
                ent[m] = mb
            blk["states"][s] = ent
        out["ages"][str(a)] = blk
    return out


# ----------------------------------------------------------------------------------------------- predictions
def _iv(x):
    return x if isinstance(x, dict) else {}


def _pts(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return NAN
    return 100.0 * x if math.isfinite(x) else NAN


def _stale_ages(cell_ages, mu, min_offset):
    """Probed integer ages a with a - mu >= min_offset (mu may be fractional)."""
    return [int(a) for a in sorted(int(x) for x in cell_ages) if int(a) - float(mu) >= float(min_offset) - 1e-9]


def evaluate_predictions(cells, spec):
    """Verdicts of the followup_xbase predictions (criteria) on the cell documents {cell: doc} of xbase.json, where
    doc has 'internal_delay' {'mu_frames'}, 'filters' {'default': cell_doc, '<alt>': cell_doc}. Each verdict:
    {'statement', 'comparisons': [...], 'supported': True/False/None (None: insufficient), 'why'}. The rules are
    fixed here and in the criteria's followup_xbase block before the first run."""
    classes = spec.get("trust_classes") or {}
    tol = float(spec.get("v1_vs_lam1_tolerance_points", 0.5))
    out = {}

    def ages_of(cell):
        return sorted(int(a) for a in ((cells.get(cell) or {}).get("filters", {}).get("default", {}).get("ages")
                                       or {}))

    def comp(cell, a, state, ref_state, filt="default"):
        d = (cells.get(cell) or {}).get("filters", {}).get(filt, {})
        blk = (d.get("ages") or {}).get(str(a)) or {}
        st = (blk.get("states") or {}).get(state) or {}
        m = st.get("mAP") or {}
        if ref_state == "before":
            iv = _iv(m.get("after_minus_before"))
        else:
            iv = _iv(m.get("minus_v1"))
        pw = (m.get("paired_vs_before") if ref_state == "before" else m.get("paired_vs_v1")) or {}
        return {"cell": cell, "age": int(a), "state": state, "against": ref_state, "filter": filt,
                "est_points": _pts(iv.get("est")), "lo_points": _pts(iv.get("lo")), "hi_points": _pts(iv.get("hi")),
                "status": iv.get("status"), "wilcoxon_p": (pw.get("wilcoxon") or {}).get("p", NAN),
                "sign": [(pw.get("sign") or {}).get("n_pos"), (pw.get("sign") or {}).get("n_neg")]}

    def finish(name, statement, comps, rule):
        ps = _ps.holm([c["wilcoxon_p"] for c in comps])
        for c, p in zip(comps, ps):
            c["wilcoxon_p_holm"] = p
        ok = [c for c in comps if c["status"] == "ok" and math.isfinite(c["est_points"])]
        if not comps or len(ok) < len(comps):
            out[name] = {"statement": statement, "comparisons": comps, "supported": None,
                         "why": "{} of {} comparisons have an interval".format(len(ok), len(comps))}
            return
        sup, why = rule(ok)
        out[name] = {"statement": statement, "comparisons": comps, "supported": bool(sup), "why": why}

    def mu_of(cell):
        return float(((cells.get(cell) or {}).get("internal_delay") or {}).get("mu_frames") or 0.0)

    # P1: on intermediate-trust cells, lam1 lies below v1 at ages mu + 1 and mu + 2
    comps = [comp(c, a, "lam1", "v1") for c in classes.get("intermediate") or [] if c in cells
             for a in ages_of(c) if a - mu_of(c) in (1.0, 2.0)]
    finish("P1", "lam1 below v1 on the intermediate-trust cells at ages mu + 1 and mu + 2 (every estimate below 0, "
                 "at least half of the intervals below 0)", comps,
           lambda ok: (all(c["est_points"] < 0 for c in ok) and sum(c["hi_points"] < 0 for c in ok) * 2 >= len(ok),
                       "{} of {} below 0, {} intervals below 0".format(sum(c["est_points"] < 0 for c in ok), len(ok),
                                                                      sum(c["hi_points"] < 0 for c in ok))))
    # P2: on low-trust cells, lam1 lowers mAP against no correction at ages >= ceil(mu) + 2
    comps = [comp(c, a, "lam1", "before") for c in classes.get("low_trust") or [] if c in cells
             for a in _stale_ages(ages_of(c), math.ceil(mu_of(c) - 1e-9), 2)]
    finish("P2", "lam1 lowers mAP on the low-trust cells at ages >= ceil(mu) + 2 (every estimate below 0, at least "
                 "half of the intervals below 0)", comps,
           lambda ok: (all(c["est_points"] < 0 for c in ok) and sum(c["hi_points"] < 0 for c in ok) * 2 >= len(ok),
                       "{} of {} below 0, {} intervals below 0".format(sum(c["est_points"] < 0 for c in ok), len(ok),
                                                                      sum(c["hi_points"] < 0 for c in ok))))
    # P3: on frame-anchored cells, v1 is never more than tol points below lam1 at ages above mu
    comps = [comp(c, a, "lam1", "v1") for c in classes.get("frame_anchored") or [] if c in cells
             for a in ages_of(c) if a - mu_of(c) > 1e-9]
    finish("P3", "v1 at most {:.1f} points below lam1 on the frame-anchored cells at every age above mu "
                 "(lam1 - v1 <= {:.1f} points)".format(tol, tol), comps,
           lambda ok: (all(c["est_points"] <= tol for c in ok),
                       "largest lam1 - v1 {:.2f} points".format(max(c["est_points"] for c in ok))))
    # P4: the training clock matters: lam1_naive lowers mAP at the native age a = 1 of the mu = 1 cells
    comps = [comp(c, 1, "lam1_naive", "before") for c in spec.get("mu1_cells") or [] if c in cells
             and abs(mu_of(c) - 1.0) < 1e-9 and 1 in ages_of(c)]
    finish("P4", "forecasting without the training clock (lam1_naive) lowers mAP at age 1 of the mu = 1 cells "
                 "(every estimate below 0, at least half of the intervals below 0)", comps,
           lambda ok: (all(c["est_points"] < 0 for c in ok) and sum(c["hi_points"] < 0 for c in ok) * 2 >= len(ok),
                       "{} of {} below 0, {} intervals below 0".format(sum(c["est_points"] < 0 for c in ok), len(ok),
                                                                      sum(c["hi_points"] < 0 for c in ok))))
    # P5 and P6 under the alternative filter of the DAGr cell
    dc, filt = spec.get("dagr_cell"), spec.get("dagr_filter")
    d = ((cells.get(dc) or {}).get("filters") or {}).get(filt) if dc else None
    blk0 = ((d or {}).get("ages") or {}).get("0") or {}
    fc = ((blk0.get("fresher_cost") or {}).get("mAP") or {})
    iv = _iv(fc.get("pooled"))
    c5 = [{"cell": dc, "age": 0, "filter": filt, "est_points": _pts(iv.get("est")), "lo_points": _pts(iv.get("lo")),
           "hi_points": _pts(iv.get("hi")), "status": iv.get("status"),
           "wilcoxon_p": ((fc.get("paired") or {}).get("wilcoxon") or {}).get("p", NAN),
           "sign": [((fc.get("paired") or {}).get("sign") or {}).get("n_pos"),
                    ((fc.get("paired") or {}).get("sign") or {}).get("n_neg")]}] if d else []
    finish("P5", "under DAGr's own AP filter the synchronous frame scores below DAGr's training pairing: "
                 "before(1) - before(0) above 0 with its interval above 0", c5,
           lambda ok: (ok[0]["lo_points"] > 0, "before(1) - before(0) = {:.2f} [{:.2f}, {:.2f}] points".format(
               ok[0]["est_points"], ok[0]["lo_points"], ok[0]["hi_points"])))
    rf = ((((blk0.get("states") or {}).get("v1") or {}).get("mAP") or {}).get("recovered_fraction")) or {}
    c6 = [{"cell": dc, "age": 0, "filter": filt, "unit": "fraction (not points)",
           "est_points": _pts(rf.get("est")) / 100.0, "lo_points": _pts(rf.get("lo")) / 100.0,
           "hi_points": _pts(rf.get("hi")) / 100.0, "status": rf.get("status"), "wilcoxon_p": NAN,
           "sign": [None, None]}] if d else []
    finish("P6", "under DAGr's own AP filter v1 recovers part of the age-0 loss: recovered fraction with an interval "
                 "above 0", c6,
           lambda ok: (ok[0]["lo_points"] > 0, "recovered {:.2f} [{:.2f}, {:.2f}]".format(
               ok[0]["est_points"], ok[0]["lo_points"], ok[0]["hi_points"])))
    return out
