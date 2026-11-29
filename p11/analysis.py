"""Turn instance shards into per-object, per-lag measurements.

For each object at a decision time t and each lag k with a known earlier position:
  d      = c_now(t) - c_old(t - k)  displacement over the lag (ground truth, evaluation pixels); c_now is fitted from
                                    the object's labels on both sides of t and c_old from the label at t - k and its
                                    neighbours, or at k = 1 from the same line as c_now (p11.plan.now_centre,
                                    old_centre), so the label at t, the reference of the errors below, never enters d
  u_hat  = d / |d|                  along-track direction; n_hat its perpendicular
  s      = sqrt(w * h) at t         object size; rho = |d| / s (total over the lag), rho_int = rho / k
  e_arm  = c_pred(arm) - c(t)       centre error of the prediction at the prediction-blind candidate
  par    = e . u_hat, perp = e . n_hat
Derived:
  paired shift          s_arm = par(arm) - par(sync)            (box movement caused by the arm, along track)
  lag fraction          lam   = -s_lag / |d|                    (0: box at the current position, 1: at the old one)
  inherited latency     -s_lag / v, v = |d| / (t - t_old)       in ms
  costs                 C_arm = par(arm)^2 - par(sync)^2        (increase of squared along-track error)
  shift equivalence     kappa = sum C_lag / sum C_shift         (same objects, same k)
  identity              ce = -log(p_true / sum_j p_j)           (class-normalized posterior; YOLOX class scores
                                                                 carry IoU, so the normalization removes the scale)
Values (frame-withheld path; rows attached by section 4.1 of the contract and projected on the row's own u_hat):
  V_box = par_wh^2 - par^2, V0 = par_wh0^2 - par_sync^2, V_id = ce_wh - ce, V_id0 = ce_wh0 - ce_sync, where wh is the
  withheld row of the row's stream (k_w = k on persistent cells, else 0) and wh0 the withheld row with k_w = 0.
"""
import os

import numpy as np

from . import assoc as _assoc
from . import jitter as _jitter
from . import plan as _plan
from .schema import ARMS

EPS = 1e-9
CONDITIONS = ("normal", "low_light", "motion_blur")

MEASURE_COLUMNS = (
    "rec", "t_idx", "obj", "cls", "k", "arm", "t_us", "d", "s", "rho", "rho_int", "dt_ms", "speed", "par", "perp",
    "par_sync", "perp_sync", "dlogw", "dlogh", "ce", "ce_sync", "pres", "pres_sync", "par_lfo", "par_sync_lfo", "gR",
    "gR_sync", "shift_par", "par_ref1", "perp_ref1", "ce_ref1", "par_wh", "perp_wh", "ce_wh", "pres_wh", "par_ew",
    "perp_ew", "ce_ew", "pres_ew", "v_box", "v0", "v_id", "v_id0", "a", "b", "c", "dlog_s_true", "cv_resid", "iou",
    "iou_sync", "cse", "cse_sync", "ev_support")
K0_COLUMNS = (
    "rec", "t_idx", "obj", "cls", "s", "ex_sync", "ey_sync", "ex_wh", "ey_wh", "ex_ew", "ey_ew", "se_sync", "se_wh",
    "se_ew", "ce_sync", "ce_wh", "ce_ew", "pres_sync", "pres_wh", "pres_ew", "ev_support")
NEW_OBJECT_COLUMNS = (
    "rec", "t_idx", "obj", "cls", "k", "s", "ce_lag", "ce_sync", "pres_lag", "pres_sync", "cse_lag", "cse_sync",
    "iou_lag", "iou_sync")
GEOMETRY_COLUMNS = (
    "rec", "t_idx", "row", "k", "dx", "dy", "d", "s", "rho", "speed", "cls", "a", "b", "c", "has_disp")
_INT_COLUMNS = {"t_idx", "obj", "cls", "k", "arm", "t_us", "ev_support", "row"}

_SYNC, _LAG, _WH, _EW = ARMS["sync"], ARMS["lag"], ARMS["withheld"], ARMS["events_withheld"]
_NOT_OUTPUT = {_SYNC, _WH, _EW}


class AttachmentError(ValueError):
    """Two rows claim the same (t_idx, obj, arm, k), or an attached row's candidate differs from the sync row's."""


def _centers(b):
    b = np.asarray(b, dtype=np.float64)
    return np.stack([(b[..., 0] + b[..., 2]) / 2, (b[..., 1] + b[..., 3]) / 2], -1)


def canonical_rec(name):
    """Recording name shared by all hosts of a dataset: the base name without file suffixes (FAOD builds its PKU
    folders from '<name>_bbox.npy', ERA-Flex from the same release; both give names like '001_test_normal')."""
    b = os.path.basename(str(name).rstrip("/\\"))
    for suf in (".aedat4.h5", ".h5", ".aedat4", ".npz", "_bbox.npy", "_bbox"):
        if b.endswith(suf):
            b = b[: -len(suf)]
    return b


def condition_of(rec):
    """Recording condition from the canonical name: the suffix after '_test_' when it is normal, low_light or
    motion_blur (the PKU-DAVIS-SOD naming); else ''."""
    name = canonical_rec(rec)
    if "_test_" not in name:
        return ""
    suf = name.rsplit("_test_", 1)[1]
    return suf if suf in CONDITIONS else ""


def recording_tracks(sh, assoc_kw=None):
    """Track ids for the shard's labels: given ones if present; else the ids that placed the probe's arms
    (lab_track_probe), checked against a fresh p11.assoc run; else a fresh run."""
    tr = sh["lab_track"]
    if len(tr) and (tr >= 0).any():
        return tr.astype(np.int64), "given"
    est = _assoc.associate(sh["lab_us"], sh["lab_t_idx"], sh["lab_box"], sh["lab_cls"], **(assoc_kw or {}))
    if "lab_track_probe" in sh and not assoc_kw:
        tp = np.asarray(sh["lab_track_probe"], dtype=np.int64)
        nd = int((tp != est).sum()) if len(tp) == len(est) else -1
        return tp, ("probe" if nd == 0 else f"probe ({nd} label rows differ from the analysis association)")
    return est, "assoc"


def _label_index(lab_us, t, tol):
    j = int(np.argmin(np.abs(lab_us - t)))
    return j if abs(int(lab_us[j]) - int(t)) <= tol else -1


def _mode(meta):
    """Probe mode of a shard; v1 shards without 'mode' are treated as step."""
    m = meta.get("mode") if isinstance(meta, dict) else None
    return m if m in ("step", "persistent", "stateless") else "step"


def _interval(sh):
    if "lab_frame_us" in sh and len(sh["lab_frame_us"]) > 1:
        return _plan.frame_interval_us(sh["lab_frame_us"])
    return float(sh["meta"]["frame_interval_us"])


def _index_rows(sh):
    """{(t_idx, obj): {(arm, k): row}} in row order. Raises AttachmentError on a duplicate (t_idx, obj, arm, k) and
    when a withheld or events-withheld row's candidate differs from the sync row's."""
    t_idx, obj, arm, kk = (np.asarray(sh[c]).astype(np.int64) for c in ("t_idx", "obj", "arm", "k"))
    groups = {}
    for q in range(len(arm)):
        g = groups.setdefault((int(t_idx[q]), int(obj[q])), {})
        key = (int(arm[q]), int(kk[q]))
        if key in g:
            raise AttachmentError("duplicate row (t_idx={}, obj={}, arm={}, k={}) in {}/{}: rows {} and {}".format(
                int(t_idx[q]), int(obj[q]), key[0], key[1], sh["meta"].get("cell"), sh["meta"].get("rec"),
                g[key], q))
        g[key] = q
    cand = np.asarray(sh["cand"]).astype(np.int64)
    for (ti, ob), g in groups.items():
        q0 = g.get((_SYNC, 0))
        if q0 is None:
            continue
        for (a, k), q in g.items():
            if a in (_WH, _EW) and cand[q] != cand[q0]:
                raise AttachmentError("candidate of the {} row (t_idx={}, obj={}, k={}) is {}, the sync row's is {} "
                                      "in {}/{}: prediction-blind candidates must agree across arms".format(
                                          "withheld" if a == _WH else "events_withheld", ti, ob, k, int(cand[q]),
                                          int(cand[q0]), sh["meta"].get("cell"), sh["meta"].get("rec")))
    return groups


def _xyxy(cxcywh):
    b = np.asarray(cxcywh, dtype=np.float64)
    return np.array([b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2])


def _iou(a, b):
    ix = min(a[2], b[2]) - max(a[0], b[0])
    iy = min(a[3], b[3]) - max(a[1], b[1])
    inter = max(ix, 0.0) * max(iy, 0.0)
    ua = max(a[2] - a[0], 0.0) * max(a[3] - a[1], 0.0) + max(b[2] - b[0], 0.0) * max(b[3] - b[1], 0.0) - inter
    return float(inter / ua) if ua > EPS else float("nan")


class _Rows:
    """Per-row readouts shared by the measure functions."""

    def __init__(self, sh):
        self.box = np.asarray(sh["box"], dtype=np.float64)
        cs = np.asarray(sh["cls_scores"], dtype=np.float64)
        self.cs = cs
        self.pnorm = cs / np.maximum(cs.sum(1, keepdims=True), EPS) if cs.size else cs
        self.objness = np.asarray(sh["objness"], dtype=np.float64)
        self.gR = np.asarray(sh["gR"], dtype=np.float64)
        n = len(self.box)
        self.ev = np.asarray(sh["ev_support"]).astype(np.int64) if "ev_support" in sh else np.full(n, -1, np.int64)

    def ce(self, q, cls):
        return float(-np.log(max(self.pnorm[q, cls], EPS)))

    def pres(self, q):
        o = self.objness[q]
        return float(o) if np.isfinite(o) else float(self.cs[q].max())

    def centre(self, q):
        return self.box[q, :2]


def _finish(out, columns, extra):
    res = {}
    for c in columns:
        if c == "rec":
            res[c] = np.asarray(out[c], dtype=str)
        elif c == "has_disp":
            res[c] = np.asarray(out[c], dtype=bool)
        elif c in _INT_COLUMNS:
            res[c] = np.asarray(out[c], dtype=np.int64)
        else:
            res[c] = np.asarray(out[c], dtype=np.float64)
    res.update(extra)
    return res


def measure(sh, tol_us=2_000, assoc_kw=None, lfo=True):
    """Return a dict of equal-length arrays (MEASURE_COLUMNS), one entry per (decision time, object, lag k >= 1,
    arm in lag, shift or a control) with an earlier position.

    Withheld and events-withheld rows are attached (contract 4.1), never output. Rows without a sync partner, without
    a current or earlier position or with zero displacement are skipped and counted in '_skipped'.
    """
    meta = sh["meta"]
    mode = _mode(meta)
    lab_us = np.asarray(sh["lab_us"])
    tracks, track_src = recording_tracks(sh, assoc_kw)
    lab_key = {(int(t), int(r)): i for i, (t, r) in enumerate(zip(sh["lab_t_idx"], sh["lab_row"]))}
    tindex = _plan.TrackIndex(sh["lab_t_idx"], tracks, sh["lab_box"])
    interval = _interval(sh)
    groups = _index_rows(sh)
    R = _Rows(sh)
    arms_all = np.asarray(sh["arm"]).astype(np.int64)
    has_wh = bool((arms_all == _WH).any())
    has_ew = bool((arms_all == _EW).any()) and mode != "persistent"
    t_us_rows = np.asarray(sh["t_us"]).astype(np.int64)
    ref_rows = np.asarray(sh["ref_us"]).astype(np.int64)
    shift_rows = np.asarray(sh["shift"], dtype=np.float64)
    rec = canonical_rec(meta["rec"])
    out = {c: [] for c in MEASURE_COLUMNS}
    skipped = dict(no_label=0, no_sync=0, no_now=0, no_old=0, zero_disp=0, no_withheld=0, no_events_withheld=0)
    wcache, cvcache = {}, {}
    nan = float("nan")
    for (ti, ob), g in groups.items():
        li = lab_key.get((ti, ob))
        if li is None:
            skipped["no_label"] += 1
            continue
        q0 = g.get((_SYNC, 0))
        if q0 is None:
            skipped["no_sync"] += 1
            continue
        gt = np.asarray(sh["lab_box"][li], dtype=np.float64)
        tr = int(tracks[li])
        cls = int(sh["lab_cls"][li])
        c_t = _centers(gt)
        size = float(np.sqrt(max(gt[2] - gt[0], EPS) * max(gt[3] - gt[1], EPS)))
        # current centre without the label at t (the same function placed the probe's shift and paste arms)
        c_now = _plan.now_centre(tindex, lab_us, ti, tr, interval)
        if c_now is None:
            skipped["no_now"] += 1
            continue
        c_lfo = c_now if lfo else None
        q1 = g.get((_LAG, 1))  # the lag-1 row: the reference of the DSEC protocol analysis (frame at the window start)
        qw0 = g.get((_WH, 0))
        qe = g.get((_EW, 0)) if mode != "persistent" else None
        cp0 = R.centre(q0)
        e0 = cp0 - c_t
        iou_sync = _iou(_xyxy(R.box[q0]), gt)
        cse_sync = float(e0 @ e0)
        ce_sync = R.ce(q0, cls)
        if tr not in cvcache:
            cvcache[tr] = {}
        if ti not in cvcache[tr]:
            cvcache[tr][ti] = _jitter.cv_residual(tindex, lab_us, ti, tr, interval)
        cv = cvcache[tr][ti]
        for (arm, k), q in sorted(g.items(), key=lambda kv: kv[1]):
            if arm in _NOT_OUTPUT or k <= 0:
                continue
            # earlier position: the label at the timestamp of the frame k intervals before t
            t_q = int(t_us_rows[q])
            t_old = int(ref_rows[q]) if int(ref_rows[q]) >= 0 else t_q - k * int(meta["frame_interval_us"])
            j = _label_index(lab_us, t_old, tol_us)
            c_old = _plan.old_centre(tindex, lab_us, j, tr, ti, interval, k=k) if j >= 0 else None
            if c_old is None:
                skipped["no_old"] += 1
                continue
            d = c_now - c_old
            dn = float(np.linalg.norm(d))
            if dn < EPS:
                skipped["zero_disp"] += 1
                continue
            uh = d / dn
            nh = np.array([-uh[1], uh[0]])
            cp = R.centre(q)
            e = cp - c_t
            dt_ms = (t_q - int(lab_us[j])) / 1000.0
            par, par_sync = float(e @ uh), float(e0 @ uh)
            ce = R.ce(q, cls)
            out["rec"].append(rec)
            out["t_idx"].append(ti)
            out["obj"].append(ob)
            out["cls"].append(cls)
            out["k"].append(k)
            out["arm"].append(arm)
            out["t_us"].append(t_q)
            out["d"].append(dn)
            out["s"].append(size)
            out["rho"].append(dn / size)
            out["rho_int"].append(dn / size / k)
            out["dt_ms"].append(dt_ms)
            out["speed"].append(dn / max(dt_ms, EPS))  # px per ms
            out["par"].append(par)
            out["perp"].append(float(e @ nh))
            out["par_sync"].append(par_sync)
            out["perp_sync"].append(float(e0 @ nh))
            w, h = max(R.box[q, 2], EPS), max(R.box[q, 3], EPS)
            w0, h0 = max(R.box[q0, 2], EPS), max(R.box[q0, 3], EPS)
            out["dlogw"].append(float(np.log(w / w0)))
            out["dlogh"].append(float(np.log(h / h0)))
            out["ce"].append(ce)
            out["ce_sync"].append(ce_sync)
            out["pres"].append(R.pres(q))
            out["pres_sync"].append(R.pres(q0))
            if c_lfo is not None:
                out["par_lfo"].append(float((cp - c_lfo) @ uh))
                out["par_sync_lfo"].append(float((cp0 - c_lfo) @ uh))
            else:
                out["par_lfo"].append(nan)
                out["par_sync_lfo"].append(nan)
            out["gR"].append(float(R.gR[q]))
            out["gR_sync"].append(float(R.gR[q0]))
            out["shift_par"].append(float(shift_rows[q] @ uh))
            if q1 is not None:
                e1 = R.centre(q1) - c_t
                out["par_ref1"].append(float(e1 @ uh))
                out["perp_ref1"].append(float(e1 @ nh))
                out["ce_ref1"].append(R.ce(q1, cls))
            else:
                out["par_ref1"].append(nan)
                out["perp_ref1"].append(nan)
                out["ce_ref1"].append(nan)
            # frame-withheld row of this row's stream (k_w = k on persistent cells, else 0), on this row's u_hat
            qw = g.get((_WH, k if mode == "persistent" else 0))
            if qw is not None:
                ew = R.centre(qw) - c_t
                par_wh, ce_wh = float(ew @ uh), R.ce(qw, cls)
                out["par_wh"].append(par_wh)
                out["perp_wh"].append(float(ew @ nh))
                out["ce_wh"].append(ce_wh)
                out["pres_wh"].append(R.pres(qw))
                out["v_box"].append(par_wh ** 2 - par ** 2)
                out["v_id"].append(ce_wh - ce)
            else:
                if has_wh:
                    skipped["no_withheld"] += 1
                for c in ("par_wh", "perp_wh", "ce_wh", "pres_wh", "v_box", "v_id"):
                    out[c].append(nan)
            # V0 and V_id0 use the withheld row with k_w = 0 (stream 0 on persistent cells)
            if qw0 is not None:
                par_wh0 = float((R.centre(qw0) - c_t) @ uh)
                out["v0"].append(par_wh0 ** 2 - par_sync ** 2)
                out["v_id0"].append(R.ce(qw0, cls) - ce_sync)
            else:
                out["v0"].append(nan)
                out["v_id0"].append(nan)
            # events-withheld row (k = 0; step and stateless cells)
            if qe is not None:
                ee = R.centre(qe) - c_t
                out["par_ew"].append(float(ee @ uh))
                out["perp_ew"].append(float(ee @ nh))
                out["ce_ew"].append(R.ce(qe, cls))
                out["pres_ew"].append(R.pres(qe))
            else:
                if has_ew:
                    skipped["no_events_withheld"] += 1
                for c in ("par_ew", "perp_ew", "ce_ew", "pres_ew"):
                    out[c].append(nan)
            # label-noise weights and fitted sizes of the two centre estimators
            wkey = (ti, tr, j, k)
            fw = wcache.get(wkey)
            if fw is None:
                fw = _plan.fit_weights(tindex, lab_us, ti, j, tr, interval, k=k)
                if fw is not None:
                    s_now = float(_plan.apply_weights(tindex, fw["now_idx"], fw["now_w"], tr, fn=_plan._size))
                    s_old = float(_plan.apply_weights(tindex, fw["old_idx"], fw["old_w"], tr, fn=_plan._size))
                    fw = dict(fw, dlog_s=(float(np.log(s_now / s_old)) if s_now > EPS and s_old > EPS else nan))
                wcache[wkey] = fw
            if fw is not None:
                out["a"].append(fw["a"])
                out["b"].append(fw["b"])
                out["c"].append(fw["c"])
                out["dlog_s_true"].append(fw["dlog_s"])
            else:
                for c in ("a", "b", "c", "dlog_s_true"):
                    out[c].append(nan)
            out["cv_resid"].append(cv)
            out["iou"].append(_iou(_xyxy(R.box[q]), gt))
            out["iou_sync"].append(iou_sync)
            out["cse"].append(float(e @ e))
            out["cse_sync"].append(cse_sync)
            out["ev_support"].append(int(R.ev[q]))
    return _finish(out, MEASURE_COLUMNS, {"_skipped": skipped, "_track_source": track_src, "_cell": meta["cell"],
                                          "_mode": mode})


def measure_k0(sh, tol_us=2_000, assoc_kw=None):
    """One row per (t_idx, obj) with a sync row (K0_COLUMNS): 2-D centre errors relative to the label at t of the
    sync, withheld (k_w = 0 in every mode) and events-withheld rows, their squared errors, cross-entropies and
    presence. Missing arms give nan. tol_us and assoc_kw are accepted for a uniform call (no track is needed)."""
    meta = sh["meta"]
    mode = _mode(meta)
    lab_key = {(int(t), int(r)): i for i, (t, r) in enumerate(zip(sh["lab_t_idx"], sh["lab_row"]))}
    groups = _index_rows(sh)
    R = _Rows(sh)
    rec = canonical_rec(meta["rec"])
    out = {c: [] for c in K0_COLUMNS}
    skipped = dict(no_label=0, no_sync=0)
    nan = float("nan")
    for (ti, ob), g in groups.items():
        li = lab_key.get((ti, ob))
        if li is None:
            skipped["no_label"] += 1
            continue
        q0 = g.get((_SYNC, 0))
        if q0 is None:
            skipped["no_sync"] += 1
            continue
        gt = np.asarray(sh["lab_box"][li], dtype=np.float64)
        cls = int(sh["lab_cls"][li])
        c_t = _centers(gt)
        out["rec"].append(rec)
        out["t_idx"].append(ti)
        out["obj"].append(ob)
        out["cls"].append(cls)
        out["s"].append(float(np.sqrt(max(gt[2] - gt[0], EPS) * max(gt[3] - gt[1], EPS))))
        for tag, q in (("sync", q0), ("wh", g.get((_WH, 0))), ("ew", g.get((_EW, 0)))):
            if q is None:
                for c in ("ex_", "ey_", "se_", "ce_", "pres_"):
                    out[c + tag].append(nan)
                continue
            e = R.centre(q) - c_t
            out["ex_" + tag].append(float(e[0]))
            out["ey_" + tag].append(float(e[1]))
            out["se_" + tag].append(float(e @ e))
            out["ce_" + tag].append(R.ce(q, cls))
            out["pres_" + tag].append(R.pres(q))
        out["ev_support"].append(int(R.ev[q0]))
    return _finish(out, K0_COLUMNS, {"_skipped": skipped, "_track_source": "n/a", "_cell": meta["cell"],
                                     "_mode": mode})


def measure_new_objects(sh, tol_us=2_000, assoc_kw=None):
    """Objects first labelled after the capture of the stale frame (E17): one row per lag row (k >= 1) with a sync
    row whose track's first label time lies strictly after ref_us + tol_us (NEW_OBJECT_COLUMNS). Tracks with id -1
    are skipped."""
    meta = sh["meta"]
    mode = _mode(meta)
    lab_us = np.asarray(sh["lab_us"]).astype(np.int64)
    tracks, track_src = recording_tracks(sh, assoc_kw)
    lab_key = {(int(t), int(r)): i for i, (t, r) in enumerate(zip(sh["lab_t_idx"], sh["lab_row"]))}
    first = {}
    for i, tr in enumerate(tracks):
        tr = int(tr)
        if tr < 0:
            continue
        t = int(lab_us[int(sh["lab_t_idx"][i])])
        if tr not in first or t < first[tr]:
            first[tr] = t
    groups = _index_rows(sh)
    R = _Rows(sh)
    t_us_rows = np.asarray(sh["t_us"]).astype(np.int64)
    ref_rows = np.asarray(sh["ref_us"]).astype(np.int64)
    rec = canonical_rec(meta["rec"])
    out = {c: [] for c in NEW_OBJECT_COLUMNS}
    skipped = dict(no_label=0, no_sync=0, no_track=0)
    for (ti, ob), g in groups.items():
        lags = [(k, q) for (a, k), q in g.items() if a == _LAG and k >= 1]
        if not lags:
            continue
        li = lab_key.get((ti, ob))
        if li is None:
            skipped["no_label"] += 1
            continue
        tr = int(tracks[li])
        if tr < 0:
            skipped["no_track"] += 1
            continue
        q0 = g.get((_SYNC, 0))
        if q0 is None:
            skipped["no_sync"] += 1
            continue
        gt = np.asarray(sh["lab_box"][li], dtype=np.float64)
        cls = int(sh["lab_cls"][li])
        c_t = _centers(gt)
        e0 = R.centre(q0) - c_t
        for k, q in sorted(lags):
            ref = int(ref_rows[q]) if int(ref_rows[q]) >= 0 else int(t_us_rows[q]) - k * int(meta["frame_interval_us"])
            if not first[tr] > ref + int(tol_us):
                continue
            e = R.centre(q) - c_t
            out["rec"].append(rec)
            out["t_idx"].append(ti)
            out["obj"].append(ob)
            out["cls"].append(cls)
            out["k"].append(k)
            out["s"].append(float(np.sqrt(max(gt[2] - gt[0], EPS) * max(gt[3] - gt[1], EPS))))
            out["ce_lag"].append(R.ce(q, cls))
            out["ce_sync"].append(R.ce(q0, cls))
            out["pres_lag"].append(R.pres(q))
            out["pres_sync"].append(R.pres(q0))
            out["cse_lag"].append(float(e @ e))
            out["cse_sync"].append(float(e0 @ e0))
            out["iou_lag"].append(_iou(_xyxy(R.box[q]), gt))
            out["iou_sync"].append(_iou(_xyxy(R.box[q0]), gt))
    return _finish(out, NEW_OBJECT_COLUMNS, {"_skipped": skipped, "_track_source": track_src, "_cell": meta["cell"],
                                             "_mode": mode})


def label_geometry(sh, decisions_only=True, ks=(1, 2, 3, 4), include_missing=False, tol_us=2_000):
    """Per (label time, evaluated object, k) the label-only geometry (GEOMETRY_COLUMNS): components and length of d,
    size, rho, speed (px/ms), class and the estimator weights a, b, c (p11.plan.fit_weights).

    d uses the same estimators as the probes and the analysis (current centre without the label at t). Objects the
    evaluator ignores (lab_eval 0) are not counted. decisions_only: only label times probed in this run
    (lab_decision). include_missing: objects without an earlier position or without a current centre appear with
    has_disp False and nan geometry (the worst case of E15); else they are left out."""
    meta = sh["meta"]
    tracks, _ = recording_tracks(sh)
    lab_us, t_idx, rows, box = np.asarray(sh["lab_us"]), sh["lab_t_idx"], sh["lab_row"], sh["lab_box"]
    frame_us = np.asarray(sh["lab_frame_us"]) if "lab_frame_us" in sh else lab_us
    fidx = sh["lab_frame_idx"] if "lab_frame_idx" in sh else np.searchsorted(frame_us, lab_us)
    tindex = _plan.TrackIndex(t_idx, tracks, box)
    interval = _plan.frame_interval_us(frame_us) if len(frame_us) > 1 else float(meta.get("frame_interval_us", 0))
    evalf = sh["lab_eval"] if "lab_eval" in sh else np.ones(len(t_idx), np.int8)
    dec = np.nonzero(sh["lab_decision"])[0] if (decisions_only and "lab_decision" in sh) else np.arange(len(lab_us))
    by_t = {}
    for q in range(len(t_idx)):
        by_t.setdefault(int(t_idx[q]), []).append(q)
    out = {c: [] for c in GEOMETRY_COLUMNS}
    rec = canonical_rec(meta["rec"])
    nan = float("nan")
    for li in dec:
        li = int(li)
        f = int(fidx[li])
        for k in ks:
            k = int(k)
            j = -1
            if 0 <= f - k < len(frame_us):
                j = _label_index(lab_us, int(frame_us[f - k]), tol_us)
            for q in by_t.get(li, []):
                if not evalf[q]:
                    continue
                tr = int(tracks[q])
                b = box[q]
                s = float(np.sqrt(max(float(b[2]) - float(b[0]), EPS) * max(float(b[3]) - float(b[1]), EPS)))
                co = _plan.old_centre(tindex, lab_us, j, tr, li, interval, k=k) if j >= 0 else None
                cn = _plan.now_centre(tindex, lab_us, li, tr, interval) if co is not None else None
                if co is None or cn is None:
                    if not include_missing:
                        continue
                    vals = dict(dx=nan, dy=nan, d=nan, rho=nan, speed=nan, a=nan, b=nan, c=nan, has_disp=False)
                else:
                    dv = cn - co
                    d = float(np.linalg.norm(dv))
                    dt_ms = (int(lab_us[li]) - int(lab_us[j])) / 1000.0
                    fw = _plan.fit_weights(tindex, lab_us, li, j, tr, interval, k=k)
                    vals = dict(dx=float(dv[0]), dy=float(dv[1]), d=d, rho=d / s, speed=d / max(dt_ms, EPS),
                                a=fw["a"], b=fw["b"], c=fw["c"], has_disp=True)
                out["rec"].append(rec)
                out["t_idx"].append(li)
                out["row"].append(int(rows[q]))
                out["k"].append(k)
                out["s"].append(s)
                out["cls"].append(int(sh["lab_cls"][q]))
                for c, v in vals.items():
                    out[c].append(v)
    return _finish(out, GEOMETRY_COLUMNS, {})


def concat(tables):
    """Concatenate tables of one kind; '_skipped' counts are summed (keys present in only some tables included),
    '_cell' and '_mode' are those of the first table."""
    tables = [t for t in tables if t is not None]
    keys = [k for k in tables[0] if not k.startswith("_")]
    out = {k: np.concatenate([np.asarray(t[k]) for t in tables]) for k in keys}
    out["_skipped"] = {}
    for t in tables:
        for k, v in (t.get("_skipped") or {}).items():
            out["_skipped"][k] = out["_skipped"].get(k, 0) + v
    out["_cell"] = tables[0].get("_cell")
    out["_mode"] = tables[0].get("_mode")
    return out


def select(tab, mask):
    return {k: (v[mask] if isinstance(v, np.ndarray) else v) for k, v in tab.items()}


def arm_mask(tab, arm, k=None):
    m = tab["arm"] == ARMS[arm]
    if k is not None:
        m &= tab["k"] == k
    return m


# --- statistics on a (possibly resampled) table -------------------------------------------------------------------

def lag_fraction(tab):
    """Regression through the origin of -paired shift on displacement: lambda."""
    s = tab["par"] - tab["par_sync"]
    return float(-(s * tab["d"]).sum() / max((tab["d"] ** 2).sum(), EPS))


def inherited_latency_ms(tab):
    """Mean of -paired shift / speed, in ms."""
    s = tab["par"] - tab["par_sync"]
    return float(np.mean(-s / np.maximum(tab["speed"], EPS)))


def cost(tab, use_lfo=False):
    a, b = ("par_lfo", "par_sync_lfo") if use_lfo else ("par", "par_sync")
    v = tab[a] ** 2 - tab[b] ** 2
    v = v[np.isfinite(v)]
    return float(v.mean()) if len(v) else np.nan


def identity_cost(tab):
    return float(np.mean(tab["ce"] - tab["ce_sync"]))


def kappa_pairs(tab_lag, tab_shift, key_cols=("rec", "t_idx", "obj", "k")):
    """Row pairs (lag index, shift index) of the objects present in both tables, and the number of distinct keys.
    A key that occurs m times in both tables (a recording drawn m times) gives m pairs."""
    def keyset(t):
        d = {}
        cols = [t[c] for c in key_cols]
        for i in range(len(t["k"])):
            d.setdefault(tuple(col[i] for col in cols), []).append(i)
        return d
    kl, ks = keyset(tab_lag), keyset(tab_shift)
    common = sorted(set(kl) & set(ks))
    pairs = [(a, b) for c in common for a, b in zip(kl[c], ks[c])]
    il = np.array([a for a, _ in pairs], dtype=int)
    is_ = np.array([b for _, b in pairs], dtype=int)
    return il, is_, len(common)


def kappa(tab_lag, tab_shift, key_cols=("rec", "t_idx", "obj", "k")):
    """Ratio of summed costs over the objects present in both arms (same object, same decision time, same k).

    In a bootstrap replicate a recording drawn m times appears m times in both tables under the same key; the copies
    are paired in order, so the recording carries weight m, as the cluster bootstrap requires."""
    il, is_, ncommon = kappa_pairs(tab_lag, tab_shift, key_cols)
    if ncommon == 0:
        return np.nan, 0
    common = range(ncommon)
    cl = tab_lag["par"][il] ** 2 - tab_lag["par_sync"][il] ** 2
    csh = tab_shift["par"][is_] ** 2 - tab_shift["par_sync"][is_] ** 2
    den = csh.sum()
    return (float(cl.sum() / den) if abs(den) > EPS else np.nan), len(common)
