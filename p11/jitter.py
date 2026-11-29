"""Label jitter: its scale sigma_j from labels only, the label-only correction factor of kappa, and the residual of
a constant-velocity fit (accelerating and turning objects).

sigma_j (Phase 0, P0-9): the third difference c(m+3) - 3 c(m+2) + 3 c(m+1) - c(m) of a track's centres removes any
motion up to constant acceleration and leaves jitter with variance 20 sigma^2 per axis. The registered estimate is
1.4826 times the median absolute third difference (both axes pooled), divided by sqrt(20). Static objects give a
cross-check (static_sigma).

Kappa factor (P0-10): for a detector that responds to a translation exactly as to the natural lag, kappa computed on
labels with isotropic jitter has the first-order expectation f = sum(d^2 - 3 s^2) / sum(d^2) over the kappa rows,
with d the measured displacement and s^2 = sigma^2 (a + b - 2c) the displacement noise per axis of the row's
estimators (p11.plan.fit_weights).
"""
import numpy as np

from . import plan as _plan

SQRT20 = float(np.sqrt(20.0))
MAD_TO_SIGMA = 1.4826


def _track_rows(lab_t_idx, tracks):
    """{track: sorted label indices} for tracks >= 0 (one entry per label index, as plan.TrackIndex keeps it)."""
    by = {}
    for t, tr in zip(np.asarray(lab_t_idx).reshape(-1), np.asarray(tracks).reshape(-1)):
        tr = int(tr)
        if tr >= 0:
            by.setdefault(tr, set()).add(int(t))
    return {tr: sorted(ts) for tr, ts in by.items()}


def _regular_runs(lab_us, idxs, interval):
    """Maximal runs of consecutive label indices m, m + 1, ... in which every pair is a regular neighbour."""
    runs, cur = [], []
    for m in idxs:
        if cur and m == cur[-1] + 1 and _plan._near(lab_us, m, cur[-1], interval):
            cur.append(m)
        else:
            if cur:
                runs.append(cur)
            cur = [m]
    if cur:
        runs.append(cur)
    return runs


def third_differences(lab_us, lab_t_idx, lab_box, tracks, interval):
    """Third differences of track centres, (n, 2): every window of four consecutive label indices of a track in which
    each consecutive pair is a regular neighbour (plan._near) gives c(m+3) - 3 c(m+2) + 3 c(m+1) - c(m)."""
    tindex = _plan.TrackIndex(lab_t_idx, tracks, lab_box)
    out = []
    for tr, idxs in _track_rows(lab_t_idx, tracks).items():
        for run in _regular_runs(lab_us, idxs, interval):
            if len(run) < 4:
                continue
            c = np.stack([_plan._centre(tindex.box(m, tr)) for m in run])
            out.append(c[3:] - 3 * c[2:-1] + 3 * c[1:-2] - c[:-3])
    return np.concatenate(out).reshape(-1, 2) if out else np.zeros((0, 2))


def sigma_j(diffs):
    """Label jitter per axis from third differences (both axes pooled).

    sigma_px = 1.4826 * mad / sqrt(20) with mad the median absolute third difference (prereg P0-9; the third
    difference has expectation zero for motion up to constant acceleration). mad_about_median, the median absolute
    deviation about the sample median, is reported beside it. Empty input gives nan."""
    v = np.asarray(diffs, dtype=np.float64).reshape(-1)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return {"sigma_px": float("nan"), "mad": float("nan"), "mad_about_median": float("nan"),
                "median": float("nan"), "n": 0}
    mad = float(np.median(np.abs(v)))
    med = float(np.median(v))
    return {"sigma_px": MAD_TO_SIGMA * mad / SQRT20, "mad": mad,
            "mad_about_median": float(np.median(np.abs(v - med))), "median": med, "n": int(len(v))}


def static_sigma(lab_us, lab_t_idx, lab_box, tracks, interval, max_motion_px=1.0, min_len=5):
    """Cross-check of sigma_j from static objects.

    Windows of at least min_len consecutive regular labels of a track whose centre range stays below max_motion_px on
    both axes (greedy, non-overlapping, scanned from the start of each run); sigma^2 = sum |residual about the window
    mean|^2 / (2 sum (n_w - 1)). The range condition selects quiet windows, so the value is a lower reference, not a
    replacement of sigma_j."""
    tindex = _plan.TrackIndex(lab_t_idx, tracks, lab_box)
    ss, dof, nw, nl = 0.0, 0, 0, 0
    for tr, idxs in _track_rows(lab_t_idx, tracks).items():
        for run in _regular_runs(lab_us, idxs, interval):
            if len(run) < min_len:
                continue
            c = np.stack([_plan._centre(tindex.box(m, tr)) for m in run])
            p = 0
            while p + min_len <= len(run):
                e = p + 1
                lo, hi = c[p].copy(), c[p].copy()
                while e < len(run):
                    lo2, hi2 = np.minimum(lo, c[e]), np.maximum(hi, c[e])
                    if np.any(hi2 - lo2 >= max_motion_px):
                        break
                    lo, hi = lo2, hi2
                    e += 1
                if e - p >= min_len:
                    w = c[p:e]
                    ss += float(((w - w.mean(0)) ** 2).sum())
                    dof += len(w) - 1
                    nw += 1
                    nl += len(w)
                    p = e
                else:
                    p += 1
    sigma = float(np.sqrt(ss / (2 * dof))) if dof > 0 else float("nan")
    return {"sigma_px": sigma, "n_windows": nw, "n_labels": nl, "dof": dof}


def kappa_factor(d, a, b, c, sigma_px):
    """Label-only correction factor of kappa: sum(d^2 - 3 sigma^2 (a + b - 2c)) / sum(d^2) over the given rows (the
    kappa rows of a cell: moving objects common to the lag and shift arms). nan when sum(d^2) == 0.

    First-order expectation of kappa for an exactly shift-equivalent detector under isotropic label jitter: with
    s^2 = sigma^2 (a + b - 2c) the displacement noise per axis, E[(d*.u)^2] = |d*|^2 - s^2 and E|d_hat|^2 = |d*|^2 + 2 s^2,
    so kappa = sum (d*.u)^2 / sum |d_hat|^2 has expectation sum(|d_hat|^2 - 3 s^2) / sum |d_hat|^2 in the measured d."""
    d = np.asarray(d, dtype=np.float64).reshape(-1)
    a, b, c = (np.asarray(x, dtype=np.float64).reshape(-1) for x in (a, b, c))
    ok = np.isfinite(d) & np.isfinite(a) & np.isfinite(b) & np.isfinite(c)
    d, a, b, c = d[ok], a[ok], b[ok], c[ok]
    den = float((d ** 2).sum())
    if den <= 0:
        return float("nan")
    s2 = float(sigma_px) ** 2 * (a + b - 2 * c)
    return float((d ** 2 - 3 * s2).sum() / den)


def cv_residual(tindex, label_us, i, track, interval):
    """Largest absolute residual (px, either axis) of the constant-velocity least-squares line through the track's
    labels at i - 2 .. i + 2 that are regular neighbours of i, plus the label at i; nan with fewer than 4 labels."""
    if track is None or int(track) < 0:
        return float("nan")
    idxs = [m for m in (i - 2, i - 1) if _plan._near(label_us, m, i, interval) and tindex.box(m, track) is not None]
    if tindex.box(i, track) is not None:
        idxs.append(i)
    idxs += [m for m in (i + 1, i + 2) if _plan._near(label_us, m, i, interval) and tindex.box(m, track) is not None]
    if len(idxs) < 4:
        return float("nan")
    t = np.array([float(label_us[m]) for m in idxs])
    t = (t - t.mean()) / max(float(np.max(np.abs(t - t.mean()))), 1.0)
    cs = np.stack([_plan._centre(tindex.box(m, track)) for m in idxs])
    A = np.stack([np.ones_like(t), t], 1)
    coef = np.linalg.lstsq(A, cs, rcond=None)[0]
    return float(np.max(np.abs(cs - A @ coef)))
