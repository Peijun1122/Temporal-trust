"""Residual of a constant-velocity fit to a track's labels (accelerating and turning objects)."""
import numpy as np

from . import plan as _plan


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
