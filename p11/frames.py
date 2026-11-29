"""Frame interventions on numpy images (H, W[, C]), applied after loading and before the host's transforms.

Shifts and boxes are given in evaluation-grid pixels; ``scale=(sx, sy)`` converts them to frame pixels when the host
encodes the frame at another resolution (ERA-Det's asymmetric-resolution fusion, DSEC frames vs events).
"""
import numpy as np


def _to_frame(v, scale):
    sx, sy = scale
    return v[0] * sx, v[1] * sy


def translate(img, dx, dy, scale=(1.0, 1.0)):
    """Return img translated by (dx, dy) evaluation-grid pixels: out(p) = img(p - u). Borders replicate edge pixels.

    The shift is rounded to whole frame pixels; the applied shift (in evaluation-grid pixels) is returned too.
    """
    fx, fy = _to_frame((dx, dy), scale)
    ix, iy = int(round(fx)), int(round(fy))
    h, w = img.shape[:2]
    if ix == 0 and iy == 0:
        return img.copy(), (0.0, 0.0)
    # source coordinates for each destination pixel, clamped (edge replication)
    xs = np.clip(np.arange(w) - ix, 0, w - 1)
    ys = np.clip(np.arange(h) - iy, 0, h - 1)
    out = img[ys][:, xs]
    return out, (ix / scale[0], iy / scale[1])


def _box_px(box, scale, h, w, margin=0.0):
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    x1, x2 = (x1 - margin * bw) * scale[0], (x2 + margin * bw) * scale[0]
    y1, y2 = (y1 - margin * bh) * scale[1], (y2 + margin * bh) * scale[1]
    xa, xb = int(np.floor(max(0, x1))), int(np.ceil(min(w, x2)))
    ya, yb = int(np.floor(max(0, y1))), int(np.ceil(min(h, y2)))
    return xa, ya, xb, yb


def _resize_nearest(patch, oh, ow):
    try:
        import cv2  # noqa: F401
        return cv2.resize(patch, (ow, oh), interpolation=cv2.INTER_LINEAR)
    except Exception:
        ph, pw = patch.shape[:2]
        ys = np.clip((np.arange(oh) + 0.5) * ph / oh, 0, ph - 1).astype(int)
        xs = np.clip((np.arange(ow) + 0.5) * pw / ow, 0, pw - 1).astype(int)
        return patch[ys][:, xs]


def paste_displacement(sync_img, stale_img, box_now, box_old, scale=(1.0, 1.0), margin=0.1, disp=None):
    """Displacement only: the object's fresh crop is moved to its old position; the area it vacates shows the stale
    frame. Everything else stays synchronous. Returns None if a box falls outside the image.

    disp: the planned displacement from the current to the old centre in evaluation pixels (the shift arm's vector,
    p11.plan); without it the centre difference of the two boxes is used.
    """
    h, w = sync_img.shape[:2]
    out = sync_img.copy()
    xa, ya, xb, yb = _box_px(box_now, scale, h, w, margin)
    if xb <= xa or yb <= ya:
        return None
    out[ya:yb, xa:xb] = stale_img[ya:yb, xa:xb]
    crop = sync_img[ya:yb, xa:xb]
    if disp is None:
        disp = (((box_old[0] + box_old[2]) - (box_now[0] + box_now[2])) / 2.0,
                ((box_old[1] + box_old[3]) - (box_now[1] + box_now[3])) / 2.0)
    dx = disp[0] * scale[0]
    dy = disp[1] * scale[1]
    oxa, oya = int(round(xa + dx)), int(round(ya + dy))
    oxb, oyb = oxa + (xb - xa), oya + (yb - ya)
    if oxa < 0 or oya < 0 or oxb > w or oyb > h:
        return None
    out[oya:oyb, oxa:oxb] = crop
    return out


def paste_appearance(sync_img, stale_img, box_now, box_old, scale=(1.0, 1.0), margin=0.1, disp=None):
    """Appearance only: the stale crop of the object (old box) is resized into the current box of the synchronous frame."""
    h, w = sync_img.shape[:2]
    out = sync_img.copy()
    xa, ya, xb, yb = _box_px(box_now, scale, h, w, margin)
    oa, ob, oc, od = _box_px(box_old, scale, h, w, margin)
    if xb <= xa or yb <= ya or oc <= oa or od <= ob:
        return None
    patch = stale_img[ob:od, oa:oc]
    out[ya:yb, xa:xb] = _resize_nearest(patch, yb - ya, xb - xa)
    return out
