"""Prediction-blind candidates: chosen from the ground truth alone, identical in every arm.

YOLOX-type heads (ERA-Det, FAOD): the grid cell containing the GT centre, on every level; the primary level is chosen
by object size. RetinaNet heads (CAFR): the anchor with the highest IoU to the GT box.
"""
import numpy as np

YOLOX_STRIDES = (8, 16, 32)
# Primary level by object size s = sqrt(w*h) in evaluation pixels. ERA-Flex's own size rule (ERA InfoNCE,
# models/layers/era/losses.py:128-132, thresholds rnndet.yaml:112): level 0 below 32, level 1 below 96, else level 2.
# YOLOX's SimOTA has no size rule; every level is read and stored, the primary level only fixes the default readout.
SIZE_EDGES = (32.0, 96.0)


def yolox_cells(gt_box, grid_hw, strides=YOLOX_STRIDES, input_scale=(1.0, 1.0), size_edges=SIZE_EDGES):
    """Return [(level, gy, gx, flat_index)] for each level and the primary level index.

    gt_box: x1,y1,x2,y2 in evaluation-grid pixels; input_scale maps evaluation-grid pixels to network-input pixels.
    grid_hw: list of (gh, gw) per level, in the order of the head's flattened output (level-major, row-major).
    """
    x1, y1, x2, y2 = gt_box
    cx = 0.5 * (x1 + x2) * input_scale[0]
    cy = 0.5 * (y1 + y2) * input_scale[1]
    s = np.sqrt(max(x2 - x1, 1e-6) * input_scale[0] * max(y2 - y1, 1e-6) * input_scale[1])
    cells, offset = [], 0
    for lv, (st, (gh, gw)) in enumerate(zip(strides, grid_hw)):
        gx = int(np.clip(np.floor(cx / st), 0, gw - 1))
        gy = int(np.clip(np.floor(cy / st), 0, gh - 1))
        cells.append((lv, gy, gx, offset + gy * gw + gx))
        offset += gh * gw
    s_eval = s / np.sqrt(input_scale[0] * input_scale[1])
    primary = 0 if s_eval < size_edges[0] else (1 if s_eval < size_edges[1] else 2)
    return cells, min(primary, len(cells) - 1)


def retinanet_level_offsets(grid_hw, anchors_per_cell=9):
    """Flat-index offsets of the levels of a RetinaNet head (levels concatenated, cells row-major, anchors innermost)."""
    off = [0]
    for gh, gw in grid_hw:
        off.append(off[-1] + gh * gw * anchors_per_cell)
    return np.asarray(off)


def iou_xyxy(a, b):
    """IoU between boxes a (N,4) and b (M,4), x1y1x2y2."""
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-9)


def retinanet_anchor(gt_box, anchors_xyxy, input_scale=(1.0, 1.0)):
    """Index of the anchor (in network-input pixels) with the highest IoU to the GT box, and that IoU."""
    x1, y1, x2, y2 = gt_box
    g = np.array([[x1 * input_scale[0], y1 * input_scale[1], x2 * input_scale[0], y2 * input_scale[1]]])
    ious = iou_xyxy(g, anchors_xyxy)[0]
    i = int(np.argmax(ious))
    return i, float(ious[i])
