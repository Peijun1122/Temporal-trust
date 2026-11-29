"""FRN label files of the DSEC dataset: reading, image names and the class map of the DSEC-Det conversion.

numpy only and Python 3.8 compatible: FRN-based code can import it, and
scripts/dsecdet_to_frn_csv.py writes the files in the base environment.

The parsing rules are those of the CSV reader of FRN's DSEC loader, which that loader
applies to the label files: rows 'name,x1,y1,x2,y2,class'; 'name,,,,,' lists an image
without boxes; integer corners; a box with x2 <= x1 or y2 <= y1 raises; boxes narrower or lower than one pixel are
skipped (with integer corners none is); an unknown class raises; the overlay reads only the first six columns. The
conversion writes the DSEC-Det track id as a seventh column, which read_frn_csv returns (-1 when it is absent).

DSEC-Det classes (object_detections/left/tracks.npy, class_id 0..7) map to FRN's three DSEC classes: pedestrian and
rider to person, car to car, bus and truck to large_vehicle. Bicycle, motorcycle and train become ignore regions,
stored in labels_ignore_<split>.csv with the class 'ignore' and read by read_ignore_csv.
"""
import csv
import os
from collections import OrderedDict

import numpy as np

CLASSES_FRN_DSEC = ("person", "large_vehicle", "car")  # labels_filtered_map.csv: person,0 large_vehicle,1 car,2
DSEC_DET_CLASSES = ("pedestrian", "rider", "car", "bus", "truck", "bicycle", "motorcycle", "train")  # class_id order
CLASS_MAP = {0: "person", 1: "person", 2: "car", 3: "large_vehicle", 4: "large_vehicle"}  # 5, 6, 7: ignore
IGNORE_CLASS = "ignore"
FRAME_WH = (640, 480)  # pixel frame of the DSEC-Det labels and of FRN's DSEC input (the distorted event camera)


def _int(text, path, line, what):
    try:
        return int(text)
    except ValueError:
        raise ValueError("{} line {}: {} {!r} is not an integer".format(path, line, what, text))


def _fields(row, path, line):
    if len(row) < 6:
        raise ValueError("{} line {}: {} fields, at least 6 expected".format(path, line, len(row)))
    return row[:6]


def read_frn_csv(path, classes):
    """An FRN label file -> (image names in file order, {name: (n, 5) float64 x1 y1 x2 y2 class index},
    {name: (n,) int64 track ids}).

    The rules of the module docstring; the seventh column, when present and not empty, is the track id
    of the box, else -1. Every name appears in all three results, an image without boxes with empty arrays."""
    index = {c: i for i, c in enumerate(classes)}
    rows, ids = OrderedDict(), OrderedDict()
    with open(path, "r", newline="") as f:
        for line, row in enumerate(csv.reader(f, delimiter=","), 1):
            if not row:
                continue
            name, x1, y1, x2, y2, cls = _fields(row, path, line)
            boxes = rows.setdefault(name, [])
            tracks = ids.setdefault(name, [])
            if (x1, y1, x2, y2, cls) == ("", "", "", "", ""):
                continue
            x1, y1, x2, y2 = (_int(v, path, line, "corner") for v in (x1, y1, x2, y2))
            if x2 <= x1 or y2 <= y1:
                raise ValueError("{} line {}: box without area".format(path, line))
            if cls not in index:
                raise ValueError("{} line {}: unknown class {!r} (classes: {})".format(path, line, cls, classes))
            if (x2 - x1) < 1 or (y2 - y1) < 1:
                continue
            boxes.append((x1, y1, x2, y2, index[cls]))
            tracks.append(_int(row[6], path, line, "track id") if len(row) > 6 and row[6].strip() else -1)
    names = list(rows)
    table = {n: np.asarray(b, np.float64).reshape(-1, 5) for n, b in rows.items()}
    track_ids = {n: np.asarray(t, np.int64).reshape(-1) for n, t in ids.items()}
    return names, table, track_ids


def read_ignore_csv(path):
    """labels_ignore_<split>.csv -> {name: (m, 4) float64 x1 y1 x2 y2} in file order.

    Rows 'name,x1,y1,x2,y2,ignore[,track_id]' with the corner rules of read_frn_csv; a class other than 'ignore'
    raises. A row 'name,,,,,' lists the name with no region."""
    out = OrderedDict()
    with open(path, "r", newline="") as f:
        for line, row in enumerate(csv.reader(f, delimiter=","), 1):
            if not row:
                continue
            name, x1, y1, x2, y2, cls = _fields(row, path, line)
            boxes = out.setdefault(name, [])
            if (x1, y1, x2, y2, cls) == ("", "", "", "", ""):
                continue
            x1, y1, x2, y2 = (_int(v, path, line, "corner") for v in (x1, y1, x2, y2))
            if x2 <= x1 or y2 <= y1:
                raise ValueError("{} line {}: region without area".format(path, line))
            if cls != IGNORE_CLASS:
                raise ValueError("{} line {}: class {!r} in an ignore file (expected {!r})".format(
                    path, line, cls, IGNORE_CLASS))
            if (x2 - x1) < 1 or (y2 - y1) < 1:
                continue
            boxes.append((x1, y1, x2, y2))
    return OrderedDict((n, np.asarray(b, np.float64).reshape(-1, 4)) for n, b in out.items())


def image_name(seq, k):
    """'<seq>/left/<k:06d>.npz', the image name of FRN's DSEC label files (left frame k of the sequence)."""
    seq = str(seq)
    if not seq or "/" in seq or "," in seq:
        raise ValueError("sequence name {!r}: not empty, no '/' and no ','".format(seq))
    if int(k) < 0:
        raise ValueError("image index {} < 0".format(k))
    return "{}/left/{:06d}.npz".format(seq, int(k))


def parse_image_name(name):
    """(sequence, image index) of an image name, read as FRN's DSEC loader reads it: the first path part and the integer
    stem of the last one."""
    parts = str(name).split("/")
    return parts[0], int(os.path.splitext(parts[-1])[0])


def round_corners(x, y, w, h, width=FRAME_WH[0], height=FRAME_WH[1]):
    """Integer corners of DSEC-Det boxes (x, y the top-left corner, w, h the size, pixels), in float64:
    x1 = floor(x + 0.5), y1 = floor(y + 0.5), x2 = floor(x + w + 0.5), y2 = floor(y + h + 0.5), clipped to
    [0, width] x [0, height]. -> int64 (n, 4). Boxes with x2 <= x1 or y2 <= y1 are the caller's to drop."""
    x = np.asarray(x, np.float64).reshape(-1)
    y = np.asarray(y, np.float64).reshape(-1)
    w = np.asarray(w, np.float64).reshape(-1)
    h = np.asarray(h, np.float64).reshape(-1)
    x1 = np.clip(np.floor(x + 0.5), 0, width)
    y1 = np.clip(np.floor(y + 0.5), 0, height)
    x2 = np.clip(np.floor(x + w + 0.5), 0, width)
    y2 = np.clip(np.floor(y + h + 0.5), 0, height)
    return np.stack([x1, y1, x2, y2], 1).astype(np.int64)
