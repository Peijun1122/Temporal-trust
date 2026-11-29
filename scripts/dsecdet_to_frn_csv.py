"""DSEC-Det labels in the CSV form of FRN's DSEC_detection_labels, for CAFR training and
probing on DSEC-Det. CPU only, base environment (numpy
and PyYAML); it reads the DSEC folder and the split file and writes only below --out, through p11.guard.

    python scripts/dsecdet_to_frn_csv.py --dsec /root/autodl-tmp/DSEC \\
        --split-yaml /root/ERA-Flex/data/dsec_utils/dsec_split.yaml --out /root/autodl-tmp/paper11/labels/dsecdet_frn
    python scripts/dsecdet_to_frn_csv.py --selftest DIR     # synthetic DSEC folder in DIR, converted and checked

Input per split (the split file of ERA-Flex: train 41, val 6, test 13 sequences) and sequence (<dsec>/train/<seq> or
<dsec>/test/<seq>): images/timestamps.txt and object_detections/left/tracks.npy (fields t, x, y, w, h, class_id,
track_id; the 640 x 480 distorted event frame, the frame of the server's DSEC frame caches, so no calibration warp
is needed). The rows of image k are the rows with t == timestamps[k]; rows whose t is no image time are counted as
unmatched and left out.

Output below --out (an existing folder is refused):
  DSEC_detection_labels/labels_filtered_<split>.csv   'name,x1,y1,x2,y2,class,track_id' per kept box; an image with
      track rows but no kept box is listed as 'name,,,,,' (six fields, FRN's form of an image without boxes)
  DSEC_detection_labels/labels_ignore_<split>.csv     'name,x1,y1,x2,y2,ignore,track_id' per ignore region
  DSEC_detection_labels/labels_filtered_map.csv       person,0 / large_vehicle,1 / car,2 (the overlay checks it)
  CONVERTED.json                                      sources, SHA-256 of the split file and of the code, counts;
                                                      written last, after the files were read back and checked
name = '<seq>/left/<k:06d>.npz' (p11.frncsv.image_name). Classes (p11.frncsv.CLASS_MAP): pedestrian and rider ->
person, car -> car, bus and truck -> large_vehicle; bicycle, motorcycle and train -> ignore regions. Corners
x1 = floor(x + 0.5), y1 = floor(y + 0.5), x2 = floor(x + w + 0.5), y2 = floor(y + h + 0.5), clipped to [0, 640] x
[0, 480]; boxes with x2 <= x1 or y2 <= y1 after clipping are dropped and counted. Rows are sorted by image name, then
x1, y1, x2, y2, class and track id. After writing, every CSV is read back with p11.frncsv and its counts are compared
with the conversion; the sequence sets of the splits must be pairwise disjoint (train and test above all).
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
from p11 import frncsv, guard  # noqa: E402

SCHEMA = "p11.dsecdet_frn.v1"
SPLITS = ("train", "val", "test")
TRACK_FIELDS = ("t", "x", "y", "w", "h", "class_id", "track_id")
LABEL_DIR = "DSEC_detection_labels"


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _rel(path, start):
    """Relative path with '/' separators (the same key on every platform)."""
    return os.path.relpath(path, start).replace(os.sep, "/")


class ConversionError(Exception):
    """Input that cannot be converted as specified; nothing is written."""


# ------------------------------------------------------------------------------------------------ inputs
def read_split_file(path):
    """{split: [sequence, ...]} of the splits present in the split file (train, val, test)."""
    import yaml
    with open(path, encoding="utf-8") as f:
        d = yaml.safe_load(f)
    if not isinstance(d, dict):
        raise ConversionError("{}: not a mapping of splits".format(path))
    out = {}
    for s in SPLITS:
        v = d.get(s)
        if v is None:
            continue
        if not isinstance(v, list) or not all(isinstance(x, str) and x for x in v):
            raise ConversionError("{}: split {} is not a list of sequence names".format(path, s))
        dup = sorted(set(x for x in v if v.count(x) > 1))
        if dup:
            raise ConversionError("{}: split {} lists {} twice".format(path, s, dup))
        out[s] = list(v)
    return out


def overlaps(seqs_by_split):
    """[(split a, split b, common sequences)] for every pair of splits that share a sequence."""
    names = [s for s in SPLITS if s in seqs_by_split]
    found = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            common = sorted(set(seqs_by_split[a]) & set(seqs_by_split[b]))
            if common:
                found.append((a, b, common))
    return found


def locate(dsec, seq):
    for sub in ("train", "test"):
        d = os.path.join(dsec, sub, seq)
        if os.path.isdir(d):
            return d
    return None


def read_sequence(d):
    """(image timestamps int64 (n,), track rows) of one sequence folder."""
    ts_file = os.path.join(d, "images", "timestamps.txt")
    tr_file = os.path.join(d, "object_detections", "left", "tracks.npy")
    for p in (ts_file, tr_file):
        if not os.path.isfile(p):
            raise ConversionError("missing {}".format(p))
    ts = np.loadtxt(ts_file, dtype=np.int64).reshape(-1)
    tr = np.load(tr_file, allow_pickle=False)
    names = tr.dtype.names or ()
    missing = [f for f in TRACK_FIELDS if f not in names]
    if missing:
        raise ConversionError("{}: fields {} missing (has {})".format(tr_file, missing, list(names)))
    return ts, tr


# ------------------------------------------------------------------------------------------------ conversion
def new_counts():
    return dict(sequences=0, track_rows=0, unmatched_rows=0, images=0, images_without_boxes=0, boxes=0,
                boxes_per_class={c: 0 for c in frncsv.CLASSES_FRN_DSEC}, ignore_boxes=0,
                ignore_per_class={frncsv.DSEC_DET_CLASSES[c]: 0 for c in range(len(frncsv.DSEC_DET_CLASSES))
                                  if c not in frncsv.CLASS_MAP},
                dropped_boxes=0, dropped_ignore=0, nonfinite_rows=0,
                rows_per_dsec_class={c: 0 for c in frncsv.DSEC_DET_CLASSES})


def convert_sequence(seq, ts, tr, counts):
    """Label lines, ignore lines and per-sequence counts of one sequence; counts (of its split) are updated.

    -> (labels: [(sort key, line)], ignore: [(sort key, line)], seq_counts)."""
    t = np.asarray(tr["t"]).astype(np.int64)
    cid = np.asarray(tr["class_id"]).astype(np.int64)
    tid = np.asarray(tr["track_id"]).astype(np.int64)
    n_cls = len(frncsv.DSEC_DET_CLASSES)
    bad = sorted(set(cid[(cid < 0) | (cid >= n_cls)].tolist()))
    if bad:
        raise ConversionError("{}: unknown class ids {} (DSEC-Det has {} classes)".format(seq, bad, n_cls))
    xywh = [np.asarray(tr[f], np.float64) for f in ("x", "y", "w", "h")]
    finite = np.all(np.isfinite(np.stack(xywh, 1)), 1) if len(t) else np.zeros(0, bool)
    corners = frncsv.round_corners(*[np.where(finite, v, 0.0) for v in xywh])
    # image of every row: t == timestamps[k]; a timestamp shared by two images would make the rows ambiguous
    u, c = np.unique(ts, return_counts=True)
    dup = u[c > 1]
    if len(dup) and np.isin(t, dup).any():
        raise ConversionError("{}: two images share a timestamp that has track rows ({})".format(seq, dup[:3].tolist()))
    order = np.argsort(ts, kind="stable")
    k_of_row = np.full(len(t), -1, np.int64)
    if len(ts) and len(t):
        pos = np.minimum(np.searchsorted(ts[order], t), len(ts) - 1)
        hit = ts[order][pos] == t
        k_of_row[hit] = order[pos[hit]]
    sc = dict(track_rows=int(len(t)), unmatched_rows=int((k_of_row < 0).sum()), images=0, boxes=0, ignore_boxes=0,
              dropped=0)
    counts["sequences"] += 1
    counts["track_rows"] += sc["track_rows"]
    counts["unmatched_rows"] += sc["unmatched_rows"]
    for c_ in range(n_cls):
        counts["rows_per_dsec_class"][frncsv.DSEC_DET_CLASSES[c_]] += int((cid == c_).sum())
    labels, ignore = [], []
    rows_sorted = np.argsort(k_of_row, kind="stable")
    ks = k_of_row[rows_sorted]
    starts = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]]) if len(ks) else np.zeros(0, np.int64)
    for a, b in zip(starts, list(starts[1:]) + [len(ks)]):
        k = int(ks[a])
        if k < 0:
            continue
        name = frncsv.image_name(seq, k)
        kept = 0
        for r in rows_sorted[a:b]:
            r = int(r)
            x1, y1, x2, y2 = (int(v) for v in corners[r])
            cls_id = int(cid[r])
            is_ignore = cls_id not in frncsv.CLASS_MAP
            if not finite[r]:
                counts["nonfinite_rows"] += 1
            if not finite[r] or x2 <= x1 or y2 <= y1:
                counts["dropped_ignore" if is_ignore else "dropped_boxes"] += 1
                sc["dropped"] += 1
                continue
            if is_ignore:
                key = (name, x1, y1, x2, y2, frncsv.IGNORE_CLASS, int(tid[r]))
                ignore.append((key, "{},{},{},{},{},{},{}".format(*key)))
                counts["ignore_boxes"] += 1
                counts["ignore_per_class"][frncsv.DSEC_DET_CLASSES[cls_id]] += 1
                sc["ignore_boxes"] += 1
                continue
            cname = frncsv.CLASS_MAP[cls_id]
            key = (name, x1, y1, x2, y2, frncsv.CLASSES_FRN_DSEC.index(cname), int(tid[r]))
            labels.append((key, "{},{},{},{},{},{},{}".format(name, x1, y1, x2, y2, cname, int(tid[r]))))
            counts["boxes"] += 1
            counts["boxes_per_class"][cname] += 1
            sc["boxes"] += 1
            kept += 1
        counts["images"] += 1
        sc["images"] += 1
        if not kept:  # labelled image without a kept box: FRN's empty-image row
            labels.append(((name, -1, -1, -1, -1, -1, -1), "{},,,,,".format(name)))
            counts["images_without_boxes"] += 1
    return labels, ignore, sc


def convert(dsec, split_yaml, out, splits=SPLITS, log=print):
    """Convert, write, read back and check. -> the CONVERTED.json dict. Raises ConversionError before anything is
    written when the input is incomplete, and after writing when the files do not read back as converted (then
    CONVERTED.json is not written)."""
    seqs_by_split = read_split_file(split_yaml)
    missing_splits = [s for s in splits if s not in seqs_by_split]
    if missing_splits:
        raise ConversionError("{} has no split {}".format(split_yaml, missing_splits))
    shared = overlaps(seqs_by_split)
    if shared:
        raise ConversionError("the splits of {} share sequences: {}".format(
            split_yaml, "; ".join("{} and {}: {}".format(a, b, c) for a, b, c in shared)))
    if os.path.exists(out):
        raise ConversionError("{} exists: the conversion never writes into an existing folder (move it aside)"
                              .format(out))
    guard.check_write(out)
    # read and convert everything first, so that an incomplete input writes nothing
    problems, result = [], {}
    for split in splits:
        counts = new_counts()
        lab_lines, ign_lines, per_seq = [], [], {}
        for seq in seqs_by_split[split]:
            d = locate(dsec, seq)
            if d is None:
                problems.append("{} ({}): no folder {}/train/{} or {}/test/{}".format(seq, split, dsec, seq, dsec, seq))
                continue
            try:
                ts, tr = read_sequence(d)
                lab, ign, sc = convert_sequence(seq, ts, tr, counts)
            except (ConversionError, ValueError, OSError) as e:
                problems.append("{} ({}): {}".format(seq, split, e))
                continue
            lab_lines += lab
            ign_lines += ign
            per_seq[seq] = dict(sc, folder=_rel(d, dsec))
        result[split] = (sorted(lab_lines), sorted(ign_lines), counts, per_seq)
    if problems:
        raise ConversionError("the DSEC input is incomplete:\n  " + "\n  ".join(problems[:30]))
    folder = os.path.join(out, LABEL_DIR)
    guard.makedirs(folder)
    files = {}
    map_path = os.path.join(folder, "labels_filtered_map.csv")
    guard.atomic_write_text(map_path, "".join("{},{}\n".format(c, i) for i, c in enumerate(frncsv.CLASSES_FRN_DSEC)))
    files[_rel(map_path, out)] = _sha256(map_path)
    for split in splits:
        lab_lines, ign_lines, counts, _ = result[split]
        for kind, lines in (("filtered", lab_lines), ("ignore", ign_lines)):
            p = os.path.join(folder, "labels_{}_{}.csv".format(kind, split))
            guard.atomic_write_text(p, "".join(line + "\n" for _, line in lines))
            files[_rel(p, out)] = _sha256(p)
        log("[convert] {}: {} sequences, {} images ({} without a kept box), {} boxes {}, {} ignore regions, {} boxes "
            "and {} ignore regions dropped, {} unmatched track rows".format(
                split, counts["sequences"], counts["images"], counts["images_without_boxes"], counts["boxes"],
                counts["boxes_per_class"], counts["ignore_boxes"], counts["dropped_boxes"], counts["dropped_ignore"],
                counts["unmatched_rows"]))
    verify(out, splits, result)
    record = dict(
        schema=SCHEMA, created=time.strftime("%Y-%m-%d %H:%M:%S"), source_root=os.path.realpath(dsec),
        split_yaml=os.path.realpath(split_yaml), split_yaml_sha256=_sha256(split_yaml),
        script_sha256=_sha256(os.path.abspath(__file__)), frncsv_sha256=_sha256(frncsv.__file__),
        class_map={frncsv.DSEC_DET_CLASSES[c]: n for c, n in sorted(frncsv.CLASS_MAP.items())},
        ignored_classes=[frncsv.DSEC_DET_CLASSES[c] for c in range(len(frncsv.DSEC_DET_CLASSES))
                         if c not in frncsv.CLASS_MAP],
        frame_wh=list(frncsv.FRAME_WH),
        rounding="x1 = floor(x + 0.5), y1 = floor(y + 0.5), x2 = floor(x + w + 0.5), y2 = floor(y + h + 0.5), "
                 "float64, clipped to [0, 640] x [0, 480]; x2 <= x1 or y2 <= y1 dropped",
        image_rule="an image with at least one track row (t == timestamps[k]) is listed; without a kept box as "
                   "'name,,,,,'",
        files=files,
        splits={s: dict(result[s][2], sequence_names=list(seqs_by_split[s]), per_sequence=result[s][3])
                for s in splits})
    guard.atomic_write_text(os.path.join(out, "CONVERTED.json"), json.dumps(record, indent=1, sort_keys=True))
    return record


def verify(out, splits, result):
    """Read every written CSV back with p11.frncsv and compare with the conversion; the sequence sets of the splits
    in the files must be pairwise disjoint. Raises ConversionError."""
    folder = os.path.join(out, LABEL_DIR)
    errors = []
    with open(os.path.join(folder, "labels_filtered_map.csv"), encoding="utf-8") as f:
        found = [tuple(line.strip().split(",")) for line in f if line.strip()]
    if found != [(c, str(i)) for i, c in enumerate(frncsv.CLASSES_FRN_DSEC)]:
        errors.append("labels_filtered_map.csv reads {}".format(found))
    seqs = {}
    for split in splits:
        counts = result[split][2]
        names, table, tracks = frncsv.read_frn_csv(
            os.path.join(folder, "labels_filtered_{}.csv".format(split)), frncsv.CLASSES_FRN_DSEC)
        ign = frncsv.read_ignore_csv(os.path.join(folder, "labels_ignore_{}.csv".format(split)))
        per_class = {c: 0 for c in frncsv.CLASSES_FRN_DSEC}
        for n in names:
            for ci in table[n][:, 4].astype(int):
                per_class[frncsv.CLASSES_FRN_DSEC[ci]] += 1
        n_boxes = sum(len(table[n]) for n in names)
        n_empty = sum(1 for n in names if len(table[n]) == 0)
        n_tracks = sum(int((tracks[n] >= 0).sum()) for n in names)
        n_ign = sum(len(v) for v in ign.values())
        want = (counts["images"], counts["boxes"], counts["images_without_boxes"], counts["boxes"],
                counts["ignore_boxes"], counts["boxes_per_class"])
        got = (len(names), n_boxes, n_empty, n_tracks, n_ign, per_class)
        if got != want:
            errors.append("{}: read back (images, boxes, empty images, track ids, ignore regions, per class) {}, "
                          "converted {}".format(split, got, want))
        stray = sorted(set(ign) - set(names))
        if stray:
            errors.append("{}: ignore regions of images missing from the label file ({})".format(split, stray[:3]))
        seqs[split] = sorted(set(frncsv.parse_image_name(n)[0] for n in names))
    for a, b, common in overlaps(seqs):
        errors.append("the label files of {} and {} share sequences {}".format(a, b, common))
    if errors:
        raise ConversionError("the written files do not match the conversion (CONVERTED.json not written):\n  "
                              + "\n  ".join(errors))


# ------------------------------------------------------------------------------------------------ self-test
TRACK_DTYPE = np.dtype([("t", "<u8"), ("x", "<f4"), ("y", "<f4"), ("w", "<f4"), ("h", "<f4"), ("class_id", "u1"),
                        ("class_confidence", "<f4"), ("track_id", "<u4")])


def _write_sequence(root, sub, seq, ts, rows):
    d = os.path.join(root, sub, seq)
    os.makedirs(os.path.join(d, "images"), exist_ok=True)
    os.makedirs(os.path.join(d, "object_detections", "left"), exist_ok=True)
    np.savetxt(os.path.join(d, "images", "timestamps.txt"), np.asarray(ts, np.int64), fmt="%d")
    arr = np.zeros(len(rows), TRACK_DTYPE)
    for i, (t, x, y, w, h, c, tr) in enumerate(rows):
        arr[i] = (t, x, y, w, h, c, 1.0, tr)
    np.save(os.path.join(d, "object_detections", "left", "tracks.npy"), arr)


def selftest(tmp):
    """Synthetic DSEC folder in tmp (two training sequences, one test sequence), converted into tmp/out and checked
    against hand-computed values (writes go through p11.guard: on the server DIR lies below P11_ROOT). -> 0 when
    every check passes."""
    root = os.path.join(tmp, "dsec")
    ts = [1000000, 1050000, 1100000]
    _write_sequence(root, "train", "seq_a", ts, [
        (1000000, 10.4, 20.6, 30.2, 40.5, 0, 1),     # pedestrian -> person (10, 21, 41, 61)
        (1000000, 100.0, 100.0, 50.0, 30.0, 3, 2),   # bus -> large_vehicle
        (1000000, -5.3, 470.2, 20.0, 30.0, 2, 3),    # car at the border -> (0, 470, 15, 480)
        (1050000, 200.0, 200.0, 40.0, 40.0, 5, 4),   # bicycle only -> ignore, image listed without boxes
        (1100000, 300.1, 50.0, 0.2, 10.0, 1, 5),     # degenerate rider -> dropped
        (1100000, 300.0, 60.0, 20.0, 20.0, 4, 6),    # truck -> large_vehicle
        (1125000, 10.0, 10.0, 10.0, 10.0, 2, 7),     # no image at this time -> unmatched
    ])
    _write_sequence(root, "train", "seq_b", ts, [(1050000, 5.0, 5.0, 10.0, 10.0, 6, 8)])  # motorcycle only
    _write_sequence(root, "test", "seq_c", ts, [(1000000, 630.6, 10.0, 20.0, 10.0, 2, 9),  # car -> (631, 10, 640, 20)
                                                (1100000, 50.0, 50.0, 10.0, 10.0, 7, 10)])  # train -> ignore
    split = os.path.join(tmp, "split.yaml")
    with open(split, "w", encoding="utf-8") as f:
        f.write("train:\n  - seq_a\n  - seq_b\nval: []\ntest:\n  - seq_c\n")
    out = os.path.join(tmp, "out")
    fails = []

    def check(name, cond):
        print(("PASS " if cond else "FAIL ") + name)
        if not cond:
            fails.append(name)
    try:
        rec = convert(root, split, out, log=lambda *a: None)
    except ConversionError as e:
        print("FAIL conversion: {}".format(e))
        return 1
    tr = rec["splits"]["train"]
    check("train counts", (tr["images"], tr["boxes"], tr["ignore_boxes"], tr["dropped_boxes"], tr["unmatched_rows"],
                           tr["images_without_boxes"]) == (4, 4, 2, 1, 1, 2))
    with open(os.path.join(out, LABEL_DIR, "labels_filtered_train.csv"), encoding="utf-8") as f:
        lines = f.read().splitlines()
    check("train rows sorted, rounded, clipped, track ids",
          lines == ["seq_a/left/000000.npz,0,470,15,480,car,3", "seq_a/left/000000.npz,10,21,41,61,person,1",
                    "seq_a/left/000000.npz,100,100,150,130,large_vehicle,2", "seq_a/left/000001.npz,,,,,",
                    "seq_a/left/000002.npz,300,60,320,80,large_vehicle,6", "seq_b/left/000001.npz,,,,,"])
    with open(os.path.join(out, LABEL_DIR, "labels_filtered_test.csv"), encoding="utf-8") as f:
        check("test rows", f.read().splitlines() == ["seq_c/left/000000.npz,631,10,640,20,car,9",
                                                     "seq_c/left/000002.npz,,,,,"])
    ign = frncsv.read_ignore_csv(os.path.join(out, LABEL_DIR, "labels_ignore_test.csv"))
    check("test ignore region", list(ign) == ["seq_c/left/000002.npz"]
          and ign["seq_c/left/000002.npz"].tolist() == [[50, 50, 60, 60]])
    try:
        convert(root, split, out, log=lambda *a: None)
        check("an existing output folder is refused", False)
    except ConversionError:
        check("an existing output folder is refused", True)
    print("SELFTEST dsecdet_to_frn_csv", "FAILED: " + ", ".join(fails) if fails else "ALL PASSED")
    return 1 if fails else 0


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description="DSEC-Det labels in FRN's CSV form (labels for CAFR).")
    ap.add_argument("--dsec", default="/root/autodl-tmp/DSEC", help="DSEC root with train/<seq> and test/<seq>")
    ap.add_argument("--split-yaml", default="/root/ERA-Flex/data/dsec_utils/dsec_split.yaml",
                    help="split file (train, val, test lists of sequences); read only")
    ap.add_argument("--out", default=os.path.join(guard.P11_ROOT, "labels", "dsecdet_frn"),
                    help="new output folder (refused when it exists)")
    ap.add_argument("--splits", default=",".join(SPLITS), help="comma list of splits to convert")
    ap.add_argument("--selftest", default="", metavar="DIR",
                    help="convert a synthetic DSEC folder built in DIR and check it; nothing else is read")
    a = ap.parse_args()
    if a.selftest:
        return selftest(a.selftest)
    splits = tuple(s.strip() for s in a.splits.split(",") if s.strip())
    unknown = sorted(set(splits) - set(SPLITS))
    if not splits or unknown:
        sys.exit("[!] --splits: a comma list of {}, not {!r}".format(SPLITS, a.splits))
    t0 = time.time()
    try:
        rec = convert(a.dsec, a.split_yaml, a.out, splits=splits)
    except (ConversionError, guard.GuardError) as e:
        print("[!] {}".format(e), flush=True)
        return 1
    print("[convert] {} written in {:.0f} s ({})".format(os.path.join(a.out, "CONVERTED.json"), time.time() - t0,
                                                         ", ".join("{} {} images".format(s, rec["splits"][s]["images"])
                                                                   for s in splits)), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
