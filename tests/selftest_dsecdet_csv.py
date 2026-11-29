"""Self-test of the DSEC-Det to FRN label conversion (WP26): p11.frncsv and scripts/dsecdet_to_frn_csv.py.

A synthetic DSEC folder (two sequences with every DSEC-Det class, boxes at the image border, a degenerate box, an
image with only a bicycle, a track row without an image) is converted by the script in a subprocess. Checked: counts,
class mapping, rounding and clipping, the ignore file, the seventh column, read_frn_csv against a hand-written copy of
FRN's CSV reader, the disjointness check of the splits, the refusal to overwrite and
the script's own --selftest.

Run: P11_LOCAL_TEST=1 python tests/selftest_dsecdet_csv.py <tmpdir>   (numpy and PyYAML only; no torch)
"""
import csv
import hashlib
import json
import os
import py_compile
import subprocess
import sys
from collections import OrderedDict

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)
from p11 import frncsv  # noqa: E402

SCRIPT = os.path.join(ROOT, "scripts", "dsecdet_to_frn_csv.py")
FAILS = []
TRACK_DTYPE = np.dtype([("t", "<u8"), ("x", "<f4"), ("y", "<f4"), ("w", "<f4"), ("h", "<f4"), ("class_id", "u1"),
                        ("class_confidence", "<f4"), ("track_id", "<u4")])


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + ("  ({})".format(info) if info else ""))
    if not cond:
        FAILS.append(name)


def raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    except Exception:  # noqa: BLE001 - another exception type is a failure of the check
        return False
    return False


def reference_read_csv(path, classes):
    """FRN's CSV reader of its DSEC loader, written out by hand: the parser of the
    DSEC reader, which reads the first six columns only."""
    index = {c: i for i, c in enumerate(classes)}
    rows = OrderedDict()
    with open(path, "r", newline="") as f:
        for line, row in enumerate(csv.reader(f, delimiter=","), 1):
            if not row:
                continue
            name, x1, y1, x2, y2, cls = row[:6]
            boxes = rows.setdefault(name, [])
            if (x1, y1, x2, y2, cls) == ("", "", "", "", ""):
                continue
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            if x2 <= x1 or y2 <= y1:
                raise ValueError("{} line {}: box without area".format(path, line))
            if cls not in index:
                raise ValueError("{} line {}: unknown class {!r} (classes: {})".format(path, line, cls, classes))
            if (x2 - x1) < 1 or (y2 - y1) < 1:
                continue
            boxes.append((x1, y1, x2, y2, index[cls]))
    names = list(rows)
    table = {n: np.asarray(b, np.float64).reshape(-1, 5) for n, b in rows.items()}
    return names, table


def same_tables(a_names, a_table, b_names, b_table):
    return a_names == b_names and all(np.array_equal(a_table[n], b_table[n]) and a_table[n].dtype == b_table[n].dtype
                                      for n in a_names)


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def write_sequence(root, sub, seq, ts, rows):
    d = os.path.join(root, sub, seq)
    os.makedirs(os.path.join(d, "images"), exist_ok=True)
    os.makedirs(os.path.join(d, "object_detections", "left"), exist_ok=True)
    np.savetxt(os.path.join(d, "images", "timestamps.txt"), np.asarray(ts, np.int64), fmt="%d")
    arr = np.zeros(len(rows), TRACK_DTYPE)
    for i, (t, x, y, w, h, c, tr) in enumerate(rows):
        arr[i] = (t, x, y, w, h, c, 0.9, tr)
    np.save(os.path.join(d, "object_detections", "left", "tracks.npy"), arr)


def run(args, tmp):
    env = dict(os.environ, P11_LOCAL_TEST="1", PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([sys.executable, SCRIPT] + args, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, timeout=600)
    return r.returncode, r.stdout.decode("utf-8", "replace")


def build(tmp):
    """Synthetic DSEC root: train/zurich_a (every class, border boxes, a degenerate box, a bicycle-only image, a row
    without an image) and test/thun_b. Timestamps 50 ms apart."""
    root = os.path.join(tmp, "DSEC")
    ts = [10000000 + 50000 * k for k in range(6)]
    write_sequence(root, "train", "zurich_a", ts, [
        (ts[0], 10.4, 20.6, 30.2, 40.5, 0, 11),      # pedestrian -> person (10, 21, 41, 61)
        (ts[0], 50.5, 60.5, 10.0, 10.0, 1, 12),      # rider -> person, halves round up (51, 61, 61, 71)
        (ts[0], 200.0, 100.0, 80.0, 40.0, 2, 13),    # car (200, 100, 280, 140)
        (ts[1], 300.0, 300.0, 60.0, 50.0, 3, 14),    # bus -> large_vehicle (300, 300, 360, 350)
        (ts[1], 400.0, 200.0, 70.0, 60.0, 4, 15),    # truck -> large_vehicle (400, 200, 470, 260)
        (ts[1], 120.0, 130.0, 20.0, 30.0, 5, 16),    # bicycle -> ignore (120, 130, 140, 160)
        (ts[2], 500.0, 100.0, 15.0, 25.0, 5, 17),    # bicycle only: image 2 listed without boxes
        (ts[3], -7.6, -3.2, 30.0, 20.0, 2, 18),      # car over the top-left corner -> (0, 0, 22, 17)
        (ts[3], 620.4, 455.0, 40.0, 40.0, 3, 19),    # bus over the bottom-right corner -> (620, 455, 640, 480)
        (ts[3], 100.1, 100.0, 0.2, 10.0, 2, 20),     # degenerate car -> dropped (x2 == x1 == 100)
        (ts[3], 650.0, 10.0, 10.0, 10.0, 6, 21),     # motorcycle outside the image -> dropped ignore region
        (ts[3], 30.0, 40.0, 10.0, 10.0, 6, 22),      # motorcycle -> ignore (30, 40, 40, 50)
        (ts[5] + 25000, 5.0, 5.0, 10.0, 10.0, 2, 23),  # no image at this time -> unmatched
    ])
    write_sequence(root, "test", "thun_b", ts, [
        (ts[1], 10.0, 10.0, 20.0, 20.0, 7, 31),      # train -> ignore, image listed without boxes
        (ts[4], 40.0, 40.0, 20.0, 20.0, 0, 32),      # pedestrian -> person
        (ts[4], 40.0, 30.0, 20.0, 20.0, 2, 33),      # car with the same x1, smaller y1: sorted first
    ])
    return root


EXPECTED_TRAIN = [
    "zurich_a/left/000000.npz,10,21,41,61,person,11",
    "zurich_a/left/000000.npz,51,61,61,71,person,12",
    "zurich_a/left/000000.npz,200,100,280,140,car,13",
    "zurich_a/left/000001.npz,300,300,360,350,large_vehicle,14",
    "zurich_a/left/000001.npz,400,200,470,260,large_vehicle,15",
    "zurich_a/left/000002.npz,,,,,",
    "zurich_a/left/000003.npz,0,0,22,17,car,18",
    "zurich_a/left/000003.npz,620,455,640,480,large_vehicle,19",
]
EXPECTED_TRAIN_IGNORE = [
    "zurich_a/left/000001.npz,120,130,140,160,ignore,16",
    "zurich_a/left/000002.npz,500,100,515,125,ignore,17",
    "zurich_a/left/000003.npz,30,40,40,50,ignore,22",
]
EXPECTED_TEST = [
    "thun_b/left/000001.npz,,,,,",
    "thun_b/left/000004.npz,40,30,60,50,car,33",
    "thun_b/left/000004.npz,40,40,60,60,person,32",
]


def lines(path):
    with open(path, encoding="utf-8") as f:
        return f.read().splitlines()


def test_library(tmp):
    c = frncsv.round_corners([10.4, -5.3, 630.6, 10.5, 100.1], [20.6, 470.2, 10.0, 0.5, 5.0],
                             [30.2, 20.0, 20.0, 1.0, 0.2], [40.5, 30.0, 10.0, 1.0, 1.0])
    check("round_corners: floor(v + 0.5), clipped to 640 x 480",
          c.tolist() == [[10, 21, 41, 61], [0, 470, 15, 480], [631, 10, 640, 20], [11, 1, 12, 2], [100, 5, 100, 6]],
          c.tolist())
    check("image_name and parse_image_name round trip",
          frncsv.image_name("zurich_city_12_a", 7) == "zurich_city_12_a/left/000007.npz"
          and frncsv.parse_image_name("zurich_city_12_a/left/000007.npz") == ("zurich_city_12_a", 7))
    check("image_name refuses a name with '/' or ','", raises(lambda: frncsv.image_name("a/b", 1))
          and raises(lambda: frncsv.image_name("a,b", 1)) and raises(lambda: frncsv.image_name("a", -1)))
    check("class map: 5 classes kept, bicycle, motorcycle and train ignored",
          sorted(frncsv.CLASS_MAP) == [0, 1, 2, 3, 4]
          and [frncsv.CLASS_MAP[i] for i in range(5)] == ["person", "person", "car", "large_vehicle", "large_vehicle"]
          and frncsv.CLASSES_FRN_DSEC == ("person", "large_vehicle", "car"))
    # hand-made CSV with the forms the overlay accepts
    p = os.path.join(tmp, "edge.csv")
    with open(p, "w", encoding="utf-8", newline="") as f:
        f.write("s/left/000000.npz,1,2,3,4,car,7\n\ns/left/000001.npz,,,,,\ns/left/000000.npz,5,6,9,9,person\n"
                "s/left/000002.npz,0,0,640,480,large_vehicle,\n")
    names, table, tracks = frncsv.read_frn_csv(p, frncsv.CLASSES_FRN_DSEC)
    r_names, r_table = reference_read_csv(p, frncsv.CLASSES_FRN_DSEC)
    check("read_frn_csv equals the overlay's parser (names, boxes, classes, empty image)",
          same_tables(names, table, r_names, r_table))
    check("seventh column: track id, -1 when absent or empty",
          tracks["s/left/000000.npz"].tolist() == [7, -1] and tracks["s/left/000001.npz"].tolist() == []
          and tracks["s/left/000002.npz"].tolist() == [-1])
    for label, text in (("unknown class", "s/left/000000.npz,1,2,3,4,bicycle\n"),
                        ("box without area", "s/left/000000.npz,5,2,5,4,car\n"),
                        ("non-integer corner", "s/left/000000.npz,1.5,2,3,4,car\n")):
        q = os.path.join(tmp, "bad.csv")
        with open(q, "w", encoding="utf-8") as f:
            f.write(text)
        check("{} raises in both parsers".format(label),
              raises(lambda: frncsv.read_frn_csv(q, frncsv.CLASSES_FRN_DSEC))
              and raises(lambda: reference_read_csv(q, frncsv.CLASSES_FRN_DSEC)))
    q = os.path.join(tmp, "ign.csv")
    with open(q, "w", encoding="utf-8") as f:
        f.write("s/left/000003.npz,1,2,3,4,ignore,9\ns/left/000003.npz,5,6,7,8,ignore\n")
    ign = frncsv.read_ignore_csv(q)
    check("read_ignore_csv", list(ign) == ["s/left/000003.npz"]
          and ign["s/left/000003.npz"].tolist() == [[1, 2, 3, 4], [5, 6, 7, 8]])
    with open(q, "w", encoding="utf-8") as f:
        f.write("s/left/000003.npz,1,2,3,4,car\n")
    check("read_ignore_csv refuses another class", raises(lambda: frncsv.read_ignore_csv(q)))


def test_conversion(tmp):
    root = build(tmp)
    split = os.path.join(tmp, "split.yaml")
    with open(split, "w", encoding="utf-8") as f:
        f.write("train:\n  - zurich_a\nval: []\ntest:\n  - thun_b\n")
    out = os.path.join(tmp, "out")
    rc, text = run(["--dsec", root, "--split-yaml", split, "--out", out], tmp)
    check("conversion exits 0", rc == 0, text.strip().splitlines()[-1] if text.strip() else "")
    if rc != 0:
        print(text)
        return
    folder = os.path.join(out, "DSEC_detection_labels")
    tr_csv = os.path.join(folder, "labels_filtered_train.csv")
    check("train label rows: classes mapped, corners rounded and clipped, sorted, seventh column",
          lines(tr_csv) == EXPECTED_TRAIN, lines(tr_csv))
    check("train ignore rows (degenerate and outside regions dropped)",
          lines(os.path.join(folder, "labels_ignore_train.csv")) == EXPECTED_TRAIN_IGNORE)
    check("test label rows (sorted by x1, then y1; ignore-only image listed without boxes)",
          lines(os.path.join(folder, "labels_filtered_test.csv")) == EXPECTED_TEST)
    check("class map file", lines(os.path.join(folder, "labels_filtered_map.csv")) ==
          ["person,0", "large_vehicle,1", "car,2"])
    check("empty val split written as empty files",
          lines(os.path.join(folder, "labels_filtered_val.csv")) == []
          and lines(os.path.join(folder, "labels_ignore_val.csv")) == [])
    names, table, tracks = frncsv.read_frn_csv(tr_csv, frncsv.CLASSES_FRN_DSEC)
    r_names, r_table = reference_read_csv(tr_csv, frncsv.CLASSES_FRN_DSEC)
    check("read_frn_csv round trip equals the overlay's parser on the converted file",
          same_tables(names, table, r_names, r_table) and len(names) == 4)
    check("track ids read back", [int(v) for n in names for v in tracks[n]] == [11, 12, 13, 14, 15, 18, 19])
    with open(os.path.join(out, "CONVERTED.json"), encoding="utf-8") as f:
        rec = json.load(f)
    tr, te = rec["splits"]["train"], rec["splits"]["test"]
    check("CONVERTED.json train counts",
          (tr["images"], tr["images_without_boxes"], tr["boxes"], tr["ignore_boxes"], tr["dropped_boxes"],
           tr["dropped_ignore"], tr["unmatched_rows"], tr["track_rows"]) == (4, 1, 7, 3, 1, 1, 1, 13),
          {k: tr[k] for k in ("images", "boxes", "ignore_boxes", "dropped_boxes", "dropped_ignore", "unmatched_rows")})
    check("CONVERTED.json per class", tr["boxes_per_class"] == {"person": 2, "large_vehicle": 3, "car": 2}
          and tr["ignore_per_class"] == {"bicycle": 2, "motorcycle": 1, "train": 0}
          and te["boxes_per_class"] == {"person": 1, "large_vehicle": 0, "car": 1})
    check("CONVERTED.json sources and hashes", rec["split_yaml_sha256"] == sha(split)
          and rec["script_sha256"] == sha(SCRIPT) and rec["class_map"]["rider"] == "person"
          and rec["files"]["DSEC_detection_labels/labels_filtered_train.csv"] == sha(tr_csv))
    # refusal to overwrite: a second run into the same folder fails and changes nothing
    before = {p: sha(os.path.join(folder, p)) for p in sorted(os.listdir(folder))}
    rc2, text2 = run(["--dsec", root, "--split-yaml", split, "--out", out], tmp)
    after = {p: sha(os.path.join(folder, p)) for p in sorted(os.listdir(folder))}
    check("an existing output folder is refused and left unchanged", rc2 != 0 and before == after
          and "exists" in text2, text2.strip()[-120:])
    # disjointness: a sequence in train and test stops the conversion before anything is written
    bad = os.path.join(tmp, "split_bad.yaml")
    with open(bad, "w", encoding="utf-8") as f:
        f.write("train:\n  - zurich_a\n  - thun_b\nval: []\ntest:\n  - thun_b\n")
    out_bad = os.path.join(tmp, "out_bad")
    rc3, text3 = run(["--dsec", root, "--split-yaml", bad, "--out", out_bad], tmp)
    check("splits sharing a sequence are refused, nothing written", rc3 != 0 and not os.path.exists(out_bad)
          and "share" in text3, text3.strip()[-120:])
    # a missing sequence folder stops the conversion before anything is written
    miss = os.path.join(tmp, "split_missing.yaml")
    with open(miss, "w", encoding="utf-8") as f:
        f.write("train:\n  - zurich_a\n  - nowhere_x\ntest:\n  - thun_b\n")
    out_miss = os.path.join(tmp, "out_missing")
    rc4, _ = run(["--dsec", root, "--split-yaml", miss, "--out", out_miss, "--splits", "train,test"], tmp)
    check("a missing sequence folder is refused, nothing written", rc4 != 0 and not os.path.exists(out_miss))


def main(tmp):
    os.makedirs(tmp, exist_ok=True)
    os.environ["P11_LOCAL_TEST"] = "1"
    for path in (SCRIPT, frncsv.__file__):
        try:
            py_compile.compile(path, doraise=True, cfile=os.path.join(tmp, os.path.basename(path) + "c"))
            check("py_compile " + os.path.relpath(path, ROOT), True)
        except py_compile.PyCompileError as e:
            check("py_compile " + os.path.relpath(path, ROOT), False, str(e))
    test_library(tmp)
    test_conversion(tmp)
    rc, text = run(["--selftest", os.path.join(tmp, "script_selftest")], tmp)
    check("the script's --selftest passes", rc == 0 and "ALL PASSED" in text, text.strip()[-120:])
    print("SELFTEST dsecdet_csv", "FAILED: " + ", ".join(FAILS) if FAILS else "ALL PASSED")
    return 1 if FAILS else 0


if __name__ == "__main__":
    os.environ.setdefault("P11_LOCAL_TEST", "1")
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "."))
