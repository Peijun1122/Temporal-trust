"""Self-test of the UniTR host scripts (hosts/unitr; 2026-12-01, queues v18a and v18b), numpy only.
Checks: Python 3.8 grammar, LF line endings and lines of at most 120 characters in hosts/unitr; the one edit of the
UniTR clone (patch_unitr.py) makes the data sets other than nuScenes optional imports, keeps the template and nuScenes,
is idempotent, and a package edited this way imports with a broken Argo2 module; the acceptance (acceptance.py) judges
mAP and NDS against the published values within 1 point and finds metrics_summary.json in UniTR's output folders; the
OpenPCDet layout of nusc_val_infos.py links samples, sweeps, maps and v1.0-trainval (the links are made on POSIX only);
the shell scripts parse with bash -n where bash exists. v18b: the variants (make_variants_unitr.py) read arm names,
walk the prev links and compare records within 1e-6; the probe (probe_unitr.py) moves boxes into the keyframe frame,
gives an arm's info without ground truth and with the arm's fields, keeps ground truth with LiDAR points (NaN velocity
as 0), seeds per keyframe and arm, and writes shards with the keys and types of the C1 shards.
Run: P11_LOCAL_TEST=1 python tests/selftest_unitr.py <new empty tmpdir>
"""
import sys

sys.dont_write_bytecode = True

import ast  # noqa: E402
import importlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402

CODE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
HOST = os.path.join(CODE, "hosts", "unitr")
sys.path.insert(0, HOST)
import numpy as np  # noqa: E402

import acceptance  # noqa: E402
import make_variants_unitr  # noqa: E402
import nusc_val_infos  # noqa: E402
import patch_unitr  # noqa: E402
import probe_unitr  # noqa: E402

FILES = ("hosts/unitr/setup_env.sh", "hosts/unitr/patch_unitr.py", "hosts/unitr/nusc_val_infos.py",
         "hosts/unitr/run_eval.sh", "hosts/unitr/acceptance.py", "hosts/unitr/make_variants_unitr.py",
         "hosts/unitr/probe_unitr.py", "tests/selftest_unitr.py")
FAILS = []

# the import block of UniTR's pcdet/datasets/__init__.py at commit 81c323e (lines 8-16 and the __all__ dict)
SAMPLE_INIT = """from .dataset import DatasetTemplate
from .kitti.kitti_dataset import KittiDataset
from .nuscenes.nuscenes_dataset import NuScenesDataset
from .waymo.waymo_dataset import WaymoDataset
from .pandaset.pandaset_dataset import PandasetDataset
from .lyft.lyft_dataset import LyftDataset
from .once.once_dataset import ONCEDataset
from .argo2.argo2_dataset import Argo2Dataset
from .custom.custom_dataset import CustomDataset

__all__ = {
    'DatasetTemplate': DatasetTemplate,
    'KittiDataset': KittiDataset,
    'NuScenesDataset': NuScenesDataset,
    'WaymoDataset': WaymoDataset,
    'PandasetDataset': PandasetDataset,
    'LyftDataset': LyftDataset,
    'ONCEDataset': ONCEDataset,
    'CustomDataset': CustomDataset,
    'Argo2Dataset': Argo2Dataset
}
"""


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + ("  ({})".format(info) if (info and not cond) else ""), flush=True)
    if not cond:
        FAILS.append(name)


def test_files():
    bad = []
    for rel in FILES:
        raw = open(os.path.join(CODE, rel), "rb").read()
        text = raw.decode("utf-8")
        if rel.endswith(".py"):
            try:
                ast.parse(text, feature_version=(3, 8))
            except SyntaxError as e:
                bad.append("{}: {}".format(rel, e))
        if b"\r" in raw or any(len(x) > 120 for x in text.splitlines()):
            bad.append(rel + ": CR or a line over 120 characters")
    check("Python 3.8 grammar, LF only and lines <= 120 characters in hosts/unitr", not bad, bad)
    setup = open(os.path.join(HOST, "setup_env.sh"), encoding="utf-8").read()
    check("setup_env.sh pins UniTR at 81c323e and calls patch_unitr.py before the build",
          "UNITR_COMMIT=81c323e2c598257e0d273f0284b655cd543a1ee5" in setup
          and setup.index("patch_unitr.py") < setup.index("pip install --no-deps --no-build-isolation -e ."))
    bash = shutil.which("bash")
    if bash:
        bad = [f for f in ("setup_env.sh", "run_eval.sh")
               if subprocess.run([bash, "-n", os.path.join(HOST, f)], capture_output=True).returncode != 0]
        check("the shell scripts parse (bash -n)", not bad, bad)
    else:
        print("SKIP the shell scripts parse (no bash)")


def test_patch(tmp):
    new = patch_unitr.patch_datasets_init(SAMPLE_INIT)
    wrapped = [n for n in ("KittiDataset", "WaymoDataset", "PandasetDataset", "LyftDataset", "ONCEDataset",
                           "Argo2Dataset", "CustomDataset") if "    {} = None".format(n) in new]
    kept = "\nfrom .dataset import DatasetTemplate" in "\n" + new and \
           "\nfrom .nuscenes.nuscenes_dataset import NuScenesDataset" in "\n" + new
    check("patch: the seven other data sets become optional, template and nuScenes stay plain imports",
          len(wrapped) == 7 and kept, (wrapped, kept))
    check("patch: idempotent (a second run changes nothing)", patch_unitr.patch_datasets_init(new) == new)
    # a package edited this way imports although its Argo2 module raises ImportError
    pkg = os.path.join(tmp, "fakepcdet_datasets")
    mods = {"dataset": "DatasetTemplate", "kitti/kitti_dataset": "KittiDataset",
            "nuscenes/nuscenes_dataset": "NuScenesDataset", "waymo/waymo_dataset": "WaymoDataset",
            "pandaset/pandaset_dataset": "PandasetDataset", "lyft/lyft_dataset": "LyftDataset",
            "once/once_dataset": "ONCEDataset", "custom/custom_dataset": "CustomDataset"}
    for rel, cls in mods.items():
        path = os.path.join(pkg, *rel.split("/")) + ".py"
        os.makedirs(os.path.dirname(path), exist_ok=True)
        open(path, "w").write("class {}:\n    pass\n".format(cls))
        open(os.path.join(os.path.dirname(path), "__init__.py"), "a").close()
    os.makedirs(os.path.join(pkg, "argo2"), exist_ok=True)
    open(os.path.join(pkg, "argo2", "__init__.py"), "w").close()
    open(os.path.join(pkg, "argo2", "argo2_dataset.py"), "w").write("import av2_missing_for_this_test\n")
    path = os.path.join(pkg, "__init__.py")
    open(path, "w").write(SAMPLE_INIT)
    rc = patch_unitr.main([path])
    sys.path.insert(0, tmp)
    try:
        m = importlib.import_module("fakepcdet_datasets")
        ok = (rc == 0 and m.__all__["Argo2Dataset"] is None
              and m.__all__["NuScenesDataset"].__name__ == "NuScenesDataset")
        info = ""
    except Exception as e:  # noqa: BLE001
        ok, info = False, "{}: {}".format(type(e).__name__, e)
    finally:
        sys.path.remove(tmp)
    check("patch: the edited package imports with a broken Argo2 module (Argo2Dataset None, nuScenes kept)", ok, info)


def test_acceptance(tmp):
    good = {"mean_ap": 0.7042, "nd_score": 0.7281}
    bad = {"mean_ap": 0.6870, "nd_score": 0.7300}
    r1, r2 = acceptance.judge(good), acceptance.judge(bad)
    check("acceptance: within 1 point passes, 1.3 points below fails",
          r1["passed"] and r1["mAP"]["measured"] == 70.42 and not r2["passed"] and not r2["mAP"]["ok"]
          and r2["NDS"]["ok"],
          (r1, r2))
    deep = os.path.join(tmp, "output", "nuscenes_models", "unitr", "v18a", "eval", "epoch_11", "val", "default",
                        "final_result", "data")
    os.makedirs(deep)
    json.dump(dict(good, tp_errors={}), open(os.path.join(deep, "metrics_summary.json"), "w"))
    out = os.path.join(tmp, "acceptance.json")
    rc = acceptance.main(["--out", out, os.path.join(tmp, "output")])
    doc = json.load(open(out)) if os.path.isfile(out) else {}
    check("acceptance: finds metrics_summary.json below UniTR's output folder and writes acceptance.json",
          rc == 0 and doc.get("passed") is True and doc.get("summary", "").endswith("metrics_summary.json"), doc)


def test_layout(tmp):
    root, data = os.path.join(tmp, "unitr_data"), os.path.join(tmp, "nuscenes")
    plan = nusc_val_infos.layout_plan(root, data)
    names = [(str(l.relative_to(root)).replace("\\", "/"), str(t.relative_to(data))) for l, t in plan]
    check("layout: <root>/v1.0-trainval links samples, sweeps, maps and v1.0-trainval to the nuScenes folder",
          names == [("v1.0-trainval/" + n, n) for n in ("samples", "sweeps", "maps", "v1.0-trainval")], names)
    if os.name != "posix":
        print("SKIP layout links (POSIX only)")
        return
    for n in nusc_val_infos.LINKS:
        os.makedirs(os.path.join(data, n))
    base = nusc_val_infos.make_layout(root, data)
    again = nusc_val_infos.make_layout(root, data)
    ok = base == again and all(os.path.islink(base / n) for n in nusc_val_infos.LINKS)
    check("layout: links made once and accepted on a second run", ok)


def test_variants():
    pa = make_variants_unitr.parse_arm
    ok = [pa(x) for x in ("sync", "cam1", "cam3", "lidar2", "lidar5", "both3_5")] == [(0, 0), (1, 0), (3, 0), (0, 2),
                                                                                      (0, 5), (3, 5)]
    try:
        pa("radar1")
        refused = False
    except ValueError:
        refused = True
    check("variants: arm names give (camera steps, LiDAR steps); an unknown arm is refused", ok and refused)

    class FakeNusc:
        def __init__(self, prev):
            self.prev = prev

        def get(self, table, token):
            return {"prev": self.prev[token]}

    nusc = FakeNusc({"t3": "t2", "t2": "t1", "t1": ""})
    back = make_variants_unitr.back
    check("variants: back() walks the prev links k steps and gives None past the first sample_data",
          back(nusc, "t3", 0) == "t3" and back(nusc, "t3", 2) == "t1" and back(nusc, "t3", 3) is None)
    sr = make_variants_unitr.same_records
    a = {"lidar_path": "sweeps/x.bin", "sample_data_token": "s", "transform_matrix": np.eye(4), "time_lag": 0.05}
    keys = (("transform_matrix", "time_lag"), ("lidar_path", "sample_data_token"))
    close, far = dict(a, transform_matrix=np.eye(4) + 5e-7), dict(a, lidar_path="sweeps/y.bin", time_lag=0.06)
    check("variants: records equal within 1e-6 pass; a different path, time lag or a missing transform is reported",
          sr(a, close, *keys) == [] and len(sr(a, far, *keys)) == 2 and len(sr(a, dict(a, transform_matrix=None),
                                                                                *keys)) == 1)
    check("variants: arms of C1, 10 sweeps, six cameras in UniTR's order",
          make_variants_unitr.ARMS == "sync,cam1,cam2,cam3,lidar2,lidar5,both3_5" and make_variants_unitr.MAX_SWEEPS
          == 10 and make_variants_unitr.CAMS[:3] == ("CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_FRONT_LEFT"))


def test_probe(tmp):
    P = probe_unitr
    th = np.deg2rad(30.0)
    T = np.eye(4)
    T[:2, :2] = [[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]
    T[:3, 3] = (10.0, -5.0, 0.2)
    b = np.array([[1.0, 2.0, 0.5, 4.0, 2.0, 1.5, 0.1, 3.0, 0.0]], np.float32)
    o, R = P.to_kf(b, T), T[:3, :3]
    ok = (np.allclose(o[0, :3], R @ b[0, :3] + T[:3, 3], atol=1e-5) and abs(o[0, 6] - (0.1 + th)) < 1e-5
          and np.allclose(o[0, 7:9], R[:2, :2] @ b[0, 7:9], atol=1e-5) and np.allclose(o[0, 3:6], b[0, 3:6]))
    check("probe: to_kf moves centre, heading and velocity into the keyframe frame and keeps the size", ok, o.tolist())
    check("probe: to_kf keeps boxes under the identity and an empty array",
          np.allclose(P.to_kf(b, np.eye(4)), b) and P.to_kf(np.zeros((0, 9), np.float32), T).shape == (0, 9))
    base = dict(token="tok", lidar_path="samples/LIDAR_TOP/kf.bin", sweeps=["kf sweeps"], cams={"CAM_FRONT": "kf"},
                gt_boxes=np.zeros((2, 9)), gt_names=np.array(["car", "bus"]), num_lidar_pts=np.array([3, 0]),
                num_radar_pts=np.array([0, 0]), gt_boxes_velocity=np.zeros((2, 3)), gt_boxes_token=np.array(["a", "b"]))
    fields = dict(arm="lidar5", k_cam=0, k_lidar=5, age_cam=0.0, age_lidar=0.25, lidar_path="sweeps/LIDAR_TOP/o.bin",
                  sweeps=["old sweeps"], cams={"CAM_FRONT": "against the old LiDAR"}, T_old2kf=np.eye(4))
    info = P.arm_info(base, fields)
    sync = P.arm_info(base, dict(arm="sync", k_cam=0, k_lidar=0, age_cam=0.0, age_lidar=0.0))
    ok = (not any(k in info or k in sync for k in P.GT_KEYS) and info["lidar_path"] == fields["lidar_path"]
          and info["sweeps"] == ["old sweeps"] and info["cams"] == fields["cams"] and info["token"] == "tok"
          and "age_lidar" not in info and "T_old2kf" not in info and sync["lidar_path"] == base["lidar_path"]
          and sync["cams"] is base["cams"] and base["lidar_path"] == "samples/LIDAR_TOP/kf.bin" and "gt_boxes" in base)
    check("probe: an arm's info drops the ground truth, takes the arm's lidar_path, sweeps and cams, and leaves the "
          "keyframe's info unchanged", ok)
    gtb = np.array([[0, 0, 0, 4, 2, 1.5, 0, 1, 1], [5, 5, 0, 1, 1, 2, 0, np.nan, np.nan], [9, 9, 0, 1, 1, 1, 0, 0, 0],
                    [3, 3, 0, 12, 3, 3.5, 0, 2, 0]], float)
    ginfo = dict(gt_boxes=gtb, gt_names=np.array(["car", "pedestrian", "ignore", "bus"]),
                 num_lidar_pts=np.array([0, 3, 10, 250]))
    gb, gl, gn = P.gt_of(ginfo, list(P.CLASSES))
    check("probe: ground truth with at least one LiDAR point, NaN velocity as 0, labels in the classes or -1",
          gb.shape == (3, 9) and gb.dtype == np.float32 and gl.tolist() == [8, -1, 3] and gn.tolist() == [3, 10, 250]
          and np.isfinite(gb).all() and gb[0, 7:9].tolist() == [0.0, 0.0], (gb, gl, gn))
    check("probe: numpy seed fixed per keyframe and arm",
          P.seed_of(7, 2) == P.seed_of(7, 2) and P.seed_of(7, 2) != P.seed_of(7, 3)
          and P.seed_of(8, 2) != P.seed_of(7, 2))
    arms = ["sync", "cam3", "lidar5"]
    V = {"samples": {}}
    for i in (5, 6):
        a = {"sync": dict(age_cam=0.0, age_lidar=0.0), "cam3": dict(age_cam=0.25, age_lidar=0.0)}
        if i == 6:
            a["lidar5"] = dict(age_cam=0.0, age_lidar=0.25)
        V["samples"][i] = dict(token="tok{}".format(i), timestamp=100.0 + 0.5 * i, lidar2global=np.eye(4), arms=a)
    rows = [(5, "sync", np.ones((2, 9), np.float32), np.array([0.9, 0.2], np.float32), np.array([0, 8], np.int16)),
            (5, "cam3", np.ones((1, 9), np.float32), np.array([0.8], np.float32), np.array([0], np.int16)),
            (6, "lidar5", np.ones((3, 9), np.float32), np.array([0.7, 0.6, 0.5], np.float32),
             np.array([3, 3, 9], np.int16))]
    out = os.path.join(tmp, "shards")
    os.makedirs(out)
    P.write_shard(out, "sceneA", [5, 6], arms, rows, V, {5: ginfo, 6: ginfo}, list(P.CLASSES),
                  dict(ckpt="unitr_nuscenes.pth"))
    with np.load(os.path.join(out, "sceneA.npz"), allow_pickle=False) as z:
        d = dict((k, z[k]) for k in z.files)
    meta = json.loads(str(d.pop("meta")))
    types = dict(pred_boxes=np.float32, pred_scores=np.float32, pred_labels=np.int16, pred_kf=np.int32,
                 pred_arm=np.int16, gt_boxes=np.float32, gt_labels=np.int16, gt_npts=np.int32, gt_kf=np.int32,
                 ages=np.float32, sample_idx=np.int32, timestamp=np.float64, lidar2global=np.float64)
    ok = (set(d) == set(types) | {"tokens"} and all(d[k].dtype == t for k, t in types.items())
          and d["pred_boxes"].shape == (6, 9) and d["pred_kf"].tolist() == [0, 0, 0, 1, 1, 1]
          and d["pred_arm"].tolist() == [0, 0, 1, 2, 2, 2] and d["ages"].shape == (2, 3, 2)
          and np.isnan(d["ages"][0, 2]).all() and d["ages"][1, 2].tolist() == [0.0, 0.25]
          and d["gt_kf"].tolist() == [0, 0, 0, 1, 1, 1] and d["sample_idx"].tolist() == [5, 6]
          and d["tokens"].tolist() == ["tok5", "tok6"] and d["lidar2global"].shape == (2, 4, 4)
          and meta["schema"] == "p11.c2_shard.v1" and meta["arms"] == arms and meta["scene"] == "sceneA"
          and meta["ckpt"] == "unitr_nuscenes.pth" and not [f for f in os.listdir(out) if f.startswith(".")])
    check("probe: shards carry the keys and types of the C1 shards; ages NaN where an arm has no input", ok,
          dict((k, (v.dtype, v.shape)) for k, v in d.items()))


def main(tmp):
    if os.environ.get("P11_LOCAL_TEST") != "1":
        print("[!] set P11_LOCAL_TEST=1")
        return 2
    os.makedirs(tmp, exist_ok=True)
    test_files()
    test_patch(tmp)
    test_acceptance(tmp)
    test_layout(tmp)
    test_variants()
    test_probe(tmp)
    print("SELFTEST unitr", "FAILED: " + ", ".join(FAILS) if FAILS else "ALL PASSED", flush=True)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "_unitr_tmp"))
