"""nuScenes val infos for mmdetection3d's BEVFusion configs from a val-only extraction (analysis C, 2026-11-29).

mmdet3d's tools/create_data.py stops at the first train sample whose LiDAR file is missing, and the data folder holds
only the 150 val scenes (upload/nusc_extract_val.py). This script therefore runs mmdet3d's own converter
(tools/dataset_converters/nuscenes_converter._fill_trainval_infos, max_sweeps 10, as create_data.py) on the samples of
the val scenes only, writes the version-1 infos to a temporary folder below the data folder and converts them with
mmdet3d's update_infos_to_v2.update_pkl_infos into <data>/nuscenes_infos_val.pkl, the file the configs read. The
converter opens ./data/nuscenes, so the script runs inside the mmdetection3d clone, where setup_env.sh links
data/nuscenes to the data folder. Run with the BEVFusion environment:

  cd /root/autodl-tmp/paper11/third_party/mmdetection3d && PYTHONPATH=$PWD <env>/bin/python \
      /root/autodl-tmp/paper11/code/hosts/bevfusion/nusc_val_infos.py

An existing <data>/nuscenes_infos_val.pkl is kept (checked, not rewritten).
"""
import argparse
import os
import shutil
import sys
import tempfile

N_VAL_SCENES = 150
N_VAL_SAMPLES = 6019


def check(path):
    import mmengine
    d = mmengine.load(path)
    rows = d.get("data_list") or []
    meta = d.get("metainfo") or {}
    print("infos {}: {} samples, metainfo version {}, first sample: {} cameras, {} sweeps, {} instances".format(
        path, len(rows), meta.get("version"), len((rows[0].get("images") or {}) if rows else {}),
        len(rows[0].get("lidar_sweeps") or []) if rows else 0, len(rows[0].get("instances") or []) if rows else 0),
        flush=True)
    if len(rows) != N_VAL_SAMPLES:
        raise SystemExit("[!] {} holds {} samples, not the {} of the val split".format(path, len(rows), N_VAL_SAMPLES))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default="/root/autodl-tmp/paper11/data/nuscenes")
    ap.add_argument("--mmdet3d", default="/root/autodl-tmp/paper11/third_party/mmdetection3d")
    ap.add_argument("--max-sweeps", type=int, default=10)
    a = ap.parse_args()
    data, root = os.path.realpath(a.data), os.path.realpath(a.mmdet3d)
    out = os.path.join(data, "nuscenes_infos_val.pkl")
    link = os.path.join(root, "data", "nuscenes")
    if os.path.realpath(link) != data:
        raise SystemExit("[!] {} does not link to {} (setup_env.sh makes the link)".format(link, data))
    os.chdir(root)
    sys.path.insert(0, root)
    if os.path.exists(out):
        print("kept: {} exists".format(out))
        check(out)
        return 0
    import mmengine
    from nuscenes.nuscenes import NuScenes
    from nuscenes.utils import splits
    from tools.dataset_converters import nuscenes_converter as nc
    from tools.dataset_converters.update_infos_to_v2 import update_pkl_infos

    nusc = NuScenes(version="v1.0-trainval", dataroot=data, verbose=True)
    val = set(splits.val)
    tokens = set(s["token"] for s in nusc.scene if s["name"] in val)
    if len(tokens) != N_VAL_SCENES:
        raise SystemExit("[!] {} of the {} val scenes in the metadata".format(len(tokens), N_VAL_SCENES))
    # the converter walks nusc.sample; keep the val samples and rebuild the devkit's token index of the table, which
    # nusc.get('sample', ...) (box velocities) reads by position
    nusc.sample = [s for s in nusc.sample if s["scene_token"] in tokens]
    nusc._token2ind["sample"] = dict((s["token"], i) for i, s in enumerate(nusc.sample))
    _, infos = nc._fill_trainval_infos(nusc, set(), tokens, test=False, max_sweeps=a.max_sweeps)
    if len(infos) != N_VAL_SAMPLES:
        raise SystemExit("[!] the converter gave {} val samples, not {}".format(len(infos), N_VAL_SAMPLES))
    del nusc
    tmp = tempfile.mkdtemp(prefix=".nusc_v1_infos_", dir=data)
    try:
        v1 = os.path.join(tmp, "nuscenes_infos_val.pkl")
        mmengine.dump(dict(infos=infos, metadata=dict(version="v1.0-trainval")), v1)
        update_pkl_infos("nuscenes", out_dir=data, pkl_path=v1)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    check(out)
    print("done: {}".format(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
