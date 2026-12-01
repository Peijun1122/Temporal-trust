"""nuScenes validation infos in UniTR's (OpenPCDet's) format for Paper 11 (2026-12-01): 10 LiDAR sweeps and the six
cameras per keyframe, the 150 validation scenes only, since the server holds the validation files alone (UniTR's own
create_nuscenes_info would look up the training scenes and stop).

  python nusc_val_infos.py --unitr <UniTR clone> --data <nuScenes folder> --root <OpenPCDet data folder>

--data is the folder the BEVFusion analysis uses ($P11_ROOT/data/nuscenes: samples/, sweeps/, maps/, v1.0-trainval/).
--root gets the layout OpenPCDet reads (DATA_PATH, VERSION v1.0-trainval): <root>/v1.0-trainval/ holds links samples,
sweeps, maps and v1.0-trainval to the folders of --data, and the infos nuscenes_infos_10sweeps_val.pkl. The infos come
from UniTR's nuscenes_utils.fill_trainval_infos (with_cam=True, max_sweeps=10) run on the validation samples; the
function is UniTR's, unchanged. An existing infos file is never overwritten. Run it with the UniTR environment.
"""
import argparse
import os
import pickle
import sys
from pathlib import Path

LINKS = ("samples", "sweeps", "maps", "v1.0-trainval")
INFOS = "nuscenes_infos_10sweeps_val.pkl"
N_VAL_SCENES, N_VAL_SAMPLES = 150, 6019


def layout_plan(root, data):
    """[(link, target)] of the OpenPCDet layout below root/v1.0-trainval."""
    base = Path(root) / "v1.0-trainval"
    return [(base / name, Path(data) / name) for name in LINKS]


def make_layout(root, data):
    """Create the links of layout_plan (an existing link must point at its target already)."""
    for link, target in layout_plan(root, data):
        if not target.exists():
            raise SystemExit("[!] {} is missing: the nuScenes validation files are not in {}".format(target, data))
        link.parent.mkdir(parents=True, exist_ok=True)
        if os.path.lexists(link):
            if os.path.realpath(link) != os.path.realpath(target):
                raise SystemExit("[!] {} exists and does not point at {}: move it away".format(link, target))
            continue
        os.symlink(target, link)
    return Path(root) / "v1.0-trainval"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--unitr", default="/root/autodl-tmp/paper11/third_party/UniTR")
    ap.add_argument("--data", default="/root/autodl-tmp/paper11/data/nuscenes")
    ap.add_argument("--root", default="/root/autodl-tmp/paper11/unitr/data")
    a = ap.parse_args(argv)
    dataroot = make_layout(a.root, a.data)
    out = dataroot / INFOS
    if out.exists():
        print("[nusc_val_infos] {} exists: kept".format(out))
        return 0
    sys.path.insert(0, a.unitr)
    from nuscenes.nuscenes import NuScenes
    from nuscenes.utils import splits
    from pcdet.datasets.nuscenes import nuscenes_utils

    nusc = NuScenes(version="v1.0-trainval", dataroot=str(dataroot), verbose=True)
    val_names = set(splits.val)
    val_scenes = set(s["token"] for s in nusc.scene if s["name"] in val_names)
    if len(val_scenes) != N_VAL_SCENES:
        raise SystemExit("[!] {} validation scenes in the tables, expected {}".format(len(val_scenes), N_VAL_SCENES))
    # the validation samples only; the sample index of the devkit follows the shortened list
    nusc.sample = [s for s in nusc.sample if s["scene_token"] in val_scenes]
    nusc._token2ind["sample"] = dict((s["token"], i) for i, s in enumerate(nusc.sample))
    print("[nusc_val_infos] {} validation samples in {} scenes".format(len(nusc.sample), len(val_scenes)))
    train_infos, val_infos = nuscenes_utils.fill_trainval_infos(
        data_path=dataroot, nusc=nusc, train_scenes=set(), val_scenes=val_scenes, test=False, max_sweeps=10,
        with_cam=True)
    if train_infos or len(val_infos) != N_VAL_SAMPLES:
        raise SystemExit("[!] {} training and {} validation infos, expected 0 and {}".format(
            len(train_infos), len(val_infos), N_VAL_SAMPLES))
    missing = []
    for info in val_infos[::200]:   # spot check: keyframe, sweeps and camera files exist
        paths = [info["lidar_path"]] + [s["lidar_path"] for s in info["sweeps"]]
        paths += [c["data_path"] for c in info["cams"].values()]
        missing += [p for p in paths if not (dataroot / p).exists()]
    if missing:
        raise SystemExit("[!] {} files of the spot check are missing, the first: {}".format(len(missing), missing[0]))
    part = out.with_name(out.name + ".part.{}".format(os.getpid()))
    with open(part, "wb") as fh:
        pickle.dump(val_infos, fh)
    os.replace(part, out)
    print("[nusc_val_infos] wrote {} ({} infos, {} cameras and {} sweeps each)".format(
        out, len(val_infos), len(val_infos[0]["cams"]), len(val_infos[0]["sweeps"])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
