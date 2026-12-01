"""UniTR probe of analysis C2 (2026-12-01): runs UniTR on the nuScenes val keyframes under the stale-input arms of
make_variants_unitr.py and stores its boxes in the keyframe LiDAR frame, in the shard format of
hosts/bevfusion/probe_bevfusion.py (xcal/c1.py reads both).

The model and the data info of each keyframe are UniTR's own: tools/cfgs/nuscenes_models/unitr.yaml, its
NuScenesDataset in test mode on nuscenes_infos_10sweeps_val.pkl and the checkpoint loaded by load_params_from_file, as
tools/test.py does (queue v18a evaluated this setting). An arm's fields (lidar_path, sweeps, cams) replace those of the
info and the dataset's own __getitem__ and collate_batch make the model input, so the sync arm is the evaluated setting.
The ground-truth fields are left out of the arm's info (the model then computes no recall from them). numpy's random
state is seeded per keyframe and arm (sweep order and point shuffle of the test pipeline). Boxes of LiDAR-stale arms,
predicted in the old LiDAR frame, are moved to the keyframe frame with T_old2kf (centre, yaw about z, velocity). The
classes must be those of xcal/c1.py in the same order. One shard per scene, <out>/<scene_token>.npz: per keyframe its
token, val index, time stamp and LiDAR-to-global matrix; per keyframe and arm the ages (camera, LiDAR; s) and the
predicted boxes (OpenPCDet: x, y, z of the centre, dx, dy, dz, heading, vx, vy), scores and labels (0-based); the ground
truth of the info with at least one LiDAR point, as UniTR's dataset keeps it (FILTER_MIN_POINTS_IN_GT 1): centre,
size, heading, velocity with NaN as 0, label in the classes or -1, LiDAR points. Finished shards are skipped; --part
i/n takes every n-th scene (sorted tokens). Run with the UniTR environment:
  CUDA_VISIBLE_DEVICES=0 <env>/bin/python probe_unitr.py --ckpt <ckpt> --variants <variants.pkl> --out <dir> --part 0/2
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np

CODE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
CLASSES = ("car", "truck", "construction_vehicle", "bus", "trailer", "barrier", "motorcycle", "bicycle", "pedestrian",
           "traffic_cone")   # xcal/c1.py CLASSES
GT_KEYS = ("gt_boxes", "gt_names", "gt_boxes_velocity", "num_lidar_pts", "num_radar_pts", "gt_boxes_token",
           "gt_boxes_2d", "empty_mask")
CONFIG = "cfgs/nuscenes_models/unitr.yaml"


def to_kf(boxes, T):
    """(N, 9) LiDAR boxes from the old LiDAR frame into the keyframe frame (4 x 4 transform T)."""
    if boxes.shape[0] == 0:
        return boxes
    T = np.asarray(T, dtype=np.float64)
    R, t = T[:3, :3], T[:3, 3]
    out = boxes.astype(np.float64).copy()
    out[:, :3] = boxes[:, :3] @ R.T + t
    out[:, 6] = boxes[:, 6] + np.arctan2(R[1, 0], R[0, 0])
    if boxes.shape[1] >= 9:
        out[:, 7:9] = boxes[:, 7:9] @ R[:2, :2].T
    return out.astype(np.float32)


def arm_info(base, fields):
    """The info an arm feeds the dataset: the keyframe's info without its ground truth, with the arm's fields."""
    info = dict((k, v) for k, v in base.items() if k not in GT_KEYS)
    for k in ("lidar_path", "sweeps", "cams"):
        if k in fields:
            info[k] = fields[k]
    return info


def seed_of(i, arm_index):
    """numpy seed of keyframe i under the arm with this index in the variants' arm list."""
    return (int(i) * 64 + int(arm_index) + 12345) % (2 ** 32)


def gt_of(info, class_names):
    """(boxes (M, 9), labels (M,), points (M,)) of the info's ground truth with at least one LiDAR point."""
    if "gt_boxes" not in info or len(info["gt_boxes"]) == 0:
        return np.zeros((0, 9), np.float32), np.zeros(0, np.int16), np.zeros(0, np.int32)
    npts = np.asarray(info["num_lidar_pts"], dtype=np.int64)
    keep = npts > 0
    boxes = np.asarray(info["gt_boxes"], dtype=np.float64)[keep]
    if boxes.shape[1] < 9:
        boxes = np.concatenate([boxes, np.zeros((len(boxes), 9 - boxes.shape[1]))], axis=1)
    boxes = np.where(np.isnan(boxes), 0.0, boxes)
    names = np.asarray(info["gt_names"])[keep]
    labels = np.array([class_names.index(n) if n in class_names else -1 for n in names], dtype=np.int16)
    return boxes[:, :9].astype(np.float32), labels, npts[keep].astype(np.int32)


def write_shard(out, sc, idxs, arms, rows, V, infos, class_names, extra, guard=None):
    pos = dict((i, r) for r, i in enumerate(idxs))
    arm_id = dict((arm, c) for c, arm in enumerate(arms))
    n = len(idxs)
    ages = np.full((n, len(arms), 2), np.nan, dtype=np.float32)
    for i in idxs:
        for arm in arms:
            f = V["samples"][i]["arms"].get(arm)
            if f is not None:
                ages[pos[i], arm_id[arm]] = (f["age_cam"], f["age_lidar"])
    pb, ps, pl, pk, pa = [], [], [], [], []
    for i, arm, boxes, scores, labels in rows:
        pb.append(boxes)
        ps.append(scores)
        pl.append(labels)
        pk.append(np.full(len(scores), pos[i], dtype=np.int32))
        pa.append(np.full(len(scores), arm_id[arm], dtype=np.int16))
    gb, gl, gn, gk = [], [], [], []
    for i in idxs:
        b, l, p = gt_of(infos[i], class_names)
        if len(b):
            gb.append(b)
            gl.append(l)
            gn.append(p)
            gk.append(np.full(len(b), pos[i], dtype=np.int32))

    def cat(xs, shape, dtype):
        return np.concatenate(xs).astype(dtype) if xs else np.zeros(shape, dtype=dtype)

    meta = dict(schema="p11.c2_shard.v1", scene=sc, arms=arms, classes=list(class_names),
                created=time.strftime("%Y-%m-%d %H:%M:%S"),
                box="OpenPCDet box x, y, z (centre), dx, dy, dz, heading, vx, vy, keyframe LiDAR frame",
                gt_box="centre x, y, z, dx, dy, dz, heading, vx, vy, keyframe LiDAR frame", **extra)
    path = os.path.join(out, sc + ".npz")
    part = os.path.join(out, ".{}.part.{}.npz".format(sc, os.getpid()))
    if guard is not None:
        guard.check_write(path)
    np.savez(part, meta=np.array(json.dumps(meta)), tokens=np.array([V["samples"][i]["token"] for i in idxs]),
             sample_idx=np.array(idxs, dtype=np.int32),
             timestamp=np.array([V["samples"][i]["timestamp"] for i in idxs], dtype=np.float64),
             lidar2global=np.array([V["samples"][i]["lidar2global"] for i in idxs], dtype=np.float64), ages=ages,
             pred_boxes=cat(pb, (0, 9), np.float32), pred_scores=cat(ps, (0,), np.float32),
             pred_labels=cat(pl, (0,), np.int16), pred_kf=cat(pk, (0,), np.int32), pred_arm=cat(pa, (0,), np.int16),
             gt_boxes=cat(gb, (0, 9), np.float32), gt_labels=cat(gl, (0,), np.int16),
             gt_npts=cat(gn, (0,), np.int32), gt_kf=cat(gk, (0,), np.int32))
    os.replace(part, path)


def main(argv=None):
    ap = argparse.ArgumentParser(description="UniTR probe of analysis C2")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--variants", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default="/root/autodl-tmp/paper11/unitr/data", help="OpenPCDet DATA_PATH")
    ap.add_argument("--unitr", default="/root/autodl-tmp/paper11/third_party/UniTR")
    ap.add_argument("--arms", default="", help="subset of the variant arms (default: all)")
    ap.add_argument("--part", default="0/1")
    ap.add_argument("--batch", type=int, default=4, help="inputs per forward pass (tools/test.py of v18a: 4)")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args(argv)
    ck_path, var_path, out = (os.path.realpath(p) for p in (a.ckpt, a.variants, a.out))
    # torch 2.6 and later load with weights_only=True unless told otherwise; OpenPCDet's loader passes no flag
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    sys.path.insert(0, CODE)
    from p11 import guard
    guard.makedirs(out)
    os.chdir(os.path.join(a.unitr, "tools"))   # the config names its base config relative to tools/
    sys.path.insert(0, a.unitr)
    import torch
    from pcdet.config import cfg, cfg_from_list, cfg_from_yaml_file
    from pcdet.datasets import build_dataloader
    from pcdet.models import build_network, load_data_to_gpu
    from pcdet.utils import common_utils

    with open(var_path, "rb") as f:
        V = pickle.load(f)
    all_arms = list(V["meta"]["arms"])
    arms = [x for x in (a.arms.split(",") if a.arms else all_arms) if x]
    unknown = [x for x in arms if x not in all_arms]
    if unknown:
        raise SystemExit("[!] arms {} are not in {}".format(unknown, var_path))
    cfg_from_yaml_file(CONFIG, cfg)
    cfg_from_list(["DATA_CONFIG.DATA_PATH", a.data], cfg)
    if tuple(cfg.CLASS_NAMES) != CLASSES:
        raise SystemExit("[!] UniTR's classes {} are not those of xcal/c1.py {}".format(list(cfg.CLASS_NAMES), CLASSES))
    logger = common_utils.create_logger(None, rank=0)
    ds, _, _ = build_dataloader(dataset_cfg=cfg.DATA_CONFIG, class_names=cfg.CLASS_NAMES, batch_size=1, dist=False,
                                workers=0, logger=logger, training=False)
    if len(ds.infos) != len(V["samples"]):
        raise SystemExit("[!] dataset {} keyframes, variants {}".format(len(ds.infos), len(V["samples"])))
    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=ds)
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    disk = ck.get("model_state", ck)
    not_in_ckpt = [k for k in model.state_dict() if k not in disk and not k.endswith("num_batches_tracked")]
    del ck, disk
    model.load_params_from_file(filename=ck_path, logger=logger, to_cpu=False)   # as tools/test.py
    model = model.cuda().eval()
    print("model {} loaded ({} model keys not in the checkpoint{}); arms {}; batch {}".format(
        os.path.basename(ck_path), len(not_in_ckpt), ", first {}".format(not_in_ckpt[:5]) if not_in_ckpt else "",
        arms, a.batch), flush=True)
    extra = dict(config=os.path.join(a.unitr, "tools", CONFIG), ckpt=ck_path, model_keys_not_in_ckpt=len(not_in_ckpt),
                 batch=a.batch, seed="numpy seed (val index * 64 + arm index in the variants + 12345) per input")

    scenes = {}
    for i, s in enumerate(V["samples"]):
        if s["token"] != ds.infos[i]["token"]:
            raise SystemExit("[!] keyframe {} of the variants is not keyframe {} of the dataset".format(i, i))
        scenes.setdefault(s["scene_token"], []).append(i)
    for idxs in scenes.values():   # keyframes of a scene in time order (xcal/c1.py tracks from one to the next)
        idxs.sort(key=lambda i: V["samples"][i]["timestamp"])
    k, n = (int(x) for x in a.part.split("/"))
    todo = [sc for sc in sorted(scenes)[k::n] if not os.path.exists(os.path.join(out, sc + ".npz"))]
    print("{} scenes in part {}/{}, {} to do".format(len(sorted(scenes)[k::n]), k, n, len(todo)), flush=True)
    items = [(sc, i, arm) for sc in todo for i in scenes[sc] for arm in arms if arm in V["samples"][i]["arms"]]
    base_infos = list(ds.infos)
    seed_arm = dict((arm, all_arms.index(arm)) for arm in arms)

    class Items(torch.utils.data.Dataset):
        def __len__(self):
            return len(items)

        def __getitem__(self, j):
            sc, i, arm = items[j]
            ds.infos[i] = arm_info(base_infos[i], V["samples"][i]["arms"][arm])
            np.random.seed(seed_of(i, seed_arm[arm]))
            try:
                data = ds[i]
            finally:
                ds.infos[i] = base_infos[i]
            return data, j

    loader = torch.utils.data.DataLoader(Items(), batch_size=a.batch, shuffle=False, num_workers=a.workers,
                                         collate_fn=lambda b: (ds.collate_batch([x[0] for x in b]), [x[1] for x in b]))
    pending = dict((sc, sum(1 for it in items if it[0] == sc)) for sc in todo)
    store = dict((sc, []) for sc in todo)
    t0, done, shown = time.time(), 0, 0
    with torch.no_grad():
        for batch, js in loader:
            load_data_to_gpu(batch)
            pred_dicts, _ = model(batch)
            for p, j in zip(pred_dicts, js):
                sc, i, arm = items[j]
                boxes = p["pred_boxes"].detach().cpu().numpy().astype(np.float32)
                if boxes.ndim != 2 or boxes.shape[1] < 9:
                    raise SystemExit("[!] UniTR gives boxes of shape {} (9 columns with velocity expected)".format(
                        boxes.shape))
                boxes = boxes[:, :9]
                f = V["samples"][i]["arms"][arm]
                if f.get("T_old2kf") is not None:
                    boxes = to_kf(boxes, f["T_old2kf"])
                labels = p["pred_labels"].detach().cpu().numpy().astype(np.int16) - 1   # UniTR's labels are 1-based
                store[sc].append((i, arm, boxes, p["pred_scores"].detach().cpu().numpy().astype(np.float32), labels))
                pending[sc] -= 1
                done += 1
                if pending[sc] == 0:
                    write_shard(out, sc, scenes[sc], arms, store.pop(sc), V, base_infos, list(CLASSES), extra, guard)
            if done - shown >= 500:
                shown = done
                print("{} / {} inputs, {:.3f} s each".format(done, len(items), (time.time() - t0) / done), flush=True)
    left = [sc for sc, v in pending.items() if v != 0]
    if left:
        raise SystemExit("[!] {} scenes did not get all their inputs (first {})".format(len(left), left[:3]))
    print("done: {} inputs in {:.0f} s, shards in {}".format(done, time.time() - t0, out), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
