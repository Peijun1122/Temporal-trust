"""BEVFusion probe of analysis C1 (2026-11-29): runs one BEVFusion checkpoint on the nuScenes val keyframes under the
stale-input arms of make_variants.py and stores its boxes in the keyframe LiDAR frame.

The data info of each keyframe comes from mmdet3d's NuScenesDataset as the config's test set builds it (tools/test.py);
an arm's overrides (image paths and lidar2cam, LiDAR path, sweeps, time stamp) replace the matching fields and the
dataset's own test pipeline makes the model input, so the sync arm is the acceptance setting with a fixed set of 9
sweeps. Boxes of LiDAR-stale arms, predicted in the old LiDAR frame, are moved to the keyframe frame with T_old2kf
(centre, yaw about z, velocity). The checkpoint must load completely (no missing parameter; fix_spconv_ckpt.py first).
One shard per scene, <out>/<scene_token>.npz: per keyframe its token, val index, time stamp and LiDAR-to-global matrix;
per keyframe and arm the ages (camera, LiDAR; s) and the predicted boxes (LiDARInstance3DBoxes tensor: x, y, z of the
bottom centre, dx, dy, dz, yaw, vx, vy), scores and labels; the ground truth the dataset evaluates (gravity centre,
size, yaw, velocity, label in the config's classes, LiDAR points). Finished shards are skipped; --part i/n takes every
n-th scene (sorted tokens). Run inside the mmdetection3d clone with the BEVFusion environment, PYTHONPATH set to the
clone and TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1.
"""
import argparse
import copy
import json
import os
import pickle
import sys
import time

import numpy as np

CODE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))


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


def apply_overrides(info, ov):
    info["lidar_sweeps"] = copy.deepcopy(ov["lidar_sweeps"])
    for cam, v in (ov.get("images") or {}).items():
        info["images"][cam].update(img_path=v["img_path"], lidar2cam=v["lidar2cam"], timestamp=v["timestamp"],
                                   sample_data_token=v["sample_data_token"])
    if ov.get("lidar_path"):
        info["lidar_points"]["lidar_path"] = ov["lidar_path"]
        info["lidar_points"]["lidar2ego"] = ov["lidar2ego"]
        info["lidar_path"] = ov["lidar_path"]
        info["ego2global"] = ov["ego2global"]
        info["timestamp"] = ov["timestamp"]
    return info


def main():
    ap = argparse.ArgumentParser(description="BEVFusion probe of analysis C1")
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--variants", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arms", default="", help="subset of the variant arms (default: all)")
    ap.add_argument("--part", default="0/1")
    ap.add_argument("--swin", default="")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--mmdet3d", default="/root/autodl-tmp/paper11/third_party/mmdetection3d")
    a = ap.parse_args()
    root = os.path.realpath(a.mmdet3d)
    cfg_path, ck_path, var_path = (os.path.realpath(p) for p in (a.config, a.ckpt, a.variants))
    out = os.path.abspath(a.out)
    sys.path.insert(0, CODE)
    from p11 import guard
    guard.makedirs(out)
    os.chdir(root)
    sys.path.insert(0, root)
    import torch
    from mmengine.config import Config
    from mmengine.dataset import pseudo_collate
    from mmdet3d.registry import DATASETS, MODELS
    from mmdet3d.utils import register_all_modules
    register_all_modules(init_default_scope=True)

    with open(var_path, "rb") as f:
        V = pickle.load(f)
    arms = [x for x in (a.arms.split(",") if a.arms else V["meta"]["arms"]) if x]
    unknown = [x for x in arms if x not in V["meta"]["arms"]]
    if unknown:
        raise SystemExit("[!] arms {} are not in {}".format(unknown, var_path))
    cfg = Config.fromfile(cfg_path)
    if a.swin and "img_backbone" in cfg.model:
        cfg.model.img_backbone.init_cfg.checkpoint = a.swin
    ds = DATASETS.build(copy.deepcopy(cfg.test_dataloader.dataset))
    if len(ds) != len(V["samples"]):
        raise SystemExit("[!] dataset {} keyframes, variants {}".format(len(ds), len(V["samples"])))
    model = MODELS.build(cfg.model)
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    missing, unexpected = model.load_state_dict(ck.get("state_dict", ck), strict=False)
    missing = [k for k in missing if not k.endswith("num_batches_tracked")]
    if missing:
        raise SystemExit("[!] {} parameters missing from {} (first {}): run fix_spconv_ckpt.py".format(
            len(missing), ck_path, missing[:5]))
    model = model.cuda().eval()
    print("model {} loaded ({} unexpected keys ignored); arms {}".format(os.path.basename(ck_path), len(unexpected),
                                                                        arms), flush=True)

    scenes = {}
    for i, s in enumerate(V["samples"]):
        if s["token"] != ds.get_data_info(i)["token"]:
            raise SystemExit("[!] keyframe {} of the variants is not keyframe {} of the dataset".format(i, i))
        scenes.setdefault(s["scene_token"], []).append(i)
    k, n = (int(x) for x in a.part.split("/"))
    todo = [sc for sc in sorted(scenes)[k::n] if not os.path.exists(os.path.join(out, sc + ".npz"))]
    print("{} scenes in part {}/{}, {} to do".format(len(sorted(scenes)[k::n]), k, n, len(todo)), flush=True)
    items = [(sc, i, arm) for sc in todo for i in scenes[sc] for arm in arms if arm in V["samples"][i]["arms"]]

    class Items(torch.utils.data.Dataset):
        def __len__(self):
            return len(items)

        def __getitem__(self, j):
            sc, i, arm = items[j]
            info = apply_overrides(copy.deepcopy(ds.get_data_info(i)), V["samples"][i]["arms"][arm])
            info["box_type_3d"], info["box_mode_3d"] = ds.box_type_3d, ds.box_mode_3d
            return ds.pipeline(info), j

    loader = torch.utils.data.DataLoader(Items(), batch_size=1, shuffle=False, num_workers=a.workers,
                                         collate_fn=lambda b: (pseudo_collate([x[0] for x in b]), [x[1] for x in b]))
    pending = dict((sc, sum(1 for it in items if it[0] == sc)) for sc in todo)
    store = dict((sc, []) for sc in todo)
    t0, done = time.time(), 0
    with torch.no_grad():
        for data, js in loader:
            outs = model.test_step(data)
            for res, j in zip(outs, js):
                sc, i, arm = items[j]
                p = res.pred_instances_3d
                boxes = p.bboxes_3d.tensor.detach().cpu().numpy().astype(np.float32)
                ov = V["samples"][i]["arms"][arm]
                if ov.get("T_old2kf") is not None:
                    boxes = to_kf(boxes, ov["T_old2kf"])
                store[sc].append((i, arm, boxes, p.scores_3d.detach().cpu().numpy().astype(np.float32),
                                  p.labels_3d.detach().cpu().numpy().astype(np.int16)))
                pending[sc] -= 1
                done += 1
                if pending[sc] == 0:
                    write_shard(out, sc, scenes[sc], arms, store.pop(sc), V, ds, cfg_path, ck_path, guard)
            if done % 500 == 0:
                print("{} / {} inputs, {:.2f} s each".format(done, len(items), (time.time() - t0) / done), flush=True)
    for sc in [s for s, v in pending.items() if v == 0 and s in store]:
        write_shard(out, sc, scenes[sc], arms, store.pop(sc), V, ds, cfg_path, ck_path, guard)
    print("done: {} inputs in {:.0f} s, shards in {}".format(done, time.time() - t0, out), flush=True)
    return 0


def write_shard(out, sc, idxs, arms, rows, V, ds, cfg_path, ck_path, guard):
    pos = dict((i, r) for r, i in enumerate(idxs))
    arm_id = dict((arm, c) for c, arm in enumerate(arms))
    n = len(idxs)
    ages = np.full((n, len(arms), 2), np.nan, dtype=np.float32)
    for i in idxs:
        for arm in arms:
            ov = V["samples"][i]["arms"].get(arm)
            if ov is not None:
                ages[pos[i], arm_id[arm]] = (ov["age_cam"], ov["age_lidar"])
    pb, ps, pl, pk, pa = [], [], [], [], []
    for i, arm, boxes, scores, labels in rows:
        pb.append(boxes)
        ps.append(scores)
        pl.append(labels)
        pk.append(np.full(len(scores), pos[i], dtype=np.int32))
        pa.append(np.full(len(scores), arm_id[arm], dtype=np.int16))
    gb, gl, gn, gk = [], [], [], []
    for i in idxs:
        ann = ds.get_data_info(i).get("eval_ann_info") or {}
        g = ann.get("gt_bboxes_3d")
        if g is None or len(g) == 0:
            continue
        t = g.tensor.numpy()
        boxes = np.concatenate([g.gravity_center.numpy(), t[:, 3:7], t[:, 7:9] if t.shape[1] >= 9 else
                                np.zeros((len(t), 2))], axis=1).astype(np.float32)
        gb.append(boxes)
        gl.append(np.asarray(ann.get("gt_labels_3d"), dtype=np.int16))
        npts = ann.get("num_lidar_pts")
        gn.append(np.asarray(npts if npts is not None else np.full(len(t), -1), dtype=np.int32))
        gk.append(np.full(len(t), pos[i], dtype=np.int32))

    def cat(xs, shape, dtype):
        return np.concatenate(xs).astype(dtype) if xs else np.zeros(shape, dtype=dtype)

    meta = dict(schema="p11.c1_shard.v1", scene=sc, arms=arms, config=cfg_path, ckpt=ck_path,
                created=time.strftime("%Y-%m-%d %H:%M:%S"), box="LiDARInstance3DBoxes tensor, keyframe LiDAR frame",
                gt_box="gravity centre x, y, z, dx, dy, dz, yaw, vx, vy, keyframe LiDAR frame")
    path = os.path.join(out, sc + ".npz")
    part = os.path.join(out, ".{}.part.{}.npz".format(sc, os.getpid()))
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


if __name__ == "__main__":
    sys.exit(main())
