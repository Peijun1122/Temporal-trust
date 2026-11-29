"""Stale-input variants of the nuScenes val keyframes for the BEVFusion probe (analysis C1, 2026-11-29).

For every val keyframe (the order of mmdet3d's nuscenes_infos_val.pkl) and every arm, the overrides of the sample's data
info that make one sensor stale while the rest of the input stays as it was:
  sync          the keyframe; LiDAR sweeps cut to the 9 most recent (the test pipeline otherwise samples 9 of the 10
                converted sweeps at random, which would differ between arms)
  cam<k>        every camera image replaced by the same camera's k-th earlier frame (12 Hz, about 83 ms a step);
                lidar2cam from the poses (camera at its old time -> global -> keyframe LiDAR), so the static scene stays
                aligned and only moving objects are displaced
  lidar<k>      the reference LiDAR sweep replaced by the k-th earlier sweep (20 Hz, 50 ms a step) with its own 9
                earlier sweeps; cameras at the keyframe with lidar2cam against the old LiDAR. The model then predicts
                in the old LiDAR frame and T_old2kf brings the boxes to the keyframe LiDAR frame.
  both<kc>_<kl> cameras k_c and LiDAR k_l steps earlier together
Transforms are those of mmdet3d's converter (nuscenes_converter.obtain_sensor2top, then the lidar2sensor and lidar2cam
matrices of update_infos_to_v2), so each arm feeds the model the inputs it was evaluated with apart from the age of one
sensor. A keyframe without the needed history (start of a scene) has no entry for that arm. Ages are in seconds: the
mean over cameras of (keyframe image time - used image time), and keyframe LiDAR time - used LiDAR time.
Output: pickle {meta, samples: [{token, scene_token, timestamp, lidar2global, arms: {arm: overrides}}]}.
Run inside the mmdetection3d clone with the BEVFusion environment (nuScenes devkit, converter):
  cd <clone> && PYTHONPATH=$PWD <env>/bin/python <this file> --out <variants.pkl>
"""
import argparse
import os
import pickle
import sys
import time

import numpy as np

ARMS = "sync,cam1,cam2,cam3,lidar2,lidar5,both3_5"
N_SWEEPS = 9


def parse_arm(arm):
    """(camera steps, LiDAR steps) of an arm name."""
    if arm == "sync":
        return 0, 0
    if arm.startswith("cam"):
        return int(arm[3:]), 0
    if arm.startswith("lidar"):
        return 0, int(arm[5:])
    if arm.startswith("both"):
        kc, kl = arm[4:].split("_")
        return int(kc), int(kl)
    raise ValueError("unknown arm {!r}".format(arm))


def back(nusc, sd_token, k):
    """Token of the k-th earlier sample_data of the same sensor, or None."""
    t = sd_token
    for _ in range(k):
        prev = nusc.get("sample_data", t)["prev"]
        if not prev:
            return None
        t = prev
    return t


def mat4(rotation, translation):
    from pyquaternion import Quaternion
    m = np.eye(4)
    m[:3, :3] = Quaternion(rotation).rotation_matrix
    m[:3, 3] = np.asarray(translation, dtype=np.float64)
    return m


def inv_rt(rot, trans):
    """[R^T, -R^T t]: the lidar2sensor / lidar2cam matrix update_infos_to_v2 builds from sensor2lidar (R, t)."""
    m = np.eye(4)
    m[:3, :3] = rot.T
    m[:3, 3:4] = -1 * np.matmul(rot.T, np.asarray(trans).reshape(3, 1))
    return m


class Ref:
    """The LiDAR sample_data a variant is expressed in."""

    def __init__(self, nusc, lidar_sd):
        from pyquaternion import Quaternion
        rec = nusc.get("sample_data", lidar_sd)
        cs = nusc.get("calibrated_sensor", rec["calibrated_sensor_token"])
        ep = nusc.get("ego_pose", rec["ego_pose_token"])
        self.token, self.rec = lidar_sd, rec
        self.l2e_t, self.e2g_t = np.asarray(cs["translation"], float), np.asarray(ep["translation"], float)
        self.l2e_r = Quaternion(cs["rotation"]).rotation_matrix
        self.e2g_r = Quaternion(ep["rotation"]).rotation_matrix
        self.lidar2ego = mat4(cs["rotation"], cs["translation"])
        self.ego2global = mat4(ep["rotation"], ep["translation"])
        self.lidar2global = self.ego2global @ self.lidar2ego
        self.timestamp = rec["timestamp"] / 1e6

    def sensor(self, nc, nusc, sd_token, kind):
        return nc.obtain_sensor2top(nusc, sd_token, self.l2e_t, self.l2e_r, self.e2g_t, self.e2g_r, kind)


def cam_overrides(nc, nusc, ref, cam_tokens):
    out = {}
    for cam, tok in cam_tokens.items():
        s = ref.sensor(nc, nusc, tok, cam)
        out[cam] = dict(img_path=os.path.abspath(s["data_path"]), sample_data_token=tok, timestamp=s["timestamp"] / 1e6,
                        lidar2cam=inv_rt(s["sensor2lidar_rotation"], s["sensor2lidar_translation"]).astype(
                            np.float32).tolist())
    return out


def sweeps_of(nc, nusc, ref):
    """The N_SWEEPS sweeps before the reference LiDAR, as update_infos_to_v2 writes lidar_sweeps."""
    out, t = [], ref.token
    while len(out) < N_SWEEPS:
        prev = nusc.get("sample_data", t)["prev"]
        if not prev:
            break
        s = ref.sensor(nc, nusc, prev, "lidar")
        l2s = inv_rt(s["sensor2lidar_rotation"], s["sensor2lidar_translation"]).astype(np.float32).tolist()
        l2e = mat4(s["sensor2ego_rotation"], s["sensor2ego_translation"]).tolist()
        out.append(dict(lidar_points=dict(lidar_path=os.path.abspath(s["data_path"]), lidar2ego=l2e, lidar2sensor=l2s),
                        ego2global=mat4(s["ego2global_rotation"], s["ego2global_translation"]).tolist(),
                        timestamp=s["timestamp"] / 1e6, sample_data_token=prev))
        t = prev
    return out


def variant(nc, nusc, sample, arm, cams):
    kc, kl = parse_arm(arm)
    kf_lidar = sample["data"]["LIDAR_TOP"]
    lidar_tok = back(nusc, kf_lidar, kl)
    if lidar_tok is None:
        return None
    cam_tokens = {}
    for cam in cams:
        t = back(nusc, sample["data"][cam], kc)
        if t is None:
            return None
        cam_tokens[cam] = t
    kf, ref = Ref(nusc, kf_lidar), Ref(nusc, lidar_tok)
    kf_cam_ts = np.mean([nusc.get("sample_data", sample["data"][c])["timestamp"] for c in cams]) / 1e6
    used_cam_ts = np.mean([nusc.get("sample_data", t)["timestamp"] for t in cam_tokens.values()]) / 1e6
    ov = dict(arm=arm, k_cam=kc, k_lidar=kl, age_cam=float(kf_cam_ts - used_cam_ts),
              age_lidar=float(kf.timestamp - ref.timestamp), lidar_sweeps=sweeps_of(nc, nusc, ref))
    if kc or kl:
        ov["images"] = cam_overrides(nc, nusc, ref, cam_tokens)
    if kl:
        ov.update(lidar_path=os.path.abspath(nusc.get_sample_data_path(lidar_tok)), timestamp=ref.timestamp,
                  lidar2ego=ref.lidar2ego.tolist(), ego2global=ref.ego2global.tolist(),
                  T_old2kf=(np.linalg.inv(kf.lidar2global) @ ref.lidar2global).tolist())
    return ov


def main():
    ap = argparse.ArgumentParser(description="stale-input variants of the nuScenes val keyframes (BEVFusion probe)")
    ap.add_argument("--data", default="/root/autodl-tmp/paper11/data/nuscenes")
    ap.add_argument("--mmdet3d", default="/root/autodl-tmp/paper11/third_party/mmdetection3d")
    ap.add_argument("--arms", default=ARMS)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    data, root, out = os.path.realpath(a.data), os.path.realpath(a.mmdet3d), os.path.abspath(a.out)
    if os.path.exists(out):
        print("kept: {} exists".format(out))
        return 0
    os.chdir(root)
    sys.path.insert(0, root)
    import mmengine
    from nuscenes.nuscenes import NuScenes
    from tools.dataset_converters import nuscenes_converter as nc
    arms = [x.strip() for x in a.arms.split(",") if x.strip()]
    for arm in arms:
        parse_arm(arm)
    infos = mmengine.load(os.path.join(data, "nuscenes_infos_val.pkl"))["data_list"]
    cams = list(infos[0]["images"].keys())
    nusc = NuScenes(version="v1.0-trainval", dataroot=data, verbose=False)
    t0, samples, missing = time.time(), [], dict((arm, 0) for arm in arms)
    for i, info in enumerate(infos):
        sample = nusc.get("sample", info["token"])
        kf = Ref(nusc, sample["data"]["LIDAR_TOP"])
        rec = dict(token=info["token"], scene_token=sample["scene_token"], timestamp=kf.timestamp,
                   lidar2global=kf.lidar2global.tolist(), arms={})
        for arm in arms:
            ov = variant(nc, nusc, sample, arm, cams)
            if ov is None:
                missing[arm] += 1
            else:
                rec["arms"][arm] = ov
        samples.append(rec)
        if (i + 1) % 500 == 0:
            print("{} / {} keyframes, {:.0f} s".format(i + 1, len(infos), time.time() - t0), flush=True)
    ages = {}
    for arm in arms:
        ac = [s["arms"][arm]["age_cam"] for s in samples if arm in s["arms"]]
        al = [s["arms"][arm]["age_lidar"] for s in samples if arm in s["arms"]]
        ages[arm] = dict(n=len(ac), missing=missing[arm], age_cam_ms=1e3 * float(np.median(ac)) if ac else None,
                         age_lidar_ms=1e3 * float(np.median(al)) if al else None)
    meta = dict(schema="p11.c1_variants.v1", created=time.strftime("%Y-%m-%d %H:%M:%S"), arms=arms, cams=cams,
                n_sweeps=N_SWEEPS, n_samples=len(samples), ages=ages, data=data)
    part = out + ".part.{}".format(os.getpid())
    with open(part, "wb") as f:
        pickle.dump(dict(meta=meta, samples=samples), f, protocol=4)
    os.replace(part, out)
    for arm, v in ages.items():
        print("{:10s} keyframes {:5d}, without history {:4d}, median age camera {} ms, LiDAR {} ms".format(
            arm, v["n"], v["missing"], "n/a" if v["age_cam_ms"] is None else "{:.0f}".format(v["age_cam_ms"]),
            "n/a" if v["age_lidar_ms"] is None else "{:.0f}".format(v["age_lidar_ms"])))
    print("done: {}".format(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
