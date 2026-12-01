"""Stale-input variants of the nuScenes val keyframes for the UniTR probe (analysis C2, 2026-12-01).

The arms are those of hosts/bevfusion/make_variants.py (analysis C1), written in UniTR's (OpenPCDet's) data info: for
every keyframe of nuscenes_infos_10sweeps_val.pkl (nusc_val_infos.py) and every arm, the fields of the info that make
one sensor stale while the rest of the input stays as it was:
  sync          the keyframe as UniTR evaluates it (its own 9 sweeps and 6 cameras: no fields replaced)
  cam<k>        every camera image replaced by the same camera's k-th earlier frame (12 Hz); sensor2lidar from the
                poses (camera at its old time -> global -> keyframe LiDAR), so the static scene stays aligned and only
                moving objects are displaced
  lidar<k>      the reference LiDAR sweep replaced by the k-th earlier sweep (20 Hz) with its own 9 earlier sweeps;
                cameras at the keyframe with sensor2lidar against the old LiDAR. The model then predicts in the old
                LiDAR frame and T_old2kf brings the boxes to the keyframe LiDAR frame
  both<kc>_<kl> cameras kc and LiDAR kl steps earlier together
Camera records come from UniTR's nuscenes_utils.obtain_sensor2top with the reference LiDAR's poses passed as
fill_trainval_infos passes them; the sweeps follow the sweep loop of fill_trainval_infos for an arbitrary reference
sweep, its padding at the start of a scene included. Before anything is written, the records this builder makes for the
keyframe itself are compared with UniTR's own infos on the first CHECK keyframes (paths, sample-data tokens, time lags,
transforms and intrinsics within 1e-6); a difference stops the run. A keyframe without the needed history (start of a
scene) has no entry for that arm. Ages in seconds as in C1: the mean over cameras of (keyframe image time - used image
time), and keyframe LiDAR time - used LiDAR time.
Output: pickle {meta, samples: [{token, scene_token, timestamp, lidar2global, arms: {arm: fields}}]}.
Run with the UniTR environment:
  python make_variants_unitr.py --unitr <clone> --root <OpenPCDet data folder> --out <variants.pkl>
"""
import argparse
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ARMS = "sync,cam1,cam2,cam3,lidar2,lidar5,both3_5"
CAMS = ("CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_FRONT_LEFT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT")
MAX_SWEEPS = 10
INFOS = "nuscenes_infos_10sweeps_val.pkl"
CHECK = 40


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


class Ref:
    """A LiDAR sample_data as the reference frame of an info (the keyframe, or an earlier sweep)."""

    def __init__(self, nusc, lidar_sd):
        from nuscenes.utils.geometry_utils import transform_matrix
        from pyquaternion import Quaternion
        rec = nusc.get("sample_data", lidar_sd)
        cs = nusc.get("calibrated_sensor", rec["calibrated_sensor_token"])
        ep = nusc.get("ego_pose", rec["ego_pose_token"])
        self.token, self.rec = lidar_sd, rec
        self.time = 1e-6 * rec["timestamp"]
        self.ref_from_car = transform_matrix(cs["translation"], Quaternion(cs["rotation"]), inverse=True)
        self.car_from_global = transform_matrix(ep["translation"], Quaternion(ep["rotation"]), inverse=True)
        # as fill_trainval_infos hands them to obtain_sensor2top (l2e_t keeps its extra axis there)
        self.l2e_t = (cs["translation"],)
        self.l2e_r_mat = Quaternion(cs["rotation"]).rotation_matrix
        self.e2g_t = ep["translation"]
        self.e2g_r_mat = Quaternion(ep["rotation"]).rotation_matrix
        lidar2ego = transform_matrix(cs["translation"], Quaternion(cs["rotation"]), inverse=False)
        ego2global = transform_matrix(ep["translation"], Quaternion(ep["rotation"]), inverse=False)
        self.lidar2global = ego2global @ lidar2ego


def rel(nusc, sd_token, data_path):
    return str(Path(nusc.get_sample_data_path(sd_token)).relative_to(data_path))


def sweeps_of(nusc, ref, data_path):
    """The MAX_SWEEPS - 1 sweep records of fill_trainval_infos for reference ref (padding included)."""
    from functools import reduce
    from nuscenes.utils.geometry_utils import transform_matrix
    from pyquaternion import Quaternion
    curr = ref.rec
    sweeps = []
    while len(sweeps) < MAX_SWEEPS - 1:
        if curr["prev"] == "":
            if len(sweeps) == 0:
                sweeps.append({"lidar_path": rel(nusc, ref.token, data_path), "sample_data_token": curr["token"],
                               "transform_matrix": None, "time_lag": curr["timestamp"] * 0})
            else:
                sweeps.append(sweeps[-1])
        else:
            curr = nusc.get("sample_data", curr["prev"])
            pose = nusc.get("ego_pose", curr["ego_pose_token"])
            global_from_car = transform_matrix(pose["translation"], Quaternion(pose["rotation"]), inverse=False)
            cs = nusc.get("calibrated_sensor", curr["calibrated_sensor_token"])
            car_from_current = transform_matrix(cs["translation"], Quaternion(cs["rotation"]), inverse=False)
            tm = reduce(np.dot, [ref.ref_from_car, ref.car_from_global, global_from_car, car_from_current])
            sweeps.append({"lidar_path": rel(nusc, curr["token"], data_path), "sample_data_token": curr["token"],
                           "transform_matrix": tm, "global_from_car": global_from_car,
                           "car_from_current": car_from_current, "time_lag": ref.time - 1e-6 * curr["timestamp"]})
    return sweeps


def cams_of(nusc, nu, ref, cam_tokens, data_path):
    """The camera records of fill_trainval_infos for the given camera sample_data, against reference ref."""
    out = {}
    for cam in CAMS:
        tok = cam_tokens[cam]
        rec = nusc.get("sample_data", tok)
        cs = nusc.get("calibrated_sensor", rec["calibrated_sensor_token"])
        c = nu.obtain_sensor2top(nusc, tok, ref.l2e_t, ref.l2e_r_mat, ref.e2g_t, ref.e2g_r_mat, cam)
        c["data_path"] = str(Path(c["data_path"]).relative_to(data_path))
        c.update(camera_intrinsics=np.array(cs["camera_intrinsic"]))
        out[cam] = c
    return out


def same_records(mine, theirs, keys_close, keys_equal):
    """Problems where two records differ (numbers within 1e-6, the rest equal)."""
    bad = []
    for k in keys_equal:
        if mine.get(k) != theirs.get(k):
            bad.append("{}: {!r} vs {!r}".format(k, mine.get(k), theirs.get(k)))
    for k in keys_close:
        a, b = mine.get(k), theirs.get(k)
        if (a is None) != (b is None) or (a is not None and not np.allclose(np.asarray(a, float), np.asarray(b, float),
                                                                            rtol=0, atol=1e-6)):
            bad.append("{} differs".format(k))
    return bad


def check_against_infos(nusc, nu, infos, data_path, n):
    """The keyframe records of this builder against UniTR's own infos on the first n keyframes."""
    bad = []
    for info in infos[:n]:
        sample = nusc.get("sample", info["token"])
        kf = Ref(nusc, sample["data"]["LIDAR_TOP"])
        sw = sweeps_of(nusc, kf, data_path)
        for a, b in zip(sw, info["sweeps"]):
            bad += ["sweep " + x for x in same_records(a, b, ("transform_matrix", "time_lag"),
                                                        ("lidar_path", "sample_data_token"))]
        cams = cams_of(nusc, nu, kf, dict((c, sample["data"][c]) for c in CAMS), data_path)
        for cam in CAMS:
            bad += [cam + " " + x for x in same_records(
                cams[cam], info["cams"][cam], ("sensor2lidar_rotation", "sensor2lidar_translation",
                                               "camera_intrinsics"), ("data_path", "sample_data_token"))]
        if len(sw) != len(info["sweeps"]):
            bad.append("{} sweeps vs {}".format(len(sw), len(info["sweeps"])))
    return bad


def variant(nusc, nu, sample, arm, data_path):
    kc, kl = parse_arm(arm)
    kf_lidar = sample["data"]["LIDAR_TOP"]
    lidar_tok = back(nusc, kf_lidar, kl)
    if lidar_tok is None:
        return None
    cam_tokens = {}
    for cam in CAMS:
        t = back(nusc, sample["data"][cam], kc)
        if t is None:
            return None
        cam_tokens[cam] = t
    kf, ref = Ref(nusc, kf_lidar), Ref(nusc, lidar_tok)
    kf_cam_ts = np.mean([nusc.get("sample_data", sample["data"][c])["timestamp"] for c in CAMS]) / 1e6
    used_cam_ts = np.mean([nusc.get("sample_data", t)["timestamp"] for t in cam_tokens.values()]) / 1e6
    fields = dict(arm=arm, k_cam=kc, k_lidar=kl, age_cam=float(kf_cam_ts - used_cam_ts),
                  age_lidar=float(kf.time - ref.time))
    if kc or kl:
        fields["cams"] = cams_of(nusc, nu, ref, cam_tokens, data_path)
    if kl:
        fields.update(lidar_path=rel(nusc, lidar_tok, data_path), sweeps=sweeps_of(nusc, ref, data_path),
                      T_old2kf=(np.linalg.inv(kf.lidar2global) @ ref.lidar2global))
    return fields


def main(argv=None):
    ap = argparse.ArgumentParser(description="stale-input variants of the nuScenes val keyframes (UniTR probe)")
    ap.add_argument("--unitr", default="/root/autodl-tmp/paper11/third_party/UniTR")
    ap.add_argument("--root", default="/root/autodl-tmp/paper11/unitr/data")
    ap.add_argument("--arms", default=ARMS)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = os.path.abspath(a.out)
    if os.path.exists(out):
        print("kept: {} exists".format(out))
        return 0
    data_path = Path(a.root) / "v1.0-trainval"
    sys.path.insert(0, a.unitr)
    from nuscenes.nuscenes import NuScenes
    from pcdet.datasets.nuscenes import nuscenes_utils as nu
    arms = [x.strip() for x in a.arms.split(",") if x.strip()]
    for arm in arms:
        parse_arm(arm)
    with open(data_path / INFOS, "rb") as f:
        infos = pickle.load(f)
    nusc = NuScenes(version="v1.0-trainval", dataroot=str(data_path), verbose=False)
    bad = check_against_infos(nusc, nu, infos, data_path, CHECK)
    if bad:
        raise SystemExit("[!] the keyframe records differ from UniTR's infos ({} problems, first: {})".format(
            len(bad), bad[:3]))
    print("keyframe records equal UniTR's infos on the first {} keyframes".format(CHECK), flush=True)
    t0, samples, missing = time.time(), [], dict((arm, 0) for arm in arms)
    for i, info in enumerate(infos):
        sample = nusc.get("sample", info["token"])
        kf = Ref(nusc, sample["data"]["LIDAR_TOP"])
        rec = dict(token=info["token"], scene_token=sample["scene_token"], timestamp=kf.time,
                   lidar2global=kf.lidar2global, arms={})
        for arm in arms:
            fields = variant(nusc, nu, sample, arm, data_path)
            if fields is None:
                missing[arm] += 1
            else:
                rec["arms"][arm] = fields
        samples.append(rec)
        if (i + 1) % 500 == 0:
            print("{} / {} keyframes, {:.0f} s".format(i + 1, len(infos), time.time() - t0), flush=True)
    ages = {}
    for arm in arms:
        ac = [s["arms"][arm]["age_cam"] for s in samples if arm in s["arms"]]
        al = [s["arms"][arm]["age_lidar"] for s in samples if arm in s["arms"]]
        ages[arm] = dict(n=len(ac), missing=missing[arm], age_cam_ms=1e3 * float(np.median(ac)) if ac else None,
                         age_lidar_ms=1e3 * float(np.median(al)) if al else None)
    meta = dict(schema="p11.c2_variants.v1", created=time.strftime("%Y-%m-%d %H:%M:%S"), arms=arms, cams=list(CAMS),
                max_sweeps=MAX_SWEEPS, n_samples=len(samples), ages=ages, data=str(data_path), checked=CHECK)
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
