"""Reaction distance in a kinematic simulation driven by the measured errors (R1; plan E12; WP18). CPU and numpy only.

    python scripts/closed_loop.py --model <analysis out>/error_model_cafr_dsecdet_ft.json \
        --control-model <analysis out>/error_model_cafr_pku.json \
        --intrinsics <DSEC sequence>/calibration/cam_to_cam.yaml --out $P11_ROOT/results/closed_loop_<time> \
        [--seed 20261124] [--reps 200]
    python scripts/closed_loop.py --selftest

Scene (world ground plane in metres, SIM below; every value is copied into closed_loop.json and is registered before
Phase 4). A pinhole camera at the ego position, 1.3 m above the ground, pitch 0, looking along the ego heading, with
the intrinsics of the 640 x 480 DSEC event camera read from a DSEC cam_to_cam.yaml (--intrinsics; no value is
built in). Pedestrians are vertical 0.6 m x 1.75 m boxes standing on the ground.

  primary   the ego drives along the incoming street, turns left on a quarter circle (radius 8, 10 or 12 m) at 10, 15
            or 20 km/h and continues straight; a crosswalk lies 6 m after the turn; a pedestrian crosses it at 5 or
            8 km/h from either side and enters the ego corridor (half width 1.0 m) when the ego is 4, 6, 8 or 10 m
            before the crosswalk (144 scenarios);
  kerb      the same grid, but the pedestrian stops with its near edge on the kerb line 0.5 m outside the corridor
            and never enters it: any trigger is a false trigger;
  control   negative control: the ego drives straight at 20 to 60 km/h; a pedestrian at 5 or 8 km/h from either side
            is on a collision course with the bumper (2.0 m ahead of the camera, impact 0.45 m left or right of the
            centre line, 4.0 s after the start): its bearing hardly changes, so the image displacement since capture
            stays below about 0.07 sizes and the rule does not switch.

Detector model at every output time t (every 10 ms, uniform random phase per run; frames captured every 50 ms, 150 ms
secondary): the last frame was captured at t_f = floor(t / interval) interval. From the true boxes at t (camera and
pedestrian at t) and at t_f (both at t_f): image displacement dc = c(t) - c(t_f), size-relative displacement
rho = |dc| / s(t) with s = sqrt(w h), true log size change g = log(s(t) / s(t_f)). With the error model's inputs of
the bin of rho (p11.errmodel.model_from_sums):
  always frame  centre c(t) - lambda dc + sigma_frame s z_f e (e = dc / |dc|), width and height times
                exp(-lambda_s g);
  rule          with probability p_switch the events-only box: centre c(t) + sigma_withheld s z_w e, true size; else
                the always-frame box; its outputs are delivered added_ms later (median added compute time at batch 1).
z_f, z_w and the switch draws are shared by both detectors and by every error-model replicate (common random numbers).
Trigger: the first output whose box bottom edge, back-projected to the ground with the camera pose of its decision time
(5 points along the edge), lies within the corridor half width of the ego path ahead, on two consecutive outputs.
Reaction distance = ego speed x (trigger time - time the pedestrian truly enters the corridor, its near edge on the
corridor edge); a run without a trigger is censored at the end of its window and counted.

Statistic: mean over the primary grid and runs of (always-frame reaction distance - rule reaction distance), net of
compute time (the rule's delay is applied). Replicates: the full error model and one per deletion of a recording
(error model recomputed from the per-recording sums without it, the rule's switch counts of that deletion's refit);
p11.errmodel.sim_endpoint turns them into the jackknife interval and the four R1 conditions. Also reported: the
150 ms interval (full model), the negative-control differences gross and net of the delay per ego speed with the band
v x 10 ms and the scale channel's staleness cost (always frame minus always frame without the scale lag), the
kerb-stop false-trigger rates, and the reduction with the CAFR PKU-DAVIS-SOD error model (--control-model).

--selftest: pure lag tau (lambda = 1 and lambda_s = 1 in every bin, no noise, frames captured exactly tau before each
output) on a straight approach at constant speed v must give v tau of extra reaction distance against an exact
detector, to 1e-6 m after removing the output quantization; exits 0 or 1. It uses test intrinsics, never a registered
run.
"""
import argparse
import json
import math
import os
import re
import sys
import time

import numpy as np

CODE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, CODE)
from p11 import errmodel, guard, stats  # noqa: E402

SIM = {
    "camera": {"intrinsics": "from --intrinsics (DSEC cam_to_cam.yaml), --camera camRect0 by default",
               "height_m": 1.3, "pitch_rad": 0.0, "resolution": [640, 480]},
    "corridor_half_width_m": 1.0,
    "pedestrian": {"width_m": 0.6, "height_m": 1.75},
    "kerb_offset_m": 0.5,
    "frame_interval_s": 0.05,
    "frame_interval_secondary_s": 0.15,
    "output_period_s": 0.01,
    "output_phase": "uniform on [0, output period) per run; frames at integer multiples of the interval",
    "min_depth_m": 0.5,
    "edge_samples": 5,
    "primary": {"ego_speed_kmh": [10.0, 15.0, 20.0], "turn_radius_m": [8.0, 10.0, 12.0], "turn": "left, 90 degrees",
                "crosswalk_after_turn_m": 6.0, "ped_speed_kmh": [5.0, 8.0], "ped_direction": [1, -1],
                "entry_distance_m": [4.0, 6.0, 8.0, 10.0], "before_entry_s": 2.5, "after_entry_s": 3.0},
    "kerb": {"grid": "primary", "stop": "near edge on the kerb line, kerb_offset_m outside the corridor"},
    "control": {"ego_speed_kmh": [20.0, 30.0, 40.0, 50.0, 60.0], "ped_speed_kmh": [5.0, 8.0], "ped_direction": [1, -1],
                "impact_offset_m": [-0.45, 0.45], "bumper_ahead_m": 2.0, "impact_s": 4.0, "end_before_impact_s": 0.3,
                "band_s": 0.01},
}
TEST_CAMERA = {"fx": 560.0, "fy": 560.0, "cx": 320.0, "cy": 240.0, "width": 640, "height": 480,
               "source": "self-test values, not DSEC"}
_CODES = {"primary": 1, "kerb": 2, "control": 3, "selftest": 9}


def say(msg):
    print("[closed_loop] " + msg, flush=True)


# --------------------------------------------------------------------------------------------- camera
def read_intrinsics(path, camera="camRect0"):
    """fx, fy, cx, cy and the resolution of one camera of a DSEC cam_to_cam.yaml (intrinsics.<camera>.camera_matrix
    [fx, fy, cx, cy], resolution [w, h]); the 640 x 480 event camera is required."""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    cm, res = None, None
    try:
        import yaml
        data = yaml.safe_load(text)
        cam = ((data or {}).get("intrinsics") or {}).get(camera)
        if cam is not None:
            cm = [float(x) for x in cam["camera_matrix"]]
            res = [int(x) for x in cam.get("resolution", [])]
    except ImportError:
        data = None
    if cm is None:  # without PyYAML: the numbers after "<camera>:" ... "camera_matrix:"
        m = re.search(r"\n\s*{}:\s*\n(.*?)(?:\n\s{{0,2}}\S|\Z)".format(re.escape(camera)), text, re.S)
        block = m.group(1) if m else ""
        mm = re.search(r"camera_matrix:\s*\[?([^\]]*?)(?:\]|\n\s*[a-z_]+:)", block, re.S)
        nums = re.findall(r"[-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?", mm.group(1)) if mm else []
        if len(nums) >= 4:
            cm = [float(x) for x in nums[:4]]
        mr = re.search(r"resolution:\s*\[?([^\]]*?)(?:\]|\n\s*[a-z_]+:|\Z)", block, re.S)
        rn = re.findall(r"\d+", mr.group(1)) if mr else []
        res = [int(x) for x in rn[:2]] if len(rn) >= 2 else None
    if cm is None or len(cm) < 4:
        raise ValueError("{}: no intrinsics.{}.camera_matrix".format(path, camera))
    if res and list(res[:2]) != [640, 480]:
        raise ValueError("{}: camera {} has resolution {}, the simulation needs the 640 x 480 event camera".format(
            path, camera, res))
    return {"fx": cm[0], "fy": cm[1], "cx": cm[2], "cy": cm[3], "width": 640, "height": 480,
            "source": os.path.realpath(path), "camera": camera}


# --------------------------------------------------------------------------------------------- paths
class TurnPath:
    """Incoming street along +y up to (0, 0), a left quarter circle of radius R about (-R, 0), then straight along -x at
    y = R. Arc length s = 0 at the start of the turn (negative before it)."""

    def __init__(self, R):
        self.R = float(R)
        self.L = 0.5 * math.pi * self.R

    def pose(self, s):
        R, L = self.R, self.L
        s = np.asarray(s, dtype=np.float64)
        th = np.clip(s / R, 0.0, 0.5 * math.pi)
        before, after = s < 0, s > L
        x = np.where(before, 0.0, np.where(after, -R - (s - L), -R + R * np.cos(th)))
        y = np.where(before, s, np.where(after, R, R * np.sin(th)))
        hx = np.where(before, 0.0, np.where(after, -1.0, -np.sin(th)))
        hy = np.where(before, 1.0, np.where(after, 0.0, np.cos(th)))
        return x, y, hx, hy

    def dist(self, px, py, s_now):
        """Distance from points (px, py) to the part of the path ahead of arc length s_now (broadcast)."""
        R, L = self.R, self.L
        s_now = np.asarray(s_now, dtype=np.float64)
        yc = np.minimum(np.maximum(py, np.minimum(s_now, 0.0)), 0.0)
        d_in = np.where(s_now < 0, np.hypot(px, py - yc), np.inf)
        th0 = np.minimum(np.maximum(s_now / R, 0.0), 0.5 * math.pi)
        c0, s0 = np.cos(th0), np.sin(th0)
        qx, qy = px + R, py
        # the angle of q about the centre lies in [th0, pi/2]: right half-plane and not clockwise of th0
        inside = (qx >= 0) & (c0 * qy - s0 * qx >= 0)
        e0 = np.hypot(qx - R * c0, qy - R * s0)
        e1 = np.hypot(qx, qy - R)
        d_arc = np.where(inside, np.abs(np.hypot(qx, qy) - R), np.minimum(e0, e1))
        d_arc = np.where(s_now < L, d_arc, np.inf)
        sx = -R - np.maximum(s_now - L, 0.0)
        d_out = np.where(sx - px >= 0, np.abs(py - R), np.hypot(px - sx, py - R))
        return np.minimum(np.minimum(d_in, d_arc), d_out)


class StraightPath:
    """Straight along +y from the origin; arc length s = y."""

    def pose(self, s):
        s = np.asarray(s, dtype=np.float64)
        z = np.zeros_like(s)
        return z, s, z, z + 1.0

    def dist(self, px, py, s_now):
        s_now = np.asarray(s_now, dtype=np.float64)
        return np.where(py - s_now >= 0, np.abs(px), np.hypot(px, py - s_now))


# --------------------------------------------------------------------------------------------- scenarios
def _edge_m():
    return SIM["corridor_half_width_m"] + 0.5 * SIM["pedestrian"]["width_m"]


def turn_scenario(v_kmh, R, vp_kmh, direction, entry_m, kerb=False):
    """Primary (kerb False) or kerb-stop scenario of the turning grid."""
    P = SIM["primary"]
    v, vp, d = v_kmh / 3.6, vp_kmh / 3.6, float(direction)
    path = TurnPath(R)
    after = P["crosswalk_after_turn_m"]
    s_cross = path.L + after
    x_c = -R - after
    t_enter = (s_cross - entry_m) / v
    edge = _edge_m()
    kerb_off = SIM["kerb_offset_m"]
    t_stop = t_enter - kerb_off / vp

    def ped(t):
        t = np.asarray(t, dtype=np.float64)
        if kerb:
            y = R + d * (-(edge + kerb_off) + vp * np.minimum(t - t_stop, 0.0))
        else:
            y = R + d * (-edge + vp * (t - t_enter))
        return np.full_like(t, x_c), y

    return {"kind": "kerb" if kerb else "turn", "path": path, "v": v, "ped": ped, "t_enter": t_enter,
            "t0": t_enter - P["before_entry_s"], "t1": t_enter + P["after_entry_s"],
            "params": {"ego_speed_kmh": v_kmh, "radius_m": R, "ped_speed_kmh": vp_kmh, "direction": int(direction),
                       "entry_distance_m": entry_m}}


def control_scenario(v_kmh, vp_kmh, direction, impact_m):
    """Negative control: straight ego, pedestrian on a collision course with the bumper."""
    C = SIM["control"]
    v, vp, d = v_kmh / 3.6, vp_kmh / 3.6, float(direction)
    T = C["impact_s"]
    Y = v * T + C["bumper_ahead_m"]

    def ped(t):
        t = np.asarray(t, dtype=np.float64)
        return impact_m + d * vp * (t - T), np.full_like(t, Y)

    t_enter = T - (_edge_m() + d * impact_m) / vp
    return {"kind": "control", "path": StraightPath(), "v": v, "ped": ped, "t_enter": t_enter, "t0": 0.0,
            "t1": T - C["end_before_impact_s"],
            "params": {"ego_speed_kmh": v_kmh, "ped_speed_kmh": vp_kmh, "direction": int(direction),
                       "impact_offset_m": impact_m}}


def straight_crossing(v, vp, direction, t_enter, before=2.0, after=2.0, ahead_m=15.0):
    """Self-test scene: straight ego at v m/s, a pedestrian crossing far ahead (not a collision course)."""
    d = float(direction)
    Y = v * (t_enter + after) + ahead_m
    edge = _edge_m()

    def ped(t):
        t = np.asarray(t, dtype=np.float64)
        return d * (-edge + vp * (t - t_enter)), np.full_like(t, Y)

    return {"kind": "selftest", "path": StraightPath(), "v": v, "ped": ped, "t_enter": t_enter,
            "t0": t_enter - before, "t1": t_enter + after, "params": {"v": v, "vp": vp, "direction": int(direction)}}


def primary_grid(kerb=False):
    P = SIM["primary"]
    return [turn_scenario(v, R, vp, d, e, kerb=kerb) for v in P["ego_speed_kmh"] for R in P["turn_radius_m"]
            for vp in P["ped_speed_kmh"] for d in P["ped_direction"] for e in P["entry_distance_m"]]


def control_grid():
    C = SIM["control"]
    return [control_scenario(v, vp, d, x) for v in C["ego_speed_kmh"] for vp in C["ped_speed_kmh"]
            for d in C["ped_direction"] for x in C["impact_offset_m"]]


# --------------------------------------------------------------------------------------------- geometry
def project(scn, cam, t_cam, t_ped):
    """True image box (centre u, v; width w; height h) of the pedestrian at t_ped seen by the camera at t_cam."""
    x, y, hx, hy = scn["path"].pose(scn["v"] * np.asarray(t_cam, dtype=np.float64))
    px, py = scn["ped"](t_ped)
    rx, ry = px - x, py - y
    Z = rx * hx + ry * hy
    X = rx * hy - ry * hx
    ch, ph, pw = SIM["camera"]["height_m"], SIM["pedestrian"]["height_m"], SIM["pedestrian"]["width_m"]
    ok = Z > SIM["min_depth_m"]
    with np.errstate(all="ignore"):
        Zs = np.where(ok, Z, np.nan)
        u = cam["cx"] + cam["fx"] * X / Zs
        v = cam["cy"] + cam["fy"] * (ch - 0.5 * ph) / Zs
        w = cam["fx"] * pw / Zs
        h = cam["fy"] * ph / Zs
        vis = ok & (u >= 0) & (u <= cam["width"]) & (v + 0.5 * h <= cam["height"])
    return {"u": u, "v": v, "w": w, "h": h, "Z": Zs, "vis": vis}


def geometry(scn, cam, interval, reps, rng, frame_time=None):
    """True quantities at every output of every run (reps x K) and the shared random draws. frame_time(t) gives the
    capture time of the frame used at t (default: the last multiple of the interval)."""
    dt = SIM["output_period_s"]
    K = int(round((scn["t1"] - scn["t0"]) / dt))
    phase = rng.uniform(0.0, dt, reps)
    t = scn["t0"] + phase[:, None] + dt * np.arange(K, dtype=np.float64)[None, :]
    tf = frame_time(t) if frame_time is not None else np.floor(t / interval) * interval
    now = project(scn, cam, t, t)
    old = project(scn, cam, tf, tf)
    with np.errstate(all="ignore"):
        du, dv = now["u"] - old["u"], now["v"] - old["v"]
        s = np.sqrt(now["w"] * now["h"])
        s_f = np.sqrt(old["w"] * old["h"])
        disp = np.hypot(du, dv)
        rho = disp / s
        g = np.log(s / s_f)
        moving = disp > 1e-12
        ex = np.where(moving, du / np.where(moving, disp, 1.0), 1.0)
        ey = np.where(moving, dv / np.where(moving, disp, 1.0), 0.0)
    valid = now["vis"] & np.isfinite(old["Z"]) & np.isfinite(rho)
    x, y, hx, hy = scn["path"].pose(scn["v"] * t)
    return {"t": t, "tf": tf, "u": now["u"], "v": now["v"], "w": now["w"], "h": now["h"], "s": s, "du": du, "dv": dv,
            "ex": ex, "ey": ey, "rho": rho, "g": g, "valid": valid, "cam_x": x, "cam_y": y, "hx": hx, "hy": hy,
            "s_arc": scn["v"] * t, "z_f": rng.standard_normal(t.shape), "z_w": rng.standard_normal(t.shape),
            "u_sw": rng.random(t.shape), "phase": phase}


def bins_of(geo, mdl):
    b = errmodel.bin_index(geo["rho"], mdl["edges_full"])
    return np.where(geo["valid"] & (b >= 0), b, 0)


def frame_box(geo, mdl, bins, scale=True):
    lam = mdl["lambda"][bins]
    ls = mdl["lambda_s"][bins] if scale else 0.0
    n = mdl["sigma_frame"][bins] * geo["s"] * geo["z_f"]
    u = geo["u"] - lam * geo["du"] + n * geo["ex"]
    v = geo["v"] - lam * geo["dv"] + n * geo["ey"]
    f = np.exp(-ls * geo["g"])
    return u, v, geo["w"] * f, geo["h"] * f


def rule_box(geo, mdl, bins, fb):
    sw = geo["u_sw"] < mdl["p_switch"][bins]
    n = mdl["sigma_withheld"][bins] * geo["s"] * geo["z_w"]
    u = np.where(sw, geo["u"] + n * geo["ex"], fb[0])
    v = np.where(sw, geo["v"] + n * geo["ey"], fb[1])
    return (u, v, np.where(sw, geo["w"], fb[2]), np.where(sw, geo["h"], fb[3])), sw


def in_corridor(geo, box, scn, cam):
    """Whether the back-projected bottom edge of each output box lies within the corridor half width of the ego path
    ahead (any of SIM["edge_samples"] points along the edge)."""
    u, v, w, h = box
    with np.errstate(all="ignore"):
        den = v + 0.5 * h - cam["cy"]
        ok = geo["valid"] & np.isfinite(den) & (den > 1e-9)
        Z = cam["fy"] * SIM["camera"]["height_m"] / np.where(ok, den, 1.0)
        frac = np.linspace(0.0, 1.0, int(SIM["edge_samples"]))
        X = ((u - 0.5 * w - cam["cx"])[..., None] + w[..., None] * frac) * Z[..., None] / cam["fx"]
        hx, hy = geo["hx"][..., None], geo["hy"][..., None]
        px = geo["cam_x"][..., None] + Z[..., None] * hx + X * hy
        py = geo["cam_y"][..., None] + Z[..., None] * hy - X * hx
        d = scn["path"].dist(px, py, geo["s_arc"][..., None])
        hit = (d <= SIM["corridor_half_width_m"]).any(-1)
    return ok & hit


def trigger_times(inside, t):
    """Decision time of the first output that is in the corridor together with the previous output (nan: none)."""
    both = inside[:, 1:] & inside[:, :-1]
    hit = both.any(1)
    j = np.argmax(both, 1) + 1
    return np.where(hit, t[np.arange(t.shape[0]), j], np.nan)


def reaction(trig, scn, delay=0.0):
    """(reaction distance per run, missed): ego speed x (delivery time - true entry time); a run without a trigger is
    censored at the end of its window."""
    miss = ~np.isfinite(trig)
    t_eff = np.where(miss, scn["t1"], trig + float(delay))
    return scn["v"] * (t_eff - scn["t_enter"]), miss


# --------------------------------------------------------------------------------------------- grids
def _rng(seed, kind, interval, i):
    return np.random.default_rng([int(seed), _CODES[kind], int(round(interval * 1000)), int(i)])


def run_primary(scns, cam, interval, reps, seed, models, delay_s, kind="primary"):
    """Mean reduction (always frame minus rule, rule delayed by delay_s) per model over every scenario and run."""
    M = len(models)
    tot = np.zeros(M)
    miss_f = np.zeros(M, dtype=np.int64)
    miss_r = np.zeros(M, dtype=np.int64)
    per = []
    n = 0
    for i, scn in enumerate(scns):
        geo = geometry(scn, cam, interval, reps, _rng(seed, kind, interval, i))
        row = []
        for m, mdl in enumerate(models):
            b = bins_of(geo, mdl)
            fb = frame_box(geo, mdl, b)
            rb, _ = rule_box(geo, mdl, b, fb)
            rd_f, mf = reaction(trigger_times(in_corridor(geo, fb, scn, cam), geo["t"]), scn)
            rd_r, mr = reaction(trigger_times(in_corridor(geo, rb, scn, cam), geo["t"]), scn, delay_s)
            red = rd_f - rd_r
            tot[m] += float(red.sum())
            miss_f[m] += int(mf.sum())
            miss_r[m] += int(mr.sum())
            if m == 0:
                row = {"params": scn["params"], "reduction_m": float(red.mean()), "rd_frame_m": float(rd_f.mean()),
                       "rd_rule_m": float(rd_r.mean()), "misses_frame": int(mf.sum()), "misses_rule": int(mr.sum()),
                       "max_rho": float(np.nanmax(np.where(geo["valid"], geo["rho"], np.nan)))
                       if geo["valid"].any() else None}
        per.append(row)
        n += reps
    return {"mean": tot / max(n, 1), "n_runs": int(n), "misses_frame": miss_f, "misses_rule": miss_r,
            "per_scenario": per}


def run_control(scns, cam, interval, reps, seed, mdl, delay_s):
    """Negative control per ego speed: always frame minus rule gross (no delay) and net (rule delayed), and the scale
    channel's staleness cost (always frame minus always frame without the scale lag)."""
    acc = {}
    for i, scn in enumerate(scns):
        geo = geometry(scn, cam, interval, reps, _rng(seed, "control", interval, i))
        b = bins_of(geo, mdl)
        fb = frame_box(geo, mdl, b)
        f0 = frame_box(geo, mdl, b, scale=False)
        rb, sw = rule_box(geo, mdl, b, fb)
        tf = trigger_times(in_corridor(geo, fb, scn, cam), geo["t"])
        t0 = trigger_times(in_corridor(geo, f0, scn, cam), geo["t"])
        tr = trigger_times(in_corridor(geo, rb, scn, cam), geo["t"])
        rd_f, mf = reaction(tf, scn)
        rd_0, _ = reaction(t0, scn)
        rd_g, mg = reaction(tr, scn)
        rd_n, _ = reaction(tr, scn, delay_s)
        key = "{:g}".format(scn["params"]["ego_speed_kmh"])
        a = acc.setdefault(key, {"gross": 0.0, "net": 0.0, "scale": 0.0, "n": 0, "switched": 0, "outputs": 0,
                                 "max_rho": 0.0, "misses_frame": 0, "misses_rule": 0, "speed_mps": scn["v"]})
        a["gross"] += float((rd_f - rd_g).sum())
        a["net"] += float((rd_f - rd_n).sum())
        a["scale"] += float((rd_f - rd_0).sum())
        a["n"] += reps
        a["switched"] += int((sw & geo["valid"]).sum())
        a["outputs"] += int(geo["valid"].sum())
        if geo["valid"].any():
            a["max_rho"] = max(a["max_rho"], float(np.nanmax(np.where(geo["valid"], geo["rho"], np.nan))))
        a["misses_frame"] += int(mf.sum())
        a["misses_rule"] += int(mg.sum())
    out = {}
    for key, a in acc.items():
        out[key] = {"speed_mps": a["speed_mps"], "diff_gross_m": a["gross"] / a["n"], "diff_net_m": a["net"] / a["n"],
                    "scale_cost_m": a["scale"] / a["n"], "band_m": a["speed_mps"] * SIM["control"]["band_s"],
                    "n_runs": a["n"], "switched_share": a["switched"] / max(a["outputs"], 1),
                    "max_rho": a["max_rho"], "misses_frame": a["misses_frame"], "misses_rule": a["misses_rule"]}
    return out


def run_kerb(scns, cam, interval, reps, seed, mdl, delay_s):
    """False-trigger rates of always frame and of the rule for pedestrians stopping at the kerb (a run counts when it
    triggers at all; the rule's delay moves its trigger but does not change whether one occurs, so delay_s is kept
    only for a uniform call)."""
    nf = nr = n = 0
    for i, scn in enumerate(scns):
        geo = geometry(scn, cam, interval, reps, _rng(seed, "kerb", interval, i))
        b = bins_of(geo, mdl)
        fb = frame_box(geo, mdl, b)
        rb, _ = rule_box(geo, mdl, b, fb)
        nf += int(np.isfinite(trigger_times(in_corridor(geo, fb, scn, cam), geo["t"])).sum())
        nr += int(np.isfinite(trigger_times(in_corridor(geo, rb, scn, cam), geo["t"])).sum())
        n += reps
    return {"false_trigger_rate_frame": nf / max(n, 1), "false_trigger_rate_rule": nr / max(n, 1),
            "false_triggers_frame": nf, "false_triggers_rule": nr, "n_runs": n}


# --------------------------------------------------------------------------------------------- self-test
def constant_model(lam=0.0, lam_s=0.0, sigma_frame=0.0, sigma_withheld=0.0, p_switch=0.0, edges=(0.0, 0.10)):
    """A model with the same inputs in every bin (bins: edges plus an open last bin), or per-bin lists."""
    nb = len(edges)

    def arr(x):
        a = np.asarray(x, dtype=np.float64).reshape(-1)
        return np.full(nb, float(a[0])) if a.size == 1 else a

    return {"edges_full": np.asarray(list(edges) + [np.inf], dtype=np.float64), "lambda": arr(lam),
            "lambda_s": arr(lam_s), "sigma_frame": arr(sigma_frame), "sigma_withheld": arr(sigma_withheld),
            "p_switch": arr(p_switch)}


def pure_lag_check(v, tau, direction=1, reps=12, seed=7, vp=1.5):
    """(worst |extra reaction distance - v tau - quantization|, n runs): frames captured tau before each output with
    lambda = lambda_s = 1 against an exact detector, same output phases."""
    cam = TEST_CAMERA
    scn = straight_crossing(v, vp, direction, t_enter=2.0)
    exact = constant_model(0.0, 0.0)
    lag = constant_model(1.0, 1.0)
    ga = geometry(scn, cam, 0.05, reps, np.random.default_rng([seed, 1]), frame_time=lambda t: t)
    gb = geometry(scn, cam, 0.05, reps, np.random.default_rng([seed, 1]), frame_time=lambda t: t - tau)
    ta = trigger_times(in_corridor(ga, frame_box(ga, exact, bins_of(ga, exact)), scn, cam), ga["t"])
    tb = trigger_times(in_corridor(gb, frame_box(gb, lag, bins_of(gb, lag)), scn, cam), gb["t"])
    if not (np.isfinite(ta).all() and np.isfinite(tb).all()):
        return float("inf"), reps
    rd_a, _ = reaction(ta, scn)
    rd_b, _ = reaction(tb, scn)
    worst = 0.0
    for r in range(reps):
        row = ga["t"][r]
        qa = row[np.searchsorted(row, scn["t_enter"], side="left")]
        qb = row[np.searchsorted(row, scn["t_enter"] + tau, side="left")]
        quant = (qb - (scn["t_enter"] + tau)) - (qa - scn["t_enter"])
        worst = max(worst, abs((rd_b[r] - rd_a[r]) - v * tau - v * quant))
    return worst, reps


def selftest(verbose=True):
    """Pure lag tau gives exactly v tau of extra reaction distance (to 1e-6 m after removing the output quantization).
    Returns 0 or 1."""
    worst, n = 0.0, 0
    for v in (8.0, 13.9):
        for tau in (0.01, 0.03, 0.05, 0.035, 0.12, 0.147):
            for d in (1, -1):
                w, k = pure_lag_check(v, tau, d)
                worst, n = max(worst, w), n + k
    ok = worst < 1e-6
    if verbose:
        print("{} pure lag: extra reaction distance - v tau, worst {:.3g} m over {} runs (12 lags and speeds)".format(
            "PASS" if ok else "FAIL", worst, n))
    return 0 if ok else 1


# --------------------------------------------------------------------------------------------- main
def _jsonable(o):
    return errmodel._jsonable(o)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Reaction distance in a kinematic simulation (R1), CPU only.")
    ap.add_argument("--model", help="error_model_<gate C cell>.json of an analysis")
    ap.add_argument("--control-model", default="", help="error_model_cafr_pku.json (sign check of R1)")
    ap.add_argument("--intrinsics", default="", help="DSEC cam_to_cam.yaml with the 640 x 480 event camera")
    ap.add_argument("--camera", default="camRect0", help="camera key in the yaml (camRect0: rectified event camera)")
    ap.add_argument("--out", help="output folder (closed_loop.json, written through the guard)")
    ap.add_argument("--seed", type=int, default=20261124)
    ap.add_argument("--reps", type=int, default=200, help="runs (random output phases) per scenario")
    ap.add_argument("--selftest", action="store_true", help="pure-lag self-test only; exits 0 or 1")
    a = ap.parse_args(argv)
    if not a.selftest and not (a.model and a.out and a.intrinsics):
        ap.error("--model, --intrinsics and --out are required (or --selftest)")
    if a.reps < 2:
        ap.error("--reps >= 2")
    return a


def main(argv=None):
    a = parse_args(argv)
    if a.selftest:
        return selftest()
    t_start = time.time()
    try:
        em = errmodel.load(a.model)
        cam = read_intrinsics(a.intrinsics, a.camera)
    except (OSError, ValueError, KeyError) as e:
        say("[!] {}".format(e))
        return 1
    added = em.get("added_ms") or {}
    if added.get("median") is None:
        say("[!] {} has no added compute time (scripts/latency_bench.py, then analyse again with --latency)".format(
            a.model))
        return 1
    try:
        out_dir = guard.makedirs(a.out)
        out_path = guard.check_write(os.path.join(out_dir, "closed_loop.json"))
    except guard.GuardError as e:
        say("[!] {}".format(e))
        return 1
    delay = float(added["median"]) / 1000.0
    say("SIM " + json.dumps(SIM, sort_keys=True))
    say("camera {} fx {:.2f} fy {:.2f} cx {:.2f} cy {:.2f}; added compute {:.1f} ms; {} recordings".format(
        cam["camera"], cam["fx"], cam["fy"], cam["cx"], cam["cy"], added["median"], len(em["recs"])))
    full = errmodel.model_from_sums(em)
    dels = errmodel.deletion_models(em)
    recs = list(em["recs"])
    models = [full] + [dels[r] for r in recs]
    grid = primary_grid()
    fi, fi2 = SIM["frame_interval_s"], SIM["frame_interval_secondary_s"]
    prim = run_primary(grid, cam, fi, a.reps, a.seed, models, delay)
    est, loo = float(prim["mean"][0]), [float(x) for x in prim["mean"][1:]]
    jk = stats.jackknife_values(est, np.asarray(loo), level=0.95)
    say("primary ({} runs): reduction {:.3f} m, 95% interval [{:.3f}, {:.3f}]".format(
        prim["n_runs"], est, jk.get("lo", float("nan")), jk.get("hi", float("nan"))))
    sec = run_primary(grid, cam, fi2, a.reps, a.seed, [full], delay)
    ctrl = run_control(control_grid(), cam, fi, a.reps, a.seed, full, delay)
    kerb = run_kerb(primary_grid(kerb=True), cam, fi, a.reps, a.seed, full, delay)
    sign = None
    if a.control_model:
        try:
            emc = errmodel.load(a.control_model)
            mc = errmodel.model_from_sums(emc)
            dc = float((emc.get("added_ms") or {}).get("median") or added["median"]) / 1000.0
            pc = run_primary(grid, cam, fi, a.reps, a.seed, [mc], dc)
            sign = {"est": float(pc["mean"][0]), "model_file": os.path.realpath(a.control_model),
                    "model_name": emc.get("name"), "digest": emc.get("digest"), "added_ms": dc * 1000.0,
                    "per_scenario": pc["per_scenario"]}
        except (OSError, ValueError, KeyError) as e:
            say("[!] control model: {}".format(e))
    conds = {"lower_limit_above_0": bool(jk.get("status") == "ok" and jk["lo"] > 0),
             "kerb_false_triggers_not_above_frame": bool(kerb["false_trigger_rate_rule"]
                                                         <= kerb["false_trigger_rate_frame"]),
             "negative_control_within_band": bool(ctrl) and all(abs(x["diff_gross_m"]) <= x["band_m"]
                                                                for x in ctrl.values()),
             "same_sign_with_cafr_pku": bool(sign is not None and est != 0 and np.sign(sign["est"]) == np.sign(est))}
    res = {"schema": "p11.closed_loop.v1", "SIM": SIM, "camera": cam, "seed": a.seed, "reps": a.reps,
           "model": {"file": os.path.realpath(a.model), "cell": em.get("cell"), "name": em.get("name"),
                     "digest": em.get("digest"), "added_ms": added, "recs": recs,
                     "inputs": {k: full[k] for k in errmodel.MODEL_KEYS}, "edges": em.get("edges"),
                     "filled_bins": full.get("filled")},
           "primary": {"interval_s": fi, "est": est, "theta_loo": loo, "recs": recs, "jackknife": jk,
                       "n_runs": prim["n_runs"], "misses_frame": int(prim["misses_frame"][0]),
                       "misses_rule": int(prim["misses_rule"][0]), "per_scenario": prim["per_scenario"]},
           "secondary": {"interval_s": fi2, "est": float(sec["mean"][0]), "n_runs": sec["n_runs"],
                         "misses_frame": int(sec["misses_frame"][0]), "misses_rule": int(sec["misses_rule"][0])},
           "control": {"interval_s": fi, "by_speed": ctrl,
                       "note": "difference = always frame minus rule; the band is v x 10 ms; gross leaves out the "
                               "rule's compute delay, net includes it; scale_cost_m is the scale channel's staleness "
                               "cost (always frame minus always frame without the scale lag), not a gain of the rule"},
           "kerb": kerb, "sign_check": sign, "conditions": conds,
           "seconds": round(time.time() - t_start, 1), "created": time.strftime("%Y-%m-%d %H:%M:%S"),
           "argv": sys.argv}
    guard.atomic_write_text(out_path, json.dumps(_jsonable(res), indent=1))
    say("conditions {} -> {}".format(conds, out_path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
