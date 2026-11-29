"""Phase 0: the registered values that follow from labels, raw events and synchronous-arm rows (preregistration
section 5, P0-1 to P0-14; contract 7.1). No lag, shift, withheld or control outcome is read.

python scripts/phase0_counts.py --counts $P11_ROOT/phase0/counts --sync $P11_ROOT/phase0/sync \
    --density $P11_ROOT/phase0/density --out $P11_ROOT/results/phase0_<time> [--B 500]

Inputs
  counts/<cell>/*.npz   count-only shards (probe --count-only): labels, lab_decision, the plan and its log
  sync/<cell>/*.npz     sync-only shards (probe --arms sync --dets); a shard with any other arm, in either folder,
                        stops the script
  density/<cell>/       scripts/event_density.py output of a count cell (the newest summary*.json is read)
Datasets (strata keys) and their count cells: pku era_pku_s0, dsec era_dsec_hr, dsec_det640 cafr_dsecdet_ft, dsec_tomy
cafr_dsec, dsec_dagr dagr_dsec; another count cell of the same dataset stands in when the named one is absent (noted).

Proposals (phase0.json, block registration_proposals, the keys of contract 7.1, to be copied into config/analysis.yaml
and the OSF text before any frame-intervention output is read):
  strata.<ds>              P0-1 fast_rho_per_interval: upper quartile of rho over one interval among objects with rho
                           >= min_rho at k = 1, rounded to 0.05, at least min_rho; P0-2 small_size_px: lower quartile
                           of sqrt(w h) of the evaluated objects, rounded to 2 px; dsec_det640 and dsec_tomy take the
                           dsec value doubled (their own lower quartile is reported beside it)
  lambda_bin_edges.<ds>    P0-3 quintiles of total rho over the lag among moving objects (rho >= min_rho), lags pooled,
                           rounded to 0.01; size_terciles.<ds> and rho_hat.size_bin_edges.<ds>: terciles of s over the
                           same rows
  pe6_bin_edges.<ds>       P0-4 deciles plus the 95th and 99th percentiles of the same rows, rounded to 0.01;
                           pe6_coverage_ok.<ds> (P0-7): every bin of [min_rho] + edges below the 99th percentile holds
                           >= 200 objects from >= 10 recordings (objects are object-lag rows, lags pooled)
  h4_bins.<ds>             P0-5 lower bounds 0.1, 0.25, 0.5, 0.75, 1.0, 1.5 (last bin open); scanning from the top bin
                           down, a bin with < 200 objects or < 5 recordings merges with the next lower bin and the
                           lowest bin with the next higher one, until every bin qualifies or one bin remains; B = bins
  h3_bins.<ds>, h3_demoted P0-6 (below)
  sigma_j.<ds>             P0-9 1.4826 x the median absolute third difference of track centres / sqrt(20), every
                           recording; static objects as the cross-check
  kappa_factor.<ds>        P0-10 jitter.kappa_factor over the kappa rows (moving objects that get a shift row: box at
                           least min_box_px, |d| >= min_disp_px and the translated box inside the border), per lag and
                           pooled (pooled over k >= 2 when k = 1 is excluded); k1_excluded.<ds>: factor at k = 1 < 0.95
  kappa_factor_cell.<cell> P0-10 names f per cell: the factor of the cell's own count cell, for every cell of cells.yaml
                           whose count cell is not the one behind kappa_factor.<ds>
  sparse_events_q25.<ds>   P0-8 q25 of the event-density summary of the dataset's count cell
  gate_a                   P0-12 gate A power rule (below); power_table: the E17 rows (below), for the record
Variant caps (P0-11, block variant_caps): every cell of cells.yaml whose count cell has shards is replayed through
p11.plan.build_variants on the count shards' labels, with the cell's arms, ks and control_ks (quant_px of its ERA
recipe) and no cap; the proposed --max-variants is the largest number of base plus shift variants at one decision
time, and the control variants that this cap drops are counted per arm and lag (flat keys dropped_<arm>_k<k>).

Synchronous noise (sync replicates): per sync row with a k = 1 displacement, E = predicted centre minus the label at t
and u the k = 1 direction. Paired proxy: within a track, (E(t) - E(t - 1)) . u(t) at adjacent decision times (the
noise of the paired lag-minus-sync shift) and ce(t) - ce(t - 1) (identity); worst case: sqrt(2) times the centred
along-track error (and cross-entropy). Power rows (recording jackknife, t quantiles on R - 1 degrees of freedom):
  PE1 latency          fast stratum, k = 1: P(lower 95% limit >= 10 ms) at a true 15 ms (12 and 20 ms as sensitivity)
  PE1 identity         P(upper 95% limit <= 0.05 nats) at a true 0
  PE7 spread ratio     P(upper 95% limit of the ratio <= 1.10) at a true 1; SE of 0.5 log(V1 / V2) with V1 and V2 the
                       pooled within-bin variances of par_sync_lfo on even and odd decision times
  PE3 precision        the projected SE of P0-6 against h3_se_max
  gate B proxy         P(estimate >= 1.0 and lower 97.5% limit > 0) at a true 2.0 points, SE = sqrt(2) x the
                       fast-stratum AP75 SE of p11.apeval.stratum_ap75_se, in points
  PE2 proxy            SE of the mean identity value at k = 1 (paired CE noise, moving objects) and the smallest true
                       value detected with power 0.8 at one-sided 0.025 / 3
P0-6: bins over [min_rho] + lambda_bin_edges + [inf]; a bin is eligible with >= 50 objects at each of two or more lags
(k = 1 left out when excluded) and compares its longest and shortest eligible lags with weight 1 / (1/n_short +
1/n_long). The projected SE of each pooled log ratio (lambda and C_nat / s^2) comes from pseudo-lag offsets
-lambda_a d + e (lambda_a = power.lambda_assumed, e drawn from the paired noise of the dataset's sync cells, the
synchronous offset from their along-track errors): recording jackknife, mean over 20 draws, the largest over the
sync cells and both ratios. While it exceeds h3_se_max, the eligible bin with the largest projected SE merges with its
neighbour towards the middle bin (the middle bin with its smaller neighbour); when no merge state reaches h3_se_max,
h3_demoted is true and the state with the smallest projected SE is registered.
P0-12 on the gate A cell (analysis.yaml cells.<cell>.gate_a): version power = latency power at 15 ms x identity power;
fast + latency, then fast_or_small + latency, then fast_or_small + lambda_interval (lambda-hat times the frame interval,
from the same noise); the first version with power >= 0.8 is proposed, else the one with the highest power; passable
is false below 0.5.
E15 and P0-13: objects without a displacement at k = 1 by reason (no track, no current centre, no earlier centre), their
share, the median rho and the share of objects below each candidate threshold, objects without a displacement
counted above.
"""
import argparse
import array
import glob
import json
import math
import os
import sys
import time

import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from p11 import analysis as A, apeval, guard, jitter, plan as P, schema, stats  # noqa: E402

TOL_US = 2_000
EPS = 1e-9
NAN = float("nan")
DATASET_COUNT_CELL = {"pku": "era_pku_s0", "dsec": "era_dsec_hr", "dsec_det640": "cafr_dsecdet_ft",
                      "dsec_tomy": "cafr_dsec", "dsec_dagr": "dagr_dsec"}
DOUBLED = {"dsec_det640": "dsec", "dsec_tomy": "dsec"}   # 640 x 480 label grids: the dsec size doubled (P0-2)
H4_START = (0.1, 0.25, 0.5, 0.75, 1.0, 1.5)
RECIPE_IMAGE_SCALE = {"sod_era": 2, "era_flex_hr": 2, "era_flex": 1, "era_flex_no_ctaa": 1}  # ERA-Flex config/recipe
SHARE_GRID = tuple(round(0.05 * i, 2) for i in range(1, 41))
N_MC = 20
GATE_A_VERSIONS = (("fast", "latency"), ("fast_or_small", "latency"), ("fast_or_small", "lambda_interval"))
FAIL_TEXT = "gate A is registered as failed: the line stops before Phase 1, no Analysis route"
BASE_NAMES = set(schema.BASE_ARMS)
CONTROL_NAMES = set(schema.CONTROL_ARMS)


def say(msg):
    print(msg, flush=True)


def fnum(x, nd=4):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return "n/a"
    return "n/a" if not math.isfinite(x) else ("{:." + str(nd) + "g}").format(x)


# ----------------------------------------------------------------------------------------------- shards
def shard_files(root, cell):
    return [f for f in sorted(glob.glob(os.path.join(root, cell, "*.npz"))) if not os.path.basename(f).startswith(".")]


def check_sync_only(sh, where):
    """Phase 0 reads labels and synchronous rows only (contract R3): any other arm stops the script."""
    arms = set(int(a) for a in np.unique(np.asarray(sh["arm"]).astype(np.int64))) if "arm" in sh else set()
    bad = sorted(arms - {schema.ARMS["sync"]})
    if bad:
        sys.exit("[phase0] {}: {}/{} holds arms {}; phase 0 reads labels and sync rows only".format(
            where, sh["meta"].get("cell"), sh["meta"].get("rec"), [schema.ARM_NAMES.get(a, a) for a in bad]))


def load_cell(root, cell, where):
    """Shards of a cell with their association fixed once: lab_track holds p11.analysis.recording_tracks (given ids,
    the probe's ids, or a fresh association), so every later call reads the same ids without associating again."""
    out = []
    for f in shard_files(root, cell):
        sh = schema.load_shard(f)
        check_sync_only(sh, where)
        tracks, src = A.recording_tracks(sh)
        sh["lab_track"] = np.asarray(tracks, dtype=np.int64)
        sh["meta"]["_track_source"] = src
        out.append(sh)
    return out


def interval_of(sh):
    if "lab_frame_us" in sh and len(sh["lab_frame_us"]) > 1:
        return P.frame_interval_us(sh["lab_frame_us"])
    return float(sh["meta"].get("frame_interval_us", 0) or 0)


def ks_of(shards):
    for s in shards:
        pl = s["meta"].get("plan") or {}
        ks = pl.get("ks") or s["meta"].get("ks")
        if ks:
            return tuple(sorted(set(int(k) for k in ks)))
    return (1, 2, 3, 4)


def plan_of(sh):
    cfg = dict(P.DEFAULT)
    cfg.update(sh["meta"].get("plan") or {})
    return cfg


def hw_of(sh):
    hw = sh["meta"].get("plan_hw") or sh["meta"].get("img_hw")
    return (int(hw[0]), int(hw[1])) if hw else None


# ----------------------------------------------------------------------------------------------- label geometry
def geometry(sh, ks):
    """analysis.label_geometry at the probed decision times plus the label box of each row and the shift-arm
    eligibility of the kappa rows (box >= min_box_px, |d| >= min_disp_px, translated box inside the border)."""
    g = A.label_geometry(sh, decisions_only=True, ks=ks)
    key = {(int(t), int(r)): q for q, (t, r) in enumerate(zip(sh["lab_t_idx"], sh["lab_row"]))}
    idx = np.asarray([key[(int(t), int(r))] for t, r in zip(g["t_idx"], g["row"])], dtype=np.int64)
    box = np.asarray(sh["lab_box"], dtype=np.float64).reshape(-1, 4)[idx] if len(idx) else np.zeros((0, 4))
    cfg = plan_of(sh)
    hw = hw_of(sh)
    q = float(cfg.get("quant_px", 1.0)) or 1.0
    m = float(cfg.get("border_px", 2.0))
    ux = np.round(-np.asarray(g["dx"]) / q) * q
    uy = np.round(-np.asarray(g["dy"]) / q) * q
    nb = box + np.stack([ux, uy, ux, uy], 1) if len(box) else box
    big = ((box[:, 2] - box[:, 0]) >= float(cfg.get("min_box_px", 5.0))) & \
        ((box[:, 3] - box[:, 1]) >= float(cfg.get("min_box_px", 5.0))) if len(box) else np.zeros(0, bool)
    if hw is not None and len(box):
        inside = (nb[:, 0] >= m) & (nb[:, 1] >= m) & (nb[:, 2] <= hw[1] - m) & (nb[:, 3] <= hw[0] - m)
    else:
        inside = np.ones(len(box), bool)
    g["shift_ok"] = np.asarray(big & inside & (np.asarray(g["d"]) >= float(cfg.get("min_disp_px", 2.0))), bool)
    return g


def objects_k1(sh):
    """Every evaluated object at the probed decision times at k = 1, objects without a displacement included."""
    return A.label_geometry(sh, decisions_only=True, ks=(1,), include_missing=True)


def drop_reasons(sh, ks):
    """E15: evaluated objects at the probed decision times per k by reason: ok, no_track, no_now (no current centre),
    no_old (no earlier label time or no earlier centre)."""
    lab_us = np.asarray(sh["lab_us"], dtype=np.int64)
    t_idx, rows, box = np.asarray(sh["lab_t_idx"]), np.asarray(sh["lab_row"]), np.asarray(sh["lab_box"])
    tracks = np.asarray(sh["lab_track"], dtype=np.int64)
    frame_us = np.asarray(sh["lab_frame_us"], dtype=np.int64) if "lab_frame_us" in sh else lab_us
    fidx = np.asarray(sh["lab_frame_idx"]) if "lab_frame_idx" in sh else np.searchsorted(frame_us, lab_us)
    evalf = np.asarray(sh["lab_eval"]) if "lab_eval" in sh else np.ones(len(t_idx), np.int8)
    dec = np.nonzero(np.asarray(sh["lab_decision"]))[0] if "lab_decision" in sh else np.arange(len(lab_us))
    tindex = P.TrackIndex(t_idx, tracks, box)
    iv = interval_of(sh)
    by_t = {}
    for q in range(len(t_idx)):
        by_t.setdefault(int(t_idx[q]), []).append(q)
    out = {int(k): dict(ok=0, no_track=0, no_now=0, no_old=0) for k in ks}
    for li in dec:
        li = int(li)
        f = int(fidx[li])
        for k in ks:
            k = int(k)
            j = P.label_index_at(lab_us, int(frame_us[f - k]), TOL_US) if 0 <= f - k < len(frame_us) else None
            j = -1 if j is None else int(j)
            for q in by_t.get(li, []):
                if not evalf[q]:
                    continue
                tr = int(tracks[q])
                if tr < 0:
                    out[k]["no_track"] += 1
                elif P.now_centre(tindex, lab_us, li, tr, iv) is None:
                    out[k]["no_now"] += 1
                elif j < 0 or P.old_centre(tindex, lab_us, j, tr, li, iv, k=k) is None:
                    out[k]["no_old"] += 1
                else:
                    out[k]["ok"] += 1
    return out


def qtl(x, p):
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    return float(np.quantile(x, p)) if len(x) else NAN


def rounded_edges(x, ps, nd=2, above=None):
    """Sorted distinct quantiles of x at ps rounded to nd decimals; values at or below `above` are dropped."""
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if not len(x):
        return []
    out = sorted({round(float(np.quantile(x, p)), nd) for p in ps})
    return [e for e in out if above is None or e > above]


def strata_proposal(geo, objs, min_rho):
    k1 = np.asarray(geo["k"]) == 1
    rho1 = np.asarray(geo["rho"], float)[k1]
    moving = rho1[rho1 >= min_rho]
    fast = max(min_rho, round(qtl(moving, 0.75) / 0.05) * 0.05) if len(moving) else NAN
    s_all = np.asarray(objs["s"], float)
    small = 2.0 * round(qtl(s_all, 0.25) / 2.0) if len(s_all) else NAN
    return dict(fast_rho_per_interval=round(fast, 2) if math.isfinite(fast) else NAN, small_size_px=small)


def bin_index(rho, edges, lo):
    """Bins over [lo] + edges + [inf]: 0 for [lo, edges[0]), ..., len(edges) for [edges[-1], inf); -1 below lo."""
    rho = np.asarray(rho, dtype=np.float64)
    b = np.digitize(rho, np.asarray(edges, dtype=np.float64)).astype(np.int64) if len(edges) else \
        np.zeros(len(rho), np.int64)
    b[~(rho >= lo)] = -1
    return b


def coverage(rho, rec, edges, min_rho, min_obj, min_rec):
    """P0-7: bins of [min_rho] + edges below the last edge (the 99th percentile) need min_obj rows and min_rec
    recordings."""
    b = bin_index(rho, edges, min_rho)
    rec = np.asarray(rec).astype(str)
    bins = []
    for i in range(len(edges)):
        m = b == i
        bins.append(dict(bin=i, lo=float(min_rho if i == 0 else edges[i - 1]), hi=float(edges[i]),
                         objects=int(m.sum()), recordings=int(len(set(rec[m].tolist())))))
    ok = bool(bins) and all(x["objects"] >= min_obj and x["recordings"] >= min_rec for x in bins)
    above = int((b == len(edges)).sum())
    return ok, dict(bins=bins, above_p99=above, min_objects=min_obj, min_recordings=min_rec)


def h4_merge(rho, rec, start, min_obj, min_rec):
    """P0-5 merge (module text): returns {"edges", "B", "objects", "recordings", "merged"}."""
    rho = np.asarray(rho, dtype=np.float64)
    rec = np.asarray(rec).astype(str)
    edges = [float(e) for e in start]

    def counts(ed):
        m = rho >= ed[0]
        b = np.digitize(rho[m], np.asarray(ed)) - 1
        rr = rec[m]
        return [int((b == i).sum()) for i in range(len(ed))], [int(len(set(rr[b == i].tolist()))) for i in range(len(ed))]
    merged = []
    while len(edges) > 1:
        n, r = counts(edges)
        bad = [i for i in range(len(edges)) if n[i] < min_obj or r[i] < min_rec]
        if not bad:
            break
        i = max(bad)
        removed = edges.pop(i) if i > 0 else edges.pop(1)
        merged.append(dict(bin=i, objects=n[i], recordings=r[i], removed_edge=removed,
                           into="next lower bin" if i > 0 else "next higher bin"))
    n, r = counts(edges)
    return dict(edges=edges, B=len(edges), objects=n, recordings=r, merged=merged)


def counts_by(geo, edges, lo, key_cols):
    """Nested counts {k<k>: {bin<b>: {<col><v>: n}}} of moving rows (bins over [lo] + edges)."""
    b = bin_index(geo["rho"], edges, lo)
    out = {}
    k = np.asarray(geo["k"]).astype(np.int64)
    for kk in sorted(set(k.tolist())):
        dk = {}
        for bi in range(len(edges) + 1):
            m = (k == kk) & (b == bi)
            if key_cols is None:
                dk["bin{}".format(bi)] = int(m.sum())
                continue
            col, vals, name = key_cols
            dk["bin{}".format(bi)] = {"{}{}".format(name, v): int((m & (col == v)).sum()) for v in vals}
        out["k{}".format(kk)] = dk
    return out


def sigma_for(shards):
    """P0-9 sigma_j over every recording (third differences of all labels) and the static-object cross-check."""
    diffs, ss, dof, nw = [], 0.0, 0, 0
    for sh in shards:
        args = (sh["lab_us"], sh["lab_t_idx"], sh["lab_box"], sh["lab_track"], interval_of(sh))
        diffs.append(jitter.third_differences(*args))
        st = jitter.static_sigma(*args)
        if st["dof"] > 0:
            ss += st["sigma_px"] ** 2 * 2 * st["dof"]
            dof += st["dof"]
            nw += st["n_windows"]
    sj = jitter.sigma_j(np.concatenate(diffs) if diffs else np.zeros((0, 2)))
    static = dict(sigma_px=float(math.sqrt(ss / (2 * dof))) if dof else NAN, n_windows=nw, dof=dof)
    return sj, static


def kappa_factors(geo, sigma, ks, min_rho):
    """P0-10 over the kappa rows (moving, shift row eligible): per lag, k1_excluded, pooled."""
    d, a, b, c = (np.asarray(geo[x], dtype=np.float64) for x in ("d", "a", "b", "c"))
    k = np.asarray(geo["k"]).astype(np.int64)
    m = (np.asarray(geo["rho"], float) >= min_rho) & np.asarray(geo["shift_ok"], bool)
    m &= np.isfinite(d) & np.isfinite(a) & np.isfinite(b) & np.isfinite(c)
    per_k, n_k = {}, {}
    for kk in ks:
        mk = m & (k == int(kk))
        per_k[int(kk)] = jitter.kappa_factor(d[mk], a[mk], b[mk], c[mk], sigma) if mk.any() else NAN
        n_k[int(kk)] = int(mk.sum())
    f1 = per_k.get(1, NAN)
    k1x = bool(math.isfinite(f1) and f1 < 0.95)
    use = [int(x) for x in ks if not (k1x and int(x) == 1)]
    mp = m & np.isin(k, use)
    pooled = jitter.kappa_factor(d[mp], a[mp], b[mp], c[mp], sigma) if mp.any() else NAN
    pooled_all = jitter.kappa_factor(d[m], a[m], b[m], c[m], sigma) if m.any() else NAN
    mov = (np.asarray(geo["rho"], float) >= min_rho) & np.isfinite(d) & np.isfinite(a)
    plain = jitter.kappa_factor(d[mov], a[mov], b[mov], c[mov], sigma) if mov.any() else NAN
    out = dict(pooled=pooled)
    for kk in ks:
        out["k{}".format(int(kk))] = per_k[int(kk)]
    return out, k1x, dict(pooled_ks=use, pooled_all_lags=pooled_all, all_moving_objects=plain, rows_by_k=n_k)


def share_function(objs):
    """P0-13: share of evaluated objects with rho at k = 1 below each candidate threshold; objects without a
    displacement count above every threshold."""
    rho = np.asarray(objs["rho"], dtype=np.float64)
    has = np.asarray(objs["has_disp"], bool)
    n = len(rho)
    return {str(t): (float(np.sum(has & (rho < t)) / n) if n else NAN) for t in SHARE_GRID}


# ----------------------------------------------------------------------------------------------- variant caps
def plan_args(args):
    """Plan settings named in a cell's probe arguments: arms, ks, control_ks, max_variants, stride, mode."""
    a = [str(x) for x in (args or [])]

    def val(flag):
        if flag in a:
            i = a.index(flag)
            return a[i + 1] if i + 1 < len(a) else None
        return None
    out = dict(mode=val("--mode") or "step")
    v = val("--arms")
    if v:
        out["arms"] = tuple(dict.fromkeys(x.strip() for x in v.split(",") if x.strip()))
    v = val("--ks")
    if v:
        out["ks"] = tuple(sorted(set(int(x) for x in v.split(",") if x.strip())))
    v = val("--control-ks")
    if v:
        out["control_ks"] = tuple(int(x) for x in v.split(",") if x.strip())
    v = val("--max-variants")
    if v:
        out["max_variants"] = int(v)
    v = val("--stride")
    if v:
        out["stride"] = int(v)
    return out


def replay(shards, over, quant=None, own_cap=None):
    """build_variants on every probed decision time of the count shards with the cell's settings and no cap.
    Returns per decision (n base + shift, control codes in priority order) and, with own_cap, the flat planned_ and
    dropped_ counts that cap gives (to compare with the count run's own log)."""
    per_dec, own = [], {}
    for sh in shards:
        meta = sh["meta"]
        cfg = plan_of(sh)
        for key in ("arms", "ks", "control_ks"):
            if key in over:
                cfg[key] = over[key]
        if quant is not None:
            cfg["quant_px"] = quant
        cfg["max_variants"] = 10 ** 9
        hw = hw_of(sh)
        lab_us = np.asarray(sh["lab_us"], dtype=np.int64)
        frame_us = np.asarray(sh["lab_frame_us"], dtype=np.int64)
        fidx = np.asarray(sh["lab_frame_idx"]) if "lab_frame_idx" in sh else np.searchsorted(frame_us, lab_us)
        t_idx = np.asarray(sh["lab_t_idx"])
        evalf = np.asarray(sh["lab_eval"]).astype(bool) if "lab_eval" in sh else np.ones(len(t_idx), bool)
        tracks = np.asarray(sh["lab_track"], dtype=np.int64)
        tindex = P.TrackIndex(t_idx, tracks, sh["lab_box"])
        dec = np.nonzero(np.asarray(sh["lab_decision"]))[0] if "lab_decision" in sh else []
        for li in dec:
            li = int(li)
            q = np.nonzero((t_idx == li) & evalf)[0]
            vs, _ = P.build_variants(meta.get("rec", ""), li, int(fidx[li]), lab_us, frame_us,
                                     np.asarray(sh["lab_row"])[q], np.asarray(sh["lab_box"])[q], tracks[q], tindex,
                                     hw, cfg)
            n_bs = sum(1 for v in vs if v["arm"] in BASE_NAMES or v["arm"] == "shift")
            ctrl = array.array("i", [schema.ARMS[v["arm"]] * 256 + int(v["k"]) for v in vs if v["arm"] in CONTROL_NAMES])
            per_dec.append((n_bs, ctrl))
            if own_cap is not None:
                for pos, v in enumerate(vs):
                    key = "{}_{}_k{}".format("planned" if pos < own_cap else "dropped", v["arm"], int(v["k"]))
                    own[key] = own.get(key, 0) + 1
    return per_dec, own


def dropped_at(per_dec, cap):
    out = {}
    for n_bs, ctrl in per_dec:
        keep = max(0, int(cap) - n_bs)
        for code in ctrl[keep:]:
            key = "dropped_{}_k{}".format(schema.ARM_NAMES[code // 256], code % 256)
            out[key] = out.get(key, 0) + 1
    return out


def variant_caps(cells_cfg, shards_by_count):
    """P0-11 for every cell whose count cell has shards (module text)."""
    out, cache = {}, {}
    for cell, c in cells_cfg.items():
        cc = c.get("count_cell") or cell
        shards = shards_by_count.get(cc)
        if not shards:
            out[cell] = dict(count_cell=cc, status="no count shards")
            continue
        over = plan_args(c.get("args"))
        if over.get("mode") == "persistent":
            out[cell] = dict(count_cell=cc, status="persistent", note="persistent mode: every pass at every decision "
                             "time, no variant cap")
            continue
        quant, qnote = None, ""
        if c.get("host") == "era" and c.get("recipe") and c.get("recipe") != (cells_cfg.get(cc) or {}).get("recipe"):
            sc = RECIPE_IMAGE_SCALE.get(c.get("recipe"))
            if sc:
                quant, qnote = 1.0 / sc, "quant_px 1/{} of recipe {}".format(sc, c.get("recipe"))
            else:
                qnote = "[!] recipe {} has no known image scale; the count cell's quant_px is used".format(
                    c.get("recipe"))
        notes = [qnote] if qnote else []
        if "arms" not in over:
            notes.append("no --arms in the cell's arguments: the count run's arms are replayed")
        cc_over = plan_args((cells_cfg.get(cc) or {}).get("args"))
        if over.get("stride", 1) != cc_over.get("stride", 1):
            notes.append("[!] stride {} differs from the count cell's {}: the count cell's decision times are "
                         "replayed".format(over.get("stride", 1), cc_over.get("stride", 1)))
        own_cap = None
        if cell == cc:
            pl = plan_of(shards[0])
            own_cap = int(pl.get("max_variants", P.DEFAULT["max_variants"]))
        key = (cc, tuple(over.get("arms", ())), tuple(over.get("ks", ())), tuple(over.get("control_ks", ())), quant,
               own_cap)
        if key not in cache:
            cache[key] = replay(shards, over, quant, own_cap)
        per_dec, own = cache[key]
        cap = max([n for n, _ in per_dec] + [1])
        drop = dropped_at(per_dec, cap)
        arms = over.get("arms") or tuple(plan_of(shards[0]).get("arms") or ())
        ks = over.get("ks") or tuple(plan_of(shards[0]).get("ks") or ())
        n_base = len(schema.canonical_passes(arms, ks, "step")) if arms and ks else None
        entry = dict(count_cell=cc, status="ok", decisions=len(per_dec), proposed_max_variants=int(cap),
                     current_max_variants=over.get("max_variants"), base_passes=n_base, arms=list(arms), ks=list(ks),
                     control_ks=list(over.get("control_ks") or plan_of(shards[0]).get("control_ks") or []),
                     quant_px=quant if quant is not None else plan_of(shards[0]).get("quant_px"),
                     dropped_controls=dict(sorted(drop.items())), dropped_total=int(sum(drop.values())),
                     controls_total=int(sum(len(cl) for _, cl in per_dec)), notes=notes)
        cur = over.get("max_variants")
        entry["raise_needed"] = bool(cur is not None and int(cur) < cap)
        if own_cap is not None:
            log = {}
            for sh in shards:
                for k, v in (sh["meta"].get("log") or {}).items():
                    if str(k).startswith(("planned_", "dropped_")) and isinstance(v, (int, float)):
                        log[k] = log.get(k, 0) + int(v)
            entry["replay_matches_count_log"] = bool(log) and {k: v for k, v in own.items() if v} == \
                {k: v for k, v in log.items() if v}
        out[cell] = entry
    return out


# ----------------------------------------------------------------------------------------------- sync replicate
def sync_table(sh):
    """Rows of a sync-only shard with a k = 1 displacement (module text) and the paired noise proxies."""
    check_sync_only(sh, "sync")
    geo = A.label_geometry(sh, decisions_only=True, ks=(1,))
    gkey = {(int(t), int(r)): i for i, (t, r) in enumerate(zip(geo["t_idx"], geo["row"]))}
    lab_key = {(int(t), int(r)): i for i, (t, r) in enumerate(zip(sh["lab_t_idx"], sh["lab_row"]))}
    tracks = np.asarray(sh["lab_track"], dtype=np.int64)
    lab_us = np.asarray(sh["lab_us"], dtype=np.int64)
    tindex = P.TrackIndex(sh["lab_t_idx"], tracks, sh["lab_box"])
    iv = interval_of(sh)
    cs = np.asarray(sh["cls_scores"], dtype=np.float64)
    pn = cs / np.maximum(cs.sum(1, keepdims=True), EPS) if cs.size else cs
    cols = {c: [] for c in ("t_idx", "row", "track", "cls", "ex", "ey", "ux", "uy", "e_par", "lfo", "ce", "d", "rho",
                            "s", "speed", "dt_ms")}
    t_rows, o_rows = np.asarray(sh["t_idx"]).astype(np.int64), np.asarray(sh["obj"]).astype(np.int64)
    box = np.asarray(sh["box"], dtype=np.float64)
    for q in range(len(t_rows)):
        key = (int(t_rows[q]), int(o_rows[q]))
        li, gi = lab_key.get(key), gkey.get(key)
        if li is None or gi is None:
            continue
        d = float(geo["d"][gi])
        if d <= EPS:
            continue
        u = np.array([geo["dx"][gi], geo["dy"][gi]], dtype=np.float64) / d
        gt = np.asarray(sh["lab_box"][li], dtype=np.float64)
        c_t = np.array([(gt[0] + gt[2]) / 2.0, (gt[1] + gt[3]) / 2.0])
        cp = box[q, :2]
        e = cp - c_t
        cn = P.now_centre(tindex, lab_us, key[0], int(tracks[li]), iv)
        cls = int(sh["lab_cls"][li])
        cols["t_idx"].append(key[0])
        cols["row"].append(key[1])
        cols["track"].append(int(tracks[li]))
        cols["cls"].append(cls)
        cols["ex"].append(float(e[0]))
        cols["ey"].append(float(e[1]))
        cols["ux"].append(float(u[0]))
        cols["uy"].append(float(u[1]))
        cols["e_par"].append(float(e @ u))
        cols["lfo"].append(float((cp - cn) @ u) if cn is not None else NAN)
        cols["ce"].append(float(-np.log(max(pn[q, cls], EPS))) if pn.size else NAN)
        cols["d"].append(d)
        cols["rho"].append(float(geo["rho"][gi]))
        cols["s"].append(float(geo["s"][gi]))
        cols["speed"].append(float(geo["speed"][gi]))
        cols["dt_ms"].append(d / max(float(geo["speed"][gi]), EPS))
    out = {c: np.asarray(v, dtype=np.float64 if c not in ("t_idx", "row", "track", "cls") else np.int64)
           for c, v in cols.items()}
    n = len(out["t_idx"])
    out["rec"] = np.asarray([A.canonical_rec(sh["meta"]["rec"])] * n, dtype=str)
    pos = {(int(tr), int(t)): i for i, (tr, t) in enumerate(zip(out["track"], out["t_idx"])) if tr >= 0}
    npar, nce = np.full(n, NAN), np.full(n, NAN)
    for i in range(n):
        j = pos.get((int(out["track"][i]), int(out["t_idx"][i]) - 1))
        if j is None or out["track"][i] < 0:
            continue
        de = np.array([out["ex"][i] - out["ex"][j], out["ey"][i] - out["ey"][j]])
        npar[i] = float(de @ np.array([out["ux"][i], out["uy"][i]]))
        nce[i] = float(out["ce"][i] - out["ce"][j])
    out["noise_par"], out["noise_ce"] = npar, nce
    return out


def cat(tabs):
    tabs = [t for t in tabs if t is not None and len(t.get("rec", []))]
    if not tabs:
        return None
    return {k: np.concatenate([t[k] for t in tabs]) for k in tabs[0]}


def jk(rec, num, den=None, level=0.95):
    """Recording jackknife of sum num / sum den (den = counts: the mean) over finite rows."""
    num = np.asarray(num, dtype=np.float64)
    den = np.ones(len(num)) if den is None else np.asarray(den, dtype=np.float64)
    rec = np.asarray(rec).astype(str)
    ok = np.isfinite(num) & np.isfinite(den)
    rec, num, den = rec[ok], num[ok], den[ok]
    recs = sorted(set(rec.tolist()))
    if len(recs) < 3:
        return dict(status="insufficient", se=NAN, df=max(len(recs) - 1, 0), n=int(ok.sum()), R=len(recs))
    sums = stats.rec_sums(rec, recs, a=num, b=den)
    r = stats.jackknife_t(sums, lambda t: t["a"] / t["b"], level=level)
    return dict(status=r["status"], se=float(r["se"]), df=int(r["df"]), n=int(ok.sum()), R=len(recs))


def _tq(level, df):
    return stats.t_ppf(1.0 - (1.0 - level) / 2.0, df)


def power_lower(true, thr, se, df, level=0.95):
    """P(lower limit of the two-sided interval >= thr) at the true value (a zero SE decides by the true value)."""
    if not (math.isfinite(se) and se >= 0 and df >= 1):
        return NAN
    if se == 0:
        return 1.0 if true >= thr else 0.0
    return float(1.0 - stats.t_cdf(_tq(level, df) - (true - thr) / se, df))


def power_upper(true, thr, se, df, level=0.95):
    """P(upper limit of the two-sided interval <= thr) at the true value (a zero SE decides by the true value)."""
    if not (math.isfinite(se) and se >= 0 and df >= 1):
        return NAN
    if se == 0:
        return 1.0 if true <= thr else 0.0
    return float(stats.t_cdf((thr - true) / se - _tq(level, df), df))


def noise_values(t, which, model, mask):
    """Paired proxy or worst case (sqrt 2 x centred) of the along-track error ('par') or the cross-entropy ('ce')."""
    if model == "paired":
        return np.asarray(t["noise_par" if which == "par" else "noise_ce"], dtype=np.float64)
    v = np.asarray(t["e_par" if which == "par" else "ce"], dtype=np.float64)
    ref = v[mask & np.isfinite(v)]
    return math.sqrt(2.0) * (v - (float(np.mean(ref)) if len(ref) else 0.0))


def strata_masks(t, th, min_rho):
    rho = np.asarray(t["rho"], dtype=np.float64)
    moving = rho >= min_rho
    fast = rho >= float(th["fast_rho_per_interval"])
    small = np.asarray(t["s"], dtype=np.float64) < float(th["small_size_px"])
    return dict(moving=moving, fast=fast & moving, fast_or_small=(fast | small) & moving)


def latency_stat(t, mask, model, statistic):
    """SE (ms) of the gate A statistic from the noise: mean latency noise / speed, or lambda-hat x the interval."""
    e = noise_values(t, "par", model, mask)
    if statistic == "latency":
        r = jk(t["rec"][mask], (e / np.maximum(t["speed"], EPS))[mask])
        return r
    d = np.asarray(t["d"], dtype=np.float64)
    iv = np.asarray(t["dt_ms"], dtype=np.float64)[mask]
    interval = float(np.median(iv[np.isfinite(iv)])) if np.isfinite(iv).any() else NAN
    r = jk(t["rec"][mask], (-e * d)[mask], (d * d)[mask])
    r["se"] = r["se"] * interval if math.isfinite(interval) else NAN
    r["interval_ms"] = interval
    return r


def spread_se(t, edges, min_rho):
    """SE of 0.5 log(V_even / V_odd), V the pooled within-bin variances of par_sync_lfo (PE7(b) power row)."""
    lfo = np.asarray(t["lfo"], dtype=np.float64)
    b = bin_index(t["rho"], edges, min_rho)
    half = (np.asarray(t["t_idx"]) % 2).astype(np.int64)
    ok = np.isfinite(lfo) & (b >= 0)
    rec = np.asarray(t["rec"]).astype(str)[ok]
    lfo, b, half = lfo[ok], b[ok], half[ok]
    recs = sorted(set(rec.tolist()))
    if len(recs) < 3:
        return dict(status="insufficient", se=NAN, df=max(len(recs) - 1, 0), n=int(ok.sum()), R=len(recs))
    sums, groups = {}, []
    for bi in range(len(edges) + 1):
        if min(int(((b == bi) & (half == h)).sum()) for h in (0, 1)) < 3:
            continue
        groups.append(bi)
        for h in (0, 1):
            m = (b == bi) & (half == h)
            s = stats.rec_sums(rec[m], recs, n=np.ones(int(m.sum())), S=lfo[m], SS=lfo[m] ** 2)
            for kk, v in s.items():
                sums["{}_{}_{}".format(kk, h, bi)] = v
    if not groups:
        return dict(status="insufficient", se=NAN, df=len(recs) - 1, n=int(ok.sum()), R=len(recs))

    def stat(tot):
        v = []
        for h in (0, 1):
            num = sum(tot["SS_{}_{}".format(h, g)] - tot["S_{}_{}".format(h, g)] ** 2 / tot["n_{}_{}".format(h, g)]
                      for g in groups)
            den = sum(tot["n_{}_{}".format(h, g)] - 1.0 for g in groups)
            v.append(num / den)
        return 0.5 * np.log(v[0] / v[1])
    r = stats.jackknife_t(sums, stat)
    return dict(status=r["status"], se=float(r["se"]), df=int(r["df"]), n=int(ok.sum()), R=len(recs),
                groups=groups)


def prow(criterion, endpoint, cell, noise, **kw):
    row = dict(criterion=criterion, endpoint=endpoint, cell=cell, noise=noise)
    row.update(kw)
    return row


# ----------------------------------------------------------------------------------------------- P0-6
def h3_eligible(rho, k, edges, min_rho, min_obj, k1x):
    b = bin_index(rho, edges, min_rho)
    k = np.asarray(k).astype(np.int64)
    elig, counts = [], {}
    for bi in range(len(edges) + 1):
        ns = {int(kk): int(((b == bi) & (k == kk)).sum()) for kk in sorted(set(k.tolist()))}
        counts[bi] = ns
        lags = [kk for kk, n in ns.items() if n >= min_obj and not (k1x and kk == 1)]
        if len(lags) >= 2:
            ks_, kl = min(lags), max(lags)
            elig.append((bi, ks_, kl, 1.0 / (1.0 / ns[ks_] + 1.0 / ns[kl])))
    return elig, counts


def _loo_se(full, loo):
    loo = np.asarray(loo, dtype=np.float64)
    R = len(loo)
    if not (math.isfinite(full) and R >= 3 and np.all(np.isfinite(loo))):
        return math.inf
    return float(math.sqrt((R - 1) / R * np.sum((loo - loo.mean()) ** 2)))


def h3_draw(rcode, R, b, k, d, s, elig, e_pool, p_pool, lam_a, rng):
    """One pseudo data set: projected jackknife SE of the pooled log ratios and of each eligible bin's log ratio."""
    n = len(d)
    e = rng.choice(e_pool, n)
    ps = rng.choice(p_pool, n)
    sh = -lam_a * d + e
    terms = dict(lam=(sh * d, d * d, -1.0), cost=((2.0 * ps * sh + sh * sh) / np.maximum(s, EPS) ** 2, np.ones(n), 1.0))
    out = {}
    for name, (num, den, sign) in terms.items():
        sums = {}
        for bi, ks_, kl, _ in elig:
            for kk in (ks_, kl):
                m = (b == bi) & (k == kk)
                sums[(bi, kk)] = (np.bincount(rcode[m], weights=num[m], minlength=R),
                                  np.bincount(rcode[m], weights=den[m], minlength=R))

        def logq(nu, de):
            with np.errstate(all="ignore"):
                q = sign * nu / de
                return np.where(q > 0, np.log(np.where(q > 0, q, 1.0)), np.nan)
        wsum = sum(w for _, _, _, w in elig)
        full, loo, per_bin = 0.0, np.zeros(R), {}
        for bi, ks_, kl, w in elig:
            (na, da), (nb, db) = sums[(bi, kl)], sums[(bi, ks_)]
            lf = float(logq(na.sum(), da.sum())) - float(logq(nb.sum(), db.sum()))
            ll = logq(na.sum() - na, da.sum() - da) - logq(nb.sum() - nb, db.sum() - db)
            full += w * lf
            loo = loo + w * ll
            per_bin[bi] = _loo_se(lf, ll)
        out[name] = dict(se=_loo_se(full / wsum, loo / wsum), bins=per_bin)
    return out


def h3_project(rows, edges, elig, pools, lam_a, seed):
    """Mean projected SE over N_MC draws for each pool; the largest over pools and both ratios."""
    rec = np.asarray(rows["rec"]).astype(str)
    recs, rcode = np.unique(rec, return_inverse=True)
    rcode = np.asarray(rcode).reshape(-1)
    b = bin_index(rows["rho"], edges, float(rows["_min_rho"]))
    k = np.asarray(rows["k"]).astype(np.int64)
    d, s = np.asarray(rows["d"], float), np.asarray(rows["s"], float)
    res = {}
    for name, e_pool, p_pool in pools:
        draws = [h3_draw(rcode, len(recs), b, k, d, s, elig, e_pool, p_pool, lam_a,
                         np.random.default_rng([int(seed), i])) for i in range(N_MC)]
        r = {}
        for q in ("lam", "cost"):
            vals = np.asarray([dr[q]["se"] for dr in draws], dtype=np.float64)
            fin = vals[np.isfinite(vals)]
            r[q] = float(fin.mean()) if len(fin) * 2 > len(vals) else math.inf
            r[q + "_bins"] = {}
            for bi, _, _, _ in elig:
                vb = np.asarray([dr[q]["bins"][bi] for dr in draws], dtype=np.float64)
                fb = vb[np.isfinite(vb)]
                r[q + "_bins"][bi] = float(fb.mean()) if len(fb) * 2 > len(vb) else math.inf
        res[name] = r
    se = max([max(v["lam"], v["cost"]) for v in res.values()] + [0.0]) if res else NAN
    se_bins = {}
    for bi, _, _, _ in elig:
        se_bins[bi] = max([max(v["lam_bins"][bi], v["cost_bins"][bi]) for v in res.values()] + [0.0])
    return se, se_bins, res


def h3_bins(geo, edges, k1x, pools, reg, seed):
    """P0-6 (module text): {"edges", "eligible", "weights", "merged_from"}, demoted, the visited states."""
    min_rho = float(reg.get("min_rho", 0.10))
    min_obj = int(reg.get("h3_min_objects", 50))
    se_max = float(reg.get("h3_se_max", 0.07))
    lam_a = float((reg.get("power") or {}).get("lambda_assumed", 0.5))
    m = np.asarray(geo["rho"], float) >= min_rho
    rows = {c: np.asarray(geo[c])[m] for c in ("rec", "k", "rho", "d", "s")}
    rows["_min_rho"] = min_rho
    cur = [float(e) for e in edges]
    merged, states = [], []
    while True:
        elig, counts = h3_eligible(rows["rho"], rows["k"], cur, min_rho, min_obj, k1x)
        if pools and elig:
            se, se_bins, detail = h3_project(rows, cur, elig, pools, lam_a, seed)
        else:
            se, se_bins, detail = NAN, {}, {}
        states.append(dict(edges=list(cur), eligible=[[int(b), int(a), int(c)] for b, a, c, _ in elig],
                           weights={int(b): float(w) for b, _, _, w in elig}, merged_from=[dict(x) for x in merged],
                           se=se, se_bins={int(b): v for b, v in se_bins.items()},
                           se_by_cell={n: dict(lambda_ratio=v["lam"], cost_ratio=v["cost"]) for n, v in detail.items()},
                           counts={int(b): {"k{}".format(kk): n for kk, n in c.items()} for b, c in counts.items()}))
        if not pools or not elig or (math.isfinite(se) and se <= se_max) or not cur:
            break
        nb = len(cur) + 1
        mid = (nb - 1) / 2.0
        bi = max(se_bins, key=lambda x: (se_bins[x], abs(x - mid)))  # ties: the bin farthest from the middle
        tot = {x: sum(counts.get(x, {}).values()) for x in range(nb)}
        if bi < mid:
            removed, pair = cur.pop(bi), [bi, bi + 1]
        elif bi > mid:
            removed, pair = cur.pop(bi - 1), [bi - 1, bi]
        elif tot.get(bi - 1, 0) <= tot.get(bi + 1, 0):
            removed, pair = cur.pop(bi - 1), [bi - 1, bi]
        else:
            removed, pair = cur.pop(bi), [bi, bi + 1]
        merged.append(dict(bins=pair, removed_edge=removed, se_before=se, bin_se=se_bins[bi]))
    ok = [s for s in states if math.isfinite(s["se"]) and s["se"] <= se_max]
    if ok:
        best, demoted = ok[0], False
    elif pools and any(math.isfinite(s["se"]) for s in states):
        best = min(states, key=lambda s: (s["se"] if math.isfinite(s["se"]) else math.inf, -len(s["edges"])))
        demoted = True
    elif pools:
        best, demoted = states[0], True  # no eligible bin: nothing to test at the registered precision
    else:
        best, demoted = states[0], None
    reg_entry = dict(edges=best["edges"], eligible=best["eligible"], weights=best["weights"],
                     merged_from=best["merged_from"])
    return reg_entry, demoted, dict(states=states, se_max=se_max, chosen_se=best["se"], lambda_assumed=lam_a,
                                    draws=N_MC)


# ----------------------------------------------------------------------------------------------- gate A
def gate_a_versions(t, th, min_rho, reg):
    pw = reg.get("power") or {}
    trues = [float(x) for x in (pw.get("gate_a_true_ms") or [15, 12, 20])]
    lmin = float(reg.get("smallest_latency_ms", 10.0))
    cmax = float(reg.get("identity_ce_max", 0.05))
    masks = strata_masks(t, th, min_rho)
    out = []
    for stratum, statistic in GATE_A_VERSIONS:
        mask = masks[stratum]
        lat = latency_stat(t, mask, "paired", statistic)
        ide = jk(t["rec"][mask], noise_values(t, "ce", "paired", mask)[mask])
        p_lat = {str(x): power_lower(x, lmin, lat["se"], lat["df"]) for x in trues}
        p_id = power_upper(0.0, cmax, ide["se"], ide["df"])
        p15 = p_lat[str(trues[0])]
        power = p15 * p_id if (math.isfinite(p15) and math.isfinite(p_id)) else NAN
        out.append(dict(stratum=stratum, statistic=statistic, power=power, power_latency=p_lat, power_identity=p_id,
                        se_ms=lat["se"], se_identity=ide["se"], df=lat["df"], n=lat["n"], recordings=lat["R"],
                        interval_ms=lat.get("interval_ms")))
    return out


def decide_gate_a(versions):
    """P0-12: the first version with power >= 0.8, else the one with the highest power; passable below 0.5 false."""
    fin = [v for v in versions if math.isfinite(v.get("power", NAN))]
    if not fin:
        return dict(stratum="fast", statistic="latency", power=None, passable=None,
                    note="[!] gate A power not computable (no sync replicate of the gate A cell or too few rows)")
    first = next((v for v in versions if math.isfinite(v.get("power", NAN)) and v["power"] >= 0.8), None)
    pick = first if first is not None else max(fin, key=lambda v: v["power"])
    out = dict(stratum=pick["stratum"], statistic=pick["statistic"], power=float(pick["power"]),
               passable=bool(pick["power"] >= 0.5))
    if not out["passable"]:
        out["text"] = FAIL_TEXT
    return out


# ----------------------------------------------------------------------------------------------- density
def density_q25(root, cell):
    d = os.path.join(root, cell) if root else None
    files = sorted(glob.glob(os.path.join(d, "summary*.json")), key=os.path.getmtime) if d and os.path.isdir(d) else []
    if not files:
        return None, None
    with open(files[-1], encoding="utf-8") as f:
        s = json.load(f)
    return (s.get("quartiles") or {}).get("q25"), files[-1]


# ----------------------------------------------------------------------------------------------- main
def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not math.isfinite(float(o)) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    return o


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--counts", required=True)
    ap.add_argument("--sync", required=True)
    ap.add_argument("--density", default="")
    ap.add_argument("--out", required=True)
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--cells-config", default=os.path.join(here, "..", "config", "cells.yaml"))
    ap.add_argument("--analysis-config", default=os.path.join(here, "..", "config", "analysis.yaml"))
    ap.add_argument("--B", type=int, default=500, help="bootstrap replicates of the stratum AP75 SE")
    a = ap.parse_args(argv)
    with open(a.cells_config, encoding="utf-8") as f:
        cells_cfg = yaml.safe_load(f)["cells"]
    with open(a.analysis_config, encoding="utf-8") as f:
        acfg = yaml.safe_load(f)
    reg = acfg["registration"]
    ana_cells = acfg.get("cells") or {}
    min_rho, seed = float(reg["min_rho"]), int(reg["seed"])
    notes = []

    # count shards
    count_cells = sorted(c for c in (os.listdir(a.counts) if os.path.isdir(a.counts) else [])
                         if shard_files(a.counts, c))
    shards_by_count = {}
    for cell in count_cells:
        shards_by_count[cell] = load_cell(a.counts, cell, "counts")
        say("[phase0] counts {}: {} shards".format(cell, len(shards_by_count[cell])))
    ds_cell = {}
    for ds, cc in DATASET_COUNT_CELL.items():
        if cc in shards_by_count:
            ds_cell[ds] = cc
            continue
        alt = [c for c in count_cells if (cells_cfg.get(c) or {}).get("dataset") == ds]
        if alt:
            ds_cell[ds] = alt[0]
            notes.append("dataset {}: count cell {} absent, {} stands in".format(ds, cc, alt[0]))
    for c in count_cells:
        ds = (cells_cfg.get(c) or {}).get("dataset")
        if ds and ds not in ds_cell:
            ds_cell[ds] = c

    props = {k: {} for k in ("strata", "lambda_bin_edges", "h3_bins", "size_terciles", "pe6_bin_edges",
                             "pe6_coverage_ok", "h4_bins", "sigma_j", "kappa_factor", "k1_excluded",
                             "sparse_events_q25")}
    props["rho_hat"] = {"size_bin_edges": {}}
    details = {}
    geos = {}
    for ds, cc in sorted(ds_cell.items()):
        shs = shards_by_count[cc]
        ks = ks_of(shs)
        geo = A.concat([geometry(s, ks) for s in shs])
        objs = A.concat([objects_k1(s) for s in shs])
        geos[ds] = geo
        mv = np.asarray(geo["rho"], float) >= min_rho
        rho_mv, s_mv, rec_mv = np.asarray(geo["rho"], float)[mv], np.asarray(geo["s"], float)[mv], \
            np.asarray(geo["rec"]).astype(str)[mv]
        st = strata_proposal(geo, objs, min_rho)
        props["strata"][ds] = st
        props["lambda_bin_edges"][ds] = rounded_edges(rho_mv, (0.2, 0.4, 0.6, 0.8), above=min_rho)
        terc = [round(qtl(s_mv, p), 2) for p in (1.0 / 3.0, 2.0 / 3.0)] if len(s_mv) else []
        props["size_terciles"][ds] = terc
        props["rho_hat"]["size_bin_edges"][ds] = list(terc)
        pe6 = rounded_edges(rho_mv, (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99), above=min_rho)
        props["pe6_bin_edges"][ds] = pe6
        cov = reg.get("pe6_coverage") or {}
        cov_ok, cov_detail = coverage(rho_mv, rec_mv, pe6, min_rho, int(cov.get("min_objects", 200)),
                                      int(cov.get("min_recordings", 10)))
        props["pe6_coverage_ok"][ds] = bool(cov_ok)
        h4 = h4_merge(np.asarray(geo["rho"], float), np.asarray(geo["rec"]).astype(str), H4_START,
                      int(reg.get("h4_min_objects", 200)), int(reg.get("h4_min_recordings", 5)))
        props["h4_bins"][ds] = dict(edges=h4["edges"], B=h4["B"])
        sj, static = sigma_for(shs)
        props["sigma_j"][ds] = sj["sigma_px"]
        kf, k1x, kf_detail = kappa_factors(geo, sj["sigma_px"], ks, min_rho)
        props["kappa_factor"][ds] = kf
        props["k1_excluded"][ds] = k1x
        q25, qfile = density_q25(a.density, cc)
        props["sparse_events_q25"][ds] = q25
        if q25 is None:
            notes.append("dataset {}: no event-density summary of {} under {} (scripts/event_density.py)".format(
                ds, cc, a.density or "(no --density)"))
        drops = {}
        for s in shs:
            for k, v in drop_reasons(s, ks).items():
                dk = drops.setdefault("k{}".format(k), dict(ok=0, no_track=0, no_now=0, no_old=0))
                for kk, n in v.items():
                    dk[kk] += n
        has = np.asarray(objs["has_disp"], bool)
        rho_o = np.asarray(objs["rho"], float)
        cls = np.asarray(geo["cls"]).astype(np.int64)
        terc_idx = np.digitize(np.asarray(geo["s"], float), terc) if terc else np.zeros(len(geo["s"]), np.int64)
        details[ds] = dict(
            count_cell=cc, recordings=len(shs), ks=list(ks),
            decisions=int(sum(int(np.sum(s["lab_decision"])) for s in shs if "lab_decision" in s)),
            objects_k1=int(len(rho_o)), object_lag_rows=int(len(geo["k"])), moving_rows=int(mv.sum()),
            track_sources=sorted(set(s["meta"].get("_track_source", "") for s in shs)),
            strata_own_labels=dict(st), rho1_quantiles={str(p): qtl(np.asarray(geo["rho"])[np.asarray(geo["k"]) == 1],
                                                                       p) for p in (0.1, 0.25, 0.5, 0.75, 0.9)},
            pe6_coverage=cov_detail, h4=h4,
            h4_counts_k_bin_class=counts_by(dict(rho=geo["rho"], k=geo["k"]), h4["edges"][1:], h4["edges"][0],
                                            (cls, sorted(set(cls.tolist())), "cls")),
            lambda_counts_k_bin_tercile=counts_by(dict(rho=geo["rho"], k=geo["k"]), props["lambda_bin_edges"][ds],
                                                  min_rho, (terc_idx, [0, 1, 2], "tercile")),
            sigma_j=sj, static_sigma=static, kappa_factor=kf_detail, sparse_events_file=qfile,
            e15=dict(drops_by_k=drops, objects_k1=int(len(rho_o)), without_displacement_k1=int((~has).sum()),
                     share_without_displacement_k1=float((~has).mean()) if len(has) else NAN,
                     median_rho_k1=float(np.median(rho_o[has])) if has.any() else NAN,
                     median_rho_k1_worst_case=float(np.median(np.where(has, rho_o, np.inf))) if len(has) else NAN),
            p0_13_share_below=share_function(objs))
        say("[phase0] dataset {} ({}): {} recordings, {} moving object-lag rows".format(ds, cc, len(shs),
                                                                                    int(mv.sum())))
    for ds, src in DOUBLED.items():
        if ds in props["strata"]:
            own = props["strata"][ds]["small_size_px"]
            if src in props["strata"] and math.isfinite(props["strata"][src]["small_size_px"]):
                props["strata"][ds]["small_size_px"] = 2.0 * props["strata"][src]["small_size_px"]
                details[ds]["small_size_px_own_labels"] = own
            else:
                notes.append("dataset {}: no dsec proposal; small_size_px from its own labels".format(ds))
        if ds == "dsec_det640" and "dsec" in props["sigma_j"] and ds in details:
            details[ds]["sigma_j_consistency_2x_dsec"] = 2.0 * float(props["sigma_j"]["dsec"])
    # P0-10 names the factor per cell: every count cell with the sigma_j of its dataset (the registered key
    # kappa_factor.<ds> is that of the dataset's count cell; the others are reported beside it)
    by_cc = {}
    for cell in count_cells:
        ds = (cells_cfg.get(cell) or {}).get("dataset")
        sig = props["sigma_j"].get(ds) if ds else None
        if sig is None:
            continue
        if ds_cell.get(ds) == cell:
            by_cc[cell] = dict(dataset=ds, kappa_factor=props["kappa_factor"][ds],
                               k1_excluded=props["k1_excluded"][ds], registered=True)
            continue
        shs = shards_by_count[cell]
        ks = ks_of(shs)
        kf, k1x, _ = kappa_factors(A.concat([geometry(s, ks) for s in shs]), sig, ks, min_rho)
        by_cc[cell] = dict(dataset=ds, kappa_factor=kf, k1_excluded=k1x, registered=False)
    # registration.kappa_factor_cell.<cell>: the own factor of every cell whose count cell is not the one behind
    # kappa_factor.<ds> (p11.ep_gateu reads it before the dataset entry)
    props["kappa_factor_cell"] = {}
    for cell, cc_cfg in sorted(cells_cfg.items()):
        v = by_cc.get((cc_cfg or {}).get("count_cell") or cell)
        if v is not None and not v.get("registered"):
            props["kappa_factor_cell"][cell] = v["kappa_factor"]

    # sync replicates
    sync = {}
    pools = {}
    power_rows = []
    for cell in sorted(c for c in (os.listdir(a.sync) if os.path.isdir(a.sync) else []) if shard_files(a.sync, c)):
        shs = load_cell(a.sync, cell, "sync")
        if cell not in cells_cfg:
            notes.append("sync {}: not a cell of cells.yaml, skipped".format(cell))
            continue
        ds = cells_cfg[cell]["dataset"]
        th = props["strata"].get(ds)
        if th is None or not math.isfinite(th["fast_rho_per_interval"]):
            notes.append("sync {}: no stratum proposal for dataset {}, skipped".format(cell, ds))
            continue
        t = cat([sync_table(s) for s in shs])
        if t is None:
            notes.append("sync {}: no row with a displacement".format(cell))
            continue
        pools.setdefault(ds, []).append((cell, t["noise_par"][np.isfinite(t["noise_par"])],
                                         t["e_par"][np.isfinite(t["e_par"])]))
        masks = strata_masks(t, th, min_rho)
        entry = dict(dataset=ds, recordings=len(shs), rows=int(len(t["rec"])),
                     paired_rows=int(np.isfinite(t["noise_par"]).sum()),
                     sigma_par_px=float(np.nanstd(t["e_par"], ddof=1)) if len(t["e_par"]) > 1 else NAN,
                     sigma_paired_noise_px=float(np.nanstd(t["noise_par"], ddof=1))
                     if np.isfinite(t["noise_par"]).sum() > 1 else NAN)
        pw = reg.get("power") or {}
        trues = [float(x) for x in (pw.get("gate_a_true_ms") or [15, 12, 20])]
        lmin, cmax = float(reg["smallest_latency_ms"]), float(reg["identity_ce_max"])
        for model in ("paired", "worst_case"):
            for stratum in ("fast", "fast_or_small"):
                for statistic in ("latency", "lambda_interval"):
                    if stratum == "fast" and statistic == "lambda_interval":
                        continue
                    r = latency_stat(t, masks[stratum], model, statistic)
                    for tr in trues:
                        power_rows.append(prow("PE1 {} ({}), lower 95% limit >= {} ms".format(statistic, stratum, lmin),
                                               "PE1", cell, model, true=tr, se=r["se"], df=r["df"],
                                               power=power_lower(tr, lmin, r["se"], r["df"]), n_objects=r["n"],
                                               n_recordings=r["R"]))
                ide = jk(t["rec"][masks[stratum]], noise_values(t, "ce", model, masks[stratum])[masks[stratum]])
                power_rows.append(prow("PE1 identity ({}), upper 95% limit <= {} nats".format(stratum, cmax), "PE1",
                                       cell, model, true=0.0, se=ide["se"], df=ide["df"],
                                       power=power_upper(0.0, cmax, ide["se"], ide["df"]), n_objects=ide["n"],
                                       n_recordings=ide["R"]))
            pe2 = jk(t["rec"][masks["moving"]], noise_values(t, "ce", model, masks["moving"])[masks["moving"]])
            delta = NAN
            if math.isfinite(pe2["se"]) and pe2["df"] >= 1:
                delta = (stats.t_ppf(1.0 - float(reg.get("alpha_one_sided", 0.025)) / 3.0, pe2["df"])
                         + stats.t_ppf(0.8, pe2["df"])) * pe2["se"]
            power_rows.append(prow("PE2 proxy: mean identity value at k = 1, one-sided 0.025 / 3", "PE2", cell, model,
                                   se=pe2["se"], df=pe2["df"], smallest_detectable_80=delta, n_objects=pe2["n"],
                                   n_recordings=pe2["R"], note="cells trained after registration: no demotion"))
        sp = spread_se(t, props["lambda_bin_edges"].get(ds, []), min_rho)
        rmax = float(reg.get("spread_ratio_max", 1.10))
        power_rows.append(prow("PE7(b) spread ratio, upper 95% limit <= {}".format(rmax), "PE7", cell, "split_half",
                               true=1.0, se=sp["se"], df=sp["df"],
                               power=power_upper(0.0, math.log(rmax), sp["se"], sp["df"]), n_objects=sp["n"],
                               n_recordings=sp["R"]))
        err_by_rec = {}
        for r in sorted(set(t["rec"].tolist())):
            m = t["rec"] == r
            err_by_rec[r] = dict(t_idx=t["t_idx"][m], row=t["row"][m], rho=t["rho"][m], s=t["s"][m])
        ap75 = apeval.stratum_ap75_se(shs, err_by_rec, th["fast_rho_per_interval"], th["small_size_px"],
                                      min(int(a.B), 300), seed, max_dets=100)  # PE4's cap (gateb.MAX_DETS)
        gb_true = float(pw.get("gate_b_true_points", 2.0))
        gain = float(reg.get("ap75_gain_min", 1.0))
        for sname, v in ap75.items():
            se_pts = math.sqrt(2.0) * 100.0 * float(v.get("se", NAN))
            dfb = int(v.get("recordings", 0)) - 1
            pwr = NAN
            if math.isfinite(se_pts) and se_pts > 0 and dfb >= 1:
                thr = max(gain, _tq(0.95, dfb) * se_pts)
                pwr = float(1.0 - stats.t_cdf((thr - gb_true) / se_pts, dfb))
            power_rows.append(prow("gate B proxy ({}): estimate >= {} and lower 97.5% limit > 0".format(sname, gain),
                                   "PE4", cell, "bootstrap_ap75", true=gb_true, se=se_pts, df=dfb, power=pwr,
                                   n_recordings=v.get("recordings"), positives=v.get("positives"),
                                   note="SE = sqrt(2) x the sync-arm stratum AP75 SE, points"))
        entry["ap75"] = ap75
        if ana_cells.get(cell, {}).get("gate_a"):
            entry["gate_a_versions"] = gate_a_versions(t, th, min_rho, reg)
        sync[cell] = entry
        say("[phase0] sync {} ({}): {} rows, {} with the paired proxy".format(cell, ds, entry["rows"],
                                                                         entry["paired_rows"]))

    # P0-6 per dataset (PE3 runs on pku: h3_demoted follows pku)
    h3_detail = {}
    h3_dem = None
    for ds in sorted(geos):
        pl = [(n, e, p) for n, e, p in pools.get(ds, []) if len(e) and len(p)]
        entry, dem, det = h3_bins(geos[ds], props["lambda_bin_edges"][ds], props["k1_excluded"][ds], pl, reg, seed)
        props["h3_bins"][ds] = entry
        h3_detail[ds] = dict(det, demoted=dem, pools=[n for n, _, _ in pl])
        if not pl:
            notes.append("dataset {}: no sync replicate, the P0-6 projection was not computed".format(ds))
        if ds == "pku":
            h3_dem = dem
        for n, _, _ in pl:
            st = next((s for s in det["states"] if s["edges"] == entry["edges"]), det["states"][-1])
            v = st["se_by_cell"].get(n, {})
            for q in ("lambda_ratio", "cost_ratio"):
                power_rows.append(prow("PE3 projected SE of the pooled log {} <= {}".format(q, det["se_max"]), "PE3",
                                       n, "paired", se=v.get(q), se_max=det["se_max"],
                                       ok=bool(v.get(q) is not None and math.isfinite(v.get(q)) and
                                               v.get(q) <= det["se_max"]), dataset=ds))
    props["h3_demoted"] = h3_dem
    if h3_dem is None:
        notes.append("[!] h3_demoted not decided: no P0-6 projection on pku")

    # P0-12 gate A
    gate_cell = next((c for c, v in ana_cells.items() if (v or {}).get("gate_a")), None)
    versions = (sync.get(gate_cell) or {}).get("gate_a_versions") or []
    ga = decide_gate_a(versions)
    ga_out = {k: ga[k] for k in ("stratum", "statistic", "power", "passable")}
    props["gate_a"] = ga_out
    if "note" in ga:
        notes.append(ga["note"])

    power_table = {}
    for r in power_rows:
        power_table.setdefault(r["endpoint"], []).append(r)
    props["power_table"] = power_table
    caps = variant_caps(cells_cfg, shards_by_count)

    summary = dict(note="Phase 0 reads labels, raw events and sync-only rows; no lag, shift, withheld or control "
                        "outcome.", min_rho=min_rho, datasets=details, sync=sync, h3=h3_detail,
                   gate_a=dict(ga, cell=gate_cell, versions=versions), variant_caps=caps, power_table=power_table,
                   kappa_factor_by_count_cell=by_cc, notes=notes, registration_proposals=props,
                   created=time.strftime("%Y-%m-%d %H:%M:%S"))
    summary = _clean(summary)
    guard.makedirs(a.out)
    guard.atomic_write_text(os.path.join(a.out, "phase0.json"), json.dumps(summary, indent=1))
    md = to_markdown(summary)
    guard.atomic_write_text(os.path.join(a.out, "phase0.md"), md)
    print(md)
    say("[phase0] wrote {}/phase0.json and phase0.md".format(a.out))
    return 0


def to_markdown(s):
    p = s["registration_proposals"]
    lines = ["# Phase 0 (labels, raw events and sync-only rows)", ""]
    for ds, d in s["datasets"].items():
        st = p["strata"].get(ds) or {}
        h4 = p["h4_bins"].get(ds) or {}
        kf = p["kappa_factor"].get(ds) or {}
        e15 = d.get("e15") or {}
        lines += ["## {} ({}, {} recordings, {} decision times)".format(ds, d["count_cell"], d["recordings"],
                                                                        d["decisions"]), "",
                  "- P0-1, P0-2 strata: fast_rho_per_interval {}, small_size_px {}".format(
                      fnum(st.get("fast_rho_per_interval")), fnum(st.get("small_size_px"))),
                  "- P0-3 lambda_bin_edges {}; size terciles {}".format(p["lambda_bin_edges"].get(ds),
                                                                        p["size_terciles"].get(ds)),
                  "- P0-4 pe6_bin_edges {}; P0-7 coverage {}".format(p["pe6_bin_edges"].get(ds),
                                                                      p["pe6_coverage_ok"].get(ds)),
                  "- P0-5 h4 edges {}, B {} (merged: {})".format(h4.get("edges"), h4.get("B"),
                                                                [m["removed_edge"] for m in d["h4"]["merged"]]),
                  "- P0-6 h3 bins {}".format(p["h3_bins"].get(ds)),
                  "- P0-9 sigma_j {} px (static objects {} px)".format(fnum(p["sigma_j"].get(ds)),
                                                                       fnum((d.get("static_sigma") or {})
                                                                            .get("sigma_px"))),
                  "- P0-10 kappa factor {}; k1_excluded {}".format({k: fnum(v) for k, v in kf.items()},
                                                                    p["k1_excluded"].get(ds)),
                  "- P0-8 sparse_events_q25 {}".format(fnum(p["sparse_events_q25"].get(ds))),
                  "- E15: {} of {} objects at k = 1 without a displacement (share {}), median rho {} (worst case {}); "
                  "by reason {}".format(e15.get("without_displacement_k1"), e15.get("objects_k1"),
                                        fnum(e15.get("share_without_displacement_k1")), fnum(e15.get("median_rho_k1")),
                                        fnum(e15.get("median_rho_k1_worst_case")),
                                        (e15.get("drops_by_k") or {}).get("k1")), ""]
        for kk, bins in (d.get("h4_counts_k_bin_class") or {}).items():
            lines.insert(-1, "- P0-5 counts {}: {}".format(kk, "; ".join(
                "{} {}".format(b, " ".join("{} {}".format(c, n) for c, n in v.items())) for b, v in bins.items())))
        if "sigma_j_consistency_2x_dsec" in d:
            lines.insert(-1, "- consistency: 2 x sigma_j of dsec = {} px".format(fnum(d["sigma_j_consistency_2x_dsec"])))
    ga = s.get("gate_a") or {}
    lines += ["## Gate A power rule (P0-12, cell {})".format(ga.get("cell")), ""]
    for v in ga.get("versions") or []:
        lines.append("- {} + {}: power {} (latency {}, identity {}), SE {} ms, {} objects, {} recordings".format(
            v["stratum"], v["statistic"], fnum(v.get("power")), {k: fnum(x) for k, x in (v.get("power_latency") or
                                                                                         {}).items()},
            fnum(v.get("power_identity")), fnum(v.get("se_ms")), v.get("n"), v.get("recordings")))
    lines += ["- proposed: stratum {}, statistic {}, power {}, passable {}".format(
        ga.get("stratum"), ga.get("statistic"), fnum(ga.get("power")), ga.get("passable"))]
    if ga.get("text"):
        lines.append("- [!] " + ga["text"])
    lines += ["", "## Power table (E17)", ""]
    for ep, rows in (p.get("power_table") or {}).items():
        for r in rows:
            extra = ""
            if "power" in r:
                extra += ", power {}".format(fnum(r["power"]))
                if r.get("true") is not None:
                    extra += " at a true {}".format(r["true"])
            if "smallest_detectable_80" in r:
                extra += ", smallest value detected with power 0.8: {}".format(fnum(r["smallest_detectable_80"]))
            if "ok" in r:
                extra += ", within the bound: {}".format(r["ok"])
            lines.append("- {} {} [{}]: SE {}{}".format(r["cell"], r["criterion"], r["noise"], fnum(r.get("se")),
                                                        extra))
    lines += ["", "- h3_demoted: {}".format(p.get("h3_demoted")), "", "## Kappa factor per count cell (P0-10)", ""]
    for cell, v in (s.get("kappa_factor_by_count_cell") or {}).items():
        lines.append("- {} ({}{}): {}; k1_excluded {}".format(
            cell, v.get("dataset"), ", registered key" if v.get("registered") else "",
            {k: fnum(x) for k, x in (v.get("kappa_factor") or {}).items()}, v.get("k1_excluded")))
    if p.get("kappa_factor_cell"):
        lines.append("- proposed kappa_factor_cell (cells whose count cell is not the dataset's): {}".format(
            sorted(p["kappa_factor_cell"])))
    lines += ["", "## Variant caps (P0-11)", ""]
    for cell, v in (s.get("variant_caps") or {}).items():
        if v.get("status") != "ok":
            lines.append("- {}: {}".format(cell, v.get("note") or v.get("status")))
            continue
        lines.append("- {}: --max-variants {} (now {}{}); controls dropped {} of {}: {}{}".format(
            cell, v["proposed_max_variants"], v.get("current_max_variants"), ", raise it" if v.get("raise_needed")
            else "", v["dropped_total"], v["controls_total"], v["dropped_controls"],
            "; replay matches the count log: {}".format(v["replay_matches_count_log"])
            if "replay_matches_count_log" in v else ""))
    if s.get("notes"):
        lines += ["", "## Notes", ""] + ["- " + n for n in s["notes"]]
    lines += ["", "Copy registration_proposals of phase0.json into config/analysis.yaml (registration block) and the "
                  "proposed --max-variants into config/cells.yaml, then into the OSF text, before any frame-intervention "
                  "output is read. If the gate A rule merged the strata, the paper writes \"fast or small objects\"."]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.exit(main())
