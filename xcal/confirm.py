"""Confirmatory endpoints of the xcal follow-up round (criteria block confirm_v3, frozen and timestamped before any
probe of its twelve CAFR models; xscripts/xconfirm_run.py runs it after xcal and xbase).

evaluate(xcal_doc, xbase_doc, criteria) applies the frozen rules to the cells of confirm_v3 and returns the endpoint
records and the verdict. The per-cell checks are the gate checks of xcal/gates.py (the same code, thresholds from
confirm_v3), so a trust, delay, correction, negative-control or lead check reads exactly as in xgates:
  E1 trust       every frame_anchored model, k in E1.ks: lambda_hat (rows of contract 3.4 B) within E1.tolerance of
                 lambda_lab_det on the same rows, or inside its interval (gates._trust_check)
  E2 correction  every frame_anchored model: R >= min_R, R.lo >= min_R_lo, rms_reduction >= min_rms_reduction
                 (gates._correction_check, correction computed at the cell's planted mu)
  E3 no harm     every low_trust model: the negative-control rule (gates._control_check) and xbase v1's pooled mAP
                 after - before >= -max_map_drop_points at every probed age where the correction moves boxes
  E4 clock       fix0 models (planted 0): lead < max_lead_fix0_ms; every model planted above 0: lead > 0 with the
                 interval of sync_lag_det_ms below 0 (gates._lead_check, roles fix0 and fix2)
  E5 delay       E5.cells: mu_hat within E5.tolerance_ms of planted frames x frame_ms (gates._delay_check); the other
                 fixed-age models are reported, not counted
  E6 speed       every frame_anchored model: the mean over ages a = ceil(mu) + 1 .. 4 of mAP(v1_lsw) - mAP(v1) (xbase
                 minus_v1 of v1_lsw, default filter) above 0
  E7 mechanism   Kendall tau-b between planted frames and the label-free lambda_hat (iv, k = 1, fast) over the
                 fixed-age models
                 with a finite value (at least E7.min_models): below 0 with the exact one-sided permutation p <
                 alpha. (The v8 run read lambda_hat.k1, a key xcal.json lacks: E7 came out insufficient; fixed 11-29.)
Verdict: CONFIRMED when E1-E4 pass, NOT_CONFIRMED when one of them fails, else INSUFFICIENT; E5-E7 are secondary.
numpy-free, Python 3.8 compatible; xcal.gates only.
"""
import math

from . import gates as _G

SCHEMA = "xconfirm.v1"
CORE = ("E1", "E2", "E3", "E4")
SECONDARY = ("E5", "E6", "E7")
NAN = float("nan")


def kendall_tau_b(x, y):
    """Kendall's tau-b of paired values (ties allowed); nan without a usable pair."""
    nc = nd = tx = ty = 0
    n = len(x)
    for i in range(n):
        for j in range(i + 1, n):
            dx, dy = x[i] - x[j], y[i] - y[j]
            if dx == 0 and dy == 0:
                continue
            if dx == 0:
                tx += 1
            elif dy == 0:
                ty += 1
            elif dx * dy > 0:
                nc += 1
            else:
                nd += 1
    den = math.sqrt(float(nc + nd + ty) * float(nc + nd + tx))
    return (nc - nd) / den if den > 0 else NAN


def _multiset_perms(items):
    """Every distinct ordering of a multiset (as lists)."""
    counts = {}
    for v in items:
        counts[v] = counts.get(v, 0) + 1
    keys = sorted(counts)
    out, cur = [], []

    def rec():
        if len(cur) == len(items):
            out.append(list(cur))
            return
        for k in keys:
            if counts[k]:
                counts[k] -= 1
                cur.append(k)
                rec()
                cur.pop()
                counts[k] += 1
    rec()
    return out


def kendall_exact_less(x, y):
    """(tau_b, one-sided p of tau_b <= observed) over every distinct reassignment of the x values to the y values."""
    tau = kendall_tau_b(x, y)
    if not math.isfinite(tau):
        return tau, NAN
    perms = _multiset_perms(list(x))
    hits = sum(1 for p in perms if kendall_tau_b(p, y) <= tau + 1e-12)
    return tau, hits / float(len(perms))


def _xbase_states(xbase_doc, cell):
    d = ((xbase_doc or {}).get("cells") or {}).get(cell) or {}
    return ((d.get("filters") or {}).get("default") or {}).get("ages") or {}


def _rec(endpoint, cell, status, reason, **kw):
    r = {"endpoint": endpoint, "cell": cell, "status": status, "passed": status == "pass", "reason": reason}
    r.update(kw)
    return r


def _map_check(cell, xbase_doc, mu, max_drop):
    ages = _xbase_states(xbase_doc, cell)
    if not ages:
        return _rec("E3", cell, "insufficient", "E3 mAP {}: no xbase result: insufficient".format(cell))
    worst, seen = None, []
    for a, blk in sorted(ages.items(), key=lambda kv: int(kv[0])):
        if abs(int(a) - float(mu)) < 1e-9:
            continue
        iv = ((((blk.get("states") or {}).get("v1") or {}).get("mAP") or {}).get("after_minus_before")) or {}
        est = iv.get("est")
        if est is None or not math.isfinite(float(est)):
            return _rec("E3", cell, "insufficient", "E3 mAP {} age {}: no v1 change: insufficient".format(cell, a))
        seen.append((int(a), 100.0 * float(est)))
        worst = 100.0 * float(est) if worst is None else min(worst, 100.0 * float(est))
    if worst is None:
        return _rec("E3", cell, "insufficient", "E3 mAP {}: no corrected age: insufficient".format(cell))
    ok = worst >= -float(max_drop)
    return _rec("E3", cell, "pass" if ok else "fail", "E3 mAP {}: v1 after - before per age {} points, smallest {:.2f} "
                "{} -{:g}: {}".format(cell, seen, worst, ">=" if ok else "<", max_drop, "pass" if ok else "fail"),
                changes_points=seen)


def _speed_check(cell, xbase_doc, mu):
    ages = _xbase_states(xbase_doc, cell)
    first = int(math.ceil(float(mu) - 1e-9)) + 1
    diffs = []
    for a in range(first, 5):
        blk = ages.get(str(a)) or {}
        iv = ((((blk.get("states") or {}).get("v1_lsw") or {}).get("mAP") or {}).get("minus_v1")) or {}
        est = iv.get("est")
        if est is None or not math.isfinite(float(est)):
            return _rec("E6", cell, "insufficient", "E6 {} age {}: no v1_lsw - v1: insufficient".format(cell, a))
        diffs.append((a, 100.0 * float(est)))
    if not diffs:
        return _rec("E6", cell, "insufficient", "E6 {}: no stale age above mu: insufficient".format(cell))
    mean = sum(d for _, d in diffs) / len(diffs)
    ok = mean > 0
    return _rec("E6", cell, "pass" if ok else "fail", "E6 {}: mAP(v1_lsw) - mAP(v1) per age {} points, mean {:.2f}: "
                "{}".format(cell, diffs, mean, "pass" if ok else "fail"), mean_points=mean, diffs_points=diffs)


def evaluate(xcal_doc, xbase_doc, criteria):
    """Endpoint records and verdict of confirm_v3 (module docstring). ValueError for a missing or malformed block."""
    blk = criteria.get("confirm_v3")
    if not isinstance(blk, dict):
        raise ValueError("the criteria have no confirm_v3 block")
    level = float(criteria["statistics"]["level"])
    cells = (xcal_doc or {}).get("cells") or {}
    planted = dict((str(c), float(v)) for c, v in (blk.get("planted_frames") or {}).items())
    mixed = dict((str(c), float(v)) for c, v in (blk.get("mixed") or {}).items())
    mu_map = dict(planted)
    mu_map.update(mixed)
    groups = blk.get("groups") or {}
    fa, lt = list(groups.get("frame_anchored") or []), list(groups.get("low_trust") or [])
    ep = blk.get("endpoints") or {}
    frame_ms = float(blk["frame_ms"])
    out = {}
    e1 = ep["E1_trust"]
    out["E1"] = [_G._trust_check(c, c, cells, k, level, float(e1["tolerance"]), float("inf"), float(e1["min_rows"]))
                 for c in fa for k in e1["ks"]]
    e2 = ep["E2_correction"]
    out["E2"] = [_G._correction_check(c, c, cells, level, float(e2["min_R"]), float(e2["min_R_lo"]),
                                      float(e2["min_rms_reduction"]), 0.30, mu_map) for c in fa]
    e3 = ep["E3_no_harm"]
    e3r = []
    for c in lt:
        e3r.append(_G._control_check(c, cells, float(e3["max_rms_ratio"]), float(e3["max_bias_increase_ms"]), mu_map))
        e3r.append(_map_check(c, xbase_doc, mu_map.get(c, 0.0), float(e3["max_map_drop_points"])))
    out["E3"] = e3r
    e4 = ep["E4_clock"]
    g3 = {"max_lead_fix0_ms": float(e4["max_lead_fix0_ms"]), "min_lead_fix2_ms": 0.0, "fix2_ci_below_zero": True}
    out["E4"] = [_G._lead_check("fix0" if planted[c] == 0 else "fix2", c, cells, level, g3) for c in sorted(planted)]
    e5 = ep["E5_delay"]
    pl_ms = dict((c, v * frame_ms) for c, v in planted.items())
    out["E5"] = [_G._delay_check(c, c, cells, pl_ms, level, float(e5["tolerance_ms"])) for c in e5["cells"]]
    out["E5_reported"] = [_G._delay_check(c, c, cells, pl_ms, level, float(e5["tolerance_ms"]))
                          for c in sorted(planted) if c not in e5["cells"]]
    out["E6"] = [_speed_check(c, xbase_doc, mu_map.get(c, 0.0)) for c in fa]
    e7 = ep["E7_mechanism"]
    xs, ys, used = [], [], []
    for c in sorted(planted):
        lh = (cells.get(c) or {}).get("lambda_hat") or {}
        v = ((((lh.get("iv") or {}).get("k1") or {}).get("fast")) or {}).get("est")  # xcal.json: iv -> k1 -> fast
        if v is not None and math.isfinite(float(v)):
            xs.append(planted[c])
            ys.append(float(v))
            used.append(c)
    if len(xs) < int(e7.get("min_models", 6)):
        out["E7"] = [_rec("E7", None, "insufficient", "E7: {} fixed-age models with lambda_hat at k = 1, fewer than "
                                                       "{}: insufficient".format(len(xs), e7.get("min_models", 6)))]
    else:
        tau, p = kendall_exact_less(xs, ys)
        ok = math.isfinite(tau) and tau < 0 and p < float(e7["alpha"])
        out["E7"] = [_rec("E7", used, "pass" if ok else "fail", "E7: Kendall tau-b {:.3f} between planted frames and "
                          "lambda_hat (k = 1) over {} models, exact one-sided p {:.4f} (alpha {:g}): {}".format(
                              tau, len(xs), p, float(e7["alpha"]), "pass" if ok else "fail"),
                          tau_b=tau, p_one_sided=p, planted=xs, lambda_hat_k1=ys)]
    status = dict((k, _G._aggregate(out[k])) for k in CORE + SECONDARY)
    core = [status[k] for k in CORE]
    verdict = "NOT_CONFIRMED" if "fail" in core else ("CONFIRMED" if all(s == "pass" for s in core) else
                                                      "INSUFFICIENT")
    return {"schema": SCHEMA, "status": status, "verdict": verdict, "endpoints": out,
            "rule": blk.get("verdict"), "cells": {"frame_anchored": fa, "low_trust": lt}}
