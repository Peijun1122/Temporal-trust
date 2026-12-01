"""Analysis C2 (2026-12-01): the trust of a second camera-LiDAR detector, UniTR, in each sensor when one input is stale
(nuScenes val; criteria block c2_unitr; xscripts/xc2_run.py; the shards come from hosts/unitr/probe_unitr.py in the
shard format of analysis C1).

Readouts, rows, matching, intervals, corrections and centre errors are those of xcal/c1.py under the block's match, rows
and strata (c2_unitr takes them from c1_v2). Endpoints: C2-1 to C2-4, C2-6 and C2-7 are C1-1 to C1-4, C1-6 and C1-7 of
c1.endpoints evaluated on UniTR, with the C1 thresholds; C2-5 is new: the label trust in the stale camera and in the
stale LiDAR at about 250 ms (arms cam3 and lidar5) add up to one within 0.10 (the label-free sum is reported with it).
Verdict: SUPPORTED when C2-1 to C2-5 hold; C2-6 and C2-7 are reported with it. numpy only, Python 3.8.
"""
import math

from xcal import c1 as C1

SCHEMA = "xc2.v1"
MODEL = "unitr"
SHARES_TOL = 0.10
CORE = ("C2-1", "C2-2", "C2-3", "C2-4", "C2-5")
FROM_C1 = (("C1-1", "C2-1"), ("C1-2", "C2-2"), ("C1-3", "C2-3"), ("C1-4", "C2-4"), ("C1-6", "C2-6"), ("C1-7", "C2-7"))
NAN = float("nan")


def _est(res, arm, key="lambda_lab"):
    try:
        v = res[arm][key]["est"]
        return float(v) if v is not None else NAN
    except (KeyError, TypeError):
        return NAN


def endpoints_c2(res, metrics, spec):
    """C2-1 to C2-7 of block c2_unitr from UniTR's model result (c1.model_result) and its nuScenes metrics
    {arm|state: {...}}: dict(endpoints, verdict)."""
    base = C1.endpoints(res, {}, {"fusion": metrics or {}}, spec)["endpoints"]
    e = dict((new, base[old]) for old, new in FROM_C1)
    lab = _est(res, "cam3") + _est(res, "lidar5")
    hat = _est(res, "cam3", "lambda_hat") + _est(res, "lidar5", "lambda_hat")
    e["C2-5"] = dict(passed=bool(math.isfinite(lab) and abs(lab - 1.0) <= SHARES_TOL), cam3_plus_lidar5=lab,
                     cam3=_est(res, "cam3"), lidar5=_est(res, "lidar5"), tol=SHARES_TOL,
                     cam3_plus_lidar5_label_free=hat)
    e = dict((k, e[k]) for k in sorted(e))
    core = all(e[k]["passed"] for k in CORE)
    return dict(endpoints=e, verdict="SUPPORTED" if core else "NOT_SUPPORTED")
