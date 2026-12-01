"""Analysis C3 (2026-12-01): does a camera path into the bird's-eye-view map make a camera-LiDAR detector lean on the
camera where LiDAR is sparse? UniTR+LSS (UniTR with an LSS camera-to-BEV branch) against UniTR (analysis C2) on the same
nuScenes val keyframes and arms (criteria block c3_unitr_lss; xscripts/xc3_run.py).

Readouts, rows, matching and intervals are those of xcal/c1.py under the block's match, rows and strata. paired(): on
the scenes both models hold (paired by scene token), per stale camera arm the label trust of each model and their
difference, and for cam3 the label trust of objects with 1 to 9 LiDAR points minus that of objects with 200 or more for
each model and the difference between the models; per-scene sums, delete-one-scene jackknife-t. Endpoints: C3-1, that
paired difference (UniTR+LSS minus UniTR) with its interval above 0; C3-2, UniTR+LSS's own cam3 difference with its
interval above 0 (the rule of C1-3 and C2-3); C3-3 to C3-8 give C2-1, C2-2, C2-4, C2-5, C2-6 and C2-7 on UniTR+LSS.
Verdict: SUPPORTED when C3-1 and C3-2 hold. numpy only, Python 3.8.
"""
from p11 import stats as _st
from xcal import c1 as C1
from xcal import c2 as C2

SCHEMA = "xc3.v1"
MODEL = "unitr_lss"
CAMS = ("cam1", "cam2", "cam3")
CORE = ("C3-1", "C3-2")
FROM_C2 = (("C2-3", "C3-2"), ("C2-1", "C3-3"), ("C2-2", "C3-4"), ("C2-4", "C3-5"), ("C2-5", "C3-6"), ("C2-6", "C3-7"),
           ("C2-7", "C3-8"))


def _strip(j):
    return dict((k, j.get(k)) for k in ("est", "lo", "hi", "se", "R", "status"))


def paired(lss, base, spec, level, arms=CAMS):
    """Camera trust of UniTR+LSS (lss) and UniTR (base) on the scenes both hold, and their paired differences."""
    bmap = dict((sc["scene"], sc) for sc in base)
    pairs = [(sc, bmap[sc["scene"]]) for sc in lss if sc["scene"] in bmap]
    sl = [C1.scene_sums(a, spec, arms) for a, _ in pairs]
    sb = [C1.scene_sums(b, spec, arms) for _, b in pairs]
    out = dict(scenes=len(pairs), scenes_lss=len(lss), scenes_base=len(base))
    for arm in arms:
        rows = [(x[arm], y[arm]) for x, y in zip(sl, sb) if arm in x and arm in y]
        s = {"nl": [x["lab_num"] for x, _ in rows], "dl": [x["lab_den"] for x, _ in rows],
             "nb": [y["lab_num"] for _, y in rows], "db": [y["lab_den"] for _, y in rows]}
        out[arm] = dict(lss=_strip(_st.jackknife_t(s, lambda t: t["nl"] / t["dl"], level=level)),
                        base=_strip(_st.jackknife_t(s, lambda t: t["nb"] / t["db"], level=level)),
                        diff=_strip(_st.jackknife_t(s, lambda t: t["nl"] / t["dl"] - t["nb"] / t["db"], level=level)),
                        rows_lss=int(sum(x["lab_n"] for x, _ in rows)), rows_base=int(sum(y["lab_n"] for _, y in rows)))
    last = len(spec["strata"]["npts_edges"]) - 1
    rows = [(x["cam3"], y["cam3"]) for x, y in zip(sl, sb) if "cam3" in x and "cam3" in y]
    s = {}
    for tag, k in (("l", 0), ("b", 1)):
        s["n0" + tag] = [r[k]["npts_num"][0] for r in rows]
        s["d0" + tag] = [r[k]["npts_den"][0] for r in rows]
        s["n1" + tag] = [r[k]["npts_num"][last] for r in rows]
        s["d1" + tag] = [r[k]["npts_den"][last] for r in rows]

    def smd(t, tag):
        return t["n0" + tag] / t["d0" + tag] - t["n1" + tag] / t["d1" + tag]

    out["cam3_sparse_minus_dense"] = dict(
        lss=_strip(_st.jackknife_t(s, lambda t: smd(t, "l"), level=level)),
        base=_strip(_st.jackknife_t(s, lambda t: smd(t, "b"), level=level)),
        diff=_strip(_st.jackknife_t(s, lambda t: smd(t, "l") - smd(t, "b"), level=level)))
    return out


def endpoints_c3(res, metrics, spec, pair):
    """C3-1 to C3-8 of block c3_unitr_lss from UniTR+LSS's model result (c1.model_result), its nuScenes metrics
    {arm|state: {...}} and paired(): dict(endpoints, verdict)."""
    c2 = C2.endpoints_c2(res, metrics, spec)["endpoints"]
    e = dict((new, c2[old]) for old, new in FROM_C2)
    d = (pair or {}).get("cam3_sparse_minus_dense") or {}
    diff = d.get("diff") or {}
    e["C3-1"] = dict(passed=bool(diff.get("lo") is not None and diff["lo"] > 0), paired_difference=diff,
                     unitr_lss=d.get("lss"), unitr=d.get("base"), scenes=(pair or {}).get("scenes"))
    e = dict((k, e[k]) for k in sorted(e))
    core = all(e[k]["passed"] for k in CORE)
    return dict(endpoints=e, verdict="SUPPORTED" if core else "NOT_SUPPORTED")
