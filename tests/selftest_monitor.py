"""Self-test of the AP helpers of xcal/monitor.py: the dataset settings, the frame-age scenarios and exact merging
of per-recording AP tables (merged tables give the same AP as one match_tables call over all items).

Run: P11_LOCAL_TEST=1 python tests/selftest_monitor.py <tmpdir>   (numpy and PyYAML only; no detector, no torch)
Writes only below <tmpdir>.
"""
import ast
import importlib
import importlib.util
import os
import py_compile
import sys

import numpy as np
import yaml

CODE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, CODE)
from p11 import apeval  # noqa: E402
from tests import synth  # noqa: E402

FILES = ("xcal/monitor.py", "tests/selftest_monitor.py")
FAILS = []


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + ("  ({})".format(info) if info else ""), flush=True)
    if not cond:
        FAILS.append(name)


def load_monitor():
    """xcal.monitor as a package import; by file path when xcal/__init__.py is not there."""
    try:
        return importlib.import_module("xcal.monitor")
    except ImportError:
        spec = importlib.util.spec_from_file_location("xcal_monitor", os.path.join(CODE, "xcal", "monitor.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod


M = load_monitor()
CRITERIA = yaml.safe_load(open(os.path.join(CODE, "config", "xcal_criteria.yaml"), encoding="utf-8"))


# --------------------------------------------------------------------------------------------- unit checks
def test_compile(tmp):
    ok, bad = True, []
    for rel in FILES:
        path = os.path.join(CODE, rel)
        try:
            py_compile.compile(path, cfile=os.path.join(tmp, "_pyc", rel.replace("/", "_") + "c"), doraise=True)
            with open(path, encoding="utf-8") as f:
                ast.parse(f.read(), feature_version=(3, 8))
        except Exception as e:  # noqa: BLE001
            ok = False
            bad.append("{}: {}".format(rel, e))
    check("py_compile and Python 3.8 grammar of the monitor files", ok, "; ".join(bad))


def test_settings():
    st = M.settings(CRITERIA, "pku")
    sd = M.settings(CRITERIA, "dsec")
    check("settings: label IoU from label.association.fallback_iou, AP size filter per dataset",
          st["label_match_iou"] == 0.5 == CRITERIA["label"]["association"]["fallback_iou"]
          and st["ap_filter"] == M.AP_FILTER["pku"] and sd["ap_filter"]["min_diag"] == 30.0)


def test_scenarios():
    keys = lambda ages: [k for k, _, _ in M.scenarios(ages)]  # noqa: E731
    all8 = ["m1_L0", "m1_L1", "m2_L0", "m2_L1", "m3_L0", "m3_L1", "m4_L0", "m4_L1"]
    check("scenarios with lags 1..4: all eight (max age 4 = L + m - 1 allowed)", keys([0, 1, 2, 3, 4]) == all8)
    check("scenarios with lags 1..3: m4_L1 (age 4) dropped", keys([0, 1, 2, 3]) == all8[:7])
    check("scenarios with lag 1 only", keys([0, 1]) == ["m1_L0", "m1_L1", "m2_L0"])
    check("scenarios with lags 1, 2", keys([0, 1, 2]) == ["m1_L0", "m1_L1", "m2_L0", "m2_L1", "m3_L0"])
    check("scenario needs every age of its mixture (lag 2 missing)", keys([0, 1, 3]) == ["m1_L0", "m1_L1", "m2_L0"])


def test_merge(tmp):
    shards = synth.synth_cell("mrg", 3, 41, n_obj=6, T=40, arms=("sync", "lag"), ks=(1, 2), with_dets=True)
    shards.sort(key=lambda s: s["meta"]["rec"])
    st = M.settings(CRITERIA, "pku")
    scen = M.scenarios([0, 1, 2])
    per = [M.ap_tables(sh, [1, 2], st, scen)[0] for sh in shards]
    passes = [("sync", 0), ("lag", 1), ("lag", 2)]
    common = apeval.common_frames(shards, passes)
    ok_all, info = True, []
    for key, (arm, k) in (("age0", ("sync", 0)), ("age2", ("lag", 2))):
        items = apeval.image_items(shards, arm, k, frames=common, ap_filter=st["ap_filter"])
        single = apeval.match_tables(items, 3)
        merged = M.merge_tables([p[key] for p in per])
        for w in (None, {single["recs"][1]: 0.0}):
            a1, a2 = apeval.ap_from_tables(single, w), apeval.ap_from_tables(merged, w)
            same = all(a1[m] == a2[m] for m in ("mAP", "AP50", "AP75")) and a1["per_class"] == a2["per_class"] \
                and a1["n_images"] == a2["n_images"] and a1["n_gt"] == a2["n_gt"]
            ok_all &= bool(same)
            info.append("{} {}: {:.6f} {:.6f}".format(key, "loo" if w else "full", a1["mAP"], a2["mAP"]))
    scores = np.concatenate([sh["det_score"][(sh["det_arm"] == 0) & (sh["det_score"] > 0.5)] for sh in shards])
    check("merged per-recording AP tables equal one match_tables call (also with ties and a zero weight)",
          ok_all and len(np.unique(scores)) == 1, "; ".join(info))
    mixed = M.merge_tables([p["m2_L0"] for p in per])
    check("scenario tables merge and score", np.isfinite(apeval.ap_from_tables(mixed)["mAP"]))


def main(tmp):
    os.makedirs(tmp, exist_ok=True)
    test_compile(tmp)
    test_settings()
    test_scenarios()
    test_merge(tmp)
    print("SELFTEST monitor", "FAILED: " + ", ".join(FAILS) if FAILS else "ALL PASSED", flush=True)
    return 1 if FAILS else 0


if __name__ == "__main__":
    os.environ.setdefault("P11_LOCAL_TEST", "1")
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "."))
