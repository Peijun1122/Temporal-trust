"""Self-test of the configuration (WP32): config/cells.yaml, config/analysis.yaml and config/training.yaml against the
implementation contract (sections 3.4, 6 and 7) and the preregistration's cell list and claim table.

Run: P11_LOCAL_TEST=1 python tests/selftest_config.py <tmpdir>   (standard library, numpy and yaml only)
"""
import math
import os
import re
import sys

import yaml

CODE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, CODE)
from p11 import schema  # noqa: E402

FAILS = []

ANCHOR_CELLS = {"era_pku_ft", "era_pku_ft_s1", "era_pku_ft_s2", "faod_pku_ts_ft", "cafr_pku_s0", "cafr_pku_s1",
                "cafr_pku_s2", "cafr_dsecdet_ft", "cafr_dsec", "era_dsec_hr_ft"}
REGISTRATION_KEYS = (
    "frozen", "osf_id", "frozen_at", "min_rho", "smallest_latency_ms", "identity_ce_max", "kappa_margin",
    "spread_ratio_max", "paste_app_max", "bias_share_min", "testability_lambda_shift_min", "ap75_gain_min",
    "overall_ap_drop_max", "c2_min_ms", "averages_hide_band", "low_disp_band", "most_objects_share", "accel_k_sigma",
    "h4_min_objects", "h4_min_recordings", "h3_min_objects", "h3_se_max", "pe6_se_max", "pe6_lambda0_max_shift",
    "pe6_coverage", "min_objects", "rho_hat", "shared_weights", "power", "alpha_one_sided", "alpha_tost", "bootstrap",
    "seed", "n_folds", "pedestrian_class", "ap_filter",
    # Phase-0 values
    "strata", "lambda_bin_edges", "h3_bins", "size_terciles", "pe6_bin_edges", "pe6_coverage_ok", "h4_bins",
    "sigma_j", "kappa_factor", "k1_excluded", "sparse_events_q25", "gate_a", "h3_demoted", "power_table",
    # post-registration values
    "gate_u", "pe6_demoted", "phase2_hashes", "blind")
FIXED = {"min_rho": 0.10, "smallest_latency_ms": 10.0, "identity_ce_max": 0.05, "kappa_margin": [0.8, 1.25],
         "spread_ratio_max": 1.10, "paste_app_max": 0.2, "bias_share_min": 0.8, "testability_lambda_shift_min": 0.10,
         "ap75_gain_min": 1.0, "overall_ap_drop_max": 0.3, "c2_min_ms": 10.0, "averages_hide_band": 1.0,
         "low_disp_band": 0.10, "most_objects_share": 0.5, "accel_k_sigma": 3.0, "h4_min_objects": 200,
         "h4_min_recordings": 5, "h3_min_objects": 50, "h3_se_max": 0.07, "pe6_se_max": 0.07,
         "pe6_lambda0_max_shift": 0.2, "min_objects": 20, "alpha_one_sided": 0.025, "alpha_tost": 0.05,
         "bootstrap": 2000, "seed": 20261124, "n_folds": 5, "shared_weights": [0.0, 0.25, 0.5, 0.75, 1.0]}
ENDPOINT_ORDER = ["PE1", "H6", "PE7", "S1", "PE2", "PE3", "PE8", "PE6", "PE5", "PE4", "S2", "C1", "C2", "EM", "R1",
                  "STITCH", "SEC_B", "SEC_PE7"]
SEQUENCE = {"PE1": 1, "PE4": 2, "C1": 3, "C2": 4, "R1": 5}
CLAIM_IDS = (["T1"] + ["A{}".format(i) for i in range(1, 11)] + ["I{}".format(i) for i in range(1, 15)]
             + ["U1", "U2", "U3"])
PARTS = {"S3", "S4", "S5"}
BANNED = ("robust", "crucial", "pivotal", "vital", "comprehensive", "may", "might", "suggest", "suggests",
          "moreover", "furthermore", "additionally", "very", "simply", "just", "assumption", "assume", "novel",
          "eliminates", "resolves", "braking distance", "e.g.", "i.e.", "for example", "for instance", "such as",
          "in order to")
STRATA_KEYS = {"pku", "dsec", "dsec_det640", "dsec_tomy", "dsec_dagr"}
# Phase-0 values (copied from phase0.json on 2026-11-26) are checked for structure, not pinned
H4_START = [0.1, 0.25, 0.5, 0.75, 1.0, 1.5]   # P0-5 start edges (scripts/phase0_counts.py H4_START)
GATE_A_VERSIONS = {("fast", "latency"), ("fast_or_small", "latency"), ("fast_or_small", "lambda_interval")}  # P0-12
P0_BLOCKS = ("strata", "lambda_bin_edges", "h3_bins", "size_terciles", "pe6_bin_edges", "pe6_coverage_ok", "h4_bins",
             "sigma_j", "kappa_factor", "kappa_factor_cell", "k1_excluded", "sparse_events_q25", "gate_a", "h3_demoted")


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _ascending(e):
    return all(a < b for a, b in zip(e, e[1:]))


def _nulls(x, path=""):
    """Paths of null values (a missing block is null); merged_from only records the P0-6 merge and is skipped."""
    if x is None:
        return [path]
    if isinstance(x, dict):
        return [p for k, v in x.items() if k != "merged_from" for p in _nulls(v, "{}.{}".format(path, k).lstrip("."))]
    if isinstance(x, list):
        return [p for i, v in enumerate(x) for p in _nulls(v, "{}[{}]".format(path, i))]
    return []


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  ({info})" if info else ""))
    if not cond:
        FAILS.append(name)


def load(name):
    with open(os.path.join(CODE, "config", name), encoding="utf-8") as f:
        return yaml.safe_load(f)


def arg_value(args, flag):
    args = [str(a) for a in args]
    return args[args.index(flag) + 1] if flag in args else None


def endpoint_cells(spec):
    """Every cell name an endpoint spec refers to."""
    out = set()

    def lst(x):  # a name, a list of names or a mapping label -> name (C2 secondary_cells: {faod: faod_pku_ts_ft})
        if isinstance(x, dict):
            return [v for v in x.values() if isinstance(v, str)]
        return [x] if isinstance(x, str) else list(x or [])
    for key in ("cell", "fallback", "must_hold_on", "label_cell", "class_threshold_cell", "check_rule_cell"):
        if spec.get(key):
            out |= set(lst(spec[key]))
    for key in ("cells", "sensitivity", "check_cells", "secondary_cells"):
        out |= set(lst(spec.get(key)))
    desc = spec.get("descriptive")
    if isinstance(desc, dict):
        out |= set(lst(desc.get("cells")))
    elif desc:
        out |= set(lst(desc))
    for block in ("detectors", "rho_loc_detectors"):
        for d in (spec.get(block) or {}).values():
            out |= set(lst(d.get("cells")))
            out |= set(lst(d.get("fallback")))
            if isinstance(d.get("extra"), dict):
                out |= set(lst(d["extra"].get("cells")))
    for v in (spec.get("control_cells") or {}).values():
        out |= set(lst(v))
    if isinstance(spec.get("contrast"), dict):
        out |= {spec["contrast"]["a"], spec["contrast"]["b"]}
    return out


def main(tmp):
    os.makedirs(tmp, exist_ok=True)
    cells_cfg, ana, train = load("cells.yaml"), load("analysis.yaml"), load("training.yaml")
    check("the three configuration files load", all(isinstance(x, dict) for x in (cells_cfg, ana, train)))
    cells = cells_cfg["cells"]
    view = ana["cells"]
    reg = ana["registration"]

    # cells: both views, dataset and host agree; no FlexEvent or FlexFuse cell
    check("every analysis cell exists in cells.yaml and vice versa", set(cells) == set(view),
          str(sorted(set(cells) ^ set(view))))
    same = [c for c in cells if c in view and (cells[c]["dataset"] != view[c]["dataset"]
                                                or cells[c]["host"] != view[c]["host"])]
    check("dataset and host agree between the two views", not same, str(same))
    flex = [c for c in cells if re.search(r"flex_?(event|fuse)", c, re.I)]
    check("no FlexEvent or FlexFuse cell", not flex, str(flex))
    check("faod_pku_align_persist is removed (not in the registered design)", "faod_pku_align_persist" not in cells)
    keys6 = ("host", "dataset", "data", "ckpt", "args", "core", "phase", "count_cell", "training", "acceptance")
    miss = ["{}.{}".format(c, k) for c in cells for k in keys6 if k not in cells[c]]
    check("every cell has the keys of contract 6.2", not miss, str(miss[:6]))
    check("every cell's dataset has a strata key", all(cells[c]["dataset"] in STRATA_KEYS for c in cells))
    check("count cells exist", all(cells[c]["count_cell"] in cells for c in cells))
    for k in ("faod_python", "frn_python", "dagr_python", "p11_root", "era_root", "base_python"):
        check("paths.{} is set".format(k), bool(cells_cfg["paths"].get(k)))

    # arms in args
    bad, ew, anc = [], [], []
    for c, v in cells.items():
        arms = arg_value(v["args"], "--arms")
        names = arms.split(",") if arms else []
        bad += ["{}:{}".format(c, a) for a in names if a not in schema.ARMS]
        if "events_withheld" in names:
            ew.append(c)
        if "--anchors" in [str(a) for a in v["args"]]:
            anc.append(c)
            if "withheld" not in names:
                bad.append("{}: --anchors without a withheld arm".format(c))
        if view.get(c, {}).get("mode") == "persistent" and arg_value(v["args"], "--mode") != "persistent":
            bad.append("{}: persistent view without --mode persistent".format(c))
    check("arms in args are valid ARMS names", not bad, str(bad))
    check("events_withheld only on era_pku_ft and cafr_pku_s0", sorted(ew) == ["cafr_pku_s0", "era_pku_ft"], str(ew))
    check("every --anchors cell is in the anchor list of contract 3.4", set(anc) <= ANCHOR_CELLS
          and set(anc) == ANCHOR_CELLS, str(sorted(set(anc) ^ ANCHOR_CELLS)))
    era_ks = [c for c, v in cells.items() if v["dataset"] != "pku" and arg_value(v["args"], "--ks") not in ("1,2,3",)]
    check("DSEC cells use lags 1-3", not era_ks, str(era_ks))

    # phase0, try_sync, pilot
    check("phase0.counts cells exist", all(c in cells for c in cells_cfg["phase0"]["counts"]))
    check("phase0.counts lists the seven count cells",
          set(cells_cfg["phase0"]["counts"]) == {"era_pku_s0", "era_dsec_hr", "faod_pku_ts", "cafr_pku_s0",
                                                 "cafr_dsecdet_ft", "cafr_dsec", "dagr_dsec"})
    sync_only = all(arg_value(a, "--arms") == "sync" for a in cells_cfg["phase0"]["sync"].values())
    check("phase0.sync runs are sync-only", sync_only)
    ts = cells_cfg["try_sync"]
    ok = set(ts) == {"era_pku_s0", "era_dsec_hr", "faod_pku_ts"} and arg_value(ts["era_pku_s0"], "--arms") == "sync" \
        and arg_value(ts["faod_pku_ts"], "--arms") == "sync" and arg_value(ts["era_dsec_hr"], "--arms") == "sync,lag" \
        and arg_value(ts["era_dsec_hr"], "--ks") == "1"
    check("try_sync: sync only, ERA-Det DSEC also lag 1", ok)
    pl = cells_cfg["pilot"]
    check("pilot: era_pku_s0 fold 0 of 5, projection, 0.07", pl["cell"] == "era_pku_s0" and pl["fold"] == 0
          and pl["n_folds"] == 5 and pl["mode"] == "projection" and pl["se_log_kappa_max"] == 0.07)

    # acceptance and training references
    probs = []
    for c, v in cells.items():
        acc = v.get("acceptance")
        if not acc:
            continue
        if "ref_value" in acc:
            probs += [] if (acc["ref_value"] == 41.9 and acc["tolerance"] == 1.0 and acc["arm"] == "lag"
                            and acc["k"] == 1) else ["{}: reference value".format(c)]
            continue
        rc = acc.get("reference_cell")
        if rc is not None and rc not in cells:
            probs.append("{}: reference {}".format(c, rc))
        if acc.get("metric") not in ("mAP", "AP50") or acc.get("on_fail") not in ("probe", "skip"):
            probs.append("{}: metric or on_fail".format(c))
        if rc is not None and (acc.get("max_drop") != 1.0 or acc.get("reference_root") not in ("phase0/sync", "accept")):
            probs.append("{}: max_drop or reference_root".format(c))
    check("acceptance rules reference existing cells with registered values (DAGr: 41.9 within 1.0)", not probs,
          str(probs))
    check("era_pku_ft and cafr_dsecdet_ft keep their PE5 role after a failed acceptance",
          cells["era_pku_ft"]["acceptance"]["on_fail"] == "probe"
          and cells["cafr_dsecdet_ft"]["acceptance"]["on_fail"] == "probe")
    tr_refs = sorted({v["training"] for v in cells.values() if v.get("training")})
    check("training entries referenced by cells exist", all(t in train for t in tr_refs), str(tr_refs))
    tkeys = ("host", "dataset", "seeds", "init", "p_frame", "p_events", "exclusive", "run_dir", "export")
    tmiss = ["{}.{}".format(e, k) for e, v in train.items() for k in tkeys if k not in v]
    tmiss += [e for e, v in train.items() if not any(k in v for k in ("max_steps", "epochs", "max_iters"))]
    check("training entries carry the keys of contract 6.3", not tmiss, str(tmiss))
    check("dropout p = 0.15 for frames and events, exclusive, in every entry",
          all(v["p_frame"] == 0.15 and v["p_events"] == 0.15 and v["exclusive"] is True for v in train.values()))
    reg_sched = train["era_pku_ft"]["max_steps"] == 2000 and train["faod_pku_ts_ft"]["max_steps"] == 20000 \
        and train["faod_pku_ts_ft"]["batch"] == 4 and abs(train["faod_pku_ts_ft"]["lr"] - 5e-5) < 1e-12 \
        and train["faod_pku_ts_ft"]["unpair_prob"] == 0.5 and train["cafr_pku"]["epochs"] == 20 \
        and train["cafr_pku"]["sod_stride"] == 5 and train["cafr_pku"]["seeds"] == [0, 1, 2] \
        and train["cafr_dsecdet_ft"]["gpu_hours_cap"] == 8
    check("registered schedules (2,000 / 20,000 steps, batch 4, 5e-5, Time Shift 0.5, 20 epochs at stride 5)", reg_sched)
    ss_ok = True
    for e, v in train.items():
        ss = v.get("stale_schedule")
        if ss:
            ss_ok &= len(ss["lags"]) == len(ss["probs"]) and abs(sum(ss["probs"]) - 1.0) < 1e-6 \
                and ss["lags"][0] == 0 and abs(ss["probs"][0] - 0.5) < 1e-12
    check("stale-frame schedules: age 0 with probability 0.5, probabilities sum to 1", ss_ok)
    check("CAFR schedules: 1..4 intervals on PKU-DAVIS-SOD, 1..3 on DSEC-Det",
          train["cafr_pku"]["stale_schedule"]["lags"] == [0, 1, 2, 3, 4]
          and train["cafr_dsecdet_ft"]["stale_schedule"]["lags"] == [0, 1, 2, 3])

    # registration block
    missing = [k for k in REGISTRATION_KEYS if k not in reg]
    check("every registration key of contract 7.1 is present", not missing, str(missing))
    wrong = [k for k, v in FIXED.items() if reg.get(k) != v]
    check("judgment margins hold the registered values", not wrong, str(wrong))
    # frozen locally on 2026-11-26 (the OSF registration is deferred): frozen with a date, osf_id still a string
    check("registration is frozen in the code tree, with its date", reg["frozen"] is True
          and isinstance(reg["frozen_at"], str) and reg["frozen_at"].startswith("2026-11-26")
          and isinstance(reg["osf_id"], str), (reg["frozen"], reg["frozen_at"], reg["osf_id"]))
    check("power rows: lambda 0.5, gate A 15 (12, 20) ms, gate B 2.0 points",
          reg["power"] == {"lambda_assumed": 0.5, "gate_a_true_ms": [15, 12, 20], "gate_b_true_points": 2.0})
    rh = reg["rho_hat"]
    check("rho-hat settings 0.3, 0.5, 0.05", rh["score_min"] == 0.3 and rh["iou_link"] == 0.5
          and rh["noise_floor_rho"] == 0.05 and "size_bin_edges" in rh)
    check("pedestrian classes", reg["pedestrian_class"] == {"pku": 1, "dsec": 1, "dsec_det640": 0, "dsec_tomy": 0,
                                                            "dsec_dagr": 1})
    used = {v["dataset"] for v in cells.values()}
    for key in ("ap_filter", "strata", "lambda_bin_edges", "sigma_j", "kappa_factor", "k1_excluded",
                "sparse_events_q25"):
        check("registration.{} covers every dataset of the cells".format(key), used <= set(reg[key]),
              str(sorted(used - set(reg[key]))))
    af = reg["ap_filter"]
    pop = {"min_side": 5, "min_diag": 0, "filter_dets": False}
    check("AP filters: population rule (5 px, ground truth only) on PKU-DAVIS-SOD and the 640 x 480 sets, ERA-Det DSEC 10/30, DAGr "
          "strict 10/15 without detection filter",
          af["dsec"] == {"min_side": 10, "min_diag": 30} and af["dsec_dagr"] == {"min_side": 10, "min_diag": 15,
                                                                             "strict": True, "filter_dets": False}
          and af["dsec_det640"] == pop and af["dsec_tomy"] == pop and af["pku"] == pop)
    st = reg["strata"]
    check("strata: the five strata keys, each with a fast threshold >= min_rho and a positive small size",
          set(st) == STRATA_KEYS and all(_num(v.get("fast_rho_per_interval")) and _num(v.get("small_size_px"))
                                         and v["fast_rho_per_interval"] >= reg["min_rho"] and v["small_size_px"] > 0
                                         for v in st.values()), str(sorted(set(st) ^ STRATA_KEYS)))
    check("640 x 480 label sets take the DSEC size doubled",
          st["dsec_det640"]["small_size_px"] == 2 * st["dsec"]["small_size_px"]
          and st["dsec_tomy"]["small_size_px"] == 2 * st["dsec"]["small_size_px"])
    edges_ok = all(all(a < b for a, b in zip(e, e[1:])) and e[0] > reg["min_rho"]
                   for e in reg["lambda_bin_edges"].values())
    check("lambda_bin_edges ascend above min_rho", edges_ok)
    pe6 = reg["pe6_bin_edges"]
    check("PE6 edges (deciles, 95th and 99th percentiles: at most 11 distinct values) ascend above min_rho; entries "
          "for pku, dsec_det640 and dsec", {"pku", "dsec_det640", "dsec"} <= set(pe6)
          and all(0 < len(e) <= 11 and _ascending(e) and e[0] > reg["min_rho"] for e in pe6.values()),
          str({k: len(e) for k, e in pe6.items()}))
    h4_bad = [k for k, h in reg["h4_bins"].items()
              if not (h["edges"] and h["edges"][0] == H4_START[0] and set(h["edges"]) <= set(H4_START)
                      and _ascending(h["edges"]) and h["B"] == len(h["edges"]))]
    check("PE8 bins: start edges 0.1 ... 1.5 merged downward (0.1 kept), B = number of lower bounds",
          "pku" in reg["h4_bins"] and not h4_bad, str(h4_bad))
    ga = reg["gate_a"]
    check("gate A: a P0-12 version (fast + latency, fast_or_small + latency or lambda_interval), power in [0, 1], "
          "passable true or false", (ga.get("stratum"), ga.get("statistic")) in GATE_A_VERSIONS
          and isinstance(ga.get("passable"), bool) and _num(ga.get("power")) and 0.0 <= ga["power"] <= 1.0, str(ga))
    h3 = reg["h3_bins"]["pku"]
    nb = len(h3["edges"]) + 1
    check("h3_bins.pku: P0-3 edges after the P0-6 merge, eligible [bin, k_short, k_long] within the bins, a weight per "
          "eligible bin", set(h3["edges"]) <= set(reg["lambda_bin_edges"]["pku"]) and _ascending(h3["edges"])
          and all(0 <= int(e[0]) < nb and 1 <= int(e[1]) < int(e[2]) for e in h3["eligible"])
          and {int(e[0]) for e in h3["eligible"]} <= {int(w) for w in h3["weights"]})
    flags = [reg["h3_demoted"], ga.get("passable")] + list(reg["pe6_coverage_ok"].values()) \
        + list(reg["k1_excluded"].values())
    check("Phase-0 flags are true or false (h3_demoted, gate_a.passable, pe6_coverage_ok, k1_excluded)",
          all(isinstance(f, bool) for f in flags))
    p0 = {k: reg.get(k) for k in P0_BLOCKS}
    p0["rho_hat.size_bin_edges"] = reg["rho_hat"].get("size_bin_edges")
    empty = _nulls(p0)
    check("Phase-0 values hold no null (a null changes a verdict or stops an endpoint)", not empty, str(empty[:6]))
    kfc = reg.get("kappa_factor_cell") or {}
    check("kappa_factor_cell names cells of cells.yaml, each with a pooled factor",
          all(c in cells and _num((v or {}).get("pooled")) for c, v in kfc.items()), str(sorted(set(kfc) - set(cells))))
    check("blind DAGr manifest path", reg["blind"]["dagr_dsec"]["manifest"].endswith(
        "blind_manifest_dagr_dsec.json"))

    # analysis view of the cells
    vkeys = ("dataset", "host", "mode", "aligned", "reference", "value_path", "persistent", "gate_a", "recalibration",
             "pool", "combination", "blind", "exploratory")
    vm = ["{}.{}".format(c, k) for c, v in view.items() for k in vkeys if k not in v]
    check("analysis view keys of contract 7.2", not vm, str(vm[:5]))
    check("only faod_pku_ts carries gate A", [c for c, v in view.items() if v["gate_a"]] == ["faod_pku_ts"])
    check("reference lag1 exactly for the ERA-Det DSEC cells and DAGr",
          sorted(c for c, v in view.items() if v["reference"] == "lag1")
          == ["dagr_dsec", "era_dsec_ctaa", "era_dsec_hr", "era_dsec_noctaa"])
    nopool = {"era_pku_ft", "cafr_pku_s1", "cafr_pku_s2", "dagr_dsec"} | set(ana["aligned"])
    check("pool false for era_pku_ft, cafr seeds 1 and 2, dagr_dsec and the aligned cells",
          all(view[c]["pool"] is False for c in nopool))
    check("blind cells: dagr_dsec only, in both views", [c for c, v in view.items() if v["blind"]] == ["dagr_dsec"]
          and cells["dagr_dsec"].get("blind") is True)

    # combinations
    comb = ana["combinations"]
    check("PE5 set: era_pku (s0 and ft), cafr_pku (s0), cafr_dsec (DSEC-Det fine-tune)",
          comb == {"era_pku": {"cells": ["era_pku_s0", "era_pku_ft"], "require_all": True},
                   "cafr_pku": {"cells": ["cafr_pku_s0"], "require_all": True},
                   "cafr_dsec": {"cells": ["cafr_dsecdet_ft"], "require_all": True}})
    in_comb = {c for v in comb.values() for c in v["cells"]}
    check("combination cells exist and are not aligned", all(c in view and not view[c]["aligned"] for c in in_comb))
    check("combination keys of the analysis view match", all(view[c]["combination"] == k for k, v in comb.items()
                                                            for c in v["cells"])
          and all(v["combination"] in (None, *comb) for v in view.values()))
    excl = {c for v in ana["excluded"].values() for c in v["cells"]}
    check("dagr_dsec and the ERA-Det DSEC cells are excluded from the PE5 set",
          {"dagr_dsec", "era_dsec_hr", "era_dsec_noctaa"} <= excl and not (excl & in_comb)
          and "era_dsec_ctaa" in ana["aligned"])
    check("forest only: cafr_dsec", ana["forest_only"] == ["cafr_dsec"])
    roles = {c["role"]: c for c in ana["contrasts"]}
    check("contrasts: H6, CTAA support, persistent sensitivity",
          set(roles) == {"H6", "support", "sensitivity"} and roles["H6"]["a"] == "faod_pku_align"
          and roles["support"]["k"] == 2 and roles["support"]["reference"] == "lag1"
          and roles["sensitivity"]["b"] == "faod_pku_ts_persist")

    # endpoints
    eps = ana["endpoints"]
    check("endpoints in the order of contract 7.5", list(eps) == ENDPOINT_ORDER, str(list(eps)))
    ekeys = ("module", "function", "alpha", "naming", "level", "criteria", "order")
    em = ["{}.{}".format(e, k) for e, v in eps.items() for k in ekeys if k not in v]
    check("every endpoint carries module, function, alpha, naming, level, criteria, order", not em, str(em))
    unknown = {e: sorted(endpoint_cells(v) - set(cells)) for e, v in eps.items() if endpoint_cells(v) - set(cells)}
    check("every endpoint's cells exist", not unknown, str(unknown))
    seq = {e: v["order"] for e, v in eps.items() if v["order"] is not None}
    check("fixed testing sequence PE1, PE4, C1, C2, R1", seq == SEQUENCE, str(seq))
    namings = {e: v["naming"] for e, v in eps.items()}
    check("naming: Holm for PE7, PE3, PE8, PE5; graph for PE2; Hochberg only for PE4",
          namings["PE7"] == namings["PE3"] == namings["PE8"] == namings["PE5"] == "holm" and namings["PE2"] == "graph"
          and [e for e, n in namings.items() if n == "hochberg"] == ["PE4"])
    check("alpha 0.05 for the equivalence endpoints PE3 and PE5, 0.025 for PE7, PE2, PE8, PE4",
          eps["PE3"]["alpha"] == eps["PE5"]["alpha"] == 0.05
          and all(eps[e]["alpha"] == 0.025 for e in ("PE7", "PE2", "PE8", "PE4", "C1", "C2")))
    crit_keys = set(reg)
    bad_crit = []
    for e, v in eps.items():
        for name, ref in (v.get("criteria") or {}).items():
            if isinstance(ref, str) and ref not in crit_keys and ref not in ("bonferroni_bins", "PE1"):
                bad_crit.append("{}.{}={}".format(e, name, ref))
    check("criteria name registration keys", not bad_crit, str(bad_crit))
    check("PE7 detectors and the CAFR fallback",
          eps["PE7"]["detectors"]["faod"]["extra"]["cells"] == ["faod_pku_ts_persist"]
          and eps["PE7"]["detectors"]["cafr"]["fallback"] == ["cafr_dsecdet_ft"])
    check("PE4 detectors: ERA-Det seeds 0-2, CAFR seeds 0-2, FAOD fine-tune",
          eps["PE4"]["detectors"]["era"]["cells"] == ["era_pku_ft", "era_pku_ft_s1", "era_pku_ft_s2"]
          and eps["PE4"]["detectors"]["faod"]["cells"] == ["faod_pku_ts_ft"])
    check("PE6 on cafr_pku_s0 and era_pku_ft only (FAOD outside PE6)",
          sorted(c for d in eps["PE6"]["detectors"].values() for c in d["cells"]) == ["cafr_pku_s0", "era_pku_ft"])
    check("gate C on cafr_dsecdet_ft with the ERA-Det DSEC fallback",
          eps["C1"]["cell"] == "cafr_dsecdet_ft" and eps["C1"]["fallback"] == "era_dsec_hr_ft")

    # claims
    rows = ana["claims"]
    ids = [r["id"] for r in rows]
    check("claim rows T1, A1-A10, I1-I14, U1-U3", ids == CLAIM_IDS, str(ids))
    rk = ("id", "where", "clause", "endpoints", "fallbacks")
    check("claim rows carry id, where, clause, endpoints, fallbacks",
          all(all(k in r for k in rk) for r in rows) and all(r["where"] in ("title", "abstract", "P3", "P4", "P5")
                                                            for r in rows))
    valid_ep = set(eps) | PARTS
    check("claim endpoints are endpoint ids (or parts S3, S4, S5)",
          all(set(r["endpoints"]) <= valid_ep for r in rows), str([r["id"] for r in rows
                                                                   if not set(r["endpoints"]) <= valid_ep]))
    texts = [r["clause"] for r in rows] + [t for r in rows for t in r["fallbacks"].values()]
    hits = sorted({w for t in texts for w in BANNED if re.search(r"(?<![\w-])" + re.escape(w) + r"(?![\w-])", t,
                                                                 re.I)})
    check("claim texts avoid the banned words", not hits, str(hits))
    check("the title fallbacks of the preregistration",
          rows[0]["fallbacks"]["registration_title"].startswith("Stale frames in RGB-event object detection: "))

    # PHASE0 placeholders: the Phase-0 values were copied on 2026-11-26, so none may remain
    marks = []
    for name in ("analysis.yaml", "cells.yaml"):
        with open(os.path.join(CODE, "config", name), encoding="utf-8") as f:
            marks += ["{}:{}".format(name, i + 1) for i, line in enumerate(f) if "PHASE0" in line]
    check("no PHASE0 placeholder remains in analysis.yaml or cells.yaml (Phase 0, 2026-11-26)", not marks,
          ", ".join(marks[:12]) + (" ..." if len(marks) > 12 else ""))
    print("SELFTEST config", "FAILED: " + ", ".join(FAILS) if FAILS else "ALL PASSED")
    return 1 if FAILS else 0


if __name__ == "__main__":
    os.environ.setdefault("P11_LOCAL_TEST", "1")
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "."))
