"""Self-test of Phase 0 (WP29): scripts/phase0_counts.py on synthetic count-only and sync-only shards (tests.synth).

The script runs end to end and writes registration_proposals with the keys of contract 7.1; a sync shard with a lag
row stops it; the quintile and decile edges equal numpy quantiles; the H4 merge leaves >= 200 objects and >= 5
recordings in every bin or one bin; sigma_j recovers the synthetic label jitter within 10%; the kappa factor is 1
without jitter; the 640 x 480 label set takes the dsec size doubled; the sparse-events quartile comes from the density
summary; a replay with the proposed variant cap drops no base or shift variant; the gate A decision follows the
power thresholds, and scaling the synchronous noise moves it from fast + latency to not passable.

Run: P11_LOCAL_TEST=1 python tests/selftest_phase0.py <tmpdir>   (numpy and yaml only; no detector, no torch)
"""
import importlib.util
import json
import os
import subprocess
import sys

import numpy as np
import yaml

CODE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, CODE)
from p11 import analysis as A, plan, schema  # noqa: E402
from tests import synth  # noqa: E402

SCRIPT = os.path.join(CODE, "scripts", "phase0_counts.py")
MAIN = ("sync", "lag", "shift", "shift_rand", "shift_cross", "shift_away", "paste_disp", "paste_app")
FAILS = []


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  ({info})" if info else ""))
    if not cond:
        FAILS.append(name)


def load_script():
    spec = importlib.util.spec_from_file_location("phase0_counts", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def count_only(sh):
    """A count-only shard from a synthetic one: labels, lab_decision and the plan; no row, no detection."""
    out = {k: v for k, v in sh.items() if k.startswith("lab_")}
    for k, (dt, shp) in schema.ROW_FIELDS.items():
        out[k] = np.zeros((0,) + shp, dt)
    for k, (dt, shp, _) in schema.OPTIONAL_ROW_FIELDS.items():
        out[k] = np.zeros((0,) + shp, dt)
    out["cls_scores"] = np.zeros((0, int(sh["meta"]["num_classes"])), np.float32)
    meta = dict(sh["meta"], count_only=True)
    meta["log"] = {k: v for k, v in (meta.get("log") or {}).items() if str(k).startswith(("planned_", "dropped_"))}
    out["meta"] = meta
    return out


def write_cells_yaml(path):
    a = ",".join(MAIN)
    v = a + ",withheld,events_withheld"
    cells = {
        "era_pku_s0": dict(host="era", dataset="pku", recipe="sod_era", count_cell="era_pku_s0",
                           args=["--stride", "1", "--arms", a, "--max-variants", "96", "--dets"]),
        "era_pku_ft": dict(host="era", dataset="pku", recipe="sod_era", count_cell="era_pku_s0",
                           args=["--stride", "1", "--arms", v, "--max-variants", "96", "--dets", "--anchors"]),
        "faod_pku_ts": dict(host="faod", dataset="pku", count_cell="faod_pku_ts",
                            args=["--stride", "1", "--arms", a, "--max-variants", "96", "--dets"]),
        "faod_pku_ts_persist": dict(host="faod", dataset="pku", count_cell="faod_pku_ts",
                                    args=["--mode", "persistent", "--stride", "1", "--dets"]),
        "era_dsec_hr": dict(host="era", dataset="dsec", recipe="era_flex_hr", count_cell="era_dsec_hr",
                            args=["--stride", "1", "--ks", "1,2,3", "--arms", a, "--max-variants", "96", "--dets"]),
        "cafr_dsecdet_ft": dict(host="cafr", dataset="dsec_det640", count_cell="cafr_dsecdet_ft",
                                args=["--stride", "1", "--ks", "1,2,3", "--arms", a, "--max-variants", "96"]),
    }
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump({"cells": cells}, f, sort_keys=False)


def run(args):
    env = dict(os.environ, P11_LOCAL_TEST="1")
    r = subprocess.run([sys.executable, SCRIPT] + args, cwd=CODE, env=env, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT)
    return r.returncode, r.stdout.decode("utf-8", "replace")


def main(tmp):
    os.makedirs(tmp, exist_ok=True)
    p0 = load_script()
    cells_yaml = os.path.join(tmp, "cells.yaml")
    write_cells_yaml(cells_yaml)
    ana_yaml = os.path.join(CODE, "config", "analysis.yaml")
    with open(ana_yaml, encoding="utf-8") as f:
        reg = yaml.safe_load(f)["registration"]
    counts, sync, sync_big, sync_bad = (os.path.join(tmp, x) for x in ("counts", "sync", "sync_big", "sync_bad"))
    n_rec = 6
    # count-only shards: PKU without label jitter (ERA and FAOD count cells share the recordings), DSEC with 1 px
    pku = synth.synth_cell("era_pku_s0", n_rec, 11, arms=MAIN, give_tracks=True)
    synth.write_shards([count_only(s) for s in pku], counts, "era_pku_s0")
    synth.write_shards([count_only(s) for s in synth.synth_cell("faod_pku_ts", n_rec, 11, arms=MAIN, give_tracks=True)],
                       counts, "faod_pku_ts")
    dsec = synth.synth_cell("era_dsec_hr", n_rec, 12, arms=MAIN, ks=(1, 2, 3), give_tracks=True, jitter_px=1.0,
                            hw=(215, 320), interval_us=50_000, n_obj=8)
    synth.write_shards([count_only(s) for s in dsec], counts, "era_dsec_hr")
    d640 = synth.synth_cell("cafr_dsecdet_ft", n_rec, 13, arms=MAIN, ks=(1, 2, 3), give_tracks=True,
                            hw=(480, 640), interval_us=50_000)
    synth.write_shards([count_only(s) for s in d640], counts, "cafr_dsecdet_ft")
    # sync-only replicates: small synchronous noise, then large noise
    for root, noise in ((sync, 0.05), (sync_big, 40.0)):
        for cell in ("era_pku_s0", "faod_pku_ts"):
            synth.write_shards(synth.synth_cell(cell, n_rec, 11, arms=("sync",), give_tracks=True, with_dets=True,
                                                noise_px=noise), root, cell)
    synth.write_shards(synth.synth_cell("faod_pku_ts", 2, 11, arms=("sync", "lag"), give_tracks=True), sync_bad,
                       "faod_pku_ts")
    dens = os.path.join(tmp, "density", "era_pku_s0")
    os.makedirs(dens, exist_ok=True)
    with open(os.path.join(dens, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"quartiles": {"q25": 0.123, "q50": 0.5, "q75": 1.0}}, f)

    base = ["--counts", counts, "--density", os.path.join(tmp, "density"), "--cells-config", cells_yaml,
            "--analysis-config", ana_yaml, "--B", "40"]
    c, text = run(base + ["--sync", sync_bad, "--out", os.path.join(tmp, "out_bad")])
    check("a sync shard with a lag row stops the script", c != 0 and "reads labels and sync rows only" in text,
          text.strip().splitlines()[-1:] if text.strip() else "")

    out = os.path.join(tmp, "out")
    c, text = run(base + ["--sync", sync, "--out", out])
    ok = c == 0 and os.path.exists(os.path.join(out, "phase0.json"))
    check("the script runs end to end and writes phase0.json and phase0.md",
          ok and os.path.exists(os.path.join(out, "phase0.md")), text.strip().splitlines()[-3:])
    if not ok:
        print(text[-3000:])
        print("SELFTEST phase0 FAILED: " + ", ".join(FAILS))
        return 1
    with open(os.path.join(out, "phase0.json"), encoding="utf-8") as f:
        res = json.load(f)
    props = res["registration_proposals"]
    want = {"strata", "lambda_bin_edges", "h3_bins", "size_terciles", "pe6_bin_edges", "pe6_coverage_ok", "h4_bins",
            "sigma_j", "kappa_factor", "k1_excluded", "sparse_events_q25", "gate_a", "h3_demoted", "power_table",
            "rho_hat"}
    check("registration_proposals holds the keys of contract 7.1", want <= set(props), sorted(want - set(props)))

    # edges against numpy quantiles of the same label geometry
    geo = A.concat([A.label_geometry(schema.load_shard(os.path.join(counts, "era_pku_s0", f)), ks=(1, 2, 3, 4))
                    for f in sorted(os.listdir(os.path.join(counts, "era_pku_s0")))])
    rho = np.asarray(geo["rho"], float)
    mv = rho[rho >= reg["min_rho"]]
    q5 = sorted({round(float(np.quantile(mv, p)), 2) for p in (0.2, 0.4, 0.6, 0.8)})
    q10 = sorted({round(float(np.quantile(mv, p)), 2) for p in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95,
                                                                   0.99)})
    check("lambda_bin_edges.pku equal the rounded quintiles of moving total rho (lags pooled)",
          props["lambda_bin_edges"]["pku"] == [e for e in q5 if e > reg["min_rho"]],
          "{} vs {}".format(props["lambda_bin_edges"]["pku"], q5))
    check("pe6_bin_edges.pku equal the rounded deciles, 95th and 99th percentiles",
          props["pe6_bin_edges"]["pku"] == [e for e in q10 if e > reg["min_rho"]])
    terc = [round(float(np.quantile(np.asarray(geo["s"], float)[rho >= reg["min_rho"]], p)), 2) for p in (1 / 3, 2 / 3)]
    check("size_terciles.pku and rho_hat.size_bin_edges.pku equal the terciles of s",
          np.allclose(props["size_terciles"]["pku"], terc) and props["rho_hat"]["size_bin_edges"]["pku"] ==
          props["size_terciles"]["pku"])

    # H4 merge: real output and a direct case with several bins
    h4 = res["datasets"]["pku"]["h4"]
    ok_bins = all(n >= 200 and r >= 5 for n, r in zip(h4["objects"], h4["recordings"]))
    check("H4 bins hold >= 200 objects and >= 5 recordings each, or one bin remains", ok_bins or h4["B"] == 1,
          "B {} objects {} recordings {}".format(h4["B"], h4["objects"], h4["recordings"]))
    rng = np.random.default_rng(3)
    r_rho = np.concatenate([rng.uniform(0.1, 0.25, 900), rng.uniform(0.25, 0.5, 600), rng.uniform(0.5, 0.75, 250),
                            rng.uniform(0.75, 1.0, 120), rng.uniform(1.0, 1.5, 90), rng.uniform(1.5, 3.0, 30)])
    r_rec = np.asarray(["r{}".format(i % 8) for i in range(len(r_rho))])
    m4 = p0.h4_merge(r_rho, r_rec, p0.H4_START, 200, 5)
    check("H4 merge from the top: 0.75-1.0, 1.0-1.5 and 1.5+ merge into one bin (B = 4)",
          m4["edges"] == [0.1, 0.25, 0.5, 0.75] and m4["B"] == 4 and min(m4["objects"]) >= 200,
          "{} {}".format(m4["edges"], m4["objects"]))
    m1 = p0.h4_merge(r_rho[:150], r_rec[:150], p0.H4_START, 200, 5)
    check("H4 merge with too few objects ends in one bin", m1["B"] == 1 and m1["edges"] == [0.1])

    # label jitter and the kappa factor
    sj = props["sigma_j"]["dsec"]
    check("sigma_j recovers 1 px of synthetic label jitter within 10%", abs(sj - 1.0) < 0.1, "{:.3f}".format(sj))
    kf = props["kappa_factor"]["pku"]
    check("the kappa factor is 1 without label jitter", abs(kf["pooled"] - 1.0) < 1e-3 and abs(kf["k1"] - 1.0) < 1e-3,
          str(kf))
    kfd = props["kappa_factor"]["dsec"]
    check("with 1 px jitter the kappa factor lies below 1 and k1_excluded follows f(k = 1) < 0.95",
          kfd["pooled"] < 1.0 and props["k1_excluded"]["dsec"] == (kfd["k1"] < 0.95), str(kfd))
    check("dsec_det640 takes the dsec small-object size doubled",
          props["strata"]["dsec_det640"]["small_size_px"] == 2 * props["strata"]["dsec"]["small_size_px"])
    check("sparse_events_q25.pku comes from the density summary of the count cell",
          props["sparse_events_q25"]["pku"] == 0.123 and props["sparse_events_q25"].get("dsec") is None)
    bycc = res.get("kappa_factor_by_count_cell") or {}
    check("the kappa factor is also reported per count cell (P0-10), the dataset's count cell marked registered",
          bycc.get("era_pku_s0", {}).get("registered") is True and bycc.get("faod_pku_ts", {}).get("registered")
          is False and abs(bycc["faod_pku_ts"]["kappa_factor"]["pooled"] - 1.0) < 1e-3)
    check("phase0.json carries power_table and gate_a at top level", "power_table" in res and "gate_a" in res
          and res["power_table"] == props["power_table"])

    # variant caps: replay with the proposed cap drops no base or shift variant
    caps = res["variant_caps"]
    ok_caps, detail = True, []
    for cell in ("era_pku_s0", "era_pku_ft", "faod_pku_ts"):
        v = caps[cell]
        cc = v["count_cell"]
        over = p0.plan_args(yaml.safe_load(open(cells_yaml, encoding="utf-8"))["cells"][cell]["args"])
        drops = {}
        for f in sorted(os.listdir(os.path.join(counts, cc))):
            sh = schema.load_shard(os.path.join(counts, cc, f))
            cfg = dict(plan.DEFAULT, **sh["meta"]["plan"])
            cfg.update(arms=over["arms"], max_variants=v["proposed_max_variants"])
            tindex = plan.TrackIndex(sh["lab_t_idx"], sh["lab_track"], sh["lab_box"])
            for li in np.nonzero(sh["lab_decision"])[0]:
                q = np.nonzero(sh["lab_t_idx"] == li)[0]
                _, log = plan.build_variants(sh["meta"]["rec"], int(li), int(sh["lab_frame_idx"][li]), sh["lab_us"],
                                             sh["lab_frame_us"], sh["lab_row"][q], sh["lab_box"][q],
                                             sh["lab_track"][q], tindex, sh["meta"]["plan_hw"], cfg)
                for k_, n_ in log.items():
                    if k_.startswith("dropped_"):
                        drops[k_] = drops.get(k_, 0) + n_
        bad = [k_ for k_ in drops if k_.rsplit("_k", 1)[0][len("dropped_"):] in ("sync", "lag", "withheld",
                                                                                 "events_withheld", "shift")]
        ok_caps &= not bad and drops == v["dropped_controls"]
        detail.append("{} cap {} drops {}".format(cell, v["proposed_max_variants"], sum(drops.values())))
    check("a replay with the proposed cap drops no base or shift variant and the counted control drops match",
          ok_caps, "; ".join(detail))
    check("the value cell needs at least the cap of its count cell (two more base passes)",
          caps["era_pku_ft"]["proposed_max_variants"] >= caps["era_pku_s0"]["proposed_max_variants"] + 2)
    check("the count cell's replay reproduces its own plan log", caps["era_pku_s0"].get("replay_matches_count_log"))
    check("persistent cells have no cap", caps["faod_pku_ts_persist"]["status"] == "persistent")

    # gate A: thresholds and noise scaling
    ga = props["gate_a"]
    check("small synchronous noise: gate A stays at fast + latency and is passable",
          ga["stratum"] == "fast" and ga["statistic"] == "latency" and ga["passable"] is True
          and ga["power"] >= 0.8, str(ga))
    out2 = os.path.join(tmp, "out_big")
    c2, text2 = run(base + ["--sync", sync_big, "--out", out2])
    ga2 = json.load(open(os.path.join(out2, "phase0.json"), encoding="utf-8"))["registration_proposals"]["gate_a"] \
        if c2 == 0 else {}
    check("large synchronous noise: the best version stays below 0.5 and gate A is not passable",
          c2 == 0 and ga2.get("passable") is False and ga2.get("power", 1.0) < 0.5, str(ga2))
    dec = p0.decide_gate_a
    vs = lambda ps: [dict(stratum=s, statistic=t, power=p) for (s, t), p in zip(p0.GATE_A_VERSIONS, ps)]  # noqa: E731
    r1, r2, r3, r4 = dec(vs([0.85, 0.9, 0.95])), dec(vs([0.7, 0.82, 0.95])), dec(vs([0.6, 0.7, 0.75])), \
        dec(vs([0.3, 0.45, 0.2]))
    check("gate A rule: the first version with power >= 0.8 is proposed",
          (r1["stratum"], r1["statistic"]) == ("fast", "latency") and
          (r2["stratum"], r2["statistic"]) == ("fast_or_small", "latency"))
    check("gate A rule: else the highest power, passable at >= 0.5, failed below 0.5 with the registered text",
          (r3["statistic"], r3["passable"]) == ("lambda_interval", True) and r4["passable"] is False
          and r4["statistic"] == "latency" and r4["stratum"] == "fast_or_small" and "line stops" in r4.get("text", ""))
    pt = props["power_table"]
    check("power table rows for PE1, PE2, PE3, PE4 and PE7 with both noise models",
          {"PE1", "PE2", "PE3", "PE4", "PE7"} <= set(pt) and {"paired", "worst_case"} <=
          {r["noise"] for r in pt["PE1"]})
    h3 = props["h3_bins"]["pku"]
    check("h3_bins.pku holds edges, eligible [bin, k_short, k_long], weights and merged_from",
          set(h3) == {"edges", "eligible", "weights", "merged_from"} and all(len(e) == 3 for e in h3["eligible"])
          and props["h3_demoted"] in (True, False))
    print("SELFTEST phase0", "FAILED: " + ", ".join(FAILS) if FAILS else "ALL PASSED")
    return 1 if FAILS else 0


if __name__ == "__main__":
    os.environ.setdefault("P11_LOCAL_TEST", "1")
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "."))
