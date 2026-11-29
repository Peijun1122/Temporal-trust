"""Self-test of the analysis driver, the claim table and the blind manifest (WP33).

1. scripts/analyze.py end to end on tests.synth shards with a small analysis.yaml and cells.yaml in tmp: the outputs
   are written, every endpoint returns a dict with the contract keys, an endpoint that raises is "not_run" with its
   traceback in endpoints_errors.txt, an endpoint whose "requires" did not pass is "skipped_by_sequence".
2. p11.claims on hand-made results: every row written when everything passes; PE1 failing stops every row; C1 rows
   without PE4 are deleted by sequence; the prepared fallbacks of each row.
3. p11.manifest and scripts/blind_manifest.py: a manifest built on tmp files verifies, an edited or added file breaks
   it, a manifest is never overwritten; analyze reads the blind cell only with a matching manifest and writes the
   first-analysis record once.
4. ep_gateu.forest as analyze calls it: a pool: false cell stays out of the pooling, a non-positive kappa is listed and
   not pooled.

Run: P11_LOCAL_TEST=1 python tests/selftest_analyze.py <tmpdir>   (numpy and yaml only; no detector, no torch)
"""
import copy
import json
import os
import subprocess
import sys

import numpy as np
import yaml

CODE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, CODE)
from p11 import claims, ep_gateu, manifest, schema  # noqa: E402
from tests import synth  # noqa: E402

FAILS = []
MAIN = ("sync", "lag", "shift", "shift_rand", "shift_cross", "shift_away", "paste_disp", "paste_app")
D3 = ["era", "faod", "cafr"]
V3 = ["cafr", "era", "faod"]


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  ({info})" if info else ""))
    if not cond:
        FAILS.append(name)


def run(script, args, p11_root):
    env = dict(os.environ, P11_LOCAL_TEST="1", P11_ROOT=p11_root)
    r = subprocess.run([sys.executable, os.path.join(CODE, "scripts", script)] + args, cwd=CODE, env=env,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return r.returncode, r.stdout.decode("utf-8", "replace")


def real_cfg():
    with open(os.path.join(CODE, "config", "analysis.yaml"), encoding="utf-8") as f:
        return yaml.safe_load(f)


# --------------------------------------------------------------------------------------------- 1. end to end
def write_configs(tmp, reg):
    reg = copy.deepcopy(reg)
    for ds in ("pku", "dsec_dagr"):
        reg["strata"][ds] = dict(reg["strata"][ds], fast_rho_per_interval=0.03)  # synthetic objects move slowly
    view = dict(mode="step", aligned=False, reference="sync", value_path=False, persistent=False, gate_a=False,
                recalibration=False, pool=False, combination=None, blind=False, exploratory=None)
    cfg = real_cfg()
    acfg = dict(
        registration=reg,
        cells=dict(era_pku_s0=dict(view, dataset="pku", host="era", pool=True, combination="era_pku"),
                   faod_pku_ts=dict(view, dataset="pku", host="faod", aligned=True, gate_a=True),
                   dagr_dsec=dict(view, dataset="dsec_dagr", host="dagr", reference="lag1", blind=True,
                                  exploratory="blind, exploratory")),
        combinations=dict(era_pku=dict(cells=["era_pku_s0"], require_all=True)),
        excluded=dict(dagr_dsec=dict(cells=["dagr_dsec"], reason="pairs the window with the previous image")),
        forest_only=[], aligned=["faod_pku_ts"], contrasts=[],
        endpoints=dict(
            PE1=dict(module="report", function="gate_a_endpoint", alpha=0.025, naming="none", level=0.95,
                     cell="faod_pku_ts", cells=["faod_pku_ts"], k=1),
            PE7=dict(module="ep_h1", function="run", alpha=0.025, naming="holm", level=0.95,
                     detectors=dict(era=dict(cells=["era_pku_s0"]), faod=dict(cells=["faod_pku_ts"])),
                     control_cells=dict(era=["era_pku_s0"], faod=["faod_pku_ts"])),
            S1=dict(module="ep_value", function="identity_bound", alpha=0.025, naming="none", level=0.95,
                    detectors=dict(era=dict(cells=["era_pku_s0"]), faod=dict(cells=["faod_pku_ts"])), k=1),
            PE5=dict(module="ep_gateu", function="run", alpha=0.05, naming="holm", level=0.90,
                     combinations=["era_pku"], control_k=2),
            BAD=dict(module="no_such_module_wp33", function="run", alpha=0.025, naming="none"),
            C1=dict(module="gatec", function="c1", alpha=0.025, naming="none", requires=["PE4"])),
        claims=cfg["claims"])
    cells_yaml = dict(cells=dict(era_pku_s0=dict(host="era", dataset="pku", count_cell="era_pku_s0", acceptance=None),
                                 faod_pku_ts=dict(host="faod", dataset="pku", count_cell="faod_pku_ts",
                                                  acceptance=None),
                                 dagr_dsec=dict(host="dagr", dataset="dsec_dagr", count_cell="dagr_dsec",
                                                acceptance=dict(ref_value=41.9, arm="lag", k=1, tolerance=1.0))))
    os.makedirs(os.path.join(tmp, "config"), exist_ok=True)
    a_path, c_path = os.path.join(tmp, "config", "analysis.yaml"), os.path.join(tmp, "config", "cells.yaml")
    with open(a_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(acfg, f, sort_keys=False)
    with open(c_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cells_yaml, f, sort_keys=False)
    return a_path, c_path


def end_to_end(tmp, reg):
    dumps = os.path.join(tmp, "dumps")
    synth.write_shards(synth.synth_cell("era_pku_s0", 5, 41, arms=MAIN, lam=0.4, noise_px=0.5, with_dets=True), dumps,
                       "era_pku_s0")
    synth.write_shards(synth.synth_cell("faod_pku_ts", 5, 41, arms=MAIN, lam=0.6, noise_px=0.5, with_dets=True,
                                        seed_offset=1), dumps, "faod_pku_ts")
    synth.write_shards(synth.synth_cell("dagr_dsec", 4, 42, arms=MAIN, ks=(1, 2, 3), hw=(215, 320),
                                        interval_us=50_000, with_dets=True), dumps, "dagr_dsec")
    a_path, c_path = write_configs(tmp, reg)
    root = os.path.join(tmp, "p11root")
    m = manifest.build(CODE, "dagr")
    os.makedirs(os.path.join(root, "registration"), exist_ok=True)
    with open(os.path.join(root, "registration", "blind_manifest_dagr_dsec.json"), "w", encoding="utf-8") as f:
        json.dump(m, f)
    acc_ok = os.path.join(tmp, "accept")
    os.makedirs(os.path.join(acc_ok, "dagr_dsec"), exist_ok=True)
    with open(os.path.join(acc_ok, "dagr_dsec", "ACCEPTANCE.json"), "w", encoding="utf-8") as f:
        json.dump({"verdict": "pass"}, f)  # the reference reproduction (scripts/acceptance.py) passed
    base = ["--dumps", dumps, "--config", a_path, "--cells-config", c_path, "--B", "40",
            "--accept-root", acc_ok, "--counts", os.path.join(tmp, "no_counts")]
    out1 = os.path.join(tmp, "out1")
    c, text = run("analyze.py", base + ["--out", out1], root)
    files = ("summary.json", "summary.md", "endpoints.json", "claims.json", "claims.md", "endpoints_errors.txt")
    ok = c == 0 and all(os.path.exists(os.path.join(out1, f)) for f in files)
    check("analyze runs end to end and writes summary, endpoints, claims and the error log", ok, text[-600:])
    if not ok:
        return
    ep = json.load(open(os.path.join(out1, "endpoints.json"), encoding="utf-8"))
    keys = ("id", "status", "naming", "pass", "pass_all", "n_named", "wording", "secondary", "notes")
    bad = [e for e, r in ep.items() if not all(k in r for k in keys) or not any(k in r for k in
                                                                               ("detectors", "combinations", "cells"))]
    check("every endpoint returns a dict with the contract keys", set(ep) == {"PE1", "PE7", "S1", "PE5", "BAD", "C1"}
          and not bad, bad)
    check("the real endpoints ran (status ok or insufficient)",
          all(ep[e]["status"] in ("ok", "insufficient") for e in ("PE1", "PE7", "S1", "PE5")),
          {e: ep[e]["status"] for e in ep})
    err = open(os.path.join(out1, "endpoints_errors.txt"), encoding="utf-8").read()
    check("an endpoint that raises is not_run with its traceback logged",
          ep["BAD"]["status"] == "not_run" and ep["BAD"]["pass"] is False and "Traceback" in err and "BAD" in err)
    check("an endpoint whose requirement did not pass is skipped_by_sequence",
          ep["C1"]["status"] == "skipped_by_sequence" and ep["C1"]["pass"] is False)
    s = json.load(open(os.path.join(out1, "summary.json"), encoding="utf-8"))
    rows = json.load(open(os.path.join(out1, "claims.json"), encoding="utf-8"))
    check("summary holds cells, claims, registration, recording sets, code hashes, forest",
          {"cells", "claims", "registration", "datasets", "code_sha256", "forest", "acceptance", "completion"} <= set(s)
          and len(rows) == len(real_cfg()["claims"]) and "p11/claims.py" in s["code_sha256"])
    check("descriptive per-cell summaries are built (measures, controls, robustness, gate_a on the gate A cell)",
          all(k in s["cells"]["faod_pku_ts"] for k in ("measures", "controls", "robustness", "gate_a", "new_objects"))
          and "router_by_rho" in s["cells"]["era_pku_s0"])
    rec_path = os.path.join(root, "registration", "blind_first_analysis_dagr_dsec.json")
    check("a matching manifest admits the blind cell and the first analysis is recorded",
          "dagr_dsec" in s["cells"] and s["blind"]["dagr_dsec"]["status"] == "verified" and os.path.exists(rec_path))
    before = open(rec_path, encoding="utf-8").read()
    c2, text2 = run("analyze.py", base + ["--out", os.path.join(tmp, "out2")], root)
    check("a second analysis does not overwrite the first-analysis record and says when it was analysed",
          c2 == 0 and open(rec_path, encoding="utf-8").read() == before and "analysed before" in text2)
    c3, text3 = run("analyze.py", base + ["--out", os.path.join(tmp, "out2")], root)
    check("an existing output folder is refused", c3 == 1 and "never overwritten" in text3)
    bad_root = os.path.join(tmp, "p11root_bad")
    mb = copy.deepcopy(m)
    mb["files"][0][1] = "0" * 64
    os.makedirs(os.path.join(bad_root, "registration"), exist_ok=True)
    with open(os.path.join(bad_root, "registration", "blind_manifest_dagr_dsec.json"), "w", encoding="utf-8") as f:
        json.dump(mb, f)
    c4, text4 = run("analyze.py", base + ["--out", os.path.join(tmp, "out3"), "--endpoints", "PE1"], bad_root)
    s4 = json.load(open(os.path.join(tmp, "out3", "summary.json"), encoding="utf-8")) if c4 == 0 else {}
    check("a mismatching manifest leaves the blind cell out with [!] and writes no record",
          c4 == 0 and "dagr_dsec" not in s4.get("cells", {}) and s4["blind"]["dagr_dsec"]["status"] == "mismatch"
          and "[!] blind cell dagr_dsec skipped" in text4 and
          not os.path.exists(os.path.join(bad_root, "registration", "blind_first_analysis_dagr_dsec.json")))
    check("--endpoints restricts the endpoints", c4 == 0 and set(s4.get("endpoints", {})) == {"PE1"})
    root5 = os.path.join(tmp, "p11root_noacc")
    os.makedirs(os.path.join(root5, "registration"), exist_ok=True)
    with open(os.path.join(root5, "registration", "blind_manifest_dagr_dsec.json"), "w", encoding="utf-8") as f:
        json.dump(m, f)
    base5 = [x if x != acc_ok else os.path.join(tmp, "accept_empty") for x in base]
    c5, text5 = run("analyze.py", base5 + ["--out", os.path.join(tmp, "out5"), "--endpoints", "PE1"], root5)
    s5 = json.load(open(os.path.join(tmp, "out5", "summary.json"), encoding="utf-8")) if c5 == 0 else {}
    check("a reference-value cell without a passed reproduction is not read and gets no first-analysis record",
          c5 == 0 and "dagr_dsec" not in s5.get("cells", {}) and s5["acceptance"]["dagr_dsec"] == "fail"
          and s5["completion"]["dagr_dsec"]["completed"] is False
          and not os.path.exists(os.path.join(root5, "registration", "blind_first_analysis_dagr_dsec.json")),
          text5[-300:])


# --------------------------------------------------------------------------------------------- 2. claims
def ep(names, named, **kw):
    r = {"status": "ok", "detectors": {n: {"status": "ok", "est": 1.0} for n in names},
         "naming": {"named": list(named)}, "pass": bool(named), "pass_all": set(named) >= set(names)}
    r.update(kw)
    return r


def all_pass():
    return {
        "PE1": {"status": "ok", "pass": True, "detectors": {"faod_pku_ts": {"status": "ok", "est": 17.0}},
                "naming": {"named": ["faod_pku_ts"]}, "wording": {"latency_ms": 17.0, "stratum": "fast objects"},
                "secondary": {"persistent": {"faod_pku_ts_persist": {"passed": True}}}},
        "S1": ep(D3, D3), "PE2": ep(V3, V3, wording={"up_to_ms": 160.0, "x_common": 4}),
        "PE7": ep(D3, D3, parts={"a": ep(D3, D3), "b": ep(D3, D3)}),
        "SEC_PE7": {"status": "ok", "pass": True, "pass_all": True},
        "PE3": ep(D3, D3, wording={"verb": "sets this cost", "verb_a4": "decides when", "size": "relative to object size",
                                   "size_range": {}}),
        "PE6": {"status": "ok", "pass": True, "pass_route_i": True, "wording": {"key": "keep", "missing": []},
                "detectors": {"cafr": {"status": "ok"}, "era": {"status": "ok"}}},
        "PE5": {"status": "ok", "level": 1, "X": 3, "naming": {"named": ["era_pku", "cafr_pku", "cafr_dsec"]},
                "pass": True, "parts": {"S5": {"pass": True}}},
        "PE8": ep(V3, V3), "PE4": {"status": "ok", "pass": True},
        "S2": {"status": "ok", "pass": True, "parts": {"S3": {"pass": True}, "S4": {"pass": True}}},
        "H6": {"status": "ok", "pass": True}, "C1": {"status": "ok", "pass": True},
        "C2": {"status": "ok", "pass": True, "wording": {"net_ms": 21.5}},
        "R1": {"status": "ok", "pass": True, "wording": {"reduction_m": 0.8}},
    }


def claims_tests():
    cfg = real_cfg()
    rows_cfg, reg = cfg["claims"], cfg["registration"]

    def ev(res, r=None):
        return {x["id"]: x for x in claims.evaluate(rows_cfg, res, r if r is not None else reg)}
    out = ev(all_pass())
    not_write = {k: v["status"] for k, v in out.items() if v["status"] != "write"}
    check("claims: every row of the configuration has a rule", set(claims.RULES) >= {c["id"] for c in rows_cfg})
    # Phase 0 (2026-11-26) registered gate A on the merged stratum: I7 then takes its 'fast or small objects' wording
    want = {"I7": "fallback"} if (reg.get("gate_a") or {}).get("stratum") == "fast_or_small" else {}
    check("claims: everything passing writes every clause (I7 says 'fast or small objects' after a gate A merge)",
          not_write == want and (not want or out["I7"].get("key") == "fast_or_small"), not_write)
    reg_fast = dict(reg, gate_a=dict(reg.get("gate_a") or {}, stratum="fast"))
    o_fast = ev(all_pass(), reg_fast)
    check("claims: with gate A on the fast stratum, everything passing writes every clause",
          all(v["status"] == "write" for v in o_fast.values()),
          {k: v["status"] for k, v in o_fast.items() if v["status"] != "write"})
    check("claims: placeholders filled (I3 up to 160 ms, A8 0.8 m, I13 21.5 ms)",
          "160" in out["I3"]["text"] and "0.8" in out["A8"]["text"] and "21.5" in out["I13"]["text"])
    res = all_pass()
    res["PE1"]["pass"] = False
    check("claims: PE1 failing stops every row", all(v["status"] == "stop" for v in ev(res).values()))
    res = all_pass()
    res["PE4"]["pass"] = False
    o = ev(res)
    check("claims: C1 and R1 rows without PE4 are deleted by sequence; A6, A10, I12 deleted",
          all(o[k]["status"] == "delete" for k in ("A6", "A7", "A8", "A10", "I12", "I13", "I14"))
          and "sequence" in o["A7"]["why"] and "sequence" in o["I14"]["why"])
    res = all_pass()
    res["R1"]["pass"] = False
    o = ev(res)
    check("claims: R1 failing with C2 passing gives A8 'cuts the inherited lag ... by 21.5 ms'",
          o["A8"]["status"] == "fallback" and o["A8"]["key"] == "lag_cut" and "21.5" in o["A8"]["text"]
          and o["I14"]["status"] == "delete")
    res = all_pass()
    res["PE2"] = ep(V3, ["cafr"], wording={"up_to_ms": 80.0})
    o = ev(res)
    check("claims: PE2 naming one detector names it (A1, I3), T1 'costs classification little', A9 split",
          o["A1"]["key"] == "name" and "cafr" in o["A1"]["text"] and o["T1"]["key"] == "little"
          and o["I3"]["key"] == "name" and "80" in o["I3"]["text"] and o["A9"]["key"] == "split")
    res = all_pass()
    res["PE2"] = ep(V3, [])
    res["S1"] = ep(D3, ["era"])
    o = ev(res)
    check("claims: S1 failing gives the title without the identity clause; A1 deleted without PE2 names",
          o["T1"]["key"] == "bias_only" and o["A1"]["status"] == "delete")
    res = all_pass()
    res["PE7"]["parts"]["a"] = ep(D3, ["era", "faod"])
    o = ev(res)
    check("claims: PE7(a) naming two of three takes the registration title; I4 names them",
          o["T1"]["key"] == "registration_title" and o["I4"]["key"] == "name")
    res = all_pass()
    res["PE7"] = ep(D3, [], parts={"a": ep(D3, D3), "b": ep(D3, [])})
    res["SEC_PE7"]["pass_all"] = False
    o = ev(res)
    check("claims: (b) failing gives 'pulling boxes' and 'its mean grows'; the delivered check adds the Methods note",
          o["A2"]["key"] == "pulling" and o["I5"]["key"] == "mean_only"
          and [x["key"] for x in o["A2"]["also"]] == ["methods_candidates"])
    res = all_pass()
    res["PE3"]["status"] = "secondary"
    o = ev(res)
    check("claims: a demoted PE3 gives the prepared fallbacks (A4, I8) and deletes I1",
          o["A4"]["key"] == "drop_age" and [x["key"] for x in o["A4"]["also"]] == ["drop_size"]
          and o["I8"]["key"] == "drop_age" and o["I1"]["status"] == "delete")
    res = all_pass()
    res["PE3"]["wording"].update(verb="sets this pull", verb_a4="sets the size of this shift", size=None,
                                 size_range={"era": {"size_px": [0.0, 40.0]}})
    o = ev(res)
    check("claims: only the lambda ratio gives 'sets the size of this shift' / 'sets this pull' plus the size range",
          o["A4"]["key"] == "sets_shift" and o["I8"]["key"] == "sets_pull"
          and o["A4"]["also"][0]["key"] == "size_range" and "40" in o["A4"]["also"][0]["text"])
    res = all_pass()
    res["PE6"]["wording"]["key"] = "route_i"
    o = ev(res)
    check("claims: route (i) only gives the route (i) wording (A5, I10)",
          o["A5"]["key"] == "route_i" and o["I10"]["key"] == "route_i")
    res = all_pass()
    res["PE6"]["status"] = "secondary"
    o = ev(res)
    check("claims: a demoted PE6 gives 'measured on each detector'", o["A5"]["key"] == "measured")
    res = all_pass()
    res["PE5"].update(level=2, naming={"named": ["era_pku", "cafr_pku"]})
    o = ev(res)
    check("claims: PE5 level 2 gives 'in 2 of the 3 combinations' and drops 'therefore' in I10",
          o["I9"]["key"] == "level2" and "2 of the 3" in o["I9"]["text"] and o["I10"]["key"] == "no_therefore")
    res = all_pass()
    res["S2"]["parts"]["S3"]["pass"] = False
    res["PE8"] = ep(V3, ["cafr", "era"], **{"pass": False})
    o = ev(res)
    check("claims: S3 failing drops the 'most objects' half; no PE8 window drops 'conflict'; I11 names two",
          o["I2"]["key"] == "drop_most" and [x["key"] for x in o["I2"]["also"]] == ["localization_cost"]
          and o["U1"]["status"] == "delete" and o["I11"]["key"] == "n_detectors")
    r2 = copy.deepcopy(reg)
    r2["gate_a"] = dict(r2.get("gate_a") or {}, stratum="fast_or_small")
    res = all_pass()
    res["PE1"]["secondary"]["persistent"]["faod_pku_ts_persist"]["passed"] = False
    res["PE5"]["parts"]["S5"]["pass"] = False
    res["H6"]["pass"] = False
    o = ev(res, r2)
    check("claims: merged strata write 'fast or small objects' (17 ms); U3, U2, I6 fallbacks",
          o["I7"]["key"] == "fast_or_small" and "17" in o["I7"]["text"] and o["U3"]["key"] == "persistent_only"
          and o["U2"]["key"] == "appearance" and o["I6"]["key"] == "leaves")
    md = claims.to_markdown(claims.evaluate(rows_cfg, all_pass(), reg))
    check("claims: markdown table with one line per row", md.count("\n| ") == len(rows_cfg) + 1)


# --------------------------------------------------------------------------------------------- 3. manifest
def manifest_tests(tmp):
    code = os.path.join(tmp, "code")
    files = {"p11/a.py": "x = 1\n", "p11/gateb.py": "g = 1\n", "p11/motion.py": "m = 1\n", "p11/crossfit.py": "c\n",
             "p11/__pycache__/a.cpython-38.pyc": "bin", "scripts/s.py": "print(1)\r\n", "hosts/dagr/run.sh": "#!\n",
             "hosts/era/e.py": "e\n", "config/cells.yaml": "cells: {}\n", "config/analysis.yaml": "a: 1\n",
             "tests/t.py": "t\n"}
    for rel, text in files.items():
        p = os.path.join(code, *rel.split("/"))
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as f:
            f.write(text.encode())
    m = manifest.build(code, "dagr")
    listed = [p for p, _ in m["files"]]
    check("manifest: p11/, scripts/, hosts/dagr/ and the two configs, sorted, no pyc, no other folder",
          listed == sorted(["config/analysis.yaml", "config/cells.yaml", "hosts/dagr/run.sh", "p11/a.py",
                            "p11/crossfit.py", "p11/gateb.py", "p11/motion.py", "scripts/s.py"]), listed)
    check("manifest: the digest is the SHA-256 of the 'path  sha256' lines", m["sha256"] == manifest.digest(m["files"]))
    check("manifest: verifies on the same files", manifest.verify(m, code)["ok"])
    with open(os.path.join(code, "hosts", "era", "e.py"), "a", encoding="utf-8") as f:
        f.write("# outside the covered folders\n")
    check("manifest: a file outside the covered folders does not matter", manifest.verify(m, code)["ok"])
    with open(os.path.join(code, "scripts", "s.py"), "ab") as f:
        f.write(b"\n")
    v = manifest.verify(m, code)
    check("manifest: an edited file breaks it", not v["ok"] and v["differs"] == ["scripts/s.py"])
    with open(os.path.join(code, "p11", "new.py"), "w", encoding="utf-8") as f:
        f.write("n\n")
    v = manifest.verify(manifest.build(code, "dagr"), code)
    check("manifest: rebuilt it verifies; an added file shows as extra",
          v["ok"] and manifest.verify(m, code)["extra"] == ["p11/new.py"])
    mt = dict(m, sha256="0" * 64)
    check("manifest: a tampered digest fails", not manifest.verify(mt, code)["digest_ok"])
    reg_dir = os.path.join(tmp, "registration")
    c1, t1 = run("blind_manifest.py", ["--what", "phase2", "--out", reg_dir, "--code", code], tmp)
    c2, t2 = run("blind_manifest.py", ["--what", "phase2", "--out", reg_dir, "--code", code], tmp)
    path = os.path.join(reg_dir, "phase2_hashes.json")
    check("blind_manifest: phase2_hashes.json written with the three files and the digest printed",
          c1 == 0 and [p for p, _ in json.load(open(path, encoding="utf-8"))["files"]] ==
          ["p11/crossfit.py", "p11/gateb.py", "p11/motion.py"] and "SHA-256" in t1)
    check("blind_manifest: never overwritten", c2 == 1 and "never overwritten" in t2)
    c3, _ = run("blind_manifest.py", ["--verify", path, "--code", code], tmp)
    with open(os.path.join(code, "p11", "gateb.py"), "a", encoding="utf-8") as f:
        f.write("h = 2\n")
    c4, t4 = run("blind_manifest.py", ["--verify", path, "--code", code], tmp)
    check("blind_manifest --verify: 0 on a match, 2 after gateb.py changed", c3 == 0 and c4 == 2 and "gateb" in t4)
    c5, t5 = run("blind_manifest.py", ["--what", "dagr", "--out", reg_dir, "--code", code, "--ckpt",
                                       os.path.join(tmp, "none.pth")], tmp)
    ck = os.path.join(tmp, "dagr_s_50.pth")
    with open(ck, "wb") as f:
        f.write(b"weights")
    c6, t6 = run("blind_manifest.py", ["--what", "dagr", "--out", reg_dir, "--code", code, "--ckpt", ck], tmp)
    mm = json.load(open(os.path.join(reg_dir, "blind_manifest_dagr_dsec.json"), encoding="utf-8")) if c6 == 0 else {}
    check("blind_manifest dagr: refused without the checkpoint; with it, size and SHA-256 recorded",
          c5 == 1 and c6 == 0 and mm.get("checkpoint", {}).get("bytes") == 7 and
          mm["checkpoint"]["sha256"] == manifest.sha256_file(ck))


# --------------------------------------------------------------------------------------------- 4. forest
def forest_tests(reg):
    tabs = {c: synth.synth_table(6, 120, s, arms=("sync", "lag", "shift"), lam=0.4, cell=c)
            for c, s in (("cell_a", 1), ("cell_b", 2), ("cell_c", 3))}
    t = tabs["cell_c"]
    lag = np.asarray(t["arm"]) == schema.ARMS["lag"]
    t["par"] = np.where(lag, 0.5 * np.asarray(t["par_sync"]), t["par"])  # C_lag < 0: kappa below 0
    view = dict(dataset="pku", host="era", mode="step", aligned=False, reference="sync", value_path=False)
    ctx = dict(reg=reg, cfg=dict(combinations=dict(ca=dict(cells=["cell_a"]), cb=dict(cells=["cell_b"]),
                                                   cc=dict(cells=["cell_c"]))),
               cells=dict(cell_a=dict(view, pool=True), cell_b=dict(view, pool=False), cell_c=dict(view, pool=True)),
               tab=tabs, completed={c: True for c in tabs}, acceptance={c: "none" for c in tabs},
               results=dict(PE5=dict(combinations={n: dict(status="ok", testable=True) for n in ("ca", "cb", "cc")})))
    f = ep_gateu.forest(ctx, {})
    by = {e["cell"]: e for e in f["entries"]}
    check("forest: the pool: false cell is listed and stays out of the pooling",
          by["cell_b"]["member"] is False and "pool: false" in by["cell_b"]["note"])
    check("forest: a non-positive kappa is listed, not pooled, not truncated",
          by["cell_c"]["member"] is False and by["cell_c"]["kappa"]["est"] < 0 and "not pooled" in by["cell_c"]["note"])
    check("forest: the pooled estimate covers the remaining testable cell only",
          f["pooled"]["members"] == ["cell_a"] and f["prediction_interval"] is False)


def main(tmp):
    os.makedirs(tmp, exist_ok=True)
    reg = real_cfg()["registration"]
    claims_tests()
    manifest_tests(os.path.join(tmp, "manifest"))
    forest_tests(reg)
    end_to_end(os.path.join(tmp, "e2e"), reg)
    print("SELFTEST analyze", "FAILED: " + ", ".join(FAILS) if FAILS else "ALL PASSED")
    return 1 if FAILS else 0


if __name__ == "__main__":
    os.environ.setdefault("P11_LOCAL_TEST", "1")
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "."))
