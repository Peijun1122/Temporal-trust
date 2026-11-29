"""End-to-end self-test of the xcal pilot chain (xcal contract 2026-11-27, version 3, sections 3-8 and 13; criteria
version 2; review of WP-A and WP-G): synthetic dumps -> xscripts/xcal_run.py -> xcal.json -> xcal.gates.evaluate,
then the script layer (xscripts/xfreeze.py, xscripts/xgates_run.py).

Cells (tests/xcal_synth.py, 5 recordings each, PKU-like 40 ms frames, lags 1-4, label = true centre):
  x_faod_align_persist  primary align: persistent streams, stride 1, sync and lag passes, lam 0.45, mu 0
  x_cafr_fix0_s0        primary fix0: stateless, stride 2, sync, lag, withheld, events_withheld, lam 0.45, mu 0,
                        withheld clock offset b_w 1.5 px
  x_cafr_fix2_s0        primary fix2: the same with mu 2 frames (planted internal delay 80 ms)
  faod_pku_ts_persist   negative control: persistent, lam 0.03
  era_pku_s0            negative control: step, lam 0.03
Geometry: square boxes moving in every direction, per-frame rho 0.21-0.25 (label-free and label fast stratum), sizes
18-26 px, noise 0.3 px. At lam 0.45 the k = 4 lag box of such an object sits up to 0.45 box sizes behind the sync box
(lag-4 IoU at most 0.47): the version-1 partner rule (IoU >= 0.5) dropped every such pair and emptied the balanced
panel of the internal delay (3.5); the motion-gated partners of contract 3.2 version 2 keep them.
Checks:
  1. xcal_run.py (temporary explore config, --workers 2, --no-registration-check under P11_LOCAL_TEST=1) exits 0 and
     writes strict JSON (schema xcal.v2) with the section 5 keys of every cell.
  2. The numbers gates.py reads match the planted truths (lambda_hat_sub and lambda_lab_det on the rows of contract
     3.4 B near 0.45 and 0.03, mu_hat near 0 and 80 ms, fix2 lead_det near lam mu T = 36 ms, fix0 lead_det near 0, R
     and rms_reduction of the primaries high); the version-1 readout statistics are reported too.
  3. gates.evaluate(xcal.json, synthetic xaudit 'none', frozen criteria) gives GO with every check passed.
  4. The worker results recomputed in this process (no pool) give the same correction as the pooled run.
  5. Planting lam 0 in fix2's correction (model forced to zero) changes the verdict: G2 fails, one NO_GO trigger,
     INCONCLUSIVE. Reversing fix2's causal speed vA also fails G2. Zero models for fix0 and fix2: NO_GO (correction).
  6. xfreeze.py and xgates_run.py, run from a temporary copy of the gate code with a temporary P11_ROOT, write
     GATES.json with verdict GO for the same xcal.json (integrity warnings: computed without a registration).
  7. High-trust scenario (contract version 3; tests/xcal_synth.py HIGH_TRUST: lam 0.95, per-frame rho 0.22-0.5, the
     probes' readout truncated at 0.3 object sizes; controls lam 0.03): xcal_run.py and gates.evaluate give GO under
     criteria version 2 (lambda_hat_sub and lambda_lab_det near 0.95, lead_det of fix2 near 76 ms), while the readout
     lambda_lab and sync lag are truncated, and the same xcal.json with the version-1 gate inputs (lambda_hat iv fast
     against the readout lambda_lab, the readout sync_lag_ms) is NO_GO (trust) with G3 failed.

Run: P11_LOCAL_TEST=1 python tests/selftest_xcal_e2e.py <new empty tmpdir>   (numpy and PyYAML only; no detector, no
torch). Writes only below <tmpdir>; fixed seeds; about 2-4 minutes on a laptop.
"""
import copy
import hashlib
import json
import math
import os
import subprocess
import sys

import numpy as np
import yaml

CODE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, CODE)
from tests import xcal_synth  # noqa: E402
from xcal import freeze, gates, timing  # noqa: E402

FAILS = []
N_REC = 5
GEO = dict(rho_range=(0.21, 0.25), size_range=(18.0, 26.0), aspect_range=(1.0, 1.0), noise_px=0.3, T=120, n_obj=8)
CELLS = {  # cell: (dumps root below P11_ROOT, synthetic parameters, seed)
    "x_faod_align_persist": ("explore/dumps", dict(lam=0.45, mu=0.0, mode="persistent", arms=("sync", "lag")), 901),
    "x_cafr_fix0_s0": ("explore/dumps", dict(lam=0.45, mu=0.0, b_w=1.5, stride=2, mode="stateless"), 902),
    "x_cafr_fix2_s0": ("explore/dumps", dict(lam=0.45, mu=2.0, b_w=1.5, stride=2, mode="stateless"), 903),
    "faod_pku_ts_persist": ("dumps", dict(lam=0.03, mode="persistent", arms=("sync", "lag")), 904),
    "era_pku_s0": ("dumps", dict(lam=0.03, arms=("sync", "lag")), 905),
}
GEO_HT = dict(xcal_synth.HIGH_TRUST, noise_px=0.3, T=120, n_obj=8)  # lam 0.95, rho 0.22-0.5, readout cap 0.3 sizes
CELLS_HT = {  # the high-trust scenario of contract version 3 (section 13)
    "x_faod_align_persist": ("explore/dumps", dict(mu=0.0, mode="persistent", arms=("sync", "lag")), 911),
    "x_cafr_fix0_s0": ("explore/dumps", dict(mu=0.0, b_w=1.5, stride=2, mode="stateless"), 912),
    "x_cafr_fix2_s0": ("explore/dumps", dict(mu=2.0, b_w=1.5, stride=2, mode="stateless"), 913),
    "faod_pku_ts_persist": ("dumps", dict(lam=0.03, mode="persistent", arms=("sync", "lag")), 914),
    "era_pku_s0": ("dumps", dict(lam=0.03, arms=("sync", "lag")), 915),
}
with open(os.path.join(CODE, "config", "xcal_criteria.yaml"), "rb") as _f:
    CRIT_BYTES = _f.read()
CRIT = yaml.safe_load(CRIT_BYTES.decode("utf-8"))
LEVEL = float(CRIT["statistics"]["level"])
XAUDIT = {"schema": "xaudit.v1", "decision": {"dsec_label_offset": "none", "n_frames": 0, "rule": "synthetic"},
          "dsec_det": {"test": {"est": 2.0, "lo": -6.0, "hi": 10.0, "se": 3.5, "df": 12, "level": 0.95, "R": 13,
                                "n_ok": 13, "status": "ok", "n": 4000}}}


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + ("  ({})".format(info) if info else ""), flush=True)
    if not cond:
        FAILS.append(name)


def jsonable(x):
    """Plain JSON values as xcal_run.py writes them: numpy converted, nan and inf as None, keys as strings."""
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        v = float(x)
        return v if math.isfinite(v) else None
    return x


def num(x):
    return float("nan") if x is None else float(x)


def strict_load(path):
    def no_const(c):
        raise ValueError("non-JSON constant {}".format(c))
    with open(path, "rb") as f:
        return json.loads(f.read().decode("utf-8"), parse_constant=no_const)


def run(script, args, env, cwd=CODE):
    p = subprocess.run([sys.executable, script] + list(args), cwd=cwd, env=env, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, timeout=1500)
    return p.returncode, p.stdout.decode("utf-8", "replace")


def put(root, rel, data):
    path = os.path.join(root, *rel.split("/"))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "xb") as f:
        f.write(data)


def recompute(paths, cell):
    """Worker results of one cell in this process (no pool), in recording order."""
    params = timing.make_params(CRIT, "pku")
    res = [timing.worker({"path": p, "cell": cell, "params": params}) for p in paths]
    return sorted(res, key=lambda r: r["rec"]), params


def correction_of(res, params, mu, zero_model=False):
    """The xcal.json correction entry of a cell (as summarize_cell stores it) from worker results."""
    cf = CRIT["statistics"]["crossfit"]
    ks = sorted({int(k) for r in res if r["ok"] for k in r["meta"]["ks"]})
    co = timing.correction_block([r for r in res if r["ok"]], ks, mu, params, LEVEL, int(cf["n_folds"]),
                                 int(cf["seed"]), zero_model=zero_model)
    co.pop("stamps_ms")
    co.pop("bias_ms_all")
    return jsonable(co)


def gate_line(g):
    return "{} G1 {} G2 {} G3 {}; NO_GO trust {} correction {} ({})".format(
        g["verdict"], g["gate_status"]["G1"], g["gate_status"]["G2"], g["gate_status"]["G3"],
        g["no_go"]["trust"]["triggered"], g["no_go"]["correction"]["triggered"],
        ", ".join(g["no_go"]["correction"]["models"]))


def main(tmp):
    os.makedirs(tmp, exist_ok=True)
    root = os.path.join(tmp, "p11root")
    paths_of = {}
    for cell, (dumps, kw, seed) in sorted(CELLS.items()):
        p = dict(GEO)
        p.update(kw)
        shards = xcal_synth.synth_cell(cell, N_REC, seed, **p)
        paths_of[cell] = sorted(xcal_synth.write_shards(shards, os.path.join(root, dumps), cell))
    cfg = {"schema": "xcal.explore.v1",
           "roots": {"dumps": "explore/dumps", "results": "explore/results", "registration": "explore/registration"},
           "analysis_cells": {c: {"dumps": d, "dataset": "pku", "host": "synth"} for c, (d, _, _) in CELLS.items()}}
    cfg_path = os.path.join(tmp, "explore_e2e.yaml")
    with open(cfg_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("# synthetic explore config of tests/selftest_xcal_e2e.py\n" + yaml.safe_dump(cfg, sort_keys=True))
    env = dict(os.environ, P11_LOCAL_TEST="1", P11_ROOT=root, PYTHONDONTWRITEBYTECODE="1")
    env.pop("PYTHONPATH", None)

    # 1. xcal_run.py on the synthetic dumps, with a pool of two workers
    out = os.path.join(tmp, "xcal_out")
    rc, text = run(os.path.join(CODE, "xscripts", "xcal_run.py"),
                   ["--explore-config", cfg_path, "--out", out, "--workers", "2", "--no-registration-check"], env)
    check("1 xcal_run.py exits 0 on the five synthetic cells (pool of 2 workers)", rc == 0, "exit {}".format(rc))
    if rc != 0:
        print(text[-4000:])
        return finish()
    try:
        doc = strict_load(os.path.join(out, "xcal.json"))
        strict = True
    except ValueError as e:
        doc, strict = None, False
        print(e)
    check("1 xcal.json is strict JSON", strict)
    if doc is None:
        return finish()
    cells = doc.get("cells") or {}
    check("1 xcal.json: schema xcal.v2, criteria xcal.criteria.v2, 2 workers, every cell, criteria sha256 of the "
          "criteria bytes, no failed recording", doc.get("schema") == "xcal.v2" and doc.get("workers") == 2
          and doc.get("criteria_schema") == "xcal.criteria.v2" and sorted(cells) == sorted(CELLS)
          and doc.get("criteria_sha256") == hashlib.sha256(CRIT_BYTES).hexdigest()
          and all(c.get("n_recordings") == N_REC and not c.get("failed_recordings") for c in cells.values()),
          "{} {}".format(sorted(cells), {c: v.get("n_recordings") for c, v in cells.items()}))
    if sorted(cells) != sorted(CELLS):
        return finish()

    # 2. the statistics gates.py reads, against the planted truths
    roles = CRIT["cells"]["primary"]
    bad = []
    for cell in CELLS:
        lam = CELLS[cell][1]["lam"]
        c = cells[cell]
        for k in ("k1", "k2"):
            lh = num(c["lambda_hat"]["iv"][k]["fast"]["est"])
            ll = num(c["lambda_lab"][k]["fast"]["est"])
            hs = num(c["lambda_hat_sub"][k]["est"])
            ld = num(c["lambda_lab_det"][k]["est"])
            if not all(abs(x - lam) <= 0.1 * lam + 0.003 for x in (lh, ll, hs, ld)):
                bad.append("{} {} lambda_hat {:.4f} readout lambda_lab {:.4f} lambda_hat_sub {:.4f} lambda_lab_det "
                           "{:.4f} (planted {})".format(cell, k, lh, ll, hs, ld, lam))
    check("2 lambda_hat_sub and lambda_lab_det (rows of contract 3.4 B), lambda_hat (iv, fast) and the readout "
          "lambda_lab (no truncation in this scenario) near the planted lam at k = 1, 2", not bad, "; ".join(bad))
    m0 = cells[roles["fix0"]]["internal_delay"]["mu_hat_ms"]
    m2 = cells[roles["fix2"]]["internal_delay"]["mu_hat_ms"]
    check("2 mu_hat near the planted 0 and 80 ms (balanced panel, clock check b_w 1.5 px)",
          m0["status"] == "ok" and m2["status"] == "ok" and abs(num(m0["est"])) <= 5.0
          and abs(num(m2["est"]) - 80.0) <= 5.0, "fix0 {} [{}, {}], fix2 {} [{}, {}]".format(
              m0["est"], m0["lo"], m0["hi"], m2["est"], m2["lo"], m2["hi"]))
    lw = [num(cells[roles[r]]["internal_delay"]["L_w_px"]["est"]) for r in ("fix0", "fix2")]
    check("2 clock check L_w near -b_w = -1.5 px", all(abs(x + 1.5) <= 0.25 for x in lw), str(lw))
    l2 = -num(cells[roles["fix2"]]["sync_lag_ms"]["est"])
    l0 = -num(cells[roles["fix0"]]["sync_lag_ms"]["est"])
    check("2 readout sync lead (version-1 reference): fix2 near lam mu T = 36 ms with the interval below zero, fix0 "
          "near 0", abs(l2 - 36.0) <= 4.0 and num(cells[roles["fix2"]]["sync_lag_ms"]["hi"]) < 0 and abs(l0) <= 2.0,
          "fix2 {:.2f} ms, fix0 {:.2f} ms".format(l2, l0))
    d2 = -num(cells[roles["fix2"]]["sync_lag_det_ms"]["est"])
    d0 = -num(cells[roles["fix0"]]["sync_lag_det_ms"]["est"])
    check("2 lead_det (G3, detection boxes): fix2 within 15% of lam 80 ms = 36 ms with the interval below zero, "
          "|fix0| < 3 ms", abs(d2 - 36.0) <= 0.15 * 36.0 and num(cells[roles["fix2"]]["sync_lag_det_ms"]["hi"]) < 0
          and abs(d0) < 3.0, "fix2 {:.2f} ms, fix0 {:.2f} ms".format(d2, d0))
    corr_txt = []
    good = True
    for r in ("align", "fix0", "fix2"):
        co = cells[roles[r]]["correction"]
        corr_txt.append("{} R {:.3f} [{:.3f}, {:.3f}] rms red {:.3f} ages {}".format(
            r, num(co["R"]["est"]), num(co["R"]["lo"]), num(co["R"]["hi"]), num(co["rms_reduction"]["est"]),
            co["ages"]))
        good = (good and num(co["R"]["est"]) >= 0.8 and num(co["R"]["lo"]) >= 0.6
                and num(co["rms_reduction"]["est"]) >= 0.4)
    check("2 primaries: cross-fitted R >= 0.8 (lo >= 0.6), rms_reduction >= 0.4; fix2 ages exclude 2",
          good and cells[roles["fix2"]]["correction"]["ages"] == [0, 1, 3, 4]
          and cells[roles["fix0"]]["correction"]["ages"] == [1, 2, 3, 4], "; ".join(corr_txt))

    # 3. gates on the produced xcal.json
    g = gates.evaluate(doc, XAUDIT, CRIT)
    ok_go = g["verdict"] == "GO"
    check("3 gates.evaluate(xcal.json, xaudit 'none', criteria) gives GO", ok_go, gate_line(g))
    if not ok_go:
        for line in g["reasons"]:
            print("    " + line)
    allpass = all(c["status"] == "pass" for c in g["gates"]["G1"]["trust"] + g["gates"]["G1"]["delay"]
                  + g["gates"]["G2"]["models"] + g["gates"]["G2"]["negative_controls"]
                  + [g["gates"]["G3"]["fix2"], g["gates"]["G3"]["fix0"]])
    check("3 GO: 6 trust, 2 delay, 3 correction, 2 control and 2 lead checks pass, no NO_GO trigger, DSEC reportable",
          allpass and len(g["gates"]["G1"]["trust"]) == 6 and len(g["gates"]["G1"]["delay"]) == 2
          and len(g["gates"]["G2"]["models"]) == 3 and len(g["gates"]["G2"]["negative_controls"]) == 2
          and not g["no_go"]["trust"]["triggered"] and not g["no_go"]["correction"]["triggered"]
          and g["dsec"]["reportable"] is True)
    gj = json.dumps(gates.jsonable(g), allow_nan=False)
    check("3 the gate document is strict JSON and GATES.md renders", len(gj) > 1000
          and "Verdict: **GO**" in gates.render_md(g))

    # 4. in-process worker results equal the pooled run
    res2, params = recompute(paths_of[roles["fix2"]], roles["fix2"])
    co_same = correction_of(res2, params, 2.0)
    co_json = cells[roles["fix2"]]["correction"]
    same = (all(r["ok"] for r in res2) and co_same["n_rows"] == co_json["n_rows"]
            and abs(num(co_same["R"]["est"]) - num(co_json["R"]["est"])) <= 1e-12
            and abs(num(co_same["rms_reduction"]["hi"]) - num(co_json["rms_reduction"]["hi"])) <= 1e-12)
    check("4 fix2 worker results recomputed in process (no pool) give the same correction as the pooled run", same,
          "R {} vs {}".format(co_same["R"]["est"], co_json["R"]["est"]))

    # 5. plant lam 0 in fix2's correction, reverse its causal speed, zero two models
    doc_z = copy.deepcopy(doc)
    co_zero = correction_of(res2, params, 2.0, zero_model=True)
    doc_z["cells"][roles["fix2"]]["correction"] = co_zero
    gz = gates.evaluate(doc_z, XAUDIT, CRIT)
    f2 = [c for c in gz["gates"]["G2"]["models"] if c["model"] == "fix2"][0]
    check("5 lam 0 planted in fix2's correction: R = 0, rms_reduction = 0",
          abs(num(co_zero["R"]["est"])) <= 1e-12 and abs(num(co_zero["rms_reduction"]["est"])) <= 1e-12,
          "R {} rms_reduction {}".format(co_zero["R"]["est"], co_zero["rms_reduction"]["est"]))
    check("5 ... the verdict changes from GO to INCONCLUSIVE (G2 fails, fix2 triggers, one trigger is not NO_GO)",
          gz["verdict"] == "INCONCLUSIVE" and gz["gate_status"]["G2"] == "fail" and f2["status"] == "fail"
          and f2["no_go"] is True and gz["no_go"]["correction"]["models"] == ["fix2"]
          and not gz["no_go"]["correction"]["triggered"] and gz["gate_status"]["G1"] == "pass", gate_line(gz))
    res_rev = copy.deepcopy(res2)
    for r in res_rev:
        er = r["eval_rows"]
        er["vAx"], er["vAy"] = -er["vAx"], -er["vAy"]
    co_rev = correction_of(res_rev, params, 2.0)
    doc_r = copy.deepcopy(doc)
    doc_r["cells"][roles["fix2"]]["correction"] = co_rev
    gr = gates.evaluate(doc_r, XAUDIT, CRIT)
    check("5 reversed causal speed vA for fix2: R < 0 and the verdict is no longer GO (G2 fails)",
          num(co_rev["R"]["est"]) < 0 and gr["verdict"] != "GO" and gr["gate_status"]["G2"] == "fail",
          "R {:.3f}; {}".format(num(co_rev["R"]["est"]), gate_line(gr)))
    res0, params0 = recompute(paths_of[roles["fix0"]], roles["fix0"])
    doc_n = copy.deepcopy(doc_z)
    doc_n["cells"][roles["fix0"]]["correction"] = correction_of(res0, params0, 0.0, zero_model=True)
    gn = gates.evaluate(doc_n, XAUDIT, CRIT)
    check("5 zero models for fix0 and fix2: NO_GO (correction) with both models named, NO_GO precedes the rest",
          gn["verdict"] == "NO_GO" and gn["no_go"]["correction"]["triggered"]
          and sorted(gn["no_go"]["correction"]["models"]) == ["fix0", "fix2"] and not gn["no_go"]["trust"]["triggered"],
          gate_line(gn))

    # 6. the script layer: xfreeze.py and xgates_run.py from a copy of the gate code, temporary P11_ROOT
    code = os.path.join(tmp, "code_copy")
    for rel in ("p11/__init__.py", "p11/guard.py", "p11/manifest.py", "xcal/__init__.py", "xcal/gates.py",
                "xcal/freeze.py", "xscripts/xgates_run.py", "xscripts/xfreeze.py") + tuple(freeze.FROZEN_CONFIG):
        with open(os.path.join(CODE, *rel.split("/")), "rb") as f:
            put(code, rel, f.read())
    for rel in freeze.FROZEN_FIXED:
        src = os.path.join(CODE, *rel.split("/"))
        if os.path.isfile(src):
            with open(src, "rb") as f:
                put(code, rel, f.read())
        else:
            put(code, rel, "# stub of {}\n".format(rel).encode("utf-8"))
    groot = os.path.join(tmp, "p11root_gates")
    os.makedirs(groot)
    genv = dict(env, P11_ROOT=groot)
    xa_dir = os.path.join(tmp, "xaudit_synth")
    os.makedirs(xa_dir)
    with open(os.path.join(xa_dir, "xaudit.json"), "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(XAUDIT, indent=1, allow_nan=False) + "\n")
    rc, txt = run(os.path.join(code, "xscripts", "xfreeze.py"), [], genv, cwd=code)
    ok_f = rc == 0 and "verify: ok" in txt
    check("6 xfreeze.py builds a registration of the copied gate code", ok_f, "" if ok_f else txt[-600:])
    gout = os.path.join(tmp, "gates_out")
    rc, txt = run(os.path.join(code, "xscripts", "xgates_run.py"), ["--xcal", out, "--xaudit", xa_dir, "--out", gout],
                  genv, cwd=code)
    gpath = os.path.join(gout, "GATES.json")
    ok6 = rc == 0 and os.path.isfile(gpath) and "[xgates] VERDICT GO (" in txt
    check("6 xgates_run.py on the produced xcal.json writes GATES.json with verdict GO (exit 0)", ok6,
          "" if ok6 else txt[-800:])
    if ok6:
        gd = strict_load(gpath)
        integ = gd.get("integrity") or {}
        check("6 GATES.json: verdict GO, frozen criteria match xcal.json, warnings for the unregistered xcal run",
              gd["verdict"] == "GO" and integ.get("xcal_criteria_match") is True
              and integ.get("xcal_registration_verified") is False and len(integ.get("warnings") or []) >= 2
              and gd["inputs"]["registration"]["verified"] is True, "{} warnings".format(len(integ.get("warnings")
                                                                                            or [])))
    high_trust(tmp, env)
    return finish()


def version1_inputs(doc, roles):
    """Copy of an xcal.json whose gate inputs are the version-1 ones: lambda_hat_sub := lambda_hat iv fast,
    lambda_lab_det := the readout lambda_lab fast, sync_lag_det_ms := the readout sync_lag_ms (primaries)."""
    d = copy.deepcopy(doc)
    for cell in roles.values():
        c = d["cells"][cell]
        for kk in list(c["lambda_hat_sub"]):
            c["lambda_hat_sub"][kk] = c["lambda_hat"]["iv"][kk]["fast"]
            c["lambda_lab_det"][kk] = c["lambda_lab"][kk]["fast"]
        c["sync_lag_det_ms"] = c["sync_lag_ms"]
    return d


def high_trust(tmp, env):
    """7. The high-trust scenario of contract version 3 (lam 0.95, readout truncated at 0.3 object sizes)."""
    root = os.path.join(tmp, "p11root_ht")
    for cell, (dumps, kw, seed) in sorted(CELLS_HT.items()):
        p = dict(GEO_HT)
        p.update(kw)
        xcal_synth.write_shards(xcal_synth.synth_cell(cell, N_REC, seed, **p), os.path.join(root, dumps), cell)
    cfg = {"schema": "xcal.explore.v1",
           "roots": {"dumps": "explore/dumps", "results": "explore/results", "registration": "explore/registration"},
           "analysis_cells": {c: {"dumps": d, "dataset": "pku", "host": "synth"} for c, (d, _, _) in CELLS_HT.items()}}
    cfg_path = os.path.join(tmp, "explore_e2e_ht.yaml")
    with open(cfg_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("# synthetic explore config (high trust) of tests/selftest_xcal_e2e.py\n"
                + yaml.safe_dump(cfg, sort_keys=True))
    out = os.path.join(tmp, "xcal_out_ht")
    rc, text = run(os.path.join(CODE, "xscripts", "xcal_run.py"),
                   ["--explore-config", cfg_path, "--out", out, "--workers", "2", "--no-registration-check"],
                   dict(env, P11_ROOT=root))
    check("7 high trust: xcal_run.py exits 0 (lam 0.95, readout truncated at 0.3 object sizes)", rc == 0,
          "exit {}".format(rc))
    if rc != 0:
        print(text[-4000:])
        return
    doc = strict_load(os.path.join(out, "xcal.json"))
    cells = doc["cells"]
    roles = CRIT["cells"]["primary"]
    lam = GEO_HT["lam"]
    txt, good, trunc = [], True, True
    for r in ("align", "fix0", "fix2"):
        c = cells[roles[r]]
        for k in ("k1", "k2"):
            hs, ld = num(c["lambda_hat_sub"][k]["est"]), num(c["lambda_lab_det"][k]["est"])
            ro = num(c["lambda_lab"][k]["fast"]["est"])
            good = good and abs(hs - lam) <= 0.08 * lam and abs(ld - hs) <= 0.08 * hs
            trunc = trunc and ro < 0.5 * lam
            txt.append("{} {} {:.3f}/{:.3f} (readout {:.3f})".format(r, k, hs, ld, ro))
    check("7 high trust: lambda_hat_sub and lambda_lab_det near 0.95 on the rows of B (8%), while the readout "
          "lambda_lab is truncated below lam / 2 at k = 1, 2", good and trunc, "; ".join(txt))
    f2, f0 = cells[roles["fix2"]], cells[roles["fix0"]]
    d2, d0 = -num(f2["sync_lag_det_ms"]["est"]), -num(f0["sync_lag_det_ms"]["est"])
    r2 = -num(f2["sync_lag_ms"]["est"])
    m0, m2 = num(f0["internal_delay"]["mu_hat_ms"]["est"]), num(f2["internal_delay"]["mu_hat_ms"]["est"])
    check("7 high trust: lead_det of fix2 within 15% of lam 80 ms = 76 ms, |fix0| < 3 ms, readout lead of fix2 "
          "truncated below 10 ms, mu_hat within 6 ms of 0 and 80 ms",
          abs(d2 - lam * 80.0) <= 0.15 * lam * 80.0 and abs(d0) < 3.0 and r2 < 10.0 and abs(m0) <= 6.0
          and abs(m2 - 80.0) <= 6.0,
          "lead_det fix2 {:.2f} fix0 {:.2f} ms, readout lead fix2 {:.2f} ms, mu_hat {:.2f} / {:.2f} ms".format(
              d2, d0, r2, m0, m2))
    g = gates.evaluate(doc, XAUDIT, CRIT)
    check("7 high trust: gates.evaluate gives GO under criteria version 2", g["verdict"] == "GO", gate_line(g))
    if g["verdict"] != "GO":
        for line in g["reasons"]:
            print("    " + line)
    g1 = gates.evaluate(version1_inputs(doc, roles), XAUDIT, CRIT)
    check("7 high trust, contrast: the version-1 gate inputs (lambda_hat iv fast vs the readout lambda_lab, readout "
          "sync lag) on the same xcal.json give NO_GO (trust) with G3 failed",
          g1["verdict"] == "NO_GO" and g1["no_go"]["trust"]["triggered"] and g1["gate_status"]["G3"] == "fail",
          gate_line(g1) + "; trust models missing: {}".format(", ".join(g1["no_go"]["trust"]["models"])))


def finish():
    print("SELFTEST xcal_e2e", "FAILED: " + ", ".join(FAILS) if FAILS else "ALL PASSED")
    return 1 if FAILS else 0


if __name__ == "__main__":
    os.environ.setdefault("P11_LOCAL_TEST", "1")
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "."))
