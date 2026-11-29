"""Self-test of the xcal gates and freeze (xcal contract 2026-11-27, version 3, sections 6-8 and 13, WP-G; criteria
version 2).

Checks:
- config/xcal_criteria.yaml parses, has LF endings, is schema xcal.criteria.v2 (amended 2026-11-27, supersedes the
  version-1 registration, amendment text with the reasons), holds every key xcal/gates.py reads (a copy pruned to
  gates.CRITERIA_KEYS gives the same gate results), keeps the frozen values of section 6 (label.match_iou replaced by
  label.association, trust_min_rows 50, every other value of version 1 kept), and equals the contract's section 6 block
  byte for byte when the contract file sits next to the code root (SKIP otherwise, e.g. on the server); check_criteria
  reports a wrong schema and evaluate refuses it.
- xcal.gates.evaluate on hand-made xcal.json documents (schema xcal.v2): verdicts GO, PARTIAL, NO_GO (trust), NO_GO
  (correction) and INCONCLUSIVE; G1 trust reads lambda_hat_sub and lambda_lab_det (rows of contract 3.4 B) and G3 reads
  sync_lag_det_ms (contract 3.4 C), never the version-1 readout statistics; fewer than trust_min_rows rows or a missing
  row count is insufficient and never a NO_GO trigger; boundary values; insufficient or missing statistics never
  trigger NO_GO; a correction computed at another internal delay than the registered one is not used; DSEC
  reportability from an xaudit document; evaluate does no file I/O and does not change its inputs; GATES.md text and
  JSON output.
- xcal.freeze build/verify round trip in a temporary code copy: folder contents, SHA256SUMS written last, hashes of the
  bytes as stored (CRLF kept), a changed frozen code file or config fails verify, an added .py under xcal/ (or .sh under
  xscripts/) is reported as extra, a missing file as missing, a tampered registration folder fails, the RFC 3161 token
  imprint check, a second build is refused without supersede and records the superseded folder with it, newest().
- xscripts/xfreeze.py and xscripts/xgates_run.py run from a second temporary code copy with a temporary P11_ROOT:
  refusal without a registration, refusal of a changed criteria file (--criteria and in the code tree) and of an added
  .py, refusal of an xcal.json of schema xcal.v1 and of frozen criteria of schema xcal.criteria.v1, GATES.json and
  GATES.md written once and never overwritten, default inputs = newest result folders.

Run: P11_LOCAL_TEST=1 python tests/selftest_xgates.py <new empty tmpdir>   (standard library and PyYAML only; no
numpy, no torch; writes only below <tmpdir>; never writes into the code tree)
"""
import ast
import builtins
import copy
import hashlib
import importlib.util
import io
import json
import os
import py_compile
import re
import shutil
import subprocess
import sys

sys.dont_write_bytecode = True  # never leave __pycache__ in the code tree
CODE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, CODE)
import yaml  # noqa: E402

FAILS = []
MINE = ["xcal/gates.py", "xcal/freeze.py", "xscripts/xgates_run.py", "xscripts/xfreeze.py", "tests/selftest_xgates.py"]
ROLES = {"align": "x_faod_align_persist", "fix0": "x_cafr_fix0_s0", "fix2": "x_cafr_fix2_s0"}
CONTROLS = ["faod_pku_ts_persist", "era_pku_s0"]
MU = {"x_faod_align_persist": 0, "x_cafr_fix0_s0": 0, "x_cafr_fix2_s0": 2, "x_cafr_mix_s0": 1.25,
      "faod_pku_align": 0, "faod_pku_ts": 0, "faod_pku_ts_persist": 0, "era_pku_s0": 0,
      "era_dsec_hr": 1, "era_dsec_ctaa": 1, "era_dsec_noctaa": 1}
PLANTED = {"x_cafr_fix0_s0": 0.0, "x_cafr_fix2_s0": 80.0}

# section 6 values that are not prose (the prose strings are covered by the byte comparison with the contract)
EXPECTED = {
    "schema": "xcal.criteria.v2", "created": "2026-11-27", "amended": "2026-11-27",
    "supersedes": "xcal_20261127_023314",
    "cells": {"primary": dict(ROLES), "negative_controls": list(CONTROLS),
              "exploratory": ["x_cafr_mix_s0", "faod_pku_align", "faod_pku_ts", "era_dsec_hr", "era_dsec_ctaa",
                              "era_dsec_noctaa"]},
    "planted_internal_delay_ms": dict(PLANTED),
    "correction_internal_delay_frames": dict(MU),
    "label_free": {"score_min": 0.3, "dedupe_iou": 0.7, "track_gate_by_stride": {1: 0.75, 2: 1.2},
                   "max_log_size_ratio": 0.4700036292457356, "max_gap": 2, "partner_score_min": 0.1,
                   "partner_match": {"mode": "motion_gate", "perp_frac": 0.5, "ahead_frac": 0.5, "behind_slack": 0.25,
                                     "max_log_size_ratio": 0.4700036292457356, "ambiguity_margin": 0.25,
                                     "fallback_iou": {"lag": 0.5, "withheld": 0.3}},
                   "fast_rho_int": 0.2, "moving_rho_total": 0.10,
                   "rho_bin_edges": [0.10, 0.13, 0.17, 0.24, 0.36], "min_bin_rows": 50, "lambda_clip": [-0.5, 1.5],
                   "estimator": "iv"},
    "label": {"association": {"mode": "motion_gate", "perp_frac": 0.5, "window_frames": 3, "slack": 0.25,
                              "static_frac": 0.5, "max_log_size_ratio": 0.4700036292457356, "ambiguity_margin": 0.25,
                              "fallback_iou": 0.5},
              "min_side_px": {"pku": 5, "dsec": 10},
              "strata": {"pku": {"fast_rho_per_interval": 0.2, "small_size_px": 16.0},
                         "dsec": {"fast_rho_per_interval": 0.2, "small_size_px": 24.0}},
              "min_rho": 0.10},
    "statistics": {"level": 0.95, "crossfit": {"n_folds": 2, "seed": 20261124, "refit_in_jackknife": True}},
    "gates": {"G1_readable": {"trust_ks": [1, 2], "trust_models": ["align", "fix0", "fix2"], "trust_tolerance": 0.25,
                              "trust_min_rows": 50, "delay_models": ["fix0", "fix2"], "delay_tolerance_ms": 20.0},
              "G2_correctable": {"models": ["align", "fix0", "fix2"], "min_R": 0.50, "min_R_lo": 0.30,
                                 "min_rms_reduction": 0.20,
                                 "negative_controls": {"max_rms_ratio": 1.02, "max_bias_increase_ms": 0.5}},
              "G3_reversal": {"min_lead_fix2_ms": 10.0, "fix2_ci_below_zero": True, "max_lead_fix0_ms": 5.0}},
    "decision": {"miss_tolerance": 0.40, "no_go_R": 0.30},
    "dsec": {"frame_ms": 50.0, "half_frame_ms": 25.0},
}
TOP_KEYS = {"schema", "created", "amended", "supersedes", "amendment", "cells", "planted_internal_delay_ms",
            "correction_internal_delay_frames", "label_free", "label", "statistics", "gates", "decision", "dsec",
            "predictions"}
ROWS = 400  # rows of contract 3.4 B in the hand-made documents (trust_min_rows is 50)


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + ("  ({})".format(info) if info else ""), flush=True)
    if not cond:
        FAILS.append(name)


def skip(name, why):
    print("SKIP {}  ({})".format(name, why), flush=True)


def raises(fn, exc):
    try:
        fn()
    except exc:
        return True
    except Exception:
        return False
    return False


def load_modules():
    """xcal.gates and xcal.freeze: package import, else by file path (xcal/__init__.py is WP-A's file)."""
    try:
        from xcal import freeze, gates
        return gates, freeze, "package import"
    except Exception as e:  # ImportError, or an error inside another WP's xcal/__init__.py
        print("[selftest_xgates] package import of xcal failed ({}); loading by file path".format(e), flush=True)
    mods = {}
    for name in ("gates", "freeze"):
        spec = importlib.util.spec_from_file_location("xcal_" + name, os.path.join(CODE, "xcal", name + ".py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mods[name] = mod
    return mods["gates"], mods["freeze"], "file path"


def read_bytes(path):
    with open(path, "rb") as f:
        return f.read()


def put(root, rel, data):
    """Write a new file below root (never over an existing one)."""
    path = os.path.join(root, *rel.split("/"))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "xb") as f:
        f.write(data)
    return path


def rewrite(path, data):
    """Replace a file's bytes inside a temporary code copy (test fixture only)."""
    with open(path, "wb") as f:
        f.write(data)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def norm(p):
    return os.path.normcase(os.path.realpath(os.path.abspath(p)))


def sub_match(have, want, path=""):
    """Paths below which `have` differs from `want` (every key of want must exist in have with an equal value)."""
    bad = []
    if isinstance(want, dict):
        if not isinstance(have, dict):
            return [path or "/"]
        for k, v in want.items():
            if k not in have:
                bad.append("{}/{} missing".format(path, k))
            else:
                bad += sub_match(have[k], v, "{}/{}".format(path, k))
        return bad
    if type(have) is bool or type(want) is bool:
        return [] if (type(have) is type(want) and have == want) else [path]
    if isinstance(want, (int, float)) and isinstance(have, (int, float)):
        return [] if have == want else [path]
    return [] if have == want else [path]


# ------------------------------------------------------------------------------------------------ hand-made docs
def iv(est, lo=None, hi=None, status="ok", level=0.95, n=None):
    """Jackknife dict as xcal.json stores it (p11.stats keys without theta_loo; nan as None)."""
    if status == "ok":
        lo = est - 0.05 if lo is None else lo
        hi = est + 0.05 if hi is None else hi
    se = (hi - lo) / 4.0 if (lo is not None and hi is not None) else None
    d = {"est": est, "lo": lo, "hi": hi, "se": se, "df": 43, "level": level, "R": 44,
         "n_ok": 44 if status == "ok" else 0, "status": status}
    if status != "ok":
        d["why"] = "fewer than 3 recordings"
    if n is not None:
        d["n"] = n
    return d


def lam_block(fast):
    return {"k{}".format(k): {"fast": fast[k], "moving": iv(0.35), "bins": [iv(0.30 + 0.02 * b) for b in range(5)]}
            for k in sorted(fast)}


def cell_doc(cell, role, host, dataset="pku", interval_ms=40.0, stride=1, ks=(1, 2, 3, 4)):
    """One xcal.json (schema xcal.v2) cell; the version-1 readout statistics (lambda_lab, sync_lag_ms) are truncated
    on purpose (lambda_lab 0.05, readout lead 0): the gates of criteria version 2 never read them."""
    planted = PLANTED.get(cell, 0.0)
    mu = MU.get(cell, 0)
    ages = [a for a in range(0, max(ks) + 1) if a != mu]
    return {
        "dataset": dataset, "host": host, "mode": "step", "interval_ms": interval_ms, "stride": stride,
        "ks": list(ks), "n_recordings": 44, "failed_recordings": [], "role": role,
        "lambda_hat": {"iv": lam_block({k: iv(0.40, 0.33, 0.47) for k in ks}),
                       "sym": lam_block({k: iv(0.39, 0.32, 0.46) for k in ks})},
        "lambda_hat_sub": {"k{}".format(k): iv(0.40, 0.33, 0.47, n=ROWS) for k in ks},
        "lambda_lab_det": {"k{}".format(k): iv(0.42, 0.36, 0.48, n=ROWS) for k in ks},
        "sync_lag_det_ms": iv(-1.0, -4.0, 2.0, n=2 * ROWS),
        "lambda_lab": {"k{}".format(k): {"fast": iv(0.05, 0.03, 0.07), "fast_or_small": iv(0.06)} for k in ks},
        "latency_lab_ms": {"k{}".format(k): iv(16.0 * k, 14.0 * k, 18.0 * k) for k in ks},
        "sync_lag_ms": iv(0.0, -3.0, 3.0),
        "internal_delay": {"available": True, "mu_frames_config": mu, "L_w_px": iv(-1.5, -2.0, -1.0),
                           "curve_px": {str(a): 0.5 * a - 1.0 for a in range(0, max(ks) + 1)},
                           "mu_hat_ms": iv(planted + 4.0, planted - 6.0, planted + 14.0)},
        "correction": {"mu_frames": mu, "ages": ages, "n_rows": 5000,
                       "bias_ms_before": {str(a): 20.0 * (a - mu) for a in ages},
                       "bias_ms_after": {str(a): 2.0 * (a - mu) for a in ages},
                       "n_by_age": {str(a): 1000 for a in ages},
                       "R": iv(0.70, 0.55, 0.85), "rms_px_before": 3.0, "rms_px_after": 2.0,
                       "rms_reduction": iv(0.33, 0.25, 0.41),
                       "bias_pooled_ms_before": 30.0, "bias_pooled_ms_after": 3.0, "transfer": None},
        "timing_card": {}, "stride_emulation": None, "diag": {},
    }


def base_doc():
    """xcal.json (schema xcal.v2) on which every gate passes (verdict GO)."""
    cells = {"x_faod_align_persist": cell_doc("x_faod_align_persist", "primary", "faod"),
             "x_cafr_fix0_s0": cell_doc("x_cafr_fix0_s0", "primary", "cafr", stride=2),
             "x_cafr_fix2_s0": cell_doc("x_cafr_fix2_s0", "primary", "cafr", stride=2)}
    cells["x_cafr_fix2_s0"]["sync_lag_det_ms"] = iv(-20.0, -28.0, -12.0, n=2 * ROWS)
    for c in CONTROLS:
        d = cell_doc(c, "negative_control", "faod" if c.startswith("faod") else "era")
        d["correction"].update(rms_px_before=3.0, rms_px_after=3.0, bias_pooled_ms_before=2.0,
                               bias_pooled_ms_after=2.2, R=iv(0.02, -0.30, 0.34), rms_reduction=iv(0.0, -0.01, 0.01))
        cells[c] = d
    mix = cell_doc("x_cafr_mix_s0", "exploratory", "cafr", stride=2)
    mix["lambda_hat"]["iv"]["k1"]["fast"] = iv(0.25, 0.20, 0.30)
    cells["x_cafr_mix_s0"] = mix
    cells["era_dsec_hr"] = cell_doc("era_dsec_hr", "exploratory", "era", dataset="dsec", interval_ms=50.0,
                                    ks=(1, 2, 3))
    return {"schema": "xcal.v2", "created": "2026-11-28T10:00:00+08:00", "code_root": "/root/autodl-tmp/paper11/code",
            "registration": {"dir": None, "sha256sums_sha256": None, "verified": False},
            "criteria_schema": "xcal.criteria.v2", "criteria_sha256": "0" * 64, "explore_config_sha256": "0" * 64,
            "workers": 4, "cells": cells}


def xaudit_doc(offset, delta):
    return {"schema": "xaudit.v1", "created": "2026-11-28T09:00:00+08:00", "config": {},
            "pku": {"pooled": iv(1.0, -2.0, 4.0), "by_condition": {}, "n_boxes": 1000, "n_recordings": 44,
                    "injected": {}},
            "dsec_det": {"test": delta, "train": None, "per_sequence": {}, "timestamp_check": {}},
            "decision": {"dsec_label_offset": offset, "n_frames": 0, "rule": "round(delta/50 ms) == 0 ..."},
            "pairing_table": []}


def fast(doc, cell, k, hat=None, lab=None, n=ROWS):
    """Set the G1 trust inputs of a cell at lag k: lambda_hat_sub (hat) and lambda_lab_det (lab), the label-free and
    the label-referenced frame trust on the rows of contract 3.4 B; an IV without n gets n rows."""
    c = doc["cells"][cell]
    if hat is not None:
        c["lambda_hat_sub"]["k{}".format(k)] = dict(hat, n=hat.get("n", n))
    if lab is not None:
        c["lambda_lab_det"]["k{}".format(k)] = dict(lab, n=lab.get("n", n))


def lag_det(doc, cell, sl):
    """Set the G3 statistic sync_lag_det_ms of a cell (contract 3.4 C)."""
    doc["cells"][cell]["sync_lag_det_ms"] = dict(sl, n=sl.get("n", 2 * ROWS))


def scen(*mutations):
    d = base_doc()
    for m in mutations:
        m(d)
    return d


# ------------------------------------------------------------------------------------------------- criteria part
def contract_block():
    """Section 6 YAML block of the contract (bytes with LF), or None when the contract is not next to the code root."""
    path = os.path.join(os.path.dirname(CODE), "xcal_contract_2026-11-27.md")
    if not os.path.isfile(path):
        return None
    text = read_bytes(path).decode("utf-8").replace("\r\n", "\n")
    i = text.find("## 6. Criteria file")
    j = text.find("```yaml\n", i)
    k = text.find("```", j + 8)
    if i < 0 or j < 0 or k < 0:
        return None
    return text[j + 8:k].encode("utf-8")


def prune(criteria, paths):
    out = {}
    for path in paths:
        src, dst = criteria, out
        for p in path[:-1]:
            src = src[p]
            dst = dst.setdefault(p, {})
        dst[path[-1]] = copy.deepcopy(src[path[-1]])
    return out


def test_criteria(gates):
    path = os.path.join(CODE, "config", "xcal_criteria.yaml")
    raw = read_bytes(path)
    check("criteria file has LF line endings only", b"\r" not in raw)
    crit = yaml.safe_load(raw.decode("utf-8"))
    check("criteria file parses as a YAML mapping", isinstance(crit, dict))
    check("criteria contain every key gates.py reads (check_criteria)", gates.check_criteria(crit) == [],
          str(gates.check_criteria(crit)))
    check("criteria keep every top-level key of section 6 (later analyses only add blocks)", TOP_KEYS <= set(crit),
          str(sorted(crit)))
    bad = sub_match(crit, EXPECTED)
    check("criteria values equal section 6 (thresholds, cells, delays, label-free settings)", not bad, str(bad))
    lf = crit.get("label_free") or {}
    gone = [k for k in ("pass_match_iou", "clock_match_iou") if k in lf]
    check("criteria (contract version 2): pass_match_iou and clock_match_iou replaced by partner_score_min and "
          "partner_match (motion gate with ambiguity margin 0.25, IoU fallback lag 0.5 / withheld 0.3)", not gone
          and set(lf.get("partner_match") or {}) == set(EXPECTED["label_free"]["partner_match"]), str(gone))
    lb = crit.get("label") or {}
    check("criteria version 2 (contract version 3): label.match_iou replaced by label.association (motion gate, "
          "window 3 frames x 1.25 + 0.5 sizes, margin 0.25, IoU fallback 0.5 for labels without motion)",
          "match_iou" not in lb and set(lb.get("association") or {}) == set(EXPECTED["label"]["association"])
          and gates.check_criteria(crit) == [])
    amend = str(crit.get("amendment") or "")
    check("criteria version 2: schema xcal.criteria.v2, created kept, amended the same day, supersedes the version-1 "
          "registration, amendment names the reasons (readout truncation, IoU association, before any gate cell, "
          "version-1 verdict from the frozen version-1 code)",
          crit.get("schema") == gates.CRITERIA_SCHEMA == "xcal.criteria.v2" and crit.get("created") == "2026-11-27"
          and crit.get("amended") == "2026-11-27" and crit.get("supersedes") == "xcal_20261127_023314"
          and all(w in amend for w in ("truncated", "IoU >= 0.5", "before any gate cell", "lambda_lab_det",
                                       "sync_lag_det_ms", "frozen version-1 code")), amend[:120])
    g1 = crit["gates"]["G1_readable"]
    check("criteria version 2: G1 trust on the rows of contract 3.4 B against lambda_lab_det with trust_min_rows 50; "
          "G3 statistic sync_lag_det_ms; NO_GO_trust against lambda_lab_det",
          g1.get("trust_min_rows") == 50 and "lambda_lab_det" in g1.get("trust_rule", "")
          and "3.4 B" in g1.get("trust_rule", "") and "insufficient" in g1.get("trust_rule", "")
          and str(crit["gates"]["G3_reversal"].get("statistic", "")).startswith("sync_lag_det_ms")
          and "sync_lag_det_ms" in crit["gates"]["G3_reversal"].get("pass", "")
          and "lambda_lab_det" in crit["decision"].get("NO_GO_trust", ""))
    block = contract_block()
    if block is None:
        skip("criteria file equals the contract section 6 block byte for byte", "contract file not found")
    elif set(crit) - TOP_KEYS:
        skip("criteria file equals the contract section 6 block byte for byte",
             "later analyses added blocks {}".format(sorted(set(crit) - TOP_KEYS)))
    else:
        check("criteria file equals the contract section 6 block byte for byte", raw == block,
              "{} vs {} bytes".format(len(raw), len(block)))
    pruned = prune(crit, gates.CRITERIA_KEYS)
    xa = xaudit_doc("none", iv(3.0, -6.0, 12.0))
    same = True
    for doc in (base_doc(), scen(lambda d: fast(d, ROLES["align"], 1, hat=iv(0.10)),
                                 lambda d: fast(d, ROLES["fix0"], 2, hat=iv(0.10))),
                scen(lambda d: d["cells"].pop(ROLES["fix2"]))):
        full = gates.jsonable(gates.evaluate(doc, xa, crit))
        part = gates.jsonable(gates.evaluate(doc, xa, pruned))
        for key in ("verdict", "gate_status", "no_go", "gates", "dsec", "thresholds"):
            same = same and full[key] == part[key]
    check("criteria pruned to gates.CRITERIA_KEYS give the same gate results (gates.py reads nothing else)", same)
    worse = copy.deepcopy(crit)
    del worse["gates"]["G2_correctable"]["min_R"]
    check("check_criteria reports a missing key", gates.check_criteria(worse) == ["gates.G2_correctable.min_R"])
    check("evaluate refuses criteria with a missing key (ValueError)",
          raises(lambda: gates.evaluate(base_doc(), None, worse), ValueError))
    worse2 = copy.deepcopy(crit)
    worse2["gates"]["G1_readable"]["trust_tolerance"] = "a quarter"
    check("evaluate refuses a threshold that is not a number (ValueError)",
          raises(lambda: gates.evaluate(base_doc(), None, worse2), ValueError))
    v1 = copy.deepcopy(crit)
    v1["schema"] = "xcal.criteria.v1"
    check("check_criteria reports criteria of another schema (version 1) and evaluate refuses them (ValueError)",
          gates.check_criteria(v1) == ["schema 'xcal.criteria.v1' (expected 'xcal.criteria.v2')"]
          and raises(lambda: gates.evaluate(base_doc(), None, v1), ValueError), str(gates.check_criteria(v1)))
    worse4 = copy.deepcopy(crit)
    del worse4["gates"]["G1_readable"]["trust_min_rows"]
    worse5 = copy.deepcopy(crit)
    worse5["label_free"]["estimator"] = "sym"
    check("check_criteria needs trust_min_rows; evaluate refuses an estimator other than iv (ValueError)",
          gates.check_criteria(worse4) == ["gates.G1_readable.trust_min_rows"]
          and raises(lambda: gates.evaluate(base_doc(), None, worse5), ValueError))
    check("evaluate refuses an xcal document that is not a mapping (ValueError)",
          raises(lambda: gates.evaluate([], None, crit), ValueError))
    for rel in ("config/explore.yaml", "config/training_explore.yaml"):
        p = os.path.join(CODE, *rel.split("/"))
        if not os.path.isfile(p):
            skip("{} parses as a YAML mapping (needed by the freeze)".format(rel), "not written yet")
            continue
        try:
            ok = isinstance(yaml.safe_load(read_bytes(p).decode("utf-8")), dict) and b"\r" not in read_bytes(p)
        except Exception:
            ok = False
        check("{} parses as a YAML mapping with LF endings (needed by the freeze)".format(rel), ok)
    return crit


# ---------------------------------------------------------------------------------------------------- gates part
def test_gates(gates, crit):
    def ev(doc, xa=None, c=None):
        return gates.evaluate(doc, xa, crit if c is None else c)

    def st(doc):
        return doc["verdict"], doc["gate_status"]["G1"], doc["gate_status"]["G2"], doc["gate_status"]["G3"]

    xa_none = xaudit_doc("none", iv(3.0, -6.0, 12.0))
    # GO
    d = ev(base_doc(), xa_none)
    check("gates GO: every gate passes", st(d) == ("GO", "pass", "pass", "pass"), str(st(d)))
    check("gates GO: no NO_GO trigger", not d["no_go"]["trust"]["triggered"] and not
          d["no_go"]["correction"]["triggered"])
    check("gates GO: 6 trust, 2 delay, 3 correction, 2 control checks",
          (len(d["gates"]["G1"]["trust"]), len(d["gates"]["G1"]["delay"]), len(d["gates"]["G2"]["models"]),
           len(d["gates"]["G2"]["negative_controls"])) == (6, 2, 3, 2))
    t0 = d["gates"]["G1"]["trust"][0]
    check("gates GO: trust check records its inputs (lambda_hat_sub, lambda_lab_det, rows, ratio, thresholds)",
          t0["model"] == "align" and t0["k"] == 1 and t0["cell"] == ROLES["align"]
          and abs(t0["ratio"] - 0.40 / 0.42) < 1e-12 and t0["lambda_lab_det"]["lo"] == 0.36
          and t0["lambda_hat_sub"]["est"] == 0.40 and t0["n_rows"] == ROWS
          and t0["thresholds"]["trust_tolerance"] == 0.25 and t0["thresholds"]["trust_min_rows"] == 50
          and t0["within"] is True)
    lead2 = d["gates"]["G3"]["fix2"]
    check("gates GO: G3 lead = -sync_lag_det_ms (fix2 lead 20 ms, interval below zero; the readout lead 0 ms of "
          "version 1 is not read)", lead2["lead_ms"] == 20.0 and lead2["ci_below_zero"] is True
          and lead2["statistic"] == "sync_lag_det_ms" and d["gates"]["G3"]["fix0"]["lead_ms"] == 1.0)
    check("gates v2: G1 does not read the version-1 readout lambda_lab (truncated to 0.05 in every cell: still GO)",
          d["verdict"] == "GO" and base_doc()["cells"][ROLES["align"]]["lambda_lab"]["k1"]["fast"]["est"] == 0.05)
    check("gates GO: reasons are plain text, first line GO", d["reasons"][0].startswith("GO:")
          and all(isinstance(r, str) for r in d["reasons"]))
    check("gates GO: verdict meaning copied from criteria decision.GO", d["verdict_meaning"] == crit["decision"]["GO"])
    po = d["predictions"]
    check("gates: archived predictions reported (frame trust order holds, fix2 delay 84 ms observed, fix2 lead 20 ms "
          "from sync_lag_det_ms with the readout lead 0 ms as reference)",
          po["frame_trust_order"]["observed"]["holds"] is True
          and po["x_cafr_fix2_s0"]["items"]["internal_delay_ms"]["observed_ms"] == 84.0
          and po["x_cafr_fix2_s0"]["items"]["sync_lead_ms"]["observed_lead_ms"] == 20.0
          and po["x_cafr_fix2_s0"]["items"]["sync_lead_ms"]["readout_lead_ms"] == 0.0
          and po["align_persist"]["cell"] == ROLES["align"])

    # PARTIAL
    d = ev(scen(lambda x: lag_det(x, ROLES["fix0"], iv(-6.0, -9.0, -3.0))))
    check("gates PARTIAL: fix0 lead 6 ms >= 5 ms fails G3", st(d) == ("PARTIAL", "pass", "pass", "fail"), str(st(d)))
    d = ev(scen(lambda x: lag_det(x, ROLES["fix2"], iv(-12.0, -25.0, 1.0))))
    check("gates PARTIAL: fix2 lead 12 ms but interval not below zero fails G3",
          st(d) == ("PARTIAL", "pass", "pass", "fail") and d["gates"]["G3"]["fix2"]["lead_ok"] is True
          and d["gates"]["G3"]["fix2"]["ci_below_zero"] is False, str(st(d)))
    d = ev(scen(lambda x: lag_det(x, ROLES["fix2"], iv(-20.0, status="insufficient"))))
    check("gates PARTIAL: insufficient G3 counts as not passed", st(d) == ("PARTIAL", "pass", "pass", "insufficient"),
          str(st(d)))

    def readout_only(x):
        x["cells"][ROLES["fix2"]]["sync_lag_ms"] = iv(-20.0, -28.0, -12.0)
        lag_det(x, ROLES["fix2"], iv(-1.0, -4.0, 2.0))
    d = ev(scen(readout_only))
    check("gates v2: G3 reads sync_lag_det_ms, never the readout sync_lag_ms (readout lead 20 ms, detection-box lead "
          "1 ms: G3 fails)", st(d) == ("PARTIAL", "pass", "pass", "fail")
          and d["gates"]["G3"]["fix2"]["lead_ms"] == 1.0, str(st(d)))

    # rows of contract 3.4 B: trust_min_rows
    miss60 = iv(0.15, 0.10, 0.20)
    d = ev(scen(lambda x: fast(x, ROLES["align"], 1, hat=miss60, n=49), lambda x: fast(x, ROLES["fix0"], 1, hat=miss60,
                                                                                     n=49)))
    t_al = d["gates"]["G1"]["trust"][0]
    check("gates v2: 49 rows of B (fewer than trust_min_rows 50) -> trust insufficient, the would-be misses are no "
          "NO_GO", d["verdict"] == "INCONCLUSIVE" and t_al["status"] == "insufficient" and t_al["n_rows"] == 49
          and not t_al["miss"] and not d["no_go"]["trust"]["triggered"] and "trust_min_rows" in t_al["reason"],
          str(st(d)))
    d = ev(scen(lambda x: fast(x, ROLES["align"], 1, hat=miss60, n=50), lambda x: fast(x, ROLES["fix0"], 1, hat=miss60,
                                                                                     n=50)))
    check("gates v2 boundary: exactly 50 rows are enough (two misses: NO_GO trust)",
          d["verdict"] == "NO_GO" and d["no_go"]["trust"]["models"] == ["align", "fix0"], str(st(d)))

    def no_rows(x):
        for role in ("align", "fix0"):
            blk = x["cells"][ROLES[role]]["lambda_lab_det"]["k1"]
            blk.pop("n")
            x["cells"][ROLES[role]]["lambda_hat_sub"]["k1"] = iv(0.15, 0.10, 0.20, n=ROWS)
    d = ev(scen(no_rows))
    check("gates v2: lambda_lab_det without a row count -> insufficient, never a pass or a NO_GO trigger",
          d["gates"]["G1"]["trust"][0]["status"] == "insufficient" and d["gates"]["G1"]["trust"][0]["n_rows"] is None
          and not d["no_go"]["trust"]["triggered"] and d["verdict"] == "INCONCLUSIVE", str(st(d)))
    d = ev(scen(lambda x: fast(x, ROLES["align"], 1, lab=iv(0.40, status="insufficient"))))
    check("gates v2: an unusable lambda_lab_det interval is insufficient, never a pass (although lambda_hat equals it)",
          d["gates"]["G1"]["trust"][0]["status"] == "insufficient" and d["gate_status"]["G1"] == "insufficient")

    def readout_perfect(x):
        for role in ("align", "fix0"):
            x["cells"][ROLES[role]]["lambda_lab"]["k1"]["fast"] = iv(0.40, 0.33, 0.47)
            fast(x, ROLES[role], 1, lab=iv(1.0, 0.95, 1.05))
    d = ev(scen(readout_perfect))
    check("gates v2: lambda_hat 0.40 against lambda_lab_det 1.0 on the rows of B misses for two models -> NO_GO "
          "trust, although the readout lambda_lab equals lambda_hat", d["verdict"] == "NO_GO"
          and d["no_go"]["trust"]["models"] == ["align", "fix0"], str(st(d)))

    # NO_GO (trust)
    miss = iv(0.15, 0.10, 0.20)
    d = ev(scen(lambda x: fast(x, ROLES["align"], 1, hat=miss), lambda x: fast(x, ROLES["fix0"], 1, hat=miss)))
    check("gates NO_GO (trust): two models miss by more than 40 percent outside the interval",
          d["verdict"] == "NO_GO" and d["no_go"]["trust"]["triggered"] and d["no_go"]["trust"]["models"] == [
              "align", "fix0"] and not d["no_go"]["correction"]["triggered"], str((st(d), d["no_go"])))
    check("gates NO_GO (trust): reason names NO_GO_trust", d["reasons"][0].startswith("NO_GO:")
          and "NO_GO_trust" in d["reasons"][0])
    d = ev(scen(lambda x: fast(x, ROLES["align"], 1, hat=miss), lambda x: fast(x, ROLES["fix2"], 2, hat=miss)))
    check("gates NO_GO (trust): misses at k=1 (align) and k=2 (fix2) count as two models",
          d["verdict"] == "NO_GO" and d["no_go"]["trust"]["models"] == ["align", "fix2"])
    d = ev(scen(lambda x: fast(x, ROLES["align"], 1, hat=miss), lambda x: fast(x, ROLES["align"], 2, hat=miss)))
    check("gates INCONCLUSIVE: one model missing at k=1 and k=2 is one model, no NO_GO",
          st(d) == ("INCONCLUSIVE", "fail", "pass", "pass") and d["no_go"]["trust"]["models"] == ["align"]
          and not d["no_go"]["trust"]["triggered"], str(st(d)))

    # NO_GO (correction)
    def bad_r(x):
        x["cells"][ROLES["fix0"]]["correction"]["R"] = iv(0.20, 0.05, 0.35)

    def bad_rms(x):
        x["cells"][ROLES["fix2"]]["correction"]["rms_reduction"] = iv(-0.05, -0.12, 0.02)

    d = ev(scen(bad_r, bad_rms))
    check("gates NO_GO (correction): fix0 R < 0.30 and fix2 rms_reduction <= 0",
          d["verdict"] == "NO_GO" and d["no_go"]["correction"]["triggered"]
          and d["no_go"]["correction"]["models"] == ["fix0", "fix2"] and not d["no_go"]["trust"]["triggered"],
          str((st(d), d["no_go"])))
    check("gates NO_GO (correction): reason names NO_GO_correction", "NO_GO_correction" in d["reasons"][0])
    d = ev(scen(bad_r))
    check("gates INCONCLUSIVE: a single correction trigger is not NO_GO",
          st(d) == ("INCONCLUSIVE", "pass", "fail", "pass") and d["gates"]["G2"]["models"][1]["no_go"] is True
          and not d["no_go"]["correction"]["triggered"], str(st(d)))
    d = ev(scen(lambda x: x["cells"][ROLES["fix0"]]["correction"].update(R=iv(0.0, -0.2, 0.2))),
           c=None)
    check("gates: R exactly 0 is a trigger (R < no_go_R)", d["gates"]["G2"]["models"][1]["no_go"] is True)
    d = ev(scen(lambda x: x["cells"][ROLES["fix0"]]["correction"].update(rms_reduction=iv(0.0, -0.1, 0.1))))
    check("gates: rms_reduction exactly 0 is a trigger (rms_reduction <= 0)",
          d["gates"]["G2"]["models"][1]["no_go_basis"] == ["rms_reduction 0.000 <= 0"])

    # INCONCLUSIVE
    d = ev(scen(lambda x: x["cells"][ROLES["fix2"]]["internal_delay"].update(mu_hat_ms=iv(105.0, 95.0, 115.0))))
    check("gates INCONCLUSIVE: fix2 mu_hat 105 ms vs planted 80 ms fails G1 (no NO_GO)",
          st(d) == ("INCONCLUSIVE", "fail", "pass", "pass") and d["gates"]["G1"]["delay"][1]["diff_ms"] == 25.0,
          str(st(d)))
    d = ev(scen(lambda x: x["cells"][CONTROLS[0]]["correction"].update(rms_px_after=3.2)))
    check("gates INCONCLUSIVE: a negative control whose rms grows by 6.7 percent fails G2 (no NO_GO)",
          st(d) == ("INCONCLUSIVE", "pass", "fail", "pass") and d["gates"]["G2"]["negative_controls"][0][
              "rms_ok"] is False, str(st(d)))
    d = ev(scen(lambda x: x["cells"][CONTROLS[1]]["correction"].update(bias_pooled_ms_after=-2.6)))
    check("gates INCONCLUSIVE: a negative control whose |bias| grows by 0.6 ms fails G2",
          st(d) == ("INCONCLUSIVE", "pass", "fail", "pass") and d["gates"]["G2"]["negative_controls"][1][
              "bias_ok"] is False, str(st(d)))

    # insufficient statistics never trigger NO_GO
    def all_models(fn):
        def m(x):
            for role in ("align", "fix0", "fix2"):
                fn(x, ROLES[role])
        return m

    d = ev(scen(all_models(lambda x, c: [fast(x, c, k, hat=iv(0.10), lab=iv(0.42, 0.36, 0.48, status="insufficient"))
                                         for k in (1, 2)])))
    check("gates: lambda_lab insufficient (would-be misses) -> trust insufficient, no NO_GO",
          d["verdict"] == "INCONCLUSIVE" and d["gate_status"]["G1"] == "insufficient"
          and not d["no_go"]["trust"]["triggered"] and not any(c["miss"] for c in d["gates"]["G1"]["trust"]),
          str(st(d)))
    d = ev(scen(all_models(lambda x, c: [fast(x, c, k, hat=iv(0.10, status="insufficient")) for k in (1, 2)])))
    check("gates: lambda_hat insufficient -> trust insufficient, no NO_GO",
          d["verdict"] == "INCONCLUSIVE" and not d["no_go"]["trust"]["triggered"]
          and all(c["status"] == "insufficient" for c in d["gates"]["G1"]["trust"]), str(st(d)))
    d = ev(scen(all_models(lambda x, c: [fast(x, c, k, hat=iv(0.10), lab=iv(0.42, 0.36, 0.48, level=0.90))
                                         for k in (1, 2)])))
    check("gates: lambda_lab interval at another level than 0.95 -> insufficient, no NO_GO",
          d["verdict"] == "INCONCLUSIVE" and not d["no_go"]["trust"]["triggered"], str(st(d)))
    d = ev(scen(all_models(lambda x, c: x["cells"][c]["correction"].update(
        R=iv(0.0, status="insufficient"), rms_reduction=iv(-0.5, status="insufficient")))))
    check("gates: R and rms_reduction insufficient (would-be triggers) -> G2 insufficient, no NO_GO",
          d["verdict"] == "INCONCLUSIVE" and d["gate_status"]["G2"] == "insufficient"
          and not d["no_go"]["correction"]["triggered"]
          and not any(c["no_go"] for c in d["gates"]["G2"]["models"]), str(st(d)))
    def r_no_interval(x, c):
        r = iv(0.0)
        r.update(lo=None, hi=None, se=None)
        x["cells"][c]["correction"]["R"] = r

    d = ev(scen(all_models(r_no_interval)))
    check("gates: R with status ok but no interval -> G2 insufficient, the estimate alone may still trigger",
          d["gate_status"]["G2"] == "insufficient" and d["no_go"]["correction"]["triggered"]
          and all(c["status"] == "insufficient" for c in d["gates"]["G2"]["models"]), str(st(d)))
    d = ev({"schema": "xcal.v2", "cells": {}}, xa_none)
    allc = (d["gates"]["G1"]["trust"] + d["gates"]["G1"]["delay"] + d["gates"]["G2"]["models"]
            + d["gates"]["G2"]["negative_controls"] + [d["gates"]["G3"]["fix2"], d["gates"]["G3"]["fix0"]])
    check("gates: no cells in xcal.json -> every check insufficient, INCONCLUSIVE, no NO_GO",
          st(d) == ("INCONCLUSIVE", "insufficient", "insufficient", "insufficient")
          and all(c["status"] == "insufficient" for c in allc) and not d["no_go"]["trust"]["triggered"]
          and not d["no_go"]["correction"]["triggered"], str(st(d)))
    d = ev(scen(lambda x: x["cells"].pop(ROLES["fix0"])))
    check("gates: missing fix0 cell -> its checks insufficient, others evaluated",
          d["verdict"] == "INCONCLUSIVE" and d["gates"]["G2"]["models"][1]["status"] == "insufficient"
          and d["gates"]["G2"]["models"][0]["status"] == "pass", str(st(d)))
    d = ev(scen(lambda x: x["cells"][ROLES["fix2"]]["internal_delay"].update(available=False)))
    check("gates: no withheld pass (internal_delay.available false) -> delay insufficient",
          d["gates"]["G1"]["delay"][1]["status"] == "insufficient" and d["verdict"] == "INCONCLUSIVE")
    d = ev(scen(lambda x: x["cells"][ROLES["align"]].pop("correction")))
    check("gates: a cell without correction block -> G2 check insufficient",
          d["gates"]["G2"]["models"][0]["status"] == "insufficient" and d["gate_status"]["G2"] == "insufficient")
    d = ev(scen(lambda x: fast(x, ROLES["align"], 1, hat=iv(0.40), lab=iv(-0.05, -0.10, 0.0)),
                lambda x: fast(x, ROLES["fix0"], 1, hat=iv(0.40), lab=iv(-0.05, -0.10, 0.0))))
    check("gates: lambda_lab <= 0 -> trust fails but is never a miss (no NO_GO)",
          d["verdict"] == "INCONCLUSIVE" and d["gates"]["G1"]["trust"][0]["status"] == "fail"
          and not d["no_go"]["trust"]["triggered"], str(st(d)))

    # the correction must use the registered internal delay
    def mu_wrong(x):
        x["cells"][ROLES["fix0"]]["correction"].update(mu_frames=1, R=iv(0.0, -0.2, 0.2))
        x["cells"][ROLES["fix2"]]["correction"].pop("mu_frames")
        x["cells"][ROLES["fix2"]]["correction"]["rms_reduction"] = iv(-0.5, -0.6, -0.4)

    d = ev(scen(mu_wrong))
    g2m = d["gates"]["G2"]["models"]
    check("gates: correction at another internal delay (fix0 mu 1, fix2 mu missing) -> insufficient, no trigger",
          g2m[1]["status"] == "insufficient" and g2m[2]["status"] == "insufficient" and not g2m[1]["no_go"]
          and not g2m[2]["no_go"] and not d["no_go"]["correction"]["triggered"]
          and "mu_frames" in g2m[1]["reason"] and g2m[1]["mu_frames_criteria"] == 0.0, str(st(d)))

    def mu_right(x):
        x["cells"][ROLES["fix0"]]["correction"]["R"] = iv(0.0, -0.2, 0.2)
        x["cells"][ROLES["fix2"]]["correction"]["rms_reduction"] = iv(-0.5, -0.6, -0.4)

    d = ev(scen(mu_right))
    check("gates: the same statistics at the registered internal delay do trigger NO_GO (correction)",
          d["verdict"] == "NO_GO" and d["no_go"]["correction"]["models"] == ["fix0", "fix2"])
    d = ev(scen(lambda x: x["cells"][CONTROLS[0]]["correction"].update(mu_frames=1)))
    check("gates: negative control computed at another internal delay -> insufficient",
          d["gates"]["G2"]["negative_controls"][0]["status"] == "insufficient")

    # boundaries
    d = ev(scen(lambda x: fast(x, ROLES["align"], 1, hat=iv(0.75), lab=iv(1.0, 0.99, 1.01))))
    t = d["gates"]["G1"]["trust"][0]
    check("gates boundary: ratio exactly 0.75 is within 25 percent (pass)", t["within"] is True and
          t["in_ci"] is False and t["status"] == "pass")
    d = ev(scen(lambda x: fast(x, ROLES["align"], 1, hat=iv(0.6), lab=iv(1.0, 0.99, 1.01)),
                lambda x: fast(x, ROLES["fix0"], 1, hat=iv(0.6), lab=iv(1.0, 0.99, 1.01))))
    t = d["gates"]["G1"]["trust"][0]
    check("gates boundary: ratio exactly 0.60 fails but is not a miss (needs more than 40 percent)",
          t["status"] == "fail" and t["miss"] is False and d["verdict"] == "INCONCLUSIVE", str(st(d)))
    d = ev(scen(lambda x: fast(x, ROLES["align"], 1, hat=iv(0.26), lab=iv(0.42, 0.25, 0.60))))
    t = d["gates"]["G1"]["trust"][0]
    check("gates boundary: inside the interval passes although 38 percent off", t["within"] is False and
          t["in_ci"] is True and t["status"] == "pass" and not t["miss"])
    d = ev(scen(lambda x: fast(x, ROLES["align"], 1, hat=iv(0.47), lab=iv(0.42, 0.41, 0.43))))
    t = d["gates"]["G1"]["trust"][0]
    check("gates boundary: within 25 percent passes although outside the interval", t["within"] is True and
          t["in_ci"] is False and t["status"] == "pass")
    d = ev(scen(lambda x: x["cells"][ROLES["fix2"]]["internal_delay"].update(mu_hat_ms=iv(100.0, 90.0, 110.0))))
    check("gates boundary: |mu_hat - planted| exactly 20 ms passes", d["gates"]["G1"]["delay"][1]["status"] == "pass")
    d = ev(scen(lambda x: x["cells"][ROLES["fix0"]]["internal_delay"].update(mu_hat_ms=iv(-20.5, -30.0, -10.0))))
    check("gates boundary: |mu_hat - planted| 20.5 ms fails (fix0, negative side)",
          d["gates"]["G1"]["delay"][0]["status"] == "fail")
    d = ev(scen(lambda x: x["cells"][ROLES["align"]]["correction"].update(R=iv(0.5, 0.3, 0.7),
                                                                       rms_reduction=iv(0.2, 0.1, 0.3))))
    check("gates boundary: R 0.50, R.lo 0.30 and rms_reduction 0.20 pass", d["gates"]["G2"]["models"][0][
        "status"] == "pass" and d["verdict"] == "GO")
    d = ev(scen(lambda x: x["cells"][ROLES["align"]]["correction"].update(R=iv(0.6, 0.29, 0.9))))
    check("gates boundary: R.lo 0.29 fails G2 (no trigger)", d["gates"]["G2"]["models"][0]["status"] == "fail"
          and not d["gates"]["G2"]["models"][0]["no_go"] and d["verdict"] == "INCONCLUSIVE")
    d = ev(scen(lambda x: lag_det(x, ROLES["fix2"], iv(-10.0, -19.5, -0.5)),
                lambda x: lag_det(x, ROLES["fix0"], iv(-4.99, -8.0, -2.0))))
    check("gates boundary: fix2 lead exactly 10 ms and fix0 lead 4.99 ms pass G3", d["gate_status"]["G3"] == "pass")
    d = ev(scen(lambda x: lag_det(x, ROLES["fix0"], iv(-5.0, -8.0, -2.0))))
    check("gates boundary: fix0 lead exactly 5 ms fails G3", d["gates"]["G3"]["fix0"]["status"] == "fail"
          and d["verdict"] == "PARTIAL")
    d = ev(scen(lambda x: x["cells"][CONTROLS[0]]["correction"].update(rms_px_before=1.0, rms_px_after=1.02,
                                                                     bias_pooled_ms_before=2.0,
                                                                     bias_pooled_ms_after=-2.5)))
    check("gates boundary: control rms ratio exactly 1.02 and |bias| +0.5 ms pass",
          d["gates"]["G2"]["negative_controls"][0]["status"] == "pass" and d["verdict"] == "GO")

    # DSEC reportability
    d = ev(base_doc(), xa_none)
    check("gates DSEC: xaudit 'none' -> reportable, criteria rule agrees",
          d["dsec"]["reportable"] is True and d["dsec"]["recomputed_offset"] == "none"
          and d["dsec"]["recomputed_agrees"] is True and d["dsec"]["cells"] == ["era_dsec_hr"])
    d = ev(base_doc(), xaudit_doc("offset", iv(-50.0, -58.0, -42.0)))
    check("gates DSEC: xaudit 'offset' -> not reportable", d["dsec"]["reportable"] is False
          and d["dsec"]["recomputed_offset"] == "offset")
    d = ev(base_doc(), xaudit_doc("inconclusive", iv(-20.0, -40.0, 0.5)))
    check("gates DSEC: xaudit 'inconclusive' -> not reportable", d["dsec"]["reportable"] is False
          and d["dsec"]["recomputed_offset"] == "inconclusive")
    d = ev(base_doc(), xaudit_doc("none", iv(-50.0, -58.0, -42.0)))
    check("gates DSEC: decision taken from xaudit; disagreement with the criteria rule flagged",
          d["dsec"]["reportable"] is True and d["dsec"]["recomputed_agrees"] is False and "[!]" in d["dsec"]["reason"])
    d = ev(base_doc(), None)
    check("gates DSEC: no xaudit -> reportable null", d["dsec"]["reportable"] is None and d["verdict"] == "GO")
    check("gates DSEC: DSEC never enters the verdict", ev(base_doc(), xaudit_doc("offset", iv(-50.0)))["verdict"]
          == "GO")

    # purity, inputs unchanged, output
    doc_in = base_doc()
    before = json.dumps(doc_in, sort_keys=True)
    crit_before = json.dumps(crit, sort_keys=True, default=str)
    real_open, real_io_open = builtins.open, io.open

    def no_io(*a, **k):
        raise AssertionError("file I/O inside xcal.gates")

    builtins.open = no_io
    io.open = no_io
    try:
        out = gates.evaluate(doc_in, xa_none, crit)
        md = gates.render_md(out)
        js = json.dumps(gates.jsonable(out), allow_nan=False)
        pure = True
    except AssertionError:
        pure, out, md, js = False, None, "", ""
    finally:
        builtins.open = real_open
        io.open = real_io_open
    check("gates: evaluate, render_md and jsonable do no file I/O", pure)
    check("gates: evaluate does not change its inputs", json.dumps(doc_in, sort_keys=True) == before
          and json.dumps(crit, sort_keys=True, default=str) == crit_before)
    check("gates: GATES.md text is English ASCII with the verdict line", md.startswith("# xcal gates")
          and "Verdict: **GO**" in md and all(ord(ch) < 128 for ch in md))
    d = ev({"schema": "xcal.v2", "cells": {}}, None)
    js2 = json.dumps(gates.jsonable(d), allow_nan=False)
    check("gates: jsonable turns nan into null (strict JSON)", '"ratio": null' in js2 and "NaN" not in js2
          and json.loads(js) is not None)
    check("gates: doc carries schema (xgates.v2), the criteria version, thresholds and every gate",
          d["schema"] == "xgates.v2" and d["criteria_schema"] == "xcal.criteria.v2"
          and d["criteria_supersedes"] == "xcal_20261127_023314" and d["thresholds"]["min_R"] == 0.5
          and d["thresholds"]["trust_min_rows"] == 50 and set(d["gates"]) == {"G1", "G2", "G3"})
    check("gates: GATES.md names lambda_lab_det, the rows of B and sync_lag_det_ms",
          "lambda_lab_det" in md and "rows of contract 3.4 B" in md.replace("Rows of", "rows of")
          and "sync_lag_det_ms" in md)


# --------------------------------------------------------------------------------------------- freeze helpers
def make_code_copy(dst, freeze):
    """Temporary code tree for the freeze tests: the WP-G files, the p11 modules they import, FROZEN_FIXED files
    (copied when present, else stubs), stub configs and a stub xcal/__init__.py with CRLF endings."""
    for rel in ("p11/__init__.py", "p11/guard.py", "p11/manifest.py", "xcal/gates.py", "xcal/freeze.py",
                "xscripts/xgates_run.py", "xscripts/xfreeze.py", "config/xcal_criteria.yaml"):
        put(dst, rel, read_bytes(os.path.join(CODE, *rel.split("/"))))
    for rel in freeze.FROZEN_FIXED:
        src = os.path.join(CODE, *rel.split("/"))
        put(dst, rel, read_bytes(src) if os.path.isfile(src) else "# stub of {}\n".format(rel).encode("utf-8"))
    put(dst, "config/explore.yaml", b"# stub explore config of the self-test copy\nschema: xcal.explore.v1\n"
                                    b"cells: {}\n")
    put(dst, "config/training_explore.yaml", b"# stub training config of the self-test copy\nschema: stub\n"
                                             b"entries: {}\n")
    put(dst, "xcal/__init__.py", b'"""xcal package stub of the self-test copy (CRLF endings on purpose)."""\r\n')
    return dst


def sums_lines(path):
    out = []
    for line in read_bytes(path).decode("utf-8").split("\n"):
        if line:
            out.append((line[:64], line[64:66], line[66:]))
    return out


def has(problems, prefix):
    return any(p.startswith(prefix) for p in problems)


def test_freeze(freeze, tmp):
    code = make_code_copy(os.path.join(tmp, "code_a"), freeze)
    put(code, "xscripts/xstamp_stub.sh", b"#!/usr/bin/env bash\necho stub\n")
    put(code, "xcal/sub/helper.py", b"X = 1\n")
    put(code, "xscripts/notes.txt", b"not frozen\n")
    put(code, "xcal/__pycache__/cached.py", b"not frozen\n")
    put(code, "xcal/.hidden.py", b"not frozen\n")
    root = os.path.join(tmp, "reg_a")
    order = []
    orig = freeze._write_new_bytes

    def recording(path, data):
        order.append(os.path.basename(path))
        return orig(path, data)

    freeze._write_new_bytes = recording
    try:
        reg = freeze.build(code, root)
    finally:
        freeze._write_new_bytes = orig
    names = sorted(os.listdir(reg))
    check("freeze build: folder xcal_<YYYYmmdd_HHMMSS> below out_root",
          re.match(r"^xcal_\d{8}_\d{6}$", os.path.basename(reg)) is not None and norm(os.path.dirname(reg)) ==
          norm(root))
    check("freeze build: folder holds the three configs, CODE_SHA256, FROZEN.json and SHA256SUMS",
          names == sorted(["xcal_criteria.yaml", "explore.yaml", "training_explore.yaml", "CODE_SHA256",
                           "FROZEN.json", "SHA256SUMS"]), str(names))
    check("freeze build: SHA256SUMS written last", len(order) == 6 and order[-1] == "SHA256SUMS", str(order))
    expected = freeze.frozen_code(code)
    want_in = set(freeze.FROZEN_FIXED) | {"xcal/__init__.py", "xcal/gates.py", "xcal/freeze.py", "xcal/sub/helper.py",
                                          "xscripts/xgates_run.py", "xscripts/xfreeze.py", "xscripts/xstamp_stub.sh"}
    check("freeze: FROZEN_CODE = *.py under xcal/ and xscripts/, *.sh under xscripts/ and the fixed list",
          set(expected) == want_in and expected == sorted(expected), str(sorted(set(expected) ^ want_in)))
    code_lines = sums_lines(os.path.join(reg, "CODE_SHA256"))
    ok = [p for _, _, p in code_lines] == expected and all(sep == "  " for _, sep, _ in code_lines) and all(
        h == sha(read_bytes(os.path.join(code, *p.split("/")))) for h, _, p in code_lines)
    check("freeze: CODE_SHA256 in sha256sum format '<hex>  <relpath>', sorted, hashes of the files", ok)
    crlf = [h for h, _, p in code_lines if p == "xcal/__init__.py"]
    raw_init = read_bytes(os.path.join(code, "xcal", "__init__.py"))
    check("freeze: files hashed as stored (CRLF bytes kept)", b"\r\n" in raw_init and crlf == [sha(raw_init)]
          and freeze.sha256_file(os.path.join(code, "xcal", "__init__.py")) == sha(raw_init))
    reg_lines = sums_lines(os.path.join(reg, "SHA256SUMS"))
    check("freeze: SHA256SUMS lists the five other files with their hashes",
          [n for _, _, n in reg_lines] == list(freeze.REG_FILES) and len(reg_lines) == 5
          and all(h == sha(read_bytes(os.path.join(reg, n))) and sep == "  " for h, sep, n in reg_lines))
    check("freeze: configs copied byte for byte", all(
        read_bytes(os.path.join(reg, freeze.copy_name(p))) == read_bytes(os.path.join(code, *p.split("/")))
        for p in freeze.FROZEN_CONFIG))
    meta = json.loads(read_bytes(os.path.join(reg, "FROZEN.json")).decode("utf-8"))
    check("freeze: FROZEN.json schema, frozen_at ISO local time with offset, code_root, no supersede",
          meta.get("schema") == "xcal.freeze.v1" and re.match(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d[+-]\d\d:\d\d$",
                                                              str(meta.get("frozen_at"))) is not None
          and norm(meta.get("code_root")) == norm(code) and meta.get("supersedes") is None
          and meta.get("reason") is None, str(meta.get("frozen_at")))
    check("freeze: FROZEN.json files = code and config hashes",
          set(meta["files"]) == set(expected) | set(freeze.FROZEN_CONFIG)
          and meta["files"]["config/xcal_criteria.yaml"] == sha(read_bytes(os.path.join(code, "config",
                                                                                         "xcal_criteria.yaml"))))
    ok, probs = freeze.verify(reg, code)
    check("freeze verify: fresh registration verifies", ok and probs == [], str(probs))
    check("freeze newest: the new folder", norm(freeze.newest(root)) == norm(reg))

    # changes in the code tree
    def flip(rel, mutate, expect_prefix, label):
        path = os.path.join(code, *rel.split("/"))
        old = read_bytes(path)
        rewrite(path, mutate(old))
        ok1, p1 = freeze.verify(reg, code)
        rewrite(path, old)
        ok2, p2 = freeze.verify(reg, code)
        check("freeze verify: {} fails verify, restoring it verifies again".format(label),
              (not ok1) and has(p1, expect_prefix) and ok2, str(p1[:3]))

    flip("p11/stats.py", lambda b: b + b"\n# changed\n", "changed: p11/stats.py", "a changed frozen p11 file")
    flip("xcal/gates.py", lambda b: b.replace(b"NO_GO_MIN_MODELS = 2", b"NO_GO_MIN_MODELS = 3"),
         "changed: xcal/gates.py", "a changed xcal/gates.py")
    flip("xcal/__init__.py", lambda b: b.replace(b"\r\n", b"\n"), "changed: xcal/__init__.py",
         "a line-ending-only change (CRLF -> LF)")
    flip("config/xcal_criteria.yaml", lambda b: b.replace(b"min_R: 0.50", b"min_R: 0.45"),
         "changed: config/xcal_criteria.yaml", "a changed criteria file")
    flip("config/explore.yaml", lambda b: b + b"# comment\n", "changed: config/explore.yaml", "a changed explore.yaml")
    extra = put(code, "xcal/new_helper.py", b"Y = 2\n")
    ok1, p1 = freeze.verify(reg, code)
    os.remove(extra)
    check("freeze verify: an added .py under xcal/ is reported as extra", not ok1 and
          has(p1, "extra: xcal/new_helper.py"), str(p1))
    extra = put(code, "xscripts/new_tool.sh", b"echo new\n")
    ok1, p1 = freeze.verify(reg, code)
    os.remove(extra)
    check("freeze verify: an added .sh under xscripts/ is reported as extra", not ok1 and
          has(p1, "extra: xscripts/new_tool.sh"), str(p1))
    for rel in ("xcal/readme.txt", "xcal/__pycache__/x.py", "config/other.yaml"):
        extra = put(code, rel, b"z\n")
        ok1, p1 = freeze.verify(reg, code)
        os.remove(extra)
        check("freeze verify: {} is not frozen (verify still ok)".format(rel), ok1, str(p1))
    gone = os.path.join(code, "xscripts", "xfreeze.py")
    os.replace(gone, gone + ".away")
    ok1, p1 = freeze.verify(reg, code)
    os.replace(gone + ".away", gone)
    check("freeze verify: a missing frozen file is reported as missing", not ok1 and
          has(p1, "missing: xscripts/xfreeze.py"), str(p1))
    ok, probs = freeze.verify(reg, code)
    check("freeze verify: tree restored, verifies", ok, str(probs))

    # the registration folder itself
    def tampered(name, fn, expect_prefix, label):
        dst = os.path.join(tmp, "reg_tamper", name, os.path.basename(reg))
        shutil.copytree(reg, dst)
        fn(dst)
        ok1, p1 = freeze.verify(dst, code)
        check("freeze verify: {}".format(label), (not ok1) and has(p1, expect_prefix), str(p1[:3]))

    tampered("t1", lambda d: rewrite(os.path.join(d, "FROZEN.json"), read_bytes(os.path.join(d, "FROZEN.json"))
                                     + b" "), "changed: FROZEN.json", "a changed FROZEN.json fails")
    tampered("t2", lambda d: put(d, "notes.txt", b"x"), "extra: notes.txt", "an extra file in the folder fails")
    tampered("t3", lambda d: os.remove(os.path.join(d, "SHA256SUMS")), "missing: SHA256SUMS",
             "a folder without SHA256SUMS fails")
    tampered("t4", lambda d: rewrite(os.path.join(d, "CODE_SHA256"),
                                     read_bytes(os.path.join(d, "CODE_SHA256")).replace(b"  p11/stats.py",
                                                                                       b"  p11/stats.py ")),
             "changed: CODE_SHA256", "an edited CODE_SHA256 fails")
    digest = hashlib.sha256(read_bytes(os.path.join(reg, "SHA256SUMS"))).digest()
    good = os.path.join(tmp, "reg_tamper", "t5", os.path.basename(reg))
    shutil.copytree(reg, good)
    put(good, "SHA256SUMS.tsq", b"0\x82query")
    put(good, "SHA256SUMS.tsr", b"0\x82\x17\x00junk-before" + b"\x04\x20" + digest + b"junk-after")
    ok1, p1 = freeze.verify(good, code)
    check("freeze verify: a token carrying the SHA-256 of SHA256SUMS is accepted",
          ok1 and freeze.stamp_status(good) == "ok", str(p1))
    tampered("t6", lambda d: put(d, "SHA256SUMS.tsr", b"0\x82\x17\x00" + b"\x04\x20" + b"\x00" * 32),
             "changed: SHA256SUMS.tsr", "a token with another imprint fails")
    check("freeze stamp_status: 'none' without a token", freeze.stamp_status(reg) == "none")
    check("freeze verify: a missing registration folder fails",
          freeze.verify(os.path.join(tmp, "no_such_reg"), code)[0] is False)

    # second build
    n_before = len(os.listdir(root))
    check("freeze build: a second build without supersede is refused (FreezeError)",
          raises(lambda: freeze.build(code, root), freeze.FreezeError) and len(os.listdir(root)) == n_before)
    check("freeze build: an empty supersede reason is refused",
          raises(lambda: freeze.build(code, root, supersede_reason="  "), freeze.FreezeError))
    reg2 = freeze.build(code, root, supersede_reason="criteria wording fixed (self-test)")
    meta2 = json.loads(read_bytes(os.path.join(reg2, "FROZEN.json")).decode("utf-8"))
    check("freeze build: supersede creates a new folder recording the previous one and the reason",
          norm(reg2) != norm(reg) and meta2.get("supersedes") == os.path.basename(reg)
          and meta2.get("reason") == "criteria wording fixed (self-test)" and freeze.verify(reg2, code)[0])
    check("freeze newest: the superseding folder", norm(freeze.newest(root)) == norm(reg2))

    # build refusals (fresh out_roots, nothing created)
    def refused(label, fn_before, fn_after, out_name, needle):
        fn_before()
        out = os.path.join(tmp, out_name)
        try:
            freeze.build(code, out)
            got = "built"
        except freeze.FreezeError as e:
            got = str(e)
        finally:
            fn_after()
        made = os.path.isdir(out) and any(n.startswith("xcal_") for n in os.listdir(out))
        check("freeze build: refuses {}".format(label), needle in got and not made, got[:160])

    tex = os.path.join(code, "config", "training_explore.yaml")
    refused("a missing frozen config", lambda: os.replace(tex, tex + ".away"), lambda: os.replace(tex + ".away", tex),
            "reg_r1", "config/training_explore.yaml")
    exy = os.path.join(code, "config", "explore.yaml")
    old = read_bytes(exy)
    refused("CR line endings in a frozen .yaml", lambda: rewrite(exy, old.replace(b"\n", b"\r\n")),
            lambda: rewrite(exy, old), "reg_r2", "CR line endings")
    refused("a config that is not a YAML mapping", lambda: rewrite(exy, b"- a\n- b\n"), lambda: rewrite(exy, old),
            "reg_r3", "not a YAML mapping")
    sh = os.path.join(code, "xscripts", "xstamp_stub.sh")
    old_sh = read_bytes(sh)
    refused("CR line endings in a frozen .sh", lambda: rewrite(sh, old_sh.replace(b"\n", b"\r\n")),
            lambda: rewrite(sh, old_sh), "reg_r4", "CR line endings")
    check("freeze verify: tree unchanged after the refusals", freeze.verify(reg2, code)[0])

    # newest by stamp, folders only
    nr = os.path.join(tmp, "reg_newest")
    for n in ("xcal_20261127_090000", "xcal_TAG_20261127_100000", "xcal_20261126_235959"):
        os.makedirs(os.path.join(nr, n))
    put(nr, "xcal_20261128_000000", b"a file, not a folder")
    check("freeze newest: picks the latest stamp among folders (an optional tag before the stamp)",
          os.path.basename(freeze.newest(nr)) == "xcal_TAG_20261127_100000")
    check("freeze newest: None for an empty or missing out_root", freeze.newest(os.path.join(tmp, "nothing")) is None)


# ------------------------------------------------------------------------------------------------ script tests
def run_script(code, script, args, env):
    p = subprocess.run([sys.executable, os.path.join(code, "xscripts", script)] + list(args), cwd=code, env=env,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return p.returncode, p.stdout.decode("utf-8", "replace")


def write_doc(folder, name, doc):
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, name)
    with open(path, "xb") as f:
        f.write(json.dumps(doc, indent=1, allow_nan=False).encode("utf-8"))
    return folder


def line_value(out, prefix):
    for line in out.splitlines():
        if line.startswith(prefix):
            return line[len(prefix):].strip()
    return None


def test_scripts(freeze, tmp):
    code = make_code_copy(os.path.join(tmp, "code_b"), freeze)
    p11root = os.path.join(tmp, "p11root")
    os.makedirs(p11root)
    env = dict(os.environ, P11_LOCAL_TEST="1", P11_ROOT=p11root, PYTHONDONTWRITEBYTECODE="1")
    env.pop("PYTHONPATH", None)
    docs = os.path.join(tmp, "docs")
    go_dir = write_doc(os.path.join(docs, "go"), "xcal.json", base_doc())
    xa_dir = write_doc(os.path.join(docs, "xa"), "xaudit.json", xaudit_doc("none", iv(3.0, -6.0, 12.0)))

    rc, out = run_script(code, "xgates_run.py", ["--xcal", go_dir, "--out", os.path.join(tmp, "out_noreg")], env)
    check("xgates_run: refuses without a registration (exit 1, [!])", rc == 1 and "[xgates] [!]" in out and
          "no registration folder" in out and not os.path.exists(os.path.join(tmp, "out_noreg")), out[-300:])
    rc, out = run_script(code, "xgates_run.py", ["--xcal", go_dir, "--registration", os.path.join(tmp, "nope")], env)
    check("xgates_run: refuses a registration folder that does not exist", rc == 1 and "not found" in out, out[-300:])

    rc, out = run_script(code, "xfreeze.py", [], env)
    reg = line_value(out, "[xfreeze] registration ")
    sums_hex = line_value(out, "[xfreeze] SHA256SUMS sha256 ")
    stamp_cmd = line_value(out, "[xfreeze] stamp command: ")
    ok = rc == 0 and reg is not None and os.path.isdir(reg)
    check("xfreeze: builds a registration below $P11_ROOT/explore/registration", ok and norm(os.path.dirname(reg))
          == norm(os.path.join(p11root, "explore", "registration")), out[-400:])
    if not ok:
        return
    check("xfreeze: prints the sha256 of SHA256SUMS and the exact stamp command",
          sums_hex == sha(read_bytes(os.path.join(reg, "SHA256SUMS"))) and stamp_cmd ==
          "bash xscripts/xstamp.sh {}".format(reg))
    rc2, out2 = run_script(code, "xfreeze.py", [], env)
    check("xfreeze: a second freeze without --supersede is refused (exit 1)", rc2 == 1 and "[xfreeze] [!]" in out2
          and "--supersede" in out2, out2[-300:])

    out_go = os.path.join(tmp, "out_go")
    rc, out = run_script(code, "xgates_run.py", ["--xcal", go_dir, "--xaudit", xa_dir, "--out", out_go], env)
    gj = os.path.join(out_go, "GATES.json")
    gm = os.path.join(out_go, "GATES.md")
    ok = rc == 0 and os.path.isfile(gj) and os.path.isfile(gm)
    check("xgates_run: verified registration -> writes GATES.json and GATES.md (exit 0)", ok, out[-500:])
    if ok:
        g = json.loads(read_bytes(gj).decode("utf-8"), parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
        check("xgates_run: GATES.json verdict GO with registration, hashes and DSEC reportable",
              g["verdict"] == "GO" and g["inputs"]["registration"]["verified"] is True
              and norm(g["inputs"]["registration"]["dir"]) == norm(reg)
              and g["inputs"]["registration"]["sha256sums_sha256"] == sums_hex
              and g["inputs"]["xcal_sha256"] == sha(read_bytes(os.path.join(go_dir, "xcal.json")))
              and g["dsec"]["reportable"] is True and g["inputs"]["registration"]["timestamp"] == "none")
        check("xgates_run: integrity warnings for an xcal.json computed under no registration",
              g["integrity"]["xcal_registration_match"] is None and len(g["integrity"]["warnings"]) >= 2)
        check("xgates_run: verdict line on stdout", "[xgates] VERDICT GO (" in out)
        check("xgates_run: GATES.md in English with the verdict", "Verdict: **GO**" in read_bytes(gm).decode("utf-8"))
        before = (read_bytes(gj), read_bytes(gm))
        rc2, out2 = run_script(code, "xgates_run.py", ["--xcal", go_dir, "--out", out_go], env)
        check("xgates_run: GATES.json is never overwritten (non-empty --out refused, files unchanged)",
              rc2 == 1 and "[!]" in out2 and (read_bytes(gj), read_bytes(gm)) == before, out2[-300:])

    crit_changed = os.path.join(tmp, "crit_changed.yaml")
    put(tmp, "crit_changed.yaml", read_bytes(os.path.join(code, "config", "xcal_criteria.yaml")).replace(
        b"min_R: 0.50", b"min_R: 0.45"))
    rc, out = run_script(code, "xgates_run.py", ["--xcal", go_dir, "--criteria", crit_changed, "--out",
                                                 os.path.join(tmp, "out_crit")], env)
    check("xgates_run: refuses a --criteria file that differs from the frozen copy", rc == 1 and
          "differs from the frozen copy" in out and not os.path.exists(os.path.join(tmp, "out_crit")), out[-300:])
    put(tmp, "crit_space.yaml", read_bytes(os.path.join(code, "config", "xcal_criteria.yaml")) + b"\n")
    rc, out = run_script(code, "xgates_run.py", ["--xcal", go_dir, "--criteria", os.path.join(tmp, "crit_space.yaml"),
                                                 "--out", os.path.join(tmp, "out_space")], env)
    check("xgates_run: byte for byte (one added newline is refused)", rc == 1 and "differs" in out, out[-300:])
    put(tmp, "crit_same.yaml", read_bytes(os.path.join(code, "config", "xcal_criteria.yaml")))
    os.makedirs(os.path.join(tmp, "out_same"))
    rc, out = run_script(code, "xgates_run.py", ["--xcal", go_dir, "--criteria", os.path.join(tmp, "crit_same.yaml"),
                                                 "--out", os.path.join(tmp, "out_same")], env)
    check("xgates_run: a byte-identical criteria copy and an existing empty --out are accepted",
          rc == 0 and os.path.isfile(os.path.join(tmp, "out_same", "GATES.json")), out[-300:])

    tree_crit = os.path.join(code, "config", "xcal_criteria.yaml")
    old = read_bytes(tree_crit)
    rewrite(tree_crit, old.replace(b"max_lead_fix0_ms: 5.0", b"max_lead_fix0_ms: 6.0"))
    rc, out = run_script(code, "xgates_run.py", ["--xcal", go_dir, "--out", os.path.join(tmp, "out_tree")], env)
    rewrite(tree_crit, old)
    check("xgates_run: refuses when the criteria file in the code tree changed (registration does not verify)",
          rc == 1 and "does not verify" in out and "changed: config/xcal_criteria.yaml" in out, out[-400:])
    extra = put(code, "xcal/late_change.py", b"Z = 3\n")
    rc, out = run_script(code, "xgates_run.py", ["--xcal", go_dir, "--out", os.path.join(tmp, "out_extra")], env)
    os.remove(extra)
    check("xgates_run: refuses when a .py was added under xcal/ after the freeze", rc == 1 and
          "extra: xcal/late_change.py" in out, out[-400:])

    bad_dir = write_doc(os.path.join(docs, "bad"), "xcal.json", {"schema": "xcal.v1", "cells": {}})
    rc, out = run_script(code, "xgates_run.py", ["--xcal", bad_dir, "--out", os.path.join(tmp, "out_bad")], env)
    check("xgates_run: refuses an xcal.json that is not schema xcal.v2 (a version-1 document)",
          rc == 1 and "xcal.v2" in out and "'xcal.v1'" in out, out[-300:])
    rc, out = run_script(code, "xgates_run.py", ["--xcal", go_dir, "--xaudit", os.path.join(docs, "missing"),
                                                 "--out", os.path.join(tmp, "out_xa")], env)
    check("xgates_run: refuses an explicit --xaudit without xaudit.json", rc == 1 and "no xaudit.json" in out,
          out[-300:])
    ng_doc = base_doc()
    for role in ("align", "fix0"):
        fast(ng_doc, ROLES[role], 1, hat=iv(0.15, 0.10, 0.20))
    ng_dir = write_doc(os.path.join(docs, "nogo"), "xcal.json", ng_doc)
    rc, out = run_script(code, "xgates_run.py", ["--xcal", ng_dir, "--out", os.path.join(tmp, "out_nogo")], env)
    check("xgates_run: exit 0 whatever the verdict (NO_GO, DSEC null without xaudit)",
          rc == 0 and "[xgates] VERDICT NO_GO (" in out and "DSEC reportable None" in out, out[-300:])

    results = os.path.join(p11root, "explore", "results")
    partial = base_doc()
    lag_det(partial, ROLES["fix0"], iv(-6.0, -9.0, -3.0))
    write_doc(os.path.join(results, "xcal_20261127_000001"), "xcal.json", partial)
    write_doc(os.path.join(results, "xcal_late_20261127_000002"), "xcal.json", base_doc())
    os.makedirs(os.path.join(results, "xcal_20261127_000003"))  # newer but holds no xcal.json
    write_doc(os.path.join(results, "xaudit_20261127_000001"), "xaudit.json",
              xaudit_doc("offset", iv(-50.0, -58.0, -42.0)))
    rc, out = run_script(code, "xgates_run.py", [], env)
    made = [n for n in os.listdir(results) if n.startswith("xgates_")]
    ok = rc == 0 and len(made) == 1 and os.path.isfile(os.path.join(results, made[0], "GATES.json"))
    check("xgates_run: defaults = newest xcal_*/xaudit_* folders holding results, out = results/xgates_<stamp>",
          ok and "[xgates] VERDICT GO (" in out and "DSEC reportable False" in out
          and re.match(r"^xgates_\d{8}_\d{6}$", made[0]) is not None, out[-500:])
    if ok:
        g = json.loads(read_bytes(os.path.join(results, made[0], "GATES.json")).decode("utf-8"))
        check("xgates_run: default inputs recorded", g["inputs"]["xcal"].endswith(os.path.join(
            "xcal_late_20261127_000002", "xcal.json")) and g["inputs"]["xaudit"].endswith(os.path.join(
                "xaudit_20261127_000001", "xaudit.json")))

    rc, out = run_script(code, "xfreeze.py", ["--supersede", "self-test supersede"], env)
    reg2 = line_value(out, "[xfreeze] registration ")
    check("xfreeze: --supersede builds a new folder and names the superseded one",
          rc == 0 and reg2 is not None and norm(reg2) != norm(reg)
          and "supersedes {}".format(os.path.basename(reg)) in out, out[-400:])
    rc, out = run_script(code, "xgates_run.py", ["--xcal", go_dir, "--out", os.path.join(tmp, "out_reg2")], env)
    check("xgates_run: default registration = the newest (superseding) folder", rc == 0 and reg2 is not None
          and norm(reg2) in [norm(x.split(" verified")[0]) for x in
                             [line_value(out, "[xgates] registration ") or ""]], out[-300:])

    # frozen criteria of version 1 (schema xcal.criteria.v1) are refused by this code (criteria version 2 only)
    code_v1 = make_code_copy(os.path.join(tmp, "code_v1crit"), freeze)
    crit_v1 = os.path.join(code_v1, "config", "xcal_criteria.yaml")
    rewrite(crit_v1, read_bytes(crit_v1).replace(b"schema: xcal.criteria.v2", b"schema: xcal.criteria.v1"))
    root_v1 = os.path.join(tmp, "p11root_v1crit")
    os.makedirs(root_v1)
    env_v1 = dict(env, P11_ROOT=root_v1)
    rc, out = run_script(code_v1, "xfreeze.py", [], env_v1)
    rc2, out2 = run_script(code_v1, "xgates_run.py", ["--xcal", go_dir, "--out", os.path.join(tmp, "out_v1crit")],
                           env_v1)
    check("xgates_run: refuses frozen criteria of schema xcal.criteria.v1 (this code implements criteria version 2)",
          rc == 0 and rc2 == 1 and "fails the check" in out2 and "xcal.criteria.v1" in out2
          and not os.path.exists(os.path.join(tmp, "out_v1crit")), (out + out2)[-400:])


# ------------------------------------------------------------------------------------------------ static checks
def test_static(tmp):
    for rel in MINE:
        path = os.path.join(CODE, *rel.split("/"))
        src = read_bytes(path).decode("utf-8")
        try:
            tree = ast.parse(src, filename=rel, feature_version=(3, 8))
            ok38 = True
        except SyntaxError as e:
            tree, ok38 = None, False
            print("    {}".format(e))
        check("static: {} parses as Python 3.8".format(rel), ok38)
        doc = ast.get_docstring(tree) if tree is not None else None
        check("static: {} starts with a docstring saying how to run it".format(rel),
              bool(doc) and ("python " in doc or "Run" in doc))
        try:
            py_compile.compile(path, cfile=os.path.join(tmp, "_pyc", rel + "c"), doraise=True)
            okc = True
        except py_compile.PyCompileError as e:
            okc = False
            print("    {}".format(e))
        check("static: py_compile {}".format(rel), okc)
        bad = [m for m in ("import torch", "import numpy", "import scipy", "import sklearn", "import cv2", "match ")
               if re.search(r"^\s*" + re.escape(m), src, re.M)] if rel.startswith(("xcal/", "xscripts/")) else []
        check("static: {} imports no torch/numpy/scipy/sklearn/cv2".format(rel), not bad, str(bad))


def main(tmp):
    os.makedirs(tmp, exist_ok=True)
    gates, freeze, how = load_modules()
    print("[selftest_xgates] xcal modules loaded by {}".format(how), flush=True)
    crit = test_criteria(gates)
    test_gates(gates, crit)
    test_freeze(freeze, tmp)
    test_scripts(freeze, tmp)
    test_static(tmp)
    print("SELFTEST xgates", "FAILED: " + ", ".join(FAILS) if FAILS else "ALL PASSED")
    return 1 if FAILS else 0


if __name__ == "__main__":
    os.environ.setdefault("P11_LOCAL_TEST", "1")
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "."))
