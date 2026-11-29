"""Gates G1-G3 and the verdict of the Paper 11 exploratory pilot (xcal contract 2026-11-27, version 3, section 7;
criteria version 2; WP-G).

Library of pure functions (no I/O, no clock): evaluate(xcal_doc, xaudit_doc_or_None, criteria) -> gates_doc,
render_md(gates_doc) -> GATES.md text (English), jsonable(obj) and check_criteria(criteria) -> problems (missing keys,
wrong schema). xscripts/xgates_run.py reads the inputs, verifies the registration and the frozen criteria, and writes
GATES.json and GATES.md. Run it from the code root with the base python:

  python xscripts/xgates_run.py [--xcal DIR_or_xcal.json] [--xaudit DIR_or_xaudit.json] [--registration DIR] [--out DIR]

Inputs: xcal_doc = parsed xcal.json (schema xcal.v2, contract section 5); xaudit_doc = parsed xaudit.json (schema
xaudit.v1, section 10) or None; criteria = parsed config/xcal_criteria.yaml (schema xcal.criteria.v2, section 6). An
IV is the jackknife dict of p11.stats {est, lo, hi, se, df, level, R, n_ok, status} plus n (rows); JSON null reads as
nan.

Every check uses statistics with status 'ok' and finite values (and, where the interval is used, a finite interval at
the criteria level; an IV without a level entry is accepted). Otherwise the check is 'insufficient': it counts as not
passed and is never a NO_GO trigger by itself. A cell missing from xcal.json makes its checks insufficient. Units:
lambda is dimensionless (0 = box at the current position, 1 = at the old one), delays, leads and biases in ms, RMS in
px. Checks (k = lag in frames, cell roles from criteria cells.primary):
  G1 trust    model m in trust_models, k in trust_ks, on the rows of contract 3.4 B (label-free fast stratum, lag-k
              partner, vA and vB, sync detection label-associated to a label with geometry at k):
              lam_hat = lambda_hat_sub['k<k>'] (label-free iv estimator on those rows), lam_lab = lambda_lab_det['k<k>']
              (label-referenced frame trust of the detection boxes on the same rows); fewer than trust_min_rows rows
              (the IVs' n) is insufficient; ratio = lam_hat.est / lam_lab.est;
              within = |ratio - 1| <= trust_tolerance; in_ci = lam_lab.lo <= lam_hat.est <= lam_lab.hi;
              pass = within or in_ci; miss = lam_lab.est > 0 and |ratio - 1| > miss_tolerance and not in_ci
  G1 delay    |internal_delay.mu_hat_ms.est - planted_internal_delay_ms[cell]| <= delay_tolerance_ms (needs the withheld
              pass: internal_delay.available not false)
  G2 model    correction.R.est >= min_R, R.lo >= min_R_lo, rms_reduction.est >= min_rms_reduction;
              NO_GO trigger: R.est < no_go_R or rms_reduction.est <= 0, each part counted only when its own statistic
              is usable (an insufficient statistic never triggers)
  G2 control  rms_px_after <= max_rms_ratio * rms_px_before and
              |bias_pooled_ms_after| <= |bias_pooled_ms_before| + max_bias_increase_ms (all four values finite)
              For G2 models and controls the correction must have been computed at the registered internal delay:
              correction.mu_frames == correction_internal_delay_frames[cell], else the check is insufficient (and
              never a NO_GO trigger), because its statistics are not the registered ones.
  G3          lead = -sync_lag_det_ms.est (ms; contract 3.4 C, the synchronous detection boxes of label-associated
              objects; positive = the synchronous-frame box runs ahead of the label); fix2: lead >= min_lead_fix2_ms
              and, with fix2_ci_below_zero, sync_lag_det_ms.hi < 0; fix0: lead < max_lead_fix0_ms
The version-1 readout statistics of xcal.json (lambda_lab, sync_lag_ms) are not read by any gate.
A gate passes when every one of its checks passes; it fails when a check fails; otherwise it is insufficient.
Verdict: NO_GO when NO_GO_trust (at least NO_GO_MIN_MODELS distinct trust models with a miss at some k in trust_ks) or
NO_GO_correction (at least NO_GO_MIN_MODELS G2 models with a trigger); else GO when G1, G2 and G3 pass; else PARTIAL
when G1 and G2 pass (G3 failed or insufficient: not passed); else INCONCLUSIVE. NO_GO takes precedence over everything
(it cannot coincide with GO: a miss fails its trust check and a trigger fails its correction check).
DSEC timing results are reportable when xaudit_doc['decision']['dsec_label_offset'] == 'none'; None without xaudit.
The predictions block (archived predictions vs observed values) is informative only and never enters the verdict.
Python 3.8 compatible, standard library only.
"""
import math

SCHEMA = "xgates.v2"
XCAL_SCHEMA = "xcal.v2"  # the xcal.json this module reads (xscripts/xgates_run.py refuses another)
CRITERIA_SCHEMA = "xcal.criteria.v2"  # the criteria version this module implements (check_criteria)
VERDICTS = ("GO", "PARTIAL", "NO_GO", "INCONCLUSIVE")
NO_GO_MIN_MODELS = 2  # "for at least two of align, fix0, fix2" in criteria decision.NO_GO_trust / NO_GO_correction
LEVEL_TOL = 1e-9
MU_TOL = 1e-9
NAN = float("nan")

# every criteria key that evaluate() reads (paths into the parsed YAML); check_criteria() reports the missing ones
CRITERIA_KEYS = (
    ("schema",),
    ("cells", "primary", "align"), ("cells", "primary", "fix0"), ("cells", "primary", "fix2"),
    ("cells", "negative_controls"),
    ("planted_internal_delay_ms",),
    ("correction_internal_delay_frames",),
    ("label_free", "estimator"),
    ("statistics", "level"),
    ("gates", "G1_readable", "trust_ks"), ("gates", "G1_readable", "trust_models"),
    ("gates", "G1_readable", "trust_tolerance"), ("gates", "G1_readable", "trust_min_rows"),
    ("gates", "G1_readable", "delay_models"), ("gates", "G1_readable", "delay_tolerance_ms"),
    ("gates", "G2_correctable", "models"), ("gates", "G2_correctable", "min_R"),
    ("gates", "G2_correctable", "min_R_lo"), ("gates", "G2_correctable", "min_rms_reduction"),
    ("gates", "G2_correctable", "negative_controls", "max_rms_ratio"),
    ("gates", "G2_correctable", "negative_controls", "max_bias_increase_ms"),
    ("gates", "G3_reversal", "min_lead_fix2_ms"), ("gates", "G3_reversal", "fix2_ci_below_zero"),
    ("gates", "G3_reversal", "max_lead_fix0_ms"),
    ("decision", "miss_tolerance"), ("decision", "no_go_R"),
    ("dsec", "rule"), ("dsec", "frame_ms"), ("dsec", "half_frame_ms"),
)
# read with .get when present (informative only): created, amended, supersedes, decision.<VERDICT> texts,
# predictions, cells.exploratory
OPTIONAL_KEYS = (("created",), ("amended",), ("supersedes",), ("decision", "GO"), ("decision", "PARTIAL"),
                 ("decision", "NO_GO"), ("decision", "INCONCLUSIVE"), ("predictions",), ("cells", "exploratory"))


def check_criteria(criteria):
    """Problems of the parsed criteria for this module: the dotted paths of CRITERIA_KEYS that are missing, and
    'schema ...' when the schema is not CRITERIA_SCHEMA (this code implements criteria version 2 only); [] when the
    criteria are usable."""
    missing = []
    for path in CRITERIA_KEYS:
        d = criteria
        for p in path:
            if not isinstance(d, dict) or p not in d:
                missing.append(".".join(path))
                break
            d = d[p]
    if "schema" not in missing and isinstance(criteria, dict) and criteria.get("schema") != CRITERIA_SCHEMA:
        missing.append("schema {!r} (expected {!r})".format(criteria.get("schema"), CRITERIA_SCHEMA))
    return missing


# ------------------------------------------------------------------------------------------------------- helpers
def _num(x):
    """float(x); nan for None (JSON null), booleans, strings that are not numbers and anything else."""
    if x is None or isinstance(x, bool):
        return NAN
    try:
        return float(x)
    except (TypeError, ValueError):
        return NAN


def _finite(*xs):
    return all(math.isfinite(x) for x in xs)


def _get(d, *path):
    for p in path:
        if not isinstance(d, dict):
            return None
        d = d.get(p)
    return d


def _iv(d):
    """Compact copy of a jackknife dict: est, lo, hi, se as floats (nan for null), level, R, n, status, why."""
    if not isinstance(d, dict):
        return {"est": NAN, "lo": NAN, "hi": NAN, "se": NAN, "level": None, "R": None, "n": None,
                "status": "missing"}
    st = d.get("status")
    out = {"est": _num(d.get("est")), "lo": _num(d.get("lo")), "hi": _num(d.get("hi")), "se": _num(d.get("se")),
           "level": d.get("level"), "R": d.get("R"), "n": d.get("n"),
           "status": "missing" if st is None else str(st)}
    if d.get("why"):
        out["why"] = str(d.get("why"))
    return out


def _usable(iv, level, need_ci):
    """(True, '') when the statistic may be used: status 'ok', finite estimate and, with need_ci, a finite interval at
    the criteria level (a missing level entry is accepted). Else (False, why)."""
    if iv["status"] != "ok":
        why = iv.get("why")
        return False, "status {}{}".format(iv["status"], " ({})".format(why) if why else "")
    if not math.isfinite(iv["est"]):
        return False, "estimate not finite"
    if need_ci:
        if not _finite(iv["lo"], iv["hi"]):
            return False, "interval not finite"
        if iv.get("level") is not None:
            lv = _num(iv.get("level"))
            if not math.isfinite(lv) or abs(lv - level) > LEVEL_TOL:
                return False, "interval level {} differs from the criteria level {}".format(iv.get("level"), level)
    return True, ""


def _f(x, nd=3):
    """Number for reasons and tables; 'n/a' when not finite."""
    x = _num(x)
    if not math.isfinite(x):
        return "n/a"
    return "{:.{}f}".format(x, nd)


def _g(x):
    """Short number ('n/a' when not finite) for internal delays in frames."""
    x = _num(x)
    return "{:g}".format(x) if math.isfinite(x) else "n/a"


def _ci(iv, nd=3):
    return "[{}, {}]".format(_f(iv["lo"], nd), _f(iv["hi"], nd))


def _aggregate(checks):
    """'pass' when every check passes, 'fail' when any check fails, else 'insufficient' (also for no checks)."""
    st = [c["status"] for c in checks]
    if not st:
        return "insufficient"
    if any(s == "fail" for s in st):
        return "fail"
    if all(s == "pass" for s in st):
        return "pass"
    return "insufficient"


def _unique(seq):
    out = []
    for x in seq:
        if x not in out:
            out.append(x)
    return out


def _cell_doc(cells, cell):
    d = cells.get(cell) if (cell is not None and isinstance(cells, dict)) else None
    return d if isinstance(d, dict) else None


def _crit_float(criteria, *path):
    """float of a criteria value; ValueError naming the key when it is not a number."""
    v = _get(criteria, *path)
    x = _num(v)
    if not math.isfinite(x):
        raise ValueError("criteria {} must be a finite number, got {!r}".format(".".join(path), v))
    return x


def _crit_list(criteria, *path):
    v = _get(criteria, *path)
    if v is None:
        return []
    if not isinstance(v, (list, tuple)):
        raise ValueError("criteria {} must be a list, got {!r}".format(".".join(path), v))
    return list(v)


def _mu_consistent(corr, cell, mu_map):
    """(ok, why, mu_frames in xcal.json, mu_frames in the criteria): the correction must have been computed at the
    registered internal delay correction_internal_delay_frames[cell] (frames)."""
    mu_c = _num(mu_map.get(cell)) if isinstance(mu_map, dict) else NAN
    mu_x = _num(corr.get("mu_frames"))
    if not math.isfinite(mu_c):
        return False, "criteria correction_internal_delay_frames has no value for {}".format(cell), mu_x, mu_c
    if not math.isfinite(mu_x):
        return False, "correction.mu_frames missing or not a number in xcal.json", mu_x, mu_c
    if abs(mu_x - mu_c) > MU_TOL:
        return (False, "correction computed at mu_frames {} but the criteria register {} for this cell".format(
            _g(mu_x), _g(mu_c)), mu_x, mu_c)
    return True, "", mu_x, mu_c


# ------------------------------------------------------------------------------------------------------- checks
def _n_rows(*ivs):
    """Row count shared by IVs (their n; the smallest when they differ); None when an IV has no finite n."""
    ns = []
    for iv in ivs:
        x = _num(iv.get("n"))
        if not math.isfinite(x):
            return None
        ns.append(x)
    return int(min(ns)) if ns else None


def _trust_check(model, cell, cells, k, level, tol, miss_tol, min_rows):
    label = "G1 trust {} k={}".format(model, k)
    rec = {"gate": "G1", "check": "trust", "model": model, "cell": cell, "k": int(k),
           "estimator": "iv", "stratum": "fast", "rows": "contract 3.4 B",
           "thresholds": {"trust_tolerance": tol, "miss_tolerance": miss_tol, "level": level,
                          "trust_min_rows": min_rows},
           "lambda_hat_sub": _iv(None), "lambda_lab_det": _iv(None), "n_rows": None, "ratio": NAN, "within": None,
           "in_ci": None, "miss": False, "status": "insufficient", "passed": False, "reason": ""}
    if cell is None:
        rec["reason"] = "{}: model {} is not in criteria cells.primary: insufficient".format(label, model)
        return rec
    cd = _cell_doc(cells, cell)
    if cd is None:
        rec["reason"] = "{}: cell {} is not in xcal.json: insufficient".format(label, cell)
        return rec
    kk = "k{}".format(int(k))
    lh = _iv(_get(cd, "lambda_hat_sub", kk))
    ll = _iv(_get(cd, "lambda_lab_det", kk))
    rec["lambda_hat_sub"], rec["lambda_lab_det"] = lh, ll
    n = _n_rows(lh, ll)
    rec["n_rows"] = n
    if _finite(lh["est"], ll["est"]) and ll["est"] != 0:
        rec["ratio"] = lh["est"] / ll["est"]
    ok_h, why_h = _usable(lh, level, False)
    ok_l, why_l = _usable(ll, level, True)
    parts = []
    if not ok_h:
        parts.append("lambda_hat (rows of B) " + why_h)
    if not ok_l:
        parts.append("lambda_lab_det " + why_l)
    if n is None or n < min_rows:
        parts.append("{} rows of B, fewer than trust_min_rows {:g}".format("unknown number of" if n is None else n,
                                                                           min_rows))
    if parts:
        rec["reason"] = "{} ({}): {}: insufficient".format(label, cell, "; ".join(parts))
        return rec
    ratio = rec["ratio"]
    within = math.isfinite(ratio) and abs(ratio - 1.0) <= tol
    in_ci = ll["lo"] <= lh["est"] <= ll["hi"]
    passed = bool(within or in_ci)
    miss = bool(ll["est"] > 0 and math.isfinite(ratio) and abs(ratio - 1.0) > miss_tol and not in_ci)
    rec.update(within=bool(within), in_ci=bool(in_ci), passed=passed, miss=miss,
               status="pass" if passed else "fail")
    how = ["within {:g} percent".format(100 * tol) if within else "not within {:g} percent".format(100 * tol),
           "inside the interval" if in_ci else "outside the interval"]
    rec["reason"] = "{} ({}, {} rows of B): lambda_hat {} vs lambda_lab_det {} {}, ratio {}: {}: {}{}".format(
        label, cell, n, _f(lh["est"]), _f(ll["est"]), _ci(ll), _f(ratio), ", ".join(how), rec["status"],
        " (misses by more than {:g} percent outside the interval)".format(100 * miss_tol) if miss else "")
    return rec


def _delay_check(model, cell, cells, planted_map, level, tol):
    label = "G1 delay {}".format(model)
    rec = {"gate": "G1", "check": "delay", "model": model, "cell": cell, "mu_hat_ms": _iv(None), "available": None,
           "planted_ms": NAN, "diff_ms": NAN, "thresholds": {"delay_tolerance_ms": tol},
           "status": "insufficient", "passed": False, "reason": ""}
    if cell is None:
        rec["reason"] = "{}: model {} is not in criteria cells.primary: insufficient".format(label, model)
        return rec
    planted = _num(planted_map.get(cell)) if isinstance(planted_map, dict) else NAN
    rec["planted_ms"] = planted
    cd = _cell_doc(cells, cell)
    if cd is None:
        rec["reason"] = "{}: cell {} is not in xcal.json: insufficient".format(label, cell)
        return rec
    idl = cd.get("internal_delay") if isinstance(cd.get("internal_delay"), dict) else {}
    rec["available"] = idl.get("available")
    mu = _iv(idl.get("mu_hat_ms"))
    rec["mu_hat_ms"] = mu
    if math.isfinite(mu["est"]) and math.isfinite(planted):
        rec["diff_ms"] = mu["est"] - planted
    if not math.isfinite(planted):
        rec["reason"] = "{} ({}): no planted internal delay in the criteria: insufficient".format(label, cell)
        return rec
    if idl.get("available") is False:
        rec["reason"] = "{} ({}): no withheld pass (internal_delay.available false): insufficient".format(label, cell)
        return rec
    ok, why = _usable(mu, level, False)
    if not ok:
        rec["reason"] = "{} ({}): mu_hat_ms {}: insufficient".format(label, cell, why)
        return rec
    passed = abs(rec["diff_ms"]) <= tol
    rec.update(passed=bool(passed), status="pass" if passed else "fail")
    rec["reason"] = "{} ({}): mu_hat {} ms {} vs planted {} ms, |difference| {} ms {} {:g} ms: {}".format(
        label, cell, _f(mu["est"], 1), _ci(mu, 1), _f(planted, 1), _f(abs(rec["diff_ms"]), 1),
        "<=" if passed else ">", tol, rec["status"])
    return rec


def _correction_check(model, cell, cells, level, min_r, min_r_lo, min_rms, no_go_r, mu_map):
    label = "G2 correction {}".format(model)
    rec = {"gate": "G2", "check": "correction", "model": model, "cell": cell, "R": _iv(None),
           "rms_reduction": _iv(None), "mu_frames": NAN, "mu_frames_criteria": NAN, "mu_frames_ok": None,
           "ages": None, "n_rows": None,
           "thresholds": {"min_R": min_r, "min_R_lo": min_r_lo, "min_rms_reduction": min_rms, "no_go_R": no_go_r},
           "checks": {"min_R": None, "min_R_lo": None, "min_rms_reduction": None},
           "no_go": False, "no_go_basis": [], "status": "insufficient", "passed": False, "reason": ""}
    if cell is None:
        rec["reason"] = "{}: model {} is not in criteria cells.primary: insufficient".format(label, model)
        return rec
    cd = _cell_doc(cells, cell)
    if cd is None:
        rec["reason"] = "{}: cell {} is not in xcal.json: insufficient".format(label, cell)
        return rec
    corr = cd.get("correction") if isinstance(cd.get("correction"), dict) else None
    if corr is None:
        rec["reason"] = "{} ({}): no correction block in xcal.json: insufficient".format(label, cell)
        return rec
    r_iv, m_iv = _iv(corr.get("R")), _iv(corr.get("rms_reduction"))
    mu_ok, mu_why, mu_x, mu_c = _mu_consistent(corr, cell, mu_map)
    rec.update(R=r_iv, rms_reduction=m_iv, mu_frames=mu_x, mu_frames_criteria=mu_c, mu_frames_ok=bool(mu_ok),
               ages=corr.get("ages"), n_rows=corr.get("n_rows"))
    if not mu_ok:
        rec["reason"] = "{} ({}): {}: insufficient (statistics not used, no NO_GO trigger)".format(label, cell, mu_why)
        return rec
    ok_r_est, _ = _usable(r_iv, level, False)
    ok_r, why_r = _usable(r_iv, level, True)
    ok_m, why_m = _usable(m_iv, level, False)
    basis = []
    if ok_r_est and r_iv["est"] < no_go_r:
        basis.append("R {} < {:g}".format(_f(r_iv["est"]), no_go_r))
    if ok_m and m_iv["est"] <= 0:
        basis.append("rms_reduction {} <= 0".format(_f(m_iv["est"])))
    rec["no_go"], rec["no_go_basis"] = bool(basis), basis
    trig = " (NO_GO trigger: {})".format(", ".join(basis)) if basis else ""
    if not (ok_r and ok_m):
        parts = []
        if not ok_r:
            parts.append("R " + why_r)
        if not ok_m:
            parts.append("rms_reduction " + why_m)
        rec["reason"] = "{} ({}): {}: insufficient{}".format(label, cell, "; ".join(parts), trig)
        return rec
    c1 = r_iv["est"] >= min_r
    c2 = r_iv["lo"] >= min_r_lo
    c3 = m_iv["est"] >= min_rms
    rec["checks"] = {"min_R": {"value": r_iv["est"], "threshold": min_r, "passed": bool(c1)},
                     "min_R_lo": {"value": r_iv["lo"], "threshold": min_r_lo, "passed": bool(c2)},
                     "min_rms_reduction": {"value": m_iv["est"], "threshold": min_rms, "passed": bool(c3)}}
    passed = bool(c1 and c2 and c3)
    rec.update(passed=passed, status="pass" if passed else "fail")
    fails = [n for n, c in (("R < {:g}".format(min_r), c1), ("R.lo < {:g}".format(min_r_lo), c2),
                            ("rms_reduction < {:g}".format(min_rms), c3)) if not c]
    rec["reason"] = "{} ({}, mu {} frames): R {} {}, rms_reduction {} {}: {}{}{}".format(
        label, cell, _g(mu_x), _f(r_iv["est"]), _ci(r_iv), _f(m_iv["est"]), _ci(m_iv), rec["status"],
        " ({})".format(", ".join(fails)) if fails else "", trig)
    return rec


def _control_check(cell, cells, max_ratio, max_inc, mu_map):
    label = "G2 negative control {}".format(cell)
    rec = {"gate": "G2", "check": "negative_control", "cell": cell, "rms_px_before": NAN, "rms_px_after": NAN,
           "rms_ratio": NAN, "bias_pooled_ms_before": NAN, "bias_pooled_ms_after": NAN, "bias_increase_ms": NAN,
           "mu_frames": NAN, "mu_frames_criteria": NAN, "mu_frames_ok": None, "n_rows": None,
           "thresholds": {"max_rms_ratio": max_ratio, "max_bias_increase_ms": max_inc},
           "rms_ok": None, "bias_ok": None, "status": "insufficient", "passed": False, "reason": ""}
    cd = _cell_doc(cells, cell)
    if cd is None:
        rec["reason"] = "{}: cell not in xcal.json: insufficient".format(label)
        return rec
    corr = cd.get("correction") if isinstance(cd.get("correction"), dict) else None
    if corr is None:
        rec["reason"] = "{}: no correction block in xcal.json: insufficient".format(label)
        return rec
    rb, ra = _num(corr.get("rms_px_before")), _num(corr.get("rms_px_after"))
    bb, ba = _num(corr.get("bias_pooled_ms_before")), _num(corr.get("bias_pooled_ms_after"))
    mu_ok, mu_why, mu_x, mu_c = _mu_consistent(corr, cell, mu_map)
    rec.update(rms_px_before=rb, rms_px_after=ra, bias_pooled_ms_before=bb, bias_pooled_ms_after=ba,
               mu_frames=mu_x, mu_frames_criteria=mu_c, mu_frames_ok=bool(mu_ok), n_rows=corr.get("n_rows"))
    if math.isfinite(ra) and math.isfinite(rb) and rb > 0:
        rec["rms_ratio"] = ra / rb
    if math.isfinite(ba) and math.isfinite(bb):
        rec["bias_increase_ms"] = abs(ba) - abs(bb)
    if not mu_ok:
        rec["reason"] = "{}: {}: insufficient".format(label, mu_why)
        return rec
    if not _finite(rb, ra, bb, ba):
        rec["reason"] = "{}: rms or pooled bias not finite (no evaluation rows?): insufficient".format(label)
        return rec
    n_rows = _num(corr.get("n_rows"))
    if corr.get("n_rows") is not None and not (math.isfinite(n_rows) and n_rows > 0):
        rec["reason"] = "{}: no evaluation rows: insufficient".format(label)
        return rec
    rms_ok = ra <= max_ratio * rb
    bias_ok = abs(ba) <= abs(bb) + max_inc
    passed = bool(rms_ok and bias_ok)
    rec.update(rms_ok=bool(rms_ok), bias_ok=bool(bias_ok), passed=passed, status="pass" if passed else "fail")
    rec["reason"] = ("{}: rms {} -> {} px (after {} {:g} x before), |pooled bias| {} -> {} ms "
                     "(after {} before + {:g} ms): {}").format(
        label, _f(rb), _f(ra), "<=" if rms_ok else ">", max_ratio, _f(abs(bb), 2), _f(abs(ba), 2),
        "<=" if bias_ok else ">", max_inc, rec["status"])
    return rec


def _lead_check(role, cell, cells, level, g3):
    label = "G3 lead {}".format(role)
    fix2 = role == "fix2"
    need_ci = bool(fix2 and g3["fix2_ci_below_zero"])
    rec = {"gate": "G3", "check": "lead", "model": role, "cell": cell, "statistic": "sync_lag_det_ms",
           "sync_lag_det_ms": _iv(None), "lead_ms": NAN,
           "thresholds": ({"min_lead_fix2_ms": g3["min_lead_fix2_ms"], "fix2_ci_below_zero": g3["fix2_ci_below_zero"]}
                          if fix2 else {"max_lead_fix0_ms": g3["max_lead_fix0_ms"]}),
           "lead_ok": None, "ci_below_zero": None, "status": "insufficient", "passed": False, "reason": ""}
    if cell is None:
        rec["reason"] = "{}: model {} is not in criteria cells.primary: insufficient".format(label, role)
        return rec
    cd = _cell_doc(cells, cell)
    if cd is None:
        rec["reason"] = "{}: cell {} is not in xcal.json: insufficient".format(label, cell)
        return rec
    sl = _iv(cd.get("sync_lag_det_ms"))
    rec["sync_lag_det_ms"] = sl
    if math.isfinite(sl["est"]):
        rec["lead_ms"] = -sl["est"]
    ok, why = _usable(sl, level, need_ci)
    if not ok:
        rec["reason"] = "{} ({}): sync_lag_det_ms {}: insufficient".format(label, cell, why)
        return rec
    lead = rec["lead_ms"]
    if fix2:
        lead_ok = lead >= g3["min_lead_fix2_ms"]
        ci_ok = (sl["hi"] < 0) if need_ci else None
        passed = bool(lead_ok and (ci_ok is None or ci_ok))
        rec.update(lead_ok=bool(lead_ok), ci_below_zero=ci_ok)
        rule = "lead {} {:g} ms{}".format(">=" if lead_ok else "<", g3["min_lead_fix2_ms"],
                                          "" if ci_ok is None else
                                          ", interval {} 0".format("below" if ci_ok else "not below"))
    else:
        lead_ok = lead < g3["max_lead_fix0_ms"]
        passed = bool(lead_ok)
        rec["lead_ok"] = bool(lead_ok)
        rule = "lead {} {:g} ms".format("<" if lead_ok else ">=", g3["max_lead_fix0_ms"])
    rec.update(passed=passed, status="pass" if passed else "fail")
    rec["reason"] = "{} ({}): sync_lag_det_ms {} {}, lead {} ms: {}: {}".format(
        label, cell, _f(sl["est"], 1), _ci(sl, 1), _f(lead, 1), rule, rec["status"])
    return rec


# ------------------------------------------------------------------------------------------------------- DSEC
def _offset_rule(iv, frame_ms, half_ms):
    """Criteria dsec rule applied to xaudit's DSEC-Det test delta (ms), as a consistency check of xaudit's decision:
    'none' when round(delta/frame_ms) == 0 and the interval lies inside (-half, half); 'offset' when the rounded value
    is not 0 and the interval excludes 0; else 'inconclusive'. None when xaudit has no such statistic."""
    if iv["status"] == "missing":
        return None
    if iv["status"] != "ok" or not _finite(iv["est"], iv["lo"], iv["hi"]):
        return "inconclusive"
    n = int(round(iv["est"] / frame_ms))
    if n == 0 and -half_ms < iv["lo"] and iv["hi"] < half_ms:
        return "none"
    if n != 0 and (iv["lo"] > 0 or iv["hi"] < 0):
        return "offset"
    return "inconclusive"


def _dsec(cells, xaudit_doc, dsec_cfg):
    dsec_cells = sorted(c for c, d in cells.items() if isinstance(d, dict) and d.get("dataset") == "dsec")
    out = {"cells": dsec_cells, "rule": dsec_cfg["rule"], "xaudit": xaudit_doc is not None, "reportable": None,
           "dsec_label_offset": None, "n_frames": None, "delta_ms": _iv(None), "recomputed_offset": None,
           "recomputed_agrees": None, "reason": ""}
    if xaudit_doc is None:
        out["reason"] = "no xaudit result: DSEC reportability unknown (null)"
        return out
    dec = _get(xaudit_doc, "decision")
    offset = dec.get("dsec_label_offset") if isinstance(dec, dict) else None
    out["dsec_label_offset"] = offset
    out["n_frames"] = dec.get("n_frames") if isinstance(dec, dict) else None
    out["reportable"] = bool(offset == "none")
    delta = _iv(_get(xaudit_doc, "dsec_det", "test"))
    out["delta_ms"] = delta
    rec = _offset_rule(delta, float(dsec_cfg["frame_ms"]), float(dsec_cfg["half_frame_ms"]))
    out["recomputed_offset"] = rec
    out["recomputed_agrees"] = None if rec is None else bool(rec == offset)
    if out["reportable"]:
        out["reason"] = "xaudit finds no DSEC-Det label-index offset (delta {} ms {}): DSEC timing results are " \
                        "reportable".format(_f(delta["est"], 1), _ci(delta, 1))
    else:
        out["reason"] = "xaudit decision dsec_label_offset = {}: DSEC timing results are not reported as " \
                        "results".format(offset)
    if rec is not None and rec != offset:
        out["reason"] += " [!] the criteria rule applied to the xaudit delta gives {!r}".format(rec)
    return out


# ------------------------------------------------------------------------------------------------- predictions
def _predictions(criteria, cells, roles, est_key):
    """Archived predictions vs observed values; informative only, never part of the verdict."""
    preds = criteria.get("predictions")
    if not isinstance(preds, dict):
        return {}

    def lam_k1(cell):
        return _iv(_get(_cell_doc(cells, cell) or {}, "lambda_hat", est_key, "k1", "fast"))

    mix = None
    for key in sorted(preds):
        if isinstance(preds[key], dict) and "lambda_fast_k1" in preds[key]:
            mix = key
    order = None
    if mix is not None:
        vals = {"fix0": lam_k1(roles.get("fix0")), "fix2": lam_k1(roles.get("fix2")), "mix": lam_k1(mix)}
        usable = all(_usable(v, 0.0, False)[0] for v in vals.values())
        holds = None
        if usable:
            holds = bool(vals["fix0"]["est"] > vals["mix"]["est"] and vals["fix2"]["est"] > vals["mix"]["est"])
        order = {"mix_cell": mix, "lambda_hat_k1_fast": {r: v["est"] for r, v in vals.items()},
                 "status": {r: v["status"] for r, v in vals.items()}, "holds": holds}
    out = {}
    for key in sorted(preds):
        spec = preds[key]
        if not isinstance(spec, dict):
            out[key] = {"predicted": spec, "observed": order}
            continue
        cell = roles.get("align") if key == "align_persist" else key
        cd = _cell_doc(cells, cell) or {}
        items = {}
        for sub in sorted(spec):
            val = spec[sub]
            if sub.startswith("internal_delay_ms"):
                mu = _iv(_get(cd, "internal_delay", "mu_hat_ms"))
                items[sub] = {"predicted": val, "observed_ms": mu["est"], "lo": mu["lo"], "hi": mu["hi"],
                              "status": mu["status"], "available": _get(cd, "internal_delay", "available"),
                              "difference_ms": mu["est"] - _num(val)}
            elif sub == "sync_lead_ms":
                sl = _iv(cd.get("sync_lag_det_ms"))  # the G3 statistic of criteria version 2
                ro = _iv(cd.get("sync_lag_ms"))  # version-1 readout reference
                items[sub] = {"predicted": val, "statistic": "sync_lag_det_ms", "observed_lead_ms": -sl["est"],
                              "lead_lo": -sl["hi"], "lead_hi": -sl["lo"], "status": sl["status"],
                              "readout_lead_ms": -ro["est"]}
            elif sub == "lambda_fast_k1":
                items[sub] = {"predicted": val, "observed": order}
            else:
                items[sub] = {"predicted": val}
        out[key] = {"cell": cell, "present": bool(_cell_doc(cells, cell) is not None), "items": items}
    return out


# ---------------------------------------------------------------------------------------------------- evaluate
def evaluate(xcal_doc, xaudit_doc, criteria):
    """Gate document of the pilot: every number used, every check with its inputs and thresholds, the gate states,
    the NO_GO triggers, the verdict and plain-language reasons. Pure: no I/O, no clock. Raises ValueError when the
    criteria lack a key in CRITERIA_KEYS, are not schema CRITERIA_SCHEMA, name another estimator than iv (or a
    threshold is not a number) or xcal_doc is not a mapping."""
    if not isinstance(criteria, dict):
        raise ValueError("criteria must be the parsed config/xcal_criteria.yaml (a mapping)")
    missing = check_criteria(criteria)
    if missing:
        raise ValueError("criteria fail the check of xcal.gates (missing keys or schema): " + ", ".join(missing))
    if not isinstance(xcal_doc, dict):
        raise ValueError("xcal_doc must be the parsed xcal.json (a mapping)")
    if xaudit_doc is not None and not isinstance(xaudit_doc, dict):
        raise ValueError("xaudit_doc must be the parsed xaudit.json (a mapping) or None")
    cells = xcal_doc.get("cells") if isinstance(xcal_doc.get("cells"), dict) else {}
    if not isinstance(criteria["cells"]["primary"], dict):
        raise ValueError("criteria cells.primary must be a mapping role -> cell")
    roles = dict(criteria["cells"]["primary"])
    controls = _crit_list(criteria, "cells", "negative_controls")
    exploratory = criteria["cells"].get("exploratory")
    exploratory = list(exploratory) if isinstance(exploratory, (list, tuple)) else []
    g1c = criteria["gates"]["G1_readable"]
    g2c = criteria["gates"]["G2_correctable"]
    g3c = criteria["gates"]["G3_reversal"]
    dec = criteria["decision"]
    level = _crit_float(criteria, "statistics", "level")
    est_key = str(criteria["label_free"]["estimator"])
    if est_key != "iv":
        raise ValueError("criteria label_free.estimator must be iv (lambda_hat_sub of contract 3.4 B is the iv "
                         "estimator), got {!r}".format(est_key))
    try:
        trust_ks = [int(k) for k in _crit_list(criteria, "gates", "G1_readable", "trust_ks")]
    except (TypeError, ValueError):
        raise ValueError("criteria gates.G1_readable.trust_ks must be a list of integers")
    trust_models = _unique(_crit_list(criteria, "gates", "G1_readable", "trust_models"))
    delay_models = _unique(_crit_list(criteria, "gates", "G1_readable", "delay_models"))
    g2_models = _unique(_crit_list(criteria, "gates", "G2_correctable", "models"))
    tol = _crit_float(criteria, "gates", "G1_readable", "trust_tolerance")
    min_rows = _crit_float(criteria, "gates", "G1_readable", "trust_min_rows")
    miss_tol = _crit_float(criteria, "decision", "miss_tolerance")
    delay_tol = _crit_float(criteria, "gates", "G1_readable", "delay_tolerance_ms")
    min_r = _crit_float(criteria, "gates", "G2_correctable", "min_R")
    min_r_lo = _crit_float(criteria, "gates", "G2_correctable", "min_R_lo")
    min_rms = _crit_float(criteria, "gates", "G2_correctable", "min_rms_reduction")
    no_go_r = _crit_float(criteria, "decision", "no_go_R")
    max_ratio = _crit_float(criteria, "gates", "G2_correctable", "negative_controls", "max_rms_ratio")
    max_inc = _crit_float(criteria, "gates", "G2_correctable", "negative_controls", "max_bias_increase_ms")
    g3 = {"min_lead_fix2_ms": _crit_float(criteria, "gates", "G3_reversal", "min_lead_fix2_ms"),
          "fix2_ci_below_zero": bool(g3c["fix2_ci_below_zero"]),
          "max_lead_fix0_ms": _crit_float(criteria, "gates", "G3_reversal", "max_lead_fix0_ms")}
    planted = criteria["planted_internal_delay_ms"]
    planted = dict(planted) if isinstance(planted, dict) else {}
    mu_map = criteria["correction_internal_delay_frames"]
    mu_map = dict(mu_map) if isinstance(mu_map, dict) else {}
    dsec_cfg = {"rule": criteria["dsec"]["rule"], "frame_ms": _crit_float(criteria, "dsec", "frame_ms"),
                "half_frame_ms": _crit_float(criteria, "dsec", "half_frame_ms")}

    trust = [_trust_check(m, roles.get(m), cells, k, level, tol, miss_tol, min_rows)
             for m in trust_models for k in trust_ks]
    delay = [_delay_check(m, roles.get(m), cells, planted, level, delay_tol) for m in delay_models]
    corr = [_correction_check(m, roles.get(m), cells, level, min_r, min_r_lo, min_rms, no_go_r, mu_map)
            for m in g2_models]
    ctrl = [_control_check(c, cells, max_ratio, max_inc, mu_map) for c in controls]
    lead2 = _lead_check("fix2", roles.get("fix2"), cells, level, g3)
    lead0 = _lead_check("fix0", roles.get("fix0"), cells, level, g3)

    g1_status = _aggregate(trust + delay)
    g2_status = _aggregate(corr + ctrl)
    g3_status = _aggregate([lead2, lead0])
    gates = {
        "G1": {"name": "readable", "status": g1_status, "passed": g1_status == "pass", "trust": trust,
               "delay": delay},
        "G2": {"name": "correctable", "status": g2_status, "passed": g2_status == "pass", "models": corr,
               "negative_controls": ctrl},
        "G3": {"name": "reversal", "status": g3_status, "passed": g3_status == "pass", "fix2": lead2, "fix0": lead0},
    }
    miss_models = _unique([c["model"] for c in trust if c["miss"]])
    trig_models = _unique([c["model"] for c in corr if c["no_go"]])
    no_go_trust = len(miss_models) >= NO_GO_MIN_MODELS
    no_go_corr = len(trig_models) >= NO_GO_MIN_MODELS
    no_go = {"trust": {"triggered": bool(no_go_trust), "models": miss_models, "min_models": NO_GO_MIN_MODELS,
                       "of": trust_models, "ks": trust_ks},
             "correction": {"triggered": bool(no_go_corr), "models": trig_models, "min_models": NO_GO_MIN_MODELS,
                            "of": g2_models}}
    g1, g2, g3p = gates["G1"]["passed"], gates["G2"]["passed"], gates["G3"]["passed"]
    if no_go_trust or no_go_corr:
        verdict = "NO_GO"
    elif g1 and g2 and g3p:
        verdict = "GO"
    elif g1 and g2:
        verdict = "PARTIAL"
    else:
        verdict = "INCONCLUSIVE"

    reasons = []
    states = "G1 readable {}, G2 correctable {}, G3 reversal {}".format(g1_status, g2_status, g3_status)
    if verdict == "NO_GO":
        parts = []
        if no_go_trust:
            parts.append("NO_GO_trust: lambda_hat (rows of contract 3.4 B) misses lambda_lab_det by more than {:g} "
                         "percent outside its interval for {} of {} models ({})".format(
                             100 * miss_tol, len(miss_models), len(trust_models), ", ".join(miss_models)))
        if no_go_corr:
            parts.append("NO_GO_correction: R < {:g} or rms_reduction <= 0 for {} of {} models ({})".format(
                no_go_r, len(trig_models), len(g2_models), ", ".join(trig_models)))
        reasons.append("NO_GO: " + "; ".join(parts) + "; " + states + ".")
    elif verdict == "GO":
        reasons.append("GO: G1, G2 and G3 pass.")
    elif verdict == "PARTIAL":
        reasons.append("PARTIAL: G1 and G2 pass, G3 {} (counts as not passed).".format(g3_status))
    else:
        reasons.append("INCONCLUSIVE: {}; no NO_GO trigger ({} of {} trust models miss, {} of {} correction models "
                       "trigger, {} needed).".format(states, len(miss_models), len(trust_models), len(trig_models),
                                                     len(g2_models), NO_GO_MIN_MODELS))
    for name in ("G1", "G2", "G3"):
        g = gates[name]
        if name == "G1":
            checks = g["trust"] + g["delay"]
        elif name == "G2":
            checks = g["models"] + g["negative_controls"]
        else:
            checks = [g["fix2"], g["fix0"]]
        bad = [c["reason"] for c in checks if c["status"] != "pass"]
        if g["status"] == "pass":
            reasons.append("{} {}: pass ({} checks).".format(name, g["name"], len(checks)))
        else:
            reasons.append("{} {}: {} ({} of {} checks not passed).".format(name, g["name"], g["status"], len(bad),
                                                                         len(checks)))
            reasons.extend("  " + b for b in bad)

    dsec = _dsec(cells, xaudit_doc, dsec_cfg)
    reasons.append("DSEC: " + dsec["reason"] + ".")

    info = {}
    for c in _unique([roles.get(r) for r in sorted(roles)] + controls):
        if c is None:
            continue
        cd = _cell_doc(cells, c)
        fr = cd.get("failed_recordings") if cd else None
        info[c] = {"present": cd is not None,
                   "role": (cd.get("role") if cd else None),
                   "dataset": (cd.get("dataset") if cd else None), "host": (cd.get("host") if cd else None),
                   "mode": (cd.get("mode") if cd else None), "interval_ms": (cd.get("interval_ms") if cd else None),
                   "stride": (cd.get("stride") if cd else None), "ks": (cd.get("ks") if cd else None),
                   "n_recordings": (cd.get("n_recordings") if cd else None),
                   "n_failed_recordings": (len(fr) if isinstance(fr, list) else None)}
    meaning = dec.get(verdict) if isinstance(dec.get(verdict), str) else None
    return {
        "schema": SCHEMA,
        "criteria_schema": criteria.get("schema"),
        "criteria_created": criteria.get("created"),
        "criteria_amended": criteria.get("amended"),
        "criteria_supersedes": criteria.get("supersedes"),
        "xcal_schema": xcal_doc.get("schema"),
        "xaudit_schema": xaudit_doc.get("schema") if isinstance(xaudit_doc, dict) else None,
        "verdict": verdict,
        "verdict_meaning": meaning,
        "gate_status": {"G1": g1_status, "G2": g2_status, "G3": g3_status},
        "no_go": no_go,
        "gates": gates,
        "dsec": dsec,
        "cells": {"primary": roles, "negative_controls": controls, "exploratory": exploratory,
                  "exploratory_present": sorted(c for c in exploratory if _cell_doc(cells, c) is not None),
                  "info": info},
        "thresholds": {"level": level, "estimator": est_key, "trust_ks": trust_ks, "trust_models": trust_models,
                       "trust_tolerance": tol, "trust_min_rows": min_rows, "miss_tolerance": miss_tol,
                       "delay_models": delay_models,
                       "delay_tolerance_ms": delay_tol, "planted_internal_delay_ms": planted,
                       "correction_internal_delay_frames": mu_map,
                       "g2_models": g2_models, "min_R": min_r, "min_R_lo": min_r_lo, "min_rms_reduction": min_rms,
                       "no_go_R": no_go_r, "max_rms_ratio": max_ratio, "max_bias_increase_ms": max_inc,
                       "min_lead_fix2_ms": g3["min_lead_fix2_ms"], "fix2_ci_below_zero": g3["fix2_ci_below_zero"],
                       "max_lead_fix0_ms": g3["max_lead_fix0_ms"], "no_go_min_models": NO_GO_MIN_MODELS,
                       "dsec_frame_ms": dsec_cfg["frame_ms"], "dsec_half_frame_ms": dsec_cfg["half_frame_ms"]},
        "predictions": _predictions(criteria, cells, roles, est_key),
        "reasons": reasons,
    }


# ------------------------------------------------------------------------------------------------------- output
def jsonable(o):
    """Copy of o for json.dumps(allow_nan=False): nan and inf become None, tuples lists, keys strings; objects with
    tolist() (numpy) are converted, anything else unknown becomes its str()."""
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if o is None or isinstance(o, (bool, str)):
        return o
    if isinstance(o, int):
        return int(o)
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if hasattr(o, "tolist"):
        return jsonable(o.tolist())
    return str(o)


def _yn(x):
    if x is None:
        return "n/a"
    return "yes" if x else "no"


def render_md(doc):
    """GATES.md text (English) of an evaluate() document; uses doc['inputs'] and doc['integrity'] when present."""
    L = ["# xcal gates (Paper 11 exploratory pilot)", ""]
    L.append("Verdict: **{}**".format(doc["verdict"]))
    if doc.get("verdict_meaning"):
        L.append("")
        L.append("Meaning in the frozen criteria: " + doc["verdict_meaning"])
    L.append("")
    gs = doc["gate_status"]
    L.append("| gate | status |")
    L.append("|---|---|")
    for name, title in (("G1", "G1 readable"), ("G2", "G2 correctable"), ("G3", "G3 reversal")):
        L.append("| {} | {} |".format(title, gs[name]))
    ng = doc["no_go"]
    L.append("")
    L.append("NO_GO triggers: trust {} ({} of {} models miss: {}; {} needed); correction {} ({} of {} models: "
             "{}).".format(
        "yes" if ng["trust"]["triggered"] else "no", len(ng["trust"]["models"]), len(ng["trust"]["of"]),
        ", ".join(ng["trust"]["models"]) or "none", ng["trust"]["min_models"],
        "yes" if ng["correction"]["triggered"] else "no", len(ng["correction"]["models"]),
        len(ng["correction"]["of"]), ", ".join(ng["correction"]["models"]) or "none"))
    inp = doc.get("inputs")
    if isinstance(inp, dict):
        L += ["", "## Inputs", ""]
        for key in ("created", "code_root", "xcal", "xcal_sha256", "xcal_created", "xaudit", "xaudit_sha256",
                    "criteria", "criteria_sha256"):
            if key in inp:
                L.append("- {}: {}".format(key, inp[key] if inp[key] is not None else "none"))
        reg = inp.get("registration")
        if isinstance(reg, dict):
            L.append("- registration: {} (verified {}, SHA256SUMS sha256 {}, RFC 3161 token: {})".format(
                reg.get("dir"), _yn(reg.get("verified")), reg.get("sha256sums_sha256"), reg.get("timestamp")))
    integ = doc.get("integrity")
    if isinstance(integ, dict):
        L.append("- xcal.json computed with the frozen criteria: {}; under this registration: {}; its registration "
                 "verified: {}".format(_yn(integ.get("xcal_criteria_match")),
                                       _yn(integ.get("xcal_registration_match")),
                                       _yn(integ.get("xcal_registration_verified"))))
        for w in integ.get("warnings") or []:
            L.append("- [!] " + w)

    t = doc["thresholds"]
    g = doc["gates"]
    L += ["", "Criteria {} (created {}, amended {}, supersedes {}).".format(
        doc.get("criteria_schema"), doc.get("criteria_created"), doc.get("criteria_amended"),
        doc.get("criteria_supersedes"))]
    L += ["", "## G1 frame trust: label-free lambda_hat ({}) vs lambda_lab_det of the detection boxes, same "
              "rows".format(t["estimator"]), "",
          "Rows of contract 3.4 B: label-free fast stratum, lag-k partner, vA and vB, sync detection associated to a "
          "label with geometry at k. pass = within {:g} percent or inside the {:g} percent interval of lambda_lab_det; "
          "miss = off by more than {:g} percent and outside the interval; fewer than {:g} rows = insufficient.".format(
              100 * t["trust_tolerance"], 100 * t["level"], 100 * t["miss_tolerance"], t["trust_min_rows"]), ""]
    L.append("| model | cell | k | rows | lambda_hat | lambda_lab_det [CI] | ratio | within | in CI | miss | status |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for c in g["G1"]["trust"]:
        L.append("| {} | {} | {} | {} | {} | {} {} | {} | {} | {} | {} | {} |".format(
            c["model"], c["cell"], c["k"], c["n_rows"], _f(c["lambda_hat_sub"]["est"]), _f(c["lambda_lab_det"]["est"]),
            _ci(c["lambda_lab_det"]), _f(c["ratio"]), _yn(c["within"]), _yn(c["in_ci"]), _yn(c["miss"]),
            c["status"]))
    L += ["", "## G1 internal delay (event-referenced mu_hat vs planted, tolerance {:g} ms)".format(
        t["delay_tolerance_ms"]), ""]
    L.append("| model | cell | mu_hat ms [CI] | planted ms | difference ms | status |")
    L.append("|---|---|---|---|---|---|")
    for c in g["G1"]["delay"]:
        L.append("| {} | {} | {} {} | {} | {} | {} |".format(
            c["model"], c["cell"], _f(c["mu_hat_ms"]["est"], 1), _ci(c["mu_hat_ms"], 1), _f(c["planted_ms"], 1),
            _f(c["diff_ms"], 1), c["status"]))
    L += ["", "## G2 correction (cross-fitted, causal speed)", "",
          "pass = R >= {:g}, R.lo >= {:g} and rms_reduction >= {:g}; NO_GO trigger = R < {:g} or rms_reduction "
          "<= 0. The correction must use the registered internal delay (mu frames).".format(
              t["min_R"], t["min_R_lo"], t["min_rms_reduction"], t["no_go_R"]), ""]
    L.append("| model | cell | mu frames (registered) | R [CI] | rms_reduction [CI] | status | NO_GO trigger |")
    L.append("|---|---|---|---|---|---|---|")
    for c in g["G2"]["models"]:
        L.append("| {} | {} | {} ({}) | {} {} | {} {} | {} | {} |".format(
            c["model"], c["cell"], _g(c["mu_frames"]), _g(c["mu_frames_criteria"]), _f(c["R"]["est"]),
            _ci(c["R"]), _f(c["rms_reduction"]["est"]), _ci(c["rms_reduction"]), c["status"],
            ", ".join(c["no_go_basis"]) or "no"))
    L += ["", "## G2 negative controls (rms after <= {:g} x before; |bias after| <= |bias before| + {:g} ms)".format(
        t["max_rms_ratio"], t["max_bias_increase_ms"]), ""]
    L.append("| cell | mu frames (registered) | rms before px | rms after px | ratio | bias before ms | "
             "bias after ms | status |")
    L.append("|---|---|---|---|---|---|---|---|")
    for c in g["G2"]["negative_controls"]:
        L.append("| {} | {} ({}) | {} | {} | {} | {} | {} | {} |".format(
            c["cell"], _g(c["mu_frames"]), _g(c["mu_frames_criteria"]), _f(c["rms_px_before"]),
            _f(c["rms_px_after"]), _f(c["rms_ratio"], 4), _f(c["bias_pooled_ms_before"], 2),
            _f(c["bias_pooled_ms_after"], 2), c["status"]))
    L += ["", "## G3 sync lead reversal (lead = -sync_lag_det_ms, synchronous detection boxes)", "",
          "fix2: lead >= {:g} ms{}; fix0: lead < {:g} ms.".format(
              t["min_lead_fix2_ms"], " and sync_lag_det_ms interval below 0" if t["fix2_ci_below_zero"] else "",
              t["max_lead_fix0_ms"]), ""]
    L.append("| model | cell | sync_lag_det_ms [CI] | lead ms | status |")
    L.append("|---|---|---|---|---|")
    for c in (g["G3"]["fix2"], g["G3"]["fix0"]):
        L.append("| {} | {} | {} {} | {} | {} |".format(c["model"], c["cell"], _f(c["sync_lag_det_ms"]["est"], 1),
                                                       _ci(c["sync_lag_det_ms"], 1), _f(c["lead_ms"], 1),
                                                       c["status"]))
    d = doc["dsec"]
    L += ["", "## DSEC reportability", ""]
    L.append("- reportable: {} (xaudit dsec_label_offset: {}; DSEC cells: {})".format(
        _yn(d["reportable"]), d["dsec_label_offset"], ", ".join(d["cells"]) or "none"))
    L.append("- " + d["reason"])
    L.append("- rule: " + str(d["rule"]))
    info = doc["cells"]["info"]
    if info:
        L += ["", "## Cells used", ""]
        L.append("| cell | present | dataset | host | mode | interval ms | stride | recordings | failed |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for c in sorted(info):
            i = info[c]
            L.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                c, _yn(i["present"]), i["dataset"], i["host"], i["mode"], i["interval_ms"], i["stride"],
                i["n_recordings"], i["n_failed_recordings"]))
    preds = doc.get("predictions") or {}
    if preds:
        L += ["", "## Archived predictions (not gating)", ""]
        for key in sorted(preds):
            p = preds[key]
            if "items" not in p:
                obs = p.get("observed") or {}
                L.append("- {}: predicted '{}'; holds: {}".format(key, p.get("predicted"), _yn(obs.get("holds"))))
                continue
            for sub in sorted(p["items"]):
                it = p["items"][sub]
                if "observed_ms" in it:
                    L.append("- {} {}: predicted {}, observed {} ms [{}, {}] ({})".format(
                        key, sub, it["predicted"], _f(it["observed_ms"], 1), _f(it["lo"], 1), _f(it["hi"], 1),
                        it["status"]))
                elif "observed_lead_ms" in it:
                    L.append("- {} {}: predicted {}, observed lead (detection boxes) {} ms [{}, {}] ({}); readout "
                             "lead (version-1 reference) {} ms".format(
                                 key, sub, it["predicted"], _f(it["observed_lead_ms"], 1), _f(it["lead_lo"], 1),
                                 _f(it["lead_hi"], 1), it["status"], _f(it.get("readout_lead_ms"), 1)))
                else:
                    obs = it.get("observed") or {}
                    L.append("- {} {}: predicted '{}'{}".format(
                        key, sub, it["predicted"], "; holds: {}".format(_yn(obs.get("holds"))) if obs else ""))
    L += ["", "## Reasons", ""]
    for r in doc["reasons"]:
        L.append(("    - " + r.strip()) if r.startswith("  ") else ("- " + r))
    L.append("")
    return "\n".join(L)
