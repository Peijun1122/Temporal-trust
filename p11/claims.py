"""Claim table: which clause of the title, abstract and introduction is written, with which wording (preregistration
section 8, rows T1, A1-A10, I1-I14, U1-U3; contract 7.6 and 10.13).

The texts (clause and prepared fallbacks) live in config/analysis.yaml (claims); the rules live here. RULES maps a row
id to a function (results, reg) -> {"status", "key", "fill", "why", "also"}:
  status   "write" (the clause as registered), "fallback" (the prepared wording of `key`), "delete" or "stop"
  key      fallback key of the row's texts, or None
  fill     values of the placeholders [X], [k] and [n]
  also     further fallback keys whose wording applies together with the main one (a half-sentence of row I2 or the
           size half of rows A4 and I8 that fails on its own, the Methods note of row A2)
Global rules come first. PE1 is the gatekeeper: when it did not pass, every row is "stop". C1 and C2 rows (A7, I13)
need PE4 to pass and R1 rows (A8, I14) need PE4 and C1 to pass, else "delete" (testing sequence). A demoted endpoint
(status "secondary": PE3 by P0-6, PE6 by P0-7 or the blind precision rule) gives its rows the prepared fallback. A
clause stated for every detector, cell or combination (T1, A9, I11, the PE5 level and PE6) is an intersection-union
test: a missing detector cannot be named and the clause takes its fallback. There is no adjustment across endpoints.
"""

STATUSES = ("write", "fallback", "delete", "stop")
SEQUENCE = {"A7": ("PE4",), "I13": ("PE4",), "A8": ("PE4", "C1"), "I14": ("PE4", "C1")}
NOT_RAN = ("not_run", "skipped_by_sequence", None)


# --------------------------------------------------------------------------------------------- result access
def _r(results, eid):
    r = (results or {}).get(eid)
    return r if isinstance(r, dict) else None


def _ran(r):
    return r is not None and r.get("status") not in NOT_RAN


def _pass(r):
    return _ran(r) and bool(r.get("pass"))


def _part(r, part):
    if r is None or part is None:
        return r
    p = (r.get("parts") or {}).get(part)
    return p if isinstance(p, dict) else None


def _named(r, part=None):
    src = _part(r, part)
    if src is None:
        return []
    return [str(x) for x in ((src.get("naming") or {}).get("named") or [])]


def _detectors(r, part=None):
    src = _part(r, part)
    if src is None:
        return []
    return [str(x) for x in (src.get("detectors") or {})]


def _all_named(r, part=None):
    dets = _detectors(r, part)
    return _ran(r) and bool(dets) and set(dets) <= set(_named(r, part))


def _missing(r, part=None):
    src = _part(r, part)
    if src is None:
        return []
    return [str(n) for n, e in (src.get("detectors") or {}).items() if isinstance(e, dict) and e.get("status") ==
            "missing"]


def _demoted(r):
    return r is not None and r.get("status") == "secondary"


def _wording(r):
    return (r or {}).get("wording") or {}


def _value(r, keys):
    """A number for a placeholder: the first of wording[keys] that is set, else the first detector's estimate."""
    w = _wording(r)
    for k in keys:
        v = w.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return float(v)
    for e in ((r or {}).get("detectors") or {}).values():
        if isinstance(e, dict) and isinstance(e.get("est"), (int, float)):
            return float(e["est"])
    return None


def _out(status, key=None, why="", fill=None, also=None):
    return {"status": status, "key": key, "fill": dict(fill or {}), "why": why, "also": list(also or [])}


def _miss_note(*pairs):
    m = []
    for name, r in pairs:
        ms = _missing(r)
        if ms:
            m.append("{} missing {}".format(name, ms))
    return ("; " + "; ".join(m)) if m else ""


# --------------------------------------------------------------------------------------------- rows
def _t1(res, reg):
    s1, pe2, pe7 = _r(res, "S1"), _r(res, "PE2"), _r(res, "PE7")
    note = _miss_note(("S1", s1), ("PE2", pe2), ("PE7", pe7))
    if not _all_named(pe7, "a"):
        return _out("fallback", "registration_title", "PE7(a) names {} of {}{}".format(
            _named(pe7, "a"), _detectors(pe7, "a"), note))
    if not (_ran(s1) and s1.get("pass_all")):
        return _out("fallback", "bias_only", "S1 does not hold on all three cells" + note)
    if len(_named(pe2)) < 2:
        return _out("fallback", "little", "PE2 names {} (fewer than two) while S1 holds".format(_named(pe2)))
    return _out("write", why="S1 holds on all cells, PE2 names {}, PE7(a) names all".format(_named(pe2)))


def _identity_row(res, x_key=None):
    pe2, s1 = _r(res, "PE2"), _r(res, "S1")
    fill = {}
    if x_key:
        x = _value(pe2, (x_key,))
        if x is not None:
            fill["X"] = x
    named = _named(pe2)
    if _all_named(pe2):
        return _out("write", why="PE2 names every detector at k = 1", fill=fill)
    if named:
        fill["n"] = named
        return _out("fallback", "name", "PE2 names {} of {}".format(named, _detectors(pe2)), fill)
    if _ran(s1) and s1.get("pass_all"):
        return _out("fallback", "costs_little", "PE2 names no detector while S1 holds")
    return _out("delete", why="PE2 names no detector and S1 fails")


def _a1(res, reg):
    return _identity_row(res)


def _i3(res, reg):
    return _identity_row(res, "up_to_ms")


def _a2(res, reg):
    pe7, sec = _r(res, "PE7"), _r(res, "SEC_PE7")
    also = [] if (_ran(sec) and sec.get("pass_all")) else ["methods_candidates"]
    why_box = "" if not also else "; delivered-box check {}".format("failed" if _ran(sec) else "not run")
    if _named(pe7):
        return _out("write", why="PE7 (a) and (b) name {}{}".format(_named(pe7), why_box), also=also)
    if _named(pe7, "a"):
        return _out("fallback", "pulling", "(b) names no detector, (a) names {}{}".format(_named(pe7, "a"), why_box),
                    also=also)
    return _out("delete", why="PE7(a) names no detector")


def _a3(res, reg):
    return _out("write", why="PE1 passed") if _pass(_r(res, "PE1")) else _out("stop", why="gate A failed")


def _pe3_row(res, verb_key, write_verb, partial_key):
    pe3 = _r(res, "PE3")
    if not _ran(pe3):
        return _out("fallback", "drop_age", "PE3 not run", also=["drop_size"])
    if _demoted(pe3):
        return _out("fallback", "drop_age", "PE3 demoted by the precision rule (P0-6): its clauses take the fallback",
                    also=["drop_size"])
    w = _wording(pe3)
    verb = w.get(verb_key)
    size_ok = w.get("size") == "relative to object size"
    ranges = {str(d): v for d, v in (w.get("size_range") or {}).items() if v}
    size_keys = [] if size_ok else (["size_range"] if ranges else ["drop_size"])
    fill = {}
    if ranges:
        fill["n"] = "; ".join("{}: {} to {} px".format(d, (v.get("size_px") or ["?", "?"])[0],
                                                     (v.get("size_px") or ["?", "?"])[1]) for d, v in ranges.items())
    size_why = "" if size_ok else "; size rule fails ({})".format(size_keys[0])
    if verb == write_verb:
        if size_ok:
            return _out("write", why="PE3 names {} on both ratios; size rule holds".format(_named(pe3)))
        return _out("fallback", size_keys[0], "PE3 names {} on both ratios{}".format(_named(pe3), size_why), fill)
    if verb is not None:
        return _out("fallback", partial_key, "only the lambda ratio names detectors{}".format(size_why), fill,
                    also=size_keys)
    return _out("fallback", "drop_age", "neither ratio names a detector{}".format(size_why), fill, also=size_keys)


def _a4(res, reg):
    return _pe3_row(res, "verb_a4", "decides when", "sets_shift")


def _i8(res, reg):
    return _pe3_row(res, "verb", "sets this cost", "sets_pull")


def _pe6_row(res, need_level1=False):
    pe6 = _r(res, "PE6")
    if not _ran(pe6):
        return _out("fallback", "measured", "PE6 not run")
    if _demoted(pe6):
        dem = (pe6.get("secondary") or {}).get("demoted") or {}
        return _out("fallback", "measured", "PE6 secondary (coverage {}, precision {})".format(
            dem.get("coverage"), dem.get("precision")))
    key = _wording(pe6).get("key") or ("keep" if pe6.get("pass") else ("route_i" if pe6.get("pass_route_i")
                                                                         else "measured"))
    miss = _wording(pe6).get("missing") or []
    if key == "keep":
        if need_level1:
            pe5 = _r(res, "PE5")
            if not (_ran(pe5) and pe5.get("level") == 1):
                return _out("fallback", "no_therefore", "PE6 route (ii) passes; PE5 below level 1 (level {})".format(
                    (pe5 or {}).get("level")))
        return _out("write", why="PE6 route (ii) inside the margin on both cells")
    if key == "route_i":
        return _out("fallback", "route_i", "only route (i) passes on both cells")
    return _out("fallback", "measured", "neither route passes on both cells" + (
        "; missing {}".format(miss) if miss else ""))


def _a5(res, reg):
    return _pe6_row(res)


def _i10(res, reg):
    return _pe6_row(res, need_level1=True)


def _gate_b_row(res, reg):
    if _pass(_r(res, "PE4")):
        return _out("write", why="gate B (PE4) passes")
    return _out("delete", why="gate B fails: Analysis-type paper")


def _a7(res, reg):
    if _pass(_r(res, "C1")):
        return _out("write", why="C1 passes")
    return _out("delete", why="C1 fails" if _ran(_r(res, "C1")) else "C1 not run")


def _a8(res, reg):
    r1, c2 = _r(res, "R1"), _r(res, "C2")
    if _pass(r1):
        return _out("write", why="all four R1 conditions hold", fill={"X": _value(r1, ("X", "reduction_m"))})
    if _pass(c2):
        return _out("fallback", "lag_cut", "R1 fails, C2 passes",
                    fill={"X": _value(c2, ("X", "lag_cut_ms", "net_ms"))})
    return _out("delete", why="R1 and C2 fail")


def _a9(res, reg):
    pe2, pe7 = _r(res, "PE2"), _r(res, "PE7")
    n7 = _named(pe7) if _named(pe7) else _named(pe7, "a")
    n2 = _named(pe2)
    d7 = set(_detectors(pe7))
    if _all_named(pe2) and d7 and set(n7) >= d7:
        return _out("write", why="PE2 and PE7 name every detector")
    if not n2 and not n7:
        return _out("delete", why="neither PE2 nor PE7 names a detector")
    if set(n2) == set(n7):
        return _out("fallback", "name", "PE2 and PE7 name {}".format(sorted(n2)), {"n": sorted(n2)})
    return _out("fallback", "split", "PE2 names {}, PE7 names {}".format(n2, n7), {"n_pe2": n2, "n_pe7": n7})


def _a10(res, reg):
    if _pass(_r(res, "PE4")):
        return _out("write", why="PE4 passes with rho-hat")
    return _out("delete", why="row A6 applies (label displacement never passes gate B)")


def _i1(res, reg):
    pe8, pe3 = _r(res, "PE8"), _r(res, "PE3")
    if not (_ran(pe8) and _ran(pe3)):
        return _out("delete", why="PE8 or PE3 not run")
    if _demoted(pe3):
        return _out("delete", why="PE3 demoted by the precision rule (P0-6)")
    if _all_named(pe8) and _all_named(pe3):
        return _out("write", why="PE8 and PE3 name every detector")
    both = [d for d in _named(pe8) if d in set(_named(pe3))]
    if both:
        return _out("fallback", "restrict", "named by both: {}".format(both), {"n": both})
    return _out("delete", why="no detector named by both PE8 and PE3")


def _i2(res, reg):
    s2, pe8 = _r(res, "S2"), _r(res, "PE8")
    parts = (s2 or {}).get("parts") or {}
    hide = _pass(s2)
    far = _ran(s2) and bool((parts.get("S4") or {}).get("pass"))
    most = _ran(s2) and bool((parts.get("S3") or {}).get("pass"))
    u1 = _pass(pe8)
    failing = [n for n, ok in (("averages hide", hide), ("concerns only objects that move far", far),
                               ("most objects", most)) if not ok]
    if not failing and u1:
        return _out("write", why="S2, S4, S3 hold and U1 holds")
    if len(failing) == 3:
        return _out("delete", why="S2, S4 and S3 fail")
    keys = []
    if not hide:
        keys.append("drop_hide")
    if not far:
        keys.append("drop_far")
    if not most:
        keys.append("drop_most")
    if hide and not u1:
        keys.append("localization_cost")
    why = "failing: {}{}".format(failing, "; no PE8 window (row U1): 'conflict' dropped" if not u1 else "")
    return _out("fallback", keys[0], why, also=keys[1:])


def _i4(res, reg):
    pe7 = _r(res, "PE7")
    if _all_named(pe7, "a"):
        return _out("write", why="PE7(a) names every detector")
    if _named(pe7, "a"):
        return _out("fallback", "name", "PE7(a) names {}".format(_named(pe7, "a")), {"n": _named(pe7, "a")})
    return _out("delete", why="PE7(a) names no detector")


def _i5(res, reg):
    pe7 = _r(res, "PE7")
    if _named(pe7):
        return _out("write", why="PE7 (a) and (b) name {}".format(_named(pe7)))
    if _named(pe7, "a"):
        return _out("fallback", "mean_only", "(b) names no detector")
    return _out("delete", why="PE7(a) names no detector")


def _i6(res, reg):
    if _pass(_r(res, "H6")):
        return _out("write", why="H6 lower 95% limit above 0; 'without removing it' rests on PE1")
    return _out("fallback", "leaves", "H6 contrast fails")


def _i7(res, reg):
    pe1 = _r(res, "PE1")
    x = _value(pe1, ("latency_ms",))
    ga = (reg or {}).get("gate_a") or {}
    merged = ga.get("stratum") == "fast_or_small" or _wording(pe1).get("stratum") == "fast or small objects"
    if merged:
        return _out("fallback", "fast_or_small", "Phase 0 merged the fast and small strata", {"X": x})
    return _out("write", why="PE1 passed", fill={"X": x})


def _i9(res, reg):
    pe5 = _r(res, "PE5")
    if not _ran(pe5):
        return _out("fallback", "level3", "PE5 not run")
    level, X = pe5.get("level"), pe5.get("X")
    named = _named(pe5)
    if level == 1:
        return _out("write", why="PE5 level 1", fill={"X": X})
    if level == 2:
        return _out("fallback", "level2", "PE5 level 2", {"k": len(named), "X": X, "n": named})
    return _out("fallback", "level3", "PE5 level {}".format(level))


def _i11(res, reg):
    pe8 = _r(res, "PE8")
    if _all_named(pe8):
        return _out("write", why="PE8 names every value detector")
    if _named(pe8):
        return _out("fallback", "n_detectors", "PE8 names {}".format(_named(pe8)) + _miss_note(("PE8", pe8)),
                    {"n": _named(pe8)})
    return _out("delete", why="PE8 names no detector" + _miss_note(("PE8", pe8)))


def _i13(res, reg):
    c1, c2 = _r(res, "C1"), _r(res, "C2")
    if not _pass(c1):
        return _out("delete", why="C1 fails" if _ran(c1) else "C1 not run")
    if _pass(c2):
        return _out("write", why="C1 and C2 pass", fill={"X": _value(c2, ("X", "lag_cut_ms", "net_ms"))})
    return _out("fallback", "no_lag", "C2 fails")


def _i14(res, reg):
    r1 = _r(res, "R1")
    if _pass(r1):
        return _out("write", why="all four R1 conditions hold", fill={"X": _value(r1, ("X", "reduction_m"))})
    return _out("delete", why="R1 fails" if _ran(r1) else "R1 not run")


def _u1(res, reg):
    if _pass(_r(res, "PE8")):
        return _out("write", why="a PE8 window on at least one detector")
    return _out("delete", why="no PE8 window; row I2 drops 'conflict'")


def _u2(res, reg):
    s5 = _part(_r(res, "PE5"), "S5")
    if _ran(_r(res, "PE5")) and s5 is not None and s5.get("pass"):
        return _out("write", why="S5 pooled 90% interval inside the margin")
    return _out("fallback", "appearance", "S5 fails" if s5 is not None else "S5 not available")


def _u3(res, reg):
    pe1 = _r(res, "PE1")
    pers = ((pe1 or {}).get("secondary") or {}).get("persistent") or {}
    decided = [bool(v.get("passed")) for v in pers.values() if isinstance(v, dict) and "passed" in v]
    if decided and all(d == bool((pe1 or {}).get("pass")) for d in decided):
        return _out("write", why="the persistent-lag cell reaches the same PE1 decision at k = 1")
    return _out("fallback", "persistent_only", "persistent-lag decision {} differs from PE1 or is missing".format(
        decided))


RULES = {"T1": _t1, "A1": _a1, "A2": _a2, "A3": _a3, "A4": _a4, "A5": _a5, "A6": _gate_b_row, "A7": _a7, "A8": _a8,
         "A9": _a9, "A10": _a10, "I1": _i1, "I2": _i2, "I3": _i3, "I4": _i4, "I5": _i5, "I6": _i6, "I7": _i7,
         "I8": _i8, "I9": _i9, "I10": _i10, "I11": _i11, "I12": _gate_b_row, "I13": _i13, "I14": _i14, "U1": _u1,
         "U2": _u2, "U3": _u3}


# --------------------------------------------------------------------------------------------- table
def _fmt(v):
    if isinstance(v, (list, tuple)):
        return ", ".join(str(x) for x in v)
    if isinstance(v, float):
        return "{:.3g}".format(v)
    return "" if v is None else str(v)


def _fill(text, fill):
    out = str(text or "")
    for ph in ("X", "k", "n"):
        if ph in fill and fill[ph] is not None:
            out = out.replace("[{}]".format(ph), _fmt(fill[ph]))
    return out


def evaluate(claims_cfg, results, reg):
    """One row per claim of the configuration: {"id", "where", "clause", "endpoints", "status", "key", "text" (the
    wording to use, placeholders filled; empty for delete and stop), "also": [{"key", "text"}], "fill", "why"}."""
    pe1 = _r(results, "PE1")
    gate = _pass(pe1)
    rows = []
    for c in claims_cfg or []:
        rid = str(c.get("id"))
        fallbacks = c.get("fallbacks") or {}
        if not gate:
            out = _out("stop", why="gatekeeper: PE1 {}".format("did not pass" if _ran(pe1) else "not run"))
        else:
            seq = [e for e in SEQUENCE.get(rid, ()) if not _pass(_r(results, e))]
            fn = RULES.get(rid)
            if seq:
                out = _out("delete", why="sequence: {} did not pass".format(", ".join(seq)))
            elif fn is None:
                out = _out("delete", why="no rule for row {} in p11.claims".format(rid))
            else:
                out = fn(results, reg)
        status = out["status"] if out["status"] in STATUSES else "delete"
        if status == "write":
            text = c.get("clause", "")
        elif status == "fallback":
            text = fallbacks.get(out["key"], "")
            if not text:
                out["why"] += "; [!] no fallback text {!r} in the configuration".format(out["key"])
        else:
            text = ""
        also = [{"key": k, "text": _fill(fallbacks.get(k, ""), out["fill"])} for k in out.get("also") or []]
        rows.append({"id": rid, "where": c.get("where"), "clause": c.get("clause"), "endpoints": list(c.get("endpoints")
                                                                                                     or []),
                     "status": status, "key": out["key"], "text": _fill(text, out["fill"]), "also": also,
                     "fill": out["fill"], "why": out["why"]})
    return rows


def to_markdown(rows):
    lines = ["## Claim table", "", "| Row | Where | Status | Wording | Why |", "|---|---|---|---|---|"]
    for r in rows:
        words = r["text"] or ("(deleted)" if r["status"] == "delete" else "(stop)" if r["status"] == "stop" else "")
        if r.get("also"):
            words += " | also: " + "; ".join("{} ({})".format(a["text"] or a["key"], a["key"]) for a in r["also"])
        cell = lambda s: str(s).replace("|", "/").replace("\n", " ")  # noqa: E731
        lines.append("| {} | {} | {}{} | {} | {} |".format(r["id"], r.get("where") or "", r["status"],
                                                          " ({})".format(r["key"]) if r.get("key") else "",
                                                          cell(words), cell(r.get("why") or "")))
    return "\n".join(lines) + "\n"
