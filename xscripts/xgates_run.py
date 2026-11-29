"""Evaluate the frozen gates G1-G3 of the xcal pilot and write GATES.json and GATES.md (xcal contract section 7, WP-G).

Run (from the code root, base python; x11.sh STAGE=xgates runs it in the foreground):
  python xscripts/xgates_run.py [--xcal DIR_or_xcal.json] [--xaudit DIR_or_xaudit.json]
         [--criteria config/xcal_criteria.yaml] [--registration DIR] [--out DIR]
Defaults: --xcal / --xaudit = the newest $P11_ROOT/explore/results/xcal_* / xaudit_* folder that holds xcal.json /
xaudit.json (newest by the trailing YYYYmmdd_HHMMSS stamp of the folder name, then name; without any xaudit result
DSEC reportability is null); --criteria = <code>/config/xcal_criteria.yaml (a relative path is tried against the
current folder, then the code root); --registration = the newest $P11_ROOT/explore/registration/xcal_*;
--out = $P11_ROOT/explore/results/xgates_<YYYYmmdd_HHMMSS>.
Refuses with '[xgates] [!] ...' and exit 1 when: there is no registration folder; xcal.freeze.verify(registration,
code root) fails (frozen code or configs changed, files added, folder inconsistent with SHA256SUMS); the --criteria
file differs from the frozen copy <registration>/xcal_criteria.yaml byte for byte; the criteria lack a key that
xcal/gates.py reads or are not schema xcal.criteria.v2 (gates.check_criteria); xcal.json is missing or not schema
xcal.v2 (gates.XCAL_SCHEMA; contract version 3); an explicit --xaudit is missing or not schema xaudit.v1; --out
exists and is not an empty folder. The version-1 verdict comes from the frozen version-1 code tree, not from here.
Writes GATES.json (xcal.gates.evaluate output plus inputs, hashes and integrity flags; nan and inf as null) and GATES.md
(English) once, through p11.guard, never over an existing file. Warnings ('[!]', no refusal): the registration has no
RFC 3161 token yet; xcal.json was computed with other criteria bytes or under another registration than the verified
one. Exit 0 whatever the verdict; the verdict line reads '[xgates] VERDICT <GO|PARTIAL|NO_GO|INCONCLUSIVE> (...)'.
"""
import argparse
import datetime
import importlib.util
import json
import os
import re
import sys
import time

CODE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, CODE)
from p11 import guard  # noqa: E402

TAG = "[xgates]"
STAMP_RE = re.compile(r"(\d{8}_\d{6})$")


def say(msg):
    print("{} {}".format(TAG, msg), flush=True)


def refuse(msg):
    print("{} [!] {}".format(TAG, msg), flush=True)
    return 1


def _load_xcal_modules():
    """xcal.freeze and xcal.gates as a package import; by file path when the package import fails."""
    try:
        from xcal import freeze, gates
        return freeze, gates
    except ImportError as e:
        print("{} [!] package import of xcal failed ({}); loading gates.py and freeze.py by path".format(TAG, e),
              flush=True)
    mods = []
    for name in ("freeze", "gates"):
        spec = importlib.util.spec_from_file_location("xcal_" + name, os.path.join(CODE, "xcal", name + ".py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mods.append(mod)
    return mods[0], mods[1]


def newest_result(results_root, kind, fname):
    """Path of <results_root>/<kind>_*/<fname> in the newest such folder (trailing stamp, then name), or None."""
    if not os.path.isdir(results_root):
        return None
    best = None
    for name in sorted(os.listdir(results_root)):
        if not name.startswith(kind + "_"):
            continue
        f = os.path.join(results_root, name, fname)
        if not os.path.isfile(f):
            continue
        m = STAMP_RE.search(name)
        key = (m.group(1) if m else "", name)
        if best is None or key > best[0]:
            best = (key, f)
    return os.path.abspath(best[1]) if best else None


def resolve_input(arg, fname):
    """DIR or file argument -> absolute path of the file, or None when it does not exist."""
    p = os.path.abspath(arg)
    if os.path.isdir(p):
        p = os.path.join(p, fname)
    return p if os.path.isfile(p) else None


def resolve_criteria(arg):
    if arg is None:
        return os.path.join(CODE, "config", "xcal_criteria.yaml")
    if os.path.isabs(arg) or os.path.exists(arg):
        return os.path.abspath(arg)
    return os.path.join(CODE, arg)


def read_bytes(path):
    with open(path, "rb") as f:
        return f.read()


def load_json(path):
    return json.loads(read_bytes(path).decode("utf-8"))


def parse_args(argv):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--xcal", default=None, help="xcal result folder or xcal.json (default: newest xcal_* folder)")
    ap.add_argument("--xaudit", default=None,
                    help="xaudit result folder or xaudit.json (default: newest xaudit_* folder, or none)")
    ap.add_argument("--criteria", default=None, help="criteria file (default: <code>/config/xcal_criteria.yaml)")
    ap.add_argument("--registration", default=None,
                    help="registration folder (default: newest $P11_ROOT/explore/registration/xcal_*)")
    ap.add_argument("--out", default=None, help="output folder (default: $P11_ROOT/explore/results/xgates_<stamp>)")
    return ap.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    freeze, gates = _load_xcal_modules()
    import yaml

    # registration: verified folder and the frozen criteria, byte for byte
    reg_root = os.path.join(guard.P11_ROOT, "explore", "registration")
    reg = os.path.abspath(a.registration) if a.registration else freeze.newest(reg_root)
    if reg is None:
        return refuse("no registration folder below {}: freeze first (python xscripts/xfreeze.py, then "
                      "bash xscripts/xstamp.sh <dir>)".format(reg_root))
    if not os.path.isdir(reg):
        return refuse("registration folder {} not found".format(reg))
    ok, problems = freeze.verify(reg, CODE)
    if not ok:
        for p in problems:
            print("{} [!]   {}".format(TAG, p), flush=True)
        return refuse("registration {} does not verify against {} ({} problems): the frozen code or configs changed; "
                      "restore them or freeze again with --supersede".format(reg, CODE, len(problems)))
    crit_path = resolve_criteria(a.criteria)
    if not os.path.isfile(crit_path):
        return refuse("criteria file {} not found".format(crit_path))
    frozen_crit = os.path.join(reg, freeze.copy_name("config/xcal_criteria.yaml"))
    if not os.path.isfile(frozen_crit):
        return refuse("registration {} has no frozen criteria copy".format(reg))
    crit_bytes = read_bytes(crit_path)
    if crit_bytes != read_bytes(frozen_crit):
        return refuse("criteria file {} differs from the frozen copy {}: gates are evaluated only with the frozen "
                      "criteria".format(crit_path, frozen_crit))
    try:
        criteria = yaml.safe_load(crit_bytes.decode("utf-8"))
    except Exception as e:  # yaml.YAMLError, UnicodeDecodeError
        return refuse("criteria file {} does not parse: {}".format(crit_path, e))
    missing = gates.check_criteria(criteria) if isinstance(criteria, dict) else ["(not a mapping)"]
    if missing:
        return refuse("criteria file {} fails the check of xcal/gates.py (keys it reads, schema {}): {}".format(
            crit_path, gates.CRITERIA_SCHEMA, ", ".join(missing)))

    # inputs
    results_root = os.path.join(guard.P11_ROOT, "explore", "results")
    if a.xcal:
        xcal_path = resolve_input(a.xcal, "xcal.json")
        if xcal_path is None:
            return refuse("no xcal.json at {}".format(a.xcal))
    else:
        xcal_path = newest_result(results_root, "xcal", "xcal.json")
        if xcal_path is None:
            return refuse("no xcal result below {} (run STAGE=xcal first)".format(results_root))
    try:
        xcal_doc = load_json(xcal_path)
    except (ValueError, UnicodeDecodeError) as e:
        return refuse("{} does not parse: {}".format(xcal_path, e))
    if not isinstance(xcal_doc, dict) or xcal_doc.get("schema") != gates.XCAL_SCHEMA:
        return refuse("{} is not an {} document (schema {!r})".format(
            xcal_path, gates.XCAL_SCHEMA, xcal_doc.get("schema") if isinstance(xcal_doc, dict) else None))
    xaudit_doc = None
    if a.xaudit:
        xaudit_path = resolve_input(a.xaudit, "xaudit.json")
        if xaudit_path is None:
            return refuse("no xaudit.json at {}".format(a.xaudit))
    else:
        xaudit_path = newest_result(results_root, "xaudit", "xaudit.json")
    if xaudit_path is not None:
        try:
            xaudit_doc = load_json(xaudit_path)
        except (ValueError, UnicodeDecodeError) as e:
            return refuse("{} does not parse: {}".format(xaudit_path, e))
        if not isinstance(xaudit_doc, dict) or xaudit_doc.get("schema") != "xaudit.v1":
            return refuse("{} is not an xaudit.v1 document".format(xaudit_path))

    out = os.path.abspath(a.out) if a.out else os.path.join(results_root, "xgates_" + time.strftime("%Y%m%d_%H%M%S"))
    if os.path.exists(out) and (not os.path.isdir(out) or os.listdir(out)):
        return refuse("{} exists and is not an empty folder: choose another --out (GATES.json is never "
                      "overwritten)".format(out))

    # evaluate
    try:
        doc = gates.evaluate(xcal_doc, xaudit_doc, criteria)
    except ValueError as e:
        return refuse("gate evaluation failed: {}".format(e))
    sums_sha = freeze.sha256_file(os.path.join(reg, freeze.SUMS))
    crit_sha = freeze.sha256_file(crit_path)
    stamp = freeze.stamp_status(reg)
    xreg = xcal_doc.get("registration") if isinstance(xcal_doc.get("registration"), dict) else {}
    x_crit = xcal_doc.get("criteria_sha256")
    integ = {"xcal_criteria_match": (x_crit == crit_sha) if x_crit else None,
             "xcal_registration_match": (xreg.get("sha256sums_sha256") == sums_sha)
             if xreg.get("sha256sums_sha256") else None,
             "xcal_registration_verified": xreg.get("verified") if "verified" in xreg else None,
             "warnings": []}
    if stamp != "ok":
        integ["warnings"].append("registration {} has no RFC 3161 token yet (SHA256SUMS.tsr): run bash "
                                 "xscripts/xstamp.sh {}".format(os.path.basename(reg), reg))
    if integ["xcal_criteria_match"] is not True:
        integ["warnings"].append("xcal.json criteria_sha256 {} is not the frozen criteria sha256 {}".format(
            x_crit, crit_sha))
    if integ["xcal_registration_match"] is not True:
        integ["warnings"].append("xcal.json was not computed under this registration (its SHA256SUMS sha256: "
                                 "{})".format(xreg.get("sha256sums_sha256")))
    if integ["xcal_registration_verified"] is not True:
        integ["warnings"].append("xcal.json records registration verified = {}".format(
            integ["xcal_registration_verified"]))
    doc["inputs"] = {
        "created": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "code_root": CODE,
        "xcal": xcal_path, "xcal_sha256": freeze.sha256_file(xcal_path), "xcal_created": xcal_doc.get("created"),
        "xaudit": xaudit_path, "xaudit_sha256": freeze.sha256_file(xaudit_path) if xaudit_path else None,
        "criteria": crit_path, "criteria_sha256": crit_sha,
        "registration": {"dir": reg, "sha256sums_sha256": sums_sha, "verified": True, "problems": [],
                         "timestamp": stamp},
        "xcal_registration": xreg or None,
    }
    doc["integrity"] = integ

    # write once
    try:
        guard.makedirs(out)
        guard.atomic_write_text(os.path.join(out, "GATES.json"),
                                json.dumps(gates.jsonable(doc), indent=1, allow_nan=False) + "\n")
        guard.atomic_write_text(os.path.join(out, "GATES.md"), gates.render_md(doc))
    except guard.GuardError as e:
        return refuse(str(e))
    for w in integ["warnings"]:
        say("[!] " + w)
    gs = doc["gate_status"]
    say("registration {} verified (SHA256SUMS sha256 {}, token {})".format(reg, sums_sha, stamp))
    say("xcal {}; xaudit {}".format(xcal_path, xaudit_path or "none (DSEC reportable null)"))
    say("VERDICT {} (G1 {}, G2 {}, G3 {}; NO_GO trust {}, correction {}; DSEC reportable {}; integrity warnings "
        "{})".format(doc["verdict"], gs["G1"], gs["G2"], gs["G3"], doc["no_go"]["trust"]["triggered"],
                     doc["no_go"]["correction"]["triggered"], doc["dsec"]["reportable"], len(integ["warnings"])))
    say("wrote {}: GATES.json, GATES.md".format(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
