"""Verdict of the confirmatory round (criteria confirm_v3; xcal/confirm.py) from one xcal and one xbase result.

Run (from the code root, base python; the v8 queue calls it after xcal TAG=v8 and xbase):
  python xscripts/xconfirm_run.py --xcal DIR|xcal.json --xbase DIR|xbase.json [--criteria config/xcal_criteria.yaml]
         [--out DIR]
Both inputs must carry a verified registration with the same SHA256SUMS hash (they ran on one frozen tree), unless
P11_LOCAL_TEST=1 and --allow-unverified (local tests). --out default $P11_ROOT/explore/results/xconfirm_<time>; an
existing non-empty folder is refused. Writes confirm.json (schema xconfirm.v1; nan as null) and confirm.md once
through p11.guard. Status lines '[xconfirm]'; refusals '[xconfirm] [!] ...', exit 1.
"""
import argparse
import datetime
import hashlib
import json
import math
import os
import sys
import time

import yaml

CODE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, CODE)
from p11 import guard  # noqa: E402
from xcal import confirm as C  # noqa: E402

TAG = "[xconfirm]"


def say(msg):
    print("{} {}".format(TAG, msg), flush=True)


def refuse(msg):
    print("{} [!] {}".format(TAG, msg), flush=True)
    return 1


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _doc(path, name):
    p = os.path.join(path, name) if os.path.isdir(path) else path
    with open(p, encoding="utf-8") as f:
        return json.load(f), os.path.abspath(p)


def _clean(o):
    if isinstance(o, dict):
        return dict((str(k), _clean(v)) for k, v in o.items())
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    return o


def to_markdown(doc):
    L = ["# Confirmatory round (criteria confirm_v3)", "",
         "Created {}; xcal `{}`; xbase `{}`; registration `{}`.".format(doc["created"], doc["xcal"], doc["xbase"],
                                                                      doc["registration"]), "",
         "Verdict: **{}** ({})".format(doc["verdict"], doc.get("rule")), "", "| endpoint | status |", "|---|---|"]
    for k, v in doc["status"].items():
        L.append("| {}{} | {} |".format(k, " (secondary)" if k in C.SECONDARY else "", v))
    for k in list(C.CORE) + list(C.SECONDARY) + ["E5_reported"]:
        L += ["", "## {}".format(k), ""]
        for r in doc["endpoints"].get(k) or []:
            L.append("- {}".format(r.get("reason")))
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--xcal", required=True)
    ap.add_argument("--xbase", required=True)
    ap.add_argument("--criteria", default=os.path.join(CODE, "config", "xcal_criteria.yaml"))
    ap.add_argument("--out", default="")
    ap.add_argument("--allow-unverified", action="store_true")
    a = ap.parse_args(argv)
    if a.allow_unverified and os.environ.get("P11_LOCAL_TEST") != "1":
        return refuse("--allow-unverified is allowed only with P11_LOCAL_TEST=1")
    try:
        xc, xc_path = _doc(a.xcal, "xcal.json")
        xb, xb_path = _doc(a.xbase, "xbase.json")
        with open(a.criteria, encoding="utf-8") as f:
            crit = yaml.safe_load(f)
    except (OSError, ValueError, yaml.YAMLError) as e:
        return refuse("cannot read the inputs: {}".format(e))
    regs = [((d.get("registration") or {}).get("verified"), (d.get("registration") or {}).get("sha256sums_sha256"))
            for d in (xc, xb)]
    if not a.allow_unverified and not (regs[0][0] and regs[1][0] and regs[0][1] == regs[1][1]):
        return refuse("xcal and xbase must both run on one verified registration (got {})".format(regs))
    try:
        res = C.evaluate(xc, xb, crit)
    except (KeyError, TypeError, ValueError) as e:
        return refuse("confirm_v3 cannot be evaluated: {!r}".format(e))
    out = a.out or os.path.join(guard.P11_ROOT, "explore", "results", "xconfirm_" + time.strftime("%Y%m%d_%H%M%S"))
    if os.path.exists(out) and (not os.path.isdir(out) or os.listdir(out)):
        return refuse("{} exists and is not an empty folder".format(out))
    try:
        out = guard.makedirs(out)
    except guard.GuardError as e:
        return refuse(str(e))
    doc = _clean(dict(res, created=datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
                      xcal=xc_path, xbase=xb_path, registration=(xc.get("registration") or {}).get("dir"),
                      criteria=os.path.abspath(a.criteria), criteria_sha256=sha256_file(a.criteria)))
    try:
        guard.atomic_write_text(os.path.join(out, "confirm.json"), json.dumps(doc, indent=1, allow_nan=False) + "\n")
        guard.atomic_write_text(os.path.join(out, "confirm.md"), to_markdown(doc))
    except guard.GuardError as e:
        return refuse(str(e))
    say("verdict {}; {}".format(doc["verdict"], ", ".join("{} {}".format(k, v) for k, v in doc["status"].items())))
    say("wrote {}: confirm.json, confirm.md".format(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
