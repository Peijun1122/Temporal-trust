"""Freeze the xcal pilot criteria, configs and code hashes into a new registration folder (xcal contract section 8, WP-G).

Run (from the code root, base python; before any pilot training, probe or analysis run; x11.sh STAGE=xfreeze):
  python xscripts/xfreeze.py [--out-root $P11_ROOT/explore/registration] [--supersede "reason"]
Builds <out-root>/xcal_<YYYYmmdd_HHMMSS>/ with xcal.freeze.build(<code root>, out_root, supersede_reason): byte copies
of config/xcal_criteria.yaml, config/explore.yaml and config/training_explore.yaml, CODE_SHA256, FROZEN.json and
SHA256SUMS (written last), then checks the new folder with xcal.freeze.verify. Prints, on fixed lines:
  [xfreeze] registration <dir>
  [xfreeze] SHA256SUMS sha256 <hex>
  [xfreeze] stamp command: bash xscripts/xstamp.sh <dir>
With --supersede it also prints the superseded folder name recorded in FROZEN.json.
Refuses with '[xfreeze] [!] ...' and exit 1 when a registration folder exists already and --supersede is not given
(or its reason is empty), when a frozen file is missing (config/training_explore.yaml is written by WP-D), when a frozen
config does not parse as a YAML mapping, when a frozen .sh/.yaml file has CR line endings, or when the guard refuses a
write. Exit 2 when the new folder does not verify (should not happen). Writes only through p11.guard, never over an
existing file.
"""
import argparse
import importlib.util
import json
import os
import sys

CODE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, CODE)
from p11 import guard  # noqa: E402

TAG = "[xfreeze]"


def say(msg):
    print("{} {}".format(TAG, msg), flush=True)


def _load_freeze():
    """xcal.freeze as a package import; by file path when the package import fails."""
    try:
        from xcal import freeze
        return freeze
    except ImportError as e:
        print("{} [!] package import of xcal failed ({}); loading freeze.py by path".format(TAG, e), flush=True)
    spec = importlib.util.spec_from_file_location("xcal_freeze", os.path.join(CODE, "xcal", "freeze.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-root", default=os.path.join(guard.P11_ROOT, "explore", "registration"),
                    help="parent of the registration folders (default: $P11_ROOT/explore/registration)")
    ap.add_argument("--supersede", default=None,
                    help="reason for a new freeze when a registration exists already (recorded in FROZEN.json)")
    a = ap.parse_args(argv)
    freeze = _load_freeze()
    try:
        reg = freeze.build(CODE, a.out_root, supersede_reason=a.supersede)
    except (freeze.FreezeError, guard.GuardError) as e:
        print("{} [!] {}".format(TAG, e), flush=True)
        return 1
    ok, problems = freeze.verify(reg, CODE)
    say("froze {} code files and {} configs from {}".format(len(freeze.frozen_code(CODE)), len(freeze.FROZEN_CONFIG),
                                                            CODE))
    if a.supersede is not None:
        try:
            with open(os.path.join(reg, freeze.FROZEN_JSON), "rb") as f:
                meta = json.loads(f.read().decode("utf-8"))
        except (OSError, ValueError):
            meta = {}
        say("supersedes {} (reason recorded in FROZEN.json: {})".format(meta.get("supersedes"), meta.get("reason")))
    say("registration {}".format(reg))
    say("SHA256SUMS sha256 {}".format(freeze.sha256_file(os.path.join(reg, freeze.SUMS))))
    if not ok:
        for p in problems:
            print("{} [!]   {}".format(TAG, p), flush=True)
        print("{} [!] the new registration does not verify ({} problems)".format(TAG, len(problems)), flush=True)
        return 2
    say("verify: ok")
    say("stamp command: bash xscripts/xstamp.sh {}".format(reg))
    say("(run it from {}; only the SHA-256 of SHA256SUMS leaves the server)".format(CODE))
    return 0


if __name__ == "__main__":
    sys.exit(main())
