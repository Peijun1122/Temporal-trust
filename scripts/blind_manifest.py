"""SHA-256 manifests for the OSF addenda (contract section 8; preregistration sections 4 and 10).

python scripts/blind_manifest.py --what dagr   --out $P11_ROOT/registration [--ckpt FILE]
python scripts/blind_manifest.py --what phase2 --out $P11_ROOT/registration
python scripts/blind_manifest.py --verify $P11_ROOT/registration/blind_manifest_dagr_dsec.json

--what dagr writes blind_manifest_dagr_dsec.json: the manifest of p11/, scripts/, hosts/dagr/ and the two
configuration files (p11.manifest) plus the size and SHA-256 of the DAGr checkpoint (--ckpt, default
$P11_ROOT/weights/dagr/dagr_s_50.pth), the "DAGr hash addendum" posted before the blind probe. --what phase2 writes
phase2_hashes.json (p11/gateb.py, p11/motion.py, p11/crossfit.py), posted before the first phase-2 probe. Files go
through p11.guard and are never overwritten. The digest printed last is the line for the OSF addendum.
--verify FILE recomputes a manifest on this code tree and exits 0 when it matches, 2 when it does not.
"""
import argparse
import json
import os
import sys
import time

CODE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, CODE)
from p11 import guard, manifest  # noqa: E402

NAMES = {"dagr": "blind_manifest_dagr_dsec.json", "phase2": "phase2_hashes.json"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--what", choices=sorted(NAMES))
    ap.add_argument("--out", default=os.path.join(guard.P11_ROOT, "registration"))
    ap.add_argument("--ckpt", default=os.path.join(guard.P11_ROOT, "weights", "dagr", "dagr_s_50.pth"))
    ap.add_argument("--verify", default="", help="verify this manifest file against the code tree (no write)")
    ap.add_argument("--code", default=CODE, help="code root (default: this tree)")
    a = ap.parse_args(argv)
    code = os.path.abspath(a.code)
    if a.verify:
        with open(a.verify, encoding="utf-8") as f:
            m = json.load(f)
        v = manifest.verify(m, code)
        print("[manifest] {} ({}): {}".format(a.verify, v["what"], "matches the code" if v["ok"] else "MISMATCH"))
        for key in ("differs", "missing", "extra"):
            if v[key]:
                print("[manifest]   {}: {}".format(key, v[key]))
        if not v["digest_ok"]:
            print("[manifest]   the manifest's own digest does not match its file list")
        return 0 if v["ok"] else 2
    if not a.what:
        print("[manifest] [!] give --what dagr|phase2 or --verify FILE")
        return 1
    try:
        m = manifest.build(code, a.what)
    except FileNotFoundError as e:
        print("[manifest] [!] {}".format(e))
        return 1
    m["code_root"] = code
    if a.what == "dagr":
        if not os.path.isfile(a.ckpt):
            print("[manifest] [!] no DAGr checkpoint at {}: the addendum records its size and SHA-256".format(a.ckpt))
            return 1
        m["checkpoint"] = {"path": os.path.realpath(a.ckpt), "bytes": os.path.getsize(a.ckpt),
                           "sha256": manifest.sha256_file(a.ckpt)}
    path = os.path.join(a.out, NAMES[a.what])
    try:
        guard.makedirs(a.out)
        guard.atomic_write_text(path, json.dumps(m, indent=1))
    except guard.GuardError as e:
        print("[manifest] [!] {} (a manifest is never overwritten)".format(e))
        return 1
    print("[manifest] wrote {} ({} files, {})".format(path, m["n_files"], time.strftime("%Y-%m-%d %H:%M:%S")))
    if "checkpoint" in m:
        print("[manifest] checkpoint {}: {} bytes, SHA-256 {}".format(m["checkpoint"]["path"], m["checkpoint"]["bytes"],
                                                                     m["checkpoint"]["sha256"]))
    print("[manifest] OSF addendum: {} manifest SHA-256 {}".format(a.what, m["sha256"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
