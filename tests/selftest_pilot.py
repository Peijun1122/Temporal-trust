"""Self-test of the pilot projection on synthetic shards (tests.synth).

pilot_check.py: the projection equals the jackknife SE of log kappa (p11.ep_gateu.kappa_cell) times
sqrt(n_pilot / n_total); level_cap is 2 above the limit and none below it; the exit code is 0 in both cases; no
kappa estimate is written.

Run: P11_LOCAL_TEST=1 python tests/selftest_pilot.py <tmpdir>   (numpy and yaml only; no detector, no torch)
"""
import json
import math
import os
import subprocess
import sys

import numpy as np
import yaml

CODE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, CODE)
from p11 import analysis as A, ep_gateu, schema  # noqa: E402
from tests import synth  # noqa: E402

FAILS = []
MAIN = ("sync", "lag", "shift", "shift_rand")


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  ({info})" if info else ""))
    if not cond:
        FAILS.append(name)


def run(script, args):
    env = dict(os.environ, P11_LOCAL_TEST="1")
    r = subprocess.run([sys.executable, os.path.join(CODE, "scripts", script)] + args, cwd=CODE, env=env,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return r.returncode, r.stdout.decode("utf-8", "replace")


def keys_of(obj):
    out = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.add(str(k))
            out |= keys_of(v)
    elif isinstance(obj, list):
        for v in obj:
            out |= keys_of(v)
    return out


def main(tmp):
    os.makedirs(tmp, exist_ok=True)
    dumps = os.path.join(tmp, "dumps")
    cfg_path = os.path.join(CODE, "config", "analysis.yaml")
    with open(cfg_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    reg = cfg["registration"]

    # ---------------------------------------------------------------- pilot
    sh = synth.synth_cell("era_pku_s0", 6, 21, arms=MAIN, lam=0.4, noise_px=0.6, jitter_px=0.3)
    synth.write_shards(sh, dumps, "era_pku_s0")
    pilot = [synth.rec_name(i) for i in range(4)]
    tab = A.concat([A.measure(schema.load_shard(os.path.join(dumps, "era_pku_s0", r + ".npz"))) for r in pilot])
    se = ep_gateu.kappa_cell(tab, reg, ds="pku")["log_se"]
    out_lo, out_hi = os.path.join(tmp, "pilot_lo"), os.path.join(tmp, "pilot_hi")
    common = ["--dumps", dumps, "--cell", "era_pku_s0", "--recs", ",".join(pilot), "--n-total", "10"]
    c1, t1 = run("pilot_check.py", common + ["--se-max", "1e-6", "--out", out_lo])
    c2, t2 = run("pilot_check.py", common + ["--se-max", "100", "--out", out_hi])
    p1 = json.load(open(os.path.join(out_lo, "pilot.json"), encoding="utf-8")) if c1 == 0 else {}
    p2 = json.load(open(os.path.join(out_hi, "pilot.json"), encoding="utf-8")) if c2 == 0 else {}
    check("pilot: exit code 0 above and below the limit (no stop)", c1 == 0 and c2 == 0, (t1 + t2)[-300:])
    check("pilot: the jackknife SE of log kappa is that of ep_gateu.kappa_cell on the pilot recordings",
          math.isfinite(se) and abs((p1.get("se_log_kappa_pilot") or 0) - se) < 1e-12, "{} vs {}".format(
              p1.get("se_log_kappa_pilot"), se))
    check("pilot: projection = SE x sqrt(4 / 10)",
          abs((p1.get("se_log_kappa_projected") or 0) - se * math.sqrt(0.4)) < 1e-12)
    check("pilot: level_cap 2 above the limit, none below it", p1.get("level_cap") == 2 and p2.get("level_cap") is None)
    check("pilot: PROJECTION line printed and no kappa estimate written",
          "PROJECTION" in t1 and not ({"kappa", "kappa_corrected", "est", "log_est", "lo", "hi", "per_k"} &
                                      keys_of(p1)), sorted(keys_of(p1)))
    c3, t3 = run("pilot_check.py", ["--dumps", dumps, "--cell", "era_pku_s0", "--recs", "nothing", "--n-total", "10",
                                    "--out", os.path.join(tmp, "pilot_none")])
    check("pilot: no pilot shard is an input error (exit 1)", c3 == 1 and "no shard" in t3)

    print("SELFTEST pilot", "FAILED: " + ", ".join(FAILS) if FAILS else "ALL PASSED")
    return 1 if FAILS else 0


if __name__ == "__main__":
    os.environ.setdefault("P11_LOCAL_TEST", "1")
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "."))
