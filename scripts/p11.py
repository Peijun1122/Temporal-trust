"""Runner library of the stages, imported by xscripts/x11.py as the module p11_runner.

It reads the paths of config/cells.yaml, resolves the checkpoint of a probe cell, builds the probe job of a DAGr cell
(hosts/dagr/run_dagr.sh), runs GPU jobs with one log per job and runs the analysis scripts in the foreground. It
writes nothing itself: probes and analyses write through p11.guard.
"""
import os
import subprocess
import sys
import time

import yaml

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

CONFIG_DIR = os.environ.get("P11_CONFIG_DIR") or os.path.join(CODE, "config")
with open(os.path.join(CONFIG_DIR, "cells.yaml"), encoding="utf-8") as _f:
    CFG = yaml.safe_load(_f)
P11_ROOT = os.environ.setdefault("P11_ROOT", CFG["paths"]["p11_root"])
# the probe jobs inherit ERA_ROOT: hosts/dagr/probe_dagr.py reads it for the split file of a count-only run
os.environ.setdefault("ERA_ROOT", CFG["paths"]["era_root"])
BASE_PY = os.environ.get("BASE_PYTHON", CFG["paths"]["base_python"])
DAGR_PY = os.path.join(P11_ROOT, "envs", "dagr", "bin", "python")
PROBE_WRAPPER = os.path.join(CODE, "hosts", "dagr", "run_dagr.sh")

from p11 import guard  # noqa: E402  (guard reads P11_ROOT, set above)


def stamp():
    return time.strftime("%Y%m%d_%H%M%S")


def say(msg):
    print(f"[p11 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def refuse(msg):
    say("[!] " + msg)
    sys.exit(1)


def run_cmd(cmd, env=None):
    """Run a script in the foreground (the self-test replaces this function)."""
    say("$ " + " ".join(str(x) for x in cmd))
    return subprocess.call([str(x) for x in cmd], env=dict(os.environ, P11_ROOT=P11_ROOT, **(env or {})))


# ----------------------------------------------------------------------------------------------- configuration
def under_root(rel):
    """A path of the configuration: absolute as given, else relative to P11_ROOT."""
    return rel if os.path.isabs(str(rel)) else os.path.join(P11_ROOT, str(rel))


def cell_cfg(cell):
    return CFG["cells"][cell]


# ----------------------------------------------------------------------------------------------- cells and jobs
def resolve_ckpt(cell):
    for p in cell_cfg(cell)["ckpt"]:
        if os.path.isfile(p):
            return p
    return None


def not_ready(cell):
    """Why a DAGr cell cannot run yet, or None: its probe needs the checkpoint and the DAGr environment."""
    c = cell_cfg(cell)
    if resolve_ckpt(cell) is None:
        return f"no checkpoint among {c['ckpt']}"
    if not os.path.isfile(DAGR_PY):
        return f"no DAGr environment at {DAGR_PY} (bash hosts/dagr/setup_env.sh)"
    return None


class Job:
    def __init__(self, name, cmd, env=None):
        self.name, self.cmd, self.env = name, [str(x) for x in cmd], env or {}
        self.proc = self.log = self.slot = self.fh = None


def probe_job(cell, out_root, args, tag):
    """GPU job that runs the probe of a DAGr cell (hosts/dagr/run_dagr.sh) with the given argument list."""
    c = cell_cfg(cell)
    if c["host"] != "dagr":
        raise ValueError(f"{cell}: host {c['host']!r}; only DAGr probes start from this repository")
    ckpt = resolve_ckpt(cell)
    if ckpt is None:
        raise FileNotFoundError(f"{cell}: no checkpoint among {c['ckpt']}")
    cmd = ["bash", PROBE_WRAPPER, "--cell", cell, "--ckpt", ckpt, "--data", c["data"], "--out", out_root]
    return Job(f"{tag}_{cell}", cmd + [str(x) for x in args], env=dict(BASE_PY=BASE_PY))


def run_jobs(jobs, gpus, per_gpu=1, poll=15):
    """Run GPU jobs, at most per_gpu at a time on each GPU; return {job name: exit code}."""
    log_dir = guard.makedirs(os.path.join(P11_ROOT, "logs"))
    free = [g for g in gpus for _ in range(per_gpu)]
    queue, running, codes = list(jobs), [], {}
    if jobs and not free:
        refuse("GPU jobs without a named GPU (GPUS=...)")
    while queue or running:
        for j in list(queue):
            if not free:
                break
            queue.remove(j)
            env = dict(os.environ, **j.env, P11_ROOT=P11_ROOT, PYTHONUNBUFFERED="1")
            j.slot = free.pop(0)
            env["CUDA_VISIBLE_DEVICES"] = str(j.slot)
            env["GPUS"] = str(j.slot)  # the host wrappers take the device from GPUS
            # job_ prefix: never the name a host wrapper gives its own log (dagr_<cell>_...)
            j.log = os.path.join(log_dir, f"job_{j.name}_{stamp()}_{len(codes) + len(running)}.log")
            fh = open(guard.check_write(j.log), "w", encoding="utf-8")
            fh.write("$ " + " ".join(j.cmd) + "\n")
            fh.flush()
            j.proc = subprocess.Popen(j.cmd, env=env, stdout=fh, stderr=subprocess.STDOUT)
            j.fh = fh
            running.append(j)
            say(f"start {j.name} on GPU {j.slot} (pid {j.proc.pid}), log {j.log}")
        time.sleep(poll if running else 0)
        for j in list(running):
            if j.proc.poll() is None:
                continue
            running.remove(j)
            j.fh.close()
            codes[j.name] = j.proc.returncode
            free.append(j.slot)
            say(f"{'done' if j.proc.returncode == 0 else 'FAILED (exit %d)' % j.proc.returncode} {j.name}, log {j.log}")
    return codes


def gpu_ids(spec):
    """GPUs named by GPUS (a comma list). Required for every stage that uses a card."""
    ids = [int(g) for g in str(spec).split(",") if g.strip() != "" and g.strip() != "none"]
    if not ids:
        refuse("name the GPUs for this stage, GPUS=0 for one card")
    return ids


def stop_on_failures(codes, what):
    bad = {k: v for k, v in codes.items() if v != 0}
    if bad:
        say(f"[!] {what}: {len(bad)} job(s) failed: {bad}. Read their logs; finished shards are kept.")
        sys.exit(1)
