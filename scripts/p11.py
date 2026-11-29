"""Paper 11 runner: one entry point for every stage on the server (base environment; it only starts processes).

  python scripts/p11.py check                          paths, environments, data reads, GPUs, disk, training inputs,
                                                       DSEC-Det conversion, registration state, AUTO_SHUTDOWN
  python scripts/p11.py try      --gpus 0              before the registration: the try_sync cells of cells.yaml with
                                                       their sync-only arguments on one recording (ERA-Det DSEC also its
                                                       training-paired 50 ms frame, lag 1), then check_era / sync AP; a
                                                       cell named in --cells without a try_sync entry runs its own
                                                       arguments reduced to sync only, every 10th decision time
  python scripts/p11.py try_full --gpus 0 [--cells ..] after the registration: one recording per cell with its own
                                                       arguments, every 10th decision time; anchor_check.py on cells
                                                       with --anchors (>= 99% of the stored detections reproduced)
  python scripts/p11.py phase0   [--gpus 0]            count-only runs of every host (CPU), sync-only replicates (GPU),
                                                       event_density.py per count cell, phase0_counts.py
  python scripts/p11.py pilot    --gpus 0              fold 0 of the pilot cell, then pilot_check.py (projection only)
  python scripts/p11.py probe    --gpus 0,1 [--cells core|all|phase1..phase4|a,b] [--per-gpu 1]
  python scripts/p11.py train    --gpus 0,1 --train ENTRY [--seeds 0,1,2] [--train-args "..."]
  python scripts/p11.py accept   --gpus 0 --cells a,b  sync-only run of each cell's weights into $P11_ROOT/accept, then
                                                       acceptance.py (ACCEPTANCE.json); dagr_dsec: reference value
  python scripts/p11.py convert                        DSEC-Det labels in FRN's CSV form (dsecdet_to_frn_csv.py)
  python scripts/p11.py density  [--cells a,b]         event_density.py of count cells (default: every one with shards)
  python scripts/p11.py latency  --gpus 0              gate C timing (latency_bench.py) on one card
  python scripts/p11.py manifest --what phase2|dagr    blind_manifest.py into $P11_ROOT/registration (never overwrites)
  python scripts/p11.py analyze  [--tag main] [--cells a,b] [--B 2000]
  python scripts/p11.py simulate --intrinsics FILE     closed_loop.py on the error model of the newest analysis

Rules (contract section 8): while registration.frozen is false (config/analysis.yaml) every run whose arguments hold an
arm other than sync is refused (the try_sync block of ERA-Det DSEC cells can add lag with --ks 1); count-only and
sync-only runs are always allowed; training, try_full and the pilot need frozen: true. Phase-2 cells need
$P11_ROOT/registration/phase2_hashes.json matching the code; cells with an acceptance rule need their ACCEPTANCE.json
(pass or report only: run; fail: run only when on_fail is probe, else skip); dagr_dsec needs the verified blind
manifest. Refusals print [!] and exit 1 before any job starts. Conditional cells run only when named. Nothing here
shuts the machine down. scripts/p11.sh wraps this with nohup and a log; P11_CONFIG_DIR (default <code>/config) names
the folder of cells.yaml, analysis.yaml and training.yaml.
"""
import argparse
import glob
import json
import os
import shlex
import shutil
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
ERA_ROOT = os.environ.setdefault("ERA_ROOT", CFG["paths"]["era_root"])
BASE_PY = os.environ.get("BASE_PYTHON", CFG["paths"]["base_python"])
# FAOD and CAFR prerequisites live below P11_ROOT: the harness's packages unpacked to
# $P11_ROOT/harness (P10_ROOT for their scripts) and FAOD's PKU-DAVIS-SOD build in $P11_ROOT/FAOD_data
P10_LOCAL = os.environ.get("P10_ROOT", os.path.join(P11_ROOT, "harness"))
FAOD_PY = os.path.join(P10_LOCAL, "envs", "faod", "bin", "python")
FRN_PY = os.path.join(P10_LOCAL, "envs", "frn", "bin", "python")
DAGR_PY = os.path.join(P11_ROOT, "envs", "dagr", "bin", "python")
PKU_H5_DIRS = ("/root/autodl-tmp/PKU_SOD/_raw/PKU_raw",)  # FAOD's PKU-H5 release unpacked here (prepare_sod)
FAOD_TRAIN_GB = 90  # FAOD PKU training set (the harness's data build), brief decision
STAGES = ("check", "try", "try_full", "phase0", "pilot", "probe", "train", "accept", "convert", "density", "latency",
          "manifest", "analyze", "simulate")
TRAIN_WRAPPERS = {"era": "hosts/era/run_train_era.sh", "faod": "hosts/faod/run_train_faod.sh",
                  "cafr": "hosts/cafr/run_train_cafr.sh"}
SYNC = "sync"

from p11 import folds, guard, manifest, schema  # noqa: E402  (guard reads P11_ROOT, set above)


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


def run_capture(cmd, timeout=300):
    """(exit code, output) of a short command (the self-test replaces this function)."""
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return r.returncode, (r.stdout or "") + (r.stderr or "")


# ----------------------------------------------------------------------------------------------- configuration
def _yaml(name):
    path = os.path.join(CONFIG_DIR, name)
    if not os.path.isfile(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def analysis_cfg():
    return _yaml("analysis.yaml")


def training_cfg():
    return _yaml("training.yaml")


def registration():
    return analysis_cfg().get("registration") or {}


def registration_frozen():
    """True only when config/analysis.yaml says registration.frozen: true."""
    return registration().get("frozen") is True


def under_root(rel):
    """A path of the configuration: absolute as given, else relative to P11_ROOT."""
    return rel if os.path.isabs(str(rel)) else os.path.join(P11_ROOT, str(rel))


def cell_cfg(cell):
    return CFG["cells"][cell]


# ----------------------------------------------------------------------------------------------- arguments
def _val(args, flag):
    a = [str(x) for x in args]
    if flag in a:
        i = a.index(flag)
        return a[i + 1] if i + 1 < len(a) else None
    return None


def arms_of(args):
    """{"arms": set of arm names or None (the host default, which holds more than sync), "ks": [..] or None,
    "count_only": bool, "mode": str} from a probe argument list."""
    v = _val(args, "--arms")
    ks = _val(args, "--ks")
    return dict(arms=None if v is None else {x.strip() for x in v.split(",") if x.strip()},
                ks=None if ks is None else sorted({int(x) for x in ks.split(",") if x.strip()}),
                count_only="--count-only" in [str(x) for x in args], mode=_val(args, "--mode") or "step")


def sync_only(args, allow_lag_k1=False):
    """Arguments that produce synchronous rows only (or, with allow_lag_k1, also lag rows at --ks 1)."""
    a = arms_of(args)
    if a["count_only"]:
        return True
    if a["arms"] is None:
        return False
    if a["arms"] <= {SYNC}:
        return True
    return bool(allow_lag_k1 and a["arms"] <= {SYNC, "lag"} and a["ks"] == [1])


def check_registration(entries, stage):
    """Registration gate: entries are (cell, args); a run with an arm other than sync is refused while the
    registration is not frozen (ERA-Det DSEC cells of the try stage can add lag at --ks 1). Exits 1 before any job."""
    if registration_frozen():
        return
    bad = []
    for cell, args in entries:
        c = cell_cfg(cell)
        k1 = stage == "try" and c.get("host") == "era" and str(c.get("dataset")) == "dsec"
        if not sync_only(args, allow_lag_k1=k1):
            bad.append(cell)
    if bad:
        refuse("{}: registration.frozen is false (config/analysis.yaml); {} would run arms other than sync. Only "
               "count-only and sync-only runs are allowed before the OSF registration".format(stage, bad))


def sync_only_args(args):
    """A cell's probe arguments reduced to a sync-only run with detections: --arms sync, no anchors, no variant cap,
    no control lags, step mode."""
    a = [str(x) for x in args]
    out, i = [], 0
    while i < len(a):
        if a[i] in ("--arms", "--max-variants", "--control-ks", "--mode"):
            i += 2
            continue
        if a[i] in ("--anchors", "--count-only", "--dets"):
            i += 1
            continue
        out.append(a[i])
        i += 1
    return out + ["--arms", SYNC, "--dets"]


# ----------------------------------------------------------------------------------------------- cells and jobs
def resolve_ckpt(cell):
    for p in cell_cfg(cell)["ckpt"]:
        if os.path.isfile(p):
            return p
    return None


def tree_ready(host):
    return os.path.isfile(os.path.join(P11_ROOT, f"{host}_tree", ".p11_tree"))


CONVERT_HINT = ("cd /root/autodl-tmp/paper11/code && STAGE=convert FG=1 bash scripts/p11.sh; the converter refuses an "
                "existing folder, so move an incomplete one aside first")


def dsecdet_missing(c):
    """Why the DSEC-Det labels of a cell with labels: dsecdet are not converted, or None: dsecdet_to_frn_csv.py
    (STAGE=convert) writes <labels_root>/CONVERTED.json last, after reading every CSV back."""
    root = c.get("labels_root")
    if not root:
        return "labels: dsecdet without labels_root in cells.yaml"
    path = os.path.join(str(root), "CONVERTED.json")
    return None if os.path.isfile(path) else f"no {path}, the DSEC-Det labels are not converted ({CONVERT_HINT})"


def converted_images(path):
    """(None, [(split, images), ...] in the order train, val, test) from the 'splits' block of a CONVERTED.json, or
    (why not, None) when it is unreadable or unexpected; never raises."""
    try:
        with open(path, encoding="utf-8") as f:
            splits = json.load(f)["splits"]
        images = {s: v["images"] for s, v in splits.items()}
        if not images or any(type(n) is not int for n in images.values()):
            raise ValueError(f"images per split {images}")
    except Exception as e:  # noqa: BLE001
        return f"{path} is unreadable or unexpected ({type(e).__name__}: {e}); {CONVERT_HINT}", None
    order = ["train", "val", "test"]
    return None, sorted(images.items(), key=lambda kv: (order.index(kv[0]) if kv[0] in order else 3, kv[0]))


def not_ready(cell, count_only=False):
    """Why a cell cannot run yet, or None. Count-only runs need no weights except on ERA-Det (its probe reads the
    checkpoint's sidecar); FAOD and CAFR need their environment and tree in every mode, cells with labels: dsecdet
    their converted labels (<labels_root>/CONVERTED.json); DAGr counts on the base python, its probe needs the DAGr
    environment."""
    c = cell_cfg(cell)
    host = c["host"]
    if host in ("faod", "cafr"):
        py = FAOD_PY if host == "faod" else FRN_PY
        if not os.path.isfile(py):
            return f"no {host.upper()} environment at {py}"
        if not tree_ready(host):
            return f"the {host.upper()} tree is missing (bash hosts/{host}/setup_tree.sh)"
    if c.get("labels") == "dsecdet":
        why = dsecdet_missing(c)
        if why:
            return why
    if count_only:
        if host == "era" and resolve_ckpt(cell) is None:
            return f"no checkpoint among {c['ckpt']} (the ERA-Det probe reads it also in count-only mode)"
        return None
    if resolve_ckpt(cell) is None:
        return f"no checkpoint among {c['ckpt']}"
    if host == "dagr" and not os.path.isfile(DAGR_PY):
        return f"no DAGr environment at {DAGR_PY} (bash hosts/dagr/setup_env.sh)"
    return None


def cell_list(spec):
    """core (default), all, phase1..phase4 or a comma list; conditional cells only when named."""
    cells = CFG["cells"]
    if spec in ("", "core"):
        return [c for c, v in cells.items() if v.get("core") and not v.get("conditional")]
    if spec == "all":
        return [c for c, v in cells.items() if not v.get("conditional")]
    if spec.startswith("phase") and spec[5:].isdigit():
        return [c for c, v in cells.items() if int(v.get("phase", -1)) == int(spec[5:]) and not v.get("conditional")]
    out = [c for c in spec.split(",") if c]
    bad = [c for c in out if c not in cells]
    if bad:
        refuse(f"unknown cells {bad}; known: {list(cells)}")
    return out


class Job:
    def __init__(self, name, cmd, env=None, cwd=None, gpu=True):
        self.name, self.cmd, self.env, self.cwd, self.gpu = name, [str(x) for x in cmd], env or {}, cwd, gpu
        self.proc = self.log = self.slot = self.fh = None


def probe_job(cell, out_root, args, tag, part=None, recs=None, count_only=False):
    """Job that runs the cell's probe with the given argument list. Count-only jobs run on the CPU for every host."""
    c = cell_cfg(cell)
    host = c["host"]
    ckpt = resolve_ckpt(cell)
    if ckpt is None and not (count_only and host in ("faod", "cafr", "dagr")):
        raise FileNotFoundError(f"{cell}: no checkpoint among {c['ckpt']}")
    extra = [str(x) for x in args]
    if recs:
        extra += ["--recs", ",".join(recs)]
    if count_only and "--count-only" not in extra:
        extra.append("--count-only")
    name = f"{tag}_{cell}" + (f"_p{part[0]}" if part else "")
    gpu = not count_only
    if host == "era":
        cmd = [BASE_PY, os.path.join(CODE, "hosts", "era", "probe_era.py"), "--cell", cell, "--dataset", c["dataset"],
               "--recipe", c["recipe"], "--ckpt", ckpt, "--data", c["data"], "--out", out_root, "--gpu", "0"]
        if part:
            cmd += ["--part", f"{part[0]}/{part[1]}"]
        if count_only:
            extra += ["--workers", "0"]
        env = dict(ERA_ROOT=ERA_ROOT, TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1")
        return Job(name, cmd + extra, env=env, cwd=ERA_ROOT, gpu=gpu)
    script = os.path.join(CODE, "hosts", host, f"run_{host}.sh")
    cmd = ["bash", script, "--cell", cell]
    if host == "faod":
        cmd += ["--ckpt", ckpt or "none"]
    elif host == "cafr":
        cmd += ["--ckpt", ckpt] if ckpt else []
    else:  # dagr: --ckpt is required; count-only runs record it without reading it
        cmd += ["--ckpt", ckpt or c["ckpt"][0]]
    cmd += ["--data", c["data"], "--out", out_root]
    if host == "cafr":
        cmd += ["--dataset", "dsec" if str(c["dataset"]).startswith("dsec") else "pku"]
    env = dict(P10_ROOT=P10_LOCAL)
    if host == "dagr":
        env["BASE_PY"] = BASE_PY
    return Job(name, cmd + extra, env=env, gpu=gpu)


def run_jobs(jobs, gpus, per_gpu=1, cpu_slots=4, poll=15):
    """Run jobs, at most per_gpu at a time on each GPU and cpu_slots CPU-only jobs; return {job name: exit code}.
    CPU jobs get CUDA_VISIBLE_DEVICES="" and GPUS=none (the host wrappers then run count-only on the CPU)."""
    log_dir = guard.makedirs(os.path.join(P11_ROOT, "logs"))
    free = [g for g in gpus for _ in range(per_gpu)]
    cpu_free = cpu_slots
    queue, running, codes = list(jobs), [], {}
    if any(j.gpu for j in jobs) and not free:
        refuse("GPU jobs without a named GPU (GPUS=...)")
    while queue or running:
        for j in list(queue):
            if j.gpu and not free:
                continue
            if not j.gpu and cpu_free <= 0:
                continue
            queue.remove(j)
            env = dict(os.environ, **j.env, P11_ROOT=P11_ROOT, PYTHONUNBUFFERED="1")
            if j.gpu:
                j.slot = free.pop(0)
                env["CUDA_VISIBLE_DEVICES"] = str(j.slot)
                env["GPUS"] = str(j.slot)  # the host wrappers take the device from GPUS
            else:
                cpu_free -= 1
                env["CUDA_VISIBLE_DEVICES"] = ""
                env["GPUS"] = "none"
            # job_ prefix: never the name a host wrapper gives its own log (faod_..., <cell>_..., train_...)
            j.log = os.path.join(log_dir, f"job_{j.name}_{stamp()}_{len(codes) + len(running)}.log")
            fh = open(guard.check_write(j.log), "w", encoding="utf-8")
            fh.write("$ " + " ".join(j.cmd) + "\n")
            fh.flush()
            j.proc = subprocess.Popen(j.cmd, env=env, cwd=j.cwd, stdout=fh, stderr=subprocess.STDOUT)
            j.fh = fh
            running.append(j)
            say(f"start {j.name} on {'GPU ' + str(j.slot) if j.gpu else 'CPU'} (pid {j.proc.pid}), log {j.log}")
        time.sleep(poll if running else 0)
        for j in list(running):
            if j.proc.poll() is None:
                continue
            running.remove(j)
            j.fh.close()
            codes[j.name] = j.proc.returncode
            if j.gpu:
                free.append(j.slot)
            else:
                cpu_free += 1
            say(f"{'done' if j.proc.returncode == 0 else 'FAILED (exit %d)' % j.proc.returncode} {j.name}, log {j.log}")
    return codes


def gpu_ids(spec):
    """GPUs named by --gpus (GPUS=... in p11.sh). Required for every stage that uses a card: other jobs may share the
    machine, and a queue that takes every card would collide with its runs."""
    ids = [int(g) for g in str(spec).split(",") if g.strip() != "" and g.strip() != "none"]
    if not ids:
        refuse("name the GPUs for this stage, GPUS=0 for one card (a card that no other job uses)")
    return ids


def auto_shutdown_procs():
    """Processes whose environment has AUTO_SHUTDOWN=1 (another project's queue powers the machine off at its end)."""
    hits = []
    for d in glob.glob("/proc/[0-9]*"):
        try:
            with open(os.path.join(d, "environ"), "rb") as f:
                env = f.read().split(b"\0")
            if b"AUTO_SHUTDOWN=1" in env:
                with open(os.path.join(d, "cmdline"), "rb") as f:
                    cmd = f.read().replace(b"\0", b" ").decode(errors="replace").strip()
                hits.append((os.path.basename(d), cmd[:160]))
        except OSError:
            continue
    return hits


def warn_shutdown():
    hits = auto_shutdown_procs()
    for pid, cmd in hits:
        say(f"[!] pid {pid} runs with AUTO_SHUTDOWN=1 and will power the machine off when it ends: {cmd}")
    return hits


def _project(text):
    for key, name in (("paper11", "this project"), ("harness", "the harness"), ("ERA-Flex", "ERA-Det")):
        if key in text:
            return name
    return "other"


def gpu_usage():
    """{gpu index: dict(used_mb, util, procs=[(pid, MiB, project, command)])}. Inside a container nvidia-smi can list
    no processes; the memory in use still shows that a card is busy."""
    out = {}
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,memory.used,utilization.gpu",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30).stdout
        uuid_to_idx = {}
        for line in q.strip().splitlines():
            i, u, m, ut = [x.strip() for x in line.split(",")[:4]]
            out[int(i)] = dict(used_mb=float(m), util=float(ut), procs=[])
            uuid_to_idx[u] = int(i)
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory",
                               "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30).stdout
        for line in apps.strip().splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) < 3 or parts[0] not in uuid_to_idx:
                continue
            pid = parts[1]
            try:
                with open(f"/proc/{pid}/cmdline", "rb") as f:
                    cmd = f.read().replace(b"\0", b" ").decode(errors="replace").strip()
                cwd = os.path.realpath(f"/proc/{pid}/cwd")
            except OSError:
                cmd, cwd = "?", ""
            out[uuid_to_idx[parts[0]]]["procs"].append((pid, parts[2], _project(cmd + " " + cwd), cmd[:100]))
    except Exception:  # noqa: BLE001
        pass
    return out


def warn_busy(gpus):
    """Say which of the requested cards other work already uses (other jobs may share the machine). Not a refusal: the
    jobs run beside it, slower; pick free cards with GPUS when there are any."""
    use = gpu_usage()
    for g in gpus:
        u = use.get(g)
        if u is None:
            say(f"[!] GPU {g} is not on this machine (nvidia-smi lists {sorted(use)})")
            continue
        others = [p for p in u["procs"] if p[2] != "Paper 11"]
        if others or (u["used_mb"] > 2000 and not u["procs"]):
            who = ", ".join(f"{p[2]} pid {p[0]} {p[1]} MiB" for p in others) or "processes not visible here"
            say(f"[!] GPU {g} is already in use ({u['used_mb']:.0f} MiB, {u['util']:.0f}% busy: {who}); "
                f"Paper 11 shares it and both run slower")


def stop_on_failures(codes, what):
    bad = {k: v for k, v in codes.items() if v != 0}
    if bad:
        say(f"[!] {what}: {len(bad)} job(s) failed: {bad}. Read their logs; finished shards are kept.")
        sys.exit(1)


# ----------------------------------------------------------------------------------------------- gates of a probe
def acceptance_state(cell):
    """("run" | "skip" | "refuse", note) from the cell's acceptance rule and $P11_ROOT/accept/<cell>/ACCEPTANCE.json.
    A reference-value rule (the blind DAGr cell) is checked after its full probe, not before."""
    rule = cell_cfg(cell).get("acceptance")
    if not rule or rule.get("ref_value") is not None:
        return "run", ""
    path = os.path.join(P11_ROOT, "accept", cell, "ACCEPTANCE.json")
    if not os.path.isfile(path):
        return "refuse", f"{cell}: no {path}; run STAGE=accept CELLS={cell} first"
    with open(path, encoding="utf-8") as f:
        verdict = (json.load(f) or {}).get("verdict")
    if verdict in ("pass", "none"):
        return "run", ""
    if rule.get("on_fail") == "probe":
        return "run", f"[!] {cell} failed acceptance: probed for staleness costs only (acceptance.on_fail probe)"
    return "skip", f"[!] {cell} failed acceptance (verdict {verdict}): skipped (acceptance.on_fail {rule.get('on_fail')})"


def phase2_state(cell):
    """None when the cell is not a phase-2 cell or the phase-2 hash file exists and matches the code, else why not."""
    if int(cell_cfg(cell).get("phase", 0) or 0) != 2:
        return None
    path = under_root(registration().get("phase2_hashes") or "registration/phase2_hashes.json")
    if not os.path.isfile(path):
        return f"{cell}: no {path} (STAGE=manifest WHAT=phase2, then post the OSF addendum)"
    with open(path, encoding="utf-8") as f:
        v = manifest.verify(json.load(f), CODE)
    return None if v["ok"] else f"{cell}: {path} does not match the code (differs {v['differs']}, missing " \
                                 f"{v['missing']}, extra {v['extra']})"


def blind_state(cell):
    """None when the cell is not blind or its manifest exists and matches the code, else why not."""
    if not cell_cfg(cell).get("blind"):
        return None
    m = (((registration().get("blind") or {}).get(cell) or {}).get("manifest")
         or f"registration/blind_manifest_{cell}.json")
    path = under_root(m)
    if not os.path.isfile(path):
        return f"{cell}: no blind manifest {path} (STAGE=manifest WHAT=dagr, then post the OSF addendum)"
    with open(path, encoding="utf-8") as f:
        v = manifest.verify(json.load(f), CODE)
    return None if v["ok"] else f"{cell}: the blind manifest does not match the code (differs {v['differs']}, " \
                                 f"missing {v['missing']}, extra {v['extra']})"


def gate_cells(cells, stage, args_of=None):
    """Cells of a probe stage that can run: not-ready cells are skipped with [!]; the registration gate, missing
    phase-2 hashes, a missing acceptance verdict and an unverified blind manifest refuse the stage (exit 1); a failed
    acceptance with on_fail skip skips the cell."""
    args_of = args_of or (lambda c: cell_cfg(c)["args"])
    ready = []
    for cell in cells:
        why = not_ready(cell)
        if why:
            say(f"[!] {stage}: {cell} skipped: {why}")
            continue
        ready.append(cell)
    check_registration([(c, args_of(c)) for c in ready], stage)
    refusals, out = [], []
    for cell in ready:
        for why in (phase2_state(cell), blind_state(cell)):
            if why:
                refusals.append(why)
        state, note = acceptance_state(cell)
        if state == "refuse":
            refusals.append(note)
        elif state == "skip":
            say(note)
            continue
        elif note:
            say(note)
        out.append(cell)
    if refusals:
        for r in refusals:
            say("[!] " + r)
        refuse(f"{stage}: {len(refusals)} refusal(s); no job started")
    return out


# ----------------------------------------------------------------------------------------------- helpers
def pku_recordings(data_root):
    return sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(os.path.join(data_root, "test", "*", "*",
                                                                                       "DONE")))


def first_recording(cell):
    c = cell_cfg(cell)
    if c["host"] == "cafr" and str(c["dataset"]) == "dsec_tomy":
        return "zurich_city_04_e"  # FRN's Tomy test sequences are DSEC train sequences (labels_filtered_test.csv)
    if c["host"] in ("era", "cafr") and c["dataset"] == "pku":  # a normal-light recording: AP of the usual size
        normal = sorted(os.path.basename(os.path.dirname(p))
                        for p in glob.glob(os.path.join(c["data"], "test", "normal", "*", "DONE")))
        r = normal or pku_recordings(c["data"])
        return r[0] if r else None
    if str(c["dataset"]).startswith("dsec"):
        path = os.path.join(ERA_ROOT, "data", "dsec_utils", "dsec_split.yaml")
        if not os.path.isfile(path):
            return None
        with open(path, encoding="utf-8") as f:
            split = yaml.safe_load(f)
        return split["test"][0] if split.get("test") else None
    test = os.path.join(c["data"], "test")
    names = sorted(d for d in os.listdir(test) if not d.startswith(".")) if os.path.isdir(test) else []
    return names[0] if names else None


def with_stride(args, stride):
    out, skip = [], False
    for x in args:
        if skip:
            skip = False
            continue
        if str(x) == "--stride":
            skip = True
            continue
        out.append(str(x))
    return out + ["--stride", str(stride)]


def jobs_for(cell, root, args, tag, recs=None):
    """ERA-Det cells split into their parts (one process each), the other hosts one job."""
    c = cell_cfg(cell)
    if c["host"] == "era" and not recs:
        parts = int(c.get("parts", 1))
        return [probe_job(cell, root, args, tag, part=(i, parts)) for i in range(parts)]
    return [probe_job(cell, root, args, tag, recs=recs)]


def print_seconds(root, cell):
    for f in sorted(glob.glob(os.path.join(root, cell, "*.npz"))):
        if os.path.basename(f).startswith("."):
            continue
        m = schema.load_shard(f, keys=[])["meta"]
        secs, n = float(m.get("seconds") or 0), int(m.get("decision_count") or 0)
        say(f"     {cell} {m.get('rec')}: {n} decision times, {secs:.0f} s"
            + (f", {secs / n:.2f} s per decision time" if n else ""))


def events_root(cell):
    """Raw event files of a count cell's dataset: PKU-DAVIS-SOD from the ERA-Det conversion, DSEC from its root."""
    c = cell_cfg(cell)
    if c["dataset"] == "pku":
        era = CFG["cells"].get("era_pku_s0")
        return era["data"] if era else "/root/autodl-tmp/PKU_SOD"
    return c["data"]


def density_job(cell, counts_root):
    c = cell_cfg(cell)
    cmd = [BASE_PY, os.path.join(CODE, "scripts", "event_density.py"), "--shards", counts_root, "--cell", cell,
           "--events-root", events_root(cell), "--dataset", c["dataset"], "--out",
           os.path.join(P11_ROOT, "phase0", "density", cell)]
    return Job(f"density_{cell}", cmd, gpu=False)


def has_shards(root, cell):
    return any(not os.path.basename(f).startswith(".") for f in glob.glob(os.path.join(root, cell, "*.npz")))


def newest(pattern):
    files = sorted(glob.glob(pattern), key=os.path.getmtime)
    return files[-1] if files else None


# ----------------------------------------------------------------------------------------------- stages
def stage_check(a):
    problems, notes = [], []

    def need(ok, msg):
        say(("ok   " if ok else "[!]  ") + msg)
        if not ok:
            problems.append(msg)

    def opt(ok, msg):
        say(("ok   " if ok else "opt  ") + msg)
        if not ok:
            notes.append(msg)

    need(os.path.isdir(P11_ROOT), f"P11_ROOT {P11_ROOT}")
    try:
        guard.makedirs(os.path.join(P11_ROOT, "logs"))
        need(True, "P11_ROOT writable through the guard")
    except Exception as e:  # noqa: BLE001
        need(False, f"guard refuses P11_ROOT: {e}")
    need(os.path.isfile(BASE_PY), f"base python {BASE_PY}")
    need(os.path.isdir(ERA_ROOT), f"ERA-Flex code {ERA_ROOT}")
    say(f"     registration.frozen: {registration_frozen()} "
        + ("(after the OSF registration: every stage can run)" if registration_frozen() else
           "(before the OSF registration: only count-only and sync-only runs)"))
    for cell, c in CFG["cells"].items():
        hard = int(c.get("phase", 1) or 1) == 1 and not c.get("conditional")
        ck = resolve_ckpt(cell)
        (need if hard else opt)(ck is not None, f"{cell}: checkpoint {ck or c['ckpt']}"
                                + ("" if hard else " (trained or added later)"))
        (need if hard else opt)(os.path.isdir(c["data"]), f"{cell}: data {c['data']}")
        if c["host"] == "faod":
            (need if hard else opt)(os.path.isfile(FAOD_PY), f"{cell}: FAOD environment {FAOD_PY} (guide step 3)")
            (need if hard else opt)(tree_ready("faod"), f"{cell}: FAOD tree (bash hosts/faod/setup_tree.sh)")
            (need if hard else opt)(os.path.isdir(os.path.join(c["data"], "test")), f"{cell}: FAOD test split built")
    opt(os.path.isfile(FRN_PY), f"FRN environment {FRN_PY} (CAFR cells)")
    opt(tree_ready("cafr"), "CAFR tree (bash hosts/cafr/setup_tree.sh)")
    dsecdet = {}  # labels folder: [(cell, entry)] of the labels: dsecdet cells; one line per folder (both share one)
    for cell, c in CFG["cells"].items():
        if c.get("labels") == "dsecdet":
            dsecdet.setdefault(str(c.get("labels_root") or ""), []).append((cell, c))
    for root, group in dsecdet.items():
        hard = any(int(c.get("phase", 1) or 1) == 1 and not c.get("conditional") for _, c in group)
        path = os.path.join(root, "CONVERTED.json")
        why, images = dsecdet_missing(group[0][1]), None
        if why is None:
            why, images = converted_images(path)
        msg = why or ", ".join(f"{s} {n} images" for s, n in images) + f" ({path})"
        (need if hard else opt)(why is None, f"DSEC-Det conversion ({', '.join(n for n, _ in group)}): {msg}")
    opt(os.path.isfile(DAGR_PY) and os.path.isfile(os.path.join(P11_ROOT, "envs", "dagr", "P11_DAGR_ENV")),
        f"DAGr environment {DAGR_PY} (bash hosts/dagr/setup_env.sh)")
    tr = training_cfg()
    inputs = []
    for entry, key in (("era_pku_ft", "init"), ("faod_pku_ts_ft", "init"), ("cafr_dsecdet_ft", "init")):
        cands = [under_root(p) for p in ((tr.get(entry) or {}).get(key) or [])] if isinstance(
            (tr.get(entry) or {}).get(key), list) else []
        inputs.append((entry, cands))
    rn = (tr.get("cafr_pku") or {}).get("init_file")
    inputs.append(("cafr_pku (ResNet-50 ImageNet)", [under_root(rn)] if rn else []))
    for entry, cands in inputs:
        hit = next((p for p in cands if os.path.isfile(p)), None)
        opt(hit is not None, f"training input of {entry}: {hit or cands}")
    probe = r"""
import glob, os, sys, h5py, numpy as np
print('numpy', np.__version__, 'h5py', h5py.__version__)
ok = True
d = sorted(glob.glob('/root/autodl-tmp/PKU_SOD/test/*/*/DONE'))
if d:
    s = os.path.dirname(d[0])
    for name in ('frames.h5', 'events.h5'):
        p = os.path.join(s, name)
        try:
            with h5py.File(p, 'r') as f:
                if name == 'frames.h5':
                    print('PKU frames.h5 first jpg bytes', np.asarray(f['jpg'][0], np.uint8).size)
                else:
                    print('PKU events', f['events/t'].shape[0])
        except Exception as e:  # noqa: BLE001
            ok = False
            print('READ FAILED', p, 'bytes', os.path.getsize(p) if os.path.exists(p) else 'missing', repr(e)[:300])
else:
    print('no converted PKU_SOD test recording'); ok = False
c = sorted(glob.glob('/root/autodl-tmp/DSEC/test/*/images/left/distorted_*.npy'))
print('DSEC frame caches', len(c))
if c:
    m = np.load(c[0], mmap_mode='r'); print('DSEC cache', c[0], m.shape, m.dtype)
sys.exit(0 if ok else 1)
"""
    try:
        code, text = run_capture([BASE_PY, "-c", probe])
    except Exception as e:  # noqa: BLE001
        code, text = 1, str(e)
    for line in text.strip().splitlines()[-8:]:
        say("     " + line)
    need(code == 0, "data reads in the base environment (PKU frames.h5 and events.h5, DSEC frame caches)")
    if code != 0:
        say("     the lines above name the file and the error (READ FAILED); send them and do not run fix_h5py.sh, "
            "which reinstalls numpy and h5py in the base environment")
    pkgs = [p for p in ("harness_code.zip", "harness_external.zip", "harness_weights.zip")
            if os.path.isfile(os.path.join(P11_ROOT, "upload", p))]
    say(f"     harness packages in {P11_ROOT}/upload: {pkgs or 'none'}; unpacked to {P10_LOCAL}: "
        f"{'yes' if os.path.isdir(os.path.join(P10_LOCAL, 'external_harness', 'faod')) else 'no'}")
    h5 = [d for d in PKU_H5_DIRS if os.path.isdir(d)]
    say(f"     unpacked PKU-H5 for the FAOD builds (PKU_H5_DIR): {h5[0] if h5 else 'not found, the build reads /root/autodl-tmp/PKU_raw.zip'}")
    try:
        code, out = run_capture(["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
                                 "--format=csv,noheader"], timeout=30)
        for line in out.strip().splitlines():
            say("     GPU " + line)
        for g, u in sorted(gpu_usage().items()):
            for pid, mb, proj, cmd in u["procs"]:
                say(f"     GPU {g}: {proj}, pid {pid}, {mb} MiB: {cmd}")
    except Exception as e:  # noqa: BLE001
        need(False, f"nvidia-smi: {e}")
    disk = "/root/autodl-tmp" if os.path.isdir("/root/autodl-tmp") else P11_ROOT
    try:
        free_gb = shutil.disk_usage(disk).free / 1e9
    except OSError:
        free_gb = 0.0
    need(free_gb > 80, f"free disk on {disk}: {free_gb:.0f} GB (dumps about 5-20 GB; the FAOD test build about 35 GB, "
                       f"plus about 41 GB while it unpacks PKU_raw.zip when no PKU-H5 copy is found)")
    opt(free_gb > FAOD_TRAIN_GB, f"FAOD PKU training set about {FAOD_TRAIN_GB} GB (the harness's data build"
                                 f"): {free_gb:.0f} GB free; below that, register a hashed subset "
                                 f"(hosts/faod/faod_subset.py)")
    need(not warn_shutdown(), "no process with AUTO_SHUTDOWN=1")
    say(f"check finished: {len(problems)} item(s) to fix, {len(notes)} optional item(s) open" + (":" if problems else ""))
    for p in problems:
        say("     - " + p)


def stage_try(a):
    """Before the registration: sync-only try of the try_sync cells on one recording, then the checks."""
    warn_shutdown()
    ts = CFG.get("try_sync") or {}
    cells = cell_list(a.cells) if a.cells and a.cells not in ("core", "all") else list(ts)
    args_of = {}
    for cell in cells:
        if cell in ts:
            args_of[cell] = [str(x) for x in ts[cell]]
        else:  # a cell without a try_sync entry: its own arguments reduced to sync only, every 10th decision time
            args_of[cell] = with_stride(sync_only_args(cell_cfg(cell)["args"]), 10)
            say(f"try: {cell} has no try_sync entry; its own arguments reduced to sync only: {args_of[cell]}")
    check_registration([(c, args_of[c]) for c in cells], "try")
    root = guard.makedirs(os.path.join(P11_ROOT, "try_sync"))
    jobs, ran = [], []
    for cell in cells:
        why = not_ready(cell)
        if why:
            say(f"[!] try: {cell} skipped: {why}")
            continue
        rec = first_recording(cell)
        if rec is None:
            say(f"[!] try: no recording found for {cell}, skipped")
            continue
        jobs.append(probe_job(cell, root, args_of[cell], "try", recs=[rec]))
        ran.append(cell)
    gpus = gpu_ids(a.gpus)
    warn_busy(gpus)
    codes = run_jobs(jobs, gpus, a.per_gpu)
    ref = [p for p in (os.path.join(P11_ROOT, "ref", "dump_sod_era_s0.npz"),
                       os.path.join(ERA_ROOT, "results", "sod", "dump_sod_era_s0.npz")) if os.path.isfile(p)]
    for cell in ran:
        c = cell_cfg(cell)
        if codes.get(f"try_{cell}") != 0:
            say(f"[!] try: {cell} failed, its checks are skipped (job log above)")
            continue
        print_seconds(root, cell)
        if c["host"] == "era":
            cmd = [BASE_PY, os.path.join(CODE, "hosts", "era", "check_era.py"), "--dumps", root, "--cell", cell]
            if c["dataset"] == "pku" and ref:
                cmd += ["--dump-npz", ref[0]]
        else:
            code = ("import glob,sys; sys.path.insert(0, %r); from p11 import apeval, schema; "
                    "sh=[schema.load_shard(f) for f in sorted(glob.glob(%r))]; "
                    "r=apeval.shard_ap(sh, sh[0]['meta']['num_classes']); "
                    "print('%s sync-arm AP on the probed frames:', None if r is None else round(100*r['mAP'], 2))"
                    % (CODE, os.path.join(root, cell, "[!.]*.npz"), cell))
            cmd = [BASE_PY, "-c", code]
        run_cmd(cmd)
    say("try finished: send this log (time per decision time, state checks, the ERA-Det DSEC lag-1 protocol AP for "
        "the reconciliation with the conference evaluation; the AP of one recording is information)")
    stop_on_failures(codes, "try runs")


def stage_try_full(a):
    """After the registration: one recording per cell with its own arguments (every 10th decision time) into
    $P11_ROOT/try, then anchor_check.py on the cells with --anchors."""
    warn_shutdown()
    if not registration_frozen():
        refuse("try_full: registration.frozen is false; the full try runs after the OSF registration (STAGE=try "
               "before it)")
    cells = gate_cells(cell_list(a.cells), "try_full")
    root = guard.makedirs(os.path.join(P11_ROOT, "try"))
    jobs, recs = [], {}
    for cell in cells:
        rec = first_recording(cell)
        if rec is None:
            say(f"[!] try_full: no recording found for {cell}, skipped")
            continue
        recs[cell] = rec
        jobs.append(probe_job(cell, root, with_stride(cell_cfg(cell)["args"], 10), "tryfull", recs=[rec]))
    gpus = gpu_ids(a.gpus)
    warn_busy(gpus)
    codes = run_jobs(jobs, gpus, a.per_gpu)
    bad = []
    for cell, rec in recs.items():
        if codes.get(f"tryfull_{cell}") != 0:
            say(f"[!] try_full: {cell} failed, its checks are skipped")
            continue
        print_seconds(root, cell)
        if "--anchors" in [str(x) for x in cell_cfg(cell)["args"]]:
            out = os.path.join(root, f"anchor_check_{cell}_{stamp()}.json")
            rc = run_cmd([BASE_PY, os.path.join(CODE, "scripts", "anchor_check.py"), "--dumps", root, "--cell", cell,
                          "--recs", rec, "--out", out])
            if rc != 0:
                bad.append(cell)
                say(f"[!] try_full: the anchor replay of {cell} reproduces fewer than 99% of the stored detections "
                    f"(exit {rc}); see {out}")
    stop_on_failures(codes, "try_full runs")
    if bad:
        sys.exit(2)
    say("try_full finished")


def stage_phase0(a):
    """Count-only runs (CPU), sync-only replicates (GPU), event densities, then phase0_counts.py."""
    warn_shutdown()
    ph = CFG["phase0"]
    counts_root = guard.makedirs(os.path.join(P11_ROOT, "phase0", "counts"))
    sync_root = guard.makedirs(os.path.join(P11_ROOT, "phase0", "sync"))
    jobs = []
    for cell in ph["counts"]:
        why = not_ready(cell, count_only=True)
        if why:
            say(f"[!] phase 0: the count-only run of {cell} is skipped: {why}")
            continue
        jobs.append(probe_job(cell, counts_root, cell_cfg(cell)["args"], "p0count", count_only=True))
    sync_cells = []
    for cell, args in (ph.get("sync") or {}).items():
        why = not_ready(cell)
        if why:
            say(f"[!] phase 0: the sync replicate of {cell} is skipped: {why}")
            continue
        sync_cells.append((cell, list(args)))
    bad = [c for c, args in sync_cells if not sync_only(args)]
    if bad:
        refuse(f"phase 0: the sync replicates of {bad} hold arms other than sync")
    for cell, args in sync_cells:
        jobs += jobs_for(cell, sync_root, args, "p0sync")
    gpus = gpu_ids(a.gpus) if any(j.gpu for j in jobs) else []
    if gpus:
        warn_busy(gpus)
    codes = run_jobs(jobs, gpus, a.per_gpu)
    stop_on_failures(codes, "phase 0 runs")
    djobs = [density_job(c, counts_root) for c in ph["counts"] if has_shards(counts_root, c)]
    dcodes = run_jobs(djobs, [], a.per_gpu)
    for k, v in dcodes.items():
        if v != 0:
            say(f"[!] phase 0: {k} failed (exit {v}); its sparse-events quartile stays empty")
    out = os.path.join(P11_ROOT, "results", f"phase0_{stamp()}")
    cmd = [BASE_PY, os.path.join(CODE, "scripts", "phase0_counts.py"), "--counts", counts_root, "--sync", sync_root,
           "--density", os.path.join(P11_ROOT, "phase0", "density"), "--out", out]
    sys.exit(run_cmd(cmd))


def stage_pilot(a):
    """Fold 0 of the pilot cell with its own arguments, written into the main cell, then the projection."""
    warn_shutdown()
    pc = CFG["pilot"]
    cell = pc["cell"]
    c = cell_cfg(cell)
    if c["host"] != "era" or c["dataset"] != "pku":
        refuse("the pilot is defined for the ERA-Det PKU-DAVIS-SOD cell")
    if not registration_frozen():
        refuse("pilot: registration.frozen is false; the pilot runs after the OSF registration")
    cells = gate_cells([cell], "pilot")
    if not cells:
        refuse(f"pilot: {cell} cannot run")
    recs = pku_recordings(c["data"])
    if not recs:
        refuse(f"no recordings under {c['data']}/test")
    fold = folds.split(recs, int(pc["fold"]), int(pc["n_folds"]))
    say(f"pilot: {cell}, fold {pc['fold']} of {pc['n_folds']}: {len(fold)} of {len(recs)} recordings")
    gpus = gpu_ids(a.gpus)
    warn_busy(gpus)
    n = max(1, min(len(gpus) * a.per_gpu, len(fold)))
    chunks = [fold[i::n] for i in range(n)]
    dumps = guard.makedirs(os.path.join(P11_ROOT, "dumps"))
    jobs = [probe_job(cell, dumps, c["args"], f"pilot{i}", recs=ch) for i, ch in enumerate(chunks)]
    stop_on_failures(run_jobs(jobs, gpus, a.per_gpu), "pilot runs")
    out = os.path.join(P11_ROOT, "results", f"pilot_{stamp()}")
    cmd = [BASE_PY, os.path.join(CODE, "scripts", "pilot_check.py"), "--dumps", dumps, "--cell", cell,
           "--recs", ",".join(fold), "--n-total", str(len(recs)), "--se-max", str(pc["se_log_kappa_max"]),
           "--out", out]
    rc = run_cmd(cmd)
    say("pilot finished: the projection never stops the probes; a level cap of 2 goes into "
        "registration.gate_u.level_cap (written once, dated)")
    sys.exit(rc)


def stage_probe(a):
    warn_shutdown()
    cells = gate_cells(cell_list(a.cells), "probe")
    dumps = guard.makedirs(os.path.join(P11_ROOT, "dumps"))
    jobs = []
    for cell in cells:
        jobs += jobs_for(cell, dumps, cell_cfg(cell)["args"], "probe")
    gpus = gpu_ids(a.gpus)
    warn_busy(gpus)
    say(f"probe: {len(jobs)} job(s) for {cells} on GPUs {gpus} ({a.per_gpu} per GPU)")
    stop_on_failures(run_jobs(jobs, gpus, a.per_gpu), "probe runs")
    say("probe finished; next: STAGE=analyze bash scripts/p11.sh")


def stage_train(a):
    """One job per seed of a training entry (config/training.yaml), one GPU each; finished seeds are skipped and an
    interrupted run resumes inside its wrapper."""
    warn_shutdown()
    if not registration_frozen():
        refuse("train: registration.frozen is false; training follows the OSF registration")
    tr = training_cfg()
    entry = a.train
    if entry not in tr:
        refuse(f"train: TRAIN={entry!r} is not an entry of training.yaml ({list(tr)})")
    t = tr[entry]
    host = t["host"]
    if host not in TRAIN_WRAPPERS:
        refuse(f"train: no training wrapper for host {host}")
    seeds = [int(s) for s in a.seeds.split(",") if s.strip()] if a.seeds else [int(s) for s in t.get("seeds") or [0]]
    unknown = [s for s in seeds if s not in [int(x) for x in t.get("seeds") or [0]]]
    if unknown:
        refuse(f"train: seeds {unknown} are not registered for {entry} ({t.get('seeds')})")
    extra = shlex.split(a.train_args) if a.train_args else []
    jobs = []
    for s in seeds:
        exp = under_root(str(t.get("export", "")).format(seed=s)) if t.get("export") else None
        if exp and os.path.isfile(exp) and os.path.isfile(exp + ".p11_dropout.json") and not extra:
            say(f"train: {entry} seed {s} is finished ({exp} with its sidecar), skipped")
            continue
        cmd = ["bash", os.path.join(CODE, TRAIN_WRAPPERS[host]), "--entry", entry, "--seed", str(s)] + extra
        if host == "faod" and t.get("subset") and "--subset" not in extra:
            cmd += ["--subset", under_root(t["subset"])]
        if host == "era" and t.get("workers") is not None and "--workers" not in extra:
            cmd += ["--workers", str(int(t["workers"]))]  # the registered loader workers (stream composition)
        jobs.append(Job(f"train_{entry}_s{s}", cmd, env=dict(ERA_ROOT=ERA_ROOT, BASE_PY=BASE_PY, P10_ROOT=P10_LOCAL),
                        gpu=True))
    if not jobs:
        say("train: nothing to do")
        return
    gpus = gpu_ids(a.gpus)
    warn_busy(gpus)
    stop_on_failures(run_jobs(jobs, gpus, 1), "training runs")
    say(f"train finished: {entry} seeds {seeds}; next: STAGE=accept CELLS=<the entry's cells>")


def accept_args(cell):
    """Sync-only arguments of an acceptance run: the reference cell's Phase-0 sync arguments when the reference lives
    in phase0/sync, else the reference cell's (or the cell's own) arguments reduced to sync."""
    rule = cell_cfg(cell).get("acceptance") or {}
    ref, root = rule.get("reference_cell"), rule.get("reference_root")
    sync_args = (CFG.get("phase0") or {}).get("sync") or {}
    if ref and root == "phase0/sync" and ref in sync_args:
        return list(sync_args[ref])
    if ref and root == "accept":
        return sync_only_args(cell_cfg(ref)["args"])
    return sync_only_args(cell_cfg(cell)["args"])


def stage_accept(a):
    """Sync-only runs of the named cells' weights into $P11_ROOT/accept, then acceptance.py per cell."""
    warn_shutdown()
    cells = [c for c in a.cells.split(",") if c]
    if not cells or a.cells in ("core", "all"):
        refuse("accept: name the cells (CELLS=era_pku_ft,...)")
    cell_list(a.cells)  # unknown names refuse
    acc_root = guard.makedirs(os.path.join(P11_ROOT, "accept"))
    jobs, post, queued = [], [], set()
    for cell in cells:
        rule = cell_cfg(cell).get("acceptance")
        if not rule:
            say(f"[!] accept: {cell} has no acceptance rule, skipped")
            continue
        acc = [BASE_PY, os.path.join(CODE, "scripts", "acceptance.py"), "--cell", cell]
        if rule.get("ref_value") is not None:
            post.append(acc + ["--dumps", os.path.join(P11_ROOT, "dumps")])
            continue
        why = not_ready(cell)
        if why:
            say(f"[!] accept: {cell} skipped: {why}")
            continue
        args = accept_args(cell)
        if not sync_only(args):
            refuse(f"accept: the acceptance arguments of {cell} are not sync-only: {args}")
        jobs += jobs_for(cell, acc_root, args, "accept")
        queued.add(cell)
        ref, root = rule.get("reference_cell"), rule.get("reference_root")
        if ref and root == "accept" and ref not in queued:
            why = not_ready(ref)
            if why:
                say(f"[!] accept: the reference {ref} of {cell} cannot run: {why}")
            else:
                jobs += jobs_for(ref, acc_root, sync_only_args(cell_cfg(ref)["args"]), "accept")
                queued.add(ref)
        if ref:
            ref_root = acc_root if root == "accept" else under_root(root or "phase0/sync")
            acc += ["--accept-root", acc_root, "--ref-root", ref_root, "--ref-cell", ref,
                    "--metric", str(rule.get("metric", "mAP")), "--max-drop", str(rule.get("max_drop", 1.0))]
        else:
            acc += ["--accept-root", acc_root, "--ref-cell", "none", "--metric", str(rule.get("metric", "mAP"))]
        post.append(acc)
    if jobs:
        gpus = gpu_ids(a.gpus)
        warn_busy(gpus)
        stop_on_failures(run_jobs(jobs, gpus, a.per_gpu), "acceptance runs")
    codes = {}
    for cmd in post:
        codes[cmd[3]] = run_cmd(cmd)
    for cell, rc in codes.items():
        say(f"accept: {cell}: " + {0: "pass or report only", 2: "FAILED acceptance"}.get(rc, f"error (exit {rc})"))
    if any(rc not in (0, 2) for rc in codes.values()):
        sys.exit(1)


def stage_convert(a):
    c = CFG["cells"].get("cafr_dsecdet_ft") or {}
    out = c.get("labels_root") or os.path.join(P11_ROOT, "labels", "dsecdet_frn")
    cmd = [BASE_PY, os.path.join(CODE, "scripts", "dsecdet_to_frn_csv.py"), "--dsec", c.get("data", "/root/autodl-tmp/DSEC"),
           "--split-yaml", os.path.join(ERA_ROOT, "data", "dsec_utils", "dsec_split.yaml"), "--out", out]
    sys.exit(run_cmd(cmd))


def stage_density(a):
    counts_root = os.path.join(P11_ROOT, "phase0", "counts")
    cells = [c for c in a.cells.split(",") if c] if a.cells else \
        [c for c in (CFG.get("phase0") or {}).get("counts", []) if has_shards(counts_root, c)]
    bad = [c for c in cells if c not in CFG["cells"] or not has_shards(counts_root, c)]
    if bad:
        refuse(f"density: no count-only shards of {bad} under {counts_root}")
    stop_on_failures(run_jobs([density_job(c, counts_root) for c in cells], [], a.per_gpu), "event density")
    say("density finished; phase0_counts.py reads $P11_ROOT/phase0/density")


def stage_latency(a):
    warn_shutdown()
    gpus = gpu_ids(a.gpus)[:1]
    warn_busy(gpus)
    cell = (a.cells.split(",")[0] if a.cells and a.cells not in ("core", "all") else "cafr_dsecdet_ft")
    c = cell_cfg(cell)
    ckpt = resolve_ckpt(cell)
    if ckpt is None:
        refuse(f"latency: no checkpoint of {cell} among {c['ckpt']}")
    out = os.path.join(P11_ROOT, "results", f"latency_{stamp()}.json")
    cmd = [FRN_PY, os.path.join(CODE, "scripts", "latency_bench.py"), "--ckpt", ckpt, "--data", c["data"],
           "--labels-root", c.get("labels_root", ""), "--recs", a.recs or "all", "--n", "200", "--warmup", "20",
           "--gpu", "0", "--out", out]
    attn = _val(c.get("args") or [], "--attn-mb")  # the probe's attention budget, when the cell sets one
    if attn is not None:
        cmd += ["--attn-mb", attn]
    env = dict(FRN_PY=FRN_PY, CAFR_TREE=os.path.join(P11_ROOT, "cafr_tree"), P10_ROOT=P10_LOCAL,
               PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")
    stop_on_failures(run_jobs([Job(f"latency_{cell}", cmd, env=env, gpu=True)], gpus, 1), "latency")
    say(f"latency finished: {out}")


def stage_manifest(a):
    if a.what not in ("phase2", "dagr"):
        refuse("manifest: WHAT=phase2 or WHAT=dagr")
    cmd = [BASE_PY, os.path.join(CODE, "scripts", "blind_manifest.py"), "--what", a.what, "--out",
           os.path.join(P11_ROOT, "registration")]
    if a.what == "dagr":
        cands = (CFG["cells"].get("dagr_dsec") or {}).get("ckpt") or []
        if cands:
            cmd += ["--ckpt", cands[0]]
    sys.exit(run_cmd(cmd))


def stage_analyze(a):
    out = os.path.join(P11_ROOT, "results", f"{a.tag}_{stamp()}")
    cmd = [BASE_PY, os.path.join(CODE, "scripts", "analyze.py"), "--dumps", os.path.join(P11_ROOT, "dumps"),
           "--out", out, "--density", os.path.join(P11_ROOT, "phase0", "density"), "--accept-root",
           os.path.join(P11_ROOT, "accept"), "--counts", os.path.join(P11_ROOT, "phase0", "counts")]
    if a.cells and a.cells not in ("core", "all"):
        cmd += ["--cells", ",".join(cell_list(a.cells))]
    if a.B:
        cmd += ["--B", str(a.B)]
    res = os.path.join(P11_ROOT, "results")
    pilot = newest(os.path.join(res, "pilot_*", "pilot.json"))
    lat = newest(os.path.join(res, "latency_*.json"))
    cl = newest(os.path.join(res, "closed_loop_*", "closed_loop.json"))
    if pilot:
        cmd += ["--pilot", pilot]
    if lat:
        cmd += ["--latency", lat]
    if cl:
        cmd += ["--closed-loop", os.path.dirname(cl)]
    sys.exit(run_cmd(cmd))


def stage_simulate(a):
    if not a.intrinsics or not os.path.isfile(a.intrinsics):
        refuse("simulate: give the DSEC calibration file (INTRINSICS=.../cam_to_cam.yaml); no default intrinsics")
    res = os.path.join(P11_ROOT, "results")
    models = sorted(glob.glob(os.path.join(res, "*", "error_model_*.json")), key=os.path.getmtime)
    if not models:
        refuse(f"simulate: no error_model_*.json under {res} (STAGE=analyze writes it through the EM endpoint)")
    folder = os.path.dirname(models[-1])
    model = next((os.path.join(folder, f"error_model_{c}.json") for c in ("cafr_dsecdet_ft", "era_dsec_hr_ft")
                  if os.path.isfile(os.path.join(folder, f"error_model_{c}.json"))), None)
    if model is None:
        refuse(f"simulate: no error model of the gate C cell in {folder}")
    control = sorted(f for f in glob.glob(os.path.join(folder, "error_model_*pku*.json")))
    out = os.path.join(res, f"closed_loop_{stamp()}")
    cmd = [BASE_PY, os.path.join(CODE, "scripts", "closed_loop.py"), "--model", model, "--out", out,
           "--intrinsics", a.intrinsics, "--seed", str(registration().get("seed", 20261124))]
    if control:
        cmd += ["--control-model", control[0]]
    sys.exit(run_cmd(cmd))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=STAGES)
    ap.add_argument("--cells", default="")
    ap.add_argument("--gpus", default="")
    ap.add_argument("--per-gpu", type=int, default=1)
    ap.add_argument("--tag", default="main")
    ap.add_argument("--B", type=int, default=0)
    ap.add_argument("--train", default="", help="training entry of config/training.yaml (STAGE=train)")
    ap.add_argument("--seeds", default="", help="comma list of seeds (default: the entry's registered seeds)")
    ap.add_argument("--train-args", default="", help="extra arguments of the training wrapper (quoted)")
    ap.add_argument("--what", default="", help="phase2 or dagr (STAGE=manifest)")
    ap.add_argument("--recs", default="", help="recordings of STAGE=latency (default all)")
    ap.add_argument("--intrinsics", default="", help="DSEC cam_to_cam.yaml for STAGE=simulate")
    a = ap.parse_args(argv)
    if a.per_gpu < 1:
        refuse("--per-gpu must be at least 1")
    say(f"stage {a.stage}; P11_ROOT {P11_ROOT}; code {CODE}; configuration {CONFIG_DIR}")
    stages = {"check": stage_check, "try": stage_try, "try_full": stage_try_full, "phase0": stage_phase0,
              "pilot": stage_pilot, "probe": stage_probe, "train": stage_train, "accept": stage_accept,
              "convert": stage_convert, "density": stage_density, "latency": stage_latency,
              "manifest": stage_manifest, "analyze": stage_analyze, "simulate": stage_simulate}
    stages[a.stage](a)


if __name__ == "__main__":
    main()
