"""Paper 11 exploratory pilot (label-free temporal calibration): orchestrator of the xcal stages on the server (xcal
contract section 9, WP-E). Base environment; it only starts processes and writes no file itself (the scripts and
probes write through p11.guard; per-job logs go to $P11_ROOT/logs/job_<name>_<time>_<n>.log as in scripts/p11.py).

  python xscripts/x11.py xcheck                       configs (criteria schema xcal.criteria.v2), analysis shards
                                                      (PKU 44, DSEC 13), probe data and
                                                      weights, FAOD/CAFR trees and environments, raw PKU/DSEC test
                                                      data (xaudit), registration and RFC 3161 token, GPUs; a table,
                                                      exit 1 only when a config does not parse
  python xscripts/x11.py xfreeze [--supersede "why"]  xscripts/xfreeze.py into $P11_ROOT/explore/registration/
  python xscripts/x11.py xstamp  [--reg DIR]          bash xscripts/xstamp.sh on the newest (or the named) registration
  python xscripts/x11.py xtrain  --gpus 0,1 [--entries cafr_pku_fix0,cafr_pku_fix2] [--seeds 0] [--per-gpu 1]
  python xscripts/x11.py xprobe  --gpus 0,1 [--cells pilot|all|a,b] [--per-gpu 1]
  python xscripts/x11.py xcal    [--cells a,b] [--workers N] [--tag T]
  python xscripts/x11.py xaudit  [--workers N] [--tag T]
  python xscripts/x11.py xmon    [--cells a,b] [--workers N] [--tag T]
  python xscripts/x11.py xap     [--cells a,b] [--workers N] [--tag T]
  python xscripts/x11.py xbase   [--cells a,b] [--workers N] [--tag T]
  python xscripts/x11.py xgates  [--xcal DIR] [--xaudit DIR] [--tag T]
  every stage: [--reg DIR] [--dry-run]; environment ALLOW_UNSTAMPED=1 lets xtrain..xgates run on a registration
  without RFC 3161 token (loud [!] warning: such results cannot be described as timestamped before the runs)

xscripts/x11.sh maps STAGE, GPUS, CELLS, PER_GPU, ENTRIES, SEEDS, WORKERS, REG, XCAL, XAUDIT, TAG, SUPERSEDE and DRY=1
to these flags, runs xcheck, xfreeze, xstamp and xgates in the foreground (any stage with FG=1) and the others with
nohup.

scripts/p11.py is imported as the module p11_runner (it reads config/cells.yaml and sets P11_ROOT and ERA_ROOT at
import); its global CFG becomes {paths of cells.yaml, cells of config/explore.yaml}, so resolve_ckpt, not_ready,
probe_job, jobs_for, Job, run_jobs, gpu_ids, warn_busy and stop_on_failures serve the exploratory cells. The registered
gates of p11.py (gate_cells: phase-2 hashes, acceptance, blind manifest) do not apply to them.
Stages:
  xtrain  each entry (default pilot_training of config/explore.yaml) and seed (default 0) of the training config
          (training_config: config/training_explore.yaml): one GPU job 'bash hosts/cafr/run_train_cafr.sh --config
          <training_config> --entry E --seed S'; a seed whose export (final.pt) and its .p11_dropout.json both exist
          is done and skipped; otherwise train_cafr.py resumes from last.pt or finishes a final.pt by itself.
  xprobe  the probe cells (default every cell with group: pilot) through p11.py's jobs_for into
          $P11_ROOT/explore/dumps/<cell>/<rec>.npz; a cell without checkpoint is skipped with
          '[!] <cell>: checkpoint not found (train it first)', so is a cell whose probe would refuse (no environment or
          tree, no dropout sidecar <ckpt>.p11_dropout.json for events_withheld).
  xcal, xaudit, xmon, xap, xbase  xscripts/<kind>_run.py --criteria config/xcal_criteria.yaml --registration <the
          verified folder> --workers N (default min(32, cpus - 4), at least 1) --out
          $P11_ROOT/explore/results/<kind>_[<TAG>_]<YYYYmmdd_HHMMSS>; xcal, xmon and xap also get --explore-config and
          --cells (when given; names of analysis_cells). xap: AP of stale-frame detections before and after the
          label-free box correction (xscripts/xap_run.py, xcal/aprec.py). xbase (follow-up of 2026-11-27): the
          correction next to forecasting, a global trust, label oracles and a wrong internal delay, with paired
          per-recording tests (xscripts/xbase_run.py, xcal/baselines.py); it also gets --explore-config and --cells.
  xgates  xscripts/xgates_run.py --registration <folder> --criteria config/xcal_criteria.yaml [--xcal ..] [--xaudit ..]
          --out $P11_ROOT/explore/results/xgates_[<TAG>_]<YYYYmmdd_HHMMSS> (without --xcal/--xaudit: the newest).
Rules (contract section 9, version 2): every stage from xtrain on (xtrain, xprobe, xcal, xaudit, xmon, xap, xbase,
xgates) needs a registration folder (REG, default the newest $P11_ROOT/explore/registration/xcal_*) that
xcal.freeze.verify accepts against this code tree and that carries its RFC 3161 token SHA256SUMS.tsr (verify checks
that a present token carries the SHA-256 of SHA256SUMS); otherwise it refuses with [!] (exit 1) before starting
anything. A missing token is refused with the stamp command (STAGE=xstamp bash xscripts/x11.sh); the environment
variable ALLOW_UNSTAMPED=1 overrides that refusal only, with a loud [!] warning that the results cannot be described
as timestamped before the runs. xstamp refuses a folder that does not verify (stamping it would timestamp a stale
freeze); xcheck reports the token. --dry-run applies every check and prints the commands and job lists, starting
nothing. --explore-config (another explore config) is for the local self-test only (P11_LOCAL_TEST=1): the server
always runs config/explore.yaml, which the registration freezes. Criteria version 2 (contract version 3) superseded
version 1 (registration xcal_20261127_023314) before any gate cell was analysed: this tree implements version 2 only;
the version-1 verdict is computed side by side by the frozen version-1 code tree (a separate copy) with REG=<version-1
registration> and TAG=v1.
Status lines '[x11 HH:MM:SS] ...', refusals '[x11 HH:MM:SS] [!] ...' and exit 1; the exit code of a foreground script
is passed on. Python 3.8 compatible.
"""
import argparse
import glob
import importlib.util
import os
import re
import shlex
import shutil
import sys
import time

import yaml

CODE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, CODE)


def _load_runner():
    """scripts/p11.py as the module p11_runner (the recipe of tests/selftest_runner.py)."""
    spec = importlib.util.spec_from_file_location("p11_runner", os.path.join(CODE, "scripts", "p11.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


R = _load_runner()
guard = R.guard

STAGES = ("xcheck", "xfreeze", "xstamp", "xtrain", "xprobe", "xcal", "xaudit", "xmon", "xap", "xbase", "xgates")
REGISTERED = ("xtrain", "xprobe", "xcal", "xaudit", "xmon", "xap", "xbase", "xgates")  # need a verified registration
ANALYSES_WITH_CELLS = ("xcal", "xmon", "xap", "xbase")  # CPU analyses with analysis_cells (--explore-config, --cells)
EXPLORE_CONFIG = os.path.join(CODE, "config", "explore.yaml")
CRITERIA = os.path.join(CODE, "config", "xcal_criteria.yaml")
CRITERIA_SCHEMA = "xcal.criteria.v2"  # criteria version of this code tree (contract version 3); xcheck reports it
CELLS_YAML = os.path.join(CODE, "config", "cells.yaml")
SCRIPTS = {"xfreeze": "xscripts/xfreeze.py", "xstamp": "xscripts/xstamp.sh", "xcal": "xscripts/xcal_run.py",
           "xaudit": "xscripts/xaudit_run.py", "xmon": "xscripts/xmon_run.py", "xap": "xscripts/xap_run.py",
           "xbase": "xscripts/xbase_run.py", "xgates": "xscripts/xgates_run.py"}
TRAIN_WRAPPER = "hosts/cafr/run_train_cafr.sh"
DEFAULT_ROOTS = (("dumps", "explore/dumps"), ("results", "explore/results"), ("registration", "explore/registration"))
EXPECTED_SHARDS = {"pku": 44, "dsec": 13}  # test recordings of PKU-DAVIS-SOD and DSEC
PKU_SOD = "/root/autodl-tmp/PKU_SOD"  # xaudit (contract section 10): test/<cond>/<seq>/{events.h5, labels.npy, ...}
PKU_FILES = ("events.h5", "labels.npy", "frames_t.npy")
DSEC_ROOT = "/root/autodl-tmp/DSEC"  # xaudit: {test,train}/<seq>/...
DSEC_FILES = ("events/left/events_2x.h5", "object_detections/left/tracks.npy", "images/timestamps.txt")
DSEC_SEQS = {"test": 13, "train": 47}  # test split; train + val sequences (xaudit --dsec-split test,train)
SIDECAR = ".p11_dropout.json"
TOKEN = "SHA256SUMS.tsr"  # RFC 3161 token of the registration (xscripts/xstamp.sh)
ALLOW_UNSTAMPED = "ALLOW_UNSTAMPED"  # environment variable: =1 lets the registered stages run without the token
STAMP_CMD = "STAGE=xstamp bash xscripts/x11.sh"
NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
PLAN = []  # what the last main() call started or, with --dry-run, would start: dicts of kind 'cmd' or 'job'


# ----------------------------------------------------------------------------------------------- output and helpers
def say(msg):
    print("[x11 {}] {}".format(time.strftime("%H:%M:%S"), msg), flush=True)


def refuse(msg):
    say("[!] " + msg)
    sys.exit(1)


def qcmd(cmd):
    return " ".join(shlex.quote(str(x)) for x in cmd)


def registered_stages():
    """'xtrain, xprobe, ... and xgates': the stages that need a verified, timestamped registration (REGISTERED)."""
    return ", ".join(REGISTERED[:-1]) + " and " + REGISTERED[-1]


def split_list(spec):
    """Comma list without empty items and repeats, in the given order."""
    out = []
    for x in str(spec or "").split(","):
        x = x.strip()
        if x and x not in out:
            out.append(x)
    return out


def code_path(rel):
    """A code-relative path ('a/b/c') as an absolute path below CODE; absolute paths stay."""
    rel = str(rel)
    return rel if os.path.isabs(rel) else os.path.join(CODE, *rel.replace("\\", "/").split("/"))


def load_yaml(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def default_workers():
    """Worker processes of the CPU analyses (contract section 4): min(32, cpu_count - 4), at least 1."""
    return max(1, min(32, (os.cpu_count() or 1) - 4))


def roots(ex):
    """Absolute dumps, results and registration roots of config/explore.yaml (relative to P11_ROOT)."""
    r = ex.get("roots") or {}
    return {k: os.path.normpath(R.under_root(r.get(k) or d)) for k, d in DEFAULT_ROOTS}


def out_dir(ex, kind, tag):
    """$P11_ROOT/explore/results/<kind>_[<tag>_]<YYYYmmdd_HHMMSS> (the script creates it and refuses a full one)."""
    return os.path.join(roots(ex)["results"], "{}_{}{}".format(kind, tag + "_" if tag else "", R.stamp()))


def shard_count(folder):
    return len([f for f in glob.glob(os.path.join(folder, "*.npz")) if not os.path.basename(f).startswith(".")])


def arms_needing_sidecar(host, args):
    """Arms of a probe argument list that the probe runs only with the dropout sidecar of the weights: CAFR
    events_withheld; FAOD withheld and events_withheld (probecommon.check_arms)."""
    arms = R.arms_of(args)["arms"] or set()
    need = {"cafr": {"events_withheld"}, "faod": {"withheld", "events_withheld"}}.get(host, set())
    return sorted(arms & need)


def swap_cells(ex):
    """Point p11.py's helpers at the exploratory cells (cell_cfg reads the module global CFG at call time)."""
    R.CFG = {"paths": R.CFG["paths"], "cells": ex["cells"]}


def script(stage, dry):
    """Absolute path of the script a stage runs; refused when missing (a dry run only notes it)."""
    path = code_path(SCRIPTS[stage])
    if not os.path.isfile(path):
        if dry:
            say("dry-run: note: {} does not exist (yet)".format(path))
        else:
            refuse("{}: {} is missing (upload the pilot code first); nothing started".format(stage, path))
    return path


def run_fg(cmd, dry):
    """A foreground command (freeze, stamp, analyses, gates): printed with --dry-run, else p11.py's run_cmd."""
    PLAN.append(dict(kind="cmd", cmd=[str(x) for x in cmd]))
    if dry:
        say("dry-run: $ " + qcmd(cmd))
        return 0
    return R.run_cmd(cmd)


def run_queue(jobs, gpus, per_gpu, dry, what):
    """GPU jobs through p11.py's queue (run_jobs, per_gpu jobs per card, stop_on_failures); printed with --dry-run."""
    for j in jobs:
        PLAN.append(dict(kind="job", name=j.name, cmd=list(j.cmd), gpu=j.gpu, env=dict(j.env), cwd=j.cwd,
                         gpus=list(gpus), per_gpu=per_gpu))
    if dry:
        say("dry-run: {} job(s) on GPUs {} ({} per GPU), nothing started:".format(len(jobs), gpus, per_gpu))
        for j in jobs:
            env = " ".join("{}={}".format(k, v) for k, v in sorted(j.env.items()))
            say("dry-run: job {} ({}){}{}: {}".format(j.name, "GPU" if j.gpu else "CPU", " env " + env if env else "",
                                                      " cwd " + j.cwd if j.cwd else "", qcmd(j.cmd)))
        return
    R.warn_busy(gpus)
    R.stop_on_failures(R.run_jobs(jobs, gpus, per_gpu), what)


# ----------------------------------------------------------------------------------------------- registration
def load_freeze():
    """(xcal.freeze module, None) or (None, why): the package import, else xcal/freeze.py by its path (WP-G)."""
    try:
        from xcal import freeze
        return freeze, None
    except Exception as e:  # noqa: BLE001 - any import problem means: no verification possible
        first = "{}: {}".format(type(e).__name__, e)
    path = os.path.join(CODE, "xcal", "freeze.py")
    if not os.path.isfile(path):
        return None, first
    try:
        spec = importlib.util.spec_from_file_location("xcal_freeze_x11", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod, None
    except Exception as e:  # noqa: BLE001
        return None, "{}; by path: {}: {}".format(first, type(e).__name__, e)


def resolve_reg(spec, reg_root, freeze):
    """The registration folder: REG as given (absolute, relative to the current folder, or a name below the
    registration root), else the newest reg_root/xcal_* (None when there is none or freeze is unavailable)."""
    if spec:
        if os.path.isabs(spec) or os.path.isdir(spec):
            return os.path.abspath(spec)
        return os.path.join(reg_root, spec)
    return freeze.newest(reg_root) if freeze is not None else None


def verify_or_refuse(stage, freeze, reg):
    try:
        ok, problems = freeze.verify(reg, CODE)
    except Exception as e:  # noqa: BLE001
        refuse("{}: xcal.freeze.verify failed on {} ({}: {}); nothing started".format(stage, reg, type(e).__name__, e))
    if not ok:
        problems = list(problems)
        for p in problems[:40]:
            say("[!]     " + str(p))
        if len(problems) > 40:
            say("[!]     ... and {} more".format(len(problems) - 40))
        if any("SHA256SUMS.tsr" in str(p) for p in problems):
            say("[!]     a SHA256SUMS.tsr that does not carry the hash of SHA256SUMS: move it aside (mv SHA256SUMS.tsr "
                "SHA256SUMS.tsr.bad inside {}) and run STAGE=xstamp again".format(reg))
        refuse("{}: registration {} does not verify against {} ({} problem(s)): the frozen code or configs changed "
               "after the freeze. Restore them, or freeze again (SUPERSEDE=\"reason\" STAGE=xfreeze, then STAGE=xstamp)"
               "; nothing started".format(stage, reg, CODE, len(problems)))


def unstamped_allowed():
    """True when the environment sets ALLOW_UNSTAMPED=1 (exactly '1')."""
    return os.environ.get(ALLOW_UNSTAMPED) == "1"


def registration_check(stage, ex, reg_spec=""):
    """The verified and timestamped registration folder of a stage that needs one (contract section 9, version 2);
    refuses (exit 1) when xcal.freeze cannot be loaded, no registration exists, it does not verify against this code
    tree, or it has no RFC 3161 token SHA256SUMS.tsr (unless ALLOW_UNSTAMPED=1: then a loud warning)."""
    freeze, why = load_freeze()
    if freeze is None:
        refuse("{}: xcal/freeze.py cannot be loaded ({}): no verified registration; nothing started".format(stage, why))
    reg_root = roots(ex)["registration"]
    reg = resolve_reg(reg_spec, reg_root, freeze)
    if reg is None:
        refuse("{}: no registration below {}: freeze the criteria first (STAGE=xfreeze, then STAGE=xstamp); nothing "
               "started".format(stage, reg_root))
    if not os.path.isdir(reg):
        refuse("{}: registration folder {} not found; nothing started".format(stage, reg))
    verify_or_refuse(stage, freeze, reg)
    if os.path.isfile(os.path.join(reg, TOKEN)):
        say("registration {}: verified against the code; RFC 3161 token {} present".format(reg, TOKEN))
    elif unstamped_allowed():
        say("[!] " + "!" * 72)
        say("[!] {}: registration {} has no RFC 3161 token ({}); {}=1 is set, so {} runs anyway.".format(
            stage, reg, TOKEN, ALLOW_UNSTAMPED, stage))
        say("[!] Results of this run CANNOT be described as timestamped before the runs (the criteria were not "
            "timestamped first). Stamp the registration with: {}".format(STAMP_CMD))
        say("[!] " + "!" * 72)
    else:
        refuse("{}: registration {} is verified but has no RFC 3161 token ({}): the criteria must be timestamped "
               "before any pilot run. Stamp it first: {} (then run this stage again). To run anyway, set {}=1; the "
               "results then cannot be described as timestamped before the runs; nothing started".format(
                   stage, reg, TOKEN, STAMP_CMD, ALLOW_UNSTAMPED))
    return reg


# ----------------------------------------------------------------------------------------------- stages
def stage_xfreeze(a, ex):
    reg_root = roots(ex)["registration"]
    freeze, _ = load_freeze()
    before = freeze.newest(reg_root) if freeze is not None else None
    if before and not a.supersede:
        say("[!] xfreeze: {} exists already; xfreeze.py refuses a second freeze without SUPERSEDE=\"reason\"".format(
            before))
    cmd = [R.BASE_PY, script("xfreeze", a.dry_run), "--out-root", reg_root]
    if a.supersede:
        cmd += ["--supersede", a.supersede]
    rc = run_fg(cmd, a.dry_run)
    if a.dry_run:
        say("dry-run: then stamp the new folder at once: STAGE=xstamp bash xscripts/x11.sh "
            "(bash xscripts/xstamp.sh <registration folder>)")
        return 0
    if rc != 0:
        say("[!] xfreeze: xfreeze.py exited with code {}".format(rc))
        return rc
    after = freeze.newest(reg_root) if freeze is not None else None
    if after:
        say("next, before any training, probe or analysis: {} (runs bash {} {}; only the SHA-256 of SHA256SUMS leaves "
            "the server); {} refuse until {} exists".format(
                STAMP_CMD, code_path(SCRIPTS["xstamp"]), after, registered_stages(), TOKEN))
    return 0


def stage_xstamp(a, ex):
    reg_root = roots(ex)["registration"]
    freeze, why = load_freeze()
    reg = resolve_reg(a.reg, reg_root, freeze)
    if reg is None:
        if freeze is None:
            refuse("xstamp: xcal/freeze.py cannot be loaded ({}); name the folder with REG=<dir>".format(why))
        refuse("xstamp: no registration below {}: STAGE=xfreeze first".format(reg_root))
    if not os.path.isdir(reg):
        refuse("xstamp: registration folder {} not found".format(reg))
    if freeze is None:
        say("[!] xstamp: xcal/freeze.py cannot be loaded ({}): {} is stamped without verification".format(why, reg))
    else:
        verify_or_refuse("xstamp", freeze, reg)
        say("registration {}: verified against the code; stamping it".format(reg))
    return run_fg(["bash", script("xstamp", a.dry_run), reg], a.dry_run)


def training_config(ex):
    """(path as written in config/explore.yaml, absolute path) of the exploratory training config."""
    rel = str(ex.get("training_config") or "config/training_explore.yaml")
    return rel, code_path(rel)


def export_of(t, seed):
    """Absolute export (final.pt) of a training entry for one seed, or None."""
    if not t.get("export"):
        return None
    try:
        return os.path.normpath(R.under_root(str(t["export"]).format(seed=seed)))
    except (IndexError, KeyError, ValueError):
        return None


def stage_xtrain(a, ex):
    reg = registration_check("xtrain", ex, a.reg)
    if not R.registration_frozen():
        refuse("xtrain: registration.frozen is not true in config/analysis.yaml; run_train_cafr.sh trains only "
               "after it")
    rel, path = training_config(ex)
    try:
        tr = load_yaml(path)
    except (OSError, yaml.YAMLError) as e:
        refuse("xtrain: cannot read the training config {} ({}: {})".format(path, type(e).__name__, e))
    if not isinstance(tr, dict):
        refuse("xtrain: {} is not a mapping of training entries".format(path))
    entries = split_list(a.entries) or [str(e) for e in (ex.get("pilot_training") or [])]
    if not entries:
        refuse("xtrain: no training entries (ENTRIES=a,b or pilot_training in config/explore.yaml)")
    unknown = [e for e in entries if not isinstance(tr.get(e), dict)]
    if unknown:
        refuse("xtrain: {} not in {} (entries: {})".format(unknown, rel, sorted(tr)))
    try:
        seeds = [int(s) for s in split_list(a.seeds)] or [0]
    except ValueError:
        refuse("xtrain: SEEDS={!r} is not a comma list of integers".format(a.seeds))
    jobs = []
    for entry in entries:
        t = tr[entry]
        if t.get("host") != "cafr":
            refuse("xtrain: {} has host {!r}; x11 trains CAFR entries only ({})".format(entry, t.get("host"),
                                                                                      TRAIN_WRAPPER))
        listed = [int(s) for s in (t.get("seeds") or [])]
        bad = [s for s in seeds if s not in listed]
        if bad:
            refuse("xtrain: seeds {} are not listed for {} in {} ({})".format(bad, entry, rel, listed))
        for s in seeds:
            exp = export_of(t, s)
            if exp and os.path.isfile(exp) and os.path.isfile(exp + SIDECAR):
                say("xtrain: {} seed {} is done ({} with its sidecar); skipped".format(entry, s, exp))
                continue
            if exp and os.path.isfile(os.path.join(os.path.dirname(exp), "last.pt")):
                say("xtrain: {} seed {} resumes from {}".format(entry, s,
                                                               os.path.join(os.path.dirname(exp), "last.pt")))
            cmd = ["bash", code_path(TRAIN_WRAPPER), "--config", rel, "--entry", entry, "--seed", str(s)]
            jobs.append(R.Job("xtrain_{}_s{}".format(entry, s), cmd,
                              env=dict(ERA_ROOT=R.ERA_ROOT, BASE_PY=R.BASE_PY, P10_ROOT=R.P10_LOCAL), gpu=True))
    if not jobs:
        say("xtrain: nothing to do")
        return 0
    gpus = R.gpu_ids(a.gpus)
    if not a.dry_run:
        R.warn_shutdown()
    say("xtrain: {} job(s) under registration {}: {}".format(len(jobs), os.path.basename(reg), [j.name for j in jobs]))
    run_queue(jobs, gpus, a.per_gpu, a.dry_run, "explore training runs")
    if not a.dry_run:
        say("xtrain finished; next: STAGE=xprobe GPUS=... bash xscripts/x11.sh")
    return 0


def probe_cells(spec, ex):
    """Probe cells named by CELLS: '' or 'pilot' = every cell with group: pilot, 'all' = every cell, else a comma
    list of cells of config/explore.yaml (unknown names refused)."""
    cells = ex["cells"]
    if spec in ("", "pilot"):
        return [c for c, v in cells.items() if (v or {}).get("group") == "pilot"]
    if spec == "all":
        return list(cells)
    names = split_list(spec)
    bad = [c for c in names if c not in cells]
    if bad:
        refuse("xprobe: unknown probe cells {}; known: {}".format(bad, list(cells)))
    return names


def stage_xprobe(a, ex):
    reg = registration_check("xprobe", ex, a.reg)
    cells = probe_cells(a.cells, ex)
    gpus = R.gpu_ids(a.gpus)
    if not a.dry_run:
        R.warn_shutdown()
    want = roots(ex)["dumps"]
    root = guard.check_write(want, allow_existing=True) if a.dry_run else guard.makedirs(want)  # absolute real path
    jobs, ready = [], []
    for cell in cells:
        c = ex["cells"][cell] or {}
        ckpt = R.resolve_ckpt(cell)
        if ckpt is None:
            say("[!] {}: checkpoint not found (train it first)".format(cell))
            tr = c.get("training") or {}
            say("    looked for {}{}".format(c.get("ckpt"), "; STAGE=xtrain ENTRIES={} SEEDS={}".format(
                tr.get("entry"), tr.get("seed")) if tr.get("entry") else ""))
            continue
        why = R.not_ready(cell)
        if why:
            say("[!] xprobe: {} skipped: {}".format(cell, why))
            continue
        args = [str(x) for x in (c.get("args") or [])]
        need = arms_needing_sidecar(c.get("host"), args)
        if need and not os.path.isfile(ckpt + SIDECAR):
            say("[!] xprobe: {} skipped: {}{} not found (the probe runs {} only with the dropout sidecar of the "
                "weights)".format(cell, ckpt, SIDECAR, ",".join(need)))
            continue
        n = shard_count(os.path.join(root, cell))
        if n:
            say("xprobe: {} has {} shard(s) in {} already; the probe skips them".format(
                cell, n, os.path.join(root, cell)))
        jobs += R.jobs_for(cell, root, args, "xprobe")
        ready.append(cell)
    if not jobs:
        say("[!] xprobe: no probe cell can run; nothing started")
        return 0
    say("xprobe: {} job(s) for {} under registration {}, shards into {}".format(len(jobs), ready,
                                                                             os.path.basename(reg), root))
    run_queue(jobs, gpus, a.per_gpu, a.dry_run, "explore probes")
    if not a.dry_run:
        say("xprobe finished; next: STAGE=xcal bash xscripts/x11.sh")
    return 0


def analysis_cells_arg(spec, ex, stage):
    """The --cells value of xcal / xmon / xap (names of analysis_cells; unknown names refused), or None."""
    names = split_list(spec)
    if not names:
        return None
    bad = [c for c in names if c not in ex["analysis_cells"]]
    if bad:
        refuse("{}: unknown analysis cells {}; known: {}".format(stage, bad, list(ex["analysis_cells"])))
    return ",".join(names)


def stage_analysis(a, ex):
    """xcal, xaudit, xmon and xap: the CPU analysis scripts in the foreground of this process (x11.sh backgrounds
    it)."""
    stage = a.stage
    reg = registration_check(stage, ex, a.reg)
    workers = a.workers or default_workers()
    out = out_dir(ex, stage, a.tag)
    cmd = [R.BASE_PY, script(stage, a.dry_run)]
    if stage in ANALYSES_WITH_CELLS:
        cmd += ["--explore-config", a.explore_path]
    cmd += ["--criteria", CRITERIA, "--registration", reg, "--workers", str(workers), "--out", out]
    if stage in ANALYSES_WITH_CELLS:
        cells = analysis_cells_arg(a.cells, ex, stage)
        if cells:
            cmd += ["--cells", cells]
    elif a.cells:
        say("[!] xaudit: CELLS={} is ignored (the audit reads the raw PKU and DSEC test data)".format(a.cells))
    rc = run_fg(cmd, a.dry_run)
    if not a.dry_run:
        say("{} finished with exit code {}; results in {}".format(stage, rc, out))
    return rc


def resolve_result(spec, ex):
    """A result folder or file: absolute as given, else relative to the current folder when it exists there, else
    below $P11_ROOT/explore/results."""
    if os.path.isabs(spec) or os.path.exists(spec):
        return os.path.abspath(spec)
    return os.path.join(roots(ex)["results"], spec)


def stage_xgates(a, ex):
    reg = registration_check("xgates", ex, a.reg)
    cmd = [R.BASE_PY, script("xgates", a.dry_run), "--registration", reg, "--criteria", CRITERIA]
    if a.xcal:
        cmd += ["--xcal", resolve_result(a.xcal, ex)]
    if a.xaudit:
        cmd += ["--xaudit", resolve_result(a.xaudit, ex)]
    cmd += ["--out", out_dir(ex, "xgates", a.tag)]
    return run_fg(cmd, a.dry_run)


# ----------------------------------------------------------------------------------------------- xcheck
def compile_errors(folders):
    """(number of files, [(relpath, error)]) for every .py below the folders: the builtin compile() that py_compile
    uses, without writing .pyc files."""
    n, bad = 0, []
    for sub in folders:
        for path in sorted(glob.glob(os.path.join(CODE, sub, "**", "*.py"), recursive=True)):
            if "__pycache__" in path.split(os.sep):
                continue
            n += 1
            try:
                with open(path, "rb") as f:
                    compile(f.read(), path, "exec", dont_inherit=True)
            except (SyntaxError, ValueError) as e:
                bad.append((os.path.relpath(path, CODE), "{}: {}".format(type(e).__name__, e)))
    return n, bad


def complete_folders(paths, files):
    return [p for p in paths if all(os.path.isfile(os.path.join(p, *f.split("/"))) for f in files)]


def stage_xcheck(a):
    problems, notes, unparsed = [], [], []
    dry = a.dry_run

    def need(ok, msg):
        say(("ok   " if ok else "[!]  ") + msg)
        if not ok:
            problems.append(msg)

    def opt(ok, msg):
        say(("ok   " if ok else "opt  ") + msg)
        if not ok:
            notes.append(msg)

    def info(msg):
        say("     " + msg)

    need(os.path.isdir(R.P11_ROOT), "P11_ROOT {}".format(R.P11_ROOT))
    need(os.path.isfile(R.BASE_PY), "base python {} (x11.py and the analyses)".format(R.BASE_PY))
    # 1. code and configs
    n, bad = compile_errors(("xcal", "xscripts"))
    need(not bad, "py_compile of {} file(s) in xcal/ and xscripts/".format(n))
    for rel, err in bad:
        info("{}: {}".format(rel, err))
    for name in sorted(SCRIPTS):
        p = code_path(SCRIPTS[name])
        need(os.path.isfile(p), "{} script {}".format(name, SCRIPTS[name]))
    for sh in sorted(glob.glob(os.path.join(CODE, "xscripts", "*.sh"))):
        rel = os.path.relpath(sh, CODE)
        with open(sh, "rb") as f:
            need(b"\r" not in f.read(), "{}: LF line endings".format(rel))
        if dry:
            info("dry-run: bash -n {} not run".format(rel))
        elif shutil.which("bash"):
            try:
                code, text = R.run_capture(["bash", "-n", sh], timeout=60)
            except Exception as e:  # noqa: BLE001 - a timeout or an unusable bash is a row, not a crash
                code, text = 1, "{}: {}".format(type(e).__name__, e)
            need(code == 0, "bash -n {}{}".format(rel, "" if code == 0 else ": " + text.strip()[:200]))
        else:
            opt(False, "bash -n {}: no bash on PATH".format(rel))
    ex = None
    docs = {}
    for label, path in (("criteria", CRITERIA), ("explore", a.explore_path)):
        try:
            with open(path, "rb") as f:
                raw = f.read()
            docs[label] = yaml.safe_load(raw.decode("utf-8"))
            ok = isinstance(docs[label], dict)
            need(ok, "{} parses{}".format(path, " (schema {})".format(docs[label].get("schema")) if ok else
                                          ": not a YAML mapping"))
            need(b"\r" not in raw, "{}: LF line endings".format(path))
            if not ok:
                unparsed.append(path)
        except (OSError, UnicodeDecodeError, yaml.YAMLError) as e:
            need(False, "{} parses: {}: {}".format(path, type(e).__name__, str(e).splitlines()[0] if str(e) else ""))
            unparsed.append(path)
    if isinstance(docs.get("criteria"), dict):
        sch = docs["criteria"].get("schema")
        need(sch == CRITERIA_SCHEMA, "criteria schema {} (this code implements {}, contract version 3; the version-1 "
                                     "verdict comes from the frozen version-1 tree)".format(sch, CRITERIA_SCHEMA))
    if isinstance(docs.get("explore"), dict):
        ex = docs["explore"]
        for key in ("cells", "analysis_cells"):
            if not isinstance(ex.get(key), dict):
                need(False, "{}: {} is not a mapping".format(a.explore_path, key))
                unparsed.append(a.explore_path)
                ex = None
                break
    tr, tr_rel = None, None
    if ex is not None:
        tr_rel, tr_path = training_config(ex)
        try:
            with open(tr_path, "rb") as f:
                raw = f.read()
            tr = yaml.safe_load(raw.decode("utf-8"))
            ok = isinstance(tr, dict)
            need(ok, "{} parses{}".format(tr_path, " ({} entries)".format(len(tr)) if ok else ": not a YAML mapping"))
            need(b"\r" not in raw, "{}: LF line endings".format(tr_path))
            if not ok:
                unparsed.append(tr_path)
                tr = None
        except (OSError, UnicodeDecodeError, yaml.YAMLError) as e:
            need(False, "{} parses: {}: {}".format(tr_path, type(e).__name__, str(e).splitlines()[0] if str(e) else ""))
            unparsed.append(tr_path)
    if ex is not None:
        swap_cells(ex)
        rt = roots(ex)
        try:
            registered = set((load_yaml(CELLS_YAML) or {}).get("cells") or {})
        except (OSError, yaml.YAMLError):
            registered = set()
        clash = sorted(set(ex["cells"]) & registered)
        need(not clash, "probe cells of {} are not cells of config/cells.yaml{}".format(
            os.path.basename(a.explore_path), ": " + ", ".join(clash) if clash else ""))
        # 2. analysis cells
        for cell, v in ex["analysis_cells"].items():
            v = v or {}
            folder = os.path.join(os.path.normpath(R.under_root(v.get("dumps") or "dumps")), cell)
            k = shard_count(folder)
            want = EXPECTED_SHARDS.get(str(v.get("dataset")))
            msg = "analysis cell {} ({}, {}): {} shard(s) in {}{}".format(cell, v.get("dataset"), v.get("host"), k,
                                                                        folder, "" if want is None else
                                                                        " (expected {})".format(want))
            if cell in ex["cells"] and k == 0:
                opt(False, msg + " - not probed yet (STAGE=xprobe)")
            else:
                need(want is None or k == want, msg)
        # 3. probe cells: data, weights, sidecars, training exports
        for cell, c in ex["cells"].items():
            c = c or {}
            keys = [kk for kk in ("host", "dataset", "data", "ckpt", "args") if kk not in c]
            shape = isinstance(c.get("ckpt"), list) and isinstance(c.get("args"), list)
            need(not keys and shape and c.get("host") in ("cafr", "faod", "dagr"),
                 "probe cell {}: keys host, dataset, data, ckpt (list), args (list){}".format(
                     cell, " missing " + ", ".join(keys) if keys else ""))
            if keys or not shape:
                continue
            need(os.path.isdir(str(c["data"])), "probe cell {}: data {}".format(cell, c["data"]))
            ckpt = R.resolve_ckpt(cell)
            trn = c.get("training") or {}
            if ckpt is None and trn.get("entry"):
                opt(False, "probe cell {}: checkpoint {} not found - expected before STAGE=xtrain (entry {} seed "
                           "{})".format(cell, c["ckpt"], trn.get("entry"), trn.get("seed")))
            elif ckpt is None and c.get("host") == "dagr":
                opt(False, "probe cell {}: checkpoint {} not found - bash hosts/dagr/setup_env.sh downloads it (or "
                           "upload it there)".format(cell, c["ckpt"]))
            else:
                need(ckpt is not None, "probe cell {}: checkpoint {}".format(cell, ckpt or c["ckpt"]))
            need_sc = arms_needing_sidecar(c.get("host"), c["args"])
            if ckpt is not None and need_sc:
                need(os.path.isfile(ckpt + SIDECAR), "probe cell {}: dropout sidecar {}{} ({})".format(
                    cell, ckpt, SIDECAR, ",".join(need_sc)))
            if trn.get("entry") and tr is not None:
                t = tr.get(trn["entry"])
                exp = export_of(t, trn.get("seed", 0)) if isinstance(t, dict) else None
                same = exp is not None and any(os.path.normcase(os.path.abspath(str(p))) ==
                                               os.path.normcase(os.path.abspath(exp)) for p in c["ckpt"])
                need(same, "probe cell {}: reads the export of {} seed {} ({})".format(
                    cell, trn["entry"], trn.get("seed"), exp))
            k = shard_count(os.path.join(rt["dumps"], cell))
            if k:
                info("{}: {} shard(s) already in {}".format(cell, k, os.path.join(rt["dumps"], cell)))
        # 4. environments and trees, as scripts/p11.py checks them
        hosts = sorted({str((c or {}).get("host")) for c in ex["cells"].values()})
        if "faod" in hosts:
            need(os.path.isfile(R.FAOD_PY), "FAOD environment {}".format(R.FAOD_PY))
            need(R.tree_ready("faod"), "FAOD tree {} (bash hosts/faod/setup_tree.sh)".format(
                os.path.join(R.P11_ROOT, "faod_tree")))
            for cell, c in ex["cells"].items():
                if (c or {}).get("host") == "faod" and c.get("data"):
                    need(os.path.isdir(os.path.join(str(c["data"]), "test")), "{}: FAOD test split built".format(cell))
        if "cafr" in hosts:
            need(os.path.isfile(R.FRN_PY), "FRN environment {} (CAFR)".format(R.FRN_PY))
            need(R.tree_ready("cafr"), "CAFR tree {} (bash hosts/cafr/setup_tree.sh)".format(
                os.path.join(R.P11_ROOT, "cafr_tree")))
        if "dagr" in hosts:  # follow-up cell x_dagr_dsec; optional until the environment is built
            opt(os.path.isfile(R.DAGR_PY) and os.path.isfile(os.path.join(R.P11_ROOT, "envs", "dagr", "P11_DAGR_ENV")),
                "DAGr environment {} (bash hosts/dagr/setup_env.sh)".format(R.DAGR_PY))
        # 5. training entries of the pilot
        if tr is not None:
            for entry in [str(e) for e in (ex.get("pilot_training") or [])]:
                t = tr.get(entry)
                if not isinstance(t, dict):
                    need(False, "training entry {} in {}".format(entry, tr_rel))
                    continue
                init = t.get("init_file")
                init_path = os.path.normpath(R.under_root(str(init))) if init else None
                need(bool(init) and os.path.isfile(init_path),
                     "training entry {}: init_file {}".format(entry, init_path))
                for s in [int(x) for x in (t.get("seeds") or [0])][:1]:
                    exp = export_of(t, s)
                    if exp and os.path.isfile(exp) and os.path.isfile(exp + SIDECAR):
                        info("training {} seed {}: done ({})".format(entry, s, exp))
                    elif exp and os.path.isfile(os.path.join(os.path.dirname(exp), "last.pt")):
                        info("training {} seed {}: interrupted, resumes from last.pt".format(entry, s))
                    else:
                        info("training {} seed {}: not started ({})".format(entry, s, exp))
        # 6. registration
        freeze, why = load_freeze()
        if freeze is None:
            need(False, "xcal/freeze.py loads ({})".format(why))
        else:
            reg = freeze.newest(rt["registration"])
            if reg is None:
                opt(False, "registration: none below {} yet (STAGE=xfreeze, then STAGE=xstamp, before any pilot "
                           "run)".format(rt["registration"]))
            else:
                try:
                    ok, probs = freeze.verify(reg, CODE)
                except Exception as e:  # noqa: BLE001
                    ok, probs = False, ["verify failed: {}: {}".format(type(e).__name__, e)]
                need(ok, "registration {}: {}".format(reg, "verifies against the code" if ok else
                                                       "does not verify ({} problem(s))".format(len(probs))))
                for p in list(probs)[:20]:
                    info(str(p))
                tsr = os.path.join(reg, TOKEN)
                status = None
                fn = getattr(freeze, "stamp_status", None)
                if callable(fn):
                    try:
                        status = str(fn(reg))
                    except Exception as e:  # noqa: BLE001 - an unreadable token is a row, not a crash
                        status = "unreadable ({}: {})".format(type(e).__name__, e)
                if os.path.isfile(tsr):
                    need(status in (None, "ok"), "RFC 3161 token {}: present{}".format(
                        tsr, "" if status is None else " (stamp status {})".format(status)))
                else:
                    need(False, "RFC 3161 token {} missing: {} refuse until it exists; stamp it with {} ({}=1 "
                                "overrides; results are then not timestamped before the runs)".format(
                                    tsr, registered_stages(), STAMP_CMD, ALLOW_UNSTAMPED))
    if unstamped_allowed():
        say("[!]  {}=1 is set in this environment: the registered stages run on a registration without RFC 3161 "
            "token (their results cannot be described as timestamped before the runs)".format(ALLOW_UNSTAMPED))
    # 7. raw test data of the audit (xaudit)
    pku = [os.path.dirname(p) for p in glob.glob(os.path.join(PKU_SOD, "test", "*", "*", "DONE"))]
    need(len(complete_folders(pku, PKU_FILES)) == EXPECTED_SHARDS["pku"], "PKU-DAVIS-SOD test recordings in {}: {} "
         "with {} (expected {})".format(PKU_SOD, len(complete_folders(pku, PKU_FILES)), ", ".join(PKU_FILES),
                                        EXPECTED_SHARDS["pku"]))
    for split, want in sorted(DSEC_SEQS.items(), reverse=True):
        seqs = [p for p in glob.glob(os.path.join(DSEC_ROOT, split, "*")) if os.path.isdir(p)]
        k = len(complete_folders(seqs, DSEC_FILES))
        (need if split == "test" else opt)(k >= want, "DSEC {} sequences in {}: {} with events_2x.h5, tracks.npy and "
                                                      "timestamps.txt (expected {}{})".format(
            split, os.path.join(DSEC_ROOT, split), k, want,
            "" if split == "test" else "; xaudit --dsec-split test,train"))
    if dry:
        info("dry-run: the h5py/hdf5plugin import check of the base python was not run")
    else:
        try:
            code, text = R.run_capture([R.BASE_PY, "-c", "import h5py, hdf5plugin; print('h5py', h5py.__version__, "
                                                         "'hdf5plugin', hdf5plugin.version)"], timeout=120)
        except Exception as e:  # noqa: BLE001
            code, text = 1, str(e)
        need(code == 0, "base python imports h5py and hdf5plugin (xaudit reads the Blosc DSEC events): {}".format(
            text.strip().splitlines()[-1][:160] if text.strip() else ""))
    for tool in ("openssl", "curl", "sha256sum"):
        opt(shutil.which(tool) is not None, "{} for xstamp: {}".format(tool, shutil.which(tool)))
    # 8. machine
    disk = "/root/autodl-tmp" if os.path.isdir("/root/autodl-tmp") else R.P11_ROOT
    try:
        free_gb = shutil.disk_usage(disk).free / 1e9
    except OSError:
        free_gb = 0.0
    opt(free_gb > 20, "free disk on {}: {:.0f} GB (explore shards and two training runs need a few GB)".format(
        disk, free_gb))
    hits = R.auto_shutdown_procs()
    need(not hits, "no process with AUTO_SHUTDOWN=1{}".format(": " + ", ".join(p for p, _ in hits) if hits else ""))
    if dry:
        info("dry-run: nvidia-smi was not run")
    else:
        use = R.gpu_usage()
        if not use:
            opt(False, "GPUs: nvidia-smi lists none here")
        for g, u in sorted(use.items()):
            procs = ", ".join("{} pid {} {} MiB".format(p[2], p[0], p[1]) for p in u["procs"]) or "no process listed"
            info("GPU {}: {:.0f} MiB in use, {:.0f}% busy; {}".format(g, u["used_mb"], u["util"], procs))
    say("xcheck finished: {} item(s) to look at, {} optional item(s) open{}".format(
        len(problems), len(notes), "; configs that do not parse: " + ", ".join(unparsed) if unparsed else ""))
    return 1 if unparsed else 0


# ----------------------------------------------------------------------------------------------- main
def load_explore(path):
    """config/explore.yaml (or the self-test's copy); refused when unreadable or without cells / analysis_cells."""
    try:
        ex = load_yaml(path)
    except (OSError, yaml.YAMLError) as e:
        refuse("cannot read {} ({}: {})".format(path, type(e).__name__, e))
    if not isinstance(ex, dict) or not isinstance(ex.get("cells"), dict) or not isinstance(
            ex.get("analysis_cells"), dict):
        refuse("{} lacks the mappings cells and analysis_cells".format(path))
    return ex


STAGE_FUNCS = {"xfreeze": stage_xfreeze, "xstamp": stage_xstamp, "xtrain": stage_xtrain, "xprobe": stage_xprobe,
               "xcal": stage_analysis, "xaudit": stage_analysis, "xmon": stage_analysis, "xap": stage_analysis,
               "xbase": stage_analysis, "xgates": stage_xgates}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=STAGES)
    ap.add_argument("--gpus", default="", help="GPU ids for xtrain and xprobe (GPUS=0,1)")
    ap.add_argument("--cells", default="",
                    help="xprobe: pilot (default), all or probe cells; xcal/xmon/xap/xbase: analysis cells")
    ap.add_argument("--per-gpu", type=int, default=1, help="jobs per GPU (xtrain, xprobe)")
    ap.add_argument("--entries", default="", help="training entries (default: pilot_training of config/explore.yaml)")
    ap.add_argument("--seeds", default="", help="training seeds (default 0)")
    ap.add_argument("--workers", type=int, default=0,
                    help="workers of xcal/xaudit/xmon/xap/xbase (0: min(32, cpus - 4))")
    ap.add_argument("--reg", default="", help="registration folder (default: the newest explore/registration/xcal_*)")
    ap.add_argument("--xcal", default="", help="xgates: xcal result folder or xcal.json (default: the newest)")
    ap.add_argument("--xaudit", default="", help="xgates: xaudit result folder or xaudit.json (default: the newest)")
    ap.add_argument("--tag", default="",
                    help="results folder <kind>_<TAG>_<time> (xcal, xaudit, xmon, xap, xbase, xgates)")
    ap.add_argument("--supersede", default=os.environ.get("SUPERSEDE") or None,
                    help="xfreeze: reason for a new freeze when a registration exists (default: env SUPERSEDE)")
    ap.add_argument("--explore-config", default="", help="another explore config (local self-test only)")
    ap.add_argument("--dry-run", action="store_true", help="print the commands and job lists, start nothing")
    a = ap.parse_args(argv)
    del PLAN[:]
    if a.per_gpu < 1:
        refuse("--per-gpu must be at least 1")
    if a.workers < 0:
        refuse("--workers must be 0 (the default) or more")
    if a.tag and not NAME_RE.match(a.tag):
        refuse("TAG={!r}: letters, digits, '_', '.' and '-' only".format(a.tag))
    if a.explore_config and os.environ.get("P11_LOCAL_TEST") != "1":
        refuse("--explore-config is for the local self-test (P11_LOCAL_TEST=1); the server runs config/explore.yaml, "
               "which the registration freezes")
    a.explore_path = os.path.abspath(a.explore_config) if a.explore_config else EXPLORE_CONFIG
    a.supersede = (a.supersede or "").strip() or None
    say("stage {}{}; P11_ROOT {}; code {}; explore config {}".format(a.stage, " (dry run)" if a.dry_run else "",
                                                                     R.P11_ROOT, CODE, a.explore_path))
    if a.stage == "xcheck":
        return stage_xcheck(a)
    ex = load_explore(a.explore_path)
    swap_cells(ex)
    return STAGE_FUNCS[a.stage](a, ex)


if __name__ == "__main__":
    sys.exit(main())
