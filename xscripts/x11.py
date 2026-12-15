"""Launcher of the stages of the paper: freeze and time stamp of the criteria, the DAGr probe and the registered
analyses. Base environment; it only starts processes and writes no file itself (the scripts and probes write through
p11.guard; per-job logs go to $P11_ROOT/logs/job_<name>_<time>_<n>.log as in scripts/p11.py).

  python xscripts/x11.py xfreeze [--supersede "why"]  xscripts/xfreeze.py into $P11_ROOT/explore/registration/
  python xscripts/x11.py xstamp  [--reg DIR]          bash xscripts/xstamp.sh on the newest (or the named) registration
  python xscripts/x11.py xprobe  --gpus 0,1 [--cells a,b] [--per-gpu 1]
  python xscripts/x11.py xcal    [--cells a,b] [--workers N] [--tag T]
  python xscripts/x11.py xaudit  [--workers N] [--tag T]
  python xscripts/x11.py xap     [--cells a,b] [--workers N] [--tag T]
  python xscripts/x11.py xbase   [--cells a,b] [--workers N] [--tag T]
  python xscripts/x11.py xgates  [--xcal DIR] [--xaudit DIR] [--tag T]
  every stage: [--reg DIR] [--dry-run]; environment ALLOW_UNSTAMPED=1 lets xprobe..xgates run on a registration
  without RFC 3161 token (loud [!] warning: such results cannot be described as timestamped before the runs)

xscripts/x11.sh maps STAGE, GPUS, CELLS, PER_GPU, WORKERS, REG, XCAL, XAUDIT, TAG, SUPERSEDE and DRY=1 to these flags,
runs xfreeze, xstamp and xgates in the foreground (any stage with FG=1) and the others with nohup.

scripts/p11.py is imported as the module p11_runner (it reads the paths of config/cells.yaml and sets P11_ROOT at
import); its global CFG becomes {paths of cells.yaml, cells of config/explore.yaml}, so resolve_ckpt, not_ready,
probe_job, Job, run_jobs, gpu_ids and stop_on_failures serve the probe cells of config/explore.yaml.
Stages:
  xprobe  the DAGr cells of config/explore.yaml (default every one; CELLS names them) through hosts/dagr/run_dagr.sh
          into $P11_ROOT/explore/dumps/<cell>/<rec>.npz; a cell without checkpoint or DAGr environment is skipped
          with [!]. The probes of the other cells are not part of this repository: xprobe refuses them, and their
          outputs are in the released data archive.
  xcal, xaudit, xap, xbase  xscripts/<kind>_run.py --criteria config/xcal_criteria.yaml --registration <the
          verified folder> --workers N (default min(32, cpus - 4), at least 1) --out
          $P11_ROOT/explore/results/<kind>_[<TAG>_]<YYYYmmdd_HHMMSS>; xcal, xap and xbase also get --explore-config
          and --cells (when given; names of analysis_cells). xap: AP of stale-frame detections before and after the
          label-free box correction (xscripts/xap_run.py, xcal/aprec.py). xbase: the correction next to forecasting,
          a global trust, label oracles and a wrong internal delay, with paired per-recording tests
          (xscripts/xbase_run.py, xcal/baselines.py).
  xgates  xscripts/xgates_run.py --registration <folder> --criteria config/xcal_criteria.yaml [--xcal ..] [--xaudit ..]
          --out $P11_ROOT/explore/results/xgates_[<TAG>_]<YYYYmmdd_HHMMSS> (without --xcal/--xaudit: the newest).
Rules: every stage from xprobe on (xprobe, xcal, xaudit, xap, xbase, xgates) needs a registration folder (REG, default
the newest $P11_ROOT/explore/registration/xcal_*) that xcal.freeze.verify accepts against this code tree and that
carries its RFC 3161 token SHA256SUMS.tsr (verify checks that a present token carries the SHA-256 of SHA256SUMS);
otherwise it refuses with [!] (exit 1) before starting anything. A missing token is refused with the stamp command
(STAGE=xstamp bash xscripts/x11.sh); the environment variable ALLOW_UNSTAMPED=1 overrides that refusal only, with a
loud [!] warning that the results cannot be described as timestamped before the runs. xstamp refuses a folder that
does not verify (stamping it would timestamp a stale freeze). --dry-run applies every check and prints the commands
and job lists, starting nothing. --explore-config (another explore config) is for the local self-test only
(P11_LOCAL_TEST=1): a registered run uses config/explore.yaml, which the registration freezes. This tree implements
criteria version 2 (schema xcal.criteria.v2).
Status lines '[x11 HH:MM:SS] ...', refusals '[x11 HH:MM:SS] [!] ...' and exit 1; the exit code of a foreground script
is passed on. Python 3.8 compatible.
"""
import argparse
import glob
import importlib.util
import os
import re
import shlex
import sys
import time

import yaml

CODE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, CODE)


def _load_runner():
    """scripts/p11.py as the module p11_runner."""
    spec = importlib.util.spec_from_file_location("p11_runner", os.path.join(CODE, "scripts", "p11.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


R = _load_runner()
guard = R.guard

STAGES = ("xfreeze", "xstamp", "xprobe", "xcal", "xaudit", "xap", "xbase", "xgates")
REGISTERED = ("xprobe", "xcal", "xaudit", "xap", "xbase", "xgates")  # need a verified registration
ANALYSES_WITH_CELLS = ("xcal", "xap", "xbase")  # CPU analyses with analysis_cells (--explore-config, --cells)
PROBE_HOST = "dagr"  # the only probe that starts from this repository (hosts/dagr/run_dagr.sh)
EXPLORE_CONFIG = os.path.join(CODE, "config", "explore.yaml")
CRITERIA = os.path.join(CODE, "config", "xcal_criteria.yaml")
SCRIPTS = {"xfreeze": "xscripts/xfreeze.py", "xstamp": "xscripts/xstamp.sh", "xcal": "xscripts/xcal_run.py",
           "xaudit": "xscripts/xaudit_run.py", "xap": "xscripts/xap_run.py", "xbase": "xscripts/xbase_run.py",
           "xgates": "xscripts/xgates_run.py"}
DEFAULT_ROOTS = (("dumps", "explore/dumps"), ("results", "explore/results"), ("registration", "explore/registration"))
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
    """'xprobe, xcal, ... and xgates': the stages that need a verified, timestamped registration (REGISTERED)."""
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
    """Worker processes of the CPU analyses: min(32, cpu_count - 4), at least 1."""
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
            refuse("{}: {} is missing; nothing started".format(stage, path))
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
        PLAN.append(dict(kind="job", name=j.name, cmd=list(j.cmd), env=dict(j.env), gpus=list(gpus),
                         per_gpu=per_gpu))
    if dry:
        say("dry-run: {} job(s) on GPUs {} ({} per GPU), nothing started:".format(len(jobs), gpus, per_gpu))
        for j in jobs:
            env = " ".join("{}={}".format(k, v) for k, v in sorted(j.env.items()))
            say("dry-run: job {}{}: {}".format(j.name, " env " + env if env else "", qcmd(j.cmd)))
        return
    R.stop_on_failures(R.run_jobs(jobs, gpus, per_gpu), what)


# ----------------------------------------------------------------------------------------------- registration
def load_freeze():
    """(xcal.freeze module, None) or (None, why): the package import, else xcal/freeze.py by its path."""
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
    """The verified and timestamped registration folder of a stage that needs one;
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
               "before any run. Stamp it first: {} (then run this stage again). To run anyway, set {}=1; the "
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
        say("next, before any probe or analysis: {} (runs bash {} {}; only the SHA-256 of SHA256SUMS leaves "
            "the machine); {} refuse until {} exists".format(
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


def probe_cells(spec, ex):
    """Probe cells named by CELLS: '' = every DAGr cell of config/explore.yaml, else a comma list of its cells
    (unknown names and cells of other hosts refused)."""
    cells = ex["cells"]
    names = split_list(spec)
    if not names:
        return [c for c, v in cells.items() if (v or {}).get("host") == PROBE_HOST]
    bad = [c for c in names if c not in cells]
    if bad:
        refuse("xprobe: unknown probe cells {}; known: {}".format(bad, list(cells)))
    other = [c for c in names if (cells[c] or {}).get("host") != PROBE_HOST]
    if other:
        refuse("xprobe: the probe of {} is not part of this repository; its outputs are in the released data "
               "archive".format(", ".join(other)))
    return names


def stage_xprobe(a, ex):
    reg = registration_check("xprobe", ex, a.reg)
    cells = probe_cells(a.cells, ex)
    gpus = R.gpu_ids(a.gpus)
    want = roots(ex)["dumps"]
    root = guard.check_write(want, allow_existing=True) if a.dry_run else guard.makedirs(want)  # absolute real path
    jobs, ready = [], []
    for cell in cells:
        c = ex["cells"][cell] or {}
        ckpt = R.resolve_ckpt(cell)
        if ckpt is None:
            say("[!] {}: checkpoint not found (bash hosts/dagr/setup_env.sh downloads it)".format(cell))
            say("    looked for {}".format(c.get("ckpt")))
            continue
        why = R.not_ready(cell)
        if why:
            say("[!] xprobe: {} skipped: {}".format(cell, why))
            continue
        args = [str(x) for x in (c.get("args") or [])]
        n = shard_count(os.path.join(root, cell))
        if n:
            say("xprobe: {} has {} shard(s) in {} already; the probe skips them".format(
                cell, n, os.path.join(root, cell)))
        jobs.append(R.probe_job(cell, root, args, "xprobe"))
        ready.append(cell)
    if not jobs:
        say("[!] xprobe: no probe cell can run; nothing started")
        return 0
    say("xprobe: {} job(s) for {} under registration {}, shards into {}".format(len(jobs), ready,
                                                                             os.path.basename(reg), root))
    run_queue(jobs, gpus, a.per_gpu, a.dry_run, "probes")
    if not a.dry_run:
        say("xprobe finished; next: STAGE=xcal bash xscripts/x11.sh")
    return 0


def analysis_cells_arg(spec, ex, stage):
    """The --cells value of xcal / xap / xbase (names of analysis_cells; unknown names refused), or None."""
    names = split_list(spec)
    if not names:
        return None
    bad = [c for c in names if c not in ex["analysis_cells"]]
    if bad:
        refuse("{}: unknown analysis cells {}; known: {}".format(stage, bad, list(ex["analysis_cells"])))
    return ",".join(names)


def stage_analysis(a, ex):
    """xcal, xaudit, xap and xbase: the CPU analysis scripts in the foreground of this process (x11.sh backgrounds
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


STAGE_FUNCS = {"xfreeze": stage_xfreeze, "xstamp": stage_xstamp, "xprobe": stage_xprobe, "xcal": stage_analysis,
               "xaudit": stage_analysis, "xap": stage_analysis, "xbase": stage_analysis, "xgates": stage_xgates}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=STAGES)
    ap.add_argument("--gpus", default="", help="GPU ids for xprobe (GPUS=0,1)")
    ap.add_argument("--cells", default="",
                    help="xprobe: DAGr probe cells (default: every one); xcal/xap/xbase: analysis cells")
    ap.add_argument("--per-gpu", type=int, default=1, help="jobs per GPU (xprobe)")
    ap.add_argument("--workers", type=int, default=0,
                    help="workers of xcal/xaudit/xap/xbase (0: min(32, cpus - 4))")
    ap.add_argument("--reg", default="", help="registration folder (default: the newest explore/registration/xcal_*)")
    ap.add_argument("--xcal", default="", help="xgates: xcal result folder or xcal.json (default: the newest)")
    ap.add_argument("--xaudit", default="", help="xgates: xaudit result folder or xaudit.json (default: the newest)")
    ap.add_argument("--tag", default="",
                    help="results folder <kind>_<TAG>_<time> (xcal, xaudit, xap, xbase, xgates)")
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
        refuse("--explore-config is for the local self-test (P11_LOCAL_TEST=1); a registered run uses "
               "config/explore.yaml, which the registration freezes")
    a.explore_path = os.path.abspath(a.explore_config) if a.explore_config else EXPLORE_CONFIG
    a.supersede = (a.supersede or "").strip() or None
    say("stage {}{}; P11_ROOT {}; code {}; explore config {}".format(a.stage, " (dry run)" if a.dry_run else "",
                                                                     R.P11_ROOT, CODE, a.explore_path))
    ex = load_explore(a.explore_path)
    swap_cells(ex)
    return STAGE_FUNCS[a.stage](a, ex)


if __name__ == "__main__":
    sys.exit(main())
