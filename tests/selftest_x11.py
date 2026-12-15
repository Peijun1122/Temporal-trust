"""Self-test of the stage launcher: xscripts/x11.py
--dry-run for every stage with a temporary P11_ROOT and a temporary explore config, with no process started (p11.py's
run_jobs and run_cmd are recorders that a dry run must leave unused) and xcal.freeze replaced by a
stand-in, so the files of the other modules are not needed: the registration refusals (none, not verified, xcal.freeze
not loadable, no RFC 3161 token SHA256SUMS.tsr with the stamp command in the refusal), the ALLOW_UNSTAMPED=1 override
(every registered stage runs, with a loud warning; another value is refused), the command lines and flags of every
stage (the xap stage of xscripts/xap_run.py included), the DAGr probe command, the refusal of probe cells of other
hosts and the probe-cell skip rules (no checkpoint, no DAGr environment).
Then the real config/explore.yaml against what scripts/p11.py's probe_job, not_ready and resolve_ckpt read, against
config/cells.yaml (disjoint cells) and config/training_explore.yaml (exports of the fine-tunes), x11.py as a command
(refusal without a registration), bash -n of xscripts/x11.sh and xscripts/xstamp.sh, their refusals, xstamp.sh
--selftest and offline end-to-end time stamps against a local test authority (openssl ts -reply, curl file://):
granted, imprint ending in 0x00, wrong hash, wrong nonce, no reply, a token published meanwhile by another run (never
replaced). Shell parts print SKIP without a working bash (and openssl and curl).

Run: P11_LOCAL_TEST=1 python tests/selftest_x11.py <tmpdir>   (standard library and yaml; no detector, no torch)
"""
import sys

sys.dont_write_bytecode = True  # the imports below never write __pycache__ into the code tree

import contextlib  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import io  # noqa: E402
import os  # noqa: E402
import posixpath  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402

import yaml  # noqa: E402

CODE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
X11 = os.path.join(CODE, "xscripts", "x11.py")
X11_SH = os.path.join(CODE, "xscripts", "x11.sh")
XSTAMP = os.path.join(CODE, "xscripts", "xstamp.sh")
SERVER_ROOT = "/root/autodl-tmp/paper11"
X11_VARS = ("STAGE", "GPUS", "CELLS", "PER_GPU", "WORKERS", "REG", "XCAL", "XAUDIT", "TAG", "FG", "SUPERSEDE", "DRY",
            "TSA_URL", "ALLOW_UNSTAMPED")
FLAG_OF = (("GPUS", "gpus"), ("CELLS", "cells"), ("PER_GPU", "per-gpu"), ("WORKERS", "workers"), ("REG", "reg"),
           ("XCAL", "xcal"), ("XAUDIT", "xaudit"), ("TAG", "tag"), ("SUPERSEDE", "supersede"))
CAFR_ARGS = ["--stride", "2", "--ks", "1,2,3,4", "--arms", "sync,lag,withheld,events_withheld", "--batch", "8",
             "--dets"]
FAOD_ARGS = ["--mode", "persistent", "--stride", "1", "--ks", "1,2,3,4", "--arms", "sync,lag", "--batch", "32",
             "--dets"]
CAFR_ARGS_ST1 = ["--stride", "1"] + CAFR_ARGS[2:]  # the _st1 cells (stride 1, same weights)
DAGR_ARGS = ["--stride", "1", "--ks", "1,2,3", "--arms", "sync,lag", "--batch-k", "8", "--dets"]
DRY_CELLS = ("x_cafr_fix0_s0", "x_cafr_fix2_s0", "x_cafr_mix_s0", "x_faod_align_persist", "x_dagr_dsec")
SECTION2 = {  # probe cells: host, weights, data, args (probe_job adds --dataset pku for CAFR)
    "x_cafr_fix0_s0": ("cafr", SERVER_ROOT + "/runs/explore/cafr_pku_fix0_s0/final.pt", "/root/autodl-tmp/PKU_SOD",
                       CAFR_ARGS),
    "x_cafr_fix2_s0": ("cafr", SERVER_ROOT + "/runs/explore/cafr_pku_fix2_s0/final.pt", "/root/autodl-tmp/PKU_SOD",
                       CAFR_ARGS),
    "x_cafr_fix0_s0_st1": ("cafr", SERVER_ROOT + "/runs/explore/cafr_pku_fix0_s0/final.pt",
                           "/root/autodl-tmp/PKU_SOD", CAFR_ARGS_ST1),
    "x_cafr_fix2_s0_st1": ("cafr", SERVER_ROOT + "/runs/explore/cafr_pku_fix2_s0/final.pt",
                           "/root/autodl-tmp/PKU_SOD", CAFR_ARGS_ST1),
    "x_cafr_mix_s0": ("cafr", SERVER_ROOT + "/runs/cafr_pku_s0/final.pt", "/root/autodl-tmp/PKU_SOD", CAFR_ARGS),
    "x_dagr_dsec": ("dagr", SERVER_ROOT + "/weights/dagr/dagr_s_50.pth", "/root/autodl-tmp/DSEC", DAGR_ARGS),
    "x_faod_align_persist": ("faod", SERVER_ROOT + "/harness/external/faod_weights/pku_davis_sod.ckpt",
                             SERVER_ROOT + "/FAOD_data/PKU-DAVIS-SOD/freq_1.0_1.0", FAOD_ARGS),
}
ANALYSIS = {  # analysis cells: cell -> (dumps root, dataset, host)
    "x_cafr_fix0_s0": ("explore/dumps", "pku", "cafr"), "x_cafr_fix2_s0": ("explore/dumps", "pku", "cafr"),
    "x_cafr_fix0_s0_st1": ("explore/dumps", "pku", "cafr"), "x_cafr_fix2_s0_st1": ("explore/dumps", "pku", "cafr"),
    "x_dagr_dsec": ("explore/dumps", "dsec", "dagr"),
    "x_cafr_mix_s0": ("explore/dumps", "pku", "cafr"), "x_faod_align_persist": ("explore/dumps", "pku", "faod"),
    "faod_pku_align": ("dumps", "pku", "faod"), "faod_pku_ts": ("dumps", "pku", "faod"),
    "faod_pku_ts_persist": ("dumps", "pku", "faod"), "era_pku_s0": ("dumps", "pku", "era"),
    "era_dsec_hr": ("dumps", "dsec", "era"), "era_dsec_ctaa": ("dumps", "dsec", "era"),
    "era_dsec_noctaa": ("dumps", "dsec", "era"),
}
# confirmatory round (criteria confirm_v3): twelve CAFR cells, stride 1, group confirm
CONFIRM = dict(("x_cafr_fix%d_s%d_st1" % (k, s), SERVER_ROOT + "/runs/explore/cafr_pku_fix%d_s%d/final.pt" % (k, s))
               for k, seeds in ((0, (1, 2)), (1, (0, 1, 2)), (2, (1, 2)), (3, (0, 1, 2))) for s in seeds)
CONFIRM.update(("x_cafr_mix_s%d_st1" % s, SERVER_ROOT + "/runs/cafr_pku_s%d/final.pt" % s) for s in (1, 2))
SECTION2.update((c, ("cafr", ck, "/root/autodl-tmp/PKU_SOD", CAFR_ARGS_ST1)) for c, ck in CONFIRM.items())
ANALYSIS.update((c, ("explore/dumps", "pku", "cafr")) for c in CONFIRM)
# CAFR fine-tuned on DSEC-Det at fixed frame ages, group dsec, dataset dsec_det640
DSEC_ARGS = ["--labels", "dsecdet", "--labels-root", SERVER_ROOT + "/labels/dsecdet_frn", "--stride", "1", "--ks",
             "1,2,3", "--arms", "sync,lag,withheld,events_withheld", "--batch", "4", "--dets"]
# seeds 1 and 2 (replication)
DSEC_B = dict(("x_cafr_dsec_fix%d_s%d" % (k, sd), SERVER_ROOT + "/runs/explore/cafr_dsec_fix%d_s%d/final.pt"
               % (k, sd)) for k in (0, 1, 2) for sd in (0, 1, 2))
DSEC_B["x_cafr_dsec_fix1_s3"] = SERVER_ROOT + "/runs/explore/cafr_dsec_fix1_s3/final.pt"   # spare
SECTION2.update((c, ("cafr", ck, "/root/autodl-tmp/DSEC", DSEC_ARGS)) for c, ck in DSEC_B.items())
ANALYSIS.update((c, ("explore/dumps", "dsec640", "cafr")) for c in DSEC_B)
FAILS = []


def check(name, cond, info=""):
    info = str(info) if info not in ("", None) else ""
    if cond and len(info) > 120:  # a passing check needs no long diagnostics
        info = ""
    print(("PASS " if cond else "FAIL ") + name + ("  ({})".format(info) if info else ""))
    if not cond:
        FAILS.append(name)


def touch(path, text=""):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    return path


def write_bytes(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)
    return path


def read_bytes(path):
    with open(path, "rb") as f:
        return f.read()


def dump_yaml(path, doc):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        yaml.safe_dump(doc, f, sort_keys=False)
    return path


def norm(p):
    return os.path.normcase(os.path.realpath(os.path.abspath(str(p))))


def val(cmd, flag):
    return cmd[cmd.index(flag) + 1] if flag in cmd and cmd.index(flag) + 1 < len(cmd) else None


def fwd(p):
    """A path for bash (Git Bash on Windows understands C:/...)."""
    return os.path.abspath(p).replace("\\", "/")


def file_url(p):
    p = fwd(p)
    return "file://" + p if p.startswith("/") else "file:///" + p


def working_bash():
    """Path of a bash that runs (a WSL launcher without a distribution does not), or None."""
    bash = shutil.which("bash")
    if not bash:
        return None
    try:
        r = subprocess.run([bash, "-c", "exit 0"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return bash if r.returncode == 0 else None


def bash_syntax(bash, path, name):
    if bash is None:
        print("SKIP {}  (no working bash)".format(name))
        return
    with open(path, "rb") as f:
        text = f.read().replace(b"\r\n", b"\n")
    r = subprocess.run([bash, "-n", "-s"], input=text, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60)
    check(name, r.returncode == 0, r.stdout.decode("utf-8", "replace").strip()[:300])


def shell_env(**extra):
    env = {k: v for k, v in os.environ.items() if k not in X11_VARS}
    env.update(MSYS_NO_PATHCONV="1", MSYS2_ARG_CONV_EXCL="*")
    env.update(extra)
    return env


def run_bash(bash, args, env, timeout=180):
    r = subprocess.run([bash] + list(args), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, timeout=timeout)
    return r.returncode, r.stdout.decode("utf-8", "replace")


class FakeFreeze(object):
    """Stand-in for xcal.freeze: newest() returns .reg, verify() returns (.ok, .problems)."""

    def __init__(self):
        self.reg, self.ok, self.problems, self.calls = None, True, [], []

    def newest(self, out_root):
        self.calls.append(("newest", out_root))
        return self.reg

    def verify(self, reg_dir, code_root):
        self.calls.append(("verify", reg_dir, code_root))
        return self.ok, list(self.problems)


# ----------------------------------------------------------------------------------------------- setup
def setup(tmp):
    """Temporary P11_ROOT with the DAGr environment and a copy of config/explore.yaml cut to DRY_CELLS, with data and
    weights below tmp (every cell with its weights)."""
    root = os.path.join(tmp, "root")
    os.makedirs(root, exist_ok=True)
    touch(os.path.join(root, "envs", "dagr", "bin", "python"))
    py = touch(os.path.join(tmp, "bin", "python"))
    with open(os.path.join(CODE, "config", "explore.yaml"), encoding="utf-8") as f:
        ex = yaml.safe_load(f)
    # the dry runs below keep DRY_CELLS; every cell is checked in the real file against SECTION2 in main
    for cell in [c for c in ex["cells"] if c not in DRY_CELLS]:
        del ex["cells"][cell]
        ex["analysis_cells"].pop(cell, None)
    for cell, c in ex["cells"].items():
        c["data"] = os.path.join(tmp, "data", cell)
        os.makedirs(c["data"], exist_ok=True)
        c["ckpt"] = [os.path.join(tmp, "ckpt", cell, "weights.pt")]
        touch(c["ckpt"][0])
    ex_path = dump_yaml(os.path.join(tmp, "config", "explore.yaml"), ex)
    return root, py, ex, ex_path


def main(tmp):
    tmp = os.path.abspath(tmp)  # one separator style: x11.py normalizes the paths it builds (C:/x and C:\x on Windows)
    os.makedirs(tmp, exist_ok=True)
    root, py, ex, ex_path = setup(tmp)
    os.environ.update(P11_ROOT=root, P11_LOCAL_TEST="1", BASE_PYTHON=py)
    for v in ("P11_CONFIG_DIR", "ERA_ROOT") + X11_VARS:
        os.environ.pop(v, None)
    sys.path.insert(0, CODE)
    spec = importlib.util.spec_from_file_location("x11_under_test", X11)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    R = m.R
    check("import: x11.py loads scripts/p11.py as p11_runner with this P11_ROOT and the base python of BASE_PYTHON",
          norm(R.P11_ROOT) == norm(root) and R.BASE_PY == py and norm(R.CODE) == norm(CODE)
          and tuple(m.STAGES) == ("xfreeze", "xstamp", "xprobe", "xcal", "xaudit", "xap", "xbase", "xgates")
          and tuple(m.REGISTERED) == ("xprobe", "xcal", "xaudit", "xap", "xbase", "xgates"))
    used = {}

    def recorder(name, ret):
        def f(*args, **kw):
            used[name] = used.get(name, 0) + 1
            return ret
        return f
    R.run_jobs = recorder("run_jobs", {})
    R.run_cmd = recorder("run_cmd", 0)
    fake = FakeFreeze()
    real_load_freeze = m.load_freeze
    m.load_freeze = lambda: (fake, None)

    def call(argv):
        buf = io.StringIO()
        code = 0
        with contextlib.redirect_stdout(buf):
            try:
                code = m.main(argv)
            except SystemExit as e:
                code = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
        return code, buf.getvalue()

    X = ["--explore-config", ex_path]
    D = X + ["--dry-run"]
    crit = os.path.join(CODE, "config", "xcal_criteria.yaml")
    reg_root = os.path.join(root, "explore", "registration")
    results = os.path.join(root, "explore", "results")
    dumps_real = m.guard.check_write(os.path.join(root, "explore", "dumps"), allow_existing=True)

    # ---------------------------------------------------------------- registration refusals (dry runs)
    refused = {}
    for st in m.REGISTERED:
        extra = ["--gpus", "0"] if st == "xprobe" else []
        code, out = call([st] + D + extra)
        refused[st] = (code, out, list(m.PLAN))
    check("registration: every stage from xprobe on refuses without a registration folder, before any job",
          all(c == 1 and "[!]" in o and "no registration below" in o and "nothing started" in o and not p
              for c, o, p in refused.values()), {k: v[0] for k, v in refused.items()})
    check("registration: the newest folder is looked up below $P11_ROOT/explore/registration",
          norm(reg_root) in {norm(x[1]) for x in fake.calls if x[0] == "newest"})
    regdir = os.path.join(reg_root, "xcal_20261127_101500")
    os.makedirs(regdir, exist_ok=True)
    fake.reg, fake.ok, fake.problems = regdir, False, ["changed: xcal/timing.py (differs from CODE_SHA256)",
                                                       "extra: xscripts/new_helper.py (not in CODE_SHA256)"]
    res = [call([st] + D + (["--gpus", "0"] if st == "xprobe" else [])) for st in ("xprobe", "xcal")]
    check("registration: xprobe and xcal refuse a registration that does not verify, listing the problems",
          all(c == 1 and "does not verify" in o and "changed: xcal/timing.py" in o and "extra: xscripts/new_helper.py"
              in o for c, o in res) and not m.PLAN, [c for c, _ in res])
    check("registration: verify() is called with the folder and this code root",
          ("verify", regdir, m.CODE) in fake.calls)
    m.load_freeze = lambda: (None, "ImportError: No module named 'xcal.freeze'")
    code, out = call(["xcal"] + D)
    check("registration: xcal.freeze that cannot be loaded means no verified registration (refused)",
          code == 1 and "cannot be loaded" in out and "ImportError" in out and not m.PLAN, out[-300:])
    m.load_freeze = lambda: (fake, None)
    code, out = call(["xcal"] + D + ["--reg", os.path.join(reg_root, "xcal_missing")])
    check("registration: REG naming a missing folder is refused", code == 1 and "not found" in out, out[-200:])
    fake.ok, fake.problems = True, []

    # ---------------------------------------------------------------- RFC 3161 token
    token = os.path.join(regdir, "SHA256SUMS.tsr")

    def staged(st, env_value=None):
        if env_value is None:
            os.environ.pop("ALLOW_UNSTAMPED", None)
        else:
            os.environ["ALLOW_UNSTAMPED"] = env_value
        try:
            code_, out_ = call([st] + D + (["--gpus", "0"] if st == "xprobe" else []))
        finally:
            os.environ.pop("ALLOW_UNSTAMPED", None)
        return code_, out_, list(m.PLAN)
    unstamped = {st: staged(st) for st in m.REGISTERED}
    check("token: every stage from xprobe on refuses a verified registration without SHA256SUMS.tsr, naming the stamp "
          "command, before any job", all(c == 1 and "[!]" in o and "no RFC 3161 token" in o and
                                         "STAGE=xstamp bash xscripts/x11.sh" in o and "ALLOW_UNSTAMPED=1" in o
                                         and "nothing started" in o and not p for c, o, p in unstamped.values()),
          {k: v[0] for k, v in unstamped.items()})
    allowed = {st: staged(st, "1") for st in m.REGISTERED}
    check("token: ALLOW_UNSTAMPED=1 lets every registered stage run (dry run) with a loud [!] warning that the results "
          "cannot be described as timestamped", all(c == 0 and p and o.count("[!]") >= 4 and
                                                    "CANNOT be described as timestamped before the runs" in o
                                                    and "STAGE=xstamp bash xscripts/x11.sh" in o
                                                    for c, o, p in allowed.values()),
          {k: (v[0], len(v[2])) for k, v in allowed.items()})
    other = [staged("xcal", v)[0] for v in ("0", "yes", "true", " 1")]
    check("token: only ALLOW_UNSTAMPED=1 overrides ('0', 'yes', 'true', ' 1' are refused)", other == [1, 1, 1, 1],
          other)
    c_ap, o_ap, p_ap = unstamped["xap"]
    c_ap1, o_ap1, p_ap1 = allowed["xap"]
    check("xap: refused on a verified registration without SHA256SUMS.tsr (stamp command named, nothing started); "
          "ALLOW_UNSTAMPED=1 runs it with the warning", c_ap == 1 and "xap: registration" in o_ap
          and "no RFC 3161 token" in o_ap and "STAGE=xstamp bash xscripts/x11.sh" in o_ap and not p_ap and c_ap1 == 0
          and len(p_ap1) == 1 and "CANNOT be described as timestamped" in o_ap1, o_ap[-300:])
    touch(token, "token")  # from here on the registration is stamped

    # ---------------------------------------------------------------- xprobe
    code, out = call(["xprobe"] + D + ["--gpus", "0"])
    jobs = [p for p in m.PLAN if p["kind"] == "job"]
    cd = ex["cells"]["x_dagr_dsec"]
    want_dagr = ["bash", os.path.join(CODE, "hosts", "dagr", "run_dagr.sh"), "--cell", "x_dagr_dsec", "--ckpt",
                 cd["ckpt"][0], "--data", cd["data"], "--out", dumps_real] + DAGR_ARGS
    check("xprobe: by default every DAGr cell, one job 'bash hosts/dagr/run_dagr.sh --cell --ckpt --data --out' into "
          "$P11_ROOT/explore/dumps (absolute real path) with the cell's args unchanged and BASE_PY in its environment",
          code == 0 and [j["name"] for j in jobs] == ["xprobe_x_dagr_dsec"] and jobs[0]["cmd"] == want_dagr
          and jobs[0]["env"] == dict(BASE_PY=py) and jobs[0]["gpus"] == [0] and jobs[0]["per_gpu"] == 1,
          jobs[0]["cmd"] if jobs else out[-400:])
    check("xprobe: the verified registration's RFC 3161 token is reported (no override warning)",
          "RFC 3161 token SHA256SUMS.tsr present" in out and "CANNOT be described" not in out)
    check("xprobe: a dry run creates no folder (explore/dumps, logs)",
          not os.path.exists(os.path.join(root, "explore", "dumps")) and not os.path.exists(os.path.join(root, "logs")))
    refusals = [call(["xprobe"] + D + ["--gpus", "0", "--cells", cells_]) + (list(m.PLAN),) for cells_ in (
        "x_cafr_mix_s0", "x_dagr_dsec,x_faod_align_persist")]
    check("xprobe: a cell of another host is refused in one sentence (probe not in this repository, outputs in the "
          "released data archive), before any job",
          all(c == 1 and "the probe of" in o and "is not part of this repository; its outputs are in the released "
              "data archive" in o and not p for c, o, p in refusals)
          and "x_faod_align_persist" in refusals[1][1], [r[0] for r in refusals])
    os.rename(cd["ckpt"][0], cd["ckpt"][0] + ".aside")
    code, out = call(["xprobe"] + D + ["--gpus", "0", "--cells", "x_dagr_dsec"])
    os.rename(cd["ckpt"][0] + ".aside", cd["ckpt"][0])
    check("xprobe: a cell without checkpoint is skipped with '[!] <cell>: checkpoint not found'; nothing started "
          "(exit 0)", code == 0 and "[!] x_dagr_dsec: checkpoint not found" in out and not m.PLAN
          and "nothing started" in out, out[-300:])
    dagr_py = os.path.join(root, "envs", "dagr", "bin", "python")
    os.rename(dagr_py, dagr_py + ".aside")
    code, out = call(["xprobe"] + D + ["--gpus", "0"])
    os.rename(dagr_py + ".aside", dagr_py)
    check("xprobe: without the DAGr environment the cell is skipped", code == 0 and not m.PLAN
          and "x_dagr_dsec skipped: no DAGr environment" in out, out[-300:])
    os.makedirs(os.path.join(root, "explore", "dumps", "x_dagr_dsec"))
    for i in range(3):
        touch(os.path.join(root, "explore", "dumps", "x_dagr_dsec", "rec{}.npz".format(i)))
    touch(os.path.join(root, "explore", "dumps", "x_dagr_dsec", ".rec9.npz.123.tmp"))
    code, out = call(["xprobe"] + D + ["--gpus", "0", "--cells", "x_dagr_dsec", "--per-gpu", "2"])
    check("xprobe: existing shards are reported (the probe skips them); PER_GPU reaches the queue",
          code == 0 and "has 3 shard(s)" in out and m.PLAN and m.PLAN[0]["per_gpu"] == 2, out[-300:])
    code1, _ = call(["xprobe"] + D + ["--gpus", "0", "--cells", "x_nope"])
    code, out = call(["xprobe"] + D)
    check("xprobe: unknown cells and missing GPUS are refused", code1 == 1 and code == 1 and "GPUS" in out)

    # ---------------------------------------------------------------- xcal, xaudit, xap, xbase, xgates
    code, out = call(["xcal"] + D + ["--workers", "3", "--tag", "t1", "--cells", "x_cafr_fix2_s0,era_pku_s0"])
    cmd = m.PLAN[0]["cmd"] if m.PLAN else []
    outdir = val(cmd, "--out") or ""
    check("xcal: base python, xscripts/xcal_run.py, --explore-config, --criteria, --registration, --workers, --cells",
          code == 0 and len(m.PLAN) == 1 and cmd[:2] == [py, os.path.join(CODE, "xscripts", "xcal_run.py")]
          and val(cmd, "--explore-config") == ex_path and val(cmd, "--criteria") == crit
          and val(cmd, "--registration") == regdir and val(cmd, "--workers") == "3"
          and val(cmd, "--cells") == "x_cafr_fix2_s0,era_pku_s0", cmd)
    check("xcal: --out $P11_ROOT/explore/results/xcal_<TAG>_<YYYYmmdd_HHMMSS>, not created by the dry run",
          norm(os.path.dirname(outdir)) == norm(results)
          and re.match(r"^xcal_t1_\d{8}_\d{6}$", os.path.basename(outdir)) is not None
          and not os.path.exists(results), outdir)
    code, out = call(["xcal"] + D)
    cmd = m.PLAN[0]["cmd"] if m.PLAN else []
    check("xcal: default workers min(32, cpus - 4) (at least 1), no --cells, results folder xcal_<time>",
          code == 0 and val(cmd, "--workers") == str(max(1, min(32, (os.cpu_count() or 1) - 4)))
          and "--cells" not in cmd and re.match(r"^xcal_\d{8}_\d{6}$", os.path.basename(val(cmd, "--out") or ""))
          is not None, cmd)
    code, out = call(["xcal"] + D + ["--cells", "x_nope"])
    check("xcal: unknown analysis cells are refused", code == 1 and "unknown analysis cells" in out)
    code, out = call(["xaudit"] + D + ["--workers", "5"])
    cmd = m.PLAN[0]["cmd"] if m.PLAN else []
    check("xaudit: xscripts/xaudit_run.py --criteria --registration --workers --out xaudit_<time> (no --cells, no "
          "--explore-config)", code == 0 and cmd[:2] == [py, os.path.join(CODE, "xscripts", "xaudit_run.py")]
          and val(cmd, "--workers") == "5" and val(cmd, "--registration") == regdir and val(cmd, "--criteria") == crit
          and "--cells" not in cmd and "--explore-config" not in cmd
          and re.match(r"^xaudit_\d{8}_\d{6}$", os.path.basename(val(cmd, "--out") or "")) is not None, cmd)
    code, out = call(["xap"] + D + ["--cells", "x_faod_align_persist,era_pku_s0", "--workers", "4", "--tag", "a1"])
    cmd = m.PLAN[0]["cmd"] if m.PLAN else []
    outdir = val(cmd, "--out") or ""
    check("xap: base python, xscripts/xap_run.py with --explore-config, --criteria, --registration, --workers, --out "
          "xap_<TAG>_<time> and --cells (one command, as xcal)",
          code == 0 and len(m.PLAN) == 1 and m.PLAN[0]["kind"] == "cmd"
          and cmd[:2] == [py, os.path.join(CODE, "xscripts", "xap_run.py")]
          and val(cmd, "--explore-config") == ex_path and val(cmd, "--criteria") == crit
          and val(cmd, "--registration") == regdir and val(cmd, "--workers") == "4"
          and val(cmd, "--cells") == "x_faod_align_persist,era_pku_s0"
          and norm(os.path.dirname(outdir)) == norm(results)
          and re.match(r"^xap_a1_\d{8}_\d{6}$", os.path.basename(outdir)) is not None
          and not os.path.exists(results), cmd)
    code, out = call(["xap"] + D)
    cmd = m.PLAN[0]["cmd"] if m.PLAN else []
    check("xap: default workers min(32, cpus - 4) (at least 1), no --cells, results folder xap_<time>",
          code == 0 and val(cmd, "--workers") == str(max(1, min(32, (os.cpu_count() or 1) - 4)))
          and "--cells" not in cmd and val(cmd, "--explore-config") == ex_path
          and re.match(r"^xap_\d{8}_\d{6}$", os.path.basename(val(cmd, "--out") or "")) is not None, cmd)
    code, out = call(["xap"] + D + ["--cells", "x_nope"])
    check("xap: unknown analysis cells are refused", code == 1 and "unknown analysis cells" in out and not m.PLAN)
    code, out = call(["xbase"] + D + ["--cells", "x_faod_align_persist,era_pku_s0", "--workers", "3", "--tag", "b1"])
    cmd = m.PLAN[0]["cmd"] if m.PLAN else []
    outdir = val(cmd, "--out") or ""
    check("xbase: base python, xscripts/xbase_run.py with --explore-config, --criteria, --registration, --workers, "
          "--out xbase_<TAG>_<time> and --cells (one command, as xap)",
          code == 0 and len(m.PLAN) == 1 and m.PLAN[0]["kind"] == "cmd"
          and cmd[:2] == [py, os.path.join(CODE, "xscripts", "xbase_run.py")]
          and val(cmd, "--explore-config") == ex_path and val(cmd, "--criteria") == crit
          and val(cmd, "--registration") == regdir and val(cmd, "--workers") == "3"
          and val(cmd, "--cells") == "x_faod_align_persist,era_pku_s0"
          and norm(os.path.dirname(outdir)) == norm(results)
          and re.match(r"^xbase_b1_\d{8}_\d{6}$", os.path.basename(outdir)) is not None, cmd)
    code, out = call(["xgates"] + D)
    cmd = m.PLAN[0]["cmd"] if m.PLAN else []
    check("xgates: xscripts/xgates_run.py --registration --criteria --out xgates_<time>; newest results without "
          "XCAL/XAUDIT", code == 0 and cmd[:2] == [py, os.path.join(CODE, "xscripts", "xgates_run.py")]
          and val(cmd, "--registration") == regdir and val(cmd, "--criteria") == crit and "--xcal" not in cmd
          and "--xaudit" not in cmd and re.match(r"^xgates_\d{8}_\d{6}$", os.path.basename(val(cmd, "--out") or ""))
          is not None, cmd)
    xc = os.path.join(results, "xcal_20261128_120000")
    code, out = call(["xgates"] + D + ["--xcal", xc, "--xaudit", "xaudit_20261128_130000"])
    cmd = m.PLAN[0]["cmd"] if m.PLAN else []
    check("xgates: --xcal and --xaudit when set (a bare folder name is taken below explore/results)",
          code == 0 and val(cmd, "--xcal") == xc and norm(val(cmd, "--xaudit") or "") == norm(
              os.path.join(results, "xaudit_20261128_130000")), cmd)

    # ---------------------------------------------------------------- xfreeze, xstamp
    fake.reg = None
    code, out = call(["xfreeze"] + D)
    cmd = m.PLAN[0]["cmd"] if m.PLAN else []
    check("xfreeze: base python xscripts/xfreeze.py --out-root $P11_ROOT/explore/registration (no registration "
          "needed), then the xstamp step", code == 0 and len(cmd) == 4 and cmd[:3] == [
              py, os.path.join(CODE, "xscripts", "xfreeze.py"), "--out-root"] and norm(cmd[3]) == norm(reg_root)
          and "STAGE=xstamp" in out, cmd)
    fake.reg = regdir
    code, out = call(["xfreeze"] + D + ["--supersede", "criteria typo fixed"])
    cmd = m.PLAN[0]["cmd"] if m.PLAN else []
    check("xfreeze: --supersede passes the reason", code == 0 and cmd[-2:] == ["--supersede", "criteria typo fixed"])
    os.environ["SUPERSEDE"] = "reason from the environment"
    code, out = call(["xfreeze"] + D)
    os.environ.pop("SUPERSEDE", None)
    cmd = m.PLAN[0]["cmd"] if m.PLAN else []
    check("xfreeze: SUPERSEDE in the environment passes the reason",
          code == 0 and cmd[-2:] == ["--supersede", "reason from the environment"])
    code, out = call(["xfreeze"] + D)
    check("xfreeze: with a registration and no reason it warns that xfreeze.py refuses a second freeze",
          code == 0 and "exists already" in out and "--supersede" not in (m.PLAN[0]["cmd"] if m.PLAN else []))
    code, out = call(["xstamp"] + D)
    cmd = m.PLAN[0]["cmd"] if m.PLAN else []
    check("xstamp: bash xscripts/xstamp.sh <newest registration>, verified first",
          code == 0 and cmd == ["bash", os.path.join(CODE, "xscripts", "xstamp.sh"), regdir]
          and ("verify", regdir, m.CODE) in fake.calls, cmd)
    other = os.path.join(reg_root, "xcal_20261127_090000")
    os.makedirs(other, exist_ok=True)
    code, out = call(["xstamp"] + D + ["--reg", "xcal_20261127_090000"])
    cmd = m.PLAN[0]["cmd"] if m.PLAN else []
    check("xstamp: REG as a folder name below the registration root",
          code == 0 and cmd and norm(cmd[-1]) == norm(other))
    fake.ok, fake.problems = False, ["changed: config/explore.yaml (differs from the frozen copy)"]
    code, out = call(["xstamp"] + D)
    check("xstamp: a registration that does not verify is not stamped", code == 1 and "does not verify" in out
          and not m.PLAN and "move it aside" not in out)
    fake.problems = ["changed: SHA256SUMS.tsr does not carry the SHA-256 of SHA256SUMS"]
    code, out = call(["xcal"] + D)
    check("registration: a token that does not match gets the hint to move it aside and stamp again",
          code == 1 and "move it aside (mv SHA256SUMS.tsr SHA256SUMS.tsr.bad" in out and not m.PLAN)
    fake.ok, fake.problems, fake.reg = True, [], None
    code, out = call(["xstamp"] + D)
    check("xstamp: without registration refused", code == 1 and "STAGE=xfreeze first" in out and not m.PLAN)
    fake.reg = regdir

    # ---------------------------------------------------------------- general refusals
    os.environ["P11_LOCAL_TEST"] = "0"
    code, out = call(["xcal"] + D)
    os.environ["P11_LOCAL_TEST"] = "1"
    check("main: --explore-config is refused outside the local self-test", code == 1 and "local self-test" in out)
    codes = [call(["xcal"] + D + extra)[0] for extra in (["--tag", "a b"], ["--workers", "-1"], ["--per-gpu", "0"])]
    check("main: a bad TAG, negative WORKERS and PER_GPU < 1 are refused", codes == [1, 1, 1], codes)
    bad_ex = touch(os.path.join(tmp, "config", "explore_bad.yaml"), "cells: [\n")
    code, out = call(["xcal", "--explore-config", bad_ex, "--dry-run"])
    check("main: an explore config that does not parse is refused", code == 1 and "cannot read" in out)
    check("dry runs started nothing (run_jobs and run_cmd unused)",
          not used, used)

    # ---------------------------------------------------------------- the real config/explore.yaml
    raw = read_bytes(os.path.join(CODE, "config", "explore.yaml"))
    real = yaml.safe_load(raw.decode("utf-8"))
    check("explore.yaml: LF only; schema, roots, cells and analysis_cells and no other key",
          b"\r" not in raw and real.get("schema") == "xcal.explore.v1"
          and real.get("roots") == {"dumps": "explore/dumps", "results": "explore/results",
                                    "registration": "explore/registration"}
          and sorted(real) == ["analysis_cells", "cells", "roots", "schema"], sorted(real))
    cells = real.get("cells") or {}
    keys_ok = []
    for cell, c in cells.items():
        ok = (isinstance(c, dict) and ((c.get("host") in ("cafr", "faod") and c.get("dataset") == "pku")
                                       or (c.get("host") == "cafr" and c.get("dataset") == "dsec_det640")
                                       or (c.get("host") == "dagr" and c.get("dataset") == "dsec_dagr"))
              and isinstance(c.get("data"), str) and c["data"].startswith("/")
              and isinstance(c.get("ckpt"), list) and c["ckpt"] and all(isinstance(p, str) and p.startswith("/")
                                                                        for p in c["ckpt"])
              and isinstance(c.get("args"), list) and all(isinstance(x, str) for x in c["args"]))
        keys_ok.append((cell, ok))
    check("explore.yaml: every probe cell has host, dataset, absolute data, ckpt list of absolute paths and args as "
          "strings (what probe_job, not_ready and resolve_ckpt read)",
          keys_ok and all(ok for _, ok in keys_ok), [c for c, ok in keys_ok if not ok])
    sec2 = {cell: (c.get("host"), c.get("ckpt"), c.get("data"), c.get("args")) for cell, c in cells.items()}
    check("explore.yaml: the probe cells with their weights, data and args",
          sec2 == {cell: (h, [ck], d, a) for cell, (h, ck, d, a) in SECTION2.items()}, sec2)
    conf_tr = all((cells.get(c) or {}).get("training") == ({"entry": "cafr_pku_" + c.split("_")[2],
                                                           "seed": int(c.split("_")[3][1:])}
                                                          if "_fix" in c else None) for c in CONFIRM)
    check("explore.yaml: every probe cell is in group pilot (the confirmatory cells in group confirm, naming their "
          "entry and seed; mix without); fix0/fix2 name their training entry and seed 0",
          all(c.get("group") == ("confirm" if cell in CONFIRM else "dsec" if cell in DSEC_B else "pilot")
              for cell, c in cells.items()) and conf_tr
          and cells["x_cafr_fix0_s0"].get("training") == {"entry": "cafr_pku_fix0", "seed": 0}
          and cells["x_cafr_fix2_s0"].get("training") == {"entry": "cafr_pku_fix2", "seed": 0}
          and not cells["x_cafr_mix_s0"].get("training") and not cells["x_faod_align_persist"].get("training"))
    with open(os.path.join(CODE, "config", "cells.yaml"), encoding="utf-8") as f:
        registered = (yaml.safe_load(f) or {}).get("cells") or {}
    check("explore.yaml: the probe cells are disjoint from config/cells.yaml (no registered cell name reused)",
          not set(cells) & set(registered), sorted(set(cells) & set(registered)))
    an = real.get("analysis_cells") or {}
    check("explore.yaml: analysis_cells as expected (the cells read from dumps/ exist in config/cells.yaml)",
          {k: (v.get("dumps"), v.get("dataset"), v.get("host")) for k, v in an.items()} == ANALYSIS
          and all(k in registered for k, v in ANALYSIS.items() if v[0] == "dumps") and set(cells) <= set(an))
    saved_cfg, saved_rc = R.CFG, R.resolve_ckpt
    R.CFG = {"paths": saved_cfg["paths"], "cells": cells}
    R.resolve_ckpt = lambda cell: R.CFG["cells"][cell]["ckpt"][0]
    out_root = SERVER_ROOT + "/explore/dumps"
    host, ck, data, args = SECTION2["x_dagr_dsec"]
    others = [c for c in cells if c != "x_dagr_dsec"]
    refused = []
    try:
        j = R.probe_job("x_dagr_dsec", out_root, cells["x_dagr_dsec"]["args"], "xprobe")
        for cell in others:
            try:
                R.probe_job(cell, out_root, cells[cell]["args"], "xprobe")
            except ValueError:
                refused.append(cell)
    finally:
        R.CFG, R.resolve_ckpt = saved_cfg, saved_rc
    check("explore.yaml: p11.py's probe_job builds the probe command of x_dagr_dsec (bash hosts/dagr/run_dagr.sh, "
          "args unchanged, env BASE_PY)",
          j.cmd == ["bash", os.path.join(CODE, "hosts", "dagr", "run_dagr.sh"), "--cell", "x_dagr_dsec", "--ckpt", ck,
                    "--data", data, "--out", out_root] + args and j.name == "xprobe_x_dagr_dsec"
          and j.env == dict(BASE_PY=R.BASE_PY), j.cmd)
    check("explore.yaml: x_dagr_dsec is the only DAGr cell; probe_job refuses every cell of another host",
          [c for c, v in cells.items() if v.get("host") == "dagr"] == ["x_dagr_dsec"] and refused == others,
          sorted(set(others) - set(refused)))
    trp = os.path.join(CODE, "config", "training_explore.yaml")
    if os.path.isfile(trp):
        with open(trp, encoding="utf-8") as f:
            tre = yaml.safe_load(f) or {}
        links, named = [], set()
        for cell, c in cells.items():
            t = c.get("training") or {}
            if t.get("entry"):
                named.add(t["entry"])
                e = tre.get(t["entry"]) or {}
                exp = posixpath.join(SERVER_ROOT, str(e.get("export", "")).format(seed=t.get("seed", 0)))
                links.append(e.get("host") == "cafr"
                             and int(t.get("seed", 0)) in [int(s) for s in e.get("seeds") or []] and c["ckpt"] == [exp])
        check("explore.yaml: every cell with a training entry reads the export of that entry and seed in "
              "config/training_explore.yaml (host cafr, seed listed)", links and all(links), links)
        check("config/training_explore.yaml: exactly the entries that the cells of explore.yaml name",
              set(tre) == named, sorted(set(tre) ^ named))
    else:
        print("SKIP explore.yaml vs config/training_explore.yaml  (file missing)")

    # ---------------------------------------------------------------- x11.py as a command (no stand-ins)
    root_cli = os.path.join(tmp, "root_cli")
    os.makedirs(root_cli, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if k not in X11_VARS and k != "P11_CONFIG_DIR"}
    env.update(P11_ROOT=root_cli, P11_LOCAL_TEST="1", BASE_PYTHON=py, PYTHONDONTWRITEBYTECODE="1")
    r1 = subprocess.run([sys.executable, X11, "xcal", "--dry-run"], cwd=CODE, env=env, stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT, timeout=300)
    o1 = r1.stdout.decode("utf-8", "replace")
    r2 = subprocess.run([sys.executable, X11, "xfreeze", "--dry-run"], cwd=CODE, env=env, stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT, timeout=300)
    o2 = r2.stdout.decode("utf-8", "replace")
    r3 = subprocess.run([sys.executable, X11, "xbogus"], cwd=CODE, env=env, stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT, timeout=300)
    check("x11.py as a command: xcal refused without a registration (exit 1), xfreeze --dry-run prints xfreeze.py "
          "(exit 0), an unknown stage is an argparse error",
          r1.returncode == 1 and "[!]" in o1 and "nothing started" in o1 and r2.returncode == 0 and "xfreeze.py" in o2
          and "--out-root" in o2 and r3.returncode == 2 and not os.listdir(root_cli),
          (r1.returncode, o1[-300:], r2.returncode, r3.returncode))

    # ---------------------------------------------------------------- shell scripts
    sh = read_bytes(X11_SH)
    text = sh.decode("utf-8")
    with open(X11, encoding="utf-8") as f:
        pysrc = f.read()
    check("x11.sh: LF only; every stage; every variable becomes its x11.py flag; FG and the foreground stages; log "
          "x11_<STAGE>_<time>.log; P11_ROOT refusal; nohup",
          b"\r" not in sh and all(s in text for s in m.STAGES)
          and all('--{} "${}"'.format(flag, var) in text and '"--{}"'.format(flag) in pysrc for var, flag in FLAG_OF)
          and "--dry-run" in text and "xfreeze|xstamp|xgates) fg=1" in text and 'fg="${FG:-0}"' in text
          and 'LOG="$P11_ROOT/logs/x11_${STAGE}_$(date +%Y%m%d_%H%M%S).log"' in text
          and "/root/autodl-tmp/paper11|/root/autodl-tmp/paper11/*) ;;" in text and "nohup" in text
          and '"$CODE/xscripts/x11.py"' in text)
    st = read_bytes(XSTAMP)
    stext = st.decode("utf-8")
    rm_lines = [ln.strip() for ln in stext.splitlines() if re.search(r"\brm\b", ln) and not ln.strip().startswith("#")]
    check("xstamp.sh: LF only; the stamp commands (openssl ts -query ... -cert, curl ... DigiCert, openssl ts "
          "-reply -text, sha256sum SHA256SUMS); it removes only its own temporary files",
          b"\r" not in st and "openssl ts -query -data SHA256SUMS -sha256 -cert -out" in stext
          and "curl -sS --max-time 60 -H 'Content-Type: application/timestamp-query' --data-binary @SHA256SUMS.tsq -o"
          in stext and "http://timestamp.digicert.com" in stext and "openssl ts -reply -in" in stext
          and "-text" in stext and "sha256sum SHA256SUMS" in stext
          and rm_lines and all(re.search(r'rm -f "\$(part|qpart)"', ln) for ln in rm_lines), rm_lines)
    bash = working_bash()
    bash_syntax(bash, X11_SH, "bash -n xscripts/x11.sh")
    bash_syntax(bash, XSTAMP, "bash -n xscripts/xstamp.sh")
    sees = False
    if bash is not None:
        probe_dir = os.path.join(tmp, "bash_probe")
        os.makedirs(probe_dir, exist_ok=True)
        rc, _ = run_bash(bash, ["-c", 'test -d "$1"', "_", fwd(probe_dir)], shell_env())
        sees = rc == 0
    if bash is None or not sees:
        print("SKIP shell behaviour of x11.sh and xstamp.sh  (no working bash that sees {})".format(tmp))
    else:
        outside = "/x11_selftest_not_paper11/root"  # outside /root/autodl-tmp/paper11 on every machine; never created
        rc1, o1 = run_bash(bash, [fwd(X11_SH)], shell_env(STAGE="xbogus"))
        rc2, o2 = run_bash(bash, [fwd(X11_SH)], shell_env(STAGE="xfreeze", P11_ROOT=outside))
        rc3, o3 = run_bash(bash, [fwd(X11_SH)], shell_env())
        check("x11.sh: an unknown STAGE, a P11_ROOT outside /root/autodl-tmp/paper11 and a missing STAGE are refused "
              "before anything starts", rc1 == 1 and "not an x11 stage" in o1 and rc2 == 1
              and "is not under /root/autodl-tmp/paper11" in o2 and rc3 != 0 and not os.listdir(root_cli),
              (rc1, rc2, rc3, o2[-200:]))
        rc, o = run_bash(bash, [fwd(XSTAMP), "--selftest"], shell_env())
        check("xstamp.sh --selftest: imprint parsing (OpenSSL 3 and 1.1 dumps), comparison and fields",
              rc == 0 and "XSTAMP SELFTEST ALL PASSED" in o, o[-400:])
        ra = os.path.join(tmp, "stamp_refuse")
        rc_a, o_a = run_bash(bash, [fwd(XSTAMP)], shell_env())
        os.makedirs(ra, exist_ok=True)
        rc_b, o_b = run_bash(bash, [fwd(XSTAMP), fwd(ra)], shell_env())
        sums = write_bytes(os.path.join(ra, "SHA256SUMS"), b"0" * 64 + b"  CODE_SHA256\n")
        tsr = write_bytes(os.path.join(ra, "SHA256SUMS.tsr"), b"token")
        rc_c, o_c = run_bash(bash, [fwd(XSTAMP), fwd(ra)], shell_env())
        check("xstamp.sh: refused without an argument, without SHA256SUMS and when SHA256SUMS.tsr exists; the files "
              "stay as they were", rc_a == 1 and rc_b == 1 and "SHA256SUMS not found" in o_b and rc_c == 1
              and "exists already" in o_c and read_bytes(sums) == b"0" * 64 + b"  CODE_SHA256\n"
              and read_bytes(tsr) == b"token" and sorted(os.listdir(ra)) == ["SHA256SUMS", "SHA256SUMS.tsr"],
              (rc_a, rc_b, rc_c))
        end_to_end(bash, tmp, real_load_freeze)
    print("SELFTEST x11", "FAILED: " + ", ".join(FAILS) if FAILS else "ALL PASSED")
    return 1 if FAILS else 0


# ----------------------------------------------------------------------------------------------- offline time stamps
TSA_CNF = """[ tsa ]
default_tsa = tsa_config1
[ tsa_config1 ]
serial = ./tsaserial
crypto_device = builtin
signer_cert = ./tsa.crt
certs = ./tsa.crt
signer_key = ./tsa.key
signer_digest = sha256
default_policy = 1.2.3.4.1
other_policies = 1.2.3.4.5
digests = sha256
accuracy = secs:1
ordering = yes
tsa_name = yes
ess_cert_id_chain = no
ess_cert_id_alg = sha256
"""


def end_to_end(bash, tmp, real_load_freeze):
    """xstamp.sh against a local RFC 3161 authority: replies made with 'openssl ts -reply' and served by curl from
    file:// URLs (TSA_URL)."""
    openssl = shutil.which("openssl")
    rc, _ = run_bash(bash, ["-c", "command -v openssl && command -v curl && command -v sha256sum"], shell_env())
    if openssl is None or rc != 0:
        print("SKIP xstamp.sh end to end  (openssl, curl or sha256sum missing)")
        return
    tsa = os.path.join(tmp, "tsa")
    os.makedirs(tsa, exist_ok=True)
    touch(os.path.join(tsa, "tsa.cnf"), TSA_CNF)
    touch(os.path.join(tsa, "tsaserial"), "01\n")

    def ossl(args, cwd):
        r = subprocess.run([openssl] + args, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
        return r.returncode, r.stdout.decode("utf-8", "replace")
    rc, txt = ossl(["req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", "tsa.key", "-out", "tsa.crt", "-days",
                    "2", "-subj", "/CN=x11 selftest TSA", "-addext", "extendedKeyUsage=critical,timeStamping"], tsa)
    if rc != 0 or not os.path.isfile(os.path.join(tsa, "tsa.crt")):
        print("SKIP xstamp.sh end to end  (no local test authority: {})".format(txt.strip()[-200:]))
        return

    def query(folder, name="SHA256SUMS.tsq"):
        return ossl(["ts", "-query", "-data", "SHA256SUMS", "-sha256", "-cert", "-out", name], folder)[0] == 0

    def reply(qfile, out):
        rc_, _ = ossl(["ts", "-reply", "-config", "tsa.cnf", "-queryfile", os.path.abspath(qfile), "-out",
                       os.path.abspath(out)], tsa)
        return rc_ == 0 and os.path.isfile(out)

    def stamp(folder, url):
        return run_bash(bash, [fwd(XSTAMP), fwd(folder)], shell_env(TSA_URL=url))

    def leftovers(folder):
        return [n for n in os.listdir(folder) if ".part" in n]

    # granted, with the query of an earlier attempt reused
    g = os.path.join(tmp, "stamp_ok")
    sums = write_bytes(os.path.join(g, "SHA256SUMS"), b"%s  CODE_SHA256\n" % (b"1" * 64))
    if not (query(g) and reply(os.path.join(g, "SHA256SUMS.tsq"), os.path.join(tsa, "ok.tsr"))):
        print("SKIP xstamp.sh end to end  (openssl ts -reply did not work here)")
        return
    rc, out = stamp(g, file_url(os.path.join(tsa, "ok.tsr")))
    check("xstamp.sh end to end: a granted reply with the right imprint and nonce becomes SHA256SUMS.tsr",
          rc == 0 and "stamped:" in out and "reusing SHA256SUMS.tsq" in out and "nonce = the query's nonce: ok" in out
          and read_bytes(os.path.join(g, "SHA256SUMS.tsr")) == read_bytes(os.path.join(tsa, "ok.tsr"))
          and read_bytes(sums) == b"%s  CODE_SHA256\n" % (b"1" * 64) and not leftovers(g), out[-600:])
    freeze, _ = real_load_freeze()
    if freeze is not None and hasattr(freeze, "stamp_status"):
        check("xstamp.sh end to end: xcal.freeze.stamp_status accepts the token", freeze.stamp_status(g) == "ok")
    else:
        print("SKIP xcal.freeze.stamp_status on the token  (xcal/freeze.py not loadable)")
    # an imprint ending in 0x00 (OpenSSL 1.1 prints such trailing bytes as <SPACES/NULS>)
    z = os.path.join(tmp, "stamp_zero")
    content = None
    for i in range(200000):
        b = ("%s  CODE_SHA256\n# %d\n" % ("2" * 64, i)).encode()
        if hashlib.sha256(b).digest()[-1] == 0:
            content = b
            break
    write_bytes(os.path.join(z, "SHA256SUMS"), content)
    ok = query(z) and reply(os.path.join(z, "SHA256SUMS.tsq"), os.path.join(tsa, "zero.tsr"))
    rc, out = stamp(z, file_url(os.path.join(tsa, "zero.tsr")))
    check("xstamp.sh end to end: an imprint ending in byte 00 matches", ok and rc == 0
          and os.path.isfile(os.path.join(z, "SHA256SUMS.tsr")), out[-400:])
    # the reply of another hash: rejected and kept, nothing published
    w = os.path.join(tmp, "stamp_wrong")
    other = os.path.join(tmp, "stamp_other")
    write_bytes(os.path.join(w, "SHA256SUMS"), b"3" * 64 + b"  CODE_SHA256\n")
    write_bytes(os.path.join(other, "SHA256SUMS"), b"4" * 64 + b"  CODE_SHA256\n")
    ok = query(w) and query(other) and reply(os.path.join(other, "SHA256SUMS.tsq"), os.path.join(tsa, "other.tsr"))
    rc, out = stamp(w, file_url(os.path.join(tsa, "other.tsr")))
    kept = [n for n in os.listdir(w) if n.startswith("SHA256SUMS.tsr.rejected_")]
    check("xstamp.sh end to end: a reply for another hash is rejected (exit 1), kept as SHA256SUMS.tsr.rejected_*, "
          "with the commands to retry by hand", ok and rc == 1 and "is not the SHA-256 of SHA256SUMS" in out
          and not os.path.exists(os.path.join(w, "SHA256SUMS.tsr")) and len(kept) == 1
          and "openssl ts -query -data SHA256SUMS -sha256 -cert -out SHA256SUMS.tsq" in out
          and read_bytes(os.path.join(w, "SHA256SUMS")) == b"3" * 64 + b"  CODE_SHA256\n" and not leftovers(w),
          out[-500:])
    # a fresh query made by xstamp.sh itself; a reply carrying another nonce is rejected; the second run reuses it
    f = os.path.join(tmp, "stamp_fresh")
    write_bytes(os.path.join(f, "SHA256SUMS"), b"5" * 64 + b"  CODE_SHA256\n")
    ok = query(f, "second.tsq") and reply(os.path.join(f, "second.tsq"), os.path.join(tsa, "nonce.tsr"))
    os.remove(os.path.join(f, "second.tsq"))
    rc1, out1 = stamp(f, file_url(os.path.join(tsa, "nonce.tsr")))
    made = os.path.isfile(os.path.join(f, "SHA256SUMS.tsq"))
    ok2 = made and reply(os.path.join(f, "SHA256SUMS.tsq"), os.path.join(tsa, "fresh.tsr"))
    rc2, out2 = stamp(f, file_url(os.path.join(tsa, "fresh.tsr")))
    check("xstamp.sh end to end: it writes SHA256SUMS.tsq itself; a reply with another nonce is rejected; the next "
          "run reuses the query and is stamped", ok and rc1 == 1 and "nonce" in out1 and made and ok2 and rc2 == 0
          and "reusing SHA256SUMS.tsq" in out2 and os.path.isfile(os.path.join(f, "SHA256SUMS.tsr"))
          and not leftovers(f), (rc1, rc2, out1[-300:]))
    # no reply at all
    n = os.path.join(tmp, "stamp_noreply")
    write_bytes(os.path.join(n, "SHA256SUMS"), b"6" * 64 + b"  CODE_SHA256\n")
    rc, out = stamp(n, file_url(os.path.join(tsa, "missing.tsr")))
    check("xstamp.sh end to end: no reply (curl fails): exit 1, retry commands, no SHA256SUMS.tsr, no temporary file",
          rc == 1 and "curl could not get a reply" in out and "retry by hand" in out
          and not os.path.exists(os.path.join(n, "SHA256SUMS.tsr")) and not leftovers(n)
          and sorted(os.listdir(n)) == ["SHA256SUMS", "SHA256SUMS.tsq"], out[-300:])
    # another run publishes SHA256SUMS.tsr between the check and the link: ln fails on the existing name, and the
    # token is kept (a stub ln first on PATH writes the name and fails, as ln does when the name exists)
    c = os.path.join(tmp, "stamp_race")
    write_bytes(os.path.join(c, "SHA256SUMS"), b"7" * 64 + b"  CODE_SHA256\n")
    stub_dir = os.path.join(tmp, "stub_ln")
    stub = touch(os.path.join(stub_dir, "ln"), '#!/usr/bin/env bash\n# stands in for ln: another run publishes the '
                 'name first\necho "token of another run" > "${@: -1}"\nexit 1\n')
    os.chmod(stub, 0o755)
    path = os.pathsep.join([stub_dir, os.environ.get("PATH", "")])
    name = ("xstamp.sh end to end: a SHA256SUMS.tsr published meanwhile by another run is never replaced (exit 1, the "
            "reply kept as SHA256SUMS.tsr.rejected_*)")
    rc_w, where = run_bash(bash, ["-c", "command -v ln"], shell_env(PATH=path))
    if rc_w != 0 or "stub_ln" not in where:  # e.g. a temp folder mounted noexec: bash takes the real ln
        print("SKIP {}  (bash does not run the stub ln: {})".format(name, where.strip()[-120:]))
        return
    ok = query(c) and reply(os.path.join(c, "SHA256SUMS.tsq"), os.path.join(tsa, "race.tsr"))
    rc, out = run_bash(bash, [fwd(XSTAMP), fwd(c)], shell_env(TSA_URL=file_url(os.path.join(tsa, "race.tsr")),
                                                           PATH=path))
    kept = [x for x in os.listdir(c) if x.startswith("SHA256SUMS.tsr.rejected_")]
    tsr = os.path.join(c, "SHA256SUMS.tsr")
    check(name, ok and rc == 1 and "appeared meanwhile" in out and os.path.isfile(tsr)
          and read_bytes(tsr).strip() == b"token of another run" and len(kept) == 1 and not leftovers(c), out[-400:])


if __name__ == "__main__":
    os.environ.setdefault("P11_LOCAL_TEST", "1")
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "."))
