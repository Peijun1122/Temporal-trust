"""Self-test of the ERA-Det dropout fine-tune wrapper (WP23) without torch or ERA-Flex.

Run: P11_LOCAL_TEST=1 python tests/selftest_train_era.py <tmpdir>

py_compile of hosts/era/train_era_dropout.py; bash -n of hosts/era/run_train_era.sh when bash exists; the wrapper is
imported (torch and ERA-Flex load inside main only) and its pure helpers are checked: apply_plan_numpy (blank rows equal
the BGR fill after the float32 cast, event rows zero, other rows unchanged), the stale-frame schedule, Hydra override
quoting, path resolution, the run-record design check, the sidecar fields (validated by p11.probecommon), the entry of
config/training.yaml, and the refusals of main (DSEC fallback not written, unregistered seed, registration not frozen).
"""
import os
import py_compile
import shutil
import subprocess
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "hosts", "era"))
from p11 import probecommon as PC  # noqa: E402

WRAPPER = os.path.join(ROOT, "hosts", "era", "train_era_dropout.py")
SHELL = os.path.join(ROOT, "hosts", "era", "run_train_era.sh")
FAILS = []


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  ({info})" if info else ""))
    if not cond:
        FAILS.append(name)


def outcome(fn):
    """('exit', text) for SystemExit, ('raise', exception) for another exception, ('ok', value) otherwise."""
    try:
        return "ok", fn()
    except SystemExit as e:
        return "exit", str(e.code if e.code is not None else "")
    except Exception as e:  # noqa: BLE001
        return "raise", e


def test_compile(tmp):
    try:
        py_compile.compile(WRAPPER, doraise=True, cfile=os.path.join(tmp, "train_era_dropout.pyc"))
        ok = True
    except py_compile.PyCompileError as e:
        ok = False
        print(e)
    check("py_compile hosts/era/train_era_dropout.py", ok)
    bash = shutil.which("bash")
    if bash is None:
        print("PASS bash -n run_train_era.sh skipped (no bash on this machine)")
        return
    r = subprocess.run([bash, "-n", SHELL.replace("\\", "/")], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    check("bash -n hosts/era/run_train_era.sh", r.returncode == 0, r.stdout.decode("utf-8", "replace").strip())


def test_import():
    before = set(sys.modules)
    import train_era_dropout as T  # noqa: F401
    loaded = set(sys.modules) - before
    heavy = sorted(m for m in loaded if m.split(".")[0] in ("torch", "hydra", "pytorch_lightning", "omegaconf",
                                                             "train", "models", "modules", "data"))
    check("import loads neither torch nor ERA-Flex", not heavy, ", ".join(heavy))
    return T


def test_apply_plan(T):
    rng = np.random.default_rng(3)
    B, H, W = 8, 4, 5
    img = rng.integers(0, 256, (B, 3, H, W)).astype(np.uint8)
    ea = rng.normal(size=(B, 10, H, W)).astype(np.float32)
    eb = rng.normal(size=(B, 10, H, W)).astype(np.float32)
    fr, er = PC.dropout_plan(0, 17, 3, B, 0.3, 0.3)
    fr[:] = False
    er[:] = False
    fr[[1, 5]] = True
    er[[2, 6]] = True
    img0, ea0, eb0 = img.copy(), ea.copy(), eb.copy()
    out, (oa, ob) = T.apply_plan_numpy(img, [ea, eb], fr, er)
    fill = np.asarray(PC.ERA_BLANK_BGR, np.float32).reshape(1, 3, 1, 1)
    check("blank rows equal the BGR fill exactly (float32)", out.dtype == np.float32
          and np.array_equal(out[fr], np.broadcast_to(fill, (2, 3, H, W))))
    keep = ~fr
    check("other rows keep their uint8 values exactly", np.array_equal(out[keep], img[keep].astype(np.float32)))
    check("event rows are zero in both event tensors", not oa[er].any() and not ob[er].any())
    check("other event rows unchanged", np.array_equal(oa[~er], ea[~er]) and np.array_equal(ob[~er], eb[~er]))
    check("the inputs are not changed", img.dtype == np.uint8 and np.array_equal(img, img0)
          and np.array_equal(ea, ea0) and np.array_equal(eb, eb0))
    out2, ev2 = T.apply_plan_numpy(img, ea, np.zeros(B, bool), np.zeros(B, bool))
    check("no blank row: uint8 kept, a single event array stays single", out2.dtype == np.uint8
          and np.array_equal(out2, img) and isinstance(ev2, np.ndarray) and np.array_equal(ev2, ea))
    both = np.zeros(B, bool)
    both[0] = True
    k, _ = outcome(lambda: T.apply_plan_numpy(img, ea, both, both))
    check("a row with both inputs dropped is refused", k == "raise")
    # the realized plan of probecommon over many steps, through the mirror
    nf = ne = n = 0
    for step in range(60):
        for tidx in range(11):
            f_, e_ = PC.dropout_plan(1, step, tidx, 16)
            o_, (a_,) = T.apply_plan_numpy(np.zeros((16, 3, 1, 1), np.uint8), [np.ones((16, 2))], f_, e_)
            nf += int((o_[:, 0, 0, 0] == np.float32(PC.ERA_BLANK_BGR[0])).sum())
            ne += int((a_.sum(1) == 0).sum())
            n += 16
    check("realized dropout rates near 0.15 each", abs(nf / n - 0.15) < 0.02 and abs(ne / n - 0.15) < 0.02,
          f"frame {nf / n:.3f} events {ne / n:.3f}")


def test_helpers(T, tmp):
    s = T.stale_schedule(0.5, 4)
    check("stale schedule of the sod recipe", s == {"lags": [0, 1, 2, 3, 4], "probs": [0.5, 0.125, 0.125, 0.125, 0.125]})
    check("stale schedule without lag", T.stale_schedule(1.0, 0) == {"lags": [0], "probs": [1.0]})
    ov = T.hydra_overrides("sod_era", "/root/autodl-tmp/PKU_SOD", "/r/flex_runs/sod_era_s0/checkpoints/step=5000.ckpt",
                           ["training.class_map=null", "model.era.recalibrate=false"], 2000, 1, 0,
                           "/root/autodl-tmp/paper11/runs/era_pku_ft_s1", 8,
                           resume="/root/autodl-tmp/paper11/runs/era_pku_ft_s1/checkpoints/last.ckpt")
    check("init checkpoint quoted (Hydra rejects an unquoted '=')",
          "training.init_checkpoint='/r/flex_runs/sod_era_s0/checkpoints/step=5000.ckpt'" in ov)
    check("overrides hold recipe, dataset, entry overrides, steps, seed, resume",
          {"recipe=sod_era", "dataset=sod", "training.class_map=null", "model.era.recalibrate=false",
           "training.max_steps=2000", "seed=1"} <= set(ov) and ov[-1].startswith("resume='"))
    k, _ = outcome(lambda: T.quote("/a/b'c"))
    check("a quote inside a path is refused", k == "raise")
    check("relative paths resolve below P11_ROOT with the seed", T.resolve("weights/era_pku_ft_s{seed}.ckpt", 2,
                                                                           root="/p11")
          .replace("\\", "/") == "/p11/weights/era_pku_ft_s2.ckpt")
    check("absolute paths stay", T.resolve("/x/y_s{seed}", 0) == "/x/y_s0")
    entry = T.load_entry("era_pku_ft")
    check("training.yaml entry era_pku_ft", entry["host"] == "era" and entry["recipe"] == "sod_era"
          and int(entry["max_steps"]) == 2000 and [int(x) for x in entry["seeds"]] == [0, 1, 2]
          and "model.era.recalibrate=false" in entry["overrides"] and "training.class_map=null" in entry["overrides"]
          and abs(float(entry["p_frame"]) - 0.15) < 1e-12 and abs(float(entry["p_events"]) - 0.15) < 1e-12,
          str({k_: entry.get(k_) for k_ in ("recipe", "max_steps", "seeds", "overrides")}))
    k, t = outcome(lambda: T.load_entry("cafr_pku"))
    check("an entry of another host is refused", k == "exit" and "not era" in t, t)
    rec = dict(entry="era_pku_ft", seed=0, steps=2000, recipe="sod_era", dataset="pku", overrides=["a=1"],
               data="/d", init="/i.ckpt", init_bytes=10, init_sha256="ab" * 32, p_frame=0.15, p_events=0.15,
               exclusive=True, blank_fill=list(PC.ERA_BLANK_BGR), stale_schedule=T.stale_schedule(0.5, 4),
               train_recordings=30, code_sha256={"hosts/era/train_era_dropout.py": "0" * 64})
    check("same design: no differences", T.same_design(rec, dict(rec, started="later", workers=4)) == [])
    check("design differences named", T.same_design(rec, dict(rec, steps=1000, init_sha256="cd" * 32))
          == ["steps", "init_sha256"])
    side = T.sidecar_fields(rec, 2000, "/run/checkpoints/last.ckpt", "ef" * 32)
    ok = True
    try:
        PC.validate_sidecar(side, "era")
    except ValueError as e:
        ok = False
        print(e)
    check("sidecar fields are a valid era sidecar", ok and side["blank_frame"]["values"] == list(PC.ERA_BLANK_BGR)
          and side["blank_frame"]["channel_order"] == "BGR" and side["stale_schedule"]["lags"] == [0, 1, 2, 3, 4])
    ck = os.path.join(tmp, "era_pku_ft_s0.ckpt")
    if not os.path.exists(ck):
        open(ck, "wb").close()
        PC.write_sidecar(ck, side)
    got = PC.read_sidecar(ck, "era")
    blank = PC.blank_frame(got, (3, 4))
    check("written sidecar gives the probe's blank frame", blank.dtype == np.float32 and blank.shape == (3, 4, 3)
          and np.array_equal(blank[1, 2], np.asarray(PC.ERA_BLANK_BGR, np.float32)))


def test_main(T):
    k, e = outcome(lambda: T.main(["--entry", "era_dsec_hr_ft", "--seed", "0"]))
    check("era_dsec_hr_ft raises NotImplementedError with the reason", k == "raise"
          and isinstance(e, NotImplementedError) and "frame-lag" in str(e), repr(e))
    k, t = outcome(lambda: T.main(["--entry", "era_pku_ft", "--seed", "7"]))
    check("an unregistered seed is refused", k == "exit" and "registered seeds" in t, t)
    if not T.registration_frozen():
        k, t = outcome(lambda: T.main(["--entry", "era_pku_ft", "--seed", "0"]))
        check("training refused while registration.frozen is false", k == "exit" and "frozen" in t, t)
    else:
        print("PASS registration gate not tested (registration.frozen is true)")


def main(tmp):
    os.makedirs(tmp, exist_ok=True)
    os.environ["P11_LOCAL_TEST"] = "1"
    test_compile(tmp)
    T = test_import()
    test_apply_plan(T)
    test_helpers(T, tmp)
    test_main(T)
    print("SELFTEST train_era", "FAILED: " + ", ".join(FAILS) if FAILS else "ALL PASSED")
    return 1 if FAILS else 0


if __name__ == "__main__":
    os.environ.setdefault("P11_LOCAL_TEST", "1")
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "."))
