"""Self-test of the ERA-Det probe (WP19) without torch or ERA-Flex.

Run: P11_LOCAL_TEST=1 python tests/selftest_probe_era.py <tmpdir>

1. py_compile of hosts/era/probe_era.py and hosts/era/check_era.py;
2. static checks on the syntax tree of probe_era.py: every add_dets call names arm= and k=, no postprocess call carries
   a literal threshold (0.1, 0.45), make_frame has withheld and events_withheld branches, Era.run takes ev_mask;
3. the torch-free helpers, compiled from their source alone (the module itself imports torch and is never imported):
   decode_anchors (flat order, decode, equality with the candidate readout), anchor_grid through
   p11.probecommon.AnchorCollector (levels from the flat index), and run_settings (sidecar gating of withheld,
   events_withheld and --anchors, the cap check, the blank frame values).
"""
import ast
import json
import os
import py_compile
import sys
import types

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from p11 import candidates, probecommon as PC, schema  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
PROBE = os.path.join(ROOT, "hosts", "era", "probe_era.py")
CHECK = os.path.join(ROOT, "hosts", "era", "check_era.py")
FAILS = []


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  ({info})" if info else ""))
    if not cond:
        FAILS.append(name)


def exit_text(fn):
    """The SystemExit message of fn(), or None when fn returns or raises something else."""
    try:
        fn()
    except SystemExit as e:
        return str(e.code if e.code is not None else "")
    except Exception as e:  # noqa: BLE001
        return "other exception: {!r}".format(e)
    return None


def call_name(node):
    f = node.func
    return f.attr if isinstance(f, ast.Attribute) else (f.id if isinstance(f, ast.Name) else None)


def helpers(tree, names, namespace):
    """Compile the named top-level functions of the parsed module into namespace (no import of the module)."""
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    found = sorted(n.name for n in nodes)
    mod = ast.Module(body=nodes, type_ignores=[])
    exec(compile(mod, PROBE, "exec"), namespace)  # noqa: S102 - the probe's own source, compiled for the test
    return found


def test_compile(tmp):
    for path in (PROBE, CHECK):
        try:
            py_compile.compile(path, doraise=True, cfile=os.path.join(tmp, os.path.basename(path) + "c"))
            ok = True
        except py_compile.PyCompileError as e:
            ok = False
            print(e)
        check("py_compile " + os.path.relpath(path, ROOT), ok)


def test_static(tree):
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
    dets = [n for n in calls if call_name(n) == "add_dets"]
    kw_ok = all({"arm", "k"} <= {kw.arg for kw in n.keywords} for n in dets)
    check("every add_dets call names arm= and k=", len(dets) >= 2 and kw_ok, f"{len(dets)} calls")
    post = [n for n in calls if call_name(n) == "postprocess"]
    lits = [c.value for n in post for c in ast.walk(n) if isinstance(c, ast.Constant)
            and isinstance(c.value, float) and c.value in (0.1, 0.45)]
    kws = all({"confidence_threshold", "nms_threshold"} <= {kw.arg for kw in n.keywords} for n in post)
    check("postprocess calls take the configured thresholds (no literal 0.1 or 0.45)",
          len(post) >= 1 and not lits and kws, f"{len(post)} calls, literals {lits}")
    mf = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "make_frame"]
    strs = set()
    if mf:
        for c in ast.walk(mf[0]):
            if isinstance(c, ast.Compare):
                for x in [c.left] + list(c.comparators):
                    if isinstance(x, ast.Constant) and isinstance(x.value, str):
                        strs.add(x.value)
    check("make_frame has withheld and events_withheld branches", {"withheld", "events_withheld"} <= strs,
          ", ".join(sorted(strs)))
    era = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Era"]
    run = [n for n in (era[0].body if era else []) if isinstance(n, ast.FunctionDef) and n.name == "run"]
    args = [a.arg for a in run[0].args.args] if run else []
    check("Era.run(ea, eb, imgs, prev, frac, ev_mask=None)", args == ["self", "ea", "eb", "imgs", "prev", "frac",
                                                                       "ev_mask"], str(args))
    src = open(PROBE, encoding="utf-8").read()
    check("no k == 1 condition on stored detections", "k == 1)" not in src and "and k == 1" not in src)


def fake_raw(K, hw, C, rng):
    raw = {}
    for lv, (gh, gw) in enumerate(hw):
        raw[("reg", lv)] = rng.normal(0, 1.5, (K, 4, gh, gw)).astype(np.float32)
        raw[("obj", lv)] = rng.normal(-2, 2, (K, 1, gh, gw)).astype(np.float32)
        raw[("cls", lv)] = rng.normal(-2, 2, (K, C, gh, gw)).astype(np.float32)
    raw[("reg", 0)][1, 2, 0, 0] = 40.0  # exp clamp at 20
    return raw


def test_decode(tree):
    ns = {"np": np, "candidates": candidates, "STRIDES": (8, 16, 32)}
    found = helpers(tree, ("decode_anchors", "read_candidate", "_sigmoid", "anchor_grid"), ns)
    check("torch-free helpers compile alone", found == ["_sigmoid", "anchor_grid", "decode_anchors", "read_candidate"],
          str(found))
    if len(found) < 4:
        return
    rng = np.random.default_rng(5)
    hw = [(6, 8), (3, 4), (2, 2)]
    C, K = 3, 2
    raw = fake_raw(K, hw, C, rng)
    box, cls, obj = ns["decode_anchors"](raw, 1, hw)
    A = sum(h * w for h, w in hw)
    check("decode_anchors shapes and dtypes", box.shape == (A, 4) and cls.shape == (A, C) and obj.shape == (A,)
          and box.dtype == np.float32 and cls.dtype == np.float32 and obj.dtype == np.float32)
    # flat index offset + gy * W + gx, level-major
    lv, gy, gx = 1, 2, 3
    flat = hw[0][0] * hw[0][1] + gy * hw[1][1] + gx
    t = raw[("reg", lv)][1, :, gy, gx].astype(np.float64)
    want = np.array([(t[0] + gx) * 16, (t[1] + gy) * 16, np.exp(t[2]) * 16, np.exp(t[3]) * 16], np.float32)
    check("decoded box at a level-1 cell", np.allclose(box[flat], want, rtol=1e-6, atol=1e-4), f"{box[flat]} {want}")
    check("objectness and class logits in head order", obj[flat] == raw[("obj", lv)][1, 0, gy, gx]
          and np.array_equal(cls[flat], raw[("cls", lv)][1, :, gy, gx]))
    check("exp clamp at 20 (unclipped boxes otherwise)", np.isclose(box[0, 2], np.float32(np.exp(20.0) * 8),
                                                                    rtol=1e-6))
    ok = True
    for gt in ([3.0, 4.0, 20.0, 30.0], [10.0, 2.0, 60.0, 47.0], [40.0, 30.0, 63.0, 47.0]):
        cells, prim, cbox, cobj, ccls, _ = ns["read_candidate"](raw, None, hw, 0, np.asarray(gt))
        b0, c0, o0 = ns["decode_anchors"](raw, 0, hw)
        for l_, _, _, fl in cells:
            ok &= np.array_equal(b0[fl], cbox[l_])
            ok &= np.allclose(1.0 / (1.0 + np.exp(-o0[fl].astype(np.float64))), cobj[l_], rtol=1e-6)
    check("anchor boxes equal the candidate readout at the candidate cells", bool(ok))
    # anchor_grid and the collector's level assignment
    grid = ns["anchor_grid"](hw, (48, 64), (96, 128), (45, 60))
    check("anchor_grid offsets", grid["level_offsets"] == [0, 48, 60, 64] and grid["grid_hw"] == [[6, 8], [3, 4], [2, 2]]
          and grid["input_hw"] == [48, 64] and grid["strides"] == [8, 16, 32], json.dumps(grid))
    w = schema.ShardWriter("era_test", "rec", num_classes=C, num_levels=3)
    passes = schema.canonical_passes(("sync", "lag", "withheld", "events_withheld"), (1, 2), "step")
    rule = PC.anchor_rule("yolox", 0.1, 0.45)
    col = PC.AnchorCollector(w, passes, rule, grid)
    col.begin(7)
    for p, (arm, k) in enumerate(passes):
        b, c, o = ns["decode_anchors"](raw, p % K, hw)
        col.add_pass(arm, k, b, c, o)
    n = col.end()
    arr = w.arrays({})
    lev_want = np.searchsorted(np.asarray([0, 48, 60]), arr["anc_flat"], side="right") - 1
    meta = json.loads(str(arr["meta"]))
    check("collector keeps anchors with levels from the flat index", n > 0 and np.array_equal(arr["anc_level"], lev_want)
          and arr["anc_box"].shape == (n, len(passes), 4) and meta["anchor_passes"][0] == [0, 0]
          and meta["anchor_passes"][-1] == [9, 0], f"{n} anchors kept")


def write_sidecar(ckpt, **over):
    d = {"host": "era", "dataset": "pku", "p_frame": 0.15, "p_events": 0.15, "exclusive": True,
         "unit": "per sample and time step",
         "blank_frame": {"kind": "fill", "values": list(PC.ERA_BLANK_BGR), "channel_order": "BGR",
                         "space": "network input before normalization"},
         "blank_events": "zeros", "stale_schedule": {"lags": [0, 1, 2, 3, 4], "probs": [0.5, 0.125, 0.125, 0.125,
                                                                                         0.125]},
         "init": {"path": "/x/sod_era_s0.ckpt", "bytes": 1, "sha256": "0" * 64}, "seed": 0, "steps": 2000,
         "recipe": "sod_era", "overrides": [], "train_recordings": 0, "code_sha256": {}}
    d.update(over)
    return PC.write_sidecar(ckpt, d)


def test_run_settings(tree, tmp):
    ns = {"np": np, "sys": sys, "probecommon": PC, "schema": schema}
    found = helpers(tree, ("run_settings",), ns)
    check("run_settings compiles alone", found == ["run_settings"])
    if not found:
        return
    rs = ns["run_settings"]
    bare = os.path.join(tmp, "released.ckpt")
    tuned = os.path.join(tmp, "tuned.ckpt")
    for p in (bare, tuned):
        if not os.path.exists(p):
            open(p, "wb").close()
    if not os.path.exists(PC.sidecar_path(tuned)):
        write_sidecar(tuned)

    def args(ckpt, arms, dets=True, anchors=False, cap=96):
        return types.SimpleNamespace(ckpt=ckpt, arms=arms, dets=dets, anchors=anchors, max_variants=cap)
    ks = (1, 2, 3, 4)
    main = "sync,lag,shift,shift_rand,shift_cross,shift_away,paste_disp,paste_app"
    side, arms, passes, blank = rs(args(bare, main), ks)
    check("released weights: main arms run, no sidecar, no blank", side is None and blank is None
          and arms[0] == "sync" and passes == [("sync", 0)] + [("lag", k) for k in ks])
    for arm in ("withheld", "events_withheld"):
        t = exit_text(lambda: rs(args(bare, "sync,lag," + arm), ks))
        check(f"released weights refuse {arm}", t is not None and t.startswith("[!]") and "sidecar" in t, t)
    t = exit_text(lambda: rs(args(tuned, "sync,lag,withheld", dets=False, anchors=True), ks))
    check("--anchors without --dets exits", t is not None and "--dets" in t, t)
    t = exit_text(lambda: rs(args(bare, main, anchors=True), ks))
    check("--anchors without a sidecar exits", t is not None and "sidecar" in t, t)
    value = main + ",withheld,events_withheld"
    side, arms, passes, blank = rs(args(tuned, value, anchors=True), ks)
    want = [("sync", 0)] + [("lag", k) for k in ks] + [("withheld", 0), ("events_withheld", 0)]
    check("dropout weights: value arms with anchors, canonical passes", side is not None and passes == want, str(passes))
    check("blank frame values from the sidecar equal ERA_BLANK_BGR", blank == [float(x) for x in PC.ERA_BLANK_BGR])
    t = exit_text(lambda: rs(args(tuned, value, cap=6), ks))
    check("a cap below the 7 base passes exits", t is not None and "base passes" in t, t)
    check("a cap equal to the base passes is accepted", exit_text(lambda: rs(args(tuned, value, cap=7), ks)) is None)
    other = os.path.join(tmp, "cafr_weights.pt")
    if not os.path.exists(other):
        open(other, "wb").close()
        write_sidecar(other, host="cafr", blank_frame={"kind": "zeros_after_norm"})
    t = exit_text(lambda: rs(args(other, "sync,withheld"), ks))
    check("a sidecar of another host is refused", t is not None and t.startswith("[!]"), t)
    bad = os.path.join(tmp, "bad.ckpt")
    if not os.path.exists(bad):
        open(bad, "wb").close()
        with open(PC.sidecar_path(bad), "w", encoding="utf-8") as f:
            json.dump({"schema": "p11.dropout.v1", "host": "era"}, f)
    t = exit_text(lambda: rs(args(bad, "sync"), ks))
    check("an invalid sidecar file exits with its path", t is not None and "p11_dropout.json" in t, t)


def main(tmp):
    os.makedirs(tmp, exist_ok=True)
    os.environ["P11_LOCAL_TEST"] = "1"
    test_compile(tmp)
    tree = ast.parse(open(PROBE, encoding="utf-8").read(), PROBE)
    test_static(tree)
    test_decode(tree)
    test_run_settings(tree, tmp)
    print("SELFTEST probe_era", "FAILED: " + ", ".join(FAILS) if FAILS else "ALL PASSED")
    return 1 if FAILS else 0


if __name__ == "__main__":
    os.environ.setdefault("P11_LOCAL_TEST", "1")
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "."))
