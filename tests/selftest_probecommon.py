"""Self-test of the probe helpers (WP02): dropout sidecar, blank frames, arm permissions, training dropout rule,
anchor selection and collector, cell signature check.

Run: P11_LOCAL_TEST=1 python tests/selftest_probecommon.py <tmpdir>   (numpy only; no detector, no torch)
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from p11 import guard, probecommon as PC, schema  # noqa: E402

FAILS = []


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  ({info})" if info else ""))
    if not cond:
        FAILS.append(name)


def raises(fn, exc):
    try:
        fn()
    except exc:
        return True
    except Exception:  # noqa: BLE001 - the wrong exception type is a failure of the check
        return False
    return False


def exit_text(fn):
    """The SystemExit message of fn(), or None when fn returns or raises something else."""
    try:
        fn()
    except SystemExit as e:
        return str(e.code if e.code is not None else "")
    except Exception:  # noqa: BLE001
        return None
    return None


def era_sidecar(**over):
    d = {"schema": PC.DROPOUT_SCHEMA, "host": "era", "dataset": "pku", "p_frame": 0.15, "p_events": 0.15,
         "exclusive": True, "unit": "per sample and time step",
         "blank_frame": {"kind": "fill", "values": list(PC.ERA_BLANK_BGR), "channel_order": "BGR",
                         "space": "network input before normalization"},
         "blank_events": "zeros", "stale_schedule": None,
         "init": {"path": "/x/sod_era_s0.ckpt", "bytes": 1, "sha256": "0" * 64}, "seed": 0, "steps": 2000,
         "recipe": "sod_era", "overrides": [], "train_recordings": 0, "code_sha256": {"train_era_dropout.py": "0"}}
    d.update(over)
    return d


def cafr_sidecar(**over):
    d = era_sidecar(host="cafr", blank_frame={"kind": "zeros_after_norm"},
                    stale_schedule={"lags": [0, 1, 2, 3, 4], "probs": [0.5, 0.125, 0.125, 0.125, 0.125]})
    d.update(over)
    return d


def test_sidecar(tmp):
    ckpt = os.path.join(tmp, "weights", "era_pku_ft_s0.ckpt")
    side = PC.sidecar_path(ckpt)
    for p in (side,):
        if os.path.exists(p):
            os.remove(p)
    check("sidecar path", side == ckpt + ".p11_dropout.json")
    check("no sidecar reads as None", PC.read_sidecar(ckpt) is None and PC.sidecar_sha256(ckpt) is None)
    written = PC.write_sidecar(ckpt, era_sidecar())
    back = PC.read_sidecar(ckpt)
    check("sidecar round trip", os.path.exists(written) and back is not None and back["host"] == "era" and
          back["p_frame"] == 0.15 and back["blank_frame"]["values"] == list(PC.ERA_BLANK_BGR) and "created" in back)
    check("sidecar validates for its host", PC.validate_sidecar(back, "era") is back)
    check("second sidecar write refused", raises(lambda: PC.write_sidecar(ckpt, era_sidecar(seed=1)), guard.GuardError))
    check("sidecar SHA-256 is the file's", PC.sidecar_sha256(ckpt) == PC.sha256_file(side) and len(PC.sha256_file(side))
          == 64)
    bad = era_sidecar()
    del bad["blank_events"]
    check("missing key raises", raises(lambda: PC.validate_sidecar(bad, "era"), ValueError))
    check("p_frame 0.7 raises", raises(lambda: PC.validate_sidecar(era_sidecar(p_frame=0.7), "era"), ValueError))
    check("negative p_events raises", raises(lambda: PC.validate_sidecar(era_sidecar(p_events=-0.1), "era"), ValueError))
    check("unknown blank kind raises", raises(lambda: PC.validate_sidecar(
        era_sidecar(blank_frame={"kind": "grey"}), "era"), ValueError))
    check("fill with two values raises", raises(lambda: PC.validate_sidecar(
        era_sidecar(blank_frame={"kind": "fill", "values": [1.0, 2.0]}), "era"), ValueError))
    check("host mismatch raises", raises(lambda: PC.validate_sidecar(era_sidecar(), "faod"), ValueError))
    check("exclusive false raises", raises(lambda: PC.validate_sidecar(era_sidecar(exclusive=False), "era"), ValueError))
    check("wrong schema raises", raises(lambda: PC.validate_sidecar(era_sidecar(schema="p11.dropout.v0"), "era"),
                                        ValueError))
    check("blank events other than zeros raise", raises(lambda: PC.validate_sidecar(
        era_sidecar(blank_events="noise"), "era"), ValueError))
    check("stale schedule probabilities must sum to 1", raises(lambda: PC.validate_sidecar(
        cafr_sidecar(stale_schedule={"lags": [0, 1], "probs": [0.5, 0.4]}), "cafr"), ValueError))
    check("a valid CAFR sidecar with a stale schedule", PC.validate_sidecar(cafr_sidecar(), "cafr")["host"] == "cafr")
    ck2 = os.path.join(tmp, "weights", "bad.ckpt")
    if os.path.exists(PC.sidecar_path(ck2)):
        os.remove(PC.sidecar_path(ck2))
    check("an invalid sidecar is never written", raises(lambda: PC.write_sidecar(ck2, era_sidecar(p_frame=0.9)),
                                                        ValueError) and not os.path.exists(PC.sidecar_path(ck2)))
    with open(PC.sidecar_path(ck2), "w", encoding="utf-8") as f:
        json.dump(era_sidecar(p_events=0.6), f)
    check("reading an invalid sidecar raises", raises(lambda: PC.read_sidecar(ck2), ValueError))


def test_blank_frames():
    fr = PC.blank_frame(era_sidecar(), (4, 6))
    check("ERA blank frame: float32 (H, W, 3) BGR fill", fr.dtype == np.float32 and fr.shape == (4, 6, 3) and
          np.allclose(fr[2, 3], PC.ERA_BLANK_BGR))
    rgb = fr[..., ::-1]  # maxvit_rnn.py flips BGR to RGB before (x - mean) / std
    norm = (rgb - np.array([123.675, 116.280, 103.530], np.float32)) / np.array([58.395, 57.120, 57.375], np.float32)
    check("ERA blank frame normalizes to zero", float(np.abs(norm).max()) < 1e-6, f"{float(np.abs(norm).max()):.2e}")
    fr[0, 0, 0] = 0.0
    check("blank frame is writable and not shared", PC.blank_frame(era_sidecar(), (4, 6))[0, 0, 0] != 0.0)
    check("zeros_after_norm gives None", PC.blank_frame(cafr_sidecar(), (4, 6)) is None)
    faod = era_sidecar(host="faod", blank_frame={"kind": "fill", "values": [80.5, 90.25, 100.0],
                                                 "channel_order": "stored", "space": "network input"})
    check("FAOD blank frame from the training mean", np.allclose(PC.blank_frame(faod, (2, 2))[1, 1], [80.5, 90.25, 100.0]))


def test_check_arms():
    era_s, faod_s, cafr_s = era_sidecar(), era_sidecar(host="faod"), cafr_sidecar()
    main_arms = ["lag", "shift", "shift_rand", "shift_cross", "shift_away", "paste_disp", "paste_app"]
    ok = True
    for host, side in (("era", None), ("faod", None), ("cafr", None), ("dagr", None), ("era", era_s),
                       ("faod", faod_s), ("cafr", cafr_s)):
        got = PC.check_arms(main_arms, host, side)
        ok &= got == tuple(["sync"] + main_arms)
    check("main arms run on every host, sync first", ok)
    check("sync is added once and first", PC.check_arms(["lag", "sync", "lag"], "era", None) == ("sync", "lag"))
    # era and faod: withheld and events_withheld need a sidecar
    for host, side in (("era", era_s), ("faod", faod_s)):
        for arm in ("withheld", "events_withheld"):
            t = exit_text(lambda: PC.check_arms(["sync", arm], host, None))
            check(f"{host}: {arm} without a sidecar exits", t is not None and t.startswith("[!]"), t)
            check(f"{host}: {arm} with a sidecar runs", PC.check_arms(["sync", arm], host, side) == ("sync", arm))
    # cafr: withheld always; events_withheld needs a sidecar
    check("cafr: withheld without a sidecar runs", PC.check_arms(["sync", "withheld"], "cafr", None) ==
          ("sync", "withheld"))
    t = exit_text(lambda: PC.check_arms(["sync", "events_withheld"], "cafr", None))
    check("cafr: events_withheld without a sidecar exits", t is not None and t.startswith("[!]"), t)
    check("cafr: events_withheld with a sidecar runs",
          PC.check_arms(["sync", "withheld", "events_withheld"], "cafr", cafr_s) == ("sync", "withheld",
                                                                                     "events_withheld"))
    # dagr: neither, with or without a sidecar
    for arm in ("withheld", "events_withheld"):
        t = exit_text(lambda: PC.check_arms(["sync", arm], "dagr", None))
        check(f"dagr: {arm} exits", t is not None and t.startswith("[!]"), t)
    t = exit_text(lambda: PC.check_arms(["sync", "withheld"], "dagr", era_s))
    check("dagr: withheld with a foreign sidecar exits", t is not None and t.startswith("[!]"), t)
    t = exit_text(lambda: PC.check_arms(["sync", "withheld"], "era", faod_s))
    check("a sidecar of another host exits", t is not None and t.startswith("[!]"), t)
    t = exit_text(lambda: PC.check_arms(["sync", "teleport"], "era", None))
    check("an unknown arm exits", t is not None and t.startswith("[!]") and "teleport" in t, t)
    t = exit_text(lambda: PC.check_arms(["sync"], "yolo", None))
    check("an unknown host exits", t is not None and t.startswith("[!]"), t)
    t = exit_text(lambda: PC.check_arms(["sync", "withheld"], "era", era_sidecar(p_frame=0.8)))
    check("an invalid sidecar exits", t is not None and t.startswith("[!]"), t)


def test_variant_helpers():
    vs = [dict(arm="sync"), dict(arm="lag"), dict(arm="shift"), dict(arm="events_withheld"), dict(arm="withheld"),
          dict(arm="paste_app")]
    check("is_base", [PC.is_base(v) for v in vs] == [True, True, False, True, True, False] and
          PC.is_base(schema.ARMS["events_withheld"]) and not PC.is_base("shift_rand"))
    m = PC.event_mask(vs)
    check("event mask zero only for events_withheld", m.dtype == np.float32 and m.tolist() == [1, 1, 1, 0, 1, 1])
    log = {}
    PC.log_add(log, "run", "shift_rand", 2)
    PC.log_add(log, "run", "shift_rand", 2, n=3)
    check("flat log keys", log == {"run_shift_rand_k2": 4} and
          "run_shift_rand_k2".rsplit("_k", 1) == ["run_shift_rand", "2"])
    sig = PC.json_signature(b=np.float32(1.5), a=[1, 2], c={"z": (1, 2)})
    check("json signature is a sorted JSON round trip", sig == {"a": [1, 2], "b": "1.5", "c": {"z": [1, 2]}} or
          sig == {"a": [1, 2], "b": 1.5, "c": {"z": [1, 2]}}, json.dumps(sig))
    r = PC.anchor_rule("yolox", 0.1, 0.45)
    check("YOLOX anchor rule", r == {"kind": "yolox", "conf": 0.1, "cmp": ">=", "nms": 0.45, "score": "obj*cls_max",
                                     "stored_score": "cls_conf"})
    r = PC.anchor_rule("retinanet", 0.05, 0.5)
    check("RetinaNet anchor rule", r == {"kind": "retinanet", "conf": 0.05, "cmp": ">", "nms": 0.5, "score": "cls",
                                         "stored_score": "cls"})
    check("unknown anchor rule kind raises", raises(lambda: PC.anchor_rule("ssd", 0.1, 0.5), ValueError))


def logit(p):
    p = np.asarray(p, dtype=np.float64)
    return np.log(p / (1 - p))


def float32_logit_at(p, span=200):
    """A float32 logit whose sigmoid, as select_anchors computes it, equals float32(p) exactly (the nearest such
    logit within span float32 steps of logit(p)), or None."""
    target = np.float32(p)
    x0 = np.float32(logit(p))
    lo, hi, xs = x0, x0, [x0]
    for _ in range(span):
        lo = np.nextafter(lo, np.float32(-np.inf), dtype=np.float32)
        hi = np.nextafter(hi, np.float32(np.inf), dtype=np.float32)
        xs += [lo, hi]
    xs = np.asarray(xs, dtype=np.float32)
    hit = xs[PC._sigmoid(xs) == target]
    return None if len(hit) == 0 else hit[np.argmin(np.abs(hit.astype(np.float64) - float(x0)))]


def test_select_anchors():
    yr = PC.anchor_rule("yolox", 0.1, 0.45)
    # two passes: obj 0.9 x cls 0.1 and obj 0.1 x cls 0.9 both fall below 0.1; the product of maxima 0.81 passes
    cls = np.full((2, 1, 2), logit(0.01), np.float32)
    cls[0, 0, 0], cls[1, 0, 1] = logit(0.1), logit(0.9)
    obj = np.array([[logit(0.9)], [logit(0.1)]], np.float32)
    per_pass = [float(PC._sigmoid(obj[p]).max() * PC._sigmoid(cls[p]).max()) for p in range(2)]
    check("YOLOX: kept by the product of maxima although no pass passes",
          bool(PC.select_anchors(yr, cls, obj)[0]) and max(per_pass) < 0.1, str(np.round(per_pass, 4)))
    check("YOLOX without objectness raises", raises(lambda: PC.select_anchors(yr, cls, None), ValueError))
    rr = PC.anchor_rule("retinanet", 0.05, 0.5)
    x05 = float32_logit_at(0.05)
    check("a float32 logit with sigmoid exactly 0.05 exists", x05 is not None)
    c = np.full((1, 3, 2), -10.0, np.float32)
    c[0, 0, 1] = x05 if x05 is not None else logit(0.05)
    c[0, 1, 0] = logit(0.0501)
    keep = PC.select_anchors(rr, c)
    check("RetinaNet strict threshold: 0.05 dropped, 0.0501 kept", keep.tolist() == [False, True, False],
          str(keep.tolist()))
    c2 = np.full((1, 1, 2), -10.0, np.float32)
    c2[0, 0, 0] = x05 if x05 is not None else logit(0.05)
    o2 = np.array([[60.0]], np.float32)  # objectness 1: YOLOX score equals the class probability 0.05
    yr05 = PC.anchor_rule("yolox", 0.05, 0.45)
    check("YOLOX threshold is inclusive (>=)", bool(PC.select_anchors(yr05, c2, o2)[0]))
    check("extreme logits are finite", PC.select_anchors(rr, np.array([[[1e4, -1e4]]], np.float32)).tolist() == [True])
    # completeness: every stitched output and every convex logit mix that passes the host rule is among the kept
    rng = np.random.default_rng(7)
    P, A, C = 3, 10_000, 3
    cl = rng.normal(-3.0, 1.6, (P, A, C)).astype(np.float32)
    ob = rng.normal(-1.5, 1.6, (P, A)).astype(np.float32)
    clr = rng.normal(-5.0, 1.2, (P, A, C)).astype(np.float32)  # RetinaNet: about a third of the anchors pass
    ky = PC.select_anchors(yr, cl, ob)
    kr = PC.select_anchors(rr, clr)
    sig_c, sig_o = PC._sigmoid(cl), PC._sigmoid(ob)
    miss_y, miss_r, n_pass_y, n_pass_r = 0, 0, 0, 0
    for pc in range(P):  # stitched: class from pass pc, objectness from pass po
        for po in range(P):
            s = sig_o[po] * sig_c[pc].max(1)
            ok = s >= np.float32(0.1)
            n_pass_y += int(ok.sum())
            miss_y += int((ok & ~ky).sum())
    ws = (0.0, 0.25, 0.5, 0.75, 1.0)
    for pa in range(P):
        for pb in range(pa + 1, P):
            for wc in ws:
                mc = PC._sigmoid(wc * cl[pa] + (1 - wc) * cl[pb]).max(1)
                okr = PC._sigmoid(wc * clr[pa] + (1 - wc) * clr[pb]).max(1) > np.float32(0.05)
                n_pass_r += int(okr.sum())
                miss_r += int((okr & ~kr).sum())
                for wo in ws:
                    s = PC._sigmoid(wo * ob[pa] + (1 - wo) * ob[pb]) * mc
                    ok = s >= np.float32(0.1)
                    n_pass_y += int(ok.sum())
                    miss_y += int((ok & ~ky).sum())
    check("YOLOX completeness over stitched and mixed outputs", miss_y == 0 and n_pass_y > 0 and 0 < ky.sum() < A,
          f"passing outputs {n_pass_y}, kept {int(ky.sum())} of {A}, missed {miss_y}")
    check("RetinaNet completeness over mixed outputs", miss_r == 0 and n_pass_r > 0 and 0 < kr.sum() < A,
          f"passing outputs {n_pass_r}, kept {int(kr.sum())} of {A}, missed {miss_r}")
    want_y = sig_o.max(0) * sig_c.max(axis=(0, 2)) >= np.float32(0.1)
    check("YOLOX selection is exactly the product-of-maxima rule", np.array_equal(ky, want_y))


class FakeWriter:
    def __init__(self, C):
        self.C = C
        self.layout = None
        self.calls = []

    def set_anchor_layout(self, passes, rule, grid):
        self.layout = (list(passes), dict(rule), dict(grid))

    def add_anchors(self, t_idx, flat, level, box, cls_logit, obj_logit=None, mask=None):
        self.calls.append(dict(t_idx=t_idx, flat=np.asarray(flat), level=np.asarray(level), box=np.asarray(box),
                               cls=np.asarray(cls_logit), obj=None if obj_logit is None else np.asarray(obj_logit),
                               mask=np.asarray(mask)))


def test_collector():
    C = 2
    passes = schema.canonical_passes(("sync", "lag", "withheld"), (1, 2), "step")  # sync, lag1, lag2, withheld
    grid = dict(strides=[8, 16, 32], grid_hw=[[4, 5], [2, 3], [1, 2]], level_offsets=[0, 20, 26])
    A = 28
    fw = FakeWriter(C)
    col = PC.AnchorCollector(fw, passes, PC.anchor_rule("yolox", 0.1, 0.45), grid)
    check("collector declares the layout", fw.layout is not None and
          fw.layout[0] == [(schema.ARMS[a], k) for a, k in passes])
    rng = np.random.default_rng(3)
    box = {p: rng.normal(40, 5, (A, 4)).astype(np.float32) for p in passes}
    cls = {p: np.full((A, C), -8.0, np.float32) for p in passes}
    obj = {p: np.full(A, -8.0, np.float32) for p in passes}
    for p, a in ((("sync", 0), 3), (("lag", 1), 21), (("lag", 2), 27), (("sync", 0), 19)):
        cls[p][a, 1], obj[p][a] = 3.0, 3.0
    col.begin(10)
    for p in (("sync", 0), ("lag", 1), ("lag", 2)):  # withheld absent at this decision time
        col.add_pass(p[0], p[1], box[p], cls[p].astype(np.float16), obj[p])
    check("a pass added twice raises", raises(lambda: col.add_pass("sync", 0, box[("sync", 0)], cls[("sync", 0)],
                                                                   obj[("sync", 0)]), ValueError))
    check("a pass outside the layout raises", raises(lambda: col.add_pass("events_withheld", 0, box[("sync", 0)],
                                                                          cls[("sync", 0)], obj[("sync", 0)]),
                                                     ValueError))
    n = col.end()
    c0 = fw.calls[-1]
    check("collector keeps the selected anchors", n == 4 and c0["flat"].tolist() == [3, 19, 21, 27], str(c0["flat"]))
    check("levels from the level offsets", c0["level"].tolist() == [0, 0, 1, 2], str(c0["level"]))
    check("absent pass has mask False", c0["mask"].shape == (4, 4) and not c0["mask"][:, 3].any() and
          c0["mask"][:, :3].all())
    check("stored values of present passes", np.allclose(c0["box"][1, 1], box[("lag", 1)][19]) and
          np.allclose(c0["cls"][2, 0], cls[("sync", 0)][21]) and c0["obj"].shape == (4, 4) and
          np.all(c0["box"][:, 3] == 0) and c0["cls"].dtype == np.float32)
    col.begin(11)
    col.add_pass("sync", 0, box[("sync", 0)], np.full((A, C), -8.0, np.float32), np.full(A, -8.0, np.float32))
    n0 = col.end()
    check("a decision time without kept anchors is still recorded", n0 == 0 and fw.calls[-1]["t_idx"] == 11 and
          fw.calls[-1]["box"].shape == (0, 4, 4) and fw.calls[-1]["level"].shape == (0,))
    col.begin(12)
    col.add_pass("sync", 0, box[("sync", 0)], cls[("sync", 0)], None)
    check("YOLOX without objectness raises in end()", raises(col.end, ValueError))
    col.begin(13)
    check("collector: no pass at all still records the time", col.end() == 0 and fw.calls[-1]["t_idx"] == 13)
    # RetinaNet collector with the real writer: round trip into the shard arrays
    w = schema.ShardWriter("cafr_test", "rec0", num_classes=C)
    rpass = schema.canonical_passes(("sync", "withheld"), (), "stateless")
    rcol = PC.AnchorCollector(w, rpass, PC.anchor_rule("retinanet", 0.05, 0.5), dict(level_offsets=[0, 18],
                                                                                     per_cell=9, hw=[64, 64]))
    rcol.begin(4)
    c = np.full((24, C), -6.0, np.float32)
    c[20, 0] = 0.0
    rcol.add_pass("withheld", 0, np.zeros((24, 4), np.float32), c)
    rcol.end()
    arr = w.arrays(schema.make_labels([0] * 5, [np.zeros((0, 4))] * 5, [np.zeros(0)] * 5))
    check("RetinaNet collector with the shard writer", arr["anc_flat"].tolist() == [20] and
          arr["anc_level"].tolist() == [1] and arr["anc_mask"].tolist() == [[False, True]] and "anc_obj" not in arr
          and json.loads(str(arr["meta"]))["anchor_rule"]["cmp"] == ">")


def test_check_cell(tmp):
    out = os.path.join(tmp, "cell")
    os.makedirs(out, exist_ok=True)
    for f in os.listdir(out):
        os.remove(os.path.join(out, f))
    sig = PC.json_signature(host="era", ckpt="/x/a.ckpt", stride=1, stored_arms=[[0, 0], [1, 1]])
    with open(os.path.join(out, "manifest_part0.json"), "w", encoding="utf-8") as f:
        json.dump({"signature": sig, "seconds": 1.0}, f)
    with open(os.path.join(out, "manifest_broken.json"), "w", encoding="utf-8") as f:
        f.write("{not json")
    check("identical signature passes", exit_text(lambda: PC.check_cell(out, dict(sig), "probe_era")) is None and
          raises(lambda: PC.check_cell(out, dict(sig), "probe_era"), Exception) is False)
    other = dict(sig, stride=2)
    t = exit_text(lambda: PC.check_cell(out, other, "probe_era"))
    check("different signature exits", t is not None and t.startswith("[!] probe_era:") and "stride" in t and
          "use another --cell" in t, t)
    check("empty folder passes", exit_text(lambda: PC.check_cell(os.path.join(tmp, "empty_cell"), sig, "x")) is None)


def test_dropout_plan():
    fr, ev = [], []
    for step in range(200):
        a, b = PC.dropout_plan(20261124, step, step % 5, 1000)
        fr.append(a)
        ev.append(b)
    fr, ev = np.concatenate(fr), np.concatenate(ev)
    check("dropout rates 0.15 +- 0.005 over 200,000 rows", fr.size == 200_000 and abs(fr.mean() - 0.15) < 0.005 and
          abs(ev.mean() - 0.15) < 0.005, f"frame {fr.mean():.4f} events {ev.mean():.4f}")
    check("never both inputs dropped", not np.any(fr & ev) and fr.dtype == bool and ev.dtype == bool)
    a1, b1 = PC.dropout_plan(3, 17, 2, 64)
    a2, b2 = PC.dropout_plan(3, 17, 2, 64)
    a3, b3 = PC.dropout_plan(3, 18, 2, 64)
    a4, _ = PC.dropout_plan(3, 17, 3, 64)
    check("same (seed, step, tidx) repeats exactly", np.array_equal(a1, a2) and np.array_equal(b1, b2))
    check("different steps or time indices differ", not (np.array_equal(a1, a3) and np.array_equal(b1, b3)) and
          not np.array_equal(a1, a4))
    z_f, z_e = PC.dropout_plan(1, 1, 1, 500, p_frame=0.0, p_events=0.0)
    check("zero probabilities drop nothing", not z_f.any() and not z_e.any())
    check("probabilities above 1 in total raise", raises(lambda: PC.dropout_plan(1, 1, 1, 5, 0.6, 0.6), ValueError))


def main(tmp):
    os.makedirs(tmp, exist_ok=True)
    os.environ["P11_LOCAL_TEST"] = "1"
    test_sidecar(tmp)
    test_blank_frames()
    test_check_arms()
    test_variant_helpers()
    test_select_anchors()
    test_collector()
    test_check_cell(tmp)
    test_dropout_plan()
    print("SELFTEST probecommon", "FAILED: " + ", ".join(FAILS) if FAILS else "ALL PASSED")
    return 1 if FAILS else 0


if __name__ == "__main__":
    os.environ.setdefault("P11_LOCAL_TEST", "1")
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "."))
