"""Self-test of the DAGr probe (WP22) without torch, DAGr or DSEC data.

Run: P11_LOCAL_TEST=1 python tests/selftest_probe_dagr.py <tmpdir>

py_compile of hosts/dagr/probe_dagr.py; bash -n of setup_env.sh and run_dagr.sh when bash exists; the module is
imported (torch and DAGr load inside the model class only) and its pure functions are checked: pairing of label times
to DAGr's test pairs (i - 1, i) and the event-window boundaries, DAGr's ground-truth filter (strict inequalities, the
scale by 1/2, the crop, the class map), candidate flat indices with offsets 0 and 140 and edge clipping, padding to K
rows, the readout and event-support flag on synthetic head maps, DAGr's event preprocessing and test crop, the arm
gate and the cap check, and count-only planning on a synthetic tracks array (shard arrays and metadata).
The torch_geometric 2.6.1 / torch 2.8 patches run on stand-ins of both libraries: the stand-ins reproduce DAGr's
RecursionError and the atomic scatter path, apply_compat repairs both, sets torch 1.11's TF32 flags, is idempotent and
refuses a broken environment; with torch installed (tensors on the CPU only), the inlined Cartesian body is compared
with a torch_geometric 2.6-style forward and check_compat runs end to end.
"""
import os
import py_compile
import shutil
import subprocess
import sys
import types

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "hosts", "dagr"))
from p11 import plan, schema  # noqa: E402

PROBE = os.path.join(ROOT, "hosts", "dagr", "probe_dagr.py")
SHELLS = [os.path.join(ROOT, "hosts", "dagr", n) for n in ("setup_env.sh", "run_dagr.sh")]
FAILS = []
TRACK_DT = np.dtype([("t", "<u8"), ("x", "<f4"), ("y", "<f4"), ("w", "<f4"), ("h", "<f4"), ("class_id", "u1"),
                     ("class_confidence", "<f4"), ("track_id", "<u4")])


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  ({info})" if info else ""))
    if not cond:
        FAILS.append(name)


def exit_text(fn):
    try:
        fn()
    except SystemExit as e:
        return str(e.code if e.code is not None else "")
    except Exception as e:  # noqa: BLE001
        return "other exception: {!r}".format(e)
    return None


def tracks(rows):
    """rows: (t, x, y, w, h, class_id, track_id) in DSEC pixels (640 x 480)."""
    a = np.zeros(len(rows), dtype=TRACK_DT)
    for i, (t, x, y, w, h, c, tr) in enumerate(rows):
        a[i] = (t, x, y, w, h, c, 1.0, tr)
    return a


def test_compile(tmp):
    try:
        py_compile.compile(PROBE, doraise=True, cfile=os.path.join(tmp, "probe_dagr.pyc"))
        ok = True
    except py_compile.PyCompileError as e:
        ok = False
        print(e)
    check("py_compile hosts/dagr/probe_dagr.py", ok)
    bash = shutil.which("bash")
    for sh in SHELLS:
        if bash is None:
            print("PASS bash -n {} skipped (no bash on this machine)".format(os.path.basename(sh)))
            continue
        r = subprocess.run([bash, "-n", sh.replace("\\", "/")], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        check("bash -n hosts/dagr/" + os.path.basename(sh), r.returncode == 0, r.stdout.decode("utf-8", "replace"))


def test_import():
    before = set(sys.modules)
    import probe_dagr as D
    heavy = sorted(m for m in set(sys.modules) - before if m.split(".")[0] in
                   ("torch", "torch_geometric", "dagr", "dsec_det", "h5py", "hdf5plugin", "cv2", "yolox"))
    check("import loads neither torch nor DAGr", not heavy, ", ".join(heavy))
    return D


def test_filter(D):
    w = np.array([10.0, 10.5, 11.0, 30.0, 10.0001, 40.0], np.float32)
    h = np.array([20.0, 10.5, 11.0, 10.0, 12.0, 11.0], np.float32)
    got = D.gt_filter(w, h).tolist()
    # w = 10 fails (strict); 10.5 x 10.5 has a diagonal of 14.85 < 15; 11 x 11 passes (15.56); h = 10 fails
    check("ground-truth filter: w > 10, h > 10, diagonal > 15 (strict)", got == [False, False, True, False, True, True],
          str(got))
    tr = tracks([(1000, 100, 100, 40, 40, 2, 7),    # car kept: 20 x 20 after the scale
                 (1000, 100, 100, 40, 40, 1, 8),    # rider dropped
                 (1000, 200, 100, 22, 22, 0, 9),    # pedestrian 11 x 11 kept
                 (1000, 300, 100, 20, 40, 4, 10),   # truck -> car, w = 10 dropped (strict)
                 (1000, 620, 420, 60, 60, 3, 11),   # bus -> car, cropped to x2 319, y2 214: 9 x 4 dropped
                 (1000, 600, 380, 60, 60, 3, 12)])  # bus -> car, 300..319 x 190..214 -> 19 x 24 kept
    d = D.dagr_tracks(tr)
    check("class map car/bus/truck -> 0, pedestrian -> 1, rider -> -1", d["cls"].tolist() == [0, -1, 1, 0, 0, 0])
    check("kept mask", d["keep"].tolist() == [True, False, True, False, False, True], str(d["keep"].tolist()))
    check("scale by 1/2 and crop to [0, 319] x [0, 214]", np.allclose([d["x1"][5], d["y1"][5], d["x2"][5], d["y2"][5]],
                                                                      [300, 190, 319, 214]) and d["x2"][4] == 319.0)


def synthetic_recording(D):
    """10 images 50 ms apart; kept boxes on images 0, 1, 2, 4, 5, 6, 7, 9 (image 3 has only a rider, image 8 none)."""
    ts = np.arange(10, dtype=np.int64) * 50_000 + 1_000_000
    rows = []
    for i in (0, 1, 2, 4, 5, 6, 7, 9):
        rows.append((ts[i], 100 + 8 * i, 120, 60, 50, 2, 1))      # car moving right, track 1
        rows.append((ts[i], 400 - 6 * i, 200, 30, 70, 0, 2))      # pedestrian moving left, track 2
    rows.append((ts[3], 100, 120, 60, 50, 1, 3))                  # rider only on image 3
    return ts, tracks(rows)


def test_pairs(D):
    ts, tr = synthetic_recording(D)
    lab = D.dagr_labels(ts, tr)
    check("label images are those with a kept box", lab["lab_frames"] == [0, 1, 2, 4, 5, 6, 7, 9], str(lab["lab_frames"]))
    check("DAGr pairs (k, k + 1) of consecutive label images", lab["pairs"].tolist() == [[0, 1], [1, 2], [4, 5],
                                                                                          [5, 6], [6, 7]],
          str(lab["pairs"].tolist()))
    dec, skipped = D.decision_pairs(lab["pairs"], 3)
    check("decisions need frames i - 3 >= 0; the others are skipped and counted",
          dec == [(4, 5), (5, 6), (6, 7)] and skipped == 2, f"{dec} skipped {skipped}")
    dec2, _ = D.decision_pairs(lab["pairs"], 3, stride=2)
    check("stride keeps every second decision", dec2 == [(4, 5), (6, 7)])
    check("event window of the decision at image 5 is [t_4, t_5)", D.event_window(ts, 5) == (int(ts[4]), int(ts[5])))
    check("no window before the first image", exit_text(lambda: D.event_window(ts, 0)) is not None)
    check("every stored label is evaluated", all(e.all() for e in lab["evalf"]))


def test_candidates(D):
    cells, prim = D.candidate(np.array([300.0, 100.0, 320.0, 120.0]))  # centre x 310 >= 308
    check("edge centre maps to the last column, flat offsets 0 and 140",
          cells[0][1:] == (5, 13, 83) and cells[1][1:] == (2, 6, 160) and prim == 0, str(cells))
    cells, prim = D.candidate(np.array([10.0, 10.0, 90.0, 80.0]))      # s = sqrt(80 x 70) = 74.8 -> level 1
    check("primary level by size, capped at level 1", prim == 1 and cells[1][3] == 140 + 1 * 7 + 1, str(cells))
    cells, prim = D.candidate(np.array([0.0, 0.0, 400.0, 300.0]))      # s > 96: level 2 capped at 1
    check("sizes above 96 px read level 1", prim == 1)


def test_rows_and_readout(D):
    sync = np.full((215, 320, 3), 7, np.uint8)
    frames = [np.full((215, 320, 3), v, np.uint8) for v in (1, 2, 3)]
    rows, n = D.pad_rows(frames, sync, 8)
    check("padding to K rows with the synchronous frame", len(rows) == 8 and n == 3 and all(r is sync for r in rows[3:])
          and rows[:3] == frames)
    check("a chunk above K is refused", exit_text(lambda: D.pad_rows(frames * 3, sync, 8)) is not None)
    rng = np.random.default_rng(1)
    head = rng.random((8, 175, 7)).astype(np.float32)
    cells, prim = D.candidate(np.array([300.0, 100.0, 320.0, 120.0]))
    box, obj, cls = D.readout(head, 2, cells)
    check("readout at the candidate cells of row 2", np.array_equal(box[0], head[2, 83, :4])
          and obj[1] == head[2, 160, 4] and np.array_equal(cls[1], head[2, 160, 5:7]))
    gnn = {0: np.zeros((8, 2, 10, 14), np.float32), 1: np.zeros((8, 2, 5, 7), np.float32)}
    check("no GNN value at the cell: frame-only prediction (0)", D.ev_support(gnn, 2, cells, prim) == 0)
    gnn[0][2, 1, 5, 13] = -0.3
    check("a GNN value at the primary cell: event support (1)", D.ev_support(gnn, 2, cells, prim) == 1
          and D.ev_support(gnn, 3, cells, prim) == 0)
    check("no map: not applicable (-1)", D.ev_support({}, 2, cells, prim) == -1)


def test_events(D):
    ev = {"x": np.array([5, 319, 10, 7], np.uint16), "y": np.array([3, 214, 215, 239], np.uint16),
          "t": np.array([100, 200, 300, 400], np.int64) + 10 ** 9, "p": np.array([0, 1, 1, 0], np.uint8)}
    out = D.preprocess_events(ev)
    check("events below row 215 only", out["x"].tolist() == [5, 319] and out["y"].tolist() == [3, 214])
    check("times relative to the last kept event plus 1 s", out["t"].tolist() == [999_900, 1_000_000])
    check("polarity 2p - 1 as int8 (N, 1)", out["p"].dtype == np.int8 and out["p"].ravel().tolist() == [-1, 1]
          and out["p"].shape == (2, 1))
    empty = D.preprocess_events({k: v[:0] for k, v in ev.items()})
    check("an empty window stays empty", len(empty["t"]) == 0 and empty["p"].shape == (0, 1))
    cr, n_out = D.test_crop(out)
    check("test crop keeps x <= 319 and y <= 214 (inclusive)", n_out == 0 and cr is out)
    wide = dict(out, x=np.array([5, 320], np.int64))
    cr2, n2 = D.test_crop(wide)
    check("test crop removes x = 320", n2 == 1 and cr2["x"].tolist() == [5] and len(cr2["t"]) == 1)


def test_settings(D):
    def args(arms="sync,lag,shift", ks="1,2,3", cap=96, ck="2", k=8):
        return types.SimpleNamespace(arms=arms, ks=ks, control_ks=ck, max_variants=cap, batch_k=k)
    arms, ks, cks, passes = D.run_settings(args("sync,lag,shift,shift_rand,shift_cross,shift_away,paste_disp,"
                                               "paste_app"))
    check("main arms; base passes sync and lag 1-3", passes == [("sync", 0), ("lag", 1), ("lag", 2), ("lag", 3)]
          and ks == (1, 2, 3) and cks == (2,))
    for arm in ("withheld", "events_withheld"):
        t = exit_text(lambda: D.run_settings(args("sync,lag," + arm)))
        check(f"DAGr refuses {arm}", t is not None and t.startswith("[!]"), t)
    t = exit_text(lambda: D.run_settings(args(cap=3)))
    check("a cap below the 4 base passes exits", t is not None and "base passes" in t, t)
    t = exit_text(lambda: D.run_settings(args(ks="1,2,3,4")))
    check("lags above 3 are refused on DSEC", t is not None and "1 to 3" in t, t)
    t = exit_text(lambda: D.run_settings(args(k=0)))
    check("--batch-k 0 is refused", t is not None, t)


def test_count_only(D):
    ts, tr = synthetic_recording(D)
    rec = D.DagrRecording("zurich_city_test_a", ts, tr)
    a = types.SimpleNamespace(cell="dagr_dsec", ckpt="/x/dagr_s_50.pth", stride=1, batch_k=8, dets=True,
                              count_only=True)
    arms = ("sync", "lag", "shift", "shift_rand", "shift_cross", "shift_away", "paste_disp", "paste_app")
    cfg_plan = dict(plan.DEFAULT, ks=(1, 2, 3), arms=arms, control_ks=(2,), max_variants=96, quant_px=1.0,
                    min_box_px=D.GT_MIN_SIDE)
    passes = schema.canonical_passes(arms, (1, 2, 3), "stateless")
    run = dict(stored_arms=[[schema.arm_code(x), int(k)] for x, k in passes], host_post={"conf": D.HOST_CONF})
    w, lab, logs = D.probe_recording(None, rec, a, cfg_plan, run)
    out = w.arrays(lab)
    import json
    meta = json.loads(str(out["meta"]))
    check("count-only: one planned sync and three lag passes per decision", logs.get("planned_sync_k0") == 3
          and all(logs.get("planned_lag_k{}".format(k)) == 3 for k in (1, 2, 3)), str({k: v for k, v in logs.items()
                                                                                       if k.startswith("planned")}))
    check("count-only: shift variants planned for the moving objects", logs.get("planned_shift_k1", 0) > 0)
    check("count-only: no rows, decisions flagged on label images 5, 6, 7", len(w) == 0
          and out["lab_decision"].tolist() == [0, 0, 0, 0, 1, 1, 1, 0]
          and out["lab_frame_idx"].tolist() == [0, 1, 2, 4, 5, 6, 7, 9])
    check("count-only metadata (plan, plan_hw, mode, reference, pairs)", meta["count_only"] is True
          and meta["plan_hw"] == [215, 320] and meta["mode"] == "stateless" and meta["reference"] == "lag1"
          and meta["pairs"] == 5 and meta["pairs_skipped_kmax"] == 2 and meta["plan"]["arms"][0] == "sync"
          and meta["num_levels"] == 2 and meta["class_names"] == ["car", "pedestrian"])
    check("given track ids kept in lab_track", set(out["lab_track"].tolist()) == {1, 2})


def compat_standins(torch_mod=None):
    """Stand-ins of torch_geometric 2.6.1 (BaseTransform.__call__ = forward of a shallow copy, Cartesian with its body
    in forward, an Aggregation whose reduce scatters unless deterministic, SumAggregation, Data) and of DAGr's
    Cartesian at 0b1d3170. With torch_mod None the helpers return tuples that record their arguments."""
    import copy
    S = types.SimpleNamespace()

    class BaseTransform:
        def __call__(self, data):
            return self.forward(copy.copy(data))

    class TCartesian(BaseTransform):  # torch_geometric 2.6.1 transforms/cartesian.py
        def __init__(self, norm=True, max_value=None, cat=True, interval=(0.0, 1.0)):
            self.norm, self.max, self.cat, self.interval = norm, max_value, cat, interval

        def forward(self, data):
            (row, col), pos, pseudo = data.edge_index, data.pos, data.edge_attr
            cart = pos[row] - pos[col]
            cart = cart.view(-1, 1) if cart.dim() == 1 else cart
            if self.norm and cart.numel() > 0:
                max_val = float(cart.abs().max()) if self.max is None else self.max
                length = self.interval[1] - self.interval[0]
                center = (self.interval[0] + self.interval[1]) / 2
                cart = length * cart / (2 * max_val) + center
            if pseudo is not None and self.cat:
                pseudo = pseudo.view(-1, 1) if pseudo.dim() == 1 else pseudo
                data.edge_attr = torch_mod.cat([pseudo, cart.type_as(pseudo)], dim=-1)
            else:
                data.edge_attr = cart
            return data

    class Module:  # the part of torch.nn.Module used here: a call runs forward
        def __call__(self, *a, **k):
            return self.forward(*a, **k)

    class DagrCartesian(Module):  # DAGr src/dagr/model/layers/components.py L25-35
        def __init__(self, *args, **kwargs):
            TCartesian.__init__(self, *args, **kwargs)

        def forward(self, data):
            if data.edge_index.shape[1] > 0:
                return TCartesian.__call__(self, data)
            data.edge_attr = torch_mod.zeros((0, 3), dtype=data.x.dtype, device=data.x.device)
            return data

    class Data:
        def __init__(self, **kw):
            self.__dict__.update(kw)

        def __getattr__(self, k):  # absent attributes read as None, as on torch_geometric's Data
            if k.startswith("__"):
                raise AttributeError(k)
            return None

        def __copy__(self):
            out = Data()
            out.__dict__.update(self.__dict__)
            return out

    aggr = types.ModuleType("aggr_base_standin")
    aggr.calls = []

    def expand_left(ptr, dim, dims):
        aggr.calls.append("expand_left")
        return ptr

    def segment(x, ptr, reduce="sum"):
        aggr.calls.append("segment")
        if torch_mod is None:
            return ("segment", x, ptr, reduce)
        p = [int(v) for v in ptr]
        return torch_mod.stack([x[a:b].sum(0) for a, b in zip(p[:-1], p[1:])])

    def scatter(x, index, dim=0, dim_size=None, reduce="sum"):
        aggr.calls.append("scatter")
        if torch_mod is None:
            return ("scatter", x, index, dim, dim_size, reduce)
        return torch_mod.zeros(dim_size, x.shape[1], dtype=x.dtype).index_add_(0, index, x)

    class Aggregation(Module):  # torch_geometric 2.6.1 nn/aggr/base.py
        _deterministic = False

        def __call__(self, x, index=None, ptr=None, dim_size=None, dim=-2):
            return self.forward(x, index, ptr, dim_size, dim)

        def reduce(self, x, index=None, ptr=None, dim_size=None, dim=-2, reduce="sum"):
            if ptr is not None and (index is None or self._deterministic):
                ptr = aggr.expand_left(ptr, dim, dims=x.dim())
                return aggr.segment(x, ptr, reduce=reduce)
            return aggr.scatter(x, index, dim, dim_size, reduce)

    class SumAggregation(Aggregation):
        def forward(self, x, index=None, ptr=None, dim_size=None, dim=-2):
            return self.reduce(x, index, ptr, dim_size, dim, reduce="sum")

    aggr.Aggregation, aggr.expand_left, aggr.segment, aggr.scatter = Aggregation, expand_left, segment, scatter
    S.T = types.SimpleNamespace(Cartesian=TCartesian)
    S.TCartesian, S.DagrCartesian, S.Data, S.aggr, S.SumAggregation = TCartesian, DagrCartesian, Data, aggr, \
        SumAggregation
    return S


def fake_torch():
    """torch 2.8 defaults for the two TF32 flags; zeros and cat record their arguments."""
    return types.SimpleNamespace(
        backends=types.SimpleNamespace(cuda=types.SimpleNamespace(matmul=types.SimpleNamespace(allow_tf32=False)),
                                       cudnn=types.SimpleNamespace(allow_tf32=False)),
        zeros=lambda shape, dtype=None, device=None: ("zeros", tuple(shape)),
        cat=lambda xs, dim=-1: ("cat", len(xs), dim))


def test_compat(D):
    patches = ["cartesian_pyg231", "reduce_pyg231", "tf32_torch111"]
    check("COMPAT names the versions and the three patches", D.COMPAT.startswith("pyg-2.6.1/torch-2.8")
          and all(p in D.COMPAT for p in patches), D.COMPAT)
    ok_typing = types.SimpleNamespace(WITH_TORCH_SCATTER=True, WITH_TORCH_SPARSE=True)
    S = compat_standins(None)
    comp = types.SimpleNamespace(Cartesian=S.DagrCartesian)
    edged = S.Data(x=None, pos=None, edge_index=types.SimpleNamespace(shape=(2, 5)))
    try:
        S.DagrCartesian(norm=True, cat=False, max_value=0.03125)(edged)
        recursion = False
    except RecursionError:
        recursion = True
    check("stand-ins reproduce DAGr's RecursionError under a torch_geometric 2.6 BaseTransform", recursion)
    agg = S.SumAggregation()
    X = types.SimpleNamespace(dim=lambda: 2)
    agg(X, "I", ptr="P", dim_size=3)
    check("stand-in torch_geometric 2.6 reduce scatters although the CSR pointer is given", S.aggr.calls == ["scatter"])

    ft = fake_torch()
    rec = D.apply_compat(ft, comp, S.aggr, ok_typing, net=types.SimpleNamespace(Cartesian=S.DagrCartesian),
                         environ={})
    check("apply_compat returns COMPAT, the patches, the TF32 flags and the TF32 environment",
          rec["compat"] == D.COMPAT and rec["patches"] == patches and rec["tf32"] == {"matmul": True, "cudnn": True}
          and rec["env"] == {"NVIDIA_TF32_OVERRIDE": None, "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE": None}, str(rec))
    check("TF32 for cuBLAS matmuls and cuDNN as torch 1.11's defaults",
          ft.backends.cuda.matmul.allow_tf32 is True and ft.backends.cudnn.allow_tf32 is True)
    m = S.DagrCartesian(norm=True, cat=False, max_value=0.03125)
    z = S.Data(x=types.SimpleNamespace(dtype="float32", device="cpu"), pos=None,
               edge_index=types.SimpleNamespace(shape=(2, 0)))
    check("patched Cartesian keeps DAGr's zero-edge branch, in place", m(z) is z and z.edge_attr == ("zeros", (0, 3)))
    S.aggr.calls.clear()
    r = agg(X, "I", ptr="P", dim_size=3)
    check("patched reduce: segment path when given the CSR pointer (torch_geometric 2.3.1)",
          S.aggr.calls == ["expand_left", "segment"] and r == ("segment", X, "P", "sum")
          and S.aggr.Aggregation.reduce.segment_calls == 1, str(S.aggr.calls))
    S.aggr.calls.clear()
    r = agg(X, "I", dim_size=3)
    check("patched reduce: scatter by index without the pointer", S.aggr.calls == ["scatter"]
          and r == ("scatter", X, "I", -2, 3, "sum") and S.aggr.Aggregation.reduce.segment_calls == 1)
    check("patched reduce: neither index nor pointer is refused",
          exit_text(lambda: agg(X, None, dim_size=3)) is not None)
    f1, r1 = S.DagrCartesian.forward, S.aggr.Aggregation.reduce
    D.apply_compat(ft, comp, S.aggr, ok_typing, environ={})
    check("a second apply_compat changes nothing", S.DagrCartesian.forward is f1 and S.aggr.Aggregation.reduce is r1)

    S2 = compat_standins(None)
    comp2 = types.SimpleNamespace(Cartesian=S2.DagrCartesian)
    no_scatter = types.SimpleNamespace(WITH_TORCH_SCATTER=False, WITH_TORCH_SPARSE=True)
    t = exit_text(lambda: D.apply_compat(fake_torch(), comp2, S2.aggr, no_scatter, environ={}))
    check("refused when torch_geometric cannot use torch_scatter", t is not None and "torch_scatter" in t, t)
    t = exit_text(lambda: D.apply_compat(fake_torch(), comp2, S2.aggr, types.SimpleNamespace(WITH_TORCH_SCATTER=True),
                                         environ={}))
    check("refused when torch_geometric cannot use torch_sparse", t is not None and "torch_sparse" in t, t)
    t = exit_text(lambda: D.apply_compat(fake_torch(), comp2, S2.aggr, ok_typing,
                                         environ={"NVIDIA_TF32_OVERRIDE": "0"}))
    check("refused under NVIDIA_TF32_OVERRIDE=0", t is not None and "NVIDIA_TF32_OVERRIDE" in t, t)
    t = exit_text(lambda: D.apply_compat(fake_torch(), comp2, S2.aggr, ok_typing,
                                         net=types.SimpleNamespace(Cartesian=object), environ={}))
    check("refused when net.py holds another Cartesian class", t is not None and "Cartesian" in t, t)
    bare = types.ModuleType("bare")
    bare.Aggregation = S2.aggr.Aggregation
    t = exit_text(lambda: D.apply_compat(fake_torch(), comp2, bare, ok_typing, environ={}))
    check("refused when torch_geometric lacks expand_left, segment or scatter", t is not None and "segment" in t, t)
    check("a refusal patches nothing", not hasattr(S2.DagrCartesian.forward, "p11_compat")
          and not hasattr(S2.aggr.Aggregation.reduce, "p11_compat"))

    with open(D.__file__, encoding="utf-8") as f:
        src = f.read()
    init = src[src.index("class Dagr:"):src.index("    def event_data")]
    a, c, b = init.find("apply_compat("), init.find("check_compat("), init.find("DAGR(fl")
    check("Dagr applies and tests the patches before it builds the model", 0 < a < c < b)
    check("signature records COMPAT and TF32; manifest the patch record; y and p leave the event data",
          "compat=COMPAT" in src and "TF32 cuBLAS" in src and "compat=None if model is None else model.compat" in src
          and "data.y = None" in src and "data.p = None" in src)

    try:
        import torch
    except Exception:  # noqa: BLE001
        print("PASS compatibility patches on torch tensors skipped (no torch on this machine)")
        return
    S3 = compat_standins(torch)
    fwd = D.cartesian_forward_pyg231(torch)
    g = torch.Generator().manual_seed(3)
    pos = torch.rand(7, 3, generator=g)
    ei = torch.tensor([[0, 1, 2, 3, 4, 6, 5], [1, 2, 3, 4, 5, 0, 5]])
    for norm, mx, cat in ((True, 0.03125, False), (True, 0.1, False), (True, 0.1, True), (False, None, False),
                          (True, None, False)):
        pseudo = torch.rand(7, 2, generator=g) if cat else None
        d = S3.Data(x=torch.zeros(7, 1), pos=pos, edge_index=ei, edge_attr=pseudo)
        out = fwd(types.SimpleNamespace(norm=norm, max=mx, cat=cat), d)
        ref = S3.TCartesian(norm=norm, max_value=mx, cat=cat)(S3.Data(pos=pos, edge_index=ei, edge_attr=pseudo))
        same = torch.equal(d.edge_attr, ref.edge_attr) if mx is not None or not norm else \
            torch.allclose(d.edge_attr, ref.edge_attr, rtol=1e-6, atol=0.0)
        check("inlined Cartesian equals a torch_geometric 2.6-style forward (norm {}, max {}, cat {}), in place".format(
            norm, mx, cat), out is d and same and tuple(d.edge_attr.shape) == ((7, 5) if cat else (7, 3)))
    comp3 = types.SimpleNamespace(Cartesian=S3.DagrCartesian)
    t = exit_text(lambda: D.check_compat(torch, S3.T, comp3, S3.aggr, S3.SumAggregation, S3.Data))
    check("check_compat fails on the unpatched stand-ins", t is not None, t)
    D.apply_compat(torch, comp3, S3.aggr, ok_typing, environ={})
    t = exit_text(lambda: D.check_compat(torch, S3.T, comp3, S3.aggr, S3.SumAggregation, S3.Data))
    check("check_compat passes on the patched stand-ins", t is None, t)
    good = S3.aggr.Aggregation.reduce

    def ignores_ptr(self, x, index=None, ptr=None, dim_size=None, dim=-2, reduce="sum"):
        return S3.aggr.scatter(x, index, dim, dim_size, reduce)
    ignores_ptr.segment_calls = 0
    S3.aggr.Aggregation.reduce = ignores_ptr
    t = exit_text(lambda: D.check_compat(torch, S3.T, comp3, S3.aggr, S3.SumAggregation, S3.Data))
    S3.aggr.Aggregation.reduce = good
    check("check_compat catches a reduce that ignores the CSR pointer", t is not None and "segment" in t, t)

    def lut_original(self, x_j, edge_attr):  # DAGr src/dagr/model/layers/spline_conv.py L39-47
        m = self.attr_remapping_matrix
        dx_index = (edge_attr[:, 0] * m[0, 0] + m[0, -1] + 1e-3).long()
        dy_index = (edge_attr[:, 1] * m[1, 1] + m[1, -1] + 1e-3).long()
        weights = self.lut_weights[dx_index, dy_index]
        return torch.einsum("nio,ni->no", weights, x_j)
    conv = types.SimpleNamespace(lut_weights=torch.randn(9, 9, 3, 5, generator=g),
                                 attr_remapping_matrix=torch.tensor([[8.0, 0.0, 0.0], [0.0, 8.0, 0.0]]))
    ea = torch.rand(103, 2, generator=g)
    xj = torch.randn(103, 3, generator=g)
    ref = lut_original(conv, xj, ea)
    whole = D.message_lut_chunked(torch)(conv, xj, ea)
    parts = D.message_lut_chunked(torch, max_bytes=3 * 5 * 4 * 7)(conv, xj, ea)  # 7 edges per chunk, 15 chunks
    check("message_lut_chunked: bit-equal to DAGr's message_lut when the edges fit, equal up to float rounding in "
          "chunks of 7 edges", torch.equal(whole, ref) and parts.shape == ref.shape
          and torch.allclose(parts, ref, rtol=1e-6, atol=1e-6), str(float((parts - ref).abs().max())))
    check("message_lut_chunked: no edges give an empty (0, C_out) result",
          tuple(D.message_lut_chunked(torch, 60)(conv, xj[:0], ea[:0]).shape) == (0, 5))


class FakeDagr:
    """The model interface probe_recording uses, without torch: every row of the head and the dense GNN maps carries the
    first pixel of its frame, plus row_bias times the batch position (0 for a row-equivalent model)."""

    def __init__(self, K=8, row_bias=0.0):
        self.K, self.row_bias, self.calls, self.segment_calls_last = K, row_bias, [], 22

    def event_data(self, ev, t0, t1, sync_np):
        return ("data", t0, t1, len(ev["t"]))

    def forward(self, data, frames):
        if len(frames) != self.K:
            raise ValueError("K rows")
        self.calls.append([int(f.flat[0]) for f in frames])
        val = np.array([float(f.flat[0]) + self.row_bias * r for r, f in enumerate(frames)], np.float32)
        head = np.zeros((self.K, 175, 7), np.float32) + val[:, None, None]
        gnn = {0: np.zeros((self.K, 2, 10, 14), np.float32) + val[:, None, None, None],
               1: np.zeros((self.K, 2, 5, 7), np.float32) + val[:, None, None, None]}
        dets = [{"boxes": np.zeros((1, 4), np.float32) + v, "scores": np.full(1, 0.5, np.float32),
                 "labels": np.zeros(1, np.int64)} for v in val]
        return head, gnn, dets

    def diagnose_rows(self, data, frame):
        h1, g1, _ = self.forward(data, [frame] * self.K)
        h2, _, _ = self.forward(data, [frame] * self.K)
        rows = [float(np.abs(h1[r] - h1[0]).max()) for r in range(self.K)]
        apart = [dict(module="pool1", kind="graph", n0=3, n1=3, d_pos=max(rows))] if max(rows) > 0 else []
        return dict(hooks=3, records=3, records_apart=len(apart), first_apart=apart[0] if apart else None,
                    first_apart_big=apart[0] if apart and max(rows) > 1e-4 else None,
                    apart=apart, errors=[], head_row_maxdiff=rows, gnn_row_maxdiff=rows,
                    head_repeat_maxdiff=float(np.abs(h2 - h1).max()), gnn_repeat_maxdiff=0.0)


def test_rows(D, tmp):
    """The model path of probe_recording with a fake model and synthetic events (numpy only), then row_summary and
    diverges on torch tensors when torch is installed."""
    import json
    ts, tr = synthetic_recording(D)
    arms = ("sync", "lag")
    cfg_plan = dict(plan.DEFAULT, ks=(1, 2, 3), arms=arms, control_ks=(), max_variants=96, quant_px=1.0,
                    min_box_px=D.GT_MIN_SIDE)
    passes = schema.canonical_passes(arms, (1, 2, 3), "stateless")
    run = dict(stored_arms=[[schema.arm_code(x), int(k)] for x, k in passes], host_post={"conf": D.HOST_CONF})
    for bias, cell in ((0.0, "x_dagr_try_eq"), (0.01, "x_dagr_try_bias")):
        rec = D.DagrRecording("zurich_city_test_a", ts, tr)
        rec.frame = lambda j: np.full((215, 320, 3), 10 + 3 * j, np.uint8)
        rec.events = lambda i: ({"x": np.array([5, 9], np.int64), "y": np.array([5, 6], np.int64),
                                 "t": np.array([1, 2], np.int64), "p": np.ones((2, 1), np.int8)}, 0,
                                int(ts[i - 1]), int(ts[i]))
        model = FakeDagr(row_bias=bias)
        a = types.SimpleNamespace(cell=cell, ckpt="/x/dagr_s_50.pth", stride=1, batch_k=8, dets=True, count_only=False,
                                  diag=True, out=tmp)
        w, lab, logs = D.probe_recording(model, rec, a, cfg_plan, run)
        dpath = os.path.join(tmp, cell, "diag_rows_zurich_city_test_a.json")
        diag = json.load(open(dpath, encoding="utf-8")) if os.path.exists(dpath) else {}
        sync_px = 10 + 3 * 5  # the first decision is at image 5
        if bias == 0.0:
            check("probe loop: diagnostic forwards of K identical synchronous frames come first",
                  model.calls[0] == [sync_px] * 8 and model.calls[1] == [sync_px] * 8, str(model.calls[:2]))
            check("probe loop: first chunk forwarded, then repeated, then reversed (4 real rows, 4 padding)",
                  model.calls[2] == [sync_px, 10 + 12, 10 + 9, 10 + 6] + [sync_px] * 4
                  and model.calls[3] == model.calls[2] and model.calls[4] == model.calls[2][::-1],
                  str(model.calls[2:5]))
            check("probe loop: a row-equivalent model reads 0 in every row, repeat and reverse check",
                  all(logs[k] == 0.0 for k in ("check_head_rows_maxdiff", "check_gnn_rows_maxdiff",
                                               "check_head_repeat_maxdiff", "check_gnn_repeat_maxdiff",
                                               "check_head_reverse_maxdiff", "check_gnn_reverse_maxdiff",
                                               "diag_head_row_maxdiff", "diag_head_repeat_maxdiff"))
                  and logs["diag_first_apart"] == "" and logs["check_segment_calls"] == 22, str(logs))
            check("probe loop: the diagnostic is written once per recording with its decision time",
                  diag.get("recording") == "zurich_city_test_a" and diag.get("t_idx") == 4 and diag.get("hooks") == 3)
            check("probe loop: rows and forwards counted (3 decisions, 4 variants each, 4 extra forwards)",
                  logs["rows"] == len(w) > 0 and logs["variants"] == 12 and logs["forwards"] == 3 + 4, str(logs))
        else:
            check("probe loop: a batch-position bias shows in the row and reverse checks, not in the repeat check",
                  abs(logs["check_head_rows_maxdiff"] - 0.07) < 1e-5 and logs["check_head_reverse_maxdiff"] > 0.06
                  and logs["check_head_repeat_maxdiff"] == 0.0 and logs["diag_first_apart"] == "pool1", str(logs))

    try:
        import torch
    except Exception:  # noqa: BLE001
        print("PASS row_summary on torch tensors skipped (no torch on this machine)")
        return
    K = 4
    G = types.SimpleNamespace
    b = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
    x = torch.arange(16, dtype=torch.float32).view(8, 2)
    x[6:8] = x[0:2]
    pos = torch.zeros(8, 3)
    ei = torch.tensor([[0, 1, 6, 7], [1, 0, 7, 6]])
    g = G(batch=b, x=x, pos=pos, edge_index=ei, edge_attr=torch.ones(4, 3))
    recs = D.row_summary(torch, g, K, "pool1")
    check("row_summary: equal rows 0 and K - 1 of a graph read 0 and do not diverge",
          recs == [dict(module="pool1", kind="graph", n0=2, n1=2, d_x=0.0, d_pos=0.0, e0=2, e1=2, d_edge_attr=0.0)]
          and not D.diverges(recs[0]), str(recs))
    g.pos = pos.clone()
    g.pos[7, 0] = 1e-3
    r = D.row_summary(torch, g, K, "pool2")[0]
    check("row_summary: a position 1e-3 apart is found; it diverges above 1e-4, not above 1e-2",
          abs(r["d_pos"] - 1e-3) < 1e-9 and D.diverges(r, 1e-4) and not D.diverges(r, 1e-2), str(r))
    r = D.row_summary(torch, G(batch=torch.tensor([0, 0, 1, 2, 3]), x=torch.zeros(5, 2), pos=torch.zeros(5, 3)),
                      K, "pool3")[0]
    check("row_summary: different node counts diverge and leave the differences empty",
          r["n0"] == 2 and r["n1"] == 1 and r["d_x"] is None and D.diverges(r), str(r))
    dense = torch.zeros(K, 2, 3, 3)
    dense[K - 1, 1, 2, 2] = 0.5
    recs = D.row_summary(torch, (dense, torch.zeros(3, 2), "text", [dense[:, :1]]), K, "head")
    check("row_summary: dense tensors with leading dimension K inside tuples and lists; other values skipped",
          [q["module"] for q in recs] == ["head[0]", "head[3][0]"] and recs[0]["d"] == 0.5 and recs[1]["d"] == 0.0,
          str(recs))
    check("row_summary: integer tensors and objects without a batch vector give nothing",
          D.row_summary(torch, torch.zeros(K, 3, dtype=torch.long), K, "m") == []
          and D.row_summary(torch, object(), K, "m") == [])


def dagr_standins(torch):
    """DAGr 0b1d3170's pooling.consecutive_cluster (L12-16), spline_conv.to_dense (L80-107) and net._sample_features
    (L204-221) verbatim; torch_geometric's pool_pos and _avg_pool_x as scatter means; torch_cluster's grid_cluster
    (index_d = floor((p_d - start_d) / size_d), weights the products of the earlier cell counts), so the
    determinism patches run without torch_cluster."""
    def consecutive_cluster(src):
        unique, inv, counts = torch.unique(src, sorted=True, return_inverse=True, return_counts=True)
        perm = torch.arange(inv.size(0), dtype=inv.dtype, device=inv.device)
        perm = inv.new_empty(unique.size(0)).scatter_(0, inv, perm)
        return unique, inv, perm, counts

    def scatter_mean(src, index, dim_size=None):
        size = int(index.max()) + 1 if dim_size is None else int(dim_size)
        out = src.new_zeros((size,) + tuple(src.shape[1:])).index_add_(0, index, src)
        cnt = torch.bincount(index, minlength=size).clamp(min=1).to(src.dtype)
        return out / cnt.view(-1, *([1] * (src.dim() - 1)))

    def to_dense(self, x, pos, pooling, batch=None, batch_size=None):
        if hasattr(self, "batch_size"):
            B = self.batch_size
        elif batch_size is not None:
            self.batch_size = batch_size
            B = batch_size
        elif batch is None:
            batch = torch.zeros(size=(len(x),), dtype=torch.long, device=x.device)
            B = 1
            self.batch_size = B
        else:
            B = batch.max().item() + 1
            self.batch_size = B
        if not hasattr(self, "dense"):
            W, H = (1 / pooling[:2] + 1e-3).long()
            C = x.shape[-1]
            self.dense = torch.zeros(size=(B, C, H, W), dtype=x.dtype, device=x.device)
        est_x, est_y = (pos[:, :2] / pooling[:2]).t().long()
        self.dense = self.dense.detach()
        self.dense.zero_()
        dense = self.dense[:B] if B < self.dense.shape[0] else self.dense
        dense[batch.long(), :, est_y, est_x] = x
        return dense

    def _sample_features(x, y, b, image_feat, width, height, batch_size, image_sample_mode):
        x = 2 * x / (width - 1) - 1
        y = 2 * y / (height - 1) - 1
        batch_size = batch_size if batch_size > 1 else 2
        b = 2 * b / (batch_size - 1) - 1
        grid = torch.stack((x, y, b), dim=-1).view(1, 1, 1, -1, 3)
        image_feat = image_feat.permute(1, 0, 2, 3).unsqueeze(0)
        s = torch.nn.functional.grid_sample(image_feat, grid=grid, mode=image_sample_mode, align_corners=True)
        return s.view(image_feat.shape[1], -1).t()

    def grid_cluster(pos, size, start=None, end=None):
        start = pos.min(0).values if start is None else start
        end = pos.max(0).values if end is None else end
        c = torch.zeros(pos.shape[0], dtype=torch.long)
        k = 1
        for d in range(pos.shape[1]):
            c += ((pos[:, d] - start[d]) / size[d]).long() * k
            k *= int((end[d] - start[d]) / size[d]) + 1
        return c

    class MySplineConv:
        def message_lut(self, x_j, edge_attr):
            return x_j

    pooling = types.SimpleNamespace(grid_cluster=grid_cluster, consecutive_cluster=consecutive_cluster,
                                    pool_pos=lambda cluster, pos: scatter_mean(pos, cluster),
                                    _avg_pool_x=lambda cluster, x, size=None: scatter_mean(x, cluster, size))
    spline = types.SimpleNamespace(to_dense=to_dense, MySplineConv=MySplineConv)
    net = types.SimpleNamespace(_sample_features=_sample_features)
    return pooling, spline, net, grid_cluster


def test_det(D):
    try:
        import torch
    except Exception:  # noqa: BLE001
        print("PASS determinism patches skipped (no torch on this machine)")
        return
    P, S, N, grid = dagr_standins(torch)
    t = exit_text(lambda: D.check_det(torch, P, S, N, grid))
    check("check_det fails on DAGr's own pooling (the last event of a row lands in the next row)",
          t is not None and "grid_rowsafe" in t, t)
    orig = (P.grid_cluster, P.consecutive_cluster, P.pool_pos, P._avg_pool_x, S.to_dense, N._sample_features)
    names = D.apply_det(torch, P, S, N)
    now = (P.grid_cluster, P.consecutive_cluster, P.pool_pos, P._avg_pool_x, S.to_dense, N._sample_features)
    check("apply_det replaces the six module attributes DAGr looks up at call time and returns the patch names",
          names == list(D.DET_PATCHES) and all(a is not b for a, b in zip(orig, now))
          and [getattr(f, "p11_compat", None) for f in now] == ["grid_rowsafe", "cluster_perm_fixed",
                                                                "pool_mean_fixed_order", "pool_mean_fixed_order",
                                                                "to_dense_last_wins", "sample_rowwise"])
    D.apply_det(torch, P, S, N)
    again = (P.grid_cluster, P.consecutive_cluster, P.pool_pos, P._avg_pool_x, S.to_dense, N._sample_features)
    check("a second apply_det changes nothing", all(a is b for a, b in zip(now, again)))
    t = exit_text(lambda: D.check_det(torch, P, S, N, grid))
    check("check_det passes on the patched stand-ins (rows as alone, last member, fixed-order means, last node in a "
          "shared cell, row-wise samples)", t is None, t)
    t = exit_text(lambda: D.apply_det(torch, types.SimpleNamespace(), S, N))
    check("apply_det refuses a DAGr without the pooling functions", t is not None and "grid_cluster" in t, t)
    name = D.apply_lut(torch, S)
    f1 = S.MySplineConv.message_lut
    D.apply_lut(torch, S)
    check("apply_lut installs message_lut_chunked on MySplineConv once", name == "lut_chunked"
          and getattr(f1, "p11_compat", None) == "lut_chunked" and S.MySplineConv.message_lut is f1)
    # the 5-D original leaks a trace of a neighbour's plane into inner rows of a batch of 8; the row-wise patch not
    feat = torch.rand(8, 3, 5, 7, generator=torch.Generator().manual_seed(2))
    px, py = torch.rand(16) * 6, torch.rand(16) * 4
    b = torch.arange(8).repeat_interleave(2).float()
    o5 = dagr_standins(torch)[2]._sample_features
    s_a, s_b = o5(px, py, b, feat, 7, 5, 8, "bilinear"), N._sample_features(px, py, b, feat, 7, 5, 8, "bilinear")
    feat2 = feat.clone()
    feat2[0] += 100.0
    leak = float((o5(px, py, b, feat2, 7, 5, 8, "bilinear")[2:] - s_a[2:]).abs().max())
    tight = float((N._sample_features(px, py, b, feat2, 7, 5, 8, "bilinear")[2:] - s_b[2:]).abs().max())
    check("sample_rowwise: no row reads another row's map (a change of row 0 leaves rows 1-7 bit-identical; the 5-D "
          "original moves them by {:.1e}); rows 0 and 7 equal the original to float rounding".format(leak),
          tight == 0.0 and torch.allclose(s_a[[0, 1, 14, 15]], s_b[[0, 1, 14, 15]], atol=1e-6))
    check("COMPAT v2 names every patch; COMPAT_NODET leaves the determinism patches out",
          D.COMPAT.startswith("pyg-2.6.1/torch-2.8 v2: ") and all(p in D.COMPAT for p in D.DET_PATCHES)
          and "lut_chunked" in D.COMPAT and "lut_chunked" in D.COMPAT_NODET
          and not any(p in D.COMPAT_NODET for p in D.DET_PATCHES))


def main(tmp):
    os.makedirs(tmp, exist_ok=True)
    os.environ["P11_LOCAL_TEST"] = "1"
    test_compile(tmp)
    D = test_import()
    test_filter(D)
    test_pairs(D)
    test_candidates(D)
    test_rows_and_readout(D)
    test_events(D)
    test_settings(D)
    test_count_only(D)
    test_rows(D, tmp)
    test_compat(D)
    test_det(D)
    print("SELFTEST probe_dagr", "FAILED: " + ", ".join(FAILS) if FAILS else "ALL PASSED")
    return 1 if FAILS else 0


if __name__ == "__main__":
    os.environ.setdefault("P11_LOCAL_TEST", "1")
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "."))
