"""Self-test of the host-independent library on synthetic data (numpy only; no detector, no torch).

Run: P11_LOCAL_TEST=1 python tests/selftest_p11.py <tmpdir>
A synthetic 'detector' places boxes at c(t) - lam * d for the stale frame and at c(t) - lam_s * d for the shifted frame,
so the lag fraction of the analysis.measure rows is lam and the inherited latency lam * k * 40 ms, up to noise.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from p11 import analysis as A, assoc, candidates, frames, plan, schema  # noqa: E402

FAILS = []


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  ({info})" if info else ""))
    if not cond:
        FAILS.append(name)


def synth_recording(rec, rng, lam=0.4, lam_s=0.4, n_obj=6, T=75, interval=40_000, noise=0.3, hw=(260, 346)):
    H, W = hw
    t_us = np.arange(T) * interval
    starts = np.stack([rng.uniform(60, W - 60, n_obj), rng.uniform(60, H - 60, n_obj)], 1)
    vel = rng.normal(0, 1.5, (n_obj, 2))  # px per frame
    size = rng.uniform(20, 50, n_obj)
    boxes, cls, trk = [], [], []
    for i in range(T):
        c = starts + vel * i
        b = np.concatenate([c - size[:, None] / 2, c + size[:, None] / 2], 1)
        ok = (b[:, 0] > 2) & (b[:, 1] > 2) & (b[:, 2] < W - 2) & (b[:, 3] < H - 2)
        boxes.append(b[ok])
        cls.append(np.arange(n_obj)[ok] % 3)
        trk.append(np.arange(n_obj)[ok])
    labels = schema.make_labels(t_us, boxes, cls, None, frame_us=t_us)  # no track ids: association must recover
    true_track = np.concatenate(trk)
    w = schema.ShardWriter("synth", rec, num_classes=3, meta=dict(img_hw=list(hw), frame_interval_us=interval))
    tindex = plan.TrackIndex(labels["t_idx"], true_track, labels["box"])
    for i, f in plan.decision_times(t_us, t_us, kmax=4, skip_first_us=200_000):
        rows = np.nonzero(labels["t_idx"] == i)[0]
        b_now = labels["box"][rows]
        vs, _ = plan.build_variants(rec, i, f, t_us, t_us, labels["row"][rows], b_now, true_track[rows], tindex, hw,
                                    dict(arms=("sync", "lag", "shift", "shift_rand"), control_ks=(2,)))
        for v in vs:
            for r in v["rows"]:
                li = rows[r]
                gt = labels["box"][li]
                c = np.array([(gt[0] + gt[2]) / 2, (gt[1] + gt[3]) / 2])
                k = v["k"]
                if v["arm"] == "sync":
                    cp = c + rng.normal(0, noise, 2)
                else:
                    ob = tindex.box(i - k, true_track[li])
                    co = np.array([(ob[0] + ob[2]) / 2, (ob[1] + ob[3]) / 2])
                    d = c - co
                    if v["arm"] == "lag":
                        cp = c - lam * d + rng.normal(0, noise, 2)
                    elif v["arm"] == "shift":
                        cp = c - lam_s * d + rng.normal(0, noise, 2)
                    else:  # shift_rand: same magnitude, random direction
                        u = np.asarray(v["shift"])
                        cp = c + lam_s * u + rng.normal(0, noise, 2)
                wv, hv = gt[2] - gt[0], gt[3] - gt[1]
                p = np.array([0.1, 0.1, 0.1])
                p[labels["cls"][li]] = 0.8 if v["arm"] == "sync" else 0.78
                w.add(p, t_idx=i, t_us=t_us[i], obj=labels["row"][li], arm=schema.ARMS[v["arm"]], k=k,
                      frame_us=t_us[v["frame_index"]], ref_us=t_us[f - k] if k > 0 else -1,
                      shift=v["shift"], cand=0, cand_level=0, box=[cp[0], cp[1], wv, hv],
                      objness=0.9, gR=np.nan)
    return w.arrays(labels), labels, true_track


def select_rows(tab, mask):
    return {k: (v[mask] if isinstance(v, np.ndarray) else v) for k, v in tab.items()}


def main(tmp):
    os.makedirs(tmp, exist_ok=True)
    rng = np.random.default_rng(0)
    # frames.translate
    img = np.arange(20, dtype=np.float32).reshape(4, 5)
    out, applied = frames.translate(img, 2, 1)
    check("translate moves content", out[1, 2] == img[0, 0] and out[3, 4] == img[2, 2], str(applied))
    out2, _ = frames.translate(img, -1, 0, scale=(2.0, 2.0))
    check("translate scales shift", out2[0, 0] == img[0, 2])
    # candidates
    cells, prim = candidates.yolox_cells([10, 10, 30, 30], [(33, 44), (17, 22), (9, 11)])
    check("yolox cells", cells[0][1:3] == (2, 2) and cells[1][1:3] == (1, 1) and prim == 0, str(cells))
    # synthetic shards
    shards = []
    for r in range(6):
        arrs, _, _ = synth_recording(f"rec{r}", rng)
        p = os.path.join(tmp, f"rec{r}.npz")
        if os.path.exists(p):
            os.remove(p)
        np.savez_compressed(p, **arrs)
        shards.append(schema.load_shard(p))
    tabs = [A.measure(s) for s in shards]
    tab = {k: np.concatenate([np.asarray(t[k]) for t in tabs]) for k in tabs[0] if not k.startswith("_")}
    lag = select_rows(tab, tab["arm"] == schema.ARMS["lag"])
    s_ = lag["par"] - lag["par_sync"]
    lam = float(-(s_ * lag["d"]).sum() / max((lag["d"] ** 2).sum(), 1e-9))
    check("lag fraction of the measure rows recovers 0.4", abs(lam - 0.4) < 0.03, f"{lam:.3f}")
    k1 = select_rows(lag, lag["k"] == 1)
    k1 = select_rows(k1, k1["rho"] > 0.02)
    lat = float(np.mean(-(k1["par"] - k1["par_sync"]) / np.maximum(k1["speed"], 1e-9)))
    check("inherited latency of the measure rows near 16 ms at k=1", abs(lat - 16.0) < 2.5, f"{lat:.2f}")
    # deterministic matcher agrees with exhaustive search
    from itertools import permutations
    ok = True
    for _ in range(50):
        c = rng.random((4, 5))
        r, kk = assoc._lsa(c)
        best = min(sum(c[i, p[i]] for i in range(4)) for p in permutations(range(5), 4))
        ok &= abs(c[r, kk].sum() - best) < 1e-12
    check("assignment is optimal", ok)
    print("SELFTEST p11", "FAILED: " + ", ".join(FAILS) if FAILS else "ALL PASSED")
    return 1 if FAILS else 0


if __name__ == "__main__":
    os.environ.setdefault("P11_LOCAL_TEST", "1")
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "."))
