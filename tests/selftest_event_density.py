"""Self-test of the event-file readers of scripts/event_density.py on synthetic event arrays.

The millisecond index gives an index range that covers every event of the window (t - 50 ms, t]; cut by time, the
window excludes t = lo and includes t = hi on the offset clock; the event rasters and box scales of the dataset keys
that the label-timing audit reads (pku, dsec_det640) match the event files.

Run: P11_LOCAL_TEST=1 python tests/selftest_event_density.py <tmpdir>   (numpy only; no h5py, no detector)
"""
import importlib.util
import os
import sys

import numpy as np

CODE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")

FAILS = []


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  ({info})" if info else ""))
    if not cond:
        FAILS.append(name)


def load_script():
    spec = importlib.util.spec_from_file_location("event_density", os.path.join(CODE, "scripts", "event_density.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def event_file(t_abs, x, y, t_offset):
    """A mapping with the keys of an events.h5 / events_2x.h5 file (sorted events, millisecond index)."""
    order = np.argsort(t_abs, kind="stable")
    t_rel = (np.asarray(t_abs, np.int64)[order] - int(t_offset)).astype(np.int64)
    n_ms = int(t_rel.max() // 1000 + 3) if len(t_rel) else 3
    ms = np.searchsorted(t_rel, np.arange(n_ms, dtype=np.int64) * 1000, side="left").astype(np.int64)
    return {"events/t": t_rel, "events/x": np.asarray(x, np.int64)[order], "events/y": np.asarray(y, np.int64)[order],
            "events/p": np.ones(len(t_rel), np.int8), "t_offset": np.asarray(int(t_offset), np.int64),
            "ms_to_idx": ms}


def main(tmp):
    os.makedirs(tmp, exist_ok=True)
    ed = load_script()

    # window: lo < t <= hi, offset clock, millisecond index
    off = 1_000_000
    t_dec = off + 700_000
    lo = t_dec - 50_000
    ev_t = np.array([lo, lo + 1, t_dec - 1, t_dec, t_dec + 1, lo - 3000, t_dec + 40_000])
    ev_x = np.full(len(ev_t), 20)
    ev_y = np.full(len(ev_t), 20)
    h5 = event_file(ev_t, ev_x, ev_y, off)
    a, b = ed.window_slice(h5["ms_to_idx"], len(h5["events/t"]), off, lo, t_dec)
    t, _, _ = ed.read_events(h5, a, b)
    inside = t[(t > lo) & (t <= t_dec)]
    check("the millisecond index covers every event of (lo, hi]", sorted(inside.tolist()) == [lo + 1, t_dec - 1, t_dec])
    check("an empty window gives an empty range", ed.window_slice(h5["ms_to_idx"], len(h5["events/t"]), off,
                                                                  t_dec, t_dec) == (0, 0))

    # rasters and box scales of the keys the audit reads
    check("pku: 346 x 260 raster, boxes at scale 1",
          tuple(ed.DATASETS["pku"]["hw"]) == (260, 346) and ed.DATASETS["pku"]["scale"] == 1.0)
    check("dsec_det640: 320 x 240 raster, 640 x 480 label boxes halved",
          tuple(ed.DATASETS["dsec_det640"]["hw"]) == (240, 320) and ed.DATASETS["dsec_det640"]["scale"] == 0.5)
    print("SELFTEST event_density", "FAILED: " + ", ".join(FAILS) if FAILS else "ALL PASSED")
    return 1 if FAILS else 0


if __name__ == "__main__":
    os.environ.setdefault("P11_LOCAL_TEST", "1")
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "."))
