"""Event-file readers and event rasters of the label-timing audit (xscripts/xaudit_run.py loads this file by path).

window_slice   index range of the events that can lie in a time window, from the millisecond index of an event file
read_events    (t, x, y) of an index range of an event file, t in absolute microseconds
DATASETS       per dataset key: file layout, event raster (H, W) and the factor from label pixels to event pixels

Event files (read only; the layout of ERA-Flex's conversions):
  pku                      <events-root>/test/<condition>/<rec>/events.h5; 346 x 260 raster, boxes at scale 1
  dsec, dsec_dagr          <events-root>/<folder>/<seq>/events/left/events_2x.h5; 320 x 240 raster whose rows
                           y < 215 hold the 320 x 215 label grid, boxes at scale 1
  dsec_det640, dsec_tomy   the same files; boxes of the 640 x 480 label grids scaled by 0.5
Both layouts hold events/{t, x, y, p}, t_offset and ms_to_idx (ms_to_idx[m]: first event with t - t_offset >= m ms).
The window reader is the one of ERA-Flex data/sod/dataset.py (_events): lo < t <= hi in absolute microseconds.

The functions are numpy only; they accept an h5py.File or a mapping of numpy arrays with the same keys.
"""
import numpy as np

# event raster (H, W) and the factor from label pixels to event pixels, per strata key
DATASETS = {
    "pku": dict(layout="pku", hw=(260, 346), scale=1.0),
    "dsec": dict(layout="dsec", hw=(240, 320), scale=1.0),
    "dsec_dagr": dict(layout="dsec", hw=(240, 320), scale=1.0),
    "dsec_det640": dict(layout="dsec", hw=(240, 320), scale=0.5),
    "dsec_tomy": dict(layout="dsec", hw=(240, 320), scale=0.5),
}


def window_slice(ms_to_idx, n_events, t_offset, lo, hi):
    """Index range [a, b) of the events that can lie in lo < t <= hi (absolute us), from the millisecond index; the
    caller still cuts the slice by time (ERA-Flex data/sod/dataset.py _events)."""
    ms = np.asarray(ms_to_idx).reshape(-1)
    n_ms = len(ms)
    if hi <= lo:
        return 0, 0
    m0 = (int(lo) - int(t_offset)) // 1000
    m1 = (int(hi) - int(t_offset)) // 1000 + 1
    a = int(n_events) if m0 >= n_ms else int(ms[max(m0, 0)])
    b = int(n_events) if m1 >= n_ms else (int(ms[m1]) if m1 > 0 else 0)
    return a, max(a, b)


def read_events(h5, a, b):
    """(t, x, y) of the events [a, b) of an event file (h5py.File or a mapping of numpy arrays with the same keys);
    t in absolute microseconds."""
    off = int(np.asarray(h5["t_offset"][()]).reshape(-1)[0])
    t = np.asarray(h5["events/t"][a:b]).astype(np.int64) + off
    x = np.asarray(h5["events/x"][a:b]).astype(np.int64)
    y = np.asarray(h5["events/y"][a:b]).astype(np.int64)
    return t, x, y
