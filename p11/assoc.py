"""Associate ground-truth boxes across label times when a dataset has no track IDs (PKU-DAVIS-SOD, CAFR's DSEC labels).

Constant-velocity prediction, class gating, size gating and a size-normalized centre distance; optimal (Hungarian)
matching implemented here in pure Python, so the probes (FAOD and FRN environments) and the analysis (base environment)
get identical track ids whether scipy is installed or not. ``validate`` measures the switch rate against true track IDs
(DSEC-Det), per speed bin, so the association error can be reported next to every displacement-based result.
"""
import numpy as np


def _hungarian(a):
    """Minimum-cost assignment for a cost matrix with n <= m (rows <= columns); returns (rows, cols).

    Shortest augmenting paths with potentials, O(n^2 m); deterministic for a given matrix."""
    n, m = a.shape
    INF = float("inf")
    u = [0.0] * (n + 1)
    v = [0.0] * (m + 1)
    p = [0] * (m + 1)
    way = [0] * (m + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [INF] * (m + 1)
        used = [False] * (m + 1)
        while True:
            used[j0] = True
            i0, delta, j1 = p[j0], INF, 0
            for j in range(1, m + 1):
                if not used[j]:
                    cur = a[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j], way[j] = cur, j0
                    if minv[j] < delta:
                        delta, j1 = minv[j], j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    rows, cols = [], []
    for j in range(1, m + 1):
        if p[j]:
            rows.append(p[j] - 1)
            cols.append(j - 1)
    return rows, cols


def _lsa(c):
    """linear_sum_assignment for any rectangular matrix, rows sorted."""
    c = np.asarray(c, dtype=np.float64)
    if c.shape[0] <= c.shape[1]:
        r, k = _hungarian(c)
    else:
        k, r = _hungarian(c.T)
    order = np.argsort(r, kind="stable")
    return np.asarray(r, dtype=int)[order], np.asarray(k, dtype=int)[order]


def _centers(b):
    return np.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2], 1)


def _sizes(b):
    return np.sqrt(np.clip(b[:, 2] - b[:, 0], 1e-6, None) * np.clip(b[:, 3] - b[:, 1], 1e-6, None))


def _match(cost):
    if cost.size == 0:
        return []
    big = 1e6
    c = np.where(np.isfinite(cost), cost, big)
    r, k = _lsa(c)
    return [(int(i), int(j)) for i, j in zip(r, k) if c[i, j] < big]


def associate(lab_us, lab_t_idx, lab_box, lab_cls, gate=0.75, max_log_size_ratio=np.log(1.6), max_gap=2):
    """Return track ids (int64, one per label row) for one recording.

    gate: maximum centre distance between prediction and detection, in units of the mean object size.
    max_gap: number of label times a track may be missed before it is closed.
    """
    lab_us = np.asarray(lab_us)
    n = len(lab_t_idx)
    track = np.full(n, -1, dtype=np.int64)
    rows_at = [np.nonzero(lab_t_idx == i)[0] for i in range(len(lab_us))]
    active = []  # dicts: id, c, s, cls, v (px/us), last_i, last_us
    next_id = 0
    for i, rows in enumerate(rows_at):
        t = lab_us[i]
        b = lab_box[rows]
        c, s = _centers(b), _sizes(b)
        cl = lab_cls[rows]
        active = [a for a in active if i - a["last_i"] <= max_gap]
        cost = np.full((len(active), len(rows)), np.inf)
        for ai, a in enumerate(active):
            pred = a["c"] + a["v"] * (t - a["last_us"])
            d = np.linalg.norm(c - pred[None], axis=1) / np.maximum(0.5 * (s + a["s"]), 1e-6)
            ok = (cl == a["cls"]) & (np.abs(np.log(np.maximum(s, 1e-6) / a["s"])) <= max_log_size_ratio) & (d <= gate)
            cost[ai, ok] = d[ok]
        matched_det = set()
        for ai, j in _match(cost):
            a = active[ai]
            if t > a["last_us"]:  # a repeated or backward label time keeps the velocity
                v_new = (c[j] - a["c"]) / (t - a["last_us"])
                a["v"] = v_new if a["n"] == 1 else 0.5 * a["v"] + 0.5 * v_new
            a.update(c=c[j], s=s[j], last_i=i, last_us=t, n=a["n"] + 1)
            track[rows[j]] = a["id"]
            matched_det.add(j)
        for j in range(len(rows)):
            if j in matched_det:
                continue
            active.append(dict(id=next_id, c=c[j], s=s[j], cls=cl[j], v=np.zeros(2), last_i=i, last_us=t, n=1))
            track[rows[j]] = next_id
            next_id += 1
    return track


def validate(lab_us, lab_t_idx, lab_box, lab_cls, true_track, speed_edges=(0.05, 0.15, 0.3), **kw):
    """Switch rate of ``associate`` against true track ids, per speed bin (size-normalized displacement per label step).

    A consecutive pair of rows that our association links is wrong if the true ids differ; a true pair that we split
    counts as a miss. Links touching a row without a true id (-1, e.g. boxes without a DSEC-Det match) are counted
    apart as links_unknown. Returns a dict with counts per bin.
    """
    est = associate(lab_us, lab_t_idx, lab_box, lab_cls, **kw)
    c, s = _centers(lab_box), _sizes(lab_box)
    stats = {}
    edges = (-np.inf,) + tuple(speed_edges) + (np.inf,)
    for b in range(len(edges) - 1):
        stats[b] = dict(links=0, wrong=0, links_unknown=0, true_links=0, missed=0)
    order = np.lexsort((lab_t_idx,))
    by_true, by_est = {}, {}
    for r in order:
        by_true.setdefault(int(true_track[r]), []).append(r)
        by_est.setdefault(int(est[r]), []).append(r)

    def _bin(r0, r1):
        sp = np.linalg.norm(c[r1] - c[r0]) / max(0.5 * (s[r0] + s[r1]), 1e-6)
        return int(np.searchsorted(edges, sp, side="right") - 1)

    for rows in by_est.values():
        for r0, r1 in zip(rows[:-1], rows[1:]):
            bi = _bin(r0, r1)
            if true_track[r0] < 0 or true_track[r1] < 0:
                stats[bi]["links_unknown"] += 1
                continue
            stats[bi]["links"] += 1
            stats[bi]["wrong"] += int(true_track[r0] != true_track[r1])
    for tid, rows in by_true.items():
        if tid < 0:
            continue
        for r0, r1 in zip(rows[:-1], rows[1:]):
            if lab_t_idx[r1] - lab_t_idx[r0] != 1:
                continue
            bi = _bin(r0, r1)
            stats[bi]["true_links"] += 1
            stats[bi]["missed"] += int(est[r0] != est[r1])
    return {"edges": list(speed_edges), "bins": stats}
