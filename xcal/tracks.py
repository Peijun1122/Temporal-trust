"""Label-free tracks of synchronous detections, leave-current-out speeds, pass matching and label association (xcal
contract 2026-11-27, version 3, sections 3.1, 3.2 and 3.6; WP-A).

Library module, no I/O and no CLI. xcal/timing.py calls it once per recording (and once more on the even decision
positions for the stride-2 emulation of section 3.9):

    P = tracks.pass_rows(sh)                                  # {t_idx: {(arm, k): det rows}}, empty passes included
    seq = tracks.decision_sequence(sh, P)                     # decision t_idx, ordered by (lab_us[t], t)
    S = tracks.sync_detections(P, seq, det_box, det_score, score_min, dedupe_iou)
    S["track"] = tracks.link(lab_us[seq], S["pos"], S["box"], tracks.track_gate(stride, gate_by_stride),
                             max_log_size_ratio, max_gap)
    V = tracks.speeds(S["pos"], S["track"], S["c"], lab_us[S["t_idx"]] / 1000.0, stride, interval_ms)
    j, via = tracks.match_pass(P, seq, S, V["vS"], det_box, det_score, (arm, k), kmax, interval_ms, gate,
                               fallback_iou, partner_score_min, dedupe_iou)   # via: 0 none, 1 gate, 2 IoU, 3 ambiguous
    m, via, n_amb = tracks.associate_labels(seq, S, lab_by_t, lab_box, lab_u, lab_d1, assoc)   # 0 none, 1 gate, 2 IoU

Definitions. det_box and lab_box are x1 y1 x2 y2 in evaluation-grid px; centre c = box centre (px); size
s = sqrt(w h) (px); times t in ms (lab_us / 1000); speeds in px/ms; T = frame interval in ms; stride = frames between
decision steps.
  decision sequence  the t_idx (label indices into lab_us) of the det_frames rows that store the sync pass (arm 0,
                     k 0), ordered by (lab_us[t], t); n = position in this sequence. A stored pass without detections
                     keeps its position (det_frames lists empty passes).
  sync detections    sync pass, det_score >= score_min, then class-agnostic de-duplication per decision time: greedy by
                     score (ties by row), a detection whose IoU with a kept one is >= dedupe_iou is dropped.
  linking            p11.assoc.associate(times = lab_us of the sequence, index = position, boxes, class zeros,
                     gate, max_log_size_ratio, max_gap): class-agnostic; max_gap counts positions. Gate by stride
                     {1: 0.75, 2: 1.2} from the criteria, other strides min(2.0, 0.75 + 0.45 (stride - 1)).
  regularity         positions m != n of one track are usable together iff t_m - t_n has the sign of m - n (a repeated
                     time never qualifies) and |t_m - t_n| <= (|m - n| + 0.5) * stride * T. Every pair among the
                     positions an estimate uses, the current position included, must be regular; otherwise the
                     estimate is unavailable (nan).
  vA (causal, past)  (c[n-1] - c[n-2]) / (t[n-1] - t[n-2])
  vB (future)        (c[n+2] - c[n+1]) / (t[n+2] - t[n+1])
  vS (symmetric)     least-squares slope through n-2, n-1, n+1, n+2 when all four exist; else
                     (c[n+1] - c[n-1]) / (t[n+1] - t[n-1]); else unavailable. The current detection never enters
                     its own speed (it anchors the paired shift s_k of section 3.3).
  vK (diagnostic)    (c[n] - c[n-1]) / (t[n] - t[n-1]): the backward difference that contains the current detection,
                     kept only to show the bias that the leave-current-out speeds avoid; no estimate uses it.
  pass matching      motion-gated partners (contract version 2; criteria partner_score_min and partner_match). At one
                     decision time the candidates of another pass are its detections with det_score >=
                     partner_score_min, de-duplicated class-agnostically at dedupe_iou (as the sync pass). A sync
                     detection with a speed vS (u_hat = vS / |vS|, n_hat = u_hat turned by 90 degrees, d_hat = |vS| T
                     px per frame interval, s_hat its size, c_0 its centre) admits a candidate (centre c, size s) when
                       |log(s / s_hat)| <= max_log_size_ratio,  |p| <= perp_frac s_hat  and
                       -((1 + behind_slack) kmax d_hat + ahead_frac s_hat) <= a <= ahead_frac s_hat,
                     with a = (c - c_0) . u_hat, p = (c - c_0) . n_hat, kmax = k for the lag-k pass and K (the largest
                     probed lag) for the withheld pass; cost = |p| / s_hat + |log(s / s_hat)|. Assignment: a sync
                     detection takes its cheapest admissible candidate (ties: higher IoU with the sync box, then lower
                     candidate index) only when every other admissible candidate costs at least ambiguity_margin
                     (0.25) more, else it is ambiguous and gets no partner; a candidate taken by several sync
                     detections goes to the cheapest of them (ties: higher IoU, then lower sync index) only when every
                     rival costs at least ambiguity_margin more, else to none of them (rivals: the other takers, and
                     the sync detections without vS whose cheapest unambiguous candidate it is when they are evaluated
                     with the taker's direction and speed). An unmatched sync detection with vS stays unmatched. Sync
                     detections without vS then take the remaining candidates by greedy unique max IoU >=
                     fallback_iou (lag 0.5, withheld 0.3: the version-1 rule; pairs in descending IoU, ties by sync
                     index then candidate index). The along-track window admits the lag-k box of any
                     frame trust up to 1 + behind_slack, so large lag shifts of fast objects are not truncated (version
                     1 required IoU >= 0.5 with the sync box, which dropped them and biased lambda_hat at large k and
                     the balanced panel of mu_hat); the perpendicular gate keeps an object moving in parallel more than
                     perp_frac s_hat to the side from being paired, and the margin keeps a same-size object that
                     follows in the same lane inside the window (equal cost: the cost has no along-track term, which
                     would bias s_k) from being paired by noise.
  label association  contract version 3 (criteria version 2, label.association; replaces greedy IoU >= 0.5 wherever
                     sync detections are matched to labels). At a decision time the labels that may be matched
                     (evaluated, min side) with motion (label geometry at k = 1: u = (dx, dy) / d, d1 = d px per
                     frame interval, d1 > EPS) admit a sync detection (centre c, size s) against the label (centre
                     c_lab, size s_lab = sqrt(w h)) when
                       |log(s / s_lab)| <= max_log_size_ratio,  |p| <= perp_frac s_lab  and
                       |a| <= window_frames (1 + slack) d1 + static_frac s_lab,
                     a = (c - c_lab) . u, p = (c - c_lab) . n_u; the window is two-sided (a delayed model's box leads
                     the label, a stale one lags it). cost = |p| / s_lab + |log(s / s_lab)|, assignment by the margin
                     rule of the partner gate (assign_by_margin; labels without motion are rivals as sync detections
                     without vS are in the partner gate). Labels without motion take the remaining detections by greedy
                     unique max IoU >= fallback_iou; a label with motion that the gate leaves without a detection stays
                     unmatched. Version 1 required IoU >= 0.5 with the label box, which dropped exactly the boxes a
                     delayed model moves (the synchronous box of a model with internal delay mu frames leads the label
                     by about lambda mu d1).
numpy only (and p11.assoc), Python 3.8 compatible.
"""
import numpy as np

from p11 import assoc as _assoc
from p11.schema import ARMS

EPS = 1e-9
SYNC, LAG, WH, EW = ARMS["sync"], ARMS["lag"], ARMS["withheld"], ARMS["events_withheld"]


def centres(boxes):
    """(n, 2) centres of x1 y1 x2 y2 boxes (px)."""
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    return np.stack([(b[:, 0] + b[:, 2]) / 2.0, (b[:, 1] + b[:, 3]) / 2.0], 1)


def sizes(boxes):
    """(n,) sqrt(w h) of x1 y1 x2 y2 boxes (px), with w and h floored at 1e-9 as in p11.analysis."""
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    return np.sqrt(np.maximum(b[:, 2] - b[:, 0], EPS) * np.maximum(b[:, 3] - b[:, 1], EPS))


def iou_matrix(a, b):
    """(len(a), len(b)) IoU of x1 y1 x2 y2 boxes; 0 where the union is empty."""
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    ix = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0.0, None)
    iy = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0.0, None)
    inter = ix * iy
    area_a = np.clip(a[:, 2] - a[:, 0], 0.0, None) * np.clip(a[:, 3] - a[:, 1], 0.0, None)
    area_b = np.clip(b[:, 2] - b[:, 0], 0.0, None) * np.clip(b[:, 3] - b[:, 1], 0.0, None)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > EPS, inter / np.maximum(union, EPS), 0.0)


def dedupe(boxes, scores, iou_thr):
    """Indices (ascending) of the detections kept by class-agnostic greedy de-duplication: in descending score (ties
    by index), a detection whose IoU with an already kept one is >= iou_thr is dropped."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    order = np.argsort(-scores, kind="stable")
    keep = []
    for q in order:
        q = int(q)
        if keep and bool((iou_matrix(boxes[q:q + 1], boxes[keep])[0] >= iou_thr).any()):
            continue
        keep.append(q)
    return np.asarray(sorted(keep), dtype=np.int64)


def greedy_match(a, b, iou_thr):
    """Greedy unique max-IoU matching of boxes a to boxes b: [(i, j, iou)] in descending IoU (ties by i, then j), each
    index used once, IoU >= iou_thr."""
    M = iou_matrix(a, b)
    if M.size == 0:
        return []
    ii, jj = np.nonzero(M >= iou_thr)
    if not len(ii):
        return []
    vals = M[ii, jj]
    order = np.lexsort((jj, ii, -vals))
    used_a, used_b, out = set(), set(), []
    for q in order:
        i, j = int(ii[q]), int(jj[q])
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        out.append((i, j, float(vals[q])))
    return out


def track_gate(stride, gate_by_stride=None):
    """Association gate (mean sizes) for a decision stride: the criteria table, else min(2.0, 0.75 + 0.45 (s - 1))."""
    s = int(stride)
    table = {int(k): float(v) for k, v in (gate_by_stride or {}).items()}
    if s in table:
        return table[s]
    return float(min(2.0, 0.75 + 0.45 * (s - 1)))


def pass_rows(sh):
    """{t_idx: {(arm, k): int64 det rows}} of every stored pass: det_frames rows (empty passes get empty arrays) plus
    the passes of the det_* rows themselves (shards written before det_frames carried every pass)."""
    P = {}
    frames = np.asarray(sh.get("det_frames", np.zeros((0, 3), np.int32))).reshape(-1, 3)
    for t, a, k in frames:
        P.setdefault(int(t), {}).setdefault((int(a), int(k)), [])
    t_idx = np.asarray(sh["det_t_idx"]).astype(np.int64)
    arm = np.asarray(sh["det_arm"]).astype(np.int64)
    kk = np.asarray(sh["det_k"]).astype(np.int64)
    for q in range(len(t_idx)):
        P.setdefault(int(t_idx[q]), {}).setdefault((int(arm[q]), int(kk[q])), []).append(q)
    return {t: {key: np.asarray(v, dtype=np.int64) for key, v in g.items()} for t, g in P.items()}


def decision_sequence(sh, P=None):
    """int64 array of the decision t_idx: label indices whose sync pass is stored, ordered by (lab_us[t], t)."""
    P = pass_rows(sh) if P is None else P
    lab_us = np.asarray(sh["lab_us"]).astype(np.int64)
    ts = [t for t, g in P.items() if (SYNC, 0) in g]
    ts.sort(key=lambda t: (int(lab_us[t]), t))
    return np.asarray(ts, dtype=np.int64)


def sync_detections(P, seq, det_box, det_score, score_min, dedupe_iou):
    """De-duplicated sync detections over the decision sequence, grouped by position.

    Returns {"pos" (D,) position n, "t_idx" (D,), "row" (D,) det row, "box" (D, 4) xyxy float64, "score" (D,),
    "c" (D, 2) centres, "s" (D,) sqrt(w h), "start" (N + 1,) offsets: the detections of position n are
    start[n]:start[n+1], "n_scored" (sync detections with score >= score_min), "n_all" (all sync detections)}."""
    det_box = np.asarray(det_box, dtype=np.float64).reshape(-1, 4)
    det_score = np.asarray(det_score, dtype=np.float64).reshape(-1)
    pos, tix, rows, start = [], [], [], [0]
    n_scored = n_all = 0
    for n, t in enumerate(seq):
        r = P[int(t)].get((SYNC, 0), np.zeros(0, np.int64))
        n_all += len(r)
        r = r[det_score[r] >= score_min] if len(r) else r
        n_scored += len(r)
        if len(r):
            r = r[dedupe(det_box[r], det_score[r], dedupe_iou)]
        pos += [n] * len(r)
        tix += [int(t)] * len(r)
        rows += [int(x) for x in r]
        start.append(start[-1] + len(r))
    rows = np.asarray(rows, dtype=np.int64)
    box = det_box[rows] if len(rows) else np.zeros((0, 4))
    return {"pos": np.asarray(pos, dtype=np.int64), "t_idx": np.asarray(tix, dtype=np.int64), "row": rows,
            "box": box, "score": det_score[rows] if len(rows) else np.zeros(0), "c": centres(box), "s": sizes(box),
            "start": np.asarray(start, dtype=np.int64), "n_scored": int(n_scored), "n_all": int(n_all)}


def link(times_us, pos, boxes, gate, max_log_size_ratio, max_gap):
    """Track id (int64) per detection: p11.assoc.associate over the decision sequence, class-agnostic."""
    pos = np.asarray(pos, dtype=np.int64)
    if not len(pos):
        return np.zeros(0, dtype=np.int64)
    return _assoc.associate(np.asarray(times_us, dtype=np.int64), pos, np.asarray(boxes, dtype=np.float64),
                            np.zeros(len(pos), dtype=np.int64), gate=float(gate),
                            max_log_size_ratio=float(max_log_size_ratio), max_gap=int(max_gap))


def speeds(pos, track, c, t_det_ms, stride, interval_ms):
    """Per detection the speeds vA, vB, vS and the diagnostic vK in px/ms ((D, 2), nan rows when unavailable).

    pos (D,) positions, track (D,) ids, c (D, 2) centres, t_det_ms (D,) decision time of each detection in ms
    (lab_us[t_idx] / 1000), stride and interval_ms (T) for the regularity rule."""
    pos = np.asarray(pos, dtype=np.int64).reshape(-1)
    track = np.asarray(track, dtype=np.int64).reshape(-1)
    c = np.asarray(c, dtype=np.float64).reshape(-1, 2)
    t = np.asarray(t_det_ms, dtype=np.float64).reshape(-1)
    D = len(pos)
    if len(t) != D or len(track) != D or len(c) != D:
        raise ValueError("speeds: pos, track, c and t_det_ms must have one entry per detection")
    lim = float(stride) * float(interval_ms)
    out = {name: np.full((D, 2), np.nan) for name in ("vA", "vB", "vS", "vK")}
    if not D:
        return out
    idx = {(int(tr), int(p)): d for d, (tr, p) in enumerate(zip(track, pos))}

    def reg(i, j):
        dp = int(pos[i]) - int(pos[j])
        dt = float(t[i] - t[j])
        if dp == 0 or dt == 0.0 or (dp > 0) != (dt > 0.0):
            return False
        return abs(dt) <= (abs(dp) + 0.5) * lim

    def ok(ids):
        for a in range(len(ids)):
            for b in range(a + 1, len(ids)):
                if not reg(ids[a], ids[b]):
                    return False
        return True

    for d in range(D):
        tr, n = int(track[d]), int(pos[d])
        m1, m2 = idx.get((tr, n - 1)), idx.get((tr, n - 2))
        p1, p2 = idx.get((tr, n + 1)), idx.get((tr, n + 2))
        if m1 is not None and m2 is not None and ok((m2, m1, d)):
            out["vA"][d] = (c[m1] - c[m2]) / (t[m1] - t[m2])
        if p1 is not None and p2 is not None and ok((d, p1, p2)):
            out["vB"][d] = (c[p2] - c[p1]) / (t[p2] - t[p1])
        if m1 is not None and m2 is not None and p1 is not None and p2 is not None and ok((m2, m1, d, p1, p2)):
            q = [m2, m1, p1, p2]
            tq = t[q] - t[q].mean()
            out["vS"][d] = (tq[:, None] * (c[q] - c[q].mean(0))).sum(0) / (tq ** 2).sum()
        elif m1 is not None and p1 is not None and ok((m1, d, p1)):
            out["vS"][d] = (c[p1] - c[m1]) / (t[p1] - t[m1])
        if m1 is not None and ok((m1, d)):
            out["vK"][d] = (c[d] - c[m1]) / (t[d] - t[m1])
    return out


def unit_vectors(v):
    """(unit vectors, norms) of (n, 2) vectors; nan unit rows where the norm is 0 or not finite."""
    v = np.asarray(v, dtype=np.float64).reshape(-1, 2)
    norm = np.sqrt((v ** 2).sum(1))
    good = np.isfinite(norm) & (norm > 0)
    u = np.full(v.shape, np.nan)
    u[good] = v[good] / norm[good, None]
    return u, norm


def partner_candidates(rows, det_box, det_score, score_min, dedupe_iou):
    """Candidate det rows (ascending) of one pass at one decision time: det_score >= score_min (criteria
    partner_score_min), then class-agnostic de-duplication at dedupe_iou."""
    if rows is None or not len(rows):
        return np.zeros(0, dtype=np.int64)
    rows = np.asarray(rows, dtype=np.int64)
    rows = rows[det_score[rows] >= score_min]
    if not len(rows):
        return rows
    return rows[dedupe(det_box[rows], det_score[rows], dedupe_iou)]


def gate_admissible(c0, s0, u, dhat, boxes, kmax, gate):
    """Admissibility and cost of the motion gate (contract 3.2, version 2): (ok, cost) as (n sync, n candidates)
    arrays; cost = |p| / s_hat + |log(s / s_hat)| (inf where not admissible). Rows with a non-finite direction, centre
    or size admit nothing."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    c0 = np.asarray(c0, dtype=np.float64).reshape(-1, 2)
    s0 = np.asarray(s0, dtype=np.float64).reshape(-1)
    u = np.asarray(u, dtype=np.float64).reshape(-1, 2)
    dhat = np.asarray(dhat, dtype=np.float64).reshape(-1)
    c, s = centres(boxes), sizes(boxes)
    dx = c[None, :, 0] - c0[:, None, 0]
    dy = c[None, :, 1] - c0[:, None, 1]
    with np.errstate(all="ignore"):
        along = dx * u[:, None, 0] + dy * u[:, None, 1]
        perp = dy * u[:, None, 0] - dx * u[:, None, 1]  # (c - c_0) . n_hat, n_hat = (-u_y, u_x)
        logr = np.log(s[None, :] / s0[:, None])
        sc = s0[:, None]
        behind = (1.0 + float(gate["behind_slack"])) * float(kmax) * dhat[:, None] + float(gate["ahead_frac"]) * sc
        ok = ((np.abs(logr) <= float(gate["max_log_size_ratio"])) & (np.abs(perp) <= float(gate["perp_frac"]) * sc)
              & (along <= float(gate["ahead_frac"]) * sc) & (along >= -behind))
        cost = np.where(ok, np.abs(perp) / sc + np.abs(logr), np.inf)
    return ok, cost


def best_by_margin(ok_row, cost_row, iou_row, margin):
    """(cheapest admissible candidate or None, ambiguous) of one sync detection: ties by higher IoU with the sync box,
    then lower candidate index; ambiguous (None, True) when another admissible candidate costs less than margin
    more; (None, False) without admissible candidate."""
    js = np.nonzero(ok_row)[0]
    if not len(js):
        return None, False
    order = js[np.lexsort((js, -iou_row[js], cost_row[js]))]
    j1 = int(order[0])
    if len(order) > 1 and cost_row[int(order[1])] - cost_row[j1] < margin:
        return None, True
    return j1, False


def assign_by_margin(ok, cost, iou, margin, rival_costs=None):
    """The assignment rule shared by the motion gates (partners, contract 3.2; labels, contract 3.6 version 3): ok and
    cost (n rows, n columns) from a gate, iou (same shape) for the ties. Each row takes its cheapest admissible column
    (best_by_margin) only when every other admissible column costs at least margin more; otherwise it is ambiguous. A
    column taken by several rows goes to the cheapest of them (ties: higher IoU, then lower row index) only when every
    rival costs at least margin more; otherwise none of them gets it. Rivals: the other rows that take the same column
    and the costs rival_costs(i1, j) returns for the taker i1 and column j (None: no further rivals). Returns (pairs,
    conflicts): pairs [(i, j, cost)] in ascending cost (ties by higher IoU, then i, then j), each index used once;
    conflicts = sorted rows with admissible columns but no pair (ambiguous, or their column went to a rival or to
    none)."""
    best, conflict = {}, set()
    for i in np.nonzero(ok.any(1))[0]:
        j1, amb = best_by_margin(ok[i], cost[i], iou[i], margin)
        if amb:
            conflict.add(int(i))
        else:
            best[int(i)] = j1
    claims = {}
    for i, j in sorted(best.items()):
        claims.setdefault(j, []).append(i)
    out = []
    for j, its in sorted(claims.items()):
        its = np.asarray(its, dtype=np.int64)
        order = its[np.lexsort((its, -iou[its, j], cost[its, j]))]
        i1 = int(order[0])
        conflict.update(int(i) for i in order[1:])
        rivals = [float(cost[int(i), j]) for i in order[1:]]
        if rival_costs is not None:
            rivals += list(rival_costs(i1, j))
        if any(r - cost[i1, j] < margin for r in rivals):
            conflict.add(i1)
            continue
        out.append((i1, j, float(cost[i1, j]), float(iou[i1, j])))
    out.sort(key=lambda x: (x[2], -x[3], x[0], x[1]))
    return [(i, j, c) for i, j, c, _ in out], sorted(conflict)


def _moved_rivals(admissible, others, boxes, margin):
    """rival_costs of assign_by_margin for the rows without motion (others = (boxes, centres, sizes)): with the
    direction and speed of the taker, admissible(oc, os_, i1) -> (ok, cost) of every other row against boxes; a row
    whose cheapest admissible column (not ambiguous) is the taken one is a rival with its own cost. None without
    others."""
    nb = 0 if others is None else len(np.asarray(others[0]).reshape(-1, 4))
    if not nb:
        return None
    ob = np.asarray(others[0], dtype=np.float64).reshape(-1, 4)
    oc = np.asarray(others[1], dtype=np.float64).reshape(-1, 2)
    os_ = np.asarray(others[2], dtype=np.float64).reshape(-1)
    oiou = iou_matrix(ob, boxes)

    def rivals(i1, j):
        okb, costb = admissible(oc, os_, i1)
        out = []
        for q in range(nb):
            jq, _ = best_by_margin(okb[q], costb[q], oiou[q], margin)
            if jq == j:
                out.append(float(costb[q, j]))
        return out
    return rivals


def motion_gate_match(box0, c0, s0, u, dhat, boxes, kmax, gate, others=None):
    """Motion-gated assignment at one decision time (contract 3.2, version 2): sync detections with vS (boxes box0,
    centres c0, sizes s0, unit directions u of vS, dhat = |vS| T px per frame interval) against candidate boxes of one
    pass; gate = criteria partner_match (perp_frac, ahead_frac, behind_slack, max_log_size_ratio, ambiguity_margin);
    kmax = k (lag-k pass) or K (withheld pass); others = (boxes, centres, sizes) of the sync detections without vS at
    the same decision time, or None.
    Each sync detection takes its cheapest admissible candidate (best_by_margin) only when every other admissible
    candidate costs at least ambiguity_margin more; otherwise it is ambiguous. A candidate taken by several sync
    detections goes to the cheapest of them (ties: higher IoU, then lower sync index) only when every rival costs at
    least ambiguity_margin more; otherwise none of them gets it. Rivals: the other sync detections that take the same
    candidate, and every sync detection without vS whose cheapest admissible candidate (not ambiguous) is that one when
    it is evaluated with the direction and speed of the taker (an object moving with it). Returns (pairs, conflicts):
    pairs [(i, j, cost)] in ascending cost (ties by higher IoU, then i, then j), each index used once; conflicts =
    sorted sync indices with admissible candidates but no partner (ambiguous, or their candidate went to a rival or
    to none). The cost has no along-track term (it would bias s_k), so two same-size objects following each other in
    one lane inside the along-track window cost the same: the margin refuses such matches instead of deciding them by
    noise, also when the own partner is missing and the other object's box is the only candidate. The rule itself is
    assign_by_margin."""
    box0 = np.asarray(box0, dtype=np.float64).reshape(-1, 4)
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    if not len(box0) or not len(boxes):
        return [], []
    ok, cost = gate_admissible(c0, s0, u, dhat, boxes, kmax, gate)
    if not ok.any():
        return [], []
    margin = float(gate["ambiguity_margin"])
    u = np.asarray(u, dtype=np.float64).reshape(-1, 2)
    dhat = np.asarray(dhat, dtype=np.float64).reshape(-1)

    def moved(oc, os_, i1):
        n = len(os_)
        return gate_admissible(oc, os_, np.repeat(u[i1:i1 + 1], n, 0), np.repeat(dhat[i1:i1 + 1], n), boxes, kmax,
                               gate)
    return assign_by_margin(ok, cost, iou_matrix(box0, boxes), margin, _moved_rivals(moved, others, boxes, margin))


def match_pass(P, seq, S, vS, det_box, det_score, key, kmax, interval_ms, gate, fallback_iou, score_min, dedupe_iou):
    """Partner of every sync detection in S for the pass key = (arm, k) at the same decision time (contract 3.2,
    version 2). Returns (rows, via): rows int64 det row (-1 when none); via int8 0 = none, 1 = motion gate (the sync
    detection has vS), 2 = IoU fallback (no vS: greedy unique max IoU >= fallback_iou on the candidates the motion gate
    left), 3 = none because of an ambiguity of the motion gate (motion_gate_match conflicts). vS (D, 2) px/ms per sync
    detection, interval_ms = T, kmax = k (lag pass) or K (withheld pass), gate = criteria partner_match, score_min =
    criteria partner_score_min. A pass not stored at a decision time gives no partner there."""
    det_box = np.asarray(det_box, dtype=np.float64).reshape(-1, 4)
    det_score = np.asarray(det_score, dtype=np.float64).reshape(-1)
    D = len(S["pos"])
    out = np.full(D, -1, dtype=np.int64)
    via = np.zeros(D, dtype=np.int8)
    u, spd = unit_vectors(vS)
    if len(u) != D:
        raise ValueError("match_pass: vS must have one row per sync detection")
    with np.errstate(all="ignore"):
        dhat = spd * float(interval_ms)
    has_v = np.isfinite(u).all(1)
    start = S["start"]
    for n, t in enumerate(seq):
        a, b = int(start[n]), int(start[n + 1])
        if a == b:
            continue
        rows = partner_candidates(P[int(t)].get(key), det_box, det_score, score_min, dedupe_iou)
        if not len(rows):
            continue
        used = set()
        hv = a + np.nonzero(has_v[a:b])[0]
        nv = a + np.nonzero(~has_v[a:b])[0]
        if len(hv):
            others = (S["box"][nv], S["c"][nv], S["s"][nv]) if len(nv) else None
            pairs, conflicts = motion_gate_match(S["box"][hv], S["c"][hv], S["s"][hv], u[hv], dhat[hv],
                                                 det_box[rows], kmax, gate, others)
            for i, j, _ in pairs:
                out[hv[i]] = rows[j]
                via[hv[i]] = 1
                used.add(j)
            for i in conflicts:
                via[hv[i]] = 3
        free = np.asarray([j for j in range(len(rows)) if j not in used], dtype=np.int64)
        if len(nv) and len(free):
            for i, j, _ in greedy_match(S["box"][nv], det_box[rows[free]], fallback_iou):
                out[nv[i]] = rows[free[j]]
                via[nv[i]] = 2
    return out, via


def label_gate_admissible(c_lab, s_lab, u, d1, boxes, assoc):
    """Admissibility and cost of the label motion gate (contract 3.6, version 3): labels with centres c_lab, sizes
    s_lab = sqrt(w h), unit label directions u and label displacements d1 (px per frame interval, label geometry at
    k = 1) against detection boxes; assoc = criteria label.association (perp_frac, window_frames, slack, static_frac,
    max_log_size_ratio). A detection (centre c, size s) is admissible when |log(s / s_lab)| <= max_log_size_ratio,
    |p| <= perp_frac s_lab and |a| <= window_frames (1 + slack) d1 + static_frac s_lab, with a = (c - c_lab) . u and
    p = (c - c_lab) . n_u (n_u = u turned by 90 degrees). The window is two-sided: the box of a delayed model leads
    the label, the box of a stale one lags it. cost = |p| / s_lab + |log(s / s_lab)| (inf where not admissible); no
    along-track term, so the cost does not select on the offset that the label timing statistics measure. Returns
    (ok, cost) as (n labels, n boxes) arrays; rows with a non-finite direction, centre or size admit nothing."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    c_lab = np.asarray(c_lab, dtype=np.float64).reshape(-1, 2)
    s_lab = np.asarray(s_lab, dtype=np.float64).reshape(-1)
    u = np.asarray(u, dtype=np.float64).reshape(-1, 2)
    d1 = np.asarray(d1, dtype=np.float64).reshape(-1)
    c, s = centres(boxes), sizes(boxes)
    dx = c[None, :, 0] - c_lab[:, None, 0]
    dy = c[None, :, 1] - c_lab[:, None, 1]
    with np.errstate(all="ignore"):
        along = dx * u[:, None, 0] + dy * u[:, None, 1]
        perp = dy * u[:, None, 0] - dx * u[:, None, 1]  # (c - c_lab) . n_u, n_u = (-u_y, u_x)
        logr = np.log(s[None, :] / s_lab[:, None])
        sl = s_lab[:, None]
        win = (float(assoc["window_frames"]) * (1.0 + float(assoc["slack"])) * d1[:, None]
               + float(assoc["static_frac"]) * sl)
        ok = ((np.abs(logr) <= float(assoc["max_log_size_ratio"])) & (np.abs(perp) <= float(assoc["perp_frac"]) * sl)
              & (np.abs(along) <= win))
        cost = np.where(ok, np.abs(perp) / sl + np.abs(logr), np.inf)
    return ok, cost


def associate_labels(seq, S, lab_by_t, lab_box, lab_u, lab_d1, assoc):
    """Label association of the sync detections in S (contract 3.6, version 3; criteria label.association). At each
    decision time the labels lab_by_t[t] (evaluated and large enough) split into labels with motion (finite unit
    direction lab_u[i] and lab_d1[i] > EPS, both from the label geometry at k = 1) and labels without. Labels with
    motion take sync detections through label_gate_admissible and assign_by_margin (ambiguity_margin): a label takes
    its cheapest admissible detection only when every other admissible one costs at least the margin more, and a
    detection claimed by several labels goes to the cheapest claimant only when every rival costs at least the margin
    more. Rivals of a taker: the other claiming labels and every label without motion whose cheapest unambiguous
    admissible detection, evaluated with the taker's direction and d1, is the taken one (as the partner gate of 3.2
    treats sync detections without vS). Labels without motion then take the detections the gate left by greedy unique
    max IoU >= fallback_iou (descending IoU, ties by detection index, then label index). A label with motion that the
    gate leaves without detection stays unmatched (no fallback). Returns (match, via, n_ambiguous): match (D,) int64
    label index per sync detection (-1: none), via (D,) int8 (0 none, 1 motion gate, 2 IoU fallback), n_ambiguous =
    labels with motion and admissible detections that the margin rule leaves without one."""
    lab_box = np.asarray(lab_box, dtype=np.float64).reshape(-1, 4)
    lab_u = np.asarray(lab_u, dtype=np.float64).reshape(-1, 2)
    lab_d1 = np.asarray(lab_d1, dtype=np.float64).reshape(-1)
    c_all, s_all = centres(lab_box), sizes(lab_box)
    margin = float(assoc["ambiguity_margin"])
    fb = float(assoc["fallback_iou"])
    D = len(S["pos"])
    match = np.full(D, -1, dtype=np.int64)
    via = np.zeros(D, dtype=np.int8)
    n_amb = 0
    start = S["start"]
    for n, t in enumerate(seq):
        a, b = int(start[n]), int(start[n + 1])
        L = lab_by_t.get(int(t))
        if a == b or L is None or not len(L):
            continue
        L = np.asarray(L, dtype=np.int64)
        boxes = S["box"][a:b]
        with np.errstate(all="ignore"):
            mov = np.isfinite(lab_u[L]).all(1) & np.isfinite(lab_d1[L]) & (lab_d1[L] > EPS)
        Lm, Lz = L[mov], L[~mov]
        used = set()
        if len(Lm):
            ok, cost = label_gate_admissible(c_all[Lm], s_all[Lm], lab_u[Lm], lab_d1[Lm], boxes, assoc)
            if ok.any():
                def moved(oc, os_, i1, Lm=Lm, boxes=boxes):
                    q = len(os_)
                    return label_gate_admissible(oc, os_, np.repeat(lab_u[Lm[i1]][None], q, 0),
                                                 np.repeat(lab_d1[Lm[i1]], q), boxes, assoc)
                others = (lab_box[Lz], c_all[Lz], s_all[Lz]) if len(Lz) else None
                pairs, conflicts = assign_by_margin(ok, cost, iou_matrix(lab_box[Lm], boxes), margin,
                                                    _moved_rivals(moved, others, boxes, margin))
                for i, j, _ in pairs:
                    match[a + j] = Lm[i]
                    via[a + j] = 1
                    used.add(j)
                n_amb += len(conflicts)
        if len(Lz):
            free = np.asarray([j for j in range(b - a) if j not in used], dtype=np.int64)
            if len(free):
                for i, j, _ in greedy_match(boxes[free], lab_box[Lz], fb):
                    match[a + free[i]] = Lz[j]
                    via[a + free[i]] = 2
    return match, via, int(n_amb)


def match_labels(seq, S, lab_by_t, lab_box, iou_min):
    """Label index (int64, -1 when none) of every sync detection in S: greedy unique max IoU >= iou_min against the
    label boxes lab_box[lab_by_t[t]] at the same decision time (lab_by_t holds the label indices that may be matched:
    evaluated and large enough). The version-1 label rule; contract version 3 associates labels with
    associate_labels, and this function remains for the self-test's contrast only."""
    lab_box = np.asarray(lab_box, dtype=np.float64).reshape(-1, 4)
    out = np.full(len(S["pos"]), -1, dtype=np.int64)
    start = S["start"]
    for n, t in enumerate(seq):
        a, b = int(start[n]), int(start[n + 1])
        L = lab_by_t.get(int(t))
        if a == b or L is None or not len(L):
            continue
        for i, j, _ in greedy_match(S["box"][a:b], lab_box[L], iou_min):
            out[a + i] = L[j]
    return out


def even_subsequence(S, seq):
    """The stride-2 emulation of contract 3.9: the sync detections at even positions, renumbered n' = n // 2, and the
    even-position decision sequence. Returns (index into S of the kept detections, S2 with pos/start/box/c/s, seq2)."""
    keep = np.nonzero(S["pos"] % 2 == 0)[0]
    seq2 = np.asarray(seq)[::2]
    pos2 = S["pos"][keep] // 2
    start = np.zeros(len(seq2) + 1, dtype=np.int64)
    if len(pos2):
        start[1:] = np.cumsum(np.bincount(pos2, minlength=len(seq2))[:len(seq2)])
    S2 = {"pos": pos2, "box": S["box"][keep], "c": S["c"][keep], "s": S["s"][keep], "start": start,
          "t_idx": S["t_idx"][keep], "row": S["row"][keep]}
    return keep, S2, seq2
