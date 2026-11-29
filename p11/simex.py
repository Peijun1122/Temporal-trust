"""SIMEX correction for label jitter (E16 (5), secondary analyses).

Label jitter of variance sigma_j^2 per axis already sits in every label. SIMEX adds more jitter, zeta sigma_j^2 for
zeta in (0.5, 1.0, 1.5, 2.0), recomputes the statistic on each pseudo-data set (at least 20 replicates per zeta),
fits a quadratic in zeta by least squares through the naive value at zeta = 0 and the replicate means, and
extrapolates to zeta = -1, the label-noise-free value. Bins inside the statistic use the registered edges, so each
pseudo-data set is rebinned with the same edges.

numpy only. simex_shards imports p11.analysis when it runs.
"""
import numpy as np

ZETAS = (0.5, 1.0, 1.5, 2.0)
MIN_REPS = 20
SEED = 20261124


def simex(stat_at, zetas=ZETAS, reps=MIN_REPS, seed=SEED):
    """stat_at(zeta, rng) -> float. naive = stat_at(0.0, rng); for each zeta the mean of ``reps`` calls with
    independent generators (numpy default_rng seeded by (seed, zeta index, replicate)); quadratic least squares in
    zeta through (0, naive) and the means; value at zeta = -1.

    Returns {"naive", "simex", "by_zeta": {zeta: mean}, "sd_by_zeta": {zeta: sd}, "n_by_zeta", "coef": [c0, c1,
    c2] (value = c0 + c1 zeta + c2 zeta^2), "reps", "zetas"}. Fewer than 20 replicates per zeta raise ValueError."""
    reps = int(reps)
    if reps < MIN_REPS:
        raise ValueError("simex: at least {} replicates per zeta, got {}".format(MIN_REPS, reps))
    zs = [float(z) for z in zetas]
    if not zs or any(z <= 0 for z in zs):
        raise ValueError("simex: zetas must be positive, got {}".format(zs))
    with np.errstate(all="ignore"):
        naive = float(stat_at(0.0, np.random.default_rng([int(seed), 0, 0])))
        means, sds, ns = {}, {}, {}
        for zi, z in enumerate(zs):
            vals = np.asarray([float(stat_at(z, np.random.default_rng([int(seed), zi + 1, r])))
                               for r in range(reps)], dtype=float)
            ok = vals[np.isfinite(vals)]
            means[z] = float(ok.mean()) if ok.size else float("nan")
            sds[z] = float(ok.std(ddof=1)) if ok.size > 1 else float("nan")
            ns[z] = int(ok.size)
        x = np.asarray([0.0] + zs)
        y = np.asarray([naive] + [means[z] for z in zs])
        good = np.isfinite(y)
        if good.sum() >= 3 and good[0]:
            X = np.stack([np.ones(good.sum()), x[good], x[good] ** 2], 1)
            coef = np.linalg.lstsq(X, y[good], rcond=None)[0]
            corrected = float(coef[0] - coef[1] + coef[2])
        else:
            coef = np.full(3, np.nan)
            corrected = float("nan")
    return dict(naive=naive, simex=corrected, by_zeta=means, sd_by_zeta=sds, n_by_zeta=ns,
                coef=[float(c) for c in coef], reps=reps, zetas=zs)


def jitter_boxes(lab_box, sigma_px, zeta, rng):
    """Rigid shift of every box (x1, y1, x2, y2) by an independent N(0, zeta sigma^2) draw per axis; sizes stay."""
    b = np.asarray(lab_box)
    out = b.astype(np.float64, copy=True).reshape(-1, 4)
    if zeta > 0 and sigma_px > 0 and len(out):
        d = rng.normal(0.0, float(np.sqrt(zeta)) * float(sigma_px), size=(len(out), 2))
        out[:, 0] += d[:, 0]
        out[:, 2] += d[:, 0]
        out[:, 1] += d[:, 1]
        out[:, 3] += d[:, 1]
    return out.astype(b.dtype if np.issubdtype(b.dtype, np.floating) else np.float64).reshape(b.shape)


def simex_shards(shards, sigma_px, statistic, zetas=ZETAS, reps=MIN_REPS, seed=SEED, measure_kw=None):
    """SIMEX of a statistic of measured tables: each pseudo-data set copies every shard, jitters ``lab_box`` with
    jitter_boxes, reruns ``analysis.measure`` and returns ``statistic(analysis.concat(tables))``. The shards are not
    modified. ``statistic`` bins with the registered edges, so every pseudo-data set is rebinned."""
    from . import analysis  # run-time import: analysis imports association code the stats tests do not need

    kw = dict(measure_kw or {})

    def stat_at(zeta, rng):
        tabs = []
        for sh in shards:
            s2 = dict(sh)
            if zeta > 0:
                s2["lab_box"] = jitter_boxes(sh["lab_box"], sigma_px, zeta, rng)
            tabs.append(analysis.measure(s2, **kw))
        return statistic(analysis.concat(tabs))

    return simex(stat_at, zetas=zetas, reps=reps, seed=seed)
