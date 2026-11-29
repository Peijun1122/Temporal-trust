"""Cross-fitting by recording folds, repeated within every jackknife deletion (contract 9.1, E16 (8)).

Outcome-based calibration quantities (lambda0, sigma_E, sigma_R, the rho-hat noise floor, shared weights, per-output
sources, selectors, thresholds) are fitted on four folds and applied to the fifth, so every recording is evaluated
out of fold. Fold membership comes from ``p11.folds.assign`` on the recordings of the cells involved and is held fixed
across jackknife deletions: a deletion removes the recording from its fold's evaluation and from the other folds'
training sets, and every fit is repeated without it.

numpy only, Python 3.8 compatible.
"""
import numpy as np

from . import folds as _folds
from . import stats

N_FOLDS = _folds.N_FOLDS
SEED = _folds.SEED


def fold_map(recs, n_folds=N_FOLDS, seed=SEED):
    """{recording: fold} from p11.folds.assign (fixed hash of the canonical recording name, balanced folds)."""
    return _folds.assign(sorted(set(recs)), n_folds, seed)


def crossfit(recs, fit, apply, n_folds=N_FOLDS, seed=SEED, exclude=(), folds=None, _memo=None):
    """Fit on four folds, apply to the fifth.

    For each fold f: ``model = fit(train)`` with ``train`` the sorted tuple of recordings outside fold f and outside
    ``exclude``; ``apply(model, rec)`` for every recording of fold f that is not excluded. Fits are memoized per
    training tuple within the call (``_memo``, a dict shared by crossfit_jackknife, extends that over deletions).
    ``folds`` (a precomputed {rec: fold}) keeps membership fixed across calls; without it the folds come from
    fold_map(recs). A recording missing from ``folds`` raises KeyError.

    Returns {"by_rec": {rec: apply(...)}, "models": {fold: model}, "train": {fold: train tuple}, "folds": {rec:
    fold}, "excluded": sorted list, "n_fit_calls": fits run by this call}."""
    rr = sorted(set(recs))
    fm = dict(folds) if folds is not None else fold_map(rr, n_folds, seed)
    missing = [r for r in rr if r not in fm]
    if missing:
        raise KeyError("crossfit: recordings without a fold: {}".format(missing[:5]))
    excl = set(exclude)
    memo = _memo if _memo is not None else {}
    calls = 0
    by_rec, models, train_of = {}, {}, {}
    for f in sorted(set(fm[r] for r in rr)):
        test = [r for r in rr if fm[r] == f and r not in excl]
        if not test:
            continue
        train = tuple(r for r in rr if fm[r] != f and r not in excl)
        if train not in memo:
            memo[train] = fit(train)
            calls += 1
        model = memo[train]
        models[f] = model
        train_of[f] = train
        for r in test:
            by_rec[r] = apply(model, r)
    return dict(by_rec=by_rec, models=models, train=train_of, folds={r: fm[r] for r in rr},
                excluded=sorted(excl & set(rr)), n_fit_calls=calls)


def crossfit_jackknife(recs, fit, apply, stat, level=0.95, log=False, n_folds=N_FOLDS, seed=SEED, folds=None,
                       min_recs=3, keep_models=False):
    """Jackknife-t interval of a cross-fitted statistic with the cross-fit repeated within every deletion.

    theta_full = stat(crossfit(recs, ...)); for each recording r, theta_(-r) = stat(crossfit(recs, ...,
    exclude={r})) with the same fold membership. ``stat`` receives the whole crossfit result (use its "by_rec").
    Fits are shared across deletions when the training tuple is the same (the fold that holds r keeps its full-data
    training set). Returns stats.jackknife_values(...) plus "full_results" (by_rec of the full cross-fit),
    "folds", "n_fits" and, with keep_models=True, "full_models" and "deletion_models" ({rec: {fold: model}})."""
    rr = sorted(set(recs))
    fm = dict(folds) if folds is not None else fold_map(rr, n_folds, seed)
    memo = {}
    with np.errstate(all="ignore"):
        full = crossfit(rr, fit, apply, folds=fm, _memo=memo)
        theta_full = stat(full)
        loo, dels = [], {}
        for r in rr:
            res = crossfit(rr, fit, apply, exclude={r}, folds=fm, _memo=memo)
            loo.append(stat(res))
            if keep_models:
                dels[r] = res["models"]
    out = stats.jackknife_values(theta_full, np.asarray(loo, dtype=float), level=level, log=log, min_recs=min_recs)
    out["full_results"] = full["by_rec"]
    out["folds"] = full["folds"]
    out["n_fits"] = len(memo)
    if keep_models:
        out["full_models"] = full["models"]
        out["deletion_models"] = dels
    return out
