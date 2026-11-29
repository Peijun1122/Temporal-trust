"""Recording folds for cross-fitting and the pilot.

Recordings are ordered by a fixed hash of their canonical name and dealt to folds in turn, so the folds are balanced
(sizes differ by at most one) and do not depend on file order; the same recording set always gives the same folds.
"""
import hashlib

N_FOLDS = 5
SEED = 20261124


def _key(rec, seed):
    from .analysis import canonical_rec
    return hashlib.sha256(f"{seed}|{canonical_rec(rec)}".encode("utf-8")).hexdigest()


def assign(recs, n_folds=N_FOLDS, seed=SEED):
    """{recording: fold} for a set of recordings."""
    order = sorted(set(recs), key=lambda r: (_key(r, seed), r))
    return {r: i % n_folds for i, r in enumerate(order)}


def split(recs, fold, n_folds=N_FOLDS, seed=SEED):
    """Recordings of one fold, in the given order."""
    a = assign(recs, n_folds, seed)
    return [r for r in recs if a[r] == fold]
