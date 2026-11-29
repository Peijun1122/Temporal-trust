"""Write guard: every file this project writes on the server must live under P11_ROOT.

The ERA-Det code (/root/ERA-Flex), its runs (/root/autodl-tmp/flex_runs), the datasets and the harness workspace
(/root/autodl-tmp/harness) are read-only for this project. Existing files are never
overwritten: a finished shard is skipped, and a rerun of a shard requires deleting it by hand.
"""
import os

P11_ROOT = os.environ.get("P11_ROOT", "/root/autodl-tmp/paper11")

READ_ONLY_PREFIXES = (
    "/root/ERA-Flex", "/root/autodl-tmp/flex_runs",
    "/root/autodl-tmp/harness", "/root/autodl-tmp/DSEC", "/root/autodl-tmp/PKU_SOD", "/root/autodl-fs",
    "/root/autodl-tmp/upload", "/root/autodl-tmp/FAOD_data", "/root/autodl-tmp/FAOD_build",
    "/root/autodl-tmp/FAOD_download", "/root/autodl-tmp/PKU_raw.zip",
    # below P11_ROOT but written only by the harness packages: this code only reads them
    os.path.join(P11_ROOT, "harness"), os.path.join(P11_ROOT, "FAOD_data"),
)


class GuardError(RuntimeError):
    pass


def _norm(path):
    return os.path.realpath(os.path.abspath(path))


def check_write(path, allow_existing=False):
    """Return the normalized path if writing there is allowed, else raise GuardError."""
    p = _norm(path)
    root = _norm(P11_ROOT)
    if os.environ.get("P11_LOCAL_TEST") != "1":
        if not (p == root or p.startswith(root + os.sep)):
            raise GuardError(f"refusing to write outside {root}: {p}")
        for ro in READ_ONLY_PREFIXES:
            r = _norm(ro)
            if p == r or p.startswith(r + os.sep):
                raise GuardError(f"refusing to write into read-only area {r}: {p}")
    if os.path.exists(p) and not allow_existing:
        raise GuardError(f"refusing to overwrite existing file: {p}")
    return p


def makedirs(path):
    p = check_write(path, allow_existing=True)
    os.makedirs(p, exist_ok=True)
    return p


def _tmp_name(p):
    """Hidden temp file next to p (never matched by '*.npz' or 'manifest_*.json'), unique per process."""
    d, b = os.path.split(p)
    return os.path.join(d, ".{}.{}.tmp".format(b, os.getpid()))


def _publish(tmp, p, allow_existing):
    """Move tmp to p. Without allow_existing the final step is a hard link, which fails if p appeared meanwhile, so
    a file written by a concurrent process is never replaced."""
    if allow_existing:
        os.replace(tmp, p)
        return
    try:
        os.link(tmp, p)
    except FileExistsError:
        os.remove(tmp)
        raise GuardError(f"refusing to overwrite existing file (written meanwhile): {p}")
    except OSError:  # file systems without hard links: fall back to a checked rename
        if os.path.exists(p):
            os.remove(tmp)
            raise GuardError(f"refusing to overwrite existing file (written meanwhile): {p}")
        os.replace(tmp, p)
        return
    os.remove(tmp)


def atomic_save_npz(path, **arrays):
    """Write an npz atomically (hidden temp file, then publish without overwriting) after the guard check."""
    import numpy as np
    p = check_write(path)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = _tmp_name(p)
    with open(tmp, "wb") as f:  # a file object keeps numpy from appending '.npz' to the temp name
        np.savez_compressed(f, **arrays)
    _publish(tmp, p, allow_existing=False)
    return p


def atomic_write_text(path, text, allow_existing=False):
    p = check_write(path, allow_existing=allow_existing)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = _tmp_name(p)
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    _publish(tmp, p, allow_existing)
    return p
