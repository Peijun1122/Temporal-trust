"""SHA-256 manifests of the analysis code (contract section 8; preregistration section 4, "DAGr hash addendum", and
section 10, the addendum before the first phase-2 probe).

  what "dagr"    every file under p11/, scripts/ and hosts/dagr/ (no __pycache__ folder, no .pyc file) plus
                 config/cells.yaml and config/analysis.yaml; posted as an OSF addendum before the blind DAGr probe,
                 checked by scripts/p11.py before that probe and by scripts/analyze.py before the cell is read
  what "phase2"  p11/gateb.py, p11/motion.py, p11/crossfit.py; posted before the first phase-2 probe

Paths are relative to the code root, with forward slashes, sorted. Files are hashed as stored, line endings included:
the server copy unpacked from the upload zip is the one that counts. The manifest digest is the SHA-256 of the lines
"<path>  <sha256>\\n" in that order. numpy-free; standard library only.
"""
import hashlib
import os
import time

WHATS = ("dagr", "phase2")
DAGR_DIRS = ("p11", "scripts", "hosts/dagr")
DAGR_FILES = ("config/cells.yaml", "config/analysis.yaml")
PHASE2_FILES = ("p11/gateb.py", "p11/motion.py", "p11/crossfit.py")


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def file_list(code_root, what):
    """Sorted relative paths (forward slashes) of the files a manifest of this kind covers. Listed configuration
    and phase-2 files are included whether or not they exist (build refuses a missing one, verify reports it)."""
    if what not in WHATS:
        raise ValueError("what must be one of {}, got {!r}".format(WHATS, what))
    if what == "phase2":
        return sorted(PHASE2_FILES)
    out = set(DAGR_FILES)
    for d in DAGR_DIRS:
        top = os.path.join(code_root, *d.split("/"))
        for root, dirs, files in os.walk(top):
            dirs[:] = sorted(x for x in dirs if x != "__pycache__")
            for name in files:
                if name.endswith(".pyc"):
                    continue
                rel = os.path.relpath(os.path.join(root, name), code_root)
                out.add(rel.replace(os.sep, "/"))
    return sorted(out)


def digest(files):
    """SHA-256 of the lines "<path>  <sha256>\\n" of [[path, sha256], ...] in the given order."""
    h = hashlib.sha256()
    for path, sha in files:
        h.update("{}  {}\n".format(path, sha).encode("utf-8"))
    return h.hexdigest()


def _hash_all(code_root, paths):
    hashes, missing = [], []
    for p in paths:
        full = os.path.join(code_root, *p.split("/"))
        if os.path.isfile(full):
            hashes.append([p, sha256_file(full)])
        else:
            missing.append(p)
    return hashes, missing


def build(code_root, what):
    """{"what", "files": [[path, sha256], ...], "sha256": digest, "created", "n_files"}; a missing file of the list
    raises FileNotFoundError."""
    paths = file_list(code_root, what)
    files, missing = _hash_all(code_root, paths)
    if missing:
        raise FileNotFoundError("files of the {} manifest are missing: {}".format(what, missing))
    return {"what": what, "files": files, "sha256": digest(files), "n_files": len(files),
            "created": time.strftime("%Y-%m-%d %H:%M:%S")}


def verify(manifest, code_root):
    """Recompute the manifest on the code tree. {"ok", "differs", "missing", "extra", "digest_ok", "what", "sha256"
    (digest of the current files), "manifest_sha256"}: ok only when every listed file has its recorded hash, no
    listed file is missing, no file was added to the covered folders and the manifest's own digest matches its
    list."""
    what = manifest.get("what")
    listed = [[str(p), str(h)] for p, h in (manifest.get("files") or [])]
    rec = dict((p, h) for p, h in listed)
    try:
        current = file_list(code_root, what)
    except ValueError:
        current = []
    differs, missing = [], []
    now = {}
    for p in sorted(rec):
        full = os.path.join(code_root, *p.split("/"))
        if not os.path.isfile(full):
            missing.append(p)
            continue
        now[p] = sha256_file(full)
        if now[p] != rec[p]:
            differs.append(p)
    extra = sorted(p for p in current if p not in rec and os.path.isfile(os.path.join(code_root, *p.split("/"))))
    cur_files, _ = _hash_all(code_root, [p for p in current if os.path.isfile(os.path.join(code_root, *p.split("/")))])
    digest_ok = bool(listed) and manifest.get("sha256") == digest(listed)
    ok = bool(listed) and digest_ok and not differs and not missing and not extra and what in WHATS
    return {"ok": bool(ok), "differs": differs, "missing": missing, "extra": extra, "digest_ok": bool(digest_ok),
            "what": what, "sha256": digest(cur_files), "manifest_sha256": manifest.get("sha256")}
