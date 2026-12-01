"""Freeze and verify the registration of the xcal pilot: criteria, configs and code hashes (xcal contract section 8, WP-G).

Run: python xscripts/xfreeze.py [--out-root $P11_ROOT/explore/registration] [--supersede "reason"]
Library: build(code_root, out_root, supersede_reason=None) -> reg_dir; verify(reg_dir, code_root) -> (ok, problems);
newest(out_root) -> reg_dir or None; frozen_code(code_root) -> sorted paths; sha256_file(path) -> hex digest.

A registration folder <out_root>/xcal_<YYYYmmdd_HHMMSS>/ holds
  xcal_criteria.yaml, explore.yaml, training_explore.yaml   byte copies of FROZEN_CONFIG (flat file names)
  CODE_SHA256   sha256sum format '<hex>  <relpath>' for every FROZEN_CODE file, sorted by path
  FROZEN.json   {schema: xcal.freeze.v1, frozen_at (ISO local time with offset), code_root, files: {relpath: sha256}
                 for FROZEN_CODE and FROZEN_CONFIG, frozen_code, frozen_config, supersedes, reason}
  SHA256SUMS    sha256sum format over the five files above, written last. xscripts/xstamp.sh sends its SHA-256 to an
                RFC 3161 time-stamping authority and adds SHA256SUMS.tsq and SHA256SUMS.tsr next to it.
FROZEN_CODE = every *.py under xcal/ and xscripts/ and every *.sh under xscripts/ (recursive; __pycache__ and names
starting with '.' skipped) plus FROZEN_FIXED. Files are hashed as stored (bytes, line endings included). Every file of
the folder is written in binary mode with LF line endings, so the folder is byte-identical on Windows and Linux.
build refuses (FreezeError) when an out_root/xcal_* entry exists and no supersede reason is given, when a frozen file is
missing, when a frozen config does not parse as a YAML mapping or when a frozen .sh/.yaml file has CR line endings.
verify reports missing, changed and extra files (an extra file is a new *.py under xcal/ or xscripts/, or *.sh under
xscripts/, that CODE_SHA256 does not list, or a file in the registration folder that SHA256SUMS does not list; the
stamp files SHA256SUMS.* are allowed), a folder inconsistent with SHA256SUMS and a SHA256SUMS.tsr that does not
carry the SHA-256 of SHA256SUMS. Writes go through p11.guard: check_write and makedirs, then a hidden temp file
published without overwrite by guard's own helpers (binary, because guard.atomic_write_text writes in text mode and
would turn LF into CRLF on Windows). Python 3.8 compatible; standard library, p11.guard, p11.manifest, and PyYAML
(lazily, in build).
"""
import datetime
import hashlib
import json
import os
import re
import time

from p11 import guard, manifest

SCHEMA = "xcal.freeze.v1"
FROZEN_FIXED = (
    "p11/analysis.py", "p11/plan.py", "p11/schema.py", "p11/stats.py", "p11/crossfit.py", "p11/folds.py",
    "p11/assoc.py", "p11/apeval.py", "scripts/event_density.py",
    "hosts/bevfusion/make_variants.py", "hosts/bevfusion/probe_bevfusion.py",   # analysis C1, 2026-11-29
    "hosts/unitr/make_variants_unitr.py", "hosts/unitr/probe_unitr.py",   # analysis C2, 2026-12-01
    "hosts/unitr/probe_unitr_lss.py",   # analysis C3, 2026-12-01
)
FROZEN_GLOBS = (("xcal", ".py"), ("xscripts", ".py"), ("xscripts", ".sh"))
FROZEN_CONFIG = ["config/xcal_criteria.yaml", "config/explore.yaml", "config/training_explore.yaml"]
SUMS = "SHA256SUMS"
CODE_SUMS = "CODE_SHA256"
FROZEN_JSON = "FROZEN.json"
STAMP_PREFIX = "SHA256SUMS."  # SHA256SUMS.tsq, SHA256SUMS.tsr (xscripts/xstamp.sh), allowed next to the frozen files
PREFIX = "xcal_"
_STAMP_RE = re.compile(r"(\d{8}_\d{6})$")
_LINE_RE = re.compile(r"^([0-9a-f]{64}) [ *](.+)$")
_CODE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class FreezeError(RuntimeError):
    pass


def sha256_file(path):
    """Hex SHA-256 of the file's bytes as stored (p11.manifest.sha256_file)."""
    return manifest.sha256_file(path)


def copy_name(relpath):
    """Flat file name of a frozen config copy inside the registration folder."""
    return relpath.replace("\\", "/").split("/")[-1]


REG_FILES = tuple(sorted([CODE_SUMS, FROZEN_JSON] + [copy_name(p) for p in FROZEN_CONFIG]))  # listed in SHA256SUMS


def _full(root, relpath):
    return os.path.join(root, *relpath.split("/"))


def _read(path):
    with open(path, "rb") as f:
        return f.read()


def _globbed(code_root):
    out = set()
    for top, ext in FROZEN_GLOBS:
        base = os.path.join(code_root, top)
        for root, dirs, files in os.walk(base):
            dirs[:] = sorted(d for d in dirs if d != "__pycache__" and not d.startswith("."))
            for name in sorted(files):
                if name.startswith(".") or not name.endswith(ext):
                    continue
                out.add(os.path.relpath(os.path.join(root, name), code_root).replace(os.sep, "/"))
    return out


def frozen_code(code_root):
    """FROZEN_CODE of a code tree: sorted code-relative paths (forward slashes) of every *.py under xcal/ and
    xscripts/, every *.sh under xscripts/, and FROZEN_FIXED (listed whether or not they exist)."""
    return sorted(_globbed(code_root) | set(FROZEN_FIXED))


FROZEN_CODE = frozen_code(_CODE_ROOT)  # of the tree this module lives in; build and verify call frozen_code(code_root)


def _stamp_of(name):
    m = _STAMP_RE.search(name)
    return m.group(1) if m else ""


def _existing(out_root):
    if not os.path.isdir(out_root):
        return []
    return sorted(n for n in os.listdir(out_root) if n.startswith(PREFIX))


def newest(out_root):
    """Newest registration folder out_root/xcal_* (by the trailing YYYYmmdd_HHMMSS stamp, then name), or None."""
    names = [n for n in _existing(out_root) if os.path.isdir(os.path.join(out_root, n))]
    if not names:
        return None
    names.sort(key=lambda n: (_stamp_of(n), n))
    return os.path.join(os.path.abspath(out_root), names[-1])


def _write_new_bytes(path, data):
    """Write bytes through p11.guard: check_write (no overwrite; outside P11_ROOT only with P11_LOCAL_TEST=1), hidden
    temp file, publish by hard link (guard's own helpers), so the bytes land exactly as given."""
    p = guard.check_write(path)
    parent = os.path.dirname(p)
    if not os.path.isdir(parent):
        guard.makedirs(parent)
    tmp = guard._tmp_name(p)
    with open(tmp, "wb") as f:
        f.write(data)
    guard._publish(tmp, p, allow_existing=False)
    return p


def _sums_text(pairs):
    """sha256sum format: one '<hex>  <name>' line per (name, hex), LF endings."""
    return "".join("{}  {}\n".format(h, n) for n, h in pairs)


def _read_sums(path):
    """Parse a sha256sum file: ([(hex, name), ...], [unreadable lines])."""
    entries, bad = [], []
    for line in _read(path).decode("utf-8", "replace").splitlines():
        if not line.strip():
            continue
        m = _LINE_RE.match(line)
        if m:
            entries.append((m.group(1), m.group(2)))
        else:
            bad.append(line)
    return entries, bad


def _new_reg_dir(out_root):
    """Create out_root/xcal_<stamp> for a fresh stamp (waits for the next second when the name is taken)."""
    for _ in range(40):
        t = time.time()
        path = os.path.join(out_root, PREFIX + time.strftime("%Y%m%d_%H%M%S", time.localtime(t)))
        if not os.path.exists(path):
            guard.check_write(path)
            guard.makedirs(path)
            return path, t
        time.sleep(0.1)
    raise FreezeError("no free registration folder name below {}".format(out_root))


def build(code_root, out_root, supersede_reason=None):
    """Create a new registration folder (module docstring) and return its absolute path. Refuses with FreezeError
    before writing anything when an out_root/xcal_* entry exists and no supersede_reason is given, when the reason is
    empty, when a FROZEN_CODE or FROZEN_CONFIG file is missing, when a config is not a YAML mapping or when a frozen
    .sh/.yaml file contains CR bytes. With supersede_reason, FROZEN.json records supersedes = the newest previous
    folder name and the reason. SHA256SUMS is written last."""
    code_root = os.path.abspath(code_root)
    out_root = os.path.abspath(out_root)
    if supersede_reason is not None:
        supersede_reason = str(supersede_reason).strip()
        if not supersede_reason:
            raise FreezeError("a supersede reason must not be empty")
    existing = _existing(out_root)
    previous = None
    if existing:
        if supersede_reason is None:
            raise FreezeError("a registration exists already below {} ({}); a new freeze needs --supersede "
                              "\"reason\"".format(out_root, ", ".join(existing)))
        prev = newest(out_root)
        previous = os.path.basename(prev) if prev else existing[-1]
    code = frozen_code(code_root)
    missing = [p for p in code + list(FROZEN_CONFIG) if not os.path.isfile(_full(code_root, p))]
    if missing:
        raise FreezeError("frozen files missing below {}: {}".format(code_root, ", ".join(missing)))
    names = [copy_name(p) for p in FROZEN_CONFIG]
    if len(set(names)) != len(names) or set(names) & {SUMS, CODE_SUMS, FROZEN_JSON}:
        raise FreezeError("FROZEN_CONFIG flat names collide: {}".format(names))
    crlf = [p for p in code + list(FROZEN_CONFIG)
            if p.endswith((".sh", ".yaml", ".yml")) and b"\r" in _read(_full(code_root, p))]
    if crlf:
        raise FreezeError("CR line endings in {}: convert to LF before freezing".format(", ".join(crlf)))
    import yaml  # lazily: only the freeze needs it
    config_bytes = {}
    for p in FROZEN_CONFIG:
        data = _read(_full(code_root, p))
        try:
            doc = yaml.safe_load(data.decode("utf-8"))
        except Exception as e:  # yaml.YAMLError, UnicodeDecodeError
            raise FreezeError("{} does not parse: {}".format(p, e))
        if not isinstance(doc, dict):
            raise FreezeError("{} is not a YAML mapping".format(p))
        config_bytes[p] = data
    code_hashes = [(p, sha256_file(_full(code_root, p))) for p in code]

    guard.makedirs(out_root)
    reg_dir, t = _new_reg_dir(out_root)
    for p in FROZEN_CONFIG:
        _write_new_bytes(os.path.join(reg_dir, copy_name(p)), config_bytes[p])
    _write_new_bytes(os.path.join(reg_dir, CODE_SUMS), _sums_text(code_hashes).encode("utf-8"))
    files = dict(code_hashes)
    for p in FROZEN_CONFIG:
        files[p] = sha256_file(os.path.join(reg_dir, copy_name(p)))
    doc = {"schema": SCHEMA,
           "frozen_at": datetime.datetime.fromtimestamp(t).astimezone().isoformat(timespec="seconds"),
           "code_root": code_root, "files": files, "frozen_code": code, "frozen_config": list(FROZEN_CONFIG),
           "supersedes": previous, "reason": supersede_reason}
    _write_new_bytes(os.path.join(reg_dir, FROZEN_JSON),
                     (json.dumps(doc, indent=1, sort_keys=True) + "\n").encode("utf-8"))
    sums = [(n, sha256_file(os.path.join(reg_dir, n))) for n in REG_FILES]
    _write_new_bytes(os.path.join(reg_dir, SUMS), _sums_text(sums).encode("utf-8"))
    return reg_dir


def stamp_status(reg_dir):
    """'none' without SHA256SUMS.tsr; 'ok' when the token carries the SHA-256 of SHA256SUMS (the RFC 3161 message
    imprint, TSTInfo.messageImprint.hashedMessage, is a DER OCTET STRING: bytes 04 20 followed by the 32 digest bytes);
    'mismatch' otherwise (or SHA256SUMS missing). A byte search, not a signature check: `openssl ts -verify` with the
    TSA chain is the full check (xscripts/xstamp.sh prints the reply)."""
    tsr = os.path.join(reg_dir, SUMS + ".tsr")
    if not os.path.isfile(tsr):
        return "none"
    sums = os.path.join(reg_dir, SUMS)
    if not os.path.isfile(sums):
        return "mismatch"
    imprint = b"\x04\x20" + hashlib.sha256(_read(sums)).digest()
    return "ok" if imprint in _read(tsr) else "mismatch"


def verify(reg_dir, code_root):
    """Check a registration folder against a code tree: (ok, problems), problems a sorted-by-check list of strings
    starting with 'missing:', 'changed:', 'extra:' or the file concerned. ok when SHA256SUMS lists exactly the five
    frozen files and each hashes to its entry, no other file is in the folder (SHA256SUMS.* stamp files allowed; a
    token must carry the SHA-256 of SHA256SUMS), every CODE_SHA256 file of the code tree hashes to its entry,
    CODE_SHA256 lists every FROZEN_FIXED file, no new *.py under xcal/ or xscripts/ (or *.sh under xscripts/) is
    unlisted, and every FROZEN_CONFIG file equals its frozen copy byte for byte."""
    problems = []
    reg_dir = os.path.abspath(reg_dir)
    code_root = os.path.abspath(code_root)
    if not os.path.isdir(reg_dir):
        return False, ["missing: registration folder {}".format(reg_dir)]
    # 1. the folder against SHA256SUMS
    sums_path = os.path.join(reg_dir, SUMS)
    if not os.path.isfile(sums_path):
        problems.append("missing: {} in the registration folder (incomplete freeze)".format(SUMS))
    else:
        entries, bad = _read_sums(sums_path)
        for line in bad:
            problems.append("{}: unreadable line {!r}".format(SUMS, line))
        listed = [n for _, n in entries]
        if len(set(listed)) != len(listed):
            problems.append("{}: lists a file twice".format(SUMS))
        for n in sorted(set(REG_FILES) - set(listed)):
            problems.append("{}: does not list {}".format(SUMS, n))
        for n in sorted(set(listed) - set(REG_FILES)):
            problems.append("{}: lists an unexpected file {}".format(SUMS, n))
        for h, n in entries:
            if n not in REG_FILES:
                continue
            path = os.path.join(reg_dir, n)
            if not os.path.isfile(path):
                problems.append("missing: {} in the registration folder (listed in {})".format(n, SUMS))
            elif sha256_file(path) != h:
                problems.append("changed: {} in the registration folder (hash differs from {})".format(n, SUMS))
        st = stamp_status(reg_dir)
        if st == "mismatch":
            problems.append("changed: {}.tsr does not carry the SHA-256 of {}".format(SUMS, SUMS))
    for n in sorted(os.listdir(reg_dir)):
        if n == SUMS or n in REG_FILES or n.startswith(STAMP_PREFIX):
            continue
        problems.append("extra: {} in the registration folder (not in {})".format(n, SUMS))
    fj = os.path.join(reg_dir, FROZEN_JSON)
    if os.path.isfile(fj):
        try:
            meta = json.loads(_read(fj).decode("utf-8"))
        except ValueError as e:
            meta = None
            problems.append("{}: does not parse ({})".format(FROZEN_JSON, e))
        if isinstance(meta, dict) and meta.get("schema") != SCHEMA:
            problems.append("{}: schema {!r}, expected {!r}".format(FROZEN_JSON, meta.get("schema"), SCHEMA))
    # 2. code files against CODE_SHA256
    code_path = os.path.join(reg_dir, CODE_SUMS)
    if not os.path.isfile(code_path):
        problems.append("missing: {} in the registration folder".format(CODE_SUMS))
    else:
        entries, bad = _read_sums(code_path)
        for line in bad:
            problems.append("{}: unreadable line {!r}".format(CODE_SUMS, line))
        rec = {}
        for h, p in entries:
            if p in rec:
                problems.append("{}: lists {} twice".format(CODE_SUMS, p))
            rec[p] = h
        for p in FROZEN_FIXED:
            if p not in rec:
                problems.append("{}: does not list {}".format(CODE_SUMS, p))
        for p in sorted(rec):
            full = _full(code_root, p)
            if not os.path.isfile(full):
                problems.append("missing: {} (frozen code file)".format(p))
            elif sha256_file(full) != rec[p]:
                problems.append("changed: {} (differs from {})".format(p, CODE_SUMS))
        for p in sorted(_globbed(code_root)):
            if p not in rec:
                problems.append("extra: {} (not in {})".format(p, CODE_SUMS))
    # 3. configs against their frozen copies
    for p in FROZEN_CONFIG:
        frozen = os.path.join(reg_dir, copy_name(p))
        cur = _full(code_root, p)
        if not os.path.isfile(frozen):
            problems.append("missing: frozen copy {} in the registration folder".format(copy_name(p)))
        elif not os.path.isfile(cur):
            problems.append("missing: {} (frozen config)".format(p))
        elif _read(frozen) != _read(cur):
            problems.append("changed: {} (differs from the frozen copy)".format(p))
    return (not problems), problems
