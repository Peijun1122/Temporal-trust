"""Run every self-test of the code tree (numpy; no detector; selftest_probe_dagr adds CPU tensor checks when torch is
installed).

python tests/run_selftests.py [tmpdir]

1. py_compile of every .py under p11/, scripts/, hosts/, tests/, xcal/ and xscripts/ into <tmpdir>/_pyc (failures
   listed);
2. each tests/selftest_*.py in its own subprocess (this interpreter, cwd = code root, P11_LOCAL_TEST=1, argument
   <tmpdir>/<stem>, timeout 1,800 s), one line per file: PASS|FAIL <file> (<seconds> s).
The last line is RUN_SELFTESTS ALL PASSED or RUN_SELFTESTS FAILED: ...; the exit code is 0 or 1. The runner never
imports the tested modules itself. Without tmpdir it uses $P11_ROOT/selftests/<time> when P11_ROOT is set (the
server), else a fresh temporary folder.
"""
import glob
import os
import py_compile
import subprocess
import sys
import tempfile
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
TIMEOUT_S = 1800


def compile_all(root, pyc_dir):
    """py_compile of every source file; the compiled files go to pyc_dir, so the code tree is not written."""
    bad = []
    for sub in ("p11", "scripts", "hosts", "tests", "xcal", "xscripts"):
        for path in sorted(glob.glob(os.path.join(root, sub, "**", "*.py"), recursive=True)):
            try:
                py_compile.compile(path, doraise=True, cfile=os.path.join(pyc_dir, os.path.relpath(path, root) + "c"))
            except py_compile.PyCompileError as e:
                bad.append((os.path.relpath(path, root), str(e).strip().splitlines()[-1] if str(e).strip() else ""))
    return bad


def main(tmp):
    os.environ["P11_LOCAL_TEST"] = "1"
    os.makedirs(tmp, exist_ok=True)
    fails = []
    bad = compile_all(ROOT, os.path.join(tmp, "_pyc"))
    for path, msg in bad:
        print("FAIL py_compile {}  ({})".format(path, msg))
        fails.append("py_compile " + path)
    if not bad:
        print("PASS py_compile of p11/, scripts/, hosts/, tests/, xcal/, xscripts/")
    env = dict(os.environ, P11_LOCAL_TEST="1", PYTHONDONTWRITEBYTECODE="1")
    for path in sorted(glob.glob(os.path.join(ROOT, "tests", "selftest_*.py"))):
        stem = os.path.splitext(os.path.basename(path))[0]
        sub = os.path.join(tmp, stem)
        os.makedirs(sub, exist_ok=True)
        t0 = time.time()
        try:
            r = subprocess.run([sys.executable, path, sub], cwd=ROOT, env=env, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, timeout=TIMEOUT_S)
            ok, text = r.returncode == 0, r.stdout.decode("utf-8", "replace")
        except subprocess.TimeoutExpired:
            ok, text = False, "timeout after {} s".format(TIMEOUT_S)
        dt = time.time() - t0
        rel = os.path.relpath(path, ROOT)
        print("{} {} ({:.1f} s)".format("PASS" if ok else "FAIL", rel, dt))
        if not ok:
            fails.append(rel)
            tail = [l for l in text.splitlines() if l.startswith("FAIL") or "Error" in l or "SELFTEST" in l]
            for line in (tail or text.splitlines())[-12:]:
                print("    " + line)
    print("RUN_SELFTESTS", "FAILED: " + ", ".join(fails) if fails else "ALL PASSED")
    return 1 if fails else 0


def default_tmp():
    """$P11_ROOT/selftests/<time> when P11_ROOT is set and exists (the server: every write stays below P11_ROOT);
    else a fresh temporary folder."""
    root = os.environ.get("P11_ROOT")
    if root and os.path.isdir(root):
        return os.path.join(root, "selftests", time.strftime("%Y%m%d_%H%M%S"))
    return tempfile.mkdtemp(prefix="p11_selftests_")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else default_tmp()))
