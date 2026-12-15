"""SHA-256 of a file as stored (line endings included), used by xcal/freeze.py for the registration of the frozen
code. Standard library only.
"""
import hashlib


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()
