"""The one edit Paper 11 makes to the UniTR clone (2026-12-01): pcdet/datasets/__init__.py imports the data sets other
than nuScenes inside try/except, so that a missing package of a data set Paper 11 never loads (av2 and kornia for
Argo2, say) does not stop ``import pcdet.datasets``. The edit is idempotent and leaves every import of the template and
of nuScenes untouched.

  python patch_unitr.py <clone>/pcdet/datasets/__init__.py
"""
import ast
import re
import sys

TAG = "# p11: optional data set"
KEEP = {"DatasetTemplate", "NuScenesDataset"}
LINE = re.compile(r"^from (\.[\w.]+) import (\w+)\s*$")


def patch_datasets_init(text):
    """Text of pcdet/datasets/__init__.py with every 'from .x.y import Name' of a data set other than the template and
    nuScenes wrapped in try/except ImportError (Name = None then). Already edited text is returned unchanged."""
    if TAG in text:
        return text
    out = []
    for line in text.split("\n"):
        m = LINE.match(line)
        if m and m.group(2) not in KEEP and m.group(2).endswith("Dataset"):
            out += ["try:  " + TAG, "    " + line.strip(), "except ImportError:", "    {} = None".format(m.group(2))]
        else:
            out.append(line)
    new = "\n".join(out)
    ast.parse(new)
    return new


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print(__doc__)
        return 2
    path = argv[0]
    raw = open(path, "rb").read()
    text = raw.decode("utf-8")
    crlf = "\r\n" in text
    new = patch_datasets_init(text.replace("\r\n", "\n"))
    if new == text.replace("\r\n", "\n"):
        print("[patch_unitr] {} already edited".format(path))
        return 0
    with open(path, "wb") as fh:
        fh.write((new.replace("\n", "\r\n") if crlf else new).encode("utf-8"))
    print("[patch_unitr] {}: data sets other than nuScenes are optional imports".format(path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
