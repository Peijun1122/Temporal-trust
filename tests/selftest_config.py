"""Self-test of config/cells.yaml: the paths that the runner reads at import and the seven probe cells of ERA-Det and
FAOD whose shards are analysis cells of config/explore.yaml.

Run: P11_LOCAL_TEST=1 python tests/selftest_config.py <tmpdir>   (PyYAML only)
"""
import os
import sys

import yaml

CODE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
FAILS = []
HOSTS = {"era", "faod"}
CELLS = ("era_pku_s0", "era_dsec_hr", "era_dsec_ctaa", "era_dsec_noctaa", "faod_pku_align", "faod_pku_ts",
         "faod_pku_ts_persist")


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  ({info})" if info else ""))
    if not cond:
        FAILS.append(name)


def load(name):
    with open(os.path.join(CODE, "config", name), encoding="utf-8") as f:
        return yaml.safe_load(f)


def main(tmp):
    cells_cfg, ex = load("cells.yaml"), load("explore.yaml")
    check("cells.yaml loads", isinstance(cells_cfg, dict))
    check("cells.yaml holds paths, the arm list and the cells only",
          sorted(cells_cfg) == ["cells", "main_arms", "paths"], str(sorted(cells_cfg)))
    paths = cells_cfg.get("paths") or {}
    need = ("p11_root", "era_root", "base_python")
    check("cells.yaml paths hold exactly the keys the runner reads at import", sorted(paths) == sorted(need),
          str(sorted(paths)))
    cells = cells_cfg.get("cells") or {}
    check("cells.yaml holds the seven ERA-Det and FAOD cells", tuple(cells) == CELLS, str(list(cells)))
    an = ex.get("analysis_cells") or {}
    check("each of them is an analysis cell of explore.yaml with shards below $P11_ROOT/dumps and the same host",
          all((an.get(c) or {}).get("dumps") == "dumps" and (an.get(c) or {}).get("host") == cells[c].get("host")
              for c in cells), str([c for c in cells if c not in an]))
    check("no probe cell of explore.yaml is a cell of cells.yaml", not set(ex.get("cells") or {}) & set(cells))
    miss = ["{}.{}".format(c, k) for c, v in cells.items() for k in ("host", "dataset", "data", "ckpt", "args")
            if k not in v]
    check("every cell names its host, dataset, data, checkpoints and probe arguments", bool(cells) and not miss,
          str(miss[:6]))
    keys = {"host", "dataset", "recipe", "data", "ckpt", "args", "parts", "training"}
    extra = ["{}.{}".format(c, k) for c, v in cells.items() for k in v if k not in keys]
    check("every cell holds probe inputs only (" + ", ".join(sorted(keys)) + ")", not extra, str(extra[:6]))
    bad = sorted(c for c, v in cells.items() if v.get("training") is not None)
    check("every cell runs released weights (training null)", not bad, str(bad))
    bad = sorted(c for c, v in cells.items() if v.get("host") not in HOSTS)
    check("every host is era or faod", not bad, str(bad))
    era = sorted(c for c, v in cells.items() if v.get("host") == "era" and "recipe" not in v)
    check("ERA-Det cells carry the recipe of their probe", not era, str(era))
    with open(os.path.join(CODE, "config", "cells.yaml"), "rb") as f:
        check("cells.yaml has LF line endings only", b"\r" not in f.read())
    print("SELFTEST config", "FAILED: " + ", ".join(FAILS) if FAILS else "ALL PASSED")
    return 1 if FAILS else 0


if __name__ == "__main__":
    os.environ.setdefault("P11_LOCAL_TEST", "1")
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "."))
