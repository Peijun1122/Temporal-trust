"""Acceptance of the UniTR+LSS setup (2026-12-01, queue v19): mAP and NDS of UniTR's own evaluation of
tools/cfgs/nuscenes_models/unitr+lss.yaml on the nuScenes validation set (synchronous inputs) against the values UniTR's
README publishes for that config, mAP 70.5 and NDS 73.3, within acceptance.TOL points. Otherwise as acceptance.py:

  python acceptance_lss.py --out <acceptance.json> <metrics_summary.json or a folder that holds one>
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import acceptance  # noqa: E402

PUBLISHED = {"mAP": 70.5, "NDS": 73.3}   # UniTR README, nuScenes val, unitr+lss.yaml


def main(argv=None):
    acceptance.PUBLISHED = PUBLISHED   # acceptance.judge falls back to this module value
    return acceptance.main(argv)


if __name__ == "__main__":
    sys.exit(main())
