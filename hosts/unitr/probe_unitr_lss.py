"""UniTR+LSS probe of analysis C3 (2026-12-01): hosts/unitr/probe_unitr.py with UniTR's config
tools/cfgs/nuscenes_models/unitr+lss.yaml, which adds an LSS camera-to-BEV branch (predicted depth) and a convolutional
fuser to UniTR. Backbone, LiDAR path, head, data infos, arms, seeding and shard format are those of the probe of
analysis C2, whose file stays unchanged. Same options as probe_unitr.py, with the UniTR+LSS checkpoint:
  CUDA_VISIBLE_DEVICES=0 <env>/bin/python probe_unitr_lss.py --ckpt <ckpt> --variants <variants.pkl> --out <dir>
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import probe_unitr  # noqa: E402

CONFIG = "cfgs/nuscenes_models/unitr+lss.yaml"


def main(argv=None):
    probe_unitr.CONFIG = CONFIG   # probe_unitr.main reads it for the model, the data set and the shard meta
    return probe_unitr.main(argv)


if __name__ == "__main__":
    sys.exit(main())
