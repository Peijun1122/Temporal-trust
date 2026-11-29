"""Bring a BEVFusion checkpoint to the sparse-convolution weight layout of the installed backend (analysis C,
2026-11-29).

mmdet3d builds its sparse convolutions from spconv 2 when spconv is installed and from mmcv otherwise (the BEVFusion
environment has no spconv). Checkpoints saved with spconv 2 hold the 5-D kernels as (out, kD, kH, kW, in); mmcv's
modules expect (kD, kH, kW, in, out). mmengine's checkpoint loader is not strict and skips parameters whose shape
differs, so a mismatch would leave the LiDAR encoder at its random initialisation without an error. This script
builds the model from the config, compares every parameter shape with the checkpoint and, when 5-D kernels differ by
exactly that permutation, writes <ckpt without .pth>.mmcv_sparse.pth with the kernels permuted. Any other mismatch, or
model parameters the checkpoint lacks, stop the script. With no difference it writes nothing. The last output line is
JSON: {"config", "ckpt", "use", "n_permuted", "n_unexpected", "n_absent"}; "use" is the checkpoint to test with.
Run inside the mmdetection3d clone with PYTHONPATH set to it (the configs import projects.BEVFusion.bevfusion).
"""
import argparse
import json
import os
import sys


def main():
    ap = argparse.ArgumentParser(description="BEVFusion checkpoint to the installed sparse-convolution layout")
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--mmdet3d", default="/root/autodl-tmp/paper11/third_party/mmdetection3d")
    a = ap.parse_args()
    root = os.path.realpath(a.mmdet3d)
    cfg_path, ck_path = os.path.realpath(a.config), os.path.realpath(a.ckpt)
    os.chdir(root)
    sys.path.insert(0, root)
    import torch
    from mmengine.config import Config
    from mmdet3d.registry import MODELS
    from mmdet3d.utils import register_all_modules
    register_all_modules(init_default_scope=True)
    cfg = Config.fromfile(cfg_path)
    model = MODELS.build(cfg.model)
    own = model.state_dict()
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    sd = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck
    permuted, other, unexpected = [], [], []
    for k in list(sd):
        if k not in own:
            unexpected.append(k)
            continue
        v, want = sd[k], tuple(own[k].shape)
        if tuple(v.shape) == want:
            continue
        if v.dim() == 5 and tuple(v.permute(1, 2, 3, 4, 0).shape) == want:
            sd[k] = v.permute(1, 2, 3, 4, 0).contiguous()
            permuted.append(k)
        else:
            other.append("{}: checkpoint {} vs model {}".format(k, tuple(v.shape), want))
    absent = [k for k in own if k not in sd and not k.endswith("num_batches_tracked")]
    if other or absent:
        print("[!] shape mismatches other than the spconv kernel layout: {}".format(other[:10]))
        print("[!] model parameters missing from the checkpoint: {} (first: {})".format(len(absent), absent[:10]))
        return 1
    use = ck_path
    if permuted:
        use = ck_path[:-4] + ".mmcv_sparse.pth" if ck_path.endswith(".pth") else ck_path + ".mmcv_sparse.pth"
        if not os.path.exists(use):
            part = use + ".part.{}".format(os.getpid())
            torch.save(ck, part)
            os.replace(part, use)
        print("permuted {} sparse-convolution kernels (first: {})".format(len(permuted), permuted[:3]))
    print(json.dumps(dict(config=cfg_path, ckpt=ck_path, use=use, n_permuted=len(permuted),
                          n_unexpected=len(unexpected), n_absent=len(absent))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
