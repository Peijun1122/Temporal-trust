#!/usr/bin/env bash
# Step 3 (GPUs): BEVFusion on the nuScenes validation set with stale camera and LiDAR inputs. Needs the environment of
# hosts/bevfusion/setup_env.sh, the mmdetection3d v1.4.0 clone at $MM3D, nuScenes at $DATA, and at $W the two released
# BEVFusion checkpoints and the Swin-T image backbone (file names below). Probe shards go to $P11_ROOT/bevfusion/c1/.
set -euo pipefail
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
R="${P11_ROOT:-/root/autodl-tmp/paper11}"
PY="${BEV_PYTHON:-$R/envs/bevfusion/bin/python}"
MM3D="${MM3D:-$R/third_party/mmdetection3d}"
DATA="${DATA:-$R/data/nuscenes}"
W="${W:-$R/weights/bevfusion}"
GPU_A="${GPU_A:-0}"
GPU_B="${GPU_B:-1}"
H="$CODE/hosts/bevfusion"
CFG_CAM=projects/BEVFusion/configs/bevfusion_lidar-cam_voxel0075_second_secfpn_8xb4-cyclic-20e_nus-3d.py
CFG_LID=projects/BEVFusion/configs/bevfusion_lidar_voxel0075_second_secfpn_8xb4-cyclic-20e_nus-3d.py
CK_CAM=$W/bevfusion_lidar-cam_voxel0075_second_secfpn_8xb4-cyclic-20e_nus-3d-5239b1af
CK_LID=$W/bevfusion_lidar_voxel0075_second_secfpn_8xb4-cyclic-20e_nus-3d-2628f933
SWIN=$W/swint-nuimages-pretrained.pth
VAR=$R/bevfusion/variants_val.pkl
OUT=$R/bevfusion/c1
ACC=$R/bevfusion/acceptance
mm() { (cd "$MM3D" && PYTHONPATH="$MM3D" PYTHONNOUSERSITE=1 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 "$PY" "$@"); }

# validation infos of mmdetection3d (6,019 keyframes)
mm "$H/nusc_val_infos.py" --data "$DATA" --mmdet3d "$MM3D"
# sparse-convolution kernels of both checkpoints in the layout of mmcv (<checkpoint>.mmcv_sparse.pth)
mm "$H/fix_spconv_ckpt.py" --config "$CFG_CAM" --ckpt "$CK_CAM.pth" --mmdet3d "$MM3D"
mm "$H/fix_spconv_ckpt.py" --config "$CFG_LID" --ckpt "$CK_LID.pth" --mmdet3d "$MM3D"
# accuracy of both models against the published values (skip with ACCEPT=0)
if [ "${ACCEPT:-1}" = 1 ]; then
  bash "$H/run_test.sh" lidar_cam "$CFG_CAM" "$CK_CAM.mmcv_sparse.pth" "$GPU_A" "$ACC/lidar_cam" &
  bash "$H/run_test.sh" lidar "$CFG_LID" "$CK_LID.mmcv_sparse.pth" "$GPU_B" "$ACC/lidar"
  wait
  "$PY" "$H/acceptance.py" --out "$ACC/acceptance.json" lidar_cam="$ACC/lidar_cam/test.log" lidar="$ACC/lidar/test.log"
fi
# stale-input variants of every validation keyframe (CPU)
mm "$H/make_variants.py" --data "$DATA" --mmdet3d "$MM3D" --out "$VAR"
# probes of both models, half of the scenes on each GPU
probe() {  # model config checkpoint arms part gpu
  (cd "$MM3D" && CUDA_VISIBLE_DEVICES="$6" PYTHONPATH="$MM3D" PYTHONNOUSERSITE=1 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
     "$PY" "$H/probe_bevfusion.py" --config "$2" --ckpt "$3" --variants "$VAR" --out "$OUT/$1" --arms "$4" \
     --part "$5" --swin "$SWIN" --mmdet3d "$MM3D")
}
ARMS_CAM=sync,cam1,cam2,cam3,lidar2,lidar5,both3_5
probe fusion "$CFG_CAM" "$CK_CAM.mmcv_sparse.pth" "$ARMS_CAM" 0/2 "$GPU_A" &
probe fusion "$CFG_CAM" "$CK_CAM.mmcv_sparse.pth" "$ARMS_CAM" 1/2 "$GPU_B"
wait
probe lidar "$CFG_LID" "$CK_LID.mmcv_sparse.pth" sync,lidar2,lidar5 0/2 "$GPU_A" &
probe lidar "$CFG_LID" "$CK_LID.mmcv_sparse.pth" sync,lidar2,lidar5 1/2 "$GPU_B"
wait
echo "scene shards: $(ls "$OUT"/fusion/*.npz | wc -l) fusion, $(ls "$OUT"/lidar/*.npz | wc -l) LiDAR-only (150 each)"
