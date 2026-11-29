#!/usr/bin/env bash
# Paper 11's BEVFusion environment at $P11_ROOT/envs/bevfusion (analysis C, second sensor pair; 2026-11-29): a conda
# prefix environment with Python 3.10, torch 2.7.1 for CUDA 12.8, mmengine 0.10.5, mmcv 2.1.0 compiled from source for
# the RTX 6000D (sm_120: no prebuilt mmcv wheel covers it), mmdet 3.2.0, and mmdetection3d v1.4.0 installed in editable
# mode from the clone at $MM3D, with the CUDA ops of its BEVFusion project (bev_pool, voxel_layer) compiled in place.
# No spconv: mmdet3d then uses mmcv's sparse convolution (fix_spconv_ckpt.py brings the checkpoints to that weight
# layout). Nothing is installed into the base environment (/root/miniconda3); conda's package cache and pip's
# cache live below P11_ROOT. Every path is checked by p11.guard first. Python packages that pull opencv-python (which
# needs libGL) are installed without their dependencies; opencv-python-headless stands in.
#
#   mkdir -p /root/autodl-tmp/paper11/logs
#   bash /root/autodl-tmp/paper11/code/hosts/bevfusion/setup_env.sh 2>&1 | tee /root/autodl-tmp/paper11/logs/bevfusion_setup.log
#
# A finished environment carries the marker P11_BEVFUSION_ENV (pins, versions, mmdet3d commit, nvcc, GPU names). An
# environment built from other pins is never changed: the script stops. A run that stopped half way (marker
# .p11_bevfusion_building) is completed by running the script again.
#
# Variables [defaults]: P11_ROOT [/root/autodl-tmp/paper11]  ENV_DIR [$P11_ROOT/envs/bevfusion]
#   MM3D [$P11_ROOT/third_party/mmdetection3d]  MM3D_REF [v1.4.0]  GIT_BASE [https://github.com]
#   DATA [$P11_ROOT/data/nuscenes: linked as $MM3D/data/nuscenes]
#   TORCH_FIND [https://mirrors.aliyun.com/pytorch-wheels/cu128/]
#   CUDA_HOME [a CUDA 12.8 toolkit: $CUDA_HOME, /usr/local/cuda-12.8 or /usr/local/cuda when its nvcc is 12.8; else the
#   toolkit packages of CUDA_CHANNEL (nvidia/label/cuda-12.8.1) are installed into ENV_DIR]
#   TORCH_CUDA_ARCH_LIST [12.0]  MAX_JOBS [16]  BASE_PY [/root/miniconda3/bin/python: only reads p11.guard]
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
P11_CODE="$(cd "$HERE/../.." && pwd)"
export P11_ROOT="$(realpath -m -- "${P11_ROOT:-/root/autodl-tmp/paper11}")"
ENV_DIR="$(realpath -m -- "${ENV_DIR:-$P11_ROOT/envs/bevfusion}")"
MM3D="$(realpath -m -- "${MM3D:-$P11_ROOT/third_party/mmdetection3d}")"
MM3D_REF="${MM3D_REF:-v1.4.0}"
DATA="$(realpath -m -- "${DATA:-$P11_ROOT/data/nuscenes}")"
GIT_BASE="${GIT_BASE:-https://github.com}"
TORCH_FIND="${TORCH_FIND:-https://mirrors.aliyun.com/pytorch-wheels/cu128/}"
CUDA_CHANNEL="${CUDA_CHANNEL:-nvidia/label/cuda-12.8.1}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-12.0}"
export MAX_JOBS="${MAX_JOBS:-16}"
BASE_PY="${BASE_PY:-/root/miniconda3/bin/python}"
unset P11_LOCAL_TEST   # with it set, p11.guard would not check where it writes

PYVER=3.10
TORCH_PKGS="${TORCH_PKGS:-torch==2.7.1 torchvision==0.22.1}"   # the RTX 5090 recipe with mmcv 2.1.0 used torch 2.7
BUILD_PKGS="setuptools==69.5.1 wheel ninja numpy==1.26.4"
# runtime packages of mmengine, mmcv, mmdet, mmdet3d, nuscenes-devkit and lyft_dataset_sdk (their own pins below)
DEPS="numpy==1.26.4 matplotlib==3.5.3 shapely==1.8.5.post1 opencv-python-headless==4.10.0.84 addict packaging Pillow
  pyyaml rich termcolor yapf==0.40.1 scipy six terminaltables tqdm pycocotools pyquaternion cachetools descartes fire
  scikit-learn numba==0.60.0 llvmlite==0.43.0 plyfile scikit-image==0.24.0 trimesh networkx pandas"
NODEPS="mmengine==0.10.5 mmdet==3.2.0 nuscenes-devkit==1.1.11 lyft_dataset_sdk==0.0.8"
MMCV_PKG="mmcv==2.1.0"
CUDA_PKGS="cuda-nvcc cuda-cudart-dev cuda-cccl libcublas-dev libcusparse-dev libcusolver-dev libcurand-dev"
SPEC="python=$PYVER $TORCH_PKGS $MMCV_PKG $NODEPS mmdet3d=$MM3D_REF arch=$TORCH_CUDA_ARCH_LIST"
SPEC_SHA="$(printf '%s' "$SPEC" | sha256sum | cut -c1-16)"
MARK="$ENV_DIR/P11_BEVFUSION_ENV"
BUILDING="$ENV_DIR/.p11_bevfusion_building"

say() { echo "== $(date '+%F %T') $*"; }
die() { echo "[!] $*"; exit 1; }

[ -x "$BASE_PY" ] || die "no base python at $BASE_PY (BASE_PY); it only reads p11.guard"
command -v git > /dev/null || die "git not found"
"$BASE_PY" -I -B -c 'import sys
sys.path.insert(0, sys.argv[1])
from p11 import guard
for p in sys.argv[2:]:
    guard.check_write(p, allow_existing=True)' "$P11_CODE" "$ENV_DIR" "$MM3D" "$P11_ROOT/envs/.conda_pkgs" \
    "$P11_ROOT/envs/.pip_cache" || die "p11.guard refuses a path of this script (P11_ROOT=$P11_ROOT)"
case "$ENV_DIR" in /root/miniconda3*|/opt/conda*|/root/anaconda3*) die "ENV_DIR=$ENV_DIR lies in a base installation" ;; esac

# ------------------------------------------------------------------------------------------------ existing environment
done_env=0
if [ -e "$ENV_DIR" ]; then
  if [ -f "$MARK" ]; then
    old="$(sed -n 's/^spec_sha=//p' "$MARK" | head -1)"
    [ "$old" = "$SPEC_SHA" ] || die "$ENV_DIR was built from other pins (spec $old, this script $SPEC_SHA). It is never
    changed: move it away (mv $ENV_DIR $ENV_DIR.$(date +%Y%m%d)) and run again."
    say "environment $ENV_DIR is complete (spec $SPEC_SHA): checks only"
    done_env=1
  elif [ -f "$BUILDING" ]; then
    [ "$(cat "$BUILDING")" = "$SPEC_SHA" ] || die "$ENV_DIR was started with other pins: move it away and run again"
    say "completing $ENV_DIR (spec $SPEC_SHA)"
  else
    die "$ENV_DIR exists without the marker P11_BEVFUSION_ENV or .p11_bevfusion_building (not made by this script)"
  fi
fi

# ------------------------------------------------------------------------------------------------ mmdetection3d clone
if [ -d "$MM3D/.git" ]; then
  if [ "$done_env" = 0 ]; then
    git -C "$MM3D" rev-parse -q --verify "$MM3D_REF^{commit}" > /dev/null \
      || git -C "$MM3D" fetch -q --tags origin \
      || die "$MM3D has no $MM3D_REF and fetching tags failed (source /etc/network_turbo first)"
    if [ -n "$(git -C "$MM3D" status --porcelain --untracked-files=no)" ]; then
      die "$MM3D has local changes to tracked files: move it away and run again"
    fi
    git -C "$MM3D" checkout -q --detach "$MM3D_REF" || die "cannot check out $MM3D_REF in $MM3D"
  fi
else
  [ -e "$MM3D" ] && die "$MM3D exists and is not a git clone: move it away"
  part="$MM3D.part.$$"
  mkdir -p "$(dirname "$MM3D")" || die "cannot create $(dirname "$MM3D")"
  if ! { git clone -q "$GIT_BASE/open-mmlab/mmdetection3d.git" "$part" && git -C "$part" checkout -q --detach "$MM3D_REF"; }; then
    rm -rf "$part"
    die "cloning mmdetection3d at $MM3D_REF failed (source /etc/network_turbo first, or GIT_BASE sets a mirror)"
  fi
  mv "$part" "$MM3D" || die "cannot move $part to $MM3D"
fi
MM3D_COMMIT="$(git -C "$MM3D" rev-parse HEAD)"
say "mmdetection3d at $MM3D_REF ($MM3D_COMMIT)"
mkdir -p "$MM3D/data" || die "cannot create $MM3D/data"
if [ -L "$MM3D/data/nuscenes" ]; then
  [ "$(realpath -m "$MM3D/data/nuscenes")" = "$DATA" ] || die "$MM3D/data/nuscenes links elsewhere: remove the link"
elif [ -e "$MM3D/data/nuscenes" ]; then
  die "$MM3D/data/nuscenes exists and is not a link: move it away"
else
  ln -s "$DATA" "$MM3D/data/nuscenes" || die "cannot link $MM3D/data/nuscenes to $DATA"
fi

# ------------------------------------------------------------------------------------------------ environment
for c in /root/miniconda3 /opt/conda /root/anaconda3; do
  [ -f "$c/etc/profile.d/conda.sh" ] && { source "$c/etc/profile.d/conda.sh"; break; }
done
command -v conda > /dev/null || die "conda not found"
export CONDA_PKGS_DIRS="$P11_ROOT/envs/.conda_pkgs"   # conda's default cache is the base installation
export PIP_CACHE_DIR="$P11_ROOT/envs/.pip_cache"
export PYTHONNOUSERSITE=1                             # packages of ~/.local stay out of this environment
mkdir -p "$(dirname "$ENV_DIR")" "$CONDA_PKGS_DIRS" "$PIP_CACHE_DIR" || die "cannot create the cache folders"
PY="$ENV_DIR/bin/python"

if [ "$done_env" = 0 ]; then
  if [ ! -x "$PY" ]; then
    say "creating $ENV_DIR (Python $PYVER)"
    conda create -y -p "$ENV_DIR" "python=$PYVER" pip \
      || die "conda create failed; remove the half-made $ENV_DIR before running again"
    echo "$SPEC_SHA" > "$BUILDING" || die "cannot write $BUILDING"
  fi
  "$PY" -c 'import os, sys; sys.exit(0 if os.path.realpath(sys.prefix) == os.path.realpath(sys.argv[1]) else 1)' \
      "$ENV_DIR" || die "$PY is not the interpreter of $ENV_DIR: stopped, nothing installed"

  say "torch ($TORCH_PKGS)"
  "$PY" -m pip install $TORCH_PKGS -f "$TORCH_FIND" || die "the torch install failed (TORCH_FIND sets another wheel page)"
  "$PY" -m pip install $BUILD_PKGS || die "the build tools install failed"
  say "runtime packages"
  "$PY" -m pip install $DEPS || die "the runtime package install failed"
  "$PY" -m pip install --no-deps $NODEPS || die "the install of $NODEPS failed"

  # a CUDA 12.8 toolkit for mmcv's and BEVFusion's ops: the system one when its nvcc is 12.8, else conda's packages
  cuda_sel=""
  for c in "${CUDA_HOME:-}" /usr/local/cuda-12.8 /usr/local/cuda; do
    [ -n "$c" ] && [ -x "$c/bin/nvcc" ] || continue
    if "$c/bin/nvcc" --version 2> /dev/null | grep -q "release 12\.8"; then cuda_sel="$c"; break; fi
  done
  if [ -z "$cuda_sel" ]; then
    say "no CUDA 12.8 nvcc on the system: installing $CUDA_PKGS from $CUDA_CHANNEL into $ENV_DIR"
    conda install -y -p "$ENV_DIR" -c "$CUDA_CHANNEL" $CUDA_PKGS || die "the CUDA toolkit install failed (CUDA_CHANNEL)"
    cuda_sel="$ENV_DIR"
  fi
  if [ -d "$cuda_sel/targets/x86_64-linux/include" ]; then   # conda toolkits (also another env's, via CUDA_HOME)
    export CPATH="$cuda_sel/targets/x86_64-linux/include:$cuda_sel/include${CPATH:+:$CPATH}"
    export LIBRARY_PATH="$cuda_sel/targets/x86_64-linux/lib:$cuda_sel/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
  fi
  "$cuda_sel/bin/nvcc" --version | grep -q "release 12\.8" || die "$cuda_sel/bin/nvcc is not CUDA 12.8"
  export CUDA_HOME="$cuda_sel"
  export PATH="$cuda_sel/bin:$PATH"
  echo "$cuda_sel" > "$ENV_DIR/.p11_cuda_home"
  say "building with CUDA_HOME=$CUDA_HOME, TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST, MAX_JOBS=$MAX_JOBS"

  if ! "$PY" -c 'import mmcv, mmcv.ops, sys; sys.exit(0 if mmcv.__version__ == "2.1.0" else 1)' 2> /dev/null; then
    say "compiling $MMCV_PKG from source (all ops, CUDA): tens of minutes"
    MMCV_WITH_OPS=1 FORCE_CUDA=1 "$PY" -m pip install --no-deps --no-build-isolation --no-binary mmcv "$MMCV_PKG" \
      || die "the mmcv build failed: see the compiler output above"
  fi
  say "mmdetection3d (editable, no dependencies)"
  "$PY" -m pip install --no-deps --no-build-isolation -e "$MM3D" || die "pip install -e $MM3D failed"
fi

# ------------------------------------------------------------------------------------------------ BEVFusion ops
# projects/BEVFusion/setup.py hardcodes sm_70 to sm_86 (no PTX), so the ops are compiled by build_bevfusion_ops.py for
# TORCH_CUDA_ARCH_LIST instead; the marker records the arch list they were built for (v11b, 2026-11-29)
OPS_MARK="$ENV_DIR/.p11_bevfusion_ops"
if [ "$(cat "$OPS_MARK" 2> /dev/null)" != "$TORCH_CUDA_ARCH_LIST" ]; then
  cuda_sel="$(cat "$ENV_DIR/.p11_cuda_home" 2> /dev/null)"
  [ -n "$cuda_sel" ] && [ -x "$cuda_sel/bin/nvcc" ] || die "no nvcc recorded in $ENV_DIR/.p11_cuda_home"
  export CUDA_HOME="$cuda_sel"
  export PATH="$cuda_sel/bin:$PATH"
  if [ -d "$cuda_sel/targets/x86_64-linux/include" ]; then
    export CPATH="$cuda_sel/targets/x86_64-linux/include:$cuda_sel/include${CPATH:+:$CPATH}"
    export LIBRARY_PATH="$cuda_sel/targets/x86_64-linux/lib:$cuda_sel/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
  fi
  say "compiling the BEVFusion ops (bev_pool_ext, voxel_layer) for $TORCH_CUDA_ARCH_LIST with $CUDA_HOME"
  (cd "$MM3D" && "$PY" "$HERE/build_bevfusion_ops.py" build_ext --inplace --force --build-temp build_p11) \
    || die "the BEVFusion ops build failed: see the compiler output above"
  echo "$TORCH_CUDA_ARCH_LIST" > "$OPS_MARK" || die "cannot write $OPS_MARK"
fi

# ------------------------------------------------------------------------------------------------ checks
say "checks"
(cd "$MM3D" && PYTHONPATH="$MM3D" "$PY" - <<'PY') || die "environment check failed"
import importlib
import sys
mods = ["numpy", "torch", "torchvision", "mmengine", "mmcv", "mmcv.ops", "mmdet", "mmdet3d", "mmdet3d.apis",
        "projects.BEVFusion.bevfusion", "nuscenes", "nuscenes.eval.detection.evaluate", "lyft_dataset_sdk", "cv2",
        "numba", "shapely", "pyquaternion"]
for m in mods:
    importlib.import_module(m)
import numpy, torch, mmcv, mmdet, mmdet3d, mmengine
print("environment ok: python", sys.version.split()[0], "| torch", torch.__version__, "| CUDA", torch.version.cuda,
      "| mmengine", mmengine.__version__, "| mmcv", mmcv.__version__, "| mmdet", mmdet.__version__, "| mmdet3d",
      mmdet3d.__version__, "| numpy", numpy.__version__)
from mmdet3d.models.layers.spconv import IS_SPCONV2_AVAILABLE
print("spconv 2 in use:", IS_SPCONV2_AVAILABLE, "(False: mmcv's sparse convolution)")
print("GPU kernels of this torch:", " ".join(torch.cuda.get_arch_list()) or "(none visible)")
if torch.cuda.is_available():
    from mmcv.ops import SparseConvTensor, SubMConv3d, nms
    dev = torch.device("cuda")
    boxes = torch.tensor([[0., 0., 10., 10.], [1., 1., 11., 11.], [50., 50., 60., 60.]], device=dev)
    keep = nms(boxes, torch.tensor([0.9, 0.8, 0.7], device=dev), 0.5)[1]
    feats = torch.randn(6, 4, device=dev)
    idx = torch.tensor([[0, 1, 1, 1], [0, 1, 1, 2], [0, 2, 2, 2], [0, 3, 1, 1], [0, 1, 3, 1], [0, 2, 1, 3]],
                       dtype=torch.int32, device=dev)
    x = SparseConvTensor(feats, idx, [5, 5, 5], 1)
    y = SubMConv3d(4, 8, 3, indice_key="t").to(dev)(x)
    from projects.BEVFusion.bevfusion.ops import Voxelization, bev_pool
    n = 64
    coords = torch.stack([torch.randint(0, 4, (n,)), torch.randint(0, 4, (n,)), torch.zeros(n, dtype=torch.long),
                          torch.zeros(n, dtype=torch.long)], 1).to(dev)
    bev = bev_pool(torch.randn(n, 8, device=dev), coords, 1, 1, 4, 4)
    pts = torch.rand(4000, 5, device=dev) * torch.tensor([40.0, 40.0, 6.0, 1.0, 1.0], device=dev) \
        - torch.tensor([20.0, 20.0, 3.0, 0.0, 0.0], device=dev)
    vox = Voxelization([0.075, 0.075, 0.2], [-54.0, -54.0, -5.0, 54.0, 54.0, 3.0], 10, 120000)(pts)
    torch.cuda.synchronize()
    print("GPU 0:", torch.cuda.get_device_name(0), "| nms kept", keep.numel(), "of 3 | sparse conv out",
          tuple(y.features.shape), "| bev_pool out", tuple(bev.shape), "| voxels", tuple(vox[0].shape))
PY

# ------------------------------------------------------------------------------------------------ marker
if [ "$done_env" = 0 ]; then
  cuda_home="$(cat "$ENV_DIR/.p11_cuda_home" 2> /dev/null)"
  {
    echo "built=$(date '+%F %T')"
    echo "spec_sha=$SPEC_SHA"
    echo "spec=$SPEC"
    echo "mmdet3d_ref=$MM3D_REF"
    echo "mmdet3d_commit=$MM3D_COMMIT"
    "$PY" -c 'import sys, torch, torchvision, numpy, mmcv, mmdet, mmengine
print("python=" + sys.version.split()[0]); print("torch=" + torch.__version__); print("torchvision=" + torchvision.__version__)
print("torch_cuda=" + str(torch.version.cuda)); print("mmengine=" + mmengine.__version__); print("mmcv=" + mmcv.__version__)
print("mmdet=" + mmdet.__version__); print("numpy=" + numpy.__version__)'
    echo "cuda_home=$cuda_home"
    echo "nvcc=$("$cuda_home/bin/nvcc" --version 2> /dev/null | grep -o 'release [0-9.]*' | head -1)"
    echo "arch_list=$TORCH_CUDA_ARCH_LIST"
    echo "gpus=$(nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader 2> /dev/null | paste -sd ';' -)"
  } > "$MARK.part.$$" || die "cannot write the marker"
  mv "$MARK.part.$$" "$MARK" || die "cannot move the marker into place"
  rm -f "$BUILDING"
fi
sed 's/^/   /' "$MARK"
df -h "$P11_ROOT" | sed 's/^/   /'
say "done: run_test.sh and the BEVFusion probes use $PY"
