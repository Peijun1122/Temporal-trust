#!/usr/bin/env bash
# Paper 11's UniTR environment at $P11_ROOT/envs/unitr (second camera-LiDAR detector, 2026-12-01): a conda prefix
# environment with Python 3.10, torch 2.8.0 for CUDA 12.8, torch_scatter 2.1.2, spconv 2.3 (imported by OpenPCDet, its
# kernels unused by UniTR) and UniTR (OpenPCDet) from the HTTPS clone at $UNITR, installed in editable mode with its
# seven CUDA ops (iou3d_nms, roiaware_pool3d, roipoint_pool3d, pointnet2 stack and batch, bev_pool, ingroup_inds)
# compiled for TORCH_CUDA_ARCH_LIST by a CUDA 12.8 nvcc. One edit of the clone (patch_unitr.py): pcdet/datasets
# imports the data sets other than nuScenes inside try/except, since Argo2 needs av2 and kornia, which UniTR's nuScenes
# path never uses. Nothing is installed into the base environment (/root/miniconda3); conda's package cache and pip's
# cache live below P11_ROOT; every path is checked by p11.guard first.
#
#   mkdir -p /root/autodl-tmp/paper11/logs
#   bash /root/autodl-tmp/paper11/code/hosts/unitr/setup_env.sh 2>&1 | tee /root/autodl-tmp/paper11/logs/unitr_setup.log
#
# A finished environment carries the marker P11_UNITR_ENV (pins, commit, versions, nvcc, GPU names). An environment
# built from other pins is never changed: the script stops. A run that stopped half way (marker .p11_unitr_building) is
# completed by running the script again.
#
# Variables [defaults]: P11_ROOT [/root/autodl-tmp/paper11]  ENV_DIR [$P11_ROOT/envs/unitr]
#   UNITR [$P11_ROOT/third_party/UniTR]  GIT_BASE [https://github.com]
#   TORCH_FIND [https://mirrors.aliyun.com/pytorch-wheels/cu128/]
#   PYG_FIND [https://data.pyg.org/whl/torch-2.8.0+cu128.html]
#   CUDA_HOME [a CUDA 12.8 toolkit: $CUDA_HOME, /usr/local/cuda-12.8, /usr/local/cuda, the one envs/dagr or
#   envs/bevfusion used; else the toolkit packages of CUDA_CHANNEL (nvidia/label/cuda-12.8.1) go into ENV_DIR]
#   TORCH_CUDA_ARCH_LIST [12.0: the RTX 6000D]  MAX_JOBS [16]  BASE_PY [/root/miniconda3/bin/python: reads p11.guard]
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
P11_CODE="$(cd "$HERE/../.." && pwd)"
export P11_ROOT="$(realpath -m -- "${P11_ROOT:-/root/autodl-tmp/paper11}")"
ENV_DIR="$(realpath -m -- "${ENV_DIR:-$P11_ROOT/envs/unitr}")"
UNITR="$(realpath -m -- "${UNITR:-$P11_ROOT/third_party/UniTR}")"
GIT_BASE="${GIT_BASE:-https://github.com}"
TORCH_FIND="${TORCH_FIND:-https://mirrors.aliyun.com/pytorch-wheels/cu128/}"
PYG_FIND="${PYG_FIND:-https://data.pyg.org/whl/torch-2.8.0+cu128.html}"
CUDA_CHANNEL="${CUDA_CHANNEL:-nvidia/label/cuda-12.8.1}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-12.0}"
export MAX_JOBS="${MAX_JOBS:-16}"
BASE_PY="${BASE_PY:-/root/miniconda3/bin/python}"
unset P11_LOCAL_TEST   # with it set, p11.guard would not check where it writes

UNITR_COMMIT=81c323e2c598257e0d273f0284b655cd543a1ee5
PYVER=3.10
TORCH_PKGS="torch==2.8.0 torchvision==0.23.0"
PYG_PKGS="torch_scatter==2.1.2"
SPCONV_PKGS="spconv-cu120==2.3.6"
# UniTR's requirements.txt for Python 3.10 (numpy below 1.24 keeps the numpy aliases OpenPCDet still uses, numba 0.56
# goes with it), opencv headless, and nuscenes-devkit without its opencv-python and jupyter dependencies
OTHER="numpy==1.23.5 numba==0.56.4 llvmlite==0.39.1 scipy==1.10.1 scikit-image==0.21.0 shapely==1.8.5.post1
  opencv-python-headless==4.8.1.78 pillow pyquaternion easydict PyYAML tqdm tensorboardX SharedArray==3.2.4
  cachetools descartes fire matplotlib scikit-learn pycocotools ninja"
NUSC_PKG="nuscenes-devkit==1.1.11"
CUDA_PKGS="cuda-nvcc cuda-cudart-dev cuda-cccl libcublas-dev libcusparse-dev libcusolver-dev libcurand-dev"
SPEC="python=$PYVER $TORCH_PKGS $PYG_PKGS $SPCONV_PKGS numpy==1.23.5 $NUSC_PKG unitr=$UNITR_COMMIT"
SPEC="$SPEC arch=$TORCH_CUDA_ARCH_LIST"
SPEC_SHA="$(printf '%s' "$SPEC" | sha256sum | cut -c1-16)"
MARK="$ENV_DIR/P11_UNITR_ENV"
BUILDING="$ENV_DIR/.p11_unitr_building"

say() { echo "== $(date '+%F %T') $*"; }
die() { echo "[!] $*"; exit 1; }

[ -x "$BASE_PY" ] || die "no base python at $BASE_PY (BASE_PY); it only reads p11.guard"
command -v git > /dev/null || die "git not found"
"$BASE_PY" -I -B -c 'import sys
sys.path.insert(0, sys.argv[1])
from p11 import guard
for p in sys.argv[2:]:
    guard.check_write(p, allow_existing=True)' "$P11_CODE" "$ENV_DIR" "$UNITR" "$P11_ROOT/envs/.conda_pkgs" \
    "$P11_ROOT/envs/.pip_cache" || die "p11.guard refuses a path of this script (P11_ROOT=$P11_ROOT)"
case "$ENV_DIR" in
  /root/miniconda3*|/opt/conda*|/root/anaconda3*) die "ENV_DIR=$ENV_DIR lies in a base installation" ;;
esac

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
    die "$ENV_DIR exists without the marker P11_UNITR_ENV or .p11_unitr_building (not made by this script):
    move it away"
  fi
fi

# -------------------------------------------------------------------------------------------- clone and its one edit
if [ -d "$UNITR/.git" ]; then
  head="$(git -C "$UNITR" rev-parse HEAD 2> /dev/null)"
  [ "$head" = "$UNITR_COMMIT" ] \
    || die "$UNITR is at ${head:-?}, not the pinned $UNITR_COMMIT: move it away and run again"
  say "UniTR at $UNITR_COMMIT"
else
  [ -e "$UNITR" ] && die "$UNITR exists and is not a git clone: move it away"
  part="$UNITR.part.$$"
  mkdir -p "$(dirname "$UNITR")" || die "cannot create $(dirname "$UNITR")"
  if ! { git clone -q "$GIT_BASE/Haiyang-W/UniTR.git" "$part" \
         && git -C "$part" checkout -q --detach "$UNITR_COMMIT"; }; then
    rm -rf "$part"
    die "cloning UniTR at $UNITR_COMMIT failed (GIT_BASE sets a mirror of github.com)"
  fi
  mv "$part" "$UNITR" || die "cannot move $part to $UNITR"
  say "UniTR cloned at $UNITR_COMMIT"
fi
"$BASE_PY" -I -B "$HERE/patch_unitr.py" "$UNITR/pcdet/datasets/__init__.py" || die "patch_unitr.py failed"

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
  "$PY" -m pip install $TORCH_PKGS -f "$TORCH_FIND" \
    || die "the torch install failed (TORCH_FIND sets another wheel page)"
  say "$PYG_PKGS"
  "$PY" -m pip install $PYG_PKGS -f "$PYG_FIND" || die "the torch_scatter install failed (PYG_FIND)"
  say "$SPCONV_PKGS and UniTR's requirements"
  "$PY" -m pip install $SPCONV_PKGS $OTHER || die "the package install failed"
  "$PY" -m pip install --no-deps "$NUSC_PKG" || die "the nuscenes-devkit install failed"

  # a CUDA 12.8 toolkit for the ops: the system one or that of envs/dagr or envs/bevfusion, else conda's packages
  cuda_sel=""
  for c in "${CUDA_HOME:-}" /usr/local/cuda-12.8 /usr/local/cuda \
           "$(cat "$P11_ROOT/envs/dagr/.p11_cuda_home" 2> /dev/null)" \
           "$(cat "$P11_ROOT/envs/bevfusion/.p11_cuda_home" 2> /dev/null)"; do
    [ -n "$c" ] && [ -x "$c/bin/nvcc" ] || continue
    if "$c/bin/nvcc" --version 2> /dev/null | grep -q "release 12\.8"; then cuda_sel="$c"; break; fi
  done
  if [ -z "$cuda_sel" ]; then
    say "no CUDA 12.8 nvcc found: installing $CUDA_PKGS from $CUDA_CHANNEL into $ENV_DIR"
    conda install -y -p "$ENV_DIR" -c "$CUDA_CHANNEL" $CUDA_PKGS || die "the CUDA toolkit install failed (CUDA_CHANNEL)"
    cuda_sel="$ENV_DIR"
  fi
  if [ -d "$cuda_sel/targets/x86_64-linux" ]; then   # a toolkit from conda packages keeps its headers and libs here
    export CPATH="$cuda_sel/targets/x86_64-linux/include:$cuda_sel/include${CPATH:+:$CPATH}"
    export LIBRARY_PATH="$cuda_sel/targets/x86_64-linux/lib:$cuda_sel/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
  fi
  "$cuda_sel/bin/nvcc" --version | grep -q "release 12\.8" || die "$cuda_sel/bin/nvcc is not CUDA 12.8"
  export CUDA_HOME="$cuda_sel"
  export PATH="$cuda_sel/bin:$PATH"
  echo "$cuda_sel" > "$ENV_DIR/.p11_cuda_home"
  say "building UniTR's ops with CUDA_HOME=$CUDA_HOME, TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST"
  (cd "$UNITR" && "$PY" -m pip install --no-deps --no-build-isolation -e .) \
    || die "pip install -e UniTR failed (its CUDA ops: see the compiler output above)"
fi

# ------------------------------------------------------------------------------------------------ checks
say "checks"
(cd "$UNITR/tools" && "$PY" - <<'PY') || die "environment check failed"
import importlib
import sys
mods = ["numpy", "torch", "torchvision", "torch_scatter", "spconv.pytorch", "numba", "cv2", "skimage", "shapely",
        "SharedArray", "nuscenes", "nuscenes.eval.detection.evaluate", "pcdet", "pcdet.datasets", "pcdet.models",
        "pcdet.ops.iou3d_nms.iou3d_nms_cuda", "pcdet.ops.roiaware_pool3d.roiaware_pool3d_cuda",
        "pcdet.ops.roipoint_pool3d.roipoint_pool3d_cuda", "pcdet.ops.pointnet2.pointnet2_stack.pointnet2_stack_cuda",
        "pcdet.ops.pointnet2.pointnet2_batch.pointnet2_batch_cuda", "pcdet.ops.bev_pool.bev_pool_ext",
        "pcdet.ops.ingroup_inds.ingroup_inds_cuda"]
for m in mods:
    importlib.import_module(m)
import numpy, torch, pcdet
print("environment ok: python", sys.version.split()[0], "| torch", torch.__version__, "| CUDA", torch.version.cuda,
      "| numpy", numpy.__version__, "| pcdet", pcdet.__version__)
print("GPU kernels of this torch:", " ".join(torch.cuda.get_arch_list()) or "(none visible)")
if torch.cuda.is_available():
    from pcdet.ops.iou3d_nms import iou3d_nms_utils
    from pcdet.ops.ingroup_inds.ingroup_inds_op import ingroup_inds
    boxes = torch.tensor([[0, 0, 0, 4, 2, 1.5, 0], [0.2, 0, 0, 4, 2, 1.5, 0], [10, 10, 0, 4, 2, 1.5, 0]],
                         dtype=torch.float32, device="cuda")
    keep, _ = iou3d_nms_utils.nms_gpu(boxes, torch.tensor([0.9, 0.8, 0.7], device="cuda"), thresh=0.5)
    inds = ingroup_inds(torch.tensor([0, 0, 1, 1, 1], dtype=torch.long, device="cuda"))
    print("GPU 0:", torch.cuda.get_device_name(0), "| NMS keeps", keep.tolist(), "| ingroup_inds", inds.tolist())
    got = inds.tolist()   # the index of each element inside its group; the order inside a group is not fixed
    assert sorted(keep.tolist()) == [0, 2] and sorted(got[:2]) == [0, 1] and sorted(got[2:]) == [0, 1, 2], \
        "a UniTR op gives a wrong result"
PY

# ------------------------------------------------------------------------------------------------ marker
if [ "$done_env" = 0 ]; then
  cuda_home="$(cat "$ENV_DIR/.p11_cuda_home" 2> /dev/null)"
  {
    echo "built=$(date '+%F %T')"
    echo "spec_sha=$SPEC_SHA"
    echo "spec=$SPEC"
    echo "unitr_commit=$(git -C "$UNITR" rev-parse HEAD)"
    echo "unitr_edit=pcdet/datasets/__init__.py by hosts/unitr/patch_unitr.py"
    "$PY" -c 'import sys, torch, torchvision, numpy, spconv, torch_scatter
print("python=" + sys.version.split()[0]); print("torch=" + torch.__version__)
print("torchvision=" + torchvision.__version__); print("torch_cuda=" + str(torch.version.cuda))
print("numpy=" + numpy.__version__); print("spconv=" + spconv.__version__)
print("torch_scatter=" + torch_scatter.__version__)'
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
say "done: run_eval.sh and the probe use $PY"
