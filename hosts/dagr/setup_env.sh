#!/usr/bin/env bash
# Paper 11's DAGr environment at $P11_ROOT/envs/dagr: a conda prefix environment with Python 3.10, torch 2.8.0 for
# CUDA 12.8, the four PyG extensions and torch_geometric 2.6.1, and DAGr, YOLOX and dsec-det installed in editable mode
# from HTTPS clones at the commits DAGr pins (below $P11_ROOT/ext). DAGr's two CUDA extensions (asy_tools,
# ev_graph_cuda) are compiled with a CUDA 12.8 nvcc. The released checkpoint dagr_s_50.pth goes to
# $P11_ROOT/weights/dagr/. Nothing is installed into the base environment (/root/miniconda3): conda's package
# cache and pip's cache live below P11_ROOT too; conda only adds the new prefix to ~/.conda/environments.txt.
# Every path is checked by p11.guard first. None of this has run on the server yet.
#
#   mkdir -p /root/autodl-tmp/paper11/logs
#   bash /root/autodl-tmp/paper11/code/hosts/dagr/setup_env.sh 2>&1 | tee /root/autodl-tmp/paper11/logs/dagr_setup.log
#
# A finished environment carries the marker P11_DAGR_ENV (pins, commits, versions, nvcc, GPU names, checkpoint size
# and SHA-256). An environment built from other pins is never changed: the script stops. A run that stopped half way
# (marker .p11_dagr_building) is completed by running the script again.
#
# Variables [defaults]: P11_ROOT [/root/autodl-tmp/paper11]  ENV_DIR [$P11_ROOT/envs/dagr]  EXT [$P11_ROOT/ext]
#   GIT_BASE [https://github.com]  TORCH_FIND [https://mirrors.aliyun.com/pytorch-wheels/cu128/]
#   PYG_FIND [https://data.pyg.org/whl/torch-2.8.0+cu128.html]  CKPT_URL [DAGr's download link]
#   CUDA_HOME [a CUDA 12.8 toolkit: $CUDA_HOME, /usr/local/cuda-12.8 or /usr/local/cuda when its nvcc is 12.8; else
#   the toolkit packages of CUDA_CHANNEL (nvidia/label/cuda-12.8.1) are installed into ENV_DIR]
#   TORCH_CUDA_ARCH_LIST [8.0;9.0;12.0: A800 and A100, H20 and H800, RTX PRO 6000 and 5090]  MAX_JOBS [8]
#   BASE_PY [/root/miniconda3/bin/python: only reads p11.guard, installs nothing]
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
P11_CODE="$(cd "$HERE/../.." && pwd)"
export P11_ROOT="$(realpath -m -- "${P11_ROOT:-/root/autodl-tmp/paper11}")"
ENV_DIR="$(realpath -m -- "${ENV_DIR:-$P11_ROOT/envs/dagr}")"
EXT="$(realpath -m -- "${EXT:-$P11_ROOT/ext}")"
WEIGHTS="$P11_ROOT/weights/dagr"
CKPT="$WEIGHTS/dagr_s_50.pth"
CKPT_URL="${CKPT_URL:-https://download.ifi.uzh.ch/rpg/dagr/data/dagr_s_50.pth}"
GIT_BASE="${GIT_BASE:-https://github.com}"
TORCH_FIND="${TORCH_FIND:-https://mirrors.aliyun.com/pytorch-wheels/cu128/}"
PYG_FIND="${PYG_FIND:-https://data.pyg.org/whl/torch-2.8.0+cu128.html}"
CUDA_CHANNEL="${CUDA_CHANNEL:-nvidia/label/cuda-12.8.1}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.0;9.0;12.0}"
export MAX_JOBS="${MAX_JOBS:-8}"
BASE_PY="${BASE_PY:-/root/miniconda3/bin/python}"
unset P11_LOCAL_TEST   # with it set, p11.guard would not check where it writes

DAGR_COMMIT=0b1d3170bb47827d02036fb1e05a19f9d7dd3241
DSEC_DET_COMMIT=81e381dc0fc1b1a540a604a970a37de038abb83b
YOLOX_COMMIT=618fd8c08b2bc5fac9ffbb19a3b7e039ea0d5b9a
PYVER=3.10
TORCH_PKGS="torch==2.8.0 torchvision==0.23.0"
PYG_PKGS="torch_scatter==2.1.2 torch_cluster==1.6.3 torch_sparse==0.6.18 torch_spline_conv==1.2.2"
PYG_LIB="torch_geometric==2.6.1"
# DAGr's install_env.sh list (opencv headless), numpy below 2 for the compiled extensions, YOLOX's runtime imports
OTHER="numpy==1.26.4 h5py==3.11.0 hdf5plugin==4.4.0 numba==0.60.0 opencv-python-headless==4.10.0.84 PyYAML
  scipy matplotlib pandas plotly scikit-video ruamel.yaml wandb pycocotools tqdm loguru thop tabulate psutil ninja"
CUDA_PKGS="cuda-nvcc cuda-cudart-dev cuda-cccl libcublas-dev libcusparse-dev libcusolver-dev libcurand-dev"
SPEC="python=$PYVER $TORCH_PKGS $PYG_PKGS $PYG_LIB numpy==1.26.4 dagr=$DAGR_COMMIT dsec-det=$DSEC_DET_COMMIT yolox=$YOLOX_COMMIT"
SPEC_SHA="$(printf '%s' "$SPEC" | sha256sum | cut -c1-16)"
MARK="$ENV_DIR/P11_DAGR_ENV"
BUILDING="$ENV_DIR/.p11_dagr_building"

say() { echo "== $(date '+%F %T') $*"; }
die() { echo "[!] $*"; exit 1; }

[ -x "$BASE_PY" ] || die "no base python at $BASE_PY (BASE_PY); it only reads p11.guard"
command -v git > /dev/null || die "git not found"
command -v curl > /dev/null || die "curl not found"
"$BASE_PY" -I -B -c 'import sys
sys.path.insert(0, sys.argv[1])
from p11 import guard
for p in sys.argv[2:]:
    guard.check_write(p, allow_existing=True)' "$P11_CODE" "$ENV_DIR" "$EXT" "$WEIGHTS" "$P11_ROOT/envs/.conda_pkgs" \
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
    die "$ENV_DIR exists without the marker P11_DAGR_ENV or .p11_dagr_building (not made by this script): move it away"
  fi
fi

# ------------------------------------------------------------------------------------------------ clones
clone() {  # name url commit
  local name="$1" url="$2" commit="$3" dir="$EXT/$1" part head
  if [ -d "$dir/.git" ]; then
    head="$(git -C "$dir" rev-parse HEAD 2> /dev/null)"
    [ "$head" = "$commit" ] || die "$dir is at ${head:-?}, not the pinned $commit: move it away and run again"
    say "$name at $commit"
    return 0
  fi
  [ -e "$dir" ] && die "$dir exists and is not a git clone: move it away"
  part="$dir.part.$$"
  mkdir -p "$EXT" || die "cannot create $EXT"
  if ! { git clone -q "$url" "$part" && git -C "$part" checkout -q --detach "$commit"; }; then
    rm -rf "$part"
    die "cloning $url at $commit failed (GIT_BASE sets a mirror of github.com)"
  fi
  mv "$part" "$dir" || die "cannot move $part to $dir"
  say "$name cloned at $commit"
}
clone dagr "$GIT_BASE/uzh-rpg/dagr.git" "$DAGR_COMMIT"
clone dsec-det "$GIT_BASE/uzh-rpg/dsec-det.git" "$DSEC_DET_COMMIT"
clone YOLOX "$GIT_BASE/Megvii-BaseDetection/YOLOX.git" "$YOLOX_COMMIT"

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
  say "PyG extensions ($PYG_PKGS) and $PYG_LIB"
  "$PY" -m pip install $PYG_PKGS -f "$PYG_FIND" || die "the PyG extension install failed (PYG_FIND)"
  "$PY" -m pip install "$PYG_LIB" $OTHER || die "the package install failed"

  # a CUDA 12.8 toolkit for DAGr's extensions: the system one when its nvcc is 12.8, else conda's packages in ENV_DIR
  cuda_sel=""
  for c in "${CUDA_HOME:-}" /usr/local/cuda-12.8 /usr/local/cuda; do
    [ -n "$c" ] && [ -x "$c/bin/nvcc" ] || continue
    if "$c/bin/nvcc" --version 2> /dev/null | grep -q "release 12\.8"; then cuda_sel="$c"; break; fi
  done
  if [ -z "$cuda_sel" ]; then
    say "no CUDA 12.8 nvcc on the system: installing $CUDA_PKGS from $CUDA_CHANNEL into $ENV_DIR"
    conda install -y -p "$ENV_DIR" -c "$CUDA_CHANNEL" $CUDA_PKGS || die "the CUDA toolkit install failed (CUDA_CHANNEL)"
    cuda_sel="$ENV_DIR"
    export CPATH="$ENV_DIR/targets/x86_64-linux/include:$ENV_DIR/include${CPATH:+:$CPATH}"
    export LIBRARY_PATH="$ENV_DIR/targets/x86_64-linux/lib:$ENV_DIR/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
  fi
  "$cuda_sel/bin/nvcc" --version | grep -q "release 12\.8" || die "$cuda_sel/bin/nvcc is not CUDA 12.8"
  export CUDA_HOME="$cuda_sel"
  export PATH="$cuda_sel/bin:$PATH"
  echo "$cuda_sel" > "$ENV_DIR/.p11_cuda_home"
  say "building with CUDA_HOME=$CUDA_HOME, TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST"

  "$PY" -m pip install --no-deps --no-build-isolation -e "$EXT/dsec-det" || die "pip install -e dsec-det failed"
  "$PY" -m pip install --no-deps --no-build-isolation -e "$EXT/YOLOX" || die "pip install -e YOLOX failed"
  "$PY" -m pip install --no-deps --no-build-isolation -e "$EXT/dagr" \
    || die "pip install -e dagr failed (its CUDA extensions asy_tools and ev_graph_cuda: see the compiler output above)"
fi

# ------------------------------------------------------------------------------------------------ checks
say "checks"
PYTHONPATH="$EXT/dagr/src:$EXT/dsec-det/src:$EXT/YOLOX" "$PY" - <<'PY' || die "environment check failed"
import importlib
import sys
mods = ["numpy", "torch", "torchvision", "torch_geometric", "torch_scatter", "torch_cluster", "torch_sparse",
        "torch_spline_conv", "h5py", "hdf5plugin", "numba", "cv2", "yaml", "yolox", "dsec_det.io", "dagr.utils.args",
        "dagr.data.utils", "dagr.model.networks.net", "dagr.model.networks.dagr", "dagr.model.networks.ema"]
for m in mods:
    importlib.import_module(m)
import numpy, torch, torch_geometric
print("environment ok: python", sys.version.split()[0], "| torch", torch.__version__, "| CUDA", torch.version.cuda,
      "| torch_geometric", torch_geometric.__version__, "| numpy", numpy.__version__)
print("GPU kernels of this torch:", " ".join(torch.cuda.get_arch_list()) or "(none visible)")
if torch.cuda.is_available():
    x = torch.ones(8, device="cuda")
    print("GPU 0:", torch.cuda.get_device_name(0), "| a tensor on it sums to", float(x.sum()))
PY

# ------------------------------------------------------------------------------------------------ checkpoint
mkdir -p "$WEIGHTS" || die "cannot create $WEIGHTS"
if [ ! -f "$CKPT" ]; then
  part="$CKPT.part.$$"
  ok=0
  for attempt in 1 2 3 4 5; do
    if curl -fL --retry 3 --retry-delay 10 -o "$part" "$CKPT_URL"; then ok=1; break; fi
    say "download attempt $attempt failed (DAGr issue #5 reports intermittent links); next try in 30 s"
    sleep 30
  done
  [ "$ok" = 1 ] || { rm -f "$part"; die "cannot download $CKPT_URL (CKPT_URL sets another source)"; }
  "$PY" -c 'import sys, torch
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
sys.exit(0 if isinstance(ck, dict) and "ema" in ck else 1)' "$part" \
    || { rm -f "$part"; die "the download is not a DAGr checkpoint with an ema state"; }
  ln "$part" "$CKPT" || { rm -f "$part"; die "$CKPT appeared meanwhile: it is never overwritten"; }
  rm -f "$part"
fi
ckpt_bytes="$(stat -c %s "$CKPT")"
ckpt_sha="$(sha256sum "$CKPT" | cut -d' ' -f1)"
say "checkpoint $CKPT: $ckpt_bytes bytes, sha256 $ckpt_sha"

# ------------------------------------------------------------------------------------------------ marker
if [ "$done_env" = 0 ]; then
  cuda_home="$(cat "$ENV_DIR/.p11_cuda_home" 2> /dev/null)"
  {
    echo "built=$(date '+%F %T')"
    echo "spec_sha=$SPEC_SHA"
    echo "spec=$SPEC"
    echo "dagr_commit=$(git -C "$EXT/dagr" rev-parse HEAD)"
    echo "dsec_det_commit=$(git -C "$EXT/dsec-det" rev-parse HEAD)"
    echo "yolox_commit=$(git -C "$EXT/YOLOX" rev-parse HEAD)"
    "$PY" -c 'import sys, torch, torchvision, torch_geometric, numpy
print("python=" + sys.version.split()[0]); print("torch=" + torch.__version__); print("torchvision=" + torchvision.__version__)
print("torch_cuda=" + str(torch.version.cuda)); print("torch_geometric=" + torch_geometric.__version__)
print("numpy=" + numpy.__version__)'
    "$PY" -m pip list --format=freeze 2> /dev/null | grep -iE '^(torch[-_](scatter|cluster|sparse|spline[-_]conv))==' \
      | sed 's/^/pyg_ext=/'
    echo "cuda_home=$cuda_home"
    echo "nvcc=$("$cuda_home/bin/nvcc" --version 2> /dev/null | grep -o 'release [0-9.]*' | head -1)"
    echo "arch_list=$TORCH_CUDA_ARCH_LIST"
    echo "gpus=$(nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader 2> /dev/null | paste -sd ';' -)"
    echo "ckpt=$CKPT"
    echo "ckpt_url=$CKPT_URL"
    echo "ckpt_bytes=$ckpt_bytes"
    echo "ckpt_sha256=$ckpt_sha"
  } > "$MARK.part.$$" || die "cannot write the marker"
  mv "$MARK.part.$$" "$MARK" || die "cannot move the marker into place"
  rm -f "$BUILDING"
fi
sed 's/^/   /' "$MARK"
df -h "$P11_ROOT" | sed 's/^/   /'
say "done: run_dagr.sh uses $PY"
