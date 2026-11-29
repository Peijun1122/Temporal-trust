"""Compiles the CUDA ops of mmdetection3d's BEVFusion project (bev_pool_ext, voxel_layer) for the GPUs named in
TORCH_CUDA_ARCH_LIST (analysis C, 2026-11-29, v11b).

projects/BEVFusion/setup.py hardcodes -gencode for sm_70, sm_75, sm_80 and sm_86 without PTX, and torch's cpp_extension
adds no arch flags of its own once user flags name an arch, so on the RTX 6000D (sm_120) the first bev_pool call failed
with "no kernel image is available for execution on the device" (v11 smoke test). This script compiles the same
sources with the same macros into the same in-place modules, with SASS for every arch of TORCH_CUDA_ARCH_LIST
(default 12.0) and PTX of the highest. Run from the mmdetection3d clone with the BEVFusion environment:

  cd <clone> && CUDA_HOME=<CUDA 12.8> <env>/bin/python <this file> build_ext --inplace --force --build-temp build_p11
"""
import os

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension


def arch_flags():
    archs = [a.replace("+PTX", "").strip() for a in os.environ.get("TORCH_CUDA_ARCH_LIST", "12.0").replace(";", " ")
             .split() if a.strip()]
    nums = [a.replace(".", "") for a in archs]
    if not nums or not all(n.isdigit() for n in nums):
        raise SystemExit("TORCH_CUDA_ARCH_LIST must list compute capabilities such as 12.0, got {!r}".format(archs))
    flags = ["-gencode=arch=compute_{0},code=sm_{0}".format(n) for n in nums]
    top = max(nums, key=int)
    return flags + ["-gencode=arch=compute_{0},code=compute_{0}".format(top)]


def ext(name, module, sources):
    return CUDAExtension(
        name="{}.{}".format(module, name),
        sources=[os.path.join(*module.split("."), p) for p in sources],
        define_macros=[("WITH_CUDA", None)],
        extra_compile_args={"cxx": [], "nvcc": ["-D__CUDA_NO_HALF_OPERATORS__", "-D__CUDA_NO_HALF_CONVERSIONS__",
                                                "-D__CUDA_NO_HALF2_OPERATORS__"] + arch_flags()})


if __name__ == "__main__":
    print("nvcc arch flags:", " ".join(arch_flags()), flush=True)
    setup(
        name="p11_bevfusion_ops",
        ext_modules=[
            ext("bev_pool_ext", "projects.BEVFusion.bevfusion.ops.bev_pool", ["src/bev_pool.cpp", "src/bev_pool_cuda.cu"]),
            ext("voxel_layer", "projects.BEVFusion.bevfusion.ops.voxel",
                ["src/voxelization.cpp", "src/scatter_points_cpu.cpp", "src/scatter_points_cuda.cu",
                 "src/voxelization_cpu.cpp", "src/voxelization_cuda.cu"]),
        ],
        cmdclass={"build_ext": BuildExtension},
        zip_safe=False,
    )
