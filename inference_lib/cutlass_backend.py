"""Explicit JIT loader for standalone CUTLASS benchmark baselines.

Importing this module does not import Torch, compile, or initialize CUDA. Call
``load_cutlass_backend()`` before warmup/capture. The default extension exports
``tile_names()`` and ``matmul(x, weight, tile_id)``. Weight is dense FP16 [O,K],
not MatGPTQ packed storage. With ``precision="w4a4"``, ``matmul(packed_x,
packed_weight)`` takes packed signed INT4 operands and returns raw INT32 sums;
it does not dequantize and is not a W4A16/weight-only backend.
With ``precision="w4a16"``, a project-owned fused reference decodes/scales INT4
weight tiles inside the kernel and uses CUTLASS FP16 warp MMA, not a pre-expanded
global FP16 weight matrix or an upstream tuned device::Gemm specialization.
"""

from functools import lru_cache
import os
from pathlib import Path
import subprocess
import sys


_PREFIX = Path("/mnt/raid/tzj/anaconda3/envs/matgptq")
_CUDA_HOME = Path("/usr/local/cuda-12.8")
_CACHE_ROOT = Path("/mnt/raid/tzj/.cache/matgptq")
_CUTLASS_COMMIT = "6316b6f8672071ea69a1161a0d73722372e1eb57"


def pack_int4(logical):
    """Pack signed int8 [rows,K] into uint8 [rows,K/2], even nibble first."""
    import torch
    if not isinstance(logical, torch.Tensor) or logical.dtype != torch.int8:
        raise TypeError("pack_int4 requires a torch.int8 tensor")
    if logical.ndim != 2 or min(logical.shape) <= 0 or logical.shape[1] % 2:
        raise ValueError("pack_int4 requires a nonempty 2D tensor with even K")
    if bool(((logical < -8) | (logical > 7)).any()):
        raise ValueError("INT4 values must lie in [-8, 7]")
    nibbles = logical.to(torch.int16) & 15
    return (nibbles[:, 0::2] | (nibbles[:, 1::2] << 4)).to(torch.uint8).contiguous()


@lru_cache(maxsize=6)
def load_cutlass_backend(verbose: bool = False, *, precision: str = "fp16"):
    """Build/load only with the prescribed matgptq interpreter and CUDA 12.8.

    Set CUDA_VISIBLE_DEVICES to the selected GPU UUID before calling.
    TORCH_CUDA_ARCH_LIST may explicitly select the build target; otherwise
    PyTorch derives it from the visible device. Build/temp files stay on RAID.
    """
    if precision not in ("fp16", "w4a4", "w4a16"):
        raise ValueError(f"precision must be 'fp16', 'w4a4', or 'w4a16', got {precision!r}")
    if not (_PREFIX / "bin/python").is_file():
        raise RuntimeError(f"Required Conda environment is missing: {_PREFIX}")
    if Path(sys.prefix).resolve() != _PREFIX.resolve():
        raise RuntimeError(f"Use {_PREFIX}/bin/python; current prefix is {sys.prefix}")
    if not Path(sys.executable).resolve().is_relative_to(_PREFIX.resolve()):
        raise RuntimeError(f"Interpreter is outside the required environment: {sys.executable}")
    cuda_home = os.environ.get("CUDA_HOME")
    if not cuda_home or Path(cuda_home).resolve() != _CUDA_HOME.resolve():
        raise RuntimeError(f"Set CUDA_HOME={_CUDA_HOME}; no alternate toolkit is permitted")
    if not (_CUDA_HOME / "bin/nvcc").is_file():
        raise RuntimeError(f"CUDA 12.8 nvcc is missing under {_CUDA_HOME}")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not visible.startswith("GPU-") or "," in visible:
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES to exactly the selected physical GPU UUID")

    root = Path(__file__).resolve().parents[1]
    cutlass = root / "3rdparty/cutlass"
    if not (cutlass / ".git").exists() or not (cutlass / "include/cutlass/gemm/device/gemm.h").is_file():
        raise RuntimeError("The pinned 3rdparty/cutlass submodule is missing; initialize it explicitly")
    revision = subprocess.check_output(
        ["git", "-C", str(cutlass), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != _CUTLASS_COMMIT:
        raise RuntimeError(f"Expected CUTLASS {_CUTLASS_COMMIT}, found {revision}")

    import torch
    from torch.utils import cpp_extension

    if torch.version.cuda != "12.8":
        raise RuntimeError(f"Expected PyTorch built for CUDA 12.8, found {torch.version.cuda}")
    if not cpp_extension.CUDA_HOME or Path(cpp_extension.CUDA_HOME).resolve() != _CUDA_HOME.resolve():
        raise RuntimeError("PyTorch's extension loader selected a different CUDA toolkit")

    tmpdir = Path(os.environ.get("TMPDIR", str(_CACHE_ROOT / "tmp"))).resolve()
    if not tmpdir.is_relative_to(Path("/mnt/raid/tzj").resolve()):
        raise RuntimeError("TMPDIR must be under /mnt/raid/tzj")
    tmpdir.mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = str(tmpdir)
    build_dir = _CACHE_ROOT / "torch_extensions" / f"cutlass_{precision}_6316b6f8"
    build_dir.mkdir(parents=True, exist_ok=True)
    return cpp_extension.load(
        name=f"matgptq_cutlass_{precision}_6316b6f8",
        sources=[str(root / f"inference_lib/csrc/cutlass_{precision}.cu")],
        extra_include_paths=[str(cutlass / "include")],
        extra_cflags=["-O3", "-std=c++17"],
        extra_cuda_cflags=["-O3", "-std=c++17", "--expt-relaxed-constexpr"],
        build_directory=str(build_dir),
        with_cuda=True,
        verbose=verbose,
    )
