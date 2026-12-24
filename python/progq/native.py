"""Builds (when stale) and binds the CUDA dequantisation kernel."""
import ctypes
import functools
import os
import pathlib
import subprocess
import torch
from .quant import stages_used

HERE = pathlib.Path(__file__).parent


def _find_cl():
    vswhere = pathlib.Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
    root = subprocess.run([str(vswhere), "-latest", "-products", "*", "-requires",
                           "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"],
                          capture_output=True, text=True, check=True).stdout.strip()
    found = sorted(pathlib.Path(root).glob("VC/Tools/MSVC/*/bin/Hostx64/x64/cl.exe"))
    if not found:
        raise RuntimeError("MSVC cl.exe not found")
    return found[-1].parent


@functools.cache
def lib():
    src, dll = HERE / "dequant.cu", HERE / "build" / "dequant.dll"
    if not dll.exists() or dll.stat().st_mtime < src.stat().st_mtime:
        dll.parent.mkdir(exist_ok=True)
        cuda = pathlib.Path(os.environ.get("CUDA_PATH", "D:/Tools/CUDA/v13.2"))
        r = subprocess.run([str(cuda / "bin/nvcc.exe"), "-ccbin", str(_find_cl()), "-O3", "-shared",
                            "-gencode", "arch=compute_120,code=sm_120", "-o", str(dll), str(src)],
                           capture_output=True, text=True, cwd=dll.parent)
        if r.returncode:
            raise RuntimeError(f"nvcc failed:\n{r.stdout}\n{r.stderr}")
    f = ctypes.CDLL(str(dll))
    f.pq_dequant.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int64] + [ctypes.c_int] * 4
    f.pq_dequant.restype = ctypes.c_int
    return f


def dequant_into(codes, scales, out, group, bits, embed):
    """codes/scales/out are contiguous CUDA tensors; out is bf16 [rows, cols]."""
    assert codes.is_cuda and scales.is_cuda and out.is_cuda and out.dtype == torch.bfloat16
    assert codes.is_contiguous() and scales.is_contiguous() and out.is_contiguous()
    assert codes.shape == out.shape
    rc = lib().pq_dequant(codes.data_ptr(), scales.data_ptr(), out.data_ptr(), codes.shape[0],
                          codes.shape[1], group, stages_used(bits, embed), int(embed))
    if rc:
        raise RuntimeError(f"CUDA error {rc} in pq_dequant")
