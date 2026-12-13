"""Zero-copy CUDA calls on the active PyTorch stream, inference only."""
import ctypes as ct
import os
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
cuda = Path(os.environ["CUDA_PATH"]) / "bin" / "x64"
with os.add_dll_directory(str(cuda)):
    lib = ct.CDLL(str(ROOT / "build/release/qgemv_native.dll"))
ptr, integer = ct.c_void_p, ct.c_int
lib.qgemv_calls.argtypes = []
lib.qgemv_calls.restype = ct.c_ulonglong
lib.qgemv_pack.argtypes = [ptr, integer, integer, ptr, ptr]
lib.qgemv_run.argtypes = [ptr, ptr, ptr, ptr, integer, integer, ptr]
lib.qgemv_run.restype = lib.qgemv_pack.restype = ct.c_char_p
calls = lib.qgemv_calls


def dimensions(w):
    if w.ndim != 2 or min(w.shape) <= 0 or max(w.shape) >= 2**31:
        raise ValueError("Expected a nonempty matrix with 32-bit dimensions")
    return w.shape


def pack(weight):
    m, n = dimensions(weight)
    if weight.dtype != torch.float32:
        raise TypeError("Expected FP32 weights")
    w = weight.detach().cpu().contiguous()
    codes = torch.empty((m, n), dtype=torch.int8, device="cpu")
    scales = torch.empty(m, dtype=torch.float32, device="cpu")
    error = lib.qgemv_pack(w.data_ptr(), m, n, codes.data_ptr(), scales.data_ptr())
    if error:
        raise RuntimeError(error.decode())
    return codes.to(weight.device), scales.to(weight.device)


def gemv(codes, scales, x):
    m, n = dimensions(codes)
    if scales.shape != (m,) or x.ndim < 1 or x.shape[-1] != n or x.numel() != n:
        raise ValueError("Expected one token and one scale per row")
    if (codes.dtype, scales.dtype, x.dtype) != (torch.int8, torch.float32, torch.float32):
        raise TypeError("Expected INT8 weights and FP32 scales/input")
    if any(t.device != torch.device("cuda:0") or not t.is_contiguous()
           for t in (codes, scales, x)):
        raise ValueError("Expected contiguous CUDA device 0 tensors")
    if torch.is_grad_enabled() and (scales.requires_grad or x.requires_grad):
        raise ValueError("GEMV is inference only")
    with torch.cuda.device(0):
        stream = torch.cuda.current_stream()
        y = x.new_empty((*x.shape[:-1], m))
        for tensor in (codes, scales, x):
            tensor.record_stream(stream)
        error = lib.qgemv_run(codes.data_ptr(), scales.data_ptr(), x.data_ptr(),
                              y.data_ptr(), m, n, stream.cuda_stream)
        if error:
            raise RuntimeError(error.decode())
        return y
