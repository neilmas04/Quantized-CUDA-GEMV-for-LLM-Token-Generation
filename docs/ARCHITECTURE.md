# Runtime architecture

CMake builds a Release CLI (qgemv.exe) and a Windows library (qgemv_native.dll) targeting native SM 89. Both compile the same INT8 kernel and row quantizer.

## GEMV

Problem owns row-major FP32 weights and activations. Validation checks dimensions and storage. The serial and static OpenMP row loops write independent outputs. A separate CPU path accumulates in double precision. DeviceProblem and DeviceBuffer own GPU storage. CUDA events time resident work. The CPU clock captures transfers and synchronizing output copies.

Basic CUDA assigns one row to a thread. The optimized kernel assigns one row to a block so adjacent lanes load adjacent columns. Threads with no input contribute zero. Every lane participates in the shared-memory tree barriers and only lane zero writes the sum.

INT8 stores one signed byte per weight and one FP32 scale per row. Zero rows use zero scale and codes. The kernel reconstructs individual weights in registers and reduces FP32 partials. CPU verification separates reconstruction error from CUDA error.

## Inference

Python loads the pinned local checkpoint. The original embedding and output share FP32 storage. QuantizedLinear retains this weight, packs once on the host and holds codes and scales on device 0. Prompt prefill uses the original projection. Subsequent batch-one steps use the attention cache and the custom projection. ctypes passes contiguous tensor addresses and the active CUDA stream to the DLL. Python keeps storage alive and synchronizes at measurement boundaries. The DLL counts successful submissions. Tests check the count and synchronized outputs.

## Evidence

The benchmark driver writes timestamps, hashes, configuration and individual samples. Python validates and summarizes them. The graph script reads the designated S08 and S11 runs. Phase 9 repeats the suite under a separate run ID. Demo outputs come from live runs with their own per-invocation records.
