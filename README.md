# Quantized CUDA GEMV for LLM Token Generation

**QGEMV** · KLE Technological University · Computer Science and Engineering (Artificial Intelligence)

Semester V · Parallel and GPU Computing · 26ECAC304

How much does shrinking a weight matrix help when a language model generates one token at a time? QGEMV implements five versions of $y = Wx$ in C++17 and CUDA, measures their cost, and uses the same custom INT8 CUDA kernel inside a pretrained **SmolLM2-135M** decoder.

On an RTX 4500 Ada, the resident INT8 kernel was **5.60× faster** than optimized FP32 at 4096 × 4096 in the main benchmark. The single-layer integration did **not** improve whole-model throughput. Median decode speed went from 27.039 to 26.752 tokens/s. The experiments below show where the two measurements differ.

[Run the project](#run-the-project) · [Benchmark results](#benchmark-results) · [LLM integration](#llm-integration) · [Screenshots](#screenshot-gallery) · [Verification](docs/FINAL_VERIFICATION.md)

![Classroom demonstration with CPU and GPU medians, storage, output text and 19 native CUDA launches](evidence/screenshots/S14_final_demonstration.png)

*Full offline demonstration. This capture shows the saved [live output](evidence/logs/S14_final_demonstration.txt). Timings vary between runs.*

## How the kernels work

For an $M \times N$ row-major weight matrix and an activation vector of length $N$, each output is a dot product of one row with the activation vector.

| Implementation | Work assignment | Source |
|---|---|---|
| Sequential FP32 | One CPU thread processes rows in order | [Serial loop](src/cpu/gemv_sequential.cpp) |
| OpenMP FP32 | Static scheduling distributes rows among CPU threads | [Parallel loop](src/cpu/gemv_openmp.cpp) |
| Basic CUDA FP32 | One thread computes an entire row | [Basic kernel](src/cuda/gemv_basic.cu) |
| Optimized CUDA FP32 | One block per row, adjacent columns per warp, shared-memory reduction | [Optimized kernel](src/cuda/gemv_optimized.cu) |
| Fused CUDA INT8 | Read signed bytes, reconstruct individual weights in registers and accumulate in FP32 | [INT8 kernel](src/cuda/gemv_int8.cu) |

The [quantizer](src/quantization/quantize_int8.cpp) computes each row's maximum absolute value divided by 127. It rounds each scaled weight to the nearest integer and clamps to the range −127 through 127. All-zero rows receive zero codes and scale. Nonfinite weights are rejected.

The GPU holds **MN + 4M bytes** of INT8 codes and FP32 scales, compared with **4MN bytes** of FP32 weights. No dense dequantized weight matrix is built on the GPU. Threads with no columns contribute zero and reach every barrier in the [shared reduction](include/reduction.cuh).

## Run the project

### Tested environment

| Component | Recorded configuration |
|---|---|
| Host | Windows x64, Intel Core i9-14900KF |
| Device | NVIDIA RTX 4500 Ada Generation, 60 SMs, compute capability 8.9 |
| Build | CUDA Toolkit 13.4, MSVC 19.51, CMake 4.4, Ninja, OpenMP |
| Inference | Python 3.11.9, PyTorch 2.14.1+cu126, Transformers 5.27.0 |

The scripts target Windows, GPU 0 and native SM 89. The build script initializes Visual Studio 18 Build Tools if needed. Adapt its path and architecture for another workstation. See the [environment record](docs/ENVIRONMENT.md) for exact versions and [dependency list](python/requirements.txt) for the packages used.

### 1. Clone and run the native kernels

From PowerShell with Git, CMake, Ninja, CUDA and the MSVC x64 build tools installed, run the following commands.

```powershell
git clone https://github.com/neilmas04/Quantized-CUDA-GEMV-for-LLM-Token-Generation.git
cd Quantized-CUDA-GEMV-for-LLM-Token-Generation
.\scripts\build.ps1 -Fresh
.\build\release\qgemv.exe --device-info
.\build\release\qgemv.exe --vector-add
.\build\release\qgemv.exe --cpu-compare
.\build\release\qgemv.exe --basic
.\build\release\qgemv.exe --optimized
.\build\release\qgemv.exe --int8-check
.\build\release\qgemv.exe --int8-compare
```

The native experiments work without a checkpoint. The build creates `qgemv.exe` and `qgemv_native.dll` in `build/release/`.

### 2. Prepare the model and Python environment

The tested workstation already had CUDA-enabled PyTorch and the packages in [requirements.txt](python/requirements.txt). To reuse those packages, create a local environment with system packages enabled.

```powershell
py -3.11 -m venv --system-site-packages .venv
.\.venv\Scripts\python.exe -c "import torch, transformers; print(torch.__version__, torch.cuda.get_device_name(0), transformers.__version__)"
```

For a clean Python environment, create the venv without `--system-site-packages`. Install the matching CUDA-enabled PyTorch wheel from the [PyTorch distribution site](https://pytorch.org/get-started/locally/) first, then run `.\.venv\Scripts\python.exe -m pip install -r python/requirements.txt`. The version pins document the tested installation. A CPU-only PyTorch build cannot run this integration.

The first command below downloads approximately 272 MB from [HuggingFaceTB/SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) or verifies an existing copy. The model is distributed under Apache 2.0. The downloader checks the [pinned revision and file digests](docs/model_revision.json). Model weights stay outside Git. Reconfigure after download so CMake registers all Python and model tests.

```powershell
.\.venv\Scripts\python.exe python/download_model.py
.\scripts\build.ps1
.\scripts\test.ps1
.\scripts\demo.ps1 -Fast
```

Use `.\scripts\demo.ps1` for the full 20-token demonstration. Fast mode requests 12 tokens. Both run the five implementations live and generate text offline. Each run saves its own evidence under `evidence/logs/demo_*/`.

## Benchmark results

The [main run](results/processed/20261213_135238_459/summary.csv) includes **11 shapes, 121 configurations and 7,821 timed samples**. The table reports medians for 4096 × 4096, with 16 OpenMP threads, 256 threads per basic CUDA block and 128 per optimized or INT8 block.

| Implementation | CPU wall time or resident GPU kernel (ms) | GPU with copies (ms) | Logical weights (MiB) |
|---|---:|---:|---:|
| Sequential FP32 | 12.00060 | — | 64.000 |
| OpenMP FP32 | 1.19650 | — | 64.000 |
| Basic CUDA | 0.45040 | 9.06350 | 64.000 |
| Optimized CUDA | 0.17178 | 9.01650 | 64.000 |
| Fused INT8 | 0.03069 | 1.05320 | 16.016 |

CUDA events time resident kernels after 20 warm-ups, with 101 measured launches. CPU and transfer-inclusive measurements use a steady clock, three warm-ups and 21 trials. The transfer-inclusive path uploads weights, scales if present and the input, runs the kernel, then downloads the output. Allocation and quantization are separate.

![Resident FP32 and INT8 latency and speedup across all eleven shapes](results/figures/06_quantized_latency.png)

The INT8 kernel was slower at 2048 × 2048, 1025 × 4097 and 1536 × 576. The 4096-square INT8 weights fit within the reported 48 MiB L2 capacity, which may favor repeated reuse. Cache hit rates were unavailable. The [fresh-build rerun](results/processed/20261213_143040_423/summary.csv) measured 4.65× on that shape. Both runs are preserved.

### Accuracy and profiling

The [CPU reference](src/cpu/reference.cpp) accumulates in FP64. Comparing the original and reconstructed references isolates quantization error. Comparing GPU output against the reconstructed reference checks the implementation. At 4096 square, fused INT8 had **0.391% relative L2 error** against the original reference and **9.942 × 10⁻⁶ maximum absolute error** against the reconstructed one.

[Nsight Systems](results/profiling/20261213_140615_552/summary.txt) recorded 63 launches, including warm-ups. Nsight Compute reported `ERR_NVGPUCTRPERM`. Effective bandwidth in the CSV is an estimate from logical byte counts. No measured DRAM throughput, achieved occupancy or cache hit rate is claimed.

## LLM integration

The [Python layer](python/quantized_linear.py) wraps the output projection. Prompt prefill uses the original FP32 weight and produces the first token. Each subsequent greedy step uses cached attention state. The [native binding](bindings/qgemv.cu) launches the same INT8 kernel on PyTorch's active CUDA stream. A native counter verifies one launch per cached step.

```powershell
.\.venv\Scripts\python.exe python/generate.py --mode baseline --prompt "Once upon a time, in a small village" --max-new-tokens 20
.\.venv\Scripts\python.exe python/generate.py --mode int8 --prompt "Once upon a time, in a small village" --max-new-tokens 20
.\.venv\Scripts\python.exe python/benchmark_llm.py
```

| SmolLM2-135M, batch size one | FP32 baseline | INT8 output projection |
|---|---:|---:|
| Custom calls per 20 new tokens | 0 | 19 |
| Median time to first token | 38.468 ms | 39.192 ms |
| Median cached decode latency | 36.986 ms/token | 37.381 ms/token |
| Median decode throughput | 27.039 tokens/s | 26.752 tokens/s |
| Unique model storage | 513.134 MiB | 540.322 MiB |

The [inference benchmark](results/processed/llm_perf_20261213_142057_741106/summary.csv) used ten timed runs and four warm-ups per mode with a single prompt. The original 108 MiB FP32 weight remains tied to the embedding. Codes and scales therefore **add 27.188 MiB** to model storage. Identical tokens on this prompt do not establish equal model quality. The checkpoint can generate inaccurate text.

![Repeated baseline and INT8 inference throughput](results/figures/09_llm_throughput.png)

## Tests and experiments

The clean Release build passed [14 CTest tests](evidence/logs/S13_final_test_results.txt), including offline baseline and INT8 generation. The full test script checks that all tests are registered. Compute Sanitizer covered memory, leaks, initialization, synchronization and races across 12 checks including targeted retries. See [verification notes](docs/FINAL_VERIFICATION.md) for the run history.

```powershell
.\scripts\benchmark.ps1
.\scripts\profile.ps1
.\scripts\sanitize.ps1
.\.venv\Scripts\python.exe python/plot_results.py
```

The benchmark script writes a new run to `results/raw/` and `results/processed/`. The plotting script defaults to the published S08 and S11 measurements. Supply `--gemv RUN_ID --llm LLM_RUN_ID` to redraw the nine figures using other compatible exports. Profiling requires NVIDIA Nsight tools. Sanitizer checks require Compute Sanitizer.

## Screenshot gallery

Expand an entry to inspect the original Windows screenshot. Each checkpoint captures a separate execution. [S12 contains the nine original graphs](results/figures/overview.png), and [S14 shows the full demo](evidence/screenshots/S14_final_demonstration.png). The [evidence inventory](docs/EVIDENCE_LOG.md) connects each checkpoint to its log.

<details>
<summary>S01 · GPU and CUDA runtime</summary>

![GPU and CUDA runtime](ss/S01_cuda_environment.png)

</details>

<details>
<summary>S02 · CUDA vector addition</summary>

![CUDA vector addition](ss/S02_cuda_vector_addition.png)

</details>

<details>
<summary>S03 · CPU and OpenMP</summary>

![CPU and OpenMP](ss/S03_cpu_openmp_comparison.png)

</details>

<details>
<summary>S04 · Basic CUDA GEMV</summary>

![Basic CUDA GEMV](ss/S04_basic_cuda_gemv.png)

</details>

<details>
<summary>S05 · Shared-memory reduction</summary>

![Shared-memory reduction](ss/S05_cuda_optimization.png)

</details>

<details>
<summary>S06 · INT8 reconstruction</summary>

![INT8 reconstruction](ss/S06_quantization_correctness.png)

</details>

<details>
<summary>S07 · Weight storage and latency</summary>

![Weight storage and latency](ss/S07_quantized_cuda_comparison.png)

</details>

<details>
<summary>S08 · Complete benchmark</summary>

![Complete benchmark](ss/S08_complete_benchmark.png)

</details>

<details>
<summary>S09 · Nsight Systems profile</summary>

![Nsight Systems profile](ss/S09_gpu_profiling.png)

</details>

<details>
<summary>S10 · Greedy token generation</summary>

![Greedy token generation](ss/S10_llm_token_generation.png)

</details>

<details>
<summary>S11 · Repeated inference comparison</summary>

![Repeated inference comparison](ss/S11_llm_performance.png)

</details>

<details>
<summary>S13 · Final CTest summary</summary>

![Final CTest summary](ss/S13_final_test_results.png)

</details>

## Repository guide

| Path | Contents |
|---|---|
| [src](src) and [include](include) | CPU and CUDA kernels, quantization, benchmarking and shared helpers |
| [tests](tests) | Numerical tests, edge cases and CPU reconstruction checks |
| [bindings](bindings) and [python](python) | CUDA DLL interface, tensor tests, offline generation and analysis |
| [scripts](scripts) | Build, test, benchmark, profile, sanitize and demonstrate |
| [results](results) | Raw observations, processed CSVs, profiler exports and plots |
| [ss](ss) and [evidence](evidence) | Terminal screenshots, execution logs and final demonstration captures |
| [docs](docs) | [Architecture](docs/ARCHITECTURE.md), [code guide](docs/CODE_GUIDE.md), [measurement protocol](docs/BENCHMARK_PROTOCOL.md) and [course mapping](docs/COURSE_MAPPING.md) |

See the [experimental summary](results/processed/RESULTS_SUMMARY.md) for the figure guide and limitations. The implemented weight formats are FP32 and signed INT8.

