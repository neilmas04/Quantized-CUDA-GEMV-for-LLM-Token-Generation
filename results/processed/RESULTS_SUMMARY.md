# QGEMV experimental summary

Release build on Intel Core i9-14900KF and NVIDIA RTX 4500 Ada Generation. The [GEMV export](20261213_135238_459/summary.csv) covers 11 shapes, 121 configurations and 7,821 timed observations. The [inference export](llm_perf_20261213_142057_741106/summary.csv) covers ten measured runs per mode on one prompt. See the [protocol](../../docs/BENCHMARK_PROTOCOL.md) for warm-ups, repetitions and error definitions.

## What changed at 4096 x 4096

| Implementation | CPU or resident GPU median (ms) | With GPU transfers (ms) |
|---|---:|---:|
| Sequential FP32 | 12.00060 | - |
| OpenMP FP32, 16 threads | 1.19650 | - |
| Basic CUDA FP32 | 0.45040 | 9.06350 |
| Optimized CUDA FP32, 128 threads | 0.17178 | 9.01650 |
| Fused CUDA INT8, 128 threads | 0.03069 | 1.05320 |

OpenMP reduced CPU time by a factor of 10.03. The shared-memory kernel was 2.62 times faster than basic CUDA with resident data. Uploading weights and inputs and downloading the result reduced that gap to less than 0.05 ms. Transfer-inclusive trials excluded quantization and allocation.

## Quantized weights

INT8 reduced logical storage from 64 to 16.016 MiB at 4096 square, including scales. The resident kernel was 5.60 times faster than optimized FP32 on that shape and 2.91 times faster at 8192 square. INT8 was slower at 2048 x 2048, 1025 x 4097 and 1536 x 576. At 256 square the medians were equal. Treat small timing differences cautiously.

At 4096 square, INT8 relative L2 error against the original reference was 0.391%. Maximum absolute implementation error against independently reconstructed weights was 0.000009942. Most of the observed difference came from the weight approximation.

Repeated weights can benefit from cache reuse. The 4096-square INT8 representation fits within the reported 48 MiB L2 capacity. Cache hits, achieved occupancy and DRAM throughput were unavailable because Nsight Compute denied counter access. Nsight Systems recorded 63 launches including warm-ups. The [trace summary](../profiling/20261213_140615_552/summary.txt) is separate from the benchmark.

## SmolLM2-135M

Only the output projection used the fused kernel, with 19 native launches per 20-token run. Median throughput was 27.039 tokens/s for FP32 and 26.752 for INT8. Individual runs varied, especially with INT8. The data do not demonstrate a full-model speedup. All measured runs produced identical token IDs on the story prompt. No general quality claim follows from that result.

The tied 108 MiB FP32 weight stayed resident for embedding and prefill. Codes and scales added 27.188 MiB. Unique model storage increased from 513.134 to 540.322 MiB. Peak PyTorch allocations increased from 530.627 to 558.814 MiB. These peaks exclude driver allocations and other processes.

## Figure selection

Use [CPU parallelism](../figures/01_cpu_parallelism.png), [transfer costs](../figures/02_cpu_gpu_latency.png) and [CUDA reduction](../figures/03_cuda_optimization.png) for Review 1. For the final report prioritize [scaling](../figures/04_matrix_scalability.png), [weight storage](../figures/05_weight_memory.png), [precision trade-offs](../figures/06_quantized_latency.png), [error](../figures/07_numerical_accuracy.png) and [model throughput](../figures/09_llm_throughput.png). Use [block tuning](../figures/08_block_size.png) for the optimization discussion. No packed INT4 results are available.
