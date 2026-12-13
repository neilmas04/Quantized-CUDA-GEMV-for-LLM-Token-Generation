# Ordered acceptance gates
0. Configure Ninja Release, CUDA 17 and C++17, run CTest for device, vector addition and OpenMP. S01 then S02.
1. Sequential FP32 rectangular GEMV with double oracle. Check [1..9] times [1,2,3] gives [14,32,50], identity, zero, negatives, deterministic random and invalid shapes. Log latency.
2. Static OpenMP row loop, distinct writes. Verify requested and actual teams at 1,2,4,8 and supported higher counts. Compare to serial. S03.
3. One bounded CUDA thread per row. Verify output and grid, time upload, kernel, download and overall. S04.
4. One block per row with adjacent columns, shared tree reduction and uniform barriers. Test 64/128/256/512 threads, short and irregular rows. S05.
5. Reject nonfinite weights. Per row use max absolute weight / 127, handle zeros explicitly, round and clamp to [-127,127]. Verify CPU reconstruction. Fuse resident signed bytes and scales with FP32 activation and reduction. S06 then S07.
6. Run benchmark protocol. Probe ncu, nsys and compute-sanitizer. Preserve profiler results or exact restrictions. S08 then S09.
7. Verify license, availability and compatibility of SmolLM2-135M or GPT-2 Small before approved downloads. Local Python 3.11 venv. Test binding shapes, dtype, device, layout, streams and errors. Replace one linear layer first, retain bias, KV cache and explicit prefill. Quantize once. Compare identical greedy prompts and lengths, record output, TTFT, decode latency, tokens/s, layers, kernel calls and memory including retained originals. Separate load and setup. S10 then S11.
8. Generate 300 DPI Matplotlib plots from exports for CPU parallelism, CPU/GPU, CUDA optimization, scaling, storage, precision latency, error, blocks and supported decoding. Write results/processed/RESULTS_SUMMARY.md. S12.
9. Fresh build, CTest, integration, sanitizer where available, benchmark, profile and fast classroom demo scripts. Verify commands and evidence. S13 then S14.
Optional after core verification only: signed packed INT4 [-7,7], two nibbles per byte with odd padding and independent unpack and CUDA tests, FP16, cuBLAS and warp shuffle.
