# Laboratory and course mapping

| Chapter | Implementation and experiment | Evidence |
|---|---|---|
| 1 Parallel computing | Compare sequential, OpenMP and CUDA medians. Contrast isolated layer speedup with the limited fraction of full-model work replaced, as in Amdahl's Law. | S03, S08, S11 |
| 2 Memory and synchronization | Explicit host/device copies, device buffer lifetime, per-thread sums, uniform block barriers and stream-aware inference. | S02, S04, S05, S13 |
| 3 Programming models and patterns | Static row scheduling and independent writes in OpenMP. Tree reduction across a CUDA block. | S03, S05 |
| 4 GPU architecture | Inspect SM 89 limits. Compare one thread and one block per row, coalesced reads, registers and dynamic shared memory. | S01, S04, S05, S09 |
| 5 AI workloads | Quantize per row and compare error against the original and reconstructed references. Run cached token generation on a pretrained decoder. | S06, S07, S10 |
| 6 Scalable AI | Evaluate size dependence, logical traffic, transfer costs, profiler traces and model throughput. | S08, S09, S11, S12 |

The matrix-vector lab uses rectangular and irregular inputs. The multithreading lab checks actual OpenMP team sizes. The CUDA lab includes vector addition, three GEMV kernels and a shared reduction. The AI lab uses a single quantized output projection. See S14 for the live sequence.
