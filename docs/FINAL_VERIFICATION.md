# Final verification | 13 December 2026

All paths are relative to the repository. Commands run from PowerShell.

| Check | Verified outcome | Evidence |
|---|---|---|
| scripts/build.ps1 -Fresh | Release, Ninja, 22 build steps, native SM 89 | [Build output](../evidence/logs/phase9_fresh_build.txt) |
| scripts/test.ps1 | 14 passed, zero failed | [CTest](../evidence/logs/S13_final_test_results.txt) |
| scripts/benchmark.ps1 | 11 shapes and 121 configurations | [CSV](../results/processed/20261213_143040_423/summary.csv) |
| scripts/profile.ps1 | 63 launches with Nsight Systems, hardware counters restricted | [Trace summary](../results/profiling/20261213_143049_682/summary.txt) |
| scripts/sanitize.ps1 | 10 checks completed on the second attempt, 2 completed separately | [Second attempt](../evidence/logs/phase9_sanitizer_retry.txt), [targeted retry](../evidence/logs/phase9_initcheck.txt) |
| scripts/demo.ps1 -Fast | Actual 4096-square benchmark, 12 new tokens | [Fast run](../evidence/logs/phase9_fast_demo.txt) |
| scripts/demo.ps1 | Actual 4096-square benchmark, 20 new tokens | [Full run](../evidence/logs/S14_final_demonstration.txt) |

## Interpretation

The fresh suite measured 4.65x median resident INT8 speedup over optimized FP32 at 4096 square. S08 measured 5.60x in a different run. Report the run ID alongside measurements. The original S08 and S11 files remain the graph sources. Read the [experimental summary](../results/processed/RESULTS_SUMMARY.md) for full-model results, slower shapes and limitations.

The standalone demo invokes the real CPU and CUDA executables and launches an offline Python generation process. A single live run is useful for verifying integration. Use repeated trials for performance claims. The optional sanitizer retry is documented in [decisions](DECISIONS.md).
