# Evidence inventory
S01-S11 and the original terminal S13 are in ss/ using the stems below. S13 and S14 also have log captures in evidence/screenshots/. Logs use evidence/logs/ and the same stem plus .txt unless noted. Times are IST.
|ID and stem|Phase|Time|Command|Source|Capture|PNG verified|Execution|Use|
|---|---|---|---|---|---|---|---|---|
|S01_cuda_environment|0|2026-12-13 13:26:06|.\build\qgemv.exe --device-info|src/cuda/device_info.cu|user-confirmed|yes, ss/|PASS|Review 1 / report|
|S02_cuda_vector_addition|0|2026-12-13 13:26:06|.\build\qgemv.exe --vector-add|src/cuda/vector_add.cu|user-confirmed|yes, ss/|PASS|Review 1 / report|
|S03_cpu_openmp_comparison|2|2026-12-13 13:38:15|.\build\qgemv.exe --cpu-compare|src/cpu/gemv_sequential.cpp, src/cpu/gemv_openmp.cpp, src/cpu/reference.cpp, src/benchmark/cpu_benchmark.cpp, tests/cpu_tests.cpp|user-confirmed|yes, ss/|PASS|Review 1 / report|
|S04_basic_cuda_gemv|3|2026-12-13 13:41:15|.\build\qgemv.exe --basic|src/cuda/gemv_basic.cu, src/benchmark/benchmark.cu, src/cpu/reference.cpp|user-confirmed|yes, ss/|PASS|Review 1 / report|
|S05_cuda_optimization|4|2026-12-13 13:44:31|.\build\release\qgemv.exe --optimized|src/cuda/gemv_optimized.cu, include/reduction.cuh, src/benchmark/benchmark.cu|user-confirmed|yes, ss/|PASS|Review 1 / report|
|S06_quantization_correctness|5|2026-12-13 13:46:57|.\build\release\qgemv.exe --int8-check|src/quantization/quantize_int8.cpp, src/cuda/gemv_int8.cu, tests/quantization_tests.cpp, tests/int8_tests.cu|user-confirmed|yes, ss/|PASS|Review 2 / report|
|S07_quantized_cuda_comparison|5|2026-12-13 13:49:45|.\build\release\qgemv.exe --int8-compare|src/benchmark/benchmark.cu, include/accuracy.hpp, src/cuda/gemv_int8.cu, src/cuda/gemv_optimized.cu|user-confirmed|yes, ss/|PASS|Review 2 / report|
|S08_complete_benchmark|6|2026-12-13 13:52:38|.\scripts\benchmark.ps1|src/benchmark/suite.cu, python/summarize.py, scripts/benchmark.ps1|user-confirmed|yes, ss/|PASS|Review 2 / report|
|S09_gpu_profiling|6|2026-12-13 14:06:15|.\scripts\profile.ps1|src/benchmark/profile.cu, scripts/profile.ps1, python/profile_summary.py|user-confirmed|yes, ss/|Nsight Systems PASS, Compute counters denied|Review 2 / report|
|S10_llm_token_generation|7|2026-12-13 14:17:44|.\.venv\Scripts\python.exe python/generate.py --mode int8 --prompt "Once upon a time, in a small village" --max-new-tokens 20 --output results/raw/llm_20261213_141744_205/int8.json|python/generate.py, python/model_loader.py, python/quantized_linear.py, python/native.py, bindings/qgemv.cu, src/cuda/gemv_int8.cu|user-confirmed|yes, ss/|PASS|Review 2 / report|
|S11_llm_performance|7|2026-12-13 14:20:57|.\.venv\Scripts\python.exe python/benchmark_llm.py|python/benchmark_llm.py, python/generate.py, python/quantized_linear.py, bindings/qgemv.cu|user-confirmed|yes, ss/|PASS|Review 2 / report|
|S12_performance_graphs|8|2026-12-13 14:27:17|.\.venv\Scripts\python.exe python/plot_results.py|python/plot_results.py|originals accepted, screenshot optional|9 exports verified, screenshot unverified|PASS|Reviews 1 and 2 / report|
|S13_final_test_results|9|2026-12-13 14:30:15|.\scripts\test.ps1|CMakeLists.txt, scripts/test.ps1, tests/, python/test_native.py, python/test_linear.py, python/generate.py|captured from log|yes|14/14 PASS|Review 2 / report|
|S14_final_demonstration|9|2026-12-13 14:31:34|.\scripts\demo.ps1|scripts/demo.ps1, python/demo.py, src/benchmark/suite.cu, python/generate.py|captured from log|yes|PASS|Review 2 / report|

S02 verification run 2026-12-13 13:30:36 +05:30 PASS. Output matched the original log. Rerun saved in evidence/logs/S02_cuda_vector_addition_20261213_133036.txt.
S05 screenshot uses evidence/logs/S05_release.txt (Release rerun). The original evidence/logs/S05_cuda_optimization.txt records the 13:43:42 run from build/bin, 2.44x at 128 threads. Keep comparisons within each run.
S09 uses results/profiling/20261213_140615_552/summary.txt derived from the trace. See stats.txt and compute.txt for profiler output. Earlier run 20261213_135538_410 retained separately.
S12 originals in results/figures/01 through 09. overview.png is a visual index only. Prefer original figures to a screenshot. See results/processed/RESULTS_SUMMARY.md for the selection.
Phase 9 raw demo files are in evidence/logs/demo_20261213_143124_392839 (fast) and evidence/logs/demo_20261213_143134_314952 (full).
S13 and S14 PNG files verified 2026-12-13 14:43:10 +05:30. Actual Notepad window captures. S13 uses phase9_ctest_display.txt from the original CTest log with Start lines omitted. S14 shows S14_final_demonstration.txt. Exported the captured windows to PNG without modifying the displayed evidence.
The twelve supplied terminal screenshots in ss/ were verified byte-for-byte against the originals. S13 has both the terminal capture and the compact log view. S12 uses the original graph exports.
