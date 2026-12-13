# Phase 9 | 2026-12-13

Technical verification PASS. Phases 0-9 complete. No formal report or slides.

- Fresh Release build via scripts/build.ps1 -Fresh produced build/release/qgemv.exe and qgemv_native.dll. See evidence/logs/phase9_fresh_build.txt and phase9_binaries.txt.
- scripts/test.ps1 passed 14/14 in 24.77 seconds, including both offline model modes. The script rejects a missing mandatory test.
- scripts/benchmark.ps1 validated 121 configurations and 7821 timed samples in run 20261213_143040_423. The optimized FP32 and fused INT8 medians at 4096 square were 0.17920 and 0.03856 ms. Keep that run separate from the S08 graph source.
- scripts/profile.ps1 captured 63 launches in 20261213_143049_682. Nsight Compute counters remained restricted. No system changes.
- scripts/sanitize.ps1 and the targeted rerun covered 12 checks successfully. See DECISIONS.md for earlier instrumentation failures and paths.
- scripts/demo.ps1 -Fast generated 12 tokens with 11 native launches. scripts/demo.ps1 generated 20 with 19. Both ran all five GEMV implementations live and verified outputs. Evidence logs include phase9_fast_demo.txt and S14_final_demonstration.txt.
- Actual inference replaces one output projection. Repeated trials showed no median model speedup and 27.188 MiB extra storage. The base checkpoint can produce inaccurate text. Optional INT4, FP16, cuBLAS and warp shuffle remain unimplemented.
- S01-S11 and S13 have verified terminal screenshots in ss/. S12 uses original figures. S13 and S14 have verified log captures in evidence/screenshots/. The local environment, model weights and build outputs stay outside version control.
