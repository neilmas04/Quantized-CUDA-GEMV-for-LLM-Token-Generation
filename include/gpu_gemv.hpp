#pragma once
#include "gemv.hpp"

// Buffers live on device 0. The caller validates dimensions and owns storage.
constexpr int basic_threads = 256;
inline int basic_blocks(int rows) { return 1 + (rows - 1) / basic_threads; }
void launch_basic(const float* weights, const float* x, float* y, int rows, int cols);
void basic_cuda_tests();
void basic_cuda_benchmark();
void launch_optimized(const float* w, const float* x, float* y, int rows, int cols, int threads);
void optimized_tests();
void optimized_benchmark();
