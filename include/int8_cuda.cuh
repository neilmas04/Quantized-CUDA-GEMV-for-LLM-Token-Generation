#pragma once
#include <cuda_runtime.h>
#include <cstdint>

// Caller owns contiguous device buffers and orders work on the supplied stream.
void launch_int8(const std::int8_t* w, const float* scales, const float* x, float* y,
                 int rows, int cols, int threads, cudaStream_t stream = nullptr);
