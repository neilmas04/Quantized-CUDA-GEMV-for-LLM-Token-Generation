#pragma once
#include <cuda_runtime.h>

// Call from every thread of a power-of-two block, even when a lane has no input.
// Only thread zero consumes the final sum.
__device__ inline void reduce_row(float partial, float* shared, float* output) {
    const unsigned lane = threadIdx.x;
    shared[lane] = partial;
    __syncthreads();
    for (unsigned stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (lane < stride) shared[lane] += shared[lane + stride];
        __syncthreads();
    }
    if (lane == 0) *output = shared[0];
}
