#include "cuda_utils.hpp"
#include "reduction.cuh"
#include "int8_cuda.cuh"

__global__ void gemv_int8(const std::int8_t* w, const float* scales,
                          const float* x, float* y, int cols) {
    extern __shared__ float sums[];
    const size_t row = blockIdx.x;
    const float scale = scales[row];
    float partial = 0;
    for (size_t j = threadIdx.x; j < size_t(cols); j += blockDim.x) {
        // Reconstruct just one value in a register before the FP32 multiply-add.
        const float weight = float(w[row*cols+j]) * scale;
        partial += weight * x[j];
    }
    reduce_row(partial, sums, y+row);
}

void launch_int8(const std::int8_t* w, const float* scales, const float* x, float* y,
                 int rows, int cols, int threads, cudaStream_t stream) {
    if (!w || !scales || !x || !y || rows <= 0 || cols <= 0 ||
        (threads != 64 && threads != 128 && threads != 256 && threads != 512))
        throw std::invalid_argument("Invalid INT8 launch");
    gemv_int8<<<rows,threads,threads*sizeof(float),stream>>>(w,scales,x,y,cols);
    CUDA_CHECK(cudaGetLastError());
}
