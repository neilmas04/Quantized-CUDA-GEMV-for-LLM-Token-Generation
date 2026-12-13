#include "cuda_utils.hpp"
#include <iostream>

void device_info() {
    CUDA_CHECK(cudaSetDevice(0));
    cudaDeviceProp p{};
    CUDA_CHECK(cudaGetDeviceProperties(&p, 0));
    int runtime, driver;
    CUDA_CHECK(cudaRuntimeGetVersion(&runtime));
    CUDA_CHECK(cudaDriverGetVersion(&driver));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::cout << "QGEMV | CUDA device 0\n"
              << "GPU                   " << p.name
              << "\nCompute capability    " << p.major << '.' << p.minor
              << "\nGlobal memory         " << p.totalGlobalMem / 1048576 << " MiB"
              << "\nMultiprocessors       " << p.multiProcessorCount
              << "\nWarp size             " << p.warpSize
              << "\nMax threads/block     " << p.maxThreadsPerBlock
              << "\nShared memory/block   " << p.sharedMemPerBlock << " bytes"
              << "\nCUDA runtime          " << runtime/1000 << '.' << runtime%1000/10
              << "\nCUDA driver API       " << driver/1000 << '.' << driver%1000/10
              << "\nDevice initialization and synchronization: PASS\n";
}
