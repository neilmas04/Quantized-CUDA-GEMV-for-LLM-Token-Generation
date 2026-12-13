#include "quantization.hpp"
#include "gpu_gemv.hpp"
#include "gemv.hpp"
#include <iostream>
#include <string>
#include <exception>
#include <omp.h>

void device_info();
void vector_add();
void profile_kernels();

void benchmark_suite(const char* path, int team, bool classroom);
int main(int argc, char** argv) try {
    if (argc == 4 && (std::string(argv[1]) == "--benchmark" || std::string(argv[1]) == "--classroom")) {
        omp_set_dynamic(0);
        benchmark_suite(argv[2], std::stoi(argv[3]), std::string(argv[1]) == "--classroom");
        return 0;
    }
    const std::string mode = argc == 2 ? argv[1] : "";
    if (mode == "--device-info") device_info();
    else if (mode == "--profile") profile_kernels();
    else if (mode == "--vector-add") vector_add();
    else if (mode == "--quantization-test") quantization_tests();
    else if (mode == "--int8-compare") int8_benchmark();
    else if (mode == "--int8-test") int8_tests();
    else if (mode == "--int8-check") { quantization_tests(); int8_tests(); }
    else if (mode == "--optimized-test") optimized_tests();
    else if (mode == "--optimized") { optimized_tests(); optimized_benchmark(); }
    else if (mode == "--basic-test") basic_cuda_tests();
    else if (mode == "--basic") { basic_cuda_tests(); basic_cuda_benchmark(); }
    else if (mode == "--cpu-test") cpu_tests();
    else if (mode == "--omp-test") cpu_tests(true);
    else if (mode == "--cpu-compare") { cpu_tests(true); cpu_benchmark(true); }
    else if (mode == "--cpu") cpu_benchmark();
    else if (mode == "--openmp") {
        int team = 0;
#pragma omp parallel num_threads(2)
        {
#pragma omp single
            team = omp_get_num_threads();
        }
        std::cout << "OpenMP team size: " << team << '\n';
        return team == 2 ? 0 : 1;
    } else {
        std::cerr << "Usage: qgemv --device-info | --vector-add | --openmp | --cpu-test | --cpu | --omp-test | --cpu-compare | --basic-test | --basic | --optimized-test | --optimized | --quantization-test | --int8-test | --int8-check | --int8-compare | --profile\n"
                  << "       qgemv (--classroom | --benchmark) NEW_CSV THREADS\n";
        return 2;
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    return 1;
}
