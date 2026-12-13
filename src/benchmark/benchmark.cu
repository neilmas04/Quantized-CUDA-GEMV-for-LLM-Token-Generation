#include "gpu_benchmark.cuh"
#include "accuracy.hpp"
#include "quantization.hpp"
#include "int8_cuda.cuh"
#include "gpu_gemv.hpp"
#include "cuda_utils.hpp"
#include "benchmark.hpp"
#include <iostream>
#include <iomanip>

namespace {
using Clock = std::chrono::steady_clock;

void check_case(const Problem& p, const Vector& exact = {}) {
    const auto expected = reference(p);
    Vector cpu(p.rows), gpu(p.rows);
    sequential(p, cpu);
    verify(cpu, expected);
    DeviceProblem d(p);
    d.upload();
    CUDA_CHECK(cudaMemset(d.y.data(), 0xff, p.rows*sizeof(float)));
    d.run();
    CUDA_CHECK(cudaDeviceSynchronize());
    d.download(gpu);
    double error = verify(gpu, expected);
    if (!exact.empty() && (gpu != exact || cpu != exact))
        throw std::runtime_error("Exact GEMV case failed");
    std::cout << p.rows << "x" << p.cols << "  blocks=" << basic_blocks(p.rows)
              << "  max |GPU-FP64|=" << error << "  PASS\n";
    if (p.rows == 3 && p.cols == 3) {
        std::cout << "CPU [" << cpu[0] << ' ' << cpu[1] << ' ' << cpu[2]
                  << "]   GPU [" << gpu[0] << ' ' << gpu[1] << ' ' << gpu[2] << "]\n";
    }
}

double median(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    return samples.at(samples.size()/2); // All sample counts here are odd.
}
}

void basic_cuda_tests() {
    CUDA_CHECK(cudaSetDevice(0));
    std::cout << "Basic CUDA FP32 | 1 thread/row | " << basic_threads << " threads/block\n";
    check_case({3,3,{1,2,3,4,5,6,7,8,9},{1,2,3}}, {14,32,50});
    check_case({1,1,{-3},{4}}, {-12});
    check_case({2,3,{-1,2,3,4,-5,6},{1,-2,3}}, {4,32});
    check_case({2,2,{1,0,0,1},{-7,9}}, {-7,9});
    check_case({3,1,{0,0,0},{-2}}, {0,0,0});
    check_case(make_problem(127,129));
    check_case(make_problem(256,256));
    check_case(make_problem(513,1025));
    check_case(make_problem(1025,4097));
}

void basic_cuda_benchmark() {
    CUDA_CHECK(cudaSetDevice(0));
    cudaDeviceProp props{};
    CUDA_CHECK(cudaGetDeviceProperties(&props,0));
    const auto p = make_problem(4096,4096);
    const auto expected = reference(p);
    Vector cpu(p.rows), gpu(p.rows);
    auto serial = measure([&] { sequential(p,cpu); }, cpu, expected);
    DeviceProblem d(p);
    Event start, stop;
    std::vector<double> kernels, uploads, downloads, full;
    d.upload();
    for (int i=0; i<20; ++i) d.run();
    CUDA_CHECK(cudaDeviceSynchronize());
    for (int i=0; i<101; ++i) {
        start.record();
        d.run();
        stop.record();
        kernels.push_back(start.elapsed_to(stop));
    }
    d.download(gpu);
    double worst = verify(gpu, expected);

    // Measure copy intervals separately so the wall clock run has no event overhead.
    for (int i=-3; i<21; ++i) {
        start.record();
        d.upload();
        stop.record();
        double up = start.elapsed_to(stop);
        start.record();
        d.download(gpu);
        stop.record();
        double down = start.elapsed_to(stop);

        auto begin = Clock::now();
        d.upload();
        d.run();
        d.download(gpu); // Blocking D2H includes kernel completion.
        auto end = Clock::now();
        worst = std::max(worst, verify(gpu,expected));
        if (i >= 0) {
            uploads.push_back(up);
            downloads.push_back(down);
            full.push_back(std::chrono::duration<double,std::milli>(end-begin).count());
        }
    }
    const double total = median(full);
    std::cout << "\n" << props.name << " | 4096x4096 | " << basic_blocks(p.rows)
              << " blocks x " << basic_threads << " threads\n"
              << "CPU first 3: " << cpu[0] << ' ' << cpu[1] << ' ' << cpu[2]
              << "\nGPU first 3: " << gpu[0] << ' ' << gpu[1] << ' ' << gpu[2]
              << "\nMax |GPU-FP64|: " << worst << "  PASS\n"
              << std::fixed << std::setprecision(5)
              << "Median latency (ms) | 101 resident launches, 21 other samples\n"
              << "Serial CPU: " << serial.median << "   Resident CUDA kernel: " << median(kernels)
              << "\nH2D (W+x): " << median(uploads) << "   D2H (y): " << median(downloads)
              << "\nGPU incl. transfers: " << total << "   CPU / GPU incl. transfers: "
              << std::setprecision(2) << serial.median/total << "x\n";
}

// Block sizes are powers of two so every reduction stage has complete pairs.
void optimized_tests() {
    CUDA_CHECK(cudaSetDevice(0));
    int count = 0;
    for (const auto& p : {Problem{3,3,{1,2,3,4,5,6,7,8,9},{1,2,3}},
                          Problem{1,1,{-3},{4}}, Problem{3,1,{0,0,0},{-2}},
                          make_problem(17,63), make_problem(15,64), make_problem(6,65),
                          make_problem(127,129), make_problem(256,256),
                          make_problem(9,511), make_problem(9,512), make_problem(9,513),
                          make_problem(513,1025), make_problem(1025,4097)}) {
        auto expected = reference(p);
        DeviceProblem d(p);
        d.upload();
        Vector gpu(p.rows);
        for (int threads : {64,128,256,512}) {
            CUDA_CHECK(cudaMemset(d.y.data(), 0xff, p.rows*sizeof(float)));
            launch_optimized(d.w.data(), d.x.data(), d.y.data(), p.rows, p.cols, threads);
            d.download(gpu);
            double error = verify(gpu,expected);
            if (p.cols <= 3 && error != 0) throw std::runtime_error("Exact case failed");
            ++count;
        }
    }
    std::cout << "Optimized FP32 | " << count << " shape/block checks vs FP64: PASS\n";
}

void optimized_benchmark() {
    CUDA_CHECK(cudaSetDevice(0));
    cudaDeviceProp props{};
    CUDA_CHECK(cudaGetDeviceProperties(&props,0));
    const auto p = make_problem(4096,4096);
    const auto expected = reference(p);
    DeviceProblem d(p);
    d.upload();
    Vector gpu(p.rows);
    const double bytes = double(p.weights.size()+p.x.size()+gpu.size())*sizeof(float);
    Event start,stop;
    double baseline = 0;
    std::cout << props.name << " | 4096x4096 FP32 | resident CUDA kernels\n"
              << "Basic: thread per row | Optimized: block per row, shared-memory tree reduction\n"
              << "CUDA events: 20 warmups + 101 samples | GB/s estimated from logical bytes\n"
              << "Kernel      Blocks Threads  Median ms  Speedup     GB/s  Max abs error  FP64\n";
    for (int threads : {0,64,128,256,512}) {
        auto run = [&] {
            if (threads == 0) d.run();
            else launch_optimized(d.w.data(), d.x.data(), d.y.data(), p.rows, p.cols, threads);
        };
        CUDA_CHECK(cudaMemset(d.y.data(), 0xff, p.rows*sizeof(float)));
        for (int i=0; i<20; ++i) run();
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<double> times;
        for (int i=0; i<101; ++i) {
            start.record();
            run();
            stop.record();
            times.push_back(start.elapsed_to(stop));
        }
        d.download(gpu);
        double error = verify(gpu,expected);
        double ms = median(times);
        if (!(ms > 0)) throw std::runtime_error("Invalid CUDA time");
        if (!threads) baseline = ms;
        std::cout << (threads ? "Optimized" : "Basic    ")
                  << std::setw(9) << (threads ? p.rows : basic_blocks(p.rows))
                  << std::setw(8) << (threads ? threads : basic_threads)
                  << std::fixed << std::setprecision(5) << std::setw(11) << ms
                  << std::setprecision(2) << std::setw(8) << baseline/ms << "x"
                  << std::setw(9) << bytes/(ms*1e6)
                  << std::scientific << std::setprecision(5) << std::setw(15) << error
                  << "  PASS\n";
    }
}


namespace {
struct KernelStats {
    double median_ms, mean_ms, sd_ms;
};

template<class Launch>
KernelStats profile_resident(Launch launch) {
    Event begin, end;
    std::vector<double> times;
    times.reserve(101);
    for (int i=0; i<20; ++i) launch();
    CUDA_CHECK(cudaDeviceSynchronize());
    for (int i=0; i<101; ++i) {
        begin.record();
        launch();
        end.record();
        const double ms = begin.elapsed_to(end);
        if (!(ms > 0)) throw std::runtime_error("Invalid kernel duration");
        times.push_back(ms);
    }
    const double mean = std::accumulate(times.begin(),times.end(),0.0)/times.size();
    double variance = 0;
    for (double ms : times) variance += (ms-mean)*(ms-mean);
    return {median(times), mean, std::sqrt(variance/times.size())};
}

void print_accuracy(const char* label, const Accuracy& a) {
    std::cout << std::left << std::setw(16) << label << std::right
              << std::scientific << std::setprecision(3)
              << std::setw(11) << a.mae << std::setw(11) << a.max_abs
              << std::setw(11) << a.rmse << std::setw(11) << a.relative_l2
              << std::fixed << std::setprecision(9) << std::setw(14) << a.cosine << '\n';
}

void compare_int8(int n) {
    constexpr int threads = 128;
    const auto p = make_problem(n,n);
    const auto q = quantize_int8(p.weights,n,n);
    const auto original = reference(p);
    const auto reconstructed = reference({n,n,reconstruct_int8(q),p.x});
    const size_t fp_bytes = p.weights.size()*sizeof(float);
    const size_t scale_bytes = q.scales.size()*sizeof(float);
    const size_t code_bytes = q.values.size()*sizeof(std::int8_t);
    const size_t int_bytes = code_bytes + scale_bytes;

    DeviceProblem d(p);
    d.upload();
    DeviceBuffer<std::int8_t> codes(q.values.size());
    DeviceBuffer<float> scales(q.scales.size());
    CUDA_CHECK(cudaMemcpy(codes.data(),q.values.data(),code_bytes,cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(scales.data(),q.scales.data(),scale_bytes,cudaMemcpyHostToDevice));
    Vector fp(n), quant(n);

    // Group each method's launches to measure repeated use of the same weights.
    CUDA_CHECK(cudaMemset(d.y.data(),0xff,n*sizeof(float)));
    auto f = profile_resident([&] {
        launch_optimized(d.w.data(),d.x.data(),d.y.data(),n,n,threads);
    });
    d.download(fp);
    verify(fp,original);
    CUDA_CHECK(cudaMemset(d.y.data(),0xff,n*sizeof(float)));
    auto t = profile_resident([&] {
        launch_int8(codes.data(),scales.data(),d.x.data(),d.y.data(),n,n,threads);
    });
    d.download(quant);
    verify(quant,reconstructed);

    std::cout << "\n" << n << "x" << n << " | logical weight bytes | both implementations PASS\n"
              << "FP32 " << fp_bytes << " | INT8 " << int_bytes
              << " (codes " << code_bytes << " + scales " << scale_bytes << ")\n"
              << std::fixed << std::setprecision(3)
              << "Saved " << fp_bytes-int_bytes << " bytes | "
              << 100.0*(fp_bytes-int_bytes)/fp_bytes << "% reduction | "
              << double(fp_bytes)/int_bytes << "x compression\n"
              << std::setprecision(5)
              << "Kernel ms (median / mean / SD)     FP32 " << f.median_ms << " / " << f.mean_ms << " / " << f.sd_ms
              << "\nSpeedup " << std::setprecision(2) << f.median_ms/t.median_ms << "x"
              << "                      INT8 " << std::setprecision(5) << t.median_ms << " / " << t.mean_ms << " / " << t.sd_ms
              << "\nError                   MAE    Max abs       RMSE     Rel L2        Cosine\n";
    print_accuracy("Quantization",accuracy(reconstructed,original));
    print_accuracy("INT8 kernel",accuracy(quant,reconstructed));
    print_accuracy("INT8 vs orig.",accuracy(quant,original));
    print_accuracy("FP32 kernel",accuracy(fp,original));
}
}

void int8_benchmark() {
    CUDA_CHECK(cudaSetDevice(0));
    cudaDeviceProp props{};
    CUDA_CHECK(cudaGetDeviceProperties(&props,0));
    std::cout << props.name << " | optimized FP32 vs fused INT8 | 128 threads/block\n"
              << "Resident kernels | 20 warmups + 101 CUDA event samples | L2 "
              << props.l2CacheSize/1048576.0 << " MiB\n";
    compare_int8(4096);
    compare_int8(8192);
}

