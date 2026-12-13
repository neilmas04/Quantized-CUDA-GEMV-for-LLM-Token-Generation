#include <omp.h>
#include <set>
#include "gemv.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>

#include "benchmark.hpp"

void cpu_benchmark(bool compare) {
    const auto p = make_problem(4096,4096);
    const auto expected = reference(p);
    Vector y(p.rows);
    auto serial = measure([&] { sequential(p,y); }, y, expected);
    const int available = omp_get_num_procs();
    std::cout << "FP32 GEMV | 4096x4096 | 3 warmups, 21 samples | logical CPUs: "
              << available << "\n"
              << "Method    Req Team  Median ms   Mean ms    SD ms  Speedup  Max abs err  FP64 check\n";
    auto report = [&](const char* name, int req, int actual, Stats s) {
        std::cout << std::setw(8) << name << std::setw(5) << req << std::setw(5) << actual
                  << std::fixed << std::setprecision(4) << std::setw(11) << s.median
                  << std::setw(10) << s.mean << std::setw(9) << s.deviation
                  << std::setprecision(2) << std::setw(8) << serial.median / s.median
                  << "x" << std::scientific << std::setw(13) << s.error << "    PASS\n";
    };
    report("Serial",1,1,serial);
    if (!compare) return;
    omp_set_dynamic(0);
    bool multi = false;
    for (int threads : std::set<int>{1,2,4,8,16,available}) {
        if (threads > available) continue;
        int team = 0;
        Vector output(p.rows);
        auto stats = measure([&] {
            int actual = parallel_gemv(p,output,threads);
            if (team && actual != team) throw std::runtime_error("Team size changed");
            team = actual;
        }, output, expected);
        if (output != y) throw std::runtime_error("OpenMP differs from sequential FP32");
        report("OpenMP",threads,team,stats);
        multi |= team > 1;
    }
    if (!multi) throw std::runtime_error("No parallel team observed");
    std::cout << "Static row scheduling | All teams matched sequential FP32 exactly.\n";
}

