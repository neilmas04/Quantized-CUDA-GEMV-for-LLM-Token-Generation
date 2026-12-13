#pragma once
#include "gemv.hpp"
#include <algorithm>
#include <chrono>
#include <numeric>
#include <cmath>
struct Stats { double median, mean, deviation, error; };

template<class Run>
Stats measure(Run run, Vector& y, const std::vector<double>& expected) {
    using Clock = std::chrono::steady_clock;
    std::vector<double> samples;
    double worst = 0;
    for (int i = -3; i < 21; ++i) {
        auto start = Clock::now();
        run();
        auto end = Clock::now();
        worst = std::max(worst, verify(y, expected));
        if (i >= 0) samples.push_back(std::chrono::duration<double,std::milli>(end-start).count());
    }
    std::sort(samples.begin(), samples.end());
    double mean = std::accumulate(samples.begin(), samples.end(), 0.0) / samples.size();
    double variance = 0;
    for (double t : samples) variance += (t-mean)*(t-mean);
    return {samples[samples.size()/2], mean, std::sqrt(variance/samples.size()), worst};
}


