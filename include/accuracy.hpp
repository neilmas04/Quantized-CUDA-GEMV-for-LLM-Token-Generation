#pragma once
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

struct Accuracy {
    double mae, max_abs, rmse, relative_l2, cosine;
};

template<class Actual, class Reference>
Accuracy accuracy(const Actual& actual, const Reference& ref) {
    if (ref.empty() || actual.size() != ref.size())
        throw std::invalid_argument("Invalid accuracy vector sizes");
    double absolute = 0, worst = 0, squared = 0, dot = 0, aa = 0, rr = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double a = actual[i], r = ref[i];
        if (!std::isfinite(a) || !std::isfinite(r))
            throw std::invalid_argument("Nonfinite accuracy input");
        const double diff = std::abs(a-r);
        absolute += diff;
        worst = std::max(worst,diff);
        squared += diff*diff;
        aa += a*a;
        rr += r*r;
        dot += a*r;
    }
    const double undefined = std::numeric_limits<double>::quiet_NaN();
    return {absolute/ref.size(), worst, std::sqrt(squared/ref.size()),
            rr > 0 ? std::sqrt(squared/rr) : undefined,
            aa > 0 && rr > 0 ? dot / (std::sqrt(aa)*std::sqrt(rr)) : undefined};
}
