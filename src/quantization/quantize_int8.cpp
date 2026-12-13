#include "quantization.hpp"
#include <algorithm>
#include <cmath>

Int8Weights quantize_int8(const Vector& weights, int rows, int cols) {
    if (rows <= 0 || cols <= 0 || weights.size() != size_t(rows)*cols)
        throw std::invalid_argument("Invalid weight shape");
    Int8Weights q{rows, cols, std::vector<std::int8_t>(weights.size()), Vector(rows)};
    for (int i = 0; i < rows; ++i) {
        size_t first = size_t(i)*cols;
        float peak = 0;
        for (int j = 0; j < cols; ++j) {
            float w = weights[first+j];
            if (!std::isfinite(w)) throw std::invalid_argument("Nonfinite weight");
            peak = std::max(peak, std::abs(w));
        }
        // Value-initialized zero row and zero scale require no division.
        if (peak == 0) continue;
        float scale = peak / 127.0f;
        if (scale == 0 || !std::isfinite(scale*127.0f))
            throw std::range_error("Row outside FP32 scale range");
        q.scales[i] = scale;
        for (int j = 0; j < cols; ++j) {
            float code = std::round(weights[first+j] / scale);
            q.values[first+j] = static_cast<std::int8_t>(std::clamp(code,-127.0f,127.0f));
        }
    }
    return q;
}

// Host verification only. The CUDA path never needs this dense matrix.
Vector reconstruct_int8(const Int8Weights& q) {
    if (q.rows <= 0 || q.cols <= 0 || q.values.size() != size_t(q.rows)*q.cols ||
        q.scales.size() != size_t(q.rows)) throw std::invalid_argument("Invalid INT8 shape");
    Vector result(q.values.size());
    for (size_t k = 0; k < result.size(); ++k) {
        float scale = q.scales[k/q.cols];
        if (q.values[k] == -128 || !std::isfinite(scale) || scale < 0 ||
            (scale == 0 && q.values[k] != 0)) throw std::invalid_argument("Invalid INT8 row");
        result[k] = float(q.values[k]) * scale;
    }
    return result;
}
