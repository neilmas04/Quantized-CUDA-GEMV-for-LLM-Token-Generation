#pragma once
#include "gemv.hpp"
#include <cstdint>

struct Int8Weights {
    int rows, cols;
    std::vector<std::int8_t> values;
    Vector scales;
};
Int8Weights quantize_int8(const Vector& weights, int rows, int cols);
Vector reconstruct_int8(const Int8Weights& q);
void quantization_tests();
void int8_tests();
void int8_benchmark();
