#include "cpu/elementwise.hpp"

void cpu_copy(const float *src, float *dst, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        dst[i] = src[i];
    }
}

void cpu_accumulate(const float *src, float *dst, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        dst[i] += src[i];
    }
}
