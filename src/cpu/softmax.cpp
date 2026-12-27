#include "cpu/softmax.hpp"
#include <algorithm>
#include <cmath>

void cpu_softmax(const float *in, float *out, size_t rows, size_t row_length) {
    for (size_t i = 0; i < rows; ++i) {
        size_t offset = i * row_length;

        // Subtracting the row's max before exponentiating avoids overflow in
        // std::exp without changing the result (softmax is shift-invariant).
        float max_value = *std::max_element(&in[offset], &in[offset + row_length]);
        float sum = 0.0f;

        // Compute exp(x - max_value) for the row and accumulate the sum
        // needed to normalize it right after.
        for (size_t j = 0; j < row_length; ++j) {
            out[offset + j] = std::exp(in[offset + j] - max_value);
            sum += out[offset + j];
        }

        for (size_t j = 0; j < row_length; ++j) {
            out[offset + j] /= sum;
        }
    }
}

void cpu_softmax_backward(const float *out, const float *grad, float *grad_in, size_t rows, size_t row_length) {
    for (size_t i = 0; i < rows; ++i) {
        size_t offset = i * row_length;

        // dot_product = sum_k(g_k * y_k) for this row.
        float dot_product = 0.0f;
        for (size_t j = 0; j < row_length; ++j) {
            dot_product += grad[offset + j] * out[offset + j];
        }

        for (size_t j = 0; j < row_length; ++j) {
            float dx_j = out[offset + j] * (grad[offset + j] - dot_product);
            grad_in[offset + j] += dx_j;
        }
    }
}
