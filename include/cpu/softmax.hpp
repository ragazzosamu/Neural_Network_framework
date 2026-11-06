#pragma once
#include <cstddef>

// CPU kernels of SoftmaxOp. Implemented in src/cpu/softmax.cpp.
// The buffers are contiguous [rows, row_length]: softmax is applied to each
// row independently. row_length must be non-zero.

/// @brief out[r] = softmax(in[r]) for every row r. out is overwritten.
void cpu_softmax(const float *in, float *out, size_t rows, size_t row_length);

/**
 * @brief Backward of cpu_softmax(), expressed with its output y = out:
 *        grad_in[r][j] += y[r][j] * (grad[r][j] - dot(grad[r], y[r])).
 */
void cpu_softmax_backward(const float *out, const float *grad, float *grad_in, size_t rows, size_t row_length);
