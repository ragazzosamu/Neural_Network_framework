#pragma once
#include <cstddef>

// CUDA kernels of SoftmaxOp. Implemented in src/cuda/softmax.cu.
//
// The buffers are contiguous [rows, row_length] GPU buffers: softmax is
// applied to each row independently. row_length must be non-zero; rows == 0
// is allowed (no-op). Every function throws std::runtime_error if a CUDA call
// fails.

/// @brief out[r] = softmax(in[r]) for every row r. out is overwritten.
void cuda_softmax(const float *in, float *out, size_t rows, size_t row_length);

/**
 * @brief Backward of cuda_softmax(), expressed with its output y = out:
 *        grad_in[r][j] += y[r][j] * (grad[r][j] - dot(grad[r], y[r])).
 */
void cuda_softmax_backward(const float *out, const float *grad, float *grad_in, size_t rows, size_t row_length);
