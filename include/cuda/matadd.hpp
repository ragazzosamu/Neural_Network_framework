#pragma once
#include <cstddef>

// CUDA kernels of MatAddOp (C = A + B). Plain C++ header: the kernels live in
// src/cuda/matadd.cu, here there are only the host-side launchers.
//
// Every pointer is a GPU address (cuda_alloc / Tensor::data() on Device::CUDA).
// Every buffer is contiguous, row-major and already allocated.
// Every function throws std::runtime_error if a CUDA call fails.
// n is always the number of elements of the output (or of grad), and
// n == 0 is allowed (no-op). The backward launchers accumulate (+=) into the
// gradient buffers.

/// @brief Same shape, no broadcasting: out[i] = a[i] + b[i] for i in [0, n).
void cuda_matadd(const float *a, const float *b, float *out, size_t n);

/**
 * @brief Linear bias: a = [rows, cols] (values), b = [cols] (bias), n = rows * cols.
 *        out[r][c] = a[r][c] + b[c]: the bias row is added to every row of a.
 */
void cuda_matadd_row_bias(const float *a, const float *b, float *out, size_t n, size_t cols);

/**
 * @brief Conv2D bias: a = [batch, channels, elements_per_channel] (values),
 *        b = [channels] (bias), n = batch * channels * elements_per_channel.
 *        out[b][c][p] = a[b][c][p] + b[c].
 */
void cuda_matadd_channel(const float *a, const float *b, float *out, size_t n, size_t channels, size_t elements_per_channel);

/// @brief Backward of cuda_matadd(): grad_a[i] += grad[i], grad_b[i] += grad[i].
void cuda_matadd_backward(const float *grad, float *grad_a, float *grad_b, size_t n);

/**
 * @brief Backward of cuda_matadd_row_bias(): grad_a += grad, and
 *        grad_bias[c] += sum of grad over all the rows of column c.
 *
 * grad_bias is summed with atomicAdd, so the order of the additions changes
 * from run to run and the result can differ in the last bits.
 */
void cuda_matadd_row_bias_backward(const float *grad, float *grad_a, float *grad_bias, size_t n, size_t cols);

/**
 * @brief Backward of cuda_matadd_channel(): grad_a += grad, and
 *        grad_bias[c] += sum of grad over every position of every batch of channel c.
 *
 * grad_bias is summed with atomicAdd, as in cuda_matadd_row_bias_backward().
 */
void cuda_matadd_channel_bias_backward(const float *grad, float *grad_a, float *grad_bias, size_t n, size_t channels, size_t elements_per_channel);
