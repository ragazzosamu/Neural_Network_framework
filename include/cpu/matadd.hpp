#pragma once
#include <cstddef>
#include <vector>

// CPU kernels of MatAddOp (C = A + B). Implemented in src/cpu/matadd.cpp.
//
// The op validates the shapes, allocates the output and picks the kernel; the
// kernels only run the loops on raw buffers. Every pointer is a CPU buffer,
// contiguous and row-major unless stated otherwise. The backward kernels
// accumulate (+=) into the gradient buffers.

/// @brief Same shape, no broadcasting: out[i] = a[i] + b[i] for i in [0, n).
void cpu_matadd(const float *a, const float *b, float *out, size_t n);

/**
 * @brief Linear bias: a = [rows, cols] (values), bias = [cols].
 *        out[r][c] = a[r][c] + bias[c]: the bias row is added to every row of a.
 */
void cpu_matadd_row_bias(const float *a, const float *bias, float *out, size_t rows, size_t cols);

/**
 * @brief Conv2D bias: a = [batch, channels, positions] (values), bias = [channels].
 *        out[b][c][p] = a[b][c][p] + bias[c].
 */
void cpu_matadd_channel_bias(const float *a, const float *bias, float *out, size_t batch, size_t channels, size_t positions);

/**
 * @brief General broadcast sum: for every output element i,
 *        out[i] = a[offset_a(i)] + b[offset_b(i)].
 *
 * @param out_shape Shape of the (contiguous) output.
 * @param strides_a Broadcast-adjusted strides of a (0 on every broadcast axis),
 *                  of size out_shape.size(). a may be a non-contiguous view.
 * @param strides_b Same, for b.
 */
void cpu_matadd_broadcast(const float *a, const float *b, float *out, const std::vector<size_t> &out_shape, const std::vector<size_t> &strides_a,
                          const std::vector<size_t> &strides_b);

/// @brief Backward of cpu_matadd(): grad_a[i] += grad[i], grad_b[i] += grad[i].
void cpu_matadd_backward(const float *grad, float *grad_a, float *grad_b, size_t n);

/**
 * @brief Backward of cpu_matadd_row_bias(): grad_a += grad, and
 *        grad_bias[c] += sum of grad over all the rows of column c.
 */
void cpu_matadd_row_bias_backward(const float *grad, float *grad_a, float *grad_bias, size_t rows, size_t cols);

/**
 * @brief Backward of cpu_matadd_channel_bias(): grad_a += grad, and
 *        grad_bias[c] += sum of grad over every position of every batch of channel c.
 */
void cpu_matadd_channel_bias_backward(const float *grad, float *grad_a, float *grad_bias, size_t batch, size_t channels, size_t positions);

/**
 * @brief Backward of cpu_matadd_broadcast(): routes grad[i] back to
 *        grad_a[offset_a(i)] and grad_b[offset_b(i)]; on a broadcast axis the
 *        offset repeats, so the += sums the gradient over that axis.
 *
 * @param grad_shape     Shape of the (contiguous) gradient, i.e. of the output.
 * @param strides_grad_a Broadcast-adjusted strides of grad_a, of size grad_shape.size().
 * @param strides_grad_b Same, for grad_b.
 */
void cpu_matadd_broadcast_backward(const float *grad, float *grad_a, float *grad_b, const std::vector<size_t> &grad_shape,
                                   const std::vector<size_t> &strides_grad_a, const std::vector<size_t> &strides_grad_b);
