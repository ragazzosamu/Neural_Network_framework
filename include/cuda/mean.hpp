#pragma once
#include <cstddef>

// CUDA kernels of MeanOp. Implemented in src/cuda/mean.cu.
//
// Every pointer is a contiguous GPU buffer. n must be non-zero.
// Every function throws std::runtime_error if a CUDA call fails.

/**
 * @brief out[0] = (in[0] + ... + in[n - 1]) / n. out is overwritten.
 *
 * The blocks add their partial sums with atomicAdd, whose order changes from
 * run to run: the result can differ in the last bits.
 */
void cuda_mean(const float *in, float *out, size_t n);

/**
 * @brief grad_in[i] += grad[0] / n: every element contributed equally to the
 *        mean. grad stays on the GPU: the kernel reads grad[0] directly.
 */
void cuda_mean_backward(const float *grad, float *grad_in, size_t n);
