#pragma once
#include <cstddef>

// CUDA kernels of ReluOp. Plain C++ header: the kernels live in
// src/cuda/relu.cu, here there are only the host-side launchers.
//
// Every pointer is a GPU address (cuda_alloc / Tensor::data() on Device::CUDA).
// Every buffer is contiguous and already allocated.
// Every function throws std::runtime_error if a CUDA call fails.

/**
 * @brief out[i] = max(0, in[i]) for i in [0, n). out is overwritten.
 *        n == 0 is allowed (no-op).
 *
 * in is not modified: backward needs it to know where the input was positive.
 */
void cuda_relu(const float *in, float *out, size_t n);

/**
 * @brief Backward of cuda_relu(): grad_in[i] += grad[i] wherever in[i] > 0
 *        (the derivative of relu is 1 there, 0 elsewhere). grad_in is
 *        accumulated, not overwritten. n == 0 is allowed (no-op).
 */
void cuda_relu_backward(const float *in, const float *grad, float *grad_in, size_t n);
