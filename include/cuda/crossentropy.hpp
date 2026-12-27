#pragma once
#include <cstddef>

// CUDA kernels of CrossEntropyOp. Implemented in src/cuda/crossentropy.cu.
//
// predicted and target are contiguous [rows, cols] GPU buffers; loss and grad
// have one value per row. As on the CPU, a small epsilon is added to the
// predicted probabilities to avoid log(0) and divisions by zero. rows == 0 is
// allowed (no-op). Every function throws std::runtime_error if a CUDA call fails.

/// @brief loss[r] = -sum_j(target[r][j] * log(predicted[r][j] + epsilon)).
void cuda_crossentropy(const float *predicted, const float *target, float *loss, size_t rows, size_t cols);

/// @brief grad_predicted[r][j] -= grad[r] * target[r][j] / (predicted[r][j] + epsilon).
void cuda_crossentropy_backward(const float *predicted, const float *target, const float *grad, float *grad_predicted, size_t rows, size_t cols);
