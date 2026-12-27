#pragma once
#include <cstddef>

// CUDA kernels of MseOp. Implemented in src/cuda/mse.cu.
//
// predicted and target are contiguous [rows, cols] GPU buffers; loss and grad
// have one value per row. cols must be non-zero; rows == 0 is allowed (no-op).
// Every function throws std::runtime_error if a CUDA call fails.

/// @brief loss[r] = sum_j((predicted[r][j] - target[r][j])^2) / cols.
void cuda_mse(const float *predicted, const float *target, float *loss, size_t rows, size_t cols);

/// @brief grad_predicted[r][j] += grad[r] / cols * 2 * (predicted[r][j] - target[r][j]).
void cuda_mse_backward(const float *predicted, const float *target, const float *grad, float *grad_predicted, size_t rows, size_t cols);
