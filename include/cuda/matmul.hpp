#pragma once
#include <cstddef>

// CUDA kernels of MatMulOp (C = A @ B). Plain C++ header: the kernels live in
// src/cuda/matmul.cu, here there are only the host-side launchers.
//
// Every pointer is a GPU address (cuda_alloc / Tensor::data() on Device::CUDA).
// Every buffer is contiguous, row-major and already allocated.
// Every function throws std::runtime_error if a CUDA call fails.

/**
 * @brief Batched matrix product: for every z in [0, batch),
 *        C[z] = A[z] @ B[z], with A[z] of H x K, B[z] of K x W and C[z] of H x W.
 *
 * One thread computes one element of C (naive kernel, no shared memory).
 * c is overwritten, so it does not need to be zero-initialized.
 *
 * Common uses:
 * - plain 2D product (Linear): batch = 1, B_size_a and B_size_b are not used;
 * - Conv2D, [H, K] @ [batch, K, W]: B_size_a = 0 (the same weights for every
 *   image), B_size_b = K * W.
 *
 * @param a        Matrices of A.
 * @param b        Matrices of B.
 * @param c        Matrices of C: batch matrices of H * W floats, one after the other.
 * @param B_size_a Floats between two consecutive matrices of A in the batch;
 *                 0 = the same A for every batch.
 * @param B_size_b Same, for B.
 * @param K        Shared dimension: columns of A, rows of B. K == 0 gives C = 0.
 * @param W        Columns of B and of C.
 * @param H        Rows of A and of C.
 * @param batch    Number of matrices to multiply; 1 for a plain 2D product.
 *                 H, W or batch == 0 is allowed (no-op).
 *
 */
void cuda_matmul(float *a, float *b, float *c, size_t B_size_a, size_t B_size_b, size_t K, size_t W, size_t H, size_t batch);

/**
 * @brief Backward of cuda_matmul(): for every z in [0, batch),
 *        grad_A[z] += grad_C[z] @ B[z]^T  and  grad_B[z] += A[z]^T @ grad_C[z].
 *
 * Same sizes and batch strides as cuda_matmul(). grad_a and grad_b have the
 * layout of a and b (B_size_a and B_size_b floats per batch); grad_c has the
 * layout of c (H * W floats per batch). The gradients are accumulated, not
 * overwritten. A gradient with batch stride 0 (an operand shared by the whole
 * batch, e.g. the Conv2D weights) receives the sum over all the batch.
 *
 * Launches the backward kernel twice: once for grad_A, once for grad_B.
 */
void cuda_matmul_backward(float *a, float *b, float *grad_a, float *grad_b, float *grad_c, size_t B_size_a, size_t B_size_b, size_t K, size_t W,
                          size_t H, size_t batch);
