#pragma once
#include <cstddef>
#include <vector>

// CPU kernels of MatMulOp (C = A @ B). Implemented in src/cpu/matmul.cpp.
//
// The op validates the shapes, allocates the output and picks the kernel; the
// kernels only run the loops on raw buffers. Every pointer is a CPU buffer,
// contiguous and row-major unless stated otherwise. Sizes follow the cblas
// order: A is [M x K], B is [K x N], C is [M x N].
//
// With NN_USE_OPENBLAS the contiguous kernels (all except the broadcast ones)
// call cblas_sgemm; otherwise they run plain loops.

/// @brief C = A @ B. c is overwritten.
void cpu_matmul(const float *a, const float *b, float *c, size_t M, size_t N, size_t K);

/**
 * @brief Batched C = A @ B with the same A for every batch:
 *        A = [M, K], B = [batch, K, N], C = [batch, M, N]. c is overwritten.
 */
void cpu_matmul_batched(const float *a, const float *b, float *c, size_t batch, size_t M, size_t N, size_t K);

/**
 * @brief General C = A @ B, with broadcasting on every dimension except the
 *        last two (the matrix rows/columns). The product is ADDED to c, which
 *        is expected to be zero-initialized.
 *
 * @param out_shape Shape of C. Its last two entries are M and N.
 * @param K         Shared dimension (columns of A, rows of B).
 * @param strides_a Broadcast-adjusted strides of A (0 on every broadcast
 *                  batch axis), of size out_shape.size(). A may be a
 *                  non-contiguous view; the same holds for B.
 * @param strides_b Same, for B.
 * @param strides_c Same, for C.
 */
void cpu_matmul_broadcast(const float *a, const float *b, float *c, const std::vector<size_t> &out_shape, size_t K, const std::vector<size_t> &strides_a,
                          const std::vector<size_t> &strides_b, const std::vector<size_t> &strides_c);

/// @brief Backward of cpu_matmul(): grad_a += grad @ B^T, grad_b += A^T @ grad.
void cpu_matmul_backward(const float *a, const float *b, const float *grad, float *grad_a, float *grad_b, size_t M, size_t N, size_t K);

/**
 * @brief Backward of cpu_matmul_batched(): for every batch,
 *        grad_a += grad[batch] @ B[batch]^T (grad_a is shared by the whole batch)
 *        and grad_b[batch] += A^T @ grad[batch].
 */
void cpu_matmul_batched_backward(const float *a, const float *b, const float *grad, float *grad_a, float *grad_b, size_t batch, size_t M, size_t N,
                                 size_t K);

/**
 * @brief Backward of cpu_matmul_broadcast(): accumulates grad_a and grad_b.
 *
 * @param grad_shape Shape of grad (= shape of C). Its last two entries are M and N.
 * @param K          Shared dimension (columns of A, rows of B).
 * @param strides_a, strides_b, strides_grad, strides_grad_a, strides_grad_b
 *                   Broadcast-adjusted strides of each buffer, of size
 *                   grad_shape.size(). A and B are read through their own
 *                   strides; grad_a and grad_b are written through theirs.
 */
void cpu_matmul_broadcast_backward(const float *a, const float *b, const float *grad, float *grad_a, float *grad_b, const std::vector<size_t> &grad_shape,
                                   size_t K, const std::vector<size_t> &strides_a, const std::vector<size_t> &strides_b,
                                   const std::vector<size_t> &strides_grad, const std::vector<size_t> &strides_grad_a,
                                   const std::vector<size_t> &strides_grad_b);
