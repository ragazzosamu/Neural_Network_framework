#include "cpu/matmul.hpp"
#include <algorithm>

#ifdef NN_USE_OPENBLAS
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <cblas.h>
#endif

// Given a flat batch index `i` (0..number_of_batches-1) and the output's batch shape,
// decomposes `i` back into per-dimension coordinates (row-major, starting from the
// last batch dimension) and uses them, together with each tensor's broadcast strides,
// to compute the memory offset of that batch's matrix in A, B and the output.
static void broadcast_offsets(size_t i, const std::vector<size_t> &outShape, const std::vector<size_t> &stridesA, const std::vector<size_t> &stridesB,
                              const std::vector<size_t> &stridesOutput, size_t &offsetA, size_t &offsetB, size_t &offsetOutput) {
    size_t maxRank = outShape.size();
    size_t temp = i;
    offsetA = 0;
    offsetB = 0;
    offsetOutput = 0;

    // Only the batch dimensions (everything except the last two, which are the
    // actual matrix rows/columns) are decomposed here.
    for (size_t d = 0; d < maxRank - 2; ++d) {
        size_t coord = temp % outShape[maxRank - d - 3];
        temp = temp / outShape[maxRank - d - 3];

        offsetA += coord * stridesA[maxRank - d - 3];
        offsetB += coord * stridesB[maxRank - d - 3];
        offsetOutput += coord * stridesOutput[maxRank - d - 3];
    }
}

#ifndef NN_USE_OPENBLAS
// Plain-loop C = A @ B on contiguous matrices, used when OpenBLAS is not
// available. Same i -> k -> j order as cpu_matmul_broadcast(): the inner loop
// walks a row of B and a row of C, both consecutive in memory.
static void matmul_loops(const float *a, const float *b, float *c, size_t M, size_t N, size_t K) {
    for (size_t i = 0; i < M; ++i) {
        float *row_c = c + i * N;
        std::fill(row_c, row_c + N, 0.0f);

        for (size_t k = 0; k < K; ++k) {
            const float valA = a[i * K + k];
            const float *row_b = b + k * N;

            for (size_t j = 0; j < N; ++j) {
                row_c[j] += valA * row_b[j];
            }
        }
    }
}

// Plain-loop backward of matmul_loops(), same loops as
// cpu_matmul_broadcast_backward(): grad_a += grad @ B^T, grad_b += A^T @ grad.
static void matmul_backward_loops(const float *a, const float *b, const float *grad, float *grad_a, float *grad_b, size_t M, size_t N, size_t K) {
    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < K; ++j) {
            const float valA = a[i * K + j];

            float acc = 0.0f;
            for (size_t k = 0; k < N; ++k) {
                const float valgrad = grad[i * N + k];

                grad_b[j * N + k] += valA * valgrad;
                acc += valgrad * b[j * N + k];
            }

            grad_a[i * K + j] += acc;
        }
    }
}
#endif

void cpu_matmul(const float *a, const float *b, float *c, size_t M, size_t N, size_t K) {
#ifdef NN_USE_OPENBLAS
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, static_cast<int>(M), static_cast<int>(N), static_cast<int>(K), 1.0f, a,
                static_cast<int>(K), b, static_cast<int>(N), 0.0f, c, static_cast<int>(N));
#else
    matmul_loops(a, b, c, M, N, K);
#endif
}

void cpu_matmul_batched(const float *a, const float *b, float *c, size_t batch, size_t M, size_t N, size_t K) {
    for (size_t index = 0; index < batch; ++index) {
        const float *batch_b = b + index * K * N;
        float *batch_c = c + index * M * N;
        cpu_matmul(a, batch_b, batch_c, M, N, K);
    }
}

void cpu_matmul_broadcast(const float *a, const float *b, float *c, const std::vector<size_t> &out_shape, size_t K, const std::vector<size_t> &strides_a,
                          const std::vector<size_t> &strides_b, const std::vector<size_t> &strides_c) {
    const size_t maxRank = out_shape.size();

    size_t output_size = 1;
    for (size_t dim : out_shape) {
        output_size *= dim;
    }

    // Original (non-broadcast) strides: needed to know the real step size in memory
    // when moving along the row/column of the actual matrices (not the broadcast view).
    size_t A_column_number = K;
    size_t A_row_number = out_shape[maxRank - 2];
    size_t B_column_number = out_shape[maxRank - 1];

    size_t stride_column_A = strides_a[maxRank - 1];
    size_t stride_row_A = strides_a[maxRank - 2];

    size_t stride_column_B = strides_b[maxRank - 1];
    size_t stride_row_B = strides_b[maxRank - 2];

    size_t stride_column_output = strides_c[maxRank - 1];
    size_t stride_row_output = strides_c[maxRank - 2];

    // Total number of matrices (batches) to multiply.
    size_t iteration_number = output_size / (A_row_number * B_column_number);

    for (size_t batch = 0; batch < iteration_number; ++batch) {

        size_t offsetA, offsetB, offsetOutput;
        broadcast_offsets(batch, out_shape, strides_a, strides_b, strides_c, offsetA, offsetB, offsetOutput);
        // offsetA/offsetB/offsetOutput now point to the first element of the
        // current batch's matrices.

        for (size_t i = 0; i < A_row_number; ++i) {
            // Row-only parts of the offsets, hoisted out of the k loop since they
            // don't depend on k.
            size_t row_offset_A = offsetA + i * stride_row_A;
            size_t row_offset_output = offsetOutput + i * stride_row_output;

            for (size_t k = 0; k < A_column_number; ++k) {
                float valA = a[row_offset_A + k * stride_column_A];
                // valA is loaded once and reused for every j below, since this single
                // A element contributes to every element of output row i for this k.

                // Column-only part of B's offset (w.r.t. k), hoisted out of the j loop.
                size_t col_offset_B = offsetB + k * stride_row_B;

                for (size_t j = 0; j < B_column_number; ++j) {
                    float value = valA * b[col_offset_B + j * stride_column_B];
                    size_t output_index = row_offset_output + j * stride_column_output;
                    c[output_index] += value;
                }
            }
        }
    }
}

// Approach 1 ("sol1"), deprecated: functionally correct, but too slow.
/*
stridesA[maxRank - 1] = 0;
stridesB[maxRank - 2] = 0;

for (size_t i = 0; i < output_size; ++i) {
    size_t offsetA, offsetB;
    broadcast_offsets(i, shapeOutput, stridesA, stridesB, offsetA, offsetB);

    size_t operation_numbers = shapeA[maxRank - 1];
    float value = 0;

    // Deprecated: fewer nested loops, but memory accesses jump around non-contiguously,
    // which hurts cache locality.
    for (size_t j = 0; j < operation_numbers; ++j) {
        // Use the original column stride of A and row stride of B to compute the dot product.
        value += (offsetA + j * tensorA->strides()[maxRank - 1]) *
                 (offsetB + j * tensorB->strides()[maxRank - 2]);
    }

    output.data()[i] = value;
}
*/

void cpu_matmul_backward(const float *a, const float *b, const float *grad, float *grad_a, float *grad_b, size_t M, size_t N, size_t K) {
#ifdef NN_USE_OPENBLAS
    const int rowsA = static_cast<int>(M);
    const int inner = static_cast<int>(K);
    const int columnsB = static_cast<int>(N);

    // dA += dC @ B^T
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, rowsA, inner, columnsB, 1.0f, grad, columnsB, b, columnsB, 1.0f, grad_a, inner);

    // dB += A^T @ dC
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, inner, columnsB, rowsA, 1.0f, a, inner, grad, columnsB, 1.0f, grad_b, columnsB);
#else
    matmul_backward_loops(a, b, grad, grad_a, grad_b, M, N, K);
#endif
}

void cpu_matmul_batched_backward(const float *a, const float *b, const float *grad, float *grad_a, float *grad_b, size_t batch, size_t M, size_t N,
                                 size_t K) {
    for (size_t index = 0; index < batch; ++index) {
        const float *batch_b = b + index * K * N;
        const float *batch_grad = grad + index * M * N;
        float *batch_grad_b = grad_b + index * K * N;

        // dA is shared by the whole batch, so every batch accumulates into it;
        // dB[batch] only receives the contribution of its own batch.
        cpu_matmul_backward(a, batch_b, batch_grad, grad_a, batch_grad_b, M, N, K);
    }
}

void cpu_matmul_broadcast_backward(const float *a, const float *b, const float *grad, float *grad_a, float *grad_b, const std::vector<size_t> &grad_shape,
                                   size_t K, const std::vector<size_t> &strides_a, const std::vector<size_t> &strides_b,
                                   const std::vector<size_t> &strides_grad, const std::vector<size_t> &strides_grad_a,
                                   const std::vector<size_t> &strides_grad_b) {
    const size_t maxRank = grad_shape.size();

    size_t grad_size = 1;
    for (size_t dim : grad_shape) {
        grad_size *= dim;
    }

    // Original (non-broadcast) strides: the real step size in memory for each matrix.
    size_t B_row_number = K;
    size_t grad_column_number = grad_shape[maxRank - 1];
    size_t grad_row_number = grad_shape[maxRank - 2];

    size_t stride_column_A = strides_a[maxRank - 1];
    size_t stride_row_A = strides_a[maxRank - 2];

    size_t stride_column_B = strides_b[maxRank - 1];
    size_t stride_row_B = strides_b[maxRank - 2];

    size_t stride_column_gradA = strides_grad_a[maxRank - 1];
    size_t stride_row_gradA = strides_grad_a[maxRank - 2];

    size_t stride_column_gradB = strides_grad_b[maxRank - 1];
    size_t stride_row_gradB = strides_grad_b[maxRank - 2];

    size_t stride_column_grad = strides_grad[maxRank - 1];
    size_t stride_row_grad = strides_grad[maxRank - 2];

    // Total number of matrices (batches).
    size_t iteration_number = grad_size / (grad_row_number * grad_column_number);

    for (size_t batch = 0; batch < iteration_number; ++batch) {
        size_t offsetA, offsetB, offsetgrad;
        broadcast_offsets(batch, grad_shape, strides_a, strides_b, strides_grad, offsetA, offsetB, offsetgrad);
        size_t offsetGradA, offsetGradB, unused;
        broadcast_offsets(batch, grad_shape, strides_grad_a, strides_grad_b, strides_grad, offsetGradA, offsetGradB, unused);

        for (size_t i = 0; i < grad_row_number; ++i) {
            // Row-only parts of the offsets, hoisted out of the k loop since they
            // don't depend on k.
            size_t row_offset_A = offsetA + i * stride_row_A;
            size_t row_offset_gradA = offsetGradA + i * stride_row_gradA;
            size_t row_offset_grad = offsetgrad + i * stride_row_grad;

            for (size_t j = 0; j < B_row_number; ++j) {
                float valA = a[row_offset_A + j * stride_column_A];
                size_t row_offset_B = offsetB + j * stride_row_B;
                size_t row_offset_gradB = offsetGradB + j * stride_row_gradB;

                float acc = 0.0f;
                // For this row i of the gradient, loop over each row j of B (equivalently, each
                // column of B^T). For every j, scanning along k both scatters the corresponding
                // contribution into dB, one element at a time, and simultaneously accumulates
                // the running dot-product sum that becomes dA[i,j].
                for (size_t k = 0; k < grad_column_number; ++k) {
                    float valgrad = grad[row_offset_grad + k * stride_column_grad];

                    grad_b[row_offset_gradB + k * stride_column_gradB] += valA * valgrad;
                    acc += valgrad * b[row_offset_B + k * stride_column_B];
                }

                grad_a[row_offset_gradA + j * stride_column_gradA] += acc;
            }
        }
    }
}
