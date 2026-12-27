#include "cuda/matmul.hpp"
#include "utils.cuh"
#include <climits>
#include <cublas_v2.h>
#include <stdexcept>
#include <string>

// Matrix products on the GPU with cuBLAS (cublasSgemm / cublasSgemmStridedBatched).
//
// cuBLAS stores matrices column-major, the framework row-major. A row-major
// R x C matrix is, in memory, the column-major C x R matrix, i.e. its
// transpose. So the row-major X = P @ Q is computed as the column-major
// X^T = Q^T @ P^T: same buffers, with the two operands swapped.

static void check_cublas(cublasStatus_t status, const char *what) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(what) + " failed with cuBLAS status " + std::to_string(static_cast<int>(status)));
    }
}

// One cuBLAS handle for the whole program, created on first use (creating it
// is expensive). It is never destroyed: at exit the CUDA runtime may already
// be unloaded.
static cublasHandle_t cublas_handle() {
    static const cublasHandle_t handle = [] {
        cublasHandle_t h;
        check_cublas(cublasCreate(&h), "cublasCreate");
        return h;
    }();
    return handle;
}

// cuBLAS takes the sizes as int.
static int to_int(size_t value) {
    if (value > static_cast<size_t>(INT_MAX)) {
        throw std::invalid_argument("cuda_matmul: matrix dimension too large for cuBLAS");
    }
    return static_cast<int>(value);
}

void cuda_matmul(float *a, float *b, float *c, size_t B_size_a, size_t B_size_b, size_t K, size_t W, size_t H, size_t batch) {
    if (H == 0 || W == 0 || batch == 0) {
        return;
    }
    // With K == 0 every element of C is an empty sum (cuBLAS would also reject
    // the leading dimension K = 0 of A).
    if (K == 0) {
        cuda_memset_zero(c, batch * H * W);
        return;
    }

    const float one = 1.0f;
    const float zero = 0.0f;

    // Row-major C (H x W) = A (H x K) @ B (K x W), i.e. column-major
    // C^T (W x H) = B^T (W x K) @ A^T (K x H). A batch stride of 0 (the
    // shared weights of Conv2D) makes every matrix of the batch use the same A.
    check_cublas(cublasSgemmStridedBatched(cublas_handle(), CUBLAS_OP_N, CUBLAS_OP_N, to_int(W), to_int(H), to_int(K), &one, b, to_int(W),
                                           static_cast<long long>(B_size_b), a, to_int(K), static_cast<long long>(B_size_a), &zero, c, to_int(W),
                                           static_cast<long long>(H * W), to_int(batch)),
                 "cublasSgemmStridedBatched (matmul forward)");
}

void cuda_matmul_backward(float *a, float *b, float *grad_a, float *grad_b, float *grad_c, size_t B_size_a, size_t B_size_b, size_t K, size_t W,
                          size_t H, size_t batch) {
    // An empty matrix gives empty gradients, or gradients that receive 0.
    if (batch == 0 || H == 0 || W == 0 || K == 0) {
        return;
    }

    cublasHandle_t handle = cublas_handle();
    const float one = 1.0f;
    const long long B_size_c = static_cast<long long>(H * W);

    // grad_A (H x K) += grad_C (H x W) @ B^T, i.e. column-major
    // grad_A^T (K x H) = B (K x W) @ grad_C^T (W x H): B is read transposed
    // (op T on the column-major W x K matrix that its buffer is).
    // beta = 1: the gradient is accumulated, not overwritten.
    if (B_size_a != 0 || batch == 1) {
        check_cublas(cublasSgemmStridedBatched(handle, CUBLAS_OP_T, CUBLAS_OP_N, to_int(K), to_int(H), to_int(W), &one, b, to_int(W),
                                               static_cast<long long>(B_size_b), grad_c, to_int(W), B_size_c, &one, grad_a, to_int(K),
                                               static_cast<long long>(B_size_a), to_int(batch)),
                     "cublasSgemmStridedBatched (grad_A)");
    } else {
        // A is shared by the whole batch, so grad_A is the sum of the
        // contributions of all the matrices. One call per batch, each adding
        // into the same grad_A: calls on the same stream run one after the
        // other, so they never write grad_A at the same time.
        for (size_t z = 0; z < batch; ++z) {
            check_cublas(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, to_int(K), to_int(H), to_int(W), &one, b + z * B_size_b, to_int(W),
                                     grad_c + z * H * W, to_int(W), &one, grad_a, to_int(K)),
                         "cublasSgemm (grad_A, shared A)");
        }
    }

    // grad_B (K x W) += A^T @ grad_C (H x W), i.e. column-major
    // grad_B^T (W x K) = grad_C^T (W x H) @ A (H x K): A is read transposed.
    if (B_size_b != 0 || batch == 1) {
        check_cublas(cublasSgemmStridedBatched(handle, CUBLAS_OP_N, CUBLAS_OP_T, to_int(W), to_int(K), to_int(H), &one, grad_c, to_int(W), B_size_c, a,
                                               to_int(K), static_cast<long long>(B_size_a), &one, grad_b, to_int(W), static_cast<long long>(B_size_b),
                                               to_int(batch)),
                     "cublasSgemmStridedBatched (grad_B)");
    } else {
        // B shared by the whole batch: same as grad_A above.
        for (size_t z = 0; z < batch; ++z) {
            check_cublas(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_T, to_int(W), to_int(K), to_int(H), &one, grad_c + z * H * W, to_int(W),
                                     a + z * B_size_a, to_int(K), &one, grad_b, to_int(W)),
                         "cublasSgemm (grad_B, shared B)");
        }
    }
}
