#include "cuda/matmul.hpp"
#include "utils.cuh"

// Naive batched C = A @ B: one thread per element of C.
//
// For every batch z:  C[z] (H x W) = A[z] (H x K) @ B[z] (K x W), all row-major.
//
// Launch layout:
// - 2D blocks (e.g. 16 x 16): x -> column j of C, y -> row i of C. The threads
//   of a warp have consecutive columns, so at every k they read consecutive
//   elements of B and, at the end, write consecutive elements of C (coalesced);
//   they all read the same element of A (broadcast).
// - gridDim.z = number of batches, with blockDim.z = 1: every block works on a
//   single matrix of the batch, chosen by blockIdx.z.
//
// B_size_a / B_size_b: floats between two consecutive matrices of A / B in
// the batch. 0 means "the same matrix for every batch" (e.g. the shared
// weights of Conv2D: A = [H, K], B = [batch, K, W]). C is never shared, so its
// batch size is always H * W.
__global__ void matmul_kernel(float *a, float *b, float *c, size_t B_size_a, size_t B_size_b, size_t K, size_t W, size_t H) {
    // Row and column of C computed by this thread, and its matrix in the batch.
    size_t i = blockIdx.y * blockDim.y + threadIdx.y;
    size_t j = blockIdx.x * blockDim.x + threadIdx.x;
    size_t z = blockIdx.z * blockDim.z + threadIdx.z;

    // The blocks are launched whole, so the last ones on x and y can have
    // threads outside C: they must neither read nor write anything.
    if (i >= H || j >= W) {
        return;
    }

    // Start of matrix z of A, B and C: computed once here instead of at every
    // iteration of the loop.
    const size_t B_size_c = H * W;
    const size_t offset_a = z * B_size_a;
    const size_t offset_b = z * B_size_b;
    const size_t offset_c = z * B_size_c;

    // Dot product of row i of A and column j of B, accumulated in a register:
    // C is written only once, at the end.
    float sum = 0.0f;
    for (size_t k = 0; k < K; ++k) {
        // A[i][k] = a[i * K + k] (rows of K elements), B[k][j] = b[k * W + j] (rows of W elements).
        sum += a[offset_a + i * K + k] * b[offset_b + j + k * W];
    }

    // C[i][j], in a matrix of W columns.
    c[offset_c + i * W + j] = sum;
}

// Backward of matmul_kernel. `grad` selects which gradient this launch
// computes; it is the same for every thread of a launch, so the if below never
// splits a warp:
// - grad = true:  grad_A[z] += grad_C[z] @ B[z]^T   (H x K, loop over j)
// - grad = false: grad_B[z] += A[z]^T @ grad_C[z]   (K x W, loop over i)
// As in the forward, every thread owns one cell of the gradient it computes,
// so no atomics are needed. The gradients are accumulated (+=), not overwritten.
//
// A gradient shared by the whole batch (B_size_a or B_size_b == 0, e.g. the
// weights of Conv2D) is the sum over all the matrices of the batch: threads in
// different layers of the grid would write the same cell, so the launcher uses
// a single layer and every thread also loops over the batch.
__global__ void matmul_backward_kernel(float *a, float *b, float *grad_a, float *grad_b, float *grad_c, bool grad, size_t B_size_a, size_t B_size_b,
                                       size_t K, size_t W, size_t H, size_t batch) {
    const size_t B_size_c = H * W;

    if (grad) {
        // grad_A[i][k]: x -> column k, y -> row i.
        size_t i = blockIdx.y * blockDim.y + threadIdx.y;
        size_t k = blockIdx.x * blockDim.x + threadIdx.x;

        if (i >= H || k >= K) {
            return;
        }

        // Matrices of the batch summed by this thread: the one of its layer, or
        // all of them when grad_A is shared (then there is one layer, blockIdx.z = 0).
        const size_t z_first = blockIdx.z;
        const size_t z_end = (B_size_a == 0) ? batch : z_first + 1;

        float sum = 0.0f;
        for (size_t z = z_first; z < z_end; ++z) {
            const size_t offset_b = z * B_size_b;
            const size_t offset_c = z * B_size_c;
            // grad_C[i][j] * B^T[j][k], with B^T[j][k] = B[k][j] = b[k * W + j].
            // Consecutive k in a warp are different rows of B: one sector per k
            // (not coalesced), but each sector also serves the next 8 values of j.
            for (size_t j = 0; j < W; ++j) {
                sum += grad_c[offset_c + i * W + j] * b[offset_b + k * W + j];
            }
        }
        grad_a[z_first * B_size_a + i * K + k] += sum;

    } else {
        // grad_B[k][j]: x -> column j, y -> row k.
        size_t k = blockIdx.y * blockDim.y + threadIdx.y;
        size_t j = blockIdx.x * blockDim.x + threadIdx.x;

        if (k >= K || j >= W) {
            return;
        }

        // Same as above, for a grad_B shared by the whole batch.
        const size_t z_first = blockIdx.z;
        const size_t z_end = (B_size_b == 0) ? batch : z_first + 1;

        float sum = 0.0f;
        for (size_t z = z_first; z < z_end; ++z) {
            const size_t offset_a = z * B_size_a;
            const size_t offset_c = z * B_size_c;
            // A^T[k][i] * grad_C[i][j], with A^T[k][i] = A[i][k] = a[i * K + k].
            // Consecutive j in a warp read consecutive elements of grad_C
            // (coalesced); A[i][k] is the same for half a warp (broadcast).
            for (size_t i = 0; i < H; ++i) {
                sum += grad_c[offset_c + i * W + j] * a[offset_a + i * K + k];
            }
        }
        grad_b[z_first * B_size_b + k * W + j] += sum;
    }
}

// Side of the 2D thread blocks: 16 x 16 = 256 threads, i.e. 8 warps, each
// warp covering 2 rows of 16 consecutive columns of C.
constexpr unsigned int MATMUL_BLOCK_SIDE = 16;

void cuda_matmul(float *a, float *b, float *c, size_t B_size_a, size_t B_size_b, size_t K, size_t W, size_t H, size_t batch) {
    // Nothing to compute, and a grid with a 0 dimension would be an invalid launch.
    // (K == 0 is fine: every thread writes 0.)
    if (H == 0 || W == 0 || batch == 0) {
        return;
    }

    // One thread per element of C and no grid-stride loop: every thread already
    // does K multiply-adds, so the cost of starting a block is negligible, and
    // the hardware queues the blocks that do not fit on the SMs. That is also
    // why max_blocks() / block_counting() are not used here.
    //
    // The blocks tile C: W / 16 of them along x (columns) and H / 16 along y
    // (rows), both rounded up so that the last, partial ones are counted too;
    // their threads outside C exit at the bounds check of the kernel.
    // One layer of blocks per matrix of the batch, along z.
    const size_t blocks_x = (W + MATMUL_BLOCK_SIDE - 1) / MATMUL_BLOCK_SIDE;
    const size_t blocks_y = (H + MATMUL_BLOCK_SIDE - 1) / MATMUL_BLOCK_SIDE;

    const dim3 block(MATMUL_BLOCK_SIDE, MATMUL_BLOCK_SIDE);
    const dim3 grid(static_cast<unsigned int>(blocks_x), static_cast<unsigned int>(blocks_y), static_cast<unsigned int>(batch));

    matmul_kernel<<<grid, block>>>(a, b, c, B_size_a, B_size_b, K, W, H);
    check(cudaGetLastError(), "matmul_kernel launch");
}

void cuda_matmul_backward(float *a, float *b, float *grad_a, float *grad_b, float *grad_c, size_t B_size_a, size_t B_size_b, size_t K, size_t W,
                          size_t H, size_t batch) {
    if (batch == 0) {
        return;
    }

    const dim3 block(MATMUL_BLOCK_SIDE, MATMUL_BLOCK_SIDE);

    // Pass 1: grad_A (H x K): K / 16 blocks along x, H / 16 along y, rounded
    // up as in cuda_matmul. One layer per batch, or a single layer if A is
    // shared by the whole batch (the kernel then sums over the batch).
    if (H != 0 && K != 0) {
        const size_t blocks_x = (K + MATMUL_BLOCK_SIDE - 1) / MATMUL_BLOCK_SIDE;
        const size_t blocks_y = (H + MATMUL_BLOCK_SIDE - 1) / MATMUL_BLOCK_SIDE;
        const size_t layers = (B_size_a == 0) ? 1 : batch;
        const dim3 grid(static_cast<unsigned int>(blocks_x), static_cast<unsigned int>(blocks_y), static_cast<unsigned int>(layers));

        matmul_backward_kernel<<<grid, block>>>(a, b, grad_a, grad_b, grad_c, true, B_size_a, B_size_b, K, W, H, batch);
        check(cudaGetLastError(), "matmul_backward_kernel (grad_A) launch");
    }

    // Pass 2: grad_B (K x W): W / 16 blocks along x, K / 16 along y, same rule
    // for the layers with B_size_b. The two passes write different buffers and
    // only read a, b and grad_c, so their order does not matter.
    if (K != 0 && W != 0) {
        const size_t blocks_x = (W + MATMUL_BLOCK_SIDE - 1) / MATMUL_BLOCK_SIDE;
        const size_t blocks_y = (K + MATMUL_BLOCK_SIDE - 1) / MATMUL_BLOCK_SIDE;
        const size_t layers = (B_size_b == 0) ? 1 : batch;
        const dim3 grid(static_cast<unsigned int>(blocks_x), static_cast<unsigned int>(blocks_y), static_cast<unsigned int>(layers));

        matmul_backward_kernel<<<grid, block>>>(a, b, grad_a, grad_b, grad_c, false, B_size_a, B_size_b, K, W, H, batch);
        check(cudaGetLastError(), "matmul_backward_kernel (grad_B) launch");
    }
}
