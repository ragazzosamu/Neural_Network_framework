#include "cuda/mean.hpp"
#include "utils.cuh"

// Sum of n values by many threads, without a race on the result:
// 1. every thread adds up its elements of the grid-stride loop in a register;
// 2. the 32 threads of each warp combine their sums with warp_sum();
// 3. the first thread of each warp writes the warp's sum to shared memory, and
//    the first warp of the block combines those 8 sums;
// 4. one thread per block adds the block's sum (already divided by n) to the
//    result with atomicAdd: one atomic per block instead of one per element.
static __global__ void mean_kernel(const float *in, float *out, size_t n) {
    __shared__ float warp_sums[BLOCK_SIZE / WARP_SIZE];

    float sum = 0.0f;
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (; i < n; i += stride) {
        sum += in[i];
    }

    // No thread returns early: every thread of the block must reach
    // warp_sum() and __syncthreads(). Threads with no element just add 0.
    sum = warp_sum(sum);

    const unsigned int lane = threadIdx.x % WARP_SIZE;
    const unsigned int warp = threadIdx.x / WARP_SIZE;
    if (lane == 0) {
        warp_sums[warp] = sum;
    }
    // Wait until every warp of the block has written its sum.
    __syncthreads();

    if (warp == 0) {
        sum = (lane < BLOCK_SIZE / WARP_SIZE) ? warp_sums[lane] : 0.0f;
        sum = warp_sum(sum);
        if (lane == 0) {
            atomicAdd(out, sum / static_cast<float>(n));
        }
    }
}

static __global__ void mean_backward_kernel(const float *grad, float *grad_in, size_t n) {
    // Every thread reads the same grad[0]: one sector, broadcast to the warp.
    const float grad_value = grad[0] / static_cast<float>(n);

    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (; i < n; i += stride) {
        grad_in[i] += grad_value;
    }
}

void cuda_mean(const float *in, float *out, size_t n) {
    if (n == 0) {
        return;
    }

    // The blocks add into out[0], so it must start from 0.
    cuda_memset_zero(out, 1);

    static const unsigned int blocks_limit = max_blocks(mean_kernel);
    const unsigned int blocks = block_counting(n, blocks_limit);
    mean_kernel<<<blocks, BLOCK_SIZE>>>(in, out, n);
    check(cudaGetLastError(), "mean_kernel launch");
}

void cuda_mean_backward(const float *grad, float *grad_in, size_t n) {
    if (n == 0) {
        return;
    }

    static const unsigned int blocks_limit = max_blocks(mean_backward_kernel);
    const unsigned int blocks = block_counting(n, blocks_limit);
    mean_backward_kernel<<<blocks, BLOCK_SIZE>>>(grad, grad_in, n);
    check(cudaGetLastError(), "mean_backward_kernel launch");
}
