#include "cuda/relu.hpp"
#include "utils.cuh"

// Grid-stride loops over the n elements, as in matadd.cu: thread i handles
// elements i, i + stride, i + 2 * stride, ...

static __global__ void relu_kernel(const float *in, float *out, size_t n) {
    // Global index of the thread: the block offset is needed, otherwise every
    // block would restart from element 0.
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    for (; i < n; i += stride) {
        // One instruction for every thread, so the warp is never split
        // (an if/else on the sign of in[i] would split it).
        out[i] = fmaxf(in[i], 0.0f);
    }
}

static __global__ void relu_backward_kernel(const float *in, const float *grad, float *grad_in, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    for (; i < n; i += stride) {
        // The derivative of relu is 1 where the input was positive and 0
        // elsewhere. The ternary is a select, not a branch: every thread runs
        // the same +=, adding either the gradient or 0. Adding 0 (instead of
        // writing 0) keeps what other uses of the input already accumulated.
        grad_in[i] += (in[i] > 0.0f) ? grad[i] : 0.0f;
    }
}

void cuda_relu(const float *in, float *out, size_t n) {
    // Nothing to do, and a launch with 0 blocks would be an error.
    if (n == 0) {
        return;
    }

    static const unsigned int blocks_limit = max_blocks(relu_kernel);
    const unsigned int blocks = block_counting(n, blocks_limit);
    relu_kernel<<<blocks, BLOCK_SIZE>>>(in, out, n);
    check(cudaGetLastError(), "relu_kernel launch");
}

void cuda_relu_backward(const float *in, const float *grad, float *grad_in, size_t n) {
    if (n == 0) {
        return;
    }

    static const unsigned int blocks_limit = max_blocks(relu_backward_kernel);
    const unsigned int blocks = block_counting(n, blocks_limit);
    relu_backward_kernel<<<blocks, BLOCK_SIZE>>>(in, grad, grad_in, n);
    check(cudaGetLastError(), "relu_backward_kernel launch");
}
