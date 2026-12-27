#include "cuda/elementwise.hpp"
#include "utils.cuh"

// Grid-stride loops over the n elements, as in matadd.cu.

static __global__ void accumulate_kernel(const float *src, float *dst, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (; i < n; i += stride) {
        dst[i] += src[i];
    }
}

void cuda_copy(const float *src, float *dst, size_t n) {
    // A plain copy between two GPU buffers: cudaMemcpy already does it at full
    // bandwidth, no kernel needed.
    if (n == 0) {
        return;
    }
    cuda_copy_gpu_to_gpu(dst, src, n);
}

void cuda_accumulate(const float *src, float *dst, size_t n) {
    if (n == 0) {
        return;
    }

    static const unsigned int blocks_limit = max_blocks(accumulate_kernel);
    const unsigned int blocks = block_counting(n, blocks_limit);
    accumulate_kernel<<<blocks, BLOCK_SIZE>>>(src, dst, n);
    check(cudaGetLastError(), "accumulate_kernel launch");
}
