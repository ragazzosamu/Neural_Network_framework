#include "cuda/memory.hpp"
#include "utils.cuh"
#include <cuda_runtime.h>

// memory managment of the gpu. additional layer

// Asks the driver how many GPUs there are. A failure here (e.g. no driver)
// is not an error for the program: it just means CUDA is not available.
static bool query_cuda_available() {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess) {
        // Clear the error, otherwise a later cudaGetLastError() would return it.
        cudaGetLastError();
        return false;
    }
    return count > 0;
}

bool cuda_is_available() {
    // static: initialized only on the first call, then the cached value is returned.
    static const bool available = query_cuda_available();
    return available;
}

// Asks the driver how many SMs the current GPU has.
static int query_sm_count() {
    int device = 0;
    check(cudaGetDevice(&device), "cudaGetDevice");
    int count = 0;
    check(cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device), "cudaDeviceGetAttribute");
    return count;
}

int cuda_sm_count() {
    // Same caching as cuda_is_available(): the SM count never changes.
    static const int count = query_sm_count();
    return count;
}

float *cuda_alloc(size_t n) {
    float *p = nullptr;
    // &p: cudaMalloc writes the new device address into p.
    check(cudaMalloc(&p, sizeof(float) * n), "cudaMalloc");
    return p;
}

// No check(): this function is noexcept (it runs inside the shared_ptr deleter),
// so the error is ignored instead of thrown.
void cuda_free(float *p) noexcept { cudaFree(p); }

void cuda_memset_zero(float *p, size_t n) { check(cudaMemset(p, 0, sizeof(float) * n), "cudaMemset"); }

void cuda_copy_cpu_to_gpu(float *dst, const float *src, size_t n) {
    check(cudaMemcpy(dst, src, sizeof(float) * n, cudaMemcpyHostToDevice), "cudaMemcpy cpu->gpu");
}

void cuda_copy_gpu_to_cpu(float *dst, const float *src, size_t n) {
    check(cudaMemcpy(dst, src, sizeof(float) * n, cudaMemcpyDeviceToHost), "cudaMemcpy gpu->cpu");
}

void cuda_copy_gpu_to_gpu(float *dst, const float *src, size_t n) {
    check(cudaMemcpy(dst, src, sizeof(float) * n, cudaMemcpyDeviceToDevice), "cudaMemcpy gpu->gpu");
}

/*
__global__ void clone_kernel(float *dst, const float *src, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    for(; i < n)
}

void cuda_clone(float *dst, const float *src, size_t n) {
    static const unsigned int blocks_limit = max_blocks(clone_kernel);
    const unsigned int blocks = block_counting(n, blocks_limit);
}
    */
