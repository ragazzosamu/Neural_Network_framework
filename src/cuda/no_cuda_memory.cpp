#include "cuda/memory.hpp"
#include <stdexcept>

// Compiled instead of memory.cu when the project is built without CUDA
// (NN_USE_CUDA=OFF): same functions, no GPU. cuda_is_available() is false, so
// default_device() picks the CPU and the GPU tests are skipped; creating a
// tensor on Device::CUDA throws.

[[noreturn]] static void no_cuda() { throw std::runtime_error("This build has no CUDA support (configure with -DNN_USE_CUDA=ON)"); }

bool cuda_is_available() { return false; }

int cuda_sm_count() { no_cuda(); }

float *cuda_alloc(size_t) { no_cuda(); }

// Called by the shared_ptr deleter of GPU buffers: never throws. Without CUDA
// there is no GPU buffer to free.
void cuda_free(float *) noexcept {}

void cuda_memset_zero(float *, size_t) { no_cuda(); }

void cuda_copy_cpu_to_gpu(float *, const float *, size_t) { no_cuda(); }

void cuda_copy_gpu_to_cpu(float *, const float *, size_t) { no_cuda(); }

void cuda_copy_gpu_to_gpu(float *, const float *, size_t) { no_cuda(); }
