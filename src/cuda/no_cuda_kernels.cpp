#include "cuda/crossentropy.hpp"
#include "cuda/elementwise.hpp"
#include "cuda/im2col.hpp"
#include "cuda/matadd.hpp"
#include "cuda/matmul.hpp"
#include "cuda/mean.hpp"
#include "cuda/mse.hpp"
#include "cuda/optimizer.hpp"
#include "cuda/relu.hpp"
#include "cuda/softmax.hpp"
#include <stdexcept>

// Compiled instead of the .cu kernels when the project is built without CUDA
// (NN_USE_CUDA=OFF), so that the ops still link. None of these can be reached
// in practice: no tensor can be on Device::CUDA in such a build.
// When a CUDA launcher is added, add its stub here too.

[[noreturn]] static void no_cuda() { throw std::runtime_error("This build has no CUDA support (configure with -DNN_USE_CUDA=ON)"); }

void cuda_crossentropy(const float *, const float *, float *, size_t, size_t) { no_cuda(); }
void cuda_crossentropy_backward(const float *, const float *, const float *, float *, size_t, size_t) { no_cuda(); }

void cuda_copy(const float *, float *, size_t) { no_cuda(); }
void cuda_accumulate(const float *, float *, size_t) { no_cuda(); }

void cuda_im2col(const float *, float *, const Im2ColGeometry &) { no_cuda(); }
void cuda_im2col_backward(const float *, float *, const Im2ColGeometry &) { no_cuda(); }

void cuda_matadd(const float *, const float *, float *, size_t) { no_cuda(); }
void cuda_matadd_row_bias(const float *, const float *, float *, size_t, size_t) { no_cuda(); }
void cuda_matadd_channel(const float *, const float *, float *, size_t, size_t, size_t) { no_cuda(); }
void cuda_matadd_backward(const float *, float *, float *, size_t) { no_cuda(); }
void cuda_matadd_row_bias_backward(const float *, float *, float *, size_t, size_t) { no_cuda(); }
void cuda_matadd_channel_bias_backward(const float *, float *, float *, size_t, size_t, size_t) { no_cuda(); }

void cuda_matmul(float *, float *, float *, size_t, size_t, size_t, size_t, size_t, size_t) { no_cuda(); }
void cuda_matmul_backward(float *, float *, float *, float *, float *, size_t, size_t, size_t, size_t, size_t, size_t) { no_cuda(); }

void cuda_mean(const float *, float *, size_t) { no_cuda(); }
void cuda_mean_backward(const float *, float *, size_t) { no_cuda(); }

void cuda_mse(const float *, const float *, float *, size_t, size_t) { no_cuda(); }
void cuda_mse_backward(const float *, const float *, const float *, float *, size_t, size_t) { no_cuda(); }

void cuda_sgd_step(const float *, float *, size_t, float) { no_cuda(); }
void cuda_adam_step(const float *, float *, float *, float *, size_t, float, float, float, float, float) { no_cuda(); }

void cuda_relu(const float *, float *, size_t) { no_cuda(); }
void cuda_relu_backward(const float *, const float *, float *, size_t) { no_cuda(); }

void cuda_softmax(const float *, float *, size_t, size_t) { no_cuda(); }
void cuda_softmax_backward(const float *, const float *, float *, size_t, size_t) { no_cuda(); }
