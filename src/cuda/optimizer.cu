#include "cuda/optimizer.hpp"
#include "utils.cuh"

// Grid-stride loops over the n elements, as in matadd.cu: every element of a
// parameter is updated independently of the others.

static __global__ void sgd_step_kernel(const float *grad, float *param, size_t n, float learning_rate) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (; i < n; i += stride) {
        param[i] -= learning_rate * grad[i];
    }
}

static __global__ void adam_step_kernel(const float *grad, float *param, float *m, float *v, size_t n, float beta1, float beta2, float step_size,
                                        float sqrt_bias_correction2, float epsilon) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (; i < n; i += stride) {
        // The CPU kernel updates m and v in a first loop and param in a second
        // one; per element the operations are the same, so here they are done
        // in one pass (m, v and param are read and written once).
        const float g = grad[i];
        const float m_i = beta1 * m[i] + (1 - beta1) * g;
        const float v_i = beta2 * v[i] + (1 - beta2) * g * g;
        m[i] = m_i;
        v[i] = v_i;
        param[i] -= step_size * m_i / (sqrtf(v_i) / sqrt_bias_correction2 + epsilon);
    }
}

void cuda_sgd_step(const float *grad, float *param, size_t n, float learning_rate) {
    if (n == 0) {
        return;
    }

    static const unsigned int blocks_limit = max_blocks(sgd_step_kernel);
    const unsigned int blocks = block_counting(n, blocks_limit);
    sgd_step_kernel<<<blocks, BLOCK_SIZE>>>(grad, param, n, learning_rate);
    check(cudaGetLastError(), "sgd_step_kernel launch");
}

void cuda_adam_step(const float *grad, float *param, float *m, float *v, size_t n, float beta1, float beta2, float step_size,
                    float sqrt_bias_correction2, float epsilon) {
    if (n == 0) {
        return;
    }

    static const unsigned int blocks_limit = max_blocks(adam_step_kernel);
    const unsigned int blocks = block_counting(n, blocks_limit);
    adam_step_kernel<<<blocks, BLOCK_SIZE>>>(grad, param, m, v, n, beta1, beta2, step_size, sqrt_bias_correction2, epsilon);
    check(cudaGetLastError(), "adam_step_kernel launch");
}
