#include "optimizer/adam.hpp"
#include "cpu/adam.hpp"
#include "cuda/optimizer.hpp"

void Adam::step() {

    // Initialize m and v if they are empty
    if (m.empty()) {
        m.resize(params.size());
        v.resize(params.size());
        for (size_t i = 0; i < params.size(); ++i) {
            // The moments live on the device of their parameter.
            m[i] = std::make_shared<Tensor>(params[i]->shape(), false, params[i]->device());
            v[i] = std::make_shared<Tensor>(params[i]->shape(), false, params[i]->device());
        }
    }

    // Bias correction: m and v start at zero, so after t steps they are
    // scaled down by (1 - beta^t). Dividing by it gives unbiased estimates
    // m_hat = m / (1 - beta1^t) and v_hat = v / (1 - beta2^t). Without it the
    // first updates are several times larger than learning_rate (about 3x at
    // t = 1 with the default betas), because v is biased towards zero much
    // longer than m. The factors are the same for every element, so they are
    // computed once per step.
    ++t;
    const float bias_correction1 = 1.0f - std::pow(beta1, static_cast<float>(t));
    const float bias_correction2 = 1.0f - std::pow(beta2, static_cast<float>(t));
    const float step_size = learning_rate / bias_correction1;
    const float sqrt_bias_correction2 = std::sqrt(bias_correction2);

    for (auto const &param : params) {
        auto &grad = param->get_grad();
        if (grad == nullptr) {
            throw std::runtime_error("Adam optimizer: gradient is null for a parameter");
        }

        size_t index = &param - &params[0]; // Get the index of the current parameter
        auto &m_t = m[index];
        auto &v_t = v[index];

        if (param->device() == Device::CUDA) {
            if (grad->device() != Device::CUDA || m_t->device() != Device::CUDA) {
                throw std::runtime_error("Adam optimizer: parameter, gradient and moments are on different devices");
            }
            cuda_adam_step(grad->data(), param->data(), m_t->data(), v_t->data(), param->size(), beta1, beta2, step_size, sqrt_bias_correction2,
                           epsilon);
        } else {
            cpu_adam_step(grad->data(), param->data(), m_t->data(), v_t->data(), param->size(), beta1, beta2, step_size, sqrt_bias_correction2,
                          epsilon);
        }
    }
}