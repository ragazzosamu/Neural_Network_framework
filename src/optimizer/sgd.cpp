#include "optimizer/sgd.hpp"
#include "cpu/sgd.hpp"
#include "cuda/optimizer.hpp"

void SGD::step() {

    for (auto const &param : params) {
        auto &grad = param->get_grad();
        if (grad == nullptr) {
            throw std::runtime_error("SGD optimizer: gradient is null for a parameter");
        }

        if (param->device() == Device::CUDA) {
            // The kernel walks the buffers with a flat index: parameters and
            // their gradients are always allocated contiguous.
            if (grad->device() != Device::CUDA) {
                throw std::runtime_error("SGD optimizer: parameter and gradient are on different devices");
            }
            cuda_sgd_step(grad->data(), param->data(), param->size(), learning_rate);
        } else {
            cpu_sgd_step(grad->data(), param->data(), param->size(), learning_rate);
        }
    }
}