#include "optimizer/sgd.hpp"
#include "cpu/sgd.hpp"

void SGD::step() {

    for (auto const &param : params) {
        auto &grad = param->get_grad();
        if (grad == nullptr) {
            throw std::runtime_error("SGD optimizer: gradient is null for a parameter");
        }

        cpu_sgd_step(grad->data(), param->data(), param->size(), learning_rate);
    }
}