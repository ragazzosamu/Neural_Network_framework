
#include "ops/mean.hpp"
#include "cpu/mean.hpp"
#include <stdexcept>

std::shared_ptr<Tensor> MeanOp::forward() {

    // Check that there is exactly one input.
    if (o_inputs.size() != 1) {
        throw std::invalid_argument("MeanOp expects exactly one input tensor");
    }

    auto &input_tensor = o_inputs[0];

    // Guard against null operands before dereferencing them below.
    if (input_tensor == nullptr) {
        throw std::invalid_argument("Input tensors must not be null");
    }

    size_t input_size = input_tensor->size();

    // Avoid dividing by zero on an empty tensor.
    if (input_size == 0) {
        throw std::invalid_argument("Input tensor must not be empty");
    }

    auto output = std::make_shared<Tensor>(std::vector<size_t>{1});
    cpu_mean(input_tensor->data(), output->data(), input_size);

    if (input_tensor->requires_grad()) {
        output->set_requires_grad(true);
        output->set_operation(shared_from_this());
    }

    return output;
}

void MeanOp::backward(std::shared_ptr<Tensor> grad) const {

    // Same input count check used in forward().
    if (o_inputs.size() != 1) {
        throw std::invalid_argument("MeanOp expects exactly one input tensor");
    }

    if (grad == nullptr) {
        throw std::invalid_argument("Gradient tensor must not be null");
    }

    auto &input_tensor = o_inputs[0];
    size_t input_size = input_tensor->size();

    if (input_tensor->get_grad() == nullptr) {
        input_tensor->set_grad(std::make_shared<Tensor>(input_tensor->shape()));
    }

    cpu_mean_backward(grad->data(), input_tensor->get_grad()->data(), input_size);
};