#include "ops/mse.hpp"
#include "cpu/mse.hpp"
#include <stdexcept>

std::shared_ptr<Tensor> MseOp::forward() {
    if (o_inputs.size() != 2) {
        throw std::invalid_argument("MseOp expects exactly two input tensors");
    }

    auto &predicted = o_inputs[0];
    auto &target = o_inputs[1];

    if (predicted == nullptr || target == nullptr) {
        throw std::invalid_argument("Input tensors must not be null");
    }

    if (predicted->shape() != target->shape()) {
        throw std::invalid_argument("Predicted and target tensors must have the same shape");
    }

    vector<size_t> shape = predicted->shape();

    if (shape.empty()) {
        throw std::invalid_argument("Input tensors must have at least 1 dimension");
    }

    size_t column_number = shape.back();

    if (column_number == 0) {
        throw std::invalid_argument("The last dimension must be non-zero");
    }

    vector<size_t> loss_shape = shape;
    loss_shape.back() = 1;
    Tensor loss(loss_shape);

    size_t operation_number = predicted->size() / column_number;

    cpu_mse(predicted->data(), target->data(), loss.data(), operation_number, column_number);

    auto output = std::make_shared<Tensor>(loss);

    if (predicted->requires_grad() || target->requires_grad()) {
        output->set_requires_grad(true);
        output->set_operation(shared_from_this());
    }
    return output;
}

void MseOp::backward(std::shared_ptr<Tensor> grad) const {
    if (grad == nullptr) {
        throw std::invalid_argument("Gradient tensor must not be null");
    }

    if (o_inputs.size() != 2) {
        throw std::invalid_argument("MseOp expects exactly two input tensors");
    }

    auto &predicted = o_inputs[0];
    auto &target = o_inputs[1];

    if (predicted == nullptr || target == nullptr) {
        throw std::invalid_argument("Input tensors must not be null");
    }

    if (predicted->shape() != target->shape()) {
        throw std::invalid_argument("Predicted and target tensors must have the same shape");
    }

    vector<size_t> shape = predicted->shape();

    if (shape.empty()) {
        throw std::invalid_argument("Input tensors must have at least 1 dimension");
    }

    size_t column_number = shape.back();

    if (column_number == 0) {
        throw std::invalid_argument("The last dimension must be non-zero");
    }

    if (predicted->get_grad() == nullptr) {
        predicted->set_grad(std::make_shared<Tensor>(shape));
    }

    size_t operation_number = predicted->size() / column_number;

    cpu_mse_backward(predicted->data(), target->data(), grad->data(), predicted->get_grad()->data(), operation_number, column_number);
}