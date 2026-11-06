#include "ops/crossentropy.hpp"
#include "cpu/crossentropy.hpp"
#include <stdexcept>

// Computes, for each row, the cross-entropy loss = -sum_j(target_j * log(p_j))
// between the predicted distribution (o_inputs[0], typically a softmax
// output) and the target distribution (o_inputs[1], typically one-hot).
std::shared_ptr<Tensor> CrossEntropyOp::forward() {
    if (o_inputs.size() != 2) {
        throw std::invalid_argument("The number of inputs must be 2");
    }

    const auto &model_output = o_inputs[0];
    const auto &target = o_inputs[1];

    if (model_output == nullptr || target == nullptr) {
        throw std::invalid_argument("Input tensors must not be null");
    }

    if (model_output->shape() != target->shape()) {
        throw std::invalid_argument("Predicted and target tensors must have the same shape");
    }

    vector<size_t> shape = model_output->shape();

    // shape.back() below requires at least one dimension.
    if (shape.empty()) {
        throw std::invalid_argument("Input tensors must have at least 1 dimension");
    }

    size_t column_number = shape.back();

    // A zero-length row would make the division below undefined behaviour.
    if (column_number == 0) {
        throw std::invalid_argument("The last dimension must be non-zero");
    }

    // One loss value per row: same shape as the inputs, but with the last
    // dimension collapsed to 1.
    vector<size_t> loss_shape = shape;
    loss_shape.back() = 1;
    Tensor loss(loss_shape);

    size_t operation_number = model_output->size() / column_number;

    cpu_crossentropy(model_output->data(), target->data(), loss.data(), operation_number, column_number);

    if (model_output->requires_grad() || target->requires_grad()) {
        loss.set_requires_grad(true);
        loss.set_operation(shared_from_this());
    }

    return std::make_shared<Tensor>(std::move(loss));
}

// Backward pass for loss_i = -sum_j(target_j * log(p_j)): the derivative
// with respect to each predicted probability p_j is d(loss_i)/d(p_j) =
// -target_j / p_j, so the contribution routed back to p_j is
// grad_row * (-target_j / p_j), where grad_row is the incoming gradient for
// the row p_j belongs to. The target tensor is treated as a constant and
// receives no gradient.
void CrossEntropyOp::backward(std::shared_ptr<Tensor> grad) const {
    if (grad == nullptr) {
        throw std::invalid_argument("Gradient tensor must not be null");
    }

    if (o_inputs.size() != 2) {
        throw std::invalid_argument("The number of inputs must be 2");
    }

    const auto &model_output = o_inputs[0];
    const auto &target = o_inputs[1];

    if (model_output == nullptr || target == nullptr) {
        throw std::invalid_argument("Input tensors must not be null");
    }

    if (model_output->shape() != target->shape()) {
        throw std::invalid_argument("Predicted and target tensors must have the same shape");
    }

    vector<size_t> shape = model_output->shape();

    if (shape.empty()) {
        throw std::invalid_argument("Input tensors must have at least 1 dimension");
    }

    size_t column_number = shape.back();

    if (column_number == 0) {
        throw std::invalid_argument("The last dimension must be non-zero");
    }

    if (model_output->get_grad() == nullptr) {
        model_output->set_grad(std::make_shared<Tensor>(shape));
    }

    size_t operation_number = model_output->size() / column_number;

    cpu_crossentropy_backward(model_output->data(), target->data(), grad->data(), model_output->get_grad()->data(), operation_number, column_number);
}