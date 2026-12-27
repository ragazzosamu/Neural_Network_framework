#pragma once
#include "core/rng.hpp"
#include "core/tensor.hpp"
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

/**
 * @brief Base class for all neural network building blocks (layers,
 *        activations, and composite networks).
 *
 * A Module owns its own learnable parameters (@ref params) and can contain
 * other Modules (@ref sub_modules), forming a tree. Operations that operate
 * on the whole tree — collecting parameters, listing sub-modules, or
 * switching between training and evaluation mode — recurse automatically
 * into every registered sub-module.
 *
 * Derived classes must implement forward(); everything else has a default
 * implementation based on @ref sub_modules and @ref params.
 */
class Module {

  public:
    /**
     * @brief Default virtual destructor.
     *
     * Ensures derived classes are destroyed correctly when deleted through
     * a base Module pointer.
     */
    virtual ~Module() = default;

    /**
     * @brief Computes this module's output for a given input tensor.
     *
     * @param input The input tensor to the module.
     * @return A new Tensor holding the result of the module's computation.
     *
     * @note Pure virtual: every concrete Module (e.g. Linear, Relu,
     *       Sequential) must provide its own forward() implementation, so
     *       the exact exceptions thrown depend on the derived class.
     */
    virtual std::shared_ptr<Tensor> forward(const std::shared_ptr<Tensor> &input) const = 0;

    /**
     * @brief Registers a child module as a sub-module of this one.
     *
     * Sub-modules are included when collecting parameters() or modules(),
     * and their training mode is toggled together with this module's via
     * set_train() / set_eval().
     *
     * @param module The sub-module to register. Ownership is shared.
     *
     * @throws std::invalid_argument if @p module is null.
     */
    virtual void add_module(std::shared_ptr<Module> module) {
        if (!module) {
            throw std::invalid_argument("Module::add_module: cannot add a null module");
        }
        sub_modules.push_back(module);
    };

    /**
     * @brief Collects all learnable parameters owned by this module and,
     *        recursively, by every registered sub-module.
     *
     * @return A flat vector containing this module's own parameters
     *         (@ref params) followed by the parameters of each sub-module,
     *         in registration order.
     */
    /**
     * @brief Moves every parameter of this module and of its sub-modules (and
     *        their gradients) to @p device, in place: the optimizers that hold
     *        them keep working on the moved tensors.
     *
     * Create the optimizer after calling to(), or before the first step():
     * Adam allocates its moments on the parameters' device at the first step.
     */
    void to(Device device) {
        for (const auto &param : parameters()) {
            param->to(device);
        }
    }

    virtual std::vector<std::shared_ptr<Tensor>> parameters() const {

        std::vector<std::shared_ptr<Tensor>> all_params = params;
        for (const auto &mod : sub_modules) {

            std::vector<std::shared_ptr<Tensor>> param_mod = mod->parameters();
            all_params.insert(all_params.end(), param_mod.begin(), param_mod.end());
        }

        return all_params;
    }

    /**
     * @brief Collects every sub-module in the tree rooted at this module.
     *
     * @return A flat vector of all direct and indirect sub-modules, in
     *         depth-first, registration order. This module itself is not
     *         included, only its descendants.
     */
    virtual std::vector<std::shared_ptr<Module>> modules() const {
        std::vector<std::shared_ptr<Module>> all_modules;
        for (const auto &mod : sub_modules) {
            all_modules.push_back(mod);
            auto children = mod->modules();
            all_modules.insert(all_modules.end(), children.begin(), children.end());
        }
        return all_modules;
    }

    /**
     * @brief Switches this module (and all its sub-modules) into training mode.
     *
     * If the module is already in training mode, this is a no-op. Otherwise,
     * every parameter returned by parameters() has its `requires_grad` flag
     * set to true via change_training_mode().
     */
    virtual void set_train() {

        // It changes the parameters only if it is in the other state
        if (!training_mode) {
            change_training_mode(true);
        }
    }

    /**
     * @brief Switches this module (and all its sub-modules) into evaluation mode.
     *
     * If the module is already in evaluation mode, this is a no-op.
     * Otherwise, every parameter returned by parameters() has its
     * `requires_grad` flag set to false via change_training_mode().
     */
    virtual void set_eval() {

        // It changes the parameters only if it is in the other state
        if (training_mode) {
            change_training_mode(false);
        }
    }

    /**
     * @brief Reinitializes the weights using He initialization.
     *
     * Weights are normally initialized randomly by the module. Calling this
     * method overwrites those values with the ones generated by He
     * initialization, using a standard deviation based on the fan-in.
     */
    void init_he() {

        const auto &sub_modules = modules();

        if (!sub_modules.empty()) {
            for (auto &child : sub_modules) {
                child->init_he();
            }
            return;
        }

        auto params = parameters();

        if (!params.empty()) {

            auto &W = params[0];
            auto shape = W->shape();

            size_t fan_in = 1;
            if (shape.size() == 2) {
                // Linear weights are stored as [input_features, output_features].
                fan_in = shape[0];
            } else if (shape.size() >= 3) {
                // Convolutional weights are stored as [C_out, C_in, K_H, K_W].
                for (size_t dimension = 1; dimension < shape.size(); ++dimension) {
                    fan_in *= shape[dimension];
                }
            }
            float std_dev = std::sqrt(2.0f / static_cast<float>(fan_in));

            std::normal_distribution<float> dis(0.0f, std_dev);
            auto &gen = rng::engine();

            float *W_data = W->data();
            for (size_t i = 0; i < W->size(); ++i) {
                W_data[i] = dis(gen);
            }
        }
    }

    /**
     * @brief Saves all parameter gradients to a JSON file.
     *
     * Parameters are stored with stable hierarchical keys such as
     * `module_0/param_0`, following the same flat state-dictionary idea used
     * by PyTorch. A parameter without a computed gradient is saved as `null`.
     * Calling this method does not modify the module or its tensors.
     *
     * @param filename Path of the JSON file to create or overwrite.
     * @throws std::runtime_error if the file cannot be opened or written.
     */
    void save_gradients(const std::string &filename) const {
        std::ofstream output(filename);
        if (!output) {
            throw std::runtime_error("Module::save_gradients: cannot open file " + filename);
        }

        output << "{\n  \"gradients\": {\n";
        bool first_entry = true;

        auto write_tensor = [&](const std::string &key, const std::shared_ptr<Tensor> &gradient) {
            if (!first_entry) {
                output << ",\n";
            }
            first_entry = false;

            output << "    \"" << key << "\": ";
            if (!gradient) {
                output << "null";
                return;
            }

            output << "{\"shape\": [";
            for (size_t i = 0; i < gradient->shape().size(); ++i) {
                if (i > 0) {
                    output << ", ";
                }
                output << gradient->shape()[i];
            }
            output << "], \"values\": [";
            output << std::setprecision(std::numeric_limits<float>::max_digits10);
            for (size_t i = 0; i < gradient->size(); ++i) {
                if (i > 0) {
                    output << ", ";
                }
                output << gradient->data()[i];
            }
            output << "]}";
        };

        auto write_module = [&](const auto &self, const Module *module, const std::string &prefix) -> void {
            for (size_t i = 0; i < module->params.size(); ++i) {
                const auto &parameter = module->params[i];
                write_tensor(prefix + "param_" + std::to_string(i), parameter ? parameter->get_grad() : nullptr);
            }

            for (size_t i = 0; i < module->sub_modules.size(); ++i) {
                self(self, module->sub_modules[i].get(), prefix + "module_" + std::to_string(i) + "/");
            }
        };

        write_module(write_module, this, "");
        output << "\n  }\n}\n";
        if (!output) {
            throw std::runtime_error("Module::save_gradients: failed while writing file " + filename);
        }
    }

    /**
     * @brief Saves all parameter values to a numeric CSV file.
     *
     * Values are written one per row in the same depth-first order used by
     * parameters(), so the file can be read directly with NumPy or pandas.
     * The tensor shapes must be known separately when the values are loaded.
     *
     * @param filename Path of the CSV file to create or overwrite.
     * @throws std::runtime_error if the file cannot be opened, written, or a
     *         null parameter is encountered.
     */
    void save_weights(const std::string &filename) const {
        std::ofstream output(filename);
        if (!output) {
            throw std::runtime_error("Module::save_weights: cannot open file " + filename);
        }

        // Write only numbers so pandas and NumPy can read the file directly.
        auto write_tensor = [&](const std::shared_ptr<Tensor> &weight) {
            if (!weight) {
                throw std::runtime_error("Module::save_weights: cannot save a null parameter");
            }

            output << std::setprecision(std::numeric_limits<float>::max_digits10);
            for (size_t i = 0; i < weight->size(); ++i) {
                output << weight->data()[i];
                output << '\n';
            }
        };

        auto write_module = [&](const auto &self, const Module *module) -> void {
            for (size_t i = 0; i < module->params.size(); ++i) {
                const auto &parameter = module->params[i];
                write_tensor(parameter);
            }

            for (size_t i = 0; i < module->sub_modules.size(); ++i) {
                self(self, module->sub_modules[i].get());
            }
        };

        write_module(write_module, this);
        if (!output) {
            throw std::runtime_error("Module::save_weights: failed while writing file " + filename);
        }
    }

  protected:
    /// Whether this module is currently in training mode (true) or
    /// evaluation mode (false). Defaults to training mode.
    bool training_mode{true};

    /// Child modules registered via add_module(), used by parameters(),
    /// modules(), and change_training_mode() to recurse through the tree.
    std::vector<std::shared_ptr<Module>> sub_modules;

    /// Parameters owned directly by this module (not by its sub-modules).
    std::vector<std::shared_ptr<Tensor>> params;

    /**
     * @brief Sets `requires_grad` on every parameter in this module's tree.
     *
     * @param status The value to assign to each parameter's `requires_grad`
     *               flag: true when entering training mode, false when
     *               entering evaluation mode.
     *
     * @note Updates @ref training_mode is the caller's responsibility;
     *       this helper only propagates the flag to the parameters
     *       returned by parameters().
     */
    void change_training_mode(bool status) {
        auto all_params = this->parameters();
        for (auto &param : all_params) {
            param->set_requires_grad(status);
        }
        training_mode = status;
    }
};