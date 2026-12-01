#pragma once

#include <cmath>
#include <stdexcept>

#include "linear.hpp"
#include "math.hpp"

class FeedForward {
public:
    int d_model;
    int hidden_dim;
    Linear fc1;
    Linear fc2;

private:
    mutable Math::Matrix last_pre_gelu; // [seq_len][hidden_dim]

    static double gelu_deriv(double x) {
        constexpr double inv_sqrt2 = 0.70710678118654752440;     // 1 / sqrt(2)
        constexpr double inv_sqrt2pi = 0.39894228040143267794;   // 1 / sqrt(2 * pi)
        const double cdf = 0.5 * (1.0 + std::erf(x * inv_sqrt2));
        const double pdf = inv_sqrt2pi * std::exp(-0.5 * x * x);
        return cdf + x * pdf;
    }

public:
    FeedForward(
        int d_model,
        int hidden_dim = 0,
        bool use_bias = true,
        double stddev = 0.02,
        unsigned int seed = 42)
        : d_model(d_model),
          hidden_dim(hidden_dim > 0 ? hidden_dim : 4 * d_model),
          fc1(d_model, hidden_dim > 0 ? hidden_dim : 4 * d_model, use_bias, stddev, seed),
          fc2(hidden_dim > 0 ? hidden_dim : 4 * d_model, d_model, use_bias, stddev, seed + 1) {
        if (d_model <= 0 || this->hidden_dim <= 0) {
            throw std::invalid_argument("FeedForward: d_model si hidden_dim trebuie sa fie > 0.");
        }
    }

    void zero_grad() {
        fc1.zero_grad();
        fc2.zero_grad();
    }

    // input: [seq_len][d_model] -> output: [seq_len][d_model]
    Math::Matrix forward(const Math::Matrix& input) const {
        if (input.empty() || input[0].empty()) {
            throw std::invalid_argument("FeedForward::forward: input nu poate fi gol.");
        }
        if (static_cast<int>(input[0].size()) != d_model) {
            throw std::invalid_argument("FeedForward::forward: dimensiunea randului nu coincide cu d_model.");
        }

        Math::Matrix h = fc1.forward(input); // [seq_len][hidden_dim]
        last_pre_gelu = h;                   // salvam pre-activarea pentru backward
        h = Math::gelu(h);                   // [seq_len][hidden_dim]
        return fc2.forward(h);               // [seq_len][d_model]
    }

    // grad_output: [seq_len][d_model] -> grad_input: [seq_len][d_model]
    Math::Matrix backward(const Math::Matrix& grad_output) {
        if (last_pre_gelu.empty() || last_pre_gelu[0].empty()) {
            throw std::logic_error("FeedForward::backward: forward trebuie apelat inainte de backward.");
        }
        if (grad_output.empty() || grad_output[0].empty()) {
            throw std::invalid_argument("FeedForward::backward: grad_output nu poate fi gol.");
        }
        if (grad_output.size() != last_pre_gelu.size()) {
            throw std::invalid_argument("FeedForward::backward: seq_len din grad_output nu coincide cu last_pre_gelu.");
        }

        const size_t seq_len = grad_output.size();
        const size_t h_dim = static_cast<size_t>(hidden_dim);

        Math::Matrix grad_h = fc2.backward(grad_output); // [seq_len][hidden_dim]
        for (size_t t = 0; t < seq_len; ++t) {
            if (grad_h[t].size() != h_dim) {
                throw std::invalid_argument("FeedForward::backward: dimensiunea randului nu coincide cu hidden_dim.");
            }
            for (size_t j = 0; j < h_dim; ++j) {
                grad_h[t][j] *= gelu_deriv(last_pre_gelu[t][j]);
            }
        }

        return fc1.backward(grad_h); // [seq_len][d_model]
    }
};