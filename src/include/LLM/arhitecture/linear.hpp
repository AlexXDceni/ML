#pragma once

#include <algorithm>
#include <random>
#include <stdexcept>
#include <vector>

#include "math.hpp"

class Linear {
public:
    int in_features;
    int out_features;
    bool use_bias;
    Math::Matrix weights;      // [in_features][out_features]
    Math::Vector bias;         // [out_features]
    Math::Matrix grad_weights; // [in_features][out_features]
    Math::Vector grad_bias;    // [out_features]

private:
    mutable Math::Matrix last_input; // [seq_len][in_features]

public:
    Linear(
        int in_features,
        int out_features,
        bool use_bias = true,
        double stddev = 0.02,
        unsigned int seed = 42)
        : in_features(in_features),
          out_features(out_features),
          use_bias(use_bias),
          weights(in_features, Math::Vector(out_features, 0.0)),
          bias(out_features, 0.0),
          grad_weights(in_features, Math::Vector(out_features, 0.0)),
          grad_bias(out_features, 0.0) {
        if (in_features <= 0 || out_features <= 0) {
            throw std::invalid_argument("Linear: in_features si out_features trebuie sa fie > 0.");
        }
        randomize(stddev, seed);
    }

    void randomize(double stddev = 0.02, unsigned int seed = 42) {
        if (stddev < 0.0) {
            throw std::invalid_argument("Linear: stddev trebuie sa fie >= 0.");
        }
        std::mt19937 gen(seed);
        std::normal_distribution<double> dist(0.0, stddev);

        for (auto& row : weights) {
            for (double& w : row) {
                w = dist(gen);
            }
        }

        std::fill(bias.begin(), bias.end(), 0.0);
        zero_grad();
    }

    void zero_grad() {
        for (auto& row : grad_weights) {
            std::fill(row.begin(), row.end(), 0.0);
        }
        std::fill(grad_bias.begin(), grad_bias.end(), 0.0);
    }

    // input: [seq_len][in_features] -> output: [seq_len][out_features]
    Math::Matrix forward(const Math::Matrix& input) const {
        if (input.empty() || input[0].empty()) {
            throw std::invalid_argument("Linear::forward: input nu poate fi gol.");
        }
        if (static_cast<int>(input[0].size()) != in_features) {
            throw std::invalid_argument("Linear::forward: numarul de coloane din input nu coincide cu in_features.");
        }

        last_input = input;
        Math::Matrix out = Math::matmul(input, weights);
        if (use_bias) {
            out = Math::add_bias(out, bias);
        }
        return out;
    }

    // grad_output: [seq_len][out_features] -> grad_input: [seq_len][in_features]
    Math::Matrix backward(const Math::Matrix& grad_output) {
        if (last_input.empty() || last_input[0].empty()) {
            throw std::logic_error("Linear::backward: forward trebuie apelat inainte de backward.");
        }
        if (grad_output.empty() || grad_output[0].empty()) {
            throw std::invalid_argument("Linear::backward: grad_output nu poate fi gol.");
        }
        if (grad_output.size() != last_input.size()) {
            throw std::invalid_argument("Linear::backward: seq_len din grad_output nu coincide cu last_input.");
        }
        if (static_cast<int>(grad_output[0].size()) != out_features) {
            throw std::invalid_argument("Linear::backward: numarul de coloane din grad_output nu coincide cu out_features.");
        }

        // grad_weights = X^T * grad_output -> [in_features][out_features]
        Math::Matrix xt = Math::transpose(last_input);
        Math::Matrix dW = Math::matmul(xt, grad_output);

        for (int i = 0; i < in_features; ++i) {
            for (int j = 0; j < out_features; ++j) {
                grad_weights[i][j] += dW[i][j];
            }
        }

        if (use_bias) {
            const size_t seq_len = grad_output.size();
            for (size_t t = 0; t < seq_len; ++t) {
                for (int j = 0; j < out_features; ++j) {
                    grad_bias[j] += grad_output[t][j];
                }
            }
        }

        // grad_input = grad_output * W^T -> [seq_len][in_features]
        Math::Matrix wt = Math::transpose(weights);
        return Math::matmul(grad_output, wt);
    }

    void step_sgd(double lr) {
        for (int i = 0; i < in_features; ++i) {
            for (int j = 0; j < out_features; ++j) {
                weights[i][j] -= lr * grad_weights[i][j];
            }
        }
        if (use_bias) {
            for (int j = 0; j < out_features; ++j) {
                bias[j] -= lr * grad_bias[j];
            }
        }
        zero_grad();
    }
};