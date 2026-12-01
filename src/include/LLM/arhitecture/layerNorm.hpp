#pragma once

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "math.hpp"

class LayerNorm {
public:
    int d_model;
    double eps;
    Math::Vector gamma;      // [d_model], initializat cu 1.0
    Math::Vector beta;       // [d_model], initializat cu 0.0
    Math::Vector grad_gamma; // [d_model]
    Math::Vector grad_beta;  // [d_model]

private:
    mutable Math::Matrix last_normed;  // [seq_len][d_model]
    mutable Math::Vector last_inv_std; // [seq_len]

public:
    explicit LayerNorm(int d_model, double eps = 1e-5)
        : d_model(d_model),
          eps(eps),
          gamma(d_model, 1.0),
          beta(d_model, 0.0),
          grad_gamma(d_model, 0.0),
          grad_beta(d_model, 0.0) {
        if (d_model <= 0) {
            throw std::invalid_argument("LayerNorm: d_model trebuie sa fie > 0.");
        }
        if (eps <= 0.0) {
            throw std::invalid_argument("LayerNorm: eps trebuie sa fie > 0.");
        }
    }

    void zero_grad() {
        std::fill(grad_gamma.begin(), grad_gamma.end(), 0.0);
        std::fill(grad_beta.begin(), grad_beta.end(), 0.0);
    }

    // input: [seq_len][d_model] -> output: [seq_len][d_model]
    Math::Matrix forward(const Math::Matrix& input) const {
        if (input.empty() || input[0].empty()) {
            throw std::invalid_argument("LayerNorm::forward: input nu poate fi gol.");
        }

        const size_t seq_len = input.size();
        const size_t dim = static_cast<size_t>(d_model);
        Math::Matrix out(seq_len, Math::Vector(dim, 0.0));
        last_normed.assign(seq_len, Math::Vector(dim, 0.0));
        last_inv_std.assign(seq_len, 0.0);

        for (size_t t = 0; t < seq_len; ++t) {
            if (input[t].size() != dim) {
                throw std::invalid_argument("LayerNorm::forward: dimensiunea randului nu coincide cu d_model.");
            }

            double mean = 0.0;
            for (size_t j = 0; j < dim; ++j) {
                mean += input[t][j];
            }
            mean /= static_cast<double>(dim);

            double var = 0.0;
            for (size_t j = 0; j < dim; ++j) {
                double diff = input[t][j] - mean;
                var += diff * diff;
            }
            var /= static_cast<double>(dim);

            const double inv_std = 1.0 / std::sqrt(var + eps);
            last_inv_std[t] = inv_std;

            for (size_t j = 0; j < dim; ++j) {
                const double norm_val = (input[t][j] - mean) * inv_std;
                last_normed[t][j] = norm_val;
                out[t][j] = gamma[j] * norm_val + beta[j];
            }
        }

        return out;
    }

    // grad_output: [seq_len][d_model] -> grad_input: [seq_len][d_model]
    Math::Matrix backward(const Math::Matrix& grad_output) {
        if (last_normed.empty() || last_normed[0].empty() || last_inv_std.empty()) {
            throw std::logic_error("LayerNorm::backward: forward trebuie apelat inainte de backward.");
        }
        if (grad_output.empty() || grad_output[0].empty()) {
            throw std::invalid_argument("LayerNorm::backward: grad_output nu poate fi gol.");
        }
        if (grad_output.size() != last_normed.size()) {
            throw std::invalid_argument("LayerNorm::backward: seq_len din grad_output nu coincide cu last_normed.");
        }

        const size_t seq_len = grad_output.size();
        const size_t dim = static_cast<size_t>(d_model);
        const double d_f = static_cast<double>(dim);

        Math::Matrix grad_input(seq_len, Math::Vector(dim, 0.0));

        for (size_t t = 0; t < seq_len; ++t) {
            if (grad_output[t].size() != dim) {
                throw std::invalid_argument("LayerNorm::backward: dimensiunea randului nu coincide cu d_model.");
            }

            double sum_dxhat = 0.0;
            double sum_dxhat_xhat = 0.0;
            Math::Vector dxhat(dim, 0.0);

            for (size_t j = 0; j < dim; ++j) {
                const double dy = grad_output[t][j];
                const double xhat = last_normed[t][j];

                grad_beta[j] += dy;
                grad_gamma[j] += dy * xhat;

                const double val = dy * gamma[j];
                dxhat[j] = val;
                sum_dxhat += val;
                sum_dxhat_xhat += val * xhat;
            }

            const double inv_std = last_inv_std[t];
            const double scale = inv_std / d_f;

            for (size_t j = 0; j < dim; ++j) {
                grad_input[t][j] = scale * (d_f * dxhat[j] - sum_dxhat - last_normed[t][j] * sum_dxhat_xhat);
            }
        }

        return grad_input;
    }

    void step_sgd(double lr) {
        for (int j = 0; j < d_model; ++j) {
            gamma[j] -= lr * grad_gamma[j];
            beta[j] -= lr * grad_beta[j];
        }
        zero_grad();
    }
};