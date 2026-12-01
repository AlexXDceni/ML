#pragma once

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "embeddings.hpp"
#include "layerNorm.hpp"
#include "linear.hpp"
#include "math.hpp"
#include "transformerBlock.hpp"

class AdamW {
private:
    struct MatrixParam {
        Math::Matrix* weights;
        Math::Matrix* grads;
        Math::Matrix m;
        Math::Matrix v;
        double weight_decay;
    };

    struct VectorParam {
        Math::Vector* weights;
        Math::Vector* grads;
        Math::Vector m;
        Math::Vector v;
        double weight_decay;
    };

    std::vector<MatrixParam> matrix_params;
    std::vector<VectorParam> vector_params;
    int t = 0;

public:
    double lr;
    double beta1;
    double beta2;
    double eps;
    double default_weight_decay;

    explicit AdamW(
        double lr = 1e-3,
        double beta1 = 0.9,
        double beta2 = 0.999,
        double eps = 1e-8,
        double weight_decay = 0.01)
        : lr(lr),
          beta1(beta1),
          beta2(beta2),
          eps(eps),
          default_weight_decay(weight_decay) {
        if (lr <= 0.0) {
            throw std::invalid_argument("AdamW: lr trebuie sa fie > 0.");
        }
        if (beta1 <= 0.0 || beta1 >= 1.0 || beta2 <= 0.0 || beta2 >= 1.0) {
            throw std::invalid_argument("AdamW: beta1 si beta2 trebuie sa fie in (0, 1).");
        }
    }

    void add_matrix(Math::Matrix& weights, Math::Matrix& grads, double wd = -1.0) {
        if (weights.size() != grads.size() || (!weights.empty() && weights[0].size() != grads[0].size())) {
            throw std::invalid_argument("AdamW::add_matrix: dimensiunile weights si grads nu coincid.");
        }
        const size_t rows = weights.size();
        const size_t cols = rows > 0 ? weights[0].size() : 0;
        const double applied_wd = (wd >= 0.0) ? wd : default_weight_decay;

        matrix_params.push_back(MatrixParam{
            &weights,
            &grads,
            Math::Matrix(rows, Math::Vector(cols, 0.0)),
            Math::Matrix(rows, Math::Vector(cols, 0.0)),
            applied_wd});
    }

    void add_vector(Math::Vector& weights, Math::Vector& grads, double wd = 0.0) {
        if (weights.size() != grads.size()) {
            throw std::invalid_argument("AdamW::add_vector: dimensiunile weights si grads nu coincid.");
        }
        const size_t len = weights.size();
        vector_params.push_back(VectorParam{
            &weights,
            &grads,
            Math::Vector(len, 0.0),
            Math::Vector(len, 0.0),
            wd});
    }

    // Helper-e pentru inregistrarea rapida a modulelor
    void add_linear(Linear& layer, double wd = -1.0) {
        add_matrix(layer.weights, layer.grad_weights, wd);
        if (layer.use_bias) {
            add_vector(layer.bias, layer.grad_bias, 0.0);
        }
    }

    void add_layer_norm(LayerNorm& ln) {
        add_vector(ln.gamma, ln.grad_gamma, 0.0);
        add_vector(ln.beta, ln.grad_beta, 0.0);
    }

    void add_embeddings(Embeddings& emb, double wd = -1.0) {
        add_matrix(emb.weights, emb.grad_table, wd);
    }

    void add_block(TransformerBlock& block, double wd = -1.0) {
        add_layer_norm(block.ln1);
        add_linear(block.attn.w_q, wd);
        add_linear(block.attn.w_k, wd);
        add_linear(block.attn.w_v, wd);
        add_linear(block.attn.w_o, wd);
        add_layer_norm(block.ln2);
        add_linear(block.mlp.fc1, wd);
        add_linear(block.mlp.fc2, wd);
    }

    void zero_grad() {
        for (auto& p : matrix_params) {
            for (auto& row : *p.grads) {
                std::fill(row.begin(), row.end(), 0.0);
            }
        }
        for (auto& p : vector_params) {
            std::fill(p.grads->begin(), p.grads->end(), 0.0);
        }
    }

    void step() {
        ++t;
        const double bias_corr1 = 1.0 - std::pow(beta1, t);
        const double bias_corr2 = 1.0 - std::pow(beta2, t);

        for (auto& p : matrix_params) {
            auto& W = *p.weights;
            auto& G = *p.grads;
            const size_t rows = W.size();
            const size_t cols = rows > 0 ? W[0].size() : 0;

            for (size_t i = 0; i < rows; ++i) {
                for (size_t j = 0; j < cols; ++j) {
                    const double g = G[i][j];
                    p.m[i][j] = beta1 * p.m[i][j] + (1.0 - beta1) * g;
                    p.v[i][j] = beta2 * p.v[i][j] + (1.0 - beta2) * g * g;

                    const double m_hat = p.m[i][j] / bias_corr1;
                    const double v_hat = p.v[i][j] / bias_corr2;

                    if (p.weight_decay > 0.0) {
                        W[i][j] *= (1.0 - lr * p.weight_decay);
                    }
                    W[i][j] -= lr * m_hat / (std::sqrt(v_hat) + eps);
                    G[i][j] = 0.0;
                }
            }
        }

        for (auto& p : vector_params) {
            auto& W = *p.weights;
            auto& G = *p.grads;
            const size_t len = W.size();

            for (size_t i = 0; i < len; ++i) {
                const double g = G[i];
                p.m[i] = beta1 * p.m[i] + (1.0 - beta1) * g;
                p.v[i] = beta2 * p.v[i] + (1.0 - beta2) * g * g;

                const double m_hat = p.m[i] / bias_corr1;
                const double v_hat = p.v[i] / bias_corr2;

                if (p.weight_decay > 0.0) {
                    W[i] *= (1.0 - lr * p.weight_decay);
                }
                W[i] -= lr * m_hat / (std::sqrt(v_hat) + eps);
                G[i] = 0.0;
            }
        }
    }
};