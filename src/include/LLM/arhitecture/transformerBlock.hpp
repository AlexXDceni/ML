#pragma once

#include <stdexcept>

#include "feedForward.hpp"
#include "layerNorm.hpp"
#include "math.hpp"
#include "multiHeadAttention.hpp"

class TransformerBlock {
public:
    int d_model;
    int num_heads;
    int mlp_hidden_dim;
    LayerNorm ln1;
    MultiHeadAttention attn;
    LayerNorm ln2;
    FeedForward mlp;

    TransformerBlock(
        int d_model,
        int num_heads,
        int mlp_hidden_dim = 0,
        bool causal = true,
        bool attn_bias = false,
        bool mlp_bias = true,
        double eps = 1e-5,
        double stddev = 0.02,
        unsigned int seed = 42)
        : d_model(d_model),
          num_heads(num_heads),
          mlp_hidden_dim(mlp_hidden_dim > 0 ? mlp_hidden_dim : 4 * d_model),
          ln1(d_model, eps),
          attn(d_model, num_heads, causal, attn_bias, stddev, seed),
          ln2(d_model, eps),
          mlp(d_model, mlp_hidden_dim > 0 ? mlp_hidden_dim : 4 * d_model, mlp_bias, stddev, seed + 10) {
        if (d_model <= 0 || num_heads <= 0) {
            throw std::invalid_argument("TransformerBlock: d_model si num_heads trebuie sa fie > 0.");
        }
    }

    void zero_grad() {
        ln1.zero_grad();
        attn.zero_grad();
        ln2.zero_grad();
        mlp.zero_grad();
    }

    // input: [seq_len][d_model] -> output: [seq_len][d_model]
    Math::Matrix forward(const Math::Matrix& input) const {
        if (input.empty() || input[0].empty()) {
            throw std::invalid_argument("TransformerBlock::forward: input nu poate fi gol.");
        }

        Math::Matrix x = input;
        x = Math::matadd(x, attn.forward(ln1.forward(x)));
        x = Math::matadd(x, mlp.forward(ln2.forward(x)));
        return x;
    }

    // grad_output: [seq_len][d_model] -> grad_input: [seq_len][d_model]
    Math::Matrix backward(const Math::Matrix& grad_output) {
        if (grad_output.empty() || grad_output[0].empty()) {
            throw std::invalid_argument("TransformerBlock::backward: grad_output nu poate fi gol.");
        }

        // 1. Backward prin sub-blocul MLP + skip connection 2
        Math::Matrix grad_mlp = mlp.backward(grad_output);
        Math::Matrix grad_ln2 = ln2.backward(grad_mlp);
        Math::Matrix grad_h1 = Math::matadd(grad_output, grad_ln2);

        // 2. Backward prin sub-blocul Attention + skip connection 1
        Math::Matrix grad_attn = attn.backward(grad_h1);
        Math::Matrix grad_ln1 = ln1.backward(grad_attn);
        return Math::matadd(grad_h1, grad_ln1);
    }
};