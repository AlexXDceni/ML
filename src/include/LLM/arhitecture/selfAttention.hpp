#pragma once

#include <cmath>
#include <stdexcept>
#include <vector>

#include "Linear.hpp"
#include "Math.hpp"

class SelfAttention {
public:
    int d_model;
    bool causal;
    Linear w_q;
    Linear w_k;
    Linear w_v;
    Linear w_o;

    SelfAttention(int d_model, bool causal = true, bool use_bias = false, double stddev = 0.02, unsigned int seed = 42)
        : d_model(d_model),
          causal(causal),
          w_q(d_model, d_model, use_bias, stddev, seed),
          w_k(d_model, d_model, use_bias, stddev, seed + 1),
          w_v(d_model, d_model, use_bias, stddev, seed + 2),
          w_o(d_model, d_model, use_bias, stddev, seed + 3) {
        if (d_model <= 0) {
            throw std::invalid_argument("SelfAttention: d_model trebuie sa fie > 0.");
        }
    }

    static Math::Matrix make_causal_mask(size_t seq_len, double mask_value = -1e9) {
        Math::Matrix mask(seq_len, Math::Vector(seq_len, 0.0));
        for (size_t i = 0; i < seq_len; ++i) {
            for (size_t j = i + 1; j < seq_len; ++j) {
                mask[i][j] = mask_value;
            }
        }
        return mask;
    }

    // input: [seq_len][d_model] -> output: [seq_len][d_model]
    Math::Matrix forward(const Math::Matrix& input) const {
        if (input.empty() || input[0].empty()) {
            throw std::invalid_argument("SelfAttention::forward: input nu poate fi gol.");
        }

        const size_t seq_len = input.size();
        const size_t dim = static_cast<size_t>(d_model);
        for (size_t t = 0; t < seq_len; ++t) {
            if (input[t].size() != dim) {
                throw std::invalid_argument("SelfAttention::forward: dimensiunea randului nu coincide cu d_model.");
            }
        }

        Math::Matrix q = w_q.forward(input);       // [seq_len][d_model]
        Math::Matrix k = w_k.forward(input);       // [seq_len][d_model]
        Math::Matrix v = w_v.forward(input);       // [seq_len][d_model]

        Math::Matrix kt = Math::transpose(k);      // [d_model][seq_len]
        Math::Matrix scores = Math::matmul(q, kt); // [seq_len][seq_len]

        const double scale = 1.0 / std::sqrt(static_cast<double>(d_model));
        scores = Math::matscale(scores, scale);

        if (causal) {
            Math::Matrix mask = make_causal_mask(seq_len);
            scores = Math::matadd(scores, mask);
        }

        Math::Matrix attn_weights = Math::row_softmax(scores); // [seq_len][seq_len]
        Math::Matrix context = Math::matmul(attn_weights, v);  // [seq_len][d_model]

        return w_o.forward(context); // [seq_len][d_model]
    }
};