#pragma once

#include <cmath>
#include <stdexcept>
#include <vector>

#include "linear.hpp"
#include "math.hpp"

class MultiHeadAttention {
public:
    int d_model;
    int num_heads;
    int d_head;
    bool causal;
    Linear w_q;
    Linear w_k;
    Linear w_v;
    Linear w_o;

private:
    struct HeadCache {
        Math::Matrix q;    // [seq_len][d_head]
        Math::Matrix k;    // [seq_len][d_head]
        Math::Matrix v;    // [seq_len][d_head]
        Math::Matrix attn; // [seq_len][seq_len]
    };

    mutable std::vector<HeadCache> cache;
    mutable size_t last_seq_len = 0;

    static Math::Matrix slice_cols(const Math::Matrix& mat, size_t start_col, size_t width) {
        const size_t rows = mat.size();
        Math::Matrix out(rows, Math::Vector(width, 0.0));
        for (size_t i = 0; i < rows; ++i) {
            for (size_t c = 0; c < width; ++c) {
                out[i][c] = mat[i][start_col + c];
            }
        }
        return out;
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

public:
    MultiHeadAttention(
        int d_model,
        int num_heads,
        bool causal = true,
        bool use_bias = false,
        double stddev = 0.02,
        unsigned int seed = 42)
        : d_model(d_model),
          num_heads(num_heads),
          d_head(d_model / num_heads),
          causal(causal),
          w_q(d_model, d_model, use_bias, stddev, seed),
          w_k(d_model, d_model, use_bias, stddev, seed + 1),
          w_v(d_model, d_model, use_bias, stddev, seed + 2),
          w_o(d_model, d_model, use_bias, stddev, seed + 3) {
        if (d_model <= 0 || num_heads <= 0) {
            throw std::invalid_argument("MultiHeadAttention: d_model si num_heads trebuie sa fie > 0.");
        }
        if (d_model % num_heads != 0) {
            throw std::invalid_argument("MultiHeadAttention: d_model trebuie sa fie divizibil cu num_heads.");
        }
    }

    void zero_grad() {
        w_q.zero_grad();
        w_k.zero_grad();
        w_v.zero_grad();
        w_o.zero_grad();
    }

    // input: [seq_len][d_model] -> output: [seq_len][d_model]
    Math::Matrix forward(const Math::Matrix& input) const {
        if (input.empty() || input[0].empty()) {
            throw std::invalid_argument("MultiHeadAttention::forward: input nu poate fi gol.");
        }

        const size_t seq_len = input.size();
        const size_t dim = static_cast<size_t>(d_model);
        const size_t heads = static_cast<size_t>(num_heads);
        const size_t head_dim = static_cast<size_t>(d_head);

        for (size_t t = 0; t < seq_len; ++t) {
            if (input[t].size() != dim) {
                throw std::invalid_argument("MultiHeadAttention::forward: dimensiunea randului nu coincide cu d_model.");
            }
        }

        Math::Matrix q_full = w_q.forward(input); // [seq_len][d_model]
        Math::Matrix k_full = w_k.forward(input); // [seq_len][d_model]
        Math::Matrix v_full = w_v.forward(input); // [seq_len][d_model]

        Math::Matrix concat(seq_len, Math::Vector(dim, 0.0));
        const double scale = 1.0 / std::sqrt(static_cast<double>(d_head));

        Math::Matrix mask;
        if (causal) {
            mask = make_causal_mask(seq_len);
        }

        cache.assign(heads, HeadCache{});
        last_seq_len = seq_len;

        for (size_t h = 0; h < heads; ++h) {
            const size_t col_offset = h * head_dim;

            Math::Matrix q_h = slice_cols(q_full, col_offset, head_dim); // [seq_len][d_head]
            Math::Matrix k_h = slice_cols(k_full, col_offset, head_dim); // [seq_len][d_head]
            Math::Matrix v_h = slice_cols(v_full, col_offset, head_dim); // [seq_len][d_head]

            Math::Matrix kt_h = Math::transpose(k_h);          // [d_head][seq_len]
            Math::Matrix scores_h = Math::matmul(q_h, kt_h);   // [seq_len][seq_len]
            scores_h = Math::matscale(scores_h, scale);

            if (causal) {
                scores_h = Math::matadd(scores_h, mask);
            }

            Math::Matrix attn_h = Math::row_softmax(scores_h); // [seq_len][seq_len]
            Math::Matrix head_out = Math::matmul(attn_h, v_h); // [seq_len][d_head]

            cache[h] = HeadCache{
                std::move(q_h),
                std::move(k_h),
                std::move(v_h),
                attn_h};

            for (size_t t = 0; t < seq_len; ++t) {
                for (size_t c = 0; c < head_dim; ++c) {
                    concat[t][col_offset + c] = head_out[t][c];
                }
            }
        }

        return w_o.forward(concat); // [seq_len][d_model]
    }

    // grad_output: [seq_len][d_model] -> grad_input: [seq_len][d_model]
    Math::Matrix backward(const Math::Matrix& grad_output) {
        if (cache.empty() || last_seq_len == 0) {
            throw std::logic_error("MultiHeadAttention::backward: forward trebuie apelat inainte de backward.");
        }
        if (grad_output.empty() || grad_output[0].empty()) {
            throw std::invalid_argument("MultiHeadAttention::backward: grad_output nu poate fi gol.");
        }

        const size_t seq_len = grad_output.size();
        const size_t dim = static_cast<size_t>(d_model);
        const size_t heads = static_cast<size_t>(num_heads);
        const size_t head_dim = static_cast<size_t>(d_head);

        if (seq_len != last_seq_len) {
            throw std::invalid_argument("MultiHeadAttention::backward: seq_len nu coincide cu ultimul forward.");
        }
        for (size_t t = 0; t < seq_len; ++t) {
            if (grad_output[t].size() != dim) {
                throw std::invalid_argument("MultiHeadAttention::backward: dimensiunea randului nu coincide cu d_model.");
            }
        }

        Math::Matrix grad_concat = w_o.backward(grad_output); // [seq_len][d_model]

        Math::Matrix grad_q_full(seq_len, Math::Vector(dim, 0.0));
        Math::Matrix grad_k_full(seq_len, Math::Vector(dim, 0.0));
        Math::Matrix grad_v_full(seq_len, Math::Vector(dim, 0.0));

        const double scale = 1.0 / std::sqrt(static_cast<double>(d_head));

        for (size_t h = 0; h < heads; ++h) {
            const size_t col_offset = h * head_dim;
            const auto& hc = cache[h];

            // grad_head_out: [seq_len][d_head]
            Math::Matrix grad_head_out = slice_cols(grad_concat, col_offset, head_dim);

            // grad_v_h = attn_h^T * grad_head_out -> [seq_len][d_head]
            Math::Matrix attn_t = Math::transpose(hc.attn);
            Math::Matrix grad_v_h = Math::matmul(attn_t, grad_head_out);

            // grad_attn_h = grad_head_out * v_h^T -> [seq_len][seq_len]
            Math::Matrix vt = Math::transpose(hc.v);
            Math::Matrix grad_attn_h = Math::matmul(grad_head_out, vt);

            // Backward prin row_softmax pe fiecare rand i
            Math::Matrix grad_scores_h(seq_len, Math::Vector(seq_len, 0.0));
            for (size_t i = 0; i < seq_len; ++i) {
                double dot = 0.0;
                for (size_t j = 0; j < seq_len; ++j) {
                    dot += grad_attn_h[i][j] * hc.attn[i][j];
                }
                for (size_t j = 0; j < seq_len; ++j) {
                    grad_scores_h[i][j] = hc.attn[i][j] * (grad_attn_h[i][j] - dot) * scale;
                }
            }

            // grad_q_h = grad_scores_h * k_h -> [seq_len][d_head]
            Math::Matrix grad_q_h = Math::matmul(grad_scores_h, hc.k);

            // grad_k_h = grad_scores_h^T * q_h -> [seq_len][d_head]
            Math::Matrix grad_scores_t = Math::transpose(grad_scores_h);
            Math::Matrix grad_k_h = Math::matmul(grad_scores_t, hc.q);

            for (size_t t = 0; t < seq_len; ++t) {
                for (size_t c = 0; c < head_dim; ++c) {
                    grad_q_full[t][col_offset + c] = grad_q_h[t][c];
                    grad_k_full[t][col_offset + c] = grad_k_h[t][c];
                    grad_v_full[t][col_offset + c] = grad_v_h[t][c];
                }
            }
        }

        Math::Matrix grad_from_q = w_q.backward(grad_q_full);
        Math::Matrix grad_from_k = w_k.backward(grad_k_full);
        Math::Matrix grad_from_v = w_v.backward(grad_v_full);

        Math::Matrix grad_input = Math::matadd(grad_from_q, grad_from_k);
        grad_input = Math::matadd(grad_input, grad_from_v);
        return grad_input;
    }
};