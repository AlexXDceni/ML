#pragma once

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

#include "Math.hpp"

namespace Loss {

struct CrossEntropyResult {
    double loss = 0.0;
    Math::Matrix grad_logits; // [active_len][vocab_size]
};

// logits: [seq_len][vocab_size], targets: lungime seq_len (de ex. ids[1..N-1] pentru logits[0..N-2])
inline CrossEntropyResult cross_entropy_with_grad(
    const Math::Matrix& logits,
    const std::vector<int>& targets,
    double eps = 1e-12) {
    if (logits.empty() || logits[0].empty()) {
        throw std::invalid_argument("cross_entropy_with_grad: logits nu poate fi gol.");
    }
    if (logits.size() != targets.size()) {
        throw std::invalid_argument("cross_entropy_with_grad: logits.size() trebuie sa fie egal cu targets.size().");
    }

    const size_t n_pos = logits.size();
    const size_t vocab_size = logits[0].size();

    CrossEntropyResult res;
    res.loss = 0.0;
    res.grad_logits.assign(n_pos, Math::Vector(vocab_size, 0.0));

    for (size_t t = 0; t < n_pos; ++t) {
        const int target_id = targets[t];
        if (target_id < 0 || static_cast<size_t>(target_id) >= vocab_size) {
            throw std::out_of_range("cross_entropy_with_grad: target_id este in afara vocabularului.");
        }

        const auto& row = logits[t];
        if (row.size() != vocab_size) {
            throw std::invalid_argument("cross_entropy_with_grad: dimensiune neconforma pe randul din logits.");
        }

        double max_val = row[0];
        for (size_t c = 1; c < vocab_size; ++c) {
            if (row[c] > max_val) {
                max_val = row[c];
            }
        }

        double sum_exp = 0.0;
        Math::Vector probs(vocab_size, 0.0);
        for (size_t c = 0; c < vocab_size; ++c) {
            probs[c] = std::exp(row[c] - max_val);
            sum_exp += probs[c];
        }
        for (size_t c = 0; c < vocab_size; ++c) {
            probs[c] /= sum_exp;
        }

        const size_t target_idx = static_cast<size_t>(target_id);
        res.loss += -std::log(probs[target_idx] + eps);

        const double inv_n = 1.0 / static_cast<double>(n_pos);
        for (size_t c = 0; c < vocab_size; ++c) {
            const double indicator = (c == target_idx) ? 1.0 : 0.0;
            res.grad_logits[t][c] = (probs[c] - indicator) * inv_n;
        }
    }

    res.loss /= static_cast<double>(n_pos);
    return res;
}

} // namespace Loss