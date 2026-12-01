#pragma once

#include <cmath>
#include <random>
#include <stdexcept>
#include <vector>

#include "Math.hpp"

class Embeddings {
public:
    static constexpr int DEFAULT_D_MODEL = 512;

    int vocab_size;
    int d_model;
    Math::Matrix weights;    // [vocab_size][d_model]
    Math::Matrix grad_table; // [vocab_size][d_model]

private:
    mutable std::vector<int> last_ids;

public:
    Embeddings(int vocab_size, int d_model = DEFAULT_D_MODEL, bool init_random = true, unsigned int seed = 42)
        : vocab_size(vocab_size),
          d_model(d_model),
          weights(vocab_size, Math::Vector(d_model, 0.0)),
          grad_table(vocab_size, Math::Vector(d_model, 0.0)) {
        if (vocab_size <= 0 || d_model <= 0) {
            throw std::invalid_argument("vocab_size si d_model trebuie sa fie > 0");
        }
        if (init_random) {
            randomize(0.02, seed);
        }
    }

    void randomize(double stddev = 0.02, unsigned int seed = 42) {
        std::mt19937 gen(seed);
        std::normal_distribution<double> dist(0.0, stddev);
        for (auto& row : weights) {
            for (double& val : row) {
                val = dist(gen);
            }
        }
        zero_grad();
    }

    const Math::Vector& at(int token_id) const {
        if (token_id < 0 || token_id >= vocab_size) {
            throw std::out_of_range("token_id in afara vocabularului");
        }
        return weights[static_cast<size_t>(token_id)];
    }

    Math::Matrix forward(const std::vector<int>& token_ids) const {
        last_ids = token_ids;
        Math::Matrix out;
        out.reserve(token_ids.size());
        for (int id : token_ids) {
            out.push_back(at(id));
        }
        return out;
    }

    void zero_grad() {
        for (auto& row : grad_table) {
            std::fill(row.begin(), row.end(), 0.0);
        }
    }

    void backward(const Math::Matrix& grad_output) {
        if (last_ids.empty()) {
            throw std::logic_error("Embeddings::backward: forward trebuie apelat inainte de backward.");
        }
        if (grad_output.size() != last_ids.size()) {
            throw std::invalid_argument("Embeddings::backward: dimensiunea nu coincide cu last_ids.");
        }

        const size_t dim = static_cast<size_t>(d_model);
        for (size_t t = 0; t < last_ids.size(); ++t) {
            const int id = last_ids[t];
            if (id < 0 || static_cast<size_t>(id) >= grad_table.size()) {
                throw std::out_of_range("Embeddings::backward: token id in afara tabelului.");
            }
            if (grad_output[t].size() != dim) {
                throw std::invalid_argument("Embeddings::backward: dimensiunea randului din grad_output nu coincide cu d_model.");
            }
            for (size_t d = 0; d < dim; ++d) {
                grad_table[static_cast<size_t>(id)][d] += grad_output[t][d];
            }
        }
    }

    void step_sgd(double lr) {
        const size_t dim = static_cast<size_t>(d_model);
        for (size_t i = 0; i < weights.size(); ++i) {
            for (size_t d = 0; d < dim; ++d) {
                weights[i][d] -= lr * grad_table[i][d];
            }
        }
        zero_grad();
    }
};  

class PositionalEmbeddings {
public:
    enum class Mode {
        Learned,
        Sinusoidal
    };

    int max_seq_len;
    int d_model;
    Mode mode;
    Math::Matrix weights; // [max_seq_len][d_model]

    PositionalEmbeddings(
        int max_seq_len,
        int d_model = Embeddings::DEFAULT_D_MODEL,
        Mode mode = Mode::Sinusoidal,
        double stddev = 0.02,
        unsigned int seed = 42)
        : max_seq_len(max_seq_len),
          d_model(d_model),
          mode(mode),
          weights(max_seq_len, Math::Vector(d_model, 0.0)) {
        if (max_seq_len <= 0 || d_model <= 0) {
            throw std::invalid_argument("max_seq_len si d_model trebuie sa fie > 0");
        }

        if (mode == Mode::Learned) {
            randomize(stddev, seed);
        } else {
            init_sinusoidal();
        }
    }

    void randomize(double stddev = 0.02, unsigned int seed = 42) {
        std::mt19937 gen(seed);
        std::normal_distribution<double> dist(0.0, stddev);
        for (auto& row : weights) {
            for (double& val : row) {
                val = dist(gen);
            }
        }
    }

    void init_sinusoidal() {
        for (int pos = 0; pos < max_seq_len; ++pos) {
            for (int i = 0; i < d_model; ++i) {
                int pair_idx = i / 2;
                double exponent = (2.0 * pair_idx) / static_cast<double>(d_model);
                double div_term = std::pow(10000.0, exponent);
                double angle = static_cast<double>(pos) / div_term;

                weights[static_cast<size_t>(pos)][static_cast<size_t>(i)] =
                    (i % 2 == 0) ? std::sin(angle) : std::cos(angle);
            }
        }
    }

    const Math::Vector& at(int pos) const {
        if (pos < 0 || pos >= max_seq_len) {
            throw std::out_of_range("pozitia depaseste max_seq_len");
        }
        return weights[static_cast<size_t>(pos)];
    }

    Math::Matrix forward(int seq_len) const {
        if (seq_len < 0 || seq_len > max_seq_len) {
            throw std::out_of_range("seq_len invalid sau mai mare decat max_seq_len");
        }
        Math::Matrix out;
        out.reserve(static_cast<size_t>(seq_len));
        for (int pos = 0; pos < seq_len; ++pos) {
            out.push_back(weights[static_cast<size_t>(pos)]);
        }
        return out;
    }

};