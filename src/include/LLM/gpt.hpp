#pragma once

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>
#include <fstream>

#include "arhitecture/adamw.hpp"
#include "arhitecture/embeddings.hpp"
#include "arhitecture/layerNorm.hpp"
#include "arhitecture/linear.hpp"
#include "arhitecture/math.hpp"
#include "arhitecture/transformerBlock.hpp"

struct GPTConfig {
    int vocab_size = 2074;
    int max_seq_len = 256;
    int d_model = 512;
    int num_layers = 2;
    int num_heads = 8;
    int mlp_hidden_dim = 0; // 0 => 4 * d_model
    bool causal = true;
    bool attn_bias = false;
    bool mlp_bias = true;
    double eps = 1e-5;
    double init_stddev = 0.02;
    unsigned int seed = 42;
};

class GPT {
public:
    GPTConfig config;
    Embeddings embeddings;
    PositionalEmbeddings pos_embeddings;
    std::vector<TransformerBlock> blocks;
    LayerNorm final_ln;
    Linear lm_head;

    explicit GPT(const GPTConfig& cfg)
        : config(cfg),
          embeddings(cfg.vocab_size, cfg.d_model, true, cfg.seed),
          pos_embeddings(cfg.max_seq_len, cfg.d_model),
          final_ln(cfg.d_model, cfg.eps),
          lm_head(cfg.d_model, cfg.vocab_size, false, cfg.init_stddev, cfg.seed + 100) {
        if (cfg.vocab_size <= 0 || cfg.max_seq_len <= 0 || cfg.d_model <= 0 || cfg.num_layers <= 0) {
            throw std::invalid_argument("GPT: parametri de configurare invalizi.");
        }

        const int hidden_dim = (cfg.mlp_hidden_dim > 0) ? cfg.mlp_hidden_dim : 4 * cfg.d_model;
        blocks.reserve(static_cast<size_t>(cfg.num_layers));
        for (int i = 0; i < cfg.num_layers; ++i) {
            blocks.emplace_back(
                cfg.d_model,
                cfg.num_heads,
                hidden_dim,
                cfg.causal,
                cfg.attn_bias,
                cfg.mlp_bias,
                cfg.eps,
                cfg.init_stddev,
                cfg.seed + static_cast<unsigned int>(i * 20));
        }
    }

    // Inregistreaza toti parametrii antrenabili in AdamW
    void register_parameters(AdamW& optimizer, double weight_decay = -1.0) {
        optimizer.add_embeddings(embeddings, weight_decay);
        for (auto& block : blocks) {
            optimizer.add_block(block, weight_decay);
        }
        optimizer.add_layer_norm(final_ln);
        optimizer.add_linear(lm_head, weight_decay);
    }

    void zero_grad() {
        embeddings.zero_grad();
        for (auto& block : blocks) {
            block.zero_grad();
        }
        final_ln.zero_grad();
        lm_head.zero_grad();
    }

    // input_ids: [seq_len] -> logits: [seq_len][vocab_size]
    Math::Matrix forward(const std::vector<int>& input_ids) const {
        if (input_ids.empty()) {
            throw std::invalid_argument("GPT::forward: input_ids nu poate fi gol.");
        }
        if (static_cast<int>(input_ids.size()) > config.max_seq_len) {
            throw std::out_of_range("GPT::forward: seq_len depaseste max_seq_len.");
        }

        auto tok_emb = embeddings.forward(input_ids);
        auto pos_emb = pos_embeddings.forward(tok_emb.size());
        auto x = Math::matadd(tok_emb, pos_emb);

        for (const auto& block : blocks) {
            x = block.forward(x);
        }

        x = final_ln.forward(x);
        return lm_head.forward(x);
    }

    // grad_logits: [seq_len][vocab_size]
    void backward(const Math::Matrix& grad_logits) {
        auto grad_x = lm_head.backward(grad_logits);
        grad_x = final_ln.backward(grad_x);

        for (auto it = blocks.rbegin(); it != blocks.rend(); ++it) {
            grad_x = it->backward(grad_x);
        }

        embeddings.backward(grad_x);
    }

    // Generare autoregresiva de tokeni
    std::vector<int> generate(
        const std::vector<int>& prompt_ids,
        int max_new_tokens,
        double temperature = 0.0,
        int top_k = 0,
        unsigned int seed = 1234) const {
        if (prompt_ids.empty()) {
            throw std::invalid_argument("GPT::generate: prompt_ids nu poate fi gol.");
        }

        std::vector<int> ids = prompt_ids;
        std::mt19937 rng(seed);

        for (int step = 0; step < max_new_tokens; ++step) {
            // Taiem fereastra la ultimii max_seq_len tokeni daca depaseste contextul
            std::vector<int> context = ids;
            if (static_cast<int>(context.size()) > config.max_seq_len) {
                context.erase(
                    context.begin(),
                    context.end() - static_cast<std::ptrdiff_t>(config.max_seq_len));
            }

            Math::Matrix logits = forward(context);
            const Math::Vector& next_logits = logits.back();

            int next_id = 0;
            if (temperature <= 0.0) {
                // Greedy argmax
                auto max_it = std::max_element(next_logits.begin(), next_logits.end());
                next_id = static_cast<int>(std::distance(next_logits.begin(), max_it));
            } else {
                // Temperature scaling + optional top-k filtering
                Math::Vector scaled = next_logits;
                for (double& val : scaled) {
                    val /= temperature;
                }

                std::vector<int> candidate_indices(scaled.size());
                std::iota(candidate_indices.begin(), candidate_indices.end(), 0);

                if (top_k > 0 && static_cast<size_t>(top_k) < scaled.size()) {
                    std::partial_sort(
                        candidate_indices.begin(),
                        candidate_indices.begin() + top_k,
                        candidate_indices.end(),
                        [&scaled](int a, int b) { return scaled[a] > scaled[b]; });
                    candidate_indices.resize(static_cast<size_t>(top_k));
                }

                double max_val = -1e30;
                for (int idx : candidate_indices) {
                    if (scaled[idx] > max_val) {
                        max_val = scaled[idx];
                    }
                }

                std::vector<double> probs(candidate_indices.size(), 0.0);
                double sum_exp = 0.0;
                for (size_t i = 0; i < candidate_indices.size(); ++i) {
                    probs[i] = std::exp(scaled[candidate_indices[i]] - max_val);
                    sum_exp += probs[i];
                }
                for (double& p : probs) {
                    p /= sum_exp;
                }

                std::discrete_distribution<size_t> dist(probs.begin(), probs.end());
                next_id = candidate_indices[dist(rng)];
            }

            ids.push_back(next_id);
        }

        return ids;
    }

private:
    static void write_double(std::ofstream& out, double val) {
        out.write(reinterpret_cast<const char*>(&val), sizeof(double));
    }

    static double read_double(std::ifstream& in) {
        double val = 0.0;
        in.read(reinterpret_cast<char*>(&val), sizeof(double));
        return val;
    }

    static void write_int(std::ofstream& out, int val) {
        out.write(reinterpret_cast<const char*>(&val), sizeof(int));
    }

    static int read_int(std::ifstream& in) {
        int val = 0;
        in.read(reinterpret_cast<char*>(&val), sizeof(int));
        return val;
    }

    static void write_vector(std::ofstream& out, const Math::Vector& vec) {
        write_int(out, static_cast<int>(vec.size()));
        for (double v : vec) {
            write_double(out, v);
        }
    }

    static void read_vector(std::ifstream& in, Math::Vector& vec) {
        int n = read_int(in);
        if (n < 0 || static_cast<size_t>(n) != vec.size()) {
            throw std::runtime_error("GPT::load: dimensiune vector incompatibila.");
        }
        for (double& v : vec) {
            v = read_double(in);
        }
    }

    static void write_matrix(std::ofstream& out, const Math::Matrix& mat) {
        int rows = static_cast<int>(mat.size());
        int cols = rows > 0 ? static_cast<int>(mat[0].size()) : 0;
        write_int(out, rows);
        write_int(out, cols);
        for (const auto& row : mat) {
            for (double v : row) {
                write_double(out, v);
            }
        }
    }

    static void read_matrix(std::ifstream& in, Math::Matrix& mat) {
        int rows = read_int(in);
        int cols = read_int(in);
        if (rows < 0 || cols < 0 ||
            static_cast<size_t>(rows) != mat.size() ||
            (rows > 0 && static_cast<size_t>(cols) != mat[0].size())) {
            throw std::runtime_error("GPT::load: dimensiune matrice incompatibila.");
        }
        for (auto& row : mat) {
            for (double& v : row) {
                v = read_double(in);
            }
        }
    }

    void write_linear(std::ofstream& out, const Linear& layer) const {
        write_matrix(out, layer.weights);
        if (layer.use_bias) {
            write_vector(out, layer.bias);
        }
    }

    void read_linear(std::ifstream& in, Linear& layer) {
        read_matrix(in, layer.weights);
        if (layer.use_bias) {
            read_vector(in, layer.bias);
        }
    }

    void write_ln(std::ofstream& out, const LayerNorm& ln) const {
        write_vector(out, ln.gamma);
        write_vector(out, ln.beta);
    }

    void read_ln(std::ifstream& in, LayerNorm& ln) {
        read_vector(in, ln.gamma);
        read_vector(in, ln.beta);
    }

public:
    void save(const std::string& path) const {
        std::ofstream out(path, std::ios::binary);
        if (!out) {
            throw std::runtime_error("GPT::save: nu pot deschide fisierul pentru scriere: " + path);
        }

        // Magic header simplu + configuratie
        constexpr int magic = 0x47505431; // "GPT1"
        write_int(out, magic);
        write_int(out, config.vocab_size);
        write_int(out, config.max_seq_len);
        write_int(out, config.d_model);
        write_int(out, config.num_layers);
        write_int(out, config.num_heads);
        write_int(out, config.mlp_hidden_dim);
        write_int(out, config.causal ? 1 : 0);
        write_int(out, config.attn_bias ? 1 : 0);
        write_int(out, config.mlp_bias ? 1 : 0);
        write_double(out, config.eps);

        write_matrix(out, embeddings.weights);
        write_matrix(out, pos_embeddings.weights);

        for (const auto& block : blocks) {
            write_ln(out, block.ln1);
            write_linear(out, block.attn.w_q);
            write_linear(out, block.attn.w_k);
            write_linear(out, block.attn.w_v);
            write_linear(out, block.attn.w_o);
            write_ln(out, block.ln2);
            write_linear(out, block.mlp.fc1);
            write_linear(out, block.mlp.fc2);
        }

        write_ln(out, final_ln);
        write_linear(out, lm_head);

        if (!out.good()) {
            throw std::runtime_error("GPT::save: eroare la scrierea in fisierul " + path);
        }
    }

    void load(const std::string& path) {
        std::ifstream in(path, std::ios::binary);
        if (!in) {
            throw std::runtime_error("GPT::load: nu pot deschide fisierul pentru citire: " + path);
        }

        constexpr int expected_magic = 0x47505431;
        int magic = read_int(in);
        if (magic != expected_magic) {
            throw std::runtime_error("GPT::load: format de fisier invalid.");
        }

        int v_size = read_int(in);
        int max_len = read_int(in);
        int d_m = read_int(in);
        int n_layers = read_int(in);
        int n_heads = read_int(in);
        int mlp_h = read_int(in);
        bool causal_in = read_int(in) != 0;
        bool attn_b = read_int(in) != 0;
        bool mlp_b = read_int(in) != 0;
        double eps_in = read_double(in);

        if (v_size != config.vocab_size || max_len != config.max_seq_len ||
            d_m != config.d_model || n_layers != config.num_layers ||
            n_heads != config.num_heads || mlp_h != config.mlp_hidden_dim ||
            causal_in != config.causal || attn_b != config.attn_bias ||
            mlp_b != config.mlp_bias || std::abs(eps_in - config.eps) > 1e-12) {
            throw std::runtime_error("GPT::load: configuratia din fisier nu coincide cu modelul curent.");
        }

        read_matrix(in, embeddings.weights);
        read_matrix(in, pos_embeddings.weights);

        for (auto& block : blocks) {
            read_ln(in, block.ln1);
            read_linear(in, block.attn.w_q);
            read_linear(in, block.attn.w_k);
            read_linear(in, block.attn.w_v);
            read_linear(in, block.attn.w_o);
            read_ln(in, block.ln2);
            read_linear(in, block.mlp.fc1);
            read_linear(in, block.mlp.fc2);
        }

        read_ln(in, final_ln);
        read_linear(in, lm_head);

        if (!in.good()) {
            throw std::runtime_error("GPT::load: fisier corupt sau trunchiat.");
        }
        zero_grad();
    }
    
};