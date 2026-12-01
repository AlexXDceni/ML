#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "../arhitecture/adamw.hpp"
#include "../gpt.hpp"
#include "../arhitecture/loss.hpp"
#include "../arhitecture/tokenizer.hpp"

namespace fs = std::filesystem;

static bool has_allowed_extension(const fs::path& p) {
    std::string ext = p.extension().string();
    for (char& c : ext) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return ext == ".txt" || ext == ".md" || ext == ".cpp" || ext == ".hpp" || ext == ".h";
}

static std::vector<int> collect_corpus_tokens(
    const fs::path& folder,
    const auto& merges,
    const auto& vocab) {
    std::vector<int> corpus;
    if (!fs::exists(folder) || !fs::is_directory(folder)) {
        throw std::runtime_error("Folder invalid: " + folder.string());
    }

    const int vocab_size = static_cast<int>(vocab.size());
    size_t files_read = 0;
    size_t out_of_range_total = 0;
    int min_bad_id = 0;
    int max_bad_id = 0;
    bool has_bad = false;
    std::map<std::string, size_t> bad_by_ext;

    for (const auto& entry : fs::recursive_directory_iterator(folder)) {
        if (!entry.is_regular_file()) continue;
        const fs::path& p = entry.path();
        if (!has_allowed_extension(p)) continue;
        if (fs::file_size(p) > 2 * 1024 * 1024) continue;

        std::ifstream in(p, std::ios::binary);
        if (!in) continue;

        std::ostringstream ss;
        ss << in.rdbuf();
        std::string content = ss.str();
        if (content.empty()) continue;

        std::string ext = p.extension().string();
        for (char& c : ext) {
            c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        }

        auto ids = Tokenizer::encode(content, merges, vocab);
        for (int id : ids) {
            if (id >= 0 && id < vocab_size) {
                corpus.push_back(id);
            } else {
                ++out_of_range_total;
                bad_by_ext[ext]++;
                if (!has_bad) {
                    min_bad_id = max_bad_id = id;
                    has_bad = true;
                } else {
                    if (id < min_bad_id) min_bad_id = id;
                    if (id > max_bad_id) max_bad_id = id;
                }
            }
        }
        ++files_read;
    }

    std::cout << "Fisiere citite: " << files_read << " | Tokeni valizi: " << corpus.size() << "\n";
    if (out_of_range_total > 0) {
        std::cout << "Tokeni in afara [0, " << vocab_size << "): " << out_of_range_total
                  << " (min_id=" << min_bad_id << ", max_bad_id=" << max_bad_id << ")\n";
        for (const auto& [ext, cnt] : bad_by_ext) {
            std::cout << "  - " << (ext.empty() ? "<fara_ext>" : ext) << ": " << cnt << "\n";
        }
    }
    return corpus;
}

static double compute_and_clip_grad_norm(GPT& model, double max_norm) {
    double sum_sq = 0.0;

    auto add_mat = [&sum_sq](const Math::Matrix& g) {
        for (const auto& row : g) {
            for (double v : row) {
                sum_sq += v * v;
            }
        }
    };
    auto add_vec = [&sum_sq](const Math::Vector& g) {
        for (double v : g) {
            sum_sq += v * v;
        }
    };

    add_mat(model.embeddings.grad_table);
    add_mat(model.lm_head.grad_weights);
    if (model.lm_head.use_bias) add_vec(model.lm_head.grad_bias);
    add_vec(model.final_ln.grad_gamma);
    add_vec(model.final_ln.grad_beta);

    for (const auto& b : model.blocks) {
        add_vec(b.ln1.grad_gamma);
        add_vec(b.ln1.grad_beta);
        add_mat(b.attn.w_q.grad_weights);
        add_mat(b.attn.w_k.grad_weights);
        add_mat(b.attn.w_v.grad_weights);
        add_mat(b.attn.w_o.grad_weights);
        if (b.attn.w_q.use_bias) add_vec(b.attn.w_q.grad_bias);
        if (b.attn.w_k.use_bias) add_vec(b.attn.w_k.grad_bias);
        if (b.attn.w_v.use_bias) add_vec(b.attn.w_v.grad_bias);
        if (b.attn.w_o.use_bias) add_vec(b.attn.w_o.grad_bias);
        add_vec(b.ln2.grad_gamma);
        add_vec(b.ln2.grad_beta);
        add_mat(b.mlp.fc1.grad_weights);
        add_mat(b.mlp.fc2.grad_weights);
        if (b.mlp.fc1.use_bias) add_vec(b.mlp.fc1.grad_bias);
        if (b.mlp.fc2.use_bias) add_vec(b.mlp.fc2.grad_bias);
    }

    double norm = std::sqrt(sum_sq);
    if (norm > max_norm && norm > 0.0) {
        double scale = max_norm / norm;
        auto scale_mat = [scale](Math::Matrix& g) {
            for (auto& row : g) {
                for (double& v : row) v *= scale;
            }
        };
        auto scale_vec = [scale](Math::Vector& g) {
            for (double& v : g) v *= scale;
        };

        scale_mat(model.embeddings.grad_table);
        scale_mat(model.lm_head.grad_weights);
        if (model.lm_head.use_bias) scale_vec(model.lm_head.grad_bias);
        scale_vec(model.final_ln.grad_gamma);
        scale_vec(model.final_ln.grad_beta);

        for (auto& b : model.blocks) {
            scale_vec(b.ln1.grad_gamma);
            scale_vec(b.ln1.grad_beta);
            scale_mat(b.attn.w_q.grad_weights);
            scale_mat(b.attn.w_k.grad_weights);
            scale_mat(b.attn.w_v.grad_weights);
            scale_mat(b.attn.w_o.grad_weights);
            if (b.attn.w_q.use_bias) scale_vec(b.attn.w_q.grad_bias);
            if (b.attn.w_k.use_bias) scale_vec(b.attn.w_k.grad_bias);
            if (b.attn.w_v.use_bias) scale_vec(b.attn.w_v.grad_bias);
            if (b.attn.w_o.use_bias) scale_vec(b.attn.w_o.grad_bias);
            scale_vec(b.ln2.grad_gamma);
            scale_vec(b.ln2.grad_beta);
            scale_mat(b.mlp.fc1.grad_weights);
            scale_mat(b.mlp.fc2.grad_weights);
            if (b.mlp.fc1.use_bias) scale_vec(b.mlp.fc1.grad_bias);
            if (b.mlp.fc2.use_bias) scale_vec(b.mlp.fc2.grad_bias);
        }
    }
    return norm;
}

int main() {
    auto [merges, vocab] = Tokenizer::load_json("../model/tokenizer.json");
    auto corpus = collect_corpus_tokens("../../.data", merges, vocab);

    const int vocab_size = static_cast<int>(vocab.size());
    std::vector<int> clean_corpus;
    clean_corpus.reserve(corpus.size());
    size_t invalid_count = 0;

    for (int id : corpus) {
        if (id >= 0 && id < vocab_size) {
            clean_corpus.push_back(id);
        } else {
            ++invalid_count;
        }
    }

    if (invalid_count > 0) {
        std::cout << "Tokeni ignorati (in afara vocabularului [0, " << vocab_size << ")): "
                  << invalid_count << "\n";
    }
    corpus.swap(clean_corpus);

    const int block_size = 32;
    if (static_cast<int>(corpus.size()) <= block_size) {
        std::cerr << "Corpus prea mic pentru block_size = " << block_size << "\n";
        return 1;
    }

    GPTConfig cfg;
    cfg.vocab_size = static_cast<int>(vocab.size());
    cfg.max_seq_len = 128;
    cfg.d_model = 512;
    cfg.num_layers = 2;
    cfg.num_heads = 8;

    GPT model(cfg);
    AdamW optimizer(3e-4, 0.9, 0.999, 1e-8, 0.01);
    model.register_parameters(optimizer);

    std::mt19937 rng(42);
    std::uniform_int_distribution<size_t> start_dist(0, corpus.size() - static_cast<size_t>(block_size) - 1);




    const int STEPS = 2000;



    for (int step = 0; step < STEPS; ++step) {
        size_t start = start_dist(rng);
        std::vector<int> input_ids(corpus.begin() + start, corpus.begin() + start + block_size);
        std::vector<int> target_ids(corpus.begin() + start + 1, corpus.begin() + start + block_size + 1);

        auto logits = model.forward(input_ids);
        auto ce = Loss::cross_entropy_with_grad(logits, target_ids);

        model.backward(ce.grad_logits);
        double gnorm = compute_and_clip_grad_norm(model, 1.0);
        optimizer.step();

        if (step % 20 == 0 || step == STEPS - 1) {
            std::cout << "Step " << step << " | Loss: " << ce.loss << " | grad_norm: " << gnorm << "\n";
        }
    }

    model.save("../model/gpt_model.bin");
    std::cout << "Salvat in ../model/gpt_model.bin\n";
    return 0;
}