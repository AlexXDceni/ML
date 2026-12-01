#include <iostream>
#include <string>
#include <vector>

#include "../gpt.hpp"
#include "../arhitecture/tokenizer.hpp"

int main() {
    auto [merges, vocab] = Tokenizer::load_json("../model/tokenizer.json");

    GPTConfig cfg;
    cfg.vocab_size = static_cast<int>(vocab.size());
    cfg.max_seq_len = 128;
    cfg.d_model = 512;
    cfg.num_layers = 2;
    cfg.num_heads = 8;

    GPT model(cfg);
    model.load("../model/gpt_model.bin");

    std::string prompt;
    std::cout << "Prompt: ";
    std::getline(std::cin, prompt);
    if (prompt.empty()) {
        prompt = "This is";
    }

    auto prompt_ids = Tokenizer::encode(prompt, merges, vocab);
    // temperature = 0.0 => greedy; pune ex. 0.7 pentru sampling variat
    // auto out_ids = model.generate(prompt_ids, 12, 0.0, 0, 42);
    auto out_ids = model.generate(prompt_ids, 24, 0.7, 20, 42);
    
    std::cout << "Output: " << Tokenizer::decode(out_ids, vocab) << "\n";
    return 0;
}