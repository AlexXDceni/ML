#pragma once
#include <algorithm>
#include <cctype>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include <filesystem>

#include "../../external/json.hpp"

class Tokenizer {
public:
    using Pair = std::pair<std::string, std::string>;
    using Merges = std::vector<Pair>;
    using Vocab = std::unordered_map<std::string, int>;
    
    static constexpr const char* SOS_TOKEN = "<SOS>";
    static constexpr const char* EOS_TOKEN = "<EOS>"; 
    static constexpr const char* UNK_TOKEN = "<UNK>";  


    // 1. Pre-tokenizare: separa cuvinte, punctuatie si spatii/newline
    static inline std::vector<std::string> pre_tokenize(const std::string& text);

    static inline std::map<Pair, int> get_pair_frequencies(
        const std::unordered_map<std::string, std::vector<std::string>>& vocab,
        const std::unordered_map<std::string, int>& piece_counts);

    static inline std::unordered_map<std::string, std::vector<std::string>> merge_pair(
        const std::unordered_map<std::string, std::vector<std::string>>& vocab,
        const Pair& pair);

    static inline Merges learn_bpe(
        const std::vector<std::string>& corpus,
        int num_merges = 3);

    static inline Merges learn_bpe_from_file(
        const std::string& file_path,
        int num_merges = 3,
        Vocab* out_vocab = nullptr);

    static inline std::vector<std::string> apply_bpe(
        const std::string& piece,
        const Merges& merges);

    static inline Vocab build_vocab(
        const std::vector<std::string>& corpus,
        const Merges& merges);

    static inline std::vector<int> encode_piece(
        const std::string& piece,
        const Merges& merges,
        const Vocab& vocab);

    static inline std::vector<int> encode(
        const std::string& text,
        const Merges& merges,
        const Vocab& vocab, 
        bool add_special_chars = false);

    static inline std::vector<int> encode_file(
        const std::string& file_path,
        const Merges& merges,
        const Vocab& vocab,
        bool add_special_chars = false);

    static inline std::string decode(
        const std::vector<int>& ids,
        const Vocab& vocab);
    
    static inline std::string decode(
        const std::vector<std::vector<double>>& matrix,
        const Vocab& vocab);

    static inline void save(
        const std::string& path,
        const Merges& merges,
        const Vocab& vocab);

    static inline std::pair<Merges, Vocab> load(
        const std::string& path);

    static inline void save_json(
        const std::string& file_path,
        const Merges& merges,
        const Vocab& vocab);

    static inline std::pair<Merges, Vocab> load_json(
        const std::string& file_path);

    static inline Merges learn_bpe_from_directory(
        const std::string& root_dir,
        int num_merges = 100,
        Vocab* out_vocab = nullptr);
    
    static inline std::string clean_utf8(const std::string& s);

private:
    static inline std::string normalize_text(const std::string& text);
    static inline std::string escape_token(const std::string& s);
    static inline std::string unescape_token(const std::string& s);
    using Json = nlohmann::json;
};

// --- Escapare pentru salvare sigura in fisiere text ---

inline std::string Tokenizer::escape_token(const std::string& s) {
    std::string out;
    out.reserve(s.size() * 2);
    for (char c : s) {
        if (c == '\\') out += "\\\\";
        else if (c == ' ') out += "\\s";
        else if (c == '\n') out += "\\n";
        else if (c == '\t') out += "\\t";
        else if (c == '\r') out += "\\r";
        else out += c;
    }
    return out;
}

inline std::string Tokenizer::unescape_token(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '\\' && i + 1 < s.size()) {
            char next = s[++i];
            if (next == '\\') out += '\\';
            else if (next == 's') out += ' ';
            else if (next == 'n') out += '\n';
            else if (next == 't') out += '\t';
            else if (next == 'r') out += '\r';
            else out += next;
        } else {
            out += s[i];
        }
    }
    return out;
}

// --- Pre-tokenizare ---

inline std::string Tokenizer::normalize_text(const std::string& text) {
    std::string utf8_safe = clean_utf8(text);
    std::string out;
    out.reserve(utf8_safe.size());

    const size_t n = utf8_safe.size();
    size_t i = 0;

    while (i < n) {
        unsigned char b0 = static_cast<unsigned char>(utf8_safe[i]);

        // 1. ASCII simplu (1 octet)
        if (b0 < 0x80) {
            out.push_back(static_cast<char>(b0));
            ++i;
            continue;
        }

        // 2. Secventa UTF-8 pe 2 octeti (diacriticele romanesti sunt aici)
        if ((b0 & 0xE0) == 0xC0 && i + 1 < n) {
            unsigned char b1 = static_cast<unsigned char>(utf8_safe[i + 1]);
            if ((b1 & 0xC0) == 0x80) {
                // Normalizare sedila -> virgula:
                // Ş (U+015E: C5 9E) -> Ș (U+0218: C8 98)
                // ş (U+015F: C5 9F) -> ș (U+0219: C8 99)
                // Ţ (U+0162: C5 A2) -> Ț (U+021A: C8 9A)
                // ţ (U+0163: C5 A3) -> ț (U+021B: C8 9B)
                if (b0 == 0xC5 && b1 == 0x9E) {
                    out += "\xC8\x98";
                } else if (b0 == 0xC5 && b1 == 0x9F) {
                    out += "\xC8\x99";
                } else if (b0 == 0xC5 && b1 == 0xA2) {
                    out += "\xC8\x9A";
                } else if (b0 == 0xC5 && b1 == 0xA3) {
                    out += "\xC8\x9B";
                } else {
                    out.push_back(static_cast<char>(b0));
                    out.push_back(static_cast<char>(b1));
                }
                i += 2;
                continue;
            }
        }

        // 3. Secventa UTF-8 pe 3 octeti
        if ((b0 & 0xF0) == 0xE0 && i + 2 < n) {
            unsigned char b1 = static_cast<unsigned char>(utf8_safe[i + 1]);
            unsigned char b2 = static_cast<unsigned char>(utf8_safe[i + 2]);
            if ((b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80) {
                // Ignoram U+FFFD (EF BF BD - replacement char)
                if (!(b0 == 0xEF && b1 == 0xBF && b2 == 0xBD)) {
                    out.push_back(static_cast<char>(b0));
                    out.push_back(static_cast<char>(b1));
                    out.push_back(static_cast<char>(b2));
                }
                i += 3;
                continue;
            }
        }

        // 4. Secventa UTF-8 pe 4 octeti
        if ((b0 & 0xF8) == 0xF0 && i + 3 < n) {
            unsigned char b1 = static_cast<unsigned char>(utf8_safe[i + 1]);
            unsigned char b2 = static_cast<unsigned char>(utf8_safe[i + 2]);
            unsigned char b3 = static_cast<unsigned char>(utf8_safe[i + 3]);
            if ((b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80 && (b3 & 0xC0) == 0x80) {
                out.push_back(static_cast<char>(b0));
                out.push_back(static_cast<char>(b1));
                out.push_back(static_cast<char>(b2));
                out.push_back(static_cast<char>(b3));
                i += 4;
                continue;
            }
        }

        ++i;
    }

    return out;
}

inline std::vector<std::string> Tokenizer::pre_tokenize(const std::string& text) {
    std::string clean_text = normalize_text(text);
    std::vector<std::string> pieces;
    std::string current_word;

    auto flush_word = [&]() {
        if (!current_word.empty()) {
            pieces.push_back(std::move(current_word));
            current_word.clear();
        }
    };

    for (unsigned char uc : clean_text) {
        char c = static_cast<char>(uc);
        if (std::isalnum(uc) || uc >= 0x80) {
            current_word.push_back(c);
        } else {
            flush_word();
            if (c != '\r') { // ignoram \r din CRLF (Windows)
                pieces.emplace_back(1, c);
            }
        }
    }
    flush_word();

    return pieces;
}

inline std::string Tokenizer::clean_utf8(const std::string& s) {
    std::string out;
    out.reserve(s.size());

    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        unsigned char c0 = static_cast<unsigned char>(s[i]);
        if (c0 < 0x80) {
            out.push_back(static_cast<char>(c0));
            ++i;
        } else if ((c0 & 0xE0) == 0xC0 && i + 1 < n) {
            unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
            if ((c1 & 0xC0) == 0x80) {
                out.push_back(static_cast<char>(c0));
                out.push_back(static_cast<char>(c1));
                i += 2;
            } else {
                ++i;
            }
        } else if ((c0 & 0xF0) == 0xE0 && i + 2 < n) {
            unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
            unsigned char c2 = static_cast<unsigned char>(s[i + 2]);
            if ((c1 & 0xC0) == 0x80 && (c2 & 0xC0) == 0x80) {
                out.push_back(static_cast<char>(c0));
                out.push_back(static_cast<char>(c1));
                out.push_back(static_cast<char>(c2));
                i += 3;
            } else {
                ++i;
            }
        } else if ((c0 & 0xF8) == 0xF0 && i + 3 < n) {
            unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
            unsigned char c2 = static_cast<unsigned char>(s[i + 2]);
            unsigned char c3 = static_cast<unsigned char>(s[i + 3]);
            if ((c1 & 0xC0) == 0x80 && (c2 & 0xC0) == 0x80 && (c3 & 0xC0) == 0x80) {
                out.push_back(static_cast<char>(c0));
                out.push_back(static_cast<char>(c1));
                out.push_back(static_cast<char>(c2));
                out.push_back(static_cast<char>(c3));
                i += 4;
            } else {
                ++i;
            }
        } else {
            ++i;
        }
    }
    return out;
}

// --- Algoritmul BPE ---

inline std::map<Tokenizer::Pair, int> Tokenizer::get_pair_frequencies(
    const std::unordered_map<std::string, std::vector<std::string>>& vocab,
    const std::unordered_map<std::string, int>& piece_counts) {

    std::map<Pair, int> pairs;

    for (const auto& [piece, tokens] : vocab) {
        if (tokens.size() < 2) continue;

        auto count_it = piece_counts.find(piece);
        int weight = (count_it != piece_counts.end()) ? count_it->second : 1;

        for (size_t i = 0; i + 1 < tokens.size(); ++i) {
            pairs[{tokens[i], tokens[i + 1]}] += weight;
        }
    }

    return pairs;
}

inline std::unordered_map<std::string, std::vector<std::string>> Tokenizer::merge_pair(
    const std::unordered_map<std::string, std::vector<std::string>>& vocab,
    const Pair& pair) {

    std::unordered_map<std::string, std::vector<std::string>> new_vocab;
    new_vocab.reserve(vocab.size());

    for (const auto& [piece, tokens] : vocab) {
        std::vector<std::string> new_tokens;
        new_tokens.reserve(tokens.size());

        size_t i = 0;
        while (i < tokens.size()) {
            if (i + 1 < tokens.size() &&
                tokens[i] == pair.first &&
                tokens[i + 1] == pair.second) {
                new_tokens.push_back(tokens[i] + tokens[i + 1]);
                i += 2;
            } else {
                new_tokens.push_back(tokens[i]);
                ++i;
            }
        }

        new_vocab[piece] = std::move(new_tokens);
    }

    return new_vocab;
}

inline Tokenizer::Merges Tokenizer::learn_bpe(
    const std::vector<std::string>& corpus,
    int num_merges) {

    std::unordered_map<std::string, int> piece_counts;
    for (const auto& text : corpus) {
        for (const auto& piece : pre_tokenize(text)) {
            piece_counts[piece]++;
        }
    }

    std::unordered_map<std::string, std::vector<std::string>> vocab;
    vocab.reserve(piece_counts.size());

    for (const auto& [piece, count] : piece_counts) {
        std::vector<std::string> chars;
        chars.reserve(piece.size());
        for (char c : piece) {
            chars.push_back(std::string(1, c));
        }
        vocab[piece] = std::move(chars);
    }

    Merges merges;
    merges.reserve(num_merges > 0 ? static_cast<size_t>(num_merges) : 0);

    for (int step = 0; step < num_merges; ++step) {
        auto pair_frequencies = get_pair_frequencies(vocab, piece_counts);
        if (pair_frequencies.empty()) break;

        auto most_frequent = std::max_element(
            pair_frequencies.begin(),
            pair_frequencies.end(),
            [](const auto& a, const auto& b) {
                return a.second < b.second;
            }
        );

        if (most_frequent == pair_frequencies.end() || most_frequent->second <= 0) {
            break;
        }

        merges.push_back(most_frequent->first);
        vocab = merge_pair(vocab, most_frequent->first);
    }

    return merges;
}

inline Tokenizer::Merges Tokenizer::learn_bpe_from_file(
    const std::string& file_path,
    int num_merges,
    Vocab* out_vocab) {

    std::ifstream file(file_path, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Nu am putut deschide fisierul de antrenare: " + file_path);
    }

    std::ostringstream ss;
    ss << file.rdbuf();
    std::string content = ss.str();

    auto pieces = pre_tokenize(content);

    std::unordered_map<std::string, int> piece_counts;
    Vocab char_vocab;
    int next_id = 0;

    if (out_vocab) {
        char_vocab[UNK_TOKEN] = next_id++;
        char_vocab[SOS_TOKEN] = next_id++;
        char_vocab[EOS_TOKEN] = next_id++;
    }

    for (const auto& piece : pieces) {
        piece_counts[piece]++;
        if (out_vocab) {
            for (char c : piece) {
                std::string ch(1, c);
                if (char_vocab.find(ch) == char_vocab.end()) {
                    char_vocab[ch] = next_id++;
                }
            }
        }
    }

    std::unordered_map<std::string, std::vector<std::string>> vocab;
    vocab.reserve(piece_counts.size());

    for (const auto& [piece, count] : piece_counts) {
        std::vector<std::string> chars;
        chars.reserve(piece.size());
        for (char c : piece) {
            chars.push_back(std::string(1, c));
        }
        vocab[piece] = std::move(chars);
    }

    Merges merges;
    merges.reserve(num_merges > 0 ? static_cast<size_t>(num_merges) : 0);

    for (int step = 0; step < num_merges; ++step) {
        auto pair_frequencies = get_pair_frequencies(vocab, piece_counts);
        if (pair_frequencies.empty()) break;

        auto most_frequent = std::max_element(
            pair_frequencies.begin(),
            pair_frequencies.end(),
            [](const auto& a, const auto& b) {
                return a.second < b.second;
            }
        );

        if (most_frequent == pair_frequencies.end() || most_frequent->second <= 0) {
            break;
        }

        merges.push_back(most_frequent->first);
        if (out_vocab) {
            std::string merged_token = most_frequent->first.first + most_frequent->first.second;
            if (char_vocab.find(merged_token) == char_vocab.end()) {
                char_vocab[merged_token] = next_id++;
            }
        }
        vocab = merge_pair(vocab, most_frequent->first);
    }

    if (out_vocab) {
        *out_vocab = std::move(char_vocab);
    }

    return merges;
}

inline std::vector<std::string> Tokenizer::apply_bpe(
    const std::string& piece,
    const Merges& merges) {

    std::vector<std::string> tokens;
    tokens.reserve(piece.size());
    for (char c : piece) {
        tokens.push_back(std::string(1, c));
    }

    for (const auto& pair : merges) {
        if (tokens.size() < 2) break;

        std::vector<std::string> new_tokens;
        new_tokens.reserve(tokens.size());

        size_t i = 0;
        while (i < tokens.size()) {
            if (i + 1 < tokens.size() &&
                tokens[i] == pair.first &&
                tokens[i + 1] == pair.second) {
                new_tokens.push_back(tokens[i] + tokens[i + 1]);
                i += 2;
            } else {
                new_tokens.push_back(tokens[i]);
                ++i;
            }
        }

        tokens = std::move(new_tokens);
    }

    return tokens;
}

inline Tokenizer::Vocab Tokenizer::build_vocab(
    const std::vector<std::string>& corpus,
    const Merges& merges) {

    Vocab vocab;
    int next_id = 0;
    vocab[UNK_TOKEN] = next_id++;
    vocab[SOS_TOKEN] = next_id++;
    vocab[EOS_TOKEN] = next_id++;

    for (const auto& text : corpus) {
        for (const auto& piece : pre_tokenize(text)) {
            for (char c : piece) {
                std::string ch(1, c);
                if (vocab.find(ch) == vocab.end()) {
                    vocab[ch] = next_id++;
                }
            }
        }
    }

    for (const auto& pair : merges) {
        std::string merged_token = pair.first + pair.second;
        if (vocab.find(merged_token) == vocab.end()) {
            vocab[merged_token] = next_id++;
        }
    }

    return vocab;
}

inline std::vector<int> Tokenizer::encode_piece(
    const std::string& piece,
    const Merges& merges,
    const Vocab& vocab) {

    auto tokens = apply_bpe(piece, merges);
    std::vector<int> ids;
    ids.reserve(tokens.size());

    auto unk_it = vocab.find(UNK_TOKEN);
    int unk_id = (unk_it != vocab.end()) ? unk_it->second : -1;

    for (const auto& token : tokens) {
        auto it = vocab.find(token);
        if (it != vocab.end()) {
            ids.push_back(it->second);
        } else if (unk_id != -1) {
            ids.push_back(unk_id);
        }
    }

    return ids;
}

inline std::vector<int> Tokenizer::encode(
    const std::string& text,
    const Merges& merges,
    const Vocab& vocab,
    bool add_special_chars) {

    std::vector<int> ids;

    if (add_special_chars) {
        auto sos_it = vocab.find(SOS_TOKEN);
        if (sos_it != vocab.end()) {
            ids.push_back(sos_it->second);
        }
    }

    for (const auto& piece : pre_tokenize(text)) {
        auto piece_ids = encode_piece(piece, merges, vocab);
        ids.insert(ids.end(), piece_ids.begin(), piece_ids.end());
    }

    if (add_special_chars) {
        auto eos_it = vocab.find(EOS_TOKEN);
        if (eos_it != vocab.end()) {
            ids.push_back(eos_it->second);
        }
    }

    return ids;
}

inline std::vector<int> Tokenizer::encode_file(
    const std::string& file_path,
    const Merges& merges,
    const Vocab& vocab,
    bool add_special_chars) {

    std::ifstream file(file_path, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Nu am putut deschide fisierul de intrare: " + file_path);
    }

    std::ostringstream ss;
    ss << file.rdbuf();
    return encode(ss.str(), merges, vocab, add_special_chars);
}

inline std::string Tokenizer::decode(
    const std::vector<int>& ids,
    const Vocab& vocab) {

    std::unordered_map<int, std::string> id_to_token;
    id_to_token.reserve(vocab.size());
    for (const auto& [token, id] : vocab) {
        id_to_token[id] = token;
    }

    std::string result;
    for (int id : ids) {
        auto it = id_to_token.find(id);
        if (it != id_to_token.end()) {
            if (it->second == UNK_TOKEN) {
                result += "?";
            } else if (it->second == SOS_TOKEN || it->second == EOS_TOKEN) {
                // ignoram marcajele de inceput/sfarsit la decodare
            } else {
                result += it->second;
            }
        }
    }

    return result;
}

inline std::string Tokenizer::decode(
    const std::vector<std::vector<double>>& matrix,
    const Vocab& vocab) {

    std::vector<int> ids;
    ids.reserve(matrix.size());

    for (const auto& row : matrix) {
        if (row.empty()) continue;
        auto best_it = std::max_element(row.begin(), row.end());
        int best_id = static_cast<int>(std::distance(row.begin(), best_it));
        ids.push_back(best_id);
    }

    return decode(ids, vocab);
}

// --- Save and Load ---

inline void Tokenizer::save(
    const std::string& path,
    const Merges& merges,
    const Vocab& vocab) {

    namespace fs = std::filesystem;
    fs::path dir_path(path);
    if (!dir_path.empty()) {
        fs::create_directories(dir_path);
    }

    const fs::path merges_path = dir_path / "merges.txt";
    const fs::path vocab_path = dir_path / "vocab.txt";

    std::ofstream merges_file(merges_path);
    if (!merges_file.is_open()) {
        throw std::runtime_error("Nu am putut crea fisierul: " + merges_path.string());
    }
    for (const auto& [first, second] : merges) {
        merges_file << escape_token(first) << " " << escape_token(second) << "\n";
    }

    std::ofstream vocab_file(vocab_path);
    if (!vocab_file.is_open()) {
        throw std::runtime_error("Nu am putut crea fisierul: " + vocab_path.string());
    }

    std::vector<std::pair<int, std::string>> sorted_vocab;
    sorted_vocab.reserve(vocab.size());
    for (const auto& [token, id] : vocab) {
        sorted_vocab.emplace_back(id, token);
    }
    std::sort(sorted_vocab.begin(), sorted_vocab.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });

    for (const auto& [id, token] : sorted_vocab) {
        vocab_file << id << " " << escape_token(token) << "\n";
    }
}

inline std::pair<Tokenizer::Merges, Tokenizer::Vocab> Tokenizer::load(
    const std::string& path) {

    const std::string merges_path = path + "/merges.txt";
    const std::string vocab_path = path + "/vocab.txt";

    std::ifstream merges_file(merges_path);
    if (!merges_file.is_open()) {
        throw std::runtime_error("Nu am putut deschide fisierul: " + merges_path);
    }

    std::ifstream vocab_file(vocab_path);
    if (!vocab_file.is_open()) {
        throw std::runtime_error("Nu am putut deschide fisierul: " + vocab_path);
    }

    Merges merges;
    std::string first, second;
    while (merges_file >> first >> second) {
        merges.emplace_back(unescape_token(first), unescape_token(second));
    }

    Vocab vocab;
    int id;
    std::string token;
    while (vocab_file >> id >> token) {
        vocab[unescape_token(token)] = id;
    }

    return {merges, vocab};
}

inline void Tokenizer::save_json(
    const std::string& file_path,
    const Merges& merges,
    const Vocab& vocab) {

    namespace fs = std::filesystem;
    fs::path out_path(file_path);
    if (out_path.has_parent_path()) {
        fs::create_directories(out_path.parent_path());
    }

    std::vector<std::pair<int, std::string>> sorted_vocab;
    sorted_vocab.reserve(vocab.size());
    for (const auto& [token, id] : vocab) {
        sorted_vocab.emplace_back(id, token);
    }
    std::sort(sorted_vocab.begin(), sorted_vocab.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });

    nlohmann::ordered_json j;
    j["special_tokens"] = {
        {"unk", UNK_TOKEN},
        {"sos", SOS_TOKEN},
        {"eos", EOS_TOKEN}
    };

    nlohmann::ordered_json j_vocab = nlohmann::ordered_json::object();
    for (const auto& [id, token] : sorted_vocab) {
        j_vocab[clean_utf8(token)] = id;
    }
    j["vocab"] = std::move(j_vocab);

    j["merges"] = Json::array();
    for (const auto& [first, second] : merges) {
        j["merges"].push_back({clean_utf8(first), clean_utf8(second)});
    }

    std::ofstream out(out_path, std::ios::binary);
    if (!out.is_open()) {
        throw std::runtime_error("Nu am putut crea fisierul: " + out_path.string());
    }

    out << j.dump(2) << "\n";
}

inline std::pair<Tokenizer::Merges, Tokenizer::Vocab> Tokenizer::load_json(
    const std::string& file_path) {

    std::ifstream in(file_path, std::ios::binary);
    if (!in.is_open()) {
        throw std::runtime_error("Nu am putut deschide fisierul: " + file_path);
    }

    Json j;
    in >> j;

    Vocab vocab;
    if (j.contains("vocab") && j["vocab"].is_object()) {
        vocab.reserve(j["vocab"].size());
        for (const auto& [token, id_val] : j["vocab"].items()) {
            vocab[token] = id_val.get<int>();
        }
    }

    Merges merges;
    if (j.contains("merges") && j["merges"].is_array()) {
        merges.reserve(j["merges"].size());
        for (const auto& item : j["merges"]) {
            if (item.is_array() && item.size() == 2) {
                merges.emplace_back(item[0].get<std::string>(), item[1].get<std::string>());
            }
        }
    }

    return {merges, vocab};
}


inline Tokenizer::Merges Tokenizer::learn_bpe_from_directory(
    const std::string& root_dir,
    int num_merges,
    Vocab* out_vocab) {

    namespace fs = std::filesystem;

    fs::path root_path(root_dir);
    if (!fs::exists(root_path) || !fs::is_directory(root_path)) {
        throw std::runtime_error("Folderul nu exista sau nu este director: " + root_dir);
    }

    std::unordered_map<std::string, int> piece_counts;
    Vocab char_vocab;
    int next_id = 0;

    if (out_vocab) {
        char_vocab[UNK_TOKEN] = next_id++;
        char_vocab[SOS_TOKEN] = next_id++;
        char_vocab[EOS_TOKEN] = next_id++;
    }

    size_t txt_files_count = 0;

    for (const auto& entry : fs::recursive_directory_iterator(root_path)) {
        if (!entry.is_regular_file()) continue;

        auto ext = entry.path().extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });

        if (ext != ".txt") continue; // ignora .webm si orice alt format

        std::ifstream file(entry.path(), std::ios::binary);
        if (!file.is_open()) {
            throw std::runtime_error("Nu am putut deschide fisierul: " + entry.path().string());
        }

        std::ostringstream ss;
        ss << file.rdbuf();

        for (const auto& piece : pre_tokenize(ss.str())) {
            piece_counts[piece]++;
            if (out_vocab) {
                for (char c : piece) {
                    std::string ch(1, c);
                    if (char_vocab.find(ch) == char_vocab.end()) {
                        char_vocab[ch] = next_id++;
                    }
                }
            }
        }

        ++txt_files_count;
    }

    if (txt_files_count == 0) {
        throw std::runtime_error("Nu am gasit niciun fisier .txt in: " + root_dir);
    }

    std::unordered_map<std::string, std::vector<std::string>> vocab;
    vocab.reserve(piece_counts.size());

    for (const auto& [piece, count] : piece_counts) {
        std::vector<std::string> chars;
        chars.reserve(piece.size());
        for (char c : piece) {
            chars.push_back(std::string(1, c));
        }
        vocab[piece] = std::move(chars);
    }

    Merges merges;
    merges.reserve(num_merges > 0 ? static_cast<size_t>(num_merges) : 0);

    for (int step = 0; step < num_merges; ++step) {
        auto pair_frequencies = get_pair_frequencies(vocab, piece_counts);
        if (pair_frequencies.empty()) break;

        auto most_frequent = std::max_element(
            pair_frequencies.begin(),
            pair_frequencies.end(),
            [](const auto& a, const auto& b) {
                return a.second < b.second;
            }
        );

        if (most_frequent == pair_frequencies.end() || most_frequent->second <= 0) {
            break;
        }

        merges.push_back(most_frequent->first);
        if (out_vocab) {
            std::string merged_token = most_frequent->first.first + most_frequent->first.second;
            if (char_vocab.find(merged_token) == char_vocab.end()) {
                char_vocab[merged_token] = next_id++;
            }
        }
        vocab = merge_pair(vocab, most_frequent->first);
    }

    if (out_vocab) {
        *out_vocab = std::move(char_vocab);
    }

    return merges;
}




