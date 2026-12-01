#include <iostream>
#include <string>
using namespace std;

#include "../arhitecture/tokenizer.hpp"

#define CORPUS_FILE "../../.data/corpus.txt"
#define CORPUS_DIR "../../.data/"

#define NUM_MERGES 2000

int main() {


    //* Learn Vocab from file
    // Tokenizer::Vocab vocab;
    // Tokenizer::Merges merges;
    // auto merges = Tokenizer::learn_bpe_from_file(CORPUS_FILE, 100, &vocab);
    // Tokenizer::save("vocab", merges, vocab);



    //* Learn Vocab from directory with multiple files
    // Tokenizer::Vocab vocab;
    // auto merges = Tokenizer::learn_bpe_from_directory(CORPUS_DIR, NUM_MERGES, &vocab);
    // Tokenizer::save("vocab", merges, vocab);


    //* Load Vocab from file
    // auto [merges, vocab] = Tokenizer::load("vocab");



    //* Encode a text file to IDs
    // auto ids = Tokenizer::encode_file("input.txt", merges, vocab);

    //* Save the tokenizer to a JSON file
    // Tokenizer::save_json("tokenizer.json", merges, vocab);

    //* Load the tokenizer from a JSON file
    auto [merges, vocab] = Tokenizer::load_json("tokenizer.json");   

    //* Encode a string to IDs
    std::string text = "This is a test string.";
    auto ids = Tokenizer::encode(text, merges, vocab);



    //* Decode the IDs back to text
    // std::string text_reconstruit = Tokenizer ::decode(ids, vocab);
    // cout<< "Text reconstruit: " << text_reconstruit << endl;



    cout<< "IDs: ";
    for (int id : ids) {
        cout << id << " ";
    }


    return 0;
}