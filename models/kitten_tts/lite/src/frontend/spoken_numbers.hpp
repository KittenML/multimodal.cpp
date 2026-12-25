// Part of kitten-inference (Apache-2.0).
// Written numbers the English front ends would read wrongly ("9am", "221B", "020 7946 0958", "-$3"), put the way they
// are said before either front end (tts08_text.cpp, tiny_en/tts_norm.cpp) reads the rest of the text.
#pragma once
#include <string>

namespace kt_numbers {

// How a front end is told to say a letter or "a.m." by name: a lone "a" or "am" would be read as the word.
struct Letters {
    const char* a;
    const char* am;
};

// `text` is UTF-8 without URLs and e-mail addresses (both front ends take those out first).
std::string spoken_numbers(const std::string& text, const Letters& letters);

}  // namespace kt_numbers
