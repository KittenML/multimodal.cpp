#pragma once

#include <functional>
#include <string>
#include <string_view>

namespace mm_tiny_voca {

using NumberDictionary = std::function<bool(std::string_view)>;

enum class NumberIdentifier { None, Phone, Pin, Strong, Weak, Enter };
NumberIdentifier classify_number_identifier(std::u32string_view preceding);
bool following_counted_noun(std::u32string_view following, const NumberDictionary& is_word);

// Rewrite leading currency symbols or codes with optional signs and scales.
std::string rewrite_prefixed_currency(std::string_view text);
std::string format_currency_amount(std::u32string_view symbol, std::u32string_view amount);
// Rewrite the numbers remaining after the form-specific Dizione passes.
std::string rewrite_remaining_numbers(std::string_view text, const NumberDictionary& is_word);

}  // namespace mm_tiny_voca
