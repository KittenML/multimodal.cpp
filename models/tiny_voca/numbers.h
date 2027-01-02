#pragma once

#include <string>
#include <string_view>

namespace mm_tiny_voca {

enum class NumberReading { Cardinal, Ordinal, Digits, Year, Pairs, NumberWords };

// Formats an ASCII numeric token after the surrounding text has determined
// how it should be read. NumberWords handles unsigned decimal/grouped forms.
std::string speak_number(std::string_view value, NumberReading reading);

}  // namespace mm_tiny_voca
