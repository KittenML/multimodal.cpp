#pragma once

#include "calendar_rewrite.h"

namespace mm_tiny_voca {

std::u32string rewrite_fraction_and_range(std::u32string_view text, CalendarContext calendar);

}  // namespace mm_tiny_voca
