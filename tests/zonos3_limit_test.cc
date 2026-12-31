// ZONOS3 speech that reaches a length limit is an error.
#include <cstdio>

#include "../models/zonos3/limit.h"

int main() {
  using mm_zonos3::cut_error;
  const auto says = [](const std::string& error, const char* part) { return error.find(part) != std::string::npos; };
  const bool ok =
      cut_error(150, 150, 2000, 4000).empty() &&                                 // the model ended its speech
      cut_error(2000, 2000, 2000, 4000).empty() &&                               // and did so at the limit
      says(cut_error(1991, -1, 2000, 4000), "reached max_new_tokens (2000)") &&  // it did not
      says(cut_error(0, -1, 1, 4000), "or raise max_new_tokens") &&              // too few rows for one frame
      says(cut_error(140, 150, 160, 4000), "not complete") &&  // the limit cut the delayed end of the speech
      says(cut_error(300, -1, 2000, 309), "model context") && !says(cut_error(300, -1, 2000, 309), "max_new_tokens");
  if (!ok) std::fputs("zonos3_limit_test failed\n", stderr);
  return ok ? 0 : 1;
}
