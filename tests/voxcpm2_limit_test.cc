// VoxCPM2 speech that reaches a length limit is an error.
#include <cstdio>

#include "../models/voxcpm2/limit.h"

int main() {
  using mm_voxcpm2::cut_error;
  const auto says = [](const std::string& error, const char* part) { return error.find(part) != std::string::npos; };
  const bool ok = cut_error(true, 40, 4096, 8000).empty() &&      // the model ended its speech
                  cut_error(true, 50, 50, 8000).empty() &&        // and did so at the limit
                  cut_error(false, 40, 4096, 8000).empty() &&     // the guard against speech that runs on
                  says(cut_error(false, 50, 50, 8000), "reached max_new_tokens (50)") &&
                  says(cut_error(false, 30, 4096, 30), "end of the model context");
  if (!ok) std::fputs("voxcpm2 length limit: wrong answer\n", stderr);
  return ok ? 0 : 1;
}
