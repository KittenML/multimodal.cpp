// VoxCPM2 speech that reaches a length limit is an error, and long text is read in whole sentences.
#include <cstdio>

#include "../models/voxcpm2/chunk.h"
#include "../models/voxcpm2/limit.h"

int main() {
  using mm_voxcpm2::cut_error;
  using mm_voxcpm2::split_text;
  using Parts = std::vector<std::string>;
  const auto says = [](const std::string& error, const char* part) { return error.find(part) != std::string::npos; };
  const bool ok = cut_error(true, 40, 4096, 8000, 4096).empty() &&      // the model ended its speech
                  cut_error(true, 50, 50, 8000, 50).empty() &&          // and did so at the limit
                  cut_error(false, 40, 4096, 8000, 4096).empty() &&     // the guard against speech that runs on
                  says(cut_error(false, 50, 50, 8000, 50), "reached max_new_tokens (50)") &&
                  says(cut_error(false, 30, 4096, 30, 4096), "end of the model context");
  const bool split =
      split_text("One. Two.", 800) == Parts{"One. Two."} && split_text("One two. Three.", 0) == Parts{"One two. Three."} &&
      split_text("It costs 3.5 pounds. Buy two! Why?", 24) == Parts{"It costs 3.5 pounds.", "Buy two! Why?"} &&
      split_text("alpha beta, gamma delta", 14) == Parts{"alpha beta,", "gamma delta"} &&
      split_text("abcdefgh", 3) == Parts{"abc", "def", "gh"} &&
      // three-byte full stops end a sentence without a space, and each character counts as three
      split_text("\xE4\xBD\xA0\xE3\x80\x82\xE5\xA5\xBD\xE3\x80\x82", 6) ==
          Parts{"\xE4\xBD\xA0\xE3\x80\x82", "\xE5\xA5\xBD\xE3\x80\x82"};
  if (!ok) std::fputs("voxcpm2 length limit: wrong answer\n", stderr);
  if (!split) std::fputs("voxcpm2 text parts: wrong answer\n", stderr);
  return ok && split ? 0 : 1;
}
