// VoxCPM2 speech that stops at a limit is an error, and long text is read in whole sentences.
#include <cstdio>

#include "../models/voxcpm2/chunk.h"
#include "../models/voxcpm2/limit.h"

namespace {

using Parts = std::vector<std::string>;
int failed = 0;

void check(bool ok, const char* what) {
  if (ok) return;
  std::fprintf(stderr, "voxcpm2: %s\n", what);
  ++failed;
}

void splits(const std::string& text, size_t limit, const Parts& want) {
  if (mm_voxcpm2::split_text(text, limit) == want) return;
  std::fprintf(stderr, "voxcpm2: wrong parts of \"%s\" at %zu:\n", text.c_str(), limit);
  for (const auto& part : mm_voxcpm2::split_text(text, limit)) std::fprintf(stderr, "  [%s]\n", part.c_str());
  ++failed;
}

std::string repeat(const std::string& s, int times) {
  std::string out;
  for (int i = 0; i < times; ++i) out += s;
  return out;
}

}  // namespace

int main() {
  using mm_voxcpm2::cut_error;
  const auto says = [](const std::string& error, const char* part) { return error.find(part) != std::string::npos; };
  check(cut_error(true, 40, 4096, 8000, 4096, 6).empty(), "the model ended its speech");
  check(cut_error(true, 50, 50, 8000, 50, 6).empty(), "it ended at the limit");
  check(says(cut_error(false, 40, 4096, 8000, 4096, 0.1), "retry_badcase_ratio_threshold (0.1 "), "ratio guard");
  check(says(cut_error(false, 50, 50, 8000, 50, 6), "reached max_new_tokens (50)"), "max_new_tokens");
  check(says(cut_error(false, 30, 4096, 30, 4096, 6), "end of the model context"), "context");

  splits("One. Two.", 800, {"One. Two."});
  splits("One two. Three.", 0, {"One two. Three."});
  splits("It costs 3.5 pounds. Buy two! Why?", 24, {"It costs 3.5 pounds.", "Buy two! Why?"});
  splits("He said \"Stop.\" Then he left.", 20, {"He said \"Stop.\"", "Then he left."});
  splits("alpha beta, gamma delta", 14, {"alpha beta,", "gamma delta"});
  splits("one two, three four five", 18, {"one two,", "three four five"});  // a clause before a word
  splits("abcdefgh", 3, {"abc", "def", "gh"});
  // never inside a number
  splits(repeat("word ", 158) + "12,345,678,901 in all", 800,
         {repeat("word ", 157) + "word", "12,345,678,901 in all"});
  splits("It was 12 345 678 then", 13, {"It was", "12 345 678", "then"});
  splits("pi is 3.14159265 today", 12, {"pi is", "3.14159265", "today"});
  splits("abcdefg123456", 10, {"abcdefg", "123456"});
  // three-byte full stops end a sentence without a space, and each character counts as three
  splits("\u4F60\u3002\u597D\u3002", 6, {"\u4F60\u3002", "\u597D\u3002"});
  // Hindi, Arabic, Burmese and Khmer stops end a sentence
  splits("\u0915\u0916\u0964 \u0917 \u0918 \u0919", 7, {"\u0915\u0916\u0964", "\u0917 \u0918 \u0919"});
  splits("\u0645\u0646\u061F \u0647\u0648 \u0647\u064A", 7, {"\u0645\u0646\u061F", "\u0647\u0648 \u0647\u064A"});
  splits("\u1000\u1001\u104B \u1002 \u1003 \u1004", 7, {"\u1000\u1001\u104B", "\u1002 \u1003 \u1004"});
  splits("\u1780\u1781\u17D4 \u1782 \u1783 \u1784", 7, {"\u1780\u1781\u17D4", "\u1782 \u1783 \u1784"});
  // Thai and Khmer without spaces: a vowel or tone mark stays with its consonant, a leading vowel with what follows,
  // and the Khmer coeng with the consonant below it
  splits("\u0E01\u0E34\u0E19\u0E19\u0E49\u0E33", 4, {"\u0E01\u0E34\u0E19", "\u0E19\u0E49\u0E33"});
  splits("\u0E01\u0E01\u0E40\u0E01\u0E01", 3, {"\u0E01\u0E01", "\u0E40\u0E01\u0E01"});
  splits("\u1780\u1781\u17D2\u1789\u17BB\u17C6", 3, {"\u1780", "\u1781\u17D2\u1789", "\u17BB\u17C6"});
  return failed ? 1 : 0;
}
