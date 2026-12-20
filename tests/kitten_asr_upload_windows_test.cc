#include "../models/kitten_asr/upload_windows.h"

#include <iostream>
#include <string>
#include <vector>

int main() {
  using vc::kitten_asr::next_upload_group;
  std::size_t boundary_calls = 0;
  const auto boundary = [&](std::size_t start, std::size_t nominal) {
    ++boundary_calls;
    return nominal - 1 > start ? nominal - 1 : nominal;
  };
  // The quiet boundary may shorten a full chunk; start the next exactly there.
  auto first = next_upload_group(0, 10, 4, 2, boundary);
  if (first.size() != 2 || first[0].start != 0 || first[0].end != 3 ||
      first[1].start != 3 || first[1].end != 6 || boundary_calls != 2) {
    std::cerr << "first group changed serial chunk order\n";
    return 1;
  }
  auto last = next_upload_group(first.back().end, 10, 4, 2, boundary);
  if (last.size() != 1 || last[0].start != 6 || last[0].end != 10 || boundary_calls != 2) {
    std::cerr << "tail must preserve the single exact final window\n";
    return 1;
  }
  auto one = next_upload_group(0, 10, 4, 1, boundary);
  if (one.size() != 1 || one[0].start != 0 || one[0].end != 3) return 1;
  auto done = next_upload_group(10, 10, 4, 2, boundary);
  if (!done.empty()) return 1;

  // Fake SDK results point into storage invalidated by the next decode call.
  // The real helper must own the later completed text before serial fallback.
  using vc::kitten_asr::consume_upload_results;
  struct Result { int finish; const std::string* text; };
  std::string head = "first", tail = "third";
  std::vector<Result> batch{{0, &head}, {-1, nullptr}, {0, &tail}};
  std::vector<std::string> output;
  const auto converted = [](const Result& r) { return *r.text; };
  const bool complete = consume_upload_results(batch, converted, [&](std::size_t i) {
    head = "overwritten";
    tail = "overwritten";
    return i == 1 ? std::string("second") : std::string("unexpected fallback");
  }, [&](std::string part) { output.push_back(std::move(part)); return true; });
  if (!complete || output != std::vector<std::string>{"first", "second", "third"}) {
    std::cerr << "borrowed result ownership or window order changed\n";
    return 1;
  }
  // Failure stops consumption and does not run later missing windows.
  head = "error";
  batch = {{2, &head}, {-1, nullptr}};
  bool fallback_called = false;
  const bool failed = consume_upload_results(batch, converted, [&](std::size_t) {
    fallback_called = true;
    return std::string("unexpected fallback");
  }, [](std::string part) { return part != "error"; });
  return !failed && !fallback_called ? 0 : 1;
}
