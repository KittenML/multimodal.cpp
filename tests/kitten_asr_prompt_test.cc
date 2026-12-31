// An Enhanced model gives a transcript in its system message back as the answer, so only a reference transcript goes
// there. Its prompt follows the audio.
#include <cstdio>
#include <string>

#include "../models/kitten_asr/native_result.h"

int main() {
  using vc::kitten_asr::chat_text;
  const auto head = [](const std::string& system) {
    return "<|im_start|>system\n" + system + "<|im_end|>\n<|im_start|>user\n";
  };
  const std::string plain = head("Reference Transcript: \nEnriched Transcript:");
  const std::string end = "<|im_end|>\n<|im_start|>assistant\n";
  int failed = 0;
  const auto check = [&](const char* name, const std::string& got, const std::string& want) {
    if (got == want) return;
    std::fprintf(stderr, "%s:\n got: %s\nwant: %s\n", name, got.c_str(), want.c_str());
    failed = 1;
  };
  const auto none = chat_text("", "", "", true);
  check("no prompt, head", none.head, plain);
  check("no prompt, tail", none.tail, end);
  const auto prompt = chat_text(" This is a talk about gardens. ", "", "English", true);
  check("prompt, head", prompt.head, plain);
  check("prompt, tail", prompt.tail, "Names and context: This is a talk about gardens." + end + "language English<asr_text>");
  const auto both = chat_text("Kennedy", " Ask not. ", "", true);
  check("both, head", both.head, head("Reference Transcript: Ask not.\nEnriched Transcript:"));
  check("both, tail", both.tail, "Names and context: Kennedy" + end);
  const auto reference = chat_text("", "Ask not.", "", true);
  check("reference, tail", reference.tail, end);
  // Tiny takes the prompt as its system message.
  const auto tiny = chat_text("Kennedy", "", "", false);
  check("Tiny, head", tiny.head, head("Kennedy"));
  check("Tiny, tail", tiny.tail, end);
  const auto result = vc::kitten_asr::decode_result("Ask not.", "", "", true);
  const auto* given = result.get("reference_transcript_provided");
  check("no reference given", given && !given->b ? "false" : "true", "false");
  // An answer that is only the prompt is an echo, in any case and punctuation. More words than that are a transcript.
  using vc::kitten_asr::only_prompt;
  const auto yes = [](bool value) { return std::string(value ? "yes" : "no"); };
  check("echo", yes(only_prompt("Kennedy, Siobhan.", "kennedy siobhan")), "yes");
  check("speech with the name", yes(only_prompt("Kennedy spoke.", "Kennedy")), "no");
  check("part of the prompt", yes(only_prompt("Kennedy", "Kennedy, Siobhan")), "no");
  check("start of an echo", yes(only_prompt("Kennedy", "Kennedy, Siobhan", true)), "yes");
  check("no prompt", yes(only_prompt("", "")), "no");
  return failed;
}
