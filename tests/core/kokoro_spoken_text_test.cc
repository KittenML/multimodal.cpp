// How English text is handed to eSpeak: prices, times and titles the way they are said.
#include <chrono>
#include <cstdio>
#include <string>

#include "../../models/kokoro/spoken_text.h"

int main() {
  const struct { const char *text, *said; } cases[] = {
      {"It costs $5.99 today.", "It costs 5 dollars and 99 cents today."},
      {"$1", "1 dollar"},
      {"$5", "5 dollars"},
      {"$2.00 each", "2 dollars each"},
      {"I paid $0.50.", "I paid 50 cents."},
      {"$1.01", "1 dollar and 1 cent"},
      {"The balance is -$3 now.", "The balance is minus 3 dollars now."},
      {"$100-$200", "100 dollars-200 dollars"},
      {"Gold is $1,000.50.", "Gold is 1,000 dollars and 50 cents."},
      {"Pay $1.2345 per unit.", "Pay 1.2345 dollars per unit."},
      {"$1.5 billion and $5M", "1.5 billion dollars and 5 million dollars"},
      {"\xc2\xa3""3.01", "3 pounds and 1 penny"},
      {"\xe2\x82\xac""20.50", "20 euros and 50 cents"},
      {"US$5", "US 5 dollars"},
      {"$HOME costs $", "$HOME costs $"},
      {"at 3:05 p.m.", "at 3 oh 5 p.m."},
      {"at 12:30", "at 12 30"},
      {"at 3:00 pm.", "at 3 pm."},
      {"at 3:00", "at 3 o'clock"},
      {"at 14:00", "at 14 hundred"},
      {"a ratio of 16:9", "a ratio of 16:9"},
      {"it ran 1:23:45", "it ran 1:23:45"},
      {"Dr. Smith and Mrs. Lee", "Dr Smith and Mrs Lee"},
      {"Prof. Green, Mt. Fuji, Ms. Lee", "Professor Green, Mount Fuji, Miz Lee"},
      {"Ask the Dr. then go.", "Ask the Dr. then go."},
      {"12 Oak Dr. Then he left.", "12 Oak Dr. Then he left."},
      {"$5m, $1.2bn and $2tn", "5 million dollars, 1.2 billion dollars and 2 trillion dollars"},
      {"$5 Million and $3 bn", "5 million dollars and 3 billion dollars"},
      {"$1st $100USD", "$1st $100USD"},
      {"$5,2019 was", "5 dollars,2019 was"},
      {"3:05pm and 12:30PM", "3 oh 5 pm and 12 30 PM"},
      {"at 3:00AM", "at 3 AM"},
      {"at 3:05 among friends", "at 3 oh 5 among friends"},
      {"at 3:00 o'clock", "at 3 o'clock"},
      {"at 0:00", "at 0:00"},
      {"room 3:051", "room 3:051"},
      {"-$3, \xe2\x88\x92""$4 and (-$5)", "minus 3 dollars, minus 4 dollars and (minus 5 dollars)"},
      {"a-$3 b\xe2\x88\x92\xc2\xa3""4", "a-3 dollars b\xe2\x88\x92""4 pounds"},
      {"$-$5 and --$6", "$-5 dollars and --6 dollars"},
  };
  int failed = 0;
  for (const auto& c : cases) {
    const std::string said = mm_kokoro::spoken_english(c.text);
    if (said != c.said) ++failed, std::printf("FAILED %s -> %s, not %s\n", c.text, said.c_str(), c.said);
  }
  // A long paragraph without a hyphen: a matter of milliseconds, and minutes with MSVC if the pattern is searched for.
  std::string paragraph;
  while (paragraph.size() < 200000) paragraph += "The harbour was quiet when the ship came in. ";
  const auto start = std::chrono::steady_clock::now();
  if (mm_kokoro::spoken_english(paragraph) != paragraph) ++failed, std::printf("FAILED the long paragraph changed\n");
  const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  if (seconds > 30) ++failed, std::printf("FAILED %zu characters took %.0f s\n", paragraph.size(), seconds);
  return failed ? 1 : 0;
}
