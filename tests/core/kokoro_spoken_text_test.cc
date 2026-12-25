// How English text is handed to eSpeak: prices, times and titles the way they are said.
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
  };
  int failed = 0;
  for (const auto& c : cases) {
    const std::string said = mm_kokoro::spoken_english(c.text);
    if (said != c.said) ++failed, std::printf("FAILED %s -> %s, not %s\n", c.text, said.c_str(), c.said);
  }
  return failed ? 1 : 0;
}
