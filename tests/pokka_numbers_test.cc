// Pokka Mini's English text cleanup: titles, durations, numbers and units, against the publisher's normalizer.
#include <cstdio>
#include <string_view>
#include <utility>

#include "../models/pokka_mini/english_numbers.h"

int main() {
  constexpr std::pair<std::string_view, std::string_view> cases[] = {
      {"Dr. Smith arrived.",
       "Doctor Smith arrived."},
      {"I spoke with Dr. Brown before lunch.",
       "I spoke with Doctor Brown before lunch."},
      {"Please call Dr. J. Lee.",
       "Please call Doctor J. Lee."},
      {"She said “Dr. Green”.",
       "She said “Doctor Green”."},
      {"Dr.\tSmith and Dr.  Green called.",
       "Doctor\tSmith and Doctor  Green called."},
      {"Dr. smith called.",
       "Dr. smith called."},
      {"Dr. Álvarez called.",
       "Dr. Álvarez called."},
      {"Dr.Smith called.",
       "Dr.Smith called."},
      {"He wrote Dr.",
       "He wrote Dr."},
      {"dr. Smith and DR. King",
       "dr. Smith and DR. King"},
      {"code_Dr. Smith and xDr. Green",
       "code_Dr. Smith and xDr. Green"},
      {"éDr. Smith",
       "éDr. Smith"},
      {"Travel time: 2h15.",
       "Travel time: two hours fifteen."},
      {"Wait 1h 05min, then go.",
       "Wait one hour five, then go."},
      {"01 h 07 m",
       "one hour seven"},
      {"02h00m",
       "two hours"},
      {"0h00",
       "zero hours"},
      {"(9h59min); 10h 02.",
       "(nine hours fifty-nine); ten hours two."},
      {"1h 15 and 2 h 45 min.",
       "one hour fifteen and two hours forty-five."},
      {"2H15",
       "2H15"},
      {"1h 5",
       "1h five"},
      {"2h60min",
       "2h60min"},
      {"1.5h 15",
       "1.5h fifteen"},
      {"X2h15",
       "X2h15"},
      {"2h15minNext",
       "2h15minNext"},
      {"code_2h15 2h15m_code",
       "code_2h15 2h15m_code"},
      {"Use 3/4 and 5 kg, then travel 30 km/h.",
       "Use three quarters and five kilograms, then travel thirty kilometers per hour."},
      {"Call 415-555-0123 at 9:05.",
       "Call four one five, five five five, zero one two three at nine oh five."},
      {"I read the report, and I used to read it aloud. [read](/rɛd/)",
       "I read the report, and I used to read it aloud. [read](/rɛd/)"},
      {"In 2026, it cost $1.25 at 5% off.",
       "In twenty twenty-six, it cost one dollar and twenty-five cents at five percent off."},
      {"The 1990s, the 1800s and the 2010s.",
       "The nineteen nineties, the eighteen hundreds and the twenty tens."},
      {"£1.2 billion or $3 million.",
       "one point two billion pounds or three million dollars."},
      {"Call +1 (555) 010-4477.",
       "Call plus one, five five five, zero one zero, four four seven seven."},
      {"Version 2.0.1 and 3.12.10.",
       "Version two point zero point one and three point twelve point ten."},
      {"St. John's St. is near Baker St., not Oak Ave. or Elm Rd.",
       "Saint John's Street is near Baker Street, not Oak Avenue or Elm Road."},
      {"Mrs. Lee vs. us.",
       "Missus Lee versus us."},
  };
  int failures = 0;
  for (const auto& [input, expected] : cases) {
    const auto result = mm_pokka::normalize_english_numbers(input, true);
    if (result == expected) continue;
    std::fprintf(stderr, "%.*s\n  got      %s\n  expected %.*s\n", int(input.size()), input.data(), result.c_str(),
                 int(expected.size()), expected.data());
    ++failures;
  }
  return failures ? 1 : 0;
}
