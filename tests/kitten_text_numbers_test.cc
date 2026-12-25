// How the two English KittenTTS front ends (0.8, and KittenTTS 2 mini, nano and pico) say ordinary numbers.
#include <cstdio>
#include <string>

#include "../models/kitten_tts/lite/src/frontend/tiny_en/tts_norm.hpp"
#include "../models/kitten_tts/lite/src/frontend/tts08_text.hpp"

int main() {
  // {text, what 0.8 says, what KittenTTS 2 says; "eh" is the letter A by name}
  const struct { const char *text, *v08, *v2; } cases[] = {
      {"At 9am.", "at nine eh em.", "At nine AM."},
      {"9:30 a.m. or 5 pm", "nine thirty eh em or five pm", "nine thirty AM or five PM"},
      {"At 7:00 or 14:05 or 13:00.", "at seven o'clock or fourteen oh five or thirteen hundred.",
       "At seven o'clock or fourteen oh five or thirteen hundred."},
      {"at 3:05 p.m. Then home.", "at three oh five pm. then home.", "at three oh five PM. Then home."},
      {"Open 9am-5pm, 9-5pm or 9:00-17:00.",
       "open nine eh em to five pm, nine to five pm or nine o'clock to seventeen hundred.",
       "Open nine AM to five PM, nine to five PM or nine o'clock to seventeen hundred."},
      {"221B Baker Street, flat 4A, gate 14c.",
       "two hundred and twenty-one b baker street, flat four eh, gate fourteen c.",
       "two hundred and twenty-one B Baker Street, flat four eh, gate fourteen C."},
      {"020 7946 0958", "oh two oh, seven nine four six, oh nine five eight",
       "oh two oh, seven nine four six, oh nine five eight"},
      {"Call +1 415-555-0132.", "call plus one, four one five, five five five, oh one three two.",
       "Call plus one, four one five, five five five, oh one three two."},
      {"(415) 555-0132 or 555-0132",
       "four one five, five five five, oh one three two or five five five, oh one three two",
       "four one five, five five five, oh one three two or five five five, oh one three two"},
      {"(555-0132) or Tel:+44 20 7946 0958",
       "(five five five, oh one three two) or tel:plus four four, two oh, seven nine four six, oh nine five eight",
       "(five five five, oh one three two) or Tel, plus four four, two oh, seven nine four six, oh nine five eight"},
      {"07700 900123", "oh seven seven oh oh, nine oh oh one two three",
       "oh seven seven oh oh, nine oh oh one two three"},
      {"Born in 1984, not 2005.", "born in nineteen eighty-four, not two thousand and five.",
       "Born in nineteen eighty-four, not two thousand and five."},
      {"The war ran 1914-1918.", "the war ran nineteen fourteen to nineteen eighteen.",
       "The war ran nineteen fourteen to nineteen eighteen."},
      {"It is 3.14, up 7.5%.", "it is three point one four, up seven point five percent.",
       "It is three point one four, up seven point five percent."},
      {"Up 2-3% in 10-15 mins.", "up two to three percent in ten to fifteen mins.",
       "Up two to three percent in ten to fifteen minutes."},
      {"3rd and 21st", "third and twenty-first", "third and twenty-first"},
      {"\xc2\xa3""3.50, \xe2\x82\xac""20 or \xc2\xa3""0.99",
       "three pounds and fifty pence, twenty euros or ninety-nine pence",
       "three pounds and fifty pence, twenty euros or ninety-nine pence"},
      {"$5 million, then $1.5 billion.", "five million dollars, then one point five billion dollars.",
       "five million dollars, then one point five billion dollars."},
      {"It costs $5, then -$3.", "it costs five dollars, then minus three dollars.",
       "It costs five dollars, then minus three dollars."},
      {"It is -5\xc2\xb0""C.", "it is minus five degrees celsius.", "It is minus five degrees Celsius."},
      {"$100-$200", "one hundred dollars to two hundred dollars", "one hundred dollars to two hundred dollars"},
      {"Code 007.", "code oh oh seven.", "Code oh oh seven."},
      {"She woke at 5 in the morning.", "she woke at five in the morning.", "She woke at five in the morning."},
      {"Version 2.5.1 on 12/25/2026.", "version two point five point one on december twenty-fifth, twenty twenty-six.",
       "Version two point five point one on December twenty-fifth, twenty twenty-six."},
      // What is not a time, a telephone number or a house letter stays as it was.
      {"COVID-19, a 24/7 line, chapter 3:16.", "covid nineteen, a twenty-four sevenths line, chapter three sixteen.",
       "COVID-nineteen, a twenty-four sevenths line, chapter three sixteen."},
      {"2.5x faster", "two point five x faster", "two point five x faster"},
      {"1e-5", "one times ten to the negative five", "1e-five"},
      {"Raise $2B.", "raise two billion dollars.", "Raise two billion dollars."},
      {"Use 1.5B or 5M.", "use one point five billion or five million.", "Use one point five billion or five million."},
  };
  const kt08fe::Normalizer08 v08;
  int failed = 0;
  const auto check = [&](const char* front_end, const char* text, const std::string& said, const char* expected) {
    if (said != expected) ++failed, std::printf("FAILED %s: %s -> %s, not %s\n", front_end, text, said.c_str(), expected);
  };
  for (const auto& c : cases) {
    check("0.8", c.text, kt08fe::u32_to_utf8(v08.normalize(kt08fe::utf8_to_u32(c.text))), c.v08);
    check("2", c.text, kt_tinyen::tts_normalize(c.text), c.v2);
  }
  // Long lists of digits are scanned once per position, not once per pair of positions.
  std::string many;
  for (int i = 0; i < 4000; ++i) many += "1 ";
  if (kt_tinyen::tts_normalize(many).size() < 4000) ++failed, std::printf("FAILED long list\n");
  return failed ? 1 : 0;
}
