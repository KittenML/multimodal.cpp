// How the two English KittenTTS front ends (0.8, and KittenTTS 2 mini, nano and pico) say ordinary numbers.
#include <cstdio>
#include <string>

#include "../models/kitten_tts/lite/src/frontend/tiny_en/num_words.hpp"
#include "../models/kitten_tts/lite/src/frontend/tiny_en/tts_norm.hpp"
#include "../models/kitten_tts/lite/src/frontend/tts08_text.hpp"

int main() {
  // {text, what 0.8 says, what KittenTTS 2 says or nullptr where its own older rules decide; "eh" is the letter A by name}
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
      {"KittenTTS, ChatGPT and eGPUs.", "kitten tts, chat gpt and e gpus.", nullptr},
      {"YouTubeTV, iPadOS and MacOS.", "youtube tv, ipad os and mac os.", nullptr},
      {"McDOWELL met MacKENZIE.", "mcdowell met mackenzie.", nullptr},
      {"kHz, mAh, iPhone and McDonald.", "khz, mah, iphone and mcdonald.", nullptr},
      // What is not a time, a telephone number or a house letter stays as it was.
      {"COVID-19, a 24/7 line, chapter 3:16.", "covid nineteen, a twenty-four sevenths line, chapter three sixteen.",
       "COVID-nineteen, a twenty-four sevenths line, chapter three sixteen."},
      {"2.5x faster", "two point five x faster", "two point five x faster"},
      {"1e-5", "one times ten to the negative five", "1e-five"},
      {"Raise $2B.", "raise two billion dollars.", "Raise two billion dollars."},
      {"Use 1.5B or 5M.", "use one point five billion or five million.", "Use one point five billion or five million."},
      // Indian digit groups, and billions where no address says "221B".
      {"\xc2\xa3""1,20,000 and \xe2\x82\xac""2,00,000",
       "one hundred and twenty thousand pounds and two hundred thousand euros",
       "one hundred and twenty thousand pounds and two hundred thousand euros"},
      {"$2-3B, USD 2B or \xc2\xa5""2B",
       "two dollars to three billion, usd two billion or two billion yens",
       "two dollars to three billion, USD two billion or yen two billion"},
      {"$1.5B to 2B for 175B parameters",
       "one point five billion dollars to two billion for one hundred seventy-five billion parameters",
       "one point five billion dollars to two billion for one hundred and seventy-five billion parameters"},
      {"Room 5B, 10B Downing Street.",
       "room five b, ten b downing street.",
       "Room five B, ten B Downing Street."},
      // A spaced dash is not a time range, a price is not a time, and "0:30" is a position (KittenTTS 2 has its own rule).
      {"July 4 - 6pm, Gate 4 \xe2\x80\x94 6am",
       "july four - six pm, gate four \xe2\x80\x94 six eh em",
       "July four - six PM, Gate four - six AM"},
      {"\xc2\xa3""9.50 pm, \xe2\x82\xac""5.30 pm",
       "nine pounds and fifty pence pm, five euros and thirty cents pm",
       "nine pounds and fifty pence pm, five euros and thirty cents pm"},
      {"0:30 into the video",
       "zero thirty into the video",
       nullptr},
      {"14:05h, 12:30GMT",
       "fourteen oh five h, twelve thirty gmt",
       "fourteen oh five h, twelve thirty GMT"},
      {"At level 5 am I eligible?",
       "at level five am i eligible?",
       "At level five AM I eligible?"},
      {"We meet at 5 p.m. Monday.",
       "we meet at five pm monday.",
       "We meet at five PM Monday."},
      {"In 2024 \xe2\x80\x93 3 years later",
       "in twenty twenty-four \xe2\x80\x93 three years later",
       nullptr},
      // A scale letter may stand apart after a price.
      {"Raised \xc2\xa3""5 M.", "raised five million pounds.", "Raised five million pounds."},
      {"\xc2\xa3""1.5 B, \xc2\xa3""250 K, \xe2\x82\xac"" 2 M",
       "one point five billion pounds, two hundred and fifty thousand pounds, two million euros",
       "one point five billion pounds, two hundred and fifty thousand pounds, two million euros"},
      // An attached scale letter keeps its value before a hyphen or an apostrophe.
      {"Homes cost \xc2\xa3""2m-\xc2\xa3""3m, a \xc2\xa3""1m-plus house.",
       "homes cost two million pounds-three million pounds, a one million pounds-plus house.",
       "Homes cost two million pounds-three million pounds, a one million pounds-plus house."},
      {"A \xc2\xa3""5m-a-year deal. Between \xc2\xa3""5 M-\xc2\xa3""6 M. The \xc2\xa3""5 M's gone.",
       "a five million pounds-a-year deal. between five million pounds-six million pounds. the five million pounds's gone.",
       "A five million pounds-a-year deal. Between five million pounds-six million pounds. The five million pounds's gone."},
      {"Spend \xc2\xa3""10 M&S, take the \xc2\xa3""5 B-road.", "spend ten pounds m&s, take the five pounds b-road.",
       "Spend ten pounds M and S, take the five pounds B-road."},
      {"\xc2\xa3""6 B-52 shots on the \xc2\xa3""5 M-25 toll.", "six pounds b fifty-two shots on the five pounds m twenty-five toll.",
       "six pounds B-fifty-two shots on the five pounds M-twenty-five toll."},
      // The stop of "p.m." and "a.m." still ends a sentence.
      {"We close at 6 p.m. Tickets are \xc2\xa3""5.", "we close at six pm. tickets are five pounds.",
       "We close at six PM. Tickets are five pounds."},
      {"Come at 10 a.m. Lunch is at noon.", "come at ten eh em. lunch is at noon.", "Come at ten AM. Lunch is at noon."},
      // Signed numbers, lists and prices that are not telephone numbers, millions or ranges.
      {"+12500000 and +0.00012345",
       "+twelve million five hundred thousand and +zero point zero zero zero one two three four five",
       "plus twelve million, five hundred thousand and plus zero point zero zero zero one two three four five"},
      {"Numbers: 100 200 3000",
       "numbers: one hundred two hundred three thousand",
       nullptr},
      {"Call 415 555 0132",
       "call four one five, five five five, oh one three two",
       "Call four one five, five five five, oh one three two"},
      {"\xc2\xa3""1,500 m\xc2\xb2",
       "one thousand, five hundred pounds m\xc2\xb2",
       "one thousand, five hundred pounds m2"},
      {"\xc2\xa3""5 k-pop ticket",
       "five pounds k-pop ticket",
       "five pounds k-pop ticket"},
      {"500-1000 units at 0900 hours",
       "five hundred to one thousand units at oh nine hundred hours",
       "five hundred to one thousand units at oh nine hundred hours"},
      {"A 3080-12GB card",
       "a three thousand eighty-twelve gigabytes card",
       "A three thousand and eighty-twelve gigabytes card"},
      {"6 ft 2 in tall, 12 in wide, 3 in 4",
       "six ft two in tall, twelve in wide, three in four",
       "six feet two inches tall, twelve inches wide, three in four"},
      // The sentences of issue #507.
      {"The meeting starts at 9am tomorrow.",
       "the meeting starts at nine eh em tomorrow.",
       "The meeting starts at nine AM tomorrow."},
      {"She lives at 221B Baker Street.",
       "she lives at two hundred and twenty-one b baker street.",
       "She lives at two hundred and twenty-one B Baker Street."},
      {"We moved into flat 4A.", "we moved into flat four eh.", "We moved into flat four eh."},
      {"Our number is 020 7946 0958.",
       "our number is oh two oh, seven nine four six, oh nine five eight.",
       "Our number is oh two oh, seven nine four six, oh nine five eight."},
      {"Ring 555-0132 for details.",
       "ring five five five, oh one three two for details.",
       "Ring five five five, oh one three two for details."},
      {"The balance is -$3 now.", "the balance is minus three dollars now.", "The balance is minus three dollars now."},
      {"It raised $1.5 billion more.",
       "it raised one point five billion dollars more.",
       "It raised one point five billion dollars more."},
      {"The war ran 1914-1918.",
       "the war ran nineteen fourteen to nineteen eighteen.",
       "The war ran nineteen fourteen to nineteen eighteen."},
      {"She woke at 5 in the morning.", "she woke at five in the morning.", "She woke at five in the morning."},
      {"The code is 007.", "the code is oh oh seven.", "The code is oh oh seven."},
      {"The ticket is \xc2\xa3""3.50 or \xe2\x82\xac""20.",
       "the ticket is three pounds and fifty pence or twenty euros.",
       "The ticket is three pounds and fifty pence or twenty euros."},
      {"We are open 9am-5pm.", "we are open nine eh em to five pm.", "We are open nine AM to five PM."},
      {"The meeting is on 12/25/2026.",
       "the meeting is on december twenty-fifth, twenty twenty-six.",
       "The meeting is on December twenty-fifth, twenty twenty-six."},
      // Ordinary words, numbers that were already right and text in other languages read as before.
      {"The quick brown fox jumps over the lazy dog.",
       "the quick brown fox jumps over the lazy dog.",
       "The quick brown fox jumps over the lazy dog."},
      {"I am in the garden, Dr. Smith said; we may go at noon.",
       "i am in the garden, dr. smith said; we may go at noon.",
       "I am in the garden, Doctor Smith said; we may go at noon."},
      {"She is 6 feet tall and has 3 cats.",
       "she is six feet tall and has three cats.",
       "She is six feet tall and has three cats."},
      {"It costs $5.99 today.",
       "it costs five dollars and ninety-nine cents today.",
       "It costs five dollars and ninety-nine cents today."},
      {"Chapter 3 starts on page 45.",
       "chapter three starts on page forty-five.",
       "Chapter three starts on page forty-five."},
      {"Page 12 is 80% done.", "page twelve is eighty percent done.", "Page twelve is eighty percent done."},
      {"I saw them at the 3rd door, not the 21st.",
       "i saw them at the third door, not the twenty-first.",
       "I saw them at the third door, not the twenty-first."},
      {"Une phrase sans chiffres, tr\xc3\xa8s bien !",
       "une phrase sans chiffres, tr\xc3\xa8s bien !",
       "Une phrase sans chiffres, tr\xc3\xa8s bien!"},
      {"Ein Satz ohne Zahlen: alles gut.", "ein satz ohne zahlen: alles gut.", "Ein Satz ohne Zahlen, alles gut."},
      {"\xe3\x81\x93\xe3\x82\x93\xe3\x81\xab\xe3\x81\xa1\xe3\x81\xaf\xe3\x80\x81\xe5\x85\x83\xe6\xb0\x97\xe3\x81\xa7\xe3\x81\x99\xe3\x81\x8b\xe3\x80\x82",
       "\xe3\x81\x93\xe3\x82\x93\xe3\x81\xab\xe3\x81\xa1\xe3\x81\xaf\xe3\x80\x81\xe5\x85\x83\xe6\xb0\x97\xe3\x81\xa7\xe3\x81\x99\xe3\x81\x8b\xe3\x80\x82",
       "\xe3\x81\x93\xe3\x82\x93\xe3\x81\xab\xe3\x81\xa1\xe3\x81\xaf\xe3\x80\x81\xe5\x85\x83\xe6\xb0\x97\xe3\x81\xa7\xe3\x81\x99\xe3\x81\x8b\xe3\x80\x82"},
      // Fraction signs, and a fraction after a whole number.
      {"Add 2\xc2\xbd cups of flour, 1 \xc2\xbc cups of milk and \xc2\xbd cup of oil.",
       "add two and one half cups of flour, one and one quarter cups of milk and one half cup of oil.",
       "Add two and a half cups of flour, one and a quarter cups of milk and a half cup of oil."},
      {"Mix 2 1/2 cups, 1-3/4 cups and \xe2\x85\x9b teaspoon.",
       "mix two and one half cups, one and three quarters cups and one eighth teaspoon.",
       "Mix two and a half cups, one and three quarters cups and an eighth teaspoon."},
      {"Add a pinch and \xe2\x85\x94 cup.", "add a pinch and two thirds cup.", "Add a pinch and two thirds cup."},
      {"An 8\xc2\xbd-minute film, 1\xc2\xbd-2 hours, \xc2\xbd" "cup.",
       "an eight and one half-minute film, one and one half to two hours, one half cup.",
       "An eight and a half-minute film, one and a half to two hours, a half cup."},
      {"\xc2\xbdlb of beef, 2\xc2\xbd lb, 1/2 oz, 1 1/2 hrs and 2\xc2\xbd%",
       "one half pound of beef, two and one half pounds, one half ounce, one and one half hours and two and one half percent",
       "a half pound of beef, two and a half pounds, a half ounce, one and a half hours and two and a half percent"},
      {"1/2 cup, 3/4 1/2 and 2.5 1/2, 24 5/4",
       "one half cup, three quarters one half and two point five one half, twenty-four five quarters",
       "a half cup, three quarters a half and two point five a half, twenty-four five fourths"},
      {"-2\xc2\xbd\xc2\xb0""C, 1/2 mL and 1/2 MB",
       "minus two and one half\xc2\xb0""c, one half milliliter and one half megabyte",
       "minus two and a half degrees C, a half milliliter and a half megabyte"},
      {"1/15th of a mile", "one/fifteenth of a mile", "one fifteenth of a mile"},
      {"2/3rds of us", "two thirds of us", "two thirds of us"},
      {"1/2 mg, 3\xc2\xbd mm and 2\xc2\xbd min.",
       "one half milligram, three and one half millimeters and two and one half minutes.",
       "a half milligram, three and a half millimeters and two and a half minutes."},
      // Two numbers with a slash are not a fraction and its unit.
      {"50/60 Hz, a 50/50% split, 5/10 mg and 100/200 ms",
       "fifty/sixty hertz, a fifty/fifty percent split, five/ten milligrams and one hundred/two hundred milliseconds",
       nullptr},
      {"$3/4 lb", "three dollars/four lb", "three dollars four pounds"},
      {"A 1/4-20 bolt, 1/2-1 cup and 5/8-11/16 inch",
       "a one quarter twenty bolt, one half to one cup and five eighths to eleven sixteenths inch",
       "A a quarter-twenty bolt, a half to one cup and five eighths to eleven sixteenths inch"},
      {"A Phase 1/2a trial", "a phase one/two eh trial", "A Phase one two eh trial"},
      {"A 1 1/4-7 UNC bolt, a 1 1/8-12 thread and a 7/8-9 tap",
       "a one and one quarter seven unc bolt, a one and one eighth twelve thread and a seven eighths nine tap",
       "A one and a quarter-seven UNC bolt, a one and an eighth-twelve thread and a seven eighths-nine tap"},
      {"1 1/2-2 cups, 2 1/2-3 1/2 cups and 12 1/2-15 minutes",
       "one and one half to two cups, two and one half to three and one half cups and twelve and one half to fifteen minutes",
       "one and a half to two cups, two and a half to three and a half cups and twelve and a half to fifteen minutes"},
      // Capitals change a unit: megabits, millimolar, a section of land.
      {"1/2 Mb links, 1/2 Gb, 1/2 mM and NE 1/4 Sec. 14",
       "one half mb links, one half gb, one half mm and ne one quarter sec. fourteen",
       "a half Mb links, a half Gb, a half mM and NE a quarter Sec. fourteen"},
      {"1/2M users, \xc2\xbdM people, Scale 1/5K, 3\xc2\xbdM and 2 1/2k",
       "one/two million users, one/two million people, scale one/five thousand, three and one half million and "
       "two and one half thousand",
       "one two million users, one two million people, Scale one five thousand, three and a half million and "
       "two and a half thousand"},
      // A year is not the whole number of a fraction.
      {"In 2024 1/2 of users left, 100 1/2 or 1,000 1/2",
       "in twenty twenty-four one half of users left, one hundred and one half or one thousand and one half",
       "In twenty twenty-four a half of users left, one hundred and a half or one thousand and a half"},
      {"$\xc2\xbd off and \xe2\x82\xac\xc2\xbd per litre", "zero dollars and fifty cents off and fifty cents per litre",
       "zero dollars and fifty cents off and fifty cents per litre"},
      // A plural stays on its number.
      {"Two 5s on the 747s.", "two fives on the seven hundred forty-sevens.", "Two 5s on the 747s."},
  };
  const kt08fe::Normalizer08 v08;
  int failed = 0;
  const auto check = [&](const char* front_end, const char* text, const std::string& said, const char* expected) {
    if (said != expected) ++failed, std::printf("FAILED %s: %s -> %s, not %s\n", front_end, text, said.c_str(), expected);
  };
  for (const auto& c : cases) {
    check("0.8", c.text, kt08fe::u32_to_utf8(v08.normalize(kt08fe::utf8_to_u32(c.text))), c.v08);
    if (c.v2) check("2", c.text, kt_tinyen::tts_normalize(c.text), c.v2);
  }
  using kt_tinyen::num_cardinal;
  using kt_tinyen::num_year;
  check("cardinal", "000000000000000000000000000000000000000", num_cardinal("000000000000000000000000000000000000000"), "zero");
  check("cardinal", "1000000000000000001", num_cardinal("1000000000000000001"), "one quintillion and one");
  check("cardinal", "000x", num_cardinal("000x"), "000x");
  check("year", "01905", num_year("01905"), "nineteen oh-five");
  check("year", "10000", num_year("10000"), "ten thousand");
  const char* large = "100000000000000000000000000000000001";
#if defined(__SIZEOF_INT128__)
  check("cardinal", large, num_cardinal(large), "one hundred decillion and one");
  check("year", large, num_year(large), "one hundred decillion and one");
#else
  check("cardinal", large, num_cardinal(large), large);
  check("year", large, num_year(large), large);
#endif
  // Long lists of digits are scanned once per position, not once per pair of positions.
  std::string many;
  for (int i = 0; i < 4000; ++i) many += "1 ";
  if (kt_tinyen::tts_normalize(many).size() < 4000) ++failed, std::printf("FAILED long list\n");
  return failed ? 1 : 0;
}
