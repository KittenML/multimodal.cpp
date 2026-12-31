// KittenASR output semantics follow KittenML/KittenTTS kittenml/kittenasr/{audio,enriched}.py.
#include "native_result.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <iterator>
#include <regex>
#include <utility>
#ifdef _WIN32
#include "vc/windows_process.h"
#else
#include <locale.h>
#include <wctype.h>
#endif

namespace vc::kitten_asr {
namespace {

using json::Value;

struct Character {
  uint32_t code;
  size_t end;
};

Character character(std::string_view text, size_t start) {
  const auto first = static_cast<unsigned char>(text[start]);
  if (first < 0x80) return {first, start + 1};
  const int size = first < 0xc2 ? 0 : first < 0xe0 ? 2 : first < 0xf0 ? 3 : first <= 0xf4 ? 4 : 0;
  if (!size || start + size > text.size()) return {0xfffd, start + 1};
  uint32_t code = first & (0x7f >> size);
  for (size_t index = start + 1; index < start + size; ++index) {
    const auto byte = static_cast<unsigned char>(text[index]);
    if ((byte & 0xc0) != 0x80) return {0xfffd, start + 1};
    code = (code << 6) | (byte & 0x3f);
  }
  if ((size == 3 && code < 0x800) || (size == 4 && code < 0x10000) ||
      (code >= 0xd800 && code <= 0xdfff) || code > 0x10ffff)
    return {0xfffd, start + 1};
  return {code, start + size};
}

#ifdef _WIN32
WORD character_type(uint32_t code) {
  wchar_t text[2] = {static_cast<wchar_t>(code), 0};
  int length = 1;
  if (code > 0xffff) {
    code -= 0x10000;
    text[0] = static_cast<wchar_t>(0xd800 + (code >> 10));
    text[1] = static_cast<wchar_t>(0xdc00 + (code & 0x3ff));
    length = 2;
  }
  WORD types[2]{};
  return GetStringTypeW(CT_CTYPE1, text, length, types) ? types[0] | types[1] : 0;
}
#else
locale_t text_locale() {
  static const locale_t locale = [] {
    locale_t candidate = newlocale(LC_CTYPE_MASK, "C.UTF-8", nullptr);
    return candidate ? candidate : newlocale(LC_CTYPE_MASK, "en_US.UTF-8", nullptr);
  }();
  return locale;
}
#endif

bool space(uint32_t code) {
  if (code == 0x85 || code == 0xa0 || code == 0x2007 || code == 0x202f ||
      (code >= 0x1c && code <= 0x1f)) return true;
#ifdef _WIN32
  if (code >= 128) return (character_type(code) & C1_SPACE) != 0;
#else
  if (const auto locale = text_locale()) return iswspace_l(code, locale) != 0;
#endif
  return code < 128 && std::isspace(static_cast<unsigned char>(code)) != 0;
}

bool word_char(uint32_t code) {
#ifdef _WIN32
  if (code >= 128) return (character_type(code) & (C1_ALPHA | C1_DIGIT)) != 0;
#else
  if (const auto locale = text_locale()) return iswalnum_l(code, locale) != 0;
#endif
  return code < 128 && std::isalnum(static_cast<unsigned char>(code)) != 0;
}

std::string lower(std::string_view word) {
  std::string out(word);
  for (char& c : out) if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  return out;
}

std::string language_case(std::string_view value) {
  auto name = lower(trim(value));
  if (!name.empty() && name[0] >= 'a' && name[0] <= 'z') name[0] -= 'a' - 'A';
  return name;
}

std::string display_tag(std::string_view value) {
  auto name = lower(value);
  bool start = true;
  for (char& c : name) {
    if (c == '_') c = ' ';
    if (start && c >= 'a' && c <= 'z') c -= 'a' - 'A';
    start = !std::isalpha(static_cast<unsigned char>(c));
  }
  return name;
}

Value object() {
  Value out;
  out.type = Value::Type::Object;
  return out;
}

Value array() {
  Value out;
  out.type = Value::Type::Array;
  return out;
}

Value text(std::string_view value) {
  Value out;
  out.type = Value::Type::String;
  out.str = value;
  return out;
}

Value number(size_t value) {
  Value out;
  out.type = Value::Type::Number;
  out.num = static_cast<double>(value);
  return out;
}

Value boolean(bool value) {
  Value out;
  out.type = Value::Type::Bool;
  out.b = value;
  return out;
}

enum class Category { Unknown, Emotion, Delivery, Event };

template <size_t N>
bool contains(const std::string_view (&values)[N], std::string_view value) {
  return std::find(std::begin(values), std::end(values), value) != std::end(values);
}

Category category(std::string_view raw) {
  static constexpr std::string_view emotions[] = {
      "amusement", "happiness", "excitement", "tenderness", "sadness", "anger", "frustration", "fear",
      "anxiety", "disgust", "contempt", "surprise", "embarrassment", "happy", "sad", "angry", "annoyed",
      "fearful", "disgusted", "surprised"};
  static constexpr std::string_view delivery[] = {
      "shout", "raised_voice", "whisper", "lowered_voice", "sarcastic", "deadpan", "sing_song",
      "laughing_voice", "crying_voice", "breathy", "strained", "hesitant", "rushed", "slow",
      "drawn_out", "calm", "laughing", "normal", "shouting", "whispering"};
  static constexpr std::string_view events[] = {
      "breath", "chuckle", "cough", "cry", "gasp", "groan", "hmm", "laugh", "other_vocalization",
      "sigh", "sniff", "sob", "throat_clear", "ugh", "yawn"};
  const auto tag = lower(raw);
  if (contains(emotions, tag)) return Category::Emotion;
  if (contains(delivery, tag)) return Category::Delivery;
  if (contains(events, tag) || tag.starts_with("pause_")) return Category::Event;
  return Category::Unknown;
}

struct Tag {
  std::string_view name;
  bool closing;
  size_t end;
};

std::optional<Tag> read_tag(std::string_view input, size_t start) {
  if (input[start] != '[') return std::nullopt;
  const size_t end = input.find_first_of("[]", start + 1);
  if (end == std::string_view::npos || input[end] != ']' || end == start + 1) return std::nullopt;
  auto value = input.substr(start + 1, end - start - 1);
  const bool closing = value.starts_with('/') && value.size() > 1;
  if (closing) value.remove_prefix(1);
  const size_t equals = value.find('=');
  if (equals == 0 || (equals != std::string_view::npos && equals + 1 == value.size())) return std::nullopt;
  return Tag{value.substr(0, equals), closing, end + 1};
}

std::string plain(std::string_view raw) {
  std::string out;
  bool pending_space = false;
  for (size_t pos = 0; pos < raw.size();) {
    if (const auto tag = read_tag(raw, pos)) {
      pending_space = pending_space || category(tag->name) == Category::Event;
      pos = tag->end;
      continue;
    }
    const auto ch = character(raw, pos);
    if (space(ch.code)) {
      pending_space = true;
    } else if (ch.code != '(' && ch.code != ')') {
      if (pending_space && !out.empty() && std::string_view(",.;:!?").find(raw[pos]) == std::string_view::npos)
        out += ' ';
      out += raw.substr(pos, ch.end - pos);
      pending_space = false;
    }
    pos = ch.end;
  }
  return out;
}

struct Span {
  std::string label;
  size_t start;
};

std::string_view current(const std::vector<Span>& active) {
  return active.empty() ? std::string_view("Neutral") : std::string_view(active.back().label);
}

void add_span(Value* dest, const Span& span, std::string_view raw, size_t end) {
  auto value = object();
  value.obj = {{"tag", text(span.label)}, {"segment", text(plain(raw.substr(span.start, end - span.start)))}};
  dest->arr.push_back(std::move(value));
}

void update_spans(std::vector<Span>* active, Value* dest, const Tag& tag,
                  std::string_view raw, size_t start) {
  const auto label = display_tag(tag.name);
  if (!tag.closing) {
    active->push_back({label, tag.end});
    return;
  }
  const auto entry = std::find_if(active->rbegin(), active->rend(),
                                  [&](const Span& span) { return span.label == label; });
  if (entry == active->rend()) return;
  add_span(dest, *entry, raw, start);
  active->erase(std::next(entry).base());
}

std::string fix_repetitions(std::string_view raw) {
  constexpr size_t threshold = 20;
  std::vector<std::string_view> symbols;
  for (size_t pos = 0; pos < raw.size();) {
    const auto ch = character(raw, pos);
    const auto item = raw.substr(pos, ch.end - pos);
    pos = ch.end;
    size_t count = 1;
    while (raw.substr(pos, item.size()) == item) {
      ++count;
      pos += item.size();
    }
    symbols.insert(symbols.end(), count > threshold ? 1 : count, item);
  }

  std::string result;
  for (size_t pos = 0; pos < symbols.size();) {
    const size_t remaining = symbols.size() - pos;
    size_t width = 1;
    for (; width <= threshold && width * threshold <= remaining; ++width) {
      if (std::equal(symbols.begin() + pos, symbols.begin() + pos + width * (threshold - 1),
                     symbols.begin() + pos + width))
        break;
    }
    if (remaining >= threshold * 2 && width <= threshold && width * threshold <= remaining) {
      const size_t start = pos;
      for (size_t part = 0; part < width; ++part) result += symbols[start + part];
      pos += width * threshold;
      while (pos + width <= symbols.size() &&
             std::equal(symbols.begin() + start, symbols.begin() + start + width, symbols.begin() + pos))
        pos += width;
    } else {
      result += symbols[pos++];
    }
  }
  return result;
}

Value annotated(std::string_view raw, const std::string& language, const std::string& reference) {
  auto words = array(), emotions = array(), delivery = array();
  std::vector<Span> active_emotions, active_delivery;
  std::vector<size_t> emphasis;
  auto add_word = [&](Value word, Value event) {
    auto entry = object();
    entry.obj = {{"index", number(words.arr.size())}, {"word", std::move(word)}, {"nv-event", std::move(event)},
                 {"emotion", text(current(active_emotions))}, {"delivery", text(current(active_delivery))},
                 {"emphasis", number(emphasis.empty() ? 0 : *std::max_element(emphasis.begin(), emphasis.end()))}};
    words.arr.push_back(std::move(entry));
  };
  for (size_t pos = 0; pos < raw.size();) {
    if (const auto tag = read_tag(raw, pos)) {
      switch (category(tag->name)) {
        case Category::Emotion: update_spans(&active_emotions, &emotions, *tag, raw, pos); break;
        case Category::Delivery: update_spans(&active_delivery, &delivery, *tag, raw, pos); break;
        case Category::Event:
          if (!tag->closing) add_word({}, text(lower(tag->name)));
          break;
        case Category::Unknown: break;
      }
      pos = tag->end;
      continue;
    }
    if (raw[pos] == '(' || raw[pos] == ')') {
      const char bracket = raw[pos++];
      size_t count = 1;
      while (count < 3 && pos < raw.size() && raw[pos] == bracket) { ++count; ++pos; }
      if (bracket == '(') emphasis.push_back(count);
      else if (!emphasis.empty()) emphasis.pop_back();
      continue;
    }
    const size_t start = pos;
    auto ch = character(raw, pos);
    pos = ch.end;
    if (!word_char(ch.code)) continue;
    while (pos < raw.size()) {
      ch = character(raw, pos);
      if (word_char(ch.code)) {
        pos = ch.end;
      } else if ((ch.code == '\'' || ch.code == 0x2019) && ch.end < raw.size() &&
                 word_char(character(raw, ch.end).code)) {
        pos = character(raw, ch.end).end;
      } else {
        break;
      }
    }
    add_word(text(raw.substr(start, pos - start)), {});
  }
  for (const auto& span : active_emotions) add_span(&emotions, span, raw, raw.size());
  for (const auto& span : active_delivery) add_span(&delivery, span, raw, raw.size());
  static const std::regex accent(R"tag(\[accent\s*=\s*(['"]?)(.*?)\1\])tag", std::regex::icase);
  std::match_results<std::string_view::const_iterator> match;
  Value accent_value;
  if (std::regex_search(raw.begin(), raw.end(), match, accent)) accent_value = text(trim(match[2].str()));
  const auto cleaned = plain(raw);
  auto result = object();
  result.obj = {{"text", text(cleaned)}, {"language", text(language)}, {"plain_text", text(cleaned)},
                {"lang", text(language)}, {"accent", std::move(accent_value)}, {"enrich_text", text(raw)},
                {"reference_transcript_provided", boolean(!reference.empty())},
                {"reference_transcript", reference.empty() ? Value{} : text(reference)},
                {"emotions", std::move(emotions)}, {"delivery", std::move(delivery)},
                {"word_level_annotations", std::move(words)}};
  return result;
}

}  // namespace

std::string trim(std::string_view text) {
  size_t start = 0, last = 0;
  bool has_text = false;
  for (size_t pos = 0; pos < text.size();) {
    const auto ch = character(text, pos);
    if (!space(ch.code)) {
      if (!has_text) start = pos;
      has_text = true;
      last = ch.end;
    }
    pos = ch.end;
  }
  return std::string(text.substr(start, last - start));
}

std::optional<std::string> canonical_language(std::string_view hint) {
  static constexpr std::pair<std::string_view, std::string_view> names[] = {
      {"ar", "Arabic"}, {"cs", "Czech"}, {"da", "Danish"}, {"de", "German"}, {"el", "Greek"},
      {"en", "English"}, {"es", "Spanish"}, {"fa", "Persian"}, {"fi", "Finnish"}, {"fil", "Filipino"},
      {"fr", "French"}, {"hi", "Hindi"}, {"hu", "Hungarian"}, {"id", "Indonesian"}, {"it", "Italian"},
      {"ja", "Japanese"}, {"ko", "Korean"}, {"mk", "Macedonian"}, {"ms", "Malay"}, {"nl", "Dutch"},
      {"pl", "Polish"}, {"pt", "Portuguese"}, {"ro", "Romanian"}, {"ru", "Russian"}, {"sv", "Swedish"},
      {"th", "Thai"}, {"tr", "Turkish"}, {"vi", "Vietnamese"}, {"yue", "Cantonese"}, {"zh", "Chinese"}};
  if (hint.empty()) return std::string{};
  const auto code = lower(hint.substr(0, hint.find('-')));
  const auto canonical = language_case(hint);
  for (const auto& [short_code, name] : names) {
    if (short_code == code || name == canonical) return std::string(name);
  }
  return std::nullopt;
}

bool only_prompt(std::string_view text, std::string_view prompt, bool so_far) {
  const auto letters = [](std::string_view in) {
    std::string out;
    for (const char c : in) {
      const auto byte = static_cast<unsigned char>(c);
      if (byte >= 0x80 || std::isalnum(byte)) out += static_cast<char>(byte < 0x80 ? std::tolower(byte) : byte);
    }
    return out;
  };
  const auto said = letters(text), asked = letters(prompt);
  return !asked.empty() && (so_far ? asked.starts_with(said) : said == asked);
}

ChatText chat_text(const std::string& prompt, const std::string& reference, const std::string& language, bool enhanced) {
  // The Enhanced models read their system message as a transcript of the recording and answer with it. Only a
  // reference transcript goes there. Their prompt follows the audio, after a label,
  // as names and context.
  const auto system = enhanced ? "Reference Transcript: " + trim(reference) + "\nEnriched Transcript:" : prompt;
  const auto context = enhanced ? trim(prompt) : std::string();
  ChatText chat{"<|im_start|>system\n" + system + "<|im_end|>\n<|im_start|>user\n",
                (context.empty() ? context : "Names and context: " + context) + "<|im_end|>\n<|im_start|>assistant\n"};
  if (!language.empty()) chat.tail += "language " + language + "<asr_text>";
  return chat;
}

json::Value decode_result(std::string_view raw, const std::string& language, const std::string& reference,
                          bool enhanced) {
  auto transcript = fix_repetitions(trim(raw));
  std::string detected = transcript.empty() ? "" : language;
  if (language.empty()) {
    if (const size_t tag = transcript.find("<asr_text>"); tag != std::string::npos) {
      const auto meta = lower(std::string_view(transcript).substr(0, tag));
      if (meta.find("language none") == std::string::npos) {
        for (size_t start = 0; start < meta.size();) {
          const size_t end = meta.find_first_of("\r\n", start);
          const auto line = trim(std::string_view(meta).substr(start, end - start));
          if (line.starts_with("language ")) {
            detected = language_case(std::string_view(line).substr(9));
            break;
          }
          if (end == std::string::npos) break;
          start = end + 1;
        }
      }
      transcript = trim(std::string_view(transcript).substr(tag + 10));
    }
  }
  return transcription_result(transcript, detected, reference, enhanced);
}

json::Value transcription_result(std::string_view transcript, const std::string& language,
                                 const std::string& reference, bool enhanced) {
  if (enhanced) return annotated(transcript, language, reference);
  auto result = object();
  result.obj = {{"text", text(transcript)}, {"language", text(language)}};
  return result;
}

json::Value decode_error(std::string message, bool invalid_language) {
  auto result = object();
  result.obj = {{"error", text(message)}, {"invalid_language", boolean(invalid_language)}};
  return result;
}

}  // namespace vc::kitten_asr
