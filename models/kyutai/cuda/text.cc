#include "text.h"

#include <sentencepiece_processor.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>

namespace kyutai {

// ---------------------------------------------------------------- state machine (tts.py StateMachine.process)
FsmState StateMachine::new_state(std::vector<Entry> entries) const {
  FsmState s;
  for (auto& e : entries) s.entries.push_back(std::move(e));
  s.remaining_padding = initial_padding;
  s.forced_padding = initial_padding;
  return s;
}

namespace {
std::vector<int> tokens_ahead(const FsmState& s, int lookahead) {
  for (const Entry& e : s.entries) {
    if (!e.tokens.empty()) {
      if (--lookahead == 0) return e.tokens;
    }
  }
  return {};
}
}  // namespace

int StateMachine::process(int step, FsmState& s, int token) const {
  if (token != ids.new_word && token != ids.pad) token = ids.pad;
  if (!s.queued.empty()) token = ids.pad;
  else if (s.forced_padding > 0) token = ids.pad;
  else if (s.remaining_padding <= 0) token = ids.new_word;

  if (token == ids.new_word) {
    if (!s.entries.empty()) {
      Entry entry = std::move(s.entries.front());
      s.entries.pop_front();
      ++s.words;
      if (!entry.tokens.empty()) {
        for (int t : entry.tokens) s.queued.push_back(t);
        if (second_stream_ahead) {
          for (int t : tokens_ahead(s, second_stream_ahead)) s.lookahead_queued.push_back(t);
        }
        s.remaining_padding = max_padding;
      } else {
        token = ids.pad;
      }
      s.forced_padding = entry.padding;
    } else {
      token = ids.pad;
      if (second_stream_ahead && s.end_step < 0) token = ids.new_word;
      if (s.end_step < 0) s.end_step = step;
    }
  }

  int output;
  if (token == ids.pad) {
    if (s.remaining_padding > 0) --s.remaining_padding;
    if (s.forced_padding > 0) --s.forced_padding;
    if (!s.queued.empty()) {
      output = s.queued.front();
      s.queued.pop_front();
    } else {
      output = ids.pad;
    }
  } else if (token == ids.new_word) {
    output = ids.new_word;
  } else if (token == ids.zero) {
    output = token;
  } else {
    throw std::runtime_error("kyutai state machine: invalid token");
  }

  if (second_stream_ahead) {
    int second = -1;
    if (output == ids.new_word) {
      second = ids.new_word;
      if (!s.queued.empty()) {
        output = s.queued.front();
        s.queued.pop_front();
      } else {
        output = ids.pad;
      }
    } else if (!s.lookahead_queued.empty()) {
      second = s.lookahead_queued.front();
      s.lookahead_queued.pop_front();
    }
    output = (second + 1) * ids.card + output;
  }
  return output;
}

// ---------------------------------------------------------------- tokenizer
Tokenizer::Tokenizer() : sp_(new sentencepiece::SentencePieceProcessor()) {}
Tokenizer::~Tokenizer() = default;

bool Tokenizer::load(const std::string& model_path, std::string* err) {
  const auto st = sp_->Load(model_path);
  if (!st.ok()) {
    *err = "sentencepiece: " + st.ToString();
    return false;
  }
  return true;
}

std::vector<int> Tokenizer::encode(const std::string& word) const {
  std::vector<int> ids;
  const auto st = sp_->Encode(word, &ids);
  if (!st.ok()) throw std::runtime_error("sentencepiece encode: " + st.ToString());
  return ids;
}

// ---------------------------------------------------------------- script_to_entries
namespace {

// Decodes one UTF-8 code point at s[i]; returns its byte length (1 on invalid bytes).
int utf8_at(const std::string& s, size_t i, uint32_t* cp) {
  const unsigned char c = (unsigned char)s[i];
  if (c < 0x80) {
    *cp = c;
    return 1;
  }
  int n = (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
  if (n == 0 || i + n > s.size()) {
    *cp = c;
    return 1;
  }
  uint32_t v = c & (n == 2 ? 0x1F : n == 3 ? 0x0F : 0x07);
  for (int k = 1; k < n; ++k) {
    const unsigned char d = (unsigned char)s[i + k];
    if ((d >> 6) != 2) {
      *cp = c;
      return 1;
    }
    v = (v << 6) | (d & 63);
  }
  *cp = v;
  return n;
}

// Python 3 str.isspace() (what `\s` matches in a str pattern).
bool py_space(uint32_t c) {
  return (c >= 0x09 && c <= 0x0D) || (c >= 0x1C && c <= 0x20) || c == 0x85 || c == 0xA0 || c == 0x1680 ||
         (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}

// Length in bytes of a run of whitespace at i (0 if none).
size_t space_run(const std::string& s, size_t i) {
  size_t j = i;
  while (j < s.size()) {
    uint32_t cp;
    int n = utf8_at(s, j, &cp);
    if (!py_space(cp)) break;
    j += n;
  }
  return j - i;
}

bool is_digit(char c) { return c >= '0' && c <= '9'; }

// <break\s+time="([0-9]+(?:.[0-9]*)?)s"\s*/?> at i; on success sets *len and *dur_str.
bool break_at(const std::string& s, size_t i, size_t* len, std::string* dur) {
  static const std::string kOpen = "<break";
  if (s.compare(i, kOpen.size(), kOpen) != 0) return false;
  size_t j = i + kOpen.size();
  size_t w = space_run(s, j);
  if (w == 0) return false;
  j += w;
  static const std::string kTime = "time=\"";
  if (s.compare(j, kTime.size(), kTime) != 0) return false;
  j += kTime.size();
  size_t d0 = j, dmax = j;
  while (dmax < s.size() && is_digit(s[dmax])) ++dmax;
  if (dmax == d0) return false;
  auto tail = [&](size_t k) -> size_t {  // after the number: s"\s*/?>  -> end index or 0
    if (s.compare(k, 2, "s\"") != 0) return 0;
    k += 2;
    k += space_run(s, k);
    if (k < s.size() && s[k] == '/') ++k;
    if (k < s.size() && s[k] == '>') return k + 1;
    return 0;
  };
  for (size_t dend = dmax; dend > d0; --dend) {
    // optional group: one code point then digits*
    if (dend < s.size()) {
      uint32_t cp;
      int n = utf8_at(s, dend, &cp);
      size_t g = dend + n;
      size_t gmax = g;
      while (gmax < s.size() && is_digit(s[gmax])) ++gmax;
      for (size_t ge = gmax + 1; ge-- > g;) {
        size_t e = tail(ge);
        if (e) {
          *len = e - i;
          *dur = s.substr(d0, ge - d0);
          return true;
        }
      }
    }
    size_t e = tail(dend);
    if (e) {
      *len = e - i;
      *dur = s.substr(d0, dend - d0);
      return true;
    }
  }
  return false;
}

void replace_all(std::string& s, const std::string& from, const std::string& to) {
  size_t pos = 0;
  while ((pos = s.find(from, pos)) != std::string::npos) {
    s.replace(pos, from.size(), to);
    pos += to.size();
  }
}

}  // namespace

std::vector<Entry> script_to_entries(const Tokenizer& tok, const TokenIds& ids, double frame_rate,
                                     const std::vector<std::string>& script, bool multi_speaker,
                                     int padding_between) {
  const int speaker_tokens[2] = {ids.main, ids.other};
  int last_speaker = -1;
  std::vector<Entry> entries;
  bool first_content = true;
  auto add_entry = [&](int idx, const std::string& word) {
    std::vector<int> tokens = tok.encode(word);
    if (first_content) {
      const int speaker = idx % 2;
      if (multi_speaker && last_speaker != speaker) {
        last_speaker = speaker;
        tokens.insert(tokens.begin(), speaker_tokens[speaker]);
      }
      first_content = false;
    }
    int padding = 0;
    if (padding_between > 0) padding = std::max(0, padding_between + (int)tokens.size() - 1);
    entries.push_back(Entry{std::move(tokens), word, padding});
  };
  for (size_t idx = 0; idx < script.size(); ++idx) {
    first_content = true;
    std::string line = script[idx];
    replace_all(line, "\xE2\x80\x99", "'");
    replace_all(line, ":", " ");
    replace_all(line, "(", "");
    replace_all(line, ")", "");
    while (!line.empty()) {
      // leftmost match of the break tag or a whitespace run
      size_t start = std::string::npos, mlen = 0;
      std::string dur;
      for (size_t i = 0; i < line.size();) {
        size_t bl = 0;
        if (break_at(line, i, &bl, &dur)) {
          start = i;
          mlen = bl;
          break;
        }
        dur.clear();
        size_t w = space_run(line, i);
        if (w > 0) {
          start = i;
          mlen = w;
          break;
        }
        uint32_t cp;
        i += utf8_at(line, i, &cp);
      }
      if (start == std::string::npos) break;
      std::string word = line.substr(0, start);
      line = line.substr(start + mlen);
      if (!word.empty()) add_entry((int)idx, word);
      if (!dur.empty()) {
        const double d = std::strtod(dur.c_str(), nullptr);
        const int padding = (int)std::nearbyint(d * frame_rate);  // Python round(): half to even
        entries.push_back(Entry{{}, "", padding});
      }
    }
    if (!line.empty()) add_entry((int)idx, line);
  }
  return entries;
}

}  // namespace kyutai
