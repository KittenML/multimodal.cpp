// kyutai_text.cc: see kyutai_text.h. Every branch mirrors moshi e6a55d27 models/tts.py (line numbers in comments refer
// to that file); tools/parity_text.py checks entries and the state machine against the Python package on fixtures.
#include "kyutai_text.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <sstream>

#include <sentencepiece_processor.h>

namespace kyh {

// ------------------------------------------------------------------------------------------- state machine
FsmState StateMachine::new_state(const std::vector<Entry>& entries) const {
  FsmState s;
  s.entries.assign(entries.begin(), entries.end());
  s.remaining_padding = initial_padding;
  s.forced_padding = initial_padding;
  return s;
}

static std::vector<int> tokens_ahead(const FsmState& st, int lookahead) {
  for (const Entry& e : st.entries) {
    if (!e.tokens.empty()) {
      lookahead -= 1;
      if (lookahead == 0) return e.tokens;
    }
  }
  return {};
}

int StateMachine::process(int step, FsmState& st, int token, bool* consumed) const {
  bool consumed_new_word = false;
  if (token != ids.new_word && token != ids.pad) token = ids.pad;
  if (!st.queued.empty()) token = ids.pad;               // tokens of the current word still to feed
  else if (st.forced_padding > 0) token = ids.pad;        // forced to pad
  else if (st.remaining_padding <= 0) token = ids.new_word;  // not allowed to pad any more

  if (token == ids.new_word) {
    if (!st.entries.empty()) {
      Entry entry = std::move(st.entries.front());
      st.entries.pop_front();
      st.consumption_times.push_back(step);
      consumed_new_word = true;
      if (!entry.tokens.empty()) {
        st.transcript.emplace_back(entry.text, step);
        for (int t : entry.tokens) st.queued.push_back(t);
        if (second_stream_ahead) {
          for (int t : tokens_ahead(st, second_stream_ahead)) st.lookahead_queued.push_back(t);
        }
        st.remaining_padding = max_padding;
      } else {
        token = ids.pad;  // a break entry: pretend the token was a PAD
      }
      st.forced_padding = entry.padding;
    } else {
      token = ids.pad;
      if (second_stream_ahead && st.end_step < 0) token = ids.new_word;
      if (st.end_step < 0) st.end_step = step;
    }
  }

  int output;
  if (token == ids.pad) {
    if (st.remaining_padding > 0) st.remaining_padding -= 1;
    if (st.forced_padding > 0) st.forced_padding -= 1;
    if (!st.queued.empty()) {
      output = st.queued.front();
      st.queued.pop_front();
    } else {
      output = ids.pad;
    }
  } else if (token == ids.new_word) {
    output = ids.new_word;
  } else if (token == ids.zero) {
    output = token;
  } else {
    output = ids.pad;  // unreachable (the Python raises)
  }

  if (second_stream_ahead) {
    int second = -1;
    if (output == ids.new_word) {
      second = ids.new_word;
      if (!st.queued.empty()) {
        output = st.queued.front();
        st.queued.pop_front();
      } else {
        output = ids.pad;
      }
    } else if (!st.lookahead_queued.empty()) {
      second = st.lookahead_queued.front();
      st.lookahead_queued.pop_front();
    }
    output = (second + 1) * ids.card + output;
  }
  if (consumed) *consumed = consumed_new_word;
  return output;
}

// ------------------------------------------------------------------------------------------- tokenizer
struct Tokenizer::Impl {
  sentencepiece::SentencePieceProcessor sp;
};
Tokenizer::Tokenizer() : impl_(new Impl) {}
Tokenizer::~Tokenizer() = default;
bool Tokenizer::load(const std::string& path, std::string* err) {
  const auto st = impl_->sp.Load(path);
  if (!st.ok()) {
    if (err) *err = "sentencepiece: " + st.ToString();
    return false;
  }
  return true;
}
std::vector<int> Tokenizer::encode(const std::string& word) const {
  std::vector<int> ids;
  impl_->sp.Encode(word, &ids);
  return ids;
}

// ------------------------------------------------------------------------------------------- script_to_entries
// UTF-8 decode at i (returns code point, advances n bytes); invalid bytes are returned as themselves (1 byte).
static uint32_t cp_at(const std::string& s, size_t i, int* n) {
  const unsigned char c = (unsigned char)s[i];
  if (c < 0x80) { *n = 1; return c; }
  int len = (c >= 0xF0) ? 4 : (c >= 0xE0) ? 3 : (c >= 0xC0) ? 2 : 1;
  if (len == 1 || i + len > s.size()) { *n = 1; return c; }
  uint32_t cp = c & (0x3F >> (len - 1));
  for (int k = 1; k < len; k++) cp = (cp << 6) | ((unsigned char)s[i + k] & 0x3F);
  *n = len;
  return cp;
}
// Python str.isspace() code points (what `\s` matches in a str regex).
static bool py_space(uint32_t c) {
  return (c >= 0x09 && c <= 0x0D) || (c >= 0x1C && c <= 0x20) || c == 0x85 || c == 0xA0 || c == 0x1680 ||
         (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}
static size_t space_run(const std::string& s, size_t i) {  // bytes of \s+ at i (0 = none)
  size_t j = i;
  while (j < s.size()) {
    int n;
    const uint32_t c = cp_at(s, j, &n);
    if (!py_space(c)) break;
    j += n;
  }
  return j - i;
}
static bool is_digit(char c) { return c >= '0' && c <= '9'; }

// Tries <break\s+time="([0-9]+(?:.[0-9]*)?)s"\s*/?> at i. On success returns the match length and the group text.
static size_t break_tag(const std::string& s, size_t i, std::string* group) {
  static const std::string a = "<break";
  if (s.compare(i, a.size(), a) != 0) return 0;
  size_t j = i + a.size();
  const size_t ws = space_run(s, j);
  if (ws == 0) return 0;
  j += ws;
  static const std::string b = "time=\"";
  if (s.compare(j, b.size(), b) != 0) return 0;
  j += b.size();
  const size_t d0 = j;
  while (j < s.size() && is_digit(s[j])) j++;
  if (j == d0) return 0;
  // candidates for the end of group 1: with the optional (any char not \n)(digits*) part (greedy), then without it
  auto tail = [&](size_t g_end) -> size_t {  // after group: s" \s* /? >
    size_t k = g_end;
    if (k > s.size() || s.compare(k, 2, "s\"") != 0) return 0;
    k += 2;
    k += space_run(s, k);
    if (k < s.size() && s[k] == '/') k++;
    if (k < s.size() && s[k] == '>') return k + 1 - i;
    return 0;
  };
  // greedy: digits (could backtrack, but a shorter digit run never creates a new valid match before the longer one)
  if (j < s.size() && s[j] != '\n') {
    int n;
    cp_at(s, j, &n);
    size_t k = j + n;
    while (k < s.size() && is_digit(s[k])) k++;
    for (size_t e = k; e >= j + n; e--) {  // backtrack the digits* of the optional group
      const size_t len = tail(e);
      if (len) { *group = s.substr(d0, e - d0); return len; }
      if (e == j + n) break;
    }
  }
  const size_t len = tail(j);
  if (len) { *group = s.substr(d0, j - d0); return len; }
  return 0;
}

static void replace_all(std::string& s, const std::string& from, const std::string& to) {
  size_t p = 0;
  while ((p = s.find(from, p)) != std::string::npos) {
    s.replace(p, from.size(), to);
    p += to.size();
  }
}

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
  for (size_t idx = 0; idx < script.size(); idx++) {
    first_content = true;
    std::string line = script[idx];
    replace_all(line, "\xE2\x80\x99", "'");  // U+2019
    replace_all(line, ":", " ");
    replace_all(line, "(", "");
    replace_all(line, ")", "");
    while (!line.empty()) {
      // event_re.search: earliest position where the break tag or \s+ matches (break tried first)
      size_t pos = 0, mlen = 0;
      std::string group;
      bool found = false, is_break = false;
      for (pos = 0; pos < line.size();) {
        std::string g;
        const size_t bl = break_tag(line, pos, &g);
        if (bl) { mlen = bl; group = g; found = true; is_break = true; break; }
        const size_t sl = space_run(line, pos);
        if (sl) { mlen = sl; found = true; break; }
        int n;
        cp_at(line, pos, &n);
        pos += n;
      }
      if (!found) break;
      const std::string word = line.substr(0, pos);
      line = line.substr(pos + mlen);
      if (!word.empty()) add_entry((int)idx, word);
      if (is_break && !group.empty()) {
        char* endp = nullptr;
        const double dur = std::strtod(group.c_str(), &endp);
        if (endp && *endp == '\0') {
          const int padding = (int)std::nearbyint(dur * frame_rate);
          entries.push_back(Entry{{}, std::string(), padding});
        }
      }
    }
    if (!line.empty()) add_entry((int)idx, line);
  }
  return entries;
}

static void json_str(std::ostringstream& o, const std::string& s) {
  o << '"';
  for (unsigned char c : s) {
    if (c == '"' || c == '\\') o << '\\' << (char)c;
    else if (c < 0x20) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", c); o << b; }
    else o << (char)c;
  }
  o << '"';
}

std::string entries_json(const std::vector<Entry>& es) {
  std::ostringstream o;
  o << '[';
  for (size_t i = 0; i < es.size(); i++) {
    if (i) o << ',';
    o << "{\"tokens\":[";
    for (size_t j = 0; j < es[i].tokens.size(); j++) o << (j ? "," : "") << es[i].tokens[j];
    o << "],\"text\":";
    json_str(o, es[i].text);
    o << ",\"padding\":" << es[i].padding << '}';
  }
  o << ']';
  return o.str();
}

}  // namespace kyh
