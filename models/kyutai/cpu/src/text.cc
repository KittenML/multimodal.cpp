#include "text.h"

#include <cmath>
#include <stdexcept>

#include <sentencepiece_processor.h>

namespace mm_kyutai {

Tokenizer::Tokenizer(const std::string& model_path) : sp_(new sentencepiece::SentencePieceProcessor()) {
  auto s = sp_->Load(model_path);
  if (!s.ok()) throw std::runtime_error("sentencepiece load failed: " + s.ToString());
}
Tokenizer::~Tokenizer() = default;

std::vector<int64_t> Tokenizer::encode(const std::string& word) const {
  std::vector<int> ids;
  auto s = sp_->Encode(word, &ids);
  if (!s.ok()) throw std::runtime_error("sentencepiece encode failed: " + s.ToString());
  return std::vector<int64_t>(ids.begin(), ids.end());
}

namespace {

// UTF-8 decoding into code points (invalid bytes map to U+FFFD, one byte each).
std::u32string utf8_decode(const std::string& s) {
  std::u32string out;
  size_t i = 0;
  while (i < s.size()) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    char32_t cp;
    size_t n;
    if (c < 0x80) { cp = c; n = 1; }
    else if ((c >> 5) == 0x6) { cp = c & 0x1f; n = 2; }
    else if ((c >> 4) == 0xe) { cp = c & 0x0f; n = 3; }
    else if ((c >> 3) == 0x1e) { cp = c & 0x07; n = 4; }
    else { out.push_back(0xfffd); ++i; continue; }
    if (i + n > s.size()) { out.push_back(0xfffd); ++i; continue; }
    bool ok = true;
    for (size_t k = 1; k < n; ++k) {
      const unsigned char cc = static_cast<unsigned char>(s[i + k]);
      if ((cc >> 6) != 0x2) { ok = false; break; }
      cp = (cp << 6) | (cc & 0x3f);
    }
    if (!ok) { out.push_back(0xfffd); ++i; continue; }
    out.push_back(cp);
    i += n;
  }
  return out;
}

std::string utf8_encode(const std::u32string& s, size_t b, size_t e) {
  std::string out;
  for (size_t i = b; i < e; ++i) {
    const char32_t cp = s[i];
    if (cp < 0x80) out.push_back(static_cast<char>(cp));
    else if (cp < 0x800) { out.push_back(static_cast<char>(0xc0 | (cp >> 6))); out.push_back(static_cast<char>(0x80 | (cp & 0x3f))); }
    else if (cp < 0x10000) {
      out.push_back(static_cast<char>(0xe0 | (cp >> 12)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
    } else {
      out.push_back(static_cast<char>(0xf0 | (cp >> 18)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3f)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
    }
  }
  return out;
}

// Python 3 str regex \s (Unicode whitespace: str.isspace()).
bool py_space(char32_t c) {
  switch (c) {
    case 0x09: case 0x0a: case 0x0b: case 0x0c: case 0x0d: case 0x1c: case 0x1d: case 0x1e: case 0x1f: case 0x20:
    case 0x85: case 0xa0: case 0x1680: case 0x2028: case 0x2029: case 0x202f: case 0x205f: case 0x3000:
      return true;
    default:
      return c >= 0x2000 && c <= 0x200a;
  }
}
bool is_digit(char32_t c) { return c >= U'0' && c <= U'9'; }

// Alternative 1 of the vendor regex at position p:  <break\s+time="([0-9]+(?:.[0-9]*)?)s"\s*/?>
// Python backtracking order: [0-9]+ greedy (then shorter), optional group tried before skipping it, [0-9]*
// greedy. Returns end position or npos; *g1b/*g1e = group 1 span.
size_t match_break(const std::u32string& s, size_t p, size_t* g1b, size_t* g1e) {
  static const std::u32string kw = U"<break";
  if (s.compare(p, kw.size(), kw) != 0) return std::u32string::npos;
  size_t i = p + kw.size();
  size_t j = i;
  while (j < s.size() && py_space(s[j])) ++j;
  if (j == i) return std::u32string::npos;
  static const std::u32string t = U"time=\"";
  if (s.compare(j, t.size(), t) != 0) return std::u32string::npos;
  const size_t d0 = j + t.size();
  size_t dmax = d0;
  while (dmax < s.size() && is_digit(s[dmax])) ++dmax;
  if (dmax == d0) return std::u32string::npos;
  auto tail = [&](size_t q) -> size_t {  // s"\s*/?>
    if (q + 1 >= s.size() + 1) return std::u32string::npos;
    if (q >= s.size() || s[q] != U's') return std::u32string::npos;
    if (q + 1 >= s.size() || s[q + 1] != U'"') return std::u32string::npos;
    size_t r = q + 2;
    while (r < s.size() && py_space(s[r])) ++r;
    // \s* is greedy but can give back; "/?>" needs '/' or '>' next, which are not spaces, so no backtracking.
    if (r < s.size() && s[r] == U'/') {
      if (r + 1 < s.size() && s[r + 1] == U'>') return r + 2;
    }
    if (r < s.size() && s[r] == U'>') return r + 1;
    return std::u32string::npos;
  };
  for (size_t de = dmax; de > d0; --de) {          // [0-9]+ : greedy, then backtrack
    // optional group (?:.[0-9]*) tried first
    if (de < s.size() && s[de] != U'\n') {
      size_t emax = de + 1;
      while (emax < s.size() && is_digit(s[emax])) ++emax;
      for (size_t ee = emax; ee >= de + 1; --ee) {  // [0-9]* greedy, then backtrack
        size_t r = tail(ee);
        if (r != std::u32string::npos) { *g1b = d0; *g1e = ee; return r; }
        if (ee == de + 1) break;
      }
    }
    size_t r = tail(de);                            // group skipped
    if (r != std::u32string::npos) { *g1b = d0; *g1e = de; return r; }
  }
  return std::u32string::npos;
}

// Python float() of the matched group; false if Python would raise.
bool py_float(const std::string& s, double* out) {
  // the group is [0-9]+ optionally followed by one arbitrary char and [0-9]*; float() accepts only '.' there
  size_t i = 0;
  while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
  if (i < s.size() && s[i] != '.') return false;
  try { *out = std::stod(s); } catch (...) { return false; }
  return true;
}

}  // namespace

bool script_to_entries(const Tokenizer& tok, const TokenIds& ids, double frame_rate, const std::vector<std::string>& script,
                       bool multi_speaker, int64_t padding_between, std::vector<Entry>* out, std::string* err) {
  const int64_t speaker_tokens[2] = {ids.main, ids.other};
  int64_t last_speaker = -1;
  bool first_content = true;
  auto add_entry = [&](size_t idx, const std::string& word) {
    auto tokens = tok.encode(word);
    if (first_content) {
      const int64_t speaker = static_cast<int64_t>(idx % 2);
      if (multi_speaker && last_speaker != speaker) {
        last_speaker = speaker;
        tokens.insert(tokens.begin(), speaker_tokens[speaker]);
      }
      first_content = false;
    }
    int64_t padding = 0;
    if (padding_between > 0) padding = std::max<int64_t>(0, padding_between + static_cast<int64_t>(tokens.size()) - 1);
    out->push_back(Entry{std::move(tokens), word, padding});
  };
  for (size_t idx = 0; idx < script.size(); ++idx) {
    first_content = true;
    std::u32string line;
    for (char32_t c : utf8_decode(script[idx])) {   // replacements in the vendor's order
      if (c == U'\u2019') line.push_back(U'\'');
      else if (c == U':') line.push_back(U' ');
      else if (c == U'(' || c == U')') continue;
      else line.push_back(c);
    }
    while (!line.empty()) {
      // event_re.search(line): leftmost position where alternative 1 or 2 matches
      size_t mb = std::u32string::npos, me = 0, g1b = 0, g1e = 0;
      bool is_break = false;
      for (size_t p = 0; p < line.size(); ++p) {
        size_t a, b;
        size_t r = match_break(line, p, &a, &b);
        if (r != std::u32string::npos) { mb = p; me = r; g1b = a; g1e = b; is_break = true; break; }
        if (py_space(line[p])) {
          size_t q = p;
          while (q < line.size() && py_space(line[q])) ++q;
          mb = p; me = q; is_break = false;
          break;
        }
      }
      if (mb == std::u32string::npos) break;
      const std::string word = utf8_encode(line, 0, mb);
      std::u32string rest = line.substr(me);
      std::string g1 = is_break ? utf8_encode(line, g1b, g1e) : std::string();
      line.swap(rest);
      if (!word.empty()) add_entry(idx, word);
      if (is_break && !g1.empty()) {
        double dur;
        if (!py_float(g1, &dur)) { *err = "invalid break time"; return false; }
        const int64_t padding = static_cast<int64_t>(std::nearbyint(dur * frame_rate));  // Python round(): half-even
        out->push_back(Entry{{}, std::string(), padding});
      }
    }
    if (!line.empty()) add_entry(idx, utf8_encode(line, 0, line.size()));
  }
  return true;
}

MachineState StateMachine::new_state(std::vector<Entry> entries) const {
  MachineState st;
  for (auto& e : entries) st.entries.push_back(std::move(e));
  st.remaining_padding = initial_padding;
  st.forced_padding = initial_padding;
  return st;
}

int64_t StateMachine::process(int64_t step, MachineState& st, int64_t token) const {
  if (token != ids.new_word && token != ids.pad) token = ids.pad;
  if (!st.queued.empty()) token = ids.pad;
  else if (st.forced_padding > 0) token = ids.pad;
  else if (st.remaining_padding <= 0) token = ids.new_word;

  if (token == ids.new_word) {
    if (!st.entries.empty()) {
      Entry entry = std::move(st.entries.front());
      st.entries.pop_front();
      if (!entry.tokens.empty()) {
        for (auto t : entry.tokens) st.queued.push_back(t);
        if (second_stream_ahead) {
          // state.get_tokens_ahead(second_stream_ahead): the tokens of the N-th upcoming non-empty entry
          int64_t look = second_stream_ahead;
          for (auto& e : st.entries) {
            if (!e.tokens.empty()) {
              if (--look == 0) {
                for (auto t : e.tokens) st.lookahead_queued.push_back(t);
                break;
              }
            }
          }
        }
        st.remaining_padding = max_padding;
      } else {
        token = ids.pad;
      }
      st.forced_padding = entry.padding;
    } else {
      token = ids.pad;
      if (second_stream_ahead && !st.end_step) token = ids.new_word;
      if (!st.end_step) st.end_step = step;
    }
  }

  int64_t output;
  if (token == ids.pad) {
    if (st.remaining_padding > 0) st.remaining_padding -= 1;
    if (st.forced_padding > 0) st.forced_padding -= 1;
    if (!st.queued.empty()) { output = st.queued.front(); st.queued.pop_front(); }
    else output = ids.pad;
  } else if (token == ids.new_word) {
    output = ids.new_word;
  } else {
    output = token;  // zero
  }
  if (second_stream_ahead) {
    int64_t second = -1;
    if (output == ids.new_word) {
      second = ids.new_word;
      if (!st.queued.empty()) { output = st.queued.front(); st.queued.pop_front(); }
      else output = ids.pad;
    } else if (!st.lookahead_queued.empty()) {
      second = st.lookahead_queued.front();
      st.lookahead_queued.pop_front();
    }
    output = (second + 1) * ids.card + output;
  }
  return output;
}

}  // namespace mm_kyutai
