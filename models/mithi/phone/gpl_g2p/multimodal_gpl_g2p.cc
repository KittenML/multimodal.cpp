// multimodal-gpl-g2p: the out-of-process GPL G2P helper (implementation transport) for the native Mithi front end.
// SPDX-License-Identifier: GPL-3.0-or-later  (links espeak-ng; ports phonemizer-fork's espeak backend, GPL-3.0)
//
// One process = one espeak-ng instance with one voice, as phonemizer gives every EspeakBackend its own copy of the
// library (so per-voice state never mixes). The front end starts one helper per language it needs.
//
//   multimodal-gpl-g2p --data <espeak-ng-data dir> --voice <phonemizer language code, e.g. hi, en-us>
//
// Transport (vc/frontend.h): length-prefixed (u32 little-endian) JSON frames on stdin/stdout.
//   request  {"id": n, "text": "..."}
//   response {"id": n, "lines": ["..."], "error": null}
// "lines" is exactly what phonemizer.backend.EspeakBackend(language, preserve_punctuation=True, with_stress=True,
// tie='^', language_switch=<remove-flags|keep-flags>).phonemize([text]) returns (strip=False, default separator):
// punctuation preserved and restored (phonemizer.punctuation), espeak_TextToPhonemes per chunk with the U+0361 tie,
// _postprocess_line (underscore folding, flag removal, tie -> '^'). misaki's own post-processing (E2M tables) is NOT
// here: it is Apache-2.0 code and runs in the front end.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <espeak-ng/speak_lib.h>

namespace {

using U32 = std::u32string;

// ---------------------------------------------------------------- UTF-8 <-> UTF-32
U32 dec(const std::string& s) {
  U32 o;
  for (size_t i = 0; i < s.size();) {
    unsigned char c = static_cast<unsigned char>(s[i]);
    char32_t cp;
    int n;
    if (c < 0x80) { cp = c; n = 1; }
    else if ((c >> 5) == 6 && i + 1 < s.size()) { cp = ((c & 0x1F) << 6) | (s[i + 1] & 0x3F); n = 2; }
    else if ((c >> 4) == 14 && i + 2 < s.size()) { cp = ((c & 0x0F) << 12) | ((s[i + 1] & 0x3F) << 6) | (s[i + 2] & 0x3F); n = 3; }
    else if ((c >> 3) == 30 && i + 3 < s.size()) {
      cp = ((c & 0x07) << 18) | ((s[i + 1] & 0x3F) << 12) | ((s[i + 2] & 0x3F) << 6) | (s[i + 3] & 0x3F); n = 4;
    } else { cp = 0xFFFD; n = 1; }
    o.push_back(cp);
    i += n;
  }
  return o;
}
std::string enc(const U32& s) {
  std::string o;
  for (char32_t c : s) {
    if (c < 0x80) o.push_back(static_cast<char>(c));
    else if (c < 0x800) { o.push_back(static_cast<char>(0xC0 | (c >> 6))); o.push_back(static_cast<char>(0x80 | (c & 0x3F))); }
    else if (c < 0x10000) {
      o.push_back(static_cast<char>(0xE0 | (c >> 12))); o.push_back(static_cast<char>(0x80 | ((c >> 6) & 0x3F)));
      o.push_back(static_cast<char>(0x80 | (c & 0x3F)));
    } else {
      o.push_back(static_cast<char>(0xF0 | (c >> 18))); o.push_back(static_cast<char>(0x80 | ((c >> 12) & 0x3F)));
      o.push_back(static_cast<char>(0x80 | ((c >> 6) & 0x3F))); o.push_back(static_cast<char>(0x80 | (c & 0x3F)));
    }
  }
  return o;
}

// Python str.isspace / re \s
bool sp(char32_t c) {
  return (c >= 0x09 && c <= 0x0D) || (c >= 0x1C && c <= 0x20) || c == 0x85 || c == 0xA0 || c == 0x1680 ||
         (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}
U32 pstrip(const U32& s) {
  size_t i = 0, n = s.size();
  while (i < n && sp(s[i])) ++i;
  while (n > i && sp(s[n - 1])) --n;
  return s.substr(i, n - i);
}
U32 rep(const U32& s, const U32& a, const U32& b) {
  U32 o;
  size_t i = 0;
  for (;;) {
    size_t j = s.find(a, i);
    if (j == U32::npos) break;
    o.append(s, i, j - i);
    o += b;
    i = j + a.size();
  }
  o.append(s, i, U32::npos);
  return o;
}

// ---------------------------------------------------------------- phonemizer.punctuation (default marks)
const U32 kMarks = U";:,.!?¡¿—…\"«»“”(){}[]";
bool is_mark(char32_t c) { return kMarks.find(c) != U32::npos; }

struct Mark { int index; U32 mark; char position; };

// re.finditer(r'(\s*[marks]+\s*)+', line): a match is a maximal run of whitespace/marks that contains a mark.
std::vector<std::pair<size_t, size_t>> find_marks(const U32& line) {
  std::vector<std::pair<size_t, size_t>> out;
  size_t i = 0;
  while (i < line.size()) {
    if (!sp(line[i]) && !is_mark(line[i])) { ++i; continue; }
    size_t j = i;
    bool has = false;
    while (j < line.size() && (sp(line[j]) || is_mark(line[j]))) { has |= is_mark(line[j]); ++j; }
    if (has) {
      // leading whitespace belongs to the match only when a mark follows it directly (\s* then [marks]+)
      out.push_back({i, j});
    }
    i = j;
  }
  return out;
}

void preserve_line(const U32& line0, int num, std::vector<U32>* chunks, std::vector<Mark>* marks_out) {
  U32 line = line0;
  auto m = find_marks(line);
  if (m.empty()) { chunks->push_back(line); return; }
  if (m.size() == 1 && m[0].first == 0 && m[0].second == line.size()) {
    marks_out->push_back({num, line, 'A'});
    return;
  }
  std::vector<Mark> marks;
  for (size_t k = 0; k < m.size(); ++k) {
    U32 g = line.substr(m[k].first, m[k].second - m[k].first);
    char pos = 'I';
    if (k == 0 && line.compare(0, g.size(), g) == 0) pos = 'B';
    else if (k == m.size() - 1 && line.size() >= g.size() && line.compare(line.size() - g.size(), g.size(), g) == 0) pos = 'E';
    marks.push_back({num, g, pos});
  }
  for (const Mark& mk : marks) {  // split = line.split(mark); prefix = split[0]; suffix = mark.join(split[1:])
    size_t j = line.find(mk.mark);
    if (j == U32::npos) { chunks->push_back(line); line.clear(); continue; }
    chunks->push_back(line.substr(0, j));
    line = line.substr(j + mk.mark.size());
  }
  chunks->push_back(line);
  for (auto& mk : marks) marks_out->push_back(mk);
}

std::vector<U32> restore(std::vector<U32> text, std::vector<Mark> marks) {
  const U32 word = U" ";
  std::vector<U32> out;
  int pos = 0;
  while (!text.empty() || !marks.empty()) {
    if (marks.empty()) {
      for (U32 l : text) {
        if (!(l.size() >= 1 && l.back() == U' ')) l += word;  // not strip and sep.word
        out.push_back(l);
      }
      text.clear();
    } else if (text.empty()) {
      U32 j;
      for (auto& mk : marks) j += mk.mark;
      out.push_back(j);
      marks.clear();
    } else {
      Mark cur = marks[0];
      if (cur.index == pos) {
        marks.erase(marks.begin());
        U32 mark = cur.mark;
        if (!text[0].empty() && text[0].back() == U' ') text[0].pop_back();
        bool ends = !mark.empty() && mark.back() == U' ';
        if (cur.position == 'B') {
          text[0] = mark + text[0];
        } else if (cur.position == 'E') {
          out.push_back(text[0] + mark + (ends ? U"" : word));
          text.erase(text.begin());
          ++pos;
        } else if (cur.position == 'A') {
          out.push_back(mark + (ends ? U"" : word));
          ++pos;
        } else {
          if (text.size() == 1) {
            text[0] = text[0] + mark;
          } else {
            U32 first = text[0];
            text.erase(text.begin());
            text[0] = first + mark + text[0];
          }
        }
      } else {
        out.push_back(text[0]);
        text.erase(text.begin());
        ++pos;
      }
    }
  }
  return out;
}

// ---------------------------------------------------------------- EspeakWrapper.text_to_phonemes + _postprocess_line
bool g_remove_flags = true;
bool g_legacy_kitten_tts08 = false;

U32 text_to_phonemes(const U32& chunk) {
  std::string s = enc(chunk);
  const void* p = s.c_str();
  // Legacy Kitten uses the phonemizer default no-tie IPA mode. Mithi keeps its original tie mode.
  const int mode = g_legacy_kitten_tts08 ? (0x02 | ('_' << 8)) : (0x02 | (0x01 << 7) | (0x0361 << 8));
  std::vector<std::string> res;
  while (p != nullptr) {
    const char* r = espeak_TextToPhonemes(&p, espeakCHARS_UTF8, mode);
    if (r && *r) res.push_back(r);
  }
  std::string j;
  for (size_t k = 0; k < res.size(); ++k) { if (k) j += " "; j += res[k]; }
  return dec(j);
}

U32 postprocess_line(U32 line) {
  line = pstrip(line);
  line = rep(line, U"\n", U" ");
  line = rep(line, U"  ", U" ");
  {  // re.sub(r'_+', '_', line)
    U32 o;
    for (char32_t c : line) if (!(c == U'_' && !o.empty() && o.back() == U'_')) o.push_back(c);
    line = o;
  }
  line = rep(line, U"_ ", U" ");
  if (g_remove_flags) {  // re.sub(r'\(.+?\)', '', line) when present
    U32 o;
    size_t i = 0;
    while (i < line.size()) {
      if (line[i] == U'(' && i + 2 <= line.size()) {
        size_t j = line.find(U')', i + 2);  // .+? needs at least one char
        if (j != U32::npos && j > i + 1) {
          // '.' does not match '\n'; lines have no '\n' after the replace above
          i = j + 1;
          continue;
        }
      }
      o.push_back(line[i++]);
    }
    line = o;
  }
  if (line.empty()) return U"";
  U32 out;
  size_t i = 0;
  for (;;) {  // line.split(' ')
    size_t j = line.find(U' ', i);
    U32 w = pstrip(line.substr(i, j == U32::npos ? U32::npos : j - i));
    w = g_legacy_kitten_tts08 ? rep(w, U"_", U"") : rep(w, U"͡", U"^");
    out += w + U" ";
    if (j == U32::npos) break;
    i = j + 1;
  }
  return out;
}

std::vector<U32> phonemize(const U32& text) {
  std::vector<U32> chunks;
  std::vector<Mark> marks;
  preserve_line(text, 0, &chunks, &marks);
  std::vector<U32> kept;
  for (auto& c : chunks) if (!c.empty()) kept.push_back(c);
  std::vector<U32> ph;
  for (auto& c : kept) ph.push_back(postprocess_line(text_to_phonemes(c)));
  return restore(ph, marks);
}

// ---------------------------------------------------------------- tiny JSON for the frames
bool parse_req(const std::string& s, long long* id, std::string* text) {
  size_t i = 0;
  auto ws = [&] { while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\t' || s[i] == '\r')) ++i; };
  auto str = [&](std::string* out) -> bool {
    if (i >= s.size() || s[i] != '"') return false;
    ++i;
    out->clear();
    while (i < s.size() && s[i] != '"') {
      if (s[i] == '\\') {
        ++i;
        if (i >= s.size()) return false;
        char e = s[i++];
        switch (e) {
          case '"': out->push_back('"'); break;
          case '\\': out->push_back('\\'); break;
          case '/': out->push_back('/'); break;
          case 'b': out->push_back('\b'); break;
          case 'f': out->push_back('\f'); break;
          case 'n': out->push_back('\n'); break;
          case 'r': out->push_back('\r'); break;
          case 't': out->push_back('\t'); break;
          case 'u': {
            if (i + 4 > s.size()) return false;
            char32_t cp = static_cast<char32_t>(std::strtoul(s.substr(i, 4).c_str(), nullptr, 16));
            i += 4;
            if (cp >= 0xD800 && cp < 0xDC00 && i + 6 <= s.size() && s[i] == '\\' && s[i + 1] == 'u') {
              char32_t lo = static_cast<char32_t>(std::strtoul(s.substr(i + 2, 4).c_str(), nullptr, 16));
              i += 6;
              cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
            }
            *out += enc(U32(1, cp));
            break;
          }
          default: return false;
        }
      } else {
        out->push_back(s[i++]);
      }
    }
    if (i >= s.size()) return false;
    ++i;
    return true;
  };
  ws();
  if (i >= s.size() || s[i] != '{') return false;
  ++i;
  bool got_text = false;
  *id = -1;
  for (;;) {
    ws();
    if (i < s.size() && s[i] == '}') break;
    std::string key;
    if (!str(&key)) return false;
    ws();
    if (i >= s.size() || s[i] != ':') return false;
    ++i;
    ws();
    if (i < s.size() && s[i] == '"') {
      std::string v;
      if (!str(&v)) return false;
      if (key == "text") { *text = v; got_text = true; }
    } else {
      size_t j = i;
      while (j < s.size() && s[j] != ',' && s[j] != '}') ++j;
      std::string v = s.substr(i, j - i);
      if (key == "id") *id = std::strtoll(v.c_str(), nullptr, 10);
      i = j;
    }
    ws();
    if (i < s.size() && s[i] == ',') { ++i; continue; }
    if (i < s.size() && s[i] == '}') break;
    return false;
  }
  return got_text;
}

std::string jstr(const std::string& s) {
  std::string o = "\"";
  for (unsigned char c : s) {
    if (c == '"') o += "\\\"";
    else if (c == '\\') o += "\\\\";
    else if (c < 0x20) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", c); o += b; }
    else o.push_back(static_cast<char>(c));
  }
  return o + "\"";
}

bool read_frame(std::string* out) {
  unsigned char h[4];
  if (std::fread(h, 1, 4, stdin) != 4) return false;
  uint32_t n = h[0] | (h[1] << 8) | (h[2] << 16) | (static_cast<uint32_t>(h[3]) << 24);
  if (n > (64u << 20)) return false;
  out->resize(n);
  return n == 0 || std::fread(&(*out)[0], 1, n, stdin) == n;
}
void write_frame(const std::string& s) {
  uint32_t n = static_cast<uint32_t>(s.size());
  unsigned char h[4] = {static_cast<unsigned char>(n), static_cast<unsigned char>(n >> 8),
                        static_cast<unsigned char>(n >> 16), static_cast<unsigned char>(n >> 24)};
  std::fwrite(h, 1, 4, stdout);
  std::fwrite(s.data(), 1, s.size(), stdout);
  std::fflush(stdout);
}

}  // namespace

int main(int argc, char** argv) {
  const char* data = nullptr;
  const char* voice = nullptr;
  bool selftest = false;
  for (int k = 1; k < argc; ++k) {
    if (!std::strcmp(argv[k], "--data") && k + 1 < argc) data = argv[++k];
    else if (!std::strcmp(argv[k], "--voice") && k + 1 < argc) voice = argv[++k];
    else if (!std::strcmp(argv[k], "--keep-flags")) g_remove_flags = false;
    else if (!std::strcmp(argv[k], "--legacy-kitten-tts08")) {
      g_legacy_kitten_tts08 = true;
      g_remove_flags = false;  // phonemizer 3.3 default language-switch policy
    }
    else if (!std::strcmp(argv[k], "--text")) selftest = true;
  }
  if (!data || !voice) {
    std::fprintf(stderr, "usage: multimodal-gpl-g2p --data DIR --voice CODE [--keep-flags] [--legacy-kitten-tts08] [--text  (stdin lines)]\n");
    return 2;
  }
  if (espeak_Initialize(AUDIO_OUTPUT_SYNCHRONOUS, 0, data, 0) <= 0) {
    std::fprintf(stderr, "espeak_Initialize failed (data %s)\n", data);
    return 3;
  }
  // phonemizer EspeakWrapper.set_voice: the first listed voice whose first language equals the code
  const espeak_VOICE** vs = espeak_ListVoices(nullptr);
  const char* ident = nullptr;
  for (int k = 0; vs && vs[k]; ++k)
    if (vs[k]->languages && std::strcmp(vs[k]->languages + 1, voice) == 0) { ident = vs[k]->identifier; break; }
  if (!ident || espeak_SetVoiceByName(ident) != EE_OK) {
    std::fprintf(stderr, "invalid voice code %s\n", voice);
    return 4;
  }
  if (selftest) {  // debugging aid: one text per stdin line -> first line of the result
    char buf[1 << 16];
    while (std::fgets(buf, sizeof buf, stdin)) {
      std::string s(buf);
      while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
      auto lines = phonemize(dec(s));
      std::printf("%s\n", lines.empty() ? "" : enc(lines[0]).c_str());
    }
    return 0;
  }
  if (g_legacy_kitten_tts08) {
    const char* data_path = nullptr;
    const char* version = espeak_Info(&data_path);
    write_frame("{\"ready\": true, \"mode\": \"legacy-kitten-tts08\", \"version\": " +
                jstr(version ? version : "") + "}");
  }
  std::string f;
  while (read_frame(&f)) {
    long long id = -1;
    std::string text;
    if (!parse_req(f, &id, &text)) {
      write_frame("{\"id\": -1, \"lines\": [], \"error\": \"bad request\"}");
      continue;
    }
    auto lines = phonemize(dec(text));
    std::string o = "{\"id\": " + std::to_string(id) + ", \"lines\": [";
    for (size_t k = 0; k < lines.size(); ++k) { if (k) o += ", "; o += jstr(enc(lines[k])); }
    o += "], \"error\": null}";
    write_frame(o);
  }
  return 0;
}
