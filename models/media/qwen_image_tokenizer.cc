#include "qwen_image_tokenizer.h"

#include <unicode/normalizer2.h>
#include <unicode/regex.h>
#include <unicode/stringpiece.h>
#include <nlohmann/json.hpp>
#include <gguf.h>

#include <array>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace vc::media {
namespace {

using nlohmann::json;

void check_icu(UErrorCode status, const char* message) {
  if (U_FAILURE(status)) throw std::runtime_error(std::string(message) + ": " + u_errorName(status));
}

icu::UnicodeString unicode(std::string_view text) {
  if (text.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max()))
    throw std::invalid_argument("Qwen Image input exceeds the tokenizer length limit");
  return icu::UnicodeString::fromUTF8(icu::StringPiece(text.data(), static_cast<int32_t>(text.size())));
}

std::string pair_key(std::string_view first, std::string_view second) {
  std::string key(first);
  key.push_back('\0');
  key.append(second);
  return key;
}

}  // namespace

struct QwenImageTokenizer::Vocabulary {
  explicit Vocabulary(const json& config) {
    const auto& model = config.at("model");
    const auto& pre = config.at("pre_tokenizer").at("pretokenizers");
    const auto& split = pre.at(0);
    const auto& bytes = pre.at(1);
    const auto empty_affix = [](const json& value) { return value.is_null() || value == ""; };
    if (model.at("type") != "BPE" || !model.at("dropout").is_null() || !model.at("unk_token").is_null() ||
        model.value("byte_fallback", false) || model.value("ignore_merges", false) ||
        !empty_affix(model.at("continuing_subword_prefix")) || !empty_affix(model.at("end_of_word_suffix")) ||
        config.at("normalizer").at("type") != "NFC" || config.at("pre_tokenizer").at("type") != "Sequence" ||
        pre.size() != 2 || split.at("type") != "Split" || split.at("behavior") != "Isolated" ||
        split.at("invert") != false || bytes.at("type") != "ByteLevel" ||
        bytes.at("add_prefix_space") != false || bytes.at("use_regex") != false)
      throw std::invalid_argument("unsupported Qwen Image tokenizer configuration");

    UErrorCode status = U_ZERO_ERROR;
    normalizer = icu::Normalizer2::getNFCInstance(status);
    check_icu(status, "could not load Unicode normalization");
    pattern.reset(icu::RegexPattern::compile(unicode(split.at("pattern").at("Regex").get<std::string>()), 0, status));
    check_icu(status, "could not compile Qwen Image token splitter");

    for (unsigned byte = 0, replacement = 256; byte < symbols.size(); ++byte) {
      const bool preserved = (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || byte >= 174;
      icu::UnicodeString(static_cast<UChar32>(preserved ? byte : replacement++)).toUTF8String(symbols[byte]);
    }
    for (const auto& [token, id] : model.at("vocab").items()) ids.emplace(token, id.get<int32_t>());
    int rank = 0;
    for (const auto& pair : model.at("merges")) {
      std::string key;
      if (pair.is_array() && pair.size() == 2) {
        key = pair_key(pair.at(0).get<std::string>(), pair.at(1).get<std::string>());
      } else if (pair.is_string()) {
        const auto& merged = pair.get_ref<const std::string&>();
        const auto separator = merged.find(' ');
        if (separator == 0 || separator == std::string::npos || separator + 1 == merged.size() ||
            merged.find(' ', separator + 1) != std::string::npos)
          throw std::invalid_argument("invalid Qwen Image BPE merge");
        key = pair_key(std::string_view(merged).substr(0, separator), std::string_view(merged).substr(separator + 1));
      } else {
        throw std::invalid_argument("invalid Qwen Image BPE merge");
      }
      ranks.emplace(std::move(key), rank++);
    }
    for (const auto& token : config.at("added_tokens")) {
      if (token.at("normalized") != false || token.at("single_word") != false ||
          token.at("lstrip") != false || token.at("rstrip") != false)
        throw std::invalid_argument("unsupported Qwen Image added token options");
      auto content = token.at("content").get<std::string>();
      if (content.empty()) throw std::invalid_argument("empty Qwen Image added token");
      added.emplace_back(std::move(content), token.at("id").get<int32_t>());
    }
  }

  void append_word(std::string_view word, std::vector<int32_t>& result) const {
    std::vector<std::string> tokens;
    tokens.reserve(word.size());
    for (unsigned char byte : word) tokens.push_back(symbols[byte]);
    while (tokens.size() > 1) {
      int best = std::numeric_limits<int>::max();
      size_t selected = 0;
      for (size_t index = 0; index + 1 < tokens.size(); ++index) {
        const auto found = ranks.find(pair_key(tokens[index], tokens[index + 1]));
        if (found != ranks.end() && found->second < best) {
          selected = index;
          best = found->second;
        }
      }
      if (best == std::numeric_limits<int>::max()) break;
      const auto left = tokens[selected];
      const auto right = tokens[selected + 1];
      std::vector<std::string> merged;
      merged.reserve(tokens.size());
      for (size_t index = 0; index < tokens.size(); ++index) {
        if (tokens[index] == left && index + 1 < tokens.size() && tokens[index + 1] == right) {
          merged.push_back(left + right);
          ++index;
        } else {
          merged.push_back(std::move(tokens[index]));
        }
      }
      tokens = std::move(merged);
    }
    for (const auto& token : tokens) result.push_back(ids.at(token));
  }

  void append_text(std::string_view text, std::vector<int32_t>& result) const {
    if (text.empty()) return;
    UErrorCode status = U_ZERO_ERROR;
    icu::UnicodeString normalized;
    normalizer->normalize(unicode(text), normalized, status);
    check_icu(status, "could not normalize Qwen Image text");
    std::unique_ptr<icu::RegexMatcher> matcher(pattern->matcher(normalized, status));
    check_icu(status, "could not split Qwen Image text");
    int32_t offset = 0;
    while (matcher->find(status)) {
      const auto start = matcher->start(status);
      const auto end = matcher->end(status);
      if (start > offset) append_span(normalized, offset, start, result);
      append_span(normalized, start, end, result);
      offset = end;
    }
    check_icu(status, "could not tokenize Qwen Image text");
    if (offset < normalized.length()) append_span(normalized, offset, normalized.length(), result);
  }

  void append_span(const icu::UnicodeString& source, int32_t start, int32_t end, std::vector<int32_t>& result) const {
    std::string utf8;
    source.tempSubStringBetween(start, end).toUTF8String(utf8);
    append_word(utf8, result);
  }

  void append(std::string_view text, std::vector<int32_t>& result) const {
    while (!text.empty()) {
      const std::pair<std::string, int32_t>* next = nullptr;
      auto boundary = text.size();
      for (const auto& token : added) {
        const auto position = text.find(token.first);
        if (position < boundary || (position == boundary && next && token.first.size() > next->first.size())) {
          boundary = position;
          next = &token;
        }
      }
      append_text(text.substr(0, boundary), result);
      if (!next) break;
      result.push_back(next->second);
      text.remove_prefix(boundary + next->first.size());
    }
  }

  const icu::Normalizer2* normalizer = nullptr;
  std::unique_ptr<icu::RegexPattern> pattern;
  std::array<std::string, 256> symbols;
  std::unordered_map<std::string, int32_t> ids;
  std::vector<std::string> tokens;               // id -> token, built on first decode
  std::unordered_map<std::string, char> bytes;   // byte-level symbol -> byte
  std::unordered_map<std::string, int> ranks;
  std::vector<std::pair<std::string, int32_t>> added;
};

QwenImageTokenizer::QwenImageTokenizer(const std::filesystem::path& tokenizer_path) {
  if (tokenizer_path.extension() == ".gguf") {  // tokenizer.json text stored in the GGUF pack
    const auto filename = tokenizer_path.u8string();
    std::unique_ptr<gguf_context, decltype(&gguf_free)> index(
        gguf_init_from_file(reinterpret_cast<const char*>(filename.c_str()), {true, nullptr}), &gguf_free);
    const auto key = index ? gguf_find_key(index.get(), "tokenizer.huggingface.json") : -1;
    if (key < 0 || gguf_get_kv_type(index.get(), key) != GGUF_TYPE_STRING)
      throw std::runtime_error("the GGUF pack has no tokenizer.huggingface.json");
    vocabulary_ = std::make_unique<Vocabulary>(json::parse(gguf_get_val_str(index.get(), key)));
    return;
  }
  std::ifstream input(tokenizer_path);
  if (!input) throw std::runtime_error("could not open the Qwen Image tokenizer");
  const auto config = json::parse(input);
  vocabulary_ = std::make_unique<Vocabulary>(config);
}

QwenImageTokenizer::~QwenImageTokenizer() = default;

std::string QwenImageTokenizer::decode(std::span<const int32_t> ids) const {
  auto& vocabulary = *vocabulary_;
  if (vocabulary.tokens.empty()) {
    for (const auto& [token, id] : vocabulary.ids) {
      if (id < 0) continue;
      if (size_t(id) >= vocabulary.tokens.size()) vocabulary.tokens.resize(size_t(id) + 1);
      vocabulary.tokens[size_t(id)] = token;
    }
    for (unsigned byte = 0; byte < vocabulary.symbols.size(); ++byte) vocabulary.bytes.emplace(vocabulary.symbols[byte], char(byte));
  }
  std::string text;
  for (const auto id : ids) {
    if (id < 0 || size_t(id) >= vocabulary.tokens.size()) continue;  // added/special tokens are not in the BPE vocab
    const auto& token = vocabulary.tokens[size_t(id)];
    for (size_t offset = 0; offset < token.size();) {
      size_t length = 1;
      const auto lead = static_cast<unsigned char>(token[offset]);
      if (lead >= 0xF0) length = 4; else if (lead >= 0xE0) length = 3; else if (lead >= 0xC0) length = 2;
      const auto found = vocabulary.bytes.find(token.substr(offset, length));
      if (found == vocabulary.bytes.end()) throw std::runtime_error("invalid byte-level token in decode");
      text.push_back(found->second);
      offset += length;
    }
  }
  return text;
}

std::vector<int32_t> QwenImageTokenizer::tokenize(std::string_view text) const {
  std::vector<int32_t> ids;
  vocabulary_->append(text, ids);
  return ids;
}

QwenImageTokens QwenImageTokenizer::text_to_image(std::string_view prompt, std::span<const size_t> reference_slots) const {
  constexpr std::string_view system = "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n";
  std::vector<int32_t> ids;
  vocabulary_->append(system, ids);
  const auto system_tokens = ids.size();
  std::string request = "<|im_start|>user\n";
  for (size_t index = 0; index < reference_slots.size(); ++index) {
    if (index != 0) request.push_back(' ');
    request.append("<image" + std::to_string(index + 1) + "><|vision_start|><|image_pad|><|vision_end|>");
  }
  request.append(prompt);
  request.append("<|im_end|>\n<|im_start|>assistant\n");
  if (reference_slots.empty()) {
    vocabulary_->append(request, ids);
    return {std::move(ids), system_tokens, {}};
  }
  auto request_ids = tokenize(request);
  std::vector<size_t> offsets;
  for (const auto id : request_ids) {
    if (id == 151655 && offsets.size() < reference_slots.size()) {
      offsets.push_back(ids.size());
      ids.insert(ids.end(), reference_slots[offsets.size() - 1], id);
    } else {
      ids.push_back(id);
    }
  }
  if (offsets.size() != reference_slots.size()) throw std::runtime_error("missing Qwen Image reference slots");
  return {std::move(ids), system_tokens, std::move(offsets)};
}

}  // namespace vc::media
