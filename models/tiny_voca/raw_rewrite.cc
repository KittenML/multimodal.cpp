#include "raw_rewrite.h"

#include "abbreviation_rewrite.h"
#include "address_rewrite.h"
#include "calendar_rewrite.h"
#include "clock_rewrite.h"
#include "code_rewrite.h"
#include "comparison_rewrite.h"
#include "currency_rewrite.h"
#include "fraction_rewrite.h"
#include "measurement_rewrite.h"
#include "number_rewrite.h"
#include "symbol_cleanup.h"
#include "telephone_version_rewrite.h"
#include "../mithi/phone/frontend/regex32.h"

#include <algorithm>
#include <stdexcept>

namespace mm_tiny_voca {
namespace {

template<class Row>
void read_rows(std::string_view text, Row read) {
  static const auto columns = [] {
    std::string error;
    auto result = std::make_unique<mfe::Regex32>(R"(\t+| {2,})", &error);
    if (!result->ok()) throw std::invalid_argument("invalid Dizione raw table pattern: " + error);
    return result;
  }();
  for (const auto& raw : mfe::split_sep(mfe::from_utf8(text), U"\n")) {
    const auto line = mfe::strip(raw);
    if (line.empty() || line.starts_with(U'#')) continue;
    size_t start = 0;
    std::vector<std::string> fields;
    for (const auto& match : columns->finditer(line)) {
      fields.push_back(mfe::to_utf8(mfe::strip(line.substr(start, match.s - start))));
      start = match.e;
    }
    fields.push_back(mfe::to_utf8(mfe::strip(line.substr(start))));
    read(fields);
  }
}

}  // namespace

struct RawRewrite::Data {
  AddressEndings endings;
  Abbreviations abbreviations;
  ChatWords chat;
  MeasurementRewrite measurements;
  ClockRewrite clocks;
  CalendarRewrite calendar;
  CodeRewrite codes;

  explicit Data(const RawRewriteTables& tables)
      : measurements(tables.units), clocks(measurements.unit_names()), codes(measurements.unit_names()) {
    read_rows(tables.endings, [&](const auto& row) {
      endings.insert_or_assign(row[0], row.size() > 1 ? row[1] : "");
    });
    read_rows(tables.abbreviations, [&](const auto& row) {
      if (row.size() < 3) throw std::invalid_argument("invalid Dizione abbreviation row");
      abbreviations.insert_or_assign(row[0], Abbreviation{row[1], row[2]});
    });
    read_rows(tables.chat, [&](const auto& row) {
      if (row.size() > 3 || (row.size() == 3 && row[2] != "alone")) throw std::invalid_argument("invalid Dizione chat row");
      chat.insert_or_assign(row[0], ChatWord{row.size() > 1 ? row[1] : "-", row.size() > 2});
    });
  }
};

RawRewrite::RawRewrite(const RawRewriteTables& tables) : data_(std::make_unique<Data>(tables)) {}
RawRewrite::~RawRewrite() = default;

const ChatWords& RawRewrite::chat_words() const { return data_->chat; }

InlineRewrite RawRewrite::rewrite(std::string_view text, const IsWrittenWord& known) const {
  auto result = rewrite_text_surface(text);
  auto written = rewrite_addresses(mfe::from_utf8(result.text), data_->endings, known);
  written = rewrite_symbol_cleanup(written);
  if (written.find_first_of(U"<>≥≤≠") != mfe::U32::npos || written.find(U"!=") != mfe::U32::npos) {
    written = mark_comparison_copulas(written);
  }
  if (std::any_of(written.begin(), written.end(), mfe::isdecimal)) {
    written = mfe::from_utf8(rewrite_currency_phrases(mfe::to_utf8(written)));
    written = data_->clocks.rewrite(written);
    auto dated = data_->calendar.rewrite(written);
    written = rewrite_telephone_versions(dated.text);
    written = data_->codes.rewrite(written, known);
    written = data_->measurements.rewrite(written, data_->chat);
    written = rewrite_fraction_and_range(written, dated.context);
  }
  written = rewrite_early_signs(written);
  written = rewrite_abbreviations(written, data_->abbreviations, known);
  if (std::any_of(written.begin(), written.end(), mfe::isdecimal)) {
    written = mfe::from_utf8(rewrite_remaining_numbers(mfe::to_utf8(written), known));
  }
  result.text = mfe::to_utf8(rewrite_final_signs(written));
  return result;
}

}  // namespace mm_tiny_voca
