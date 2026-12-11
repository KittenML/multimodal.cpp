#pragma once

namespace mm {

struct Catalog;
struct CliOptions;

int serve_main(const CliOptions& args, const Catalog& catalog);

}  // namespace mm
