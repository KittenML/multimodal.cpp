#pragma once

namespace mm {

struct Catalog;
struct CliOptions;

int serve_main(const CliOptions& args, const Catalog& catalog);
// `multimodal ps` and `multimodal stop`: ask the router listening at --host and --port.
int router_command(const CliOptions& args);

}  // namespace mm
