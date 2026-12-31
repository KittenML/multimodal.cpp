#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>

namespace mm {

struct Catalog;
struct CliOptions;
struct Device;
struct Model;

enum class Playground { off, foreground, background };
int serve_main(CliOptions args, const Catalog& catalog, Playground playground);
bool desktop_session();
void start_playground() noexcept;
bool open_playground(int port) noexcept;
// `multimodal ps` and `multimodal stop`: ask the router listening at --host and --port.
int router_command(const CliOptions& args);
// The port of a `multimodal serve` on this computer that would give this `run`, of precision `tag` on `device`, the
// result that the command itself would. None without a server, or when `why` says why the one here would not.
std::optional<int> local_server(const CliOptions& options, const std::filesystem::path& home, const Model& model,
                                std::string_view tag, const Device& device, std::string& why);

}  // namespace mm
