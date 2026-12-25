// The renderer behind the conductor (engine/backend.h) on ggml. A call runs to its end inside launch().
#pragma once

#include <memory>
#include <string>

#include "../engine/backend.h"
#include "device.h"

namespace kt2n::gg {

// estimator: see decoder.h. Throws std::runtime_error.
std::unique_ptr<engine::RenderBackend> make_render(std::shared_ptr<const Device> device, const std::string& s3gen_path,
                                                   ggml_type estimator);

}  // namespace kt2n::gg
