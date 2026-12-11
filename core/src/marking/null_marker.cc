// The null marker leaves audio unchanged and adds no metadata.
#include "vc/marking.h"

namespace vc {

namespace {
class NullMarker final : public Marker {
 public:
  const char* name() const override { return "none"; }
  Status mark_pcm(float*, size_t, const MarkContext&) override { return Status::Ok(); }
  std::string metadata_json(const MarkContext&) override { return {}; }
};
}  // namespace

std::unique_ptr<Marker> make_null_marker() { return std::make_unique<NullMarker>(); }

}  // namespace vc
