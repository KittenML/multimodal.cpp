// Instantiates vck_detail::launch_tile<VCK_CONV_K> in its own translation unit (included by vck_conv1d_k<K>.cu).
#include "vck_conv1d_kern.cuh"
#define VCK_CAT2(a, b) a##b
#define VCK_CAT(a, b) VCK_CAT2(a, b)
namespace vck_detail {
int VCK_CAT(launch_tile_k, VCK_CONV_K)(ConvKP& p, const TileDesc& t, int ct, int kver, cudaStream_t s) {
  return launch_tile<VCK_CONV_K>(p, t, ct, kver, s);
}
}  // namespace vck_detail
