// SPDX-License-Identifier: GPL-3.0-only (Multimodal.cpp GPL build; Sano bench tooling, not the serving path)
#include "arms.h"

#include <stdexcept>

namespace sano::arms {

#ifdef SANO_ARM_ORT
SynthFn make_ort_arm(const ArmOptions & o, std::string * describe);
#endif
#ifdef SANO_ARM_TRT
SynthFn make_trt_arm(const ArmOptions & o, std::string * describe);
#endif
#ifdef SANO_ARM_VENDOR
SynthFn make_vendor_arm(const ArmOptions & o, std::string * describe);
#endif

SynthFn make_arm(const ArmOptions & o, std::string * describe) {
#ifdef SANO_ARM_ORT
    if (o.kind == "ort") return make_ort_arm(o, describe);
#endif
#ifdef SANO_ARM_TRT
    if (o.kind == "trt") return make_trt_arm(o, describe);
#endif
#ifdef SANO_ARM_VENDOR
    if (o.kind == "vendor") return make_vendor_arm(o, describe);
#endif
    throw std::runtime_error("arm '" + o.kind + "' is not compiled in (SANO_ARMS_ORT_DIR / SANO_ARMS_TRT / SANO_ARMS_VENDOR_DIR)");
}

}  // namespace sano::arms
