// SPDX-License-Identifier: Apache-2.0
// JNI for the vendor MIT runtime arm of the sano-phone A/B app harness (vendor_arm.h). Same shape as
// audiocpp_jni.cpp: create / generate / close, float PCM out. Single-threaded (threads must be 1).
#include <jni.h>

#include "vendor_arm.h"

namespace {
std::string text(JNIEnv * e, jstring s) {
    const char * p = e->GetStringUTFChars(s, nullptr);
    if (!p) throw std::runtime_error("JNI string");
    std::string x(p);
    e->ReleaseStringUTFChars(s, p);
    return x;
}
}  // namespace

extern "C" JNIEXPORT jlong JNICALL Java_ai_kittenml_multimodal_sanophone_VendorEngine_createNative(
    JNIEnv * e, jclass, jstring root_, jstring libs_, jint threads) {
    try {
        if (threads != 1) throw std::runtime_error("the vendor runtime is single-threaded (threads must be 1)");
        const std::string root = text(e, root_), libs = text(e, libs_);
        auto * s = new sano_vendor::VendorArm(root + "/amy/config.json", root + "/vendor/front_f32.bin",
                                              root + "/vendor/dec_f32.bin", libs + "/libespeak-ng.so",
                                              root + "/espeak-ng-data");
        return reinterpret_cast<jlong>(s);
    } catch (const std::exception & x) {
        e->ThrowNew(e->FindClass("java/lang/IllegalStateException"), x.what());
        return 0;
    }
}

extern "C" JNIEXPORT jfloatArray JNICALL Java_ai_kittenml_multimodal_sanophone_VendorEngine_generateNative(
    JNIEnv * e, jclass, jlong handle, jstring input) {
    try {
        auto * s = reinterpret_cast<sano_vendor::VendorArm *>(handle);
        if (!s) throw std::runtime_error("no session");
        const std::vector<float> pcm = s->synthesize(text(e, input));
        if (pcm.empty() || pcm.size() > size_t(22050) * 90) throw std::runtime_error("unexpected PCM size");
        jfloatArray out = e->NewFloatArray(static_cast<jsize>(pcm.size()));
        if (!out) throw std::runtime_error("PCM allocation");
        e->SetFloatArrayRegion(out, 0, static_cast<jsize>(pcm.size()), pcm.data());
        return out;
    } catch (const std::exception & x) {
        e->ThrowNew(e->FindClass("java/lang/IllegalStateException"), x.what());
        return nullptr;
    }
}

extern "C" JNIEXPORT void JNICALL Java_ai_kittenml_multimodal_sanophone_VendorEngine_closeNative(JNIEnv *, jclass,
                                                                                             jlong handle) {
    delete reinterpret_cast<sano_vendor::VendorArm *>(handle);
}
