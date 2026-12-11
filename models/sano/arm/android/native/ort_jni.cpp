// SPDX-License-Identifier: Apache-2.0
// JNI for the ONNX Runtime arm of the sano-phone A/B app harness (ort_arm.h; libonnxruntime.so from the official
// onnxruntime-android AAR). Same shape as audiocpp_jni.cpp: create / generate / close, float PCM out.
#include <jni.h>

#include "ort_arm.h"

namespace {
std::string text(JNIEnv * e, jstring s) {
    const char * p = e->GetStringUTFChars(s, nullptr);
    if (!p) throw std::runtime_error("JNI string");
    std::string x(p);
    e->ReleaseStringUTFChars(s, p);
    return x;
}
}  // namespace

extern "C" JNIEXPORT jlong JNICALL Java_ai_kittenml_multimodal_sanophone_OrtEngine_createNative(
    JNIEnv * e, jclass, jstring root_, jstring libs_, jint threads, jint spin) {
    try {
        if (threads != 1 && threads != 2 && threads != 4) throw std::runtime_error("unregistered thread count");
        const std::string root = text(e, root_), libs = text(e, libs_);
        auto * s = new sano_ort::OrtArm(root + "/amy/config.json", root + "/ort/sano-amy.onnx", threads,
                                        libs + "/libespeak-ng.so", root + "/espeak-ng-data", spin != 0);
        return reinterpret_cast<jlong>(s);
    } catch (const std::exception & x) {
        e->ThrowNew(e->FindClass("java/lang/IllegalStateException"), x.what());
        return 0;
    }
}

extern "C" JNIEXPORT jfloatArray JNICALL Java_ai_kittenml_multimodal_sanophone_OrtEngine_generateNative(
    JNIEnv * e, jclass, jlong handle, jstring input) {
    try {
        auto * s = reinterpret_cast<sano_ort::OrtArm *>(handle);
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

extern "C" JNIEXPORT void JNICALL Java_ai_kittenml_multimodal_sanophone_OrtEngine_closeNative(JNIEnv *, jclass,
                                                                                          jlong handle) {
    delete reinterpret_cast<sano_ort::OrtArm *>(handle);
}
