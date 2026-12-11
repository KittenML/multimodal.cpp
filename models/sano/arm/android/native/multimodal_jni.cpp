// SPDX-License-Identifier: Apache-2.0
// Multimodal.cpp Sano arm for the sano-phone app harness. Mirrors audiocpp_jni.cpp: create / generate / close,
// raw text in, float PCM (22050 Hz mono) out; eSpeak-ng is loaded from the app's native library dir and
// reads the same espeak-ng-data as the audio.cpp arm.
#include <jni.h>

#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>

#include "../../phone_engine.h"

namespace {
std::string text(JNIEnv * e, jstring s) {
    const char * p = e->GetStringUTFChars(s, nullptr);
    if (!p) throw std::runtime_error("JNI string");
    std::string x(p);
    e->ReleaseStringUTFChars(s, p);
    return x;
}
void error(JNIEnv * e, const std::exception & x) {
    e->ThrowNew(e->FindClass("java/lang/IllegalStateException"), x.what());
}
struct Session {
    std::unique_ptr<sano::PhoneEngine> eng;
    double g2p_ms = 0, synth_ms = 0, first_ms = -1;
};
}  // namespace

extern "C" JNIEXPORT jlong JNICALL Java_ai_kittenml_multimodal_sanophone_MultimodalEngine_createNative(
    JNIEnv * e, jclass, jstring root_, jstring libs_, jint threads, jstring pin_, jint fuse, jstring units_, jint spin_us) {
    try {
        if (threads != 1 && threads != 2 && threads != 4) throw std::runtime_error("unregistered thread count");
        const std::string root = text(e, root_), libs = text(e, libs_), pin = text(e, pin_);
        sano::PhoneOptions o;
        o.model = root + "/amy/amy-f32.gguf";
        o.config = root + "/amy/config.json";
        o.espeak_lib = libs + "/libespeak-ng.so";
        o.espeak_data = root + "/espeak-ng-data";
        o.threads = threads;
        o.fuse_banks = fuse;
        o.spin_us = spin_us;
        std::stringstream ss(pin);
        std::string tok;
        while (std::getline(ss, tok, ',')) if (!tok.empty()) o.pin.push_back(std::stoi(tok));
        // units: "" = tiled stages; "16,32,64" = exact unit path with these unit sizes; a leading "s:" also runs
        // the frame-rate prefix as one task
        std::string units = text(e, units_);
        if (units.rfind("s:", 0) == 0) { o.prefix_single = true; units = units.substr(2); }
        if (!units.empty()) {
            o.units = true;
            o.unit_frames.clear();
            std::stringstream us(units);
            while (std::getline(us, tok, ',')) if (!tok.empty()) o.unit_frames.push_back(std::stoi(tok));
        }
        auto s = std::make_unique<Session>();
        s->eng = std::make_unique<sano::PhoneEngine>(o);
        return reinterpret_cast<jlong>(s.release());
    } catch (const std::exception & x) {
        error(e, x);
        return 0;
    }
}

extern "C" JNIEXPORT jfloatArray JNICALL Java_ai_kittenml_multimodal_sanophone_MultimodalEngine_generateNative(
    JNIEnv * e, jclass, jlong handle, jstring input) {
    try {
        auto * s = reinterpret_cast<Session *>(handle);
        if (!s) throw std::runtime_error("no session");
        const std::string raw = text(e, input);
        sano::PhoneResult r = s->eng->synthesize(raw, 1.0);
        if (r.pcm.empty() || r.pcm.size() > size_t(22050) * 90) throw std::runtime_error("unexpected PCM format/size");
        s->g2p_ms = r.g2p_ms;
        s->synth_ms = r.synth_ms;
        s->first_ms = r.first_ms;
        jfloatArray out = e->NewFloatArray(static_cast<jsize>(r.pcm.size()));
        if (!out) throw std::runtime_error("PCM allocation");
        e->SetFloatArrayRegion(out, 0, static_cast<jsize>(r.pcm.size()), r.pcm.data());
        return out;
    } catch (const std::exception & x) {
        error(e, x);
        return nullptr;
    }
}

extern "C" JNIEXPORT jdoubleArray JNICALL Java_ai_kittenml_multimodal_sanophone_MultimodalEngine_lastTimingsNative(
    JNIEnv * e, jclass, jlong handle) {
    auto * s = reinterpret_cast<Session *>(handle);
    jdoubleArray out = e->NewDoubleArray(3);
    if (out && s) {
        const double v[3] = {s->g2p_ms, s->synth_ms, s->first_ms};
        e->SetDoubleArrayRegion(out, 0, 3, v);
    }
    return out;
}

extern "C" JNIEXPORT void JNICALL Java_ai_kittenml_multimodal_sanophone_MultimodalEngine_closeNative(JNIEnv *, jclass,
                                                                                               jlong handle) {
    delete reinterpret_cast<Session *>(handle);
}
