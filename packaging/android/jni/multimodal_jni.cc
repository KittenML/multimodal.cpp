// JNI bridge for the Multimodal.cpp Android AAR: com.kittenml.multimodal.{Engine, Model} over the core C ABI (multimodal.h).
// Events never call into Java from the engine's threads: each request has a small native queue filled by the
// per-request callback (publisher thread) and drained by the Java thread that made the call, which also runs the
// Java AudioCallback. A callback returning false cancels the request (mm_cancel) and the call returns after DONE.
#include <jni.h>

#include <condition_variable>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <vector>

#include "multimodal.h"

namespace {

struct Ev {
  int32_t kind = 0, status = 0, is_final = 0;
  std::string data, text, fields;
  int64_t t0 = -1, t1 = -1;
  mm_error err{};
  bool has_err = false;
};

struct Req {
  std::mutex mu;
  std::condition_variable cv;
  std::deque<Ev> q;
};

int32_t on_event(void* user, const mm_event* e) {
  auto* r = static_cast<Req*>(user);
  Ev ev;
  ev.kind = e->kind;
  ev.status = e->status;
  ev.is_final = e->is_final;
  if (e->data && e->data_len) ev.data.assign(reinterpret_cast<const char*>(e->data), e->data_len);
  if (e->text) ev.text = e->text;
  if (e->fields_json) ev.fields = e->fields_json;
  ev.t0 = e->t0_ms;
  ev.t1 = e->t1_ms;
  if (e->error) {
    ev.err = *e->error;
    ev.has_err = true;
  }
  {
    std::lock_guard<std::mutex> lk(r->mu);
    r->q.push_back(std::move(ev));
  }
  r->cv.notify_one();
  return 0;
}

Ev next(Req& r) {
  std::unique_lock<std::mutex> lk(r.mu);
  r.cv.wait(lk, [&] { return !r.q.empty(); });
  Ev e = std::move(r.q.front());
  r.q.pop_front();
  return e;
}

void throw_vc(JNIEnv* env, int32_t status, const mm_error* err, const char* what) {
  jclass cls = env->FindClass("com/kittenml/multimodal/MultimodalException");
  if (!cls) return;
  std::string msg = std::string(what) + ": status " + std::to_string(status);
  if (err && err->code[0]) msg += std::string(" ") + err->code;
  if (err && err->message[0]) msg += std::string(" - ") + err->message;
  env->ThrowNew(cls, msg.c_str());
}

std::string jstr(JNIEnv* env, jstring s) {
  if (!s) return std::string();
  const char* c = env->GetStringUTFChars(s, nullptr);
  std::string out(c ? c : "");
  if (c) env->ReleaseStringUTFChars(s, c);
  return out;
}
std::string bytes(JNIEnv* env, jbyteArray data) {
  if (!data) return {};
  const jsize size = env->GetArrayLength(data);
  std::string out(static_cast<size_t>(size), '\0');
  env->GetByteArrayRegion(data, 0, size, reinterpret_cast<jbyte*>(out.data()));
  return out;
}

mm_engine* E(jlong h) { return reinterpret_cast<mm_engine*>(static_cast<intptr_t>(h)); }

// Runs one TTS request to completion on the calling thread. cb == null: returns all audio; else streams chunks.
jbyteArray run_tts(JNIEnv* env, jlong eng, jlong model, jstring text, jstring voice, jlong seed, jboolean has_seed,
                   jfloat speed, jboolean stream, jobject cb, jstring language = nullptr,
                   jstring control_json = nullptr) {
  mm_engine* e = E(eng);
  const std::string t = jstr(env, text), v = jstr(env, voice);
  const auto lang = jstr(env, language), control = jstr(env, control_json);
  mm_voice_id vid = MM_INVALID_ID;
  mm_error err{};
  if (!v.empty()) {
    int32_t st = mm_voice_lookup(e, uint64_t(model), v.c_str(), &vid, &err);
    if (st != MM_OK) {
      throw_vc(env, st, &err, "mm_voice_lookup");
      return nullptr;
    }
  }
  Req req;
  mm_tts_params p{};
  p.struct_size = sizeof p;
  p.model = uint64_t(model);
  p.text = t.data();
  p.text_len = t.size();
  p.voice = vid;
  p.language = lang.empty() ? nullptr : lang.c_str();
  p.control_json = control.empty() ? nullptr : control.c_str();
  if (has_seed) {
    p.flags |= MM_REQ_SEED;
    p.seed = uint64_t(seed);
  }
  p.speed = speed;
  p.format = MM_FORMAT_PCM;
  p.output = stream ? MM_OUTPUT_STREAM : MM_OUTPUT_COMPLETE;
  p.on_event = &on_event;
  p.on_event_user = &req;
  mm_request_id id = 0;
  int32_t st = mm_tts_submit(e, &p, &id, &err);
  if (st != MM_OK) {
    throw_vc(env, st, &err, "mm_tts_submit");
    return nullptr;
  }
  jmethodID on_audio = nullptr;
  if (cb) on_audio = env->GetMethodID(env->GetObjectClass(cb), "onAudio", "([B)Z");
  std::string all;
  bool cancelled = false;
  while (true) {
    Ev ev = next(req);
    if (ev.kind == MM_EVENT_AUDIO && !ev.data.empty()) {
      if (cb && !cancelled) {
        jbyteArray chunk = env->NewByteArray(jsize(ev.data.size()));
        env->SetByteArrayRegion(chunk, 0, jsize(ev.data.size()), reinterpret_cast<const jbyte*>(ev.data.data()));
        jboolean go = env->CallBooleanMethod(cb, on_audio, chunk);
        env->DeleteLocalRef(chunk);
        if (env->ExceptionCheck() || !go) {
          cancelled = true;
          mm_cancel(e, id, MM_CANCEL_REQUEST);
        }
      } else if (!cb) {
        all += ev.data;
      }
    } else if (ev.kind == MM_EVENT_DONE) {
      mm_release(e, id);
      if (ev.status != MM_OK && !(cancelled && ev.status == MM_ERR_CANCELLED) && !env->ExceptionCheck())
        throw_vc(env, ev.status, ev.has_err ? &ev.err : nullptr, "request failed");
      break;
    }
  }
  if (cb || env->ExceptionCheck()) return nullptr;
  jbyteArray out = env->NewByteArray(jsize(all.size()));
  env->SetByteArrayRegion(out, 0, jsize(all.size()), reinterpret_cast<const jbyte*>(all.data()));
  return out;
}

std::string json_escape(const std::string& s) {
  std::string o;
  for (unsigned char c : s) {
    if (c == '"' || c == '\\') o += '\\', o += char(c);
    else if (c < 0x20) {
      char b[8];
      snprintf(b, sizeof b, "\\u%04x", c);
      o += b;
    } else o += char(c);
  }
  return o;
}

}  // namespace

extern "C" {

JNIEXPORT jstring JNICALL Java_com_kittenml_multimodal_Engine_nativeBuildInfo(JNIEnv* env, jclass) {
  return env->NewStringUTF(mm_build_info());
}

JNIEXPORT jlong JNICALL Java_com_kittenml_multimodal_Engine_nativeCreate(JNIEnv* env, jclass, jint threads,
                                                                      jstring cpuset, jstring lanes_json) {
  const std::string cs = jstr(env, cpuset), lanes = jstr(env, lanes_json);
  mm_engine_config c{};
  c.struct_size = sizeof c;
  c.abi_version = MM_ABI_VERSION;
  c.device_kind = MM_DEVICE_CPU;
  c.threads_host = threads;
  c.cpuset = cs.empty() ? nullptr : cs.c_str();
  c.lanes_json = lanes.empty() ? nullptr : lanes.c_str();
  mm_engine* e = nullptr;
  mm_error err{};
  int32_t st = mm_engine_create(&c, &e, &err);
  if (st != MM_OK) {
    throw_vc(env, st, &err, "mm_engine_create");
    return 0;
  }
  return jlong(reinterpret_cast<intptr_t>(e));
}

JNIEXPORT void JNICALL Java_com_kittenml_multimodal_Engine_nativeDestroy(JNIEnv*, jclass, jlong eng) {
  mm_engine_destroy(E(eng));
}

JNIEXPORT jlong JNICALL Java_com_kittenml_multimodal_Engine_nativeLoadWithMode(JNIEnv* env, jclass, jlong eng, jstring name,
                                                                            jstring pack, jstring mode, jstring options) {
  const std::string n = jstr(env, name), pk = jstr(env, pack), md = jstr(env, mode), op = jstr(env, options);
  mm_model_desc d{};
  d.struct_size = sizeof d;
  d.name = n.c_str();
  d.pack = pk.empty() ? nullptr : pk.c_str();
  d.mode = md.empty() ? nullptr : md.c_str();
  d.options_json = op.empty() ? nullptr : op.c_str();
  mm_model_id id = 0;
  mm_error err{};
  int32_t st = mm_model_load(E(eng), &d, &id, &err);
  if (st != MM_OK) {
    throw_vc(env, st, &err, "mm_model_load");
    return 0;
  }
  return jlong(id);
}

JNIEXPORT jlong JNICALL Java_com_kittenml_multimodal_Engine_nativeLoad(JNIEnv* env, jclass type, jlong eng, jstring name,
                                                                    jstring pack, jstring options) {
  return Java_com_kittenml_multimodal_Engine_nativeLoadWithMode(env, type, eng, name, pack, nullptr, options);
}

JNIEXPORT jstring JNICALL Java_com_kittenml_multimodal_Model_nativeInfo(JNIEnv* env, jclass, jlong eng, jlong model) {
  mm_model_info i{};
  i.struct_size = sizeof i;
  int32_t st = mm_model_info_get(E(eng), uint64_t(model), &i);
  if (st != MM_OK) {
    throw_vc(env, st, nullptr, "mm_model_info_get");
    return nullptr;
  }
  std::string j = std::string("{\"name\":\"") + json_escape(i.name) + "\",\"task\":\"" +
                  (i.task == MM_TASK_ASR ? "asr" : "tts") + "\",\"sample_rate\":" + std::to_string(i.sample_rate) +
                  ",\"caps\":" + std::to_string(i.caps) + ",\"backend\":\"" + json_escape(i.backend) +
                  "\",\"lane\":\"" + json_escape(i.lane) + "\",\"tier\":\"" + (i.precision_tier ? "P" : "X") + "\"}";
  return env->NewStringUTF(j.c_str());
}

JNIEXPORT jbyteArray JNICALL Java_com_kittenml_multimodal_Model_nativeSynthesize(JNIEnv* env, jclass, jlong eng,
                                                                              jlong model, jstring text, jstring voice,
                                                                              jlong seed, jboolean has_seed,
                                                                              jfloat speed) {
  return run_tts(env, eng, model, text, voice, seed, has_seed, speed, JNI_FALSE, nullptr);
}

JNIEXPORT void JNICALL Java_com_kittenml_multimodal_Model_nativeStream(JNIEnv* env, jclass, jlong eng, jlong model,
                                                                    jstring text, jstring voice, jlong seed,
                                                                    jboolean has_seed, jfloat speed, jobject cb) {
  run_tts(env, eng, model, text, voice, seed, has_seed, speed, JNI_TRUE, cb);
}

JNIEXPORT jbyteArray JNICALL Java_com_kittenml_multimodal_Model_nativeSynthesizeWithOptions(
    JNIEnv* env, jclass, jlong eng, jlong model, jstring text, jstring voice, jlong seed, jboolean has_seed,
    jfloat speed, jstring language, jstring control_json) {
  return run_tts(env, eng, model, text, voice, seed, has_seed, speed, JNI_FALSE, nullptr, language, control_json);
}

JNIEXPORT void JNICALL Java_com_kittenml_multimodal_Model_nativeStreamWithOptions(
    JNIEnv* env, jclass, jlong eng, jlong model, jstring text, jstring voice, jlong seed, jboolean has_seed,
    jfloat speed, jstring language, jstring control_json, jobject cb) {
  run_tts(env, eng, model, text, voice, seed, has_seed, speed, JNI_TRUE, cb, language, control_json);
}

JNIEXPORT jbyteArray JNICALL Java_com_kittenml_multimodal_Model_nativeTranscribeWithOptions(
    JNIEnv* env, jclass, jlong eng, jlong model, jfloatArray pcm, jint rate, jstring language, jbyteArray prompt,
    jint timestamps, jbyteArray control_json) {
  mm_engine* e = E(eng);
  if (timestamps == -1) {
    mm_model_info info{};
    info.struct_size = sizeof info;
    const int32_t st = mm_model_info_get(e, uint64_t(model), &info);
    if (st != MM_OK) {
      throw_vc(env, st, nullptr, "mm_model_info_get");
      return nullptr;
    }
    timestamps = (info.caps & MM_CAP_SEGMENT_TIMESTAMPS) ? MM_TIMESTAMPS_SEGMENT : MM_TIMESTAMPS_NONE;
  }
  const jsize n = env->GetArrayLength(pcm);
  std::vector<float> buf(static_cast<size_t>(n));
  env->GetFloatArrayRegion(pcm, 0, n, buf.data());
  const std::string lang = jstr(env, language), initial_prompt = bytes(env, prompt), controls = bytes(env, control_json);
  if (env->ExceptionCheck()) return nullptr;
  Req req;
  mm_asr_params p{};
  p.struct_size = sizeof p;
  p.model = uint64_t(model);
  p.audio = buf.data();
  p.audio_len = buf.size() * sizeof(float);
  p.input = MM_AUDIO_IN_PCM_F32;
  p.sample_rate = rate;
  p.language = lang.empty() ? nullptr : lang.c_str();
  p.prompt = initial_prompt.empty() ? nullptr : initial_prompt.c_str();
  p.timestamps = timestamps;
  p.control_json = controls.empty() ? nullptr : controls.c_str();
  p.on_event = &on_event;
  p.on_event_user = &req;
  mm_request_id id = 0;
  mm_error err{};
  const int32_t st = mm_asr_submit(e, &p, &id, &err);
  if (st != MM_OK) {
    throw_vc(env, st, &err, "mm_asr_submit");
    return nullptr;
  }
  std::string text, segs, fields;
  while (true) {
    Ev ev = next(req);
    if (ev.kind == MM_EVENT_TRANSCRIPT && ev.is_final) {
      if (!text.empty() && !ev.text.empty() && ev.text.front() != ' ' && text.back() != ' ') text += ' ';
      text += ev.text;
      if (!ev.fields.empty()) {
        if (!fields.empty()) fields += ',';
        fields += ev.fields;
      }
      if (timestamps != MM_TIMESTAMPS_NONE) {
        if (!segs.empty()) segs += ',';
        segs += "{\"start\":" + std::to_string(double(ev.t0 < 0 ? 0 : ev.t0) / 1000.0) +
                ",\"end\":" + std::to_string(double(ev.t1 < 0 ? 0 : ev.t1) / 1000.0) + ",\"text\":\"" +
                json_escape(ev.text) + "\"}";
      }
    } else if (ev.kind == MM_EVENT_DONE) {
      mm_release(e, id);
      if (ev.status != MM_OK) {
        throw_vc(env, ev.status, ev.has_err ? &ev.err : nullptr, "transcription failed");
        return nullptr;
      }
      break;
    }
  }
  size_t a = text.find_first_not_of(' ');
  std::string j = "{\"text\":\"" + json_escape(a == std::string::npos ? "" : text.substr(a)) + "\",\"segments\":[" +
                  segs + "]";
  if (!fields.empty()) j += ",\"fields\":[" + fields + "]";
  j += '}';
  jbyteArray result = env->NewByteArray(static_cast<jsize>(j.size()));
  if (result) env->SetByteArrayRegion(result, 0, static_cast<jsize>(j.size()), reinterpret_cast<const jbyte*>(j.data()));
  return result;
}

}  // extern "C"
