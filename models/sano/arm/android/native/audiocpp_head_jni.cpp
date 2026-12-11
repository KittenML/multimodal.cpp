// audio.cpp upstream HEAD arm (fairness row) for the sano-phone app harness: audiocpp_jni.cpp with the JNI class
// renamed (AudioCppHeadEngine); same C API calls and options. Original header follows.
// audio.cpp bar arm for the sano-phone app harness. Copied from the Phase-1 bar APK's jni.cpp
// JNI entry points for the audio.cpp comparison target.
// with two changes only: the Java class path, and the thread check accepts 1, 2 and 4 (Phase 1: 2 only).
// Same audio.cpp C API calls, options (speed 1, seed 0, language en, offline session, cpu backend).
#include <jni.h>
#include "audiocpp.h"
#include <stdexcept>
#include <string>
#include <memory>
namespace {
void check(audiocpp_status s) { if(s!=AUDIOCPP_OK)throw std::runtime_error(audiocpp_last_error()); }
std::string text(JNIEnv *e,jstring s) { const char *p=e->GetStringUTFChars(s,nullptr);if(!p)throw std::runtime_error("JNI string");std::string x(p);e->ReleaseStringUTFChars(s,p);return x; }
struct Session {
    audiocpp_registry *registry=nullptr; audiocpp_model *model=nullptr; audiocpp_session *session=nullptr;
    ~Session(){audiocpp_session_free(session);audiocpp_model_free(model);audiocpp_registry_free(registry);}
};
void error(JNIEnv *e,const std::exception &x){e->ThrowNew(e->FindClass("java/lang/IllegalStateException"),x.what());}
}
extern "C" JNIEXPORT jlong JNICALL Java_ai_kittenml_multimodal_sanophone_AudioCppHeadEngine_createNative(JNIEnv *e,jclass,jstring root_,jstring libs_,jint threads) {
    try{
        if(threads!=1&&threads!=2&&threads!=4)throw std::runtime_error("unregistered thread count");
        auto root=text(e,root_),libs=text(e,libs_);auto s=std::make_unique<Session>();
        check(audiocpp_registry_create(nullptr,&s->registry));
        auto spec=root+"/sanotts.json";audiocpp_model_config cfg{"sanotts",nullptr,nullptr,spec.c_str()};
        check(audiocpp_model_load(s->registry,(root+"/amy").c_str(),&cfg,nullptr,&s->model));
        audiocpp_options *options=audiocpp_options_create();if(!options)throw std::runtime_error("options allocation");
        try{
            check(audiocpp_options_set(options,"sanotts.espeak_library_path",(libs+"/libespeak-ng.so").c_str()));
            check(audiocpp_options_set(options,"sanotts.espeak_data_path",(root+"/espeak-ng-data").c_str()));
            audiocpp_backend_config backend{"cpu",0,threads};
            check(audiocpp_session_create(s->model,"tts","offline",&backend,options,&s->session));
        }catch(...){audiocpp_options_free(options);throw;}audiocpp_options_free(options);
        return reinterpret_cast<jlong>(s.release());
    }catch(const std::exception &x){error(e,x);return 0;}
}
extern "C" JNIEXPORT jfloatArray JNICALL Java_ai_kittenml_multimodal_sanophone_AudioCppHeadEngine_generateNative(JNIEnv *e,jclass,jlong handle,jstring input) {
    audiocpp_request *req=nullptr;audiocpp_result *result=nullptr;
    try{
        auto *s=reinterpret_cast<Session*>(handle);if(!s)throw std::runtime_error("no session");
        req=audiocpp_request_create();if(!req)throw std::runtime_error("request allocation");auto raw=text(e,input);
        check(audiocpp_request_set_text(req,raw.c_str(),"en"));check(audiocpp_request_set_option(req,"speed","1"));check(audiocpp_request_set_option(req,"seed","0"));
        check(audiocpp_session_run(s->session,req,&result));const float *samples=nullptr;size_t frames=0;int rate=0,channels=0;
        check(audiocpp_result_audio(result,&samples,&frames,&rate,&channels));
        if(rate!=22050||channels!=1||frames==0||frames>22050*90)throw std::runtime_error("unexpected PCM format/size");
        jfloatArray out=e->NewFloatArray(static_cast<jsize>(frames));if(!out)throw std::runtime_error("PCM allocation");e->SetFloatArrayRegion(out,0,frames,samples);
        audiocpp_result_free(result);audiocpp_request_free(req);return out;
    }catch(const std::exception &x){audiocpp_result_free(result);audiocpp_request_free(req);error(e,x);return nullptr;}
}
extern "C" JNIEXPORT void JNICALL Java_ai_kittenml_multimodal_sanophone_AudioCppHeadEngine_closeNative(JNIEnv*,jclass,jlong handle){delete reinterpret_cast<Session*>(handle);}
