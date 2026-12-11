#include <onnxruntime_c_api.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <sys/resource.h>

const OrtApi* ort;

void check(OrtStatus* status) {
    if (!status) return;
    std::fprintf(stderr, "%s\n", ort->GetErrorMessage(status));
    ort->ReleaseStatus(status);
    std::exit(1);
}

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s INPUT.onnx OUTPUT.onnx\n", argv[0]);
        return 2;
    }
    const auto start = std::chrono::steady_clock::now();
    const OrtApiBase* base = OrtGetApiBase();
    ort = base->GetApi(ORT_API_VERSION);
    if (!ort) {
        std::fprintf(stderr, "runtime %s does not provide API %d\n", base->GetVersionString(), ORT_API_VERSION);
        return 1;
    }
    std::printf("ONNX Runtime %s API %d\n", base->GetVersionString(), ORT_API_VERSION);
    OrtEnv* env = nullptr;
    OrtSessionOptions* options = nullptr;
    OrtSession* session = nullptr;
    check(ort->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "prepare-encoder", &env));
    check(ort->CreateSessionOptions(&options));
    check(ort->SetIntraOpNumThreads(options, 2));
    check(ort->SetSessionGraphOptimizationLevel(options, ORT_ENABLE_ALL));
    check(ort->SetOptimizedModelFilePath(options, argv[2]));
    check(ort->AddSessionConfigEntry(options, "session.optimized_model_external_initializers_file_name", "encoder.weights"));
    check(ort->AddSessionConfigEntry(options, "session.optimized_model_external_initializers_min_size_in_bytes", "256"));
    check(ort->AddSessionConfigEntry(options, "session.save_external_prepacked_constant_initializers", "1"));
    check(ort->CreateSession(env, argv[1], options, &session));
    ort->ReleaseSession(session);
    ort->ReleaseSessionOptions(options);
    ort->ReleaseEnv(env);
    std::printf("prepared encoder in %.3f s\n",
                std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) == 0)
        std::printf("preparation peak RSS %ld KiB\n", usage.ru_maxrss);
}
