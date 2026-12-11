// ort_dec_bench.cpp - competitor arm of the Mithi decoder-stage bench: ONNX Runtime (official Android AAR build,
// CPU EP with MLAS, optionally the XNNPACK EP) running tools/export_onnx_decoder.py's ONNX graph.
// Timed span, warmup, inputs and checks come from bench_common.hpp, shared with the Multimodal.cpp arm.
//
// usage: ort_dec_bench --model mithi_decoder_stage.onnx --fixtures DIR [--threads N] [--cpus 6,7] [--ep cpu|xnnpack]
//                      [--spin 1|0] [--opt all|extended|basic] [--reps R] [--out DIR]
#include <onnxruntime_cxx_api.h>

#include <array>

#include "bench_common.hpp"

int main(int argc, char** argv) {
    try {
        const std::string cpus = mb::pin_process(mb::arg(argc, argv, "--cpus"));
        const int threads = std::atoi(mb::arg(argc, argv, "--threads", "2").c_str());
        const std::string ep = mb::arg(argc, argv, "--ep", "cpu");
        const std::string spin = mb::arg(argc, argv, "--spin", "1");
        const std::string opt = mb::arg(argc, argv, "--opt", "all");
        Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "mithi");
        Ort::SessionOptions so;
        so.SetGraphOptimizationLevel(opt == "basic" ? GraphOptimizationLevel::ORT_ENABLE_BASIC
                                     : opt == "extended" ? GraphOptimizationLevel::ORT_ENABLE_EXTENDED
                                                         : GraphOptimizationLevel::ORT_ENABLE_ALL);
        so.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
        so.SetInterOpNumThreads(1);
        so.AddConfigEntry("session.intra_op.allow_spinning", spin.c_str());
        if (ep == "xnnpack") {
            // XNNPACK EP owns its own pool; the ORT intra-op pool is set to 1 as ORT's documentation recommends.
            so.SetIntraOpNumThreads(1);
            std::unordered_map<std::string, std::string> o{{"intra_op_num_threads", std::to_string(threads)}};
            so.AppendExecutionProvider("XNNPACK", o);
        } else {
            so.SetIntraOpNumThreads(threads);
        }
        const double t0 = mb::now_s();
        const std::string model_path = mb::arg(argc, argv, "--model");
        Ort::Session sess(env, model_path.c_str(), so);
        const double t_load = mb::now_s() - t0;
        Ort::MemoryInfo mi = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        const char* in_names[] = {"asr", "f0", "n", "style", "har"};
        const char* out_names[] = {"audio"};
        char cfg[512];
        std::snprintf(cfg, sizeof cfg,
                      "\"engine\":\"onnxruntime-%s\",\"ep\":\"%s\",\"threads\":%d,\"cpus\":\"%s\",\"spin\":%s,\"opt\":\"%s\",\"load_s\":%.3f",
                      Ort::GetVersionString().c_str(), ep.c_str(), threads, cpus.c_str(), spin.c_str(), opt.c_str(), t_load);
        auto prep = [](const mb::Fx& f, mb::Inputs& x) {   // ONNX layout is channels-first (untimed, like the loads)
            x.asr_cf.resize((size_t)512 * f.T);
            x.har_cf.resize((size_t)22 * f.F);
            for (int t = 0; t < f.T; ++t)
                for (int c = 0; c < 512; ++c) x.asr_cf[(size_t)c * f.T + t] = x.asr[(size_t)t * 512 + c];
            for (int t = 0; t < f.F; ++t)
                for (int c = 0; c < 22; ++c) x.har_cf[(size_t)c * f.F + t] = x.har[(size_t)t * 22 + c];
        };
        return mb::run_bench("ort", argc, argv, cfg, prep, [&](const mb::Fx& f, const mb::Inputs& x, std::vector<float>& out) {
            std::array<int64_t, 3> s_asr{1, 512, f.T}, s_har{1, 22, f.F};
            std::array<int64_t, 2> s_f0{1, 2 * f.T}, s_sty{1, 128};
            std::vector<Ort::Value> in;
            in.push_back(Ort::Value::CreateTensor<float>(mi, const_cast<float*>(x.asr_cf.data()), x.asr_cf.size(), s_asr.data(), 3));
            in.push_back(Ort::Value::CreateTensor<float>(mi, const_cast<float*>(x.f0.data()), x.f0.size(), s_f0.data(), 2));
            in.push_back(Ort::Value::CreateTensor<float>(mi, const_cast<float*>(x.n.data()), x.n.size(), s_f0.data(), 2));
            in.push_back(Ort::Value::CreateTensor<float>(mi, const_cast<float*>(x.style.data()), x.style.size(), s_sty.data(), 2));
            in.push_back(Ort::Value::CreateTensor<float>(mi, const_cast<float*>(x.har_cf.data()), x.har_cf.size(), s_har.data(), 3));
            auto o = sess.Run(Ort::RunOptions{nullptr}, in_names, in.data(), 5, out_names, 1);
            const float* p = o[0].GetTensorData<float>();
            const size_t n = o[0].GetTensorTypeAndShapeInfo().GetElementCount();
            out.assign(p, p + n);
        });
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ort_dec_bench: %s\n", e.what());
        std::printf("{\"arm\":\"ort\",\"event\":\"error\",\"what\":\"%s\"}\n", e.what());
        return 1;
    }
}
