// SPDX-License-Identifier: Apache-2.0
// Competitor arm "best generic runtime" (plan SANO-23 on phones): ONNX Runtime (Android AAR / Linux release, CPU EP,
// MLAS) on the KittenML ONNX export of amy in Piper's VITS I/O signature (models/sano/cpu/bench/export_piper_onnx.py,
// sano-cpu: the whole model incl. duration rounding and the length regulator in-graph, fp32), behind the same text
// path as every arm (vendor_arm.h text_path). Session: intra-op threads = the arm's thread count, inter-op 1,
// sequential, all graph optimisations; intra-op spinning on (ORT's default) or off.
#pragma once
#include <onnxruntime_cxx_api.h>

#include "vendor_arm.h"

namespace sano_ort {
inline Ort::Env & env() {
    static Ort::Env e(ORT_LOGGING_LEVEL_WARNING, "sano-phone-ort");
    return e;
}
class OrtArm {
public:
    // spin: session.intra_op.allow_spinning (ORT default 1). Spinning off can win on phones (idle spinners eat the
    // power budget: indic-phone measured 1.41x for ORT 1.31 on the S25), so the harness exposes both.
    OrtArm(const std::string & config, const std::string & onnx, int threads, const std::string & espeak_lib,
           const std::string & espeak_data, bool spin = true) {
        const auto cfg = sano::json::parse(sano_vendor::read_file(config));
        std::unordered_map<std::string, int32_t> idmap;
        for (const auto & [sym, id] : cfg.at("phoneme_id_map").obj) idmap.emplace(sym, int32_t(id.num));
        ls_ = static_cast<float>(cfg.at("duration_length_scale").num);
        fe_ = std::make_unique<sano::Frontend>(espeak_lib, espeak_data, cfg.at("espeak_voice").str, std::move(idmap),
                                               int64_t(cfg.at("duration").at("max_tokens").num));
        Ort::SessionOptions so;
        so.SetIntraOpNumThreads(threads);
        so.SetInterOpNumThreads(1);
        so.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
        so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        so.AddConfigEntry("session.intra_op.allow_spinning", spin ? "1" : "0");
        session_ = Ort::Session(env(), onnx.c_str(), so);
    }
    std::vector<float> synthesize(const std::string & raw) {
        return sano_vendor::text_path(*fe_, raw, [&](const std::vector<int32_t> & ids32) {
            std::vector<int64_t> ids(ids32.begin(), ids32.end());
            int64_t len = int64_t(ids.size());
            float scales[3] = {0.667f, ls_, 0.8f};
            auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
            const int64_t s_in[2] = {1, len}, s_len[1] = {1}, s_sc[1] = {3};
            Ort::Value in[3] = {Ort::Value::CreateTensor<int64_t>(mem, ids.data(), ids.size(), s_in, 2),
                                Ort::Value::CreateTensor<int64_t>(mem, &len, 1, s_len, 1),
                                Ort::Value::CreateTensor<float>(mem, scales, 3, s_sc, 1)};
            const char * in_names[3] = {"input", "input_lengths", "scales"};
            const char * out_names[1] = {"output"};
            auto out = session_.Run(Ort::RunOptions{nullptr}, in_names, in, 3, out_names, 1);
            const size_t n = out[0].GetTensorTypeAndShapeInfo().GetElementCount();
            const float * p = out[0].GetTensorData<float>();
            return std::vector<float>(p, p + n);
        });
    }

private:
    float ls_ = 1.0F;
    std::unique_ptr<sano::Frontend> fe_;
    Ort::Session session_{nullptr};
};
}  // namespace sano_ort
