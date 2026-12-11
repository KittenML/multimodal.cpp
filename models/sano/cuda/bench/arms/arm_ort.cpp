// SPDX-License-Identifier: GPL-3.0-only (Multimodal.cpp GPL build; Sano bench tooling, not the serving path)
// SANO-23 arm: ONNX Runtime CUDA execution provider, fp32 with TF32 off.
#include "arms.h"

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <mutex>
#include <stdexcept>
#include <string>

namespace sano::arms {

namespace {

struct Ort2 {
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "sano-arm"};
    std::unique_ptr<Ort::Session> dur, ac;
    Ort::MemoryInfo cpu = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    ArmOptions o;

    Ort::SessionOptions options() {
        Ort::SessionOptions so;
        so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        so.SetIntraOpNumThreads(1);
        so.SetInterOpNumThreads(1);
        const OrtApi & api = Ort::GetApi();
        OrtCUDAProviderOptionsV2 * cuda = nullptr;
        Ort::ThrowOnError(api.CreateCUDAProviderOptions(&cuda));
        const std::string dev = std::to_string(o.device);
        const char * keys[] = {"device_id", "use_tf32", "cudnn_conv_algo_search", "cudnn_conv1d_pad_to_nc1d",
                               "do_copy_in_default_stream", "cudnn_conv_use_max_workspace", "arena_extend_strategy"};
        const char * vals[] = {dev.c_str(), "0", o.ort_algo.c_str(), o.ort_pad_nc1d ? "1" : "0", "1", "1",
                               "kSameAsRequested"};
        Ort::ThrowOnError(api.UpdateCUDAProviderOptions(cuda, keys, vals, 7));
        so.AppendExecutionProvider_CUDA_V2(*cuda);
        api.ReleaseCUDAProviderOptions(cuda);
        return so;
    }

    template <class T>
    Ort::Value tensor(std::vector<T> & v, std::vector<int64_t> shape) {
        return Ort::Value::CreateTensor<T>(cpu, v.data(), v.size(), shape.data(), shape.size());
    }

    std::vector<Result> run(const std::vector<const std::vector<int32_t> *> & batch) {
        const int R = static_cast<int>(batch.size());
        std::vector<Result> res(R);
        if (R == 0) return res;
        // duration graph over the whole batch
        DurInputs d = duration_inputs(batch, o, o.pad_rows_pow2 ? pow2_at_least(R) : R);
        {
            const char * in[] = {"ids", "feats", "mask"};
            const char * out[] = {"log_dur"};
            Ort::Value v[] = {tensor(d.ids, {d.B, d.N}), tensor(d.feats, {d.B, 3, d.N}), tensor(d.mask, {d.B, 1, d.N})};
            auto y = dur->Run(Ort::RunOptions{nullptr}, in, v, 3, out, 1);
            const float * ld = y[0].GetTensorData<float>();
            for (int r = 0; r < R; ++r) {
                res[r].durations = round_durations(ld + static_cast<size_t>(r) * d.N, static_cast<int64_t>(batch[r]->size()), o);
                for (auto f : res[r].durations) res[r].frames += f;
            }
        }
        // acoustic graph in row groups of <= max_rows (long rows alone)
        std::vector<int> order(R);
        for (int r = 0; r < R; ++r) order[r] = r;
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return res[a].frames < res[b].frames; });
        size_t i = 0;
        while (i < order.size()) {
            std::vector<int> g;
            const bool long_row = res[order[i]].frames > o.max_frames_p0;
            while (i < order.size() && static_cast<int>(g.size()) < (long_row ? 1 : o.max_rows) &&
                   (res[order[i]].frames > o.max_frames_p0) == long_row)
                g.push_back(order[i++]);
            std::vector<const std::vector<int32_t> *> rows;
            std::vector<const std::vector<int64_t> *> durs;
            for (int r : g) { rows.push_back(batch[r]); durs.push_back(&res[r].durations); }
            const int G = static_cast<int>(g.size());
            AcInputs a = acoustic_inputs(rows, durs, o, o.pad_rows_pow2 ? pow2_at_least(G) : G);
            const char * in[] = {"ids", "tok_feats", "tok_mask", "frame_tok", "frame_feats", "frame_mask"};
            const char * out[] = {"audio"};
            Ort::Value v[] = {tensor(a.ids, {a.B, a.N}), tensor(a.tok_feats, {a.B, 2, a.N}), tensor(a.tok_mask, {a.B, 1, a.N}),
                              tensor(a.frame_tok, {a.B, a.F}), tensor(a.frame_feats, {a.B, 3, a.F}),
                              tensor(a.frame_mask, {a.B, 1, a.F})};
            auto y = ac->Run(Ort::RunOptions{nullptr}, in, v, 6, out, 1);
            const float * audio = y[0].GetTensorData<float>();
            const int64_t S = static_cast<int64_t>(a.F) * 256;
            for (int k = 0; k < G; ++k) to_pcm16(audio + k * S, res[g[k]].frames * 256, res[g[k]].pcm);
        }
        return res;
    }
};

}  // namespace

SynthFn make_ort_arm(const ArmOptions & o, std::string * describe) {
    auto s = std::make_shared<Ort2>();
    s->o = o;
    s->dur = std::make_unique<Ort::Session>(s->env, (o.model_dir + "/sano_duration.onnx").c_str(), s->options());
    s->ac = std::make_unique<Ort::Session>(s->env, (o.model_dir + "/sano_acoustic.onnx").c_str(), s->options());
    if (describe)
        *describe = std::string("\"runtime\":\"onnxruntime-cuda\",\"runtime_version\":\"") + Ort::GetVersionString() +
                    "\",\"ort_options\":{\"use_tf32\":0,\"cudnn_conv_algo_search\":\"" + o.ort_algo +
                    "\",\"cudnn_conv1d_pad_to_nc1d\":" + (o.ort_pad_nc1d ? "1" : "0") +
                    ",\"pad_rows_pow2\":" + (o.pad_rows_pow2 ? "true" : "false") + ",\"pad_frames\":" +
                    std::to_string(o.pad_frames) + ",\"max_rows\":" + std::to_string(o.max_rows) + "}";
    auto mu = std::make_shared<std::mutex>();
    return [s, mu](const std::vector<const std::vector<int32_t> *> & b, const std::vector<Window> & w) {
        for (auto & x : w)
            if (x.begin != 0 || x.end >= 0) throw std::runtime_error("ort arm: windowed rendering not supported");
        std::lock_guard<std::mutex> lk(*mu);
        return s->run(b);
    };
}

}  // namespace sano::arms
