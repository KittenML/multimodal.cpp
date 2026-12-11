// ort_cli.cpp - ONNX Runtime Kokoro-82M arm (what kokoro-onnx runs: an ORT session on the Kokoro ONNX export), same
// fixtures, same timed span and same records as vck_cli. One fresh process = one round.
//   ort-cli --model model.onnx --voice af_heart.f32 --timed T.tsv [--warm W.tsv] [--threads 2] [--label x]
//           [--out DIR] [--ep cpu|xnnpack] [--spin 0|1] [--opt all|ext|basic]
// Inputs are discovered by name: input_ids|tokens (int64 [1,N]), style (float [1,256]), speed (float [1]).
#include "harness_common.hpp"

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <string>
#include <unordered_map>
#include <vector>

int main(int argc, char** argv) {
    kph::Args a{argc, argv};
    const char* model = a.get("--model");
    const char* voice = a.get("--voice");
    const char* timed = a.get("--timed");
    if (!model || !voice || !timed) {
        std::fprintf(stderr, "usage: ort-cli --model M.onnx --voice V.f32 --timed T.tsv [--warm W.tsv] [--threads N] "
                             "[--label L] [--out DIR] [--ep cpu|xnnpack] [--spin 0|1] [--opt all|ext|basic]\n");
        return 2;
    }
    const int threads = std::atoi(a.get("--threads", "2"));
    const std::string ep = a.get("--ep", "cpu");
    const std::string out = a.get("--out", "");
    const std::string opt = a.get("--opt", "all");
    kph::Recorder rec{"ort", a.get("--label", "ort")};

    const std::vector<float> pack = kph::read_f32(voice);
    const int rows = (int)(pack.size() / 256);
    auto timed_fx = kph::read_fixtures(timed);
    std::vector<kph::Fixture> warm_fx;
    if (a.get("--warm")) warm_fx = kph::read_fixtures(a.get("--warm"));

    const double t0 = kph::now_ms();
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "kph");
    Ort::SessionOptions so;
    so.SetGraphOptimizationLevel(opt == "basic" ? GraphOptimizationLevel::ORT_ENABLE_BASIC
                                 : opt == "ext" ? GraphOptimizationLevel::ORT_ENABLE_EXTENDED
                                                : GraphOptimizationLevel::ORT_ENABLE_ALL);
    so.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
    so.SetInterOpNumThreads(1);
    so.AddConfigEntry("session.intra_op.allow_spinning", a.get("--spin", "1"));
    if (ep == "xnnpack") {
        // XNNPACK EP owns its own pool; ORT's intra-op pool then stays at 1 (ORT docs).
        so.SetIntraOpNumThreads(1);
        std::unordered_map<std::string, std::string> po{{"intra_op_num_threads", std::to_string(threads)}};
        so.AppendExecutionProvider("XNNPACK", po);
    } else {
        so.SetIntraOpNumThreads(threads);
    }
    Ort::Session sess(env, model, so);
    const double load_ms = kph::now_ms() - t0;

    Ort::AllocatorWithDefaultOptions alloc;
    std::vector<std::string> in_names, out_names;
    for (size_t i = 0; i < sess.GetInputCount(); ++i) in_names.push_back(sess.GetInputNameAllocated(i, alloc).get());
    for (size_t i = 0; i < sess.GetOutputCount(); ++i) out_names.push_back(sess.GetOutputNameAllocated(i, alloc).get());
    std::vector<const char*> in_c, out_c;
    for (auto& s : in_names) in_c.push_back(s.c_str());
    out_c.push_back(out_names[0].c_str());
    auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

    auto run = [&](const kph::Fixture& x, bool warm, bool save) {
        const int r = std::min(std::max(x.style_row, 0), rows - 1);
        std::vector<int64_t> ids(x.ids.begin(), x.ids.end());
        std::vector<float> style(pack.begin() + (size_t)r * 256, pack.begin() + (size_t)r * 256 + 256);
        float speed = 1.0f;
        const int64_t ids_shape[2] = {1, (int64_t)ids.size()}, style_shape[2] = {1, 256}, speed_shape[1] = {1};
        std::vector<Ort::Value> in;
        for (auto& nm : in_names) {
            if (nm == "style")
                in.push_back(Ort::Value::CreateTensor<float>(mem, style.data(), style.size(), style_shape, 2));
            else if (nm == "speed")
                in.push_back(Ort::Value::CreateTensor<float>(mem, &speed, 1, speed_shape, 1));
            else
                in.push_back(Ort::Value::CreateTensor<int64_t>(mem, ids.data(), ids.size(), ids_shape, 2));
        }
        const double s = kph::now_ms();
        auto outs = sess.Run(Ort::RunOptions{nullptr}, in_c.data(), in.data(), in.size(), out_c.data(), 1);
        const double ms = kph::now_ms() - s;
        const size_t n = outs[0].GetTensorTypeAndShapeInfo().GetElementCount();
        rec.request(x, warm, ms, n, 24000);
        if (save) kph::write_pcm(out, x.id, outs[0].GetTensorData<float>(), n);
    };
    for (const auto& x : warm_fx) run(x, true, false);
    const double dur_s = std::atof(a.get("--duration-s", "0"));
    const double loop_t0 = kph::now_ms();
    for (int k = 0; k == 0 || (dur_s > 0 && kph::now_ms() - loop_t0 < dur_s * 1000.0); ++k)
        for (const auto& x : timed_fx) {
            run(x, false, k == 0);
            if (dur_s > 0 && kph::now_ms() - loop_t0 >= dur_s * 1000.0) break;
        }
    std::string extra = "\"ort\":\"" + std::string(Ort::GetVersionString()) + "\",\"ep\":\"" + ep + "\",\"opt\":\"" + opt +
                        "\",\"spin\":\"" + a.get("--spin", "1") + "\"";
    rec.summary(load_ms, threads, extra.c_str());
    return 0;
}
