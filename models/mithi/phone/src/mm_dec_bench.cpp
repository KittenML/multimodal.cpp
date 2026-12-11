// mm_dec_bench.cpp - Multimodal.cpp arm of the Mithi decoder-stage bench on Android (and ARM/x86 Linux).
// Runs the Mithi iSTFTNet decoder graph (tools/export_mithi_decoder.py) on the tts08 CPU interpreter (NEON fp32
// kernels) over the captured fixtures. Timed span, warmup, inputs and checks come from bench_common.hpp, shared with
// the ONNX Runtime arm.
//
// usage: mm_dec_bench --arch mithi_decoder_fp32_arch.json --weights mithi_decoder_fp32.bin --fixtures DIR
//                     [--threads N] [--cpus 6,7] [--mem latency|low-memory] [--reps R] [--out DIR] [--profile]
#include <omp.h>

#include <map>
#include <unordered_map>

#include "backend/cpu/ops/work_split.hpp"
#include "bench_common.hpp"
#include "engine/model.hpp"

int main(int argc, char** argv) {
    try {
        const std::string cpus = mb::pin_process(mb::arg(argc, argv, "--cpus"));
        const int threads = std::atoi(mb::arg(argc, argv, "--threads", "2").c_str());
        omp_set_num_threads(threads);
        // --dyn N: tts08's dynamic tile split (N chunks per thread; values unchanged, only which thread computes which
        // tile), for phones whose cores run at different speeds (S25: 2 prime + 6 performance cores). Set once, here.
        if (const int dyn = std::atoi(mb::arg(argc, argv, "--dyn", "0").c_str())) kt_dynamic_chunks_setting().store(dyn);
        std::string autocfg = "\"auto\":null";
        if (mb::flag(argc, argv, "--auto")) {   // per-device choice of tile + dynamic split (bench_common.hpp)
            int dyn = 0;
            autocfg = mb::auto_config(threads, dyn);
            if (dyn && !kt_dynamic_chunks()) kt_dynamic_chunks_setting().store(dyn);
        }
        std::fprintf(stderr, "%s\n", autocfg.c_str());
        const std::string mem = mb::arg(argc, argv, "--mem", "latency");
        const double t0 = mb::now_s();
        InferenceModel model(mb::arg(argc, argv, "--arch"), mb::arg(argc, argv, "--weights"),
                             parse_inference_memory_mode(mem));
        const double t_load = mb::now_s() - t0;
        const bool prof = mb::flag(argc, argv, "--profile");
        model.set_profile_enabled(prof);
        std::map<std::string, std::vector<int>> fixed;
        for (const auto& s : model.inputs()) {
            bool var = false;
            for (int d : s.shape) var |= d == 0;
            if (!var) fixed[s.name] = s.shape;
        }
        char cfg[768];
        std::snprintf(cfg, sizeof cfg, "\"engine\":\"multimodal-tts08\",\"threads\":%d,\"cpus\":\"%s\",\"mem\":\"%s\",\"dyn\":%d,\"tile\":\"%s\",%s,\"load_s\":%.3f",
                      threads, cpus.c_str(), mem.c_str(), kt_dynamic_chunks(),
                      std::getenv("KITTEN_NEON_CONV_TILE") ? std::getenv("KITTEN_NEON_CONV_TILE") : "8x8", autocfg.c_str(), t_load);
        int rc = mb::run_bench("multimodal", argc, argv, cfg, [](const mb::Fx&, mb::Inputs&) {}, [&](const mb::Fx& f, const mb::Inputs& x, std::vector<float>& out) {
            std::unordered_map<std::string, ModelIOTensor> in;
            in["asr"] = ModelIOTensor(x.asr.data(), {f.T, 512});
            in["f0"] = ModelIOTensor(x.f0.data(), {2 * f.T, 1});
            in["n"] = ModelIOTensor(x.n.data(), {2 * f.T, 1});
            in["style_dec"] = ModelIOTensor(x.style.data(), fixed.count("style_dec") ? fixed["style_dec"] : std::vector<int>{128});
            in["har"] = ModelIOTensor(x.har.data(), {f.F, 22});
            auto o = model.forward(in);
            const ModelIOTensor& a = o.at("t_audio");
            out.assign(a.begin(), a.end());
        });
        if (prof) {
            std::vector<std::pair<double, std::string>> v;
            for (auto& [k, ms] : model.op_profile()) v.push_back({ms, k});
            std::sort(v.rbegin(), v.rend());
            std::printf("{\"arm\":\"multimodal\",\"event\":\"op_profile_ms\",\"ops\":{");
            for (size_t i = 0; i < v.size(); ++i) std::printf("%s\"%s\":%.1f", i ? "," : "", v[i].second.c_str(), v[i].first);
            std::printf("}}\n");
            v.clear();
            for (auto& [k, ms] : model.layer_profile()) v.push_back({ms, k});
            std::sort(v.rbegin(), v.rend());
            std::printf("{\"arm\":\"multimodal\",\"event\":\"layer_profile_ms_top40\",\"layers\":{");
            for (size_t i = 0; i < v.size() && i < 40; ++i) std::printf("%s\"%s\":%.1f", i ? "," : "", v[i].second.c_str(), v[i].first);
            std::printf("}}\n");
        }
        return rc;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "mm_dec_bench: %s\n", e.what());
        std::printf("{\"arm\":\"multimodal\",\"event\":\"error\",\"what\":\"%s\"}\n", e.what());
        return 1;
    }
}
