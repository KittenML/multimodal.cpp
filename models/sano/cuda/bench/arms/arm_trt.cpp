// SPDX-License-Identifier: GPL-3.0-only (Multimodal.cpp GPL build; Sano bench tooling, not the serving path)
// SANO-23 arm: TensorRT FP32 engines (TF32 cleared at build time, bench/onnx/build_trt.py) of the KittenML ONNX
// export. sano_duration.plan has one profile; sano_acoustic.plan has profile 0 (short rows, many per launch) and
// profile 1 (long rows, few per launch).
#include "arms.h"

#include <NvInfer.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <mutex>
#include <stdexcept>
#include <string>

namespace sano::arms {

namespace {

#define TCK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) throw std::runtime_error(std::string("trt arm cuda: ") + cudaGetErrorString(e_)); } while (0)

class Logger : public nvinfer1::ILogger {
    void log(Severity s, const char * msg) noexcept override {
        if (s <= Severity::kWARNING) std::fprintf(stderr, "[trt] %s\n", msg);
    }
};

std::vector<char> read_file(const std::string & p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) throw std::runtime_error("trt arm: cannot open " + p);
    return std::vector<char>(std::istreambuf_iterator<char>(f), {});
}

struct Buf {
    void * d = nullptr;
    size_t bytes = 0;
    void ensure(size_t n) {
        if (n <= bytes) return;
        if (d) cudaFree(d);
        TCK(cudaMalloc(&d, n));
        bytes = n;
    }
};

struct Trt {
    Logger log;
    nvinfer1::IRuntime * rt = nullptr;
    nvinfer1::ICudaEngine * e_dur = nullptr, * e_ac = nullptr;
    nvinfer1::IExecutionContext * c_dur = nullptr, * c_ac = nullptr;
    int ac_profile = -1;
    int p0_rows = 32, p1_rows = 4;
    int64_t p0_frames = 1024, p1_frames = 4096;
    cudaStream_t stream = nullptr;
    Buf in[9], out_dur, out_ac;
    std::vector<float> host_ld;
    float * host_audio = nullptr;
    size_t host_audio_bytes = 0;
    ArmOptions o;

    int max_dim(nvinfer1::ICudaEngine * e, const char * name, int profile, int axis) {
        return e->getProfileShape(name, profile, nvinfer1::OptProfileSelector::kMAX).d[axis];
    }

    template <class T>
    void up(int slot, const std::vector<T> & v, const char * name, nvinfer1::IExecutionContext * c) {
        in[slot].ensure(v.size() * sizeof(T));
        TCK(cudaMemcpyAsync(in[slot].d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice, stream));
        if (!c->setTensorAddress(name, in[slot].d)) throw std::runtime_error(std::string("trt arm: address ") + name);
    }

    void shape(nvinfer1::IExecutionContext * c, const char * name, std::initializer_list<int64_t> dims) {
        nvinfer1::Dims d{};
        d.nbDims = static_cast<int32_t>(dims.size());
        int k = 0;
        for (auto v : dims) d.d[k++] = v;
        if (!c->setInputShape(name, d)) throw std::runtime_error(std::string("trt arm: shape ") + name);
    }

    std::vector<Result> run(const std::vector<const std::vector<int32_t> *> & batch) {
        const int R = static_cast<int>(batch.size());
        std::vector<Result> res(R);
        if (R == 0) return res;
        DurInputs d = duration_inputs(batch, o, R);
        shape(c_dur, "ids", {d.B, d.N});
        shape(c_dur, "feats", {d.B, 3, d.N});
        shape(c_dur, "mask", {d.B, 1, d.N});
        up(0, d.ids, "ids", c_dur);
        up(1, d.feats, "feats", c_dur);
        up(2, d.mask, "mask", c_dur);
        out_dur.ensure(static_cast<size_t>(d.B) * d.N * 4);
        c_dur->setTensorAddress("log_dur", out_dur.d);
        if (!c_dur->enqueueV3(stream)) throw std::runtime_error("trt arm: duration enqueue failed");
        host_ld.resize(static_cast<size_t>(d.B) * d.N);
        TCK(cudaMemcpyAsync(host_ld.data(), out_dur.d, host_ld.size() * 4, cudaMemcpyDeviceToHost, stream));
        TCK(cudaStreamSynchronize(stream));
        for (int r = 0; r < R; ++r) {
            res[r].durations = round_durations(host_ld.data() + static_cast<size_t>(r) * d.N, static_cast<int64_t>(batch[r]->size()), o);
            for (auto f : res[r].durations) res[r].frames += f;
        }
        std::vector<int> order(R);
        for (int r = 0; r < R; ++r) order[r] = r;
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return res[a].frames < res[b].frames; });
        size_t i = 0;
        while (i < order.size()) {
            const bool long_row = res[order[i]].frames > p0_frames;
            const int profile = long_row ? 1 : 0;
            const int cap = std::min(long_row ? p1_rows : p0_rows, o.max_rows);
            std::vector<int> g;
            while (i < order.size() && static_cast<int>(g.size()) < cap && (res[order[i]].frames > p0_frames) == long_row)
                g.push_back(order[i++]);
            if (res[g.back()].frames > p1_frames) throw std::runtime_error("trt arm: utterance longer than profile 1");
            std::vector<const std::vector<int32_t> *> rows;
            std::vector<const std::vector<int64_t> *> durs;
            for (int r : g) { rows.push_back(batch[r]); durs.push_back(&res[r].durations); }
            AcInputs a = acoustic_inputs(rows, durs, o, static_cast<int>(g.size()));
            if (profile != ac_profile) {
                if (!c_ac->setOptimizationProfileAsync(profile, stream)) throw std::runtime_error("trt arm: profile");
                ac_profile = profile;
            }
            shape(c_ac, "ids", {a.B, a.N});
            shape(c_ac, "tok_feats", {a.B, 2, a.N});
            shape(c_ac, "tok_mask", {a.B, 1, a.N});
            shape(c_ac, "frame_tok", {a.B, a.F});
            shape(c_ac, "frame_feats", {a.B, 3, a.F});
            shape(c_ac, "frame_mask", {a.B, 1, a.F});
            up(3, a.ids, "ids", c_ac);
            up(4, a.tok_feats, "tok_feats", c_ac);
            up(5, a.tok_mask, "tok_mask", c_ac);
            up(6, a.frame_tok, "frame_tok", c_ac);
            up(7, a.frame_feats, "frame_feats", c_ac);
            up(8, a.frame_mask, "frame_mask", c_ac);
            const size_t S = static_cast<size_t>(a.F) * 256;
            const size_t bytes = static_cast<size_t>(a.B) * S * 4;
            out_ac.ensure(bytes);
            c_ac->setTensorAddress("audio", out_ac.d);
            if (!c_ac->enqueueV3(stream)) throw std::runtime_error("trt arm: acoustic enqueue failed");
            if (bytes > host_audio_bytes) {
                if (host_audio) cudaFreeHost(host_audio);
                TCK(cudaMallocHost(reinterpret_cast<void **>(&host_audio), bytes));
                host_audio_bytes = bytes;
            }
            TCK(cudaMemcpyAsync(host_audio, out_ac.d, bytes, cudaMemcpyDeviceToHost, stream));
            TCK(cudaStreamSynchronize(stream));
            for (size_t k = 0; k < g.size(); ++k) to_pcm16(host_audio + k * S, res[g[k]].frames * 256, res[g[k]].pcm);
        }
        return res;
    }
};

}  // namespace

SynthFn make_trt_arm(const ArmOptions & o, std::string * describe) {
    auto s = std::make_shared<Trt>();
    s->o = o;
    TCK(cudaSetDevice(o.device));
    TCK(cudaStreamCreateWithFlags(&s->stream, cudaStreamNonBlocking));
    s->rt = nvinfer1::createInferRuntime(s->log);
    auto bd = read_file(o.model_dir + "/sano_duration.plan");
    auto ba = read_file(o.model_dir + "/sano_acoustic.plan");
    s->e_dur = s->rt->deserializeCudaEngine(bd.data(), bd.size());
    s->e_ac = s->rt->deserializeCudaEngine(ba.data(), ba.size());
    if (!s->e_dur || !s->e_ac) throw std::runtime_error("trt arm: deserialize failed");
    s->c_dur = s->e_dur->createExecutionContext();
    s->c_ac = s->e_ac->createExecutionContext();
    if (!s->c_dur || !s->c_ac) throw std::runtime_error("trt arm: context failed");
    s->p0_rows = s->max_dim(s->e_ac, "frame_tok", 0, 0);
    s->p0_frames = s->max_dim(s->e_ac, "frame_tok", 0, 1);
    if (s->e_ac->getNbOptimizationProfiles() > 1) {
        s->p1_rows = s->max_dim(s->e_ac, "frame_tok", 1, 0);
        s->p1_frames = s->max_dim(s->e_ac, "frame_tok", 1, 1);
    } else {
        s->p1_rows = s->p0_rows;
        s->p1_frames = s->p0_frames;
    }
    if (describe)
        *describe = std::string("\"runtime\":\"tensorrt\",\"runtime_version\":\"") + std::to_string(NV_TENSORRT_MAJOR) + "." +
                    std::to_string(NV_TENSORRT_MINOR) + "." + std::to_string(NV_TENSORRT_PATCH) +
                    "\",\"trt_options\":{\"precision\":\"fp32\",\"tf32\":false,\"p0\":[" + std::to_string(s->p0_rows) + "," +
                    std::to_string(s->p0_frames) + "],\"p1\":[" + std::to_string(s->p1_rows) + "," +
                    std::to_string(s->p1_frames) + "],\"pad_frames\":" + std::to_string(o.pad_frames) +
                    ",\"max_rows\":" + std::to_string(o.max_rows) + "}";
    auto mu = std::make_shared<std::mutex>();
    return [s, mu](const std::vector<const std::vector<int32_t> *> & b, const std::vector<Window> & w) {
        for (auto & x : w)
            if (x.begin != 0 || x.end >= 0) throw std::runtime_error("trt arm: windowed rendering not supported");
        std::lock_guard<std::mutex> lk(*mu);
        return s->run(b);
    };
}

}  // namespace sano::arms
