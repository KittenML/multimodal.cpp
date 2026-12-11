// SANO-23 competitor executor (bench builds only, MM_SANO_HIP_MIGRAPHX=ON): the GPU part of SanoTTS (frame stage +
// decoder) run by AMD MIGraphX on the KittenML ONNX export (host2/migx/export_frame.py, built on sano-cuda's masked
// export). Everything else is shared with the Multimodal.cpp arm (front end, host stages, batcher, server), so an A/B of
// executor "kernels" vs "migraphx" isolates the GPU executor. MIGraphX compiles static shapes, so batches are padded
// to buckets (masked: padding does not change the valid samples): F 640 / 768 with B 1, 4, 16 and F 1536 with
// B 1, 4 (v2 tuning: a 640-frame bucket cuts the padding of ~630-frame requests; the rare long segment runs in
// rows of 4). One compiled program per bucket, cached as <migx_dir>/<graph>_b<B>_f<F>.mxr so fresh processes load
// in seconds. Output int16 = rint(clamp(tanh, -1, 1) * 32767), the same encoding as the HIP kernels and audio.cpp;
// v2 computes it in-graph (sano_frame_i16.onnx: Round + Cast), so the device-to-host copy is int16 and the host
// does no per-sample work; v1 (sano_frame.onnx, float output, host conversion) is used when no i16 graph exists.
#include "engine.h"

#include <migraphx/migraphx.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace vc::sano {
namespace {

struct Bucket {
    int B, F;
};
constexpr Bucket kBuckets[] = {{1, 640}, {4, 640}, {16, 640}, {1, 768}, {4, 768}, {16, 768}, {1, 1536}, {4, 1536}};
constexpr int kMaxF = 1536;

class MigxBackend final : public GpuBackend {
public:
    explicit MigxBackend(const EngineOptions & opt) : dir_(opt.migx_dir) {
        if (dir_.empty()) throw std::invalid_argument("sano migraphx: migx_dir is required");
        i16_ = std::filesystem::exists(dir_ + "/sano_frame_i16.onnx");
        const std::string graph = i16_ ? "sano_frame_i16" : "sano_frame";
        const std::string onnx = dir_ + "/" + graph + ".onnx";
        for (const Bucket & bk : kBuckets) {
            Prog pr;
            pr.B = bk.B;
            pr.F = bk.F;
            const std::string mxr = dir_ + "/" + graph + "_b" + std::to_string(bk.B) + "_f" + std::to_string(bk.F) + ".mxr";
            if (std::filesystem::exists(mxr)) {
                pr.p = migraphx::load(mxr.c_str());
            } else {
                migraphx::onnx_options o;
                o.set_input_parameter_shape("frame_input", {static_cast<size_t>(bk.B), 67, static_cast<size_t>(bk.F)});
                o.set_input_parameter_shape("frame_mask", {static_cast<size_t>(bk.B), 1, static_cast<size_t>(bk.F)});
                pr.p = migraphx::parse_onnx(onnx.c_str(), o);
                migraphx::compile_options co;
                co.set_offload_copy();
                pr.p.compile(migraphx::target("gpu"), co);
                migraphx::save(pr.p, mxr.c_str());
            }
            pr.in.assign(static_cast<size_t>(bk.B) * 67 * bk.F, 0.0F);
            pr.mask.assign(static_cast<size_t>(bk.B) * bk.F, 0.0F);
            progs_.push_back(std::move(pr));
        }
    }

    int launch(const std::vector<GpuSegment> & segs) override {
        // smallest F bucket that holds the segment; FIFO inside a bucket; rows of up to the largest B of that F;
        // B bucket = smallest compiled B >= rows
        std::vector<int> fs;
        for (const Bucket & bk : kBuckets)
            if (std::find(fs.begin(), fs.end(), bk.F) == fs.end()) fs.push_back(bk.F);
        for (const auto & s : segs)
            if (s.frames > kMaxF) throw std::runtime_error("sano migraphx: segment longer than 1536 frames");
        for (int F : fs) {
            std::vector<const GpuSegment *> group;
            for (const auto & s : segs) {
                int fb = kMaxF;
                for (int f : fs)
                    if (s.frames <= f && f < fb) fb = f;
                if (fb == F) group.push_back(&s);
            }
            int maxB = 1;
            for (const Bucket & bk : kBuckets)
                if (bk.F == F) maxB = std::max(maxB, bk.B);
            for (size_t i = 0; i < group.size(); i += static_cast<size_t>(maxB)) {
                const size_t n = std::min<size_t>(static_cast<size_t>(maxB), group.size() - i);
                int B = maxB;
                for (const Bucket & bk : kBuckets)
                    if (bk.F == F && static_cast<size_t>(bk.B) >= n && bk.B < B) B = bk.B;
                run_bucket(B, F, group.data() + i, n);
            }
        }
        const int slot = next_;
        next_ = (next_ + 1) % 2;
        return slot;
    }
    bool ready(int) override { return true; }  // launch() is synchronous (eval with offload copy)
    void finish(int) override {}
    int slots() const override { return 2; }

private:
    struct Prog {
        int B = 0, F = 0;
        migraphx::program p;
        std::vector<float> in, mask;
    };

    void run_bucket(int B, int F, const GpuSegment * const * rows, size_t n) {
        Prog * pr = nullptr;
        for (auto & p : progs_)
            if (p.B == B && p.F == F) pr = &p;
        if (!pr) throw std::runtime_error("sano migraphx: no program for bucket");
        std::fill(pr->in.begin(), pr->in.end(), 0.0F);
        std::fill(pr->mask.begin(), pr->mask.end(), 0.0F);
        for (size_t b = 0; b < n; ++b) {
            const GpuSegment & s = *rows[b];
            for (int c = 0; c < 67; ++c)
                std::copy(s.frame_input + static_cast<size_t>(c) * s.frames,
                          s.frame_input + static_cast<size_t>(c + 1) * s.frames,
                          pr->in.begin() + (static_cast<size_t>(b) * 67 + c) * F);
            std::fill(pr->mask.begin() + static_cast<size_t>(b) * F, pr->mask.begin() + static_cast<size_t>(b) * F + s.frames,
                      1.0F);
        }
        migraphx::program_parameters pp;
        auto shapes = pr->p.get_parameter_shapes();
        pp.add("frame_input", migraphx::argument(shapes["frame_input"], pr->in.data()));
        pp.add("frame_mask", migraphx::argument(shapes["frame_mask"], pr->mask.data()));
        auto outs = pr->p.eval(pp);
        const size_t S = static_cast<size_t>(F) * 256;
        if (i16_) {
            const int16_t * y = reinterpret_cast<const int16_t *>(outs[0].data());
            for (size_t b = 0; b < n; ++b)
                std::copy(y + b * S, y + b * S + rows[b]->frames * 256, rows[b]->pcm_out);
            return;
        }
        const float * y = reinterpret_cast<const float *>(outs[0].data());
        for (size_t b = 0; b < n; ++b) {
            const GpuSegment & s = *rows[b];
            const float * yr = y + b * S;
            for (int64_t i = 0; i < s.frames * 256; ++i) {
                const float v = std::fmin(1.0F, std::fmax(-1.0F, yr[i]));
                s.pcm_out[i] = static_cast<int16_t>(std::lrintf(v * 32767.0F));
            }
        }
    }

    std::string dir_;
    bool i16_ = false;
    std::vector<Prog> progs_;
    int next_ = 0;
};

}  // namespace

std::unique_ptr<GpuBackend> make_migraphx_backend(const EngineOptions & opt) {
    return std::make_unique<MigxBackend>(opt);
}

}  // namespace vc::sano
