// multimodal kokoro-cpu (RFC-KOKORO-CPU-01): one copy of the packed weights for several InferenceModel instances.
//
// Every layer packs its weights into its own Buffers at load (weights_loader.cpp), so N instances of one model hold N
// copies (Kokoro-82M: ~330 MB each). share_weights_from() walks the two models' layers in graph order and, for every
// packed weight Buffer that is byte-identical in both, replaces this model's Buffer with a non-owning view of the
// donor's (no-op deleter) and frees its own copy. The kernels read the same bytes at the same alignment, so outputs are
// bit-identical; packed weights are never written after loading, so concurrent forward() calls are safe. The layer
// objects themselves (and their per-call scratch) stay per instance. The inventory of packed Buffers is the one the
// fp16 weight store uses (fp16_store.cpp).
#include "engine/model.hpp"

#include <cstring>
#include <functional>
#include <stdexcept>

#include "layers/attention.hpp"
#include "layers/conv1d.hpp"
#include "layers/gemm.hpp"
#include "layers/lstm.hpp"
#include "layers/norm.hpp"

namespace {

// Calls f(mine, theirs) for each packed weight Buffer of two layers of the same type and name.
// Shared (ALBERT) weights are views + an owner; `own_*` lets the caller swap the owner as well.
struct Pair {
    Buffer* mine;
    Buffer* theirs;
    std::shared_ptr<SharedPackedWeight>* own_mine = nullptr;
    std::shared_ptr<SharedPackedWeight>* own_theirs = nullptr;
};

void inventory(ILayer* a, ILayer* b, std::vector<Pair>& out) {
    auto vec = [&](std::vector<Buffer>& x, std::vector<Buffer>& y) {
        if (x.size() != y.size()) return;
        for (size_t i = 0; i < x.size(); ++i) out.push_back({&x[i], &y[i]});
    };
    if (auto* c = dynamic_cast<Conv1dFp32*>(a)) {
        auto* d = dynamic_cast<Conv1dFp32*>(b);
        if (!d) return;
        out.push_back({&c->w_packed_f32, &d->w_packed_f32});
        vec(c->w_per_k_packed_, d->w_per_k_packed_);
        vec(c->w_wino_packed_, d->w_wino_packed_);
        out.push_back({&c->w_kmerged_packed_, &d->w_kmerged_packed_});
    } else if (auto* t = dynamic_cast<ConvTranspose1dFp32*>(a)) {
        auto* u = dynamic_cast<ConvTranspose1dFp32*>(b);
        if (u) vec(t->w_packed_k, u->w_packed_k);
    } else if (auto* g = dynamic_cast<GemmFp32*>(a)) {
        auto* h = dynamic_cast<GemmFp32*>(b);
        if (h) out.push_back({&g->w_packed_f32, &h->w_packed_f32});
    } else if (auto* l = dynamic_cast<LstmFp32*>(a)) {
        auto* m = dynamic_cast<LstmFp32*>(b);
        if (!m) return;
        out.push_back({&l->w_ih_packed, &m->w_ih_packed});
        out.push_back({&l->w_hh_packed, &m->w_hh_packed});
        out.push_back({&l->w_ih_r_packed, &m->w_ih_r_packed});
        out.push_back({&l->w_hh_r_packed, &m->w_hh_r_packed});
    } else if (auto* n = dynamic_cast<AdaIn1dFp32*>(a)) {
        auto* o = dynamic_cast<AdaIn1dFp32*>(b);
        if (o) out.push_back({&n->fc_packed, &o->fc_packed});
    } else if (auto* n2 = dynamic_cast<AdaLayerNormFp32*>(a)) {
        auto* o2 = dynamic_cast<AdaLayerNormFp32*>(b);
        if (o2) out.push_back({&n2->fc_packed, &o2->fc_packed});
    } else if (auto* at = dynamic_cast<AttentionFp32*>(a)) {
        auto* bt = dynamic_cast<AttentionFp32*>(b);
        if (!bt) return;
        out.push_back({&at->w_qkv_packed, &bt->w_qkv_packed, &at->w_qkv_packed_owner, &bt->w_qkv_packed_owner});
        out.push_back({&at->w_proj_packed, &bt->w_proj_packed, &at->w_proj_packed_owner, &bt->w_proj_packed_owner});
    } else if (auto* sg = dynamic_cast<SeqGemmFp32*>(a)) {
        auto* sh = dynamic_cast<SeqGemmFp32*>(b);
        if (sh) out.push_back({&sg->w_packed_f32, &sh->w_packed_f32, &sg->w_packed_f32_owner, &sh->w_packed_f32_owner});
    }
}

}  // namespace

InferenceModel::WeightShareStats InferenceModel::share_weights_from(InferenceModel& donor) {
    WeightShareStats st;
    if (&donor == this) return st;
    if (fp16_store_ || donor.fp16_store_)
        throw std::runtime_error("share_weights_from: not with the fp16 weight store");
    auto& mine = loaded_arch_.layers;
    auto& theirs = donor.loaded_arch_.layers;
    const auto& mn = loaded_arch_.arch.nodes;
    const auto& tn = donor.loaded_arch_.arch.nodes;
    if (mine.size() != theirs.size() || mn.size() != tn.size())
        throw std::runtime_error("share_weights_from: the models have different graphs");
    std::vector<Pair> pairs;
    for (size_t i = 0; i < mine.size(); ++i) {
        if (!mine[i] || !theirs[i]) continue;
        if (mine[i]->name != theirs[i]->name || (i < mn.size() && mn[i].op != tn[i].op))
            throw std::runtime_error("share_weights_from: layer " + std::to_string(i) + " differs");
        inventory(mine[i].get(), theirs[i].get(), pairs);
    }
    std::vector<const SharedPackedWeight*> verified;  // donor owners whose bytes were compared in full
    for (Pair& p : pairs) {
        Buffer& a = *p.mine;
        Buffer& b = *p.theirs;
        if (!a.valid() || !b.valid()) continue;
        if (a.ptr() == b.ptr()) continue;  // already shared
        if (a.bytes() != b.bytes() || a.where() != MemSpace::Host || b.where() != MemSpace::Host ||
            std::memcmp(a.ptr(), b.ptr(), a.bytes()) != 0) {
            ++st.kept;
            continue;
        }
        if (p.own_mine) {
            // Later views of one ALBERT owner carry 0 bytes (share_host_packed_weight): share them only when that
            // owner's full bytes were compared above.
            const SharedPackedWeight* o = p.own_theirs->get();
            if (!o || !*p.own_mine || o->buffer.ptr() != b.ptr()) { ++st.kept; continue; }
            if (a.bytes() == 0) {
                bool ok = false;
                for (auto* v : verified) ok = ok || v == o;
                if (!ok) { ++st.kept; continue; }
            } else {
                if ((*p.own_mine)->buffer.bytes() != o->buffer.bytes() || a.bytes() != o->buffer.bytes()) { ++st.kept; continue; }
                verified.push_back(o);
            }
        }
        const size_t n = a.bytes();
        if (p.own_mine) {
            // A view onto an owner (ALBERT layers share one packed weight). Point the view and the owner at the donor's;
            // our owner is freed when the last of our layers that held it has been switched over.
            *p.own_mine = *p.own_theirs;
            a = Buffer(b.ptr(), b.bytes(), b.where(), [](void*) {});
        } else {
            a = Buffer(b.ptr(), b.bytes(), b.where(), [](void*) {});  // frees our copy (old deleter) first
        }
        st.bytes += n;
        ++st.shared;
    }
    return st;
}
