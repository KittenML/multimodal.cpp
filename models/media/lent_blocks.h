#pragma once

#include "gpu_queue.h"
#include "radeon.h"

#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace vc::media {

// Transformer blocks whose room on an NVIDIA or Radeon card a request that does not fit can borrow. A lent block's weights wait in
// system memory. While a graph runs, the lent blocks take turns in two places on the card, and a second queue copies the
// next one in while the blocks before it compute. The graph runs in parts (tools/ggml_cuda_graph_part.patch) with the same
// kernels on the same numbers, so results do not change. Until a graph finds no room, the blocks share one buffer and
// nothing is different. A failure to load or place a block leaves the others where they are, and the next call tries again.
class LentBlocks {
 public:
  using Buffer = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;
  struct Source {
    std::vector<std::vector<ggml_tensor*>> tensors;  // the weights of each block, in the order in which they are lent
    std::function<void()> release;                   // frees the one buffer that holds them all
    // Block i into a buffer of its own; null when the card has no room. It takes the block's tensors out of the buffer
    // they were in first: that one may be gone, also when an earlier call failed part way.
    std::function<Buffer(size_t)> load;
  };

  // NVIDIA cards, and the Radeon cards of radeon.h, with a ggml that can compute a graph in parts.
  static bool supported(ggml_backend* backend) {
    const bool card = std::string_view(ggml_backend_name(backend)).starts_with("CUDA") ||
                      is_recent_radeon(ggml_backend_get_device(backend));
    return card && part_of(backend) != nullptr;
  }

  // told: the caller has already said that this run is slower, so lend() keeps quiet.
  LentBlocks(ggml_backend* backend, Source source, bool told = false)
      : backend_(backend), part_(part_of(backend)), source_(std::move(source)), told_(told) {
    for (auto& tensors : source_.tensors) {
      blocks_.push_back(State{std::move(tensors)});
      for (const auto* tensor : blocks_.back().tensors) blocks_.back().bytes += ggml_nbytes(tensor);
    }
  }

  ~LentBlocks() { drain(); }
  LentBlocks(const LentBlocks&) = delete;
  LentBlocks& operator=(const LentBlocks&) = delete;

  size_t lent() const { return lent_; }

  // On a Radeon a shortage cannot be left to a refused allocation: under WSL the driver grants memory it cannot hold and
  // then hangs or crashes (RX 9070 XT: refused above the free memory, hung within 0.75 GiB of it). The caller hold()s the
  // blocks to what is free before it takes more.
  bool radeon() const { return is_rocm(ggml_backend_get_device(backend_)); }
  // The most to hold() so that `more` bytes still fit in the free memory, 1 GiB to spare. No limit on other cards.
  size_t free_limit(size_t more) const {
    if (!radeon()) return SIZE_MAX;
    const size_t free = room(), keep = more + (size_t(1) << 30);
    return free > keep ? free - keep : 0;
  }

  // Moves three more blocks off the card. False when none is left.
  bool lend() {
    drain();
    shortage_ = true;
    const auto before = lent_;
    if (!divided_) {
      divide();
    } else {
      place_all();
      move_out(kStep);
    }
    if (lent_ != before && !told_) {
      told_ = true;
      std::fprintf(stderr, "note: GPU memory is short for this request: part of the model waits in system memory and is "
                           "copied in while it runs, which is slower\n");
    }
    return lent_ != before;
  }

  // For --offload auto on a Radeon, which gives card memory back before any graph is short of it: at least `count` blocks
  // wait in system memory from now on. Two places take their turns, so this frees the memory of count - 2 blocks.
  void keep_out(size_t count) {
    drain();
    floor_ = std::min(count, blocks_.size());
    if (!divided_) divide();  // moves them out as it loads them
    else place_all();
    if (lent_ < floor_) move_out(floor_ - lent_);
  }

  // For a caller with a memory budget: from now on the blocks on the card, with the places when the next graph reads the
  // blocks, stay within `bytes` or as near as lending gets. Lends what is over and brings back what fits again.
  void hold(size_t bytes, bool reads) {
    drain();
    limit_ = bytes;
    if (!reads) free_places();
    while (held(on_card(), reads ? lent_ : 0) > limit_ && lend()) {}
    if (!reads) return;
    restore(0);
    if (lent_ < places_.size()) free_places();  // fewer lent than places: held() counts one place for each
  }

  // The card memory of `cards` bytes of blocks and of the places that `lent` blocks take turns in.
  size_t held(size_t cards, size_t lent) const { return cards + std::min<size_t>(2, lent) * place_bytes_; }
  size_t on_card() const {
    size_t bytes = 0;
    for (const auto& block : blocks_)
      if (!divided_ || block.card) bytes += block.bytes;
    return bytes;
  }

  // Brings lent blocks back, the last lent first, until `keep` or those of keep_out() are left, the card has no room or the
  // hold() is reached.
  void restore(size_t keep) {
    drain();
    place_all();
    for (size_t i = blocks_.size(); i-- > 0 && lent_ > std::max(keep, floor_);) {
      auto& block = blocks_[i];
      if (block.card) continue;
      if (held(on_card() + block.bytes, lent_ - 1) > limit_) break;
      Buffer card(ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(backend_), block.bytes),
                  &ggml_backend_buffer_free);
      if (!card) break;
      ggml_backend_buffer_set_usage(card.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
      std::vector<const void*> from;
      for (const auto* tensor : block.host_tensors) from.push_back(tensor->data);
      point(block, card.get(), block.offsets);
      for (size_t t = 0; t < block.tensors.size(); ++t)
        ggml_backend_tensor_set(block.tensors[t], from[t], 0, ggml_nbytes(block.tensors[t]));
      block.card = std::move(card);
      --lent_;
    }
  }

  // The places for the lent blocks. Call before a graph that reads them; false when the card has no room for them.
  bool reserve_places() {
    place_all();
    if (lent_ == 0 || !places_.empty()) return true;
    const size_t count = std::min<size_t>(2, lent_);
    for (size_t i = 0; i < count; ++i) {
      Place place;
      place.card.reset(ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(backend_), place_bytes_));
      if (!place.card) {
        places_.clear();
        return false;
      }
      auto* device = ggml_backend_get_device(backend_);
      place.copied.reset(ggml_backend_event_new(device));
      place.used.reset(ggml_backend_event_new(device));
      if (!place.copied || !place.used) throw std::runtime_error("could not create a GPU event");
      places_.push_back(std::move(place));
    }
    if (!copies_) {
      copies_.reset(ggml_backend_dev_init(ggml_backend_get_device(backend_), nullptr));
      if (!copies_ || !create_queue(copies_.get())) {
        copies_.reset();
        places_.clear();
        return false;
      }
    }
    return true;
  }

  // Gives the places' memory to graphs that do not read the blocks. False when there were none.
  bool free_places() {
    if (places_.empty()) return false;
    drain();
    for (auto& block : blocks_)
      if (!block.card && block.host_buffer) point(block, block.host_buffer, block.host_offsets);
    places_.clear();
    return true;
  }

  // Drops the copies in system memory once every block is on the card again, but for those of keep_out(), and none was
  // lent since the last call: the shortage is over. For the end of a request.
  void trim() {
    if (lent_ <= floor_ && !shortage_) {
      free_places();
      for (auto& block : blocks_)
        if (block.card)
          block.host_buffer = nullptr, block.host.reset(), block.registered.reset(), block.host_context.reset(),
          block.host_tensors.clear();
    }
    shortage_ = false;
  }

  // The card memory that the blocks, their places and the graphs can have: what is free, and what those already hold.
  size_t room() const {
    size_t free = 0, total = 0;
    ggml_backend_dev_memory(ggml_backend_get_device(backend_), &free, &total);
    size_t bytes = free + places_.size() * place_bytes_;
    for (const auto& block : blocks_)  // blocks not yet divided may have no memory yet: those are in `free`
      if (divided_ ? bool(block.card) : block.tensors.front()->data != nullptr) bytes += block.bytes;
    return bytes;
  }
  size_t block_bytes() const { return place_bytes_; }  // of the largest one, once the blocks are divided

  // Computes a graph that reads lent blocks, after reserve_places().
  bool compute(ggml_cgraph* graph) {
    // where the graph first and last reads each lent block
    std::unordered_map<const ggml_tensor*, size_t> owner;
    for (size_t b = 0; b < blocks_.size(); ++b)
      if (!blocks_[b].card)
        for (const auto* tensor : blocks_[b].tensors) owner.emplace(tensor, b);
    struct Use {
      int first = -1, last = -1;
    };
    std::vector<Use> uses(blocks_.size());
    const int nodes = ggml_graph_n_nodes(graph);
    for (int i = 0; i < nodes; ++i) {
      const auto* node = ggml_graph_node(graph, i);
      for (const auto* source : node->src) {
        if (!source) continue;
        if (source->view_src && owner.count(source->view_src)) throw std::logic_error("a lent block is read through a view");
        const auto found = owner.find(source);
        if (found == owner.end()) continue;
        auto& use = uses[found->second];
        if (use.first < 0) use.first = i;
        use.last = i;
      }
    }
    std::vector<std::pair<int, size_t>> turns;  // first node, block
    for (size_t b = 0; b < blocks_.size(); ++b)
      if (uses[b].first >= 0) turns.emplace_back(uses[b].first, b);
    if (turns.empty()) return ggml_backend_graph_compute(backend_, graph) == GGML_STATUS_SUCCESS;
    std::sort(turns.begin(), turns.end());
    for (size_t j = 0; j + 1 < turns.size(); ++j)
      if (uses[turns[j].second].last >= turns[j + 1].first) throw std::logic_error("lent blocks overlap in the graph");

    const size_t count = turns.size(), places = places_.size();
    if (places == 0) throw std::logic_error("lent blocks without places");
    for (size_t ahead = 0; ahead < std::min(places, count); ++ahead)
      copy(turns[ahead].second, (turn_ + ahead) % places);
    bool good = turns[0].first == 0 || run(graph, 0, turns[0].first);
    for (size_t j = 0; good && j < count; ++j) {
      const size_t at = turn_ % places;
      auto& place = places_[at];
      auto& block = blocks_[turns[j].second];
      copy(turns[j].second, at);  // already there, unless the graph changed since it was copied ahead
      ggml_backend_event_wait(backend_, place.copied.get());
      point(block, place.card.get(), block.offsets);
      good = run(graph, turns[j].first, j + 1 < count ? turns[j + 1].first : nodes);
      ggml_backend_event_record(place.used.get(), backend_);
      place.busy = true;
      ++turn_;
      // the block that takes this place next; after the last one of the graph, that of the next run
      copy(turns[(j + places) % count].second, at);
    }
    ggml_backend_synchronize(backend_);
    return good;
  }

 private:
  static constexpr size_t kStep = 3;  // two of the first three become the places the lent blocks take turns in

  struct State {
    std::vector<ggml_tensor*> tensors;
    Buffer card{nullptr, &ggml_backend_buffer_free};  // none while it is lent, and before the blocks are divided
    std::vector<size_t> offsets{}, host_offsets{};
    size_t bytes = 0;
    Buffer host{nullptr, &ggml_backend_buffer_free};
    std::unique_ptr<ggml_context, decltype(&ggml_free)> host_context{nullptr, &ggml_free};
    std::vector<ggml_tensor*> host_tensors{};
    std::unique_ptr<RegisteredMemory> registered{};  // the host copy instead of `host`; after host_context, so it goes first
    ggml_backend_buffer* host_buffer = nullptr;      // where the host copy is, or none
  };
  struct Free {
    void operator()(ggml_backend* backend) const { ggml_backend_free(backend); }
    void operator()(ggml_backend_event* event) const { ggml_backend_event_free(event); }
  };
  struct Place {
    Buffer card{nullptr, &ggml_backend_buffer_free};
    std::unique_ptr<ggml_backend_event, Free> copied, used;
    size_t holds = SIZE_MAX;  // the block in it, or on its way
    bool busy = false;        // a graph part has read it
  };
  using Part = ggml_status (*)(ggml_backend_t, ggml_cgraph*, int, int);

  static Part part_of(ggml_backend* backend) {
    auto* device = ggml_backend_get_device(backend);
    auto* registry = device ? ggml_backend_dev_backend_reg(device) : nullptr;
    return registry ? reinterpret_cast<Part>(ggml_backend_reg_get_proc_address(registry, "ggml_backend_graph_compute_part"))
                    : nullptr;
  }
  bool run(ggml_cgraph* graph, int first, int last) { return part_(backend_, graph, first, last) == GGML_STATUS_SUCCESS; }

  // The tensors of a block, now at these offsets of `buffer`.
  static void point(State& block, ggml_backend_buffer* buffer, const std::vector<size_t>& offsets) {
    auto* base = static_cast<char*>(ggml_backend_buffer_get_base(buffer));
    for (size_t t = 0; t < block.tensors.size(); ++t) {
      block.tensors[t]->buffer = buffer;
      block.tensors[t]->data = base + offsets[t];
    }
  }

  // Keeps a block's weights in system memory, page-locked when there is such memory: copies from it run at full speed.
  bool copy_to_host(State& block) {
    block.host_context.reset(ggml_init({block.tensors.size() * ggml_tensor_overhead(), nullptr, true}));
    if (!block.host_context) return false;
    block.host_tensors.clear();
    for (auto* tensor : block.tensors) block.host_tensors.push_back(ggml_dup_tensor(block.host_context.get(), tensor));
    auto* device = ggml_backend_get_device(backend_);
    // On a Radeon the driver's own page-locked allocator is slow under WSL (registered_memory.h).
    if (radeon()) block.registered = RegisteredMemory::create(block.host_context.get(), device, true);
    if (!block.registered) {
      auto* pinned = ggml_backend_dev_host_buffer_type(device);
      if (pinned) block.host.reset(ggml_backend_alloc_ctx_tensors_from_buft(block.host_context.get(), pinned));
      if (!block.host)  // no page-locked memory left: copies from pageable memory work, only slower
        block.host.reset(ggml_backend_alloc_ctx_tensors_from_buft(block.host_context.get(), ggml_backend_cpu_buffer_type()));
      if (!block.host) return false;
    }
    block.host_buffer = block.registered ? block.host_tensors.front()->buffer : block.host.get();
    auto* base = static_cast<char*>(ggml_backend_buffer_get_base(block.host_buffer));
    block.host_offsets.clear();
    for (size_t t = 0; t < block.tensors.size(); ++t) {
      block.host_offsets.push_back(size_t(static_cast<char*>(block.host_tensors[t]->data) - base));
      ggml_backend_tensor_get(block.tensors[t], block.host_tensors[t]->data, 0, ggml_nbytes(block.tensors[t]));
    }
    if (block.registered) block.registered->lock();  // without the lock the copies to the card still work, only slower
    return true;
  }

  // Moves up to `count` blocks from the card to system memory.
  void move_out(size_t count) {
    for (auto& block : blocks_) {
      if (count == 0) break;
      if (!block.card) continue;
      if (!block.host_buffer && !copy_to_host(block)) break;
      block.card.reset();
      point(block, block.host_buffer, block.host_offsets);
      ++lent_;
      --count;
    }
  }

  // Frees the blocks' one buffer and gives each a place of its own, the first kStep of them in system memory.
  void divide() {
    divided_ = true;
    source_.release();
    place_all();
  }

  // Loads the blocks that have no place yet. A card too full for them, or for the rounding of so many buffers, lends
  // more. When one still has no room, or fails to load, this throws; nothing reads the blocks until a later call succeeds.
  void place_all() {
    if (!divided_) return;
    for (size_t b = 0; b < blocks_.size(); ++b) {
      auto& block = blocks_[b];
      if (block.card || block.host_buffer) continue;
      // under a hold(), make the room before the block takes it
      while (held(on_card() + block.bytes, lent_) > limit_) {
        const auto before = lent_;
        move_out(1);
        if (lent_ == before) break;
      }
      while (!(block.card = source_.load(b))) {
        const auto before = lent_;
        move_out(1);
        if (lent_ == before && !free_places())
          throw std::runtime_error("no room on the GPU for part of the model: free some GPU memory and try again");
      }
      const auto* base = static_cast<const char*>(ggml_backend_buffer_get_base(block.card.get()));
      block.offsets.clear();
      for (const auto* tensor : block.tensors)
        block.offsets.push_back(size_t(static_cast<const char*>(tensor->data) - base));
      block.bytes = ggml_backend_buffer_get_size(block.card.get());
      place_bytes_ = std::max(place_bytes_, block.bytes);
      if (lent_ < std::max(kStep, floor_)) move_out(1);
    }
  }

  // Copies a block into a place on the second queue, once the graph parts that read the place are done.
  void copy(size_t b, size_t at) {
    auto& place = places_[at];
    if (place.holds == b) return;
    auto& block = blocks_[b];
    if (place.busy) ggml_backend_event_wait(copies_.get(), place.used.get());
    point(block, place.card.get(), block.offsets);
    for (size_t t = 0; t < block.tensors.size(); ++t)
      ggml_backend_tensor_set_async(copies_.get(), block.tensors[t], block.host_tensors[t]->data, 0,
                                    ggml_nbytes(block.tensors[t]));
    ggml_backend_event_record(place.copied.get(), copies_.get());
    place.holds = b;
  }

  // Waits for everything queued, also after a failed or cancelled request.
  void drain() {
    if (copies_) ggml_backend_synchronize(copies_.get());
    ggml_backend_synchronize(backend_);
  }

  ggml_backend* backend_;
  Part part_;
  Source source_;
  std::vector<State> blocks_;
  std::vector<Place> places_;
  std::unique_ptr<ggml_backend, Free> copies_;
  size_t place_bytes_ = 0, lent_ = 0, turn_ = 0;
  size_t limit_ = SIZE_MAX;  // hold()
  size_t floor_ = 0;         // keep_out()
  bool told_;              // lend() keeps quiet
  bool divided_ = false;
  bool shortage_ = false;  // lend() was called since the last trim()
};

}  // namespace vc::media
