// Minimal Prometheus registry: lock-free counters/histograms per label set, text exposition format 0.0.4.
#pragma once

#include <atomic>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

namespace vc {

class Histogram {
 public:
  explicit Histogram(std::vector<double> bounds) : bounds_(std::move(bounds)), counts_(bounds_.size() + 1) {}
  void observe(double v) {
    size_t i = 0;
    while (i < bounds_.size() && v > bounds_[i]) ++i;
    counts_[i].fetch_add(1, std::memory_order_relaxed);
    count_.fetch_add(1, std::memory_order_relaxed);
    double cur = sum_.load(std::memory_order_relaxed);
    while (!sum_.compare_exchange_weak(cur, cur + v, std::memory_order_relaxed)) {
    }
  }
  void render(std::ostringstream& o, const std::string& name, const std::string& labels) const {
    uint64_t cum = 0;
    const std::string sep = labels.empty() ? "" : ",";
    for (size_t i = 0; i < bounds_.size(); ++i) {
      cum += counts_[i].load(std::memory_order_relaxed);
      o << name << "_bucket{" << labels << sep << "le=\"" << bounds_[i] << "\"} " << cum << "\n";
    }
    cum += counts_[bounds_.size()].load(std::memory_order_relaxed);
    o << name << "_bucket{" << labels << sep << "le=\"+Inf\"} " << cum << "\n";
    o << name << "_sum{" << labels << "} " << sum_.load() << "\n";
    o << name << "_count{" << labels << "} " << count_.load() << "\n";
  }

 private:
  std::vector<double> bounds_;
  std::vector<std::atomic<uint64_t>> counts_;
  std::atomic<uint64_t> count_{0};
  std::atomic<double> sum_{0.0};
};

// A metric family keyed by a rendered label string, e.g. route="speech",code="200".
template <class T>
class Family {
 public:
  Family(std::string name, std::string help, std::string type, std::vector<double> bounds = {})
      : name_(std::move(name)), help_(std::move(help)), type_(std::move(type)), bounds_(std::move(bounds)) {}
  T& at(const std::string& labels) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = items_.find(labels);
    if (it == items_.end()) it = items_.emplace(labels, make()).first;
    return *it->second;
  }
  void render(std::ostringstream& o) {
    std::lock_guard<std::mutex> lk(mu_);
    o << "# HELP " << name_ << " " << help_ << "\n# TYPE " << name_ << " " << type_ << "\n";
    for (auto& [labels, item] : items_) render_one(o, labels, *item);
  }

 private:
  std::unique_ptr<T> make();
  void render_one(std::ostringstream& o, const std::string& labels, T& item);
  std::string name_, help_, type_;
  std::vector<double> bounds_;
  std::mutex mu_;
  std::map<std::string, std::unique_ptr<T>> items_;
};

using Counter = std::atomic<uint64_t>;

template <>
inline std::unique_ptr<Counter> Family<Counter>::make() {
  return std::make_unique<Counter>(0);
}
template <>
inline void Family<Counter>::render_one(std::ostringstream& o, const std::string& labels, Counter& c) {
  o << name_ << "{" << labels << "} " << c.load(std::memory_order_relaxed) << "\n";
}
template <>
inline std::unique_ptr<Histogram> Family<Histogram>::make() {
  return std::make_unique<Histogram>(bounds_);
}
template <>
inline void Family<Histogram>::render_one(std::ostringstream& o, const std::string& labels, Histogram& h) {
  h.render(o, name_, labels);
}

inline std::string lbl(std::initializer_list<std::pair<const char*, std::string>> kv) {
  std::string s;
  for (auto& [k, v] : kv) {
    if (!s.empty()) s += ",";
    s += k;
    s += "=\"";
    for (char c : v) {
      if (c == '"' || c == '\\') s += '\\';
      if (c == '\n') {
        s += "\\n";
        continue;
      }
      s += c;
    }
    s += "\"";
  }
  return s;
}

}  // namespace vc
