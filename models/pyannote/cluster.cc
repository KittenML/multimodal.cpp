#include "cluster.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <thread>

namespace mm_pyannote {

std::vector<double> Plda::transform(std::span<const float> embeddings, size_t n) const {
  std::vector<double> out(n * kPlda);
  std::vector<double> x(kDimension), y(kPlda);
  for (size_t i = 0; i < n; ++i) {
    // sqrt(128) * unit(sqrt(256) * unit(e - mean1) @ lda - mean2), then (. - mean) @ axes^T
    double norm = 0;
    for (int d = 0; d < kDimension; ++d) {
      x[d] = embeddings[i * kDimension + d] - mean1[d];
      norm += x[d] * x[d];
    }
    const double first = std::sqrt(static_cast<double>(kDimension)) / std::sqrt(norm);
    for (double& v : x) v *= first;
    std::fill(y.begin(), y.end(), 0.0);
    for (int d = 0; d < kDimension; ++d) {
      for (int k = 0; k < kPlda; ++k) y[k] += x[d] * lda[static_cast<size_t>(d) * kPlda + k];
    }
    norm = 0;
    for (int k = 0; k < kPlda; ++k) {
      y[k] -= mean2[k];
      norm += y[k] * y[k];
    }
    const double second = std::sqrt(static_cast<double>(kPlda)) / std::sqrt(norm);
    for (int k = 0; k < kPlda; ++k) y[k] = y[k] * second - mean[k];
    for (int a = 0; a < kPlda; ++a) {
      double sum = 0;
      for (int k = 0; k < kPlda; ++k) sum += y[k] * axes[static_cast<size_t>(a) * kPlda + k];
      out[i * kPlda + a] = sum;
    }
  }
  return out;
}

namespace {

// Runs f(first, step) on `threads` threads, for loops over triangles that split evenly by taking every step-th row.
template <class F>
void interleaved(int threads, F&& f) {
  std::vector<std::thread> helpers;
  for (int i = 1; i < threads; ++i) helpers.emplace_back([&, i] { f(i, threads); });
  f(0, threads);
  for (auto& helper : helpers) helper.join();
}

}  // namespace

std::vector<int> centroid_linkage(std::span<const double> x, size_t n, size_t dim, double threshold, int threads,
                                  const std::function<bool()>& stop) {
  std::vector<int> labels(n, 0);
  if (n < 2) return labels;
  // Squared distances of the pairs i < j, row after row.
  std::vector<double> distances(n * (n - 1) / 2);
  const auto at = [&](size_t i, size_t j) -> double& {
    if (i > j) std::swap(i, j);
    return distances[i * (2 * n - i - 1) / 2 + (j - i - 1)];
  };
  interleaved(n > 512 ? threads : 1, [&](int first, int step) {
    for (size_t i = static_cast<size_t>(first); i < n; i += static_cast<size_t>(step)) {
      for (size_t j = i + 1; j < n; ++j) {
        double sum = 0;
        for (size_t d = 0; d < dim; ++d) {
          const double delta = x[i * dim + d] - x[j * dim + d];
          sum += delta * delta;
        }
        at(i, j) = sum;
      }
    }
  });

  // Each cluster sits in one of the n slots. nearest[i] is the closest slot after i.
  struct Node {
    int left = -1, right = -1;
    double height = 0;  // the largest merge distance below and including this node
  };
  std::vector<Node> nodes(n);
  std::vector<int> node(n);
  std::iota(node.begin(), node.end(), 0);
  std::vector<double> size(n, 1);
  std::vector<char> alive(n, 1);
  std::vector<size_t> nearest(n, n);
  std::vector<double> best(n, std::numeric_limits<double>::infinity());
  const auto search = [&](size_t i) {
    nearest[i] = n;
    best[i] = std::numeric_limits<double>::infinity();
    for (size_t j = i + 1; j < n; ++j) {
      if (alive[j] && at(i, j) < best[i]) best[i] = at(i, j), nearest[i] = j;
    }
  };
  for (size_t i = 0; i < n; ++i) search(i);

  for (size_t merged = 0; merged + 1 < n; ++merged) {
    if (!(merged & 63) && stop()) return std::vector<int>(n, 0);
    size_t a = n;
    for (size_t i = 0; i < n; ++i) {
      if (alive[i] && nearest[i] < n && (a == n || best[i] < best[a])) a = i;
    }
    const size_t b = nearest[a];
    const double between = best[a];
    const double na = size[a], nb = size[b], total = na + nb;
    // As scipy's linkage matrix lists them: the smaller node id first.
    nodes.push_back({std::min(node[a], node[b]), std::max(node[a], node[b]),
                     std::max({std::sqrt(std::max(between, 0.0)), nodes[node[a]].height, nodes[node[b]].height})});
    // The union takes b's slot (the later one), so that every earlier row still looks forward to it.
    alive[a] = 0;
    for (size_t k = 0; k < n; ++k) {
      if (!alive[k] || k == b) continue;
      at(k, b) = (na * at(k, a) + nb * at(k, b)) / total - na * nb * between / (total * total);
    }
    size[b] = total;
    node[b] = static_cast<int>(nodes.size() - 1);
    for (size_t k = 0; k < n; ++k) {
      if (!alive[k]) continue;
      if (k == b || nearest[k] == a || nearest[k] == b) search(k);
      else if (k < b && at(k, b) < best[k]) best[k] = at(k, b), nearest[k] = b;
    }
  }

  // The flat clusters of fcluster(criterion="distance"), numbered as scipy numbers them, which decides between speakers
  // who tie later on. Centroid merges can be closer than the merges under them, so a subtree is one cluster only if all
  // of it is. scipy walks down from the root: merged children first, left then right, and then the single points.
  struct Visit {
    int node;
    int next = 0;       // the child to go down next
    bool mine = false;  // this node is the whole of its cluster
  };
  std::vector<Visit> path{{static_cast<int>(nodes.size() - 1)}};
  int cluster = -1, leader = -1;
  while (!path.empty()) {
    Visit& at = path.back();
    const Node& top = nodes[at.node];
    if (at.next == 0 && leader < 0 && top.height <= threshold) leader = at.node, at.mine = true, ++cluster;
    if (at.next < 2) {
      const int child = at.next++ ? top.right : top.left;
      if (nodes[child].left >= 0) path.push_back({child});  // `at` is not used after this
      continue;
    }
    for (const int child : {top.left, top.right}) {
      if (nodes[child].left >= 0) continue;
      if (leader < 0) ++cluster;
      labels[child] = cluster;
    }
    if (at.mine) leader = -1;
    path.pop_back();
  }
  return labels;
}

std::vector<double> vbx(std::span<const int> initial, std::span<const double> features, size_t n,
                        std::span<const double> phi, double fa, double fb, std::vector<double>* priors) {
  constexpr int kIterations = 20;
  constexpr double kSmoothing = 7.0, kEpsilon = 1e-4;
  const size_t d = phi.size(), s = static_cast<size_t>(*std::max_element(initial.begin(), initial.end()) + 1);

  std::vector<double> gamma(n * s);
  const double on = std::exp(kSmoothing), total = on + static_cast<double>(s - 1);  // softmax of the one-hot start
  for (size_t t = 0; t < n; ++t) {
    for (size_t k = 0; k < s; ++k) gamma[t * s + k] = (static_cast<size_t>(initial[t]) == k ? on : 1.0) / total;
  }
  std::vector<double> pi(s, 1.0 / static_cast<double>(s));
  std::vector<double> rho(n * d), g(n);
  for (size_t t = 0; t < n; ++t) {
    double square = 0;
    for (size_t k = 0; k < d; ++k) {
      square += features[t * d + k] * features[t * d + k];
      rho[t * d + k] = features[t * d + k] * std::sqrt(phi[k]);
    }
    g[t] = -0.5 * (square + static_cast<double>(d) * std::log(2 * 3.14159265358979323846));
  }

  std::vector<double> inverse(s * d), alpha(s * d), log_p(s), offset(s);
  double previous = 0;
  for (int iteration = 0; iteration < kIterations; ++iteration) {
    // The speakers' models (equations 17 and 16 of the VBx paper).
    std::fill(alpha.begin(), alpha.end(), 0.0);
    std::vector<double> mass(s, 0);
    for (size_t t = 0; t < n; ++t) {
      for (size_t k = 0; k < s; ++k) {
        const double weight = gamma[t * s + k];
        mass[k] += weight;
        for (size_t j = 0; j < d; ++j) alpha[k * d + j] += weight * rho[t * d + j];
      }
    }
    double penalty = 0;
    for (size_t k = 0; k < s; ++k) {
      double dot = 0;
      for (size_t j = 0; j < d; ++j) {
        const double l = 1.0 / (1 + fa / fb * mass[k] * phi[j]);
        inverse[k * d + j] = l;
        alpha[k * d + j] *= fa / fb * l;
        const double a2 = alpha[k * d + j] * alpha[k * d + j];
        dot += (l + a2) * phi[j];
        penalty += std::log(l) - l - a2 + 1;
      }
      offset[k] = 0.5 * dot;
    }
    // The responsibilities (equation 23) and the bound they reach (equation 25).
    double bound = 0;
    std::vector<double> sums(s, 0);
    for (size_t t = 0; t < n; ++t) {
      double top = -std::numeric_limits<double>::infinity();
      for (size_t k = 0; k < s; ++k) {
        double dot = 0;
        for (size_t j = 0; j < d; ++j) dot += rho[t * d + j] * alpha[k * d + j];
        log_p[k] = fa * (dot - offset[k] + g[t]) + std::log(pi[k] + 1e-8);
        top = std::max(top, log_p[k]);
      }
      double sum = 0;
      for (size_t k = 0; k < s; ++k) sum += std::exp(log_p[k] - top);
      const double marginal = top + std::log(sum);
      bound += marginal;
      for (size_t k = 0; k < s; ++k) {
        gamma[t * s + k] = std::exp(log_p[k] - marginal);
        sums[k] += gamma[t * s + k];
      }
    }
    const double all = std::accumulate(sums.begin(), sums.end(), 0.0);
    for (size_t k = 0; k < s; ++k) pi[k] = sums[k] / all;
    bound += fb * 0.5 * penalty;
    if (iteration > 0 && bound - previous < kEpsilon) break;
    previous = bound;
  }
  *priors = std::move(pi);
  return gamma;
}

std::vector<int> kmeans(std::span<const double> x, size_t n, size_t dim, int k) {
  std::mt19937 engine(42);
  const auto uniform = [&] { return static_cast<double>(engine()) / 4294967296.0; };
  const auto square = [&](const double* a, const double* b) {
    double sum = 0;
    for (size_t d = 0; d < dim; ++d) sum += (a[d] - b[d]) * (a[d] - b[d]);
    return sum;
  };
  std::vector<int> labels(n, 0), result(n, 0);
  double lowest = std::numeric_limits<double>::infinity();
  for (int run = 0; run < 3; ++run) {
    std::vector<double> centres;
    const size_t first = std::min(n - 1, static_cast<size_t>(uniform() * static_cast<double>(n)));
    centres.insert(centres.end(), x.begin() + static_cast<ptrdiff_t>(first * dim),
                   x.begin() + static_cast<ptrdiff_t>((first + 1) * dim));
    std::vector<double> nearest(n, std::numeric_limits<double>::infinity());
    for (int c = 1; c < k; ++c) {
      double total = 0;
      for (size_t i = 0; i < n; ++i) {
        nearest[i] = std::min(nearest[i], square(&x[i * dim], &centres[(c - 1) * dim]));
        total += nearest[i];
      }
      double aim = uniform() * total;
      size_t pick = n - 1;
      for (size_t i = 0; i < n; ++i) {
        if ((aim -= nearest[i]) <= 0) {
          pick = i;
          break;
        }
      }
      centres.insert(centres.end(), x.begin() + static_cast<ptrdiff_t>(pick * dim),
                     x.begin() + static_cast<ptrdiff_t>((pick + 1) * dim));
    }
    double inertia = 0;
    for (int iteration = 0; iteration < 300; ++iteration) {
      bool moved = false;
      inertia = 0;
      for (size_t i = 0; i < n; ++i) {
        int best = 0;
        double distance = std::numeric_limits<double>::infinity();
        for (int c = 0; c < k; ++c) {
          const double d = square(&x[i * dim], &centres[c * dim]);
          if (d < distance) distance = d, best = c;
        }
        moved |= labels[i] != best;
        labels[i] = best;
        inertia += distance;
      }
      std::vector<double> sums(centres.size(), 0), counts(k, 0);
      for (size_t i = 0; i < n; ++i) {
        ++counts[labels[i]];
        for (size_t d = 0; d < dim; ++d) sums[labels[i] * dim + d] += x[i * dim + d];
      }
      for (int c = 0; c < k; ++c) {
        if (counts[c] == 0) continue;
        for (size_t d = 0; d < dim; ++d) centres[c * dim + d] = sums[c * dim + d] / counts[c];
      }
      if (!moved && iteration) break;
    }
    if (inertia < lowest) lowest = inertia, result = labels;
  }
  return result;
}

void assign(const double* scores, int speakers, int clusters, int* out) {
  // Over the clusters one by one, the best total for each set of speakers already given a cluster.
  const int sets = 1 << speakers, wanted = std::min(speakers, clusters);
  constexpr double kNone = -std::numeric_limits<double>::infinity();
  std::vector<double> best(sets, kNone), next;
  best[0] = 0;
  std::vector<int8_t> choice(static_cast<size_t>(clusters) * sets, -1);  // the speaker this cluster went to
  for (int c = 0; c < clusters; ++c) {
    next = best;  // this cluster left unused
    for (int set = 0; set < sets; ++set) {
      if (best[set] == kNone) continue;
      for (int s = 0; s < speakers; ++s) {
        if (set & (1 << s)) continue;
        const double total = best[set] + scores[s * clusters + c];
        if (total > next[set | (1 << s)]) {
          next[set | (1 << s)] = total;
          choice[static_cast<size_t>(c) * sets + (set | (1 << s))] = static_cast<int8_t>(s);
        }
      }
    }
    best = next;
  }
  int end = 0;
  double top = kNone;
  for (int set = 0; set < sets; ++set) {
    int given = 0;
    for (int s = 0; s < speakers; ++s) given += set >> s & 1;
    if (given == wanted && best[set] > top) top = best[set], end = set;
  }
  std::fill_n(out, speakers, -2);
  for (int c = clusters - 1; c >= 0; --c) {
    const int s = choice[static_cast<size_t>(c) * sets + end];
    if (s < 0) continue;
    out[s] = c;
    end &= ~(1 << s);
  }
}

}  // namespace mm_pyannote
