// UMAP and HDBSCAN translated from umap-learn and hdbscan (both BSD-3-Clause); the merging of small and close clusters
// (PAHC) and of windows into turns follows WeSpeaker (Apache-2.0). See NOTICE.
#include "cluster.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <numbers>
#include <numeric>
#include <queue>
#include <random>
#include <tuple>
#include <utility>

namespace mm_wespeaker {
namespace {

// UMAP(metric="cosine", n_neighbors=16, min_dist=0.05, n_components=min(32, n - 2)) with its defaults.
constexpr size_t kNeighbors = 16, kComponents = 32;
constexpr double kA = 1.7502249630984574, kB = 0.8420553922927806;  // find_ab_params(spread=1, min_dist=0.05)
constexpr int kNegatives = 5;
// HDBSCAN(min_cluster_size=4, allow_single_cluster=True), then PAHC(merge_cutoff=0.3, min_cluster_size=3).
constexpr size_t kMinCluster = 4, kKeptCluster = 3;
constexpr double kMergeCutoff = 0.3;

struct Edge {
  int to;
  float weight;
};
using Graph = std::vector<std::vector<Edge>>;  // symmetric, each row in order of `to`

// std::mt19937 gives the same stream everywhere; the standard distributions do not.
class Random {
 public:
  double uniform() { return static_cast<double>(engine_()) / 4294967296.0; }  // [0, 1)
  double normal() {
    const double radius = std::sqrt(-2.0 * std::log(1.0 - uniform()));
    return radius * std::cos(2.0 * std::numbers::pi * uniform());
  }
  uint32_t next() { return engine_(); }

 private:
  std::mt19937 engine_{2023};  // the publisher's random_state
};

float dot(const float* a, const float* b, size_t n) {
  float parts[8] = {};  // separate sums, which the compiler can put in one vector register
  size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    for (size_t k = 0; k < 8; ++k) parts[k] += a[i + k] * b[i + k];
  }
  float sum = 0;
  for (float part : parts) sum += part;
  for (; i < n; ++i) sum += a[i] * b[i];
  return sum;
}

std::vector<float> unit_rows(std::span<const float> x, size_t n, size_t dim) {
  std::vector<float> out(x.begin(), x.end());
  for (size_t i = 0; i < n; ++i) {
    float* row = out.data() + i * dim;
    const float length = std::sqrt(dot(row, row, dim));
    if (length > 0) {
      for (size_t k = 0; k < dim; ++k) row[k] /= length;
    }
  }
  return out;
}

// UMAP's fuzzy simplicial set over the exact nearest neighbours, itself included among them.
Graph neighbor_graph(const std::vector<float>& unit, size_t n, size_t dim, const std::function<bool()>& stop) {
  const size_t k = std::min(kNeighbors, n - 1);
  std::vector<int> index(n * k);
  std::vector<float> distance(n * k);
  std::vector<std::pair<float, int>> row(n);
  for (size_t i = 0; i < n && !stop(); ++i) {
    for (size_t j = 0; j < n; ++j) {
      const float d = i == j ? -1.f : std::clamp(1.f - dot(&unit[i * dim], &unit[j * dim], dim), 0.f, 2.f);
      row[j] = {d, static_cast<int>(j)};  // -1 puts the point itself first
    }
    std::partial_sort(row.begin(), row.begin() + k, row.end());
    for (size_t j = 0; j < k; ++j) {
      index[i * k + j] = row[j].second;
      distance[i * k + j] = std::max(row[j].first, 0.f);
    }
  }
  const double mean_all = std::accumulate(distance.begin(), distance.end(), 0.0) / static_cast<double>(distance.size());
  const double target = std::log2(static_cast<double>(k));

  std::vector<std::map<int, float>> directed(n);
  for (size_t i = 0; i < n; ++i) {
    const float* d = &distance[i * k];
    float rho = 0;  // the distance to the nearest other point
    for (size_t j = 0; j < k; ++j) {
      if (d[j] > 0) {
        rho = d[j];
        break;
      }
    }
    // smooth_knn_dist: the bandwidth at which the memberships add up to log2(k).
    double low = 0, high = std::numeric_limits<double>::infinity(), sigma = 1;
    for (int step = 0; step < 64; ++step) {
      double sum = 0;
      for (size_t j = 1; j < k; ++j) {
        const double beyond = double(d[j]) - rho;
        sum += beyond > 0 ? std::exp(-beyond / sigma) : 1.0;
      }
      if (std::abs(sum - target) < 1e-5) break;
      if (sum > target) {
        high = sigma;
        sigma = (low + high) / 2;
      } else {
        low = sigma;
        sigma = std::isinf(high) ? sigma * 2 : (low + high) / 2;
      }
    }
    const double mean = rho > 0 ? std::accumulate(d, d + k, 0.0) / static_cast<double>(k) : mean_all;
    sigma = std::max(sigma, 1e-3 * mean);
    for (size_t j = 0; j < k; ++j) {
      const int to = index[i * k + j];
      if (to == static_cast<int>(i)) continue;
      const double beyond = double(d[j]) - rho;
      directed[i][to] = beyond <= 0 || sigma == 0 ? 1.f : static_cast<float>(std::exp(-beyond / sigma));
    }
  }

  // The fuzzy union of the two directions: a + b - a * b.
  std::vector<std::map<int, float>> both(n);
  for (size_t i = 0; i < n; ++i) {
    for (const auto& [to, a] : directed[i]) {
      const auto back = directed[static_cast<size_t>(to)].find(static_cast<int>(i));
      const float b = back == directed[static_cast<size_t>(to)].end() ? 0.f : back->second;
      const float weight = a + b - a * b;
      if (weight <= 0) continue;
      both[i][to] = weight;
      both[static_cast<size_t>(to)][static_cast<int>(i)] = weight;
    }
  }
  Graph graph(n);
  for (size_t i = 0; i < n; ++i) {
    for (const auto& [to, weight] : both[i]) graph[i].push_back({to, weight});
  }
  return graph;
}

// Eigenvalues and vectors (in the columns of v) of the symmetric m x m matrix a, by cyclic Jacobi rotations.
void jacobi(std::vector<double>& a, std::vector<double>& v, size_t m) {
  v.assign(m * m, 0);
  for (size_t i = 0; i < m; ++i) v[i * m + i] = 1;
  for (int sweep = 0; sweep < 30; ++sweep) {
    double off = 0, diagonal = 0;
    for (size_t i = 0; i < m; ++i) {
      diagonal += a[i * m + i] * a[i * m + i];
      for (size_t j = i + 1; j < m; ++j) off += a[i * m + j] * a[i * m + j];
    }
    if (off <= 1e-22 * diagonal) break;
    for (size_t p = 0; p < m; ++p) {
      for (size_t q = p + 1; q < m; ++q) {
        const double apq = a[p * m + q];
        if (std::abs(apq) < 1e-15) continue;
        const double theta = (a[q * m + q] - a[p * m + p]) / (2 * apq);
        const double t = std::copysign(1.0, theta) / (std::abs(theta) + std::sqrt(theta * theta + 1));
        const double c = 1 / std::sqrt(t * t + 1), s = t * c;
        for (size_t i = 0; i < m; ++i) {
          const double ip = a[i * m + p], iq = a[i * m + q];
          a[i * m + p] = c * ip - s * iq;
          a[i * m + q] = s * ip + c * iq;
        }
        for (size_t i = 0; i < m; ++i) {
          const double pi = a[p * m + i], qi = a[q * m + i];
          a[p * m + i] = c * pi - s * qi;
          a[q * m + i] = s * pi + c * qi;
          const double vp = v[i * m + p], vq = v[i * m + q];
          v[i * m + p] = c * vp - s * vq;
          v[i * m + q] = s * vp + c * vq;
        }
      }
    }
  }
}

// The spectral layout of one connected graph: the eigenvectors of its normalised Laplacian after the constant one,
// which are those of D^-1/2 W D^-1/2 with the largest eigenvalues. Lanczos, keeping every vector orthogonal.
std::vector<double> spectral(const Graph& graph, size_t dim, Random& random) {
  const size_t n = graph.size(), m = std::min(n, std::max<size_t>(4 * (dim + 1), 200));
  std::vector<double> scale(n);
  for (size_t i = 0; i < n; ++i) {
    double degree = 0;
    for (const Edge& e : graph[i]) degree += e.weight;
    scale[i] = 1 / std::sqrt(degree);
  }
  std::vector<std::vector<double>> basis;
  std::vector<double> t(m * m, 0), w(n);
  const auto orthogonalize = [&](std::vector<double>& x) {
    for (int pass = 0; pass < 2; ++pass) {
      for (const auto& q : basis) {
        const double along = std::inner_product(x.begin(), x.end(), q.begin(), 0.0);
        for (size_t i = 0; i < n; ++i) x[i] -= along * q[i];
      }
    }
    return std::sqrt(std::inner_product(x.begin(), x.end(), x.begin(), 0.0));
  };
  const auto fresh = [&] {
    std::vector<double> x(n);
    for (double& value : x) value = random.uniform() - 0.5;
    const double length = orthogonalize(x);
    for (double& value : x) value /= length;
    return x;
  };
  basis.push_back(fresh());
  for (size_t j = 0; j < m; ++j) {
    const std::vector<double>& q = basis[j];
    for (size_t i = 0; i < n; ++i) {
      double sum = 0;
      for (const Edge& e : graph[i]) sum += double(e.weight) * scale[static_cast<size_t>(e.to)] * q[static_cast<size_t>(e.to)];
      w[i] = scale[i] * sum;
    }
    t[j * m + j] = std::inner_product(w.begin(), w.end(), q.begin(), 0.0);
    if (j + 1 == m) break;
    const double length = orthogonalize(w);
    if (length > 1e-10) {
      t[j * m + j + 1] = t[(j + 1) * m + j] = length;
      for (double& value : w) value /= length;
      basis.push_back(w);
    } else {
      basis.push_back(fresh());  // an invariant subspace: carry on outside it
    }
  }
  std::vector<double> v;
  jacobi(t, v, m);
  std::vector<size_t> order(m);
  std::iota(order.begin(), order.end(), size_t{0});
  std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return t[a * m + a] > t[b * m + b]; });
  std::vector<double> layout(n * dim, 0);
  for (size_t d = 0; d < dim && d + 1 < m; ++d) {
    const size_t column = order[d + 1];
    for (size_t j = 0; j < m; ++j) {
      const double weight = v[j * m + column];
      for (size_t i = 0; i < n; ++i) layout[i * dim + d] += weight * basis[j][i];
    }
  }
  return layout;
}

std::vector<std::vector<int>> components(const Graph& graph) {
  std::vector<std::vector<int>> found;
  std::vector<bool> seen(graph.size(), false);
  for (size_t first = 0; first < graph.size(); ++first) {
    if (seen[first]) continue;
    std::vector<int> part{static_cast<int>(first)};
    seen[first] = true;
    for (size_t next = 0; next < part.size(); ++next) {
      for (const Edge& e : graph[static_cast<size_t>(part[next])]) {
        if (!seen[static_cast<size_t>(e.to)]) {
          seen[static_cast<size_t>(e.to)] = true;
          part.push_back(e.to);
        }
      }
    }
    std::sort(part.begin(), part.end());
    found.push_back(std::move(part));
  }
  return found;
}

// UMAP's starting points: the spectral layout, of each component on its own where there are several, spread to [0, 10].
std::vector<float> initial_layout(const Graph& graph, size_t dim, Random& random) {
  const size_t n = graph.size();
  std::vector<double> at(n * dim, 0);
  const auto parts = components(graph);
  if (parts.size() == 1) {
    at = spectral(graph, dim, random);
  } else {
    // multi_component_layout: component c sits at +e or -e of one axis, about its own small layout. Beyond 2 * dim
    // components, which takes over a thousand windows, the publisher embeds their centroids; here they are moved out.
    const size_t axes = std::min((parts.size() + 1) / 2, dim);
    const double range = parts.size() == 2 ? 1.0 : std::numbers::sqrt2 / 2;
    std::vector<int> position(n);
    for (size_t c = 0; c < parts.size(); ++c) {
      const auto& part = parts[c];
      std::vector<double> own;
      if (part.size() < 2 * dim || part.size() <= dim + 1) {
        own.resize(part.size() * dim);
        for (double& value : own) value = (2 * random.uniform() - 1) * range;
      } else {
        for (size_t i = 0; i < part.size(); ++i) position[static_cast<size_t>(part[i])] = static_cast<int>(i);
        Graph inside(part.size());
        for (size_t i = 0; i < part.size(); ++i) {
          for (const Edge& e : graph[static_cast<size_t>(part[i])]) {
            inside[i].push_back({position[static_cast<size_t>(e.to)], e.weight});
          }
        }
        own = spectral(inside, dim, random);
        double largest = 0;
        for (double value : own) largest = std::max(largest, std::abs(value));
        for (double& value : own) value *= range / largest;
      }
      const size_t axis = c % (2 * axes);
      const double centre = (axis < axes ? 1.0 : -1.0) * static_cast<double>(1 + c / (2 * axes));
      for (size_t i = 0; i < part.size(); ++i) {
        for (size_t d = 0; d < dim; ++d) at[static_cast<size_t>(part[i]) * dim + d] = own[i * dim + d];
        at[static_cast<size_t>(part[i]) * dim + axis % axes] += centre;
      }
    }
  }
  double largest = 0;
  for (double value : at) largest = std::max(largest, std::abs(value));
  std::vector<float> out(n * dim);
  for (size_t i = 0; i < out.size(); ++i) {
    out[i] = static_cast<float>(at[i] * (10 / largest)) + static_cast<float>(1e-4 * random.normal());
  }
  for (size_t d = 0; d < dim; ++d) {
    float low = out[d], high = out[d];
    for (size_t i = 0; i < n; ++i) {
      low = std::min(low, out[i * dim + d]);
      high = std::max(high, out[i * dim + d]);
    }
    const float width = high > low ? high - low : 1.f;
    for (size_t i = 0; i < n; ++i) out[i * dim + d] = 10.f * (out[i * dim + d] - low) / width;
  }
  return out;
}

float squared_distance(const float* a, const float* b, size_t n) {
  float sum = 0;
  for (size_t i = 0; i < n; ++i) sum += (a[i] - b[i]) * (a[i] - b[i]);
  return sum;
}

float clip(float gradient) { return std::clamp(gradient, -4.f, 4.f); }

// optimize_layout_euclidean: an edge is drawn together as often as its weight says, and each time its first point is
// pushed from kNegatives points picked at random.
void optimize(std::vector<float>& at, size_t dim, const Graph& graph, int epochs, Random& random,
              const std::function<bool()>& stop) {
  const size_t n = graph.size();
  struct Sampled {
    int head, tail;
    double every, next, next_negative;
  };
  double heaviest = 0;
  for (const auto& row : graph) {
    for (const Edge& e : row) heaviest = std::max<double>(heaviest, e.weight);
  }
  std::vector<Sampled> edges;
  for (size_t i = 0; i < n; ++i) {
    for (const Edge& e : graph[i]) {
      const double every = heaviest / e.weight;
      edges.push_back({static_cast<int>(i), e.to, every, every, every / kNegatives});
    }
  }
  int64_t state[3] = {random.next() & 0x7fffffff, random.next() & 0x7fffffff, random.next() & 0x7fffffff};
  const auto tau = [&state] {  // UMAP's tau_rand_int
    state[0] = (((state[0] & 4294967294LL) << 12) & 0xffffffffLL) ^ ((((state[0] << 13) & 0xffffffffLL) ^ state[0]) >> 19);
    state[1] = (((state[1] & 4294967288LL) << 4) & 0xffffffffLL) ^ ((((state[1] << 2) & 0xffffffffLL) ^ state[1]) >> 25);
    state[2] = (((state[2] & 4294967280LL) << 17) & 0xffffffffLL) ^ ((((state[2] << 3) & 0xffffffffLL) ^ state[2]) >> 11);
    return static_cast<uint32_t>(state[0] ^ state[1] ^ state[2]);
  };
  constexpr float a = static_cast<float>(kA), b = static_cast<float>(kB);
  float alpha = 1;
  for (int epoch = 0; epoch < epochs && !stop(); ++epoch) {
    for (Sampled& e : edges) {
      if (e.next > epoch) continue;
      float* from = &at[static_cast<size_t>(e.head) * dim];
      float* to = &at[static_cast<size_t>(e.tail) * dim];
      const float near = squared_distance(from, to, dim);
      if (near > 0) {
        const float power = std::pow(near, b);
        const float pull = -2 * a * b * (power / near) / (a * power + 1);
        for (size_t d = 0; d < dim; ++d) {
          const float step = clip(pull * (from[d] - to[d])) * alpha;
          from[d] += step;
          to[d] -= step;
        }
      }
      e.next += e.every;
      const int negatives = static_cast<int>((epoch - e.next_negative) / (e.every / kNegatives));
      for (int p = 0; p < negatives; ++p) {
        const int64_t signed_pick = static_cast<int32_t>(tau());
        const int64_t count = static_cast<int64_t>(n);
        const size_t other = static_cast<size_t>(((signed_pick % count) + count) % count);
        const float* away = &at[other * dim];
        const float far = squared_distance(from, away, dim);
        if (far <= 0) continue;
        const float push = 2 * b / ((0.001f + far) * (a * std::pow(far, b) + 1));
        for (size_t d = 0; d < dim; ++d) from[d] += clip(push * (from[d] - away[d])) * alpha;
      }
      if (negatives > 0) e.next_negative += negatives * (e.every / kNegatives);
    }
    alpha = 1.f - static_cast<float>(epoch) / static_cast<float>(epochs);
  }
}

std::vector<float> umap(const std::vector<float>& unit, size_t n, size_t dim, size_t out_dim,
                        const std::function<bool()>& stop) {
  Random random;
  Graph graph = neighbor_graph(unit, n, dim, stop);
  if (stop()) return {};
  const int epochs = n <= 10000 ? 500 : 200;
  float heaviest = 0;
  for (const auto& row : graph) {
    for (const Edge& e : row) heaviest = std::max(heaviest, e.weight);
  }
  for (auto& row : graph) {
    std::erase_if(row, [&](const Edge& e) { return e.weight < heaviest / static_cast<float>(epochs); });
  }
  std::vector<float> at = initial_layout(graph, out_dim, random);
  optimize(at, out_dim, graph, epochs, random, stop);
  return at;
}

// HDBSCAN: single linkage over mutual reachability distances, condensed to clusters of at least kMinCluster points,
// and the most stable of them ("excess of mass"), where one cluster for everything is allowed. -1 is noise.
std::vector<int> hdbscan(const std::vector<float>& x, size_t n, size_t dim) {
  const auto distance = [&](size_t i, size_t j) {
    return std::sqrt(static_cast<double>(squared_distance(&x[i * dim], &x[j * dim], dim)));
  };
  const size_t samples = std::min(n - 1, kMinCluster);
  std::vector<double> core(n), row(n);
  for (size_t i = 0; i < n; ++i) {
    for (size_t j = 0; j < n; ++j) row[j] = distance(i, j);
    std::nth_element(row.begin(), row.begin() + samples, row.end());  // the point itself is the smallest
    core[i] = row[samples];
  }

  // Prim's minimum spanning tree.
  struct Link {
    double length;
    int a, b;
  };
  std::vector<Link> links;
  std::vector<double> best(n, std::numeric_limits<double>::infinity());
  std::vector<int> from(n, 0);
  std::vector<bool> in(n, false);
  size_t current = 0;
  for (size_t added = 1; added < n; ++added) {
    in[current] = true;
    size_t next = 0;
    double shortest = std::numeric_limits<double>::infinity();
    for (size_t j = 0; j < n; ++j) {
      if (in[j]) continue;
      const double reach = std::max({core[current], core[j], distance(current, j)});
      if (reach < best[j]) {
        best[j] = reach;
        from[j] = static_cast<int>(current);
      }
      if (best[j] <= shortest) {
        shortest = best[j];
        next = j;
      }
    }
    links.push_back({shortest, from[next], static_cast<int>(next)});
    current = next;
  }
  std::stable_sort(links.begin(), links.end(), [](const Link& l, const Link& r) { return l.length < r.length; });

  // The single linkage tree: node n + i joins two earlier nodes.
  struct Merge {
    int left, right;
    double length;
    size_t size;
  };
  std::vector<Merge> tree;
  std::vector<int> parent(2 * n - 1);
  std::iota(parent.begin(), parent.end(), 0);
  const auto find = [&parent](int x) {
    while (parent[static_cast<size_t>(x)] != x) {
      x = parent[static_cast<size_t>(x)] = parent[static_cast<size_t>(parent[static_cast<size_t>(x)])];
    }
    return x;
  };
  const auto size_of = [&](int node) {
    return node < static_cast<int>(n) ? size_t{1} : tree[static_cast<size_t>(node) - n].size;
  };
  for (const Link& link : links) {
    const int a = find(link.a), b = find(link.b), node = static_cast<int>(n + tree.size());
    tree.push_back({a, b, link.length, size_of(a) + size_of(b)});
    parent[static_cast<size_t>(a)] = parent[static_cast<size_t>(b)] = node;
  }

  // condense_tree: walking down from the root, a split makes two clusters only if both sides are large enough.
  struct Row {
    int parent, child;
    double lambda;  // 1 / distance at which the child left the parent
    size_t size;
  };
  std::vector<Row> rows;
  const auto points_below = [&](int node, int cluster, double lambda) {
    std::vector<int> stack{node};
    while (!stack.empty()) {
      const int at = stack.back();
      stack.pop_back();
      if (at < static_cast<int>(n)) {
        rows.push_back({cluster, at, lambda, 1});
      } else {
        stack.push_back(tree[static_cast<size_t>(at) - n].right);
        stack.push_back(tree[static_cast<size_t>(at) - n].left);
      }
    }
  };
  const int root = static_cast<int>(n);  // cluster ids start here
  int next_cluster = root + 1;
  std::queue<std::pair<int, int>> open;  // tree node, the cluster it belongs to
  open.push({static_cast<int>(2 * n - 2), root});
  while (!open.empty()) {
    const auto [node, cluster] = open.front();
    open.pop();
    const Merge& merge = tree[static_cast<size_t>(node) - n];
    const double lambda = merge.length > 0 ? 1 / merge.length : 1e300;
    const bool left = size_of(merge.left) >= kMinCluster, right = size_of(merge.right) >= kMinCluster;
    for (const auto& [child, large, other] : {std::tuple{merge.left, left, right}, std::tuple{merge.right, right, left}}) {
      if (large && other) {
        rows.push_back({cluster, next_cluster, lambda, size_of(child)});
        if (child >= root) open.push({child, next_cluster});
        ++next_cluster;
      } else if (large) {
        if (child >= root) open.push({child, cluster});  // the same cluster, smaller
      } else {
        points_below(child, cluster, lambda);
      }
    }
  }

  const size_t clusters = static_cast<size_t>(next_cluster - root);
  std::vector<double> birth(clusters, 0), stability(clusters, 0);
  std::vector<int> above(clusters, -1);
  for (const Row& r : rows) {
    if (r.child >= root) {
      birth[static_cast<size_t>(r.child - root)] = r.lambda;
      above[static_cast<size_t>(r.child - root)] = r.parent - root;
    }
  }
  for (const Row& r : rows) {
    stability[static_cast<size_t>(r.parent - root)] += (r.lambda - birth[static_cast<size_t>(r.parent - root)]) * static_cast<double>(r.size);
  }
  // Excess of mass, from the leaves up: a cluster stands unless its children together are more stable.
  std::vector<bool> chosen(clusters, false);
  std::vector<double> below(clusters, 0);
  for (size_t c = clusters; c-- > 0;) {
    if (below[c] > stability[c]) {
      stability[c] = below[c];
    } else {
      chosen[c] = true;
    }
    if (above[c] >= 0) below[static_cast<size_t>(above[c])] += stability[c];
  }
  for (size_t c = 1; c < clusters; ++c) {  // parents come before children
    for (int up = above[c]; up >= 0; up = above[static_cast<size_t>(up)]) {
      if (chosen[static_cast<size_t>(up)]) {
        chosen[c] = false;
        break;
      }
    }
  }
  std::vector<int> name(clusters, -1);
  int count = 0;
  for (size_t c = 0; c < clusters; ++c) {
    if (chosen[c]) name[c] = count++;
  }
  double root_latest = 0;
  for (const Row& r : rows) {
    if (r.parent == root) root_latest = std::max(root_latest, r.lambda);
  }
  std::vector<int> labels(n, -1);
  for (const Row& r : rows) {
    if (r.child >= root) continue;
    int c = r.parent - root;
    while (c > 0 && !chosen[static_cast<size_t>(c)]) c = above[static_cast<size_t>(c)];
    if (c > 0) {
      labels[static_cast<size_t>(r.child)] = name[static_cast<size_t>(c)];
    } else if (chosen[0] && count == 1 && r.lambda >= root_latest) {
      labels[static_cast<size_t>(r.child)] = 0;
    }
  }
  return labels;
}

// PAHC: noise points become clusters of their own; the two clusters with the highest mean cosine similarity of their
// embeddings merge while it reaches the cutoff (HDBSCAN's clusters are never merged with each other); then clusters
// that are still small join the closest large one. The sum of the similarities of every pair of two clusters' members is
// the dot product of their sums of unit embeddings, so the memory grows with the number of windows, not with its square.
std::vector<int> pahc(const std::vector<int>& labels, const std::vector<float>& unit, size_t n, size_t dim,
                      const std::function<bool()>& stop) {
  struct Cluster {
    std::vector<int> members;
    std::vector<double> sum;
    bool named = false;  // holds one of HDBSCAN's clusters
    bool alive = true;
  };
  const int named = 1 + (labels.empty() ? -1 : *std::max_element(labels.begin(), labels.end()));
  std::vector<Cluster> clusters(static_cast<size_t>(named));
  const auto add = [&](Cluster& c, size_t i) {
    c.members.push_back(static_cast<int>(i));
    c.sum.resize(dim, 0);
    for (size_t k = 0; k < dim; ++k) c.sum[k] += unit[i * dim + k];
  };
  for (size_t i = 0; i < n; ++i) {
    if (labels[i] < 0) continue;
    clusters[static_cast<size_t>(labels[i])].named = true;
    add(clusters[static_cast<size_t>(labels[i])], i);
  }
  for (size_t i = 0; i < n; ++i) {
    if (labels[i] < 0) add(clusters.emplace_back(), i);
  }
  const auto similarity = [&](int i, int j) {
    const Cluster &a = clusters[static_cast<size_t>(i)], &b = clusters[static_cast<size_t>(j)];
    if (a.named && b.named) return -std::numeric_limits<double>::infinity();
    return std::inner_product(a.sum.begin(), a.sum.end(), b.sum.begin(), 0.0) /
           (static_cast<double>(a.members.size()) * static_cast<double>(b.members.size()));
  };
  // Each cluster waits with its closest earlier one. A cluster is never newer than the pairs it is offered for, so only a
  // partner that has merged away makes an entry stale.
  using Candidate = std::pair<double, std::pair<int, int>>;  // minus the similarity, so that the closest is first
  std::priority_queue<Candidate, std::vector<Candidate>, std::greater<>> heap;
  const auto offer = [&](int later) {
    double highest = -std::numeric_limits<double>::infinity();
    int partner = -1;
    for (int k = 0; k < later; ++k) {
      if (!clusters[static_cast<size_t>(k)].alive) continue;
      if (const double value = similarity(k, later); value > highest) {
        highest = value;
        partner = k;
      }
    }
    if (partner >= 0 && highest >= kMergeCutoff) heap.push({-highest, {partner, later}});
  };
  for (int j = 1; j < static_cast<int>(clusters.size()) && !stop(); ++j) offer(j);
  while (!heap.empty() && !stop()) {
    const auto [i, j] = heap.top().second;
    heap.pop();
    if (!clusters[static_cast<size_t>(j)].alive) continue;
    if (!clusters[static_cast<size_t>(i)].alive) {
      offer(j);
      continue;
    }
    Cluster joined = clusters[static_cast<size_t>(i)];
    joined.named |= clusters[static_cast<size_t>(j)].named;
    for (int member : clusters[static_cast<size_t>(j)].members) add(joined, static_cast<size_t>(member));
    const int next = static_cast<int>(clusters.size());
    clusters.push_back(std::move(joined));
    clusters[static_cast<size_t>(i)].alive = clusters[static_cast<size_t>(j)].alive = false;
    offer(next);
  }
  std::vector<int> large, small;
  for (int c = 0; c < static_cast<int>(clusters.size()); ++c) {
    if (!clusters[static_cast<size_t>(c)].alive) continue;
    (clusters[static_cast<size_t>(c)].members.size() < kKeptCluster ? small : large).push_back(c);
  }
  for (int i : small) {
    double closest = -std::numeric_limits<double>::infinity();
    int into = -1;
    for (int j : large) {
      // The publisher keeps the sums as they were before anything was absorbed, and divides by the sizes of now.
      const double mean = similarity(i, j);
      if (mean > closest) {
        closest = mean;
        into = j;
      }
    }
    if (into < 0 || closest < 0) continue;  // the publisher's absorb_cutoff is 0
    auto& members = clusters[static_cast<size_t>(into)].members;
    members.insert(members.end(), clusters[static_cast<size_t>(i)].members.begin(),
                   clusters[static_cast<size_t>(i)].members.end());
    clusters[static_cast<size_t>(i)].alive = false;
  }
  std::vector<int> out(n, -1);
  for (int c = 0; c < static_cast<int>(clusters.size()); ++c) {
    if (!clusters[static_cast<size_t>(c)].alive) continue;
    for (int member : clusters[static_cast<size_t>(c)].members) out[static_cast<size_t>(member)] = c;
  }
  std::map<int, int> renamed;
  for (int& label : out) label = renamed.try_emplace(label, static_cast<int>(renamed.size())).first->second;
  return out;
}

}  // namespace

std::vector<int> cluster_speakers(std::span<const float> embeddings, size_t n, size_t dim,
                                  const std::function<bool()>& stop) {
  if (n <= 2) return std::vector<int>(n, 0);
  const std::vector<float> unit = unit_rows(embeddings, n, dim);
  const size_t out_dim = std::min(kComponents, n - 2);
  const std::vector<float> at = umap(unit, n, dim, out_dim, stop);
  if (stop()) return std::vector<int>(n, 0);
  const std::vector<int> found = hdbscan(at, n, out_dim);
  return pahc(found, unit, n, dim, stop);
}

std::vector<Turn> merge_turns(std::span<const Turn> windows) {
  std::vector<Turn> turns;
  if (windows.empty()) return turns;
  Turn open = windows[0];
  for (const Turn& next : windows.subspan(1)) {
    if (next.begin <= open.end && next.speaker == open.speaker) {
      open.end = next.end;
    } else if (next.begin > open.end) {
      turns.push_back(open);
      open = next;
    } else {
      const double pivot = (next.begin + open.end) / 2.0;
      turns.push_back({open.begin, pivot, open.speaker});
      open = {pivot, next.end, next.speaker};
    }
  }
  turns.push_back({open.begin, windows.back().end, open.speaker});
  return turns;
}

}  // namespace mm_wespeaker
