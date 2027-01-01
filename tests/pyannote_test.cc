// The speaker clustering of models/pyannote against slow reference versions of the same steps, on made-up points.
#include "../models/pyannote/cluster.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <numeric>
#include <random>
#include <vector>

namespace {

int failures = 0;

void require(bool ok, const char* what) {
  if (!ok) std::fprintf(stderr, "FAIL: %s\n", what), ++failures;
}

// scipy's fcluster(linkage(x, "centroid"), t, "distance") the slow way: every merge recomputes the centroids, and a
// merge counts if no merge inside it was further apart than the threshold.
std::vector<int> slow_linkage(const std::vector<double>& x, size_t n, size_t d, double threshold) {
  struct Group {
    std::vector<size_t> members;
    std::vector<std::vector<size_t>> flat;  // the clusters it is made of under the threshold
    double height = 0;
  };
  std::vector<Group> groups(n);
  for (size_t i = 0; i < n; ++i) groups[i] = {{i}, {{i}}, 0};
  const auto distance = [&](const Group& a, const Group& b) {
    double sum = 0;
    for (size_t k = 0; k < d; ++k) {
      double ca = 0, cb = 0;
      for (size_t i : a.members) ca += x[i * d + k];
      for (size_t i : b.members) cb += x[i * d + k];
      const double diff = ca / a.members.size() - cb / b.members.size();
      sum += diff * diff;
    }
    return std::sqrt(sum);
  };
  while (groups.size() > 1) {
    size_t bi = 0, bj = 1;
    double best = distance(groups[0], groups[1]);
    for (size_t i = 0; i < groups.size(); ++i) {
      for (size_t j = i + 1; j < groups.size(); ++j) {
        const double v = distance(groups[i], groups[j]);
        if (v < best) best = v, bi = i, bj = j;
      }
    }
    Group joined;
    joined.height = std::max({best, groups[bi].height, groups[bj].height});
    joined.members = groups[bi].members;
    joined.members.insert(joined.members.end(), groups[bj].members.begin(), groups[bj].members.end());
    if (joined.height <= threshold) {
      joined.flat = {joined.members};
    } else {
      joined.flat = groups[bi].flat;
      joined.flat.insert(joined.flat.end(), groups[bj].flat.begin(), groups[bj].flat.end());
    }
    groups.erase(groups.begin() + bj);
    groups[bi] = std::move(joined);
  }
  std::vector<int> labels(n);
  for (size_t c = 0; c < groups[0].flat.size(); ++c) {
    for (size_t i : groups[0].flat[c]) labels[i] = static_cast<int>(c);
  }
  return labels;
}

// Whether two labellings put the same points together.
bool same_partition(const std::vector<int>& a, const std::vector<int>& b) {
  if (a.size() != b.size()) return false;
  std::map<int, int> ab, ba;
  for (size_t i = 0; i < a.size(); ++i) {
    if (ab.try_emplace(a[i], b[i]).first->second != b[i]) return false;
    if (ba.try_emplace(b[i], a[i]).first->second != a[i]) return false;
  }
  return true;
}

void linkage() {
  std::mt19937 random(7);
  std::normal_distribution<double> noise(0, 1);
  const auto never = [] { return false; };
  for (int trial = 0; trial < 40; ++trial) {
    const size_t n = 2 + trial, d = 3;
    std::vector<double> x(n * d);
    for (double& v : x) v = noise(random);
    for (double threshold : {0.3, 1.0, 2.0}) {
      const auto got = mm_pyannote::centroid_linkage(x, n, d, threshold, 2, never);
      require(same_partition(got, slow_linkage(x, n, d, threshold)), "centroid linkage");
    }
  }
}

// The labels themselves, not only who is together: scipy's fcluster(linkage(points, "centroid"), t, "distance") - 1.
void numbering() {
  const std::vector<double> points = {0.346, 0.822, 0.33, -1.303, 0.905, 0.446, -0.537, 0.581, 0.365, 0.294, 0.028, 0.547, -0.736, -0.163, -0.482, 0.599, 0.04, -0.292, -0.782, -0.257, 0.008, -0.276, 1.294, 1.007, -2.711, -1.889, -0.175, -0.422, 0.214, 0.217, 2.118, -1.112, -0.378, 2.043, 0.647, 0.663, -0.514, -1.648, 0.167, 0.109, -1.227, -0.683, -0.072, -0.945, -0.098, 0.095, 0.036, -0.506};
  const auto never = [] { return false; };
  const std::vector<std::pair<double, std::vector<int>>> expected = {{0.2, {7, 13, 5, 0, 2, 4, 8, 0, 10, 8, 10, 16, 19, 12, 1, 18, 17, 6, 15, 1, 9, 14, 3, 11}},
      {0.5, {3, 7, 2, 0, 1, 1, 4, 0, 6, 4, 6, 10, 13, 6, 1, 12, 11, 2, 9, 1, 5, 8, 1, 6}},
      {0.9, {0, 2, 0, 0, 0, 0, 1, 0, 2, 1, 2, 4, 7, 2, 0, 6, 5, 0, 3, 0, 1, 2, 0, 2}},
      {1.4, {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 5, 0, 0, 4, 3, 0, 1, 0, 0, 0, 0, 0}}};
  for (const auto& [threshold, labels] : expected) {
    require(mm_pyannote::centroid_linkage(points, points.size() / 2, 2, threshold, 1, never) == labels,
            "cluster numbers as scipy gives them");
  }
}

void assignment() {
  std::mt19937 random(11);
  std::uniform_real_distribution<double> score(0, 2);
  for (int clusters = 1; clusters <= 6; ++clusters) {
    for (int trial = 0; trial < 50; ++trial) {
      std::vector<double> scores(3 * clusters);
      for (double& v : scores) v = score(random);
      // The best total over every way to give min(3, clusters) speakers a cluster of their own each.
      double best = -1;
      std::vector<int> pick(3);
      const auto search = [&](auto&& self, int s, unsigned used, int given, double total) -> void {
        if (s == 3) {
          if (given == std::min(3, clusters)) best = std::max(best, total);
          return;
        }
        self(self, s + 1, used, given, total);
        for (int k = 0; k < clusters; ++k) {
          if (!(used >> k & 1)) self(self, s + 1, used | 1u << k, given + 1, total + scores[s * clusters + k]);
        }
      };
      search(search, 0, 0, 0, 0);
      int out[3];
      mm_pyannote::assign(scores.data(), 3, clusters, out);
      double total = 0;
      unsigned used = 0;
      int given = 0;
      for (int s = 0; s < 3; ++s) {
        if (out[s] == -2) continue;
        require(out[s] >= 0 && out[s] < clusters && !(used >> out[s] & 1), "one cluster per speaker");
        used |= 1u << out[s];
        total += scores[s * clusters + out[s]];
        ++given;
      }
      require(given == std::min(3, clusters) && std::abs(total - best) < 1e-9, "best assignment");
    }
  }
}

// VBx on three well separated groups that the start splits into five: it must keep three.
void bayes() {
  std::mt19937 random(3);
  std::normal_distribution<double> noise(0, 1);
  const size_t n = 90, d = 4;
  std::vector<double> x(n * d), phi = {9, 6, 4, 1};
  std::vector<int> truth(n), start(n);
  const double centres[3][4] = {{6, 0, 0, 0}, {0, 6, 0, 0}, {0, 0, 6, 0}};
  for (size_t i = 0; i < n; ++i) {
    truth[i] = static_cast<int>(i % 3);
    start[i] = i < 6 ? 3 : i < 12 ? 4 : truth[i];
    for (size_t k = 0; k < d; ++k) x[i * d + k] = centres[truth[i]][k] + noise(random) * 0.5;
  }
  std::vector<double> priors;
  const auto gamma = mm_pyannote::vbx(start, x, n, phi, 0.3, 0.8, &priors);
  require(priors.size() == 5 && gamma.size() == n * 5, "VBx shape");
  std::vector<int> labels(n);
  for (size_t i = 0; i < n; ++i) {
    labels[i] = static_cast<int>(std::max_element(&gamma[i * 5], &gamma[i * 5] + 5) - &gamma[i * 5]);
  }
  require(same_partition(labels, truth), "VBx finds the three speakers");
  require(std::count_if(priors.begin(), priors.end(), [](double p) { return p > 1e-7; }) == 3, "VBx drops the others");
}

void centres() {
  std::mt19937 random(5);
  std::normal_distribution<double> noise(0, 0.1);
  const size_t n = 30, d = 5;
  std::vector<double> x(n * d);
  std::vector<int> truth(n);
  for (size_t i = 0; i < n; ++i) {
    truth[i] = static_cast<int>(i % 3);
    for (size_t k = 0; k < d; ++k) x[i * d + k] = (k == static_cast<size_t>(truth[i])) + noise(random);
  }
  require(same_partition(mm_pyannote::kmeans(x, n, d, 3), truth), "k-means");
}

}  // namespace

int main() {
  linkage();
  numbering();
  assignment();
  bayes();
  centres();
  if (failures) return 1;
  std::puts("pyannote clustering: ok");
  return 0;
}
