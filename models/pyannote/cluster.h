// How pyannote.audio 4.0 turns the embeddings of the local speakers of all chunks into speakers, for community-1
// (pipelines/clustering.py, VBxClustering, and utils/vbx.py): agglomerative clustering to start, then VBx, a variational
// Bayes clustering in the space of a PLDA model, which decides how many speakers there are.
#pragma once

#include <cstddef>
#include <functional>
#include <span>
#include <vector>

namespace mm_pyannote {

constexpr int kDimension = 256;  // of an embedding
constexpr int kPlda = 128;       // of the PLDA space

// The publisher's x-vector transform and PLDA, its axes already sorted by their between-speaker variance.
struct Plda {
  std::vector<double> mean1;  // [256]
  std::vector<double> mean2;  // [128]
  std::vector<double> lda;    // [256][128]
  std::vector<double> mean;   // [128]
  std::vector<double> axes;   // [128][128], one axis per row
  std::vector<double> phi;    // [128], between-speaker variance along each axis

  // n x 256 embeddings to n x 128 features.
  std::vector<double> transform(std::span<const float> embeddings, size_t n) const;
};

// The publisher's hyperparameters for community-1.
struct Hyper {
  double threshold = 0.6, fa = 0.07, fb = 0.8;
};

// scipy's linkage(method="centroid") on the n rows of x (dim values each), cut by fcluster(criterion="distance") at
// threshold. Returns a cluster per row, numbered from 0. Memory and work grow with the square of n.
std::vector<int> centroid_linkage(std::span<const double> x, size_t n, size_t dim, double threshold, int threads,
                                  const std::function<bool()>& stop);

// The publisher's VBx: from the clusters of `initial`, the responsibility of each speaker for each row of features
// (n x speakers, returned) and each speaker's prior (*priors).
std::vector<double> vbx(std::span<const int> initial, std::span<const double> features, size_t n,
                        std::span<const double> phi, double fa, double fb, std::vector<double>* priors);

// k-means with k-means++ starts, the best of three runs, on n rows of dim values. The publisher's scikit-learn draws
// other random numbers; this is used only where the number of speakers is forced.
std::vector<int> kmeans(std::span<const double> x, size_t n, size_t dim, int k);

// For one chunk: a cluster for each of `speakers` speakers, no cluster twice, with the largest total score, as scipy's
// linear_sum_assignment(maximize=True). scores is speakers x clusters; a speaker without a cluster gets -2.
void assign(const double* scores, int speakers, int clusters, int* out);

}  // namespace mm_pyannote
