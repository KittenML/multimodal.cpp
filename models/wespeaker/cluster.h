// How WeSpeaker's `--task diarization` turns the embeddings of short windows into speakers (wespeaker 9fecd6c:
// wespeaker/diar/umap_clusterer.py and make_rttm.py): UMAP, then HDBSCAN, then merging of close clusters.
#pragma once

#include <cstddef>
#include <functional>
#include <span>
#include <vector>

namespace mm_wespeaker {

struct Turn {
  double begin = 0, end = 0;  // seconds
  int speaker = 0;
};

// A speaker label, from 0 in order of first appearance, for each of the n embeddings of dim values. The same input
// gives the same labels. The random stream is not the publisher's, so single windows can be labelled differently.
// The work grows with the square of n, the memory with n. stop ends it early; the labels are then all 0.
std::vector<int> cluster_speakers(
    std::span<const float> embeddings, size_t n, size_t dim, const std::function<bool()>& stop = [] { return false; });

// The publisher's merge_segments, on windows in time order: neighbours of one speaker join, and where the windows of
// two speakers overlap, the speakers meet halfway.
std::vector<Turn> merge_turns(std::span<const Turn> windows);

}  // namespace mm_wespeaker
