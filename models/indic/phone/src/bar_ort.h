// ONNX Runtime baseline for the phone backend: a C++ port of the vendor loop
// (research/sources/indic-authorized-source/model_onnx.py, CTC path) on stock ONNX Runtime.
// It uses ONLY the unmodified vendor graphs (assets/encoder.onnx, assets/ctc_decoder.onnx) and
// the vendor post-processing (mask columns, log_softmax, argmax, unique_consecutive, drop blank,
// join pieces, U+2581 -> ' ', strip). Session options are the vendor's defaults except the tuning
// knobs every competitor gets: intra-op thread count, spinning, and optional thread affinity.
// The frontend is the shared native NeMo filterbank (the vendor's TorchScript preprocessor cannot
// run on Android without libtorch); the same code and cost is charged to both arms.
#pragma once
#include <cstdint>
#include <memory>
#include <string>

namespace indic_phone {

struct BarConfig {
  std::string assets;     // directory holding assets/ and vc_pack/{fbank.bin,vocab_hi.txt,mask_hi.txt}
  std::string lang = "hi";
  int threads = 0;        // 0 = ORT default (one per physical core)
  int spinning = 1;       // session.intra_op.allow_spinning
  std::string affinity;   // optional ORT session.intra_op_thread_affinities string
  std::string profile;    // optional ORT profiling file prefix
  // Execution provider (updated, tuning arms of the same competitor family): "cpu" (default, MLAS), "xnnpack"
  // (ORT's XNNPACK EP, own pthreadpool of ep_threads; unsupported nodes fall back to the CPU EP) or "nnapi"
  // (Android NNAPI EP, FP32: no relaxed fp16, so the precision class is unchanged).
  std::string ep = "cpu";
  int ep_threads = 0;
  // RNNT (vendor _rnnt_decode on rnnt_decoder / joint_enc / joint_pred / joint_pre_net / joint_post_net_<lang>).
  // rnnt_cache = 1 (tuned bar): the decoder + joint_pred are re-run only after an emission (the vendor re-runs them
  // with the same token and state on every blank frame; the outputs are identical). 0 = the vendor loop as shipped.
  bool rnnt = false;
  int rnnt_cache = 1;
};

class BarOrt {
 public:
  explicit BarOrt(const BarConfig& c);
  ~BarOrt();
  // stats: [0] frontend ms, [1] encoder ms, [2] decode ms, [3] total ms, [4] encoder frames
  std::string transcribe(const int16_t* pcm, size_t n, double* stats);  // CTC, or RNNT when BarConfig::rnnt
  void end_profiling();

 private:
  struct Impl;
  std::unique_ptr<Impl> p_;
};

}  // namespace indic_phone
