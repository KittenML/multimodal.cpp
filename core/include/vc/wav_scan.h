// The byte-level half of vc::decode_wav (vc/audio.h): find the samples in a RIFF/WAVE upload and read them. The input
// comes from a client, so every read is bounds-checked. Plain C, so that CBMC can prove that for every upload up to
// 4 GiB (verify/proofs).
#pragma once

#include <stddef.h>
#include <stdint.h>
#include <string.h>

// Loop contracts for the proof (verify/proofs/run.py sets VC_PROOF_BUILD). The compiler never sees them.
#ifdef VC_PROOF_BUILD
#define VC_PROOF(...) __VA_ARGS__
#else
#define VC_PROOF(...)
#endif

typedef struct {
  int format, channels, bits, rate;  // format: 1 integer PCM, 3 IEEE float
  size_t data, data_bytes;           // the samples are [data, data + data_bytes) of the input
  int data_truncated;                // a finite data chunk extends past the input
} vc_wav;

typedef enum { VC_WAV_OK, VC_WAV_NOT_WAV, VC_WAV_ENCODING, VC_WAV_SAMPLE_SIZE, VC_WAV_NO_DATA } vc_wav_status;

// No memcmp: its loop would sit inside the walk's loop, which the proof summarises by a contract.
static inline int vc_tag(const unsigned char* p, const char* tag) {
  return p[0] == (unsigned char)tag[0] && p[1] == (unsigned char)tag[1] && p[2] == (unsigned char)tag[2] &&
         p[3] == (unsigned char)tag[3];
}
static inline uint16_t vc_le16(const unsigned char* p) { return (uint16_t)(p[0] | (p[1] << 8)); }
static inline uint32_t vc_le32(const unsigned char* p) {
  return (uint32_t)vc_le16(p) | ((uint32_t)vc_le16(p + 2) << 16);
}

// Walks the chunks of the `size` bytes at `d`. Fills `w` from the last "fmt " chunk before "data"; data and data_bytes
// are set with VC_WAV_OK only.
static inline vc_wav_status vc_wav_scan(const unsigned char* d, size_t size, vc_wav* w) {
  memset(w, 0, sizeof *w);
  if (size < 12 || !vc_tag(d, "RIFF") || !vc_tag(d + 8, "WAVE")) return VC_WAV_NOT_WAV;
  size_t p = 12;
  while (p <= size && size - p >= 8)
    VC_PROOF(__CPROVER_loop_invariant(12 <= p && p <= size + 1 && w->channels >= 0 && w->channels <= 65535)
                 __CPROVER_decreases(size + 1 - p))
  {
    size_t len = vc_le32(d + p + 4);
    const size_t body = p + 8;
    if (vc_tag(d + p, "fmt ") && size - body >= 16) {
      w->format = vc_le16(d + body);
      w->channels = vc_le16(d + body + 2);
      w->rate = (int)vc_le32(d + body + 4);
      w->bits = vc_le16(d + body + 14);
      if (w->format == 0xFFFE && len >= 40 && size - body >= 26) w->format = vc_le16(d + body + 24);  // EXTENSIBLE
    } else if (vc_tag(d + p, "data")) {
      if (w->channels <= 0 || w->rate <= 0 || !(w->format == 1 || w->format == 3)) return VC_WAV_ENCODING;
      // Only the whole-byte sizes vc_wav_sample reads (libFuzzer found 12- and 20-bit PCM read past the buffer).
      if (w->format == 3 ? w->bits != 32 : (w->bits != 8 && w->bits != 16 && w->bits != 24 && w->bits != 32))
        return VC_WAV_SAMPLE_SIZE;
      w->data = body;
      w->data_truncated = len != 0xFFFFFFFFu && len > size - body;
      if (len == 0xFFFFFFFFu || len > size - body) len = size - body;  // streaming / truncated
      w->data_bytes = len;
      return VC_WAV_OK;
    }
    if (len > size - body) break;
    p = body + len + (len & 1);  // chunks start on even offsets
  }
  return VC_WAV_NO_DATA;
}

// The next three are for a `w` that vc_wav_scan returned VC_WAV_OK for.

// Bytes of one frame: one sample of every channel.
static inline size_t vc_wav_stride(const vc_wav* w) { return (size_t)(w->bits / 8) * (size_t)w->channels; }
// Whole frames in the data chunk.
static inline size_t vc_wav_frames(const vc_wav* w) { return w->data_bytes / vc_wav_stride(w); }
// The frame at *at bytes into the data chunk of the upload `d`, then moves *at past it. NULL when no whole frame is
// left. Start with *at = 0: it never passes data_bytes.
static inline const unsigned char* vc_wav_next(const unsigned char* d, const vc_wav* w, size_t* at) {
  const size_t stride = vc_wav_stride(w);
  if (w->data_bytes - *at < stride) return NULL;
  const unsigned char* frame = d + w->data + *at;
  *at += stride;
  return frame;
}

// The sample of `channel` in the frame that starts at `frame`. Reads the w->bits / 8 bytes of that sample.
static inline double vc_wav_sample(const unsigned char* frame, const vc_wav* w, int channel) {
  const unsigned char* at = frame + (size_t)channel * (size_t)(w->bits / 8);
  if (w->format == 3) {
    float x;
    memcpy(&x, at, 4);
    return x;
  }
  if (w->bits == 8) return ((int)at[0] - 128) / 128.0;
  if (w->bits == 16) return (int16_t)vc_le16(at) / 32768.0;
  if (w->bits == 24)
    return ((int32_t)((uint32_t)at[0] << 8 | (uint32_t)at[1] << 16 | (uint32_t)at[2] << 24) >> 8) / 8388608.0;
  return (int32_t)vc_le32(at) / 2147483648.0;
}
