// Proofs for vc/wav_scan.h, the part of vc::decode_wav that reads the upload. Run: python3 verify/proofs/run.py
#include <assert.h>
#include <stdlib.h>

#include "vc/wav_scan.h"

size_t nondet_size(void);
int nondet_int(void);
unsigned char* any_upload(size_t size) {
  unsigned char* d = malloc(size);  // exactly `size` bytes of any value: one byte further is out of bounds
  __CPROVER_assume(d != NULL);
  return d;
}
#define MAX_UPLOAD ((size_t)1 << 32)

// What vc_wav_next and vc_wav_sample rely on.
static int scanned(const vc_wav* w, size_t size) {
  return w->data <= size && w->data_bytes <= size - w->data && w->channels >= 1 && w->channels <= 65535 &&
         ((w->format == 1 && (w->bits == 8 || w->bits == 16 || w->bits == 24 || w->bits == 32)) ||
          (w->format == 3 && w->bits == 32));
}

// Any upload up to 4 GiB: the chunk walk reads only inside it, ends, and what it reports on success holds.
void prove_scan(void) {
  const size_t size = nondet_size();
  __CPROVER_assume(size <= MAX_UPLOAD);
  const unsigned char* d = any_upload(size);
  vc_wav w;
  if (vc_wav_scan(d, size, &w) == VC_WAV_OK) assert(scanned(&w, size));
}

// One sample format at a time, so that the sizes are constants to the solver.
static void sample(int format, int bits) {
  const size_t size = nondet_size();
  __CPROVER_assume(size <= MAX_UPLOAD);
  const unsigned char* d = any_upload(size);
  vc_wav w;
  w.format = format;
  w.bits = bits;
  __CPROVER_assume(scanned(&w, size));
  size_t at = nondet_size();
  __CPROVER_assume(at <= w.data_bytes);
  const unsigned char* frame = vc_wav_next(d, &w, &at);
  assert(at <= w.data_bytes);
  if (frame == NULL) return;
  const int c = nondet_int();
  __CPROVER_assume(c >= 0 && c < w.channels);
  vc_wav_sample(frame, &w, c);
}

// Any position the decoder can be at: the next frame, if there is one, has every channel inside the upload, and the
// position stays inside the data chunk. By induction from at = 0 this covers every sample read of every upload. The
// five functions are every format vc_wav_scan accepts.
void prove_sample_pcm8(void) { sample(1, 8); }
void prove_sample_pcm16(void) { sample(1, 16); }
void prove_sample_pcm24(void) { sample(1, 24); }
void prove_sample_pcm32(void) { sample(1, 32); }
void prove_sample_float32(void) { sample(3, 32); }
