/* Write down what a 16 kHz mono 16-bit WAV says.
 *   transcribe MODEL PACK AUDIO.wav [OPTIONS_JSON [DEVICE [LANGUAGE]]] */
#include "common.h"

static uint32_t le(const unsigned char* p, int bytes) {
  uint32_t value = 0;
  while (bytes--) value = value << 8 | p[bytes];
  return value;
}

/* Mono float32 at 16 kHz is the one input every speech-to-text model takes. */
static float* read_wav(const char* path, size_t* samples) {
  unsigned char head[12], chunk[8], format[16];
  int usable = 0;
  FILE* file = fopen(path, "rb");
  if (!file) {
    perror(path);
    exit(1);
  }
  if (fread(head, 1, 12, file) == 12 && !memcmp(head, "RIFF", 4) && !memcmp(head + 8, "WAVE", 4)) {
    while (fread(chunk, 1, 8, file) == 8) {
      uint32_t size = le(chunk + 4, 4);
      if (!memcmp(chunk, "fmt ", 4) && size >= 16 && fread(format, 1, 16, file) == 16) {
        /* PCM, one channel, 16000 Hz, 16 bits */
        usable = le(format, 2) == 1 && le(format + 2, 2) == 1 && le(format + 4, 4) == 16000 && le(format + 14, 2) == 16;
        size -= 16;
      } else if (!memcmp(chunk, "data", 4) && usable) {
        float* pcm = malloc((size / 2 + 1) * sizeof *pcm);
        unsigned char s[2];
        size_t n = 0;
        if (!pcm) break;
        while (n < size / 2 && fread(s, 1, 2, file) == 2) pcm[n++] = (int16_t)le(s, 2) / 32768.0f;
        fclose(file);
        *samples = n;
        return pcm;
      }
      if (fseek(file, (long)size + (size & 1), SEEK_CUR)) break;
    }
  }
  fprintf(stderr, "%s is not a 16 kHz mono 16-bit WAV. Convert it: ffmpeg -i IN -ar 16000 -ac 1 -c:a pcm_s16le OUT.wav\n",
          path);
  exit(1);
}

int main(int argc, char** argv) {
  mm_engine* engine = NULL;
  mm_asr_params params = {0};
  mm_request_id request = 0;
  mm_error err = {0};
  size_t samples = 0;
  int32_t status = -1;
  float* pcm;

  if (argc < 4) {
    fprintf(stderr, "usage: %s MODEL PACK AUDIO.wav [OPTIONS_JSON [auto|cpu|cuda|hip|metal [LANGUAGE]]]\n", argv[0]);
    return 2;
  }
  pcm = read_wav(argv[3], &samples);
  params.model = load_model(&engine, argv[1], argv[2], argc > 4 ? argv[4] : "{}", argc > 5 ? argv[5] : "auto");
  params.struct_size = sizeof params;
  params.language = argc > 6 ? argv[6] : NULL; /* NULL: the model's default; indic-conformer needs one */
  params.input = MM_AUDIO_IN_PCM_F32;
  params.sample_rate = 16000;
  params.audio = pcm;
  params.audio_len = samples * sizeof *pcm; /* bytes, not samples */
  check(mm_asr_submit(engine, &params, &request, &err), "mm_asr_submit", &err);

  while (status < 0) { /* events: one TRANSCRIPT per finished segment, then DONE */
    mm_event events[16];
    int32_t count = 0, i;
    check(mm_poll(engine, events, 16, -1, &count), "mm_poll", NULL); /* -1: wait for the next event */
    for (i = 0; i < count; ++i) {
      if (events[i].kind == MM_EVENT_TRANSCRIPT && events[i].is_final) puts(events[i].text);
      if (events[i].kind == MM_EVENT_DONE) {
        status = events[i].status;
        if (status != MM_OK) check(status, "transcription", events[i].error);
      }
    }
    mm_events_release(engine, events, count);
  }
  mm_release(engine, request);
  mm_engine_destroy(engine);
  free(pcm);
  return 0;
}
