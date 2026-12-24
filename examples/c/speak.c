/* Speak one sentence into a WAV file, in the model's default voice.
 *   speak MODEL PACK "TEXT" OUT.wav [OPTIONS_JSON [DEVICE]] */
#include "common.h"

static void put(unsigned char* p, uint32_t value, int bytes) {
  while (bytes--) {
    *p++ = value & 255;
    value >>= 8;
  }
}

/* The header of a mono 16-bit WAV. */
static void write_header(FILE* file, uint32_t rate, uint32_t data_bytes) {
  unsigned char h[44] = "RIFF0000WAVEfmt ";
  put(h + 4, 36 + data_bytes, 4);
  put(h + 16, 16, 4);       /* size of the format block */
  put(h + 20, 1, 2);        /* PCM */
  put(h + 22, 1, 2);        /* channels */
  put(h + 24, rate, 4);     /* samples per second */
  put(h + 28, rate * 2, 4); /* bytes per second */
  put(h + 32, 2, 2);        /* bytes per sample */
  put(h + 34, 16, 2);       /* bits per sample */
  memcpy(h + 36, "data", 4);
  put(h + 40, data_bytes, 4);
  fwrite(h, 1, sizeof h, file);
}

int main(int argc, char** argv) {
  mm_engine* engine = NULL;
  mm_tts_params params = {0};
  mm_request_id request = 0;
  mm_error err = {0};
  uint32_t rate = 0, bytes = 0;
  int32_t status = -1;
  FILE* file;

  if (argc < 5) {
    fprintf(stderr, "usage: %s MODEL PACK \"TEXT\" OUT.wav [OPTIONS_JSON [auto|cpu|cuda|hip|metal]]\n", argv[0]);
    return 2;
  }
  params.model = load_model(&engine, argv[1], argv[2], argc > 5 ? argv[5] : "{}", argc > 6 ? argv[6] : "auto");
  params.struct_size = sizeof params;
  params.text = argv[3];
  params.text_len = strlen(argv[3]);
  params.format = MM_FORMAT_PCM; /* raw 16-bit samples; every model has it */
  check(mm_tts_submit(engine, &params, &request, &err), "mm_tts_submit", &err);

  file = fopen(argv[4], "wb");
  if (!file) {
    perror(argv[4]);
    return 1;
  }
  write_header(file, 0, 0); /* written again once the length is known */
  while (status < 0) {      /* events: AUDIO chunks as they are made, then DONE */
    mm_event events[16];
    int32_t count = 0, i;
    check(mm_poll(engine, events, 16, -1, &count), "mm_poll", NULL); /* -1: wait for the next event */
    for (i = 0; i < count; ++i) {
      if (events[i].kind == MM_EVENT_AUDIO) {
        rate = (uint32_t)events[i].sample_rate;
        bytes += (uint32_t)fwrite(events[i].data, 1, events[i].data_len, file);
      }
      if (events[i].kind == MM_EVENT_DONE) {
        status = events[i].status;
        if (status != MM_OK) {
          remove(argv[4]);
          check(status, "speech", events[i].error);
        }
      }
    }
    mm_events_release(engine, events, count); /* events[i].data is invalid from here on */
  }
  if (fflush(file) || ferror(file)) { /* before rewind, which forgets it: the disk may have filled up */
    perror(argv[4]);
    return 1;
  }
  rewind(file);
  write_header(file, rate, bytes);
  if (fclose(file)) {
    perror(argv[4]);
    return 1;
  }
  printf("%s: %.2f s of speech at %u Hz\n", argv[4], rate ? bytes / 2.0 / rate : 0.0, rate);
  mm_release(engine, request);
  mm_engine_destroy(engine);
  return 0;
}
