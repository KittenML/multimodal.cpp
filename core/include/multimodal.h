/*
 * Multimodal.cpp C ABI, version 1 (multimodal.h).
 *
 * libmultimodal serves several TTS and ASR models on one device per engine.
 *
 * ABI guarantees:
 *  - Plain C (C11 and C++17 or later compile it). No C++ exception ever crosses this ABI.
 *  - Every struct passed IN starts with `uint32_t struct_size`; the library reads only the bytes the caller
 *    declared, so fields are only ever APPENDED. Layouts are pinned by static_assert in
 *    tests/core/abi_layout_test.cc; abidiff runs in CI against the previous release.
 *  - Handles are 64-bit generation-checked ids, never pointers: a stale or foreign id fails with
 *    MM_ERR_INVALID_HANDLE instead of touching freed memory. 0 is never a valid id.
 *  - Every function is thread-safe. Only mm_engine_create, mm_engine_destroy, mm_model_load, mm_model_unload,
 *    mm_voice_prepare and mm_poll (timeout_ms != 0) may wait; every other call returns in microseconds and never
 *    waits for a device.
 *  - Time is CLOCK_MONOTONIC in nanoseconds (QueryPerformanceCounter ns on Windows).
 *  - Status codes keep kt2n's numbering, so kitten2 statuses map 1:1, and codes >= 100 are public errors with an
 *    HTTP status and OpenAI-style error code (mm_error_lookup).
 *
 * Engine capabilities:
 *  - a model registry: models are loaded into one engine by name + pinned revision + SHA-256 and selected per
 *    request (mm_model_id); the lanes.json registry chooses each model's backend per lane and mode;
 *  - ASR: offline transcription (mm_asr_submit) and streaming input (mm_asr_stream_open / feed / finalize);
 *  - streaming callbacks as an alternative to mm_poll (per request, or one engine-wide sink);
 *  - batching hooks: a per-model batch policy (buckets, run-ahead, coalescing window, priority class) and an
 *    optional observer called once per conductor step (lab builds and benchmarks);
 *  - byte admission: MM_ERR_OVERLOADED (HTTP 429) is returned synchronously when the memory planner cannot
 *    admit the request's bytes (never a stall);
 *  - AI-content marking per request, consent attestation on reference-audio uploads.
 *
 * Append fields to public data structures to preserve ABI compatibility.
 */
#ifndef MULTIMODAL_H_
#define MULTIMODAL_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#if defined(MM_STATIC)
#define MM_API
#elif defined(MM_BUILDING_LIBRARY)
#define MM_API __declspec(dllexport)
#else
#define MM_API __declspec(dllimport)
#endif
#elif defined(__GNUC__) || defined(__clang__)
#define MM_API __attribute__((visibility("default")))
#else
#define MM_API
#endif

/* Bumped only on an incompatible change (a field removed, moved or re-typed, an enum value renumbered).
 * Appending fields to a struct_size struct, adding enum values or adding functions does not bump it. */
#define MM_ABI_VERSION 1u

/* ------------------------------------------------------------------------- */
/* Handles                                                                   */
/* ------------------------------------------------------------------------- */
typedef struct mm_engine mm_engine; /* opaque; one per device (or one CPU partition) */
typedef uint64_t mm_model_id;       /* a loaded model */
typedef uint64_t mm_request_id;     /* one TTS synthesis or one ASR transcription */
typedef uint64_t mm_session_id;     /* one incremental TTS text session or one ASR audio stream */
typedef uint64_t mm_voice_id;       /* a voice of a TTS model (built-in, clone, saved) */
typedef uint64_t mm_job_id;         /* an asynchronous job (voice build) */
#define MM_INVALID_ID ((uint64_t)0)

/* ------------------------------------------------------------------------- */
/* Status codes (kt2n numbering; new codes only appended in free ranges)      */
/* ------------------------------------------------------------------------- */
typedef enum mm_status {
  MM_OK = 0,
  /* internal (below 100): never shown to a client as such */
  MM_ERR_INVALID_ARGUMENT = 1, /* caller bug (NULL, bad struct_size) */
  MM_ERR_INVALID_HANDLE = 2,   /* unknown, released or foreign id */
  MM_ERR_ABI_MISMATCH = 3,     /* config.abi_version != MM_ABI_VERSION */
  MM_ERR_AGAIN = 4,            /* a queue is full right now; wait on the event fd and retry */
  MM_ERR_CANCELLED = 5,        /* cancelled (client gone / shutdown) */
  MM_ERR_NOT_READY = 6,        /* create or model load still warming / destroy in progress */
  MM_ERR_UNSUPPORTED = 7,      /* the model or lane does not implement this (fails closed, never served differently) */
  MM_ERR_TOO_SMALL = 8,        /* output buffer too small (size returned) */
  MM_ERR_NO_BACKEND = 9,       /* lanes.json has no usable backend for (model, lane, mode) */
  MM_ERR_INTEGRITY = 10,       /* a model pack's SHA-256 or revision does not match the request */

  /* public: request validation (HTTP 4xx); 100-111 as kt2n */
  MM_ERR_INVALID_REQUEST = 100,
  MM_ERR_INVALID_INPUT = 101,
  MM_ERR_INVALID_VOICE = 102,
  MM_ERR_INVALID_RESPONSE_FORMAT = 103,
  MM_ERR_INVALID_STREAM_FORMAT = 104,
  MM_ERR_REQUEST_TOO_LARGE = 105,
  MM_ERR_CUSTOM_VOICE_REALTIME_NOT_SUPPORTED = 106,
  MM_ERR_INPUT_ALREADY_CLOSED = 107,
  MM_ERR_INVALID_SESSION_CONFIGURATION = 108,
  MM_ERR_MODEL_NOT_FOUND = 109,
  MM_ERR_VOICE_NOT_FOUND = 110,
  MM_ERR_GPU_MEMORY_LIMIT = 111,
  /* new in multimodal */
  MM_ERR_OVERLOADED = 112,          /* rate_limit_exceeded 429: byte admission refused (returned synchronously,
                                       within 10 ms at 2x capacity) */
  MM_ERR_INVALID_LANGUAGE = 113,    /* invalid_language 400 (ASR / TTS language not served by the model) */
  MM_ERR_CONSENT_REQUIRED = 114,    /* consent_required 400: reference audio without a consent attestation */

  /* public: voice build / clone paths (as kt2n) */
  MM_ERR_INVALID_AUDIO = 200,
  MM_ERR_INVALID_AUDIO_DURATION = 201,
  MM_ERR_INVALID_AUDIO_SIGNAL = 202,
  MM_ERR_INVALID_REFERENCE_AUDIO = 203,
  MM_ERR_REFERENCE_ALIGNMENT_FAILED = 204,
  MM_ERR_SPEAKER_EMBEDDING_FAILED = 205,
  MM_ERR_SPEAKER_VERIFICATION_FAILED = 206,
  MM_ERR_CONSENT_PHRASE_MISMATCH = 207,
  MM_ERR_UNSUPPORTED_CONSENT_LANGUAGE = 208,
  MM_ERR_CONSENT_REQUIRES_SPEAKER_VERIFICATION = 209,
  MM_ERR_VOICE_ARTIFACT_VERSION_MISMATCH = 210,
  MM_ERR_VOICE_ARTIFACT_REBUILDING = 211,
  MM_ERR_CUSTOM_VOICE_CREATION_BUSY = 212,
  MM_ERR_CUSTOM_VOICE_SERVICE_ERROR = 213,
  MM_ERR_CUSTOM_VOICE_SERVICE_UNAVAILABLE = 214,
  MM_ERR_INVALID_REFERENCE_TRANSCRIPT = 215,
  MM_ERR_INVALID_CONSENT_TRANSCRIPT = 216,

  /* public: ASR input (new in multimodal) */
  MM_ERR_AUDIO_TOO_LONG = 250,      /* audio_too_long 413 (offline transcription above the model's limit) */
  MM_ERR_UNSUPPORTED_AUDIO_FORMAT = 251, /* unsupported_audio_format 400 */

  /* public: server (HTTP 5xx) */
  MM_ERR_SPEECH_GENERATION_FAILED = 300,
  MM_ERR_DEADLINE_EXCEEDED = 301,
  MM_ERR_SERVICE_UNAVAILABLE = 302,
  MM_ERR_INTERNAL = 303,
  MM_ERR_TRANSCRIPTION_FAILED = 304, /* transcription_failed 503 (new) */
  MM_ERR_DEVICE_LOST = 305           /* service_unavailable 503: sticky device error; the supervisor restarts the
                                        device child (new) */
} mm_status;

typedef struct mm_error_info {
  int32_t status;      /* mm_status */
  int32_t http_status; /* 400 .. 503; 0 for internal codes */
  const char* code;    /* public error.code (static storage) */
  const char* type;    /* public error.type: invalid_request_error | rate_limit_error | server_error (static) */
} mm_error_info;

/* Static table lookup; never NULL (unknown status -> internal_error 500). */
MM_API const mm_error_info* mm_error_lookup(int32_t status);

/* Detail of one failure; same layout as kt2n_error (pinned in tests/core/abi_layout_test.cc). */
typedef struct mm_error {
  int32_t status;
  int32_t http_status;
  char code[48];
  char param[48];
  char message[400];
} mm_error;

/* ------------------------------------------------------------------------- */
/* Engine                                                                    */
/* ------------------------------------------------------------------------- */
typedef enum mm_device_kind {
  MM_DEVICE_AUTO = 0, /* CUDA, else HIP, else CPU */
  MM_DEVICE_CUDA = 1,
  MM_DEVICE_HIP = 2,
  MM_DEVICE_CPU = 3,
  MM_DEVICE_METAL = 4,
  MM_DEVICE_VULKAN = 5
} mm_device_kind;

enum mm_config_flags {
  MM_CFG_TIMELINE_ALLOWED = 1u << 0, /* lab: requests may enable timeline events */
  MM_CFG_NO_GRAPHS = 1u << 1,        /* debug: no CUDA/HIP graphs (eager launches) */
  MM_CFG_SPIN_KEEPWARM = 1u << 2,    /* keep device threads awake between requests */
  MM_CFG_LAB = 1u << 3,              /* lab build features: batch observer, policy overrides; never in release */
  MM_CFG_DETERMINISTIC_COMMIT = 1u << 4 /* conductor commits rows in a fixed order (batch-invariance gate mode) */
};

typedef struct mm_engine_config {
  uint32_t struct_size; /* sizeof(mm_engine_config) */
  uint32_t abi_version; /* MM_ABI_VERSION */
  uint32_t flags;       /* mm_config_flags */
  int32_t device_kind;  /* mm_device_kind */
  int32_t device;       /* device ordinal (CUDA/HIP); ignored for CPU */
  int32_t reserved0;    /* must be 0 */

  const char* lanes_json; /* path of a lane table (see config/lanes.json); NULL = the built-in table */
  const char* lane;       /* lane key, e.g. "nvidia-rtx3060", "amd-rx7900xtx", "cpu-zen2-6c", "android-arm64";
                             NULL = detected from the device */
  const char* cpuset;     /* "0-5" style list the engine pins its threads to; NULL = inherit */

  int32_t threads_host;   /* host worker threads (front ends, post, encoders); 0 = default */
  int32_t max_inflight;   /* requests + sessions admitted at once over all models; 0 = no count limit (bytes only) */
  uint64_t device_arena_bytes; /* device memory budget for every model of this engine; 0 = free memory minus the
                                  floor below */
  uint64_t host_arena_bytes;   /* pinned/host budget; 0 = default */
  uint64_t min_free_device_bytes; /* create/load fail when less than this stays free; 0 = built-in rule */
} mm_engine_config;

MM_API uint32_t mm_abi_version(void);
/* Static JSON string: {"version", "git_sha", "abi", "gpu_runtime", "archs", "isa", "gpl_build", "models": [...]}.
 * "models" lists the model plugins compiled into this library. */
MM_API const char* mm_build_info(void);

/* Creates the engine for one device: arenas, conductor thread, publisher. Loads no model. Blocks (milliseconds to
 * seconds: device context creation). */
MM_API int32_t mm_engine_create(const mm_engine_config* config, mm_engine** out, mm_error* err);
/* Cancels everything (MM_ERR_CANCELLED to each owner), unloads every model, wakes blocked polls with zero events,
 * then frees everything. No call may begin once destroy starts. Safe on NULL. */
MM_API void mm_engine_destroy(mm_engine* engine);

/* ------------------------------------------------------------------------- */
/* Model registry                                                            */
/* ------------------------------------------------------------------------- */
typedef enum mm_task {
  MM_TASK_TTS = 1,
  MM_TASK_ASR = 2
} mm_task;

/* Capability bits a loaded model reports (mm_model_info.caps). */
enum mm_model_caps {
  MM_CAP_TTS = 1u << 0,
  MM_CAP_ASR = 1u << 1,
  MM_CAP_STREAM_AUDIO_OUT = 1u << 2,   /* audio is published before the request completes (first audio < completion) */
  MM_CAP_TEXT_SESSIONS = 1u << 3,      /* mm_tts_session_* (incremental text input) */
  MM_CAP_AUDIO_STREAM_IN = 1u << 4,    /* mm_asr_stream_* (incremental audio input) */
  MM_CAP_VOICE_CLONING = 1u << 5,
  MM_CAP_WORD_TIMESTAMPS = 1u << 6,
  MM_CAP_SEGMENT_TIMESTAMPS = 1u << 7,
  MM_CAP_CROSS_REQUEST_BATCHING = 1u << 8, /* the conductor batches this model's requests together */
  MM_CAP_BATCH_INVARIANT = 1u << 9,    /* output bytes do not depend on the batch (B = 1/16/64 gate) */
  MM_CAP_SEEDED_DETERMINISM = 1u << 10,/* same seed + same input -> same bytes on the same device model */
  MM_CAP_MARKING = 1u << 11,           /* AI-content marking applied to the output  */
  MM_CAP_LANGUAGE_DETECT = 1u << 12,
  MM_CAP_TTS_REFERENCE_AUDIO = 1u << 13  /* client WAV and transcript in one mm_tts_submit */
};

/* Precision tier of the backend the registry chose. */
typedef enum mm_precision_tier {
  MM_TIER_X = 0, /* same dtype as the registered reference: may carry a claim */
  MM_TIER_P = 1  /* any other precision or configuration change: always labelled */
} mm_precision_tier;

typedef struct mm_model_desc {
  uint32_t struct_size;  /* sizeof(mm_model_desc) */
  uint32_t flags;        /* reserved; 0 */
  const char* name;      /* plugin name, e.g. "kitten2", "kokoro", "whisper-turbo" */
  const char* pack;      /* model pack: a .vcm file or a directory (plugin-specific layout) */
  const char* revision;  /* pinned upstream revision (40-hex commit or tag); NULL = not checked */
  const char* sha256;    /* 64-hex SHA-256 of the pack manifest; NULL = not checked (refused in release builds) */
  const char* mode;      /* lanes.json mode key, e.g. "default", "stream", "p-int8"; NULL = "default" */
  const char* options_json; /* plugin-specific options as one JSON object (e.g. kitten2 memory profile); NULL = {} */
  int32_t priority_class;   /* mm_priority_class of this model's work; 0 = the model's default */
  int32_t reserved0;
  uint64_t device_bytes_budget; /* this model's share of the device arena; 0 = the planner decides */
} mm_model_desc;

/* Loads, checks (revision, SHA-256) and warms a model on the engine's device; blocks (seconds). The backend is the
 * lanes.json entry for (name, lane, mode); none -> MM_ERR_NO_BACKEND. */
MM_API int32_t mm_model_load(mm_engine* engine, const mm_model_desc* desc, mm_model_id* out, mm_error* err);
/* Stops admitting, cancels its requests (MM_ERR_CANCELLED), waits for its device work, frees its memory. */
MM_API int32_t mm_model_unload(mm_engine* engine, mm_model_id model);
/* Name -> id of a loaded model (the name it was loaded under). Unknown: MM_ERR_MODEL_NOT_FOUND. */
MM_API int32_t mm_model_lookup(mm_engine* engine, const char* name, mm_model_id* out);

typedef struct mm_model_info {
  uint32_t struct_size;
  int32_t task;            /* mm_task */
  uint32_t caps;           /* mm_model_caps */
  int32_t sample_rate;     /* TTS output / ASR input rate in Hz */
  int32_t precision_tier;  /* mm_precision_tier of the chosen backend */
  int32_t max_audio_s;     /* ASR: the longest recording mm_asr_submit takes, in seconds; 0 = no limit given */
  char name[64];
  char revision[64];
  char sha256[65];
  char backend[47];        /* lanes.json backend, e.g. "vck-cuda", "kt2n", "ort-cpu", "ggml-cpu" */
  char lane[32];
  char mode[32];
  char evidence[64];       /* lanes.json evidence key (an S1 screen id) that justified this backend */
  uint64_t device_bytes;   /* bytes this model holds on the device */
  uint64_t host_bytes;
} mm_model_info;

MM_API int32_t mm_model_info_get(mm_engine* engine, mm_model_id model, mm_model_info* out);
/* The loaded models as a JSON array of mm_model_info objects. buf too small: *len = bytes needed (incl. NUL),
 * MM_ERR_TOO_SMALL. */
MM_API int32_t mm_models_json(mm_engine* engine, char* buf, size_t cap, size_t* len);
/* The resolved lanes.json entry for (name, lane, mode) as JSON, without loading anything (capability query). */
MM_API int32_t mm_lanes_resolve(mm_engine* engine, const char* name, const char* lane, const char* mode, char* buf,
                                size_t cap, size_t* len, mm_error* err);

/* ------------------------------------------------------------------------- */
/* Batching hooks                                                            */
/* ------------------------------------------------------------------------- */
typedef enum mm_priority_class {
  MM_PRIORITY_DEFAULT = 0,
  MM_PRIORITY_INTERACTIVE = 1, /* streaming TTS: playback deadlines first */
  MM_PRIORITY_STANDARD = 2,    /* ASR, complete-file TTS */
  MM_PRIORITY_BULK = 3         /* offline batch work: only fills spare rows */
} mm_priority_class;

#define MM_MAX_BUCKETS 32

/* A model's batching policy for the conductor. Every 0 field means "the model's default" (its Policy object). */
typedef struct mm_batch_policy {
  uint32_t struct_size;
  int32_t max_rows;            /* rows in one step of this model; 0 = default */
  int32_t n_buckets;           /* entries used in buckets[]; 0 = the model's default set */
  int32_t buckets[MM_MAX_BUCKETS]; /* ascending row buckets with a recorded graph each, e.g. 1..16,20,24,32,40,48,64 */
  int32_t run_ahead;           /* steps in flight (>= 1); 0 = default (kt2n: 2) */
  int32_t admission_run_ahead; /* steps kept queued while a prefill runs; 0 = default (kt2n: 1) */
  int32_t coalesce_us;         /* wait up to this long to fill a ragged batch; 0 = never wait */
  int32_t priority_class;      /* mm_priority_class; 0 = keep */
  int32_t max_queue;           /* admitted-but-waiting requests before MM_ERR_OVERLOADED; 0 = bytes only */
  int32_t reserved0;
} mm_batch_policy;

/* Reads the policy in effect. */
MM_API int32_t mm_batch_policy_get(mm_engine* engine, mm_model_id model, mm_batch_policy* out);
/* Replaces it between steps. Release builds accept only max_queue and priority_class; the rest needs MM_CFG_LAB
 * (otherwise MM_ERR_UNSUPPORTED). Changing buckets re-records graphs (blocks). */
MM_API int32_t mm_batch_policy_set(mm_engine* engine, mm_model_id model, const mm_batch_policy* policy, mm_error* err);

/* shared != 0: another process has a model on the same device, or loads one, or the host limits this one's memory. A
 * model that holds more device memory than it needs gives it back, when it can before this returns, and takes no more
 * until called with 0. */
MM_API int32_t mm_model_share_device(mm_engine* engine, mm_model_id model, int32_t shared);

/* One conductor step, as seen by an observer. */
typedef struct mm_step_info {
  uint32_t struct_size;
  int32_t stage_kind;   /* vc/stage.h StageKind: 0 Host, 1 Ragged, 2 ArStep, 3 Stream */
  mm_model_id model;
  uint64_t step;        /* per-engine step counter */
  int32_t live_rows;    /* rows with work */
  int32_t bucket;       /* rows computed (the bucket the live rows were compacted into) */
  int64_t launch_ns;    /* CLOCK_MONOTONIC at launch */
  int64_t device_ns;    /* device time of the step when measured (events), else -1 */
  const char* stage;    /* stage name (static storage) */
} mm_step_info;

/* Called on the conductor thread after each step; must return within microseconds and must not call back into the
 * engine. NULL removes it. Needs MM_CFG_LAB (otherwise MM_ERR_UNSUPPORTED). */
typedef void (*mm_step_observer)(void* user, const mm_step_info* step);
MM_API int32_t mm_set_step_observer(mm_engine* engine, mm_step_observer fn, void* user);

/* ------------------------------------------------------------------------- */
/* Events and streaming callbacks                                            */
/* ------------------------------------------------------------------------- */
typedef enum mm_event_kind {
  MM_EVENT_AUDIO = 1,        /* audio bytes in the request's format */
  MM_EVENT_TIMELINE = 2,     /* one timeline point (name + JSON fields); needs MM_REQ_TIMELINE */
  MM_EVENT_TRANSCRIPT = 3,   /* ASR text: a final segment (is_final = 1) or a partial hypothesis (0) */
  MM_EVENT_METRICS = 4,      /* end-of-request metrics (JSON) */
  MM_EVENT_PHRASE_DONE = 5,  /* TTS session: one phrase finished */
  MM_EVENT_DONE = 6,         /* terminal: request / session finished; status = OK or the failure */
  MM_EVENT_VOICE_BUILT = 7,  /* terminal for a voice-build job */
  MM_EVENT_HEADERS = 8       /* response metadata before the first audio / text (fields_json) */
} mm_event_kind;

/* Every pointer member points into engine-owned memory that stays valid until mm_events_release() for that event
 * (poll), or until the callback returns (callbacks). Unused members are 0 / NULL / -1. */
typedef struct mm_event {
  int32_t kind;            /* mm_event_kind */
  int32_t status;          /* DONE / VOICE_BUILT / mid-stream failure: mm_status; else 0 */
  uint64_t id;             /* request, session or job id */
  uint64_t user_data;      /* from the submit / open / build params */
  uint64_t seq;            /* per-id sequence number from 0, no gaps */
  int64_t at_ns;           /* CLOCK_MONOTONIC when it happened (not when it was delivered) */
  mm_model_id model;
  int32_t segment_index;   /* -1 = none */
  int32_t phrase_index;    /* TTS session phrase, -1 = none */

  /* MM_EVENT_AUDIO */
  const uint8_t* data;
  size_t data_len;
  int64_t sample_begin;    /* first sample of this chunk in the request's output */
  int32_t samples;
  int32_t chunk_index;     /* from 0 */
  int32_t is_final;        /* AUDIO: last chunk of the request / phrase; TRANSCRIPT: 1 = final segment */
  int32_t sample_rate;     /* AUDIO: Hz of `data` */

  /* MM_EVENT_TRANSCRIPT */
  const char* text;        /* UTF-8, NUL-terminated */
  int64_t t0_ms;           /* segment start in the input audio, -1 = unknown */
  int64_t t1_ms;           /* segment end, -1 = unknown */

  /* MM_EVENT_TIMELINE / METRICS / HEADERS / TRANSCRIPT (words, avg_logprob, ... as JSON) */
  const char* name;        /* static storage */
  const char* fields_json;

  /* DONE / VOICE_BUILT with an error */
  const mm_error* error;

  /* MM_EVENT_VOICE_BUILT */
  mm_voice_id voice;
} mm_event;

/* A streaming callback. Called on the engine's publisher thread, in seq order per id; must not block (copy and
 * return). Returning nonzero cancels that request / session (MM_CANCEL_REQUEST), e.g. when the client is gone.
 * The event's buffers are valid only until the callback returns. */
typedef int32_t (*mm_event_cb)(void* user, const mm_event* event);

/* Engine-wide sink: every event of every id WITHOUT its own callback goes to `fn` instead of the poll queue.
 * NULL restores polling. Set it before the first submit. */
MM_API int32_t mm_set_event_sink(mm_engine* engine, mm_event_cb fn, void* user);

/* An eventfd (EFD_NONBLOCK | EFD_CLOEXEC) readable while events are queued; -1 on Windows. */
MM_API int mm_event_fd(mm_engine* engine);
/* Moves up to `max` queued events into `out` (*n = count). timeout_ms: 0 = never wait, < 0 = wait until at least
 * one event, > 0 = wait at most that long. Shutdown wakes blocked polls with zero events. */
MM_API int32_t mm_poll(mm_engine* engine, mm_event* out, int32_t max, int32_t timeout_ms, int32_t* n);
/* Returns polled events' buffers to the engine. */
MM_API void mm_events_release(mm_engine* engine, const mm_event* events, int32_t n);

/* ------------------------------------------------------------------------- */
/* Cancellation and release (every id kind)                                  */
/* ------------------------------------------------------------------------- */
typedef enum mm_cancel_reason {
  MM_CANCEL_REQUEST = 0,  /* client closed */
  MM_CANCEL_DEADLINE = 1,
  MM_CANCEL_SHUTDOWN = 2
} mm_cancel_reason;

/* Cancels a request, session or job. Idempotent. The owner still receives a terminal event (MM_EVENT_DONE /
 * VOICE_BUILT with MM_ERR_CANCELLED or MM_ERR_DEADLINE_EXCEEDED). Device work for it stops at the next step
 * boundary (gate: in-flight gauge back to 0 within 100 ms; device work after cancel <= 5% of one request). */
MM_API int32_t mm_cancel(mm_engine* engine, uint64_t id, int32_t reason);
/* Frees a finished id (after its terminal event). Until then it stays valid for mm_cancel. */
MM_API int32_t mm_release(mm_engine* engine, uint64_t id);

/* ------------------------------------------------------------------------- */
/* TTS                                                                       */
/* ------------------------------------------------------------------------- */
typedef enum mm_audio_format {
  MM_FORMAT_PCM = 0,  /* raw s16le mono at the model's sample rate */
  MM_FORMAT_WAV = 1,
  MM_FORMAT_MP3 = 2,
  MM_FORMAT_OPUS = 3,
  MM_FORMAT_AAC = 4,
  MM_FORMAT_FLAC = 5,
  MM_FORMAT_F32 = 6   /* host float32 LE mono, before levelling / encoding */
} mm_audio_format;

typedef enum mm_output_mode {
  MM_OUTPUT_STREAM = 0,      /* progressive chunks */
  MM_OUTPUT_STREAM_FILE = 1, /* the streaming path, buffered into one complete file */
  MM_OUTPUT_COMPLETE = 2     /* one complete file (`stream: false`) */
} mm_output_mode;

typedef enum mm_marking {
  MM_MARKING_DEFAULT = 0,  /* the build's policy (D8: signed metadata; upstream watermark where it already applies) */
  MM_MARKING_METADATA = 1,
  MM_MARKING_WATERMARK = 2,
  MM_MARKING_NONE = 3      /* lab only (MM_CFG_LAB); exactness gates compare pre-marking PCM */
} mm_marking;

enum mm_sampler_present {
  MM_SAMPLER_HAS_PRESET = 1u << 0,
  MM_SAMPLER_HAS_TEMPERATURE = 1u << 1,
  MM_SAMPLER_HAS_TOP_P = 1u << 2,
  MM_SAMPLER_HAS_TOP_K = 1u << 3,
  MM_SAMPLER_HAS_MIN_P = 1u << 4,
  MM_SAMPLER_HAS_MAX_NEW_TOKENS = 1u << 5,
  MM_SAMPLER_HAS_REPETITION_PENALTY = 1u << 6,
  MM_SAMPLER_HAS_CFG_SCALE = 1u << 7
};

/* Sampler fields; only the fields whose bit is set in `present` were sent. Each model validates its own ranges
 * (kitten2: as kt2n_sampler). `preset` is a model-defined preset number (kitten2: 1 stable, 2 expressive). */
typedef struct mm_sampler {
  uint32_t present;
  int32_t preset;
  double temperature;
  double top_p;
  double min_p;
  int64_t top_k;
  int64_t max_new_tokens;
  double repetition_penalty;
  double cfg_scale;
} mm_sampler;

enum mm_request_flags {
  MM_REQ_TIMELINE = 1u << 0,      /* emit MM_EVENT_TIMELINE (needs MM_CFG_TIMELINE_ALLOWED) */
  MM_REQ_SEED = 1u << 1,          /* use `seed` (paired, reproducible runs) */
  MM_REQ_NORMALIZE_OFF = 1u << 4, /* raw text, no text normalisation (bit 4 as kt2n) */
  MM_REQ_METRICS = 1u << 5,       /* emit MM_EVENT_METRICS at the end */
  MM_REQ_PARTIAL_TEXT = 1u << 6   /* mm_asr_submit: also emit nonfinal TRANSCRIPT deltas while decoding, if supported */
};

typedef struct mm_tts_params {
  uint32_t struct_size;
  uint32_t flags;          /* mm_request_flags */
  mm_model_id model;
  const char* text;        /* UTF-8 */
  size_t text_len;         /* bytes */
  mm_voice_id voice;       /* MM_INVALID_ID = the model's default voice */
  const char* language;    /* BCP 47; NULL = the model's default */
  const char* request_id;  /* caller's request id (seed salt and logs; kitten2: as kt2n) */
  uint64_t seed;           /* with MM_REQ_SEED */
  mm_sampler sampler;
  double speed;            /* 1.0 = no stretch; 0 = 1.0 */
  int32_t format;          /* mm_audio_format */
  int32_t output;          /* mm_output_mode */
  int32_t speech_mode;     /* model-defined (kitten2: kt2n_speech_mode) */
  int32_t marking;         /* mm_marking */
  int32_t priority_class;  /* mm_priority_class; 0 = the model's */
  int32_t reserved0;
  int64_t deadline_ns;     /* absolute CLOCK_MONOTONIC; 0 = none */
  uint64_t user_data;      /* echoed in every event */
  mm_event_cb on_event;    /* NULL = the engine sink or the poll queue */
  void* on_event_user;
  const char* control_json; /* model-specific request controls. Models with MM_CAP_TTS_REFERENCE_AUDIO
                               accept reference_audio_b64 (WAV) and reference_text. */
} mm_tts_params;

/* Validates (public 4xx come back here, synchronously), admits by bytes (MM_ERR_OVERLOADED), then queues. Never
 * waits for the device. */
MM_API int32_t mm_tts_submit(mm_engine* engine, const mm_tts_params* params, mm_request_id* out, mm_error* err);

typedef struct mm_tts_session_params {
  uint32_t struct_size;
  uint32_t flags;
  mm_model_id model;
  mm_voice_id voice;
  const char* language;
  const char* request_id;
  uint64_t seed;
  mm_sampler sampler;
  double speed;
  int32_t format;          /* MM_FORMAT_PCM or MM_FORMAT_F32 */
  int32_t speech_mode;
  int32_t marking;
  int32_t priority_class;
  int64_t deadline_ns;
  uint64_t user_data;
  mm_event_cb on_event;
  void* on_event_user;
} mm_tts_session_params;

MM_API int32_t mm_tts_session_open(mm_engine* engine, const mm_tts_session_params* params, mm_session_id* out,
                                   mm_error* err);
MM_API int32_t mm_tts_session_append(mm_engine* engine, mm_session_id session, const char* text, size_t len,
                                     mm_error* err);
/* Everything appended so far is spoken without waiting for more text. */
MM_API int32_t mm_tts_session_commit(mm_engine* engine, mm_session_id session, mm_error* err);
/* Input closed: flush, finish every phrase, then MM_EVENT_DONE for the session. */
MM_API int32_t mm_tts_session_done(mm_engine* engine, mm_session_id session, mm_error* err);

/* Voices of a TTS model. */
typedef struct mm_voice_info {
  uint32_t struct_size;
  int32_t kind;            /* 0 built-in, 1 inline clone, 2 saved */
  char name[96];
  char language[16];
  int32_t refs;            /* in-flight requests holding it */
  int32_t reserved0;
} mm_voice_info;

MM_API int32_t mm_voice_lookup(mm_engine* engine, mm_model_id model, const char* name, mm_voice_id* out,
                               mm_error* err);
MM_API int32_t mm_voice_info_get(mm_engine* engine, mm_voice_id voice, mm_voice_info* out);
/* The model's voices as a JSON array of mm_voice_info objects. */
MM_API int32_t mm_voices_json(mm_engine* engine, mm_model_id model, char* buf, size_t cap, size_t* len);
/* Prepares a voice on the device now (blocks; as kt2n_voice_prepare). */
MM_API int32_t mm_voice_prepare(mm_engine* engine, mm_voice_id voice, mm_error* err);

enum mm_voice_build_flags {
  MM_VB_INLINE = 1u << 0,
  MM_VB_SAVED = 1u << 1,
  MM_VB_DECODED_PCM = 1u << 2,
  MM_VB_CONSENT = 1u << 3,
  MM_VB_VERIFY_SPEAKER = 1u << 4
};

typedef struct mm_voice_build_params {
  uint32_t struct_size;
  uint32_t flags;                   /* mm_voice_build_flags */
  mm_model_id model;
  const void* audio;                /* encoded reference audio */
  size_t audio_len;
  const char* audio_format;
  const float* pcm;                 /* with MM_VB_DECODED_PCM */
  size_t pcm_samples;
  int32_t pcm_rate;
  int32_t consent_speaker_dim;
  const float* consent_speaker;
  const char* reference_transcript;
  const char* language;
  const char* identity_key;
  /* Consent attestation (production gate "voice cloning"): the caller's record that the speaker consented. Required
   * for every reference-audio upload (NULL or "" -> MM_ERR_CONSENT_REQUIRED); its SHA-256 and the audio's SHA-256
   * go to the audit log. */
  const char* consent_attestation;
  int64_t deadline_ns;
  uint64_t user_data;
} mm_voice_build_params;

MM_API int32_t mm_voice_build(mm_engine* engine, const mm_voice_build_params* params, mm_job_id* out, mm_error* err);
MM_API int32_t mm_voice_load(mm_engine* engine, mm_model_id model, const void* artifact, size_t len,
                             mm_voice_id* out, mm_error* err);
MM_API int32_t mm_voice_export(mm_engine* engine, mm_voice_id voice, void* buf, size_t cap, size_t* len);
MM_API int32_t mm_voice_evict(mm_engine* engine, mm_voice_id voice);

/* ------------------------------------------------------------------------- */
/* ASR                                                                       */
/* ------------------------------------------------------------------------- */
typedef enum mm_asr_task {
  MM_ASR_TRANSCRIBE = 0,
  MM_ASR_TRANSLATE = 1  /* to English (Whisper) */
} mm_asr_task;

typedef enum mm_timestamps {
  MM_TIMESTAMPS_NONE = 0,
  MM_TIMESTAMPS_SEGMENT = 1,
  MM_TIMESTAMPS_WORD = 2   /* verbose_json words (WHISPER-26) */
} mm_timestamps;

typedef enum mm_audio_input {
  MM_AUDIO_IN_ENCODED = 0, /* bytes of a container (wav, flac, mp3, ogg, webm, m4a); decoded in-process */
  MM_AUDIO_IN_PCM_F32 = 1, /* mono float32 at `sample_rate` */
  MM_AUDIO_IN_PCM_S16 = 2  /* mono s16le at `sample_rate` */
} mm_audio_input;

typedef struct mm_asr_params {
  uint32_t struct_size;
  uint32_t flags;           /* mm_request_flags (SEED, TIMELINE, METRICS, PARTIAL_TEXT) */
  mm_model_id model;
  const void* audio;        /* the whole input for mm_asr_submit; NULL for mm_asr_stream_open */
  size_t audio_len;         /* bytes */
  int32_t input;            /* mm_audio_input */
  int32_t sample_rate;      /* PCM inputs: Hz (resampled to the model rate in-process) */
  const char* audio_format; /* MM_AUDIO_IN_ENCODED: "wav" | "flac" | "mp3" | "ogg" | "webm" | "m4a"; NULL = sniff */
  const char* language;     /* BCP 47 or model code; NULL = detect (MM_CAP_LANGUAGE_DETECT) or the model default */
  const char* prompt;       /* initial prompt / context text; NULL = none */
  int32_t task;             /* mm_asr_task */
  int32_t timestamps;       /* mm_timestamps */
  int32_t beam_size;        /* 0 = the model's default; 1 = greedy */
  int32_t priority_class;
  double temperature;       /* 0 = deterministic decoding */
  uint64_t seed;
  const char* request_id;
  int64_t deadline_ns;
  uint64_t user_data;
  mm_event_cb on_event;
  void* on_event_user;
  const char* control_json; /* model-specific (e.g. Indic decoder "ctc" | "rnnt"); unknown keys fail closed */
} mm_asr_params;

/* Offline transcription of a complete input: TRANSCRIPT events (one per final segment) then DONE. With
 * MM_REQ_PARTIAL_TEXT, a model may also emit nonfinal TRANSCRIPT events with append-only text as it decodes. They then
 * carry all of each segment's text, with any space that joins it to the previous one, before that segment.
 * If a hypothesis is revised, empty text and partial_snapshot.text in fields_json replace that hypothesis. */
MM_API int32_t mm_asr_submit(mm_engine* engine, const mm_asr_params* params, mm_request_id* out, mm_error* err);
/* Streaming input: open (params.audio ignored), feed chunks, finalize. Models may emit nonfinal TRANSCRIPT
 * deltas while input arrives. A revisable hypothesis can instead use empty text and a fields_json
 * object with partial_snapshot.text (replacement text for all audio through t1_ms); it is never a delta.
 * On success, final transcript segments are followed by DONE. */
MM_API int32_t mm_asr_stream_open(mm_engine* engine, const mm_asr_params* params, mm_session_id* out, mm_error* err);
MM_API int32_t mm_asr_stream_feed(mm_engine* engine, mm_session_id stream, const void* audio, size_t len,
                                  mm_error* err);
MM_API int32_t mm_asr_stream_finalize(mm_engine* engine, mm_session_id stream, mm_error* err);

/* ------------------------------------------------------------------------- */
/* Stats                                                                     */
/* ------------------------------------------------------------------------- */
typedef struct mm_stats {
  uint32_t struct_size;
  int32_t models_loaded;
  int32_t active_requests;   /* admitted and running */
  int32_t queued_requests;   /* admitted, waiting for rows */
  int32_t active_sessions;
  int32_t live_rows;         /* rows in the current step, all models */
  int32_t reserved0;
  int32_t reserved1;
  uint64_t device_arena_bytes;
  uint64_t device_arena_used;
  uint64_t host_arena_bytes;
  uint64_t host_arena_used;
  uint64_t requests_done;
  uint64_t requests_failed;
  uint64_t requests_cancelled;
  uint64_t requests_rejected; /* MM_ERR_OVERLOADED */
  uint64_t steps;
  uint64_t inflight_gauge;   /* requests + sessions holding resources (drain barrier, cancel gate) */
} mm_stats;

MM_API int32_t mm_stats_get(mm_engine* engine, mm_stats* out);
/* Engine and per-model health as JSON. buf too small: *len = bytes needed (incl. NUL), MM_ERR_TOO_SMALL. */
MM_API int32_t mm_stats_json(mm_engine* engine, char* buf, size_t cap, size_t* len);
/* Prometheus text exposition of every counter and gauge (the server's /metrics). */
MM_API int32_t mm_metrics_text(mm_engine* engine, char* buf, size_t cap, size_t* len);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* MULTIMODAL_H_ */
