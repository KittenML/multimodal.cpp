// Public error table: kt2n's rows (engines/tts2/src/engine/engine.cc kErrors, same codes and strings) plus the
// multimodal additions.
#include <cstdio>

#include "vc/status.h"
#include "multimodal.h"

namespace {

const mm_error_info kErrors[] = {
    {MM_OK, 0, "", ""},
    {MM_ERR_INVALID_ARGUMENT, 500, "internal_error", "server_error"},
    {MM_ERR_INVALID_HANDLE, 500, "internal_error", "server_error"},
    {MM_ERR_ABI_MISMATCH, 500, "internal_error", "server_error"},
    {MM_ERR_AGAIN, 0, "", ""},
    {MM_ERR_CANCELLED, 0, "", ""},
    {MM_ERR_NOT_READY, 503, "service_unavailable", "server_error"},
    {MM_ERR_UNSUPPORTED, 500, "internal_error", "server_error"},
    {MM_ERR_TOO_SMALL, 0, "", ""},
    {MM_ERR_NO_BACKEND, 503, "service_unavailable", "server_error"},
    {MM_ERR_INTEGRITY, 500, "internal_error", "server_error"},
    {MM_ERR_INVALID_REQUEST, 400, "invalid_request_error", "invalid_request_error"},
    {MM_ERR_INVALID_INPUT, 400, "invalid_input", "invalid_request_error"},
    {MM_ERR_INVALID_VOICE, 400, "invalid_voice", "invalid_request_error"},
    {MM_ERR_INVALID_RESPONSE_FORMAT, 400, "invalid_response_format", "invalid_request_error"},
    {MM_ERR_INVALID_STREAM_FORMAT, 400, "invalid_stream_format", "invalid_request_error"},
    {MM_ERR_REQUEST_TOO_LARGE, 413, "request_too_large", "invalid_request_error"},
    {MM_ERR_CUSTOM_VOICE_REALTIME_NOT_SUPPORTED, 400, "custom_voice_realtime_not_supported", "invalid_request_error"},
    {MM_ERR_INPUT_ALREADY_CLOSED, 400, "input_already_closed", "invalid_request_error"},
    {MM_ERR_INVALID_SESSION_CONFIGURATION, 400, "invalid_session_configuration", "invalid_request_error"},
    {MM_ERR_MODEL_NOT_FOUND, 404, "model_not_found", "invalid_request_error"},
    {MM_ERR_VOICE_NOT_FOUND, 404, "voice_not_found", "invalid_request_error"},
    {MM_ERR_GPU_MEMORY_LIMIT, 413, "gpu_memory_limit_exceeded", "invalid_request_error"},
    {MM_ERR_OVERLOADED, 429, "rate_limit_exceeded", "rate_limit_error"},
    {MM_ERR_INVALID_LANGUAGE, 400, "invalid_language", "invalid_request_error"},
    {MM_ERR_CONSENT_REQUIRED, 400, "consent_required", "invalid_request_error"},
    {MM_ERR_INVALID_AUDIO, 400, "invalid_audio", "invalid_request_error"},
    {MM_ERR_INVALID_AUDIO_DURATION, 400, "invalid_audio_duration", "invalid_request_error"},
    {MM_ERR_INVALID_AUDIO_SIGNAL, 400, "invalid_audio_signal", "invalid_request_error"},
    {MM_ERR_INVALID_REFERENCE_AUDIO, 400, "invalid_reference_audio", "invalid_request_error"},
    {MM_ERR_REFERENCE_ALIGNMENT_FAILED, 422, "invalid_reference_audio", "invalid_request_error"},
    {MM_ERR_SPEAKER_EMBEDDING_FAILED, 422, "speaker_embedding_failed", "invalid_request_error"},
    {MM_ERR_SPEAKER_VERIFICATION_FAILED, 422, "speaker_verification_failed", "invalid_request_error"},
    {MM_ERR_CONSENT_PHRASE_MISMATCH, 400, "consent_phrase_mismatch", "invalid_request_error"},
    {MM_ERR_UNSUPPORTED_CONSENT_LANGUAGE, 400, "unsupported_consent_language", "invalid_request_error"},
    {MM_ERR_CONSENT_REQUIRES_SPEAKER_VERIFICATION, 409, "consent_requires_speaker_verification",
     "invalid_request_error"},
    {MM_ERR_VOICE_ARTIFACT_VERSION_MISMATCH, 409, "voice_artifact_version_mismatch", "invalid_request_error"},
    {MM_ERR_VOICE_ARTIFACT_REBUILDING, 503, "voice_artifact_rebuilding", "server_error"},
    {MM_ERR_CUSTOM_VOICE_CREATION_BUSY, 429, "custom_voice_creation_busy", "rate_limit_error"},
    {MM_ERR_CUSTOM_VOICE_SERVICE_ERROR, 503, "custom_voice_service_error", "server_error"},
    {MM_ERR_CUSTOM_VOICE_SERVICE_UNAVAILABLE, 503, "custom_voice_service_unavailable", "server_error"},
    {MM_ERR_INVALID_REFERENCE_TRANSCRIPT, 400, "invalid_reference_transcript", "invalid_request_error"},
    {MM_ERR_INVALID_CONSENT_TRANSCRIPT, 400, "invalid_consent_transcript", "invalid_request_error"},
    {MM_ERR_AUDIO_TOO_LONG, 413, "audio_too_long", "invalid_request_error"},
    {MM_ERR_UNSUPPORTED_AUDIO_FORMAT, 400, "unsupported_audio_format", "invalid_request_error"},
    {MM_ERR_SPEECH_GENERATION_FAILED, 503, "speech_generation_failed", "server_error"},
    {MM_ERR_DEADLINE_EXCEEDED, 503, "speech_generation_failed", "server_error"},
    {MM_ERR_SERVICE_UNAVAILABLE, 503, "service_unavailable", "server_error"},
    {MM_ERR_INTERNAL, 500, "internal_error", "server_error"},
    {MM_ERR_TRANSCRIPTION_FAILED, 503, "transcription_failed", "server_error"},
    {MM_ERR_DEVICE_LOST, 503, "service_unavailable", "server_error"},
};

}  // namespace

extern "C" MM_API const mm_error_info* mm_error_lookup(int32_t status) {
  for (const auto& e : kErrors)
    if (e.status == status) return &e;
  for (const auto& e : kErrors)
    if (e.status == MM_ERR_INTERNAL) return &e;
  return &kErrors[0];
}

namespace vc {

void fill_error(const Status& s, mm_error* err) {
  if (!err) return;
  const mm_error_info* info = mm_error_lookup(s.code);
  err->status = s.code;
  err->http_status = info->http_status;
  std::snprintf(err->code, sizeof err->code, "%s", info->code);
  std::snprintf(err->param, sizeof err->param, "%s", s.param.c_str());
  std::snprintf(err->message, sizeof err->message, "%s", s.message.c_str());
}

}  // namespace vc
