// Character progress and per-segment stop reasons (KT2N_REQ_BILLING, KT2N_EVENT_BILLING,
// kt2n_billing_get) on the CPU stubs.
#include <gtest/gtest.h>

#include <chrono>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "kt2n/engine.h"

namespace {

struct Billing {
  kt2n_billing_span span{};
  int32_t status = 0;
  int32_t segment = -1;
  uint64_t seq = 0;
  std::string fields;
};

struct Run {
  int status = -1;
  std::vector<Billing> billing;
  uint64_t first_audio_seq = UINT64_MAX;
  int64_t samples = 0;
};

kt2n_engine* make_engine() {
  kt2n_engine_config cfg{};
  cfg.struct_size = sizeof cfg;
  cfg.abi_version = KT2N_ABI_VERSION;
  cfg.max_streams = 10;
  kt2n_engine* e = nullptr;
  kt2n_error err{};
  EXPECT_EQ(kt2n_engine_create(&cfg, &e, &err), KT2N_OK) << err.message;
  return e;
}

uint64_t submit(kt2n_engine* e, const std::string& text, uint32_t flags, int output = KT2N_OUTPUT_STREAM,
                int format = KT2N_FORMAT_PCM) {
  kt2n_request_params p{};
  p.struct_size = sizeof p;
  p.flags = KT2N_REQ_SEED | flags;
  p.text = text.data();
  p.text_len = text.size();
  p.voice = 1;
  p.request_id = "billing";
  p.seed = 7;
  p.speed = 1.0;
  p.format = format;
  p.output = output;
  kt2n_request_id id = 0;
  kt2n_error err{};
  EXPECT_EQ(kt2n_submit(e, &p, &id, &err), KT2N_OK) << err.message;
  return id;
}

std::map<uint64_t, Run> drain(kt2n_engine* e, size_t n, int timeout_s = 60) {
  std::map<uint64_t, Run> out;
  size_t done = 0;
  kt2n_event ev[32];
  const auto t0 = std::chrono::steady_clock::now();
  while (done < n && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(timeout_s)) {
    int32_t k = 0;
    kt2n_poll(e, ev, 32, 200, &k);
    for (int i = 0; i < k; ++i) {
      Run& r = out[ev[i].id];
      if (ev[i].kind == KT2N_EVENT_BILLING) {
        Billing b;
        EXPECT_EQ(ev[i].data_len, sizeof(kt2n_billing_span));
        if (ev[i].data && ev[i].data_len >= sizeof(kt2n_billing_span)) std::memcpy(&b.span, ev[i].data, sizeof b.span);
        b.status = ev[i].status;
        b.segment = ev[i].segment_index;
        b.seq = ev[i].seq;
        b.fields = ev[i].fields_json ? ev[i].fields_json : "";
        r.billing.push_back(b);
      } else if (ev[i].kind == KT2N_EVENT_AUDIO) {
        if (r.first_audio_seq == UINT64_MAX) r.first_audio_seq = ev[i].seq;
        r.samples += ev[i].samples;
      } else if (ev[i].kind == KT2N_EVENT_DONE) {
        r.status = ev[i].status;
        ++done;
      }
    }
    kt2n_events_release(e, ev, k);
  }
  return out;
}

std::string long_text() {
  std::string text;
  for (int i = 0; i < 10; ++i)
    text += "This is sentence number " + std::to_string(i) + ", and it belongs to a longer text that keeps going. ";
  return text;
}

// Progress invariants on one finished request's events.
void check_request(kt2n_engine* e, uint64_t id, const Run& r, bool expect_complete) {
  std::vector<const Billing*> audio, finished;
  for (const auto& b : r.billing) (b.span.phase == KT2N_BILLING_SEGMENT_AUDIO ? audio : finished).push_back(&b);
  ASSERT_FALSE(audio.empty());
  ASSERT_FALSE(finished.empty());
  // Planned is fixed; processed never falls; audio spans are contiguous and disjoint.
  const int64_t planned = r.billing.front().span.planned;
  EXPECT_GT(planned, 0);
  int64_t last_processed = 0, next_begin = 0, sum = 0;
  for (const auto& b : r.billing) {
    EXPECT_EQ(b.span.planned, planned);
    EXPECT_GE(b.span.processed, last_processed);
    last_processed = b.span.processed;
    EXPECT_NE(b.fields.find("\"planned\":" + std::to_string(planned)), std::string::npos) << b.fields;
  }
  for (const Billing* b : audio) {
    EXPECT_EQ(b->status, 0);
    EXPECT_EQ(b->span.stop_reason, 0);
    EXPECT_EQ(b->span.span_begin, next_begin);
    EXPECT_GT(b->span.span_end, b->span.span_begin);
    next_begin = b->span.span_end;
    sum += b->span.span_end - b->span.span_begin;
    EXPECT_EQ(b->span.processed, sum);
    EXPECT_NE(b->fields.find("\"phase\":1,"), std::string::npos) << b->fields;
    EXPECT_NE(b->fields.find("\"stop_reason\":null"), std::string::npos) << b->fields;
  }
  // The first billing event comes before the request's first audio event.
  EXPECT_LT(r.billing.front().seq, r.first_audio_seq);
  // One stop reason per LM segment (job ordinal), a known name, the same value in status and payload.
  std::set<int32_t> ordinals;
  for (const Billing* b : finished) {
    EXPECT_TRUE(ordinals.insert(b->segment).second) << "segment " << b->segment << " finished twice";
    EXPECT_GE(b->segment, 0);
    EXPECT_EQ(b->status, b->span.stop_reason);
    const char* name = kt2n_stop_reason_name(b->span.stop_reason);
    ASSERT_NE(name, nullptr) << b->span.stop_reason;
    EXPECT_NE(b->fields.find(std::string("\"stop_reason\":\"") + name + "\""), std::string::npos) << b->fields;
    EXPECT_NE(b->fields.find("\"phase\":2,"), std::string::npos) << b->fields;
  }
  kt2n_billing_progress pg{};
  ASSERT_EQ(kt2n_billing_get(e, id, &pg), KT2N_OK);
  EXPECT_EQ(pg.planned, planned);
  EXPECT_EQ(pg.processed, last_processed);
  EXPECT_EQ(pg.has_audio, 1);
  if (expect_complete) {
    EXPECT_EQ(pg.processed, pg.planned);
    EXPECT_EQ(pg.complete, 1);
    EXPECT_EQ(sum, planned);
  }
}

TEST(Billing, StopReasonNamesAreTheReferenceNames) {
  EXPECT_STREQ(kt2n_stop_reason_name(KT2N_STOP_EOS), "eos");
  EXPECT_STREQ(kt2n_stop_reason_name(KT2N_STOP_STOP), "stop");
  EXPECT_STREQ(kt2n_stop_reason_name(KT2N_STOP_BUDGET), "budget");
  EXPECT_STREQ(kt2n_stop_reason_name(KT2N_STOP_MAX_NEW_TOKENS), "max_new_tokens");
  EXPECT_STREQ(kt2n_stop_reason_name(KT2N_STOP_CEILING), "ceiling");
  EXPECT_STREQ(kt2n_stop_reason_name(KT2N_STOP_CANCELLED), "cancelled");
  EXPECT_EQ(kt2n_stop_reason_name(KT2N_STOP_NONE), nullptr);
  EXPECT_EQ(kt2n_stop_reason_name(99), nullptr);
}

TEST(Billing, StreamedRequestBillsEverySegmentOnce) {
  kt2n_engine* e = make_engine();
  const uint64_t id = submit(e, long_text(), KT2N_REQ_BILLING);
  auto r = drain(e, 1);
  ASSERT_EQ(r[id].status, KT2N_OK);
  check_request(e, id, r[id], true);
  EXPECT_GT(r[id].billing.size(), 2u);  // several planned segments
  EXPECT_EQ(kt2n_release(e, id), KT2N_OK);
  kt2n_engine_destroy(e);
}

TEST(Billing, CompleteFileBillsEverySegmentOnce) {
  kt2n_engine* e = make_engine();
  const uint64_t id = submit(e, long_text(), KT2N_REQ_BILLING, KT2N_OUTPUT_COMPLETE, KT2N_FORMAT_WAV);
  auto r = drain(e, 1);
  ASSERT_EQ(r[id].status, KT2N_OK);
  check_request(e, id, r[id], true);
  kt2n_engine_destroy(e);
}

TEST(Billing, NoEventsWithoutTheFlagButProgressIsReadable) {
  kt2n_engine* e = make_engine();
  const uint64_t id = submit(e, "Hello there. A short request without billing events.", 0);
  auto r = drain(e, 1);
  ASSERT_EQ(r[id].status, KT2N_OK);
  EXPECT_TRUE(r[id].billing.empty());
  kt2n_billing_progress pg{};
  ASSERT_EQ(kt2n_billing_get(e, id, &pg), KT2N_OK);
  EXPECT_GT(pg.planned, 0);
  EXPECT_EQ(pg.processed, pg.planned);
  EXPECT_EQ(pg.complete, 1);
  EXPECT_EQ(kt2n_billing_get(e, 987654321, &pg), KT2N_ERR_INVALID_HANDLE);
  EXPECT_EQ(kt2n_billing_get(e, id, nullptr), KT2N_ERR_INVALID_ARGUMENT);
  kt2n_engine_destroy(e);
}

TEST(Billing, CancelledRequestNeverOverbills) {
  kt2n_engine* e = make_engine();
  const uint64_t id = submit(e, long_text() + long_text(), KT2N_REQ_BILLING);
  // Let some audio exist, then cancel (the client closed).
  kt2n_event ev[32];
  bool saw_audio = false;
  std::vector<kt2n_event> keep;
  const auto t0 = std::chrono::steady_clock::now();
  while (!saw_audio && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(30)) {
    int32_t k = 0;
    kt2n_poll(e, ev, 32, 200, &k);
    for (int i = 0; i < k; ++i) saw_audio |= ev[i].id == id && ev[i].kind == KT2N_EVENT_AUDIO;
    kt2n_events_release(e, ev, k);
  }
  ASSERT_TRUE(saw_audio);
  ASSERT_EQ(kt2n_cancel(e, id, KT2N_CANCEL_REQUEST), KT2N_OK);
  auto r = drain(e, 1);
  EXPECT_EQ(r[id].status, KT2N_ERR_CANCELLED);
  kt2n_billing_progress pg{};
  ASSERT_EQ(kt2n_billing_get(e, id, &pg), KT2N_OK);
  EXPECT_GT(pg.processed, 0);
  EXPECT_LE(pg.processed, pg.planned);
  for (const auto& b : r[id].billing) EXPECT_LE(b.span.processed, pg.processed);
  kt2n_engine_destroy(e);
}

TEST(Billing, WsSessionProgressSumsItsPhrases) {
  kt2n_engine* e = make_engine();
  kt2n_session_params sp{};
  sp.struct_size = sizeof sp;
  sp.flags = KT2N_REQ_BILLING;
  sp.voice = 1;
  sp.request_id = "ws-billing";
  sp.speed = 1.0;
  kt2n_session_id sid = 0;
  kt2n_error err{};
  ASSERT_EQ(kt2n_session_open(e, &sp, &sid, &err), KT2N_OK) << err.message;
  const std::string a = "Hello from the socket, this is the first turn. ";
  const std::string b = "And here is a second turn of text for the session.";
  ASSERT_EQ(kt2n_session_text_append(e, sid, a.data(), a.size(), &err), KT2N_OK);
  ASSERT_EQ(kt2n_session_commit(e, sid, &err), KT2N_OK);
  ASSERT_EQ(kt2n_session_text_append(e, sid, b.data(), b.size(), &err), KT2N_OK);
  ASSERT_EQ(kt2n_session_done(e, sid, &err), KT2N_OK);
  auto r = drain(e, 1);
  ASSERT_EQ(r[sid].status, KT2N_OK);
  // Phrase events come under the session id; each phrase's segments are billed once.
  int64_t audio_sum = 0;
  int finished = 0;
  for (const auto& bl : r[sid].billing) {
    if (bl.span.phase == KT2N_BILLING_SEGMENT_AUDIO) audio_sum += bl.span.span_end - bl.span.span_begin;
    if (bl.span.phase == KT2N_BILLING_SEGMENT_FINISHED) {
      ++finished;
      EXPECT_NE(kt2n_stop_reason_name(bl.span.stop_reason), nullptr);
    }
  }
  EXPECT_GE(finished, 2);
  kt2n_billing_progress pg{};
  ASSERT_EQ(kt2n_billing_get(e, sid, &pg), KT2N_OK);
  EXPECT_GT(pg.planned, 0);
  EXPECT_EQ(pg.processed, pg.planned);
  EXPECT_EQ(pg.processed, audio_sum);
  EXPECT_EQ(pg.complete, 1);
  EXPECT_EQ(kt2n_release(e, sid), KT2N_OK);
  kt2n_engine_destroy(e);
}

}  // namespace
