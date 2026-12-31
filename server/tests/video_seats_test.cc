// A video to upscale takes every seat of its model. A picture sent behind it waits in the host's queue, where it times
// out or is cancelled at once, not in the backend behind the video. A video that leaves the line frees the seat.
#include "host.h"

#include <chrono>
#include <cstdio>
#include <future>
#include <thread>

using namespace std::chrono_literals;

struct Result final : vc::Sink {
  std::promise<int> done;
  std::future<int> status = done.get_future();
  void on_headers(const vc::json&) override {}
  void on_audio(std::string&&, bool, int64_t) override {}
  void on_event(const vc::json&) override {}
  void on_done(int code, vc::json) override { done.set_value(code); }
};

int main() {
  const auto fail = [](const char* what) { return std::printf("FAIL: %s\n", what), 1; };
  std::string error;
  auto host = vc::Host::create({{"models", {{{"name", "m"}, {"backend", "test-image"}, {"max_inflight", 2},
                                             {"queue_timeout_ms", 2000}, {"step_ms", 50}}}}},
                               &error);
  if (!host) return std::printf("FAIL: %s\n", error.c_str()), 1;
  uint64_t id = 0;
  const auto send = [&](bool video, int steps) {
    auto result = std::make_shared<Result>();
    vc::MediaParams p;
    p.model = "m";
    p.prompt = "x";
    p.settings = {{"steps", steps}};
    if (video) p.video = "clip";
    if (host->submit_media(std::move(p), "image", result, &id)) result->done.set_value(-1);
    return result;
  };
  const auto running = [&] { return host->stats_json().at("m").at("inflight").get<int>(); };
  const auto ends = [](const std::shared_ptr<Result>& r, std::chrono::milliseconds within) {
    return r->status.wait_for(within) == std::future_status::ready ? r->status.get() : -2;
  };

  auto first = send(false, 10), second = send(false, 10);
  if (running() != 2) return fail("two pictures run at once");
  if (ends(first, 10s) != MM_OK || ends(second, 10s) != MM_OK) return fail("two pictures finish");

  auto video = send(true, 80);  // 4 s
  auto behind = send(false, 1);
  if (running() != 1) return fail("a picture does not take a seat beside a video");
  if (ends(behind, 3500ms) != MM_ERR_OVERLOADED) return fail("a picture behind a video reaches its queue timeout");
  behind = send(false, 1);
  host->cancel(id, 0);
  if (ends(behind, 1s) != MM_ERR_CANCELLED) return fail("a picture cancelled behind a video ends at once");
  if (ends(video, 0ms) != -2) return fail("the video was still running");
  if (ends(video, 10s) != MM_OK) return fail("the video finishes");

  auto picture = send(false, 4);  // 200 ms
  video = send(true, 20);
  behind = send(false, 1);
  if (running() != 1) return fail("a video waits for the running picture");
  if (ends(picture, 10s) != MM_OK || ends(video, 10s) != MM_OK || ends(behind, 10s) != MM_OK)
    return fail("the video runs after the picture");

  picture = send(false, 20);  // 1 s
  video = send(true, 1);
  const uint64_t waiting = id;
  behind = send(false, 1);
  host->cancel(waiting, 0);
  if (ends(video, 0ms) != MM_ERR_CANCELLED || running() != 2) return fail("a cancelled video frees the seat behind it");
  if (ends(picture, 10s) != MM_OK || ends(behind, 10s) != MM_OK) return fail("both pictures finish");

  picture = send(false, 80);  // 4 s, past the queue timeout of 2 s
  video = send(true, 1);
  std::this_thread::sleep_for(1s);  // so the picture's own timeout is a second after the video's
  behind = send(false, 1);
  if (ends(video, 5s) != MM_ERR_OVERLOADED || running() != 2) return fail("a timed-out video frees the seat behind it");
  if (ends(picture, 10s) != MM_OK || ends(behind, 10s) != MM_OK) return fail("the picture behind it runs");
  std::puts("video seats ok");
}
