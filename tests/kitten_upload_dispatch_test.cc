#include "../models/kitten_asr/upload_dispatch.h"

#include <iostream>
#include <thread>

namespace {
int failures = 0;
void check(bool condition, const char* message) {
  if (!condition) {
    std::cerr << message << '\n';
    ++failures;
  }
}
}

int main() {
  using vc::kitten_asr::UploadCommands;
  UploadCommands commands;
  unsigned executed = 0;
  auto first = commands.submit([&] { ++executed; }, false);
  check(!commands.should_run(true, false), "initial ready realtime wins");
  commands.took_realtime(false);
  check(commands.should_run(true, false), "upload alternates after realtime");
  check(!commands.should_run(true, true), "one ready terminal may pass upload");
  commands.took_realtime(true);
  check(commands.should_run(true, true), "second terminal cannot starve upload");
  auto task = commands.take();
  check(!commands.should_run(false, false), "taken task removed from queue");
  const auto producer = std::this_thread::get_id();
  std::thread::id sdk_owner;
  std::thread worker([&] { sdk_owner = std::this_thread::get_id(); task(); });
  first.get();
  worker.join();
  check(executed == 1 && sdk_owner != producer, "task completes on designated owner");

  bool cancelled = false;
  auto before = commands.submit([&] {
    if (cancelled) throw std::runtime_error("cancel before SDK operation");
    ++executed;
  }, false);
  cancelled = true;
  commands.take()();
  try { before.get(); check(false, "before-group cancellation lost"); }
  catch (const std::runtime_error&) {}
  check(executed == 1, "cancelled task did not run SDK operation");

  cancelled = false;
  auto after = commands.submit([&] {
    ++executed;
    cancelled = true;
    if (cancelled) throw std::runtime_error("cancel after completed group");
  }, false);
  commands.take()();
  try { after.get(); check(false, "after-group cancellation lost"); }
  catch (const std::runtime_error&) {}
  auto final = commands.submit([&] { ++executed; }, false);
  check(commands.should_run(false, false), "upload runs when no realtime ready");
  commands.take()();
  final.get();
  check(executed == 3 && commands.empty(), "queue continues after exceptional future");

  try { (void)commands.submit([] {}, true); check(false, "shutdown accepted new command"); }
  catch (const std::runtime_error&) {}
  check(commands.empty(), "refusal leaves queue unchanged");
  std::future<void> abandoned;
  {
    UploadCommands destroyed;
    abandoned = destroyed.submit([] {}, false);
  }
  try { abandoned.get(); check(false, "destroyed pending command never settled"); }
  catch (const std::future_error& error) {
    check(error.code() == std::make_error_code(std::future_errc::broken_promise), "destruction has exact broken-promise reason");
  }
  return failures == 0 ? 0 : 1;
}
