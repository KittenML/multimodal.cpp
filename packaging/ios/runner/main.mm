// Multimodal runner app for iPhone. The desktop CLI (`multimodal ... --device iphone`) installs this app, writes a job to
// Documents/job/job.json and launches it. Each runner (kokoro, ggml-tts, whisper, ...) is an embedded framework with its
// own ggml copy that exports only mm_runner_main (server/CMakeLists.txt, MM_RUNNER_FRAMEWORK). The app opens the job's
// framework or frameworks and runs the same HTTP server as a desktop runner on a loopback port. The CLI reaches that port
// through a USB port forward, so requests, streaming and errors are the desktop ones.
//
// job.json: {"runners": [{"runner": "whisper", "args": ["--config", "@MM_DOCS@/job/whisper.json", "--port", "18181", ...],
//            "env": {"KEY": "value"}}], "keep_awake": true}
// "@MM_DOCS@" (Documents) and "@MM_APP@" (the app bundle) in arguments, environment values and the file named after
// --config are replaced with real paths.
// The app writes Documents/logs/runner.log (stderr of every runner) and Documents/logs/status.json:
//   {"state": "starting|running|exited|failed", "runners": [...], "exit_code": N, "error": "...",
//    "footprint_mib": N, "footprint_peak_mib": N, "pid": N, "job_id": "...", "beat": N, "background": bool}
// The app rewrites the status every second with a new "beat": a status that stops changing while the app is on screen
// ("background" false) means iOS stopped the app.
// Launch arguments override the job file: `--job PATH` reads another job file.
#import <Foundation/Foundation.h>
#import <UIKit/UIKit.h>

#include <dlfcn.h>
#include <mach/mach.h>
#include <os/proc.h>
#include <pthread.h>
#include <unistd.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

using json = nlohmann::json;

namespace {

std::string docs;
std::string bundle;
std::mutex status_mutex;
json status = {{"state", "starting"}};
std::atomic<int> running{0};
std::atomic<double> peak_mib{0};
long beats = 0;  // status writes, guarded by status_mutex

std::string slurp(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  std::stringstream text;
  text << file.rdbuf();
  return text.str();
}

// "@MM_DOCS@" is the app's Documents directory (weights, jobs, logs) and "@MM_APP@" the app bundle (lanes.json, data).
std::string substitute(std::string text) {
  for (const auto& [token, value] : {std::pair<std::string, std::string>{"@MM_DOCS@", docs}, {"@MM_APP@", bundle}})
    for (auto at = text.find(token); at != std::string::npos; at = text.find(token, at + value.size()))
      text.replace(at, token.size(), value);
  return text;
}

void footprint(double* now, double* peak) {
  task_vm_info_data_t info;
  mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
  *now = *peak = -1;
  if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS) {
    *now = info.phys_footprint / 1048576.0;
    *peak = info.ledger_phys_footprint_peak / 1048576.0;
  }
}

void write_status() {
  std::lock_guard lock(status_mutex);
  double now, peak;
  footprint(&now, &peak);
  if (peak > peak_mib) peak_mib = peak;
  status["footprint_mib"] = now;
  status["footprint_peak_mib"] = peak_mib.load();
  // The memory iOS lets this app reach before it is killed: footprint + what is still available. About 3.4 GB on a
  // 12 GB iPhone by default; the increased-memory-limit entitlement raises it.
  if (now >= 0) status["memory_limit_mib"] = now + os_proc_available_memory() / 1048576.0;
  status["pid"] = getpid();
  status["beat"] = ++beats;
  const auto path = docs + "/logs/status.json";
  {
    std::ofstream file(path + ".tmp");
    file << status.dump() << '\n';
  }
  std::rename((path + ".tmp").c_str(), path.c_str());
}

void set_status(const char* key, json value) {
  {
    std::lock_guard lock(status_mutex);
    status[key] = std::move(value);
  }
  write_status();
}

void fail(const std::string& message) {
  std::fprintf(stderr, "{\"level\":\"error\",\"event\":\"runner_app\",\"error\":%s}\n", json(message).dump().c_str());
  std::fflush(stderr);
  {
    std::lock_guard lock(status_mutex);
    status["state"] = "failed";
    status["error"] = message;
    status["exit_code"] = 2;
  }
  write_status();
}

using RunnerMain = int (*)(int, char**);

// Opens Frameworks/<runner>.framework/<runner> with RTLD_LOCAL. The framework exports only mm_runner_main, so its
// engine and ggml symbols never bind to another runner's copy.
RunnerMain open_runner(const std::string& runner) {
  if (runner.empty() || runner.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789-_") != std::string::npos)
    throw std::runtime_error("invalid runner name '" + runner + "'");
  const auto path = bundle + "/Frameworks/" + runner + ".framework/" + runner;
  void* handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!handle) {
    const char* error = dlerror();
    throw std::runtime_error("cannot open runner " + runner + ": " + (error ? error : "unknown error"));
  }
  auto entry = reinterpret_cast<RunnerMain>(dlsym(handle, "mm_runner_main"));
  if (!entry) throw std::runtime_error("runner " + runner + " has no mm_runner_main");
  return entry;
}

// The server's --config file names weights with @MM_DOCS@; it is rewritten beside the original with real paths.
std::vector<std::string> resolve_args(const json& args) {
  std::vector<std::string> result;
  bool config = false;
  for (const auto& item : args) {
    auto arg = substitute(item.get<std::string>());
    if (config) {
      const auto resolved = arg + ".resolved.json";
      std::ofstream file(resolved);
      file << substitute(slurp(arg));
      if (!file) throw std::runtime_error("cannot write " + resolved);
      arg = resolved;
    }
    config = arg == "--config";
    result.push_back(std::move(arg));
  }
  return result;
}

struct RunnerThread {
  RunnerMain entry;
  std::string name;
  std::vector<std::string> args;
};

void* run_runner(void* opaque) {
  std::unique_ptr<RunnerThread> runner(static_cast<RunnerThread*>(opaque));
  std::vector<char*> argv;
  for (auto& arg : runner->args) argv.push_back(arg.data());
  argv.push_back(nullptr);
  const int code = runner->entry(static_cast<int>(runner->args.size()), argv.data());
  std::fprintf(stderr, "{\"event\":\"runner_exit\",\"runner\":%s,\"exit_code\":%d}\n", json(runner->name).dump().c_str(),
               code);
  std::fflush(stderr);
  {
    std::lock_guard lock(status_mutex);
    if (!status.contains("exit_code") || status["exit_code"] == 0) status["exit_code"] = code;
  }
  if (--running == 0) {
    set_status("state", "exited");
    std::exit(code);
  }
  return nullptr;
}

void run_job(json job) {
  std::vector<std::unique_ptr<RunnerThread>> threads;
  std::vector<std::string> names;
  const auto runners = job.value("runners", json::array());
  if (runners.empty()) return fail("job has no runners");
  for (const auto& item : runners) {
    auto runner = std::make_unique<RunnerThread>();
    runner->name = item.value("runner", "");
    // Keep the object alive for the loop: in C++20 .items() only references the temporary value() returns.
    const auto env = item.value("env", json::object());
    for (const auto& [key, value] : env.items())
      setenv(key.c_str(), substitute(value.get<std::string>()).c_str(), 1);
    try {
      runner->entry = open_runner(runner->name);
      runner->args = resolve_args(item.value("args", json::array()));
    } catch (const std::exception& error) {
      return fail(error.what());
    }
    runner->args.insert(runner->args.begin(), runner->name);
    names.push_back(runner->name);
    threads.push_back(std::move(runner));
  }
  set_status("runners", names);
  set_status("state", "running");
  running = static_cast<int>(threads.size());
  for (auto& runner : threads) {
    // Engines expect a main-thread-sized stack; secondary threads default to 512 KiB on iOS.
    pthread_attr_t attributes;
    pthread_attr_init(&attributes);
    pthread_attr_setstacksize(&attributes, 64 << 20);
    pthread_attr_setdetachstate(&attributes, PTHREAD_CREATE_DETACHED);
    pthread_t thread;
    auto* raw = runner.release();
    if (pthread_create(&thread, &attributes, run_runner, raw) != 0) {
      delete raw;
      return fail("cannot start runner thread");
    }
  }
}

// `multimodal rm --device iphone` on macOS (devicectl cannot delete) leaves the names in Documents/job/remove.json.
void remove_pending() {
  const auto list = docs + "/job/remove.json";
  if (access(list.c_str(), R_OK) != 0) return;
  try {
    for (const auto& name : json::parse(slurp(list))) {
      const auto file = name.get<std::string>();
      if (file.find("..") == std::string::npos) std::remove((docs + "/models/" + file).c_str());
    }
  } catch (const std::exception&) {
  }
  std::remove(list.c_str());
}

void* start(void*) {
  @autoreleasepool {
    remove_pending();
    const auto job_path = [] {
      const auto args = [[NSProcessInfo processInfo] arguments];
      for (NSUInteger i = 1; i + 1 < args.count; ++i)
        if ([args[i] isEqualToString:@"--job"]) return substitute(args[i + 1].UTF8String);
      return docs + "/job/job.json";
    }();
    json job;
    try {
      job = json::parse(slurp(job_path));
    } catch (const std::exception& error) {
      fail("cannot read job " + job_path + ": " + error.what());
      return nullptr;
    }
    set_status("job_id", job.value("job_id", ""));
    run_job(std::move(job));
  }
  return nullptr;
}

}  // namespace

@interface MMRunnerDelegate : UIResponder <UIApplicationDelegate>
@property(strong, nonatomic) UIWindow* window;
@property(strong, nonatomic) UILabel* label;
@end

@implementation MMRunnerDelegate
- (BOOL)application:(UIApplication*)application didFinishLaunchingWithOptions:(NSDictionary*)options {
  // A job may take minutes; the phone must not lock (that suspends the app and its server).
  application.idleTimerDisabled = YES;
  self.window = [[UIWindow alloc] initWithFrame:[[UIScreen mainScreen] bounds]];
  UIViewController* controller = [[UIViewController alloc] init];
  controller.view.backgroundColor = [UIColor systemBackgroundColor];
  self.label = [[UILabel alloc] initWithFrame:CGRectInset(controller.view.bounds, 24, 80)];
  self.label.numberOfLines = 0;
  self.label.font = [UIFont monospacedSystemFontOfSize:13 weight:UIFontWeightRegular];
  self.label.autoresizingMask = UIViewAutoresizingFlexibleWidth | UIViewAutoresizingFlexibleHeight;
  self.label.text = @"Multimodal runner\nstarting";
  [controller.view addSubview:self.label];
  self.window.rootViewController = controller;
  [self.window makeKeyAndVisible];
  // A suspended app stops writing its status: say so first, so the CLI keeps waiting instead of reporting a stop.
  NSNotificationCenter* center = [NSNotificationCenter defaultCenter];
  [center addObserverForName:UIApplicationDidEnterBackgroundNotification object:nil queue:nil
                  usingBlock:^(NSNotification*) { set_status("background", true); }];
  [center addObserverForName:UIApplicationWillEnterForegroundNotification object:nil queue:nil
                  usingBlock:^(NSNotification*) { set_status("background", false); }];
  [NSTimer scheduledTimerWithTimeInterval:1.0 repeats:YES block:^(NSTimer*) {
    write_status();
    json copy;
    {
      std::lock_guard lock(status_mutex);
      copy = status;
    }
    std::string text = "Multimodal runner\n\nKeep this app open while the computer uses it.\n\n";
    text += "state: " + copy.value("state", std::string("?")) + "\n";
    if (copy.contains("runners")) text += "runners: " + copy["runners"].dump() + "\n";
    if (copy.contains("footprint_mib"))
      text += "memory: " + std::to_string(static_cast<int>(copy["footprint_mib"].get<double>())) + " MiB\n";
    if (copy.contains("error")) text += "error: " + copy["error"].get<std::string>() + "\n";
    self.label.text = [NSString stringWithUTF8String:text.c_str()];
  }];
  return YES;
}
@end

int main(int argc, char** argv) {
  @autoreleasepool {
    docs = [NSSearchPathForDirectoriesInDomains(NSDocumentDirectory, NSUserDomainMask, YES) firstObject].UTF8String;
    bundle = [[NSBundle mainBundle] bundlePath].UTF8String;
    [[NSFileManager defaultManager] createDirectoryAtPath:[NSString stringWithUTF8String:(docs + "/logs").c_str()]
                              withIntermediateDirectories:YES attributes:nil error:nil];
    // Every runner logs JSON lines to stderr, as on desktop; the CLI reads this file when a run fails.
    std::freopen((docs + "/logs/runner.log").c_str(), "w", stderr);
    std::setvbuf(stderr, nullptr, _IOLBF, 0);
    setenv("TMPDIR", (docs + "/tmp").c_str(), 1);
    [[NSFileManager defaultManager] createDirectoryAtPath:[NSString stringWithUTF8String:(docs + "/tmp").c_str()]
                              withIntermediateDirectories:YES attributes:nil error:nil];
    // eSpeak NG data for Kokoro and other phonemizing runners ships inside the app.
    const auto espeak = bundle + "/espeak-ng-data";
    if (access(espeak.c_str(), R_OK) == 0) setenv("AUDIOCPP_ESPEAK_DATA", espeak.c_str(), 0);
    const auto espeak_library = bundle + "/Frameworks/libespeak-ng.dylib";
    if (access(espeak_library.c_str(), R_OK) == 0) setenv("AUDIOCPP_ESPEAK_LIBRARY", espeak_library.c_str(), 0);
    write_status();
    pthread_attr_t attributes;
    pthread_attr_init(&attributes);
    pthread_attr_setstacksize(&attributes, 64 << 20);
    pthread_t thread;
    pthread_create(&thread, &attributes, start, nullptr);
    return UIApplicationMain(argc, argv, nil, NSStringFromClass([MMRunnerDelegate class]));
  }
}
