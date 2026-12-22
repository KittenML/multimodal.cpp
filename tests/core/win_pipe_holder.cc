// A second module of win_spawn_test: its own copy of vc::win::make_pipe's counter, as the Kokoro plugin has next to the server.
#include <vector>

#include "vc/windows_process.h"

extern "C" __declspec(dllexport) int mm_test_hold_pipes(int count) {
  static std::vector<vc::win::Handle> held;
  int made = 0;
  for (; made < count; ++made) {
    vc::win::Handle parent, child;
    if (!vc::win::make_pipe(true, &parent, &child)) break;
    held.push_back(std::move(parent));
    held.push_back(std::move(child));
  }
  return made;
}
