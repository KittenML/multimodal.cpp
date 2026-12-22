// vc::win::spawn must work while another module of the same process holds pipes (the Kokoro G2P helpers do): the pipe
// names were once pid-counter, and the EXE and the DLL both counted from 0, so the first four encoder spawns failed.
#include <string>

#include "mm_test.h"
#include "vc/windows_process.h"

extern "C" __declspec(dllimport) int mm_test_hold_pipes(int count);

TEST(spawn_while_another_module_holds_pipes) {
  CHECK_EQ(mm_test_hold_pipes(4), 4);
  for (int i = 0; i < 4; ++i) {
    vc::win::Child child;
    std::string error;
    const bool started = vc::win::spawn({"cmd.exe", "/c", "exit"}, &child, &error);
    CHECK(started);
    if (!started) {
      std::printf("  spawn %d: %s\n", i, error.c_str());
      continue;
    }
    CHECK(WaitForSingleObject(child.process.get(), 10000) == WAIT_OBJECT_0);
  }
}

TEST_MAIN
