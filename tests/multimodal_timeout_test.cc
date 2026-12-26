#include "../tools/multimodal/request_timeout.h"
#include "mm_test.h"

using mm::parse_request_timeout;
using mm::reply_wait;
using std::chrono::seconds;

TEST(reads_whole_seconds_up_to_a_week) {
  CHECK(parse_request_timeout("1") == seconds(1));
  CHECK(parse_request_timeout("600") == seconds(600));
  CHECK(parse_request_timeout("604800") == seconds(604800));
  for (const auto* bad : {"", "0", "-5", "1e3", "3.5", " 60", "60 ", "4h", "604801", "99999999999"})
    CHECK(!parse_request_timeout(bad));
}

TEST(waits_longer_than_the_runner) {
  CHECK(reply_wait(seconds(14400), false, 1) == seconds(14420));
  CHECK(reply_wait(seconds(14400), false, 3) == seconds(43220));
  CHECK(reply_wait(seconds(60), false, 1) == seconds(80));
  CHECK(reply_wait(seconds(60), true, 1) == seconds(14420));
  CHECK(reply_wait(seconds(36000), true, 1) == seconds(36020));
}

TEST_MAIN
