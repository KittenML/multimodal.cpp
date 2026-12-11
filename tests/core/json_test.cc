#include "registry/json_lite.h"
#include "mm_test.h"

using vc::json::Value;

TEST(parses_and_dumps) {
  Value v;
  std::string err;
  CHECK(vc::json::parse("{\"a\": [1, 2.5, -3e2], \"b\": {\"c\": \"x\\n\\u00e9\\ud83d\\ude00\"}, \"d\": true, \"e\": null}", &v, &err));
  CHECK(v.is_object());
  CHECK(v.get("a") && v.get("a")->arr.size() == 3);
  CHECK(v.get("a")->arr[2].num == -300.0);
  CHECK(v.get("b")->get("c")->str == "x\n\xc3\xa9\xf0\x9f\x98\x80");
  CHECK(vc::json::dump(v) == "{\"a\":[1,2.5,-300],\"b\":{\"c\":\"x\\n\xc3\xa9\xf0\x9f\x98\x80\"},\"d\":true,\"e\":null}");
}

TEST(rejects_bad_input) {
  Value v;
  std::string err;
  CHECK(!vc::json::parse("{\"a\": }", &v, &err));
  CHECK(!err.empty());
  CHECK(!vc::json::parse("[1, 2] x", &v, &err));
  CHECK(!vc::json::parse("\"\\ud800\"", &v, &err));
  CHECK(!vc::json::parse("\"a\x01\"", &v, &err));
  std::string deep(100, '[');
  CHECK(!vc::json::parse(deep, &v, &err));
}

TEST(accessors) {
  Value v;
  std::string err;
  CHECK(vc::json::parse(R"({"n": 4, "s": "x", "b": false})", &v, &err));
  CHECK(v.number_or("n", 0) == 4);
  CHECK(v.number_or("missing", 7) == 7);
  CHECK(v.string_or("s", "") == "x");
  CHECK(v.bool_or("b", true) == false);
  CHECK(vc::json::quote("a\"b\x01") == "\"a\\\"b\\u0001\"");
}

TEST_MAIN
