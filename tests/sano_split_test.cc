// Sano's sentence splitter must not leave a chunk with nothing to say (issue #447).
#include "../models/sano/src/frontend.h"  // no -I: that folder has its own sched.h

#include <algorithm>
#include <cstdio>
#include <string>

int main() {
    const std::string s = "The quick brown fox jumps over the lazy dog, and then it sleeps under a big tree.";
    int bad = 0;
    auto expect = [&](const std::string & text, size_t n) {
        const auto chunks = sano::Frontend::split_text(text, 280);
        std::string joined;
        for (const auto & c : chunks) joined += c;
        auto solid = [](std::string t) {  // blank runs may be dropped
            t.erase(std::remove_if(t.begin(), t.end(), [](char c) { return c == ' ' || c == '\n'; }), t.end());
            return t;
        };
        if (chunks.size() == n && solid(joined) == solid(text)) return;
        std::printf("FAIL: %zu chunks, wanted %zu: '%s'\n", chunks.size(), n, text.c_str());
        ++bad;
    };
    expect(s, 1);
    for (const char * tail : {" ", "\n\n", "]", "\xE2\x80\x9D", " \xE2\x80\x94", " .."}) expect(s + tail, 1);
    expect(s + std::string(300, ' '), 1);
    expect(s + std::string(300, '\n') + s, 2);
    expect(s + " \xF0\x9F\x8E\x89", 2);
    expect("Chapter one " + std::string(200, '.') + " five", 4);  // dot leaders stay apart, as before
    for (const auto & c : sano::Frontend::split_text("Chapter one " + std::string(200, '.') + " five", 64))
        if (c.size() > 64) ++bad, std::printf("FAIL: dots piled into %zu bytes at a 64 budget\n", c.size());
    expect(std::string(300, ' ') + s, 1);
    expect(s + " Ok.", 2);
    expect(s + " 42", 2);
    expect("...", 1);
    return bad != 0;
}
