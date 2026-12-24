// Sano's sentence splitter must not leave a chunk with nothing to say (issue #447).
#include "../models/sano/src/frontend.h"  // no -I: that folder has its own sched.h

#include <cstdio>
#include <string>

int main() {
    const std::string s = "The quick brown fox jumps over the lazy dog, and then it sleeps under a big tree.";
    int bad = 0;
    auto expect = [&](const std::string & text, size_t n) {
        const auto chunks = sano::Frontend::split_text(text, 280);
        std::string joined;
        for (const auto & c : chunks) joined += c;
        if (chunks.size() == n && joined == text) return;
        std::printf("FAIL: %zu chunks, wanted %zu: '%s'\n", chunks.size(), n, text.c_str());
        ++bad;
    };
    expect(s, 1);
    for (const char * tail : {" ", "\n\n", "]", "\xE2\x80\x9D", " \xE2\x80\x94", " .."}) expect(s + tail, 1);
    expect(s + " Ok.", 2);
    expect(s + " 42", 2);
    expect("...", 1);
    return bad != 0;
}
