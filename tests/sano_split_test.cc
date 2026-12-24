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
        const size_t kept = text.find_last_not_of(" \n") + 1;  // trailing blank is dropped
        if (chunks.size() == n && joined.compare(0, kept, text, 0, kept) == 0) return;
        std::printf("FAIL: %zu chunks, wanted %zu: '%s'\n", chunks.size(), n, text.c_str());
        ++bad;
    };
    expect(s, 1);
    for (const char * tail : {" ", "\n\n", "]", "\xE2\x80\x9D", " \xE2\x80\x94", " .."}) expect(s + tail, 1);
    expect(s + std::string(300, ' '), 1);
    expect(std::string(300, ' ') + s, 1);
    expect(s + std::string(300, '\n') + s, 2);
    expect(s + " \xF0\x9F\x8E\x89", 2);
    expect(s + " Ok.", 2);
    expect(s + " 42", 2);
    expect("...", 1);
    return bad != 0;
}
