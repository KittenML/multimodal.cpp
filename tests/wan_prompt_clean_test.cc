// The Wan prompt cleaning (tools/edge_wan_prompt_clean.hpp), which our tokenizer and our stable-diffusion.cpp patch
// share, against the publisher's (wan/modules/tokenizers.py: ftfy.fix_text, html.unescape twice, one space for a run of
// white space, ends trimmed).
#include "edge_wan_prompt_clean.hpp"

#include <cstdio>

int main() {
    const struct { const char *in, *want; } cases[] = {
        {"A cat walks on the grass, realistic style.", "A cat walks on the grass, realistic style."},
        {"  two\r\n\nlines\tand   spaces  ", "two lines and spaces"},
        {"no\xC2\xA0" "break\xE3\x80\x80" "ideographic", "no break ideographic"},
        {"\xE2\x80\x9Cquoted\xE2\x80\x9D \xE2\x80\x98text\xE2\x80\x99", "\"quoted\" 'text'"},
        {"\xEF\xBC\xA1\xEF\xBC\x8C\xEF\xBC\x91", "A,1"},       // full-width A, comma and digit
        {"\xEF\xAC\x81lm \xEF\xAC\x82ow", "film flow"},          // ligatures
        {"a\x01" "b\x0B" "c\x7F", "abc"},                        // control characters and the vertical tab
        {"\xEF\xBB\xBF" "start", "start"},                       // byte order mark
        {"salt &amp; pepper &#39;hot&#x27; &lt;3", "salt & pepper 'hot' <3"},
        {"&amp;amp;", "&"},                                      // nested
        {"Tom & Jerry; A&B", "Tom & Jerry; A&B"},                // not entities
        {"\xE4\xB8\xAD\xE6\x96\x87 \xF0\x9F\x90\xB1", "\xE4\xB8\xAD\xE6\x96\x87 \xF0\x9F\x90\xB1"},
        {"bad \xFF byte\xC3", "bad \xFF byte\xC3"},              // not UTF-8: copied through
        {" \n\t ", ""},
        {"", ""},
    };
    int failed = 0;
    for (const auto& c : cases) {
        const auto got = wan_prompt::clean(c.in);
        if (got != c.want && ++failed) std::printf("FAIL: \"%s\" became \"%s\", want \"%s\"\n", c.in, got.c_str(), c.want);
    }
    return failed != 0;
}
