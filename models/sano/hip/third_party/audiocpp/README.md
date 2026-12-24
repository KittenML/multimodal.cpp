# Vendored audio.cpp text front end (Apache-2.0)

Source: audio.cpp @ 44ec8089ca2298a08283939bb1900bac954c0327 (the Phase-1 bar's pin),
with a local eSpeak voice-selection cache to avoid repeated allocations,
and one change in `split_text`: a tail with no letter or digit joins the chunk before it. `UPSTREAM.sha256` records the original snapshot hashes.

| file here | upstream path |
|---|---|
| include/engine/community_models/sanotts/frontend.h | same |
| include/engine/framework/text/espeak_phonemizer.h | same |
| include/engine/framework/io/dynamic_library.h | same |
| src/frontend.cpp | src/community_models/sanotts/frontend.cpp |
| src/espeak_phonemizer.cpp | src/framework/text/espeak_phonemizer.cpp |

`include/engine/framework/text/espeak_data.h` is a Multimodal.cpp shim (packed data archives unsupported).
eSpeak-ng itself (GPL-3.0) is loaded at run time with dlopen; this directory ships only in the GPL
Sano build (plan D7).
