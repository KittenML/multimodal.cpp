# Vendored audio.cpp Kokoro text front end (Apache-2.0)

Source: audio.cpp @ b913f2e4cfc731eb97712af5545d80f3dbd68cad, the SDK pin used for the `kokoro-ggml` route and the
audio.cpp baseline, so every engine phonemizes alike. `UPSTREAM.sha256` records
the hashes of the original files. One pattern in `g2p_multilingual.cpp` differs: eSpeak writes its language marks with
ties, `(^e^n-^u^s)`, so the pattern that takes them out has a `^` too. A full stop or comma inside a number or a name
("2.5", "1,000,000", "example.com") does not cut the text there, so eSpeak reads it whole
(`models/ggml_tts/sdk-kokoro-numbers.patch` does the same for the audio.cpp route). The errors for Japanese without its
dictionary or without MeCab say what to do. Joining Japanese words stops at the longest word of the dictionary and
gives the same words.

| file here | upstream path |
|---|---|
| include/engine/framework/text/espeak_phonemizer.h | same |
| include/engine/framework/io/dynamic_library.h | same |
| include/engine/models/kokoro_tts/g2p_multilingual.h | same |
| src/espeak_phonemizer.cpp | src/framework/text/espeak_phonemizer.cpp |
| src/g2p_multilingual.cpp | src/models/kokoro_tts/g2p_multilingual.cpp |

`include/engine/framework/text/espeak_data.h` and `include/engine/framework/io/json.h` are Multimodal.cpp shims
(no packed eSpeak data; JSON through the repository's json_lite). eSpeak-ng (GPL-3.0) and MeCab are loaded with
dlopen at run time, only by the separate `kokoro-g2p` helper process; nothing GPL is linked into the server.
