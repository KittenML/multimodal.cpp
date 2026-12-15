# Cohere Transcribe 2.0 and Nano

Experimental developer support covers BF16 conversion and CPU decoder embedding
lookup. Transcription requires an encoder, audio frontend, and autoregressive
decoder. There is no catalog entry or installed CLI or HTTP route for this model.

| Asset | Pinned source |
|---|---|
| Full checkpoint, processor, generation settings, tokenizers and reference samples | [CohereLabs full](https://huggingface.co/CohereLabs/cohere-transcribe-2.0/tree/e7a14c47621a0b2f905fe22e42f601ac0e218201) |
| Nano checkpoint and equivalent assets | [CohereLabs Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano/tree/d99838e261282b5198596c33d7a106ca66230ff0) |
| Publisher runtime | [Transformers 5.27.0](https://github.com/huggingface/transformers/tree/dbe0f7546e32e2dc3fdc19123b303289908d2e90) |
| Peer runtime for both checkpoints | [audio.cpp v0.9.8-mr3-acemusic](https://github.com/0xShug0/audio.cpp/blob/d6b1e19fcf02f825031b11e610f482010e424bb9/docs/models/cohere_asr2.md) |

Both publisher cards list Apache-2.0. The converter reads the publisher BF16
`model.safetensors` and the hashed JSON sidecars. It preserves the BF16
weights and both tokenizers, omits training-only batch norm counters, and uses
the BF16 checkpoint independently of the optional FP8 scales. The full model
uses 48 encoder and 8 decoder layers. Nano uses 24 encoder and 4 decoder layers.
Both use a 16,384 by 1,024 tied decoder embedding and 128 mel bins at 16 kHz.
The existing IndicConformer runner has a CTC/RNNT decoder. Cohere needs its own
RoPE encoder attention, autoregressive cross-attention decoder, and alignment heads.
The [cstr Nano exports](https://huggingface.co/cstr/cohere-transcribe-2.0-nano-GGUF/tree/e6ea048e799a67d0d41085ccb48d72f34a6aaecb)
derive from the Nano family and use the CrispASR layout.

## Inference features awaiting native verification

| Feature | Publisher | audio.cpp | Public check for native support |
|---|---|---|---|
| Buffered transcription, language selection or detection, clean or verbatim, greedy or beam search | Path, URL, mono 16 kHz samples or list. 14 languages. Greedy, sampled or beam decoding via generate. | ASR CLI and server. Language, transcript mode, beam count, token limit, length penalty. | CLI and multipart transcription for each mode, including implicit auto language, sampling, beams, decode limits, and input format coverage. Compare against pinned publisher samples. |
| Long audio and segmentation | Quiet-point splits and chunk reassembly up to 35-second windows. | Quiet-energy, fixed, VAD and unsplit modes, with duration override. | Run a long sample, a long sample with silence, and oversized unsplit audio. Check transcript coverage and source-relative times. |
| Word timestamps and supplied-text alignment | 10 ms boundary refinement, 80 ms CTC-only mode, unaligned words. Timed generation uses a single greedy or sampled sequence. | 10 ms word times including beam search, offline alignment, and partial alignment diagnostics. | Request words through transcription and forced alignment. Check CTC-only times, Japanese and Chinese token timing, and truncated or mismatched text. |
| Per-recording batching | Input list with per-recording language and transcript mode. | Native batch sessions and multipart batch SSE, with offline alignment batching. | Compare mixed inputs against individual runs, including response indices, request isolation, and per-recording settings. |
| Chunked streaming and provisional results | Publisher quickstart is buffered. | Uploaded and live audio, committed chunks, optional provisional snapshots. | Check first usable output, source-relative timestamps, the final partial window, cancellation, reset, and the next request. |

## Development checks

With the shared ggml SDK at revision
`4b326040f9303c302abf1ab9703261be2286b167`, run the following from the source
checkout. Set `assets` to a local copy of the pinned publisher files, including
`tests/samples.json`. The opt-in probe requires a native CPU build, Python 3.11 or later,
and the nlohmann_json 3.10 or later CMake package. Use a fresh build directory
and output filenames that do not already exist. Set `nano_assets` to the
separate pinned Nano snapshot.

```sh
python3 tools/convert_cohere_transcribe_gguf.py "$assets" cohere-transcribe-2.0-bf16.gguf
python3 tests/test_cohere_gguf.py "$assets" cohere-transcribe-2.0-bf16.gguf
cmake -S . -B build/cohere -DCMAKE_BUILD_TYPE=Release -DMM_BUILD_TESTS=ON \
  -DMM_BUILD_COHERE_EMBEDDING_PROBE=ON -DMM_BUILD_CLI=OFF -DMM_MODELS=stub -DCMAKE_PREFIX_PATH="$ggml_sdk"
cmake --build build/cohere --parallel 2 --target mm_cohere_embedding_probe
ctest --test-dir build/cohere -R 'mm_(cohere_embedding|safetensors_to_gguf_cli)' --output-on-failure
python3 tests/test_cohere_embedding.py build/cohere/bin/mm_cohere_embedding_probe \
  --gguf cohere-transcribe-2.0-bf16.gguf --assets "$assets"

python3 tools/convert_cohere_transcribe_gguf.py "$nano_assets" cohere-transcribe-2.0-nano-bf16.gguf --variant nano
python3 tests/test_cohere_gguf.py "$nano_assets" cohere-transcribe-2.0-nano-bf16.gguf --variant nano
python3 tests/test_cohere_embedding.py build/cohere/bin/mm_cohere_embedding_probe \
  --gguf cohere-transcribe-2.0-nano-bf16.gguf --assets "$nano_assets"
```
