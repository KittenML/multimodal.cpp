# Cohere Transcribe 2.0

Experimental, opt-in Linux x86-64 CPU support for the full checkpoint. The
runner accepts up to 35 seconds of mono audio, resamples 8–48 kHz input to
16 kHz, and returns buffered text. Build with the shared ggml 1.2 SDK and
`'-DMM_MODELS=stub;cohere_asr' -DMM_BUILD_SERVER=ON`. The catalog and release
packages do not expose this model yet. The code includes experimental shared
ggml scheduling for CUDA, ROCm, Metal and Vulkan. Those paths require
backend-specific builds and device verification before they can be offered
as supported lanes.

For an experimental iPhone build, use the existing **Release packages**
workflow with `only_ios=true` and `ios_runners=cohere_asr`. The app embeds
the Cohere runner with the shared ggml CPU and Metal backends. Device
validation needs the full BF16 GGUF and explicit CPU and Metal test
lanes. iPhone transcription and clean installation are unverified.

| Asset | Pinned source |
|---|---|
| BF16 checkpoint, processor, generation settings, tokenizers and WAV fixtures | [CohereLabs full](https://huggingface.co/CohereLabs/cohere-transcribe-2.0/tree/e7a14c47621a0b2f905fe22e42f601ac0e218201) (Apache-2.0) |
| Publisher inference and weight-name mapping | [Transformers 5.27.0](https://github.com/huggingface/transformers/tree/dbe0f7546e32e2dc3fdc19123b303289908d2e90) |
| Independent peer | [audio.cpp v0.9.8-mr3-acemusic](https://github.com/0xShug0/audio.cpp/blob/d6b1e19fcf02f825031b11e610f482010e424bb9/docs/models/cohere_asr2.md) |
| Shared CPU tensor operations | [ggml](https://github.com/ggml-org/ggml/tree/4b326040f9303c302abf1ab9703261be2286b167) |

The converter binds the source checkpoint and seven sidecars to their hashes
and preserves 1,779 BF16 tensors. It omits training-only batch norm
counters. The GGUF SHA-256 is
`b75612cb41f967c1c6a5350a338021abb4f6b5c747165f27fcc8d2ccd5240711`.
The 48-layer encoder and eight-layer decoder run through shared ggml. The
existing CTC/RNNT runners lack this autoregressive cross-attention decoder.
The native frontend uses length-seeded dither with the C++ standard library
RNG. Shared ggml uses FP32 arithmetic for elementwise operations and
attention, and the convolution kernels use FP16 operands.

| Feature | Publisher | Peer | Native status and public check |
|---|---|---|---|
| Offline text | URL, path, 16 kHz arrays | CLI and HTTP | English exact match via the installed CLI. English and Spanish exact matches via multipart HTTP, with a successful Spanish request after a disconnect. |
| Language and transcript mode | 14 languages or auto, verbatim or clean | Same | `--language` or multipart `language`, omitted for auto. Use `transcript_mode` in the control object. Explicit English and Spanish match in verbatim mode. Both match in clean mode with language omitted via HTTP. Other languages await fixture checks. |
| Generation | Greedy, beam search and generation controls | Greedy, beam count, token limit, length penalty | Greedy to EOS, capped at 512 sequence tokens. Other decoding controls are pending. |
| Long audio | Quiet-energy splitting and chunk reassembly | Quiet-energy, fixed, VAD and unsplit modes | One window up to 35 seconds. Chunking and VAD are pending. |
| Word timestamps and supplied-text alignment | 10 ms boundary refinement or 80 ms CTC-only | Word times and forced alignment with partial-alignment diagnostics | Alignment heads, time refinement and supplied-text alignment are pending. |
| Batching | Lists with per-recording settings | Native offline batches and indexed multipart batch SSE | Each request has its own decoder graph. Batched inference and batch response checks are pending. |
| Streaming | Buffered quickstart | Uploaded and live chunks, optional provisional output | Incremental input, partial output and reset checks are pending. |

With a local copy of the publisher snapshot and the installed development
build, reproduce the conversion and run the golden test. The fixture
directory contains `english.wav`, `spanish.wav` and the publisher sample
metadata renamed to `transcripts.json`. The test matches each WAV digest to
its reference transcript.

```sh
python3 tools/convert_cohere_transcribe_gguf.py "$assets" cohere-transcribe-2.0-bf16.gguf
python3 tests/test_cohere_gguf.py "$assets" cohere-transcribe-2.0-bf16.gguf
multimodal-cli --model cohere-transcribe-2.0 --device-kind cpu --lanes "$lanes" \
  --pack cohere-transcribe-2.0-bf16.gguf --audio english.wav --language en
python3 tests/test_cohere_transcription.py "$fixtures" --cli "$(command -v multimodal-cli)" \
  --lanes "$lanes" --pack cohere-transcribe-2.0-bf16.gguf
```

For HTTP, configure `multimodal-server` with a CPU engine and a model named
`cohere-transcribe-2.0`, `backend` set to `multimodal`, and `pack` set to
the GGUF. Use the installed lanes file. Run the same golden test with
`--server http://127.0.0.1:8000`. Use `--auto` and `--mode clean` to
exercise those request controls.
