# Smart Turn v3.2

[Smart Turn v3.2](https://huggingface.co/pipecat-ai/smart-turn-v3/tree/f766f81d3cfdf7737ac64aad813d91bbfd56bf93) estimates whether a speaker has completed their turn. Give it a WAV when the speaker pauses. It reads the last eight seconds and pads shorter clips with silence.

## Run it

```sh
multimodal pull smart-turn
multimodal run smart-turn speech.wav -o turn.verbose_json
```

The result contains a `probability` and a Boolean `complete` field in `segments[0]`. A probability above 0.5 means complete. To get just the decision as text, write to `turn.txt`.

Start [`multimodal serve`](../server.md) to classify a WAV over HTTP.

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=smart-turn -F file=@speech.wav \
  -F response_format=verbose_json
```

## Platforms

The F32 pack is 32 MB. It runs on Linux x86-64 and ARM64 CPU, Linux x86-64 CUDA and ROCm, Windows x64 CPU, Apple silicon CPU and Metal, Android ARM64 CPU, and iPhone CPU. Use `--device iphone` for a connected iPhone. On Apple silicon, the Metal path computes matrix products on the CPU.

See [benchmarks](../benchmarks/smart-turn.md) for measured latency and RTF.

The [BSD-2-Clause license](https://huggingface.co/KittenML/multimodal.cpp-ggufs/blob/4fbbcb5b665dcda7f8fb90b757c5cb61a9a78de3/Smart-Turn-v3-GGUF/LICENSE) applies to the weights. [Licences](../licences.md)
