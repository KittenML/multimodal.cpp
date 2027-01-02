# Tiny-voca

[Tiny-voca](https://huggingface.co/n4ze3m/tiny-voca/tree/5fe06641d0afecb3c04bc9faca2cf64d9b2b1600) turns English text into 24 kHz mono speech. The F32 CPU runner has two preset voices, F2 and M2.

```sh
multimodal pull tiny-voca
multimodal run tiny-voca 'The train leaves at eight.' --voice F2 --seed 7 -o speech.wav
```

Start [`multimodal serve`](../server.md), then request speech over HTTP.

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"tiny-voca","input":"The train leaves at eight.","voice":"F2","seed":7,"response_format":"wav"}' \
  -o speech.wav
```

Desktop CPU packages cover Linux x86-64, Linux ARM64, and Windows x86-64. Apple silicon, GPU, and mobile coverage are pending.

[Weights and bundled data licences](https://huggingface.co/KittenML/multimodal.cpp-ggufs/tree/1e5ff8213785db5d8a35982f9d7992e10668f9de/Tiny-Voca-GGUF)
