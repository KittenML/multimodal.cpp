# Parakeet Unified EN 0.6B

Experimental conversion only. Native inference, CLI and HTTP support are pending.

The [NVIDIA checkpoint](https://huggingface.co/nvidia/parakeet-unified-en-0.6b/tree/fe53cd885760c96b6a5f51a0bfd362cb4584a98b) had 21,534 downloads in the Hugging Face 30-day count on December 15, 2026. The 2,474,055,680-byte NeMo archive is governed by the [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/). The conversion is staged for engineering use pending distribution review.

```sh
python3 models/parakeet_unified/tools/convert_nemo_gguf.py parakeet-unified-en-0.6b.nemo parakeet-unified-en-0.6b-f32.gguf
python3 models/parakeet_unified/tools/test_convert_nemo_gguf.py --checkpoint parakeet-unified-en-0.6b.nemo
```

Converter v1 keeps the names, dimensions and bytes from `model_weights.ckpt`. Floating-point weights are F32. Batch norm counters are I64. Metadata retains `model_config.yaml`, the SentencePiece model and the ordered pieces from `*_tokenizer.vocab`. The archive's separate `*_vocab.txt` uses a different representation and is unnecessary for decoding. The archive and GGUF digests are recorded in the conversion handoff.

The checkpoint uses 16 kHz audio, 128 mel bins, 8× noncausal subsampling, and 24 FastConformer layers of width 1024 with 8 attention heads. The RNN-T predictor has two 640-wide LSTM layers. Its embedding and joint output have 1,025 rows for 1,024 pieces plus blank. The existing Parakeet catalog entry and audio.cpp's Parakeet runner at `d6b1e19fcf02f825031b11e610f482010e424bb9` target TDT with separate duration outputs. The shared ggml IndicConformer encoder and RNN-T path are the closest reuse candidates.

| Inference feature | Publisher evidence | Native verification |
|---|---|---|
| Offline English transcription with punctuation and capitalization | NeMo `transcribe`. Checkpoint default is batched greedy with at most ten symbols per frame. The config has beam settings. | Pending short offline CLI and HTTP golden transcript, followed by silence, noise and long audio checks. |
| Batched audio, timestamps, hypothesis continuation and decoding controls | NeMo RNN-T transcription API and decoding configuration. | Pending public-interface tests for each supported mode. |
| Stateful buffered streaming with recomputed left context | NeMo buffered RNN-T script. The card documents a 5.6 s left context and chunk plus right context of 160–2,080 ms in 80 ms increments. This needs the right-context attention mask and dynamic chunk convolution. | Pending incremental output, timestamps, completion, cancellation and reset tests across context settings. |
| Pipeline text normalization and translation | NeMo buffered RNN-T pipeline integrations use separate stages. | Pending source and asset verification for the pipeline stages. |

The archive declares NeMo `2.7.0rc0`. The inspected `v2.7.0` encoder source lacks the checkpoint's `chunked_limited_with_rc` attention mode. The publisher-linked main source contains it. The exact compatible NeMo commit and a reference transcript remain pending. A same-checkpoint peer also remains pending.
