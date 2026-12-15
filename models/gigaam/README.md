# GigaAM-v3 E2E RNN-T development checkpoint

Status is partial. The conversion tool is available for engine development. A
native transcription runner and installed CLI and HTTP routes are pending.

The [publisher's E2E RNN-T snapshot](https://huggingface.co/ai-sage/GigaAM-v3/tree/7655ad717f8122257385bb4b2f373db3697e8680)
has the same weight, tokenizer, config and runtime blobs as main at
`ec1dc1f01d0d627ab2c0d3acc1e235702300d95e`. This is the Russian speech
checkpoint with punctuation and text normalization. The card also tags English.
English quality needs a checkpoint-specific run. The SSL and other decoder
revisions require their own ports and validation.

## Conversion

Download `pytorch_model.bin`, `config.json` and `tokenizer.model` from the
snapshot above. Use Python 3.11 or later.

```sh
python3 models/gigaam/tools/convert.py SNAPSHOT gigaam-v3-e2e-rnnt-orig.gguf
GIGAAM_ASSETS=SNAPSHOT python3 -m unittest -v tests.test_gigaam_conversion
```

The converter checks all three source digests and keeps their provenance in the
GGUF. It preserves 548 F16 and 13 F32 tensors, including the F32 frontend and
RNN-T head. The binary SentencePiece model and publisher config are embedded.
The checkpoint occupies about 428 MiB on disk before and after conversion.
Runtime memory is pending measurement. The publisher card declares MIT.
Keep the publisher attribution with any distribution and resolve the artifact
review before publication.

## Runtime scope

The closest in-tree runner is the shared-ggml IndicConformer implementation.
Its Conformer residual blocks, graph execution and RNN-T state handling are
starting points. GigaAM requires a 64-bin HTK log-mel frontend with 320-sample
windows and 160-sample hops, two stride-2 Conv1D subsampling layers, rotary
attention over 16 heads of width 48, and layer-normalized convolution.
The encoder has 16 blocks of width 768. The predictor is a single 320-unit
LSTM. The 1,025-class joiner has 1,024 SentencePiece IDs and a final blank ID.

| Feature | Publisher snapshot | [audio.cpp peer](https://github.com/0xShug0/audio.cpp/blob/b913f2e4cfc731eb97712af5545d80f3dbd68cad/docs/models/gigaam_asr.md) | Native acceptance check |
| --- | --- | --- | --- |
| Buffered transcription with punctuation and normalization | `transcribe`, up to 25 seconds | CLI `--text-out` and HTTP transcription | Replay a fixed Russian WAV through CLI and HTTP, compare the complete transcript, then repeat requests to check decoder reset. |
| Longform with segment boundaries | `transcribe_longform`, Pyannote segmentation | `--segments-out` and HTTP details, auto or quiet-energy, fixed, VAD and whole-input modes | Replay a labeled long WAV with silence through each mode, checking boundaries, order, and transcript against the corresponding baseline. |
| Word timestamps | Segment boundaries only | `--words-out`, HTTP details with `return_timestamps` | Compare words and ordered start and end times through both interfaces. |
| Encoder representations | `embed_audio` and tensor-level `forward` | — | Compare output shape, valid-frame length and reference activations on a fixed WAV. |
| Weight precision override | PyTorch dtype conversion | `weight_type` session option | Verify resolved precision, then record transcript and timing at each implemented precision. |

The pinned checkpoint has no language selector, translation, speaker labels or
live ASR stream in either of these baselines. ONNX export is a publisher
preparation interface. The offline transcription and feature checks above are
pending on every backend. See [transcription benchmarks](../../docs/benchmarks.md#transcription-speech-to-text).
