Frozen accuracy set for Cohere Transcribe 2.0 builds: the first 10 FLEURS test utterances of each of the 14 supported languages,
`jfk.wav` and two 3.4-minute recordings (`long-en`, `long-de`). `manifest.json` lists every file with its reference text, source, dataset
revision and SHA-256. The audio is not stored in the repository; `build_set.py` rebuilds it from the pinned `google/fleurs` revision.

    python3 build_set.py OUT_DIR FLEURS_DIR       # writes OUT_DIR/audio/...
    python3 score.py RESULTS.json                 # WER, CER for zh/ja/ko, normalisation described in the file
    python3 run_official.py OUT_DIR/manifest.json official.json     # official Transformers quickstart, BF16
    python3 run_ours.py OUT_DIR BIN_DIR PACK MODEL_NAME cuda ours.json [LANES_JSON]   # one multimodal-server per pack
    python3 report.py OUT_DIR                     # table of every OUT_DIR/baseline/*.json

`run_official.py` needs `transformers[torch,audio]>=5.27.0`. Result files are `{"meta": {...}, "results": {"<file>": {"text": ..., "latency_s": ...}}}`.
