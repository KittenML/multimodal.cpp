# Contributing to Multimodal.cpp

Install the prerequisites in [Build from source](docs/build.md), then run:

```sh
cmake --preset cpu
cmake --build --preset cpu --parallel 2
ctest --preset cpu
```

Use the preset for the backend you change and run its model feature checks.

- `core/` contains the C API and shared runtime. `models/` contains model plugins and preparation tools, and `kernels/` contains compute kernels.
- `tools/multimodal/` contains the CLI, `server/` contains the HTTP API, and `tests/` contains shared tests.
- Follow the style of the surrounding C++ or Python code. Keep docs concise and preserve the qualifiers on benchmark results.
- See [Contributing](CONTRIBUTING.md) and the [model plugin contract](models/README.md) for model and performance changes.

## Documentation and benchmark rules

Keep public documentation concise. State results with their essential qualifiers. Preserve the meaning of existing claims when shortening them.

Before writing or reviewing a public doc, open the closest pages for the same task or model family. Match their section order, headings, prose, links and example formatting exactly where applicable. Link model weights to the published KittenML GGUF files in the project weights repository. If the pack is pending, link to that repository and state its status. Keep upstream checkpoints, conversion steps and validation details in their respective references.

Update [the benchmark page](docs/benchmarks.md) when adding a benchmarked model or hardware configuration. Keep the README to selected highlights and a link.

## Write new model code in this repo

- Implement new models, and rewrites of existing ones, in this repository's own code on the shared ggml. Do not vendor, copy or fork another engine's model implementation (for example audio.cpp, whisper.cpp, stable-diffusion.cpp, edge-dit.cpp, speech.cpp or qwentts.cpp).
- Use the publisher's reference implementation and paper as the source of truth. You may read other engines to understand them, but write the code here.
- Follow ggml and llama.cpp conventions: use ggml ops and the backend scheduler rather than hand-written per-backend code where an op exists. Add a new op to the shared ggml, with CPU, CUDA, HIP and Metal kernels and a test, instead of working around it in model code. Use GGUF for weights, plus their naming, style and test practices.
- The engines already vendored are being moved onto one shared ggml and, where we lose or tie, rewritten. Do not add new vendored engines or new copies of ggml.

## Model and hardware verification

- Every supported model, including KittenASR, must run inference through a native C++ backend. Python may prepare model artifacts and run reference or verification tools.
- For each benchmarked model and hardware configuration, compare speech with audio.cpp and publisher PyTorch, and image and video with stable-diffusion.cpp and publisher PyTorch. Matched comparisons require independent model execution. Engines may use the same low-level tensor libraries and checkpoint formats. Treat wrappers and forks that reuse model execution code as comparisons that are not like-for-like. The charts and table show matched comparisons as colored ratios. Measured comparisons that are not like-for-like, at the same weight, activation, KV, attention and VAE precision, are shown as gray † cells, labelled "not like-for-like". Don't say in the benchmark tables or notes whose model code an engine reuses; that credit belongs in the README acknowledgements and NOTICE (owner, 11 Dec 2026). A known precision difference is never charted, and its measurements stay in the table notes, unless it is the baseline's own unmodified upstream default. Those pairs are gray † cells with the baseline labelled baseline default precision. Measured quality failures are shown as ×. Models whose model execution comes from a third-party engine, such as Wan2.2 and LTX-2.5 through edge-dit.cpp, are credited in NOTICE and the README acknowledgements, not marked in the charts or benchmarks.md (owner, 11 Dec 2026). The load metric is called "Real-time users": the most users served at once while staying real time. Use an independent replacement for IndicConformer’s audio.cpp slot. Record the reason when a peer cannot run the same checkpoint. On Android and iOS, use the publisher's own mobile export for the publisher slot where available. Additional models outside the benchmark matrix need feature and setup verification.
- Use unmodified upstream baselines. Resolve integration issues through supported versions, configuration, and benchmark adapters.
- Compare buffered with buffered and streaming with streaming. Match hardware, checkpoint, all weight tensors and activation precision, inputs, and the user count and arrival schedule. Use the publisher dtype with offload first. Compare quantized runs when peers load the same quantized weights and use the same activation precision. Quantized pairs are judged against each other at the same quantized weights and activation precision, with closeness to the full-precision reference reported. Match streaming codec chunk durations, sample rate, client startup buffer, and silence handling. Retain the emitted chunk frames and report p95 time to first PCM, time to accumulate a fixed audio duration, first audible playback, completion, and underruns. Show measured runs that differ only in run order, host or placement as gray † cells with their differences stated in the table. Keep runs with a known precision difference in the table notes only, except a baseline's own unmodified default precision. Keep matched losses and quality failures alongside gains.
- Verify every supported model and hardware pair end to end. Replay the exact documented commands from a fresh checkout on the target OS and hardware, through the first valid result. State any unverified setup route. Record quality, single-user latency and real-time factor, first audio or byte where applicable, sustained concurrency at the stated latency target, and peak memory. Keep system and device memory distinct.
- Profile losses against the strongest eligible tuned baseline. Aim for a repeatable 1.5× latency win, accept a clear 1.2× win where realistic, and pursue 2× where profiling shows room. Compare memory within its measured scope and compare load at the same concurrency and arrival rate. Keep losses and quality failures alongside gains for every published row. Extra experiments, such as opt-in builds, pilots and deployment variants, are not published in the user docs (owner, 11 Dec 2026).
- Keep raw results and evidence locally, outside the repository; never commit them or link them from docs.

## Model support requires upstream inference feature parity

For each model and checkpoint, use the publisher’s documentation and reference implementation to identify its user-facing inference features. Check voice cloning, preset voices, voice design, style instructions, streaming, language selection, and timestamps where applicable. For image and video, check the supported reference modes, layout controls, and audio input and output.

A model is fully supported on a backend only when every applicable feature is exposed through the public interface users are expected to use and has passed an end-to-end test on that backend. Preserve how the feature works upstream. Per-request cloning must accept a new reference from the client. Streaming must deliver output while inference is still running.

If a feature is missing or unverified, label support as partial and name the exact gap in the existing model setup docs. Keep the note short. A successful synthesis or transcription request verifies basic inference only.

When changing a model integration, rerun its existing feature checks on the affected backends before merging.

## Always time every variant, whatever its quality

In every experiment (quantisation, precision, activation bit-width, kernel or graph change, approximation, any optimisation), measure the speed of every variant even when its quality fails or is broken. Never skip, defer or drop a timing because quality broke. Record quality and speed side by side, and label a broken-quality row as such, but still time it. If a timing truly cannot run (the build is refused, or it crashes), report it as NOT RUN with the exact error, never "skipped because of quality". Pass this rule verbatim into every subagent and workflow brief.
