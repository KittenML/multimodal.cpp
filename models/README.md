# Model plugins

Each model lives in `models/<name>/`, where `<name>` is a C identifier. Sano builds with `MM_GPL=ON`.
A plugin consumes the core interfaces in `core/include/vc/`.

Contract (copy `models/_template/`):

1. `CMakeLists.txt` defines an **OBJECT** library `mm_model_<name>` that links `mm_core_iface` (plus its kernels:
   `mm_kernels_<hw>_<family>` or `mm_kernels_<hw>_<name>`), and calls `mm_target()`.
2. One source defines `MM_DECLARE_PLUGINS(<name>) { static MyPlugin p; registry.add(&p); }` (vc/model.h).
   `ModelPlugin::name()` is the lanes.json key (it may contain dashes, e.g. `whisper-turbo`).
3. `ModelPlugin::load()` reads `LoadContext` (desc, resolved lanes.json entry, options_json, device, sink, memory
   planner) and returns a `ModelInstance`. Copy what you need from `ctx.desc`: it does not outlive the call.
4. Publish events only through `ctx.sink` with the public id from the `RequestHandle`; every request ends with
   exactly one `MM_EVENT_DONE` (cancelled requests too). `cancel()` is idempotent and must stop device work at the
   next step boundary.
5. Test the guarantees advertised by `MM_CAP_SEEDED_DETERMINISM` and `MM_CAP_BATCH_INVARIANT` in
   `mm_model_info.caps`.
6. Use `vc/golden.h` for golden test manifests.
7. Add the model's backend entries to `config/lanes.json` with their precision tier.
8. Enable it with `-DMM_MODELS="stub;<name>"` or add it to a preset.

`models/stub/` supplies the CPU test models `stub-tts` and `stub-asr`.
