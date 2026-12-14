# Kyutai CPU backend

This backend runs Kyutai TTS 1.6B and the Mimi codec on x86-64 with AVX2 and FMA. The language model memory-maps BF16 weights and widens them to FP32 in registers. Request-local sampling uses a seeded generator.

Build with `MM_MODELS="stub;kyutai"` and `MM_GPU=OFF`. [export_pack.py](tools/export_pack.py) builds the CPU pack, including Mimi codebooks and precomputed cross-attention key/value tensors for the selected voices.

### Experimental auxiliary GGUF

Build with `-DMM_KYUTAI_AUX_GGUF=ON` and the shared ggml package on CMake's
search path. Convert the original auxiliary component with
`python3 tools/safetensors_to_gguf.py kyutai_aux.gguf kyutai_aux.safetensors --kyutai-aux`
from the repository root. Add the GGUF to a separate local copy of the pack and
set `files.aux` in that copy's manifest to `kyutai_aux.gguf`.

For CLI or HTTP testing, put the local copy in a sibling directory named
`kyutai-local` beside the downloaded pack. Use `MULTIMODAL_CATALOG_DIR` with a
copy of the Kyutai catalog entry and set its `precisions.bf16.server_config.pack`
to `$dir:kyutai-local/kyutai_pack.json`. The CLI verifies the downloaded pack
against its pinned checksum. Remove the catalog override to return to the
shipped safetensors pack.

This experimental path remains partial and is limited to the Kyutai CPU
auxiliary component.
