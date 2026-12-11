# Sano

Build Sano with `MM_GPL=ON`. Its GPL-3.0 weights use a GGUF pack. The eSpeak-ng frontend is loaded at runtime.

| Backend | Source |
|---|---|
| x86-64 CPU | [cpu/](cpu/) and [src/](src/) |
| NVIDIA CUDA | [cuda/](cuda/) |
| AMD HIP | [hip/](hip/) |
| Android ARM64 | [arm/](arm/) |

The CPU implementation uses AVX2 and FMA on x86-64 and NEON on ARM64. It uses a fixed per-output FMA order and clamps and scales FP32 output by 32767 before converting to PCM16.
