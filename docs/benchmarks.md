# Benchmarks

Multimodal.cpp compared with audio.cpp, stable-diffusion.cpp and each model's original code on the same hardware: PyTorch, or ONNX Runtime for KittenTTS 0.8.

![Speed: how many times faster Multimodal.cpp finishes one request than each other engine, for each model and device](benchmark-latency.png)

![Peak memory: how many times less memory Multimodal.cpp needs than each other engine, for each model and device](benchmark-memory.png)

![Real-time users: how many users Multimodal.cpp and each other engine serve at once, for each model and device](benchmark-load.png)

## Results by model

Open a model for its chart and exact numbers on every device.

### Speech

| Model | NVIDIA | AMD | CPU | Mac | Phones |
|---|---|---|---|---|---|
| [Kokoro](benchmarks/kokoro.md) | RTX 4090 | RX 7900 XTX | Ryzen 5 3600 | M6 Mac CPU, M6 Mac GPU | iPhone 17 Pro, Galaxy S25 |
| [Chatterbox](benchmarks/chatterbox.md) | RTX 4090 | RX 9070 XT | EPYC 9R14 | M6 Mac CPU, M6 Mac GPU | Galaxy S25, iPhone 17 Pro |
| [Chatterbox Multilingual](benchmarks/chatterbox-multilingual.md) | RTX 4090 | RX 9070 XT | EPYC 9R14 | M6 Mac CPU, M6 Mac GPU | Galaxy S25, iPhone 17 Pro |
| [Chatterbox Turbo](benchmarks/chatterbox-turbo.md) | RTX 4090, Tesla T4 | RX 7900 XTX | Ryzen 5 3600 | M6 Mac CPU, M6 Mac GPU | Galaxy S25, iPhone 17 Pro |
| [Qwen3-TTS Base](benchmarks/qwen3-tts-base.md) | RTX 4090 | RX 7900 XTX | Ryzen 5 3600X, Ryzen 9 9950X | M6 Mac CPU, M6 Mac GPU | Galaxy S25, iPhone 17 Pro |
| [Qwen3-TTS CustomVoice](benchmarks/qwen3-tts-customvoice.md) | RTX 4090 | RX 7900 XTX | Ryzen 9 9950X | M6 Mac CPU, M6 Mac GPU | Galaxy S25, iPhone 17 Pro |
| [Qwen3-TTS 1.7B Base](benchmarks/qwen3-tts-1-7b-base.md) | RTX 4090 | RX 7900 XTX | Ryzen 9 7900X | M6 Mac CPU, M6 Mac GPU | Galaxy S25, iPhone 17 Pro |
| [Qwen3-TTS 1.7B VoiceDesign](benchmarks/qwen3-tts-1-7b-voicedesign.md) | RTX 4090 | RX 7900 XTX | Ryzen 9 7900X | M6 Mac CPU, M6 Mac GPU | Galaxy S25, iPhone 17 Pro |
| [Qwen3-TTS 1.7B CustomVoice](benchmarks/qwen3-tts-1-7b-customvoice.md) | L4 | – | – | – | – |
| [BreezeTTS 2](benchmarks/breezetts-2.md) | RTX 4090 | RX 7900 XTX | EPYC 7713 | M4 Mac GPU, M6 Mac CPU, M6 Mac GPU | Galaxy S25, iPhone 17 Pro |
| [ZONOS3-Mini](benchmarks/zonos3-mini.md) | RTX 4090, RTX 3060 | RX 7900 XTX | EPYC 7763, GB10 Arm | M6 Mac CPU, M6 Mac GPU | – |
| [VoxCPM2](benchmarks/voxcpm2.md) | RTX 4090 | RX 7900 XTX | EPYC 7B13 | – | iPhone 17 Pro |
| [Pokka Mini](benchmarks/pokka-mini.md) | RTX 4090 | – | Xeon Platinum 8488C | M6 Mac CPU, M6 Mac GPU | – |
| [Supertonic 3](benchmarks/supertonic-3.md) | L4 | RX 7900 XTX | Neoverse V1 | M6 Mac CPU, M6 Mac GPU | Pixel 10, iPhone 16 Pro |
| [Sano](benchmarks/sano.md) | – | RX 7900 XTX | Ryzen 7 7700X | M6 Mac CPU | iPhone 17 Pro, Galaxy S25 |
| [VieNeu V3 Turbo](benchmarks/vieneu-v3-turbo.md) | RTX 4090 | RX 7900 XTX | Ryzen 7 7700X | M6 Mac CPU | Galaxy S25 |
| [Drama3 Small](benchmarks/drama3-small.md) | RTX 4090 | RX 7900 XTX | Ryzen 7 7700X | M6 Mac GPU, M6 Mac CPU | – |
| [OmniVoice](benchmarks/omnivoice.md) | RTX 4090 | RX 7900 XTX | Ryzen 7 7700X | M6 Mac GPU, M6 Mac CPU | iPhone 17 Pro, Galaxy S25 |
| [KittenTTS 2](benchmarks/kittentts-2.md) | RTX 4090 | RX 7900 XTX | Ryzen 9 7950X3D | M6 Mac CPU, M6 Mac GPU | Galaxy S25 |
| [KittenTTS 2 Mini](benchmarks/kittentts-2-mini.md) | RTX 4090 | – | Ryzen 9 7950X3D | – | Galaxy S25 |
| [KittenTTS 2 Nano](benchmarks/kittentts-2-nano.md) | RTX 4090 | – | Ryzen 9 7950X3D | – | – |
| [KittenTTS 2 Pico](benchmarks/kittentts-2-pico.md) | RTX 4090 | – | Ryzen 9 7950X3D | – | – |
| [KittenTTS Mini 0.8](benchmarks/kittentts-mini-0-8.md) | RTX 4090 | – | Ryzen 9 9950X | M6 Mac CPU | Galaxy S25 |
| [KittenTTS Micro 0.8](benchmarks/kittentts-micro-0-8.md) | RTX 4090 | – | Ryzen 9 9950X | M6 Mac CPU | – |
| [KittenTTS Nano 0.8](benchmarks/kittentts-nano-0-8.md) | RTX 4090 | – | Ryzen 9 9950X | M6 Mac CPU | – |
| [Kyutai TTS 1.6B](benchmarks/kyutai-tts-1-6b.md) | – | – | Ryzen 9 7950X3D | – | – |
| [Mithi V1 Flash](benchmarks/mithi-v1-flash.md) | RTX 4090 | RX 7900 XTX | Ryzen 9 7950X3D | – | – |
| [Chatterbox Turbo Clone](benchmarks/chatterbox-turbo-clone.md) | RTX 4090 | – | Ryzen 9 5950X | M6 Mac CPU | – |

### Music

| Model | NVIDIA | AMD | CPU | Mac | Phones |
|---|---|---|---|---|---|
| [ACE-Step 1.5](benchmarks/ace-step-1-5.md) | – | – | Graviton4 | – | iPhone 17 Pro, Pixel 10 Pro XL |

### Transcription

| Model | NVIDIA | AMD | CPU | Mac | Phones |
|---|---|---|---|---|---|
| [Whisper large-v3-turbo](benchmarks/whisper-large-v3-turbo.md) | RTX 4090 | RX 7900 XTX | Ryzen 9 9950X | M6 Mac CPU, M6 Mac GPU | Galaxy S25, iPhone 17 Pro |
| [Whisper large-v3](benchmarks/whisper-large-v3.md) | RTX 4090 | RX 7900 XTX | EPYC | M6 Mac CPU, M6 Mac GPU | – |
| [Whisper small](benchmarks/whisper-small.md) | RTX 4090 | RX 7900 XTX | EPYC | M6 Mac CPU, M6 Mac GPU | – |
| [Whisper base](benchmarks/whisper-base.md) | RTX 4090 | RX 7900 XTX | EPYC | M6 Mac CPU, M6 Mac GPU | – |
| [Qwen3-ASR 0.6B](benchmarks/qwen3-asr-0-6b.md) | RTX 4090 | RX 7900 XTX | Ryzen 5 3600 | M6 Mac CPU, M6 Mac GPU | Galaxy S25 Ultra, iPhone 17 Pro, Galaxy S25 |
| [Qwen3-ForcedAligner 0.6B](benchmarks/qwen3-forced-aligner-0-6b.md) | – | – | – | – | – |
| [Parakeet TDT 0.6B v3](benchmarks/parakeet-tdt-0-6b-v3.md) | RTX 4090 | RX 7900 XTX | Ryzen 5 3600 | M6 Mac CPU, M6 Mac GPU | Galaxy S25, iPhone 17 Pro, iPhone 17 Pro Max |
| [Parakeet Ultra](benchmarks/parakeet-ultra.md) | RTX 5090 | RX 7900 XTX | x86-64, ARM64 | – | Galaxy S25 Ultra, iPhone 17 Pro |
| [Nemotron 3.5 ASR](benchmarks/nemotron-3-5-asr.md) | RTX 4090 | RX 7900 XTX | EPYC 9V74, Ryzen 9 7950X3D, Ryzen 9 9950X | M6 Mac CPU, M6 Mac GPU | iPhone 17 Pro, Galaxy S25 |
| [IndicConformer 600M](benchmarks/indicconformer-600m.md) | RTX 4090 | RX 7900 XTX | Ryzen 5 3600 | M6 Mac CPU, M6 Mac GPU | Galaxy S25, iPhone 17 Pro |
| [Cohere Transcribe 2.0](benchmarks/cohere-transcribe-2-0.md) | RTX 4090 | RX 7900 XTX | Ryzen 9 7950X | M6 Mac GPU, M6 Mac CPU | Galaxy S25, iPhone 17 Pro |
| [Cohere Transcribe 2.0 Nano](benchmarks/cohere-transcribe-2-0-nano.md) | RTX 4090 | RX 7900 XTX | Ryzen 9 7950X | M6 Mac GPU, M6 Mac CPU | Galaxy S25, iPhone 17 Pro |
| [Moonshine Streaming Tiny](benchmarks/moonshine-streaming-tiny.md) | RTX 4090 | RX 7900 XTX | EPYC 9654 | M6 Mac CPU, M6 Mac GPU | iPhone 17 Pro, Galaxy S25 |
| [Moonshine Streaming Small](benchmarks/moonshine-streaming-small.md) | RTX 4090 | RX 7900 XTX | EPYC 9654 | M6 Mac CPU, M6 Mac GPU | iPhone 17 Pro, Galaxy S25 |
| [Moonshine Streaming Medium](benchmarks/moonshine-streaming-medium.md) | RTX 4090 | RX 7900 XTX | EPYC 9654 | M6 Mac CPU, M6 Mac GPU | iPhone 17 Pro, Galaxy S25 |
| [IndicConformer NeMo Hindi](benchmarks/indicconformer-nemo-hindi.md) | – | – | Ryzen 9 5950X | M6 Mac CPU | – |
| [KittenASR Tiny](benchmarks/kittenasr-tiny.md) | RTX 4090 | RX 7900 XTX | Ryzen 9 5950X | M6 Mac CPU, M6 Mac GPU | Galaxy S25 |
| [KittenASR Small Enhanced](benchmarks/kittenasr-small-enhanced.md) | RTX 4090 | RX 7900 XTX | Ryzen 9 5950X | M6 Mac CPU, M6 Mac GPU | – |
| [KittenASR Medium Enhanced](benchmarks/kittenasr-medium-enhanced.md) | RTX 4090 | RX 7900 XTX | Ryzen 9 5950X | M6 Mac CPU, M6 Mac GPU | – |
| [TinyASR](benchmarks/tinyasr.md) | RTX 4090, RTX 3060 | RX 7900 XTX | EPYC 9474F, GB10 ARM | M6 Mac CPU, M6 Mac GPU | Galaxy S25, iPhone 17 Pro |

### Sound classification

| Model | NVIDIA | AMD | CPU | Mac | Phones |
|---|---|---|---|---|---|
| [AST AudioSet](benchmarks/ast-audioset.md) | RTX 4090 | RX 7900 XTX | EPYC 9V74, EPYC 9575F | M5 Mac GPU, M6 Mac CPU, M6 Mac GPU | iPhone 17 Pro, Galaxy S25 |

### Speaker embedding

| Model | NVIDIA | AMD | CPU | Mac | Phones |
|---|---|---|---|---|---|
| [WeSpeaker ResNet34-LM](benchmarks/wespeaker-resnet34-lm.md) | RTX 4090 | RX 7900 XTX | EPYC 9V74 | M6 Mac CPU, M6 Mac GPU | iPhone 17 Pro, Galaxy S25 |

### Diarization

| Model | NVIDIA | AMD | CPU | Mac | Phones |
|---|---|---|---|---|---|
| [Nemotron 3 Diarization](benchmarks/nemotron-3-diarization.md) | RTX 4090 | RX 7900 XT, RX 7900 XTX | Ryzen 9 7950X3D | M6 Mac CPU, M6 Mac GPU | iPhone 17 Pro, Galaxy S25 |
| [pyannote Community-1](benchmarks/pyannote-community-1.md) | RTX A5000 | – | x86-64 | – | – |

### Images

| Model | NVIDIA | AMD | CPU | Mac | Phones |
|---|---|---|---|---|---|
| [MiniMax-H3-Image](benchmarks/minimax-h3-image.md) | RTX 5090, RTX 4090 | RX 7900 XTX | EPYC | – | – |
| [MOSS-Image SFT](benchmarks/moss-image-sft.md) | RTX 6000 Ada, L4 (Windows) | RX 7900 XTX | EPYC 9R14 | – | Pixel 10 Pro, iPhone 16 Plus, iPhone 17 Pro Max |
| [Qwen Image 2.1](benchmarks/qwen-image-2-1.md) | RTX 5090, RTX 4090 | RX 7900 XTX, RX 9070 XT | Xeon 8573C, EPYC 9V45 | M6 Mac CPU, M6 Mac GPU | Galaxy S25 |
| [FLUX.3 Klein](benchmarks/flux-3-klein.md) | RTX 5090, RTX 4090 | RX 7900 XTX, RX 9070 XT | EPYC 9V45 | M6 Mac CPU, M6 Mac GPU | Galaxy S25 |
| [Z-Image Turbo](benchmarks/z-image-turbo.md) | RTX 4090 | RX 7900 XTX | EPYC 9V74 | M6 Mac GPU, M6 Mac CPU | Galaxy S25 |
| [FLUX.2 Klein](benchmarks/flux-2-klein.md) | L4 | RX 7900 XTX | R9 7945HX | M6 Mac GPU, M6 Mac CPU | Galaxy S25 |
| [Qwen Image 2.1 Turbo](benchmarks/qwen-image-2-1-turbo.md) | RTX 4090 | RX 7900 XTX | EPYC 9654 | – | Galaxy S25 |
| [Ideogram 4.6 dev](benchmarks/ideogram-4-6-dev.md) | RTX 4090, RTX 3060 | RX 7900 XTX | EPYC 7742, GB10 | M6 Mac CPU, M6 Mac GPU | Galaxy S25 |
| [BiRefNet Lite](benchmarks/birefnet-lite.md) | RTX 3090, L4 | RX 7900 XTX | Xeon Platinum 8488C, Xeon | M6 Mac CPU, M6 Mac GPU | Galaxy S25 |
| [Real-ESRGAN x4plus](benchmarks/real-esrgan-x4plus.md) | L4 | – | – | – | iPhone 17 Pro |
| [Real-ESRNet x4plus](benchmarks/real-esrnet-x4plus.md) | L4 | – | – | – | iPhone 17 Pro |
| [Real-ESRGAN x2plus](benchmarks/real-esrgan-x2plus.md) | L4 | – | – | – | iPhone 17 Pro |
| [Real-ESRGAN x4plus anime](benchmarks/real-esrgan-x4plus-anime.md) | L4 | – | – | – | iPhone 17 Pro |
| [Real-ESR anime video v3](benchmarks/real-esr-anime-video-v3.md) | L4 | – | – | – | iPhone 17 Pro |
| [Real-ESR general x4v3](benchmarks/real-esr-general-x4v3.md) | L4 | – | – | – | iPhone 17 Pro |

### Video

| Model | NVIDIA | AMD | CPU | Mac | Phones |
|---|---|---|---|---|---|
| [Wan2.2 TI2V-5B](benchmarks/wan2-2-ti2v-5b.md) | RTX 4090, RTX 5090 | RX 7900 XTX, MI350X | Xeon E5-2673 v3 | M6 Mac CPU, M6 Mac GPU | Galaxy S25, iPhone 17 Pro |
| [Wan2.2 T2V A14B](benchmarks/wan2-2-t2v-a14b.md) | RTX 4090 | RX 7900 XTX | – | Apple M1 (16 GiB, Metal) | – |
| [LTX-2.5](benchmarks/ltx-2-5.md) | RTX 4090, RTX 5090, RTX 3060, RTX PRO 6000, H100, L40S | RX 9070 XT, MI350X | Ryzen 9 7950X | M6 Mac GPU | – |
| [Wan2.1 T2V 1.3B](benchmarks/wan2-1-t2v-1-3b.md) | RTX 4090, RTX 3060 12 GB | RX 9070 XT | – | M6 Mac GPU | – |
| [LTX-2.5 distilled](benchmarks/ltx-2-5-distilled.md) | RTX 6000 Ada | RX 7900 XTX | Ryzen 9 9950X | – | – |

## Results by hardware

[NVIDIA](hardware/nvidia.md#benchmarks) · [AMD](hardware/amd.md#benchmarks) · [CPU](hardware/linux-cpu.md#benchmarks) · [Mac](hardware/mac.md#benchmarks) · [iPhone](hardware/iphone.md#benchmarks) · [Android](hardware/android.md#benchmarks)

## How we measured

- **Setup**: every engine in a row runs the same model with the same input on the same device model, at the precision shown.
- **Quality**: we transcribe speech back and compare transcripts, embeddings, speaker labels, images and clips with a reference. An engine that failed the check has no number, unless every engine compared with it failed. The precision shown is that of the model weights; an engine may run parts in lower precision if its output passes the same check.
- **Time to finish**: one request from one user. p95 for speech, transcription, sound, speaker embedding and diarization; median or p95 for images and video, always the same for every engine in a row.
- **Real-time factor (RTF)**: total processing time divided by total audio or video duration for the same requests. Below 1 is faster than real time.
- **Peak memory**: graphics memory on NVIDIA and AMD, the app's memory elsewhere. Apple rows marked footprint / resident give physical footprint, which can leave out mapped model files, and peak resident memory. Rows marked footprint / with model files give footprint plus the model files held in memory as the second number: used for Mac GPU rows where resident misses memory that only the GPU reads. A lead counts only where both numbers agree, and the memory image never shows more than the less favourable of the two.
- **Real-time users**: the most users served at once while audio and video finish faster than they play, and images within 30 seconds. 2+ means 2 or more, <8 fewer than 8, 0 not even one.
- **Cold start**: from starting the server to the first image or clip.
- **Images and model pages**: the images show one result per model, other engine and hardware type. A model's page shows every card and size. A dash means no result yet.
