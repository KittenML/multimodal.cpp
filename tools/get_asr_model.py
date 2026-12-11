#!/usr/bin/env python3
"""Download a pinned transcription model and write its server config."""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path
import tarfile
import tempfile
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.request import urlretrieve

from get_model import (PARAKEET_GGUF, PARAKEET_REVISION, PRECISIONS, QWEN_ASR_REVISION, dtype_quant, fetch_snapshot,
                       retype_gguf, sha256, write_config)
from ready_gguf import clean_up_downloads_on_termination, fetch_gguf, fetch_ready_pack, run_pack_command

RELEASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
PARAKEET_Q4_ENCODER = (
    "https://huggingface.co/fyychs/parakeet-tdt-0.6b-v3-nbits-sherpa-onnx/resolve/"
    "7eb0fe10eb354833cebfde598eafa669dc231753/q4/encoder.onnx",
    "7ba528101e57769816216e35cbb3fb4fdeaac18b01eed54cc4e97d8fc01e43b5",
)
ASSETS = {
    "qwen3-asr": (
        "sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25",
        "393f8a14e2f5fb96746aaab342997a40641001fbd5bf9592a080a8329178ee96",
        ("encoder.int8.onnx", "decoder.int8.onnx"),
    ),
    "parakeet": (
        "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8",
        "1495e91b59d7fc53ddca91f3431758ec99f8fa253fdb0e1e851be0f72b14b0f9",
        ("encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx"),
    ),
}

NATIVE_GGUF = {
    "qwen3-asr": (
        "Qwen3-ASR-0.6B-GGUF", "ee78f8709547f39bea3b924a16c72403826cac92",
        "Qwen3-ASR-0.6B-Q8_0.gguf", "416e10c15b4a3d9002bd337d18fc450233fdf68502b6e10d1379d2789838afd0",
    ),
    "parakeet": (
        "parakeet-tdt-0.6b-v3-GGUF", "b7ed82dbfba6e63da0ef9cf5104f5fc67da44414",
        "parakeet-tdt-0.6B-v3-Q8_0.gguf", "7e61f3f5bb8db536ae649a541eb23349833d3d62565aff1da5bcd7c4f163639a",
    ),
}
# --precision: the GGUFs the Speech.cpp repository publishes. The other types start from the F32 GGUF that Speech.cpp's own
# converter writes from the publisher checkpoint (speech_f32 below), so every type holds the publisher's weights.
SPEECH_GGUF_FILES = {
    "qwen3-asr": {"q8_0": "Qwen3-ASR-0.6B-Q8_0.gguf", "q4_k": "Qwen3-ASR-0.6B-Q4_K.gguf"},
    "parakeet": {"f16": "parakeet-tdt-0.6B-v3-F16.gguf", "q8_0": "parakeet-tdt-0.6B-v3-Q8_0.gguf",
                 "q4_k": "parakeet-tdt-0.6B-v3-Q4_K.gguf"},
}
SPEECH_GGUF_HASHES = {
    "Qwen3-ASR-0.6B-Q4_K.gguf": "981c7842de271f53684ff83362c4c9a2d84394d4d7acadabddaa1d3a7b51c0fa",
    "parakeet-tdt-0.6B-v3-F16.gguf": "7b74de31ac48427934104f0d074613f8d759d7d108777c114476346789d94426",
    "parakeet-tdt-0.6B-v3-Q4_K.gguf": "b70220bc8d8762d75e46461149c0f8a1267db6e53ffae0a393d05f52cf85b3e7",
}
SPEECH_REVISION = "d4b53e6091d28e0f127e718aec06eaa433f407dd"  # the Speech.cpp pin of tools/build_parakeet_cuda_sdk.sh
SPEECH_CONVERT = {  # model -> (reference folder, converter argument, F32 file it writes)
    "qwen3-asr": ("reference/qwen3-asr", "Qwen3-ASR-0.6B", "Qwen3-ASR-0.6B-F32.gguf"),
    "parakeet": ("reference/fastconformer", "parakeet-tdt-0.6b-v3", "parakeet-tdt-0.6B-v3-F32.gguf"),
}
FP32_GGUF = {
    "parakeet": ("parakeet-tdt-0.6B-v3-F32.gguf", PARAKEET_REVISION,
                 "1146221b9dc4106ea630816fd5580f213a630146923e784b42c442e93d479658"),
    # shortcut: no pinned digest yet for the Qwen FP32 conversion; pin it once a reproducible conversion is recorded.
    "qwen3-asr": ("Qwen3-ASR-0.6B-F32.gguf", QWEN_ASR_REVISION, None),
}
READY_F32 = {
    "qwen3-asr": ("KittenML/Qwen3-ASR-0.6B-GGUF", "8d41bf31a99a4cfd1d73d4109b227b8774915b80",
                  "737ee67b94492145d2a939635cdddc2f95120337d68cb56ba51916b325107cf4"),
    "parakeet": ("KittenML/parakeet-tdt-0.6b-v3-GGUF", "364ac1c67f93261f2bf149c3eeee7373db945b5b",
                 "1146221b9dc4106ea630816fd5580f213a630146923e784b42c442e93d479658"),
}


def speech_f32(model: str, out: Path) -> Path:
    """The F32 GGUF Speech.cpp's converter writes from the publisher checkpoint (its pinned uv environment, CPU only)."""
    folder, name, filename = SPEECH_CONVERT[model]
    # Each conversion owns its checkout, including the converter's uv project environment.
    with tempfile.TemporaryDirectory(prefix=".speech-cpp-", dir=out.parent) as checkout:
        project = Path(checkout) / folder
        for command in (("init", "-q"), ("fetch", "-q", "--depth=1", "https://github.com/nyosegawa/speech.cpp.git",
                                         SPEECH_REVISION), ("checkout", "-q", "--detach", "FETCH_HEAD")):
            run_pack_command(("git", "-C", checkout, *command))
        run_pack_command(("uv", "run", "--project", str(project), "python", "convert.py", name, str(out)),
                         cwd=project, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    return out / filename


def download_file(url: str, archive: Path) -> None:
    for attempt in range(3):
        try:
            urlretrieve(url, archive)
            return
        except (URLError, TimeoutError) as error:
            if isinstance(error, HTTPError) and error.code < 500 and error.code not in (408, 429):
                raise
            if attempt == 2:
                raise
            sleep(2 ** attempt)


def speech_threads(model, backend):
    """Q8_0 GGUF thread defaults, as measured. Galaxy S25: Qwen3-ASR C1 p95 4,384 / 3,760 / 2,828 ms at 2 / 4 / 6
    threads; Parakeet held 8 sustained real-time streams at 6 threads (p95 RTF 0.975) vs 5 at 2 (both serve one request
    at a time, so threads per request set capacity). Linux desktop CPU: Parakeet was fastest on every logical core (Ryzen 5 3600:
    12 threads 1,498 ms vs 6 threads 1,692 ms C1 p95) and Qwen3-ASR ran on the physical cores. GPU backends only use
    the CPU for the frontend."""
    if backend == "android":
        return 6
    if backend == "cpu" and sys.platform != "darwin":
        logical = usable_cpus()
        return logical if model == "parakeet" else max(1, logical // 2)
    return 4


def usable_cpus(cpu_max=Path("/sys/fs/cgroup/cpu.max")):
    """Logical CPUs this process may use: the affinity mask, capped by a cgroup v2 CPU quota. os.cpu_count() ignores
    container quotas; on a Xeon E5-2690 v4 container (28 visible CPUs, quota 13.44) Parakeet at 28 threads was CFS
    throttled (C1 p95 2,116 ms vs 1,281 ms at 13 threads)."""
    count = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 4
    try:
        quota, period = cpu_max.read_text().split()
        if quota != "max":
            count = min(count, max(1, int(quota) // int(period)))
    except (OSError, ValueError):
        pass
    return count


def print_pack_path(destination, backend):
    print(destination if backend == "android" else destination / "server.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=tuple(ASSETS))
    parser.add_argument("--backend", choices=("cpu", "cuda", "rocm", "metal", "android"), default="cpu")
    parser.add_argument("--data-dir", type=Path, default=Path("packs"))
    parser.add_argument("--archive", type=Path, help="use an existing model archive or GGUF download")
    parser.add_argument("--convert", action="store_true", help="use the local conversion recipe")
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--fast-depthwise", action="store_true",
                         help="prepare Parakeet's exact depthwise optimization for the CPU backend")
    variant.add_argument("--encoder-q4", action="store_true",
                         help="prepare Parakeet's Q4 CPU encoder with the original INT8 decoder and joiner")
    variant.add_argument("--speech-gguf", action="store_true",
                         help="prepare the Speech.cpp Q8_0 GGUF pack (the default on every backend)")
    variant.add_argument("--speech-fp32", action="store_true",
                         help="prepare the native Speech.cpp FP32 profile with a pinned publisher-derived GGUF")
    variant.add_argument("--sherpa", action="store_true", help="prepare the legacy sherpa-onnx INT8 ONNX pack")
    variant.add_argument("--rocm-native", action="store_true",
                         help="prepare the legacy native Qwen/NeMo ROCm SDK pack")
    parser.add_argument("--precision", choices=PRECISIONS,
                        help="Speech.cpp GGUF pack at this weight type (default Q8_0; see docs/build.md)")
    parser.add_argument("--rocm-weights", choices=("q8", "fp16"),
                        help="select native Qwen3-ASR ROCm decoder weights (default q8)")
    args = parser.parse_args()
    if args.rocm_weights:
        args.rocm_native = True
    if args.fast_depthwise or args.encoder_q4:
        args.sherpa = True
    if args.precision and (args.sherpa or args.rocm_native or args.speech_fp32 or args.archive):
        parser.error("--precision selects the Speech.cpp GGUF pack; it takes no other pack variant or --archive")
    if args.precision == "bf16":
        if args.backend != "cpu" or sys.platform != "linux" or os.uname().machine != "x86_64":
            parser.error("BF16 GGUF requires the Speech.cpp SDK from tools/build_speech_bf16_cpu_sdk.sh on Linux x86-64. "
                         "Use --rocm-native for the separate ROCm pack.")
    if args.rocm_native and (args.backend != "rocm" or args.sherpa or args.speech_fp32 or args.speech_gguf):
        parser.error("--rocm-native and --rocm-weights require the ROCm backend and no other pack variant")
    if args.rocm_weights and args.model != "qwen3-asr":
        parser.error("--rocm-weights requires Qwen3-ASR")
    if args.backend == "rocm" and args.archive and args.rocm_native:
        parser.error("ROCm model preparation downloads publisher weights")
    if args.sherpa and args.backend not in {"cpu", "cuda", "android"}:
        parser.error("--sherpa requires the CPU, CUDA or Android backend")
    # The Speech.cpp GGUF pack is the default on every backend; legacy routes need an explicit flag.
    args.speech_gguf = not (args.sherpa or args.rocm_native or args.speech_fp32)

    if args.fast_depthwise and (args.model != "parakeet" or args.backend != "cpu"):
        parser.error("--fast-depthwise requires Parakeet with the CPU backend")
    if args.encoder_q4 and (args.model != "parakeet" or args.backend != "cpu"):
        parser.error("--encoder-q4 requires Parakeet with the CPU backend")
    if args.fast_depthwise:
        try:
            from parakeet_depthwise import optimize_encoder
        except ImportError as error:
            parser.error(f"--fast-depthwise requires onnx==1.20.1: {error}")

    name, checksum, graphs = ASSETS[args.model]
    destination = args.data_dir.resolve() / args.model / args.backend
    if destination.exists() or destination.is_symlink():
        parser.error(f"{destination} already exists; choose another --data-dir")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".asr-", dir=destination.parent) as folder:
        staging = Path(folder)
        if args.rocm_native:
            pack = staging / args.model
            if args.model == "qwen3-asr":
                quant = args.rocm_weights or "q8"
                settings = dict(revision=QWEN_ASR_REVISION, dtype="fp16-fp32",
                                options={"runtime": "antirez-rocm", "weights": quant})
            else:
                quant = "q8_0"
                settings = dict(revision=PARAKEET_REVISION, dtype="mixed", filename=PARAKEET_GGUF,
                                options={"runtime": "nemo-rocm"})
            try:
                fetch_snapshot(destination.parents[1] / ".setup", args.model, pack)
                write_config(pack, destination, args.backend, name=args.model, quant=quant,
                             mode=f"rocm-native-{quant}", **settings)
                pack.rename(destination)
            except (OSError, ValueError, subprocess.CalledProcessError) as error:
                parser.exit(1, f"get_asr_model: {error}\n")
            print_pack_path(destination, args.backend)
            return
        if args.speech_gguf or args.speech_fp32:
            if args.speech_fp32:
                filename, revision, digest = FP32_GGUF[args.model]
                dtype, quant = "fp32", "none"
                options = {"runtime": "speech_cpp", "threads": 4}
                limits = {"max_inflight": 1, "max_queue": 128, "queue_timeout_ms": 30000}
            else:
                repository, revision, filename, digest = NATIVE_GGUF[args.model]
                dtype, quant = "mixed", "q8_0"
                options = {"runtime": "speech_cpp", "threads": speech_threads(args.model, args.backend)}
                limits = None
                if args.precision and args.precision != "q8_0":
                    published = SPEECH_GGUF_FILES[args.model]
                    filename = published.get(args.precision, "converted")
                    digest = SPEECH_GGUF_HASHES.get(filename)
                    dtype, quant = dtype_quant(args.precision)
            if args.model == "parakeet" and args.backend in {"cuda", "rocm"}:
                options["decode_on_cpu"] = False
            staged_file = staging / filename
            native_f32 = args.speech_fp32 and args.archive is None
            if (args.precision == "f32" or native_f32) and not args.convert:
                filename, revision, _ = FP32_GGUF[args.model]
                repository, pack_revision, checksum = READY_F32[args.model]
                try:
                    fetch_gguf(repository, pack_revision, filename, staging / filename, checksum)
                except (OSError, ValueError) as error:
                    parser.exit(1, f"get_asr_model: {error}\n")
            elif native_f32 or (args.precision and args.precision not in SPEECH_GGUF_FILES[args.model]):
                filename, revision, _ = FP32_GGUF[args.model]
                if args.precision and args.precision != "f32":
                    filename = f"{Path(filename).stem}-{args.precision}.gguf"
                if args.convert or not fetch_ready_pack({f"{args.model}/{filename}": staging / filename}):
                    converted = speech_f32(args.model, staging / "converted")
                    staged_file = converted.rename(staging / converted.name)
                    shutil.rmtree(converted.parent)
                    if args.precision and args.precision != "f32":
                        template = None
                        if args.model == "parakeet" and args.precision == "bf16":
                            upstream_repo, upstream_revision, _, _ = NATIVE_GGUF[args.model]
                            upstream_file = SPEECH_GGUF_FILES[args.model]["f16"]
                            template = staging / upstream_file
                            fetch_gguf(f"sakasegawa/{upstream_repo}", upstream_revision,
                                       upstream_file, template, SPEECH_GGUF_HASHES[upstream_file])
                        filename = retype_gguf(destination.parents[1] / ".setup", staged_file,
                                               filename, args.precision, like=template).name
                        if template is not None:
                            template.unlink()
            else:
                if args.archive is None and digest is not None:
                    fetch_gguf(f"sakasegawa/{repository}", revision, filename, staged_file, digest)
                elif args.archive is not None:
                    shutil.copyfile(args.archive, staged_file)
                if digest is not None and sha256(staged_file) != digest:
                    parser.error(f"checksum mismatch for {filename}")
            write_config(staging, destination, args.backend, name=args.model, filename=filename, revision=revision,
                         dtype=dtype, quant=quant, options=options, limits=limits,
                         mode="speech-fp32" if args.speech_fp32 else None)
            staging.rename(destination)
            print_pack_path(destination, args.backend)
            return
        archive = args.archive
        if archive is None:
            archive = staging / f"{name}.tar.bz2"
            download_file(RELEASE + archive.name, archive)
        if sha256(archive) != checksum:
            parser.error(f"checksum mismatch for {archive}")
        with tarfile.open(archive) as tar:
            tar.extractall(staging, filter="data")
        pack = staging / name
        for graph in graphs:
            (pack / graph).rename(pack / graph.replace(".int8", ""))
        revision, quant = checksum[:40], "int8"
        if args.fast_depthwise:
            optimized = staging / "encoder.onnx"
            optimize_encoder(pack / "encoder.onnx", optimized)
            if sha256(optimized) != "e038f2b38af0ea854633515080c5df0c0e25056b38092fe3a1e21c632b3544f4":
                parser.error("unexpected optimized encoder checksum; use onnx==1.20.1")
            optimized.replace(pack / "encoder.onnx")
        if args.encoder_q4:
            url, digest = PARAKEET_Q4_ENCODER
            optimized = staging / "encoder-q4.onnx"
            download_file(url, optimized)
            if sha256(optimized) != digest:
                parser.error("checksum mismatch for the Parakeet Q4 encoder")
            optimized.replace(pack / "encoder.onnx")
            revision, quant = digest[:40], "q4-encoder-int8-head"
        write_config(pack, destination, args.backend, name=args.model, revision=revision,
                     dtype="fp32", quant=quant, options={"runtime": "sherpa", "threads": 2}, mode="sherpa-int8")
        pack.rename(destination)
    print_pack_path(destination, args.backend)


if __name__ == "__main__":
    clean_up_downloads_on_termination()
    main()
