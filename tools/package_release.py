"""Build the documented runner recipes and archive their installed layout."""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import stat
import struct
import subprocess
import sys
import tarfile
import tempfile
import time
import zipfile

from check_glibc_floor import check_glibc_floor
from check_windows_dlls import check_windows_dlls, windows_dll_references
from iphone_tools import stage_iphone
from package_runtime import bundle_release, link_duplicate_libraries, prepare_runtimes, sha256_stream
from package_windows_ffmpeg import bundle_video_ffmpeg_from_bin


ROOT = Path(__file__).resolve().parents[1]
KITTEN_ENGINES = {
    "kitten-tts": "models/kitten_tts/lite",
    "kitten-asr": "models/kitten_asr/kasr",
    "kitten2": "models/kitten_tts/kt2n/text_deps",
    "video": "models/media/ltx25_cuda",
}
# The runners of the KittenML models, the only ones in a --kitten package.
KITTEN_RUNNERS = ("kitten-tts", "kitten-asr", "kitten2")
# The runners that load eSpeak NG from the package. Kitten TTS brings its own pronunciation data and loads no library.
ESPEAK_RUNNERS = ("kokoro", "sano")
# The names catalog entries use in cpu_platforms and backend_platforms, by the start of the package's name.
CATALOG_PLATFORMS = {"linux-x64": "linux-x86_64", "linux-arm64": "linux-arm64", "macos-arm64": "darwin-arm64",
                     "windows-x64": "windows", "android-arm64": "android-arm64", "ios-arm64": "ios-arm64"}
KILLED = re.compile(r"\bKilled\b|\bsignal\s*:?\s*9\b|\bSIGKILL\b", re.IGNORECASE)


class BuildKilled(ValueError):
    pass


def run(command, env, log, runner_help=False, cwd=ROOT, retry=None):
    with log.open("a", encoding="utf-8") as stream:
        start = stream.tell()
        print(shlex.join(map(str, command)), file=stream, flush=True)
        result = subprocess.run(command, cwd=cwd, env=env, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode or runner_help:
        with log.open(encoding="utf-8", errors="replace") as stream:
            stream.seek(start)
            lines = stream.read().splitlines()[-16:]
        tail = "\n".join(line if len(line) <= 360 else line[:220] + " … " + line[-130:] for line in lines)
        if not (runner_help and result.returncode in (0, 2) and "usage: multimodal-server " in tail):
            detail = f"{shlex.join(map(str, command))} exited {result.returncode}\n{tail}\nlog: {log}"
            if result.returncode in (-9, 137) or any(KILLED.search(line) for line in lines):
                if retry is not None:
                    print(f"  compiler was killed. Retrying with one job.\n  log: {log}", flush=True)
                    run(retry, dict(env, CMAKE_BUILD_PARALLEL_LEVEL="1"), log, cwd=cwd)
                    return
                raise BuildKilled(detail)
            raise ValueError(detail)


def expand(value, variables):
    return re.sub(r"\$\{([a-z]+)\}", lambda match: str(variables[match[1]]), value)


def remove_sdk_cache(directory):
    def retry_read_only(remove, filename, error):
        if not isinstance(error[1], PermissionError):
            raise error[1]
        # Git marks pack files read-only when cloning on Windows.
        os.chmod(filename, stat.S_IREAD | stat.S_IWRITE)
        remove(filename)

    shutil.rmtree(directory, onerror=retry_read_only if os.name == "nt" else None)


def shared_ggml_sdk(profile, cache, variables, env, log):
    """Build the ggml SDK once per package backend and reuse it for each runner."""
    revision = "4b326040f9303c302abf1ab9703261be2286b167"
    patches = [ROOT / "tools" / name for name in (
        "ggml_cpu_type_traits.patch", "ggml_arm_f16_f32.patch", "ggml_arm_sme_optional.patch",
        "ggml_cpu_repack.patch", "ggml_cpu_q4_0_vnni.patch", "ggml_arm_tiled_float.patch", "ggml_cpu_f16_activations.patch",
        "ggml_cpu_attention_tiles.patch", "ggml_amx_buffer_free.patch", "ggml_arm_sve_fa_tile.patch",
        "ggml_cpu_attention_avx512.patch", "ggml_failed_buffer_growth.patch")]
    if variables["backend"] == "rocm":
        patches += [ROOT / "tools" / name for name in (
            "flux_q8f16_ggml.patch", "ggml_hip_global.patch", "ggml_hip_attention_fp32.patch",
            "image_ggml_hip_wmma.patch", "ggml_cuda_sr_ops.patch",
            "ggml_cuda_birefnet.patch")]
    if variables["backend"] == "cuda":
        patches += [ROOT / "tools" / name for name in (
            "ggml_cuda_f16_sums.patch", "ggml_cuda_conv2d_f32.patch", "ggml_cuda_attention_f32.patch",
            "ggml_cuda_exact_q.patch", "ggml_cuda_dit_ops.patch", "ggml_cuda_graph_part.patch", "ggml_cuda_mul_mat_f.patch", "ggml_cuda_sr_ops.patch",
            "ggml_cuda_birefnet.patch")]
        if sys.platform.startswith("linux"):
            # An opt-in F32 fused attention kernel that takes a mask; only the diarization model asks for it. Not
            # applied on Windows yet, where that model's exact attention runs as separate matrix multiplies.
            patches.append(ROOT / "tools" / "ggml_cuda_attention_fp32.patch")
        # The graph trim qwen-tts had in its own ggml copy.
        patches.append(ROOT / "tools" / "ggml_cuda_trim.patch")
        # Flash attention adds V*softmax in FP16 on Turing and later: 13% off at 32k keys without this.
        patches.append(ROOT / "tools" / "ggml_cuda_flash_f32_sums.patch")
    if variables["platform"] == "linux-x64":
        # GCC 11/12 may eliminate stores needed by the AMX tile configuration.
        patches.append(ROOT / "tools" / "ggml_linux_amx_tile_config.patch")
        # ggml's AMX path for F16 weights is slower than its regular CPU matmul.
        patches.append(ROOT / "tools" / "ggml_amx_f16_dispatch.patch")
    if variables["backend"] == "metal":
        # Compile the Metal kernels a graph uses, not all of them at every start whose kernels macOS has not cached.
        patches.append(ROOT / "tools" / "ggml_metal_on_demand.patch")
        # A graph the GPU could not run (out of memory) fails its own request, and the next one runs.
        patches.append(ROOT / "tools" / "ggml_metal_report_failure.patch")
        patches.append(ROOT / "tools" / "ggml_metal_q4_k_scale.patch")
        # Copies that keep the shape, or fill a packed destination, skip four 64-bit divisions per thread.
        patches.append(ROOT / "tools" / "ggml_metal_cpy.patch")
        # Apple M5/M6, Whisper's encoder only (it opts in): its flash attention keeps the scores in registers.
        patches.append(ROOT / "tools" / "ggml_metal_fa_sg.patch")
        # Likewise: the adds, GELU and F16 copy after its matmuls happen in the matmul's own store.
        patches.append(ROOT / "tools" / "ggml_metal_mul_mat_tail.patch")
        # Likewise: the F16 copy after its layer norms is written by the norm kernel itself.
        patches.append(ROOT / "tools" / "ggml_metal_norm_f16.patch")
        # The flash attention and matmul tail above on Apple M5/M6 and the iPhone 17 Pro's A19 Pro too, and the tail for any weight type
        # (AST AudioSet opts in).
        patches.append(ROOT / "tools" / "ggml_metal_encoder_a19.patch")
        # A norm with a second reader is not fused away from it (a diffusion transformer's modulation).
        patches.append(ROOT / "tools" / "ggml_metal_norm_fusion.patch")
        # A cancelled picture stops inside its denoising step, which takes up to minutes on a small Mac.
        patches.append(ROOT / "tools" / "ggml_metal_abort.patch")
        # Real-ESRGAN's convolutions, as internal ops.
        patches.append(ROOT / "tools" / "ggml_metal_sr_ops.patch")
        # FLUX.3 can widen BF16 text weights in the tensor matmul that consumes them.
        patches.append(ROOT / "tools" / "ggml_metal_bf16_linear.patch")
        # Short Q4_K and Q8_0 projections in the denoiser can use smaller tensor tiles.
        patches.append(ROOT / "tools" / "ggml_metal_half_tile.patch")
        # BiRefNet's sampling op.
        patches.append(ROOT / "tools" / "ggml_metal_birefnet.patch")
    if sys.platform == "win32":
        # Clang builds ggml-cpu.dll: its matrix kernels align their stack.
        patches.append(ROOT / "tools" / "ggml_windows_stack_align.patch")
    # Arm kernels for matmuls of BF16 weights, which ggml runs one product at a time.
    patches.append(ROOT / "tools" / "ggml_arm_bf16.patch")
    # A memory plan is reused only for a graph wired like the one it was made for.
    patches.append(ROOT / "tools" / "ggml_alloc_topology.patch")
    # A GGUF's numeric arrays are read in one call: embedded sidecar files made each open cost hundreds of milliseconds.
    patches.append(ROOT / "tools" / "ggml_gguf_bulk_arrays.patch")
    # Weights larger than memory stay in the model file (models/media/paged_blocks.h): a CPU graph runs in parts.
    patches.append(ROOT / "tools" / "ggml_cpu_graph_part.patch")
    if variables["backend"] == "metal":
        # Likewise on an Apple GPU, which reads mapped file pages through a buffer that stays out of the residency sets.
        patches.append(ROOT / "tools" / "ggml_metal_paged_weights.patch")
    if variables["backend"] == "cuda":
        patches.append(ROOT / "tools" / "ggml_cuda_q8_mmq_admission.patch")
    if variables["backend"] in ("cuda", "rocm"):
        # A graph the GPU could not run (out of memory) fails its own request, and the next one runs.
        patches += [ROOT / "tools" / f"ggml_cuda_report_failure{part}.patch" for part in ("", "_chunks", "_cublas")]
        if variables["backend"] == "cuda":
            # Likewise when Windows hands out scratch memory that a full card does not have.
            patches.append(ROOT / "tools" / "ggml_cuda_report_failure_pool.patch")
    else:
        # A refused compute buffer leaves no layout behind. ggml_cuda_report_failure.patch does this for CUDA and ROCm.
        patches.append(ROOT / "tools" / "ggml_failed_buffer_layout.patch")
    if variables["platform"] == "linux-x64" and variables["backend"] in ("cuda", "rocm"):
        # Kitten ASR's weight types and kernels: its Linux GPU runner links this ggml. The ggml half of its llama.cpp
        # patches applies as it is, except for the files that the ggml_kitten_asr*.patch files carry.
        kasr = ROOT / "models" / "kitten_asr" / "kasr"
        gpu = "cuda" if variables["backend"] == "cuda" else "hip"
        patches += [kasr / "llama.cpp.patch", kasr / "llama-arm-packed.patch", kasr / "llama.cpp-cuda-packed.patch",
                    ROOT / "tools" / "ggml_kitten_asr.patch", ROOT / "tools" / f"ggml_kitten_asr_{gpu}.patch"]
    if variables["backend"] == "cuda":
        # Graph slices and CUDA graph/stream procs that audio.cpp calls (models/ggml_tts/shared_ggml).
        patches.append(ROOT / "tools" / "ggml_graph_slice.patch")
        # NVML only when a matmul asks for the card's brand: loading it at every start delayed first requests.
        patches.append(ROOT / "tools" / "ggml_cuda_lazy_nvml.patch")
        # audio.cpp rounds to BF16 precision after most operations: one op for it, fused into its producers.
        patches.append(ROOT / "tools" / "ggml_round_bf16.patch")
        # audio.cpp takes strided views of one-frame (one element wide) permuted tensors while streaming.
        patches.append(ROOT / "tools" / "ggml_view_one_wide.patch")
        # A BF16 codec's convolutions lay their input out in BF16 (Drama encoding a voice to clone).
        patches.append(ROOT / "tools" / "ggml_cuda_im2col_bf16.patch")
        # Speech decoders' transposed convolutions find the taps of an output sample once, as audio.cpp's ggml did.
        patches.append(ROOT / "tools" / "ggml_cuda_conv_transpose_1d_taps.patch")
        # Fuse the scale after SwiGLU and the modulation after weighted RMS normalization.
        patches.append(ROOT / "tools" / "ggml_cuda_dit_fusions.patch")
    flags = [expand(flag, variables) for flag in profile]
    system_compiler = False
    if not shutil.which("g++-14", path=env.get("PATH")):
        # Debian 12 and Raspberry Pi OS 12 have no GCC 14, which the Arm recipe asks for: their own compiler builds ggml.
        kept = [flag for flag in flags if not flag.endswith(("_COMPILER=gcc-14", "_COMPILER=g++-14"))]
        system_compiler, flags = kept != flags, kept
    strip = ["--strip"] if sys.platform.startswith("linux") and not variables.get("toolchain") else []
    settings = [revision, *flags, *strip, *(env.get(key, "") for key in (
        "CC", "CXX", "CUDACXX", "CFLAGS", "CXXFLAGS", "LDFLAGS", "NVCC_PREPEND_FLAGS", "HIPFLAGS",
        "MACOSX_DEPLOYMENT_TARGET", "ANDROID_NDK",
    ))]
    fingerprint = hashlib.sha256(json.dumps(settings).encode())
    for patch in patches:
        fingerprint.update(patch.read_bytes())
    version = fingerprint.hexdigest()
    prefix = cache / f"ggml-{version[:16]}"
    stamp = prefix / ".release-sdk"
    if stamp.is_file() and stamp.read_text() == version:
        return prefix

    cache.mkdir(parents=True, exist_ok=True)
    print("  ggml           building shared SDK", flush=True)
    if system_compiler:
        print("  ggml           no g++-14: using the system compiler; GCC older than 14 leaves out the SME CPU variants",
              flush=True)
    with tempfile.TemporaryDirectory(prefix="ggml-", dir=cache) as working:
        source = Path(working) / "src"
        build = Path(working) / "bld"
        staged = Path(working) / "install"
        run(["git", "init", "-q", source], env, log)
        run(["git", "-C", source, "fetch", "--depth=1", "https://github.com/ggml-org/ggml.git", revision], env, log)
        run(["git", "-C", source, "checkout", "--detach", "FETCH_HEAD"], env, log)
        for patch in patches:
            part = []
            if patch.parent.name == "kasr":  # a llama.cpp patch: only its ggml/include and ggml/src files
                part = ["-p2", *(f"--exclude=src/{name}" for name in (
                    "CMakeLists.txt", "ggml-cpu/ggml-cpu.c", "ggml-cpu/ggml-cpu.cpp", "ggml-cpu/ops.cpp", "gguf.cpp", "ggml-cuda/ggml-cuda.cu")),
                    "--include=include/*", "--include=src/*"]
            run(["git", "-C", source, "apply", *part, patch], env, log)
        run(["cmake", "-S", source, "-B", build, "-DCMAKE_BUILD_TYPE=Release",
             "-DGGML_NATIVE=OFF", "-DBUILD_SHARED_LIBS=ON", "-DGGML_BUILD_TESTS=OFF",
             "-DGGML_BUILD_EXAMPLES=OFF", "-DGGML_LLAMAFILE=ON", f"-DCMAKE_INSTALL_PREFIX={prefix}",
             *flags], env, log)
        run(["cmake", "--build", build, "--config", "Release", "--parallel", str(variables["jobs"])], env, log)
        run(["cmake", "--install", build, "--config", "Release", "--prefix", staged, *strip], env, log)
        license_dir = staged / "share" / "licenses" / "ggml"
        license_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / "LICENSE", license_dir)
        openmp = staged / "bin" / "LICENSE-LLVM-OpenMP"  # installed beside libomp.dll
        if openmp.is_file():
            shutil.copy2(openmp, license_dir)
        (staged / stamp.name).write_text(version)
        try:
            staged.rename(prefix)
        except OSError:
            # Another build may have published this configuration while we compiled.
            if not stamp.is_file() or stamp.read_text() != version:
                raise
    return prefix


def build_vck_sdk(backend, arch, build_dir, prefix, env, jobs):
    flags = [f"-DCMAKE_CUDA_ARCHITECTURES={arch}" if backend == "cuda" else f"-DCMAKE_HIP_ARCHITECTURES={arch}"]
    build = build_dir / "vck-sdk"
    log = build_dir / "vck-sdk.log"
    run(["cmake", "--preset", backend, "-B", build, "-DMM_MODELS=stub", "-DMM_VCK_SDK_ONLY=ON",
         "-DMM_BUILD_CLI=OFF", "-DMM_BUILD_SERVER=OFF", "-DMM_BUILD_TESTS=OFF",
         "-DCMAKE_INSTALL_RPATH=$ORIGIN", *flags], env, log)
    run(["cmake", "--build", build, "--target", "vck", "--parallel", str(jobs)], env, log)
    run(["cmake", "--install", build, "--prefix", prefix, "--component", "VckSDK", "--strip"], env, log)
    if not (prefix / "lib" / "libvck.so").is_file():
        raise ValueError(f"the shared GPU kernel build did not install libvck.so under {prefix}")


def build_runner(name, recipe, profile, build_dir, cache, variables, stage, env, ffmpeg, ggml_profile, vck):
    build = build_dir / name
    sdk_owner = recipe.get("sdk_owner", name.removesuffix("-cpu"))
    sdk_recipe = profile[sdk_owner]
    base = cache / sdk_owner
    sdk = base / "sdk"
    downloads = base / "downloads"
    variables = dict(variables, build=build, sdk=sdk, downloads=downloads)
    log = build_dir / f"{name}.log"
    log.write_text("", encoding="utf-8")
    if recipe.get("shared_ggml"):
        variables["ggml"] = shared_ggml_sdk(
            ggml_profile, cache, variables, env, build_dir / f"ggml-{variables['backend']}.log")

    def command(argv):
        return [expand(arg, variables) for arg in argv]

    env = dict(env, TMPDIR=str(downloads), TEMP=str(downloads), TMP=str(downloads))
    env.update({key: expand(value, variables) for key, value in recipe.get("env", {}).items()})
    if os.name == "nt" and variables["backend"] == "cuda":
        # GPU-free build hosts must be able to run --help before any CUDA driver call.
        env["_LINK_"] = (env.get("_LINK_", "") + " /DELAYLOAD:nvcuda.dll /DEFAULTLIB:delayimp.lib /IGNORE:4199").strip()
    if name.removesuffix("-cpu") in ("video", "wan") and os.name != "nt":
        prefix = str(ffmpeg)
        env["CMAKE_PREFIX_PATH"] = os.pathsep.join(filter(None, [prefix, env.get("CMAKE_PREFIX_PATH")]))
        env["PKG_CONFIG_PATH"] = os.pathsep.join(filter(None, [f"{prefix}/lib/pkgconfig", env.get("PKG_CONFIG_PATH")]))
        if variables.get("toolchain"):
            env["PKG_CONFIG_LIBDIR"] = f"{prefix}/lib/pkgconfig"
        # The local apt sysroot must not rewrite the absolute paths from the freshly built SDK.
        env.pop("PKG_CONFIG_SYSROOT_DIR", None)
    downloads.mkdir(parents=True, exist_ok=True)
    sdk_dirs = recipe.get("sdk_dirs", ["${sdk}"] if sdk_recipe.get("sdk") else [])
    sdk_revision = ""
    if sdk_recipe.get("sdk"):
        fingerprint = hashlib.sha256(json.dumps(sdk_recipe, sort_keys=True).encode())
        fingerprint.update(str(variables["arch"]).encode())
        if recipe.get("shared_ggml"):
            fingerprint.update((variables["ggml"] / ".release-sdk").read_bytes())
        for dependency in sorted((ROOT / "tools").glob("*")):
            if dependency.suffix == ".patch" or (dependency.name.startswith("build_") and dependency.is_file()):
                fingerprint.update(dependency.read_bytes())
        # Scripts and patches under models/ that the SDK steps read: a change to one must rebuild the SDK.
        steps = json.dumps(sdk_recipe)
        inputs = {ROOT / name for name in re.findall(r"models/[\w./-]+\.(?:sh|cmake)", steps)}
        if "build_ggml_tts_sdk.sh" in steps or "models/ggml_tts/" in steps:
            inputs.update((ROOT / "models" / "ggml_tts").glob("*.patch"))
            inputs.update((ROOT / "models" / "ggml_tts" / "shared_ggml").glob("*"))
        for source in sorted(path for path in inputs if path.is_file()):
            fingerprint.update(source.relative_to(ROOT).as_posix().encode())
            fingerprint.update(source.read_bytes())
        if engine := KITTEN_ENGINES.get(sdk_owner):  # SDKs built from the engines in models/
            for source in sorted(path for path in (ROOT / engine).rglob("*") if path.is_file()):
                fingerprint.update(source.relative_to(ROOT).as_posix().encode())
                fingerprint.update(source.read_bytes())
        for key in ("CUDAARCHS", "HIPARCHS", "NVCC_PREPEND_FLAGS", "HIPFLAGS", "MACOSX_DEPLOYMENT_TARGET",
                    "CC", "CXX", "ANDROID_NDK"):
            fingerprint.update(env.get(key, "").encode())
        stamp = sdk / ".release-sdk"
        sdk_revision = fingerprint.hexdigest()
        if not stamp.is_file() or stamp.read_text() != sdk_revision:
            for directory in (sdk, downloads, build.with_name(build.name + "-dep")):
                if directory.exists():
                    remove_sdk_cache(directory)
            sdk.mkdir(parents=True)
            downloads.mkdir()
            print(f"  {name:<14} building SDK", flush=True)
            for step in sdk_recipe["sdk"]:
                run(command(step), env, log)
            stamp.write_text(sdk_revision)

    if sys.platform.startswith("linux") and sdk_dirs:
        library_dirs = [
            str(Path(prefix) / subdir)
            for prefix in command(sdk_dirs)
            for subdir in ("lib", "lib64")
            if (Path(prefix) / subdir).is_dir()
        ]
        env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, [*library_dirs, env.get("LD_LIBRARY_PATH")]))

    print(f"  {name:<14} building runner", flush=True)
    cuda_arch = ([f"-DCMAKE_CUDA_ARCHITECTURES={variables['arch']}"] if variables["backend"] == "cuda" else [])
    vck_option = [f"-DMM_VCK_ROOT={vck}"] if vck and variables["backend"] in ("cuda", "rocm") else []
    configure = command(recipe["configure"]) + [
        f"-DMM_INSTALL_RUNNER={name}", "-DMM_BUILD_TESTS=OFF", "-DMM_BUILD_CLI=OFF",
        "-DMM_INSTALL_SDK_DIRS=" + ";".join(Path(directory).as_posix() for directory in command(sdk_dirs)),
    ] + cuda_arch + vck_option
    # CMake caches paths from find_library and find_package. Reset those when the release changes its SDKs.
    settings = [sdk_revision, *configure, *(env.get(key, "") for key in (
        "CC", "CXX", "CUDACXX", "CFLAGS", "CXXFLAGS", "LDFLAGS", "NVCC_PREPEND_FLAGS", "HIPFLAGS",
    ))]
    signature = hashlib.sha256(json.dumps(settings).encode()).hexdigest()
    configuration = build / ".release-config"
    if (build / "CMakeCache.txt").is_file() and (not configuration.is_file() or configuration.read_text() != signature):
        configure.append("--fresh")
    run(configure, env, log)
    configuration.write_text(signature)
    run(command(recipe["build"]), env, log)
    strip = ["--strip"] if sys.platform.startswith("linux") and not variables.get("toolchain") else []
    run(["cmake", "--install", build, "--config", "Release", "--prefix", stage,
         "--component", "MultimodalRunner", *strip], env, log)
    for library in recipe.get("drop_libraries", []):  # shared ggml backends this runner never runs an op on
        (stage / "libexec" / "multimodal" / name / library).unlink()
    if os.name == "nt" and name == "kokoro":
        run(["cmake", "--install", build, "--config", "Release", "--prefix", stage,
             "--component", "MultimodalHostRuntime"], env, log)
    if recipe.get("needs_armv8_2"):  # the CLI refuses this runner on a CPU without them (runner.cc)
        (stage / "libexec" / "multimodal" / name / "needs-armv8.2").touch()
    print(f"  {name:<14} installed", flush=True)
    if env.get("GITHUB_ACTIONS") == "true" and os.name != "nt":
        scratch = [build, build.with_name(build.name + "-dep")]
        if not any(item.get("sdk_owner") == sdk_owner for item in profile.values()):
            scratch.append(base)
        for directory in scratch:
            if directory.exists():
                shutil.rmtree(directory)


def build_cli(args, recipes, build_dir, stage, env):
    build = build_dir / "frontend"
    log = build_dir / "frontend.log"
    log.write_text("", encoding="utf-8")
    if not (ROOT / "tools/multimodal/main.cc").is_file() or not any((ROOT / "models/catalog").glob("*.json")):
        if args.preview:
            print("  multimodal     preview includes runners only (CLI or catalog source is absent)", flush=True)
            return
        raise ValueError("the multimodal CLI and model catalog are required for a release")
    if args.android:
        preset = "android"
        toolchain, deps = args.android
        flags = [f"-DCMAKE_TOOLCHAIN_FILE={toolchain}", "-DANDROID_STL=c++_shared", "-DANDROID_PLATFORM=android-29",
                 f"-DOPENSSL_ROOT_DIR={deps}", "-DOPENSSL_USE_STATIC_LIBS=ON"]
    else:
        preset = "windows-cpu" if os.name == "nt" else "cpu"
        flags = [
            expand(flag, {"root": ROOT})
            for flag in recipes["kokoro"]["configure"]
            if flag.startswith(("-DCMAKE_TOOLCHAIN_FILE=", "-DCMAKE_OSX_ARCHITECTURES=", "-DMM_CPU_ISA="))
        ]
    if args.backend == "cuda":  # the CLI gives a GPU older than the runners' code the CPU
        flags.append(f"-DCMAKE_CUDA_ARCHITECTURES={env['CUDAARCHS']}")
    run(["cmake", "--preset", preset, "-B", build, "-DMM_MODELS=stub", "-DMM_BUILD_TESTS=OFF",
         "-DMM_BUILD_SERVER=OFF", "-DMM_BUILD_CLI=ON", f"-DMM_MULTIMODAL_DEFAULT_BACKEND={args.backend}",
         f"-DMM_PACKAGE_VERSION={args.version}", *flags], env, log)
    run(["cmake", "--build", build, "--config", "Release", "--parallel",
         env["CMAKE_BUILD_PARALLEL_LEVEL"], "--target", "multimodal"], env, log)
    strip = ["--strip"] if sys.platform.startswith("linux") and not args.android else []
    run(["cmake", "--install", build, "--config", "Release", "--prefix", stage,
         "--component", "MultimodalCLI", *strip], env, log)
    print("  multimodal     installed", flush=True)


def prune_catalog(stage, runners):
    """Leave out the precisions and models that no packaged runner can run: the package offers only what it holds.
    Where the default of a device goes, the first precision left for that device takes its place."""
    packaged = {name.removesuffix("-cpu") for name, _, _ in runners}
    for path in (stage / "share" / "multimodal" / "catalog").glob("*.json"):
        model = json.loads(path.read_text(encoding="utf-8"))
        kept = {tag: entry for tag, entry in model["precisions"].items()
                if entry.get("runner", model["runner"]) in packaged}
        if not kept:
            path.unlink()
        elif len(kept) < len(model["precisions"]):
            for backend in {name for entry in model["precisions"].values() for name in entry["default_on"]}:
                able = [entry for entry in kept.values() if backend in entry["backends"]]
                if able and not any(backend in entry["default_on"] for entry in able):
                    able[0]["default_on"].append(backend)
            model["precisions"] = kept
            path.write_text(json.dumps(model, indent=1) + "\n", encoding="utf-8")


def package_models(runners, key):
    """What this package can run, as {model: {precision: runner}}, and each catalog name and alias as (model, precision)."""
    system = next(name for start, name in CATALOG_PLATFORMS.items() if key.startswith(start))
    served, backends = {}, {}
    for name, recipe, backend in runners:
        name = name.removesuffix("-cpu")
        served.setdefault(name, set()).update(recipe.get("models", ()))
        backends.setdefault(name, {"cpu"}).add(backend)  # a GPU build of a runner also runs on the processor
    if key.startswith("ios-"):  # the app is made from the Mac release's two sets of recipes, one recipe for each name
        platforms = json.loads((ROOT / "packaging/runners.json").read_text(encoding="utf-8"))["platforms"]
        for part in ("macos-arm64-metal", "macos-arm64-cpu"):
            for name in served.keys() & platforms[part].keys():
                served[name].update(platforms[part][name].get("models", ()))
    models, names = {}, {}
    for path in sorted((ROOT / "models" / "catalog").glob("*.json")):
        model = json.loads(path.read_text(encoding="utf-8"))
        identity = model["id"]
        names.update({alias: (identity, "") for alias in [identity, *model.get("aliases", [])]})
        for tag, entry in model["precisions"].items():
            names.update({alias: (identity, tag) for alias in entry.get("aliases", [])})
            runner = entry.get("runner", model["runner"])
            limits = dict(entry.get("backend_platforms", {}), cpu=entry.get("cpu_platforms"))
            if identity in served.get(runner, ()) and any(
                    not limits.get(backend) or system in limits[backend]
                    for backend in backends[runner] & set(entry["backends"])):
                models.setdefault(identity, {})[tag] = runner
    return models, names


def only_runners(runners, only, key):
    """The runners named by --only, each with its CPU fallback. A name is a runner; otherwise it is a catalog model, an
    alias or name:precision, and stands for the runners this package uses for it."""
    wanted = {name.strip() for name in only.split(",")} - {""}
    models, names = package_models(runners, key)

    def meant(name):
        model, _, precision = name.partition(":")
        model, implied = names.get(model, (model, ""))
        return model, precision or implied

    packaged = dict.fromkeys(name.removesuffix("-cpu") for name, _, _ in runners)
    # A runner that can run no model here would make a package of no use.
    usable = {runner for held in models.values() for runner in held.values()}
    choices = [name for name in packaged if name in usable]
    # Preserve the Wan2.2 alias when the native Wan2.1 runner has the same name.
    if "wan" in choices and names.get("wan") == ("wan2.2-ti2v-5b", ""):
        choices.remove("wan")
    chosen, unknown, held_there = set(), [], []
    for name in sorted(wanted):
        if name in choices:
            chosen.add(name)
            continue
        model, precision = meant(name)
        held = models.get(model, {})
        found = {held[tag] for tag in held if tag == precision or not precision}
        if not found:
            unknown.append(name)
            if held:
                held_there.append(f"\n{model} has these precisions there: {', '.join(held)}")
        chosen |= found
    if not wanted or unknown:
        known = wanted and all(name in packaged or name.partition(":")[0] in names for name in unknown)
        problem = f"{', '.join(unknown)} cannot run from a {key} package" if known else (
            f"unknown runner or model {', '.join(unknown) or '(none)'} for {key}")
        raise ValueError(f"{problem}\n"
                         f"hint: choose from {', '.join(choices)}\nor a model: {', '.join(models)}{''.join(held_there)}")
    return [runner for runner in runners if runner[0].removesuffix("-cpu") in chosen]


def ios_runners(profiles):
    """The runners of the iPhone app: the Mac release's, without those marked "iphone": false."""
    metal, cpu = profiles["macos-arm64-metal"], profiles["macos-arm64-cpu"]
    return [(name, metal.get(name, cpu.get(name)), "metal" if name in metal else "cpu")
            for name in dict.fromkeys([*metal, *cpu])
            if metal.get(name, {}).get("iphone", True) and cpu.get(name, {}).get("iphone", True)]


def needs_espeak(runners):
    return any(name.removesuffix("-cpu") in ESPEAK_RUNNERS for name, _, _ in runners)


def archive_basename(version, key, runners, kitten, only):
    """A smaller package never takes the full package's name."""
    ending = "-kitten" if kitten else ""
    if only is not None:
        ending = "-" + "+".join(sorted({name.removesuffix("-cpu") for name, _, _ in runners}))
    return f"multimodal-{version}-{key}{ending}"


def check_cli(stage, env, log):
    cli = stage / "bin" / ("multimodal.exe" if os.name == "nt" else "multimodal")
    if cli.is_file():
        run([cli, "list"], env, log)
        print("  multimodal     passed installed list", flush=True)


def bundle_windows_ggml(runtime, runners):
    """Store one set of ggml DLLs per backend in ZIP archives."""
    root = runtime.parent
    groups = {}
    for name, recipe, backend in runners:
        if not recipe.get("shared_ggml"):
            continue
        common = runtime / "ggml" / backend
        common.mkdir(parents=True, exist_ok=True)
        libraries = sorted((root / name).glob("ggml*.dll"))
        if not any(path.name == "ggml.dll" for path in libraries):
            raise ValueError(f"{name} did not install its ggml runtime")
        for library in libraries:
            target = common / library.name
            if not target.exists():
                library.replace(target)
                continue
            with library.open("rb") as candidate, target.open("rb") as shared:
                if sha256_stream(candidate) != sha256_stream(shared):
                    raise ValueError(f"{name} and {backend} use different {library.name} builds")
            library.unlink()
        groups.setdefault(common, []).append(name)
    for common, names in groups.items():
        (common / "runners.txt").write_text("\n".join(names) + "\n", encoding="ascii")


# Windows looks in System32 before PATH, and an older Microsoft C++ runtime there crashes our programs, so each runner
# keeps this runtime beside its executable.
MICROSOFT_RUNTIME = ("concrt140", "msvcp140", "vcomp140", "vcruntime140")
# Keep the C++ and VC runtime families together. The concurrency and OpenMP add-ons
# are standalone libraries and only their referenced copies are necessary.
OPTIONAL_MICROSOFT_RUNTIME = {"concrt140.dll", "vcomp140.dll"}
# VieNeu's CUDA runner loads these by name, and from its own folder only.
WINDOWS_DLLS_BESIDE_RUNNER = {"sea_g2p_rs.dll", "soxr.dll"}


def prune_windows_runtime(runtime, runners, cuda_files):
    """Remove unused copies of the standalone concurrency and OpenMP runtimes."""
    savings = 0
    references = {}
    for name, _, backend in runners:
        folder = runtime.parent / name
        redist = {path.name.lower(): path for path in folder.glob("*.dll")
                  if path.name.lower() in OPTIONAL_MICROSOFT_RUNTIME}
        if not redist:
            continue
        files = [path for path in folder.rglob("*") if path.is_file() and path.suffix.lower() in (".dll", ".exe")
                 and path not in redist.values()]
        if backend == "cuda":
            files.extend(cuda_files)
        candidates = frozenset(redist)
        needed = set()
        # Complete dependency discovery before allowing any staged file to be removed.
        # Every remaining CRT DLL is scanned too, including forwarded exports.
        try:
            while files:
                path = files.pop()
                key = (path, candidates)
                if key not in references:
                    references[key] = windows_dll_references(path, candidates)
                added = candidates.intersection(references[key]) - needed
                needed.update(added)
                files.extend(redist[library] for library in added)
        except (OSError, ValueError, StopIteration, struct.error) as error:
            print(f"  {name:<14} retained its full Microsoft runtime ({error})", flush=True)
            continue
        for library in sorted(candidates - needed):
            path = redist[library]
            savings += path.stat().st_size
            path.unlink()
    return savings


def bundle_duplicate_windows_dlls(runtime, runners):
    groups = {}
    for name, _, _ in runners:
        for dll in sorted((runtime.parent / name).glob("*.dll")):
            library = dll.name.casefold()
            if library.startswith(MICROSOFT_RUNTIME) or library in WINDOWS_DLLS_BESIDE_RUNNER:
                continue
            groups.setdefault((library, dll.stat().st_size), []).append(dll)
    manifests = {}
    group_number = 0
    for files in groups.values():
        if len(files) < 2:
            continue
        matches = {}
        for dll in files:
            with dll.open("rb") as stream:
                matches.setdefault(sha256_stream(stream), []).append(dll)
        for copies in matches.values():
            if len(copies) < 2:
                continue
            group_number += 1
            target = runtime / "dlls" / str(group_number) / copies[0].name
            target.parent.mkdir(parents=True, exist_ok=True)
            copies[0].replace(target)
            for duplicate in copies[1:]:
                duplicate.unlink()
            for dll in copies:
                manifests.setdefault(dll.parent, []).append(target.relative_to(runtime / "dlls").as_posix())
    for directory, libraries in manifests.items():
        path = directory / "shared-dlls.txt"
        existing = path.read_text(encoding="ascii").splitlines() if path.is_file() else []
        path.write_text("\n".join(sorted(set(existing).union(libraries))) + "\n", encoding="ascii")


def bundle_windows_shared_dlls(stage, runtime, runners):
    # Reuse the bin copy before moving matching video runner DLLs into runtime/dlls.
    bundle_video_ffmpeg_from_bin(stage, runners)
    bundle_duplicate_windows_dlls(runtime, runners)


def check_arm_baseline(library):
    """A Raspberry Pi 5 has no SVE, i8mm or BF16: a library that needs one stops there.

    BFDOT passes only inside the BF16 kernels of tools/ggml_arm_bf16_runtime.patch, which ask the CPU before they
    run it. A library without symbol names fails this check instead of slipping through."""
    forbidden = re.compile(r"\bz\d+\.[bhsd]\b|\t(ptrue|[su]+mmla|usdot|bfdot|bfmmla|bfmlal[bt]|bfcvt(n2?)?)\b")
    symbol, found = "", None
    with subprocess.Popen(["objdump", "-d", "-C", "--no-show-raw-insn", library], stdout=subprocess.PIPE, text=True) as objdump:
        for line in objdump.stdout:
            if line.endswith(">:\n"):
                symbol = line
                continue
            match = forbidden.search(line)
            if match and not (match.group(1) == "bfdot" and re.search(r"ggml_vec_dot_bf16|ggml_arm_bf16x8", symbol)):
                found = line
                break
    if found:
        raise ValueError(f"{library.name} holds SVE, i8mm or BF16 instructions: {' '.join(found.split())}\n"
                         "hint: lower the Arm architecture in the runner's recipe")
    if objdump.returncode:
        raise ValueError(f"objdump could not read {library.name}")


def check_installed(stage, runners, clean_env, log, build_dir, windows_cuda, runtime):
    ffmpeg_bin = stage / "bin" / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg")
    run([ffmpeg_bin, "-L"], clean_env, log)
    if not re.search(r"GNU\s+Lesser\s+General\s+Public\s+License", log.read_text(errors="replace")):
        raise ValueError("the packaged FFmpeg must be LGPL\nhint: rebuild with GPL features disabled")
    run([ffmpeg_bin, "-hide_banner", "-encoders"], clean_env, log)
    if not re.search(r"^\s*V\S+\s+libopenh264\s", log.read_text(errors="replace"), re.MULTILINE):
        raise ValueError("the packaged FFmpeg is missing the OpenH264 encoder\nhint: rebuild FFmpeg with libopenh264 enabled")
    if os.name != "nt":  # Windows records the microphone without FFmpeg, so its FFmpeg reads no devices
        run([ffmpeg_bin, "-hide_banner", "-devices"], clean_env, log)
        devices = log.read_text(errors="replace")
        microphones = ["avfoundation"] if platform.system() == "Darwin" else ["pulse", "alsa"]
        if missing := [name for name in microphones if not re.search(rf"^\s*D[ .Ed]*{name}\s", devices, re.MULTILINE)]:
            raise ValueError(f"the packaged FFmpeg cannot read a microphone: no {', '.join(missing)}\nhint: enable these devices")
        check_cli(stage, clean_env, build_dir / "frontend.log")
    for name, recipe, backend in runners:
        server = stage / "libexec" / "multimodal" / name / ("multimodal-server.exe" if os.name == "nt" else "multimodal-server")
        runner_env = dict(clean_env)
        paths = []
        uses_bin_dlls = False
        shared = server.parent / "shared-dlls.txt"
        if shared.is_file():
            for entry in shared.read_text(encoding="ascii").splitlines():
                if re.fullmatch(r"bin/[A-Za-z0-9_][A-Za-z0-9._+-]*(?i:\.dll)", entry):
                    uses_bin_dlls = True
                elif re.fullmatch(r"[1-9][0-9]*/[A-Za-z0-9_][A-Za-z0-9._+-]*(?i:\.dll)", entry):
                    paths.append(str((runtime / "dlls" / entry).parent))
                else:
                    raise ValueError(f"{name} has an invalid shared DLL path: {entry}")
        if os.name == "nt" and recipe.get("shared_ggml"):
            paths.append(str(runtime / "ggml" / backend))
        if windows_cuda or paths:
            paths.append(str(runtime))
        if uses_bin_dlls:
            paths.append(str(stage / "bin"))
        paths.append(runner_env["PATH"])
        runner_env["PATH"] = os.pathsep.join(paths)
        library = server.parent / "libaudiocpp.so"
        if platform.machine() == "aarch64" and library.is_file():
            check_arm_baseline(library)
        run([server, "--help"], runner_env, build_dir / f"{name}.log", runner_help=True)
        if name.startswith("gguf-asr") and backend == "cpu":
            library = next(server.parent.rglob("speech.dll" if os.name == "nt" else "libspeech.*"))
            if platform.machine() == "aarch64":
                check_arm_baseline(library)
            run([sys.executable, ROOT / "tools" / "check_speech_weight_types.py", library, *recipe["models"]],
                runner_env, build_dir / f"{name}.log")
        print(f"  {name:<14} passed installed --help", flush=True)


def runtime_notes(backend, host, arch):
    notes = []
    if backend == "cuda":
        cuda = "13.0" if host == "windows-x64" else "12.8"
        targets = [a.removesuffix("-real") for a in arch.split(";") if not a.endswith("-virtual")]
        notes.append(f"CUDA requires an NVIDIA driver compatible with CUDA {cuda}. SDK builds target sm_{', sm_'.join(targets)}.")
        notes.append("For a manually extracted archive, extract its CUDA runtime archive to the same directory "
                     "if the compatible CUDA libraries are unavailable on the system.")
        if host == "windows-x64":
            notes.append(r"For a manually extracted archive, add its libexec\multimodal\runtime directory to PATH.")
    if backend == "rocm":
        notes.append(f"ROCm targets {arch.replace(';', ', ')} and requires the AMDGPU driver and access to /dev/kfd. "
                     "On WSL2 install ROCDXG and set HSA_ENABLE_DXG_DETECTION=1.")
    return "\n".join(notes) + "\n" if notes else ""


def split_cuda_runtime(stage, companion, paths):
    """Move the vendor files into an overlay with the same installed paths."""
    common = paths[0].parent
    names = {path.name if os.name == "nt" else
             subprocess.check_output(["patchelf", "--print-soname", path], text=True).strip() or path.name
             for path in paths if not path.is_symlink()}
    # Check the runtime's toolkit version in addition to the library names. A CUDA major alone is too broad.
    version = "13000" if os.name == "nt" else "12080"
    (common / "cuda-libraries.txt").write_text("\n".join([version, *sorted(names)]) + "\n", encoding="ascii")
    destination = companion / common.relative_to(stage)
    destination.mkdir(parents=True)
    for path in paths:
        path.replace(destination / path.name)
    licences = Path("share/licenses/nvidia")
    (companion / licences.parent).mkdir(parents=True)
    (stage / licences).replace(companion / licences)


def archive_release(output, name, stage, windows, backend, jobs, quick=False):
    if windows:
        path = output / f"{name}.zip"
        started = time.monotonic()
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
            for member in sorted(stage.rglob("*")):
                archive.write(member, member.relative_to(stage).as_posix())
            largest = sorted(
                (entry for entry in archive.infolist() if not entry.is_dir()),
                key=lambda entry: entry.compress_size, reverse=True,
            )[:12]
        print(f"  zip level 9   {path.name} took {time.monotonic() - started:.2f} s", flush=True)
        for entry in largest:
            print(f"    {entry.compress_size:>12,} B compressed / {entry.file_size:>12,} B {entry.filename}",
                  flush=True)
        return [path]
    if quick:  # for a package installed right where it was built: one archive, compressed lightly
        gzip = output / f"{name}.tar.gz"
        with tarfile.open(gzip, "w:gz", compresslevel=1) as archive:
            archive.add(stage, arcname=".")
        return [gzip]
    gzip = Path(shutil.make_archive(str(output / name), "gztar", stage))
    if not shutil.which("xz"):
        return [gzip, Path(shutil.make_archive(str(output / name), "xztar", stage))]
    # Use the larger dictionary for desktop CPU archives and the shared CUDA runtime, which is built once per release.
    gpu = backend in ("cuda", "rocm") and not name.endswith("-runtime")
    preset, threads = ("-3", jobs) if gpu else ("-9e", min(jobs, 2))
    xz = output / f"{name}.tar.xz"
    with xz.open("wb") as stream, subprocess.Popen(
        ["xz", preset, f"-T{threads}"], stdin=subprocess.PIPE, stdout=stream,
    ) as compress:
        with tarfile.open(fileobj=compress.stdin, mode="w|") as archive:
            archive.add(stage, arcname=".")
        compress.stdin.close()
        if compress.wait():
            raise ValueError(f"could not compress {xz.name}")
    return [gzip, xz]


PORTABLE_CC = """#!/bin/sh
# Release builds must run on any x86-64-v3 (AVX2/FMA) CPU, not only on the build host. Some runner SDKs default to
# -march=native, which on an AVX-512 build host emits EVEX code that dies with SIGILL on AVX2-only CPUs. Rewrite it.
name=${0##*/}
real=$(PATH="$MM_REAL_PATH" command -v "$name") || { echo "$name: not found" >&2; exit 127; }
n=$#
while [ "$n" -gt 0 ]; do
  arg=$1; shift; n=$((n - 1))
  case $arg in
    -march=native) arg=-march=x86-64-v3 ;;
    -mtune=native) arg=-mtune=generic ;;
  esac
  set -- "$@" "$arg"
done
exec "$real" "$@"
"""


def portable_compilers(env, directory):
    """Put x86-64-v3 compiler wrappers first on PATH (Linux x86-64 release builds only)."""
    directory.mkdir(parents=True, exist_ok=True)
    for name in ("cc", "c++", "gcc", "g++", "clang", "clang++"):
        wrapper = directory / name
        wrapper.write_text(PORTABLE_CC, encoding="utf-8")
        wrapper.chmod(0o755)
    env["MM_REAL_PATH"] = env["PATH"]
    env["PATH"] = os.pathsep.join([str(directory), env["PATH"]])


PARTS_MANIFEST = "runner-parts.json"


def head_commit():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def stage_paths(stage):
    """Every file, link and directory under the stage: relative POSIX path -> (mode, size, mtime)."""
    found = {}
    for directory, subdirs, files in os.walk(stage):
        for name in [*subdirs, *files]:
            path = Path(directory) / name
            status = path.lstat()
            found[path.relative_to(stage).as_posix()] = (status.st_mode, status.st_size, status.st_mtime_ns)
    return found


def write_runner_parts(stage, before, built, archive, key):
    """Archive everything the built runners installed or replaced in the stage, for --assemble."""
    server = "multimodal-server.exe" if os.name == "nt" else "multimodal-server"
    runner_dirs = [stage / "libexec" / "multimodal" / name for name, _, _ in built]
    for directory in runner_dirs:
        if not (directory / server).is_file():
            raise ValueError(f"{directory.name} did not install {server}")
    if os.name != "nt":
        link_duplicate_libraries(runner_dirs)
    installed = sorted(path for path, status in stage_paths(stage).items() if before.get(path) != status)
    manifest = {"key": key, "commit": head_commit(), "runners": {name: backend for name, _, backend in built}}
    data = (json.dumps(manifest, indent=2) + "\n").encode()
    archive.parent.mkdir(parents=True, exist_ok=True)
    pending = archive.with_name(archive.name + ".part")
    with tarfile.open(pending, "w") as parts:
        info = tarfile.TarInfo(PARTS_MANIFEST)
        info.size = len(data)
        info.mode = 0o644
        parts.addfile(info, io.BytesIO(data))
        for path in installed:
            parts.add(stage / path, arcname=path, recursive=False)
    pending.replace(archive)


def unpack_runner_parts(directory, stage, key, fallback, runners, left_out=()):
    """Install the files from every runner-parts-*.tar under directory into the stage, in runner order (later
    files replace earlier ones, as successive runner installs do), renaming CPU fallback runners. The runners in
    left_out are the full package's that this smaller one goes without."""
    expected = {name: backend for name, _, backend in runners}
    order = {name: index for index, (name, _, _) in enumerate(runners)}
    archives = sorted(directory.rglob("runner-parts-*.tar"))
    if not archives:
        raise ValueError(f"no runner-parts-*.tar under {directory}")
    commit = head_commit()
    found = {}
    plans = []
    for path in archives:
        with tarfile.open(path) as parts:
            manifest = json.loads(parts.extractfile(PARTS_MANIFEST).read())
        if manifest["key"] not in (key, fallback):
            raise ValueError(f"{path.name} holds {manifest['key']} runners, not {key}"
                             + (f" or its {fallback} fallbacks" if fallback else ""))
        if manifest["commit"] != commit:
            raise ValueError(f"{path.name} was built from {manifest['commit'][:12]}, not {commit[:12]}")
        targets = {}
        for name, backend in manifest["runners"].items():
            target = name
            if manifest["key"] != key and expected.get(name + "-cpu") == "cpu":
                target = name + "-cpu"
            if target in left_out:
                continue
            if expected.get(target) != backend:
                raise ValueError(f"{path.name} holds a {backend} {name} runner that {key} does not package")
            if target in found:
                raise ValueError(f"{target} is in both {found[target]} and {path.name}")
            found[target] = path.name
            targets[name] = target
        if targets:
            skipped = manifest["runners"].keys() - targets.keys()
            plans.append((min(order[target] for target in targets.values()), path, targets, skipped))
    missing = [name for name in expected if name not in found]
    if missing:
        raise ValueError(f"no runner parts for {', '.join(missing)}\nhint: build them with --runners and put the "
                         f"runner-parts-*.tar files under {directory}")
    for _, path, targets, skipped in sorted(plans, key=lambda plan: plan[0]):
        with tarfile.open(path) as parts, tempfile.TemporaryDirectory(prefix="parts-", dir=stage.parent) as scratch:
            if hasattr(tarfile, "tar_filter"):
                parts.extractall(scratch, filter="tar")
            else:
                parts.extractall(scratch)
            for member in parts.getmembers():
                if member.isdir() or member.name == PARTS_MANIFEST:
                    continue
                relative = Path(member.name)
                if relative.parts[:2] == ("libexec", "multimodal"):
                    if relative.parts[2] in skipped:
                        continue
                    if relative.parts[2] in targets:
                        relative = Path("libexec", "multimodal", targets[relative.parts[2]], *relative.parts[3:])
                destination = stage / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                if destination.is_symlink() or destination.exists():
                    destination.unlink()
                os.replace(Path(scratch) / member.name, destination)
        for name, target in targets.items():
            print(f"  {target:<14} unpacked from {path.name}", flush=True)


def package_ios(args, profiles):
    """Build the iPhone runner app: one app for every runner, or only the ones --only names."""
    if args.backend != "metal":
        raise ValueError("ios-arm64 is built for Metal and the CPU together\nhint: pass metal as the backend")
    if args.runners is not None or args.assemble or args.export_runners or args.glibc_floor or args.vck_sdk or args.vck_only:
        raise ValueError("ios-arm64 is built as one app\nhint: pass only --only or --kitten")
    if platform.system() != "Darwin":
        raise ValueError("ios-arm64 requires a macOS host with Xcode")
    runners = ios_runners(profiles)
    if args.kitten:
        runners = [runner for runner in runners if runner[0] in KITTEN_RUNNERS]
    if args.only is not None:
        runners = only_runners(runners, args.only, "ios-arm64-metal")
    build_dir = ROOT / "build" / "packaging" / "ios-arm64-metal"
    subprocess.run(["bash", ROOT / "tools" / "package_ios_release.sh", build_dir, *(name for name, _, _ in runners)],
                   cwd=ROOT, check=True)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    # The CLI reads the description beside the app under the app's own name.
    basename = archive_basename(args.version, "ios-arm64", runners, args.kitten, args.only)
    entries = []
    for suffix in (".ipa", ".json"):
        archive = out / (basename + suffix)
        shutil.copy2(build_dir / f"MultimodalRunner{suffix}", archive)
        with archive.open("rb") as stream:
            entries.append(f"{sha256_stream(stream)}  {archive.name}\n")
        print(f"Wrote {archive.name} ({archive.stat().st_size:,} bytes)", flush=True)
    (out / "SHA256SUMS").write_text("".join(entries), encoding="ascii")


def package(args):
    android = args.platform == "android-arm64"
    if android and args.backend != "cpu":
        raise ValueError("android-arm64 packages are CPU only\nhint: pass cpu as the backend")
    if android and args.runners is not None:
        raise ValueError("android-arm64 is built as one package\nhint: drop --runners")
    if args.only is not None and (args.assemble or args.export_runners):  # its parts would take a full export's name
        raise ValueError("--only cannot be used with --assemble or --export-runners\nhint: drop one of them")
    # Android has one package per ABI, named without a backend: multimodal-VERSION-android-arm64.tar.gz.
    key = args.platform if android else f"{args.platform}-{args.backend}"
    manifest = json.loads((ROOT / "packaging/runners.json").read_text())
    profiles = manifest["platforms"]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._+-]*", args.version):
        raise ValueError("version must use letters, digits, dots, hyphens, underscores or plus signs")
    if args.platform == "ios-arm64":
        return package_ios(args, profiles)
    if key not in profiles:
        raise ValueError(f"unsupported package {key}\nhint: choose from {', '.join(profiles)}")
    systems = {"linux-x64": "Linux", "linux-arm64": "Linux", "macos-arm64": "Darwin", "windows-x64": "Windows",
               "android-arm64": "Linux"}
    machine = {"linux-x64": ("x86_64", "AMD64"), "linux-arm64": ("aarch64", "arm64"),
               "macos-arm64": ("arm64",), "windows-x64": ("AMD64", "x86_64"), "android-arm64": ("x86_64", "AMD64")}
    if systems[args.platform] != platform.system() or platform.machine() not in machine[args.platform]:
        host = "Linux x86-64 cross-compilation" if android else f"native {args.platform} build"
        raise ValueError(f"{key} requires a {host} host")

    runners = [(name, recipe, args.backend) for name, recipe in profiles[key].items()]
    fallback = manifest["cpu_fallbacks"].get(key)
    if fallback:
        for name, recipe in profiles[fallback].items():
            runners.append((name + "-cpu" if name in profiles[key] else name, recipe, "cpu"))
    left_out = []
    if args.kitten:
        left_out = [name for name, _, _ in runners if name.removesuffix("-cpu") not in KITTEN_RUNNERS]
        runners = [runner for runner in runners if runner[0] not in left_out]
    if args.only is not None:
        # install.sh builds for this computer and names its AMD GPUs; a release is built for every GPU.
        runners = only_runners(runners, args.only, key)
        if key == "windows-x64-cuda" and not any(backend == "cuda" for _, _, backend in runners):
            # Match the installer's CPU selection, including the CLI default and archive name.
            args = argparse.Namespace(**(vars(args) | {"backend": "cpu"}))
            key, fallback = "windows-x64-cpu", None
    if args.check_only:  # what install.sh asks before it installs anything: nothing is written
        print(", ".join(dict.fromkeys(name.removesuffix("-cpu") for name, _, _ in runners)))
        return

    cache_home = ROOT / ".mmhome"
    cache = cache_home / "packaging" / key
    cache.mkdir(parents=True, exist_ok=True)
    build_dir = ROOT / "build" / "packaging" / key
    build_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, MULTIMODAL_HOME=str(cache_home), CARGO_HOME=str(cache_home / "packaging" / "cargo"),
               CARGO_BUILD_JOBS="1")
    jobs = int(env.get("CMAKE_BUILD_PARALLEL_LEVEL", "3"))
    if jobs < 1:
        raise ValueError("CMAKE_BUILD_PARALLEL_LEVEL must be a positive integer")
    env["CMAKE_BUILD_PARALLEL_LEVEL"] = str(jobs)
    if args.platform == "linux-x64":
        portable_compilers(env, build_dir / "portable-cc")
    # Retain shipped machine code and one PTX target that can also JIT on parts between sm_100 and sm_120.
    cuda_arch = "89" if args.platform == "windows-x64" else "75-real;80-real;86-real;89-real;90-real;100-real;120-real;100-virtual"
    if args.backend == "cuda":
        # Keep CUDA 12's default fatbinary codec so older compatible drivers can load the kernels.
        compress = "-Xfatbin=-compress-all"
        if args.platform == "windows-x64":
            compress += " --compress-mode=size"
        env["NVCC_PREPEND_FLAGS"] = f'{env.get("NVCC_PREPEND_FLAGS", "")} {compress}'.strip()
        env.setdefault("CUDAARCHS", cuda_arch)
    presets = json.loads((ROOT / "CMakePresets.json").read_text())["configurePresets"]
    rocm_preset = next(preset for preset in presets if preset["name"] == "rocm")
    rocm_arch = env.setdefault("HIPARCHS", rocm_preset["cacheVariables"]["CMAKE_HIP_ARCHITECTURES"])
    if args.backend == "rocm":
        env["HIPFLAGS"] = f'{env.get("HIPFLAGS", "")} --offload-compress'.strip()
        # With that option ccache's direct mode records no headers (clang preprocesses into a compressed bundle), and would
        # serve an object made with an older header.
        env["CCACHE_NODIRECT"] = "1"
    arch = {"cuda": env.get("CUDAARCHS", cuda_arch), "rocm": rocm_arch}
    variables = dict(root=ROOT, platform=args.platform, backend=args.backend, arch=arch.get(args.backend, ""), jobs=jobs, python=sys.executable)
    args.android = None
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    linux_gpu = args.platform == "linux-x64" and args.backend in ("cuda", "rocm")
    if (args.vck_only or args.vck_sdk) and not linux_gpu:
        raise ValueError("the shared GPU kernel SDK is for Linux CUDA and ROCm release builds")
    if args.vck_only:
        build_vck_sdk(args.backend, variables["arch"], build_dir, out, env, jobs)
        return
    to_build = runners
    if args.assemble:
        to_build = []
    elif args.runners is not None:
        wanted = [name for name in args.runners.split(",") if name]
        unknown = sorted(set(wanted) - {name for name, _, _ in runners})
        if not wanted or unknown:
            raise ValueError(f"unknown runner {', '.join(unknown) or '(none)'} for {key}\n"
                             f"hint: choose from {', '.join(name for name, _, _ in runners)}")
        to_build = [runner for runner in runners if runner[0] in wanted]
    vck = None
    if linux_gpu and any(backend == args.backend for _, _, backend in to_build):
        if args.vck_sdk:
            vck = args.vck_sdk.resolve()
            if not (vck / "lib" / "libvck.so").is_file():
                raise ValueError(f"missing libvck.so under {vck}/lib")
        else:
            vck = cache / "vck-sdk"
            build_vck_sdk(args.backend, variables["arch"], build_dir, vck, env, jobs)
    if args.assemble:
        print(f"Assembling {key} from runner parts in {args.assemble}", flush=True)
    elif args.runners is not None:
        print(f"Building {key} runners {', '.join(name for name, _, _ in to_build)} ({jobs} build jobs)", flush=True)
    else:
        print(f"Packaging {key} ({jobs} build jobs)", flush=True)
    with tempfile.TemporaryDirectory(prefix="stage-", dir=build_dir) as working:
        stage = Path(working)
        log = build_dir / "runtime.log"
        log.write_text("", encoding="utf-8")
        runtime_sources = cache_home / "packaging" / "runtime-sources"
        cuda_files = []
        if android:
            import package_android

            print("  android        building OpenSSL, libpng and ICU for arm64", flush=True)
            toolchain, deps = package_android.prepare_dependencies(cache / "android", run, env, log)
            args.android = (toolchain, deps)
            variables.update(toolchain=toolchain, deps=deps, ndk=env["ANDROID_NDK"])
            env["MM_PACKAGE_STRIP"] = str(package_android.llvm(Path(env["ANDROID_NDK"])) / "bin" / "llvm-strip")
            print("  runtimes       preparing eSpeak NG and LGPL FFmpeg for arm64", flush=True)
            ffmpeg = package_android.prepare_runtimes(cache / "android", stage, run, env, log, toolchain,
                                                      with_espeak=needs_espeak(runners))
        elif args.runners is not None:
            # Runner parts carry only what the runners install; FFmpeg is built here only to link the video runner.
            # On Windows that links vcpkg's FFmpeg.
            ffmpeg = None
            if os.name != "nt" and any(name.removesuffix("-cpu") in ("video", "wan") for name, _, _ in to_build):
                print("  runtimes       preparing LGPL FFmpeg for the video runners", flush=True)
                ffmpeg = prepare_runtimes(runtime_sources, stage / ".runtime", run, env, log)
                shutil.rmtree(stage / ".runtime")
        else:
            print("  runtimes       preparing eSpeak NG and LGPL FFmpeg", flush=True)
            ffmpeg = prepare_runtimes(runtime_sources, stage, run, env, log, with_espeak=needs_espeak(runners))
        before_runners = stage_paths(stage)
        clean_env = dict(env)
        clean_env.pop("LD_LIBRARY_PATH", None)
        clean_env.pop("DYLD_LIBRARY_PATH", None)
        if os.name == "nt" and args.runners is None:
            clean_env["PATH"] = str(Path(env["SYSTEMROOT"]) / "System32")
            build_cli(args, profiles[key], build_dir, stage, env)
            check_cli(stage, clean_env, build_dir / "frontend.log")
            before_runners = stage_paths(stage)
        failures = []
        if args.assemble:
            unpack_runner_parts(args.assemble.resolve(), stage, key, fallback, runners, left_out)
        for name, recipe, backend in to_build:
            runner_variables = dict(variables, backend=backend, arch=arch.get(backend, ""))
            runner_cache = cache / "cpu" if args.backend != "cpu" and backend == "cpu" else cache
            runner_env = env
            profile_key = key if backend == args.backend else fallback
            runner_profile = profiles[profile_key]
            ggml_profile = manifest["ggml_sdk"][profile_key]
            previous = build_dir / f"{name}.log"
            if jobs > 1 and previous.is_file() and KILLED.search("\n".join(previous.read_text(errors="replace").splitlines()[-16:])):
                previous.replace(build_dir / f"{name}-killed.log")
                print(f"  {name:<14} previous compiler was killed. Retrying with one job.", flush=True)
                runner_variables["jobs"] = 1
                runner_env = dict(env, CMAKE_BUILD_PARALLEL_LEVEL="1")
            try:
                try:
                    build_runner(name, recipe, runner_profile, build_dir, runner_cache, runner_variables,
                                 stage, runner_env, ffmpeg, ggml_profile, vck)
                except BuildKilled:
                    if runner_variables["jobs"] == 1:
                        raise
                    (build_dir / f"{name}.log").rename(build_dir / f"{name}-killed.log")
                    print(f"  {name:<14} compiler was killed. Retrying with one job.", flush=True)
                    build_runner(name, recipe, runner_profile, build_dir, runner_cache, dict(runner_variables, jobs=1), stage,
                                 dict(env, CMAKE_BUILD_PARALLEL_LEVEL="1"), ffmpeg, ggml_profile, vck)
            except (OSError, ValueError) as error:
                failures.append(name)
                print(f"error: {name} could not be packaged\n{error}", file=sys.stderr, flush=True)
        if failures:
            raise ValueError(f"{len(failures)} runners failed: {', '.join(failures)}\nhint: see logs in {build_dir}")
        if to_build and (args.runners is not None or args.export_runners):
            parts = out if args.runners is not None else args.export_runners.resolve()
            suffix = "" if to_build is runners else "-" + "+".join(name for name, _, _ in to_build)
            parts_archive = parts / f"runner-parts-{key}{suffix}.tar"
            write_runner_parts(stage, before_runners, to_build, parts_archive, key)
            print(f"Wrote {parts_archive.name} ({parts_archive.stat().st_size:,} bytes)", flush=True)
            if args.runners is not None:
                return
        if os.name != "nt":
            build_cli(args, profiles[key], build_dir, stage, env)
        if args.kitten or args.only is not None:
            prune_catalog(stage, runners)
        print("  runtimes       staging shared libraries and checking installed binaries", flush=True)
        if android:
            # Phone binaries cannot run on the build host: check every NEEDED library resolves inside the package.
            package_android.bundle_release(stage, Path(env["ANDROID_NDK"]), run, env, log)
        else:
            # The Kitten runners link only the CUDA runtime and cuBLAS; staging stops at a library that is missing.
            cuda_files = bundle_release(stage, cache_home / "packaging", args.backend, run, env, log,
                                        cuda_extras=not args.kitten)
        runtime = stage / "libexec" / "multimodal" / "runtime"
        windows_cuda = os.name == "nt" and args.backend == "cuda"
        if os.name == "nt":
            savings = prune_windows_runtime(runtime, runners, cuda_files)
            print(f"  windows        removed {savings:,} staged bytes of unreferenced Microsoft runtime DLLs", flush=True)
            bundle_windows_ggml(runtime, runners)
            bundle_windows_shared_dlls(stage, runtime, runners)
        if args.backend == "cuda":
            gpu_runners = [name for name, _, backend in runners if backend == "cuda"]
            (runtime / "cuda-runners.txt").write_text("\n".join(gpu_runners) + "\n", encoding="ascii")
        if not android:  # phone binaries cannot run here; FFmpeg's LGPL configuration was checked when it was built
            check_installed(stage, runners, clean_env, log, build_dir, windows_cuda, runtime)
        if not android and not args.kitten:  # the tool that reaches an iPhone is a fifth of a --kitten download
            app_url = None
            if args.preview or env.get("GITHUB_REF_TYPE") == "tag":
                app_url = (f"https://github.com/KittenML/multimodal.cpp/releases/download/{args.version}/"
                           f"multimodal-{args.version}-ios-arm64.ipa")
            stage_iphone(stage, args.platform, cache_home / "packaging" / "iphone", app_url)
        shutil.copy2(ROOT / "LICENSE", stage)
        shutil.copy2(ROOT / "NOTICE", stage)
        font = stage / "share" / "licenses" / "figtree"
        font.mkdir(parents=True)
        shutil.copy2(ROOT / "tools" / "multimodal" / "ui" / "OFL.txt", font)
        silero = stage / "share" / "licenses" / "silero-vad"
        silero.mkdir(parents=True)
        shutil.copy2(ROOT / "packaging" / "licenses" / "silero-vad.txt", silero / "LICENSE")
        # Header libraries compiled into the CLI and the runners, and code translated from umap-learn and hdbscan
        # (and, in Metal's attention kernel, adapted from PyTorch and MLX), BiRefNet and the part of Eigen it uses.
        for name, notice in (("umap-learn", ROOT / "packaging" / "licenses" / "umap-learn.txt"),
                             ("hdbscan", ROOT / "packaging" / "licenses" / "hdbscan.txt"),
                             ("pyannote", ROOT / "packaging" / "licenses" / "pyannote.txt"),
                             ("pytorch", ROOT / "packaging" / "licenses" / "pytorch.txt"),
                             ("mlx", ROOT / "packaging" / "licenses" / "mlx.txt"),
                             ("nlohmann-json", ROOT / "packaging" / "licenses" / "nlohmann-json.txt"),
                             ("birefnet", ROOT / "packaging" / "licenses" / "birefnet.txt"),
                             ("eigen", ROOT / "packaging" / "licenses" / "eigen.txt"),
                             ("arm-optimized-routines", ROOT / "packaging" / "licenses" / "arm-optimized-routines.txt"),
                             ("cpp-httplib", ROOT / "models" / "sano" / "hip" / "third_party" / "httplib" / "LICENSE")):
            (stage / "share" / "licenses" / name).mkdir(parents=True, exist_ok=True)
            shutil.copyfile(notice, stage / "share" / "licenses" / name / "LICENSE")
        if any(name.removesuffix("-cpu") == "sano" for name, _, _ in runners):
            sano = stage / "share" / "licenses" / "sano"
            sano.mkdir(parents=True)
            shutil.copy2(ROOT / "models" / "sano" / "NOTICE", sano)
            espeak_license = stage / "share" / "licenses" / "espeak-ng" / "COPYING"
            shutil.copy2(espeak_license, sano / "GPL-3")
            commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
            (sano / "source.txt").write_text(
                f"Corresponding source: https://github.com/KittenML/multimodal.cpp/archive/{commit}.tar.gz\n",
                encoding="utf-8",
            )
        if any(name.removesuffix("-cpu") == "mithi" for name, _, _ in runners):
            # The native text front end ports spaCy's tokenizer and tagger, and its helper is GPL eSpeak NG.
            mithi = stage / "share" / "licenses" / "mithi"
            mithi.mkdir(parents=True)
            shutil.copy2(ROOT / "models" / "kitten_tts" / "lite" / "licenses" / "spaCy.txt", mithi)
            shutil.copy2(ROOT / "packaging" / "licenses" / "nlohmann-json.txt", mithi)
            commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
            (mithi / "source.txt").write_text(
                "multimodal-gpl-g2p is GPL-3.0-or-later. Corresponding source, with its build scripts "
                "(models/mithi/phone: gpl_g2p, frontend.cmake, third_party/fetch.cmake):\n"
                f"https://github.com/KittenML/multimodal.cpp/archive/{commit}.tar.gz\n"
                "https://github.com/espeak-ng/espeak-ng/archive/refs/tags/1.52.0.tar.gz\n",
                encoding="utf-8",
            )
        notes = runtime_notes(args.backend, args.platform, arch.get(args.backend, ""))
        if notes:
            (stage / "RUNTIME.txt").write_text(notes, encoding="utf-8")
        if args.glibc_floor:
            count = check_glibc_floor(stage, args.glibc_floor)
            print(f"  glibc {args.glibc_floor:<8} {count} ELF files need nothing newer", flush=True)
        if os.name == "nt":
            print(f"  windows        {check_windows_dlls(stage)} programs and DLLs need nothing that Windows lacks", flush=True)
        basename = archive_basename(args.version, key, runners, args.kitten, args.only)
        with tempfile.TemporaryDirectory(prefix=".archive-", dir=out) as working_archive:
            temporary = Path(working_archive)
            archives = [(basename, stage)]
            if cuda_files:
                companion = temporary / "cuda"
                split_cuda_runtime(stage, companion, cuda_files)
                archives.append((basename + "-runtime", companion))
            pending = [file for name, root in archives
                       for file in archive_release(temporary, name, root, os.name == "nt", args.backend, jobs,
                                                   args.quick_archive)]
            entries = []
            for archive in pending:
                with archive.open("rb") as stream:
                    entries.append(f"{sha256_stream(stream)}  {archive.name}\n")
            checksums = temporary / "SHA256SUMS"
            checksums.write_text("".join(entries), encoding="ascii")
            for archive in pending:
                archive = archive.replace(out / archive.name)
                print(f"Wrote {archive.name} ({archive.stat().st_size:,} bytes)", flush=True)
            checksums.replace(out / checksums.name)


def package_with_kitten(args):
    """The full package, then the --kitten one from the runners that the first one built or unpacked."""
    if args.kitten or args.only is not None or args.runners is not None or args.vck_only or args.check_only or (
            args.platform == "ios-arm64"):
        raise ValueError("--with-kitten adds a second archive to a full desktop or Android package\n"
                         "hint: drop --kitten, --only, --runners, --vck-only and --check-only")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".kitten-", dir=out) as working:
        parts = args.assemble or args.export_runners or Path(working) / "parts"
        package(argparse.Namespace(**vars(args) | {"export_runners": None if args.assemble else parts}))
        small = Path(working) / "dist"
        package(argparse.Namespace(**vars(args) | {
            "kitten": True, "assemble": parts, "export_runners": None, "output": small}))
        with (out / "SHA256SUMS").open("a", encoding="ascii") as checksums:
            checksums.write((small / "SHA256SUMS").read_text(encoding="ascii"))
        for archive in small.glob("multimodal-*"):
            archive.replace(out / archive.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build, install and archive a multimodal release.")
    parser.add_argument("version")
    parser.add_argument("platform")
    parser.add_argument("backend")
    parser.add_argument("output", type=Path)
    parser.add_argument("--preview", action="store_true", help="allow a branch with only the runner sources")
    smaller = parser.add_mutually_exclusive_group()
    smaller.add_argument("--kitten", action="store_true",
                         help="package only Kitten TTS and Kitten ASR: their runners and models, without eSpeak NG "
                              "and the iPhone tool")
    smaller.add_argument("--only", metavar="NAME,NAME",
                         help="package only these runners or the runners of these models (a name, alias or "
                              "name:precision), with their CPU fallbacks and catalog entries (see docs/build.md)")
    parser.add_argument("--with-kitten", action="store_true",
                        help="after the full package, also archive the --kitten one from the same runners")
    parser.add_argument("--check-only", action="store_true",
                        help="print the runners the package would hold, or why it cannot be built, and stop")
    parser.add_argument("--quick-archive", action="store_true",
                        help="write only a lightly compressed tar.gz, for a package installed where it is built")
    parser.add_argument("--glibc-floor", metavar="VERSION",
                        help="fail if a Linux file needs a newer glibc, or a library the package does not bundle")
    parser.add_argument("--vck-sdk", type=Path, help="reuse the shared Linux GPU kernel SDK")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--vck-only", action="store_true", help="build the shared Linux GPU kernel SDK")
    modes.add_argument("--runners", metavar="NAME,NAME",
                       help="build only these runners and write their installed files to "
                            "OUTPUT/runner-parts-PLATFORM-BACKEND-NAMES.tar instead of an archive")
    modes.add_argument("--assemble", type=Path, metavar="DIR",
                       help="build no runners: unpack every runner-parts-*.tar under DIR (from --runners and, for the "
                            "CPU fallbacks, --export-runners) and archive them like a full build")
    modes.add_argument("--export-runners", type=Path, metavar="DIR",
                       help="after a full build, also write the runners as installed, before runtime bundling, to "
                            "DIR/runner-parts-PLATFORM-BACKEND.tar, for --assemble to reuse as CPU fallbacks")
    args = parser.parse_args()
    try:
        package_with_kitten(args) if args.with_kitten else package(args)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f"error: {error}")
