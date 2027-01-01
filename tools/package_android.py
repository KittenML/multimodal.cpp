"""Cross-compile the Android arm64 package on a Linux x86-64 host with the Android NDK.

Runners stay separate processes, as on desktop. Everything links libc++_shared.so, which the package ships in
libexec/multimodal/runtime with the NDK OpenMP runtime, eSpeak NG, an LGPL FFmpeg and a CA bundle for HTTPS.
"""

import os
from pathlib import Path
import platform
import re
import shutil
import struct
import subprocess

from package_runner import copy_library, shared_library
from package_runtime import FFMPEG, OPENH264, binaries, copy_notices, link_duplicate_libraries, link_runtime, source_archive

API = 29
ROOT = Path(__file__).resolve().parents[1]

NLOHMANN = ("https://github.com/nlohmann/json/archive/refs/tags/v3.11.3.tar.gz",
            "0d8ef5af7f9794e3263480193c491549b2ba6cc74bb018906202ada498a79406")
OPENSSL = ("https://github.com/openssl/openssl/releases/download/openssl-3.0.15/openssl-3.0.15.tar.gz",
           "23c666d0edf20f14249b3d8f0368acaee9ab585b09e1de82107c66e1f3ec9533")
LIBPNG = ("https://download.sourceforge.net/libpng/libpng-1.6.44.tar.xz",
          "60c4da1d5b7f0aa8d158da48e8f8afa9773c1c8baa5d21974df61f1886b8ce8e")
ICU = ("https://github.com/unicode-org/icu/releases/download/release-76-1/icu4c-76_1-src.tgz",
       "dfacb46bfe4747410472ce3e1144bf28a102feeaa4e3875bac9b4c6cf30f4f3e")
OPUS = ("https://downloads.xiph.org/releases/opus/opus-1.5.2.tar.gz",
        "65c1d2f78b9f2fb20082c38cbe47c951ad5839345876e46941612ee87f9a7ce1")
LAME = ("https://downloads.sourceforge.net/project/lame/lame/3.100/lame-3.100.tar.gz",
        "ddfe36cab873794038ae2c1210557ad34857a4b6bdc515785d1da9e175b1da1e")
# Mozilla's root certificates (curl.se extract). The CLI uses them when the phone offers no PEM bundle (adb shell).
CACERT = ("https://curl.se/ca/cacert-2025-12-02.pem",
          "f1407d974c5ed87d544bd931a278232e13925177e239fca370619aba63c757b4")

# Libraries every Android 10+ device provides in /system; anything else a binary needs must be in the package.
SYSTEM_LIBRARIES = {"libc.so", "libm.so", "libdl.so", "liblog.so", "libz.so", "libandroid.so", "libEGL.so",
                    "libGLESv2.so", "libGLESv3.so", "libOpenSLES.so", "libaaudio.so", "libmediandk.so",
                    "libjnigraphics.so", "libvulkan.so", "libneuralnetworks.so", "libstdc++.so", "libsync.so"}


def ndk_root(env):
    for key in ("ANDROID_NDK", "ANDROID_NDK_HOME", "ANDROID_NDK_ROOT", "ANDROID_NDK_LATEST_HOME"):
        if env.get(key) and (Path(env[key]) / "build/cmake/android.toolchain.cmake").is_file():
            return Path(env[key])
    raise ValueError("android-arm64 needs the Android NDK\nhint: set ANDROID_NDK to NDK r27c or newer")


def llvm(ndk):
    return ndk / "toolchains" / "llvm" / "prebuilt" / f"{platform.system().lower()}-x86_64"


def check_host(env):
    if platform.system() != "Linux" or platform.machine() not in ("x86_64", "AMD64"):
        raise ValueError("android-arm64 is cross-compiled on a Linux x86-64 host")
    ndk = ndk_root(env)
    match = re.search(r"Pkg\.Revision\s*=\s*(\d+)\.(\d+)", (ndk / "source.properties").read_text())
    if not match or int(match[1]) < 27:
        raise ValueError(f"{ndk} is older than NDK r27c\nhint: install NDK r27c or newer and set ANDROID_NDK")
    env["ANDROID_NDK"] = str(ndk)
    return ndk


def write_toolchain(path, ndk, deps):
    """A toolchain file for the runner, its SDKs and dependencies: arm64, API 29, shared libc++, 16 KB pages."""
    path.write_text(
        f'set(ANDROID_ABI arm64-v8a CACHE STRING "")\n'
        f'set(ANDROID_PLATFORM android-{API} CACHE STRING "")\n'
        f'set(ANDROID_STL c++_shared CACHE STRING "")\n'
        f'set(ANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES ON CACHE BOOL "")\n'
        f'include("{ndk.as_posix()}/build/cmake/android.toolchain.cmake")\n'
        # Runner SDK prefixes are passed as absolute paths (MM_EDGE_WAN_SDK, CMAKE_PREFIX_PATH), so search them as
        # given, but not the build host's own libraries. (CMake matches ignored paths before re-rooting them under
        # the NDK sysroot, so /usr/include and /usr/lib cannot be listed: zlib.h lives in the sysroot's.)
        'set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE BOTH)\n'
        'set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY BOTH)\n'
        'set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE BOTH)\n'
        'list(APPEND CMAKE_IGNORE_PATH /usr/lib/x86_64-linux-gnu /usr/lib64 /usr/local/include /usr/local/lib\n'
        '  /usr/lib/cmake /usr/lib/x86_64-linux-gnu/cmake /usr/share/cmake /usr/local/lib/cmake)\n'
        f'list(APPEND CMAKE_FIND_ROOT_PATH "{deps.as_posix()}")\n'
        f'list(APPEND CMAKE_PREFIX_PATH "{deps.as_posix()}")\n',
        encoding="utf-8")
    return path


def cross_env(env, ndk):
    """Environment for autotools and Makefile builds."""
    bin_dir = llvm(ndk) / "bin"
    prefix = f"aarch64-linux-android{API}"
    result = dict(env, PATH=os.pathsep.join([str(bin_dir), env["PATH"]]),
                  CC=str(bin_dir / f"{prefix}-clang"), CXX=str(bin_dir / f"{prefix}-clang++"),
                  AR=str(bin_dir / "llvm-ar"), RANLIB=str(bin_dir / "llvm-ranlib"), STRIP=str(bin_dir / "llvm-strip"),
                  NM=str(bin_dir / "llvm-nm"), ANDROID_NDK_ROOT=str(ndk), ANDROID_NDK_HOME=str(ndk))
    result["CFLAGS"] = "-O2 -fPIC"
    result["CXXFLAGS"] = "-O2 -fPIC"
    result["LDFLAGS"] = "-Wl,-z,max-page-size=16384"
    for key in ("CMAKE_TOOLCHAIN_FILE", "PKG_CONFIG_SYSROOT_DIR", "LD_LIBRARY_PATH"):
        result.pop(key, None)
    return result


def unpack(cache, name, source, run, env, log):
    archive = source_archive(cache, name, *source, run, env, log)
    directory = cache / re.sub(r"\.(tar\.(gz|xz|bz2)|tgz)$", "", name)
    if not directory.is_dir():
        staging = cache / (directory.name + ".unpack")
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir()
        run(["tar", "-xf", archive, "-C", staging, "--strip-components=1"], env, log)
        staging.replace(directory)
    return directory


def cmake_dependency(source, build, toolchain, deps, run, env, log, *flags):
    run(["cmake", "-S", source, "-B", build, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release",
         f"-DCMAKE_TOOLCHAIN_FILE={toolchain}", f"-DCMAKE_INSTALL_PREFIX={deps}", "-DBUILD_SHARED_LIBS=OFF",
         "-DCMAKE_POSITION_INDEPENDENT_CODE=ON", *flags], env, log)
    run(["cmake", "--build", build, "--parallel", env["CMAKE_BUILD_PARALLEL_LEVEL"]], env, log)
    run(["cmake", "--install", build], env, log)


def prepare_dependencies(cache, run, env, log):
    """Build the Android libraries the CLI and runners link: headers, OpenSSL, libpng and ICU."""
    ndk = check_host(env)
    deps = cache / "deps"
    deps.mkdir(parents=True, exist_ok=True)
    toolchain = write_toolchain(cache / "android.toolchain.cmake", ndk, deps)
    licenses = deps / "share" / "licenses"
    jobs = env["CMAKE_BUILD_PARALLEL_LEVEL"]
    cross = cross_env(env, ndk)

    if not (deps / ".ready-headers-v1").is_file():
        boost = Path("/usr/include/boost")
        if not (boost / "version.hpp").is_file():
            raise ValueError("Boost headers are missing on the build host\nhint: install libboost-dev")
        (deps / "include").mkdir(parents=True, exist_ok=True)
        shutil.copytree(boost, deps / "include" / "boost", dirs_exist_ok=True)
        json_source = unpack(cache, "json-3.11.3.tar.gz", NLOHMANN, run, env, log)
        run(["cmake", "-S", json_source, "-B", cache / "json-build", "-G", "Ninja", "-DJSON_BuildTests=OFF",
             f"-DCMAKE_INSTALL_PREFIX={deps}"], env, log)
        run(["cmake", "--install", cache / "json-build"], env, log)
        (deps / ".ready-headers-v1").touch()

    if not (deps / ".ready-openssl-v1").is_file():
        source = unpack(cache, "openssl-3.0.15.tar.gz", OPENSSL, run, env, log)
        run(["perl", "Configure", "android-arm64", f"-D__ANDROID_API__={API}", "no-shared", "no-tests",
             "no-engine", "no-module", f"--prefix={deps}", "--libdir=lib", "--openssldir=/etc/ssl"],
            cross, log, cwd=source)
        run(["make", "-C", source, f"-j{jobs}", "build_libs"], cross, log)
        run(["make", "-C", source, "install_dev"], cross, log)
        copy_notices(source, licenses / "openssl", OPENSSL[0])
        (deps / ".ready-openssl-v1").touch()

    if not (deps / ".ready-png-v1").is_file():
        source = unpack(cache, "libpng-1.6.44.tar.xz", LIBPNG, run, env, log)
        cmake_dependency(source, cache / "png-build", toolchain, deps, run, env, log,
                         "-DPNG_SHARED=OFF", "-DPNG_STATIC=ON", "-DPNG_TESTS=OFF", "-DPNG_TOOLS=OFF",
                         "-DPNG_FRAMEWORK=OFF", "-DPNG_HARDWARE_OPTIMIZATIONS=ON")
        copy_notices(source, licenses / "libpng", LIBPNG[0])
        (deps / ".ready-png-v1").touch()

    if not (deps / ".ready-icu-v1").is_file():
        source = unpack(cache, "icu4c-76_1-src.tgz", ICU, run, env, log) / "source"
        host = cache / "icu-host"
        host.mkdir(exist_ok=True)
        host_env = {k: v for k, v in env.items() if k not in ("CC", "CXX", "CFLAGS", "CXXFLAGS", "LDFLAGS")}
        run([source / "configure", "--disable-tests", "--disable-samples", "--disable-extras"], host_env, log, cwd=host)
        run(["make", "-C", host, f"-j{jobs}"], host_env, log)
        target = cache / "icu-android"
        target.mkdir(exist_ok=True)
        run([source / "configure", "--host=aarch64-linux-android", f"--with-cross-build={host}",
             "--enable-static", "--disable-shared", "--disable-tests", "--disable-samples", "--disable-extras",
             "--disable-tools", "--with-data-packaging=static", f"--prefix={deps}"], cross, log, cwd=target)
        run(["make", "-C", target, f"-j{jobs}"], cross, log)
        run(["make", "-C", target, "install"], cross, log)
        copy_notices(source.parent, licenses / "icu", ICU[0])
        (deps / ".ready-icu-v1").touch()
    return toolchain, deps


def build_codecs(cache, toolchain, codecs, run, env, cross, log):
    jobs = env["CMAKE_BUILD_PARALLEL_LEVEL"]
    licenses = codecs / "share" / "licenses"
    if not (codecs / ".ready-opus-v1").is_file():
        source = unpack(cache, "opus-1.5.2.tar.gz", OPUS, run, env, log)
        cmake_dependency(source, cache / "opus-build", toolchain, codecs, run, env, log,
                         "-DOPUS_BUILD_PROGRAMS=OFF", "-DOPUS_BUILD_TESTING=OFF", "-DOPUS_INSTALL_PKG_CONFIG_MODULE=ON")
        copy_notices(source, licenses / "opus", OPUS[0])
        (codecs / ".ready-opus-v1").touch()
    if not (codecs / ".ready-lame-v1").is_file():
        source = unpack(cache, "lame-3.100.tar.gz", LAME, run, env, log)
        build = cache / "lame-build"
        build.mkdir(exist_ok=True)
        run([source / "configure", "--host=aarch64-linux-android", f"--prefix={codecs}", "--enable-static",
             "--disable-shared", "--disable-frontend", "--disable-decoder", "--with-pic"], cross, log, cwd=build)
        run(["make", "-C", build, f"-j{jobs}"], cross, log)
        run(["make", "-C", build, "install"], cross, log)
        copy_notices(source, licenses / "lame", LAME[0])
        (codecs / ".ready-lame-v1").touch()
    if not (codecs / ".ready-openh264-v1").is_file():
        source = unpack(cache, "openh264-2.7.0.tar.gz", OPENH264, run, env, log)
        ndk = Path(env["ANDROID_NDK"])
        command = ["make", "-C", source, "OS=android", "ARCH=arm64", f"NDKROOT={ndk}", f"TARGET=android-{API}",
                   f"NDKLEVEL={API}", f"PREFIX={codecs}", "install-shared"]
        run([*command, f"-j{jobs}"], cross, log)
        copy_notices(source, licenses / "openh264", OPENH264[0])
        (codecs / ".ready-openh264-v1").touch()


def build_ffmpeg(cache, toolchain, run, env, log):
    """An LGPL FFmpeg (shared libraries and the ffmpeg tool) with MP3, Opus and OpenH264 encoders."""
    ndk = Path(env["ANDROID_NDK"])
    cross = cross_env(env, ndk)
    prefix = cache / "ffmpeg-install"
    if (prefix / ".ready-v2").is_file():
        return prefix
    codecs = cache / "codecs"
    build_codecs(cache, toolchain, codecs, run, env, cross, log)
    source = unpack(cache, "ffmpeg-8.1.4.tar.xz", FFMPEG, run, env, log)
    build = cache / "ffmpeg-build"
    build.mkdir(exist_ok=True)
    bin_dir = llvm(ndk) / "bin"
    ffmpeg_env = dict(cross, PKG_CONFIG_PATH=str(codecs / "lib" / "pkgconfig"), PKG_CONFIG_LIBDIR=str(codecs / "lib" / "pkgconfig"))
    run([source / "configure", f"--prefix={prefix}", "--target-os=android", "--arch=aarch64", "--cpu=armv8-a",
         "--enable-cross-compile", f"--cc={cross['CC']}", f"--cxx={cross['CXX']}", f"--ar={bin_dir / 'llvm-ar'}",
         f"--nm={bin_dir / 'llvm-nm'}", f"--ranlib={bin_dir / 'llvm-ranlib'}", f"--strip={bin_dir / 'llvm-strip'}",
         "--pkg-config=pkg-config", "--pkg-config-flags=--static",
         f"--extra-cflags=-I{codecs / 'include'} -fPIC", f"--extra-ldflags=-L{codecs / 'lib'} -Wl,-z,max-page-size=16384",
         "--disable-gpl", "--disable-nonfree", "--disable-autodetect", "--disable-doc", "--disable-debug",
         "--disable-network", "--disable-ffplay", "--disable-ffprobe", "--disable-avdevice", "--enable-shared",
         "--disable-static", "--enable-pic", "--enable-libmp3lame", "--enable-libopus", "--enable-libopenh264",
         "--enable-zlib"],
        ffmpeg_env, log, cwd=build)
    config = (build / "ffbuild" / "config.mak").read_text(errors="replace")
    if re.search(r"^CONFIG_GPL=yes", config, re.MULTILINE) or "LGPL" not in (build / "config.h").read_text(errors="replace"):
        raise ValueError("the Android FFmpeg must be LGPL\nhint: rebuild with GPL features disabled")
    make = ["make", "-C", build, "-j" + env["CMAKE_BUILD_PARALLEL_LEVEL"]]
    run(make, ffmpeg_env, log)
    run(["make", "-C", build, "install"], ffmpeg_env, log)
    for library in sorted((codecs / "lib").glob("*")):
        if shared_library(library):
            copy_library(library, prefix / "lib")
    shutil.copytree(codecs / "share" / "licenses", prefix / "share" / "licenses", dirs_exist_ok=True)
    copy_notices(source, prefix / "share" / "licenses" / "ffmpeg", FFMPEG[0])
    (prefix / ".ready-v2").touch()
    return prefix


def build_espeak(cache, run, env, log):
    prefix = cache / "espeak-install"
    if not (prefix / ".ready-v2").is_file():
        if prefix.exists():
            shutil.rmtree(prefix)
        host_env = {k: v for k, v in env.items() if k != "CMAKE_TOOLCHAIN_FILE"}
        run(["bash", ROOT / "tools" / "build_espeak_android.sh", prefix], host_env, log)
        notices = prefix / "share" / "licenses" / "espeak-ng"
        notices.mkdir(parents=True)
        for notice in prefix.glob("COPYING*"):
            shutil.copy2(notice, notices / notice.name)
        (notices / "source.txt").write_text(
            "Corresponding source: https://github.com/espeak-ng/espeak-ng/tree/4870adfa25b1a32b4361592f1be8a40337c58d6c\n",
            encoding="utf-8")
        (prefix / ".ready-v2").touch()
    return prefix


def prepare_runtimes(cache, stage, run, env, log, toolchain, with_espeak=True):
    """Stage eSpeak NG, FFmpeg, the C++ and OpenMP runtimes and the CA bundle; return the FFmpeg prefix."""
    ndk = Path(env["ANDROID_NDK"])
    ffmpeg = build_ffmpeg(cache, toolchain, run, env, log)
    espeak = build_espeak(cache, run, env, log)
    common = stage / "libexec" / "multimodal" / "runtime"
    common.mkdir(parents=True)
    (stage / "bin").mkdir()
    shutil.copy2(ffmpeg / "bin" / "ffmpeg", stage / "bin")
    for library in sorted((ffmpeg / "lib").glob("*")):
        if shared_library(library):
            copy_library(library, common)
    if with_espeak:
        copy_library(espeak / "lib" / "libespeak-ng.so", common)
        if not (espeak / "espeak-ng-data" / "phontab").is_file():
            raise ValueError("eSpeak NG phoneme data was not built")
        shutil.copytree(espeak / "espeak-ng-data", common / "espeak-ng-data")
    sysroot_lib = llvm(ndk) / "sysroot" / "usr" / "lib" / "aarch64-linux-android"
    shutil.copy2(sysroot_lib / "libc++_shared.so", common)
    openmp = sorted(llvm(ndk).glob("lib/clang/*/lib/linux/aarch64/libomp.so"))
    if not openmp:
        raise ValueError(f"the NDK at {ndk} has no arm64 libomp.so")
    shutil.copy2(openmp[-1], common)
    licenses = stage / "share" / "licenses"
    # The dependencies are OpenSSL, libpng and ICU, linked statically into the binaries: their notices ship too.
    for component in (cache / "deps", ffmpeg, espeak) if with_espeak else (cache / "deps", ffmpeg):
        shutil.copytree(component / "share" / "licenses", licenses, dirs_exist_ok=True)
    llvm_notice = licenses / "llvm"
    llvm_notice.mkdir(parents=True, exist_ok=True)
    for notice in ndk.glob("NOTICE*"):
        shutil.copy2(notice, llvm_notice / notice.name)
    certs = stage / "share" / "multimodal"
    certs.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_archive(cache, "cacert-2025-12-02.pem", *CACERT, run, env, log), certs / "cacert.pem")
    return ffmpeg


def misaligned_segments(binary):
    """PT_LOAD segments whose file offset and address differ modulo 4 KiB (mmap fails with EINVAL on a phone)."""
    data = binary.read_bytes()
    if data[4] != 2 or data[5] != 1:
        return ["not a 64-bit little-endian ELF"]
    offset, = struct.unpack_from("<Q", data, 0x20)
    size, count = struct.unpack_from("<HH", data, 0x36)
    bad = []
    for index in range(count):
        kind, _, file_offset, address = struct.unpack_from("<IIQQ", data, offset + index * size)
        if kind == 1 and (file_offset - address) % 4096:
            bad.append(f"offset {file_offset:#x} address {address:#x}")
    return bad


def needed(binary):
    out = subprocess.check_output(["readelf", "-d", binary], text=True, stderr=subprocess.STDOUT)
    return re.findall(r"\(NEEDED\)\s+Shared library: \[([^\]]+)\]", out)


def strip_binary(binary, strip):
    """Strip a copy and keep it only if every PT_LOAD segment can still be mapped. llvm-strip misplaces segments in
    a file patchelf has already grown, so runner files are stripped at install, before their first patchelf."""
    copy = binary.with_name(binary.name + ".strip")
    shutil.copy2(binary, copy)
    subprocess.run([strip, "--strip-unneeded", copy], check=True)
    if misaligned_segments(copy):
        copy.unlink()
    else:
        copy.replace(binary)


def bundle_release(stage, ndk, run, env, log):
    """Link the shared runtime into every runner, set RUNPATH and check that every NEEDED library resolves."""
    platform_root = stage / "libexec" / "multimodal"
    common = platform_root / "runtime"
    bin_dir = stage / "bin"
    runner_dirs = [p for p in sorted(platform_root.iterdir()) if (p / "multimodal-server").is_file()]
    for directory in runner_dirs:
        for library in sorted(common.iterdir()):
            if shared_library(library):
                link_runtime(library, directory)
    strip = llvm(ndk) / "bin" / "llvm-strip"
    problems = []
    for directory, rpath in [(common, "$ORIGIN"), *[(d, "$ORIGIN") for d in runner_dirs],
                             (bin_dir, "$ORIGIN/../libexec/multimodal/runtime")]:
        for binary in binaries(directory):
            if binary.read_bytes()[:4] != b"\x7fELF":
                continue
            strip_binary(binary, strip)
            # Android's linker reads DT_RUNPATH only (not DT_RPATH); patchelf writes RUNPATH unless forced.
            subprocess.run(["patchelf", "--set-rpath", rpath, binary], check=True)
            if misaligned := misaligned_segments(binary):
                problems.append(f"{binary.relative_to(stage)} has PT_LOAD segments the kernel cannot map: {misaligned}")
            search = [directory] if rpath == "$ORIGIN" else [common]
            for name in needed(binary):
                if name not in SYSTEM_LIBRARIES and not any((path / name).exists() for path in search):
                    problems.append(f"{binary.relative_to(stage)} needs {name}")
    if problems:
        raise ValueError("unresolved Android libraries:\n  " + "\n  ".join(problems))
    # Android's adb shell cannot extract tar hard links under /data/local/tmp.
    link_duplicate_libraries([common, *runner_dirs], symbolic=True)
