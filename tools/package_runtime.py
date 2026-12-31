"""Prepare the common speech and media runtimes used by desktop packages."""

import hashlib
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
from functools import lru_cache
from urllib.parse import quote

from package_runner import copy_library, shared_library


def sha256_stream(stream):
    """SHA-256 of an open binary stream (hashlib.file_digest needs Python 3.11; macOS ships 3.9)."""
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1 << 20), b""):
        digest.update(block)
    return digest.hexdigest()


FFMPEG = (
    "https://ffmpeg.org/releases/ffmpeg-8.1.4.tar.xz",
    "8155bdaf6640bfcec206d543a152832d1737a225eb64edf7d9e4f912f0f04bac",
)
ESPEAK = (
    "https://codeload.github.com/espeak-ng/espeak-ng/tar.gz/refs/tags/1.52.0",
    "bb4338102ff3b49a81423da8a1a158b420124b055b60fa76cfb4b18677130a23",
)
OPENH264 = (
    "https://codeload.github.com/cisco/openh264/tar.gz/refs/tags/v2.7.0",
    "5178775c8b440073e70920e97d195efff721c0e56d0a78cc82c919e95d54924d",
)


def source_archive(cache, name, url, digest, run, env, log):
    archive = cache / name
    if not archive.exists():
        temporary = archive.with_suffix(".part")
        run(["curl", "--fail", "--silent", "--show-error", "--location", "--retry", "3",
             url, "--output", temporary], env, log)
        temporary.replace(archive)
    with archive.open("rb") as stream:
        if sha256_stream(stream) != digest:
            archive.unlink()
            raise ValueError(f"SHA256 mismatch for {name}\nhint: re-run packaging to fetch it again")
    return archive


def copy_notices(path, destination, url):
    destination.mkdir(parents=True, exist_ok=True)
    for notice in [*path.glob("COPYING*"), *path.glob("LICENSE*")]:
        if notice.is_file():
            shutil.copy2(notice, destination)
    (destination / "source.txt").write_text(f"Corresponding source: {url}\n", encoding="utf-8")


def build_openh264(cache, run, env, log):
    prefix = cache / "openh264-install"
    if not (prefix / ".ready-v2.7.0").is_file():
        source = cache / "openh264-2.7.0"
        if not source.is_dir():
            archive = source_archive(cache, "openh264-2.7.0.tar.gz", *OPENH264, run, env, log)
            run(["tar", "-xf", archive, "-C", cache], env, log)
        jobs = env["CMAKE_BUILD_PARALLEL_LEVEL"]
        command = ["make", "-C", source, f"PREFIX={prefix}", "install-shared"]
        run([*command, f"-j{jobs}"], env, log, retry=[*command, "-j1"] if jobs != "1" else None)
        copy_notices(source, prefix / "share" / "licenses" / "openh264", OPENH264[0])
        (prefix / ".ready-v2.7.0").touch()
    return prefix


def unix_runtimes(cache, run, env, log):
    ffmpeg = cache / "ffmpeg-install"
    espeak = cache / "espeak-install"
    darwin = platform.system() == "Darwin"
    if not (ffmpeg / ".ready-v4").is_file():
        openh264 = build_openh264(cache, run, env, log)
        source = cache / "ffmpeg-8.1.4"
        if not source.is_dir():
            archive = source_archive(cache, "ffmpeg-8.1.4.tar.xz", *FFMPEG, run, env, log)
            run(["tar", "-xf", archive, "-C", cache], env, log)
        build = cache / "ffmpeg-build"
        build.mkdir(exist_ok=True)
        # The only devices are the microphones that `multimodal listen` reads.
        microphones = ["avfoundation"] if darwin else ["pulse", "alsa"]
        flags = ["--disable-indevs", "--disable-outdevs", "--enable-indev=" + ",".join(microphones),
                 *(["--enable-avfoundation"] if darwin else ["--enable-libpulse", "--enable-alsa"])]
        cflags = env.get("CFLAGS", "")
        ldflags = env.get("LDFLAGS", "")
        if darwin:
            homebrew = subprocess.check_output(["brew", "--prefix"], text=True).strip()
            cflags += f" -I{homebrew}/include"
            ldflags += f" -L{homebrew}/lib -Wl,-headerpad_max_install_names"
        if cflags:
            flags.append("--extra-cflags=" + cflags)
        if ldflags.strip():
            flags.append("--extra-ldflags=" + ldflags.strip())
        ffmpeg_env = dict(env)
        ffmpeg_env["PKG_CONFIG_PATH"] = os.pathsep.join(filter(None, [
            str(openh264 / "lib" / "pkgconfig"), env.get("PKG_CONFIG_PATH"),
        ]))
        # The source-built OpenH264 prefix is outside any system dependency sysroot.
        ffmpeg_env.pop("PKG_CONFIG_SYSROOT_DIR", None)
        run([source / "configure", f"--prefix={ffmpeg}", "--disable-gpl", "--disable-nonfree",
             "--disable-autodetect", "--disable-doc", "--disable-debug", "--disable-network",
             "--enable-zlib",  # PNG, for the pictures an upscaler converts; libpng needs zlib anyway
             "--disable-ffplay", "--disable-ffprobe",
             "--enable-shared", "--disable-static", "--enable-libmp3lame", "--enable-libopus",
             "--enable-libopenh264", *flags], ffmpeg_env, log, cwd=build)
        make = ["make", "-C", build, "-j" + env["CMAKE_BUILD_PARALLEL_LEVEL"]]
        run(make, ffmpeg_env, log, retry=[*make[:-1], "-j1"] if make[-1] != "-j1" else None)
        run(["make", "-C", build, "install"], ffmpeg_env, log)
        for library in sorted((openh264 / "lib").glob("*")):
            if shared_library(library):
                copy_library(library, ffmpeg / "lib")
        shutil.copytree(openh264 / "share" / "licenses", ffmpeg / "share" / "licenses", dirs_exist_ok=True)
        copy_notices(source, ffmpeg / "share" / "licenses" / "ffmpeg", FFMPEG[0])
        (ffmpeg / ".ready-v4").touch()

    if not (espeak / ".ready-v1").is_file():
        source = cache / "espeak-ng-1.52.0"
        if not source.is_dir():
            archive = source_archive(cache, "espeak-ng-1.52.0.tar.gz", *ESPEAK, run, env, log)
            run(["tar", "-xf", archive, "-C", cache], env, log)
        build = cache / "espeak-build"
        run(["cmake", "-S", source, "-B", build, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release",
             "-DBUILD_TESTING=OFF", "-DBUILD_SHARED_LIBS=ON", "-DUSE_LIBSONIC=OFF", "-DUSE_LIBPCAUDIO=OFF",
             "-DUSE_MBROLA=OFF", "-DESPEAK_BUILD_MANPAGES=OFF"], env, log)
        command = ["cmake", "--build", build, "--parallel", env["CMAKE_BUILD_PARALLEL_LEVEL"]]
        run(command, env, log, retry=[*command[:-1], "1"] if command[-1] != "1" else None)
        run(["cmake", "--install", build, "--prefix", espeak], env, log)
        copy_notices(source, espeak / "share" / "licenses" / "espeak-ng", ESPEAK[0])
        (espeak / ".ready-v1").touch()
    return ffmpeg, espeak


def prepare_runtimes(cache, stage, run, env, log, with_espeak=True):
    windows = platform.system() == "Windows"
    if windows:
        needed = ["MULTIMODAL_FFMPEG_ROOT"] + (["MULTIMODAL_ESPEAK_ROOT"] if with_espeak else [])
        if missing := [name for name in needed if not env.get(name)]:
            raise ValueError(f"not set: {', '.join(missing)}\nhint: run "
                             "./tools/release_windows_deps.ps1 -RuntimeFiles in this PowerShell window first")
        ffmpeg = Path(env.get("MULTIMODAL_FFMPEG_ROOT", ""))
        espeak = Path(env.get("MULTIMODAL_ESPEAK_ROOT", ""))
        speech_data = espeak / "espeak-ng-data"
        speech_libs = sorted(espeak.glob("*.dll"))
    else:
        cache.mkdir(parents=True, exist_ok=True)
        ffmpeg, espeak = unix_runtimes(cache, run, env, log)
        speech_data = espeak / "share" / "espeak-ng-data"
        speech_libs = [p for p in (espeak / "lib").iterdir() if shared_library(p)]

    common = stage / "libexec" / "multimodal" / "runtime"
    common.mkdir(parents=True)
    (stage / "bin").mkdir()
    executable = "ffmpeg.exe" if windows else "ffmpeg"
    shutil.copy2(ffmpeg / "bin" / executable, stage / "bin")
    for library in sorted((ffmpeg / ("bin" if windows else "lib")).glob("*")):
        if shared_library(library):
            copy_library(library, stage / "bin" if windows else common)
    if with_espeak:
        if not speech_libs or not (speech_data / "phontab").is_file():
            raise ValueError("eSpeak NG library or phoneme data was not installed")
        for library in speech_libs:
            copy_library(library, common)
        shutil.copytree(speech_data, common / "espeak-ng-data")
    for component in (ffmpeg, espeak) if with_espeak else (ffmpeg,):
        shutil.copytree(component / "share" / "licenses", stage / "share" / "licenses", dirs_exist_ok=True)
    return ffmpeg


def binaries(directory):
    return [p for p in sorted(directory.iterdir())
            if p.is_file() and not p.is_symlink() and (shared_library(p) or os.access(p, os.X_OK))]


def link_runtime(source, destination):
    target = destination / source.name
    if target.exists():
        return
    if os.name == "nt":
        shutil.copy2(source, target)
    else:
        target.symlink_to(os.path.relpath(source, destination), target_is_directory=source.is_dir())


@lru_cache
def deb_members(archive):
    manifest = subprocess.check_output(["dpkg-deb", "-c", archive], text=True)
    return {line.split(maxsplit=5)[-1].split(" -> ", 1)[0].removeprefix(".") for line in manifest.splitlines()}


def distro_notice(library, stage, cache):
    def query(*command):
        return subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True).stdout.strip()

    path = library.resolve().as_posix()
    marker = "/usr/lib/"
    if marker in path:
        path = marker + path.split(marker, 1)[1]
    elif path.startswith("/lib/"):
        path = "/usr" + path
    names = query("dpkg-query", "-S", path) or query("dpkg-query", "-S", path.removeprefix("/usr"))
    url = None
    gcc_runtime = ("libstdc++.", "libgcc_s.", "libgomp.", "libgfortran.", "libquadmath.", "libatomic.")
    if not names and path.startswith("/usr/local/lib64/") and library.name.startswith(gcc_runtime):
        # The gcc build image keeps GCC's runtime outside dpkg. The distribution's GCC copyright file carries the same
        # licence and runtime library exception, and the source is the GNU release of the version in the image.
        version = query("gcc", "-dumpfullversion")
        name, copyright_file = "gcc-runtime", next(Path("/usr/share/doc").glob("gcc-*-base/copyright"))
        url = f"Corresponding GCC source: https://ftp.gnu.org/gnu/gcc/gcc-{version}/gcc-{version}.tar.xz"
    elif names:
        package = names.split(": ", 1)[0]
        fields = query("dpkg-query", "-W", "-f=${Package}\n${source:Package}\n${source:Version}", package)
        name, source, version = fields.splitlines()
        copyright_file = Path("/usr/share/doc") / name / "copyright"
    else:
        for archive in sorted((cache / "apt").glob("*.deb")):
            if path not in deb_members(archive):
                continue
            name = query("dpkg-deb", "-f", archive, "Package")
            source = query("dpkg-deb", "-f", archive, "Source") or name
            version = query("dpkg-deb", "-f", archive, "Version")
            source = source.split()[0]
            copyright_file = cache.parent / "deps" / "usr" / "share" / "doc" / name / "copyright"
            break
        else:
            raise ValueError(f"cannot identify the package owning {library}")
    notices = stage / "share" / "licenses" / name
    if not notices.exists():
        notices.mkdir(parents=True)
        shutil.copy2(copyright_file, notices / "copyright")
        for license_name in set(re.findall(r"common-licenses/([A-Za-z0-9.-]+)", copyright_file.read_text(errors="replace"))):
            full_text = Path("/usr/share/common-licenses") / license_name
            if full_text.is_file():
                shutil.copy2(full_text, notices)
        if not url:
            release = Path("/etc/os-release").read_text().splitlines()
            distro, base = (("Debian", "https://snapshot.debian.org/package") if "ID=debian" in release
                            else ("Ubuntu", "https://launchpad.net/ubuntu/+source"))
            url = f"Corresponding {distro} source: {base}/{source}/{quote(version, safe='.+~-')}"
        (notices / "source.txt").write_text(url + "\n", encoding="utf-8")


def gpu_runtime(stage, common, backend, run, env, log, cuda_extras=True):
    cuda_files = []
    if backend == "cuda":
        bundled = set(common.iterdir())
        if os.name == "nt":
            bin_dir = Path(env.get("CUDA_PATH", "")) / "bin"
            directories = [bin_dir / "x64", bin_dir]
            # No cuFFT: audio.cpp, its one user, is built without it (tools/audiocpp_windows_no_cufft.patch).
            required = ["cudart64_*.dll", "cublas64_*.dll", "cublasLt64_*.dll"]
            optional = []
            cuda = "13.0.0"
        else:
            cuda = "12.8.1"
            directory = Path(env.get("CUDA_PATH", "/usr/local/cuda")) / "lib64"
            directories = [directory]
            required = ["libcudart.so.*", "libcublas.so.*", "libcublasLt.so.*"]
            # Only what an engine loads. cuDNN is for Chatterbox Turbo's convolutions, so its attention and RNN library
            # stays out; nothing loads cuRAND (the engines use its headers), NVRTC or nvJitLink.
            optional = [str(directory / "libcufft.so.*"),
                        "/usr/lib/x86_64-linux-gnu/libcudnn*.so.9"] if cuda_extras else []
        for pattern in required:
            matches = [p for directory in directories for p in directory.glob(pattern) if p.is_file()]
            if not matches:
                raise ValueError(f"CUDA runtime missing {pattern} in {', '.join(map(str, directories))}")
            for library in matches:
                copy_library(library, common)
        for pattern in optional:
            for library in Path(pattern).parent.glob(Path(pattern).name):
                if not library.name.startswith("libcudnn_adv."):
                    copy_library(library, common)
        licences = stage / "share" / "licenses" / "nvidia"
        licences.mkdir(parents=True, exist_ok=True)
        run(["curl", "--fail", "--silent", "--show-error", "--location", "--retry", "3",
             f"https://docs.nvidia.com/cuda/archive/{cuda}/eula/index.html", "-o", licences / "CUDA-EULA.html"], env, log)
        if any(common.glob("libcudnn*")):
            for doc in sorted(Path("/usr/share/doc").glob("libcudnn*/copyright")):
                shutil.copy2(doc, licences / f"{doc.parent.name}-copyright")
            run(["curl", "--fail", "--silent", "--show-error", "--location", "--retry", "3",
                 "https://developer.download.nvidia.com/compute/cudnn/redist/cudnn/LICENSE.txt",
                 "-o", licences / "cuDNN-LICENSE.txt"], env, log)
        cuda_files = sorted(set(common.iterdir()) - bundled)
    if backend == "rocm":
        rocm = Path(env.get("ROCM_PATH", "/opt/rocm"))
        components = ["amdhip64", "hipblas", "rocblas", "hipblaslt", "rocrand", "hsa-runtime64", "amd_comgr",
                      "roctracer64", "roctx64", "rocprofiler-register", "rocroller"]
        # AMD's hipBLAS links rocSOLVER, 830 MiB. The release build replaces it (build_rocm_hipblas.sh); a local
        # build against AMD's own still needs rocSOLVER in the package.
        if any(b"librocsolver.so" in p.read_bytes() for p in (rocm / "lib").glob("libhipblas.so.*") if p.is_file()):
            components.append("rocsolver")
        for component in components:
            matches = [p for p in (rocm / "lib").glob(f"lib{component}.so.*") if p.is_file()]
            if not matches:
                raise ValueError(f"ROCm runtime missing lib{component} under {rocm}/lib")
            for library in matches:
                copy_library(library, common)
        targets = set(env["HIPARCHS"].split(";"))

        def unused_kernel_files(_, names):
            return [name for name in names if (target := re.search(r"gfx[0-9a-f]+", name))
                    and target[0] not in targets]

        for component in ("rocblas", "hipblaslt"):
            shutil.copytree(rocm / "lib" / component, common / component, ignore=unused_kernel_files)
        for license_file in (rocm / "share" / "doc").glob("*/LICENSE*"):
            notices = stage / "share" / "licenses" / "rocm" / license_file.parent.name
            notices.mkdir(parents=True, exist_ok=True)
            shutil.copy2(license_file, notices)
        rocroller_notice = stage / "share" / "licenses" / "rocm" / "rocroller"
        rocroller_notice.mkdir(parents=True, exist_ok=True)
        source_license = Path(__file__).resolve().parents[1] / "packaging" / "licenses" / "rocroller-7.2.4.txt"
        shutil.copy2(source_license, rocroller_notice / "rocroller-7.2.4.txt")
    return cuda_files


def linux_dependencies(files, common, stage, cache, env):
    system = re.compile(r"^(?:ld-linux|linux-vdso|lib(?:c|m|mvec|pthread|dl|rt|resolv|util|anl|nss_[a-z0-9]+)\.so|libcuda\.so|libnvidia-)")
    search = dict(env, LD_LIBRARY_PATH=os.pathsep.join(filter(None, [str(common), env.get("LD_LIBRARY_PATH")])))
    for binary in files:
        linked = subprocess.run(["ldd", binary], env=search, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if linked.returncode:
            raise ValueError(f"could not resolve libraries for {binary.name}\n{linked.stdout.strip()}")
        for line in linked.stdout.splitlines():
            entry = re.match(r"\s*(\S+) => (.*?)\s+\(0x", line)
            if not entry:
                continue
            name, path = entry.groups()
            if system.match(name) or (common / name).exists() or Path(path).is_relative_to(stage):
                continue
            library = Path(path)
            if str(library.resolve()).startswith(("/opt/rocm", "/usr/local/cuda")):
                raise ValueError(f"unlisted vendor runtime {library}\nhint: add its redistribution terms and explicit copy rule")
            copy_library(library, common)
            distro_notice(library, stage, cache)


def homebrew_paths():
    """Homebrew prefix and Cellar; a user install (not /opt/homebrew) is asked for its own."""
    try:
        prefix = Path(subprocess.check_output(["brew", "--prefix"], text=True).strip())
        cellar = Path(subprocess.check_output(["brew", "--cellar"], text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        prefix = Path("/opt/homebrew")
        cellar = prefix / "Cellar"
    return prefix.resolve(), cellar.resolve()


def macos_minimum(library):
    """The macOS version a Mach-O file was built for (LC_BUILD_VERSION minos), or None."""
    from package_runner import output

    found = re.search(r"\bminos (\d+(?:\.\d+)*)", output("otool", "-l", library))
    return tuple(int(part) for part in found.group(1).split(".")) if found else None


def check_macos_minimum(library):
    target = os.environ.get("MACOSX_DEPLOYMENT_TARGET")
    minimum = macos_minimum(library) if target else None
    if minimum and minimum > tuple(int(part) for part in target.split(".")):
        raise ValueError(f"{library.name} needs macOS {'.'.join(map(str, minimum))}, above the {target} deployment target\n"
                         "hint: package on a macOS release no newer than the target, or raise MACOSX_DEPLOYMENT_TARGET")


def macos_dependencies(files, common, stage, origin=None):
    """Copy the Homebrew libraries the files link and their licences. origin is the directory a copied Homebrew
    library came from: its @loader_path/@rpath references (icu4c links its own parts that way) resolve there."""
    from package_runner import output

    prefix, cellar = homebrew_paths()
    for binary in files:
        for line in output("otool", "-L", binary).splitlines()[1:]:
            reference = line.strip().split(" (", 1)[0]
            path = Path(reference)
            if origin is not None and reference.startswith(("@loader_path/", "@rpath/")):
                path = origin / reference.split("/", 1)[1]
            if (common / path.name).exists():
                continue
            resolved = path.resolve()
            if not (resolved.is_relative_to(prefix) or resolved.is_relative_to(cellar)):
                continue
            copy_library(path, common)
            check_macos_minimum(common / path.name)
            if not resolved.is_relative_to(cellar):
                raise ValueError(f"{path} is not inside the Homebrew Cellar {cellar}\nhint: reinstall that formula with brew")
            formula = cellar.joinpath(*resolved.relative_to(cellar).parts[:2])
            licenses = stage / "share" / "licenses" / formula.parent.name
            if not licenses.exists():
                notices = [p for p in formula.glob("*") if p.is_file() and p.name.lower().startswith(("license", "copying"))]
                if not notices:
                    notices = [p for p in (formula / "share").rglob("*")
                               if p.is_file() and p.name.lower().startswith(("license", "copying"))]
                if not notices:
                    raise ValueError(f"missing the redistribution notice for {formula.parent.name}")
                licenses.mkdir(parents=True)
                for notice in notices:
                    shutil.copy2(notice, licenses / notice.name)
            macos_dependencies([common / path.name], common, stage, resolved.parent)


def link_duplicate_libraries(directories, *, symbolic=False):
    """Store byte-identical shared libraries once while keeping each loader path."""
    groups = {}
    for directory in directories:
        for library in sorted(directory.iterdir()):
            if library.is_symlink() or not library.is_file() or not shared_library(library):
                continue
            info = library.stat()
            groups.setdefault((library.name, info.st_size, info.st_mode), []).append(library)
    for libraries in groups.values():
        if len(libraries) < 2:
            continue
        copies = {}
        for library in libraries:
            with library.open("rb") as stream:
                digest = sha256_stream(stream)
            first = copies.setdefault(digest, library)
            if first == library or library.samefile(first):
                continue
            link = library.with_name(f".{library.name}.link")
            try:
                if symbolic:
                    link.symlink_to(os.path.relpath(first, library.parent))
                else:
                    os.link(first, link)
                link.replace(library)
            finally:
                link.unlink(missing_ok=True)


def bundle_release(stage, cache, backend, run, env, log, cuda_extras=True):
    """Copy the libraries that the stage's programs need and make them load from there. cuda_extras=False leaves out
    the CUDA libraries beyond the runtime and cuBLAS."""
    from package_runner import relocate_linux, relocate_macos

    platform_root = stage / "libexec" / "multimodal"
    common = platform_root / "runtime"
    bin_dir = stage / "bin"
    runner_dirs = [p for p in sorted(platform_root.iterdir()) if (p / ("multimodal-server.exe" if os.name == "nt" else "multimodal-server")).is_file()]
    cuda_files = gpu_runtime(stage, common, backend, run, env, log, cuda_extras)
    system = platform.system()
    if system == "Linux" and backend == "cuda" and platform_root / "vieneu" in runner_dirs:
        # VieNeu loads the resampler with dlopen, so ldd cannot discover it.
        installed = subprocess.run(["dpkg-query", "-L", "libsoxr0"], capture_output=True, text=True, check=True)
        soxr = next((Path(path) for path in installed.stdout.splitlines() if path.endswith("/libsoxr.so.0")), None)
        if soxr is None or not soxr.is_file():
            raise ValueError("VieNeu CUDA runtime missing libsoxr.so.0 in the libsoxr0 package")
        copy_library(soxr, common)
        distro_notice(soxr, stage, cache)
    files = [p for directory in [bin_dir, common, *runner_dirs] for p in binaries(directory)]
    if system == "Linux":
        linux_dependencies(files, common, stage, cache, env)
        if backend == "cuda":
            # Some SDKs link against the distro's NCCL package. Keep that library in the same CUDA download.
            cuda_files = sorted(set(cuda_files).union(common.glob("libnccl.so.*")))
    elif system == "Darwin":
        macos_dependencies(files, common, stage)

    for directory in runner_dirs:
        for library in sorted(common.iterdir()):
            windows_cuda = os.name == "nt" and library.name.startswith(("cudart64_", "cublas64_", "cublasLt64_", "cufft64_"))
            if not windows_cuda and (shared_library(library) or library.name in ("rocblas", "hipblaslt")):
                link_runtime(library, directory)
    if system == "Linux":
        relocate_linux(common, binaries(common))
        for directory in runner_dirs:
            relocate_linux(directory, binaries(directory))
        for binary in binaries(bin_dir):
            subprocess.run(["patchelf", "--force-rpath", "--set-rpath", "$ORIGIN/../libexec/multimodal/runtime", binary], check=True)
    elif system == "Darwin":
        relocate_macos(common, binaries(common))
        for directory in runner_dirs:
            relocate_macos(directory, binaries(directory))
        relocate_macos(common, binaries(bin_dir))
    if system in ("Linux", "Darwin"):
        link_duplicate_libraries([common, *runner_dirs])
    return cuda_files
