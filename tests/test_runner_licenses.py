"""Verify the runner packaging step installs and checks required license files."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from package_runner import ROOT, install_sdk


with TemporaryDirectory(prefix="mm-runner-notices-") as tmp:
    root = Path(tmp)
    kokoro = root / "kokoro"
    kokoro.mkdir()
    (kokoro / "kokoro-g2p").touch()
    asr = root / "gguf-asr"
    asr.mkdir()
    sdk = root / "speech"
    sdk.mkdir()
    licenses = (
        ("speech.cpp", "LICENSE", "libspeech.so"),
    )
    recipe = json.loads((ROOT / "packaging/runners.json").read_text())["platforms"]["linux-x64-cpu"]["gguf-asr"]
    outputs = {step[-1].removeprefix("${sdk}/speech/share/licenses/") for step in recipe["sdk"]}
    with patch("package_runner.platform.system", return_value="Linux"), patch("package_runner.relocate_linux"):
        install_sdk(kokoro, root, [])
        assert (kokoro / "licenses/audio.cpp/LICENSE").read_bytes() == (
            ROOT / "models/kokoro/frontend/third_party/audiocpp/LICENSE"
        ).read_bytes()
        for component, name, library in licenses:
            notice = f"{component}/{name}"
            assert notice in outputs, f"the release recipe does not stage {notice}"
            (asr / library).touch()
            source = sdk / "share/licenses" / notice
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_text(f"Fixture for {notice}")
        install_sdk(asr, root, [sdk])
        for component, name, _ in licenses:
            notice = Path(component) / name
            assert (asr / "licenses" / notice).read_bytes() == (sdk / "share/licenses" / notice).read_bytes()
        kitten = root / "kitten-asr"
        kitten.mkdir()
        (sdk / "bin").mkdir()
        for backend in ("blas", "cpu-haswell", "cpu-skylakex", "cuda"):
            (sdk / "bin" / f"libggml-{backend}.so").touch()
            (sdk / "bin" / f"ggml-{backend}.dll").touch()  # the Windows names
        install_sdk(kitten, root, [sdk])
        assert sorted(path.name for path in kitten.glob("*ggml*")) == [
            "ggml-cpu-haswell.dll", "ggml-cuda.dll", "libggml-cpu-haswell.so", "libggml-cuda.so"]
        twin = root / "kitten-asr-cpu"  # the CPU runner inside a GPU package takes the same CPU backends
        twin.mkdir()
        install_sdk(twin, root, [sdk])
        assert sorted(path.name for path in twin.glob("*ggml*")) == sorted(path.name for path in kitten.glob("*ggml*"))
        (asr / "licenses/speech.cpp/LICENSE").unlink()
        try:
            install_sdk(asr, root, [])
        except ValueError as error:
            assert "LICENSE" in str(error)
        else:
            raise AssertionError("missing license notice was accepted")
