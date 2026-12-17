"""Verify the runner packaging step installs and checks required license files."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from build_shared_speech_sdk import build
from package_runner import ROOT, install_sdk


with TemporaryDirectory(prefix="mm-runner-notices-") as tmp:
    root = Path(tmp)
    kokoro = root / "kokoro"
    kokoro.mkdir()
    (kokoro / "kokoro-g2p").touch()
    asr = root / "gguf-asr"
    asr.mkdir()
    sdk = root / "speech"
    licenses = (
        ("speech.cpp", "LICENSE", "libspeech.so"),
    )
    recipe = json.loads((ROOT / "packaging/runners.json").read_text())["platforms"]["linux-x64-cpu"]["gguf-asr"]
    assert any(step[:2] == ["python3", "tools/build_shared_speech_sdk.py"] for step in recipe["sdk"])
    speech_source = root / "speech-source"
    (speech_source / "include").mkdir(parents=True)
    (speech_source / "include/speech.h").touch()
    (speech_source / "LICENSE").write_text("Fixture for speech.cpp/LICENSE")
    speech_build = root / "speech-build"
    speech_build.mkdir()
    (speech_build / "libspeech.so").touch()
    with patch("build_shared_speech_sdk.subprocess.run"):
        build(sdk, root / "ggml", speech_source, speech_build, "linux-x64", "cpu", "1", None)
    with patch("package_runner.platform.system", return_value="Linux"), patch("package_runner.relocate_linux"):
        install_sdk(kokoro, root, [])
        assert (kokoro / "licenses/audio.cpp/LICENSE").read_bytes() == (
            ROOT / "models/kokoro/frontend/third_party/audiocpp/LICENSE"
        ).read_bytes()
        for component, name, library in licenses:
            (asr / library).touch()
            source = sdk / "share/licenses" / component / name
            assert source.read_bytes() == (speech_source / name).read_bytes()
        install_sdk(asr, root, [sdk])
        for component, name, _ in licenses:
            notice = Path(component) / name
            assert (asr / "licenses" / notice).read_bytes() == (sdk / "share/licenses" / notice).read_bytes()
        (asr / "licenses/speech.cpp/LICENSE").unlink()
        try:
            install_sdk(asr, root, [])
        except ValueError as error:
            assert "LICENSE" in str(error)
        else:
            raise AssertionError("missing license notice was accepted")
