"""Windows: every program of the build reads UTF-8, so a folder with non-English letters can be opened (issue #583)."""
import pathlib
import re
import subprocess
import sys
import tempfile

server = pathlib.Path(sys.argv[1])
# The programs beside the server, the frontend and kokoro-g2p among them: each needs its own manifest.
missing = [program.name for program in sorted(server.parent.glob("*.exe"))
           if not re.search(rb"activeCodePage[^>]*>UTF-8</", program.read_bytes())]
assert not missing, f"no UTF-8 code page in: {', '.join(missing)}"

with tempfile.TemporaryDirectory() as temporary:
    folder = pathlib.Path(temporary) / "j\u00f6rg \u0645\u062d\u0645\u062f"  # Latin and Arabic letters
    folder.mkdir()
    config = folder / "server.json"
    config.write_text('{"models": [{"name": "stub-tts", "backend": "multimodal"}]}', encoding="utf-8")
    result = subprocess.run([server, "--config", config, "--check-config"], capture_output=True, timeout=45)
    assert result.returncode == 0, result.stderr.decode(errors="replace")
