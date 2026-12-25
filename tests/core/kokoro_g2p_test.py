"""kokoro-g2p does not hand eSpeak's language marks to Kokoro, and says what Japanese needs when it is missing."""

import json
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

helper, espeak = sys.argv[1:]
with tempfile.TemporaryDirectory() as directory:
    data = Path(directory, "espeak-ng-data")
    data.mkdir()
    (data / "phontab").touch()
    env = os.environ | {"AUDIOCPP_ESPEAK_LIBRARY": espeak, "AUDIOCPP_ESPEAK_DATA": str(data), "MM_KOKORO_G2P_LANGS": "a,b,f,h,j",
                        "AUDIOCPP_MECAB_LIBRARY": str(Path(directory, "no-mecab"))}
    with subprocess.Popen([helper, "--root", directory], stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env) as process:
        def receive():
            return json.loads(process.stdout.read(struct.unpack("<I", process.stdout.read(4))[0]))

        assert receive()["ready"]
        for language in ("a", "b", "f", "h"):
            request = json.dumps({"id": 1, "lang": language, "text": "ce (vieux) weekend"}).encode()
            process.stdin.write(struct.pack("<I", len(request)) + request)
            process.stdin.flush()
            answer = receive()
            phonemes = answer["phonemes"].replace("ː", "")
            assert answer["error"] is None and phonemes.count("sə wik k") == 3, (language, answer)
            assert phonemes.count("(") == 1, (language, answer)  # the bracket of the text itself stays
        def said(language, text):
            request = json.dumps({"id": 3, "lang": language, "text": text}).encode()
            process.stdin.write(struct.pack("<I", len(request)) + request)
            process.stdin.flush()
            return receive()["phonemes"]

        # A number or a name is asked for whole; a list and a sentence are still cut.
        assert said("f", "3,14 et 2.5, puis 1.000.000.") == "{3,14 et 2.5}, { puis 1.000.000}."
        assert said("b", "1,000 and 2.5, 1,2,3") == "{1,000 and 2.5}, { 1}, {2}, {3}"
        assert said("f", "1,2,3") == "{1}, {2}, {3}"
        assert said("f", "2 No.5 of v1.2 in U.S.A") == "{2 No}. {5 of v1.2 in U.S.A}"
        def japanese():
            request = json.dumps({"id": 2, "lang": "j", "text": "\u3042"}).encode()
            process.stdin.write(struct.pack("<I", len(request)) + request)
            process.stdin.flush()
            return receive()["error"]

        assert "f32-multilingual" in japanese()
        for name, text in (("g2p/ja.json", '{"kana":{},"words":[]}'), ("unidic/dicrc", "")):
            Path(directory, name).parent.mkdir()
            Path(directory, name).write_text(text)
        process.stdin.close()
        process.wait()
    with subprocess.Popen([helper, "--root", directory], stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env) as process:
        assert receive()["ready"]
        assert "libmecab2" in japanese()
        process.stdin.close()
