"""Check a running server's Qwen3-ForcedAligner answers against the publisher's FP32 word times.

  python3 tests/test_qwen3_aligner.py speech.wav [--url http://127.0.0.1:8000] [--model qwen3-forced-aligner]

speech.wav is the sample from docs/models/qwen3-forced-aligner.md. The check covers both routes, the subtitle formats, how a
transcript is cut into words in each language, requests that cannot work, a long recording, and requests at once.
"""

import argparse
import hashlib
import io
import json
import re
import urllib.error
import urllib.request
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

model = "qwen3-forced-aligner"
SAMPLE_SHA256 = "59dfb9a4acb36fe2a2affc14bacbee2920ff435cb13cc314a08c13f66ba7860e"
TEXT = ("And so, my fellow Americans, ask not what your country can do for you, "
        "ask what you can do for your country.")
# Qwen/Qwen3-ForcedAligner-0.6B @ c7cbfc20 in FP32 (transformers).
WORDS = [
    ("And", 0.32, 0.56), ("so", 0.64, 0.96), ("my", 0.96, 1.28), ("fellow", 1.36, 1.68), ("Americans", 1.68, 2.16),
    ("ask", 3.28, 3.68), ("not", 4.0, 4.32), ("what", 5.36, 5.6), ("your", 5.6, 5.92), ("country", 5.92, 6.4),
    ("can", 6.4, 6.64), ("do", 6.64, 6.88), ("for", 6.96, 7.04), ("you", 7.04, 7.52), ("ask", 8.16, 8.48),
    ("what", 8.64, 8.8), ("you", 8.8, 9.2), ("can", 9.2, 9.44), ("do", 9.44, 9.6), ("for", 9.68, 9.76),
    ("your", 9.76, 10.0), ("country", 10.08, 10.48)]
# How the publisher cuts transcripts into words, whatever is said in the recording.
CUTS = {
    "en": [
        ("Don't, won't; it's the '90s -- O’Neill’s \"rock'n'roll\" (co-op) re-elected!",
         "Don't won't it's the '90s ONeills rock'n'roll coop reelected"),
        ("Pay $1,234.56 by 3:45 p.m. on 12/25/2026, i.e. 50% off.",
         "Pay 123456 by 345 pm on 12252026 ie 50 off"),
        ("汉字 mixed 中English文 words",
         "汉 字 mixed 中 English 文 words"),
        ('zero\u200bwidth\xadsoft\u2060join\ufeff nbsp\xa0space\u3000ideographic',
         "zerowidthsoftjoin nbsp space ideographic"),
    ],
    "fr": [
        ("L’été, qu’est-ce que c’est ? « Bonjour » – dit-il ; 1 234,5 €",
         "Lété questce que cest Bonjour ditil 1 2345"),
    ],
    "de": [
        ("Straße, größer; Donaudampfschifffahrtsgesellschaft 3,5 %",
         "Straße größer Donaudampfschifffahrtsgesellschaft 35"),
    ],
    "es": [
        ("¿Qué? ¡Año nuevo! n.º 5",
         "Qué Año nuevo nº 5"),
    ],
    "it": [
        ("Perché l'università dell'Aquila c'è",
         "Perché l'università dell'Aquila c'è"),
    ],
    "pt": [
        ("guarda-chuva, à noite; vê-lo-ei",
         "guardachuva à noite vêloei"),
    ],
    "ru": [
        ("Съёшь ещё этих мягких французских булок, да выпей чаю (№ 7) — «ёж»!",
         "Съёшь ещё этих мягких французских булок да выпей чаю 7 ёж"),
    ],
    "zh": [
        ("我在2026年12月25日买了3.5公斤苹果，花了￥128。",
         "我 在 2026 年 12 月 25 日 买 了 35 公 斤 苹 果 花 了 128"),
        ("他说：“你好，World！”然后用iPhone 15拍照。",
         "他 说 你 好 World 然 后 用 iPhone 15 拍 照"),
    ],
    "yue": [
        ("唔該晒 thank you 呀 123",
         "唔 該 晒 thank you 呀 123"),
    ],
    "ja": [
        ("私は東京タワーに行きました。すごーい！",
         "私 は 東京 タワー に 行き まし た すごーい"),
        ("ｶﾞｷﾞｸﾞ ﾊﾟﾋﾟ ｱｲｳ 半角ｶﾅ",
         "ガギグ パピ アイウ 半角 カナ"),
        ("２０２６年１２月２５日、Ａ社のiPhoneを3台買った。",
         "2 0 2 6 年 1 2 月 2 5 日 A 社 の iPhone を 3 台 買っ た"),
        ("々〆ヶ月 ㍿ ㌔ ㍻",
         "々 〆 ヶ月 株式 会社 キロ 平成"),
    ],
    "ko": [
        ("안녕하세요, 저는 학생입니다.",
         "안녕 하세요 저는 학생 입니다"),
        ("2026년 12월 25일에 BTS의 노래를 들었어요!",
         "2026년 12월 25일에 BTS의 노래 를 들었어요"),
    ],
}


def align(url, audio, text=None, route="alignments", raw=False, **fields):
    boundary = "mm-aligner-golden-fixture"
    fields = {"model": model, **({} if text is None else {"text": text}), **fields}
    body = b"".join(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
                    for name, value in fields.items())
    body += (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="sample.wav"\r\n'
             "Content-Type: audio/wav\r\n\r\n").encode() + audio + f"\r\n--{boundary}--\r\n".encode()
    request = urllib.request.Request(f"{url.rstrip('/')}/v1/audio/{route}", body,
                                     {"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(request, timeout=600) as response:
        answer = response.read().decode()
    return answer if raw else json.loads(answer)


def times(answer):
    return [(w["word"], w["start"], w["end"]) for w in answer["words"]]


def check(name, got, want):
    """Rounding other than FP32's moves a time in a hundred to the next step of 80 ms."""
    assert [w[0] for w in got] == [w[0] for w in want], (name, got)
    off = [abs(a - b) for g, w in zip(got, want) for a, b in zip(g[1:], w[1:])]
    print(f"{name}: {len(got)} words, {sum(d > 0.001 for d in off)} times differ from the publisher's")
    assert max(off) < 0.081 and sum(d > 0.001 for d in off) <= max(1, len(off) // 50), (name, got, want)


def refused(url, audio, *args, **fields):
    try:
        align(url, audio, *args, **fields)
    except urllib.error.HTTPError as error:
        assert error.code == 400, error.code
        return json.loads(error.read())["error"]["message"]
    raise AssertionError(f"{args} {fields} was accepted")


def recut(audio, change):
    """The recording with other samples, change(its 16-bit samples as bytes)."""
    with wave.open(io.BytesIO(audio)) as source:
        params, pcm = source.getparams(), source.readframes(source.getnframes())
    out = io.BytesIO()
    with wave.open(out, "wb") as target:
        target.setparams(params)
        target.writeframes(change(pcm))
    return out.getvalue(), len(pcm) / 2 / params.framerate


def repeated(audio, times_over, gap=0.52):
    """The recording several times, with silence between."""
    silence = bytes(2 * round(gap * 16000))
    out, seconds = recut(audio, lambda pcm: (pcm + silence) * times_over)
    return out, seconds + gap


def main():
    global model
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sample", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default=model)
    args = parser.parse_args()
    url, audio, model = args.url, args.sample.read_bytes(), args.model
    if hashlib.sha256(audio).hexdigest() != SAMPLE_SHA256:
        parser.exit(1, "not the documented sample\n")

    answer = align(url, audio, TEXT, language="en")
    assert answer["text"] == TEXT, answer
    alone = times(answer)
    check("alignments", alone, WORDS)
    assert times(align(url, audio, TEXT, language="English")) == alone, "the language's name gives other times"
    assert times(align(url, audio, TEXT)) == alone, "no language gives other times"

    control = json.dumps({"align_text": TEXT})
    whole = align(url, audio, route="transcriptions", control=control, language="en", response_format="verbose_json",
                  **{"timestamp_granularities[]": "word"})
    assert times(whole) == alone and whole["text"] == TEXT, whole
    for form, arrow in (("srt", ","), ("vtt", ".")):
        cues = align(url, audio, TEXT, language="en", response_format=form, raw=True)
        starts = re.findall(rf"(\d\d):(\d\d):(\d\d)\{arrow}(\d\d\d) -->", cues)
        assert len(starts) == len(WORDS), cues

    for language, cuts in CUTS.items():
        for text, words in cuts:
            got = [w["word"] for w in align(url, audio, text, language=language)["words"]]
            assert got == words.split(), (language, text, got, words)
    print(f"words cut as the publisher does in {len(CUTS)} languages")

    print("refused:", refused(url, audio, language="en"))
    print("refused:", refused(url, audio, "?!", language="en"))
    print("refused:", refused(url, audio, TEXT, language="nl"))
    period = repeated(audio, 1)[1]
    try:
        align(url, repeated(audio, int(300 / period) + 1)[0], TEXT, language="en")
    except urllib.error.HTTPError as error:
        assert error.code == 413, error.code
        print("refused:", json.loads(error.read())["error"]["message"])
    else:
        raise AssertionError("a recording of more than 5 minutes was accepted")
    for samples in (1, 160, 1000):  # far less than the word takes: an answer all the same, never a server failure
        got = times(align(url, recut(audio, lambda pcm: pcm[:2 * samples])[0], "And", language="en"))
        assert len(got) == 1 and 0 <= got[0][1] <= got[0][2], (samples, got)

    twice, period = repeated(audio, 2)  # longer than the encoder's window
    pair = times(align(url, twice, " ".join([TEXT] * 2), language="en"))
    want = WORDS + [(word, start + period, end + period) for word, start, end in WORDS]
    late = sum(abs(p[1] - w[1]) > 0.1 for p, w in zip(pair, want))
    print(f"{2 * period:.0f} s: {len(want) - late} of {len(want)} words start where they are said")
    assert len(pair) == len(want) and late <= 2, pair

    # Recordings that wait are aligned together, of any length, and must not see each other.
    with ThreadPoolExecutor(24) as pool:
        jobs = [(pool.submit(align, url, twice, " ".join([TEXT] * 2), language="en"), pair) if i % 3 == 0 else
                (pool.submit(align, url, audio, TEXT, language="en"), alone) for i in range(48)]
    for job, want in jobs:
        check("at once", times(job.result()), want)
    print("Qwen3-ForcedAligner matches the publisher's word times")


if __name__ == "__main__":
    main()
