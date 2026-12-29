"""Check that speed and duration_sec set the pace of long OmniVoice text once, not again in every part after the first.

Needs `multimodal serve` with omnivoice pulled: python3 tests/test_omnivoice_long_length.py [--url http://127.0.0.1:8000]
"""

import argparse
import json
import urllib.request

# About 80 s of speech, so it is spoken in several parts of up to 30 s each.
TEXT = " ".join((
    "Good morning, how can I help you today?",
    "The train to the coast leaves from platform four in about ten minutes.",
    "Please keep your seat belt fastened while the light is on.",
    "She opened the window and listened to the rain falling on the garden.",
    "Our team fixed the problem last night, and everything is running again.",
    "Could you send me the address of the restaurant before we leave the office?",
    "The museum is closed on Monday, but the park next to it is open every day.",
    "After a long winter, the farmers were happy to see the first warm days of spring.",
    "If you turn left at the bridge, you will find a small bakery with very good bread.",
    "He wrote the letter by hand, folded it twice, and put it in a plain white envelope.",
    "The new library has a quiet reading room, a large collection of maps, and a friendly staff.",
    "We walked along the river until the sun went down. Then we took the last bus back to the city.",
    "Learning a language takes time and patience. A little practice every day is better than a long lesson once a month.",
    "The captain asked everyone to stay calm. Within a few minutes the storm had passed, and the sea was quiet again.",
    "My grandmother always kept a jar of cookies on the top shelf. She told us it was empty, but we never believed her.",
    "Before you start cooking, read the whole recipe and put everything you need on the table. "
    "It saves time and avoids mistakes.",
))


def seconds(url, **fields):
    body = json.dumps({"model": "omnivoice", "input": TEXT, "response_format": "pcm", "seed": 1, **fields}).encode()
    request = urllib.request.Request(url.rstrip("/") + "/v1/audio/speech", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as response:
        return len(response.read()) / 48000  # 24 kHz, 16-bit mono


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--url", default="http://127.0.0.1:8000")
url = parser.parse_args().url

failed = []
for stream in ({}, {"stream": True}):  # streaming splits and paces the text in code of its own
    natural = seconds(url, **stream)
    # 55 s is shorter than natural on purpose: extra length comes out as silence, which the server trims.
    for fields, wanted in (({"speed": 2}, natural / 2), ({"control": {"duration_sec": 55}}, 55)):
        got = seconds(url, **fields, **stream)
        line = f"{fields} {stream}: {got:.1f} s of audio, wanted about {wanted:.1f} s"
        print(line)
        if abs(got - wanted) > 0.1 * wanted:
            failed.append(line)
assert not failed, failed
print("PASS")
