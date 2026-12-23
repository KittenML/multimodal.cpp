"""A long recording comes back with one segment per chunk, and streamed text adds up to the transcript.
Arguments: the port of a running server, one of its KittenASR models, and a WAV with speech of 61 to 600 seconds."""

import json
import subprocess
import sys


def ask(port, model, wav, *fields):
    command = ["curl", "-fsS", f"http://127.0.0.1:{port}/v1/audio/transcriptions", "-F", f"model={model}", "-F", f"file=@{wav}"]
    return subprocess.run(command + [part for field in fields for part in ("-F", field)], check=True, capture_output=True, text=True).stdout


def check(segments, text, duration, longest):
    assert " ".join(s["text"] for s in segments) == text, segments
    assert segments[0]["start"] == 0 and abs(segments[-1]["end"] - duration) < 0.01, segments
    assert all(a["end"] == b["start"] for a, b in zip(segments, segments[1:])), segments
    assert all(s["end"] - s["start"] >= 5 for s in segments[:-1]), segments  # the model invents words for a sliver of silence
    assert len(segments) > 1 and max(s["end"] - s["start"] for s in segments) <= longest, segments


def main(port, model, wav):
    whole = json.loads(ask(port, model, wav, "response_format=verbose_json"))
    check(whole["segments"], whole["text"], whole["duration"], 35)
    for control, longest in (("{}", 60), ('{"max_chunk_sec":16}', 21)):
        lines = ask(port, model, wav, "stream=true", "timestamp_granularities[]=segment", f"control={control}").splitlines()
        *deltas, done = [json.loads(line[5:]) for line in lines if line.startswith("data:")]
        assert "".join(e["delta"] for e in deltas) == done["text"], done
        check(done["segments"], done["text"], whole["duration"], longest)
    print("ok", len(whole["segments"]), "segments")


if __name__ == "__main__":
    main(*sys.argv[1:])
