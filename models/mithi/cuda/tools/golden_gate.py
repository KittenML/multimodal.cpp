"""Bind Mithi CUDA golden verdicts to complete fixture and piece coverage."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path


def read_jsonl(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def teacher_errors(expected_samples, records):
    summary = records[-1] if records else {}
    cases = records[:-1]
    errors = []
    if summary.get("summary") != "teacher" or summary.get("pieces") != len(expected_samples):
        errors.append("teacher summary does not cover the complete manifest")
    if Counter(row.get("name") for row in cases) != Counter(expected_samples.keys()):
        errors.append("teacher case names do not match the complete manifest")
    snrs = []
    for row in cases:
        name = row.get("name")
        if name not in expected_samples:
            continue
        samples = expected_samples[name]
        if row.get("len") != samples or row.get("ref_len") != samples:
            errors.append(f"{name}: teacher sample count differs from the golden")
        snr = row.get("snr_db")
        if not isinstance(snr, (int, float)) or not math.isfinite(snr):
            errors.append(f"{name}: missing or nonfinite teacher SNR")
        else:
            snrs.append(snr)
            if snr < 60.0:
                errors.append(f"{name}: teacher SNR {snr:.2f} dB below 60 dB")
    return errors, min(snrs, default=None)


def check(golden, run):
    index = json.loads((golden / "index.json").read_text(encoding="utf-8"))
    expected_samples = {}
    piece_counts = Counter()
    pcm_samples = Counter()
    for piece in index:
        name, fixture = piece["name"], piece["fixture"]
        if name in expected_samples:
            raise ValueError(f"duplicate golden piece {name}")
        samples, remainder = divmod((golden / f"{name}.audio.f32").stat().st_size, 4)
        if not samples or remainder:
            raise ValueError(f"{name}: invalid golden float PCM length")
        expected_samples[name] = samples
        piece_counts[fixture] += 1
        pcm_samples[fixture] += samples
    if not expected_samples:
        raise ValueError("empty golden manifest")

    errors, worst = teacher_errors(expected_samples, read_jsonl(run / "teacher.jsonl"))
    expected_fixtures = Counter(piece_counts.keys())
    if Counter(row["id"] for row in read_jsonl(golden / "fixtures.jsonl")) != expected_fixtures:
        errors.append("fixture list does not match the golden manifest")
    writer = read_jsonl(run / "codes.jsonl")
    if Counter(row["id"] for row in writer) != expected_fixtures:
        errors.append("writer fixture IDs do not match the golden manifest")
    for row in writer:
        fixture = row["id"]
        if len(row["codes"]) != piece_counts[fixture] or len(row["dec_ids"]) != piece_counts[fixture]:
            errors.append(f"{fixture}: writer piece count differs from the manifest")

    parity = json.loads((run / "parity.json").read_text(encoding="utf-8"))
    compared = [row["name"] for row in parity["rows"] if isinstance(row.get("same"), bool)]
    identical = sum(row.get("same") is True for row in parity["rows"])
    if Counter(compared) != Counter(expected_samples.keys()) or parity["pieces"] != len(expected_samples):
        errors.append("writer comparison does not cover every golden piece")
    if identical < len(expected_samples) - 1:
        errors.append("more than one golden writer piece differs")

    for fixture, samples in pcm_samples.items():
        # Mithi joins pieces with 0.15 s of silence at 24 kHz.
        samples += 3600 * (piece_counts[fixture] - 1)
        path = run / f"{fixture}.pcm"
        if not path.is_file() or path.stat().st_size != 2 * samples:
            errors.append(f"{fixture}: missing PCM or sample count differs from the golden")
    if parity["pcm_len_match"] != len(parity["pcm"]):
        errors.append("PCM parity reported a length mismatch")
    return errors, worst, identical, len(expected_samples), parity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("golden", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    errors, worst, identical, count, parity = check(args.golden, args.run)
    for error in errors:
        print(error)
    worst_text = "missing" if worst is None else f"{worst:.1f}"
    print("FAIL" if errors else "PASS", f"teacher_worst_snr_db={worst_text}", f"codes={identical}/{count}",
          f"pcm_min_snr_db={parity['pcm_min_snr_db']}", f"pcm_max_lsb={parity['pcm_max_lsb']}")
    return bool(errors)


if __name__ == "__main__":
    raise SystemExit(main())
