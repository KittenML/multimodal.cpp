"""Golden reference dumps for the Multimodal.cpp Whisper plugin, through the reference's transcribe() path.

Runs the exact board reference call (asr/worker.py:134-136, fp16-norm-fp32) on fixtures and writes
tokens + text per clip; with --tensors also dumps the encoder input mel (fp16), encoder output and the
first-step logits for clip 0 as .npy files for component checks.
Run: path/to/python -I golden.py --checkpoint ... --fixtures x.jsonl --out dir [--limit N]
"""
import argparse
import json
import time
import wave
from pathlib import Path

import numpy as np
import torch
import whisper
from whisper.audio import N_FRAMES, N_SAMPLES, log_mel_spectrogram, pad_or_trim


def load_pcm(path):
    with wave.open(str(path), "rb") as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--fixtures", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tensors", action="store_true")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    model = whisper.load_model(a.checkpoint, device="cuda")
    model.half()
    for m in model.modules():
        if isinstance(m, whisper.model.LayerNorm):
            m.float()
    model.eval()
    rows = [json.loads(l) for l in open(a.fixtures)]
    if a.limit:
        rows = rows[: a.limit]
    base = Path(a.fixtures).parent
    results = []
    for k, r in enumerate(rows):
        p = Path(r.get("audio_path") or r.get("resolved_audio_path"))
        p = p if p.is_absolute() else base / p
        audio = load_pcm(p)
        t0 = time.perf_counter()
        with torch.inference_mode():
            item = model.transcribe(audio, language="en", task="transcribe", beam_size=5, temperature=0.0,
                                    condition_on_previous_text=False, fp16=True, verbose=None, word_timestamps=False,
                                    without_timestamps=True, compression_ratio_threshold=None, logprob_threshold=None,
                                    no_speech_threshold=None)
        dt = time.perf_counter() - t0
        toks = [t for s in item["segments"] for t in s["tokens"]]
        results.append({"id": r["id"], "text": item["text"], "tokens": toks, "n_segments": len(item["segments"]),
                        "seconds": dt, "samples": int(len(audio))})
        if a.tensors and k == 0:
            with torch.inference_mode():
                mel = log_mel_spectrogram(audio, model.dims.n_mels, padding=N_SAMPLES)
                content = mel.shape[-1] - N_FRAMES
                seg = pad_or_trim(mel[:, : min(N_FRAMES, content)], N_FRAMES).to("cuda").to(torch.float16)
                np.save(out / "mel_f16.npy", seg.cpu().numpy())
                np.save(out / "mel_full_f32.npy", mel[:, : content + 8].numpy())
                feats = model.encoder(seg[None])
                np.save(out / "enc_out_f16.npy", feats[0].float().cpu().numpy())
                from whisper.tokenizer import get_tokenizer
                tk = get_tokenizer(model.is_multilingual, num_languages=model.num_languages, language="en", task="transcribe")
                init = torch.tensor([list(tk.sot_sequence_including_notimestamps)], device="cuda")
                logits = model.decoder(init, feats)
                np.save(out / "logits0_f32.npy", logits[0, -1].float().cpu().numpy())
    (out / "golden.jsonl").write_text("".join(json.dumps(x) + "\n" for x in results))
    print(json.dumps({"clips": len(results), "multi_segment": sum(x["n_segments"] > 1 for x in results),
                      "mean_s": sum(x["seconds"] for x in results) / len(results)}))


if __name__ == "__main__":
    main()
