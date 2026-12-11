#!/usr/bin/env python3
"""Capture Mithi phone fixtures from the unmodified publisher reference (torch CPU, fp32), stage by stage.

For each text it mirrors Mithi.synth_sentence (mithi_tts/tts.py:66-102) op for op and writes, per fixture:
  asr.f32    [T, 512]  text-encoder output aligned to frames (time-major)      -> decoder-stage input
  f0.f32     [2T]      F0 curve (Hz) after decode() and the pitch shift        -> decoder-stage input
  n.f32      [2T]      energy curve                                           -> decoder-stage input
  style.f32  [128]     voice pack row [:128]                                  -> decoder-stage input
  har.f32    [F, 22]   STFT magnitude|phase of the reference's harmonic source (time-major; same torch RNG stream)
  ref.f32    [N]       reference decoder output (24 kHz, fp32) = Mithi.synth_sentence() output (checked bitwise)
  e2e.json   front-end products for the native end-to-end path (phoneme ids, word groups, SentencePiece ids/owners,
             speaker/lang ids, dec_ids and writer codes from the reference, durations)
The manifest (fixtures.json) lists ids, texts, shapes and audio seconds.

usage: capture_fixtures.py --assets assets/mithi --fixtures load-en.jsonl --n 12 --out DIR [--lang en --voice charvi]
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", required=True)
    ap.add_argument("--fixtures", required=True, help="board jsonl with a 'text' field")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lang", default="en")
    ap.add_argument("--voice", default="charvi")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(int(os.environ.get("CAPTURE_THREADS", "4")))
    sys.path.insert(0, a.assets)
    from mithi_tts import Mithi
    from mithi_tts import frontend as fe
    from mithi_tts.prosody import P5_COLS, WRITER_LANGS, decode

    m = Mithi(a.assets, device="cpu")
    s = m.settings
    rows = [json.loads(l) for l in open(a.fixtures, encoding="utf-8") if l.strip()]
    rows = rows[a.skip:a.skip + a.n]
    os.makedirs(a.out, exist_ok=True)
    man = {"model": "Oomni/mithi-v1-flash@01716823", "lang": a.lang, "voice": a.voice, "seed": a.seed,
           "torch": torch.__version__, "settings": s, "fixtures": []}
    for k, r in enumerate(rows):
        text = r["text"]
        fid = r.get("id") or r.get("fixture_id") or f"f{k:03d}"
        d = os.path.join(a.out, fid)
        os.makedirs(d, exist_ok=True)
        with torch.no_grad():
            pieces = m.split(text, a.lang)
            assert len(pieces) == 1, f"{fid}: {len(pieces)} pieces (phone fixtures are single-piece)"
            torch.manual_seed(a.seed)
            norm, ps = fe.phonemes(text, a.lang)
            ids = torch.LongTensor([0, *[i for i in map(m.vocab.get, ps) if i is not None], 0])
            words = fe.words_of(text, norm)
            tok_word, n_groups = fe.token_words(ids.tolist())
            sp_ids, sp_owner = None, None
            if n_groups == len(words):
                sp_ids, sp_owner = m.text_enc.pieces(" ".join(words).split())
                wv, _ = m.text_enc.word_vectors(" ".join(words))
                tw = torch.tensor(tok_word)
                word_vec, has = wv[tw.clamp(min=0)][None], (tw >= 0)[None]
            else:
                word_vec = torch.zeros(1, len(ids), m.text_enc.dim)
                has = torch.zeros(1, len(ids), dtype=torch.bool)
            x = ids[None]
            spk_i, lang_i = m.voices.index(a.voice), WRITER_LANGS.index(a.lang)
            H = m.writer.read(x, word_vec, has, torch.tensor([spk_i]), torch.tensor([lang_i]),
                              torch.zeros_like(x, dtype=torch.bool))
            head_temp = {kk: s["voicing_temp"] for kk in ("voiced", "uv0", "uv1")}
            dec_ids, codes = m.writer.sample(H, ids, fe.PAUSE_IDS, temp=s["writer_temp"], top_p=s["writer_top_p"],
                                             head_temp=head_temp)
            codes[[0, -1], 0] = codes[[0, -1], 0].clamp(max=s["edge_max"])
            dur, f0, en = decode(codes[:, :P5_COLS].numpy())
            f0 = f0 * np.float32(2 ** (s["pitch_shift"] / 12))
            y = dec_ids[None]
            T = int(dur.sum())
            aln = torch.zeros(1, y.shape[1], T)
            aln[0, torch.repeat_interleave(torch.arange(y.shape[1]), torch.from_numpy(dur)), torch.arange(T)] = 1
            ref_row = m.packs[a.voice][min(len(ps), len(m.packs[a.voice])) - 1]
            h = m.kokoro.text_encoder(y, torch.tensor([y.shape[1]]), torch.zeros_like(y, dtype=torch.bool)) @ aln
            dec = m.kokoro.decoder
            F0t, Nt, sty = torch.from_numpy(f0)[None], torch.from_numpy(en)[None], ref_row[:, :128]
            # har exactly as Generator.forward computes it (istftnet.py:314-319), with the RNG state the decoder sees
            rng = torch.get_rng_state()
            g = dec.generator
            f0u = g.f0_upsamp(F0t[:, None]).transpose(1, 2)
            har_source, _, _ = g.m_source(f0u)
            har_source = har_source.transpose(1, 2).squeeze(1)
            hs, hp = g.stft.transform(har_source)
            har = torch.cat([hs, hp], dim=1)
            torch.set_rng_state(rng)
            audio = dec(h, F0t, Nt, sty).squeeze().float().numpy()
        # the whole publisher call must give the same bytes
        full = m.synth_sentence(text, a.lang, a.voice, a.seed)
        same = full.shape == audio.shape and np.array_equal(full.view(np.uint32), audio.view(np.uint32))
        np.ascontiguousarray(h[0].T.numpy(), np.float32).tofile(os.path.join(d, "asr.f32"))
        np.ascontiguousarray(f0, np.float32).tofile(os.path.join(d, "f0.f32"))
        np.ascontiguousarray(en, np.float32).tofile(os.path.join(d, "n.f32"))
        np.ascontiguousarray(sty[0].numpy(), np.float32).tofile(os.path.join(d, "style.f32"))
        np.ascontiguousarray(har[0].T.numpy(), np.float32).tofile(os.path.join(d, "har.f32"))
        np.ascontiguousarray(audio, np.float32).tofile(os.path.join(d, "ref.f32"))
        np.ascontiguousarray(ref_row[0].numpy(), np.float32).tofile(os.path.join(d, "style256.f32"))
        e2e = {"text": text, "lang": a.lang, "lang_index": lang_i, "voice": a.voice, "spk_index": spk_i,
               "phonemes": ps, "norm": norm, "ids": ids.tolist(), "words": words, "tok_word": list(tok_word),
               "n_groups": int(n_groups), "has_words": bool(n_groups == len(words)),
               "sp_ids": None if sp_ids is None else sp_ids.tolist(),
               "sp_owner": None if sp_owner is None else sp_owner.tolist(),
               "style_row": int(min(len(ps), len(m.packs[a.voice])) - 1),
               "dec_ids": dec_ids.tolist(), "codes": codes.tolist(), "dur": dur.tolist(), "seed": a.seed,
               "pause_ids": sorted(int(p) for p in fe.PAUSE_IDS), "breath_id": int(fe.BREATH_ID)}
        json.dump(e2e, open(os.path.join(d, "e2e.json"), "w"), ensure_ascii=False)
        np.ascontiguousarray(H[0].numpy(), np.float32).tofile(os.path.join(d, "H.f32"))
        np.ascontiguousarray(word_vec[0].numpy(), np.float32).tofile(os.path.join(d, "word_vec.f32"))
        ent = {"id": fid, "text": text, "T": T, "F": int(har.shape[-1]), "n_samples": int(audio.shape[0]),
               "audio_s": audio.shape[0] / 24000.0, "n_tokens": int(len(ids)), "n_dec": int(len(dec_ids)),
               "synth_sentence_bitwise_equal": bool(same),
               "ref_sha256": hashlib.sha256(audio.tobytes()).hexdigest()}
        man["fixtures"].append(ent)
        print(json.dumps(ent), flush=True)
    man["total_audio_s"] = sum(f["audio_s"] for f in man["fixtures"])
    json.dump(man, open(os.path.join(a.out, "fixtures.json"), "w"), indent=1, ensure_ascii=False)
    with open(os.path.join(a.out, "fixtures.idx"), "w") as f:
        for e in man["fixtures"]:
            f.write(f"{e['id']} {e['T']} {e['F']} {e['n_samples']}\n")
    print("TOTAL_AUDIO_S", man["total_audio_s"])


if __name__ == "__main__":
    main()
