# Builds the frozen Cohere accuracy set from google/fleurs parquet files (revision pinned below).
# usage: python build_set.py OUT_DIR FLEURS_DIR   (FLEURS_DIR/parquet-data/<config>/test-00000-of-00001.parquet)
import json, hashlib, io, sys, wave, glob
import numpy as np, soundfile as sf, pyarrow.parquet as pq
from scipy.signal import resample_poly
from math import gcd
REV = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
DL = sys.argv[2] if len(sys.argv) > 2 else "fleurs-dl"
OUT = sys.argv[1] if len(sys.argv) > 1 else "accuracy"
LANGS = {"ar": "ar_eg", "de": "de_de", "el": "el_gr", "en": "en_us", "es": "es_419", "fr": "fr_fr", "it": "it_it", "ja": "ja_jp",
         "ko": "ko_kr", "nl": "nl_nl", "pl": "pl_pl", "pt": "pt_br", "vi": "vi_vn", "zh": "cmn_hans_cn"}
import os; os.makedirs(f"{OUT}/audio", exist_ok=True)
files = []
def to16k(raw):
    x, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    x = x.mean(1)
    if sr != 16000:
        g = gcd(sr, 16000); x = resample_poly(x, 16000 // g, sr // g).astype("float32")
    return x
def save(name, x):
    p = f"{OUT}/audio/{name}"; os.makedirs(os.path.dirname(p), exist_ok=True)
    sf.write(p, np.clip(x, -1, 1), 16000, subtype="PCM_16")
    return hashlib.sha256(open(p, "rb").read()).hexdigest(), len(x) / 16000
def rows(l):
    return pq.ParquetFile(f"{DL}/parquet-data/{LANGS[l]}/test-00000-of-00001.parquet").iter_batches(batch_size=200)
def src(l, i, r): return f"google/fleurs config={LANGS[l]} split=test row={i} id={r['id']} file_name={r['path'] if 'path' in r else ''}"
LONG = {"en": 10, "de": 10}  # start row of the long recording (rows 0-9 are the short set)
for l in LANGS:
    all_rows = []
    for b in rows(l):
        all_rows += b.to_pylist()
        if len(all_rows) >= 200: break
    for i, r in enumerate(all_rows[:10]):
        a = r["audio"]; x = to16k(a["bytes"])
        name = f"{l}/{l}-{i:02d}.wav"; sha, dur = save(name, x)
        files.append({"file": f"audio/{name}", "language": l, "kind": "short", "reference": r["raw_transcription"], "duration_s": round(dur, 2),
                      "source": f"google/fleurs config={LANGS[l]} split=test row={i} id={r['id']}", "revision": REV, "sha256": sha})
    if l in LONG:
        parts, refs, ids, t = [], [], [], 0
        gap = np.zeros(8000, dtype="float32")
        for i in range(LONG[l], len(all_rows)):
            x = to16k(all_rows[i]["audio"]["bytes"]); parts += [x, gap]; refs.append(all_rows[i]["raw_transcription"]); ids.append(all_rows[i]["id"])
            t += len(x) / 16000 + 0.5
            if t > 200: break
        sha, dur = save(f"long/long-{l}.wav", np.concatenate(parts))
        files.append({"file": f"audio/long/long-{l}.wav", "language": l, "kind": "long", "reference": " ".join(refs), "duration_s": round(dur, 2),
                      "source": f"google/fleurs config={LANGS[l]} split=test rows {LONG[l]}..{LONG[l]+len(refs)-1} (ids {ids[0]}..{ids[-1]}) concatenated in order with 0.5 s of silence between utterances", "revision": REV, "sha256": sha})
    print(l, len(all_rows), flush=True)
json.dump(files, open(f"{OUT}/_files_partial.json", "w"), ensure_ascii=False)  # manifest.json = this list plus jfk.wav and the header fields (see manifest.json)
