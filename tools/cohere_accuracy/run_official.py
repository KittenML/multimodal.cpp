#!/usr/bin/env python3
# Official Transformers quickstart (BF16) over the accuracy set. Usage: run_official.py MANIFEST OUT.json [model_id] [revision]
import json, sys, time, subprocess, threading, os
t_import = time.perf_counter()
import torch, transformers
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
manifest, out = sys.argv[1], sys.argv[2]
model_id = sys.argv[3] if len(sys.argv) > 3 else "CohereLabs/cohere-transcribe-2.0"
rev = sys.argv[4] if len(sys.argv) > 4 else "e7a14c47621a0b2f905fe22e42f601ac0e218201"
base = os.path.dirname(os.path.abspath(manifest))
files = json.load(open(manifest))["files"]
t0 = time.perf_counter()
processor = AutoProcessor.from_pretrained(model_id, revision=rev)
model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, revision=rev, device_map="auto", dtype=torch.bfloat16)
torch.cuda.synchronize(); load_s = time.perf_counter() - t0
print("load_s", load_s, flush=True)
# peak device memory: poll nvidia-smi at 50 ms
peak = [0]; stop = [False]
def poll():
    p = subprocess.Popen(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-lms", "50"], stdout=subprocess.PIPE, text=True)
    for l in p.stdout:
        if stop[0]: break
        try: peak[0] = max(peak[0], int(l.strip()))
        except ValueError: pass
    p.terminate()
threading.Thread(target=poll, daemon=True).start()
def run(path, lang):
    inputs = processor.apply_transcription_request(path, language=lang).to(model.device, dtype=model.dtype)
    with torch.inference_mode():
        outputs = model.generate(**inputs)
    return processor.decode(outputs, skip_special_tokens=True, audio_chunk_index=inputs["audio_chunk_index"])[0]
run(f"{base}/audio/jfk.wav", "en")  # warm-up, not recorded
res = {}
for f in files:
    torch.cuda.synchronize(); t = time.perf_counter()
    text = run(f"{base}/{f['file']}", f["language"])
    torch.cuda.synchronize(); dt = time.perf_counter() - t
    res[f["file"]] = {"text": text, "latency_s": round(dt, 4), "audio_s": f["duration_s"]}
    print(f["file"], round(dt, 3), flush=True)
stop[0] = True
json.dump({"meta": {"engine": "official-transformers", "transformers": transformers.__version__, "torch": torch.__version__, "dtype": "bfloat16",
            "model": model_id, "revision": rev, "load_s": round(load_s, 3), "gpu_used_peak_mib_nvidia_smi_50ms": peak[0],
            "torch_max_memory_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
            "device": torch.cuda.get_device_name(0), "language_arg": "explicit per file"}, "results": res}, open(out, "w"), ensure_ascii=False, indent=1)
