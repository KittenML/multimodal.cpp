#!/usr/bin/env python3
# Runner (multimodal-server) over the accuracy set, one server per pack.
# usage: run_ours.py ACC_DIR BIN_DIR PACK_GGUF MODEL_NAME DEVICE_KIND OUT.json [LANES_JSON]
import json, os, re, subprocess, sys, threading, time, urllib.request
acc, bindir, pack, model, kind, out = sys.argv[1:7]
lanes = sys.argv[7] if len(sys.argv) > 7 else None
port = int(os.environ.get("PORT", "8000"))
files = json.load(open(f"{acc}/manifest.json"))["files"]
cfg = {"engines": {"e": {"device_kind": kind}}, "models": [{"name": model, "backend": "multimodal", "engine": "e", "pack": pack}]}
if lanes: cfg["engines"]["e"]["lanes_json"] = lanes
cp = out + ".server.json"; json.dump(cfg, open(cp, "w"))
cmd = [f"{bindir}/multimodal-server", "--config", cp, "--port", str(port)] + (["--lanes-json", lanes] if lanes else [])
env = dict(os.environ); env["LD_LIBRARY_PATH"] = f"{bindir}/../ggml-sdk/lib:{bindir}"
peak = [0]; stop = [False]
def poll():
    p = subprocess.Popen(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-lms", "50"], stdout=subprocess.PIPE, text=True)
    for l in p.stdout:
        if stop[0]: break
        try: peak[0] = max(peak[0], int(l.strip()))
        except ValueError: pass
    p.terminate()
if kind == "cuda": threading.Thread(target=poll, daemon=True).start()
time.sleep(0.5); base_gpu = peak[0]
def ok(u):
    try:
        with urllib.request.urlopen(u, timeout=2) as r: return r.status == 200
    except Exception: return False
log = open(out + ".server.log", "w")
def start():
    t0 = time.perf_counter()
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    ready = None
    while time.perf_counter() - t0 < 600:
        if p.poll() is not None: break
        if ok(f"http://127.0.0.1:{port}/health") or ok(f"http://127.0.0.1:{port}/v1/models"): ready = time.perf_counter() - t0; break
        time.sleep(0.05)
    if ready is None: sys.exit(f"server not ready rc={p.poll()}")
    return p, ready
p0, ready_first = start(); p0.terminate(); p0.wait(30); time.sleep(1)   # 1st start after download = "cold" (container cannot drop the page cache)
p, ready = start()                                                       # restart = "warm"
def post(path, lang):
    r = subprocess.run(["curl", "-sS", "-o", "-", "-w", "\n__T=%{time_total} __C=%{http_code}", f"http://127.0.0.1:{port}/v1/audio/transcriptions",
                        "-F", f"model={model}", "-F", f"file=@{path}", "-F", f"language={lang}", "-F", "response_format=text"], capture_output=True, text=True)
    m = re.search(r"__T=([\d.]+) __C=(\d+)", r.stdout)
    body = r.stdout[: r.stdout.rfind("\n__T=")] if m else r.stdout
    return body.strip(), float(m.group(1)) if m else None, m.group(2) if m else None
first = post(f"{acc}/audio/jfk.wav", "en")  # first request: includes lazy init, not part of the set
res = {}
for f in files:
    text, dt, code = post(f"{acc}/{f['file']}", f["language"])
    res[f["file"]] = {"text": text if code == "200" else None, "latency_s": dt, "audio_s": f["duration_s"], **({"error": text[:300]} if code != "200" else {})}
    print(f["file"], dt, code, flush=True)
st = open(f"/proc/{p.pid}/status").read()
hwm = int(re.search(r"VmHWM:\s+(\d+)", st).group(1)) / 1024
stop[0] = True; time.sleep(0.2)
p.terminate()
try: p.wait(20)
except Exception: p.kill()
json.dump({"meta": {"engine": "multimodal.cpp runner", "pack": os.path.basename(pack), "model": model, "device_kind": kind, "ready_first_start_s": round(ready_first, 3), "ready_warm_restart_s": round(ready, 3),
            "first_request_s": first[1], "first_text": first[0], "server_vmhwm_mib": round(hwm, 1), "gpu_used_peak_mib_nvidia_smi_50ms_whole_device": peak[0] if kind == "cuda" else None,
            "gpu_used_before_mib": base_gpu if kind == "cuda" else None, "cmd": " ".join(cmd)}, "results": res}, open(out, "w"), ensure_ascii=False, indent=1)
