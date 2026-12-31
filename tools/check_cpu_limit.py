#!/usr/bin/env python3
"""Do the engines stay within a container's CPU quota? Linux, root, systemd.

  check_cpu_limit.py MULTIMODAL QUOTA MODEL...

Serves each pulled model on the CPU under the quota, sends two requests and counts the runner's threads that did work
for the second one. More of them than the quota (plus two, for threads that only pass work on) fails; Kokoro and Sano
keep their counts and fail here by intent."""
import json, os, pathlib, subprocess, sys, time, urllib.request, wave

PORT = 18797
ASR = ("asr", "moonshine", "whisper", "parakeet", "cohere", "indic", "wespeaker", "diarization", "ast-")


def ticks(pid):
    """CPU time of every thread of the children of pid."""
    out = {}
    for proc in pathlib.Path("/proc").glob("[0-9]*"):
        try:
            if f"PPid:\t{pid}\n" not in (proc / "status").read_text():
                continue
            for task in (proc / "task").iterdir():
                fields = (task / "stat").read_text().rsplit(")", 1)[1].split()
                out[task.name] = int(fields[11]) + int(fields[12])
        except OSError:
            pass
    return out


def request(model, audio):
    url = f"http://127.0.0.1:{PORT}/v1/audio/"
    if any(part in model for part in ASR):
        args = [url + "transcriptions", "-F", f"model={model}", "-F", f"file=@{audio}"]
    else:
        body = {"model": model, "input": "A container may use only some of the processors that it can see."}
        args = [url + "speech", "-H", "Content-Type: application/json", "-d", json.dumps(body)]
    subprocess.run(["curl", "-sSf", "-o", os.devnull, "--max-time", "900", *args], check=True)


def main(multimodal, quota, *models):
    audio = pathlib.Path("check_cpu_limit.wav")
    with wave.open(str(audio), "wb") as w:  # ten seconds of a quiet tone
        w.setparams((1, 2, 16000, 0, "NONE", ""))
        w.writeframes(b"".join(int(3000 * ((i // 40) % 2 * 2 - 1)).to_bytes(2, "little", signed=True) for i in range(160000)))
    failed = []
    for model in models:
        server = subprocess.Popen(["systemd-run", "-q", "--scope", "-p", f"CPUQuota={int(float(quota) * 100)}%",
                                   multimodal, "serve", "--device", "cpu", "--port", str(PORT)],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for _ in range(300):
                try:
                    urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=2)
                    break
                except OSError:
                    time.sleep(0.1)
            request(model, audio)
            before = ticks(server.pid)
            request(model, audio)
            worked = sum(1 for task, t in ticks(server.pid).items() if t - before.get(task, 0) > 1)
            print(f"{model}: {worked} threads worked under a quota of {quota}", flush=True)
            if worked > float(quota) + 2:
                failed.append(model)
        except subprocess.CalledProcessError:
            print(f"{model}: the request failed", flush=True)
            failed.append(model)
        finally:
            server.terminate()
            server.wait(60)
    if failed:
        sys.exit("over the quota or failed: " + " ".join(failed))


if __name__ == "__main__":
    main(*sys.argv[1:])
