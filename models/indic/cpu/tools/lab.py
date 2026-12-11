#!/usr/bin/env python3
"""Fresh-process interleaved rounds for Indic CPU arms, using the board's unchanged ASR client.

Each (round, arm) cell: start the server pinned to the server CPUs (taskset), wait for /health,
send untimed warmups, run closed-loop levels with `python -m asr.client` pinned to the client
CPUs, sample the server's VmHWM/RSS, stop the server. Arms run in the order the spec lists per
round (use ABBA / Williams orders). Existing cell directories are never overwritten.

  python lab.py spec.json            # run from the board repository root on the CPU host
"""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.request


def get(url, timeout=5):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read())


def proc_mem(pid):
    out = {}
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith(("VmHWM", "VmRSS")):
                k, v = line.split(":")
                out[k] = int(v.split()[0]) / 1024.0  # MiB
    except OSError:
        pass
    return out


def quiet_receipt():
    """Host load just before a cell (contention warning only; loadavg is host-wide)."""
    try:
        la = Path("/proc/loadavg").read_text().split()[:3]
        a = [int(x) for x in Path("/proc/stat").read_text().splitlines()[0].split()[1:]]
        time.sleep(1.0)
        b = [int(x) for x in Path("/proc/stat").read_text().splitlines()[0].split()[1:]]
        d = [y - x for x, y in zip(a, b)]
        busy = 1 - (d[3] + d[4]) / max(1, sum(d))
        return {"loadavg": la, "busy_fraction_1s": round(busy, 4)}
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}


def run_cell(spec, arm, rnd, out):
    out.mkdir(parents=True, exist_ok=False)
    receipt = quiet_receipt()
    port = arm["port"]
    env = {**os.environ, **arm.get("env", {}), "CUDA_VISIBLE_DEVICES": ""}
    argv = ["taskset", "-c", arm.get("server_cpus", spec["server_cpus"]), *arm["argv"]]
    if arm.get("stats_log"):
        argv += ["--stats-log", str(out / "engine-stats.jsonl")]
    if arm.get("config_file"):  # e.g. multimodal-server's models.json, written fresh for every cell
        cf = Path(arm["config_file"]["path"])
        cf.parent.mkdir(parents=True, exist_ok=True)
        cf.write_text(json.dumps(arm["config_file"]["json"], indent=1) + "\n")
        (out / "server-config.json").write_text(cf.read_text())
    log = open(out / "server.log", "wb")
    t0 = time.time()
    p = subprocess.Popen(argv, cwd=arm.get("cwd", spec["board"]), env=env, stdout=log, stderr=subprocess.STDOUT,
                         start_new_session=True)
    health = None
    while time.time() - t0 < arm.get("load_timeout_s", 900):
        if p.poll() is not None:
            break
        try:
            health = get(f"http://127.0.0.1:{port}{arm.get('health_path', '/health')}")
            break
        except Exception:
            time.sleep(0.25)
    ready_s = time.time() - t0
    cell = {"arm": arm["label"], "round": rnd, "argv": argv, "env_overrides": arm.get("env", {}), "host_quiet": receipt,
            "launch_to_ready_s": ready_s, "health": health, "levels": {}, "server_pid": p.pid}
    try:
        if health is None:
            cell["error"] = "server did not become ready"
            return cell
        mem_after_load = proc_mem(p.pid)
        client = ["taskset", "-c", spec["client_cpus"], spec["python_client"], "-m", "asr.client",
                  "--endpoint", f"http://127.0.0.1:{port}/v1/audio/transcriptions",
                  "--model", "ai4bharat/indic-conformer-600m-multilingual", "--language", spec.get("language", "hi"),
                  "--timeout-s", "900"]
        # Untimed warmup: distinct warmup fixtures, at the arm's worker count so every worker runs.
        wc = max(1, arm.get("workers", 1))
        subprocess.run(client + ["--fixtures", spec["warmup_fixtures"], "--mode", "closed", "--concurrency",
                                 str(wc), "--output", str(out / "warmup")], cwd=spec["board"], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for c in arm.get("levels", spec["levels"]):
            if spec.get("warm_each_level") and c > wc:  # the warm-up set has 8 clips: concurrency min(c, 8)
                subprocess.run(client + ["--fixtures", spec["warmup_fixtures"], "--mode", "closed", "--concurrency",
                                         str(min(c, 8)), "--output", str(out / f"warmup-c{c}")], cwd=spec["board"], check=True,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            d = out / f"closed-c{c}"
            subprocess.run(client + ["--fixtures", spec["fixtures"], "--mode", "closed", "--concurrency", str(c),
                                     "--output", str(d)], cwd=spec["board"], check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            s = json.loads((d / "summary.json").read_text())
            cell["levels"][f"c{c}"] = {"throughput_rps": s["throughput_rps"], "p50_ms": s["complete_ms"]["p50"],
                                       "p95_ms": s["complete_ms"]["p95"], "rtf_p50": s["rtf"]["p50"],
                                       "complete": s["complete_requests"], "planned": s["planned_requests"],
                                       "corpus_wer": s["corpus_wer"],
                                       "schedule": s["client_schedule_verdict"]}
        op = spec.get("open")  # open loop (Poisson arrivals, board client), ascending rates, stop at the first failure
        if op:
            cell["open"] = {}
            for rate in op["rates"]:
                d = out / f"open-r{rate}"
                subprocess.run(client + ["--fixtures", op["fixtures"], "--mode", "open", "--rate-rps", str(rate),
                                         "--limit", str(op.get("limit", 0)), "--seed", str(op.get("seed", 0)),
                                         "--output", str(d)], cwd=spec["board"], check=False,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                s = json.loads((d / "summary.json").read_text())
                ok = (s["complete_requests"] >= 0.99 * s["planned_requests"] and s["rtf"]["p95"] is not None
                      and s["rtf"]["p95"] <= 1.0)
                cell["open"][f"r{rate}"] = {"offered_rps": rate, "throughput_rps": s["throughput_rps"],
                                            "complete": s["complete_requests"], "planned": s["planned_requests"],
                                            "rtf_p95": s["rtf"]["p95"], "p50_ms": s["complete_ms"]["p50"],
                                            "p95_ms": s["complete_ms"]["p95"], "corpus_wer": s["corpus_wer"],
                                            "slo_pass": ok, "capacity_verdict": s.get("capacity_verdict")}
                if not ok:
                    break
        cell["memory_mib"] = {"after_load": mem_after_load, "end": proc_mem(p.pid)}
    except Exception as e:  # noqa: BLE001  (recorded in the cell; the lab continues with the next cell)
        cell["error"] = f"{type(e).__name__}: {e}"
    finally:
        try:
            os.killpg(p.pid, signal.SIGTERM)
            p.wait(timeout=30)
        except Exception:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except Exception:
                pass
            p.wait()
        log.close()
        (out / "cell.json").write_text(json.dumps(cell, indent=1) + "\n")
    return cell


def main():
    spec = json.loads(Path(sys.argv[1]).read_text())
    root = Path(spec["output"])
    root.mkdir(parents=True, exist_ok=True)
    arms = {a["label"]: a for a in spec["arms"]}
    results = []
    for rnd, order in enumerate(spec["orders"]):
        for label in order:
            cell = run_cell(spec, arms[label], rnd, root / f"r{rnd:02d}-{label}")
            results.append(cell)
            print(json.dumps({"round": rnd, "arm": label, "ready_s": round(cell["launch_to_ready_s"], 2),
                              **{k: {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()
                                     if kk in ("throughput_rps", "p50_ms", "p95_ms", "corpus_wer", "complete")}
                                 for k, v in cell["levels"].items()},
                              "hwm_mib": cell.get("memory_mib", {}).get("end", {}).get("VmHWM"),
                              "error": cell.get("error")}), flush=True)
    (root / "lab.json").write_text(json.dumps({"spec": spec, "cells": results}, indent=1) + "\n")


if __name__ == "__main__":
    main()
