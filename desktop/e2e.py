#!/usr/bin/env python3
"""Checks the built desktop app the way a user meets it, on a computer it may change. Run by
.github/workflows/desktop.yml.

  python3 e2e.py installed APP  an installed app where the engine is not: it installs it and shows the page, quitting
                                stops the server, the second start is timed, and ending the app by force stops the
                                server too
  python3 e2e.py hooked APP     a build with the e2e feature, a test token and POSTHOG_HOST=http://127.0.0.1:8765:
                                what is sent and that other programs' requests are not, the off switch, Report a
                                problem, the microphone, links to other sites, saving a file and saying so, reusing a
                                running server, a server that stops, a newer engine
"""
import atexit
import ctypes
import getpass
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import psutil

HERE = pathlib.Path(__file__).resolve().parent
OUT = pathlib.Path(os.environ.get("E2E_OUT", "e2e-out")).resolve()
HOME = pathlib.Path.home()
WINDOWS, MAC = sys.platform == "win32", sys.platform == "darwin"
if WINDOWS:
    DATA = pathlib.Path(os.environ["APPDATA"]) / "com.kittenml.multimodal"
    PREFIX = pathlib.Path(os.environ["LOCALAPPDATA"]) / "Programs" / "Multimodal.cpp"
    ENGINE = PREFIX / "bin" / "multimodal.exe"
else:
    DATA = HOME / ("Library/Application Support" if MAC else ".local/share") / "com.kittenml.multimodal"
    PREFIX = HOME / ".local" / "lib" / "multimodal"
    ENGINE = HOME / ".local" / "bin" / "multimodal"
ENGINE_NAMES = {"multimodal", "multimodal.exe", "multimodal-server", "multimodal-server.exe"}
BEGAN = time.time()  # processes older than this check are not the app's


def get(url):
    try:
        return urllib.request.urlopen(url, timeout=2).read()
    except OSError:
        return None


def server_up():
    return get("http://127.0.0.1:8000/health") is not None


def engine_processes():
    return [p for p in psutil.process_iter(["name", "create_time"])
            if p.info["name"] in ENGINE_NAMES and (p.info["create_time"] or 0) >= BEGAN]


def wait(what, seconds, check):
    end = time.time() + seconds
    while time.time() < end:
        value = check()
        if value:
            return value
        time.sleep(0.5)
    screenshot("timeout")
    raise AssertionError(f"timed out: {what}")


def clean_up():
    """A failed check must not leave the app running: the workflow step would wait for it."""
    for process in psutil.Process().children(recursive=True):
        try:
            process.kill()
        except psutil.Error:
            pass
    log = DATA / "server.log"
    if log.exists():
        print("server.log, last lines:", *log.read_text(errors="replace").splitlines()[-20:], sep="\n")


def fresh():
    """A computer where neither the app nor the engine has run."""
    shutil.rmtree(DATA, ignore_errors=True)
    shutil.rmtree(PREFIX, ignore_errors=True)
    if not WINDOWS:
        ENGINE.unlink(missing_ok=True)


def screenshot(name):
    path = str(OUT / f"{name}.png")
    if MAC:
        command = ["screencapture", "-x", path]
    elif WINDOWS:
        command = ["powershell", "-NoProfile", "-Command",
                   "Add-Type -AssemblyName System.Windows.Forms,System.Drawing; "
                   "$b = [System.Windows.Forms.Screen]::PrimaryScreen.Bounds; "
                   "$p = New-Object System.Drawing.Bitmap $b.Width, $b.Height; "
                   "[System.Drawing.Graphics]::FromImage($p).CopyFromScreen($b.Location, [System.Drawing.Point]::Empty, $b.Size); "
                   f"$p.Save('{path}')"]
    else:
        command = ["import", "-window", "root", path]
    subprocess.run(command, check=False)


class App:
    def __init__(self, path, name, env=None):
        self.lines, self.times = [], []
        self.started = time.time()
        self.process = subprocess.Popen([path], env={**os.environ, **(env or {})}, stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, encoding="utf-8", errors="replace")
        threading.Thread(target=self.read, args=(OUT / f"{name}.log",), daemon=True).start()

    def read(self, log):
        with open(log, "w", encoding="utf-8") as file:
            for line in self.process.stdout:
                self.times.append(time.time())
                self.lines.append(line.rstrip())
                file.write(f"{time.time() - self.started:7.1f} {line}")
                file.flush()
                print(f"  {log.stem} {time.time() - self.started:7.1f} {line.rstrip()}", flush=True)

    def heard(self, start):
        """When the app first said this, also after it has shown an error."""
        return next((when for when, line in zip(self.times, self.lines) if line.startswith(start)), None)

    def alive(self):
        assert self.process.poll() is None, f"the app ended with {self.process.returncode}: {self.lines[-20:]}"
        failed = next((line for line in self.lines if line.startswith("failed: ")), None)
        assert not failed, f"the app shows an error: {self.lines[-20:]}"

    def said(self, start):
        self.alive()
        return next((line for line in self.lines if line.startswith(start)), None)

    def page_loaded(self):
        """The server's log shows what the page in the window asked for."""
        self.alive()
        log = DATA / "server.log"
        return log.exists() and log.stat().st_mtime >= self.started and "GET /v1/models " in log.read_text(errors="replace")

    def quit(self):
        """As the user closes it, so that the app gets to stop what it started."""
        if WINDOWS:  # the main window, as its close button does: taskkill may close the report window instead
            window = ctypes.windll.user32.FindWindowW(None, "Multimodal.cpp")
            assert window, "no main window to close"
            ctypes.windll.user32.PostMessageW(window, 0x10, 0, 0)  # WM_CLOSE
        elif MAC:
            swift = f"import AppKit; NSRunningApplication(processIdentifier: {self.process.pid})!.terminate()"
            subprocess.run(["swift", "-e", swift], check=True)
        else:
            subprocess.run(["wmctrl", "-c", "Multimodal.cpp"], check=True)
        self.process.wait(timeout=60)


def memory(app):
    """MB of the app's own processes (PSS on Linux, resident elsewhere) and of the idle engine."""
    root = psutil.Process(app.process.pid)
    family = [root, *root.children(recursive=True)]
    if MAC:  # WebKit's processes are started by the system, not by the app
        family += [p for p in psutil.process_iter(["name", "create_time"])
                   if (p.info["name"] or "").startswith("com.apple.WebKit") and p.info["create_time"] >= app.started - 1]
    totals, each = {"app": 0.0, "engine": 0.0}, []
    for process in family:
        try:
            linux = sys.platform.startswith("linux")
            size = (process.memory_full_info().pss if linux else process.memory_info().rss) / 1e6
            private = process.memory_full_info().uss / 1e6 if WINDOWS else None
            name = process.name()
        except psutil.Error:
            continue
        totals["engine" if name in ENGINE_NAMES else "app"] += size
        each.append({"name": name, "mb": round(size, 1), **({"private_mb": round(private, 1)} if private else {})})
    return {**{key: round(value) for key, value in totals.items()}, "processes": each}


def force_quit(app):
    """As a crash or the task manager would: the app gets no say."""
    root = psutil.Process(app.process.pid)
    if not root.name().startswith("multimodal-desk"):  # an AppImage's launcher
        root = next(p for p in root.children() if p.name().startswith("multimodal-desk"))
    root.kill()


def installed(path):
    if WINDOWS:  # the engine's own folder, the same whatever the case: clearing its models must not take the app
        home = os.path.normcase(os.path.join(os.environ["LOCALAPPDATA"], "multimodal")) + os.sep
        assert not os.path.normcase(path).startswith(home), f"the app is installed in the engine's folder: {path}"
    fresh()
    # The installers carry the project's real token: the notice counts as answered, with statistics off.
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "settings.json").write_text(json.dumps({"notice_seen": True, "telemetry": False}))
    app = App(path, "first-run")

    def pictures():  # beside the wait, so that they do not count in its time
        for seconds in (3, 8, 20):
            time.sleep(max(0, app.started + seconds - time.time()))
            screenshot(f"starting-{seconds}s")

    threading.Thread(target=pictures, daemon=True).start()
    wait("the page in the window", 900, app.page_loaded)
    first = time.time() - app.started
    time.sleep(10)
    screenshot("page")
    used = memory(app)
    app.quit()
    wait("the server gone after quitting", 30, lambda: not server_up() and not engine_processes())
    app = App(path, "second-run")
    wait("the page on the second start", 120, app.page_loaded)
    second = time.time() - app.started
    app.quit()
    wait("the server gone after quitting", 30, lambda: not server_up() and not engine_processes())
    app = App(path, "forced")
    wait("the page before the app is ended by force", 120, app.page_loaded)
    force_quit(app)
    wait("the server gone after the app was ended by force", 30, lambda: not server_up() and not engine_processes())
    return {"first_start_s": round(first, 1), "second_start_s": round(second, 1), "memory": used}


def mock_posthog():
    events, arrived = [], {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            raw = self.rfile.read(int(self.headers["Content-Length"])).decode()
            assert self.path == "/i/v0/e/", self.path
            arrived[raw] = time.time()
            events.append(raw)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"status":1}')

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 8765), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return events, arrived


def another_program():
    """Uses the app's server as a terminal or another app would: none of it is the person's use of this app."""
    def post(path, body):
        request = urllib.request.Request("http://127.0.0.1:8000" + path, json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(request, timeout=60).read()
        except urllib.error.HTTPError:
            pass  # a refused request is listed by the server too

    post("/v1/audio/translations", {})
    post("/v1/models/pull", {"model": "kitten-tts-nano-0.8:int8"})
    wait("the other program's download", 600, lambda: "int8" in next(
        model for model in json.loads(get("http://127.0.0.1:8000/v1/models") or b'{"data": []}')["data"]
        if model["id"] == "kitten-tts-nano-0.8").get("pulled_precisions", []))


def check_events(events):
    for raw in events:
        for private in ("xyzzyplugh", "secret", str(HOME), "/home/", "/Users/", "Users\\", getpass.getuser() + "/"):
            assert private not in raw, f"{private!r} was sent: {raw}"
    bodies = [json.loads(raw) for raw in events]
    for body in bodies:
        assert body["api_key"] == "phc_e2e" and len(body["distinct_id"]) == 36
        assert body["properties"]["$ip"] == "0.0.0.0" and body["properties"]["$process_person_profile"] is False
        country = body["properties"].get("country")
        if WINDOWS or MAC:
            assert re.fullmatch("[A-Z]{2}", country or ""), f"no country from the region setting: {body}"
        else:
            assert country == "OM", f"not the country of LC_ADDRESS: {body}"
    by_name = {}
    for body in bodies:
        if body["event"] != "problem_report":  # checked by itself
            by_name.setdefault(body["event"], []).append({k: v for k, v in body["properties"].items() if not k.startswith("$")})
    assert set(by_name) == {"app_opened", "engine_installed", "model_downloaded", "request"}, by_name
    requests = by_name["request"]
    assert all(r["route"] != "/v1/audio/translations" for r in requests), f"another program's request was counted: {requests}"
    downloads = [d["model"] for d in by_name["model_downloaded"]]
    assert downloads == ["kitten-tts-nano-0.8:f32"], f"another program's download was counted: {downloads}"
    always = {"route", "model", "status", "duration_ms", "app_version", "os", "arch", "country"}
    sizes = {"characters", "audio_in_s", "audio_out_s", "width", "height", "images", "video_frames", "steps", "feature"}
    assert all(always <= set(r) <= always | sizes for r in requests), requests

    def made(**wanted):
        assert any(all(r.get(key) == value for key, value in wanted.items()) for r in requests), (wanted, requests)

    spoken = [r for r in requests if r["model"] == "kitten-tts-nano-0.8:f32" and r["status"] < 400 and "feature" not in r]
    assert len(spoken) == 2 and all(r.get("audio_out_s", 0) > 0 for r in spoken), spoken
    made(route="/v1/audio/speech", characters=len("Hello, xyzzyplugh."))
    made(route="/v1/generate", characters=10, feature="cloned_voice", audio_in_s=1)
    made(route="/v1/generate", characters=10, feature="saved_voice")
    made(model="flux-2-klein-4b", feature="image_edit", width=512, height=256, steps=4, images=1, audio_in_s=None)
    made(model="wan2.2-ti2v-5b", width=512, height=256, video_frames=9, steps=4, feature=None)
    made(route="/v1/audio/transcriptions", feature="recording", audio_in_s=1)
    made(route="/v1/audio/transcriptions", feature="file", audio_in_s=1)
    made(route="/v1/audio/transcriptions/stream", feature="live", audio_in_s=1)
    assert {(r["route"], r["model"], r["status"] < 400) for r in requests} >= {
        ("/v1/audio/speech", "kitten-tts-nano-0.8:f32", True), ("/v1/audio/speech", "other", False),
        ("/v1/audio/transcriptions/stream", "other", True)}, requests
    assert by_name["app_opened"][0]["ram_gb"] > 0, by_name
    return by_name


def report(app, events, arrived, start, name):
    """Help → Report a problem…: what the window shows is what is sent, and only once Send is pressed. `start` is how
    many events there were before the app started."""
    if not WINDOWS and not MAC:  # the real menu: F10 opens Tools, Help is next to it, and Report a problem comes first
        subprocess.run(["xdotool", "search", "--onlyvisible", "--name", "^Multimodal.cpp$", "windowactivate", "--sync"], check=True)
        time.sleep(1)
        subprocess.run(["xdotool", "key", "--delay", "500", "F10", "Right", "Down"], check=True)
        screenshot(f"{name}-menu")
        subprocess.run(["xdotool", "key", "Return"], check=True)
    shown = wait("the report window", 60, lambda: app.said("TITLE E2E preview "))
    shown = urllib.parse.unquote(shown.removeprefix("TITLE E2E preview "))
    time.sleep(2)
    screenshot(name)
    assert wait("the report sent", 30, lambda: app.said("TITLE E2E report ")) == "TITLE E2E report Sent. Thank you."
    raws = [raw for raw in events[start:] if json.loads(raw)["event"] == "problem_report"]
    assert len(raws) == 1, raws
    waited = arrived[raws[0]] - app.heard("TITLE E2E preview ")
    assert waited > 4, f"sent {waited:.1f} s after it was shown: Send is pressed after 5 s"
    sent = [json.loads(raws[0])]
    properties = sent[0]["properties"]
    for key, value in [*sent[0].items(), *properties.items()]:
        if key != "properties":
            assert f"{key}: {value if isinstance(value, str) else json.dumps(value)}" in shown, (key, value, shown)
    assert properties["description"] == "E2E: it stopped", properties
    assert properties["engine_version"] and properties["ram_gb"] > 0 and properties["device"], properties
    assert properties["last_error"] == "HTTP 409 voice_exists", properties
    for private in ("xyzzyplugh", "secret", str(HOME), "/home/", "/Users/"):
        assert private not in json.dumps(sent), f"{private!r} is in the report: {sent}"
    return properties


def xdotool(*args):
    return subprocess.run(["xdotool", *args], check=True, capture_output=True, text=True).stdout.split()


def hold(way):
    """Presses the key of the dictation, or lets go of it."""
    xdotool(*(part for key in (("ctrl", "shift", "space") if way == "keydown" else ("space", "shift", "ctrl")) for part in (way, key)))


def dictate(app, path):
    """The key is free, and the sign says what is missing: a model for speech, on some of these machines also a microphone."""
    assert json.loads((DATA / "settings.json").read_text())["dictation"], app.lines[-20:]
    if WINDOWS or MAC:
        subprocess.run([path, "--dictate"], check=True, timeout=60)
    else:
        hold("keydown")
        hold("keyup")
    sign = wait("the sign of the dictation", 60, lambda: app.said("bar: problem "))
    assert sign.removeprefix("bar: problem ") in (
        "Download a speech model first.", "No microphone was found.", "The microphone cannot be used.",
        "Allow the microphone in the system's settings first.",
        "macOS does not let Multimodal type yet."), sign
    screenshot("dictation")


def dictate_words(app, speech):
    """Linux: what the microphone hears is typed into the window that was in front at the key press, and into no other.
    Turning dictation off ends a recording."""
    def said(start):
        return wait(f"the app saying “{start}”", 120, lambda: next((line for line in app.lines[begun:] if line.startswith(start)), None))

    def records():
        recorders = subprocess.run(["pactl", "list", "source-outputs"], check=True, capture_output=True, text=True).stdout
        return f'application.process.id = "{app.process.pid}"' in recorders

    model = "moonshine-streaming-tiny"
    pull = urllib.request.Request("http://127.0.0.1:8000/v1/models/pull", json.dumps({"model": model + ":q8_0"}).encode(),
                                  {"Content-Type": "application/json"})
    urllib.request.urlopen(pull, timeout=60).read()
    wait("the speech model", 600, lambda: any(one["id"] == model and one["pulled"]
                                              for one in json.loads(get("http://127.0.0.1:8000/v1/models") or b'{"data": []}')["data"]))
    typed = OUT / "typed.txt"
    subprocess.Popen(["xterm", "-T", "E2E typed", "-e", f"cat > '{typed}'"])
    terminal = xdotool("search", "--sync", "--name", "^E2E typed$")[-1]
    wait("the sign gone, which has the same name", 10, lambda: "bar:" in app.lines)
    settings = xdotool("search", "--onlyvisible", "--name", "^Dictation$")[-1]  # it came to offer the download
    for away in (False, True):
        begun = len(app.lines)
        xdotool("windowactivate", "--sync", terminal)
        hold("keydown")
        said("bar: listening ")
        subprocess.run(["paplay", str(speech)], check=True)
        if away:
            xdotool("windowactivate", "--sync", settings)
        hold("keyup")
        said("bar: done Another window is in front." if away else "dictation: typed ")
    xdotool("windowactivate", "--sync", terminal, "key", "ctrl+shift+Escape", "Return")
    words = wait("the typed words", 10, typed.read_text)
    assert len(re.findall("(?i)hello", words)) == 1, words
    assert "\x1b" in words, "the app kept the Escape key"
    begun = len(app.lines)
    hold("keydown")
    said("bar: listening ")
    assert records(), "the app does not record"
    x, y = app.said("TITLE E2E switch ").split()[-2:]
    xdotool("windowactivate", "--sync", settings, "mousemove", "--window", settings, x, y, "click", "1")
    wait("the end of the recording", 5, lambda: not records())
    time.sleep(1)  # the key repeats
    hold("keyup")
    time.sleep(1)
    screenshot("dictation-off")
    assert not json.loads((DATA / "settings.json").read_text())["dictation"], "the held key turned dictation on again"


def hooked(path):
    events, arrived = mock_posthog()
    env = {"E2E_SCRIPT": str(HERE / "e2e.js")}
    if not WINDOWS and not MAC:
        env["LC_ADDRESS"] = "en_OM.UTF-8"  # the region setting, which the country comes from
    downloads = HOME / "Downloads"
    downloads.mkdir(exist_ok=True)
    if not WINDOWS and not MAC:  # a desktop session has this; a build machine may not
        (HOME / ".config").mkdir(exist_ok=True)
        (HOME / ".config" / "user-dirs.dirs").write_text('XDG_DOWNLOAD_DIR="$HOME/Downloads"\n')
    for old in downloads.glob("multimodal-e2e*"):
        old.unlink()

    fresh()
    app = App(path, "tracking", env)
    wait("the first-run notice", 60, lambda: app.said("TITLE E2E notice"))
    time.sleep(2)
    screenshot("notice")
    assert not events, f"sent before the notice was answered: {events}"
    menu = [line.removeprefix("MENU Help: ") for line in app.lines if line.startswith("MENU Help: ")]
    assert menu[-3:] == ["Report a problem…", "Licences", "Send anonymous usage statistics"], menu
    probe = wait("the microphone check", 900, lambda: app.said("TITLE E2E probe "))
    tried = wait("the app's commands tried from the server's page", 60, lambda: app.said("TITLE E2E commands "))
    refused = {command: f"Command {command} not allowed by ACL" for command in
               ("report_draft", "report_send", "dictation", "dictation_set", "dictation_model", "dictation_download", "dictation_permit", "update")}
    assert json.loads(tried.removeprefix("TITLE E2E commands ")) == refused, tried
    done = wait("the requests", 600, lambda: app.said("TITLE E2E done") or app.said("TITLE E2E error"))
    assert done == "TITLE E2E done", done
    assert app.said("TITLE E2E note Saved to Downloads"), "the page was not told that the file was saved"
    opened = [line for line in app.lines if line.startswith("BROWSER ")]
    assert opened == ["BROWSER https://example.com/new", "BROWSER https://example.com/same", "BROWSER mailto:e2e@example.com?subject=It%27s%20%22here%22",
                      "BROWSER http://127.0.0.1:8765/"], opened
    wait("the events", 30, lambda: len(events) >= 5)
    another_program()
    time.sleep(8)
    screenshot("after-requests")
    sent = check_events(events)
    sent["problem_report"] = report(app, events, arrived, 0, "report")
    heard = json.loads(probe.removeprefix("TITLE E2E probe "))
    assert heard["secure"] and heard["media"] and heard["worklet"], f"the page cannot record: {heard}"
    if not WINDOWS and not MAC:  # the only build machine with a microphone, a pretend one
        assert heard.get("samples", 0) > 0, f"no sound reached the page: {heard}"
    saved = [file.name for file in downloads.glob("multimodal-e2e*")]
    app.quit()
    wait("the server gone after quitting", 30, lambda: not server_up() and not engine_processes())

    settings = json.loads((DATA / "settings.json").read_text())
    (DATA / "settings.json").write_text(json.dumps({**settings, "telemetry": False, "dictation": True,
                                                    "dictation_model": "moonshine-streaming-tiny"}))
    count = len(events)
    app = App(path, "switched-off", env)
    wait("the requests", 600, lambda: app.said("TITLE E2E done"))
    time.sleep(8)
    if not WINDOWS and not MAC:
        assert len(events) == count, f"sent while switched off: {events[count:]}"
    dictate(app, path)
    if not WINDOWS and not MAC:
        dictate_words(app, max(downloads.glob("multimodal-e2e*.wav"), key=lambda file: file.stat().st_mtime))
    report(app, events, arrived, count, "report-switched-off")
    assert len(events) == count + 1, f"sent while switched off: {events[count:]}"
    app.quit()
    wait("the server gone after quitting", 30, lambda: not server_up() and not engine_processes())

    server = subprocess.Popen([str(ENGINE), "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    wait("our own server", 60, server_up)
    before = (DATA / "server.log").stat().st_mtime
    app = App(path, "reuse", env)
    wait("the requests", 600, lambda: app.said("TITLE E2E done"))
    app.quit()
    time.sleep(3)
    assert server_up() and server.poll() is None, "quitting stopped a server the app did not start"
    assert (DATA / "server.log").stat().st_mtime == before, "the app started a second server"
    # A server that stops under the app: its page must not go on talking to whoever takes the port next.
    app = App(path, "server-gone", env)
    wait("the requests", 600, lambda: app.said("TITLE E2E done"))
    # An app that only looks now and then would be late here, if it looked when its page came and every 2 s after.
    time.sleep((0.3 - (time.time() - app.heard("TITLE Speech"))) % 2)
    server.terminate()
    server.wait(timeout=30)
    ended = time.time()
    left = wait("the app saying that the engine stopped", 30, lambda: app.heard("failed: The engine stopped"))
    wait("the app's own page with Try again", 30, lambda: app.heard("TITLE E2E shows Something went wrong, Try again"))
    assert left - ended < 0.5, f"the server's page stayed for {left - ended:.1f} s after its server"
    app.quit()
    if not WINDOWS:  # an old release's engine: the app offers the newest one and installs it
        newest = ENGINE.resolve()
        release = newest.parents[1]
        old = release.with_name(re.sub("^v[0-9.]+", "v0.0.1", release.name)) / "bin" / "multimodal"
        old.parent.mkdir(parents=True)
        old.write_text(f'#!/bin/sh\n[ "$1" = --version ] && exec echo multimodal v0.0.1\nexec "{newest}" "$@"\n')
        old.chmod(0o755)
        ENGINE.unlink()
        ENGINE.symlink_to(old)
        app = App(path, "update", env)
        offer = wait("the offer of a newer engine", 120, lambda: app.said("TITLE E2E offers "))
        assert "You have 0.0.1." in offer, offer
        time.sleep(1)
        screenshot("update")
        wait("the installation", 60, lambda: app.said("status: Installing the engine"))
        began = app.lines.index("status: Installing the engine")
        wait("the page of the newer engine", 900, lambda: app.alive() or any(line.startswith("TITLE Speech") for line in app.lines[began:]))
        assert ENGINE.resolve() not in (old, newest), "the newer engine was not installed"
        app.quit()
        wait("the server gone after quitting", 30, lambda: not server_up() and not engine_processes())
    return {"probe": heard, "saved": saved, "events": sent}


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    atexit.register(clean_up)
    mode, app_path = sys.argv[1:]
    result = {"installed": installed, "hooked": hooked}[mode](app_path)
    print(json.dumps(result, indent=1))
    name = f"{mode}-{pathlib.Path(app_path).suffix.lstrip('.') or 'app'}.json"
    (OUT / name).write_text(json.dumps(result, indent=1))
    if mode == "hooked" and not result["saved"]:
        sys.exit("the file the page saved did not reach the Downloads folder")
