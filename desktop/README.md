# Multimodal desktop app

The [web page of `multimodal serve`](../docs/ui.md) as an app. Open it: it installs the engine with [`install.sh`](../install.sh) or [`install.ps1`](../install.ps1) if it is not there, starts `multimodal serve` on `127.0.0.1` and shows the page. If your own `multimodal serve` already runs, it uses that one; a server of another user of the computer is left alone. Closing the app, or ending it by force, stops only the server it started. Download models from the page.

The engine's requirements apply ([install](../docs/install.md)): macOS 15 on Apple silicon, 64-bit Windows, or x86-64 Linux with glibc 2.36 (Ubuntu 24.04, Debian 12) or newer.

## Install

Installers are artifacts of the [Desktop app workflow](../../../actions/workflows/desktop.yml). Open a run and download the one for your system. They are not signed by a developer certificate, so each system asks once:

| System | File | First open |
|---|---|---|
| macOS | `.dmg`, drag the app to Applications | macOS says it cannot verify the app. Choose Done, then System Settings → Privacy & Security → Open Anyway. |
| Windows | `-setup.exe` | SmartScreen shows "Windows protected your PC". Choose More info → Run anyway. |
| Linux | `.deb`: `sudo apt install ./Multimodal_*.deb` | None. |
| Linux | `.AppImage`: `chmod +x Multimodal_*.AppImage`, then run it | None. It needs `libfuse2`, or run it with `APPIMAGE_EXTRACT_AND_RUN=1`. |

The microphone asks for permission the first time on macOS.

## Usage statistics

The app sends anonymous statistics to PostHog, under a random number made at first start:

- the app was opened, and its version;
- the app installed the engine: which version, and how long it took;
- a model you download in the app;
- for each request you make in the app: the route, the model, the status and how long it took;
- the system, the processor or graphics card, and the memory.

Requests from the command line or other programs, to the same server or another, are not reported.

It never sends prompts, audio, images, text, file names, paths or user names, and asks PostHog not to record your address. A notice says this on first start, and nothing is sent before you answer it. Turn it off at any time: **Privacy → Send anonymous usage statistics**.

## Build

Needs Rust, Node.js and the [Tauri prerequisites](https://tauri.app/start/prerequisites/).

```sh
cd desktop/src-tauri
npx @tauri-apps/cli@2 icon ../ui/icon.svg
npx @tauri-apps/cli@2 build
```

The statistics go to the PostHog project of `POSTHOG_PROJECT_TOKEN` at build time (`POSTHOG_HOST` for another region). A build without it sends nothing and shows no notice.
