# Multimodal desktop app

The [web page of `multimodal serve`](../docs/ui.md) as an app. Open it: it installs the engine with [`install.sh`](../install.sh) or [`install.ps1`](../install.ps1) if it is not there, starts `multimodal serve` on `127.0.0.1` and shows the page. If your own `multimodal serve` already runs, it uses that one; a server of another user of the computer is left alone. Closing the app, or ending it by force, stops only the server it started. Download models from the page. Links to other sites open in your browser, and saved files go to your Downloads folder.

When a newer engine is released, the app offers it at the next start and changes nothing before you choose **Update**. Your models, voices and history stay. The app offers no update for an engine that a package manager installed, that is in another folder or that was built from source.

To know this, the app asks GitHub at each start for the newest release's list of files, also with usage statistics off. GitHub then sees what it sees of any download, such as your internet address.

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

## Dictation

Hold a key, speak, let go, and the words are typed into the app you are in: an editor, a browser, a chat. It is off until you turn it on under **Tools → Dictation…**, where you can also change the key.

- The key is Ctrl+Shift+Space, on macOS Option+Space. Speak when the sign at the bottom of the screen says "Listening…". Escape cancels. A recording ends after 5 minutes.
- The words go to the window that was in front when you pressed the key. If another one is in front when they are ready, they are copied instead, and the sign says so. Programs that keep a history of the clipboard are asked to leave that text out. Otherwise your clipboard stays as it was.
- Choose the speech model in the same window. The list shows the size of each, and its languages if it writes only some. A larger model usually makes fewer mistakes. The model finds out by itself which language you speak.
- Everything runs on this computer. The sound and the text are not kept. Long text comes as one line, so that nothing is sent early in a chat.
- It works while the app is open, also when it is minimised.

| System | What it needs |
|---|---|
| macOS | Permission to type into other apps. The app asks when you turn dictation on, and **Open Settings** in the same window leads to the list of apps in System Settings. The words go to the app that was in front, into whichever of its windows is in front by then. |
| Windows | Nothing. Windows does not let an app type into a program that runs as administrator. While you hold Ctrl and Shift, Escape also opens the Task Manager. |
| Linux with X11 | Nothing |
| Linux with Wayland | An app cannot take a key or type into another app there. In your desktop's keyboard settings, give a key the command `multimodal-desktop --dictate` (for the AppImage, its path and `--dictate`): once to start, once more to stop. The text is copied, in place of what you copied before, and you paste it with Ctrl+V. The sign is a notification: close it to cancel, as Escape does nothing there. This needs a desktop that shows notifications, and `wl-clipboard`, which the `.deb` brings. Do not dictate while notifications are paused or hidden: there is then no sign to see. A recording ends when GNOME, KDE, swaylock, hyprlock, waylock or gtklock locks the screen. |

## Usage statistics

The app sends anonymous statistics to PostHog, under a random number made at first start:

- the app was opened, and its version;
- the app installed the engine: which version, and how long it took;
- a model you download in the app;
- for each request you make in the app: the route, the model, the status and how long it took;
- the size of the request: characters of text, seconds of audio in and out, width, height and number of pictures sent with it, video frames and steps;
- the feature it used: a saved or cloned voice; transcription of a file, a recording or live; changing a picture;
- the system, the processor or graphics card, and the memory;
- the two-letter country code of your computer's region setting, when it has one. It is not worked out from your address.

Requests from the command line or other programs, to the same server or another, are not reported.

The statistics never include prompts, audio, images, text, file names, paths, voice names or user names, and PostHog is asked not to record your address. A notice says this on first start, and nothing is sent before you answer it. Turn it off at any time: **Help menu → Send anonymous usage statistics**.

## Report a problem

**Help menu → Report a problem…** opens a window where you say what went wrong. It shows everything that will be sent to PostHog: your words, the app and engine versions, the system, the graphics card and memory when the engine is running, your country code, the last error (of a request only its HTTP status and error code; of a failed install or start its text, with paths and user names removed), and the same random number as the statistics. Nothing is sent until you press **Send**. It works with statistics turned off.

## Build

Needs Rust, Node.js, Python 3 and the [Tauri prerequisites](https://tauri.app/start/prerequisites/), on Linux also `libasound2-dev`.

```sh
python3 desktop/prepare.py
cd desktop/src-tauri
npx @tauri-apps/cli@2 icon ../ui/icon.svg
npx @tauri-apps/cli@2 build
```

### Sign the installers

The workflow signs the installers once the repository has these secrets (Settings → Secrets and variables → Actions), except in pull requests. Without them it builds as described under [Install](#install). It stops if only a part of a system's secrets is there.

| System | Secret | What it is |
|---|---|---|
| macOS | `APPLE_CERTIFICATE` | A "Developer ID Application" certificate with its key, exported as `.p12`: `openssl base64 -A -in certificate.p12` |
| | `APPLE_CERTIFICATE_PASSWORD` | The password of that export |
| | `APPLE_API_ISSUER`, `APPLE_API_KEY` | For the notarization: the issuer ID and the key ID of an App Store Connect API key |
| | `APPLE_API_KEY_P8` | The text of that key's `.p8` file |
| Windows | `AZURE_TENANT_ID`, `AZURE_CLIENT_ID`, `AZURE_CLIENT_SECRET` | An Azure app registration with the role Artifact Signing Certificate Profile Signer |
| | `AZURE_SIGNING_ENDPOINT` | The endpoint of the Azure Artifact Signing account's region, such as `https://weu.codesigning.azure.net` |
| | `AZURE_SIGNING_ACCOUNT`, `AZURE_SIGNING_PROFILE` | The names of the account and its certificate profile |

The statistics and problem reports go to the PostHog project of `POSTHOG_PROJECT_TOKEN` at build time (`POSTHOG_HOST` for another region). A build without it sends nothing, shows no notice and has no Report a problem.
