"""Stage what `multimodal --device iphone` needs into a desktop release archive.

- go-ios 1.3.2 (MIT): libexec/multimodal/tools/ios[.exe], licence in share/licenses/go-ios.
- The iPhone runner app is built once on macOS. The desktop release carries its metadata and download checksum.
plumesign is not staged: one of its dependencies has no licence, so the CLI fetches it from upstream on first use.
"""
import hashlib
import io
import json
import os
import shutil
import urllib.request
import zipfile
from pathlib import Path

GO_IOS = "https://github.com/danielpaulus/go-ios/releases/download/v1.3.2/"
GO_IOS_ASSETS = {
    # platform: (zip, sha256, member)
    "linux-x64": ("go-ios-linux.zip", "a55fdb4c507391c0548252e01d1deb6ae3c7fd99cfbce842c6f80569cc125604", "ios-amd64"),
    "linux-arm64": ("go-ios-linux.zip", "a55fdb4c507391c0548252e01d1deb6ae3c7fd99cfbce842c6f80569cc125604", "ios-arm64"),
    "macos-arm64": ("go-ios-mac.zip", "100f225bfdd039081bcbdaf45029df3e67032673f3e0ca1fa3c050898c230c57", "ios"),
    "windows-x64": ("go-ios-win.zip", "939c6bcaafed183a92afb9f79cc11b1f935fa6389bfc94d3902e3f52c4dff3fe", "ios.exe"),
}
GO_IOS_LICENSE = "https://raw.githubusercontent.com/danielpaulus/go-ios/v1.3.2/LICENSE"


def fetch(url, cache):
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / url.rsplit("/", 1)[-1]
    if not path.is_file():
        with urllib.request.urlopen(url, timeout=120) as response:
            data = response.read()
        path.write_bytes(data)
    return path


def stage_iphone(stage, platform, cache, app_url):
    zip_name, sha256, member = GO_IOS_ASSETS[platform]
    archive = fetch(GO_IOS + zip_name, cache)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest != sha256:
        archive.unlink()
        raise ValueError(f"go-ios {zip_name} has SHA-256 {digest}, expected {sha256}")
    tools = stage / "libexec" / "multimodal" / "tools"
    tools.mkdir(parents=True, exist_ok=True)
    target = tools / ("ios.exe" if member.endswith(".exe") else "ios")
    with zipfile.ZipFile(archive) as z:
        target.write_bytes(z.read(member))
    target.chmod(0o755)
    licence = stage / "share" / "licenses" / "go-ios"
    licence.mkdir(parents=True, exist_ok=True)
    shutil.copy2(fetch(GO_IOS_LICENSE, cache / "go-ios-1.3.2"), licence / "LICENSE")
    (licence / "source.txt").write_text("https://github.com/danielpaulus/go-ios/tree/v1.3.2\n", encoding="utf-8")
    app = os.environ.get("MULTIMODAL_IOS_APP_DIR")
    if not app:
        print("  iphone         go-ios staged; no runner app (MULTIMODAL_IOS_APP_DIR unset)", flush=True)
        return
    app = Path(app)
    ios = stage / "share" / "multimodal" / "ios"
    ios.mkdir(parents=True, exist_ok=True)
    ipa = app / "MultimodalRunner.ipa"
    metadata = app / "MultimodalRunner.json"
    for path in (ipa, metadata):
        if not path.is_file():
            raise ValueError(f"{path} is missing\nhint: build it with packaging/ios/build_ios.sh app")
    if app_url:
        info = json.loads(metadata.read_text(encoding="utf-8"))
        info["download"] = {"url": app_url, "sha256": hashlib.sha256(ipa.read_bytes()).hexdigest()}
        (ios / metadata.name).write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    else:
        shutil.copy2(metadata, ios / metadata.name)
        shutil.copy2(ipa, ios / ipa.name)
    for notice in ("espeak-ng-COPYING",):
        if (app / notice).is_file():
            (stage / "share" / "licenses" / "iphone-runner").mkdir(parents=True, exist_ok=True)
            shutil.copy2(app / notice, stage / "share" / "licenses" / "iphone-runner" / notice)
    print(f"  iphone         go-ios and runner app {'metadata' if app_url else 'staged'}", flush=True)
