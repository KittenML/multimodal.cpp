"""Fetch immutable GGUF objects without setting up a conversion environment."""

import hashlib
from http.client import IncompleteRead
import json
import os
from pathlib import Path
import shutil
import signal
from ssl import SSLCertVerificationError
import subprocess
import sys
import tarfile
import tempfile
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen


_RELEASE_PATH = Path(__file__).with_name("gguf-release.json")
_RELEASE = json.loads(_RELEASE_PATH.read_text(encoding="utf-8")) if _RELEASE_PATH.is_file() else {}
_RELEASE_HASHES = _RELEASE.get("sha256", {})
_RELEASE_PATHS_BY_HASH = {digest: name for name, digest in _RELEASE_HASHES.items()}
# Old-layout paths (revision "from_revision") -> where their bytes live in the pinned revision.
_LAYOUT_PATH = Path(__file__).with_name("gguf-layout-map.json")
_LAYOUT = json.loads(_LAYOUT_PATH.read_text(encoding="utf-8")).get("files", {}) if _LAYOUT_PATH.is_file() else {}


def release_source(name):
    """How a pack file is fetched from the pinned revision.

    Returns ("file", path), ("member", archive, member) for a file packed into a tar, ("sidecar", path) for a
    dropped "<path>.sha256" sidecar written from the pin, or None when the pinned revision cannot provide it.
    Names of the previous layout are translated through tools/gguf-layout-map.json.
    """
    if name in _RELEASE_HASHES:
        return ("file", name)
    entry = _LAYOUT.get(name)
    if entry is None:
        return None
    if entry.get("to") in _RELEASE_HASHES:
        return ("file", entry["to"])
    if (archive := entry.get("packed_into", "")).endswith(".tar") and archive in _RELEASE_HASHES:
        return ("member", archive, entry["member"])
    if name.endswith(".sha256") and "sidecar" in entry.get("dropped", ""):
        base = release_source(name[:-len(".sha256")])
        return ("sidecar", base[1]) if base and base[0] == "file" else None
    if (digest := entry.get("sha256")) in _RELEASE_PATHS_BY_HASH:
        return ("file", _RELEASE_PATHS_BY_HASH[digest])  # a dropped byte-identical copy
    return None


def clean_up_downloads_on_termination():
    """Unwind the CLI's staging directories when a session or job is stopped."""
    def stop(signum, _frame):
        raise SystemExit(128 + signum)

    for signum in (signal.SIGTERM, getattr(signal, "SIGHUP", None)):
        if signum is not None and signal.getsignal(signum) != signal.SIG_IGN:
            signal.signal(signum, stop)


def run_pack_command(command, *, cwd=None, env=None):
    """Stop the converter and its children before its staging directory is removed."""
    if os.name != "posix":
        subprocess.run(command, cwd=cwd, env=env, check=True)
        return

    with subprocess.Popen(command, cwd=cwd, env=env, start_new_session=True) as process:
        try:
            code = process.wait()
        except BaseException:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
            raise
    if code:
        raise subprocess.CalledProcessError(code, command)


def hf_token():
    if token := os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN"):
        return token.strip()
    cache = Path(os.getenv("XDG_CACHE_HOME", Path.home() / ".cache"))
    home = Path(os.getenv("HF_HOME", cache / "huggingface"))
    token_file = Path(os.getenv("HF_TOKEN_PATH", home / "token")).expanduser()
    if token_file.is_file():
        return token_file.read_text(encoding="utf-8").strip()
    return ""


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def release_revision(filename):
    # Files added after the global release pin carry their own immutable revision.
    return _RELEASE.get("file_revisions", {}).get(filename, _RELEASE["revision"])


def fetch_gguf(repository, revision, filename, destination, checksum):
    """Stream a pinned file and verify its SHA-256 before exposing it to the engine."""
    if repository != _RELEASE.get("repository") and (mirrored := _RELEASE_PATHS_BY_HASH.get(checksum)):
        repository, revision, filename = _RELEASE["repository"], release_revision(mirrored), mirrored
    terminal = sys.stderr.isatty()
    if terminal:
        print(f"Downloading {destination.name}", end="", file=sys.stderr, flush=True)
    try:
        _fetch_gguf(repository, revision, filename, destination, checksum, terminal)
    finally:
        if terminal:
            print(file=sys.stderr)


def ready_pack_available(filenames):
    return all(release_source(name) for name in filenames)


def fetch_ready_pack(files):
    """Download a complete staged pack, or return False if it is unavailable."""
    if not files or not ready_pack_available(files):
        return False
    archives = {}
    with tempfile.TemporaryDirectory(prefix=".ready-pack-") as scratch:
        for name, target in files.items():
            target.parent.mkdir(parents=True, exist_ok=True)
            source = release_source(name)
            if source[0] == "file":
                fetch_gguf(_RELEASE["repository"], release_revision(source[1]), source[1], target, _RELEASE_HASHES[source[1]])
            elif source[0] == "sidecar":
                target.write_text(_RELEASE_HASHES[source[1]] + "\n", encoding="utf-8")
            else:
                archive = source[1]
                if archive not in archives:
                    archives[archive] = Path(scratch) / f"{len(archives)}.tar"
                    fetch_gguf(_RELEASE["repository"], release_revision(archive), archive, archives[archive],
                               _RELEASE_HASHES[archive])
                with tarfile.open(archives[archive]) as tar:
                    member = tar.getmember(source[2])
                    if not member.isfile():
                        raise ValueError(f"{archive}: {source[2]} is not a regular file")
                    with tar.extractfile(member) as stream, target.open("wb") as out:
                        shutil.copyfileobj(stream, out)
    return True


def _fetch_gguf(repository, revision, filename, destination, checksum, terminal):
    # As `multimodal pull` does: HF_ENDPOINT picks a mirror, and a file published after the pin names its own commit.
    if repository == _RELEASE.get("repository") and revision == _RELEASE.get("revision"):
        revision = _RELEASE.get("file_revisions", {}).get(filename, revision)
    endpoint = os.getenv("HF_ENDPOINT", "").rstrip("/") or "https://huggingface.co"
    url = f"{endpoint}/{repository}/resolve/{revision}/{quote(filename)}"
    token = ""
    if os.getenv("HF_HUB_DISABLE_IMPLICIT_TOKEN", "").upper() not in {"1", "ON", "YES", "TRUE"}:
        token = hf_token()
    for attempt in range(4):
        offset = destination.stat().st_size if destination.exists() else 0
        request = Request(url, headers={"Range": f"bytes={offset}-"} if offset else {})
        if token:
            # The Hub signs any external storage redirect. Send credentials to the Hub only.
            request.add_unredirected_header("Authorization", f"Bearer {token}")
        try:
            with urlopen(request, timeout=90) as response:
                append = offset > 0 and response.status == 206
                if append and not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                    raise ValueError(f"unexpected byte range for {repository}/{filename}")
                length = response.headers.get("Content-Length")
                written = offset if append else 0
                total = written + int(length) if length else None
                with destination.open("ab" if append else "wb") as stream:
                    if terminal:
                        next_update = 0
                        for block in iter(lambda: response.read(1 << 20), b""):
                            written += stream.write(block)
                            now = monotonic()
                            if now >= next_update:
                                amount = f"{written / (1 << 20):,.1f} MiB"
                                if total:
                                    amount += f" / {total / (1 << 20):,.1f} MiB"
                                print(f"\rDownloading {destination.name}  {amount}   ", end="",
                                      file=sys.stderr, flush=True)
                                next_update = now + 0.5
                    else:
                        shutil.copyfileobj(response, stream, length=1 << 20)
                if total and destination.stat().st_size != total:
                    raise IncompleteRead(b"")
        except HTTPError as error:
            if error.code not in {408, 416, 429, 500, 502, 503, 504} or attempt == 3:
                raise
            if error.code == 416:
                destination.unlink(missing_ok=True)
        except (IncompleteRead, TimeoutError, ConnectionError, URLError) as error:
            if (os.name == "nt" and isinstance(getattr(error, "reason", None), SSLCertVerificationError)
                    and (curl := shutil.which("curl.exe"))):
                # Schannel can retrieve missing intermediate certificates through the Windows trust store.
                args = [curl, "-q", "--fail", "--silent", "--show-error", "--location", "--proto", "=https",
                        "--retry", "3", "--continue-at", "-", "--output", str(destination)]
                if token:
                    args += ["--header", "@-"]
                result = subprocess.run([*args, url], input=f"Authorization: Bearer {token}\n" if token else "",
                                        text=True)
                if result.returncode != 0:
                    raise ValueError(f"Windows HTTPS download failed for {repository}/{filename} "
                                     f"(curl exit {result.returncode})") from error
                break
            if attempt == 3:
                raise
        else:
            break
        sleep(2 ** attempt)
    if terminal:
        print(f"\rVerifying {destination.name}                                 ", end="", file=sys.stderr, flush=True)
    if sha256(destination) == checksum:
        return
    destination.unlink()
    raise ValueError(f"upstream checksum mismatch for {repository}/{filename} at {revision}")
