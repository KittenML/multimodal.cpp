param([switch]$RuntimeFiles, [switch]$RuntimeOnly)
$ErrorActionPreference = 'Stop'
# Say these now: the vcpkg build below takes a long time before either one shows up.
# Windows PowerShell 5.1 stops the script at `ffmpeg -L 2>&1`, the licence check.
if ($PSVersionTable.PSVersion.Major -lt 7) {
    [Console]::Error.WriteLine('error: PowerShell 7 is needed: run "winget install --id Microsoft.PowerShell -e" and run this script in pwsh')
    exit 1
}
if (-not $RuntimeOnly -and -not (Get-Command rustup -CommandType Application -ErrorAction SilentlyContinue)) {
    [Console]::Error.WriteLine('error: rustup is missing: run "winget install --id Rustlang.Rustup -e" and open a new PowerShell window')
    exit 1
}

if (-not $RuntimeOnly) {
    if (-not (Test-Path build/vcpkg/.git)) {
        git clone --depth 1 --branch 2026.10.16 https://github.com/microsoft/vcpkg.git build/vcpkg
        if ($LASTEXITCODE) { throw 'Could not clone vcpkg.' }
    }
    & ./build/vcpkg/bootstrap-vcpkg.bat -disableMetrics
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
    for ($attempt = 1; $attempt -le 3; $attempt++) {
      & ./build/vcpkg/vcpkg.exe install boost-asio boost-beast nlohmann-json libpng icu soxr openssl `
        'ffmpeg[core,ffmpeg,mp3lame,openh264,opus,swresample,swscale,zlib]' --triplet x64-windows
      if ($LASTEXITCODE -eq 0) { break }
      if ($attempt -eq 3) { exit $LASTEXITCODE }
      Start-Sleep 10
    }
    $rust = '1.91.1-x86_64-pc-windows-msvc'
    rustup toolchain install $rust --profile minimal
    if ($LASTEXITCODE) { throw 'Could not install the Rust toolchain.' }
    $env:RUSTUP_TOOLCHAIN = $rust
    if ($env:GITHUB_ENV) { "RUSTUP_TOOLCHAIN=$rust" >> $env:GITHUB_ENV }
}

if (-not ($RuntimeFiles -or $RuntimeOnly)) { return }

$runtime = New-Item -ItemType Directory -Force .mmhome/packaging/windows-runtime
$ffmpeg = Join-Path $runtime.FullName ffmpeg
$ffmpegBin = New-Item -ItemType Directory -Force "$ffmpeg/bin"
$ffmpegLicense = New-Item -ItemType Directory -Force "$ffmpeg/share/licenses/ffmpeg"
$vcpkg = 'build/vcpkg/installed/x64-windows'
Copy-Item "$vcpkg/tools/ffmpeg/ffmpeg.exe" $ffmpegBin
Get-ChildItem "$vcpkg/tools/ffmpeg" -Filter *.dll | Copy-Item -Destination $ffmpegBin
Copy-Item "$vcpkg/share/ffmpeg/copyright" $ffmpegLicense
@(
  'https://github.com/FFmpeg/FFmpeg/tree/n9.0.2',
  'https://github.com/microsoft/vcpkg/tree/2026.10.16/ports/ffmpeg',
  'https://github.com/microsoft/vcpkg/tree/2026.10.16/ports/mp3lame',
  'https://github.com/microsoft/vcpkg/tree/2026.10.16/ports/opus',
  'https://github.com/microsoft/vcpkg/tree/2026.10.16/ports/openh264',
  'https://github.com/cisco/openh264/tree/v2.6.0'
) | Set-Content "$ffmpegLicense/source.txt"
foreach ($codec in 'mp3lame', 'openh264', 'opus') {
  $license = New-Item -ItemType Directory -Force "$ffmpeg/share/licenses/$codec"
  Copy-Item "$vcpkg/share/$codec/copyright" $license
}
$licence = & "$ffmpeg/bin/ffmpeg.exe" -L 2>&1 | Out-String
if ($LASTEXITCODE -or $licence -notmatch 'GNU\s+Lesser\s+General\s+Public\s+License') {
  throw 'The packaged FFmpeg must be an LGPL build.'
}
$encoders = & "$ffmpeg/bin/ffmpeg.exe" -hide_banner -encoders | Out-String
if ($LASTEXITCODE -or $encoders -notmatch '\blibopenh264\b') {
  throw 'The packaged FFmpeg is missing the libopenh264 encoder.'
}
$env:MULTIMODAL_FFMPEG_ROOT = $ffmpeg

$espeak = Join-Path $runtime.FullName espeak
$msi = Join-Path $runtime.FullName espeak-ng.msi
curl.exe --fail --silent --show-error --retry 3 --location `
  'https://github.com/espeak-ng/espeak-ng/releases/download/1.52.0/espeak-ng.msi' --output $msi
if ($LASTEXITCODE) { exit $LASTEXITCODE }
if ((Get-FileHash $msi -Algorithm SHA256).Hash -ne '7f673c709ea5dd579d3b5ebb98688cc575328a6ab7438d2bc405b88cedaeafb9') {
  throw 'The eSpeak NG 1.52.0 MSI failed its SHA-256 check.'
}
$extracted = Join-Path $runtime.FullName extracted
$unpack = Start-Process msiexec.exe -ArgumentList "/a `"$msi`" /qn TARGETDIR=`"$extracted`"" -Wait -PassThru
if ($unpack.ExitCode -ne 0) { throw "Could not extract eSpeak NG (exit $($unpack.ExitCode))." }
$dll = Get-ChildItem $extracted -Filter libespeak-ng.dll -File -Recurse | Select-Object -First 1
$data = Get-ChildItem $extracted -Filter espeak-ng-data -Directory -Recurse | Select-Object -First 1
if (!$dll -or !$data -or !(Test-Path "$($data.FullName)/phontab")) { throw 'eSpeak NG library or data is missing from the MSI.' }
$license = New-Item -ItemType Directory -Force "$espeak/share/licenses/espeak-ng"
Get-ChildItem $dll.DirectoryName -Filter *.dll | Copy-Item -Destination $espeak
Copy-Item $data.FullName $espeak -Recurse -Force
foreach ($notice in 'COPYING', 'COPYING.APACHE', 'COPYING.BSD2', 'COPYING.UCD') {
  curl.exe --fail --silent --show-error --retry 3 --location `
    "https://raw.githubusercontent.com/espeak-ng/espeak-ng/1.52.0/$notice" --output "$license/$notice"
  if ($LASTEXITCODE) { exit $LASTEXITCODE }
}
'https://github.com/espeak-ng/espeak-ng/tree/1.52.0' | Set-Content "$license/source.txt"
$env:MULTIMODAL_ESPEAK_ROOT = $espeak
if ($env:GITHUB_ENV) {
    "MULTIMODAL_FFMPEG_ROOT=$ffmpeg" >> $env:GITHUB_ENV
    "MULTIMODAL_ESPEAK_ROOT=$espeak" >> $env:GITHUB_ENV
}
