#!/usr/bin/env python3
"""Check Windows package selection and source-build planning with offline stand-ins.

The release tests stop at the mocked release list. The source-build tests run the real
installer's planning functions and stop before any build.
"""

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[1]
INSTALLER = ROOT / "install.ps1"
SHELLS = [path for path in map(shutil.which, ("pwsh", "powershell")) if path]
NO_RELEASE = r"""
$env:OS = 'Windows_NT'
$env:PROCESSOR_ARCHITECTURE = 'AMD64'
Remove-Item env:PROCESSOR_ARCHITEW6432, env:MULTIMODAL_ONLY, env:MULTIMODAL_VERSION, env:GH_TOKEN `
    -ErrorAction SilentlyContinue
function Get-Command {
    param($Name, $CommandType, $ErrorAction)
    if ($Name -eq 'nvidia-smi.exe') {
        if ($env:MM_CAPS -ne 'no nvidia-smi') { [pscustomobject]@{Source = $env:MM_SMI} }
    } elseif ($Name -ne 'gh') { Microsoft.PowerShell.Core\Get-Command $Name }
}
function Invoke-RestMethod { @() }
"""
HARNESS = NO_RELEASE + r"""
if ($env:MM_KITTEN) { & $env:MM_INSTALLER -Kitten } else { & $env:MM_INSTALLER }
exit $LASTEXITCODE
"""
# The two install lines, in a window that the user goes on working in.
WINDOW = NO_RELEASE + r"""
$text = Get-Content -Raw -LiteralPath $env:MM_INSTALLER
foreach ($line in { $text | Invoke-Expression }, { & ([scriptblock]::Create($text)) }) {
    try { . $line } catch { "$_" }
    "$ErrorActionPreference $(Test-Path Function:Stop-Install) '$repo'"
}
exit 7
"""
INSTALL_HARNESS = r"""
$env:OS = 'Windows_NT'
$env:PROCESSOR_ARCHITECTURE = 'AMD64'
Remove-Item env:PROCESSOR_ARCHITEW6432, env:MULTIMODAL_ONLY, env:MULTIMODAL_VERSION, env:GH_TOKEN `
    -ErrorAction SilentlyContinue
function Get-Command { }
function Invoke-RestMethod { Get-Content -LiteralPath (Join-Path $env:MM_RELEASE 'releases.json') -Raw | ConvertFrom-Json }
function Invoke-WebRequest {
    param([switch]$UseBasicParsing, $Uri, $OutFile)
    Copy-Item -LiteralPath (Join-Path $env:MM_RELEASE ($Uri -split '/')[-1]) -Destination $OutFile
}
if ($env:MM_KITTEN) { & $env:MM_INSTALLER -Kitten } else { & $env:MM_INSTALLER }
exit $LASTEXITCODE
"""
SMI = r"""
if ($args -contains '-L') { 'GPU 0: stand-in'; exit 0 }
if ($args -contains '--query-gpu=compute_cap') {
    if ($env:MM_CAPS -eq 'query fails') { 'Field "compute_cap" is not a valid field to query.'; exit 2 }
    $env:MM_CAPS -split ' '
    exit 0
}
exit 1
"""
ONLY_HARNESS = r"""
$ErrorActionPreference = 'Stop'
$tokens = $null
$errors = $null
$ast = [System.Management.Automation.Language.Parser]::ParseFile($env:MM_INSTALLER, [ref]$tokens, [ref]$errors)
if ($errors.Count) { throw ($errors -join "`n") }
foreach ($name in 'Invoke-Program', 'Get-OnlyRunners', 'Build-Package') {
    $definition = $ast.Find({
        param($node)
        $node -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $node.Name -ceq $name
    }, $true)
    if (-not $definition) { throw "Missing production function $name" }
    Invoke-Expression $definition.Extent.Text
}

$env:LOCALAPPDATA = $env:MM_TEST_ROOT
$env:ProgramFiles = $env:MM_TEST_ROOT
[Environment]::SetEnvironmentVariable('ProgramFiles(x86)', $env:MM_TEST_ROOT)
$env:CUDA_PATH_V13_0 = $env:MM_TEST_CUDA
$repo = 'test/repo'
$Version = 'local-test'
$only = $env:MULTIMODAL_ONLY
$nvidia = [pscustomobject]@{ Source = 'Invoke-GpuStandIn' }
$script:events = [Collections.Generic.List[string]]::new()
$script:decision = $null

function Get-SourceDirectory { $env:MM_TEST_SOURCE }
function Show-Stage($Name, $Detail) { }
function Test-Path($LiteralPath) {
    if ($LiteralPath -notlike '*vswhere.exe') { throw "Unexpected path check before the build stop: $LiteralPath" }
    $false
}
function Find-Program($Name, $Directories) { }
function Get-ProgramVersion($Program) { [version]'0.0' }
function Get-Command($Name, $CommandType, $ErrorAction) {
    switch ($Name) {
        'git' {
            if ($env:MM_TEST_MISSING -ne 'git') { [pscustomobject]@{ Source = 'Invoke-GitStandIn' } }
        }
        'pwsh' { }
        'rustup' { [pscustomobject]@{ Source = 'never-run' } }
        default { throw "Unexpected command lookup: $Name" }
    }
}
function Invoke-GitStandIn { $global:LASTEXITCODE = 0 }
function Invoke-GpuStandIn {
    $global:LASTEXITCODE = 0
    switch ($args[0]) {
        '--query-gpu=driver_version' { $script:events.Add('driver'); '580.99' }
        '--query-gpu=compute_cap' { $script:events.Add('compute'); '8.9' }
        default { throw "Unexpected nvidia-smi argument: $($args[0])" }
    }
}
function python {
    if ($args[0] -eq '-c') {
        if ($env:MM_TEST_MISSING -eq 'python') { $global:LASTEXITCODE = 1 }
        else { & $env:MM_TEST_PYTHON @args }
    } else {
        $script:events.Add("plan:$($args[2])")
        $lines = @($input | & $env:MM_TEST_PYTHON @args)
        $status = $LASTEXITCODE
        foreach ($line in $lines) { $script:events.Add("runner:$line") }
        $global:LASTEXITCODE = $status
        $lines
    }
}
function Stop-Build($Message, $Hint) {
    $script:decision = @{
        stop = $Message
        hint = $Hint
        backend = (Get-Variable -Name Backend -Scope 1).Value
        toolkit = (Get-Variable -Name cuda -Scope 1).Value
        architectures = @((Get-Variable -Name architectures -Scope 1).Value)
        wanted = @((Get-Variable -Name wanted -Scope 1).Value)
    }
    throw 'mock build boundary'
}
try {
    Build-Package 'cuda'
    throw 'the source build did not stop at its deliberately missing build tools'
} catch {
    if ($_.Exception.Message -cne 'mock build boundary') { throw }
}
@{events = $script:events.ToArray(); decision = $script:decision} | ConvertTo-Json -Compress -Depth 5
"""

DOWNLOAD_HARNESS = r"""
$ErrorActionPreference = 'Stop'
$ast = [System.Management.Automation.Language.Parser]::ParseFile($env:MM_INSTALLER, [ref]$null, [ref]$null)
Invoke-Expression $ast.Find({
    param($node)
    $node -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $node.Name -ceq 'Download-Asset'
}, $true).Extent.Text
[Net.WebRequest]::DefaultWebProxy = if ($env:MM_PROXY) { [Net.WebProxy]::new($env:MM_PROXY) }
    else { [Net.WebProxy]::new() }
$only = $null; $token = $null; $repo = 'test/repo'; $Version = 'v1'
$script:used = @()
function Show-Stage($Name, $Detail) { }
function Start-Sleep { }
function Get-Command { [pscustomobject]@{ Source = 'Invoke-CurlStandIn' } }
function Invoke-CurlStandIn { $script:used += 'curl'; $global:LASTEXITCODE = [int]$env:MM_CURL_EXIT }
function Invoke-WebRequest { $script:used += 'iwr' }
Download-Asset 'a.zip' 'never-written'
"$($script:used -join ' '), exit $LASTEXITCODE"
"""


class InstallPs1Test(unittest.TestCase):
    @unittest.skipUnless(SHELLS, "needs PowerShell")
    def test_a_system_proxy_or_a_failing_curl_leaves_the_download_to_powershell(self):
        with tempfile.TemporaryDirectory() as temporary:
            harness = Path(temporary) / "download.ps1"
            harness.write_text(DOWNLOAD_HARNESS, encoding="ascii")
            for shell in SHELLS:
                for proxy, curl_exit, used in (("", "0", "curl, exit 0"),
                                               ("http://127.0.0.1:9", "0", "iwr, exit 0"),
                                               ("", "35", "curl curl curl curl curl iwr, exit 0")):
                    with self.subTest(shell=Path(shell).name, proxy=proxy, curl_exit=curl_exit):
                        result = subprocess.run(
                            [shell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(harness)],
                            env=dict(os.environ, MM_INSTALLER=str(INSTALLER), MM_PROXY=proxy, MM_CURL_EXIT=curl_exit),
                            capture_output=True, text=True, timeout=60)
                        self.assertEqual(result.stdout.strip(), used, result.stderr)

    @unittest.skipUnless(SHELLS and os.name != "nt", "needs PowerShell, and on Windows it would change the user's PATH")
    def test_a_kitten_package_and_a_full_one_replace_each_other_aloud(self):
        small, full = ("kitten-asr", "kitten2-cpu"), ("kitten-asr", "kitten2-cpu", "kokoro", "video-cpu")
        steps = ((full, False, None), (small, True, "an install that also had kokoro, video"), (small, True, None),
                 (full, False, "note: this replaces the small Kitten package with the full one."))
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            harness = root / "install.ps1"
            harness.write_text(INSTALL_HARNESS, encoding="ascii")
            for number, (engines, kitten, said) in enumerate(steps, 1):
                release = root / f"v{number}"
                release.mkdir()
                name = f"multimodal-v{number}-windows-x64-cpu{'-kitten' if kitten else ''}.zip"
                with zipfile.ZipFile(release / name, "w") as archive:
                    archive.writestr("bin/multimodal.exe", f"v{number}")
                    for engine in engines:
                        archive.writestr(f"libexec/multimodal/{engine}/multimodal-server.exe", "")
                digest = hashlib.sha256((release / name).read_bytes()).hexdigest()
                (release / "SHA256SUMS").write_text(f"{digest}  {name}\n")
                (release / "releases.json").write_text(json.dumps([{
                    "tag_name": f"v{number}", "draft": False, "published_at": "2026-01-01T00:00:00Z",
                    "assets": [{"id": 1, "name": file, "state": "uploaded"} for file in (name, "SHA256SUMS")]}]))
                result = subprocess.run(
                    [SHELLS[0], "-NoProfile", "-File", str(harness)], capture_output=True, text=True, timeout=120,
                    env=dict(os.environ, MM_INSTALLER=str(INSTALLER), MM_RELEASE=str(release), LOCALAPPDATA=str(root),
                             MM_KITTEN="1" if kitten else ""))
                output = result.stdout + result.stderr
                self.assertEqual(result.returncode, 0, output)
                self.assertIn(f"(v{number}, cpu)", result.stdout)
                self.assertNotIn("delete", output)
                installed = root / "Programs/Multimodal.cpp"
                self.assertEqual((installed / "bin/multimodal.exe").read_text(), f"v{number}")
                self.assertEqual({path.name for path in (installed / "libexec/multimodal").iterdir()}, set(engines))
                if said:
                    self.assertIn(said, output)
                else:
                    self.assertNotIn("replace", output)

    def check(self, caps, package, kitten=False):
        """Runs the installer on stand-in GPUs, checks the package it asks for and returns what it said."""
        said = []
        with tempfile.TemporaryDirectory() as temporary:
            harness, smi = Path(temporary) / "harness.ps1", Path(temporary) / "nvidia-smi.ps1"
            harness.write_text(HARNESS)
            smi.write_text(SMI)
            env = dict(os.environ, MM_CAPS=caps, MM_SMI=str(smi), MM_INSTALLER=str(INSTALLER),
                       MM_KITTEN="1" if kitten else "")
            for shell in SHELLS:
                with self.subTest(shell=Path(shell).name, caps=caps):
                    result = subprocess.run([shell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(harness)],
                                            env=env, capture_output=True, text=True, timeout=120)
                    self.assertEqual(result.returncode, 3, result.stdout + result.stderr)
                    self.assertIn(f"No release with a {package} package was found", result.stderr)
                    said.append(result.stderr)
        return "".join(said)

    @unittest.skipUnless(SHELLS, "needs PowerShell")
    def test_a_failed_install_leaves_the_window_open_and_as_it_was(self):
        env = dict(os.environ, MM_CAPS="no nvidia-smi", MM_INSTALLER=str(INSTALLER))
        for shell in SHELLS:
            with self.subTest(shell=Path(shell).name):
                result = subprocess.run([shell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", WINDOW],
                                        env=env, capture_output=True, text=True, timeout=120)
                self.assertEqual(result.returncode, 7, result.stdout + result.stderr)
                self.assertEqual(result.stdout.splitlines(),
                                 ["the install failed; the error is above", "Continue False ''"] * 2, result.stderr)

    def test_threshold_is_the_one_the_windows_package_is_built_for(self):
        arch = re.search(r'cuda_arch = "(\d+)" if args.platform == "windows-x64"',
                         (ROOT / "tools/package_release.py").read_text(encoding="utf-8")).group(1)
        self.assertIn(f"[version]$_ -ge [version]'{arch[:-1]}.{arch[-1]}'", INSTALLER.read_text(encoding="utf-8"))

    @unittest.skipUnless(SHELLS, "needs PowerShell")
    def test_a_card_the_cuda_package_can_run_keeps_it(self):
        for caps in ("8.9", "12.0", "8.6 8.9", "12.0 6.1"):
            self.assertNotIn("compute capability", self.check(caps, "windows-x64-cuda"))

    @unittest.skipUnless(SHELLS, "needs PowerShell")
    def test_an_unknown_capability_keeps_the_cuda_package(self):
        for caps in ("query fails", "[N/A]", "8.6 [N/A]", ""):
            self.assertNotIn("compute capability", self.check(caps, "windows-x64-cuda"))

    @unittest.skipUnless(SHELLS, "needs PowerShell")
    def test_older_cards_get_the_cpu_package_and_are_told_why(self):
        said = self.check("8.6", "windows-x64-cpu")
        self.assertIn("compute capability 8.9 or newer", said)
        self.assertIn("this computer has 8.6: installing the CPU package", said)
        self.assertIn("$env:MULTIMODAL_ONLY='kokoro'", said)
        self.assertIn("this computer has 7.5, 8.6:", self.check("8.6 7.5 8.6", "windows-x64-cpu"))
        # CUDA 13.0 cannot build for a card this old.
        said = self.check("6.1", "windows-x64-cpu")
        self.assertIn("this computer has 6.1", said)
        self.assertNotIn("MULTIMODAL_ONLY", said)
        self.check("8.6", "windows-x64-cpu-kitten", kitten=True)

    @unittest.skipUnless(SHELLS, "needs PowerShell")
    def test_no_nvidia_gpu_gets_the_cpu_package_without_a_note(self):
        self.assertNotIn("compute capability", self.check("no nvidia-smi", "windows-x64-cpu"))

    @unittest.skipUnless(SHELLS or os.name == "nt", "needs PowerShell")
    def test_only_source_build_uses_cuda_only_for_selected_cuda_runners(self):
        self.assertTrue(SHELLS, "PowerShell is required for Windows installer tests")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            harness = root / "source-only.ps1"
            harness.write_text(ONLY_HARNESS, encoding="ascii")
            toolkit = root / "stand-in-toolkit"
            nvcc = toolkit / r"bin\nvcc.exe"
            nvcc.parent.mkdir(parents=True)
            nvcc.write_text("stand-in, must never run", encoding="ascii")
            env = dict(os.environ, MM_INSTALLER=str(INSTALLER), MM_TEST_ROOT=str(root),
                       MM_TEST_SOURCE=str(ROOT), MM_TEST_PYTHON=sys.executable, MM_TEST_CUDA=str(toolkit))
            cases = (
                ("indicconformer", "cpu", ""),
                ("image,sano", "cuda", ""),
                ("indicconformer", "cuda", "git"),
                ("indicconformer", "cuda", "python"),
            )
            for shell in SHELLS:
                for only, backend, missing in cases:
                    with self.subTest(shell=Path(shell).name, only=only, missing=missing):
                        result = subprocess.run(
                            [shell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(harness)],
                            env=dict(env, MULTIMODAL_ONLY=only, MM_TEST_MISSING=missing),
                            capture_output=True, text=True, timeout=30,
                        )
                        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                        report = json.loads(result.stdout)
                        decision = report["decision"]
                        self.assertEqual(decision["stop"], "build tools are missing")
                        self.assertEqual(decision["backend"], backend)
                        events = report["events"]
                        if missing:
                            self.assertEqual(events, ["driver", "compute"])
                            winget_id = "Git.Git" if missing == "git" else "Python.Python.3.12"
                            self.assertIn(winget_id, decision["hint"])
                            continue
                        self.assertEqual(events[0], "plan:cuda")
                        if backend == "cpu":
                            self.assertEqual(events, ["plan:cuda", "runner:indic cpu clang"])
                            self.assertEqual(decision["wanted"], ["indic"])
                            self.assertIsNone(decision["toolkit"])
                            self.assertEqual(decision["architectures"], [])
                        else:
                            self.assertEqual(set(events[1:-2]), {"runner:image cuda", "runner:image cpu clang",
                                                               "runner:sano cpu"})
                            self.assertEqual(events[-2:], ["driver", "compute"])
                            self.assertEqual(decision["wanted"], ["image", "sano"])
                            self.assertEqual(decision["toolkit"], str(toolkit))
                            self.assertEqual(decision["architectures"], ["89"])


if __name__ == "__main__":
    unittest.main()
