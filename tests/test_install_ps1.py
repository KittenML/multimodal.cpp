#!/usr/bin/env python3
"""install.ps1 takes the CUDA package only for a computer with an NVIDIA GPU that the package can run on.

Runs offline in each PowerShell found (pwsh, powershell): nvidia-smi, gh and the release list are stand-ins. With no
release listed, the installer stops and names the package it was looking for.
"""

import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
INSTALLER = ROOT / "install.ps1"
SHELLS = [path for path in map(shutil.which, ("pwsh", "powershell")) if path]
HARNESS = r"""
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


class InstallPs1Test(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
