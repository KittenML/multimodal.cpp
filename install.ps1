param(
    [string]$Version,
    [switch]$Kitten
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$repo = 'KittenML/multimodal.cpp'
$platform = 'windows-x64'
# Engine or model names, such as 'kokoro': build a package with only these from source, then install it.
$only = $env:MULTIMODAL_ONLY

function Stop-Install($Message, $Hint, $Code = 1) {
    [Console]::Error.WriteLine("error: $Message`nhint: $Hint")
    exit $Code
}

function Show-Stage($Name, $Detail) {
    if (-not [Console]::IsErrorRedirected) {
        [Console]::Error.WriteLine(('{0,-12} {1}' -f $Name, $Detail))
    }
}

function Download-Asset($Name, $Destination) {
    if ($only) {
        Copy-Item -LiteralPath $selectedAssets[$Name] -Destination $Destination
    } elseif ($token) {
        Invoke-WebRequest -UseBasicParsing -Headers $headers -Uri "$api/assets/$($selectedAssets[$Name])" -OutFile $Destination
    } else {
        Invoke-WebRequest -UseBasicParsing -Uri "https://github.com/$repo/releases/download/$Version/$Name" -OutFile $Destination
    }
}

function Expand-VerifiedArchive($Name, $Destination) {
    Show-Stage downloading $Name
    $path = Join-Path $work $Name
    if ($selectedAssets[$Name]) {
        Download-Asset $Name $path
    } else {
        $pattern = '^' + [regex]::Escape($Name) + '\.part(?!000)[0-9]{3}\z'
        $parts = @($selectedAssets.Keys -cmatch $pattern | Sort-Object)
        if (-not $parts.Count) { throw "the release is missing $Name" }
        $output = [IO.File]::Create($path)
        try {
            $number = 1
            foreach ($part in $parts) {
                $expectedPart = '{0}.part{1:D3}' -f $Name, $number
                if ($part -cne $expectedPart) { throw "the release is missing $expectedPart" }
                $partPath = Join-Path $work $part
                Download-Asset $part $partPath
                $inputStream = [IO.File]::OpenRead($partPath)
                try { $inputStream.CopyTo($output) } finally { $inputStream.Dispose() }
                Remove-Item -LiteralPath $partPath
                $number++
            }
        } finally {
            $output.Dispose()
        }
    }
    Show-Stage verifying $Name
    $entry = '^([a-fA-F0-9]{64})\s+\*?' + [regex]::Escape($Name) + '$'
    $expected = @(Get-Content -LiteralPath $checksums | ForEach-Object {
        if ($_ -cmatch $entry) { $Matches[1] }
    })
    $actual = (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash
    if ($expected.Count -ne 1 -or $expected[0] -ne $actual) { throw "checksum verification failed for $Name" }
    # Use the framework ZIP API directly to avoid the PowerShell archive module's
    # missing-path failure on the published Windows CPU package.
    if (-not ('System.IO.Compression.ZipFile' -as [type])) {
        Add-Type -AssemblyName System.IO.Compression.FileSystem
    }
    [System.IO.Compression.ZipFile]::ExtractToDirectory($path, $Destination)
}

function Install-RuntimeLibrary($Library, $Directory) {
    $destination = Join-Path $Directory $Library.Name
    if (Test-Path -LiteralPath $destination) { throw "the archive already has $($Library.Name) in $Directory" }
    try {
        New-Item -ItemType HardLink -Path $destination -Value $Library.FullName | Out-Null
    } catch {
        Copy-Item -LiteralPath $Library.FullName -Destination $destination
    }
}

function Install-CudaLibraries($Staged) {
    $runnersRoot = Join-Path $Staged 'libexec\multimodal'
    $runtime = Join-Path $runnersRoot 'runtime'
    $manifest = Join-Path $runtime 'cuda-runners.txt'
    if (-not (Test-Path -LiteralPath $manifest)) { return }

    $runners = @(Get-Content -LiteralPath $manifest)
    if (-not $runners.Count -or @($runners | Sort-Object -Unique).Count -ne $runners.Count) {
        throw 'the CUDA runner manifest is empty or contains duplicate names'
    }
    $libraries = foreach ($family in 'cudart', 'cublas', 'cublasLt', 'cufft') {
        $files = @(Get-ChildItem -LiteralPath $runtime -File -Filter "${family}64_*.dll" | Where-Object {
            $_.Name -cmatch ('^' + $family + '64_[0-9]+\.dll\z')
        })
        # Older archives only declare the three original CUDA libraries.
        if ($family -eq 'cufft' -and $files.Count -eq 0) { continue }
        if ($files.Count -ne 1) { throw "the archive must include one ${family}64 CUDA DLL" }
        $files[0]
    }
    Show-Stage preparing 'CUDA runtime'
    foreach ($runner in $runners) {
        if ($runner -cnotmatch '^[a-z0-9][a-z0-9-]*\z') { throw 'the CUDA runner manifest contains an invalid name' }
        $directory = Join-Path $runnersRoot $runner
        if (-not (Test-Path -LiteralPath (Join-Path $directory 'multimodal-server.exe') -PathType Leaf)) {
            throw "the archive is missing the CUDA runner $runner"
        }
        foreach ($library in $libraries) {
            Install-RuntimeLibrary $library $directory
        }
    }
}

function Test-CudaRunners($Staged) {
    $root = Join-Path $Staged 'libexec\multimodal'
    $stdout = Join-Path $work 'cuda-probe.out'
    $stderr = Join-Path $work 'cuda-probe.err'
    $runners = @(Get-Content -LiteralPath (Join-Path $root 'runtime\cuda-runners.txt') -ErrorAction SilentlyContinue)
    if (-not $runners.Count) { return $false }
    foreach ($runner in $runners) {
        if ($runner -cnotmatch '^[a-z0-9][a-z0-9-]*\z') { return $false }
        $binary = Join-Path (Join-Path $root $runner) 'multimodal-server.exe'
        if (-not (Test-Path -LiteralPath $binary -PathType Leaf)) { return $false }
        try {
            $process = Start-Process -FilePath $binary -ArgumentList '--help' -WorkingDirectory $root -NoNewWindow `
                -RedirectStandardOutput $stdout -RedirectStandardError $stderr -Wait -PassThru
        } catch { return $false }
        if ($process.ExitCode -notin 0, 2 -or -not (Select-String -LiteralPath $stdout, $stderr -Pattern '^usage: multimodal-server ' -Quiet)) {
            return $false
        }
    }
    return $true
}

function Install-GgmlLibraries($Staged) {
    $root = Join-Path $Staged 'libexec\multimodal'
    foreach ($backend in 'cpu', 'cuda') {
        $runtime = Join-Path $root "runtime\ggml\$backend"
        $manifest = Join-Path $runtime 'runners.txt'
        if (-not (Test-Path -LiteralPath $manifest -PathType Leaf)) { continue }
        $libraries = @(Get-ChildItem -LiteralPath $runtime -File -Filter 'ggml*.dll')
        if ('ggml.dll' -notin $libraries.Name) { throw "the archive is missing the $backend ggml library" }
        foreach ($runner in Get-Content -LiteralPath $manifest) {
            if ($runner -cnotmatch '^[a-z0-9][a-z0-9-]*\z') { throw 'the ggml manifest contains an invalid runner name' }
            $directory = Join-Path $root $runner
            if (-not (Test-Path -LiteralPath (Join-Path $directory 'multimodal-server.exe') -PathType Leaf)) {
                throw "the archive is missing the ggml runner $runner"
            }
            foreach ($library in $libraries) {
                Install-RuntimeLibrary $library $directory
            }
        }
    }
}

function Install-SharedLibraries($Staged) {
    $root = Join-Path $Staged 'libexec\multimodal'
    $shared = Join-Path $root 'runtime\dlls'
    foreach ($runner in Get-ChildItem -LiteralPath $root -Directory) {
        $manifest = Join-Path $runner.FullName 'shared-dlls.txt'
        if (-not (Test-Path -LiteralPath $manifest -PathType Leaf)) { continue }
        foreach ($entry in Get-Content -LiteralPath $manifest) {
            if ($entry -cnotmatch '^[1-9][0-9]*/[A-Za-z0-9_][A-Za-z0-9._+-]*(?i:\.dll)\z') {
                throw 'the shared library manifest contains an invalid path'
            }
            $library = Get-Item -LiteralPath (Join-Path $shared $entry)
            Install-RuntimeLibrary $library $runner.FullName
        }
    }
}

# Source builds report errors by throwing: `exit` would close the window that ran `irm ... | iex`.
function Stop-Build($Message, $Hint) {
    throw "$Message`nhint: $Hint"
}

function Find-Program($Name, $Path) {
    $Path -split ';' | Where-Object { $_ } | ForEach-Object { Join-Path $_.Trim('"') $Name } |
        Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
}

function Get-ProgramVersion($Program) {
    if ($Program -and "$(& $Program --version)" -match '\d+\.\d+\.\d+') { [version]$Matches[0] }
}

# The engines package_release.py will build for MULTIMODAL_ONLY, each with its backend. It reads the names (engines,
# models, aliases, name:precision), so the tools and the backend are chosen from the same answer as the package.
function Get-OnlyRunners($Source, $Backend) {
    $code = @'
import json, sys
sys.path.insert(0, 'tools')
from package_release import only_runners
manifest = json.load(open('packaging/runners.json', encoding='utf-8'))
key = 'windows-x64-' + sys.argv[1]
runners = [(name, recipe, sys.argv[1]) for name, recipe in manifest['platforms'][key].items()]
fallback = manifest['cpu_fallbacks'].get(key)
if fallback:
    runners += [(name + '-cpu' if name in manifest['platforms'][key] else name, recipe, 'cpu')
                for name, recipe in manifest['platforms'][fallback].items()]
try:
    for name, _, backend in only_runners(runners, sys.argv[2], key):
        print(name.removesuffix('-cpu'), backend)
except ValueError as error:
    print(error)
    sys.exit(1)
'@
    Push-Location -LiteralPath $Source
    try { $lines = @($code | & python -I - $Backend $only) } finally { Pop-Location }
    if ($LASTEXITCODE) { throw ($lines -join "`n") }
    @{
        Wanted = @($lines | ForEach-Object { ($_ -split ' ')[0] } | Sort-Object -Unique)
        Cuda = [bool]($lines -match ' cuda$')
    }
}

function Build-Package($Backend) {
    if (-not $env:LOCALAPPDATA) { Stop-Build 'LOCALAPPDATA is unavailable' 'run the installer from your user account' }
    $source = Join-Path $env:LOCALAPPDATA 'mm-src'
    $ref = if ($Version) { $Version } else { 'main' }
    $missing = [Collections.Generic.List[string]]::new()
    $architectures = @()
    if ($Backend -eq 'cuda') {
        $architectures = @(& $nvidia.Source --query-gpu=compute_cap --format=csv,noheader |
            ForEach-Object { $_.Trim() -replace '\.' } | Where-Object { $_ -match '^\d+$' -and [int]$_ -ge 75 } |
            Sort-Object -Unique)
        if (-not $architectures) {
            [Console]::Error.WriteLine('CUDA 13 needs an RTX 20-series GPU or newer: building for the CPU.')
            $Backend = 'cpu'
        }
    }
    $git = Get-Command git -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $git) { $missing.Add('winget install --id Git.Git -e') }
    $python = $false
    try { & python -c 'import sys; sys.exit(sys.version_info < (3, 11))' 2>$null; $python = $LASTEXITCODE -eq 0 } catch { }
    if (-not $python) { $missing.Add('winget install --id Python.Python.3.12 -e') }
    $pwsh = Get-Command pwsh -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $pwsh) { $missing.Add('winget install --id Microsoft.PowerShell -e') }
    if (-not (Get-Command rustup -CommandType Application -ErrorAction SilentlyContinue)) {
        $missing.Add('winget install --id Rustlang.Rustup -e')
    }
    $vcvars = $null
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    if (Test-Path -LiteralPath $vswhere) {
        $vs = & $vswhere -latest -products '*' -version '[17.0,18.0)' `
            -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
        if ($vs) { $vcvars = Join-Path $vs 'VC\Auxiliary\Build\vcvars64.bat' }
    }
    $path = $env:Path
    if ($vcvars) {
        # The developer environment can bring its own CMake and Ninja.
        $path = @(& cmd.exe /d /c "call `"$vcvars`" >nul 2>&1 && set" | Where-Object { $_ -match '^Path=' }) -replace '^Path='
    } else {
        $missing.Add('winget install --id Microsoft.VisualStudio.2022.BuildTools -e --override "--passive --wait ' +
            '--add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"')
    }
    if ((Get-ProgramVersion (Find-Program 'cmake.exe' $path)) -lt [version]'3.28') {
        $missing.Add('winget install --id Kitware.CMake -e')
    }
    if (-not (Find-Program 'ninja.exe' $path)) { $missing.Add('winget install --id Ninja-build.Ninja -e') }

    $wanted = @($only -split ',' | ForEach-Object { $_.Trim() })
    if ($git) {
        Show-Stage fetching "$repo $ref into $source"
        & $git.Source init -q $source
        & $git.Source -C $source fetch -q --depth 1 "https://github.com/$repo.git" $ref
        if ($LASTEXITCODE) { Stop-Build "could not fetch $ref" 'check the connection and the release tag' }
        & $git.Source -C $source checkout -q --force --detach FETCH_HEAD
        if ($LASTEXITCODE) { Stop-Build "could not check out $ref" "delete $source and run the line again" }
    }
    if ($git -and $python) {
        $names = Get-OnlyRunners $source $Backend
        $wanted = $names.Wanted
        if ($Backend -eq 'cuda' -and -not $names.Cuda) {
            [Console]::Error.WriteLine("There is no CUDA build of $($wanted -join ', ') for Windows: building for the CPU.")
            $Backend = 'cpu'
        }
    }
    $cuda = $null
    if ($Backend -eq 'cuda') {
        $cuda = Join-Path $env:ProgramFiles 'NVIDIA GPU Computing Toolkit\CUDA\v13.0'
        if (-not (Test-Path -LiteralPath (Join-Path $cuda 'bin\nvcc.exe'))) {
            $missing.Add('winget install --id Nvidia.CUDA -e --version 13.0')
        }
    }
    # These engines compile with Clang and LLVM OpenMP, and unpack its source with 7-Zip.
    $llvm = $null
    $sevenZip = $null
    if ($wanted | Where-Object { 'cohere-asr', 'whisper', 'image', 'indic' -ccontains $_ }) {
        $clang = Find-Program 'clang.exe' "$env:ProgramFiles\LLVM\bin;$env:Path"
        if ((Get-ProgramVersion $clang) -eq [version]'22.1.8') { $llvm = Split-Path $clang }
        else { $missing.Add('winget install --id LLVM.LLVM -e --version 22.1.8') }
        $found = Find-Program '7z.exe' "$env:Path;$env:ProgramFiles\7-Zip"
        if ($found) { $sevenZip = Split-Path $found } else { $missing.Add('winget install --id 7zip.7zip -e') }
    }
    if ($missing.Count) {
        Stop-Build 'build tools are missing' ("install them, open a new PowerShell window and run the same lines again:`n  " +
            ($missing -join "`n  "))
    }

    $disk = [IO.DriveInfo]::new([IO.Path]::GetPathRoot($source))
    $needed = if (Test-Path -LiteralPath (Join-Path $source 'build\vcpkg\installed')) { 3 } else { 12 }
    if ($disk.AvailableFreeSpace -lt $needed * 1GB) {
        Stop-Build ('{0} has {1:N0} GB free, and the build needs about {2} GB' -f
            $disk.Name, ($disk.AvailableFreeSpace / 1GB), $needed) 'free some space and run the line again'
    }
    $memory = (Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory
    if ($memory -lt 15GB) {
        [Console]::Error.WriteLine(('This computer has {0:N0} GB of RAM: the build can be slow or run out. ' +
            'If it does, set $env:CMAKE_BUILD_PARALLEL_LEVEL=1 and run the line again.') -f ($memory / 1GB))
    }

    $dist = Join-Path $source 'dist'
    if (Test-Path -LiteralPath $dist) { Remove-Item -LiteralPath $dist -Recurse -Force }
    $script = Join-Path (New-Item -ItemType Directory -Force (Join-Path $source 'build')).FullName 'install-build.ps1'
    # A separate PowerShell 7 keeps the developer environment out of this window.
    Set-Content -LiteralPath $script -Encoding UTF8 -Value @'
param($Vcvars, $Backend, $Cuda, $Llvm, $SevenZip)
$ErrorActionPreference = 'Stop'
foreach ($line in cmd.exe /d /c "call `"$Vcvars`" >nul && set") {
    $name, $value = $line -split '=', 2
    if ($name) { Set-Item -LiteralPath "env:$name" -Value $value }
}
if ($Llvm) { $env:Path = "$Llvm;$env:Path" }
if ($SevenZip) { $env:Path = "$env:Path;$SevenZip" }
if ($Cuda) {
    $env:CUDA_PATH = $Cuda
    $env:Path = "$Cuda\bin;$env:Path"
}
Set-Location -LiteralPath (Split-Path $PSScriptRoot)
./tools/release_windows_deps.ps1 -RuntimeFiles
if ($LASTEXITCODE) { exit $LASTEXITCODE }
python tools/package_release.py local windows-x64 $Backend dist --only $env:MULTIMODAL_ONLY
exit $LASTEXITCODE
'@
    Show-Stage building "$only for $Backend (the first build takes a long time)"
    $arguments = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $script, '-Vcvars', $vcvars, '-Backend', $Backend)
    if ($cuda) { $arguments += '-Cuda', $cuda }
    if ($llvm) { $arguments += '-Llvm', $llvm }
    if ($sevenZip) { $arguments += '-SevenZip', $sevenZip }
    # The release package targets one GPU generation; build for the ones in this computer.
    $chosen = $env:CUDAARCHS
    if ($cuda -and -not $chosen) { $env:CUDAARCHS = $architectures -join ';' }
    try {
        & $pwsh.Source @arguments | Out-Host
    } finally {
        $env:CUDAARCHS = $chosen
    }
    if ($LASTEXITCODE) { Stop-Build 'the build failed' "see the error above; build logs are in $source\build\packaging" }

    $archives = @(Get-ChildItem -LiteralPath $dist -Filter "multimodal-local-$platform-$Backend-*.zip" |
        Where-Object { $_.Name -notlike '*-runtime.zip' })
    if ($archives.Count -ne 1) { Stop-Build 'the build wrote no single package' "see $dist" }
    $assets = [hashtable]::new([StringComparer]::Ordinal)
    foreach ($file in Get-ChildItem -LiteralPath $dist -File) { $assets[$file.Name] = $file.FullName }
    @{
        Source = $source
        Commit = "$(& $git.Source -C $source rev-parse --short HEAD)"
        Ref = $ref
        Backend = $Backend
        Package = $archives[0].BaseName.Substring('multimodal-local-'.Length)
        Assets = $assets
    }
}

$architecture = $env:PROCESSOR_ARCHITEW6432
if (-not $architecture) { $architecture = $env:PROCESSOR_ARCHITECTURE }
if ($env:OS -ne 'Windows_NT' -or $architecture -ne 'AMD64') {
    Stop-Install 'prebuilt Windows packages require x64 Windows' 'see docs/build.md for source builds' 2
}

$backend = 'cpu'
$nvidia = Get-Command nvidia-smi.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
try {
    if ($nvidia) {
        $devices = & $nvidia.Source -L 2>$null
        if ($LASTEXITCODE -eq 0 -and $devices -match '^GPU [0-9]') { $backend = 'cuda' }
    }
} catch { $backend = 'cpu' }
$package = "$platform-$backend"
if ($Kitten) { $package += '-kitten' }

if (-not $Version) { $Version = $env:MULTIMODAL_VERSION }
$tagPattern = '^[a-zA-Z0-9][a-zA-Z0-9._+-]*\z'
if ($Version -and $Version -cnotmatch $tagPattern) {
    Stop-Install 'invalid release tag' 'pass a published release tag' 3
}
$token = $env:GH_TOKEN
$gh = Get-Command gh -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $token -and $gh) {
    try { $token = & $gh.Source auth token 2>$null } catch { $token = $null }
}
$headers = @{ Accept = 'application/vnd.github+json' }
if ($token) { $headers.Authorization = "Bearer $token" }
$api = "https://api.github.com/repos/$repo/releases"
$selected = $null
if ($only) {
    try {
        if ($Kitten) { Stop-Build '-Kitten and MULTIMODAL_ONLY pick different engines' "set MULTIMODAL_ONLY='kitten-tts,kitten-asr'" }
        $built = Build-Package $backend
    } catch {
        [Console]::Error.WriteLine("error: $($_.Exception.Message)")
        if ($PSCommandPath) { exit 1 }
        return
    }
    $backend = $built.Backend
    $package = $built.Package
    $selectedAssets = $built.Assets
    $Version = 'local'
} else {
    try {
        $page = 1
        do {
            $releases = Invoke-RestMethod -UseBasicParsing -Headers $headers -Uri "${api}?per_page=100&page=$page"
            foreach ($release in $releases) {
                $tag = $release.tag_name
                if ($release.draft -or $tag -cnotmatch $tagPattern -or ($Version -and $tag -cne $Version)) { continue }
                if ($selected -and $selected.published_at -ge $release.published_at) { continue }
                $assets = [hashtable]::new([StringComparer]::Ordinal)
                foreach ($asset in $release.assets) {
                    if ($asset.state -eq 'uploaded') { $assets[$asset.name] = $asset.id }
                }
                $name = "multimodal-$tag-$package.zip"
                if (($assets[$name] -or $assets["$name.part001"]) -and $assets['SHA256SUMS']) {
                    $selected = $release
                    $selectedAssets = $assets
                }
            }
            $page++
        } while ($releases.Count -eq 100)
    } catch {
        [Console]::Error.WriteLine("Could not list GitHub releases for $repo; check the connection and set GH_TOKEN for private access.")
        exit 3
    }
    if (-not $selected) {
        $pin = if ($Version) { " for $Version" }
        [Console]::Error.WriteLine("No release with a $package package was found${pin}; build from source: docs/build.md")
        exit 3
    }
    $Version = $selected.tag_name
}

if (-not $env:LOCALAPPDATA) {
    Stop-Install 'LOCALAPPDATA is unavailable' 'run the installer from your Windows user account'
}
$parent = Join-Path $env:LOCALAPPDATA 'Programs'
$prefix = Join-Path $parent 'Multimodal.cpp'
$bin = Join-Path $prefix 'bin'
$archive = "multimodal-$Version-$package.zip"
# Keep the fresh staging directory short for the Windows PowerShell ZIP API.
# It stays beside the installation for the existing same-volume move and rollback.
$work = Join-Path $parent ('.mm-' + [guid]::NewGuid().ToString('N'))
$staged = Join-Path $work 'r'
$previous = Join-Path $work 'previous'
$checksums = Join-Path $work 'SHA256SUMS'
$preserveWork = $false
$lock = $null

try {
    New-Item -Path $work -ItemType Directory -Force | Out-Null
    try {
        if ([Console]::IsErrorRedirected) { $ProgressPreference = 'SilentlyContinue' }
        $headers.Accept = 'application/octet-stream'
        Download-Asset 'SHA256SUMS' $checksums
        Expand-VerifiedArchive $archive $staged
    } catch {
        Stop-Install "could not download, verify, or extract $archive" $_.Exception.Message 3
    }
    if (-not (Test-Path -LiteralPath (Join-Path $staged 'bin\multimodal.exe') -PathType Leaf) -or
        -not (Test-Path -LiteralPath (Join-Path $staged 'libexec\multimodal') -PathType Container)) {
        Stop-Install "incomplete release archive $archive" 'choose an archive containing the CLI and its runners' 3
    }
    try {
        Install-GgmlLibraries $staged
        Install-SharedLibraries $staged
    } catch {
        Stop-Install "could not prepare shared libraries in $archive" $_.Exception.Message 3
    }
    if ($backend -eq 'cuda') {
        try {
            $manifest = Join-Path $staged 'libexec\multimodal\runtime\cuda-libraries.txt'
            $bundled = -not (Test-Path -LiteralPath $manifest -PathType Leaf)
            if (-not $bundled) {
                $probe = Start-Process -FilePath (Join-Path $staged 'bin\multimodal.exe') `
                    -ArgumentList '--check-cuda-runtime' -WorkingDirectory $staged -NoNewWindow -Wait -PassThru
                $bundled = $probe.ExitCode -ne 0 -or -not (Test-CudaRunners $staged)
                if ($bundled) { Expand-VerifiedArchive "multimodal-$Version-$package-runtime.zip" $staged }
            }
            if ($bundled) { Install-CudaLibraries $staged }
            if ($bundled -and (Test-Path -LiteralPath $manifest -PathType Leaf) -and -not (Test-CudaRunners $staged)) {
                throw 'the bundled CUDA libraries did not load'
            }
        } catch {
            Stop-Install "could not prepare CUDA libraries in $archive" $_.Exception.Message 3
        }
    }
    Show-Stage installing $prefix
    $lock = [IO.File]::Open("$prefix.install.lock", 'OpenOrCreate', 'ReadWrite', 'None')
    if (Test-Path -LiteralPath $prefix) {
        if (-not (Test-Path -LiteralPath (Join-Path $bin 'multimodal.exe') -PathType Leaf)) {
            Stop-Install "install directory already exists at $prefix" 'move the existing directory and rerun the installer'
        }
        if ($only) {
            # `name-cpu` is the CPU fallback of a GPU package's `name`.
            $names = { param($Root) @(Get-ChildItem -LiteralPath (Join-Path $Root 'libexec\multimodal') -Directory |
                Where-Object { Test-Path -LiteralPath (Join-Path $_.FullName 'multimodal-server.exe') } |
                ForEach-Object { $_.Name -replace '-cpu$' } | Sort-Object -Unique) }
            $kept = & $names $staged
            $removed = @(& $names $prefix | Where-Object { $kept -notcontains $_ })
        }
        [IO.Directory]::Move($prefix, $previous)
        $preserveWork = $true
    }
    try {
        [IO.Directory]::Move($staged, $prefix)
        $preserveWork = $false
    } catch {
        if ($preserveWork) {
            [IO.Directory]::Move($previous, $prefix)
            $preserveWork = $false
        }
        throw
    }
} catch {
    Stop-Install "could not install to $prefix" 'close running multimodal processes, check permissions, and retry'
} finally {
    if ($lock) { $lock.Dispose() }
    if ($preserveWork) {
        [Console]::Error.WriteLine("hint: restore your previous installation from $previous")
    } elseif (Test-Path -LiteralPath $work) {
        Remove-Item -LiteralPath $work -Recurse -Force -ErrorAction SilentlyContinue
    }
}

try {
    $userPath = [Environment]::GetEnvironmentVariable('Path', 'User')
    $entries = $userPath -split ';' | Where-Object { $_ }
    if ($entries -notcontains $bin) {
        [Environment]::SetEnvironmentVariable('Path', ((@($bin) + $entries) -join ';'), 'User')
    }
    if (($env:Path -split ';') -notcontains $bin) { $env:Path = "$bin;$env:Path" }
} catch {
    [Console]::Error.WriteLine("hint: add $bin to your user PATH")
}

if ($only) { $Version = if ($built.Ref.StartsWith($built.Commit)) { $built.Commit } else { "$($built.Ref) $($built.Commit)" } }
Write-Output "installed    $bin\multimodal.exe ($Version, $backend)"
if ($only) {
    $size = (Get-ChildItem -LiteralPath $built.Source -Recurse -File -Force -ErrorAction SilentlyContinue |
        Measure-Object Length -Sum).Sum
    Write-Output ('source       {0} ({1:N1} GB; a rebuild reuses it, delete it to free the space)' -f
        $built.Source, ($size / 1GB))
    if ($removed) {
        Write-Output "replaced     an install that also had $($removed -join ', ')"
        Write-Output "             for every engine: Remove-Item Env:MULTIMODAL_ONLY, then run the install line"
    }
}
$runtime = Join-Path $prefix 'RUNTIME.txt'
if (Test-Path -LiteralPath $runtime) {
    [Console]::Error.WriteLine((Get-Content -LiteralPath $runtime -Raw))
}
