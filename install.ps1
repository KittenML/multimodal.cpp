param(
    [string]$Version,
    [switch]$Kitten
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$repo = 'KittenML/multimodal.cpp'
$platform = 'windows-x64'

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
    if ($token) {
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

Write-Output "installed    $bin\multimodal.exe ($Version, $backend)"
$runtime = Join-Path $prefix 'RUNTIME.txt'
if (Test-Path -LiteralPath $runtime) {
    [Console]::Error.WriteLine((Get-Content -LiteralPath $runtime -Raw))
}
