param(
    [string]$Version,
    [switch]$Kitten
)

# The install line of the docs runs this text in the user's own window: this block keeps its settings and names out of it.
& {
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$repo = 'KittenML/multimodal.cpp'
$platform = 'windows-x64'
# Engine or model names, such as 'kokoro': build a package with only these from source, then install it.
$only = $env:MULTIMODAL_ONLY

$stopped = 'the install failed; the error is above'

# A file ends with an exit code. In a window `exit` would close it, and the message with it.
function Stop-Script($Code) {
    if ($PSCommandPath) { exit $Code }
    throw $stopped
}

function Stop-Install($Message, $Hint, $Code = 1) {
    [Console]::Error.WriteLine("error: $Message`nhint: $Hint")
    Stop-Script $Code
}

function Show-Stage($Name, $Detail) {
    if (-not [Console]::IsErrorRedirected) {
        [Console]::Error.WriteLine(('{0,-12} {1}' -f $Name, $Detail))
    }
}

function Download-Asset($Name, $Destination) {
    if ($only) {
        Copy-Item -LiteralPath $selectedAssets[$Name] -Destination $Destination
        return
    }
    $uri = "https://github.com/$repo/releases/download/$Version/$Name"
    if ($token) { $uri = "$api/assets/$($selectedAssets[$Name])" }
    # Invoke-WebRequest can wait for ever on a connection that stopped. curl.exe (Windows 10 1803 and later) gives up,
    # but knows nothing of a proxy set in Windows, so a computer with one keeps Invoke-WebRequest.
    $curl = Get-Command curl.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    $proxy = [Net.WebRequest]::DefaultWebProxy
    if ($curl -and (-not $proxy -or $proxy.IsBypassed([Uri]$uri))) {
        $shown = '--progress-bar'
        if ([Console]::IsErrorRedirected) { $shown = '--silent' }
        # As in install.sh: a try under 100 kB/s for 30 s goes on over a new connection, from the bytes that are
        # here; the last two give up only when nothing arrives, so that a slow line still finishes.
        foreach ($slowest in 100000, 100000, 100000, 1, 1) {
            $options = @('-q', '--fail', '--location', $shown, '--continue-at', '-', '--connect-timeout', 30,
                '--speed-limit', $slowest, '--speed-time', 30, '--output', $Destination)
            if ($token) {
                "Authorization: Bearer $token" |
                    & $curl.Source @options -H '@-' -H 'Accept: application/octet-stream' $uri
            } else {
                & $curl.Source @options $uri
            }
            if ($LASTEXITCODE -eq 0) { return }
            # 33: the server cannot go on from there, so start again.
            if ($LASTEXITCODE -eq 33) { Remove-Item -LiteralPath $Destination -ErrorAction SilentlyContinue }
            Show-Stage retrying $Name
            Start-Sleep -Seconds 2
        }
        # curl.exe can fail where Windows does not, as on a certificate check behind a proxy that reads the traffic.
    }
    if ($token) { Invoke-WebRequest -UseBasicParsing -Headers $headers -Uri $uri -OutFile $Destination }
    else { Invoke-WebRequest -UseBasicParsing -Uri $uri -OutFile $Destination }
    $global:LASTEXITCODE = 0  # a curl.exe that failed would be left behind by a successful install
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
            if ($entry -cmatch '^bin/[A-Za-z0-9_][A-Za-z0-9._+-]*(?i:\.dll)\z') {
                $library = Get-Item -LiteralPath (Join-Path (Join-Path $Staged 'bin') $entry.Substring(4))
            } elseif ($entry -cmatch '^[1-9][0-9]*/[A-Za-z0-9_][A-Za-z0-9._+-]*(?i:\.dll)\z') {
                $library = Get-Item -LiteralPath (Join-Path $shared $entry)
            } else {
                throw 'the shared library manifest contains an invalid path'
            }
            Install-RuntimeLibrary $library $runner.FullName
        }
    }
}

function Stop-Build($Message, $Hint) {
    throw "$Message`nhint: $Hint"
}

# PATH can name drives that are not there, which Join-Path and Test-Path do not accept.
function Find-Program($Name, $Path) {
    foreach ($entry in $Path -split ';') {
        $directory = $entry.Trim().Trim('"')
        if (-not $directory -or $directory.IndexOfAny([IO.Path]::GetInvalidPathChars()) -ge 0) { continue }
        $file = [IO.Path]::Combine($directory, $Name)
        if ([IO.File]::Exists($file)) { return $file }
    }
}

function Get-ProgramVersion($Program) {
    if ($Program -and "$(& $Program --version)" -match '\d+\.\d+\.\d+') { [version]$Matches[0] }
}

# When the caller redirects output (`*> log`, `iex 2>&1`), Windows PowerShell ends the script at a native program's
# first line on stderr, progress and warnings too. These programs are judged by their exit codes.
function Invoke-Program([scriptblock]$Command) {
    $ErrorActionPreference = 'Continue'
    & $Command
}

# The engines package_release.py will build for MULTIMODAL_ONLY, each with its backend. It reads the names (engines,
# models, aliases, name:precision), so the tools and the backend are chosen from the same answer as the package.
function Get-OnlyRunners($Source, $Backend) {
    $code = @'
import json, sys
sys.path.insert(0, 'tools')
try:
    from package_release import only_runners
except ImportError:
    print('this version cannot build part of a package\nhint: use v0.1.5 or newer')
    sys.exit(1)
manifest = json.load(open('packaging/runners.json', encoding='utf-8'))
key = 'windows-x64-' + sys.argv[1]
runners = [(name, recipe, sys.argv[1]) for name, recipe in manifest['platforms'][key].items()]
fallback = manifest['cpu_fallbacks'].get(key)
if fallback:
    runners += [(name + '-cpu' if name in manifest['platforms'][key] else name, recipe, 'cpu')
                for name, recipe in manifest['platforms'][fallback].items()]
sdk = manifest.get('ggml_sdk', {})
try:
    for name, recipe, backend in only_runners(runners, sys.argv[2], key):
        ggml = sdk.get('windows-x64-' + backend) if 'shared_ggml' in recipe else None
        owner = manifest['platforms']['windows-x64-' + backend].get(recipe.get('sdk_owner'))
        steps = json.dumps([recipe, owner, ggml])
        # The video script compiles with Clang for the CPU, which the recipe itself does not say.
        video_cpu = backend == 'cpu' and 'build_edge_wan_sdk.sh' in steps
        clang = ['clang'] if 'clang' in steps or video_cpu else []
        print(name.removesuffix('-cpu'), backend, *clang)
except ValueError as error:
    print(error)
    sys.exit(1)
'@
    Push-Location -LiteralPath $Source
    try { $lines = @(Invoke-Program { $code | & python -I - $Backend $only }) } finally { Pop-Location }
    if ($LASTEXITCODE) { throw ($lines -join "`n") }
    @{
        Wanted = @($lines | ForEach-Object { ($_ -split ' ')[0] } | Sort-Object -Unique)
        Cuda = [bool]($lines -match ' cuda\b')
        Clang = [bool]($lines -match ' clang$')
    }
}

# vcpkg's FFmpeg does not build under a path with spaces, and a user name can bring those or non-English letters.
# The build then moves under the drive root, where other accounts can create and rename folders, and it runs what
# it finds there. So the folder is made with its permissions in one step, and one that is already there is used
# only if nobody but this user, SYSTEM and administrators could have written to it. It is never changed to fit.
function Get-SourceDirectory {
    $source = [IO.Path]::Combine($env:LOCALAPPDATA, 'mm-src')
    if ($source -cmatch '^[A-Za-z0-9_.:~\\-]+\z') { return $source }
    $user = [Security.Principal.WindowsIdentity]::GetCurrent().User.Value
    $source = "$env:SystemDrive\mm-src-$($user.Split('-')[-1])"
    $trusted = $user, 'S-1-5-18', 'S-1-5-32-544'
    try {
        if (-not (Test-Path -LiteralPath $source)) {
            $acl = [Security.AccessControl.DirectorySecurity]::new()
            $acl.SetAccessRuleProtection($true, $false)
            foreach ($account in $trusted) {
                $acl.AddAccessRule([Security.AccessControl.FileSystemAccessRule]::new(
                    [Security.Principal.SecurityIdentifier]::new($account), 'FullControl',
                    'ContainerInherit, ObjectInherit', 'None', 'Allow'))
            }
            # Neither call changes a folder that appeared in the meantime; the checks below decide about it.
            if ($PSVersionTable.PSEdition -eq 'Core') {
                [IO.FileSystemAclExtensions]::Create([IO.DirectoryInfo]::new($source), $acl)
            } else {
                [IO.Directory]::CreateDirectory($source, $acl) | Out-Null
            }
        }
        $item = Get-Item -LiteralPath $source -Force
        if (-not $item.PSIsContainer -or $item.Attributes -band [IO.FileAttributes]::ReparsePoint) {
            throw 'it is not a plain folder'
        }
        $found = Get-Acl -LiteralPath $source
        $others = @($found.GetAccessRules($true, $true, [Security.Principal.SecurityIdentifier]) |
            Where-Object { $_.IdentityReference.Value -notin $trusted })
        if ($found.GetOwner([Security.Principal.SecurityIdentifier]).Value -notin $user, 'S-1-5-32-544' -or
            -not $found.AreAccessRulesProtected -or $others.Count) {
            throw 'another account owns it or may have written to it'
        }
    } catch {
        Stop-Build "$env:LOCALAPPDATA cannot hold the build, and $source cannot be used: $($_.Exception.Message)" `
            "remove or rename $source (this can need an administrator) and run the line again"
    }
    [Console]::Error.WriteLine("The build cannot run under $env:LOCALAPPDATA, so it uses $source, " +
        'which only you, SYSTEM and administrators can open.')
    $source
}

function Build-Package($Backend) {
    if (-not $env:LOCALAPPDATA) { Stop-Build 'LOCALAPPDATA is unavailable' 'run the installer from your user account' }
    $source = Get-SourceDirectory
    $ref = if ($Version) { $Version } else { 'main' }
    $missing = [Collections.Generic.List[string]]::new()
    $architectures = @()
    $listed = $Backend -eq 'cuda'
    if (-not $listed) {
        # Display adapters on the PCI bus, with or without a working driver. A network session of a standard user
        # may not ask.
        $adapters = @()
        try {
            $adapters = @(Get-CimInstance Win32_PnPEntity -Filter "PNPDeviceID LIKE 'PCI\\%'" |
                Where-Object { @($_.CompatibleID) -match 'CC_03' } | ForEach-Object { $_.PNPDeviceID })
        } catch { }
        if ($adapters -match 'VEN_10DE') {
            $Backend = 'cuda'
        } elseif ($adapters -match 'VEN_1002') {
            [Console]::Error.WriteLine('Windows builds have no AMD GPU backend: building for the CPU.')
        } else {
            [Console]::Error.WriteLine('nvidia-smi lists no NVIDIA GPU: building for the CPU.')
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
    $vs = $null
    $vcvars = $null
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    if (Test-Path -LiteralPath $vswhere) {
        $vs = Invoke-Program {
            & $vswhere -latest -products '*' -version '[17.0,18.0)' `
                -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
        }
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
    $names = $null
    if ($git) {
        Show-Stage fetching "$repo $ref into $source"
        Invoke-Program { & $git.Source init -q $source }
        Invoke-Program { & $git.Source -C $source fetch -q --depth 1 "https://github.com/$repo.git" $ref }
        if ($LASTEXITCODE) {
            Stop-Build "could not fetch $ref" 'check the connection; give a release tag or a full commit hash'
        }
        Invoke-Program { & $git.Source -C $source checkout -q --force --detach FETCH_HEAD }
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
    if ($Backend -eq 'cuda' -and $listed) {
        # Query the driver only after selecting the runners. An old driver can fail the capability query.
        $driver = @(Invoke-Program { & $nvidia.Source --query-gpu=driver_version --format=csv,noheader })
        $driver = "$($driver | Select-Object -First 1)".Trim()
        if ($LASTEXITCODE -or $driver -notmatch '^\d+\.') {
            Stop-Build 'nvidia-smi could not report the NVIDIA driver version' `
                'install or repair the NVIDIA driver (580 or newer), then run the line again'
        }
        $oldDriver = [int]$driver.Split('.')[0] -lt 580
        if (-not $oldDriver) {
            $capabilities = @(Invoke-Program { & $nvidia.Source --query-gpu=compute_cap --format=csv,noheader } |
                ForEach-Object { "$_".Trim() -replace '\.' } | Where-Object { $_ -match '^\d+$' })
            if ($LASTEXITCODE -or -not $capabilities) {
                Stop-Build 'nvidia-smi could not report what the NVIDIA GPU supports' `
                    'install or repair the NVIDIA driver (580 or newer), then run the line again'
            }
            $architectures = @($capabilities | Where-Object { [int]$_ -ge 75 } | Sort-Object -Unique)
            if (-not $architectures) {
                [Console]::Error.WriteLine('CUDA 13 needs an RTX 20-series GPU or newer: building for the CPU.')
                $Backend = 'cpu'
                if ($git -and $python) {
                    $names = Get-OnlyRunners $source $Backend
                    $wanted = $names.Wanted
                }
            }
        }
    }
    $cuda = $null
    if ($Backend -eq 'cuda') {
        if (-not $listed) {
            Stop-Build 'nvidia-smi does not list your NVIDIA GPU' `
                'install or repair the NVIDIA driver (580 or newer), then run the line again'
        }
        if ($oldDriver) {
            Stop-Build "CUDA 13 needs NVIDIA driver 580 or newer, and this computer has $driver" `
                'update the NVIDIA driver, then run the line again'
        }
        $cuda = @($env:CUDA_PATH_V13_0, [Environment]::GetEnvironmentVariable('CUDA_PATH_V13_0', 'Machine'),
            "$env:ProgramFiles\NVIDIA GPU Computing Toolkit\CUDA\v13.0") |
            Where-Object { $_ -and [IO.File]::Exists([IO.Path]::Combine($_, 'bin\nvcc.exe')) } | Select-Object -First 1
        if (-not $cuda) {
            $missing.Add('winget install --id Nvidia.CUDA -e --version 13.0')
        } elseif ($vs -and -not [IO.File]::Exists(
                [IO.Path]::Combine($vs, 'MSBuild\Microsoft\VC\v170\BuildCustomizations\CUDA 13.0.props'))) {
            # CUDA adds this only to a Visual Studio that was there when it was installed.
            $missing.Add('winget install --id Nvidia.CUDA -e --version 13.0 --force')
        }
    }
    # A recipe that compiles with Clang also fetches LLVM OpenMP, which 7-Zip unpacks. Without the recipes, which
    # need git and python to read, ask for both for the engines that can use them.
    $llvm = $null
    $sevenZip = $null
    $needsClang = if ($names) { $names.Clang } else {
        [bool]($wanted | Where-Object { 'cohere-asr', 'whisper', 'image', 'indic', 'video', 'kitten2' -ccontains $_ })
    }
    if ($needsClang) {
        $clang = Find-Program 'clang.exe' "$env:ProgramFiles\LLVM\bin;$env:Path"
        if ((Get-ProgramVersion $clang) -eq [version]'22.1.8') { $llvm = Split-Path $clang }
        else { $missing.Add('winget install --id LLVM.LLVM -e --version 22.1.8') }
        $found = Find-Program '7z.exe' "$env:Path;$env:ProgramFiles\7-Zip"
        if ($found) { $sevenZip = Split-Path $found } else { $missing.Add('winget install --id 7zip.7zip -e') }
    }
    if ($missing.Count) {
        Stop-Build 'build tools are missing' ("install them (winget may ask for administrator approval), open a new " +
            "PowerShell window and run the same lines again:`n  " + ($missing -join "`n  "))
    }

    $disk = [IO.DriveInfo]::new([IO.Path]::GetPathRoot($source))
    $needed = if (Test-Path -LiteralPath (Join-Path $source 'build\vcpkg\installed')) { 3 } else { 12 }
    if ($disk.AvailableFreeSpace -lt $needed * 1GB) {
        Stop-Build ('{0} has {1:N0} GB free, and the build needs about {2} GB' -f
            $disk.Name, ($disk.AvailableFreeSpace / 1GB), $needed) 'free some space and run the line again'
    }
    $memory = 0
    try { $memory = (Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory } catch { }
    if ($memory -and $memory -lt 15GB) {
        [Console]::Error.WriteLine(('This computer has {0:N0} GB of RAM: the build can be slow or run out. ' +
            'If it does, set $env:CMAKE_BUILD_PARALLEL_LEVEL=1 and run the line again.') -f ($memory / 1GB))
    }

    $dist = Join-Path $source 'dist'
    # cmd's rmdir removes a junction itself; some Windows PowerShell versions delete what it points to instead.
    if (Test-Path -LiteralPath $dist) {
        Invoke-Program { & cmd.exe /d /c rmdir /s /q $dist }
        if (Test-Path -LiteralPath $dist) { Stop-Build "could not clear $dist" 'close what is using it and run the line again' }
    }
    $script = Join-Path (New-Item -ItemType Directory -Force (Join-Path $source 'build')).FullName 'install-build.ps1'
    # A separate PowerShell 7 keeps the developer environment out of this window.
    Set-Content -LiteralPath $script -Encoding UTF8 -Value @'
param($Vcvars, $Backend, $Cuda, $Llvm, $SevenZip, $Temp)
$ErrorActionPreference = 'Stop'
foreach ($line in cmd.exe /d /c "call `"$Vcvars`" >nul && set") {
    $name, $value = $line -split '=', 2
    if ($name) { Set-Item -LiteralPath "env:$name" -Value $value }
}
if ($Temp) {
    # The user's own temporary and cache folders are under the path the build cannot use.
    $env:TEMP = $env:TMP = (New-Item -ItemType Directory -Force (Join-Path $Temp 'files')).FullName
    $env:VCPKG_DEFAULT_BINARY_CACHE = (New-Item -ItemType Directory -Force (Join-Path $Temp 'vcpkg')).FullName
}
# The developer environment points VCPKG_ROOT at Visual Studio's own copy; the build uses build/vcpkg.
Remove-Item env:VCPKG_ROOT -ErrorAction SilentlyContinue
if ($Llvm) { $env:Path = "$Llvm;$env:Path" }
if ($SevenZip) { $env:Path = "$env:Path;$SevenZip" }
if ($Cuda) {
    $env:CUDA_PATH = $Cuda
    $env:Path = "$Cuda\bin;$env:Path"
}
Set-Location -LiteralPath (Split-Path $PSScriptRoot)
# Versions up to v0.1.5 cannot prepare these files over the ones from an earlier run.
Remove-Item -LiteralPath .mmhome/packaging/windows-runtime -Recurse -Force -ErrorAction SilentlyContinue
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
    if (-not $source.StartsWith($env:LOCALAPPDATA)) { $arguments += '-Temp', (Join-Path $source 'temp') }
    # The release package targets one GPU generation; build for the ones in this computer.
    $chosen = $env:CUDAARCHS
    if ($cuda -and -not $chosen) { $env:CUDAARCHS = $architectures -join ';' }
    try {
        # One stream for the build's output and errors, so that a redirect of this window's output records both.
        Invoke-Program {
            & $pwsh.Source @arguments 2>&1 | ForEach-Object {
                Write-Host $(if ($_ -is [Management.Automation.ErrorRecord]) { $_.Exception.Message } else { $_ })
            }
        }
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
        Commit = "$(Invoke-Program { & $git.Source -C $source rev-parse --short HEAD })"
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
# The Windows CUDA download has GPU code for compute capability 8.9 and newer only (cuda_arch in
# tools/package_release.py), so none of it runs on an older card. A card that does not report a number keeps CUDA.
if ($backend -eq 'cuda' -and -not $only) {
    $capabilities = @()
    try {
        $capabilities = @(Invoke-Program { & $nvidia.Source --query-gpu=compute_cap --format=csv,noheader 2>$null })
        if ($LASTEXITCODE) { $capabilities = @() }
    } catch { $capabilities = @() }
    $capabilities = @($capabilities | ForEach-Object { "$_".Trim() } | Where-Object { $_ })
    if ($capabilities.Count -and -not @($capabilities | Where-Object {
                $_ -notmatch '^\d+\.\d+$' -or [version]$_ -ge [version]'8.9' }).Count) {
        $backend = 'cpu'
        $note = 'The Windows CUDA download needs an NVIDIA GPU of compute capability 8.9 or newer (RTX 40 series ' +
            "or L4), and this computer has $(($capabilities | Sort-Object -Unique) -join ', '): installing the CPU package."
        # CUDA 13.0, which a source build uses, starts at 7.5.
        if (@($capabilities | Where-Object { [version]$_ -ge [version]'7.5' }).Count) {
            $note += "`nTo use this GPU, build an engine from source: `$env:MULTIMODAL_ONLY='kokoro', then run the " +
                'install line again (needs driver 580 or newer and CUDA Toolkit 13.0; see docs/build.md).'
        }
        [Console]::Error.WriteLine($note)
    }
}
$package = "$platform-$backend"
if ($Kitten) { $package += '-kitten' }

# The engines of an install. `name-cpu` is the CPU fallback of a GPU package's `name`.
function Get-Engines($Root) {
    @(Get-ChildItem -LiteralPath (Join-Path $Root 'libexec\multimodal') -Directory -ErrorAction SilentlyContinue |
        Where-Object { Test-Path -LiteralPath (Join-Path $_.FullName 'multimodal-server.exe') } |
        ForEach-Object { $_.Name -replace '-cpu$' } | Sort-Object -Unique)
}

# Whether a program runs from this folder: nothing may write to the file of a program that runs.
function Test-Running($Root) {
    foreach ($program in Get-ChildItem -LiteralPath $Root -Recurse -File -Filter '*.exe' -ErrorAction SilentlyContinue) {
        try { [IO.File]::Open($program.FullName, 'Open', 'ReadWrite', 'None').Dispose() } catch { return $true }
    }
    $false
}

# The installs before this one go, except one that still runs: each update moves the one it finds to .mm-ID\previous.
function Remove-EarlierInstalls($Parent) {
    $count = 0
    $freed = 0
    foreach ($folder in Get-ChildItem -LiteralPath $Parent -Directory -Force -ErrorAction SilentlyContinue) {
        $old = Join-Path $folder.FullName 'previous'
        if ($folder.Name -cnotmatch '^\.mm-[0-9a-f]{32}\z' -or -not [IO.Directory]::Exists($old)) { continue }
        $size = (Get-ChildItem -LiteralPath $old -Recurse -File -Force -ErrorAction SilentlyContinue |
            Measure-Object Length -Sum).Sum / 1GB
        if (-not (Test-Running $old)) {
            Remove-Item -LiteralPath $folder.FullName -Recurse -Force -ErrorAction SilentlyContinue
        }
        if ([IO.Directory]::Exists($old)) {
            [Console]::Error.WriteLine(
                "note: an earlier install may still be in use, so it stays: $old. The next update tries again.")
        } else {
            $count++
            $freed += $size
        }
    }
    if ($count) { [Console]::Error.WriteLine(('note: removed {0} earlier install(s), {1:N1} GB' -f $count, $freed)) }
}

if (-not $Version) { $Version = $env:MULTIMODAL_VERSION }
$tagPattern = '^[a-zA-Z0-9][a-zA-Z0-9._+-]*\z'
if ($Version -and $Version -cnotmatch $tagPattern) {
    Stop-Install 'invalid release tag' 'pass a published release tag' 3
}
$token = $env:GH_TOKEN
$gh = Get-Command gh -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $token -and $gh) {
    try { $token = & $gh.Source auth token 2>$null } catch { $token = $null }
    $global:LASTEXITCODE = 0  # gh without a login exits 1, which a successful install would leave behind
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
        Stop-Script 1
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
        Stop-Script 3
    }
    if (-not $selected) {
        $pin = if ($Version) { " for $Version" }
        $instead = if ($Kitten) { 'leave out -Kitten for the full package, or ' }
        [Console]::Error.WriteLine("No release with a $package package was found${pin}; ${instead}build from source: docs/build.md")
        Stop-Script 3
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
    # The program must start before it replaces a working install. --help ends before it looks at the processor, list after.
    $program = Join-Path $staged 'bin\multimodal.exe'
    $said = try { Invoke-Program { & $program list 2>&1 } } catch { }
    $starts = try { Invoke-Program { & $program --help | Out-Null }; $LASTEXITCODE -eq 0 } catch { $false }
    if ($said -match 'this CPU has no AVX2') { Stop-Install 'this CPU has no AVX2' 'use an AVX2-capable x86-64 machine' 2 }
    if (-not $starts) {
        Stop-Install "multimodal $Version does not start on this system" 'pass -Version to install another release' 2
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
    $removed = @()
    if (Test-Path -LiteralPath $prefix) {
        if (-not (Test-Path -LiteralPath (Join-Path $bin 'multimodal.exe') -PathType Leaf)) {
            Stop-Install "install directory already exists at $prefix" 'move the existing directory and rerun the installer'
        }
        $installed = @(Get-Engines $prefix)
        if ($only -or $Kitten) {
            $kept = Get-Engines $staged
            $removed = @($installed | Where-Object { $kept -notcontains $_ })
        } elseif ($installed.Count -and -not @($installed | Where-Object { $_ -cnotlike 'kitten*' }).Count) {
            [Console]::Error.WriteLine(
                'note: this replaces the small Kitten package with the full one. To keep the small one, add -Kitten.')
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
    # The new version is in place: whatever happens here is no failed install.
    try {
        Remove-EarlierInstalls $parent
    } catch {
        [Console]::Error.WriteLine("note: could not remove an earlier install: $($_.Exception.Message)")
    }
} catch {
    if ($_.Exception.Message -ceq $stopped) { throw }
    Stop-Install "could not install to $prefix" 'close running multimodal processes, check permissions, and retry'
} finally {
    if ($lock) { $lock.Dispose() }
    if ($preserveWork) {
        [Console]::Error.WriteLine("hint: restore your previous installation from $previous")
    } elseif ([IO.Directory]::Exists($work) -and -not [IO.Directory]::Exists($previous)) {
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
}
if ($removed) {
    $again = if ($only) { 'Remove-Item Env:MULTIMODAL_ONLY, then run the install line' } else { 'install without -Kitten' }
    Write-Output "replaced     an install that also had $($removed -join ', ')"
    Write-Output "             for every engine: $again"
}
$runtime = Join-Path $prefix 'RUNTIME.txt'
if (Test-Path -LiteralPath $runtime) {
    [Console]::Error.WriteLine((Get-Content -LiteralPath $runtime -Raw))
}
# an older release has no `ui` command; read the help, so that nothing is written to the error stream
$open = if ((& "$bin\multimodal.exe" --help | Out-String) -match '(?m)^\s+ui\s') { 'ui' } else { 'run' }
Write-Output "open the page with: multimodal $open"
}
