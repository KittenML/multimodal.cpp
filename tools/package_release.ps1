param(
    [Parameter(Mandatory, Position=0)] [string]$Version,
    [Parameter(Mandatory, Position=1)] [string]$Platform,
    [Parameter(Mandatory, Position=2)] [string]$Backend,
    [Parameter(Mandatory, Position=3)] [string]$Output,
    [switch]$Preview
)
$ErrorActionPreference = 'Stop'
$option = @()
if ($Preview) { $option += '--preview' }
& python (Join-Path $PSScriptRoot 'package_release.py') $Version $Platform $Backend $Output @option
exit $LASTEXITCODE
