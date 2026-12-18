param(
    [Parameter(Position = 0)]
    [ValidateSet("install", "uninstall", "status", "start", "stop")]
    [string]$Action = "status"
)

$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent $PSScriptRoot
Set-Location $RootDir
uv run chomu --service $Action
