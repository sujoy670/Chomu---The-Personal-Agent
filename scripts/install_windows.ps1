param(
    [switch]$SkipUvInstall
)

$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent $PSScriptRoot
Write-Host "[chomu] Project root: $RootDir"

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    if ($SkipUvInstall) {
        throw "uv is required but not found on PATH."
    }
    Write-Host "[chomu] Installing uv..."
    irm https://astral.sh/uv/install.ps1 | iex
    $env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
}

Set-Location $RootDir
uv python install 3.11
uv sync --python 3.11 --frozen
uv run chomu --check

if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
    Write-Host "[chomu] Missing ffmpeg. Install via: winget install Gyan.FFmpeg" -ForegroundColor Yellow
}
if (-not (Get-Command ollama -ErrorAction SilentlyContinue)) {
    Write-Host "[chomu] Optional local LLM (Ollama) missing. Install via: winget install Ollama.Ollama" -ForegroundColor Yellow
    Write-Host "        Then run: ollama pull qwen2.5:1.5b-instruct-q4_K_M" -ForegroundColor Yellow
}

Write-Host ""
Write-Host "[chomu] Installation complete. Next steps:"
Write-Host "  1. uv run chomu --setup-pin"
Write-Host "  2. uv run chomu --enroll-voice"
Write-Host "  3. uv run chomu --service install; uv run chomu --service start"
