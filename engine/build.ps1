# build.ps1 — Configure and build the NNUE engine
#
# Prerequisites:
#   - CMake 3.16+  (https://cmake.org/download/)
#   - A C++20 compiler:
#       Windows: Visual Studio 2022 with "Desktop development with C++" workload
#       or MinGW-w64 (add to PATH, then pass -G "MinGW Makefiles" to cmake)
#   - Git (for FetchContent to clone the chess library)
#
# Usage (from the project root or from engine/):
#   .\engine\build.ps1
#
# After a successful build, nnue_engine.exe will be placed in engine/.
# Then run:  python export_weights.py
# Then restart the devtools — the bot will pick up the C++ engine automatically.

$ErrorActionPreference = "Stop"

# Use full path to cmake in case it's not on PATH yet
$cmake = "cmake"
if (-not (Get-Command cmake -ErrorAction SilentlyContinue)) {
    $candidates = @(
        "C:\Program Files\CMake\bin\cmake.exe",
        "C:\Program Files (x86)\CMake\bin\cmake.exe"
    )
    $cmake = $candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
    if (-not $cmake) { throw "cmake not found. Install from https://cmake.org/download/" }
    Write-Host "Using cmake at: $cmake" -ForegroundColor DarkGray
}

$EngineDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$BuildDir  = Join-Path $EngineDir "build"

Write-Host "=== Building NNUE Engine ===" -ForegroundColor Cyan
Write-Host "Engine dir : $EngineDir"
Write-Host "Build dir  : $BuildDir"
Write-Host ""

# Create build directory
if (-not (Test-Path $BuildDir)) {
    New-Item -ItemType Directory -Path $BuildDir | Out-Null
}

Push-Location $BuildDir
try {
    # Configure
    Write-Host "-- Configuring (Release) ..." -ForegroundColor Yellow
    & $cmake .. -DCMAKE_BUILD_TYPE=Release
    if (-not $?) { throw "CMake configure failed" }

    # Build
    Write-Host ""
    Write-Host "-- Building ..." -ForegroundColor Yellow
    & $cmake --build . --config Release
    if (-not $?) { throw "CMake build failed" }

    Write-Host ""
    Write-Host "=== Build succeeded ===" -ForegroundColor Green
    Write-Host "Binary: $EngineDir\nnue_engine.exe"
    Write-Host ""
    Write-Host "Next steps:"
    Write-Host "  1. python export_weights.py       (generate engine/nnue_weights.bin)"
    Write-Host "  2. Restart devtools               (bot will auto-detect the engine)"
} finally {
    Pop-Location
}
