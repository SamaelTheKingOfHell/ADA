param(
    [string]$ListenAddress = "127.0.0.1",
    [int]$Port = 8700
)

$ErrorActionPreference = "Stop"
$AdaRoot = Split-Path -Parent $PSScriptRoot
$LogDir = Join-Path $AdaRoot "logs"
$HealthUrl = "http://$ListenAddress`:$Port/api/live"
$LauncherLog = Join-Path $LogDir "runtime-launcher.log"

New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

function Write-LauncherLog([string]$Message) {
    Add-Content -LiteralPath $LauncherLog -Encoding utf8 -Value (
        "[{0}] {1}" -f (Get-Date -Format "yyyy-MM-ddTHH:mm:ss.fffK"), $Message
    )
}

function Test-Health {
    try {
        Invoke-RestMethod -Uri $HealthUrl -TimeoutSec 2 | Out-Null
        return $true
    } catch {
        return $false
    }
}

function Find-CudaPython {
    $candidates = [System.Collections.Generic.List[string]]::new()
    if ($env:ADA_PYTHON) {
        $candidates.Add($env:ADA_PYTHON)
    }

    $localPython = Join-Path $AdaRoot ".venv\Scripts\python.exe"
    if (Test-Path -LiteralPath $localPython) {
        $candidates.Add($localPython)
    }

    if (Get-Command py.exe -ErrorAction SilentlyContinue) {
        foreach ($line in (& py.exe -0p 2>$null)) {
            if ($line -match "([A-Za-z]:\\.*python\.exe)\s*$") {
                $candidates.Add($Matches[1])
            }
        }
    }

    foreach ($command in (Get-Command python.exe -All -ErrorAction SilentlyContinue)) {
        if ($command.Source) {
            $candidates.Add($command.Source)
        }
    }

    foreach ($pattern in @(
        "C:\Python*\python.exe",
        "$env:LOCALAPPDATA\Programs\Python\Python*\python.exe"
    )) {
        foreach ($python in (Get-ChildItem -Path $pattern -File -ErrorAction SilentlyContinue)) {
            $candidates.Add($python.FullName)
        }
    }

    foreach ($candidate in ($candidates | Select-Object -Unique)) {
        if (-not (Test-Path -LiteralPath $candidate)) {
            continue
        }
        Write-LauncherLog "Checking CUDA runtime: $candidate"
        & $candidate -c "import torch, transformers, accelerate, bitsandbytes; raise SystemExit(0 if torch.cuda.is_available() else 2)" 2>$null
        if ($LASTEXITCODE -eq 0) {
            Write-LauncherLog "Selected CUDA runtime: $candidate"
            return $candidate
        }
    }

    Write-LauncherLog "No CUDA-capable Python runtime found."
    throw "No CUDA-capable ADA Python runtime was found. Set ADA_PYTHON to a Python with CUDA PyTorch, Transformers, and Accelerate."
}

if (Test-Health) {
    Write-LauncherLog "ADA Console already healthy on :$Port"
    Write-Host "ADA Console already healthy on :$Port"
    exit 0
}

Write-LauncherLog "Starting ADA dependencies from $AdaRoot"
& (Join-Path $PSScriptRoot "start_ice.ps1")

$ice = $null
$iceDeadline = (Get-Date).AddSeconds(30)
do {
    try {
        $ice = Invoke-RestMethod -Uri "http://127.0.0.1:8004/health" -TimeoutSec 2
        if ($ice.ok) {
            break
        }
    } catch {}
    Start-Sleep -Milliseconds 500
} while ((Get-Date) -lt $iceDeadline)

if (-not $ice -or -not $ice.ok) {
    Write-LauncherLog "ADA ICE failed to become healthy."
    throw "ADA ICE did not become healthy on port 8004."
}

Write-LauncherLog "ADA ICE is healthy."
$Python = Find-CudaPython
$env:ADA_MAX_VRAM_GB = if ($env:ADA_MAX_VRAM_GB) { $env:ADA_MAX_VRAM_GB } else { "14" }
$env:ADA_VRAM_RESERVE_GB = if ($env:ADA_VRAM_RESERVE_GB) { $env:ADA_VRAM_RESERVE_GB } else { "1.5" }
$env:ADA_MIN_RAM_RESERVE_GB = if ($env:ADA_MIN_RAM_RESERVE_GB) { $env:ADA_MIN_RAM_RESERVE_GB } else { "6" }
$env:ADA_INFERENCE_QUANT = if ($env:ADA_INFERENCE_QUANT) { $env:ADA_INFERENCE_QUANT } else { "int8" }
$env:CUDA_MODULE_LOADING = "LAZY"
$env:PYTHONUNBUFFERED = "1"
$env:TOKENIZERS_PARALLELISM = "false"

$consoleProcess = Start-Process -FilePath $Python `
    -ArgumentList "-m", "dashboard.server", "--host", $ListenAddress, "--port", "$Port" `
    -WorkingDirectory $AdaRoot `
    -WindowStyle Hidden `
    -RedirectStandardOutput (Join-Path $LogDir "console.log") `
    -RedirectStandardError (Join-Path $LogDir "console.err.log") `
    -PassThru
Write-LauncherLog "Started ADA Console process $($consoleProcess.Id)."

$consoleDeadline = (Get-Date).AddSeconds(45)
do {
    if (Test-Health) {
        Write-LauncherLog "ADA Console is healthy on :$Port."
        Write-Host "ADA Console healthy on :$Port using CUDA runtime $Python"
        exit 0
    }
    Start-Sleep -Milliseconds 500
} while ((Get-Date) -lt $consoleDeadline)

Write-LauncherLog "ADA Console failed its liveness deadline."
throw "ADA Console did not become healthy on port $Port. Check logs/console.err.log."
