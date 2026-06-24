# ADA — start the ISOLATED crystallized-intelligence daemon (ICE).
#
# Compartmentalization (NON-NEGOTIABLE): ADA never touches the Empire's shared
# hive mind. Same software (graphiti_server, embedded Kuzu), but ADA's own
# database file (inside this confidential repo) and its own port.
#
#   Empire Graphiti : 127.0.0.1:8000  -> Delegator ai-memory-venv graphiti_kuzu.db
#   ADA ICE         : 127.0.0.1:8004  -> <ADA>/memory/ada_graphiti_kuzu.db
#   (8002 is OCCUPIED by the Empire's letta_oai_shim — never reuse it.)
#
# Usage:  powershell -ExecutionPolicy Bypass -File scripts/start_ice.ps1

$ErrorActionPreference = "Stop"
$AdaRoot   = Split-Path -Parent $PSScriptRoot
$VenvDir   = "D:\The Order's Operations\Delegator\ai-memory-venv"
$Python    = Join-Path $VenvDir ".venv\Scripts\python.exe"
$MemDir    = Join-Path $AdaRoot "memory"
$Port      = 8004

New-Item -ItemType Directory -Force $MemDir | Out-Null

# Already up?
try {
    $h = Invoke-RestMethod "http://127.0.0.1:$Port/health" -TimeoutSec 2
    if ($h.ok) { Write-Host "ADA ICE already healthy on :$Port"; exit 0 }
} catch {}

# Same LLM/embedding config as the Empire daemons (.env), but the STORE is forced
# to ADA's private file below — .env must never redirect ADA's data elsewhere.
$envFile = Join-Path $VenvDir ".env"
if (Test-Path $envFile) {
    Get-Content $envFile | ForEach-Object {
        $line = $_.Trim()
        if ($line -and -not $line.StartsWith("#") -and $line.Contains("=")) {
            $idx = $line.IndexOf("=")
            [Environment]::SetEnvironmentVariable(
                $line.Substring(0, $idx).Trim(), $line.Substring($idx + 1).Trim(), "Process")
        }
    }
}

$env:GRAPHITI_KUZU_DB = Join-Path $MemDir "ada_graphiti_kuzu.db"   # ADA-private store
Start-Process -FilePath $Python `
    -ArgumentList "-m","uvicorn","graphiti_server:app","--host","127.0.0.1","--port","$Port" `
    -WorkingDirectory $VenvDir -WindowStyle Hidden `
    -RedirectStandardOutput (Join-Path $MemDir "ice_server.log") `
    -RedirectStandardError  (Join-Path $MemDir "ice_server.err")

Write-Host "ADA ICE starting on :$Port (db: $($env:GRAPHITI_KUZU_DB))"
