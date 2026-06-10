# ADA — start the LAMINUS reverse bridge (remote access with NO inbound port).
# Requires: the console running on :8700 and secrets/laminus-bridge-sa.json.
# Remote console: https://laminus-secret-gateway-260606.web.app/meme
$root = Split-Path $PSScriptRoot -Parent
if (-not (Test-Path (Join-Path $root "secrets\laminus-bridge-sa.json"))) {
    Write-Error "missing secrets\laminus-bridge-sa.json (service-account key)"
    exit 1
}
New-Item -ItemType Directory -Force (Join-Path $root "logs") | Out-Null
Start-Process -FilePath "C:\Python314\python.exe" `
    -ArgumentList "-m", "dashboard.bridge_laminus" `
    -WorkingDirectory $root -WindowStyle Hidden `
    -RedirectStandardOutput (Join-Path $root "logs\bridge.out.log") `
    -RedirectStandardError (Join-Path $root "logs\bridge.err.log")
Write-Host "ADA bridge started (outbound-only). Watch logs\bridge.out.log"
