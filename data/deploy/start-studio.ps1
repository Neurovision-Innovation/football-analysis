[CmdletBinding()]
param(
    [int]$Port = 8010,
    [string]$BindHost = '127.0.0.1',
    [string]$TlsCert = '',
    [string]$TlsKey = ''
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$health = "http://${BindHost}:$Port/api/health"
if (($TlsCert -and -not $TlsKey) -or ($TlsKey -and -not $TlsCert)) {
    Write-Error 'Provide both -TlsCert and -TlsKey to enable HTTPS.'
    exit 1
}
$arguments = @('-m','uvicorn','backend.server:app','--host',$BindHost,'--port',"$Port")
if ($TlsCert -and $TlsKey) {
    $arguments += @('--ssl-certfile',$TlsCert,'--ssl-keyfile',$TlsKey)
    $health = "https://${BindHost}:$Port/api/health"
}

function Test-StudioHealth {
    try {
        $response = Invoke-RestMethod -Uri $health -TimeoutSec 2
        return [bool]$response.ok
    } catch {
        return $false
    }
}

if (Test-StudioHealth) {
    exit 0
}

$logDir = Join-Path $root 'data\logs'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$stdout = Join-Path $logDir "studio-$stamp.out.log"
$stderr = Join-Path $logDir "studio-$stamp.err.log"
$python = Join-Path $root '.venv\Scripts\python.exe'

if (-not (Test-Path $python)) {
    Write-Error "Python environment not found at $python"
    exit 1
}

# Prefer the football-tuned weights when they are present: the generic
# COCO model misses football-specific classes and the dedicated ball model.
# yolo11x is larger, so default its inference size to 512 to leave VRAM for
# a co-resident llama.cpp instance on a 4-6 GB card.
$footballModels = @(
    'data\models\yolo11x-football.pt',
    'data\models\yolo11n-football-ball.pt',
    'data\models\yolo11n.pt'
)
if (-not $env:FOOTBALL_YOLO_MODEL) {
    foreach ($candidate in $footballModels) {
        $model = Join-Path $root $candidate
        if (Test-Path $model) {
            $env:FOOTBALL_YOLO_MODEL = $model
            break
        }
    }
}
if ($env:FOOTBALL_YOLO_MODEL -and -not $env:FOOTBALL_YOLO_DEVICE) {
    $env:FOOTBALL_YOLO_DEVICE = 'auto'
}
if ($env:FOOTBALL_YOLO_MODEL -and -not $env:FOOTBALL_YOLO_IMGSZ) {
    $env:FOOTBALL_YOLO_IMGSZ = if ($env:FOOTBALL_YOLO_MODEL -like '*yolo11x-football.pt') { '512' } else { '640' }
}
if ($env:FOOTBALL_YOLO_MODEL -and -not $env:FOOTBALL_YOLO_CONF) {
    $env:FOOTBALL_YOLO_CONF = '0.15'
}

$process = Start-Process -FilePath $python `
    -ArgumentList $arguments `
    -WorkingDirectory $root -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput $stdout -RedirectStandardError $stderr

Set-Content -Path (Join-Path $root 'data\studio.pid') -Value $process.Id -Encoding ascii

for ($attempt = 0; $attempt -lt 40; $attempt++) {
    Start-Sleep -Milliseconds 500
    if (Test-StudioHealth) {
        $listener = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue |
            Select-Object -First 1
        if ($listener) {
            Set-Content -Path (Join-Path $root 'data\studio.pid') -Value $listener.OwningProcess -Encoding ascii
        }
        exit 0
    }
}

Write-Error "Football Studio did not become healthy at $health. See $stderr"
exit 1
