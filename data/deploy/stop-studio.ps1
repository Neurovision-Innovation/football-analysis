[CmdletBinding()]
param(
    [int]$Port = 8010
)

$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$pidFile = Join-Path $root 'data\studio.pid'

if (Test-Path $pidFile) {
    $saved = Get-Content $pidFile -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($saved -match '^\d+$') {
        Stop-Process -Id ([int]$saved) -Force -ErrorAction SilentlyContinue
    }
}

Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue |
    Select-Object -ExpandProperty OwningProcess -Unique |
    ForEach-Object { Stop-Process -Id $_ -Force -ErrorAction SilentlyContinue }

Remove-Item -Path $pidFile -Force -ErrorAction SilentlyContinue
Write-Output "Football Studio stop requested for port $Port."
