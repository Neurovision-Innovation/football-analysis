param(
    [switch]$ProbeChat,
    [ValidateRange(1,30)][int]$TimeoutSec = 3,
    [ValidateRange(3,120)][int]$ChatTimeoutSec = 30,
    [string[]]$ExtraEndpoint = @()
)

$knownPorts = @(8080,8081,8082,8083,8084,8090)
$localPorts = @()
if (Get-Command Get-NetTCPConnection -ErrorAction SilentlyContinue) {
    $localPorts = @(
        Get-NetTCPConnection -State Listen -ErrorAction SilentlyContinue |
            Where-Object {
                $process = Get-Process -Id $_.OwningProcess -ErrorAction SilentlyContinue
                $process.ProcessName -match '^(llama(?:[-_].*)?|freellama(?:[-_].*)?)$'
            } | Select-Object -ExpandProperty LocalPort
    )
}
$endpoints = @(
    'http://192.168.1.124:8080'
    'http://192.168.1.111:8083'
    'http://192.168.1.124:8083'
    'http://192.168.1.111:8080'
)
foreach ($port in ($knownPorts + $localPorts | Sort-Object -Unique)) {
    $endpoints += ('http://127.0.0.1:{0}' -f $port)
}
$endpoints += $ExtraEndpoint

function Get-RequestError($Failure) {
    $response = $Failure.Exception.Response
    if ($null -ne $response) { return ('HTTP {0}' -f [int]$response.StatusCode) }
    return $Failure.Exception.Message
}

$inventory = foreach ($endpoint in ($endpoints | Select-Object -Unique)) {
    $base = $endpoint.TrimEnd('/') -replace '/v1$', ''
    $uri = $null
    if (-not [uri]::TryCreate($base, [UriKind]::Absolute, [ref]$uri) -or
        $uri.Scheme -notin @('http','https') -or $uri.UserInfo -or $uri.Query -or $uri.Fragment) {
        Write-Warning 'Skipping an invalid endpoint. Supply a plain HTTP(S) base URL without credentials.'
        continue
    }
    $baseUrl = "$base/v1"
    try {
        $response = Invoke-RestMethod -Uri "$baseUrl/models" -Method Get -TimeoutSec $TimeoutSec -MaximumRedirection 0
        if ($null -eq $response -or -not $response.PSObject.Properties['data']) {
            throw 'Unexpected model-list response.'
        }
        $models = @(
            foreach ($m in $response.data) {
                if (-not $m.id) { continue }
                $status = if ($m.status -is [string]) { $m.status } elseif ($m.status.value) { $m.status.value } else { 'unknown' }
                [pscustomobject]@{ id = [string]$m.id; reportedStatus = [string]$status }
            }
        )
        $chat = $null
        if ($ProbeChat -and $models.Count -gt 0) {
            $chosen = $models | Where-Object { $_.reportedStatus -match '^(loaded|running|ready|active)$' } | Select-Object -First 1
            if ($null -eq $chosen -and $models.Count -eq 1 -and $models[0].reportedStatus -eq 'unknown') {
                $chosen = $models[0]
            }
            if ($null -eq $chosen) {
                $chat = [pscustomobject]@{ result = 'Skipped because no reported loaded model was identified.' }
            } else {
                $body = @{
                    model = $chosen.id
                    messages = @(@{ role = 'user'; content = 'Reply with the single word OK.' })
                    max_tokens = 32
                    temperature = 0
                    stream = $false
                } | ConvertTo-Json -Depth 6 -Compress
                $timer = [Diagnostics.Stopwatch]::StartNew()
                try {
                    $reply = Invoke-RestMethod -Uri "$baseUrl/chat/completions" -Method Post -Body $body -ContentType 'application/json' -TimeoutSec $ChatTimeoutSec -MaximumRedirection 0
                    $message = $reply.choices | Select-Object -First 1 -ExpandProperty message -ErrorAction SilentlyContinue
                    $result = if ($message.content -match '\bOK\b') { 'Answered OK' } elseif ($message.content) { 'Answered' } else { 'No visible answer' }
                    $chat = [pscustomobject]@{ model = $chosen.id; result = $result; milliseconds = $timer.ElapsedMilliseconds }
                } catch {
                    $chat = [pscustomobject]@{ model = $chosen.id; result = (Get-RequestError $_); milliseconds = $timer.ElapsedMilliseconds }
                }
            }
        }
        [pscustomobject]@{ baseUrl = $baseUrl; modelList = 'OK'; modelCount = $models.Count; models = $models; chat = $chat }
    } catch {
        [pscustomobject]@{ baseUrl = $baseUrl; modelList = (Get-RequestError $_); modelCount = 0; models = @(); chat = $null }
    }
}

$report = Join-Path (Get-Location) 'football-studio-llm-inventory.json'
ConvertTo-Json -InputObject @($inventory) -Depth 7 | Set-Content -Path $report -Encoding UTF8
$inventory | Select-Object baseUrl,modelList,modelCount,@{n='chatResult';e={$_.chat.result}} | Format-Table -AutoSize
Write-Host "Report written to $report"
