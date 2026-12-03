#requires -Version 5.1
[CmdletBinding()]
param(
    [ValidateSet('2B','8B')][string]$Model = '2B',
    [string]$LlamaServerPath,
    [switch]$InstallLlamaCpp,
    [ValidatePattern('^12\.\d+$')][string]$CudaVersion = '12.4',
    [string]$HomeDirectory = (Join-Path $env:LOCALAPPDATA 'FootballStudio/Vision'),
    [ValidateRange(1024,262144)][int]$ContextSize = 4096,
    [switch]$LongContext,
    [ValidatePattern('^(auto|\d+)$')][string]$GpuLayers = 'auto',
    [ValidateSet('auto','f16','q8_0')][string]$KvCache = 'auto',
    [switch]$CpuProjector,
    [switch]$CpuKvCache,
    [ValidateRange(1024,65535)][int]$Port = 8081,
    [ValidateRange(10,900)][int]$StartupTimeoutSec = 180,
    [string]$ImagePath
)
$ErrorActionPreference = 'Stop'
if ($LongContext -and -not $PSBoundParameters.ContainsKey('ContextSize')) { $ContextSize = 32768 }
if ($KvCache -eq 'auto') { $KvCache = if ($ContextSize -ge 16384 -and -not $CpuKvCache) { 'q8_0' } else { 'f16' } }
if ($CpuKvCache -and $KvCache -eq 'q8_0') { throw 'Use -KvCache f16 with -CpuKvCache.' }

$root = [IO.Path]::GetFullPath($HomeDirectory)
$baseUri = "http://127.0.0.1:$Port"
$modelAlias = "football-vision-$($Model.ToLowerInvariant())"
$imageFile = $null
if ($ImagePath) {
    $imageFile = Get-Item -LiteralPath $ImagePath
    $mime = @{'.jpg'='image/jpeg';'.jpeg'='image/jpeg';'.png'='image/png'}[$imageFile.Extension.ToLowerInvariant()]
    if ($imageFile.PSIsContainer -or -not $mime -or $imageFile.Length -gt 8MB) {
        throw 'Use a JPEG or PNG of at most 8 MB.'
    }
}

function Confirm-Artifact([string]$PathValue,[long]$Length,[string]$Sha256) {
    (Test-Path -LiteralPath $PathValue -PathType Leaf) -and
        (Get-Item -LiteralPath $PathValue).Length -eq $Length -and
        (Get-FileHash -LiteralPath $PathValue -Algorithm SHA256).Hash -eq $Sha256
}

function Save-Artifact([string]$Url,[string]$Destination,[long]$Length,[string]$Sha256) {
    if (Confirm-Artifact $Destination $Length $Sha256) { return }
    if (Test-Path -LiteralPath $Destination) { throw "File has the wrong size or checksum. Move it before retrying: $Destination" }
    $partial = "$Destination.part"
    if (-not (Confirm-Artifact $partial $Length $Sha256)) {
        if ((Test-Path -LiteralPath $partial) -and (Get-Item -LiteralPath $partial).Length -ge $Length) {
            throw "Completed partial file failed validation. Move it before retrying: $partial"
        }
        $curl = Get-Command curl.exe -CommandType Application
        Write-Host "Downloading $([IO.Path]::GetFileName($Destination)) ..."
        & $curl.Source --fail --location --proto '=https' --proto-redir '=https' --retry 3 --connect-timeout 20 --continue-at - --output $partial --url $Url
        if ($LASTEXITCODE -ne 0) { throw "Download failed (curl $LASTEXITCODE). Retry to resume: $partial" }
        if (-not (Confirm-Artifact $partial $Length $Sha256)) { throw "Download size or SHA-256 did not match: $partial" }
    }
    Move-Item -LiteralPath $partial -Destination $Destination
}

function Get-CandidatePaths {
    if ($LlamaServerPath) {
        $item = Get-Item -LiteralPath $LlamaServerPath
        if ($item.PSIsContainer -or $item.Extension -ne '.exe') { throw 'Supply the full path to llama-server.exe.' }
        $item.FullName
        return
    }
    if ($env:LLAMA_SERVER_EXE) { $env:LLAMA_SERVER_EXE }
    $command = Get-Command llama-server.exe -CommandType Application -ErrorAction SilentlyContinue
    if ($command) { $command.Source }
    if (Get-Command Get-CimInstance -ErrorAction SilentlyContinue) {
        Get-CimInstance Win32_Process -Filter "Name='llama-server.exe'" -ErrorAction SilentlyContinue |
            Where-Object ExecutablePath | Select-Object -ExpandProperty ExecutablePath
    }
    $managed = Join-Path $root 'runtime'
    if (Test-Path -LiteralPath $managed) {
        Get-ChildItem -LiteralPath $managed -Recurse -Filter llama-server.exe -File |
            Sort-Object LastWriteTimeUtc -Descending | Select-Object -ExpandProperty FullName
    }
}

function Get-NativeOutput([string]$Exe,[string]$Flag) {
    $ErrorActionPreference = 'Continue'
    (& $Exe $Flag 2>&1 | Out-String)
}

function Test-CudaServer([string]$Exe) {
    if (-not (Test-Path -LiteralPath $Exe -PathType Leaf)) { return $false }
    $help = Get-NativeOutput $Exe '--help'
    foreach ($flag in @('--mmproj','--alias','--fit-target','--n-gpu-layers')) {
        if (-not $help.Contains($flag)) { return $false }
    }
    (Get-NativeOutput $Exe '--list-devices') -match '(?im)\bCUDA\d+\b'
}

function Install-CudaServer {
    $params = @{
        Uri='https://api.github.com/repos/ggml-org/llama.cpp/releases/latest'
        Headers=@{'User-Agent'='FootballStudio-Vision';Accept='application/vnd.github+json'}
        TimeoutSec=30
    }
    $release = Invoke-RestMethod @params
    if ($release.tag_name -notmatch '^b\d+$') { throw 'Unexpected llama.cpp release tag.' }
    $suffix = "-bin-win-cuda-$CudaVersion-x64.zip"
    $binary = $release.assets | Where-Object { $_.name -eq "llama-$($release.tag_name)$suffix" } | Select-Object -First 1
    $runtime = $release.assets | Where-Object { $_.name -eq "cudart-llama$suffix" } | Select-Object -First 1
    if (-not $binary -or -not $runtime) {
        $available = ($release.assets | Where-Object { $_.name -match '^llama-.*-bin-win-cuda-12\..*-x64\.zip$' } |
            Select-Object -ExpandProperty name) -join ', '
        throw "The release has no Windows CUDA $CudaVersion x64 pair. Available CUDA 12 packages: $available"
    }
    $installRoot = Join-Path $root 'runtime'
    $destination = Join-Path $installRoot "$($release.tag_name)-cuda-$CudaVersion"
    if (Test-Path -LiteralPath $destination) { throw "The managed runtime exists but was not usable: $destination" }
    $stage = Join-Path $installRoot ('.install-' + [guid]::NewGuid().ToString('N'))
    $extracted = Join-Path $stage 'files'
    New-Item -ItemType Directory -Force -Path $extracted | Out-Null
    try {
        foreach ($asset in @($binary,$runtime)) {
            if ($asset.browser_download_url -notlike "https://github.com/ggml-org/llama.cpp/releases/download/$($release.tag_name)/*" -or
                $asset.digest -notmatch '^sha256:([a-fA-F0-9]{64})$') { throw 'Expected an official release asset with a GitHub SHA-256 digest.' }
            $archive = Join-Path $stage $asset.name
            Save-Artifact $asset.browser_download_url $archive $asset.size $Matches[1]
            Expand-Archive -LiteralPath $archive -DestinationPath $extracted -Force
        }
        $server = Get-ChildItem -LiteralPath $extracted -Recurse -Filter llama-server.exe -File | Select-Object -First 1
        if (-not $server) { throw 'The release did not contain llama-server.exe.' }
        Get-ChildItem -LiteralPath $extracted -Recurse -Include 'cublas*.dll','cudart*.dll' -File |
            Where-Object { $_.DirectoryName -ne $server.DirectoryName } |
            ForEach-Object { Copy-Item -LiteralPath $_.FullName -Destination $server.DirectoryName -Force }
        if (-not (Test-CudaServer $server.FullName)) { throw 'CUDA was not detected. Check the NVIDIA driver and CUDA release build.' }
        $relative = $server.FullName.Substring($extracted.Length + 1)
        Move-Item -LiteralPath $extracted -Destination $destination
        Join-Path $destination $relative
    } finally { Remove-Item -LiteralPath $stage -Recurse -Force }
}

function Test-Occupied {
    $client = New-Object System.Net.Sockets.TcpClient
    try { $client.ConnectAsync('127.0.0.1',$Port).Wait(800) -and $client.Connected }
    catch { $false }
    finally { $client.Dispose() }
}

function Confirm-Model {
    $loaded = Invoke-RestMethod -Uri "$baseUri/v1/models" -TimeoutSec 8
    if ($modelAlias -notin @($loaded.data | Select-Object -ExpandProperty id)) {
        throw "Port $Port does not advertise $modelAlias. Select another port with -Port."
    }
}

if (Test-Occupied) {
    Confirm-Model
    Write-Host "Reusing $modelAlias at $baseUri with its existing context and GPU settings."
} else {
    $exe = Get-CandidatePaths | Select-Object -Unique | Where-Object { Test-CudaServer $_ } | Select-Object -First 1
    if (-not $exe -and $InstallLlamaCpp -and -not $LlamaServerPath) { $exe = Install-CudaServer }
    if (-not $exe) {
        throw 'No compatible CUDA llama-server.exe found. Use -LlamaServerPath with its full path or run with -InstallLlamaCpp.'
    }
    $exe = (Get-Item -LiteralPath $exe).FullName
    $variant = if ($Model -eq '2B') {
        @{ weights='Qwen3VL-2B-Instruct-Q4_K_M.gguf'; wSize=1107409952L; wHash='089d75c52f4b7ffc56ba998ffc50aae89fcafc755f9e7208aacca281dca6c2ae';
           projector='mmproj-Qwen3VL-2B-Instruct-F16.gguf'; pSize=819394848L; pHash='c3d5afbef5287953acd57b4043d2269456e5761a4eaccb3b71b062996970aea5'; rev='52d6c8f' }
    } else {
        @{ weights='Qwen3VL-8B-Instruct-Q4_K_M.gguf'; wSize=5027784800L; wHash='67d1659bfe71b89d50b45a4ad1a9e5b997e5bb16ce5da66a6a6167abd569e9e2';
           projector='mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf'; pSize=752289728L; pHash='c6ba85508d82f42590e6eb77d5340369ab6fecf107a7561d809523d8aa5f3bfd'; rev='f982a07' }
    }
    $modelDir = Join-Path $root 'models'
    $logDir = Join-Path $root 'logs'
    New-Item -ItemType Directory -Force -Path $modelDir,$logDir | Out-Null
    $hf = "https://huggingface.co/Qwen/Qwen3-VL-$Model-Instruct-GGUF/resolve/$($variant.rev)"
    $weights = Join-Path $modelDir $variant.weights
    $projector = Join-Path $modelDir $variant.projector
    Save-Artifact "$hf/$($variant.weights)" $weights $variant.wSize $variant.wHash
    Save-Artifact "$hf/$($variant.projector)" $projector $variant.pSize $variant.pHash
    $token = (Get-Date -Format 'yyyyMMdd-HHmmssfff') + "-$Port"
    $stdout = Join-Path $logDir "$token.stdout.log"
    $stderr = Join-Path $logDir "$token.stderr.log"
    $arguments = @('-m',('"' + $weights + '"'),'--mmproj',('"' + $projector + '"'),
        '--alias',$modelAlias,'--host','127.0.0.1','--port',"$Port",
        '--ctx-size',"$ContextSize",'--parallel','1','--n-gpu-layers',$GpuLayers,
        '--fit','on','--fit-target','1024','--cache-type-k',$KvCache,'--cache-type-v',$KvCache)
    if ($KvCache -eq 'q8_0') { $arguments += @('--flash-attn','on') }
    if ($CpuProjector) { $arguments += '--no-mmproj-offload' }
    if ($CpuKvCache) { $arguments += '--no-kv-offload' }
    if (Test-Occupied) { throw "Port $Port became occupied. Choose another port." }
    $run = @{
        FilePath=$exe;WorkingDirectory=(Split-Path -Parent $exe);ArgumentList=$arguments
        RedirectStandardOutput=$stdout;RedirectStandardError=$stderr;PassThru=$true
    }
    $process = Start-Process @run
    try {
        $end = (Get-Date).AddSeconds($StartupTimeoutSec)
        do {
            $process.Refresh()
            if ($process.HasExited) { throw "llama-server exited with code $($process.ExitCode). See $stderr" }
            $healthy = $false
            try { $healthy = (Invoke-RestMethod -Uri "$baseUri/health" -TimeoutSec 2).status -eq 'ok' } catch {}
            if (-not $healthy) { Start-Sleep -Seconds 1 }
        } until ($healthy -or (Get-Date) -ge $end)
        if (-not $healthy) { throw "llama-server did not become ready in time. See $stderr" }
        Confirm-Model
    } catch {
        if (-not $process.HasExited) { Stop-Process -Id $process.Id -ErrorAction SilentlyContinue }
        throw
    }
    Write-Host "PID $($process.Id). Requested context $ContextSize tokens, KV cache $KvCache."
    Write-Host "Logs: $stdout and $stderr"
}

Write-Host "Base URL: $baseUri/v1"
Write-Host "Model ID: $modelAlias"
if ($imageFile) {
    $encoded = [Convert]::ToBase64String([IO.File]::ReadAllBytes($imageFile.FullName))
    $request = @{
        model=$modelAlias;stream=$false;max_tokens=96;temperature=0
        messages=@(@{role='user';content=@(
            @{type='text';text='Describe one visible feature of this image in one sentence.'},
            @{type='image_url';image_url=@{url="data:$mime;base64,$encoded"}}
        )})
    } | ConvertTo-Json -Depth 9 -Compress
    $parameters = @{
        Uri="$baseUri/v1/chat/completions";Method='Post';ContentType='application/json';Body=$request;TimeoutSec=120
    }
    $answer = Invoke-RestMethod @parameters
    $reply = ($answer.choices | Select-Object -First 1).message.content
    if (-not $reply) { throw 'The vision endpoint did not return visible text for the image.' }
    Write-Host "Image response: $reply"
}
