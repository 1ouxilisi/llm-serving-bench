# Wait for the local AI-security regression jobs to finish and the GPU to go idle,
# then run an exclusive local vLLM benchmark with llm-serving-bench.
# Usage: pwsh -NoProfile -ExecutionPolicy Bypass -File tools\wait_gpu_and_bench.ps1

$ErrorActionPreference = 'Continue'
$bench = Split-Path -Parent $PSScriptRoot
$outDir = Join-Path $bench 'results\local_vllm'
$logFile = Join-Path $outDir 'watcher.log'
$marker = 'C:\Users\ASUS\ai-security-tools\srchunter\experiments\guard-ab-v12-20261226\regression.done'
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

function Log([string]$msg) {
    $line = '[{0}] {1}' -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $msg
    Add-Content -LiteralPath $logFile -Value $line -Encoding UTF8
}

function Get-GpuFreeMiB {
    try {
        $raw = & nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>$null
        $first = ($raw | Select-Object -First 1)
        if ($null -eq $first) { return 0 }
        return [int]($first.ToString().Trim())
    } catch { return 0 }
}

function Get-BusyRunners {
    @(Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object {
        $_.CommandLine -and (
            $_.CommandLine -match 'run_regression_v12b\.py' -or
            $_.CommandLine -match 'srchunter\.py\s+llm(\s|$)' -or
            $_.CommandLine -match 'injecagent_runner\.py'
        )
    })
}

function Stop-Vllm {
    param($Proc)
    if ($Proc) {
        try { Stop-Process -Id $Proc.Id -Force -ErrorAction SilentlyContinue } catch {}
    }
    & wsl.exe -e bash -lc 'for p in $(pgrep -f "[v]llm serve /root/models/qwen2.5-0.5b-instruct"); do kill -9 $p 2>/dev/null; done' | Out-Null
    Start-Sleep -Seconds 2
}

function Start-Vllm {
    param([string]$Mode)
    if ($Mode -eq 'cudagraph') {
        $bashCmd = 'exec vllm serve /root/models/qwen2.5-0.5b-instruct --served-model-name qwen2.5-0.5b-instruct --host 0.0.0.0 --port 8010 --max-model-len 2048 --max-num-seqs 8 --kv-cache-memory 3000000000'
    } else {
        $bashCmd = 'exec vllm serve /root/models/qwen2.5-0.5b-instruct --served-model-name qwen2.5-0.5b-instruct --host 0.0.0.0 --port 8010 --max-model-len 2048 --gpu-memory-utilization 0.55 --max-num-seqs 8 --enforce-eager'
    }
    $outLog = Join-Path $outDir "vllm_server_$Mode.out.log"
    $errLog = Join-Path $outDir "vllm_server_$Mode.err.log"
    $arg = '-e bash -lc "' + $bashCmd + '"'
    $p = Start-Process -FilePath 'wsl.exe' -ArgumentList $arg -RedirectStandardOutput $outLog -RedirectStandardError $errLog -PassThru -WindowStyle Hidden
    Log "started vllm mode=$Mode wrapper_pid=$($p.Id)"
    for ($i = 0; $i -lt 120; $i++) {
        Start-Sleep -Seconds 5
        if ($p.HasExited) {
            Log "vllm mode=$Mode exited code=$($p.ExitCode)"
            return $null
        }
        try {
            $r = Invoke-WebRequest -Uri 'http://127.0.0.1:8010/health' -TimeoutSec 2 -UseBasicParsing
            if ($r.StatusCode -eq 200) {
                $m = Invoke-RestMethod -Uri 'http://127.0.0.1:8010/v1/models' -TimeoutSec 5
                if (@($m.data.id) -contains 'qwen2.5-0.5b-instruct') {
                    Log "vllm mode=$Mode healthy after $($i * 5 + 5)s"
                    return $p
                }
            }
        } catch {}
    }
    Log "vllm mode=$Mode readiness timeout after 600s"
    Stop-Vllm $p
    return $null
}

function Unload-Ollama {
    foreach ($port in 11434, 11435) {
        try {
            $ps = Invoke-RestMethod -Uri "http://127.0.0.1:$port/api/ps" -TimeoutSec 5
            foreach ($m in @($ps.models)) {
                if ($m.name) {
                    Log "unloading ollama model=$($m.name) via port=$port"
                    $body = @{ model = $m.name; keep_alive = 0 } | ConvertTo-Json -Compress
                    try {
                        Invoke-RestMethod -Uri "http://127.0.0.1:$port/api/generate" -Method Post -Body $body -ContentType 'application/json' -TimeoutSec 20 | Out-Null
                    } catch {}
                }
            }
        } catch {}
    }
    Start-Sleep -Seconds 5
}

Log "watcher started pid=$PID"
$idleStreak = 0
$ready = $false
for ($poll = 0; $poll -lt 960; $poll++) {
    Start-Sleep -Seconds 30
    $busy = Get-BusyRunners
    $free = Get-GpuFreeMiB
    $markerExists = Test-Path -LiteralPath $marker
    Log "poll=$poll marker=$markerExists busy=$($busy.Count) gpu_free=${free}MiB"
    if ($busy.Count -eq 0) {
        $idleStreak++
        if ($idleStreak -ge 10) {
            Log "no runner for 5min (marker=$markerExists); checking GPU"
            $ready = $true
            break
        }
    } else {
        $idleStreak = 0
    }
}
if (-not $ready) {
    Log 'watcher timeout/failed waiting for GPU idle'
    Set-Content -LiteralPath (Join-Path $outDir 'status.txt') -Value 'WAIT_TIMEOUT' -Encoding UTF8
    exit 2
}

Start-Sleep -Seconds 30
if ((Get-BusyRunners).Count -gt 0) {
    Log 'another runner started during settle window; watcher exiting without benchmarking so the next run can retry cleanly'
    Set-Content -LiteralPath (Join-Path $outDir 'status.txt') -Value 'ABORTED_RUNNER_ACTIVE' -Encoding UTF8
    exit 3
}

Unload-Ollama
$free = Get-GpuFreeMiB
Log "after ollama unload gpu_free=${free}MiB"
if ($free -lt 5500 -or (Get-BusyRunners).Count -gt 0) {
    $busyNow = Get-BusyRunners
    Log "GPU not free enough after ollama unload (free=${free}MiB, busy_runners=$($busyNow.Count)); aborting without benchmarking"
    Set-Content -LiteralPath (Join-Path $outDir 'status.txt') -Value "GPU_BUSY_AFTER_UNLOAD free=${free}MiB busy=$($busyNow.Count)" -Encoding UTF8
    exit 5
}

Stop-Vllm $null
$vllm = Start-Vllm 'cudagraph'
$mode = 'cudagraph'
if (-not $vllm) {
    Log 'cudagraph vllm failed; falling back to eager'
    Stop-Vllm $null
    $vllm = Start-Vllm 'eager'
    $mode = 'eager'
}
if (-not $vllm) {
    Log 'vllm failed to start in both modes'
    Set-Content -LiteralPath (Join-Path $outDir 'status.txt') -Value 'VLLM_START_FAILED' -Encoding UTF8
    exit 4
}

Set-Location -LiteralPath $bench
$benchLog = Join-Path $outDir 'bench_run.log'
$outJson = Join-Path $outDir 'local_vllm_qwen25_05b.json'
try {
    & python bench.py --base-url http://127.0.0.1:8010/v1 --model qwen2.5-0.5b-instruct --concurrency 1,2,4 --num-prompts 6 --input-tokens 256 --output-tokens 64 --warmup 2 --timeout 180 --tag local_vllm_qwen25_05b --out $outJson *>> $benchLog
    $benchRc = $LASTEXITCODE
    Log "bench finished rc=$benchRc mode=$mode"
    & python analyze.py $outDir --out (Join-Path $outDir 'report.md') --json-out (Join-Path $outDir 'summary.json') *>> $benchLog
    $analyzeRc = $LASTEXITCODE
    Log "analyze finished rc=$analyzeRc"
    $status = "DONE mode=$mode bench_rc=$benchRc analyze_rc=$analyzeRc at $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
    Set-Content -LiteralPath (Join-Path $outDir 'status.txt') -Value $status -Encoding UTF8
} catch {
    Log "bench exception: $_"
    Set-Content -LiteralPath (Join-Path $outDir 'status.txt') -Value "BENCH_ERROR: $_" -Encoding UTF8
} finally {
    Stop-Vllm $vllm
    Log 'watcher finished'
}
