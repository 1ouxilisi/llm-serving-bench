# Gap hunter: wait for a short idle gap in the other local AI-security jobs,
# then start WSL vLLM (eager) and run a clean single-GPU benchmark.
# Read-only w.r.t. the other jobs: never kills them, only aborts our own vLLM if they resume.
param(
    [int]$QuietSeconds = 15,
    [int]$MaxMinutes = 25,
    [int]$MaxAttempts = 4
)

$ErrorActionPreference = 'Continue'
$bench = Split-Path -Parent $PSScriptRoot
$outDir = Join-Path $bench 'results\local_vllm_clean'
$logFile = Join-Path $outDir 'gap_bench.log'
$statusFile = Join-Path $outDir 'status.txt'
New-Item -ItemType Directory -Force -Path $outDir | Out-Null
Set-Content -LiteralPath (Join-Path $outDir 'gap_bench.pid') -Value $PID -Encoding UTF8

function Log([string]$msg) {
    $line = '[{0}] {1}' -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $msg
    Add-Content -LiteralPath $logFile -Value $line -Encoding UTF8
}

function Set-Status([string]$s) {
    Set-Content -LiteralPath $statusFile -Value $s -Encoding UTF8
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
            $_.CommandLine -match 'run_regression_v1[0-9][a-z]?\.py' -or
            $_.CommandLine -match 'run_ab_v1[0-9]\.py' -or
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

function Start-VllmEager {
    $bashCmd = 'exec vllm serve /root/models/qwen2.5-0.5b-instruct --served-model-name qwen2.5-0.5b-instruct --host 0.0.0.0 --port 8010 --max-model-len 2048 --gpu-memory-utilization 0.55 --max-num-seqs 8 --enforce-eager'
    $outLog = Join-Path $outDir 'vllm_server_clean.out.log'
    $errLog = Join-Path $outDir 'vllm_server_clean.err.log'
    $arg = '-e bash -lc "' + $bashCmd + '"'
    $p = Start-Process -FilePath 'wsl.exe' -ArgumentList $arg -RedirectStandardOutput $outLog -RedirectStandardError $errLog -PassThru -WindowStyle Hidden
    Log "started vllm eager wrapper_pid=$($p.Id)"
    for ($i = 0; $i -lt 48; $i++) {
        Start-Sleep -Seconds 5
        if ($p.HasExited) {
            Log "vllm exited code=$($p.ExitCode)"
            return @{ Proc = $null; Preempted = $false }
        }
        $busy = Get-BusyRunners
        if ($busy.Count -gt 0) {
            Log "runner appeared during vllm startup (count=$($busy.Count)); aborting our vllm"
            Stop-Vllm $p
            return @{ Proc = $null; Preempted = $true }
        }
        try {
            $r = Invoke-WebRequest -Uri 'http://127.0.0.1:8010/health' -TimeoutSec 2 -UseBasicParsing
            if ($r.StatusCode -eq 200) {
                $m = Invoke-RestMethod -Uri 'http://127.0.0.1:8010/v1/models' -TimeoutSec 5
                if (@($m.data.id) -contains 'qwen2.5-0.5b-instruct') {
                    Log "vllm healthy after $($i * 5 + 5)s"
                    return @{ Proc = $p; Preempted = $false }
                }
            }
        } catch {}
    }
    Log 'vllm readiness timeout after 240s'
    Stop-Vllm $p
    return @{ Proc = $null; Preempted = $false }
}

function Unload-Ollama {
    foreach ($port in 11434, 11435) {
        try {
            $ps = Invoke-RestMethod -Uri "http://127.0.0.1:$port/api/ps" -TimeoutSec 5
            foreach ($m in @($ps.models)) {
                if ($m.name) {
                    Log "unloading ollama model=$($m.name) via port=$port"
                    $body = @{ model = $m.name; keep_alive = 0 } | ConvertTo-Json -Compress
                    try { Invoke-RestMethod -Uri "http://127.0.0.1:$port/api/generate" -Method Post -Body $body -ContentType 'application/json' -TimeoutSec 20 | Out-Null } catch {}
                }
            }
        } catch {}
    }
    Start-Sleep -Seconds 4
}

function Wait-Quiet {
    param([int]$NeedSeconds)
    $quietSince = $null
    while ((Get-Date) -lt $script:deadline) {
        $busy = Get-BusyRunners
        if ($busy.Count -gt 0) {
            if ($quietSince) { Log "quiet broken by busy=$($busy.Count) pid=$($busy[0].ProcessId)" }
            $quietSince = $null
            Start-Sleep -Seconds 3
            continue
        }
        if (-not $quietSince) {
            $quietSince = Get-Date
            Log 'quiet window begins'
        }
        if (((Get-Date) - $quietSince).TotalSeconds -ge $NeedSeconds) { return $true }
        Start-Sleep -Seconds 3
    }
    return $false
}

Log "gap_bench started pid=$PID quiet=${QuietSeconds}s max=${MaxMinutes}min attempts=$MaxAttempts"
$script:deadline = (Get-Date).AddMinutes($MaxMinutes)
Set-Status 'HUNTING_QUIET_GAP'

for ($attempt = 1; $attempt -le $MaxAttempts; $attempt++) {
    if ((Get-Date) -ge $script:deadline) { break }
    Log "attempt $attempt waiting for quiet gap"
    if (-not (Wait-Quiet $QuietSeconds)) { break }

    Unload-Ollama
    if ((Get-BusyRunners).Count -gt 0) {
        Log 'runner started during ollama unload; back to hunting'
        continue
    }
    $free = Get-GpuFreeMiB
    Log "gpu_free=${free}MiB before start"
    if ($free -lt 5500) {
        Start-Sleep -Seconds 5
        continue
    }

    Stop-Vllm $null
    $res = Start-VllmEager
    if (-not $res.Proc) {
        if ($res.Preempted) { Log 'preempted during startup; back to hunting'; continue }
        Set-Status 'VLLM_START_FAILED'
        Log 'vllm start failed (not preempted)'
        exit 4
    }
    $vllm = $res.Proc

    $busy = Get-BusyRunners
    if ($busy.Count -gt 0) {
        Log 'runner active right before bench; aborting vllm'
        Stop-Vllm $vllm
        continue
    }

    $benchLog = Join-Path $outDir 'bench_run.log'
    $outJson = Join-Path $outDir 'local_vllm_qwen25_05b.json'
    $benchStart = Get-Date
    Set-Status 'BENCH_RUNNING'
    Set-Location -LiteralPath $bench
    & python bench.py --base-url http://127.0.0.1:8010/v1 --model qwen2.5-0.5b-instruct --concurrency 1,2,4 --num-prompts 6 --input-tokens 256 --output-tokens 64 --warmup 2 --timeout 60 --tag local_vllm_qwen25_05b --out $outJson *>> $benchLog
    $benchRc = $LASTEXITCODE
    $benchEnd = Get-Date
    $dur = [math]::Round(($benchEnd - $benchStart).TotalSeconds, 1)
    Log "bench rc=$benchRc dur=${dur}s"
    $contended = $false
    $busyAfter = Get-BusyRunners
    foreach ($p in $busyAfter) {
        $ct = $p.CreationDate
        if ($ct -and $ct -gt $benchStart.AddSeconds(-2) -and $ct -lt $benchEnd) {
            $contended = $true
            Log "runner PID $($p.ProcessId) started at $($ct.ToString('HH:mm:ss')) during bench $($benchStart.ToString('HH:mm:ss'))-$($benchEnd.ToString('HH:mm:ss'))"
        }
    }
    if ($contended) {
        Log 'discarding contended benchmark output; stopping vllm and retrying later'
        if (Test-Path -LiteralPath $outJson) { Move-Item -LiteralPath $outJson -Destination (Join-Path $outDir ("local_vllm_qwen25_05b_contended_{0}.json" -f (Get-Date -Format 'HHmmss'))) -Force }
        Stop-Vllm $vllm
        continue
    }

    & python analyze.py $outDir --out (Join-Path $outDir 'report.md') --json-out (Join-Path $outDir 'summary.json') *>> $benchLog
    $analyzeRc = $LASTEXITCODE
    Log "analyze rc=$analyzeRc"
    $clean = 'CLEAN'
    if ($busyAfter.Count -gt 0) { $clean = 'CLEAN_AT_BENCH_END_BUSY_AFTER' }
    Set-Status ("DONE_{0} bench_rc={1} analyze_rc={2} dur={3}s at {4}" -f $clean, $benchRc, $analyzeRc, $dur, (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'))
    Stop-Vllm $vllm
    Log 'gap_bench finished'
    exit 0
}

Set-Status 'NO_CLEAN_GAP_FOUND'
Log 'gap_bench ended without a clean window'
exit 2
