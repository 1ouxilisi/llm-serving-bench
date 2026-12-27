# Local single-GPU (RTX 5060 8GB) vLLM benchmark matrix.
# Runs TP=1 with prefix caching on/off in default CUDA Graph mode via WSL.
# Safety: waits for a quiet GPU window, never kills other local security runners,
# and stops only its own vLLM process if another runner resumes.
param(
    [ValidateSet('on', 'off', 'both')][string]$Cache = 'both',
    [int]$QuietSeconds = 15,
    [int]$MaxMinutes = 30,
    [int]$Attempts = 3,
    [int]$MinFreeMiB = 5200,
    [int]$MaxNumSeqs = 8,
    [int]$MaxBatchTokens = 0,
    [string]$Concurrency = '1,2,4',
    [int]$NumPrompts = 6,
    [ValidateSet('shared', 'varied')][string]$PromptMode = 'shared',
    [double]$SloTtftMs = 0,
    [double]$SloTpotMs = 0,
    [switch]$UnloadOllama,
    [switch]$IncludeOllama,
    [string]$ResultsSubdir = 'local_tp1_cache_instruct'
)

$ErrorActionPreference = 'Continue'
$bench = Split-Path -Parent $PSScriptRoot
$outDir = Join-Path $bench ("results\" + $ResultsSubdir)
New-Item -ItemType Directory -Force -Path $outDir | Out-Null
$logFile = Join-Path $outDir 'local_matrix.log'
$statusFile = Join-Path $outDir 'status.txt'
$deadline = (Get-Date).AddMinutes($MaxMinutes)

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
            $_.CommandLine -match 'run_[a-z0-9_]+\.py' -or
            $_.CommandLine -match 'srchunter\.py\s+llm(\s|$)' -or
            $_.CommandLine -match 'injecagent_runner\.py' -or
            $_.CommandLine -match 'eval_suite\.py' -or
            ($_.Name -match '^python' -and $_.CommandLine -match '\.sessions\\' -and $_.CommandLine -notmatch '38413267141069093' -and $_.CommandLine -match '\.py\b')
        )
    })
}

function Unload-OllamaModels {
    # Only called after the runner list is empty; models reload on next use.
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

function Stop-Vllm {
    param($Proc)
    if ($Proc) {
        try { Stop-Process -Id $Proc.Id -Force -ErrorAction SilentlyContinue } catch {}
    }
    & wsl.exe -e bash -lc 'for p in $(pgrep -f "[v]llm serve /root/models/qwen2.5-0.5b-instruct"); do kill -9 $p 2>/dev/null; done' | Out-Null
    Start-Sleep -Seconds 2
}

function Wait-Quiet {
    param([int]$NeedSeconds)
    $quietSince = $null
    $lastUnload = (Get-Date).AddMinutes(-5)
    while ((Get-Date) -lt $deadline) {
        $busy = Get-BusyRunners
        if ($busy.Count -gt 0) {
            if ($quietSince) { Log "quiet broken by busy=$($busy.Count) pid=$($busy[0].ProcessId)" }
            $quietSince = $null
            Start-Sleep -Seconds 3
            continue
        }
        $free = Get-GpuFreeMiB
        if ($free -lt $MinFreeMiB) {
            if ($UnloadOllama -and ((Get-Date) - $lastUnload).TotalSeconds -gt 60) {
                Log "no runners but GPU free=${free}MiB < ${MinFreeMiB}MiB; unloading Ollama"
                Unload-OllamaModels
                $lastUnload = Get-Date
            }
            $quietSince = $null
            Start-Sleep -Seconds 3
            continue
        }
        if (-not $quietSince) {
            $quietSince = Get-Date
            Log "quiet window begins (free=${free}MiB)"
        } elseif (((Get-Date) - $quietSince).TotalSeconds -ge $NeedSeconds) {
            Log "quiet confirmed for ${NeedSeconds}s (free=${free}MiB)"
            return $true
        }
        Start-Sleep -Seconds 3
    }
    return $false
}

function Start-Vllm {
    param([string]$Mode)
    $cacheFlag = ''
    if ($Mode -eq 'off') { $cacheFlag = ' --disable-prefix-caching' }
    $batchArgs = ''
    if ($MaxBatchTokens -gt 0) { $batchArgs = ' --max-num-batched-tokens ' + $MaxBatchTokens }
    $bashCmd = 'exec vllm serve /root/models/qwen2.5-0.5b-instruct --served-model-name qwen2.5-0.5b-instruct --host 0.0.0.0 --port 8010 --max-model-len 2048 --gpu-memory-utilization 0.55 --max-num-seqs ' + $MaxNumSeqs + $batchArgs + $cacheFlag
    $outLog = Join-Path $outDir ("vllm_cache_{0}.out.log" -f $Mode)
    $errLog = Join-Path $outDir ("vllm_cache_{0}.err.log" -f $Mode)
    $arg = '-e bash -lc "' + $bashCmd + '"'
    $p = Start-Process -FilePath 'wsl.exe' -ArgumentList $arg -RedirectStandardOutput $outLog -RedirectStandardError $errLog -PassThru -WindowStyle Hidden
    Log ("[{0}] started vllm wrapper_pid={1} cache={0}" -f $Mode, $p.Id)

    for ($i = 0; $i -lt 96; $i++) {
        Start-Sleep -Seconds 5
        if ($p.HasExited) {
            Log ("[{0}] vllm exited code={1}" -f $Mode, $p.ExitCode)
            return @{ Proc = $null; Status = 'START_FAILED' }
        }
        $ollamaResident = @()
        foreach ($port in 11434, 11435) {
            try {
                $ops = Invoke-RestMethod -Uri "http://127.0.0.1:$port/api/ps" -TimeoutSec 3
                foreach ($om in @($ops.models)) {
                    if ($om.name -and $om.size_vram -gt 0) { $ollamaResident += "$port`:$($om.name)" }
                }
            } catch {}
        }
        if ($ollamaResident.Count -gt 0) {
            Log ("[{0}] ollama model reloaded during startup ({1}); aborting our vllm" -f $Mode, ($ollamaResident -join ', '))
            Stop-Vllm $p
            return @{ Proc = $null; Status = 'PREEMPTED_BY_OLLAMA_DURING_START' }
        }
        if ((Get-BusyRunners).Count -gt 0) {
            Log ("[{0}] runner appeared during startup; aborting our vllm" -f $Mode)
            Stop-Vllm $p
            return @{ Proc = $null; Status = 'PREEMPTED_DURING_START' }
        }
        try {
            $r = Invoke-WebRequest -Uri 'http://127.0.0.1:8010/health' -TimeoutSec 2 -UseBasicParsing
            if ($r.StatusCode -eq 200) {
                $m = Invoke-RestMethod -Uri 'http://127.0.0.1:8010/v1/models' -TimeoutSec 5
                if (@($m.data.id) -contains 'qwen2.5-0.5b-instruct') {
                    Log ("[{0}] healthy after {1}s" -f $Mode, ($i * 5 + 5))
                    return @{ Proc = $p; Status = 'OK' }
                }
            }
        } catch {}
    }
    Log ("[{0}] vllm readiness timeout" -f $Mode)
    Stop-Vllm $p
    return @{ Proc = $null; Status = 'START_TIMEOUT' }
}

function Run-Mode {
    param([string]$Mode)
    if ((Get-BusyRunners).Count -gt 0) {
        Log ("[{0}] runner active before start; skip" -f $Mode)
        return 'PREEMPTED_BEFORE_START'
    }
    Stop-Vllm $null
    $started = Start-Vllm $Mode
    if ($started.Status -ne 'OK') { return $started.Status }
    $p = $started.Proc

    if ((Get-BusyRunners).Count -gt 0) {
        Log ("[{0}] runner active before bench; aborting" -f $Mode)
        Stop-Vllm $p
        return 'PREEMPTED_BEFORE_BENCH'
    }

    $tag = "tp1_cache_$Mode"
    $outJson = Join-Path $outDir ("tp1_cache_{0}.json" -f $Mode)
    if (Test-Path -LiteralPath $outJson) { Remove-Item -LiteralPath $outJson -Force }
    $benchLog = Join-Path $outDir ("bench_cache_{0}.log" -f $Mode)
    $benchStart = Get-Date
    Set-Status ("BENCH_RUNNING cache={0}" -f $Mode)
    Set-Location -LiteralPath $bench
    & python bench.py --base-url http://127.0.0.1:8010/v1 --model qwen2.5-0.5b-instruct --concurrency $Concurrency --num-prompts $NumPrompts --input-tokens 256 --output-tokens 64 --warmup 2 --timeout 60 --prompt-mode $PromptMode --prompt-style instruct --slo-ttft-ms $SloTtftMs --slo-tpot-ms $SloTpotMs --tag $tag --out $outJson *>> $benchLog
    $benchRc = $LASTEXITCODE
    $benchEnd = Get-Date
    $dur = [math]::Round(($benchEnd - $benchStart).TotalSeconds, 1)
    Log ("[{0}] bench rc={1} dur={2}s" -f $Mode, $benchRc, $dur)

    $contended = $false
    $busyAfter = Get-BusyRunners
    foreach ($b in $busyAfter) {
        $ct = $b.CreationDate
        if ($ct -and $ct -gt $benchStart.AddSeconds(-2) -and $ct -lt $benchEnd) {
            $contended = $true
            Log ("[{0}] runner PID {1} started during bench" -f $Mode, $b.ProcessId)
        }
    }
    if ($contended) {
        $discardDir = Join-Path $outDir 'discarded'
        New-Item -ItemType Directory -Force -Path $discardDir | Out-Null
        if (Test-Path -LiteralPath $outJson) {
            Move-Item -LiteralPath $outJson -Destination (Join-Path $discardDir ("tp1_cache_{0}_contended_{1}.json" -f $Mode, (Get-Date -Format 'HHmmss'))) -Force
        }
        Stop-Vllm $p
        return 'CONTENDED_DURING_BENCH_DISCARDED'
    }

    Stop-Vllm $p
    if ($benchRc -ne 0) { return 'BENCH_FAILED' }
    return 'DONE'
}

function Run-OllamaRef {
    if ((Get-BusyRunners).Count -gt 0) { return 'PREEMPTED_BEFORE_OLLAMA' }
    if ($PromptMode -eq 'varied') {
        $tag = 'local_ollama_varied_qwen25_05b'
        $benchLog = Join-Path $outDir 'bench_ollama_varied.log'
    } else {
        $tag = 'local_ollama_instruct_qwen25_05b'
        $benchLog = Join-Path $outDir 'bench_ollama_instruct.log'
    }
    $outJson = Join-Path $outDir ($tag + '.json')
    if (Test-Path -LiteralPath $outJson) { Remove-Item -LiteralPath $outJson -Force }
    $benchStart = Get-Date
    Set-Status ("BENCH_RUNNING ollama={0}" -f $PromptMode)
    Set-Location -LiteralPath $bench
    & python bench.py --base-url http://127.0.0.1:11435/v1 --model qwen2.5:0.5b --concurrency $Concurrency --num-prompts $NumPrompts --input-tokens 256 --output-tokens 64 --warmup 2 --timeout 180 --prompt-mode $PromptMode --prompt-style instruct --slo-ttft-ms $SloTtftMs --slo-tpot-ms $SloTpotMs --tag $tag --out $outJson *>> $benchLog
    $benchRc = $LASTEXITCODE
    $benchEnd = Get-Date
    $dur = [math]::Round(($benchEnd - $benchStart).TotalSeconds, 1)
    Log ("[ollama] bench rc={0} dur={1}s" -f $benchRc, $dur)
    $contended = $false
    foreach ($b in (Get-BusyRunners)) {
        $ct = $b.CreationDate
        if ($ct -and $ct -gt $benchStart.AddSeconds(-2) -and $ct -lt $benchEnd) { $contended = $true }
    }
    if ($contended) {
        $discardDir = Join-Path $outDir 'discarded'
        New-Item -ItemType Directory -Force -Path $discardDir | Out-Null
        if (Test-Path -LiteralPath $outJson) { Move-Item -LiteralPath $outJson -Destination (Join-Path $discardDir ("{0}_contended.json" -f $tag)) -Force }
        return 'CONTENDED_DURING_OLLAMA_DISCARDED'
    }
    if ($benchRc -ne 0) { return 'OLLAMA_BENCH_FAILED' }
    return 'DONE'
}

Set-Status 'STARTING'
Log ("run_local_matrix start cache={0} prompt_mode={1} max_minutes={2} attempts={3} min_free={4}MiB unload_ollama={5} include_ollama={6} slo_ttft_ms={7} slo_tpot_ms={8}" -f $Cache, $PromptMode, $MaxMinutes, $Attempts, $MinFreeMiB, $UnloadOllama, $IncludeOllama, $SloTtftMs, $SloTpotMs)

$modes = @('on', 'off')
if ($Cache -ne 'both') { $modes = @($Cache) }
$results = @{}

foreach ($mode in $modes) {
    $done = $false
    for ($attempt = 1; $attempt -le $Attempts -and -not $done; $attempt++) {
        Log ("[{0}] attempt {1}/{2}: waiting for quiet window" -f $mode, $attempt, $Attempts)
        if (-not (Wait-Quiet $QuietSeconds)) {
            $results[$mode] = 'NO_QUIET_WINDOW'
            Log ("[{0}] no quiet window before deadline" -f $mode)
            break
        }
        $rc = Run-Mode $mode
        Log ("[{0}] attempt {1} result={2}" -f $mode, $attempt, $rc)
        if ($rc -eq 'DONE') {
            $done = $true
            $results[$mode] = 'DONE'
        } elseif ($rc -eq 'PREEMPTED_DURING_START' -or $rc -eq 'PREEMPTED_BY_OLLAMA_DURING_START' -or $rc -eq 'PREEMPTED_BEFORE_START' -or $rc -eq 'PREEMPTED_BEFORE_BENCH' -or $rc -eq 'CONTENDED_DURING_BENCH_DISCARDED') {
            $results[$mode] = $rc
            Start-Sleep -Seconds 5
        } else {
            $results[$mode] = $rc
            break
        }
    }
}

Stop-Vllm $null
if ($IncludeOllama) {
    $ollamaDone = $false
    for ($attempt = 1; $attempt -le $Attempts -and -not $ollamaDone; $attempt++) {
        if (-not (Wait-Quiet 10)) {
            $results['ollama'] = 'NO_QUIET_WINDOW'
            break
        }
        $rc = Run-OllamaRef
        Log ("[ollama] attempt {0} result={1}" -f $attempt, $rc)
        if ($rc -eq 'DONE') {
            $ollamaDone = $true
            $results['ollama'] = 'DONE'
        } elseif ($rc -match 'PREEMPTED|CONTENDED') {
            $results['ollama'] = $rc
            Start-Sleep -Seconds 3
        } else {
            $results['ollama'] = $rc
            break
        }
    }
    if ($ollamaDone -and (Get-BusyRunners).Count -eq 0) {
        Unload-OllamaModels
        Log '[ollama] benchmark model unloaded to leave GPU idle'
    }
}

$analyzeRc = -1
if (Get-ChildItem -LiteralPath $outDir -Filter '*.json' -File -ErrorAction SilentlyContinue | Where-Object { $_.Name -notmatch 'summary|contended' } | Select-Object -First 1) {
    & python analyze.py $outDir --out (Join-Path $outDir 'report.md') --json-out (Join-Path $outDir 'summary.json') *>> $logFile
    $analyzeRc = $LASTEXITCODE
    Log "analyze rc=$analyzeRc"
}

$summaryParts = @()
foreach ($m in $modes) { $summaryParts += ("{0}={1}" -f $m, $results[$m]) }
$allDone = $true
foreach ($m in $modes) { if ($results[$m] -ne 'DONE') { $allDone = $false } }
if ($IncludeOllama) {
    $summaryParts += ("ollama={0}" -f $results['ollama'])
    if ($results['ollama'] -ne 'DONE') { $allDone = $false }
}
$state = 'PARTIAL'
if ($allDone) { $state = 'DONE' }
$line = "{0} {1} analyze_rc={2} at {3}" -f $state, ($summaryParts -join ' '), $analyzeRc, (Get-Date -Format 'yyyy-MM-dd HH:mm:ss')
Set-Status $line
Log $line
