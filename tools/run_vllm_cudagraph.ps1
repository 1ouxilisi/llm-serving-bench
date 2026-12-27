# One-shot clean vLLM benchmark in default CUDA Graph mode (no --enforce-eager).
# Aborts our own vLLM immediately if the other local AI-security runner resumes.
param()

$ErrorActionPreference = 'Continue'
$bench = Split-Path -Parent $PSScriptRoot
$outDir = Join-Path $bench 'results\local_vllm_clean_cudagraph'
$logFile = Join-Path $outDir 'cudagraph_bench.log'
New-Item -ItemType Directory -Force -Path $outDir | Out-Null
$statusFile = Join-Path $outDir 'status.txt'

function Log([string]$msg) {
    Add-Content -LiteralPath $logFile -Value ('[{0}] {1}' -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $msg) -Encoding UTF8
}
function Set-Status([string]$s) { Set-Content -LiteralPath $statusFile -Value $s -Encoding UTF8 }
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
    if ($Proc) { try { Stop-Process -Id $Proc.Id -Force -ErrorAction SilentlyContinue } catch {} }
    & wsl.exe -e bash -lc 'for p in $(pgrep -f "[v]llm serve /root/models/qwen2.5-0.5b-instruct"); do kill -9 $p 2>/dev/null; done' | Out-Null
    Start-Sleep -Seconds 2
}

Set-Status 'STARTING'
if ((Get-BusyRunners).Count -gt 0) { Set-Status 'ABORTED_RUNNER_ACTIVE_BEFORE_START'; Log 'runner active before start'; exit 3 }

Stop-Vllm $null
$bashCmd = 'exec vllm serve /root/models/qwen2.5-0.5b-instruct --served-model-name qwen2.5-0.5b-instruct --host 0.0.0.0 --port 8010 --max-model-len 2048 --gpu-memory-utilization 0.55 --max-num-seqs 8'
$arg = '-e bash -lc "' + $bashCmd + '"'
$p = Start-Process -FilePath 'wsl.exe' -ArgumentList $arg -RedirectStandardOutput (Join-Path $outDir 'vllm_cudagraph.out.log') -RedirectStandardError (Join-Path $outDir 'vllm_cudagraph.err.log') -PassThru -WindowStyle Hidden
Log "started vllm cudagraph wrapper_pid=$($p.Id)"

$healthy = $false
for ($i = 0; $i -lt 48; $i++) {
    Start-Sleep -Seconds 5
    if ($p.HasExited) { Log "vllm exited code=$($p.ExitCode)"; break }
    if ((Get-BusyRunners).Count -gt 0) {
        Log 'runner appeared during cudagraph startup; aborting our vllm'
        Stop-Vllm $p
        Set-Status 'PREEMPTED_DURING_START'
        exit 3
    }
    try {
        $r = Invoke-WebRequest -Uri 'http://127.0.0.1:8010/health' -TimeoutSec 2 -UseBasicParsing
        if ($r.StatusCode -eq 200) {
            $m = Invoke-RestMethod -Uri 'http://127.0.0.1:8010/v1/models' -TimeoutSec 5
            if (@($m.data.id) -contains 'qwen2.5-0.5b-instruct') { $healthy = $true; Log "healthy after $($i * 5 + 5)s"; break }
        }
    } catch {}
}
if (-not $healthy) {
    Stop-Vllm $p
    Set-Status 'VLLM_START_FAILED'
    Log 'vllm cudagraph start failed'
    exit 4
}

if ((Get-BusyRunners).Count -gt 0) {
    Log 'runner active before bench; aborting'
    Stop-Vllm $p
    Set-Status 'PREEMPTED_BEFORE_BENCH'
    exit 3
}

$benchLog = Join-Path $outDir 'bench_run.log'
$outJson = Join-Path $outDir 'local_vllm_cudagraph_qwen25_05b.json'
$benchStart = Get-Date
Set-Status 'BENCH_RUNNING'
Set-Location -LiteralPath $bench
& python bench.py --base-url http://127.0.0.1:8010/v1 --model qwen2.5-0.5b-instruct --concurrency 1,2,4 --num-prompts 6 --input-tokens 256 --output-tokens 64 --warmup 2 --timeout 60 --tag local_vllm_cudagraph_qwen25_05b --out $outJson *>> $benchLog
$benchRc = $LASTEXITCODE
$benchEnd = Get-Date
$dur = [math]::Round(($benchEnd - $benchStart).TotalSeconds, 1)
Log "bench rc=$benchRc dur=${dur}s"

$contended = $false
$busyAfter = Get-BusyRunners
foreach ($b in $busyAfter) {
    $ct = $b.CreationDate
    if ($ct -and $ct -gt $benchStart.AddSeconds(-2) -and $ct -lt $benchEnd) { $contended = $true; Log "runner PID $($b.ProcessId) started during bench" }
}
if ($contended) {
    if (Test-Path -LiteralPath $outJson) { Move-Item -LiteralPath $outJson -Destination (Join-Path $outDir 'local_vllm_cudagraph_qwen25_05b_contended.json') -Force }
    Stop-Vllm $p
    Set-Status 'CONTENDED_DURING_BENCH_DISCARDED'
    exit 5
}

& python analyze.py $outDir --out (Join-Path $outDir 'report.md') --json-out (Join-Path $outDir 'summary.json') *>> $benchLog
$analyzeRc = $LASTEXITCODE
Log "analyze rc=$analyzeRc"
$clean = 'CLEAN'
if ($busyAfter.Count -gt 0) { $clean = 'CLEAN_AT_BENCH_END_BUSY_AFTER' }
Set-Status ("DONE_{0} bench_rc={1} analyze_rc={2} dur={3}s at {4}" -f $clean, $benchRc, $analyzeRc, $dur, (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'))
Stop-Vllm $p
Log 'cudagraph_bench finished'
