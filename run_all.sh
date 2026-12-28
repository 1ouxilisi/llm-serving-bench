#!/usr/bin/env bash
# run_all.sh -- run the TP x prefix-cache matrix, benchmark each point, and build a report.
#
# Modes:
#   MOCK=1 bash run_all.sh              CPU-only dry run against tools/mock_server.py (no GPU needed)
#   MODEL=Qwen/Qwen2.5-7B-Instruct bash run_all.sh   real vLLM run (Docker + NVIDIA container toolkit)
#
# Common env overrides:
#   TPS="1 2 4"  CONCURRENCY="1,4,16,64"  NUM_PROMPTS=32  INPUT_TOKENS=512  OUTPUT_TOKENS=256
#   HOST=127.0.0.1  PORT=8000  RESULTS_DIR=results/...  PROMPT_MODE=shared|varied
#   PROMPT_STYLE=words|instruct  (real vLLM defaults to instruct; mock defaults to words)
#   WARMUP=2  COOLDOWN=0  TAG_PREFIX=""  CONTINUE_ON_ERROR=0
#   SLO_TTFT_MS=0  SLO_TPOT_MS=0  SLO_ITL_P95_MS=0  (0 disables SLO/goodput columns)
#   SLO_MAX_TOOL_FAILED_CALLS=-1  SLO_MAX_TOOL_RETRIES=-1  (per-request tool budgets for SLO; -1 disables, 0 requires none)
#   SLO_TOOL_LIMITS=""  (space-separated repeatable TOOL:METRIC=VALUE per-tool SLO budgets, e.g. "get_weather:max_call_wait_ms=100 lookup_order:failed_calls=0")
#   TOOL_FAIL_RATE=0  MAX_TOOL_RETRIES=0  TOOL_RETRY_BACKOFF_MS=50  (simulated tool faults)
#   TOOL_RETRY_BACKOFF_MODE=fixed|exponential  TOOL_RETRY_BACKOFF_MAX_MS=2000  (global tool retry backoff shape)
#   TOOL_TIMEOUT_MS=0  (global per-attempt tool timeout budget in ms; 0 disables; JSONL tool_policies can override per tool)
#   TOOL_DEADLINE_MS=0  (global total per-call tool deadline in ms across attempts and backoff; 0 disables; JSONL tool_policies can override)
#   PROMPT_FILE=examples/replay_sample.jsonl  (optional JSONL workload replay; records may carry tools/tool_choice/tool_results; overrides synthetic prompts)
#   MAX_TOOL_ROUNDS=1  (>1 feeds canned tool_results back after tool_calls and continues up to N rounds per prompt)
#   TOOL_DELAY_MS=0  (simulated tool execution delay in ms between tool-loop rounds; record tool_delays overrides)
#   TOOL_DELAY_JITTER_MS=0  (uniform +/- ms jitter around each simulated tool delay, deterministic per request from SEED)
#   TOOL_EXEC_MODE=parallel|sequential  (multiple tool calls in one assistant turn: max delay or sum of delays)
#   MAX_RETRIES=0  RETRY_BACKOFF_MS=100  RETRY_BACKOFF_MAX_MS=2000  (optional transient-failure retries per HTTP round)
#   STRICT_STREAM=0  (treat streams missing [DONE] or finish_reason as truncated failures)
#   MOCK_FAIL_COUNT=0  MOCK_FAIL_STATUS=429  (mock mode only: inject HTTP errors for the first N chat requests)
#   MOCK_TRUNCATE_COUNT=0  (mock mode only: omit final chunk + [DONE] for first N streaming requests)
#   LOAD_MODE=closed|open  REQUEST_RATES="2,4,8"  DURATION=5  ARRIVAL_PROCESS=constant|poisson
#   SOAK_SECONDS=0  (closed mode: if > 0, run each concurrency level for this many seconds instead of NUM_PROMPTS)
#   BUCKET_SECONDS=0  (if > 0, emit per-bucket series + stability stats; works in closed and open modes)
#   METRICS_URL=  METRICS_INTERVAL=1  (optional Prometheus /metrics URL for server-side telemetry, e.g. vLLM /metrics)
#   GATE_BASELINE=/path/base.json  GATE_CANDIDATE=/path/cand.json (optional regression gate)
set -euo pipefail
cd "$(dirname "$0")"

MOCK="${MOCK:-0}"
MODE="${BACKEND:-vllm}"
if [[ "$MOCK" == "1" ]]; then MODE="mock"; fi
case "$MODE" in
  vllm|mock) ;;
  *) echo "BACKEND/MOCK must select vllm or mock" >&2; exit 2 ;;
esac

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
WARMUP="${WARMUP:-2}"
COOLDOWN="${COOLDOWN:-0}"
PROMPT_MODE="${PROMPT_MODE:-shared}"
CONTINUE_ON_ERROR="${CONTINUE_ON_ERROR:-0}"
MOCK_PREFILL_MS="${MOCK_PREFILL_MS:-30}"
MOCK_TOKEN_MS="${MOCK_TOKEN_MS:-2}"
MOCK_FAIL_COUNT="${MOCK_FAIL_COUNT:-0}"
MOCK_FAIL_STATUS="${MOCK_FAIL_STATUS:-429}"
MOCK_TRUNCATE_COUNT="${MOCK_TRUNCATE_COUNT:-0}"
STRICT_STREAM="${STRICT_STREAM:-0}"
SLO_TTFT_MS="${SLO_TTFT_MS:-0}"
SLO_TPOT_MS="${SLO_TPOT_MS:-0}"
SLO_ITL_P95_MS="${SLO_ITL_P95_MS:-0}"
SLO_MAX_TOOL_FAILED_CALLS="${SLO_MAX_TOOL_FAILED_CALLS:--1}"
SLO_MAX_TOOL_RETRIES="${SLO_MAX_TOOL_RETRIES:--1}"
SLO_TOOL_LIMITS="${SLO_TOOL_LIMITS:-}"
LOAD_MODE="${LOAD_MODE:-closed}"
REQUEST_RATES="${REQUEST_RATES:-2,4,8}"
DURATION="${DURATION:-5}"
ARRIVAL_PROCESS="${ARRIVAL_PROCESS:-constant}"
PROMPT_FILE="${PROMPT_FILE:-}"
MAX_TOOL_ROUNDS="${MAX_TOOL_ROUNDS:-1}"
TOOL_DELAY_MS="${TOOL_DELAY_MS:-0}"
TOOL_DELAY_JITTER_MS="${TOOL_DELAY_JITTER_MS:-0}"
TOOL_FAIL_RATE="${TOOL_FAIL_RATE:-0}"
MAX_TOOL_RETRIES="${MAX_TOOL_RETRIES:-0}"
TOOL_RETRY_BACKOFF_MS="${TOOL_RETRY_BACKOFF_MS:-50}"
TOOL_RETRY_BACKOFF_MODE="${TOOL_RETRY_BACKOFF_MODE:-fixed}"
TOOL_RETRY_BACKOFF_MAX_MS="${TOOL_RETRY_BACKOFF_MAX_MS:-2000}"
TOOL_TIMEOUT_MS="${TOOL_TIMEOUT_MS:-0}"
TOOL_DEADLINE_MS="${TOOL_DEADLINE_MS:-0}"
TOOL_EXEC_MODE="${TOOL_EXEC_MODE:-parallel}"
SEED="${SEED:-1234}"
MAX_RETRIES="${MAX_RETRIES:-0}"
RETRY_BACKOFF_MS="${RETRY_BACKOFF_MS:-100}"
RETRY_BACKOFF_MAX_MS="${RETRY_BACKOFF_MAX_MS:-2000}"
SOAK_SECONDS="${SOAK_SECONDS:-0}"
BUCKET_SECONDS="${BUCKET_SECONDS:-0}"
METRICS_URL="${METRICS_URL:-}"
METRICS_INTERVAL="${METRICS_INTERVAL:-1}"
GATE_BASELINE="${GATE_BASELINE:-}"
GATE_CANDIDATE="${GATE_CANDIDATE:-}"

case "$LOAD_MODE" in
  closed|open) ;;
  *) echo "LOAD_MODE must be closed or open" >&2; exit 2 ;;
esac

if [[ "$MODE" == "mock" ]]; then
  MODEL="${MODEL:-mock}"
  TPS="${TPS:-1 2}"
  CONCURRENCY="${CONCURRENCY:-1,4}"
  NUM_PROMPTS="${NUM_PROMPTS:-8}"
  INPUT_TOKENS="${INPUT_TOKENS:-128}"
  OUTPUT_TOKENS="${OUTPUT_TOKENS:-32}"
  TAG_PREFIX="${TAG_PREFIX:-mock_}"
  PROMPT_STYLE="${PROMPT_STYLE:-words}"
  RESULTS_DIR="${RESULTS_DIR:-results/mock}"
  REPORT="${REPORT:-${RESULTS_DIR}/report.md}"
else
  MODEL="${MODEL:-Qwen/Qwen2.5-7B-Instruct}"
  TPS="${TPS:-1 2 4}"
  CONCURRENCY="${CONCURRENCY:-1,4,16,64}"
  NUM_PROMPTS="${NUM_PROMPTS:-32}"
  INPUT_TOKENS="${INPUT_TOKENS:-512}"
  OUTPUT_TOKENS="${OUTPUT_TOKENS:-256}"
  TAG_PREFIX="${TAG_PREFIX:-}"
  PROMPT_STYLE="${PROMPT_STYLE:-instruct}"
  RESULTS_DIR="${RESULTS_DIR:-results/gpu}"
  REPORT="${REPORT:-${RESULTS_DIR}/report.md}"
fi

mkdir -p "$RESULTS_DIR"

MOCK_PID=""
CURRENT_CONTAINER=""
cleanup() {
  local rc=$?
  if [[ -n "$CURRENT_CONTAINER" ]]; then
    docker rm -f "$CURRENT_CONTAINER" >/dev/null 2>&1 || true
    CURRENT_CONTAINER=""
  fi
  if [[ -n "$MOCK_PID" ]]; then
    kill "$MOCK_PID" >/dev/null 2>&1 || true
    wait "$MOCK_PID" 2>/dev/null || true
    MOCK_PID=""
  fi
  exit "$rc"
}
trap cleanup EXIT INT TERM

wait_for_http() {
  local url="$1" timeout_s="${2:-30}" i
  for ((i = 0; i < timeout_s * 2; i++)); do
    if curl -fsS "$url" >/dev/null 2>&1; then return 0; fi
    sleep 0.5
  done
  return 1
}

if [[ "$MODE" == "mock" ]]; then
  echo "=== mock mode: starting tools/mock_server.py on ${HOST}:${PORT} ==="
  MOCK_LOG="${RESULTS_DIR}/mock_server.log"
  MOCK_PREFILL_MS="$MOCK_PREFILL_MS" MOCK_TOKEN_MS="$MOCK_TOKEN_MS" \
    MOCK_FAIL_COUNT="$MOCK_FAIL_COUNT" MOCK_FAIL_STATUS="$MOCK_FAIL_STATUS" \
    MOCK_TRUNCATE_COUNT="$MOCK_TRUNCATE_COUNT" \
    python3 -m uvicorn tools.mock_server:app --host "$HOST" --port "$PORT" --log-level warning \
    >"$MOCK_LOG" 2>&1 &
  MOCK_PID=$!
  if ! wait_for_http "http://${HOST}:${PORT}/health" 30; then
    echo "mock server failed to become ready; log:" >&2
    tail -50 "$MOCK_LOG" >&2 || true
    exit 1
  fi
  echo "mock server ready (pid ${MOCK_PID}); mock data validates the harness, NOT GPU performance"
else
  if ! command -v docker >/dev/null 2>&1; then
    echo "docker not found; use MOCK=1 bash run_all.sh for a CPU-only dry run" >&2
    exit 1
  fi
fi

gpus_for() {
  case "$1" in
    1) echo '"device=0"' ;;
    2) echo '"device=0,1"' ;;
    4) echo '"device=0,1,2,3"' ;;
    *) echo all ;;
  esac
}

FAILED=0
for tp in $TPS; do
  for cache in on off; do
    tag="${TAG_PREFIX}tp${tp}_cache_${cache}"
    out="${RESULTS_DIR}/${tag}.json"
    echo "=== ${tag} ==="
    if [[ "$MODE" == "vllm" ]]; then
      name="vllm-tp${tp}-${cache}-${PORT}"
      CURRENT_CONTAINER="$name"
      GPUS="$(gpus_for "$tp")" bash ./serve.sh --tp "$tp" --cache "$cache" --port "$PORT" --model "$MODEL" --name "$name"
    fi

    bench_args=(
      --base-url "http://${HOST}:${PORT}" --model "$MODEL"
      --input-tokens "$INPUT_TOKENS" --output-tokens "$OUTPUT_TOKENS"
      --warmup "$WARMUP" --cooldown "$COOLDOWN" --prompt-mode "$PROMPT_MODE"
      --prompt-style "$PROMPT_STYLE" --slo-ttft-ms "$SLO_TTFT_MS" --slo-tpot-ms "$SLO_TPOT_MS" --slo-itl-p95-ms "$SLO_ITL_P95_MS"
      --slo-max-tool-failed-calls "$SLO_MAX_TOOL_FAILED_CALLS" --slo-max-tool-retries "$SLO_MAX_TOOL_RETRIES"
      --tool-fail-rate "$TOOL_FAIL_RATE" --max-tool-retries "$MAX_TOOL_RETRIES" --tool-retry-backoff-ms "$TOOL_RETRY_BACKOFF_MS"
      --tool-retry-backoff-mode "$TOOL_RETRY_BACKOFF_MODE" --tool-retry-backoff-max-ms "$TOOL_RETRY_BACKOFF_MAX_MS"
      --seed "$SEED" --tag "$tag" --out "$out"
    )
    if [[ -n "$PROMPT_FILE" ]]; then
      bench_args+=(--prompt-file "$PROMPT_FILE")
    fi
    if [[ -n "$SLO_TOOL_LIMITS" ]]; then
      read -r -a slo_tool_limit_arr <<< "$SLO_TOOL_LIMITS"
      for spec in "${slo_tool_limit_arr[@]}"; do
        bench_args+=(--slo-tool-limit "$spec")
      done
    fi
    if [[ "$MAX_TOOL_ROUNDS" != "1" ]]; then
      bench_args+=(--max-tool-rounds "$MAX_TOOL_ROUNDS")
    fi
    if [[ "$TOOL_DELAY_MS" != "0" ]]; then
      bench_args+=(--tool-delay-ms "$TOOL_DELAY_MS")
    fi
    if [[ "$TOOL_DELAY_JITTER_MS" != "0" ]]; then
      bench_args+=(--tool-delay-jitter-ms "$TOOL_DELAY_JITTER_MS")
    fi
    if [[ "$TOOL_TIMEOUT_MS" != "0" ]]; then
      bench_args+=(--tool-timeout-ms "$TOOL_TIMEOUT_MS")
    fi
    if [[ "$TOOL_DEADLINE_MS" != "0" ]]; then
      bench_args+=(--tool-deadline-ms "$TOOL_DEADLINE_MS")
    fi
    if [[ "$TOOL_EXEC_MODE" != "parallel" ]]; then
      bench_args+=(--tool-exec-mode "$TOOL_EXEC_MODE")
    fi
    if [[ "$MAX_RETRIES" != "0" ]]; then
      bench_args+=(--max-retries "$MAX_RETRIES" --retry-backoff-ms "$RETRY_BACKOFF_MS" --retry-backoff-max-ms "$RETRY_BACKOFF_MAX_MS")
    fi
    if [[ "$STRICT_STREAM" == "1" ]]; then
      bench_args+=(--strict-stream)
    fi
    if [[ "$BUCKET_SECONDS" != "0" ]]; then
      bench_args+=(--bucket-seconds "$BUCKET_SECONDS")
    fi
    if [[ -n "$METRICS_URL" ]]; then
      bench_args+=(--metrics-url "$METRICS_URL" --metrics-interval "$METRICS_INTERVAL")
    fi
    if [[ "$LOAD_MODE" == "open" ]]; then
      bench_args+=(--load-mode open --request-rate "$REQUEST_RATES" --duration "$DURATION" --arrival-process "$ARRIVAL_PROCESS")
    elif [[ "$SOAK_SECONDS" != "0" ]]; then
      bench_args+=(--concurrency "$CONCURRENCY" --soak-seconds "$SOAK_SECONDS")
    else
      bench_args+=(--concurrency "$CONCURRENCY" --num-prompts "$NUM_PROMPTS")
    fi

    set +e
    python3 bench.py "${bench_args[@]}"
    rc=$?
    set -e

    if [[ "$MODE" == "vllm" ]]; then
      docker rm -f "${CURRENT_CONTAINER:-$name}" >/dev/null 2>&1 || true
      CURRENT_CONTAINER=""
    fi
    if [[ "$rc" -ne 0 ]]; then
      FAILED=$((FAILED + 1))
      echo "benchmark failed for ${tag} (exit ${rc})" >&2
      if [[ "$CONTINUE_ON_ERROR" != "1" ]]; then
        exit "$rc"
      fi
    fi
  done
done

echo "=== analyzing ${RESULTS_DIR} ==="
python3 analyze.py "$RESULTS_DIR" --out "$REPORT" --json-out "${RESULTS_DIR}/summary.json"
echo "report -> ${REPORT}"

if [[ -n "$GATE_BASELINE" ]]; then
  candidate="${GATE_CANDIDATE:-${RESULTS_DIR}/${TAG_PREFIX}tp1_cache_on.json}"
  echo "=== regression gate: baseline=${GATE_BASELINE} candidate=${candidate} ==="
  python3 gate.py --baseline "$GATE_BASELINE" --candidate "$candidate" \
    --out "${RESULTS_DIR}/gate.md" --json-out "${RESULTS_DIR}/gate.json"
fi

if [[ "$FAILED" -gt 0 ]]; then
  echo "${FAILED} benchmark point(s) failed" >&2
  exit 1
fi
