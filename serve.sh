#!/usr/bin/env bash
# serve.sh -- start a vLLM OpenAI-compatible server in Docker for benchmarking.
#
# Usage:
#   ./serve.sh --tp 2 --cache on --port 8000
#   ./serve.sh --tp 1 --cache off --dry-run
# Env:
#   MODEL=Qwen/Qwen2.5-7B-Instruct  MAXBATCH=8192  MAX_MODEL_LEN=4096
#   GPU_MEM_UTIL=0.90  GPUS='"device=0,1"'  VLLM_IMAGE=vllm/vllm-openai:latest
#   BIND_ADDR=127.0.0.1  READY_TIMEOUT=900  SHM_SIZE=16g
set -euo pipefail

TP=1
CACHE=on
PORT=8000
MODEL="${MODEL:-Qwen/Qwen2.5-7B-Instruct}"
MAXBATCH="${MAXBATCH:-8192}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.90}"
GPUS="${GPUS:-all}"
VLLM_IMAGE="${VLLM_IMAGE:-vllm/vllm-openai:latest}"
BIND_ADDR="${BIND_ADDR:-127.0.0.1}"
READY_TIMEOUT="${READY_TIMEOUT:-900}"
SHM_SIZE="${SHM_SIZE:-16g}"
HF_CACHE="${HF_CACHE:-${HOME}/.cache/huggingface}"
NAME=""
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: ./serve.sh [options]
  --tp N               tensor parallel size (default 1)
  --cache on|off       prefix caching (default on)
  --port N             host/container port (default 8000)
  --model ID           Hugging Face model id
  --gpus SPEC          Docker --gpus value, e.g. '"device=0,1"' (default all)
  --maxbatch N         --max-num-batched-tokens (default 8192)
  --max-model-len N    model context limit (default 4096)
  --gpu-mem FLOAT      --gpu-memory-utilization (default 0.90)
  --image IMAGE        vLLM image
  --name NAME          container name (default vllm-tp<TP>-<cache>-<PORT>)
  --ready-timeout SEC  wait for /health (default 900)
  --dry-run            print docker command without running it
  -h, --help           show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --tp) TP="$2"; shift 2 ;;
    --cache) CACHE="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --gpus) GPUS="$2"; shift 2 ;;
    --maxbatch) MAXBATCH="$2"; shift 2 ;;
    --max-model-len) MAX_MODEL_LEN="$2"; shift 2 ;;
    --gpu-mem) GPU_MEM_UTIL="$2"; shift 2 ;;
    --image) VLLM_IMAGE="$2"; shift 2 ;;
    --name) NAME="$2"; shift 2 ;;
    --ready-timeout) READY_TIMEOUT="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown arg: $1" >&2; usage >&2; exit 2 ;;
  esac
done

case "$CACHE" in on|off) ;; *) echo "--cache must be on or off" >&2; exit 2 ;; esac
case "$TP" in ''|*[!0-9]*) echo "--tp must be a positive integer" >&2; exit 2 ;; esac
[[ "$TP" -ge 1 ]] || { echo "--tp must be >= 1" >&2; exit 2; }
[[ -n "$NAME" ]] || NAME="vllm-tp${TP}-${CACHE}-${PORT}"

if [[ "$CACHE" == "on" ]]; then
  CACHE_FLAG="--enable-prefix-caching"
else
  CACHE_FLAG="${CACHE_OFF_FLAG:---disable-prefix-caching}"
fi

CMD=(
  docker run -d --name "$NAME" --gpus "$GPUS" --ipc=host --shm-size="$SHM_SIZE"
  -p "${BIND_ADDR}:${PORT}:${PORT}"
  -v "${HF_CACHE}:/root/.cache/huggingface"
  "$VLLM_IMAGE"
  --model "$MODEL"
  --host 0.0.0.0
  --port "$PORT"
  --tensor-parallel-size "$TP"
  --gpu-memory-utilization "$GPU_MEM_UTIL"
  --max-model-len "$MAX_MODEL_LEN"
  --max-num-batched-tokens "$MAXBATCH"
  "$CACHE_FLAG"
)

if [[ "$DRY_RUN" == "1" ]]; then
  printf '%q ' "${CMD[@]}"
  printf '\n'
  exit 0
fi

if ! command -v docker >/dev/null 2>&1; then
  echo "docker not found; install Docker + NVIDIA container toolkit on the GPU host" >&2
  exit 1
fi

docker rm -f "$NAME" >/dev/null 2>&1 || true
"${CMD[@]}" >/dev/null

echo "started $NAME; waiting for http://127.0.0.1:${PORT}/health (timeout ${READY_TIMEOUT}s)"
START=$SECONDS
while true; do
  if curl -fsS "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    echo "ready after $((SECONDS - START))s: http://127.0.0.1:${PORT}"
    exit 0
  fi
  if ! docker ps --format '{{.Names}}' | grep -qx "$NAME"; then
    echo "container $NAME exited before becoming ready" >&2
    docker logs --tail 80 "$NAME" >&2 || true
    exit 1
  fi
  if (( SECONDS - START >= READY_TIMEOUT )); then
    echo "timeout after ${READY_TIMEOUT}s waiting for vLLM; recent logs:" >&2
    docker logs --tail 80 "$NAME" >&2 || true
    exit 1
  fi
  sleep 2
done
