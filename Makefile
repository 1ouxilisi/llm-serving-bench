.PHONY: install test mock mock-open mock-replay mock-tools mock-tool-loop mock-tool-delay mock-tool-jitter mock-retry mock-truncated mock-soak mock-soak-itl mock-tool-fail mock-tool-slo mock-tool-timeout mock-tool-retry-policy mock-tool-exp-backoff mock-tool-deadline dry-run gate gate-example gate-tool-fail gate-tool-timeout gate-tool-retry-policy gate-tool-exp-backoff gate-tool-deadline gate-tool-slo

install:
	python3 -m pip install -r requirements.txt

test:
	python3 -m pytest -q tests

mock:
	MOCK=1 bash run_all.sh

mock-open:
	MOCK=1 LOAD_MODE=open REQUEST_RATES="4,8" DURATION=1 RESULTS_DIR=results/mock-open PORT=18010 bash run_all.sh

mock-replay:
	MOCK=1 PROMPT_FILE=examples/replay_sample.jsonl NUM_PROMPTS=4 RESULTS_DIR=results/mock-replay PORT=18011 bash run_all.sh

mock-tools:
	MOCK=1 PROMPT_FILE=examples/tool_replay_sample.jsonl NUM_PROMPTS=4 RESULTS_DIR=results/mock-tools PORT=18013 bash run_all.sh

mock-tool-loop:
	MOCK=1 PROMPT_FILE=examples/tool_loop_sample.jsonl MAX_TOOL_ROUNDS=3 NUM_PROMPTS=4 RESULTS_DIR=results/mock-tool-loop PORT=18014 bash run_all.sh

mock-tool-delay:
	MOCK=1 PROMPT_FILE=examples/tool_loop_delay_sample.jsonl MAX_TOOL_ROUNDS=2 NUM_PROMPTS=4 RESULTS_DIR=results/mock-tool-delay PORT=18015 bash run_all.sh

mock-tool-jitter:
	MOCK=1 PROMPT_FILE=examples/tool_loop_delay_sample.jsonl MAX_TOOL_ROUNDS=2 TOOL_DELAY_JITTER_MS=5 TOOL_EXEC_MODE=sequential SEED=7 NUM_PROMPTS=4 RESULTS_DIR=results/mock-tool-jitter PORT=18016 bash run_all.sh

mock-tool-fail:
	MOCK=1 PROMPT_FILE=examples/tool_loop_delay_sample.jsonl MAX_TOOL_ROUNDS=2 TOOL_FAIL_RATE=1 MAX_TOOL_RETRIES=1 TOOL_RETRY_BACKOFF_MS=0 NUM_PROMPTS=4 RESULTS_DIR=results/mock-tool-fail PORT=18020 bash run_all.sh

mock-tool-slo:
	MOCK=1 PROMPT_FILE=examples/tool_loop_delay_sample.jsonl MAX_TOOL_ROUNDS=2 TOOL_FAIL_RATE=1 MAX_TOOL_RETRIES=1 TOOL_RETRY_BACKOFF_MS=0 SLO_MAX_TOOL_FAILED_CALLS=1 SLO_MAX_TOOL_RETRIES=1 SLO_TOOL_LIMITS="get_weather:max_call_wait_ms=160 lookup_order:max_call_wait_ms=60" NUM_PROMPTS=4 RESULTS_DIR=results/mock-tool-slo PORT=18021 bash run_all.sh

mock-tool-timeout:
	MOCK=1 PROMPT_FILE=examples/tool_timeout_policy_sample.jsonl MAX_TOOL_ROUNDS=2 TOOL_TIMEOUT_MS=100 MAX_TOOL_RETRIES=1 TOOL_RETRY_BACKOFF_MS=0 NUM_PROMPTS=4 RESULTS_DIR=results/mock-tool-timeout PORT=18022 bash run_all.sh

mock-tool-retry-policy:
	MOCK=1 PROMPT_FILE=examples/tool_retry_policy_sample.jsonl MAX_TOOL_ROUNDS=2 MAX_TOOL_RETRIES=2 TOOL_RETRY_BACKOFF_MS=5 NUM_PROMPTS=4 RESULTS_DIR=results/mock-tool-retry-policy PORT=18023 bash run_all.sh

mock-tool-exp-backoff:
	MOCK=1 PROMPT_FILE=examples/tool_exp_backoff_sample.jsonl MAX_TOOL_ROUNDS=2 MAX_TOOL_RETRIES=3 TOOL_RETRY_BACKOFF_MS=10 TOOL_RETRY_BACKOFF_MODE=exponential TOOL_RETRY_BACKOFF_MAX_MS=25 NUM_PROMPTS=4 RESULTS_DIR=results/mock-tool-exp-backoff PORT=18024 bash run_all.sh

mock-tool-deadline:
	MOCK=1 PROMPT_FILE=examples/tool_deadline_sample.jsonl MAX_TOOL_ROUNDS=2 MAX_TOOL_RETRIES=3 TOOL_RETRY_BACKOFF_MS=10 TOOL_DEADLINE_MS=30 NUM_PROMPTS=4 RESULTS_DIR=results/mock-tool-deadline PORT=18025 bash run_all.sh

mock-retry:
	MOCK=1 WARMUP=0 TPS=1 CONCURRENCY=1 NUM_PROMPTS=4 MAX_RETRIES=2 RETRY_BACKOFF_MS=1 RETRY_BACKOFF_MAX_MS=10 MOCK_FAIL_COUNT=2 MOCK_FAIL_STATUS=429 RESULTS_DIR=results/mock-retry PORT=18017 bash run_all.sh

mock-truncated:
	MOCK=1 WARMUP=0 TPS=1 CONCURRENCY=1 NUM_PROMPTS=4 STRICT_STREAM=1 MOCK_TRUNCATE_COUNT=1 RESULTS_DIR=results/mock-truncated PORT=18018 bash run_all.sh

mock-soak:
	MOCK=1 CONCURRENCY="1,2" SOAK_SECONDS=1 BUCKET_SECONDS=0.5 MOCK_PREFILL_MS=10 MOCK_TOKEN_MS=1 METRICS_URL=http://127.0.0.1:18012/metrics METRICS_INTERVAL=0.1 RESULTS_DIR=results/mock-soak PORT=18012 bash run_all.sh

mock-soak-itl:
	MOCK=1 CONCURRENCY="1,2" SOAK_SECONDS=1 BUCKET_SECONDS=0.5 MOCK_PREFILL_MS=10 MOCK_TOKEN_MS=1 SLO_ITL_P95_MS=100000 RESULTS_DIR=results/mock-soak-itl PORT=18019 bash run_all.sh

dry-run:
	bash serve.sh --tp 4 --cache on --dry-run

gate:
	python3 gate.py --baseline "$(BASELINE)" --candidate "$(CANDIDATE)"

gate-example:
	python3 gate.py --baseline examples/gate_soak_base.json --candidate examples/gate_soak_candidate.json --max-output-tps-drift-pct 50 --max-ttft-p95-drift-pct 100 --max-output-tps-cv-pct 200 --min-stability-slo-attainment 0.9 --min-prefix-cache-hit-rate 0.5 --max-kv-cache-usage 0.5 --out results/gate-example.md --json-out results/gate-example.json

gate-tool-fail:
	python3 gate.py --baseline results/mock-tool-fail/mock_tp1_cache_on.json --candidate results/mock-tool-fail/mock_tp1_cache_on.json --max-tool-failure-rate 1.0 --max-tool-retry-rate 0.5 --max-tool-wait-increase-pct 100 --out results/mock-tool-fail/gate.md --json-out results/mock-tool-fail/gate.json

gate-tool-timeout:
	python3 gate.py --baseline results/mock-tool-timeout/mock_tp1_cache_on.json --candidate results/mock-tool-timeout/mock_tp1_cache_on.json --max-tool-timeout-rate 0.7 --max-tool-failure-rate 0.7 --max-tool-retry-rate 0.5 --max-tool-wait-increase-pct 0 --out results/mock-tool-timeout/gate.md --json-out results/mock-tool-timeout/gate.json

gate-tool-retry-policy:
	python3 gate.py --baseline results/mock-tool-retry-policy/mock_tp1_cache_on.json --candidate results/mock-tool-retry-policy/mock_tp1_cache_on.json --max-tool-failure-rate 1.0 --max-tool-retry-rate 0.5 --max-tool-wait-increase-pct 0 --out results/mock-tool-retry-policy/gate.md --json-out results/mock-tool-retry-policy/gate.json

gate-tool-deadline:
	python3 gate.py --baseline results/mock-tool-deadline/mock_tp1_cache_on.json --candidate results/mock-tool-deadline/mock_tp1_cache_on.json --max-tool-failure-rate 1.0 --max-tool-retry-rate 0.5 --max-tool-deadline-rate 0.5 --max-tool-wait-increase-pct 0 --tool-limit get_weather:deadline_rate=0.5 --tool-limit lookup_order:deadline_rate=0.5 --tool-limit get_weather:avg_wait_ms=30 --tool-limit lookup_order:max_call_wait_ms=40 --out results/mock-tool-deadline/gate.md --json-out results/mock-tool-deadline/gate.json

gate-tool-exp-backoff:
	python3 gate.py --baseline results/mock-tool-exp-backoff/mock_tp1_cache_on.json --candidate results/mock-tool-exp-backoff/mock_tp1_cache_on.json --max-tool-failure-rate 1.0 --max-tool-retry-rate 0.75 --max-tool-wait-increase-pct 0 --out results/mock-tool-exp-backoff/gate.md --json-out results/mock-tool-exp-backoff/gate.json

gate-tool-slo:
	python3 gate.py --baseline results/mock-tool-slo/mock_tp1_cache_on.json --candidate results/mock-tool-slo/mock_tp1_cache_on.json --slo-fail-limit request_failed=0 --slo-fail-limit tool[get_weather].max_call_wait_ms=0 --out results/mock-tool-slo/gate.md --json-out results/mock-tool-slo/gate.json
