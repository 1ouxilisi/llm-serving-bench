# llm-serving-bench

[![CI](https://github.com/1ouxilisi/llm-serving-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/1ouxilisi/llm-serving-bench/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/github/license/1ouxilisi/llm-serving-bench)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)

面向 OpenAI 兼容 LLM 推理服务的流式压测工具：用一套命令量化 **TTFT / TPOT / 吞吐 / 错误率**，支持**闭环并发**、**开环到达率**、**持续压测（soak）与时间序列稳定性分桶**，可用 **JSONL 自定义流量回放（单轮/多轮对话、可选 tools 工具调用与多轮工具回路）**，并比较 **TP scaling × prefix caching × 并发/请求率曲线**；支持 **SLO goodput**、**vLLM Prometheus 服务端指标采样（档级汇总 + 逐桶对齐）** 与 **基线回归 + 稳定性 + 服务端门禁**。回答“多卡值不值、缓存省多少、并发拐点在哪、目标 RPS 下能不能达标、真实流量下的延迟如何、长时间跑会不会退化、这次改动有没有退化、服务端 KV cache / 队列 / 前缀缓存命中如何、每个时间桶里服务端 token 速率和队列怎么变、工具调用负载下响应是否正常返回 tool_calls、多轮工具回路能否走通、模拟工具耗时后模型与端到端耗时各占多少、遇到 429/5xx 等瞬态失败时重试能否恢复、失败集中在哪一类、流式响应是否以 [DONE] 和 finish_reason 完整收尾、回归门禁是否把重试率和截断率纳入卡控、流式 token 间隔是否稳定（ITL p50/p95/p99/max）、卡顿超标时 SLO goodput 还能剩下多少、模拟工具失败并重试后最终失败和等待各多少、工具失败率/重试率与工具等待是否回归超标、工具失败调用/重试超预算时 SLO goodput 如何计入、工具按名称配置失败率与超时预算后超时率/等待如何变化、工具调用跨重试总 deadline 预算耗尽时如何提前止损并统计 deadline 率、多个工具混合负载里每个工具各自的调用/尝试/重试/失败/超时/deadline/等待各占多少、单个工具的失败率/重试率/超时率/deadline 率是否超过回归预算、每个工具的平均单次等待和最大单次等待各是多少、慢工具是否突破毫秒级延迟上限”。

当前版本：**v0.31.0**（2026-12-28）。新增**SLO 失败原因回归门禁**：`gate.py` 可重复 `--slo-fail-limit REASON=RATE` 按 v0.30 档位 `slo_fail_counts / n` 对指定失败原因设候选上限，支持 7 个简单键与 `tool[TOOL].METRIC`，旧结果缺 `slo_fail_counts` 或样本数为 0 直接判失败；`make gate-tool-slo` 与 CI 接入。gate schema 升至 `1.10`（bench schema 保持 `2.24`），测试增至 102 项。

## 核心结论（RTX 5060 Laptop 8GB，Qwen2.5-0.5B-Instruct）

- **CUDA Graph 不能省**：vLLM 默认 CUDA Graph 峰值 **254.9 output tok/s**，`--enforce-eager` 只有 **45.5 tok/s**（约 1/5），eager 只适合排障。
- **Prefix caching 主要改善并发 TTFT**：267-token 共享前缀下，c=2 的 TTFT p95 从 **122.8 ms → 87.1 ms（-29.1%）**；峰值吞吐 571.0 vs 582.2 tok/s 的 -1.9% 属于短测试波动。
- **Prompt 不共享前缀时，缓存收益消失（varied 对照）**：每个请求使用不同 prompt 时，cache on vs off 的 TTFT p95 为 c=1 -0.5%、c=2 +36.2%、c=4 -2.7%，没有一致收益；峰值 output tok/s 442.5 vs 483.2（-8.4%，短测试与缓存查表开销波动）。这验证了缓存收益来自共享前缀，而不是开启缓存本身就能加速。结果：`results\local_tp1_cache_varied\`。
- **跨引擎不要直接比聚合 tok/s**：同一 instruct prompt 下，vLLM 峰值 571.0 tok/s @c=4（单流 142.8 tok/s）、TTFT p95 78.6 ms；Ollama 峰值 274.2 tok/s @c=2（单流 137.1 tok/s）、TTFT p95 121.6 ms。但 Ollama 受 EOS 影响平均只输出 23 token，vLLM 输出满 64 token。
- **适用场景**：推理服务部署验收、引擎/参数 A/B、上线前容量与并发规划、真实/多轮流量回放、改配置后的回归对比。
- **不适用场景**：安全攻击/压垮服务、模型回答质量评测、embeddings/rerank、真实工具执行与任意 Agent 编排（`--max-tool-rounds > 1` 只回填 JSONL 里的固定 `tool_results` 文本并按 `tool_delays`/`--tool-delay-ms` 模拟工具耗时，叠加 `--tool-delay-jitter-ms` 抖动与 `--tool-exec-mode` 并行/串行语义，不真正执行工具）。

## 快速验证（CPU，无需 GPU/Docker）

```bash
python3 -m pip install -r requirements.txt
MOCK=1 bash run_all.sh
```

会启动 `tools/mock_server.py`，跑 `TP {1,2} × cache {on,off} × 并发 {1,4}` 四个点，生成：

- `results/mock/report.md` — Markdown 报告（运行汇总、TP scaling、prefix caching、并发曲线、可选 SLO 表）
- `results/mock/summary.json` — 机器可读摘要
- `results/mock/mock_tp*.json` — 每个点的原始结果

开环 mock 冒烟：

```bash
make mock-open
# 等价于：MOCK=1 LOAD_MODE=open REQUEST_RATES="4,8" DURATION=1 RESULTS_DIR=results/mock-open PORT=18010 bash run_all.sh
```

数据集回放 mock 冒烟：

```bash
make mock-replay
# 等价于：MOCK=1 PROMPT_FILE=examples/replay_sample.jsonl NUM_PROMPTS=4 RESULTS_DIR=results/mock-replay PORT=18011 bash run_all.sh
```

工具调用回放 mock 冒烟：

```bash
make mock-tools
# 等价于：MOCK=1 PROMPT_FILE=examples/tool_replay_sample.jsonl NUM_PROMPTS=4 RESULTS_DIR=results/mock-tools PORT=18013 bash run_all.sh
```

多轮工具调用回路 mock 冒烟：

```bash
make mock-tool-loop
# 等价于：MOCK=1 PROMPT_FILE=examples/tool_loop_sample.jsonl MAX_TOOL_ROUNDS=3 NUM_PROMPTS=4 RESULTS_DIR=results/mock-tool-loop PORT=18014 bash run_all.sh
```

工具延迟模拟 mock 冒烟：

```bash
make mock-tool-delay
# 等价于：MOCK=1 PROMPT_FILE=examples/tool_loop_delay_sample.jsonl MAX_TOOL_ROUNDS=2 NUM_PROMPTS=4 RESULTS_DIR=results/mock-tool-delay PORT=18015 bash run_all.sh
```

工具延迟抖动 + 串行执行 mock 冒烟：

```bash
make mock-tool-jitter
# 等价于：MOCK=1 PROMPT_FILE=examples/tool_loop_delay_sample.jsonl MAX_TOOL_ROUNDS=2 TOOL_DELAY_JITTER_MS=5 TOOL_EXEC_MODE=sequential SEED=7 NUM_PROMPTS=4 RESULTS_DIR=results/mock-tool-jitter PORT=18016 bash run_all.sh
```

工具失败 + 重试 mock 冒烟：

```bash
make mock-tool-fail
# 等价于：MOCK=1 PROMPT_FILE=examples/tool_loop_delay_sample.jsonl MAX_TOOL_ROUNDS=2 TOOL_FAIL_RATE=1 MAX_TOOL_RETRIES=1 TOOL_RETRY_BACKOFF_MS=0 NUM_PROMPTS=4 RESULTS_DIR=results/mock-tool-fail PORT=18020 bash run_all.sh
```

瞬态失败重试 mock 冒烟：

```bash
make mock-retry
# 等价于：MOCK=1 WARMUP=0 TPS=1 CONCURRENCY=1 NUM_PROMPTS=4 MAX_RETRIES=2 RETRY_BACKOFF_MS=1 RETRY_BACKOFF_MAX_MS=10 MOCK_FAIL_COUNT=2 MOCK_FAIL_STATUS=429 RESULTS_DIR=results/mock-retry PORT=18017 bash run_all.sh
```

严格流完整性（截断流）mock 冒烟：

```bash
make mock-truncated
# 等价于：MOCK=1 WARMUP=0 TPS=1 CONCURRENCY=1 NUM_PROMPTS=4 STRICT_STREAM=1 MOCK_TRUNCATE_COUNT=1 RESULTS_DIR=results/mock-truncated PORT=18018 bash run_all.sh
```

持续压测 + 时间序列 mock 冒烟：

```bash
make mock-soak
# 等价于：MOCK=1 CONCURRENCY="1,2" SOAK_SECONDS=1 BUCKET_SECONDS=0.5 MOCK_PREFILL_MS=10 MOCK_TOKEN_MS=1 METRICS_URL=http://127.0.0.1:18012/metrics METRICS_INTERVAL=0.1 RESULTS_DIR=results/mock-soak PORT=18012 bash run_all.sh
```

> mock 结果只验证压测链路（流式解析、usage、分位数、报告生成），**不是 GPU 性能**；报告会自动标注 “Mock data detected”。

## 开环到达率压测（v0.4.0）

除固定并发闭环外，`bench.py` 支持按目标请求率（RPS）开环发请求，用于回答“服务在 8 RPS 下能否满足 SLO”：

```bash
python bench.py --base-url http://127.0.0.1:8000 --model Qwen/Qwen2.5-7B-Instruct \
  --load-mode open --request-rate 2,4,8,16 --duration 10 \
  --arrival-process poisson --prompt-style instruct \
  --slo-ttft-ms 150 --slo-tpot-ms 8 \
  --tag open_2_4_8_16 --out results/open_2_4_8_16.json
```

- `--request-rate` 支持逗号分隔多个目标到达率；`--duration` 为每个档位的到达窗口秒数。
- `--arrival-process constant` 按固定间隔发请求（`n = floor(rate × duration)`）；`poisson` 用指数间隔到达（由 `--seed` 固定可复现）。两种模式都从窗口开始时刻发出首个请求。
- 每个档位输出 `request_rate_rps`、`duration_s`、`arrival_process`、`peak_in_flight`、`avg_in_flight`，以及和闭环相同的 TTFT/TPOT/吞吐/错误率/可选 SLO/goodput 指标；JSON schema 升至 `2.2`，旧结果仍按 closed 模式兼容读取。
- 开环不设客户端并发上限（真实服务端排队会体现在延迟里）；目标 RPS 高于服务容量时 in-flight 会持续增长，建议先用较小 `--duration` 试探并依赖 `--timeout` 保护。
- `analyze.py` 第 4 节新增 `Open-loop request rate` 表，第 5 节 SLO 表按 `r=<rate>rps` 展示档位；`gate.py` 支持按请求率档位做门禁比较（输出 `r=8rps` 行）。`run_all.sh` 可通过环境变量 `LOAD_MODE=open REQUEST_RATES="2,4,8" DURATION=10 ARRIVAL_PROCESS=poisson` 批量跑矩阵。

## 持续压测与时间序列稳定性（soak）（v0.6.0）

固定 `--num-prompts` 只适合短测；要验证“连续跑 10 分钟会不会掉速/涨尾延迟”，用闭环持续压测：

```bash
python bench.py --base-url http://127.0.0.1:8000 --model Qwen/Qwen2.5-7B-Instruct \
  --concurrency 4,8 --soak-seconds 300 --bucket-seconds 10 \
  --prompt-file examples/replay_sample.jsonl --prompt-style instruct \
  --slo-ttft-ms 150 --slo-tpot-ms 8 \
  --tag soak_tp1_cache_on --out results/soak_tp1_cache_on.json
```

- `--soak-seconds N`（仅 closed 模式）：保持 `--concurrency` 个 worker 持续发请求 N 秒（到达时间到期即停止发新请求，等待在途请求排空）；设置后忽略 `--num-prompts`，`load_mode` 仍为 `closed`，档位带 `soak: true`、`duration_s`、`target_concurrency`。
- `--bucket-seconds B`（closed/open 均可用）：按**请求完成时间**分桶，输出 `series`（每桶 `start_s`/`end_s`/`duration_s`/`partial`/`n`/`ok`/`fail`/`error_rate`/`output_tps`/`rps`/`ttft_p95_ms`/`tpot_p95_ms`/`latency_p95_ms`/可选 `slo_attainment`）与 `stability`（`mean_output_tps`、`output_tps_cv_pct`、`output_tps_drift_pct`、`ttft_p95_drift_pct`、`max_error_rate`、`slo_attainment_min` 等）。
- 桶吞吐按桶的实际时长计算；末尾未满桶标记 `partial: true`，**CV 与前后半程漂移只用完整非空桶**，避免排空尾段污染稳定性判断。漂移 = 后半程均值相对前半程均值的变化百分比（吞吐为正表示变快，TTFT 为负表示变好）。
- `analyze.py` 在存在系列数据时追加第 6 节 `Time-series stability (soak)`：稳定性汇总表 + 每桶明细表（超过 60 桶时 Markdown 省略明细，完整系列写入 `summary.json` 的 `time_series`）。schema 升至 `2.4`，旧结果保持兼容。
- 开环模式也可加 `--bucket-seconds` 观察目标 RPS 下的时间曲线；开环窗口仍用 `--duration`，`--soak-seconds` 只用于闭环。
- `run_all.sh` 支持 `SOAK_SECONDS` / `BUCKET_SECONDS` 环境变量；`make mock-soak` 跑通闭环 soak + 分桶 mock 冒烟。

## 服务端指标采样（vLLM Prometheus）与稳定性门禁（v0.7.0）

### 1) 采集服务端指标

给 `bench.py` 传入 `--metrics-url`（vLLM 默认在同端口暴露 `/metrics`）即可同时采集服务端指标：

```bash
python bench.py --base-url http://127.0.0.1:8000 --model Qwen/Qwen2.5-7B-Instruct \
  --concurrency 4,8 --soak-seconds 300 --bucket-seconds 10 \
  --metrics-url http://127.0.0.1:8000/metrics --metrics-interval 5 \
  --slo-ttft-ms 150 --slo-tpot-ms 8 \
  --tag soak_tp1_cache_on --out results/soak_tp1_cache_on.json
```

- `bench.py` 在每档开始前、运行中每 `--metrics-interval` 秒（默认 1.0）与结束后抓取 Prometheus 文本，只保留识别到的 vLLM 指标并按标签求和（兼容 `kv_cache_usage_perc` / `gpu_cache_usage_perc` 命名）。抓取失败或指标名不识别只写 `warnings`，不会中断压测。
- 每档输出 `levels[].server_metrics`：`samples`、`elapsed_s`、`counters`（`prompt_tokens`、`generation_tokens`、`request_success`、`prefix_cache_queries`、`prefix_cache_hits`、`preemptions` 的档内差值）、`rates`（prompt/generation tok/s、success req/s）、`prefix_cache_hit_rate`、`gauges`（`num_requests_running`、`num_requests_waiting`、`kv_cache_usage_perc`、`cpu_cache_usage_perc` 的 min/mean/max/last）与 `warnings`；若计数器回绕/重启则对应差值置 null 并告警。schema 升至 `2.5`，顶层记录 `metrics_url` / `metrics_interval`。
- `analyze.py` 在存在服务端数据时追加第 7 节 `Server metrics (vLLM Prometheus)`（每档一行：samples、prompt tok/s、gen tok/s、req/s、cache hit、KV cache max、running max、waiting max、preemptions），并在 `summary.json` 每个 run 中写入 `server_metrics`。
- `run_all.sh` 支持 `METRICS_URL` / `METRICS_INTERVAL`；mock server 暴露 vLLM 风格的 `/metrics` 用于 CPU 冒烟，`make mock-soak` 与 CI 默认带上。

### 2) 稳定性门禁

当候选档带有 `--bucket-seconds` 生成的 `stability` 数据时，`gate.py` 会自动追加稳定性检查：

- `output_tps_drift_pct` 不得低于 `-max_output_tps_drift_pct`（默认 `-15%`，即后半程吞吐相对前半程跌幅超过 15% 判失败）。
- `ttft_p95_drift_pct` 不得高于 `--max-ttft-p95-drift-pct`（默认 `25%`）。
- 可选 `--max-output-tps-cv-pct` 限制桶间吞吐 CV；`--max-stability-error-rate`（默认 `0.01`）限制任意桶错误率；可选 `--min-stability-slo-attainment` 限制最差桶 SLO 达成率。
- 没有 `stability` 数据的普通短测或旧结果自动跳过这些检查，已有门禁参数与退出码语义不变（通过 `0`、回归 `2`、输入错误 `1`）；Markdown 报告与 JSON 的 `thresholds`/`failures` 会包含稳定性项。

## 服务端指标逐桶对齐与服务端门禁（v0.8.0）

`--metrics-url` 与 `--bucket-seconds` 同时开启时，`bench.py` 会把 Prometheus 快照按与请求时间序列相同的桶宽切桶，输出 `levels[].server_series`，用于回答“每个桶里服务端实际推理了多少 token、队列 / KV cache 是否在某个桶冲高、抢占是否集中发生”。

```bash
python bench.py --base-url http://127.0.0.1:8000 --model Qwen/Qwen2.5-7B-Instruct \
  --concurrency 4 --soak-seconds 300 --bucket-seconds 10 \
  --metrics-url http://127.0.0.1:8000/metrics --metrics-interval 2 \
  --tag soak_tp1_cache_on --out results/soak_tp1_cache_on.json
```

- 分桶规则：快照按 `t_s` 归入 `[k*B, (k+1)*B)`，结束时刻的最后一个快照夹入末尾桶；每桶包含 `bucket`、`start_s`、`end_s`、`duration_s`、`partial`、`samples`、`counters`、`rates`、`prefix_cache_hit_rate`、`gauges`（min/mean/max/last），并输出 `bucket_seconds` 与 `samples_total`。
- Counter 差值用“上一桶最后一个快照”作基线（首桶用桶内首个快照）；遇到空桶不跨桶累计，下一个非空桶改用桶内首末快照。`rates` 用参与差值的两个快照实际时间跨度归一化（末尾 `partial` 桶不会因桶宽很短而虚高），`samples_total` 等于 `server_metrics.samples`。
- `analyze.py` 追加第 8 节 `Server metrics time series (vLLM Prometheus)`：每档一行概览 + 每桶明细（prompt/gen tok/s、req/s、cache hit、preemptions、KV cache max、running max、waiting max），超过 60 桶只省略 Markdown 明细；`summary.json` 的 run 增加 `server_time_series`。建议 `--metrics-interval` 不大于 `--bucket-seconds`，否则部分桶没有采样（`samples=0`，指标为 `n/a`）。
- `gate.py`（gate JSON schema `1.2`）新增可选服务端阈值，默认不启用、不影响旧行为：`--min-prefix-cache-hit-rate`（0–1）、`--max-kv-cache-usage`（0–1，按峰值）与 `--max-preemptions`（档内抢占计数上限）。启用任一阈值而候选档没有 `server_metrics` 时记 `server_metrics` 失败；对应指标为 null（服务端未暴露）也判失败。`thresholds` 与 Markdown 报告同步展示。
- CI 门禁冒烟追加 `--min-prefix-cache-hit-rate 0 --max-kv-cache-usage 0.5`；mock 的 prefix cache hit 恒为 0%、KV cache 峰值 0.25。
- `bench.py` schema 升至 `2.6`；测试 34 项：新增分桶对齐（首桶 / 跨桶基线 / 空桶 / partial 桶）、报告第 8 节与 summary、gate 服务端通过 / 失败 / 缺指标，soak mock 端到端校验 `server_series`。

## 自定义流量回放（JSONL，多轮对话）（v0.5.0）

默认 prompt 是合成的固定长度负载；要用真实线上请求做容量验收，传入 `--prompt-file` 即可回放 JSONL 数据集：

```bash
python bench.py --base-url http://127.0.0.1:8000 --model Qwen/Qwen2.5-7B-Instruct \
  --prompt-file examples/replay_sample.jsonl \
  --concurrency 1,4,16 --num-prompts 32 --prompt-style instruct \
  --slo-ttft-ms 150 --slo-tpot-ms 8 \
  --tag replay_tp1_cache_on --out results/replay_tp1_cache_on.json
```

每行一条 JSON 记录，格式二选一：

```jsonl
{"id": "single-1", "prompt": "Explain why p95 tail latency matters."}
{"id": "multi-1", "messages": [{"role": "system", "content": "You are concise."}, {"role": "user", "content": "What is goodput?"}, {"role": "assistant", "content": "SLO-meeting requests per second."}, {"role": "user", "content": "How does it differ from throughput?"}], "max_tokens": 32}
```

- `prompt`：非空字符串，转为一条 `user` 消息；`messages`：非空 OpenAI 聊天消息数组（`role` + `content`，可选 `name`），支持多轮对话回放。
- 可选 `max_tokens`（正整数）按记录覆盖 `--output-tokens`；可选 `id` 仅作追溯。请求按记录顺序循环：第 i 个请求取 `records[i % len(records)]`，闭环与开环一致。
- 启动时校验每一行（非法 JSON、空 messages、非字符串 content、非正 max_tokens 等直接报错并带行号）；输出 JSON 的 `prompt_mode="dataset"`，并写入 `prompt_file` 元数据：`name`、`sha256`、`records`、`multi_turn_records`、`max_tokens_overrides`。schema 升至 `2.3`，旧结果保持兼容。
- `run_all.sh` 设置 `PROMPT_FILE=examples/replay_sample.jsonl` 即可在整个 TP × cache 矩阵中复用同一数据集；`analyze.py` 运行汇总表的 prompt 列会显示 `dataset(N rec, M multi-turn)`，`summary.json` 保留 `prompt_file`。
- 数据集只包含 `messages` 请求体（以及可选的 `tools` / `tool_choice`，见下节），不发送旧版 `functions` / `function_call` 字段；`--input-tokens` 与 `--prompt-style` 在 dataset 模式下不参与构造请求（仅保留在 JSON 元数据中）。

## 工具调用（tool / function calling）回放（v0.9.0）

Agent 类负载的响应是 `delta.tool_calls` 而不是 `delta.content`。v0.9.0 让 JSONL 回放支持记录级 `tools` / `tool_choice`，并把这些响应当作正常成功请求计时与统计：

```bash
python bench.py --base-url http://127.0.0.1:8000 --model Qwen/Qwen2.5-7B-Instruct \
  --prompt-file examples/tool_replay_sample.jsonl \
  --concurrency 1,4,16 --num-prompts 32 --prompt-style instruct \
  --tag tools_tp1_cache_on --out results/tools_tp1_cache_on.json
```

```jsonl
{"id": "tool-1", "prompt": "Use the weather tool to check the forecast for Kunming.", "tools": [{"type": "function", "function": {"name": "get_weather", "description": "Get current weather for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}], "tool_choice": "auto"}
{"id": "tool-2", "messages": [{"role": "user", "content": "Where is order A123?"}], "tools": [{"type": "function", "function": {"name": "lookup_order", "parameters": {"type": "object"}}}], "tool_choice": {"type": "function", "function": {"name": "lookup_order"}}, "max_tokens": 24}
```

- 记录可选 `tools`（非空对象数组，原样透传给 `/v1/chat/completions`）与 `tool_choice`（字符串或对象；出现 `tool_choice` 必须同时有 `tools`，空字符串/其他类型启动时报错并带行号）。`prompt_file` 元数据新增 `tool_records`，分析报告数据集描述变为 `dataset(N rec, M multi-turn, K with tools)`。
- 流式解析同时识别 `delta.content` 与 `delta.tool_calls`：TTFT 在首个有内容的 content 或 tool_call 片段（function `name` 或非空 `arguments`）到达时计时；服务端不返回 `usage` 时按 content 片段 + tool_call 片段近似 token 数；每个成功请求额外记录 `tool_calls`（不同 `index` 个数）与 `finish_reason`。
- 每档新增 `tool_call_requests`（返回 ≥1 个 tool call 的成功请求数）、`tool_call_rate`（÷ 总请求数）、`avg_tool_calls`（成功请求平均 tool call 数，并行多工具会 >1）；纯文本负载恒为 0。`analyze.py` 在存在 tool call 活动时于运行汇总表追加 `tool calls @peak` 列（如 100.0%），无 tool call 的运行保持旧表头。
- 默认只发一次请求（`--max-tool-rounds 1`），不解析 `tool_calls` 回填；多轮工具回路见 v0.10.0，且不解析旧版 `function_call` 字段。`tools/mock_server.py` 在请求带非空 `tools` 且 `tool_choice != "none"` 时按 `max_tokens` 分片流式返回 `delta.tool_calls`（`finish_reason="tool_calls"`），用于 CPU 冒烟；`examples/tool_replay_sample.jsonl` + `make mock-tools` + CI tool-calling 冒烟步骤验证该链路。schema 升至 `2.7`（v0.10.0 升至 `2.8`，v0.11.0 升至 `2.9`）。

## 多轮工具调用回路（tool loop，v0.10.0）

单次 tool-calling 请求只验证“服务端能返回 tool_calls”；真实 Agent 负载在 tool_calls 之后还要把工具结果回填再问一轮。v0.10.0 新增多轮回路：

```bash
python bench.py --base-url http://127.0.0.1:8000 --model Qwen/Qwen2.5-7B-Instruct \
  --prompt-file examples/tool_loop_sample.jsonl --max-tool-rounds 3 \
  --concurrency 1,4 --num-prompts 16 \
  --tag tool_loop_tp1_cache_on --out results/tool_loop_tp1_cache_on.json
```

```jsonl
{"id": "loop-1", "prompt": "What is the weather in Kunming?", "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}], "tool_results": {"get_weather": "{\"city\":\"Kunming\",\"temp_c\":18}"}, "max_tokens": 16}
```

- `--max-tool-rounds N`（默认 1）：单个 prompt 最多发送的 chat-completion 轮数。>1 时，若本轮流式返回了 `tool_calls`，客户端把分片拼成完整调用（`id` / `function.name` / `function.arguments`），追加一条 assistant `tool_calls` 消息与每个调用一条 `role="tool"` 消息（`tool_call_id` 对应），带上原 `tools`/`tool_choice` 再发下一轮；直到某轮没有 tool_calls 或达到 N 轮上限。
- 记录级可选 `tool_results`（对象：工具名 → 字符串内容，必须与 `tools` 同用，否则带行号报错）：按工具名取固定工具输出；未命中时用默认 `{"ok":true}`。`prompt_file` 元数据新增 `tool_result_records`。
- 统计口径：`ttft_ms` 仍是**第一轮首个 token** 的时间；`latency_ms` 为整个回路端到端耗时；`tokens` 为各轮 completion tokens 之和；`tpot_ms = (总耗时 − TTFT) / (总 tokens − 1)`（多轮时包含工具往返间隙，用于端到端视角）；每个请求新增 `rounds`（实际发送的 HTTP 轮数），`tool_calls` 为该请求所有轮次的 tool call 总数。
- 每档新增 `tool_loop_requests`（`rounds > 1` 的成功请求数）与 `avg_rounds`（成功请求平均轮数，默认 1.0）；`tool_call_requests` / `tool_call_rate` / `avg_tool_calls` 仍按全部轮次累计。`analyze.py` 在存在多轮回路时于运行汇总表追加 `rounds @peak` 列，summary 的 `peak` 与顶层 `max_tool_rounds` 保留字段。
- `tools/mock_server.py`（v2.2）收到带 `role="tool"` 消息的请求时改为流式返回普通文本（`finish_reason="length"`），模拟“消费工具结果后给出最终回答”；`examples/tool_loop_sample.jsonl`（2 条：单轮 + 多轮，均带 `tool_results`）+ `make mock-tool-loop` + CI tool-loop 冒烟步骤验证该链路。schema 升至 `2.8`，旧结果保持兼容。

## 工具执行耗时模拟与模型/工具耗时拆分（v0.11.0）

Agent 工具回路里，端到端耗时由模型推理和工具执行共同组成；v0.11.0 允许给每条 JSONL 记录配置工具延迟，或给整轮压测一个默认延迟，用来压测“模型 + 工具往返”的真实回路并区分两部分耗时：

```bash
python bench.py --base-url http://127.0.0.1:8000 --model Qwen/Qwen2.5-7B-Instruct \
  --prompt-file examples/tool_loop_delay_sample.jsonl --max-tool-rounds 2 --tool-delay-ms 10 \
  --concurrency 1,4 --num-prompts 16 \
  --tag tool_delay_tp1_cache_on --out results/tool_delay_tp1_cache_on.json
```

```jsonl
{"id": "delay-1", "prompt": "What is the weather in Kunming?", "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}], "tool_results": {"get_weather": "{\"city\":\"Kunming\",\"temp_c\":18}"}, "tool_delays": {"get_weather": 80}, "max_tokens": 16}
```

- 记录级可选 `tool_delays`（对象：工具名 → 非负毫秒数，必须与 `tools` 同用，否则带行号报错）；`prompt_file` 元数据新增 `tool_delay_records`。CLI `--tool-delay-ms`（默认 0）作为记录未命中时的默认延迟。
- 仅当本轮返回 `tool_calls` 且还要继续下一轮时等待：同一 assistant 消息里的多个 tool call 视为并行执行，本轮等待取这些调用延迟的最大值；按工具名命中 `tool_delays` 优先，否则用 `--tool-delay-ms`。`--max-tool-rounds 1` 或已到轮数上限时不等待。
- 每个成功请求新增 `tool_wait_ms`（所有轮次模拟工具耗时之和，按配置值累计）、`model_latency_ms`（`latency_ms − tool_wait_ms`）与 `model_tpot_ms = (model_latency_ms − TTFT) / (tokens − 1)`；原有 `latency_ms` / `tpot_ms` 仍为端到端口径（含工具等待），保持旧结果兼容。档位新增 `avg_tool_wait_ms`、`avg_model_latency_ms`、`avg_model_tpot_ms`；顶层输出新增 `tool_delay_ms`。
- `analyze.py` 在存在工具等待（`avg_tool_wait_ms > 0`）时于运行汇总表追加 `tool wait @peak` 列（如 `55.0 ms`），summary 的 `peak` 与顶层 `tool_delay_ms` 保留字段；无工具等待的运行保持旧表头。
- `examples/tool_loop_delay_sample.jsonl`（2 条：`get_weather` 80ms + `lookup_order` 30ms）+ `make mock-tool-delay` + CI tool-delay 冒烟步骤验证该链路；mock 4 条请求（2 条各循环 2 次）得到 `avg_rounds=2.00`、`avg_tool_wait_ms=55.0`。schema 升至 `2.9`，旧结果保持兼容。

## 工具延迟抖动与并行/串行执行模式（v0.12.0）

v0.11.0 的模拟工具延迟是固定值，且只按“并行取最大”计算；v0.12.0 让工具延迟与执行语义更接近真实 Agent 回路：

```bash
python bench.py --base-url http://127.0.0.1:8000 --model Qwen/Qwen2.5-7B-Instruct \
  --prompt-file examples/tool_loop_delay_sample.jsonl --max-tool-rounds 2 \
  --tool-delay-jitter-ms 5 --tool-exec-mode sequential --seed 42 \
  --concurrency 1,4 --num-prompts 16 \
  --tag tool_jitter_tp1_cache_on --out results/tool_jitter_tp1_cache_on.json
```

- `bench.py` 新增 `--tool-delay-jitter-ms`（默认 0，>=0 校验）：每个 tool call 的实际延迟为 `max(0, base + Uniform(-jitter, +jitter))`，其中 base 仍按记录 `tool_delays` 优先、否则 `--tool-delay-ms`。抖动由每请求独立 RNG 产生，种子为 `seed * 1_000_003 + request_index * 7919 + 17`，同一 `--seed` 与请求序号复跑结果一致（不依赖并发调度顺序）。
- 新增 `--tool-exec-mode parallel|sequential`（默认 `parallel`）：`parallel` 保持同一 assistant 消息内的多个 tool call 取最大等待（并发执行）；`sequential` 取所有调用等待之和（串行执行）。多个 tool call 同时抖动时按每个调用分别采样后再取 max/sum，不是先取 max 再抖动。
- 顶层输出新增 `tool_delay_jitter_ms`（0 → null）与 `tool_exec_mode`；`analyze.py` summary 的 run 同步保留这两个字段，报告 `tool wait @peak` 列与模型/工具耗时拆分口径不变（`avg_tool_wait_ms` 即抖动后的平均等待）。
- `run_all.sh` 新增 `TOOL_DELAY_JITTER_MS` / `TOOL_EXEC_MODE` / `SEED`（透传 `--seed`）；Makefile 新增 `make mock-tool-jitter`（PORT 18016）；CI 新增 tool-delay jitter sequential 冒烟步骤（PORT 18007）。
- 测试 49 项（Linux 49 passed）：新增串行求和、非法执行模式报错、抖动确定性/区间/非负裁剪断言，报告 summary 元数据断言，以及 jitter+sequential mock 端到端（schema 2.10、按同一 RNG 公式核对平均等待）。schema 升至 `2.10`，旧结果保持兼容。

## 瞬态失败重试与失败分类（v0.13.0）

真实服务在限流、滚动升级或短暂过载时会返回 429/5xx；v0.13.0 增加可选的重试策略，并把失败按类型拆开统计（默认仍不重试，保持旧行为）：

```bash
python bench.py --base-url http://127.0.0.1:8000 --model Qwen/Qwen2.5-7B-Instruct \
  --max-retries 2 --retry-backoff-ms 100 --retry-backoff-max-ms 2000 \
  --concurrency 1,4,16 --num-prompts 32 \
  --tag retry_tp1_cache_on --out results/retry_tp1_cache_on.json
```

- `--max-retries N`（默认 0）：每个 HTTP 轮次最多额外尝试 N 次。只在**尚未收到任何 token** 且失败可重试时重试，覆盖 HTTP 408/429/500/502/503/504 与连接/传输异常；HTTP 4xx（非 408/429）、无 token 流、以及已经流出 token 后的断流不重试，避免重复执行或掩盖协议错误。
- 重试等待为指数退避：第 k 次重试等待 `min(--retry-backoff-max-ms, --retry-backoff-ms × 2^(k-1))`（默认 100ms 起、2000ms 封顶）；多轮工具回路按每轮分别重试，等待计入端到端 `latency_ms` / `model_latency_ms`。
- 每个请求记录 `attempts`（HTTP 发送次数）与 `retries`（额外尝试次数）；成功请求的重试也计入统计，因此重试会降低有效请求速率并抬高延迟，报告以最终成功为准。档位输出新增 `error_kinds`（失败类型 → 次数）、`retried_requests`、`total_retries`、`retry_rate`、`avg_retries`。
- 失败分类取值：`http_429`、`http_timeout`、`http_5xx`、`http_4xx`、`http_other`、`no_tokens`、`timeout`、`connect`、`stream`、`transport`、`other`。`analyze.py` 在存在重试或失败分类时于运行汇总表追加 `retries @peak` 列，并在表后列出 `Failure kinds (...)` 与 `Retry policy (...)`，summary runs 保留 `max_retries` / `retry_backoff_ms` / `retry_backoff_max_ms` 与 `error_breakdown`。
- `tools/mock_server.py`（v2.3）支持 `MOCK_FAIL_COUNT=N` 与前 N 个聊天请求返回 `MOCK_FAIL_STATUS`（默认 429）注入瞬态失败；`make mock-retry`（PORT 18017）与 CI 冒烟覆盖“前两次 429 后恢复成功”和“持续 503 耗尽重试”两条路径。schema 升至 `2.11`，旧结果保持兼容。

## 流完整性与截断检测（v0.14.0）

OpenAI 兼容流正常结束通常同时带 `data: [DONE]` 与 `finish_reason`；如果服务端或代理提前断流，只看“已收到 token”会把半截响应误判为成功。v0.14.0 增加流级完成度跟踪：

```bash
python bench.py --base-url http://127.0.0.1:8000 --model Qwen/Qwen2.5-7B-Instruct \
  --strict-stream --concurrency 1,4 --num-prompts 32 \
  --tag strict_tp1_cache_on --out results/strict_tp1_cache_on.json
```

- 每轮 SSE 解析记录 `done_seen`（是否收到 `[DONE]`）与 `finish_reason`，仅当两者同时出现时判定 `stream_complete=true`；多轮工具回路任一轮不完整即视为整请求不完整。
- 默认不改变旧行为：缺少结束标记但已流出 token 的请求仍按成功统计，但档位新增 `truncated_requests` / `truncated_rate`；`analyze.py` 在存在截断时追加 `truncated @peak` 列与 `Truncated streams (...)` 说明，summary 增加 `truncated_breakdown`。
- `--strict-stream` 开启后，已流出 token 但缺少 `[DONE]` 或 `finish_reason` 的流记为失败：`error_kind="truncated"`，不重试（避免重复执行），计入 `error_kinds` 与错误率；尚未收到 token 的流仍按原有 `no_tokens` 逻辑处理。
- 顶层 JSON 新增 `strict_stream`；schema 升至 `2.12`，旧结果保持兼容。`tools/mock_server.py`（v2.4）支持 `MOCK_TRUNCATE_COUNT=N`，让前 N 个流式请求在输出 token 后省略最终 chunk 与 `[DONE]`；`make mock-truncated`（PORT 18018）与 CI 冒烟覆盖严格模式 3/4 成功、宽松模式 4/4 成功但 `truncated_rate=25%`。
- 测试增至 59 项（Linux 59 passed）：新增截断流汇总、报告 `truncated @peak` 列与 summary `truncated_breakdown`、`one_request` 严格/宽松流完成判定，以及 mock 严格与宽松截断端到端。

## 质量门禁：重试率与截断率（v0.15.0）

v0.13/v0.14 已把重试和截断流变成可观测指标；但“重试后成功”和宽松模式下“截断但仍按成功计”的请求都可能让错误率看起来正常。v0.15.0 把它们纳入 `gate.py`：

```bash
python gate.py --baseline results/base.json --candidate results/cand.json \
  --max-retry-rate 0.05 --max-truncated-rate 0.01 \
  --out results/gate.md --json-out results/gate.json
```

- `--max-retry-rate R`（0–1，可选）：候选任一档 `retry_rate` 超过 R 判失败；按请求中有过至少一次重试的比例计。
- `--max-truncated-rate R`（0–1，可选）：候选任一档 `truncated_rate` 超过 R 判失败；宽松模式下截断但仍成功、严格模式下 `error_kind=truncated` 的请求都计入。
- 未传两个参数时行为不变；一旦启用，候选档缺少对应字段（旧结果）判失败并在 detail 说明需要 bench.py 版本；阈值、检查行、summary `thresholds`/`failures` 与 Markdown 报告同步展示；gate JSON schema 升至 `1.3`。
- 测试增至 60 项（Linux 60 passed）：新增重试率/截断率通过、超限失败、旧结果缺字段失败及 CLI 透传；CI 回归门禁冒烟追加 strict-stream mock 结果的 `--max-error-rate 0.5 --max-retry-rate 0.5 --max-truncated-rate 0.5` 检查。

## 流式 token 间隔（ITL）采样（v0.16.0）

TPOT 是端到端均摊的每 token 耗时，无法反映流式输出中的卡顿/突发；v0.16.0 在 SSE 接收端记录每个 token chunk 的到达时刻，统计真实 token 间隔：

- `_stream_round` 对每个包含 content 或 tool_call 片段的 delta 记录时间戳，同一 HTTP 轮内相邻样本差值写入 `itl_ms`；多轮工具回路按轮累计，不跨工具等待计时；只有 1 个 token 的请求没有间隔样本。
- 成功请求保留 `itl_ms` 样本列表；档位汇总新增 `itl_sample_count`、`itl_p50_ms`、`itl_p95_ms`、`itl_p99_ms`、`itl_max_ms`、`avg_itl_ms`（无样本时为 0/null，旧结果兼容）。顶层 schema 升至 `2.13`。
- `analyze.py` 在任一档存在 ITL 样本时于运行汇总表追加 `ITL p95 @peak` 列；summary 的 `peak` 保留全部 ITL 指标。
- 测试增至 64 项（Linux 64 passed）：新增 ITL 汇总、报告 `ITL p95 @peak` 列与 summary、`one_request` 跨轮累计 ITL、以及 `MOCK_TOKEN_MS=12` 的 mock 端到端（2 个请求 × 5 token → 8 个间隔样本）。
- ITL 来自客户端接收时间，包含事件循环调度与本地网络抖动；一个 SSE chunk 内含多个 token 时按 chunk 计数近似，不能替代服务端逐 token 时间戳。

## ITL 回归门禁：p95 / 最大间隔（v0.17.0）

v0.16.0 已采集流式 token 间隔，v0.17.0 把卡顿纳入 `gate.py` 的可选绝对阈值：

```bash
python gate.py --baseline results/base.json --candidate results/cand.json \
  --max-itl-p95-ms 80 --max-itl-max-ms 500 \
  --out results/gate.md --json-out results/gate.json
```

- `--max-itl-p95-ms MS`（可选）：候选任一档 `itl_p95_ms` 超过阈值判失败；`--max-itl-max-ms MS`（可选）：候选任一档 `itl_max_ms` 超过阈值判失败。
- 未启用时行为不变；启用后旧版结果或只有单 token 的负载缺少 `itl_p95_ms`/`itl_max_ms`（null）会直接判失败，detail 说明需要 bench.py v0.16+ 且每个成功请求至少 2 个输出 token。
- 检查行、Markdown 阈值说明与 `Failures`、JSON `thresholds`/`failures` 同步输出；gate JSON schema 升至 `1.4`（bench schema 仍为 `2.13`）。
- 测试增至 65 项（Linux 65 passed）：新增 ITL p95/max 通过、超限失败、旧结果缺字段失败及 CLI 透传；CI 回归门禁冒烟对 strict-stream mock 结果追加 `--max-itl-p95-ms 100000 --max-itl-max-ms 100000` 的兼容性检查。

## ITL p95 纳入 SLO / goodput（v0.18.0）

TTFT/TPOT 达标不代表流式输出过程不卡顿；v0.18.0 把单请求 ITL p95 纳入 SLO 与 goodput：

```bash
python bench.py --base-url http://127.0.0.1:8000 --model Qwen/Qwen2.5-7B-Instruct \
  --concurrency 1,4,16,64 --num-prompts 32 --prompt-style instruct \
  --slo-ttft-ms 150 --slo-tpot-ms 8 --slo-itl-p95-ms 60 \
  --tag candidate_itl_slo --out results/candidate_itl_slo.json
```

- 成功请求新增 `itl_p95_ms`；`summarize_level` / 时间桶用同一套 `_meets_slo` 判定 TTFT、TPOT 与 ITL p95，任一已启用指标超限即不算达标。
- 档位与顶层新增 `slo_itl_p95_ms`；`slo_attainment`、`goodput_rps` 与时间桶 `slo_attainment` 随更严格的 SLO 变化，`soak` 的 `stability.slo_attainment_min` 和 `gate.py --max-slo-drop-points` / `--min-stability-slo-attainment` 自动反映该口径。
- 启用 `--slo-itl-p95-ms` 时，只有 1 个输出 token 或缺少 ITL 样本的成功请求无法证明流式间隔达标，按未达标处理；未启用（0）时行为不变。
- 报告第 5 节 `SLO limits` 追加 `ITL p95 <= X ms`；bench schema 升至 `2.14`，User-Agent 升至 `llm-serving-bench/2.14`，gate schema 保持 `1.4`。
- 测试增至 66 项（Linux 66 passed）：新增 ITL SLO 达标/超限/无样本判定、`itl_ms` 回退、时间桶与稳定性最小达标率、报告 SLO limits 与 mock 端到端；CI soak 冒烟启用 `SLO_ITL_P95_MS=100000`。

## 工具失败与重试模拟（v0.19.0）

真实 Agent 回路里工具会超时/报错，v0.19.0 在多轮工具回路中加入可复现的工具故障与重试：

```bash
python bench.py --base-url http://127.0.0.1:8000 --model Qwen/Qwen2.5-7B-Instruct \
  --prompt-file examples/tool_loop_delay_sample.jsonl --max-tool-rounds 2 \
  --tool-delay-ms 10 --tool-fail-rate 0.2 --max-tool-retries 2 \
  --tool-retry-backoff-ms 50 --seed 1234 \
  --tag tool_faults --out results/tool_faults.json
```

- `--tool-fail-rate R`（0–1，默认 0）：每次模拟工具尝试独立以概率 R 失败；`--max-tool-retries N`（默认 0）：每个失败调用最多再试 N 次，每次重试前等待固定 `--tool-retry-backoff-ms`（默认 50 ms）；未启用时行为不变。
- 每次尝试都重新采样工具延迟（含 `--tool-delay-jitter-ms`），尝试延迟与重试退避全部计入 `tool_wait_ms`；`--tool-exec-mode parallel|sequential` 对每轮所有调用（含重试）仍取 max 或 sum。
- 重试耗尽后把 `{"error":"tool_failed"}` 作为该调用的 `role=tool` 结果回填并继续下一轮模型请求；工具失败不计入 HTTP/请求失败，请求成功率仍由模型 HTTP 与流完整性决定。
- 请求新增 `tool_attempts`、`tool_retries`、`tool_failed_calls`（耗尽重试的最终失败调用数）、`tool_failed_attempts`（所有失败尝试数）；档位新增同名汇总及 `tool_retry_rate`（重试次数 ÷ 尝试次数）、`tool_failure_rate`（失败尝试 ÷ 尝试次数）；顶层新增 `tool_fail_rate`、`max_tool_retries`、`tool_retry_backoff_ms`。
- 报告在存在工具故障/重试时追加 `tool faults @peak` 列（如 `4 failed / 4 retry`）与 `Tool faults` / `Tool policy` 说明；`run_all.sh` 支持 `TOOL_FAIL_RATE` / `MAX_TOOL_RETRIES` / `TOOL_RETRY_BACKOFF_MS`；Makefile 新增 `mock-tool-fail`，CI 新增对应冒烟。
- schema 升至 `2.15`，User-Agent 升至 `llm-serving-bench/2.15`（gate schema 保持 `1.4`）；测试增至 71 项（Linux 71 passed）。

## 工具故障与重试回归门禁（v0.20.0）

v0.19 让工具失败与重试可观测；v0.20.0 把它们纳入 `gate.py`，防止候选版本在工具负载下故障率或工具等待悄悄变差：

```bash
python gate.py --baseline results/base_tool_faults.json \
  --candidate results/cand_tool_faults.json \
  --max-tool-failure-rate 0.2 --max-tool-retry-rate 0.1 \
  --max-tool-wait-increase-pct 25 \
  --out results/gate.md --json-out results/gate.json
```

- `--max-tool-failure-rate R`（0–1，可选）：候选任一档 `tool_failure_rate`（失败尝试 ÷ 工具尝试）超过 R 判失败。
- `--max-tool-retry-rate R`（0–1，可选）：候选任一档 `tool_retry_rate`（重试次数 ÷ 工具尝试）超过 R 判失败。
- 以上两个工具故障阈值要求候选来自 v0.19+ 且确实有 `tool_attempts > 0` 的工具回路负载；旧结果缺少 `tool_failure_rate`/`tool_retry_rate`，或没有工具尝试的普通负载，都会直接判失败，避免 0 次尝试被当成 0% 故障蒙混过关。
- `--max-tool-wait-increase-pct P`（可选）：候选 `avg_tool_wait_ms` 相对基线涨幅超过 P% 判失败；任一侧缺该字段判失败；基线为 0 ms 且候选同为 0 时通过，候选大于 0 时因无法按百分比比较判失败。
- 报告阈值行与表格追加 `tool failure rate`、`tool retry rate`、`avg tool wait ms` 三行；gate JSON schema 升至 `1.5`，`thresholds` 记录三项新阈值；bench schema 仍为 `2.15`。
- Makefile 新增 `gate-tool-fail`（基于 `make mock-tool-fail` 结果自比并校验三项阈值）；CI 回归门禁冒烟追加工具失败 mock 结果的 `--max-tool-failure-rate 1.0 --max-tool-retry-rate 0.5 --max-tool-wait-increase-pct 100` 兼容性检查；测试增至 72 项（Linux 72 passed）。

## 工具故障预算纳入 SLO/goodput（v0.21.0）

v0.18 的 SLO 只看延迟与 ITL，v0.19 注入工具失败后，即使工具重试耗尽、模型仍礼貌回复，HTTP 请求仍算成功且能拿满 SLO。v0.21.0 增加按请求的工具预算，让 goodput 反映端到端 Agent 成功率：

```bash
python bench.py --base-url http://127.0.0.1:8000 --model Qwen/Qwen2.5-7B-Instruct \
  --prompt-file examples/tool_loop_delay_sample.jsonl --max-tool-rounds 2 \
  --tool-fail-rate 0.2 --max-tool-retries 2 --tool-retry-backoff-ms 50 \
  --slo-max-tool-failed-calls 0 --slo-max-tool-retries 1 \
  --tag tool_budget_slo --out results/tool_budget_slo.json
```

- `--slo-max-tool-failed-calls N`（整数，默认 `-1` 关闭）：单请求重试耗尽的失败工具调用数 `tool_failed_calls` 必须 <= N；`0` 表示不允许任何最终失败的工具调用（有重试但最终成功仍允许）。
- `--slo-max-tool-retries N`（整数，默认 `-1` 关闭）：单请求工具重试次数 `tool_retries` 必须 <= N；`0` 表示不允许任何工具重试。
- 任一项启用即开启 SLO/goodput 统计；请求必须同时满足已启用的 TTFT / TPOT / ITL p95 与工具预算才算达标，任一超限或 HTTP 失败均不计入 `slo_ok`，但仍计入 `slo_attainment` 分母。
- 预算对非工具负载（`tool_failed_calls=0`、`tool_retries=0`）天然满足；只限制工具调用预算时不会额外要求 TTFT/TPOT/ITL 阈值。
- 档位与顶层新增 `slo_max_tool_failed_calls` / `slo_max_tool_retries`；`slo_attainment`、`goodput_rps`、时间桶 `slo_attainment` 与 soak `stability.slo_attainment_min` 同步按新口径计算；现有 `gate.py --max-slo-drop-points` / `--min-stability-slo-attainment` 自动生效。
- 报告第 5 节 `SLO limits` 追加 `tool failed calls <= N`、`tool retries <= N`；`run_all.sh` 支持 `SLO_MAX_TOOL_FAILED_CALLS` / `SLO_MAX_TOOL_RETRIES`（默认 -1 关闭）；Makefile 新增 `mock-tool-slo`，CI 新增对应冒烟。v0.29.0 起可叠加 `--slo-tool-limit TOOL:METRIC=VALUE` 做按工具预算。
- bench schema 升至 `2.16`，User-Agent 升至 `llm-serving-bench/2.16`（gate schema 仍为 `1.5`）；测试增至 73 项（Linux 73 passed）。

## 工具超时与按工具故障策略（v0.22.0）

真实 Agent 的工具故障不是全局同概率的：查天气可能超时，查订单则稳定；v0.22.0 支持按工具名覆盖失败率与每次尝试的超时预算，并把超时纳入可观测与门禁：

```jsonl
{"id": "weather", "prompt": "Weather in Kunming?", "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}], "tool_results": {"get_weather": "{\"ok\":true}"}, "tool_delays": {"get_weather": 80}, "tool_policies": {"get_weather": {"timeout_ms": 50, "fail_rate": 0}}}
```

```bash
python bench.py --base-url http://127.0.0.1:8000 --model Qwen/Qwen2.5-7B-Instruct \
  --prompt-file examples/tool_timeout_policy_sample.jsonl --max-tool-rounds 2 \
  --tool-timeout-ms 100 --max-tool-retries 1 --tool-retry-backoff-ms 0 \
  --tag tool_timeout --out results/tool_timeout.json
python gate.py --baseline results/base_timeout.json --candidate results/cand_timeout.json \
  --max-tool-timeout-rate 0.3 --out results/gate.md --json-out results/gate.json
```

- JSONL 记录可选 `tool_policies`（必须同时有 `tools`）：对象键为工具名（非空字符串），值为 `{"fail_rate": 0–1, "timeout_ms": >=0}`，两个字段均可单独出现；未知键、越界值、布尔/字符串等非法类型会在启动时报错并带行号。`timeout_ms=0` 表示该工具关闭超时（覆盖全局预算）。
- `--tool-timeout-ms MS`（默认 `0` 关闭）：全局每次工具尝试的延迟预算；每次尝试先按 `tool_delays` / `--tool-delay-ms` 与 `--tool-delay-jitter-ms` 采样延迟，若采样值 > 生效预算，则该次尝试记为 `timeout` 失败且只计预算时间等待（真实调用会在截止时刻被放弃），不再叠加完整延迟；未超时的尝试再按生效 `fail_rate` 注入随机业务失败。
- 生效策略：`fail_rate` 优先取 `tool_policies[name].fail_rate`，否则取 `--tool-fail-rate`；`timeout_ms` 优先取 `tool_policies[name].timeout_ms`，否则取 `--tool-timeout-ms`。超时与业务失败共用 `--max-tool-retries` 和 `--tool-retry-backoff-ms`；重试耗尽后超时回填 `{"error":"tool_timeout"}`，业务失败回填 `{"error":"tool_failed"}`。
- 请求新增 `tool_timeout_attempts`（超时尝试数）与 `tool_timeout_calls`（最终以超时结束的失败调用数）；档位新增同名汇总与 `tool_timeout_rate`（超时尝试 ÷ 工具尝试，`tool_attempts=0` 时为 0）；超时也计入 `tool_failed_attempts` / `tool_failed_calls`，因此现有 `--max-tool-failure-rate`、`--slo-max-tool-failed-calls` 同样覆盖超时。
- 顶层新增 `tool_timeout_ms`（未启用为 null），`prompt_file` 元数据新增 `tool_policy_records`；`analyze.py` 在汇总表与说明中显示 `N failed (M timeout) / R retry`、`timeout X%` 与 `timeout_ms` 策略。
- `gate.py` 新增 `--max-tool-timeout-rate R`（0–1，可选）：候选任一档 `tool_timeout_rate` 超过 R 判失败；旧候选缺少该字段（提示需 bench.py v0.22+）或 `tool_attempts=0` 直接判失败。报告阈值行、表格与 JSON `thresholds` 同步输出，gate schema 升至 `1.6`。
- `run_all.sh` 支持 `TOOL_TIMEOUT_MS`；Makefile 新增 `mock-tool-timeout`（PORT 18022）与 `gate-tool-timeout`；示例 `examples/tool_timeout_policy_sample.jsonl`（get_weather 预算 50ms、延迟 80ms；lookup_order 预算 100ms、延迟 30ms）用于 mock 与 CI：4 个请求共 6 次尝试、2 次重试、2 个最终超时调用、`tool_timeout_rate=66.7%`、`avg_tool_wait_ms=65ms`。
- bench schema 升至 `2.17`，User-Agent 升至 `llm-serving-bench/2.17`；测试增至 79 项（Linux 79 passed）。

## 按工具重试与退避策略（v0.23.0）

v0.22.0 让每个工具可独立设置失败率与超时，但重试次数与退避仍共用全局。v0.23.0 让 `tool_policies` 可按工具覆盖重试预算，用于模拟“查天气允许重试两次、查订单直接失败不重试”这类异构 Agent 工具链：

```jsonl
{"id": "retry-weather", "prompt": "Weather in Kunming?", "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}], "tool_results": {"get_weather": "{\"ok\":true}"}, "tool_delays": {"get_weather": 10}, "tool_policies": {"get_weather": {"fail_rate": 1.0, "max_retries": 2, "retry_backoff_ms": 25}}}
```

```bash
python bench.py --base-url http://127.0.0.1:8000 --model Qwen/Qwen2.5-7B-Instruct \
  --prompt-file examples/tool_retry_policy_sample.jsonl --max-tool-rounds 2 \
  --max-tool-retries 2 --tool-retry-backoff-ms 5 \
  --tag tool_retry_policy --out results/tool_retry_policy.json
python gate.py --baseline results/base_retry.json --candidate results/cand_retry.json \
  --max-tool-failure-rate 1.0 --max-tool-retry-rate 0.5 \
  --max-tool-wait-increase-pct 0 --out results/gate.md --json-out results/gate.json
```

- JSONL 记录可选 `tool_policies`（必须同时有 `tools`）新增两个可选字段：`max_retries`（>=0 整数）与 `retry_backoff_ms`（>=0 数值），可与 `fail_rate`、`timeout_ms` 任意组合；未知键、负值、布尔、`max_retries` 非整数等在启动时报错并带行号。
- 生效策略：每个工具按名取 `fail_rate`、`timeout_ms`、`max_retries`、`retry_backoff_ms`，未设置则回退全局 `--tool-fail-rate` / `--tool-timeout-ms` / `--max-tool-retries` / `--tool-retry-backoff-ms`。`max_retries=0` 为单个工具关闭重试（优先于全局 `--max-tool-retries`），`retry_backoff_ms=0` 关闭该工具的重试等待。
- 重试与退避对业务失败和超时失败同时生效；每次尝试仍重新采样延迟（含抖动），重试退避与尝试延迟都计入该调用的 `wait_ms`，并汇总到请求/档位的 `tool_wait_ms`、`avg_tool_wait_ms`、`tool_attempts`、`tool_retries`、`tool_failed_calls`、`tool_failed_attempts` 与 `tool_timeout_*`。
- `prompt_file` 元数据新增 `tool_policy_rules`（所有记录的策略规则总数）与 `tool_policy_keys`（`fail_rate`/`timeout_ms`/`max_retries`/`retry_backoff_ms` 各被多少条规则使用）；`analyze.py` notes 追加 `- Per-tool policies (tag): N rule(s) across M record(s) (fail_rate=..., max_retries=..., retry_backoff_ms=...)`（仅列出非零字段），summary 原样保留 `prompt_file` 元数据。
- 示例 `examples/tool_retry_policy_sample.jsonl`：`get_weather`（延迟 10ms，`fail_rate=1`，`max_retries=2`，`retry_backoff_ms=25`）单请求 3 次尝试、80ms 等待；`lookup_order`（延迟 20ms，`fail_rate=1`，`max_retries=0`）单次尝试、20ms 等待，即使全局 `--max-tool-retries 2`。4 个请求在 mock 下合计 8 次尝试、4 次重试、4 个最终失败调用、`tool_retry_rate=50%`、`tool_failure_rate=100%`、`avg_tool_wait_ms=50ms`。
- `make mock-tool-retry-policy`（PORT 18023）与 `make gate-tool-retry-policy`；CI 新增 tool-retry-policy 冒烟（PORT 18014）与门禁检查（`--max-tool-failure-rate 1.0 --max-tool-retry-rate 0.5 --max-tool-wait-increase-pct 0`）。
- bench schema 升至 `2.18`，User-Agent 升至 `llm-serving-bench/2.18`（gate schema 保持 `1.6`）；测试增至 84 项（Linux 84 passed）。

## SLO 失败原因回归门禁（v0.31.0）

v0.30.0 能报告“哪条 SLO 约束失败了多少次”，但 `gate.py` 还不能据此卡回归；v0.31.0 把失败原因计数接入回归门禁，可针对特定失败原因设候选上限：

```bash
python gate.py --baseline results/base.json --candidate results/cand.json \
  --slo-fail-limit ttft_ms=0.05 \
  --slo-fail-limit request_failed=0 \
  --slo-fail-limit 'tool[get_weather].max_call_wait_ms=0.1'
```

- `--slo-fail-limit REASON=RATE`（可重复，`RATE` 为 0–1 的概率上限）：`REASON` 支持 `ttft_ms`、`tpot_ms`、`itl_p95_ms`、`tool_failed_calls`、`tool_retries`、`tool_stats`、`request_failed`，或 `tool[TOOL].METRIC`（`METRIC` 为 `failed_calls`/`retries`/`timeout_calls`/`deadline_calls`/`max_call_wait_ms`）。校验格式、未知原因/指标、空工具名、非数值、NaN/inf、超出 0–1 与重复原因，非法参数退出码 1。
- 判定：每档计算候选 `slo_fail_counts[REASON] / n`（该原因未出现在计数器按 0 计），超过阈值判失败；基线带同名字段时输出基线与百分点 delta。候选缺少 `slo_fail_counts`（旧版或未启用 SLO）或 `n <= 0` 直接判失败并提示原因。检查指标名为 `slo_fail[REASON]`。
- 输出：Markdown 阈值行追加 `SLO failure rates: ...`，检查表按百分比展示并给出 `SLO failure ...` 标签，失败明细同步输出；JSON `thresholds.slo_failure_limits` 保存解析结果。
- `make gate-tool-slo` 对 `results/mock-tool-slo` 自检（`request_failed=0`、`tool[get_weather].max_call_wait_ms=0`），CI 门禁冒烟同步执行。
- gate schema 升至 `1.10`（bench schema 保持 `2.24`）；测试增至 102 项（Linux 102 passed）。

## SLO 失败原因归因（v0.30.0）

v0.29.0 只能看到 `slo_attainment` 和一堆 limits，不达标时不知道是哪条约束拖累；v0.30.0 在档位级记录失败原因计数，并在报告的 SLO 表直接标出：

- 新增字段：`bench.py` 档位 JSON 的 `slo_fail_counts`（`dict[str, int]`，键按字母序稳定输出）；未启用 SLO 时为 `null`；启用且全部达标时为 `{}`。
- 失败键：`ttft_ms`、`tpot_ms`、`itl_p95_ms`、`tool_failed_calls`、`tool_retries`、`tool_stats`（启用按工具预算但请求缺 `tool_stats` 或结构非法）、`tool[TOOL].METRIC`（请求调用了该工具但字段缺失/非法或超限）、`request_failed`（HTTP 失败请求）。
- 计数口径：分母为全部请求；`request_failed` 记失败请求数，其余记命中该失败条件的成功请求数；同一请求可同时命中多个条件，因此失败键计数之和可以大于未达标请求数。`slo_fail_counts` 不改变 `slo_ok` / `slo_attainment` / `goodput_rps` 的判定。
- 报告：第 5 节 SLO 表新增 `Failure attribution` 列，按次数降序（同次数按名称）输出 `key=N`，无失败或旧结果缺字段显示 `-`；`summary.json` 的 `peak` 保留 `slo_fail_counts`。
- bench schema 升至 `2.24`，User-Agent 升至 `llm-serving-bench/2.24`（gate schema 保持 `1.9`）；测试增至 101 项（Linux 101 passed）。

## 按工具 SLO 预算（v0.29.0）

v0.21.0 的 SLO 只能对整请求汇总的 `tool_failed_calls` / `tool_retries` 设预算，无法单独约束某个关键工具；v0.29.0 把 v0.28.0 的 `max_call_wait_ms` 与按工具计数接入 SLO/goodput：

```bash
python bench.py --base-url http://127.0.0.1:8000 --model Qwen/Qwen2.5-7B-Instruct \
  --prompt-file examples/tool_loop_delay_sample.jsonl --max-tool-rounds 2 \
  --tool-fail-rate 1 --max-tool-retries 1 --tool-retry-backoff-ms 0 \
  --slo-tool-limit get_weather:max_call_wait_ms=160 \
  --slo-tool-limit lookup_order:max_call_wait_ms=60 \
  --tag tool_slo_per_tool --out results/tool_slo_per_tool.json
```

- `--slo-tool-limit TOOL:METRIC=VALUE`（可重复，默认不启用）：`METRIC` 支持 `failed_calls`、`retries`、`timeout_calls`、`deadline_calls`（`VALUE` 为非负整数）与 `max_call_wait_ms`（有限且 `>=0` 的毫秒值）；校验空工具名、缺 `:`/`=`、未知指标、负值、count 指标非整数、NaN/inf 与重复 `TOOL:METRIC`，非法参数启动时报错。
- 判定：启用后请求必须带 `tool_stats`（v0.26+；旧结果缺该字段直接不达标）；每个 limit 若请求未调用该工具则跳过（视为通过），否则读取该工具对应字段（必须存在、非布尔且有限）：count 指标按 `int(value) > int(limit)` 判超限，等待指标按 `value > limit` 判超限；多条 limit 与已有 TTFT/TPOT/ITL/整请求工具预算须全部满足才算 `slo_ok`。
- 输出：档位/顶层 JSON 与 `summary.json` 的 run 增加 `slo_tool_limits`（list of `{tool, metric, limit}`，未配置为 `null`）；报告第 5 节 `SLO limits` 追加 `tool[get_weather].max_call_wait_ms <= 160 ms`、`tool[lookup_order].failed_calls <= 0` 形式；时间桶 `slo_attainment` 与 soak `stability.slo_attainment_min` 沿用同一判定。
- `run_all.sh` 新增 `SLO_TOOL_LIMITS`（空格分隔多个 spec，转成多个 `--slo-tool-limit`）；`make mock-tool-slo` 与 CI tool-slo 冒烟启用 `get_weather:max_call_wait_ms=160`、`lookup_order:max_call_wait_ms=60`（与 1 次重试刚好匹配 2×80ms / 2×30ms）。
- bench schema 升至 `2.23`，User-Agent 升至 `llm-serving-bench/2.23`（gate schema 保持 `1.9`）；测试增至 100 项（Linux 100 passed）。

## 按工具等待统计与延迟门禁（v0.28.0）

v0.26.0 的 `tool_breakdown` 只记录每个工具的累计等待 `total_wait_ms`；v0.28.0 进一步给出单次调用层面的等待均值与峰值，并允许在门禁里按工具卡毫秒预算：

- 新增字段：每个工具在请求级 `tool_stats` 与档位 `tool_breakdown` 中新增 `avg_wait_ms`（`total_wait_ms / calls`，1 位小数）与 `max_call_wait_ms`（该工具所有逻辑调用中单次等待最大值；一次逻辑调用的等待包含其重试、退避与 deadline 截断等待）。`calls=0` 时均为 `0.0`。
- 报告：`Per-tool stats` 在原有累计等待后追加 `(avg 30.0 ms, max 30.0 ms)`；旧结果缺 `avg_wait_ms` 时按累计值回退计算，缺 `max_call_wait_ms` 时省略 max 段。
- 门禁：`--tool-limit TOOL:METRIC=VALUE` 的 `METRIC` 扩展支持 `avg_wait_ms` 与 `max_call_wait_ms`，`VALUE` 为 `>=0` 的毫秒上限（原有 `failure_rate` / `retry_rate` / `timeout_rate` / `deadline_rate` 仍为 0–1）：

```bash
python gate.py --baseline results/base.json --candidate results/cand.json \
  --tool-limit get_weather:avg_wait_ms=50 \
  --tool-limit lookup_order:max_call_wait_ms=80
```

- 校验：候选缺 `tool_breakdown`、缺指定工具或该工具 `calls=0` 判失败；`avg_wait_ms` 可对旧拆分按 `total_wait_ms / calls` 回退计算，`max_call_wait_ms` 缺失（v0.26/v0.27 结果）判失败并提示需 bench.py v0.28+；负值或非数值参数在加载阶段报错。
- 输出：Markdown 表格行如 `tool[get_weather].avg_wait_ms`，阈值行 `per-tool limits` 对毫秒上限显示 `<= 50.0 ms`；JSON `thresholds.tool_limits` 保存原始数值；bench schema 升至 `2.22`、User-Agent 升至 `llm-serving-bench/2.22`，gate schema 升至 `1.9`。
- `make gate-tool-deadline` 与 CI 的 deadline 门禁检查追加 `get_weather:avg_wait_ms=30` 与 `lookup_order:max_call_wait_ms=40`；测试增至 99 项（Linux 99 passed）。

## 按工具回归门禁（v0.27.0）

v0.26.0 已把工具指标拆到每个工具；v0.27.0 把这些拆分接入 `gate.py`，可为关键工具单独设置候选速率上限：

```bash
python gate.py --baseline results/base.json --candidate results/cand.json \
  --tool-limit get_weather:deadline_rate=0.5 \
  --tool-limit lookup_order:failure_rate=0.25
```

- 格式：`TOOL:METRIC=RATE`，可重复；`METRIC` 支持 `failure_rate`（`failed_attempts/attempts`）、`retry_rate`（`retries/attempts`）、`timeout_rate`（`timeout_attempts/attempts`）、`deadline_rate`（`deadline_calls/attempts`）；`RATE` 必须在 0–1。
- 逐档检查候选绝对上限；基线若也有同名工具拆分则同时记录 delta。候选缺少 `tool_breakdown`（旧结果）、缺少指定工具或该工具 `attempts=0` 均判失败。
- 非法格式、未知指标、越界/非数值、空工具名或重复 `TOOL:METRIC` 在加载阶段报错并返回退出码 1。
- Markdown 阈值行追加 `per-tool limits: ...`，表格显示 `tool[get_weather].deadline_rate` 等行；JSON `thresholds.tool_limits` 保存解析后的 `{tool, metric, threshold}` 列表；gate schema 升至 `1.8`（bench schema 保持 `2.21`）。
- `make gate-tool-deadline` 与 CI 的 deadline 门禁检查均启用 `get_weather:deadline_rate=0.5`、`lookup_order:deadline_rate=0.5`；测试增至 97 项（Linux 97 passed）。

## 按工具维度统计（v0.26.0）

v0.19.0–v0.25.0 的工具指标都是跨工具聚合值；v0.26.0 在请求和档位结果中保留按工具名的拆分，便于定位是哪个工具在拖慢或失败（例如查天气反复超时、查订单直接业务失败）：

```bash
make mock-tool-deadline
# 报告 notes 新增：
# - Per-tool stats (mock_tool_deadline_tp1_cache_on c=1): get_weather: 2 calls / 4 attempts /
#   2 retry / 2 failed (2 deadline) / 60.0 ms wait; lookup_order: 2 calls / 4 attempts /
#   2 retry / 2 failed (2 deadline) / 80.0 ms wait
```

- 请求结果新增 `tool_stats`：对象键为工具名，值为固定字段 `calls`（调用次数）、`attempts`（总尝试次数）、`retries`（总重试次数）、`failed_calls`（最终失败调用数）、`failed_attempts`（失败尝试数）、`timeout_calls` / `timeout_attempts`（单次超时调用/尝试）、`deadline_calls` / `deadline_attempts`（总 deadline 调用/尝试）、`total_wait_ms`（该工具所有调用各自等待的累计值）。
- 档位结果新增 `tool_breakdown`：只汇总成功请求（与 `tool_attempts` 等既有指标口径一致），按工具名累加上述整数字段，`total_wait_ms` 保留 1 位小数；旧结果没有 `tool_stats` 时该字段为空对象 `{}`，不影响旧指标。
- `analyze.py` 在存在 `tool_breakdown` 时追加 `Per-tool stats (tag c=N): ...` 说明行，包含每个工具的 calls / attempts / retry / failed（带 timeout、deadline 细分）/ 累计等待；summary 的 `peak` 保留 `tool_breakdown`。
- 注意：`total_wait_ms` 是每个调用 `wait_ms` 的累计值；并行执行同一轮多个调用时，它与档位 `avg_tool_wait_ms` / `tool_wait_ms`（按轮取 max 或 sum）口径不同，不能直接当作端到端墙钟耗时。
- bench schema 升至 `2.21`，User-Agent 升至 `llm-serving-bench/2.21`（gate schema 保持 `1.7`）；测试增至 96 项（Linux 96 passed）。

## 工具调用总 deadline 与 deadline 门禁（v0.25.0）

v0.22.0 的超时预算只约束单次尝试；v0.25.0 新增按调用计的总 deadline，把尝试延迟、单次超时等待与重试退避合并计量，预算耗尽后不再继续重试，用于模拟真实 Agent 的调用级超时止损：

```jsonl
{"id": "deadline-weather", "prompt": "Weather in Kunming?", "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}], "tool_results": {"get_weather": "{\"ok\":true}"}, "tool_delays": {"get_weather": 15}, "tool_policies": {"get_weather": {"fail_rate": 1.0}}}
{"id": "deadline-order", "messages": [{"role": "user", "content": "Where is order A123?"}], "tools": [{"type": "function", "function": {"name": "lookup_order", "parameters": {"type": "object"}}}], "tool_results": {"lookup_order": "{\"ok\":true}"}, "tool_delays": {"lookup_order": 10}, "tool_policies": {"lookup_order": {"fail_rate": 1.0, "deadline_ms": 40, "max_retries": 2, "retry_backoff_ms": 15}}}
```

```bash
python bench.py --base-url http://127.0.0.1:8000 --model Qwen/Qwen2.5-7B-Instruct \
  --prompt-file examples/tool_deadline_sample.jsonl --max-tool-rounds 2 \
  --max-tool-retries 3 --tool-retry-backoff-ms 10 --tool-deadline-ms 30 \
  --tag tool_deadline --out results/tool_deadline.json
```

- CLI 新增 `--tool-deadline-ms MS`（默认 `0` 关闭，必须 >=0）；JSONL `tool_policies` 新增可选 `deadline_ms`（>=0 数值，0 为该工具关闭 deadline，未设置回退全局）；非法类型/负值/布尔等带行号报错。
- 语义：每个工具调用维护 `call_wait`（尝试延迟 + 超时等待 + 重试退避）。每次尝试可用等待为 `min(单次 timeout_ms, 剩余 deadline)`；采样延迟超过它时，若由 deadline 约束则记为 `kind=deadline`（计入 `deadline_attempts`），否则仍记为 `kind=timeout`（计入 `timeout_attempts`）。业务失败后若下一次退避等待 >= 剩余 deadline，则把等待截到剩余预算并直接以 `kind=deadline` 结束，不再发起新尝试。`deadline` 调用不计入 `timed_out` / `timeout_calls`，与单次超时区分。
- 请求新增 `tool_deadline_attempts` / `tool_deadline_calls`，档位新增同名汇总与 `tool_deadline_rate = tool_deadline_calls / tool_attempts`；顶层新增 `tool_deadline_ms`；`prompt_file.tool_policy_keys` 增加 `deadline_ms` 计数；`analyze.py` 在工具故障列/说明追加 deadline（`N failed (M deadline) / R retry`、`D deadline calls, deadline X%`），`Tool policy` 追加 `deadline_ms`，summary 保留新字段。
- `gate.py` 新增 `--max-tool-deadline-rate R`（0–1，可选）：候选任一档 `tool_deadline_rate` 超过 R 判失败；旧候选缺少该字段（提示需 bench.py v0.25+）或 `tool_attempts=0` 直接判失败。gate schema 升至 `1.7`。
- 示例 `examples/tool_deadline_sample.jsonl`：`get_weather`（延迟 15ms、`fail_rate=1`、继承全局 deadline=30ms/max_retries=3/backoff=10ms）第 1 次 15ms 失败 + 10ms 退避后，第 2 次仅剩 5ms 被 deadline 截断，共等待 30ms；`lookup_order`（延迟 10ms、`fail_rate=1`、覆盖 `deadline_ms=40`、`max_retries=2`、`retry_backoff_ms=15`）两次尝试 20ms + 退避 15ms 后剩 5ms，被退避耗尽而结束，共 40ms。4 个 mock 请求合计 8 次尝试、4 次重试、4 个失败调用、`tool_deadline_attempts=2`、`tool_deadline_calls=4`、`tool_deadline_rate=50%`、`tool_failure_rate=100%`、`tool_retry_rate=50%`、`avg_tool_wait_ms=35ms`。
- `make mock-tool-deadline`（PORT 18025）与 `make gate-tool-deadline`；CI 新增 tool-deadline 冒烟（PORT 18016）与门禁检查（`--max-tool-failure-rate 1.0 --max-tool-retry-rate 0.5 --max-tool-deadline-rate 0.5 --max-tool-wait-increase-pct 0`）。
- bench schema 升至 `2.20`，User-Agent 升至 `llm-serving-bench/2.20`（gate schema 升至 `1.7`）；测试增至 95 项（Linux 95 passed）。

## 工具指数退避与退避上限（v0.24.0）

v0.23.0 让每个工具可独立覆盖重试次数与固定退避；v0.24.0 进一步支持固定 / 指数两种退避形状和指数上限，用于模拟真实 Agent 的退避重试节奏（第 1 次失败等 base，第 2 次等 2×base，依此类推，超过上限则截断）：

```jsonl
{"id": "exp-weather", "prompt": "Weather in Kunming?", "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}], "tool_results": {"get_weather": "{\"ok\":true}"}, "tool_delays": {"get_weather": 5}, "tool_policies": {"get_weather": {"fail_rate": 1.0}}}
```

```bash
python bench.py --base-url http://127.0.0.1:8000 --model Qwen/Qwen2.5-7B-Instruct \
  --prompt-file examples/tool_exp_backoff_sample.jsonl --max-tool-rounds 2 \
  --max-tool-retries 3 --tool-retry-backoff-ms 10 \
  --tool-retry-backoff-mode exponential --tool-retry-backoff-max-ms 25 \
  --tag tool_exp_backoff --out results/tool_exp_backoff.json
```

- CLI 新增 `--tool-retry-backoff-mode {fixed,exponential}`（默认 `fixed`，保持旧行为）与 `--tool-retry-backoff-max-ms MS`（默认 `2000`，仅指数模式生效）。指数模式要求 `max >= base`；固定模式仍每次失败等待固定 `base`，不受上限影响。
- JSONL `tool_policies` 新增可选字段 `retry_backoff_mode`（`fixed` / `exponential`）与 `retry_backoff_max_ms`（>=0 数值）；按工具覆盖全局模式、基准与上限，未设置回退全局 CLI；非法模式、负值、布尔或字符串等带行号报错。
- 指数退避：第 `k` 次失败（1-based）后的重试等待为 `min(retry_backoff_max_ms, retry_backoff_ms × 2^(k-1))`；业务失败与超时失败共用生效模式/基准/上限；尝试延迟与退避都计入调用 `wait_ms`，并汇总到 `tool_wait_ms` / `avg_tool_wait_ms` / `tool_attempts` / `tool_retries` 等既有指标。
- 顶层输出新增 `tool_retry_backoff_mode`、`tool_retry_backoff_max_ms`；`prompt_file.tool_policy_keys` 增加这两个字段的规则计数；`analyze.py` 在指数模式时把 `Tool policy` 行显示为 `retry_backoff=10.0 ms (exponential, max=25.0 ms)`，固定模式保持旧文本；summary 保留新字段。
- 示例 `examples/tool_exp_backoff_sample.jsonl`：`get_weather` 延迟 5ms、`fail_rate=1`、继承全局重试 3 次与指数退避 base=10/max=25ms（4 次尝试，等待 4×5 + 10 + 20 + 25 = 75ms）；`lookup_order` 延迟 10ms、`fail_rate=1`、覆盖 `max_retries=2` 与固定退避 15ms（3 次尝试，等待 3×10 + 2×15 = 60ms）。4 个 mock 请求合计 14 次尝试、10 次重试、4 个失败调用、`tool_retry_rate=71.43%`、`tool_failure_rate=100%`、`avg_tool_wait_ms=67.5ms`。
- `make mock-tool-exp-backoff`（PORT 18024）与 `make gate-tool-exp-backoff`；CI 新增 tool-exp-backoff 冒烟（PORT 18015）与门禁检查（`--max-tool-failure-rate 1.0 --max-tool-retry-rate 0.75 --max-tool-wait-increase-pct 0`）。
- bench schema 升至 `2.19`，User-Agent 升至 `llm-serving-bench/2.19`（gate schema 保持 `1.6`）；测试增至 89 项（Linux 89 passed）。

## 生产验收：SLO goodput 与回归门禁（v0.3.0）

### 1) 带 SLO 的压测与 goodput

给 `bench.py` 传入 `--slo-ttft-ms`、`--slo-tpot-ms`、`--slo-itl-p95-ms`（0 表示不启用）和/或工具预算 `--slo-max-tool-failed-calls`、`--slo-max-tool-retries`（-1 表示不启用；启用的指标与预算全部满足才算达标）：

```bash
python bench.py --base-url http://127.0.0.1:8000 --model Qwen/Qwen2.5-7B-Instruct \
  --concurrency 1,4,16,64 --num-prompts 32 --prompt-style instruct \
  --slo-ttft-ms 150 --slo-tpot-ms 8 \
  --tag baseline --out results/baseline.json
```

- `slo_attainment` = 达标请求数 ÷ 全部请求数（失败请求计入分母）
- `goodput_rps` = 达标成功请求数 ÷ 压测墙钟秒数
- 结果写入每个并发档的 JSON，`analyze.py` 会自动增加 `SLO attain @peak`、`goodput rps @peak` 列与可选的第 5 节 `SLO attainment & goodput` 表。

### 2) 基线回归门禁 `gate.py`

同一模型、同一负载模式与 prompt/并发或请求率/输出配置下，用候选结果和基线逐档位对比（闭环 `c=<n>` / 开环 `r=<n>rps`）：

```bash
python gate.py --baseline results/baseline.json --candidate results/candidate.json \
  --max-tps-drop-pct 10 --max-ttft-increase-pct 20 --max-tpot-increase-pct 20 \
  --max-error-rate 0.01 --max-slo-drop-points 5 \
  --out results/gate.md --json-out results/gate.json
```

- 检查项：output tok/s 跌幅、TTFT p95 涨幅、TPOT p95 涨幅、候选错误率上限；两边都有 SLO 数据时再检查 SLO 达成率跌幅（百分点）。
- 任一共通档位有指标超阈值，或某侧缺少另一侧存在的档位，门禁失败（`--allow-missing` 可只对候选侧覆盖缺口放行）。闭环结果按并发档匹配，开环结果按目标请求率档位匹配。
- 退出码：`0` 通过，`2` 回归/覆盖失败，`1` 输入文件错误；可直接接入 CI 或上线前检查。
- `run_all.sh` 也支持自动门禁：设置 `GATE_BASELINE=/path/baseline.json` 后，矩阵与报告结束后自动拿候选档 `tp1_cache_on.json` 跑门禁（可用 `GATE_CANDIDATE` 指定候选文件），退出码沿用 gate 语义。

## 本地 Windows + WSL 单卡（RTX 5060 Laptop 8GB 已跑通）

本机 Docker Engine 跑在 WSL Ubuntu 里，`docker info` 只有 `runc`，**没有 NVIDIA container runtime**，所以 `docker run --gpus all` 不可用；但 WSL 原生已经能直接用 CUDA：

- WSL：Ubuntu 24.04，`nvidia-smi` 正常，PyTorch `2.15.0+cu132` `torch.cuda.is_available() == True`
- WSL 内已装 vLLM `0.34.0`，模型目录 `/root/models/qwen2.5-0.5b-instruct`
- 本地 Ollama：直连实例 `http://127.0.0.1:11435/v1`（`11434` 经代理，压测统一用 11435）

```powershell
# 1) 本地 Ollama 单点压测（Windows 侧直接跑 bench.py）
python bench.py --base-url http://127.0.0.1:11435/v1 --model qwen2.5:0.5b `
  --concurrency 1,2,4 --num-prompts 6 --input-tokens 256 --output-tokens 64 `
  --warmup 2 --timeout 180 --tag local_ollama_qwen25_05b `
  --out results\local\local_ollama_qwen25_05b.json

# 2) WSL 原生 vLLM 默认 CUDA Graph（GPU 独占时用；首次捕获约 170s）
wsl -e bash -lc "exec vllm serve /root/models/qwen2.5-0.5b-instruct --served-model-name qwen2.5-0.5b-instruct --host 0.0.0.0 --port 8010 --max-model-len 2048 --gpu-memory-utilization 0.55 --max-num-seqs 8"
python bench.py --base-url http://127.0.0.1:8010/v1 --model qwen2.5-0.5b-instruct `
  --concurrency 1,2,4 --num-prompts 6 --input-tokens 256 --output-tokens 64 `
  --warmup 2 --timeout 60 --tag local_vllm_cudagraph_qwen25_05b `
  --out results\local_vllm_clean_cudagraph\local_vllm_cudagraph_qwen25_05b.json
python analyze.py results\local_vllm_clean_cudagraph --out results\local_vllm_clean_cudagraph\report.md --json-out results\local_vllm_clean_cudagraph\summary.json
```

**已跑通的独占 GPU 压测结果**（qwen2.5 0.5B，`--concurrency 1,2,4 --num-prompts 6 --input-tokens 256 --output-tokens 64`，0% 错误）：

| 路径 | 峰值 output tok/s | 并发 | TTFT p95 | TPOT p50 | 结果目录 |
|---|---:|---:|---:|---:|---|
| 本地 Ollama `qwen2.5:0.5b` | 279.9 | c=2 | 151.5 ms | 3.1 ms | `results\local\` |
| WSL vLLM **CUDA Graph**（默认） | 254.9 | c=4 | 108.8 ms | 3.91 ms | `results\local_vllm_clean_cudagraph\` |
| WSL vLLM **eager**（`--enforce-eager`） | 45.5 | c=4 | 226.4 ms | 62.64 ms | `results\local_vllm_clean\` |

- 三条结果均为 **独占 GPU** 干净数据（vLLM 两次均由 `gap_bench` / `run_vllm_cudagraph` 抓住安全任务空隙启动，启动与压测期间无其他 runner，结束时 GPU 显存已释放）。
- 结论：WSL 原生 vLLM 能跑，但必须用默认 CUDA Graph；`--enforce-eager` 在此 WSL 小模型上吞吐会掉到约 1/5（45.5 vs 254.9 tok/s），只适合排障。
- 0.5B 小模型上 vLLM CUDA Graph 与 Ollama 吞吐同一量级（254.9 @c=4 vs 279.9 @c=2），但 vLLM 的 TTFT 更低（108.8ms vs 151.5ms @各自峰值点）。
- 合并对比报告：`results\local_combined\report.md` / `summary.json`（同参数三路：Ollama、vLLM CUDA Graph、vLLM eager）。
- `results\local\` 是 Ollama 结果；`results\local_vllm_clean\` 是干净 eager 结果；`results\local_vllm_clean_cudagraph\` 是干净 CUDA Graph 结果；`results\local_vllm\` 是之前抢卡失败存档；`results\local_vllm_contended\` 是抢卡试跑日志，**均不作性能结论**。
- 守候脚本：`tools\gap_bench.ps1` 会等安全 runner 消失 15s、卸载 Ollama、起 eager vLLM，若 runner 回来立即中止自己的 vLLM；`tools\run_vllm_cudagraph.ps1` 在干净窗口跑默认 CUDA Graph 压测。默认 CUDA Graph 冷启动约 170s（FULL graph 捕获约 160s），eager 约 65s。
- 可复用单卡矩阵：`tools\run_local_matrix.ps1` 在 GPU 空闲窗口跑 `tp1_cache_on` / `tp1_cache_off`（默认 CUDA Graph；关闭缓存使用 `--disable-prefix-caching`），统一使用 `--prompt-style instruct`，并可用 `-IncludeOllama` 追加同 prompt 口径的 Ollama 对照；被其他 runner 抢占时丢弃该次 JSON 并重试，结束后生成 `results\local_tp1_cache_instruct\report.md`：

  ```powershell
  pwsh -File tools\run_local_matrix.ps1 -Cache both -QuietSeconds 15 -MaxMinutes 30 -UnloadOllama -IncludeOllama
  # varied prompt 对照（独立目录，避免与 shared 结果混合）
  pwsh -File tools\run_local_matrix.ps1 -Cache both -QuietSeconds 15 -MaxMinutes 90 -UnloadOllama
  # 带 SLO 的本地矩阵（可选；0 表示关闭）
  pwsh -File tools\run_local_matrix.ps1 -Cache both -SloTtftMs 150 -SloTpotMs 8
  ```

  运行条件：GPU 空闲且本机没有其他 AI 安全评测 runner 在跑；脚本只会在安静窗口启动，遇到其他任务恢复会停掉自己的 vLLM 并丢弃当次结果，不会抢卡或杀其他进程。占用检测同时覆盖 `run_*.py`、`injecagent_runner.py`、`eval_suite.py` 及其他会话 `.sessions/...` 下的评测脚本；空闲后会周期性尝试卸载驻留的 Ollama 模型再复测显存，避免被其他会话留下的显存占满而空等。若整个等待期都被占用，状态写为 `PARTIAL`/`NO_QUIET_WINDOW`。共享机器上建议加 `-QuietSeconds 120 -MaxMinutes 300` 等完整空窗；也可用 `-MaxNumSeqs`、`-Concurrency`、`-NumPrompts` 缩短单次测试。
- **instruct + cache on/off 实测（2026-12-27，独占 GPU，0% 错误）**：`results\local_tp1_cache_instruct\report.md` / `summary.json`，vLLM 日志确认 `enable_prefix_caching=True` 与 `False` 分别生效。

  | tag | prompt | 实际平均输出 token | 峰值 output tok/s | tok/s/stream @peak | TTFT p95 @peak | TPOT p50 @peak |
  |---|---|---:|---:|---:|---:|---:|
  | `tp1_cache_on` | shared/instruct | 64.0 | 571.0 @c=4 | 142.8 | 78.6 ms | 4.01 ms |
  | `tp1_cache_off` | shared/instruct | 64.0 | 582.2 @c=4 | 145.6 | 84.5 ms | 4.01 ms |
  | Ollama `qwen2.5:0.5b` | shared/instruct | 23.0 | 274.2 @c=2 | 137.1 | 121.6 ms | 3.14 ms |

  - Prefix caching 的 TTFT p95：c=1 为 74.9→73.9 ms（-1.3%），c=2 为 122.8→87.1 ms（-29.1%），c=4 为 84.5→78.6 ms（-7.0%）。267-token 短前缀 + 0.5B 小模型下缓存主要改善并发时的 TTFT，峰值吞吐差异 -1.9% 属于短测试波动，不能据此说缓存降低吞吐。
  - instruct prompt 让 vLLM 稳定输出满 64 token（旧随机词串仅约 13）；Ollama 同一 prompt 仍因模型 EOS 平均只输出约 23 token。跨引擎比较请看 `tok/s/stream @peak`（峰值吞吐 ÷ 并发）以及 TTFT/TPOT，不要直接拿聚合 `output tok/s` 对比；报告已增加该列与各并发档缓存对照。
- **varied prompt 对照（验证缓存收益只来自共享前缀）**：`results\local_tp1_cache_varied\report.md` / `summary.json`，独占 GPU，0% 错误，`--prompt-style instruct --prompt-mode varied`。

  | tag | 峰值 output tok/s | c=1 TTFT p95 | c=2 TTFT p95 | c=4 TTFT p95 | 峰值 TPOT p50 |
  |---|---:|---:|---:|---:|---:|
  | `tp1_cache_on` | 442.5 @c=4 | 59.5 ms | 101.1 ms | 146.3 ms | 5.07 ms |
  | `tp1_cache_off` | 483.2 @c=4 | 59.8 ms | 74.2 ms | 150.3 ms | 4.28 ms |

  - cache on 相对 off 的 TTFT p95 变化：c=1 -0.5%、c=2 +36.2%、c=4 -2.7%；与 shared 场景 c=2 的 -29.1% 相比，没有一致收益。结论：**prefix caching 的 TTFT 收益只在多个请求共享前缀时成立**。
- 本机 Docker 跑的 Engine 没有 NVIDIA runtime，Docker GPU 路线仍不可用；本地 GPU 压测统一走 WSL 原生 vLLM。

## 真实 GPU 全矩阵（≥4 卡 + Docker + NVIDIA container toolkit）

```bash
# 0) 多卡参数自检（不启动容器）
bash ./serve.sh --tp 4 --cache on --dry-run
# 1) 全矩阵：TP {1,2,4} × cache {on,off} × 并发 {1,4,16,64}
MODEL=Qwen/Qwen2.5-7B-Instruct TPS="1 2 4" bash ./run_all.sh
# 报告：results/gpu/report.md / results/gpu/summary.json
```

- 本机只有一张 8GB RTX 5060 Laptop，**没有 TP=2/4 真实硬件条件**；`serve.sh --tp 4 --cache on --dry-run` 已验证会生成 `--tensor-parallel-size 4 --enable-prefix-caching` 的 vLLM 命令，但多卡真实数字必须在多卡机器上跑 `TPS="1 2 4" bash ./run_all.sh`，不要用 mock 结果代替。

单点手动跑：

```bash
# 只看 docker 命令，不启动
bash ./serve.sh --tp 2 --cache on --port 8000 --dry-run

bash ./serve.sh --tp 2 --cache on --port 8000           # 起 vLLM，等 /health 就绪
python3 bench.py --base-url http://127.0.0.1:8000 --model Qwen/Qwen2.5-7B-Instruct \
  --concurrency 1,4,16,64 --num-prompts 32 --input-tokens 512 --output-tokens 256 \
  --tag tp2_cache_on --out results/gpu/tp2_cache_on.json
python3 analyze.py results/gpu --out results/gpu/report.md --json-out results/gpu/summary.json
```

## 指标口径

| 指标 | 定义 |
|---|---|
| TTFT | 请求发出 → 第一个非空 `content` token 到达（ms） |
| TPOT | `(总耗时 − TTFT) / (输出 token 数 − 1)`（ms/token） |
| output tok/s | 本档并发下所有成功请求输出 token 总和 ÷ 墙钟时间 |
| rps | 成功请求数 ÷ 墙钟时间 |
| p50/p90/p95/p99 | 最近秩分位数；空样本返回 0 |
| error_rate | 失败请求数 ÷ 总请求数 |
| token_source | 优先取服务端 `usage.completion_tokens`；缺 usage 时按 content chunk 数近似（会在 JSON 中标注） |

- `--input-tokens` 是近似值（按 1 词 ≈ 1.3 token 构造）。
- `--prompt-mode shared`：所有请求共用 prompt，适合测 prefix caching；`varied`：每个请求不同 prompt，减少缓存影响。
- `--prompt-style words|instruct`：`words` 是旧版随机词串；`instruct` 构造“技术背景 + 问题 + 约 60 词作答”的真实指令 prompt，避免 0.5B 模型只回十几个 token。本地矩阵和真实 GPU 矩阵默认用 `instruct`。
- 每个并发档默认先 warmup 2 次；档间可加 `--cooldown`。
- 失败请求不会中断压测，会记录 `errors_sample` 和 `error_rate`；全部失败时退出码为 1。

## 常用环境变量（`run_all.sh` / `serve.sh`）

| 变量 | 默认 | 说明 |
|---|---|---|
| `MOCK=1` | `0` | 走 CPU mock 干跑，不需要 Docker/GPU |
| `MODEL` | `Qwen/Qwen2.5-7B-Instruct` | Hugging Face 模型 ID |
| `TPS` | 真实 `1 2 4`；mock `1 2` | 测试的 tensor parallel 档位 |
| `CONCURRENCY` | 真实 `1,4,16,64`；mock `1,4` | 并发档位 |
| `NUM_PROMPTS` | 真实 `32`；mock `8` | 每档请求总数 |
| `INPUT_TOKENS` / `OUTPUT_TOKENS` | 真实 `512` / `256`；mock `128` / `32` | 近似输入 / 最大输出 token |
| `HOST` / `PORT` | `127.0.0.1` / `8000` | 压测目标地址 |
| `RESULTS_DIR` | `results/gpu` 或 `results/mock` | 结果目录 |
| `PROMPT_MODE` | `shared` | `shared` 或 `varied` |
| `PROMPT_STYLE` | 真实 `instruct`；mock `words` | `words` 或 `instruct` |
| `PROMPT_FILE` | 空 | 可选 JSONL 流量回放路径（如 `examples/replay_sample.jsonl`、`examples/tool_replay_sample.jsonl`、`examples/tool_loop_sample.jsonl`、`examples/tool_loop_delay_sample.jsonl`、`examples/tool_timeout_policy_sample.jsonl`、`examples/tool_retry_policy_sample.jsonl`、`examples/tool_exp_backoff_sample.jsonl`、`examples/tool_deadline_sample.jsonl`）；记录可带 `tools` / `tool_choice` / `tool_results` / `tool_delays` / `tool_policies`；设置后覆盖合成 prompt 构造 |
| `MAX_TOOL_ROUNDS` | `1` | >1 时透传 `--max-tool-rounds`，对返回 `tool_calls` 的请求回填 `tool_results` 并继续下一轮 |
| `MAX_RETRIES` | `0` | >0 时透传 `--max-retries`，对每个 HTTP 轮次在首个 token 前重试瞬态失败（408/429/5xx 与连接/传输异常） |
| `STRICT_STREAM` | `0` | `1` 时透传 `--strict-stream`，将缺少 `[DONE]` 或 `finish_reason` 的在途流判为 `truncated` 失败 |
| `RETRY_BACKOFF_MS` / `RETRY_BACKOFF_MAX_MS` | `100` / `2000` | 指数退避基准与上限（毫秒） |
| `MOCK_FAIL_COUNT` / `MOCK_FAIL_STATUS` | `0` / `429` | 仅 mock 模式：前 N 个聊天请求注入 HTTP 错误，用于验证重试与失败分类 |
| `MOCK_TRUNCATE_COUNT` | `0` | 仅 mock 模式：前 N 个流式请求在输出 token 后省略最终 finish 帧与 `[DONE]`，用于验证截断检测 |
| `TOOL_DELAY_MS` | `0` | >0 时透传 `--tool-delay-ms`，作为未配置 `tool_delays` 的工具的模拟执行延迟（毫秒） |
| `TOOL_DELAY_JITTER_MS` | `0` | >0 时透传 `--tool-delay-jitter-ms`，对每个模拟工具延迟施加 ±jitter 均匀抖动（毫秒，裁剪到 0，按 SEED 确定性派生） |
| `TOOL_EXEC_MODE` | `parallel` | `parallel`（同轮多 tool call 取最大等待）或 `sequential`（取等待之和） |
| `TOOL_FAIL_RATE` | `0` | 每次工具尝试的失败概率（0–1）；0 不注入失败 |
| `MAX_TOOL_RETRIES` | `0` | 全局每个失败工具调用的最大重试次数（单工具可用 `tool_policies.max_retries` 覆盖，0 关闭该工具重试）；耗尽后回填 `{"error":"tool_failed"}` |
| `TOOL_RETRY_BACKOFF_MS` | `50` | 全局工具重试退避基准毫秒数（固定模式为每次等待，指数模式为首个等待；0 关闭退避等待；单工具可用 `tool_policies.retry_backoff_ms` 覆盖） |
| `TOOL_RETRY_BACKOFF_MODE` | `fixed` | 全局工具重试退避形状：`fixed` 或 `exponential`；单工具可用 `tool_policies.retry_backoff_mode` 覆盖 |
| `TOOL_RETRY_BACKOFF_MAX_MS` | `2000` | 指数退避上限毫秒数（仅 `exponential` 生效；单工具可用 `tool_policies.retry_backoff_max_ms` 覆盖） |
| `TOOL_TIMEOUT_MS` | `0` | >0 时透传 `--tool-timeout-ms`，作为每次工具尝试的全局超时预算（毫秒）；单工具可用 JSONL `tool_policies.timeout_ms` 覆盖 |
| `TOOL_DEADLINE_MS` | `0` | >0 时透传 `--tool-deadline-ms`，作为单次工具调用跨尝试与重试退避的总 deadline（毫秒）；单工具可用 JSONL `tool_policies.deadline_ms` 覆盖 |
| `SEED` | `1234` | 透传 `--seed`，同时控制合成 prompt 与每请求工具延迟抖动的确定性 RNG |
| `SOAK_SECONDS` | `0` | closed 模式下 > 0 时启用持续压测（替代 `NUM_PROMPTS`） |
| `BUCKET_SECONDS` | `0` | > 0 时启用时间序列分桶与稳定性统计（closed/open 均可用）；同时启用 `METRICS_URL` 时一并产出 `server_series` |
| `METRICS_URL` | 空 | 可选 Prometheus `/metrics` 地址（如 `http://127.0.0.1:8000/metrics`），透传 `--metrics-url` |
| `METRICS_INTERVAL` | `1` | 压测期间 Prometheus 抓取间隔秒数；要逐桶对齐时建议不大于 `BUCKET_SECONDS` |
| `WARMUP` / `COOLDOWN` | `2` / `0` | 预热次数 / 档间冷却秒数 |
| `GPU_MEM_UTIL` / `MAXBATCH` / `MAX_MODEL_LEN` | `0.90` / `8192` / `4096` | vLLM 启动参数 |
| `VLLM_IMAGE` | `vllm/vllm-openai:latest` | vLLM 镜像 |
| `BIND_ADDR` | `127.0.0.1` | Docker 端口绑定地址（默认只绑本机） |
| `READY_TIMEOUT` | `900` | 等 `/health` 的超时秒数 |
| `CONTINUE_ON_ERROR` | `0` | 某档失败后是否继续跑完其他档 |
| `SLO_TTFT_MS` / `SLO_TPOT_MS` / `SLO_ITL_P95_MS` | `0` / `0` / `0` | 可选 SLO 阈值（0 关闭）；透传给 `bench.py` 计算 goodput；ITL p95 启用时无间隔样本的请求判未达标 |
| `SLO_MAX_TOOL_FAILED_CALLS` / `SLO_MAX_TOOL_RETRIES` | `-1` / `-1` | 可选单请求工具预算（-1 关闭，>=0 生效）：要求 `tool_failed_calls` / `tool_retries` 不超过该值，任一启用即开启 SLO/goodput |
| `SLO_TOOL_LIMITS` | 空 | 可选按工具 SLO 预算，空格分隔多个 `TOOL:METRIC=VALUE`，逐项转为 `--slo-tool-limit`；支持 `failed_calls`/`retries`/`timeout_calls`/`deadline_calls`/`max_call_wait_ms` |
| `LOAD_MODE` | `closed` | `closed` 闭环并发或 `open` 开环到达率 |
| `REQUEST_RATES` | `2,4,8` | 开环模式的目标请求率列表（req/s） |
| `DURATION` | `5` | 开环模式每个请求率档位的到达窗口秒数 |
| `ARRIVAL_PROCESS` | `constant` | 开环到达过程：`constant` 或 `poisson` |
| `GATE_BASELINE` | 空 | 设置后矩阵结束自动运行 `gate.py`，值为基线原始 JSON 路径 |
| `GATE_CANDIDATE` | `${RESULTS_DIR}/${TAG_PREFIX}tp1_cache_on.json` | `GATE_BASELINE` 模式下要对比的候选原始 JSON |

`bench.py` 额外参数：`--load-mode closed|open`、`--request-rate`、`--duration`、`--arrival-process constant|poisson`、`--prompt-file`、`--max-tool-rounds`、`--tool-delay-ms`、`--tool-delay-jitter-ms`、`--tool-exec-mode parallel|sequential`、`--tool-fail-rate`、`--max-tool-retries`、`--tool-retry-backoff-ms`、`--tool-retry-backoff-mode fixed|exponential`、`--tool-retry-backoff-max-ms`、`--tool-timeout-ms`、`--tool-deadline-ms`、`--max-retries`、`--retry-backoff-ms`、`--retry-backoff-max-ms`、`--strict-stream`、`--soak-seconds`、`--bucket-seconds`、`--metrics-url`、`--metrics-interval`、`--api-key`（或 `OPENAI_API_KEY`）、`--timeout`、`--seed`、`--warmup`、`--cooldown`、`--prompt-mode`、`--prompt-style`、`--slo-ttft-ms`、`--slo-tpot-ms`、`--slo-itl-p95-ms`、`--slo-max-tool-failed-calls`、`--slo-max-tool-retries`、`--slo-tool-limit`（可重复）、`--out`。

## 文件

| 文件 | 作用 |
|---|---|
| `LICENSE` | MIT 许可证 |
| `CHANGELOG.md` | 版本变更与实测摘要 |
| `Makefile` | 快捷命令：`make test` / `make mock` / `make mock-open` / `make mock-replay` / `make mock-tools` / `make mock-tool-loop` / `make mock-tool-delay` / `make mock-tool-jitter` / `make mock-tool-fail` / `make mock-tool-slo` / `make mock-tool-timeout` / `make mock-tool-retry-policy` / `make mock-tool-exp-backoff` / `make mock-tool-deadline` / `make mock-retry` / `make mock-truncated` / `make mock-soak` / `make gate BASELINE=... CANDIDATE=...` / `make gate-example` / `make gate-tool-fail` / `make gate-tool-timeout` / `make gate-tool-retry-policy` / `make gate-tool-exp-backoff` / `make gate-tool-deadline` / `make gate-tool-slo` / `make dry-run` |
| `.github/workflows/ci.yml` | GitHub Actions：Python 3.10/3.12 跑 pytest + closed/open/replay/tool-calling/tool-loop/tool-delay/tool-delay-jitter/tool-fail/tool-slo/tool-timeout/tool-retry-policy/tool-exp-backoff/tool-deadline/retry/truncated/soak（含服务端 metrics 与逐桶对齐）mock 矩阵 + 门禁冒烟（稳定性/服务端阈值用确定性夹具，live soak 与工具失败/超时/SLO 产物做兼容性冒烟） |
| `serve.sh` | Docker 起 vLLM；支持 TP / cache / GPUs / 启动参数 / `--dry-run`，等待 `/health` 并打印日志诊断 |
| `bench.py` | 异步流式压测；closed 并发与持续压测、open 到达率（constant/Poisson）、JSONL 单轮/多轮/tool-calling（`tools` + `tool_choice`，解析流式 `tool_calls`）与多轮工具回路（`--max-tool-rounds` + `tool_results` 回填 `role=tool` + `tool_delays`/`--tool-delay-ms` 模拟工具耗时与模型/工具耗时拆分，`--tool-delay-jitter-ms` 确定性抖动，`--tool-exec-mode parallel|sequential`，`--tool-fail-rate`/`--max-tool-retries`/`--tool-retry-backoff-ms`/`--tool-retry-backoff-mode fixed|exponential`/`--tool-retry-backoff-max-ms` 工具失败、重试、退避与错误回填，`--tool-timeout-ms`/`--tool-deadline-ms` 与记录级 `tool_policies`（`fail_rate`/`timeout_ms`/`deadline_ms`/`max_retries`/`retry_backoff_ms`/`retry_backoff_mode`/`retry_backoff_max_ms`）工具超时与总 deadline 模拟及按工具故障/重试/退避策略）流量回放、时间序列分桶与稳定性统计、可选 Prometheus 服务端指标采样（档级汇总 + `server_series` 逐桶对齐）、TTFT/TPOT、吞吐、错误率、可选重试与失败分类（`--max-retries`/指数退避、`error_kinds`/`retry_rate`）、流完整性与严格截断检测（`--strict-stream`、`truncated_requests`/`truncated_rate`）、流式 ITL 采样（请求 `itl_p95_ms`，档位 `itl_p50/p95/p99/max_ms`、`avg_itl_ms`）、可选 TTFT/TPOT/ITL p95、整请求工具失败调用/重试预算与按工具 SLO 预算（`--slo-tool-limit`）、goodput、工具超时/失败/重试注入与错误回填（`tool_timeout_attempts`/`tool_timeout_calls`/`tool_timeout_rate`）、工具总 deadline 截断与统计（`tool_deadline_attempts`/`tool_deadline_calls`/`tool_deadline_rate`）、按工具维度统计（请求 `tool_stats`、档位 `tool_breakdown`，含每个工具的调用/尝试/重试/失败/超时/deadline 与 `avg_wait_ms`/`max_call_wait_ms`/`total_wait_ms`）、原子写 JSON（schema 2.24，含 `slo_tool_limits` 与档位 `slo_fail_counts`） |
| `analyze.py` | 递归读取结果 JSON，生成 Markdown 报告与 summary JSON；含闭环并发曲线、开环请求率表、数据集回放标注（含 tools 数量）、`tool calls @peak` / `rounds @peak` / `tool wait @peak` / `tool faults @peak`（含 timeout / deadline 数）/ `retries @peak` / `truncated @peak` / `ITL p95 @peak` 列、失败分类/重试策略/截断流/工具超时与按工具策略说明/按工具统计 `Per-tool stats`、SLO 表含 `ITL p95 <= X ms`、`tool failed calls <= N`、`tool retries <= N`、`tool[TOOL].METRIC <= VALUE` 限制与 `Failure attribution` 失败原因列、时间序列 soak 稳定性表、服务端 Prometheus 档级指标表与逐桶时间序列表、按 tag 去重保留最新 |
| `gate.py` | 基线 vs 候选回归门禁：按并发档或请求率档比较吞吐跌幅、TTFT/TPOT p95 涨幅、错误率、可选重试率/截断率上限、工具失败率/重试率/超时率/deadline 率上限、按工具速率与平均/最大等待上限（`--tool-limit TOOL:METRIC=VALUE`）与工具平均等待涨幅、SLO 达成率阈值与按失败原因的回归上限（`--slo-fail-limit REASON=RATE`）；候选带 soak stability 时追加吞吐漂移、TTFT p95 漂移、吞吐 CV、桶错误率与最低桶 SLO 检查；可选服务端阈值（前缀缓存命中率下限、峰值 KV cache 上限、抢占计数上限），输出 Markdown/JSON 并以退出码判定 |
| `run_all.sh` | 真实 GPU 矩阵或 `MOCK=1` 干跑；`LOAD_MODE=closed|open` 切换负载模型，自动清理容器/子进程并生成报告；可选自动回归门禁 |
| `tools/mock_server.py` | 兼容 OpenAI 的 mock 流式服务（`/health`、`/v1/models`、`/v1/chat/completions`，以及 vLLM 风格 `/metrics`）；请求带非空 `tools` 且 `tool_choice != "none"` 时改为流式返回 `delta.tool_calls`（`finish_reason="tool_calls"`）；消息里已有 `role="tool"` 时改为返回普通文本，模拟工具回路收尾；支持 `MOCK_FAIL_COUNT`/`MOCK_FAIL_STATUS` 注入瞬态 HTTP 失败、`MOCK_TRUNCATE_COUNT` 注入截断流 |
| `tools/wait_gpu_and_bench.ps1` | 等待本机安全回归结束 + GPU 空闲，卸载 Ollama，自动跑独占 vLLM 压测并写报告（需连续 5 分钟无 runner） |
| `tools/gap_bench.ps1` | 短空隙守候：等 15s 无 runner 即起 eager vLLM；runner 回来立即中止自己的 vLLM，不杀其他任务 |
| `tools/run_vllm_cudagraph.ps1` | 干净窗口一次性跑默认 CUDA Graph vLLM 压测并生成报告 |
| `tools/run_local_matrix.ps1` | 本地单卡可复用矩阵：等待安静窗口，跑 instruct prompt 的 cache on/off（`tp1_cache_on`/`tp1_cache_off`），支持 `-PromptMode shared|varied`、`-SloTtftMs`/`-SloTpotMs`、可加 `-IncludeOllama`；被抢占自动放弃本次数据 |
| `examples/replay_sample.jsonl` | 4 条示例流量（2 条单轮 prompt + 2 条带 `max_tokens` 覆盖的多轮 `messages`），用于 `make mock-replay` 与 CI |
| `examples/tool_replay_sample.jsonl` | 2 条工具调用示例（1 条单轮 + 1 条多轮，均带 `tools`，含 `tool_choice` 对象与 `max_tokens` 覆盖），用于 `make mock-tools` 与 CI |
| `examples/tool_loop_sample.jsonl` | 2 条多轮工具回路示例（单轮 + 多轮 messages，均带 `tools`、`tool_results` 与 `max_tokens` 覆盖），用于 `make mock-tool-loop` 与 CI |
| `examples/tool_loop_delay_sample.jsonl` | 2 条带工具延迟的多轮工具回路示例（`get_weather` 80ms、`lookup_order` 30ms，均带 `tools`、`tool_results` 与 `max_tokens` 覆盖），用于 `make mock-tool-delay` / `make mock-tool-jitter` 与 CI |
| `examples/gate_soak_base.json` / `examples/gate_soak_candidate.json` | 确定性门禁夹具：带 `stability` 与 `server_metrics` 的 soak 基线/候选（候选轻微退化且在各阈值内），用于 `make gate-example` 与 CI 门禁冒烟，避免真实压测计时抖动 |
| `examples/tool_timeout_policy_sample.jsonl` | 2 条按工具配置超时的工具回路示例（`get_weather` 延迟 80ms/超时预算 50ms；`lookup_order` 延迟 30ms/预算 100ms），用于 `make mock-tool-timeout` 与 CI |
| `examples/tool_deadline_sample.jsonl` | 2 条按工具配置总 deadline 的工具回路示例（`get_weather` 全局 deadline 30ms 被尝试截断；`lookup_order` 覆盖 deadline 40ms 被退避耗尽），用于 `make mock-tool-deadline` 与 CI |
| `tests/test_bench.py` | 102 项测试：分位数、prompt 两种风格、JSONL 流量加载与循环选取、`tools`/`tool_choice`/`tool_results`/`tool_delays` 加载校验与 `_delta_token_signal` 解析、`_merge_tool_call_delta` 分片拼接、`_tool_round_wait_ms` 并行取最大/串行求和/默认回退/抖动确定性/非法执行模式、tool call 档位指标、多轮回路指标（`avg_rounds`/`tool_loop_requests`）与工具延迟指标（`avg_tool_wait_ms`/`avg_model_latency_ms`/`avg_model_tpot_ms`）、SLO/goodput、开环到达计划与汇总、时间序列分桶/漂移/部分桶处理、Prometheus 解析与服务端指标汇总、服务端逐桶对齐（首桶/跨桶/空桶/partial）、报告 SLO/开环/数据集/工具调用列/`rounds @peak` 列/`tool wait @peak` 列/时间序列/服务端指标/服务端逐桶标注、失败分类与指数退避辅助、档位 `error_kinds`/重试统计、`one_request` 重试/非重试/耗尽路径、报告 `retries @peak` 与失败分类说明、流截断汇总与严格模式判定、报告 `truncated @peak`/summary `truncated_breakdown`、gate 重试率/截断率通过/超限/缺字段、gate 工具失败率/重试率/平均工具等待通过/超限/缺字段/零尝试/零基线/CLI 透传、ITL 汇总与报告列、`one_request` 跨轮 ITL、ITL SLO goodput/时间桶/无样本判失败/报告 limits、工具失败调用/重试预算 SLO 与 goodput/时间桶/报告 limits、工具失败/重试/退避模拟与统计、工具超时/按工具 `fail_rate`/覆盖全局超时模拟、`tool_policies` 加载校验、`one_request` 超时错误回填、档位与报告超时统计、gate 工具超时率通过/超限/缺字段/零尝试/CLI、工具故障报告列与 notes、工具 deadline 字段加载校验/模拟截断与退避耗尽/`one_request` deadline 错误回填/档位与报告 deadline 指标/gate deadline 率通过超限缺字段零尝试/按工具统计 `tool_stats` 与 `tool_breakdown` 请求-档位-报告端到端/ mock deadline 端到端、ITL 与工具失败/超时 mock 端到端（含工具预算 SLO）、gate 通过/回归/缺失档位（closed & open）/稳定性项/服务端阈值/按工具速率上限（v0.26 拆分、四项指标、旧结果与缺工具、零尝试、非法与重复参数）/按工具平均与最大等待上限（v0.28 均值回退、峰值缺失、零 calls、负值）/按工具 SLO 预算（v0.29 解析与非法/重复校验、等待与计数达标、组合、未调用工具跳过、旧结果缺 `tool_stats`、时间桶与报告/summary 保留）/SLO 失败原因归因（v0.30 多条件命中、旧结果缺 `tool_stats`、ITL 无样本、HTTP 失败 `request_failed`、未启用为 null、报告列排序与保留）/SLO 失败原因门禁（v0.31 多原因阈值、缺失原因按 0、旧结果缺 `slo_fail_counts`、零样本、非法与重复参数、CLI 成功/失败）、dry-run（TP=2 cache off、TP=4 cache on）、shell 语法、closed/open/replay/tool-calling/tool-loop/tool-delay/tool-delay-jitter/retry/truncated/itl/soak（含 metrics 与 server_series）mock 端到端 |

## 验证

```bash
python3 -m pytest -q tests    # Linux/WSL: 102 passed（Windows 上 3 项 bash 测试会 skip，未实测）
make gate-example             # 确定性 soak 门禁夹具：PASS（exit 0）
make mock-tool-fail && make gate-tool-fail  # 工具失败/重试门禁：PASS（exit 0），含 avg tool wait 0% 检查
make mock-tool-timeout && make gate-tool-timeout  # 工具超时策略 mock + 门禁：PASS（exit 0），timeout rate 66.67% <= 70%
make mock-tool-retry-policy && make gate-tool-retry-policy  # 按工具重试/退避 mock + 门禁：PASS（exit 0），8 次尝试 / 4 次重试 / 平均等待 50ms
make mock-tool-exp-backoff && make gate-tool-exp-backoff  # 工具指数退避 + 上限 mock + 门禁：PASS（exit 0），14 次尝试 / 10 次重试 / 平均等待 67.5ms
make mock-tool-deadline && make gate-tool-deadline  # 工具总 deadline mock + 门禁：PASS（exit 0），8 次尝试 / 4 次重试 / 4 个 deadline 调用 / 平均等待 35ms
make mock-tool-slo && make gate-tool-slo  # 按工具 SLO mock + 失败原因门禁：PASS（exit 0），request_failed=0 与 tool[get_weather].max_call_wait_ms=0 均为 0%
MOCK=1 bash run_all.sh        # closed mock 4 个点，0 失败
make mock-open                # open-loop mock 4 个点，0 失败，生成 results/mock-open/report.md
make mock-replay              # JSONL 流量回放 mock 4 个点，0 失败，生成 results/mock-replay/report.md
make mock-tools               # 工具调用回放 mock 4 个点，0 失败，tool_call_rate=100%，生成 results/mock-tools/report.md
make mock-tool-loop           # 多轮工具回路 mock 4 个点，0 失败，tool_call_rate=100%、avg_rounds=2.00，生成 results/mock-tool-loop/report.md
make mock-tool-delay          # 工具延迟模拟 mock 4 个点，0 失败，avg_rounds=2.00、avg_tool_wait_ms=55.0，生成 results/mock-tool-delay/report.md
make mock-tool-jitter         # 工具延迟抖动 + 串行模式 mock 4 个点，0 失败，avg_tool_wait_ms=55.1，生成 results/mock-tool-jitter/report.md
make mock-tool-fail           # 工具 100% 失败 + 重试 1 次 mock 4 个点，0 失败，tool_attempts=8、tool_retries=4、tool_failed_calls=4、avg_tool_wait_ms=110.0，生成 results/mock-tool-fail/report.md
make mock-tool-slo            # 同上并启用整请求与按工具 SLO（failed calls <= 1, retries <= 1, tool[get_weather].max_call_wait_ms <= 160 ms, tool[lookup_order].max_call_wait_ms <= 60 ms），4 个 tag × c=1/4 均 slo_attainment=100%，生成 results/mock-tool-slo/report.md
make mock-tool-timeout        # 按工具超时策略 mock：get_weather 50ms 预算/80ms 延迟触发超时，lookup_order 100ms/30ms 正常；tool_attempts=6、tool_retries=2、tool_timeout_calls=2、tool_timeout_rate=66.7%、avg_tool_wait_ms=65.0，生成 results/mock-tool-timeout/report.md
make mock-retry               # 瞬态失败重试 mock 2 个点：前 2 次 429 后恢复，1 req / 2 retry，0 失败，生成 results/mock-retry/report.md
make mock-truncated           # 严格流完整性 mock：前 1 个流截断，3/4 成功，error_kinds.truncated=1，生成 results/mock-truncated/report.md
make mock-soak                # 持续压测 + 时间序列 + Prometheus 服务端指标（含逐桶 server_series）mock 矩阵，0 失败，生成 results/mock-soak/report.md
make mock-soak-itl            # 同上并启用 SLO_ITL_P95_MS=100000，报告第 5 节含 ITL p95 限制，生成 results/mock-soak-itl/report.md
python3 -m pip install -r requirements.txt && make test mock   # 也可以用 Makefile 快捷跑
```

## 已知限制

- 云主机无 GPU/Docker/NVIDIA toolkit，只用于 mock 干跑和代码测试；真实性能数据必须在本地 GPU 或其他 GPU 机器上跑，mock 数据不要和真实结果混在同一张表比较。
- vLLM 0.34 的 cache-off 参数是 `--disable-prefix-caching`（旧版/部分镜像可能是 `--no-enable-prefix-caching`）；`serve.sh` 已改为新参数，并保留 `CACHE_OFF_FLAG=...` 覆盖。
- 默认 `prompt_style=words` 的旧结果里，Qwen2.5-0.5B-Instruct 平均只输出约 13 个 token（Ollama 约 31 个）；`instruct` 模式下 vLLM 输出满 64 token，但 Ollama 仍平均约 23 token。跨引擎请用 `tok/s/stream @peak`（聚合吞吐 ÷ 并发）以及 TTFT/TPOT，不能直接比较聚合 `output tok/s`；同一引擎内的并发趋势仍可比较。
- ITL（`itl_*`）基于客户端 SSE chunk 到达时间，包含事件循环调度与网络抖动；一个 chunk 若包含多个 token 仍按一个到达时刻近似，多轮工具回路的轮间工具等待不计入间隔；v0.14 之前的旧结果没有 `itl_sample_count`，报告不显示 ITL 列。`--slo-itl-p95-ms` 使用单请求 ITL 列表的 p95（最近秩），样本太少（如仅 1 个输出 token）时没有间隔可算，启用该 SLO 会将该请求判为未达标。
- `bench.py` 覆盖 OpenAI 兼容的 `/v1/chat/completions` 流式接口，支持单轮与多轮 `messages` 回放、记录级 `tools` / `tool_choice`（解析流式 `delta.tool_calls`）及 `--max-tool-rounds` 多轮工具回路（记录级 `tool_results`），不含 embeddings / rerank；消息仅支持字符串 content，不解析多模态 content 数组，也不解析旧版 `function_call` 字段。
- 多轮工具回路只回填 `tool_results` 里的固定字符串（缺省 `{"ok":true}`），不真正执行工具；工具耗时是按 `tool_delays` / `--tool-delay-ms` 加上可选 `--tool-delay-jitter-ms`（均匀 `±jitter`，按 `--seed` 与请求序号确定性派生）做的 sleep 模拟，`--tool-exec-mode` 决定同轮多调用并行取最大或串行求和，v0.19.0 可按概率注入工具失败、固定退避重试并在耗尽后回填错误结果 `{"error":"tool_failed"}`，v0.22.0 增加 `--tool-timeout-ms` 与记录级 `tool_policies`（按工具覆盖 `fail_rate` 与 `timeout_ms`，采样延迟超过预算判 `timeout` 且只计预算等待，耗尽后回填 `{"error":"tool_timeout"}`），v0.23.0 让 `tool_policies` 进一步按工具覆盖 `max_retries` 与 `retry_backoff_ms`（0 可关闭该工具重试或退避，未设置回退全局 CLI），v0.24.0 增加 `--tool-retry-backoff-mode fixed|exponential`、`--tool-retry-backoff-max-ms` 与记录级 `retry_backoff_mode` / `retry_backoff_max_ms`（指数退避按 `base × 2^(k-1)` 并以 max 截断），v0.25.0 增加 `--tool-deadline-ms` 与记录级 `deadline_ms`（调用级总等待上限，耗尽后 `kind=deadline` 并回填 `{"error":"tool_deadline_exceeded"}`），但仍不执行真实工具、超时/deadline 是延迟模拟而非真实取消请求、不区分其他业务错误码，也不模拟工具调用取消/幂等；工具延迟仍为确定值或均匀抖动，不是重尾分布（HTTP 层瞬态重试见 v0.13.0）；`--max-tool-rounds` 达到上限时不等待工具；`--max-tool-rounds` 为总 HTTP 轮数上限（含首轮），实际轮数少于上限时说明服务端提前返回了非工具响应。`tool_call_rate` 分母为全部请求（含失败请求），`avg_tool_calls` 分母为成功请求，多轮/并行时 `avg_tool_calls` 可大于 1；`avg_rounds` 分母为成功请求，旧结果缺 `rounds` 时按 1 计。`tool_attempts` 只统计真正执行的回填工具调用（达到 `--max-tool-rounds` 上限的最后一轮不会执行工具）；`tool_retry_rate`、`tool_failure_rate`、`tool_timeout_rate` 与 `tool_deadline_rate` 的分母是 `tool_attempts`，`tool_failed_calls` 是重试耗尽后的调用数；`deadline` 调用计入 `tool_failed_calls` 与 `tool_deadline_calls`，但不计入 `tool_timeout_calls`；退避耗尽 deadline 时 `deadline_calls` 可大于 `deadline_attempts`（后者只统计被 deadline 截断的尝试）。`tool_stats` / `tool_breakdown` 的 `total_wait_ms` 是每个调用各自等待的累计值，并行多工具并行时可能大于该轮实际墙钟工具等待（档位 `avg_tool_wait_ms` 仍按轮 max/sum 口径）。多轮时 TTFT 取第一轮首个 token、TPOT 为端到端均摊（含轮间往返），单轮超时 `--timeout` 按每轮请求计。服务端不返回 `usage` 时 token 数按 content 片段 + tool_call 片段近似。内置 `tools/mock_server.py` 每轮只返回 1 个 tool call，并行/串行多调用差异由单元测试覆盖，真实多 tool_calls 需接实际推理服务。
- `--prompt-file` 目前按记录顺序循环回放，不按线上到达时间戳重放，也不解析真实对话中的多模态 content 数组；每个档位（并发或请求率）都会从第 0 条记录重新开始。
- prefix caching 比较使用 `shared` prompt 验证收益；`varied` 对照用于证明无共享前缀时收益消失；真实缓存命中还取决于服务端缓存策略和请求顺序。
- `gate.py` 只接受 `bench.py` 原始 JSON（不是 `summary.json`）；闭环按并发档、开环按目标请求率档位比较共有档位；启用 `--max-retry-rate`/`--max-truncated-rate` 时，旧版结果缺少 `retry_rate`/`truncated_rate` 会直接判失败；启用 `--max-itl-p95-ms`/`--max-itl-max-ms` 时，候选缺少 `itl_p95_ms`/`itl_max_ms`（旧结果或单 token 负载）也会直接判失败；启用 `--max-tool-failure-rate`/`--max-tool-retry-rate`/`--max-tool-timeout-rate` 时，候选缺少对应比率或 `tool_attempts` 为 0 会直接判失败；启用 `--max-tool-wait-increase-pct` 时任一侧缺 `avg_tool_wait_ms` 判失败，基线 0 ms 而候选 >0 ms 也判失败；启用 `--tool-limit` 时，候选必须带 v0.26+ 的 `tool_breakdown`、包含指定工具，且速率指标要求 `attempts>0`、等待指标要求 `calls>0`，否则判失败；`avg_wait_ms` 对旧拆分可按 `total_wait_ms/calls` 回退，`max_call_wait_ms` 需要 v0.28+ 字段；基线无该工具拆分或基线数值为 0 时 delta 留空，仅按候选绝对上限判断。启用 `--slo-fail-limit` 时，候选档位必须带 v0.30+ 的 `slo_fail_counts` 且 `n>0`，否则判失败；计数按失败条件累计，同一请求可命中多条，因此各原因失败率之和可超过 100%，该阈值只卡候选绝对上限与基线 delta，不替代 `slo_attainment` 或 `--max-slo-drop-points`。`tool_stats` / `tool_breakdown` 的 `max_call_wait_ms` 是单次逻辑调用等待峰值（含该调用的重试/退避/deadline 截断等待），不是单次 HTTP 尝试的延迟分位数。做门禁时基线/候选必须保持相同模型、负载模式、prompt 参数与档位配置，否则差异不可归因。
- 开环模式不设客户端并发上限，也不是带 ramp-up 的持续压测：目标 RPS 超出服务容量时 in-flight 会持续堆积，`avg_in_flight`/`peak_in_flight` 可用来判断是否过载；`wall_s` 包含窗口结束后的在途请求排空时间。客户端调度本身受 Python 事件循环与机器负载影响，结果用于容量/回归参考而非硬件精确基准。
- 时间序列按请求完成时间分桶：`output_tps`/`rps` 为桶内完成请求的吞吐/请求率（按桶实际时长归一化）；长输出请求的延迟会落在完成桶而不是发起桶。稳定性统计只使用完整非空桶，末尾 `partial` 桶只展示不参与 CV/漂移；桶内样本很少时 p95 波动大，长 soak 建议桶宽 ≥ 10s。
- 客户端 soak 指标不含 GPU 显存/温度/进程 RSS；`--metrics-url` 可补充 vLLM 服务端 Prometheus 指标（队列、KV cache、前缀缓存命中、抢占计数、服务端 token 速率）：档级汇总在 `server_metrics`，同时开启 `--bucket-seconds` 时额外输出 `server_series` 逐桶对齐。逐桶值由抓取快照时间戳近似对齐（建议 `--metrics-interval ≤ --bucket-seconds`），某桶无采样时指标为 null/n/a；指标识别依赖服务端实际暴露的指标名与 vLLM 版本（未识别时会在 `server_metrics.warnings` 中提示）。
- 重试仅覆盖“尚未收到任何 token”的瞬态失败，已经流出 token 后的断流不会重试；`--max-retries` 按每个 HTTP 轮次计，多轮工具回路最多可产生 `(max_retries + 1) × 轮数` 次 HTTP 发送。重试成功请求按最终成功计入吞吐/SLO，延迟包含失败尝试与退避等待；失败分类依赖客户端异常类型与 HTTP 状态码，不解析服务端错误 body 语义。
- 流完整性依赖上游遵循 OpenAI 流式约定：`--strict-stream` 要求同时出现 `data: [DONE]` 与 `finish_reason`，某些代理会剥离 `[DONE]` 或仅靠连接关闭收尾，此时严格模式会把完整响应误判为截断；默认宽松模式只统计 `truncated_requests` 不改变成功率。多轮工具回路按轮检查，任一轮不完整则整请求标记不完整；已流出 token 后的截断不重试。
- SLO 阈值因业务而异：`--slo-ttft-ms`/`--slo-tpot-ms`/`--slo-itl-p95-ms` 默认关闭（0），未启用时报告不显示 SLO 列；`slo_attainment` 的分母包含失败请求；启用 ITL p95 SLO 后没有间隔样本的成功请求不计达标；启用 `--slo-max-tool-failed-calls`/`--slo-max-tool-retries` 后，只看单请求重试耗尽后的 `tool_failed_calls` 与总 `tool_retries`（非工具请求按 0 计），预算内但有重试最终成功的请求仍可达标，预算超标但 HTTP 成功的请求不计达标。启用 `--slo-tool-limit` 后，只看请求内对应工具的字段：未调用该工具视为未使用预算直接通过，旧结果缺 `tool_stats` 直接判未达标；`failed_calls`/`retries`/`timeout_calls`/`deadline_calls` 按整数上限比较，`max_call_wait_ms` 按毫秒值比较；该预算不替代 `gate.py` 的基线对比，`gate.py --max-slo-drop-points` 依赖 `slo_attainment` 自动受其影响。`slo_fail_counts` 是诊断计数而非达标分母：同一请求可同时命中 TTFT、TPOT 与多条按工具预算，失败键计数之和可大于未达标请求数；`request_failed` 只统计 HTTP 失败的请求，`tool_stats` 表示启用按工具预算但请求缺少该字段，`tool[TOOL].METRIC` 同时覆盖字段缺失、非法值与超限三种情况；旧版 bench 结果没有该字段时报告显示 `-`。
