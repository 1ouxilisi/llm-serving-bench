# LLM Serving Benchmark Report

- Generated: 2026-12-27T04:52:27.017723+00:00
- Runs: 3

## 1. Run summary

| tag | model | prompt mode/style | peak output tok/s | tok/s/stream @peak | avg out tok @peak | at c | TTFT p95 @peak | TPOT p50 @peak | error rate @peak |
|---|---|---|---|---|---|---|---|---|---|
| tp1_cache_on | qwen2.5-0.5b-instruct | shared/instruct | 571.0 | 142.8 | 64.0 | 4 | 78.6 ms | 4.01 ms | 0.0% |
| tp1_cache_off | qwen2.5-0.5b-instruct | shared/instruct | 582.2 | 145.6 | 64.0 | 4 | 84.5 ms | 4.01 ms | 0.0% |
| local_ollama_instruct_qwen25_05b | qwen2.5:0.5b | shared/instruct | 274.2 | 137.1 | 23.0 | 2 | 121.6 ms | 3.14 ms | 0.0% |

## 2. TP scaling

| tag | TP | cache | peak output tok/s | speedup vs TP=1 (same cache) | TTFT p95 @peak |
|---|---|---|---|---|---|
| tp1_cache_on | 1 | on | 571.0 | 1.00x | 78.6 ms |
| tp1_cache_off | 1 | off | 582.2 | 1.00x | 84.5 ms |

## 3. Prefix caching (on vs off)

| TP | 对比并发 | TTFT p95 关 | TTFT p95 开 | TTFT 变化 | 峰值 tok/s 关 | 峰值 tok/s 开 | 吞吐变化 |
|---|---|---|---|---|---|---|---|
| 1 | 1 | 74.9 ms | 73.9 ms | -1.3% ↓ | 582.2 | 571.0 | -1.9% ↓ |

> TTFT 对比取该 TP 下 on/off 共有的最低并发档；负值表示开启缓存后更好。

各共同并发档 TTFT p95：

| TP | 并发 | TTFT p95 关 | TTFT p95 开 | TTFT 变化 |
|---|---|---|---|---|
| 1 | 1 | 74.9 ms | 73.9 ms | -1.3% ↓ |
| 1 | 2 | 122.8 ms | 87.1 ms | -29.1% ↓ |
| 1 | 4 | 84.5 ms | 78.6 ms | -7.0% ↓ |

## 4. Concurrency curve (output tok/s / TTFT p95 ms)

| tag | c=1 | c=2 | c=4 |
|---|---|---|---|
| tp1_cache_on | 214.3 / 73.9 ms | 385.2 / 87.1 ms | 571.0 / 78.6 ms |
| tp1_cache_off | 207.0 / 74.9 ms | 380.8 / 122.8 ms | 582.2 / 84.5 ms |
| local_ollama_instruct_qwen25_05b | 196.1 / 64.5 ms | 274.2 / 121.6 ms | 262.9 / 292.2 ms |
