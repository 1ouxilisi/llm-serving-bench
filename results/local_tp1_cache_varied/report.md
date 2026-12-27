# LLM Serving Benchmark Report

- Generated: 2026-12-27T07:27:49.602876+00:00
- Runs: 2

## 1. Run summary

| tag | model | prompt mode/style | peak output tok/s | tok/s/stream @peak | avg out tok @peak | at c | TTFT p95 @peak | TPOT p50 @peak | error rate @peak |
|---|---|---|---|---|---|---|---|---|---|
| tp1_cache_on | qwen2.5-0.5b-instruct | varied/instruct | 442.5 | 110.6 | 64.0 | 4 | 146.3 ms | 5.07 ms | 0.0% |
| tp1_cache_off | qwen2.5-0.5b-instruct | varied/instruct | 483.2 | 120.8 | 64.0 | 4 | 150.3 ms | 4.28 ms | 0.0% |

## 2. TP scaling

| tag | TP | cache | peak output tok/s | speedup vs TP=1 (same cache) | TTFT p95 @peak |
|---|---|---|---|---|---|
| tp1_cache_on | 1 | on | 442.5 | 1.00x | 146.3 ms |
| tp1_cache_off | 1 | off | 483.2 | 1.00x | 150.3 ms |

## 3. Prefix caching (on vs off)

| TP | 对比并发 | TTFT p95 关 | TTFT p95 开 | TTFT 变化 | 峰值 tok/s 关 | 峰值 tok/s 开 | 吞吐变化 |
|---|---|---|---|---|---|---|
| 1 | 1 | 59.8 ms | 59.5 ms | -0.5% ↓ | 483.2 | 442.5 | -8.4% ↓ |

> TTFT 对比取该 TP 下 on/off 共有的最低并发档；负值表示开启缓存后更好。

各共同并发档 TTFT p95：

| TP | 并发 | TTFT p95 关 | TTFT p95 开 | TTFT 变化 |
|---|---|---|---|---|
| 1 | 1 | 59.8 ms | 59.5 ms | -0.5% ↓ |
| 1 | 2 | 74.2 ms | 101.1 ms | +36.2% ↑ |
| 1 | 4 | 150.3 ms | 146.3 ms | -2.7% ↓ |

## 4. Concurrency curve (output tok/s / TTFT p95 ms)

| tag | c=1 | c=2 | c=4 |
|---|---|---|---|
| tp1_cache_on | 204.1 / 59.5 ms | 364.5 / 101.1 ms | 442.5 / 146.3 ms |
| tp1_cache_off | 203.2 / 59.8 ms | 390.3 / 74.2 ms | 483.2 / 150.3 ms |
