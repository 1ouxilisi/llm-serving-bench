# Changelog

## v0.2.1 — 2026-12-27

### Added

- `tools/run_local_matrix.ps1` 支持 `-PromptMode shared|varied` 和可选 Ollama 对照的 varied tag；GPU 启动阶段若检测到 Ollama 模型被其他会话重新加载，会立即中止自己的 vLLM 并重试。
- varied prompt cache 对照结果（RTX 5060 Laptop 8GB，Qwen2.5-0.5B-Instruct，0% 错误，`results/local_tp1_cache_varied/`）：
  - cache on: 442.5 output tok/s @c=4，TTFT p95 59.5 / 101.1 / 146.3 ms（c=1/2/4），TPOT p50 4.10 / 4.22 / 5.07 ms。
  - cache off: 483.2 output tok/s @c=4，TTFT p95 59.8 / 74.2 / 150.3 ms，TPOT p50 4.23 / 4.03 / 4.28 ms。
  - cache on 相对 off 的 TTFT p95 变化：c=1 -0.5%、c=2 +36.2%、c=4 -2.7%；无一致收益，验证 prefix caching 收益只来自 shared prefix。
- `results/local_tp1_cache_varied/report.md` 与 `summary.json`。

## v0.2.0 — 2026-12-27

### Added

- `--prompt-style {words,instruct}`：`instruct` 构造技术背景 + 问题 + 约 60 词作答的真实指令 prompt，避免 0.5B 模型只输出十几个 token。
- Reports: `tok/s/stream @peak`、`avg out tok @peak` 与各共同并发档 TTFT p95 对照表，用于跨引擎比较。
- Real single-GPU results on RTX 5060 Laptop 8GB (`results/local_tp1_cache_instruct/`):
  - vLLM 0.34.0 + Qwen2.5-0.5B-Instruct, cache on: 571.0 output tok/s @c=4, TTFT p95 78.6 ms, TPOT p50 4.01 ms.
  - vLLM cache off: 582.2 output tok/s @c=4, TTFT p95 84.5 ms.
  - Ollama `qwen2.5:0.5b`: 274.2 output tok/s @c=2, TTFT p95 121.6 ms, per-stream 137.1 tok/s.
- Windows + WSL single-GPU helper scripts under `tools/` (quiet-window watcher, CUDA Graph run, cache on/off matrix).
- GitHub Actions CI: pytest + `MOCK=1` end-to-end matrix, MIT license, Makefile shortcuts.

### Fixed

- vLLM 0.34 cache-off flag changed to `--disable-prefix-caching` (with `CACHE_OFF_FLAG` override).
- Shell scripts invoked via `bash` so they work without executable bits and on Windows/WSL checkouts.

### Known limitations

- Real multi-GPU TP=2/4 measurements are still pending hardware; only dry-run command validation and CPU mock runs are included for those points.
- `bench.py` covers OpenAI-compatible streaming `/v1/chat/completions` only; no embeddings, rerank, or multi-turn agent workloads.
