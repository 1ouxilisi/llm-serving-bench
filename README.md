# llm-serving-bench

[![CI](https://github.com/1ouxilisi/llm-serving-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/1ouxilisi/llm-serving-bench/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/github/license/1ouxilisi/llm-serving-bench)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)

> 面向 OpenAI 兼容 LLM 推理服务的流式压测与回归门禁。**它不是模型网关，也不是推理服务本身。**

用它量 **TTFT / TPOT / ITL / 吞吐 / 错误率 / SLO goodput**，定位并发拐点、prefix caching 收益、重试与流式截断问题；支持闭环并发、开环到达率、持续压测（soak）、JSONL 流量回放、工具调用 / 多轮工具回路、vLLM Prometheus 指标采样和基线回归门禁。

**v0.31.0（2026-12-28）· 102 tests · MIT**

---

## 先看结论（RTX 5060 Laptop 8GB / Qwen2.5-0.5B-Instruct）

- **CUDA Graph 不能省**：vLLM 默认 CUDA Graph 峰值 **254.9 output tok/s**，`--enforce-eager` 只有 **45.5 tok/s**（约 1/5）。
- **Prefix caching 主要改善并发 TTFT**：267-token 共享前缀下，c=2 的 TTFT p95 从 **122.8 ms → 87.1 ms（-29.1%）**；峰值吞吐 571.0 vs 582.2 tok/s 的 -1.9% 属于短测试波动。
- **Prompt 不共享前缀时，缓存收益消失**：varied 对照组里 cache on/off 的 TTFT p95 差异接近于零。
- **服务端要看 vLLM Prometheus**：`--metrics-url` 可采集队列、KV cache、前缀缓存命中、抢占计数和服务端 token 速率；逐桶对齐需要 `--metrics-interval ≤ --bucket-seconds`。

完整逐版本说明、实验组和口径见 [CHANGELOG.md](CHANGELOG.md)、[results/](results/) 与 [examples/](examples/)；旧版长 README 保留在 git 提交历史中。

---

## 3 步跑起来（CPU，无需 GPU / Docker）

```bash
python3 -m pip install -r requirements.txt
MOCK=1 bash run_all.sh          # 闭环 mock：TP × cache × 并发 四个点
make mock-open                  # 开环 mock：请求率 4,8 RPS
make mock-replay                 # JSONL 流量回放 mock
```

产物写入 `results/mock/report.md` 和 `results/mock/summary.json`；开环 / 回放 / 工具调用 / 持续压测各自写入对应 `results/<name>/`。

常用门禁：

```bash
make gate-tool-slo              # SLO 失败原因回归门禁示例
```

真实 GPU / vLLM / Ollama 的环境与参数见 `serve.sh`、`run_all.sh`、`Makefile`、`CHANGELOG.md`；本地 Windows + WSL 与 ≥4 卡矩阵的原始记录在提交历史和 `results/`。

---

## 边界与不声称

- 这是**客户端压测与回归工具**，不替代服务端监控，也不做模型推理。
- 本仓库公开的核心数字来自 RTX 5060 Laptop 8GB、Qwen2.5-0.5B 的本地测试；换模型、GPU、并发或 prompt 后需要重跑，不能直接外推。
- 重试只覆盖“尚未收到任何 token”的瞬态失败；已经流出 token 后的断流不会重试，只计入截断。
- `gate.py` 做基线对比时，基线 / 候选必须保持相同模型、负载模式、prompt 参数与档位配置，否则差异不可归因。
- 客户端调度受 Python 事件循环与机器负载影响；结果用于容量 / 回归参考，不是硬件精确基准。

---

## License

MIT © 2026 Hongxin Zhang
