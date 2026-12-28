# Changelog

## v0.31.0 — 2026-12-28

- `gate.py` 新增可重复 `--slo-fail-limit REASON=RATE`（RATE 0–1）：基于 v0.30 档位 `slo_fail_counts` 按 `count / n` 对指定 SLO 失败原因设候选绝对上限；`REASON` 支持 `ttft_ms`、`tpot_ms`、`itl_p95_ms`、`tool_failed_calls`、`tool_retries`、`tool_stats`、`request_failed` 与 `tool[TOOL].METRIC`（`failed_calls`/`retries`/`timeout_calls`/`deadline_calls`/`max_call_wait_ms`）。
- `parse_slo_failure_limits` 校验格式、未知原因/指标、空工具名、非数值、NaN/inf、超出 0–1 与重复原因；候选缺少 `slo_fail_counts`（提示需 bench.py v0.30+ 且启用 SLO）或 `n<=0` 判失败；未出现在计数器的失败原因按 0 计；基线带同名字段时输出 delta 百分点。
- 检查指标名 `slo_fail[REASON]`；Markdown 阈值行追加 `SLO failure rates: ...`，表格与失败明细使用 `SLO failure ...` 标签和百分比格式；JSON `thresholds.slo_failure_limits` 保存解析结果；gate schema 升至 `1.10`（bench schema 保持 `2.24`）。
- Makefile 新增 `gate-tool-slo`（对 `results/mock-tool-slo` 自检 `request_failed=0` 与 `tool[get_weather].max_call_wait_ms=0`），CI 门禁冒烟同步执行；测试增至 102 项（Linux 102 passed）：新增 `test_gate_slo_failure_limits`（多原因通过、超限、缺失原因按 0、旧结果缺字段、零样本、非法/重复参数与 CLI 成功/失败），全部 gate schema 断言更新至 1.10；README 新增 v0.31.0 章节并更新文件表、验证与已知限制。

## v0.30.0 — 2026-12-28

- `bench.py` 新增 `_slo_failure_reasons` 统一收集失败条件，`_meets_slo` 改为 `not _slo_failure_reasons(...)` 保持原判定；`summarize_level` 在启用 SLO 时新增档位 `slo_fail_counts`（`dict[str, int]`，键排序）：`ttft_ms`、`tpot_ms`、`itl_p95_ms`、`tool_failed_calls`、`tool_retries`、`tool_stats`、`tool[TOOL].METRIC` 与 HTTP 失败请求的 `request_failed`；未启用 SLO 为 `null`，全部达标为 `{}`。
- `analyze.py` 第 5 节 SLO 表新增 `Failure attribution` 列，按次数降序（同次数按名称）输出 `key=N`，无失败或旧结果缺字段显示 `-`；`summary.json` 的 `peak` 保留 `slo_fail_counts`。
- bench schema 升至 `2.24`，User-Agent 升至 `llm-serving-bench/2.24`（gate schema 保持 `1.9`）。
- 测试增至 101 项（Linux 101 passed）：新增 `test_slo_failure_attribution`（多条件命中、旧结果缺 `tool_stats`、ITL 无样本、HTTP 失败 `request_failed`、未启用为 null），扩展报告与 mock 端到端断言；全部 schema 断言更新至 2.24；README 新增 v0.30.0 章节并更新参数/文件表/验证/已知限制。

## v0.29.0 — 2026-12-28

- `bench.py` 新增按工具 SLO 预算：可重复 CLI `--slo-tool-limit TOOL:METRIC=VALUE`，支持 `failed_calls`/`retries`/`timeout_calls`/`deadline_calls`（非负整数）与 `max_call_wait_ms`（有限 >=0 毫秒）；`parse_slo_tool_limits` 校验格式、空工具名、未知指标、负值、非整数 count、NaN/inf 与重复 `TOOL:METRIC`，非法参数启动时报错。
- `_meets_slo` 扩展支持 `tool_limits`：启用后旧结果缺 `tool_stats` 判不达标；请求未调用的工具跳过（预算未使用），有统计时检查字段存在且为有限数值，count 指标按 `int(value) > int(limit)`、等待指标按 `value > limit` 判超限，与已有 SLO 指标共同决定 `slo_ok`。
- `summarize_level` / `summarize_timeseries` / `_attach_timeseries` 与 open/soak 路径传递 `slo_tool_limits`；档位 JSON、顶层 JSON、`summary.json` run 保留 `slo_tool_limits`（未配置为 `null`）；bench schema 升至 `2.23`，User-Agent 升至 `llm-serving-bench/2.23`（gate schema 保持 `1.9`）。
- `analyze.py` 的 SLO 表 limits 追加 `tool[TOOL].METRIC <= VALUE`（`max_call_wait_ms` 带 ` ms` 后缀）；summary runs 保留 `slo_tool_limits`；`run_all.sh` 新增 `SLO_TOOL_LIMITS`（空格分隔多个 spec）透传。
- Makefile `mock-tool-slo` 与 CI tool-slo 冒烟启用 `SLO_TOOL_LIMITS="get_weather:max_call_wait_ms=160 lookup_order:max_call_wait_ms=60"`；测试增至 100 项（Linux 100 passed）：新增 `test_slo_per_tool_limits_and_validation`（解析与非法校验、等待/计数/组合/超时/未调用工具/旧结果缺 `tool_stats`、时间桶与稳定性），扩展报告与 mock 端到端断言；全部 schema 断言更新至 2.23；README 新增 v0.29.0 章节并更新参数、环境变量、文件表、验证与已知限制。

## v0.28.0 — 2026-12-28

- `bench.py` 请求级 `tool_stats` 与档位 `tool_breakdown` 新增每个工具的 `avg_wait_ms`（`total_wait_ms/calls`，1 位小数）与 `max_call_wait_ms`（每个逻辑工具调用等待峰值，含重试/退避/deadline 截断等待）；`summarize_level` 聚合时保留各请求峰值最大值；`_finalize_tool_stats` 统一输出字段顺序。bench schema 升至 `2.22`，User-Agent 升至 `llm-serving-bench/2.22`。
- `analyze.py` 的 `Per-tool stats` 在累计等待后追加 `(avg X ms, max Y ms)`；旧结果缺 `avg_wait_ms` 时回退用 `total_wait_ms/calls`，缺 `max_call_wait_ms` 时省略 max 段。
- `gate.py` 的 `--tool-limit TOOL:METRIC=VALUE` 扩展支持 `avg_wait_ms` 与 `max_call_wait_ms` 毫秒上限（`VALUE >= 0`）；旧拆分可回退算均值，峰值字段缺失明确提示需 bench.py v0.28+；负值/非数值加载期报错。Markdown 表格与阈值行支持毫秒格式，JSON `thresholds.tool_limits` 保存原值；gate schema 升至 `1.9`。
- Makefile `gate-tool-deadline` 与 CI deadline 门禁追加 `get_weather:avg_wait_ms=30`、`lookup_order:max_call_wait_ms=40`；测试增至 99 项（Linux 99 passed）：新增每工具均值/峰值计算、`test_gate_per_tool_wait_limits`（通过/超限/旧结果回退与峰值缺失/零 calls/负值），扩展 deadline mock 与按工具统计测试断言；全部 schema 断言更新至 2.22 / gate 1.9；README 新增 v0.28.0 章节并更新参数、文件表、验证与已知限制。

## v0.27.0 — 2026-12-28

- `gate.py` 新增可重复 `--tool-limit TOOL:METRIC=RATE`（RATE 0–1）：基于 v0.26 的档位 `tool_breakdown`，对指定工具的 `failure_rate`（`failed_attempts/attempts`）、`retry_rate`（`retries/attempts`）、`timeout_rate`（`timeout_attempts/attempts`）或 `deadline_rate`（`deadline_calls/attempts`）设候选绝对上限；逐档检查，基线有同名工具拆分时同步输出 delta。
- 校验：`parse_tool_limits` 校验 `TOOL:METRIC=RATE` 格式、工具名非空、指标枚举、有限数值 0–1 与重复 `TOOL:METRIC`；非法参数在 `load_run` 阶段报错并以退出码 1 结束。候选缺少 `tool_breakdown`（提示需 bench.py v0.26+）、缺指定工具、`attempts<=0` 或分子字段缺失均判失败。
- 输出：检查指标名 `tool[<tool>].<metric>`，Markdown 阈值行追加 `per-tool limits: ...`，表格按百分比格式显示基线与 delta；JSON `thresholds.tool_limits` 记录解析后的列表；gate schema 升至 `1.8`（bench schema 保持 `2.21`）。
- Makefile `gate-tool-deadline` 与 CI deadline 门禁检查启用 `--tool-limit get_weather:deadline_rate=0.5 --tool-limit lookup_order:deadline_rate=0.5`；测试增至 97 项（Linux 97 passed）：新增 `test_gate_per_tool_limits`（四项指标/渲染/超限/缺工具/旧结果/零尝试/非法与重复参数/CLI 成功与失败），扩展 mock 端到端 deadline 门禁断言；全部 gate schema 断言更新至 1.8；README 新增 v0.27.0 章节并更新文件表、验证与已知限制。

## v0.26.0 — 2026-12-28

- `bench.py` 新增按工具维度统计：`_simulate_tool_round` 的 outcome 记录工具名，`one_request` 新增请求级 `tool_stats`（按工具名汇总 `calls` / `attempts` / `retries` / `failed_calls` / `failed_attempts` / `timeout_calls` / `timeout_attempts` / `deadline_calls` / `deadline_attempts` / `total_wait_ms`）；`summarize_level` 在成功请求上聚合为档位 `tool_breakdown`（旧结果缺 `tool_stats` 时为空对象）。
- `analyze.py` 在存在 `tool_breakdown` 时追加 `Per-tool stats (tag c=N): ...` 说明行（含 calls/attempts/retry/failed 及 timeout/deadline 细分/累计等待），summary 的 `peak` 保留 `tool_breakdown`；新增辅助 `_empty_tool_stat` / `_add_tool_stat` / `_finalize_tool_stats`。
- bench schema 升至 `2.21`，User-Agent 升至 `llm-serving-bench/2.21`（gate schema 保持 `1.7`）。`total_wait_ms` 为每个调用等待的累计值，并行多调用时与按轮 max/sum 的 `tool_wait_ms` / `avg_tool_wait_ms` 口径不同。
- 测试增至 96 项（Linux 96 passed）：新增 `one_request` 多工具统计（天气业务失败重试等待 + 订单成功）、档位聚合与旧结果空 breakdown、报告 `Per-tool stats` 与 summary 保留；扩展 deadline `one_request` 与端到端 mock 断言的 `tool_stats` / `tool_breakdown` / 报告行；全部 schema 断言更新至 2.21；README 新增 v0.26.0 章节并更新参数、文件表、验证与已知限制。

## v0.25.0 — 2026-12-28

- `bench.py` 新增工具调用总 deadline：CLI `--tool-deadline-ms`（默认 0 关闭，必须 >=0）与 JSONL `tool_policies.deadline_ms`（>=0 数值，0 为该工具关闭，未设置回退全局）；非法值/布尔/字符串带行号报错。单个调用累计尝试延迟、超时等待与重试退避。
- 语义：每次尝试可用等待为 `min(timeout_ms, 剩余 deadline)`；被 deadline 截断的尝试记为 `kind=deadline`（`deadline_attempts`），仍受单次 timeout 约束的记为 `kind=timeout`；业务失败后若退避等待 >= 剩余 deadline，则等待截到剩余预算并直接以 `kind=deadline` 结束。重试耗尽后 deadline 调用回填 `{"error":"tool_deadline_exceeded"}`；`deadline` 调用计入 `tool_failed_calls` 但不计入 `timed_out` / `tool_timeout_calls`。
- 请求新增 `tool_deadline_attempts` / `tool_deadline_calls`，档位新增同名字段与 `tool_deadline_rate = tool_deadline_calls / tool_attempts`；顶层新增 `tool_deadline_ms`；`prompt_file.tool_policy_keys` 增加 `deadline_ms`；bench schema 升至 `2.20`，User-Agent 升至 `llm-serving-bench/2.20`。
- `analyze.py` 在工具故障列与说明追加 deadline（`N failed (M deadline) / R retry`、`D deadline calls, deadline X%`），`Tool policy` 追加 `deadline_ms`，summary 保留新字段；`run_all.sh` 新增 `TOOL_DEADLINE_MS` 透传。
- `gate.py` 新增可选 `--max-tool-deadline-rate`（0–1）：候选 `tool_deadline_rate` 超限、字段缺失（提示需 v0.25+）或 `tool_attempts=0` 直接判失败；Markdown/JSON 阈值、表格、失败明细同步输出；gate schema 升至 `1.7`。
- 新增示例 `examples/tool_deadline_sample.jsonl`；Makefile 新增 `mock-tool-deadline`（PORT 18025）与 `gate-tool-deadline`；CI 新增 tool-deadline 冒烟（PORT 18016）与门禁检查。mock 下 4 请求合计 8 次尝试、4 次重试、4 个失败调用、`tool_deadline_attempts=2`、`tool_deadline_calls=4`、`tool_deadline_rate=50%`、`tool_failure_rate=100%`、`tool_retry_rate=50%`、`avg_tool_wait_ms=35ms`。
- 测试增至 95 项（Linux 95 passed）：新增 `deadline_ms` 加载与非法值校验、deadline 截断/退避耗尽/单次 timeout 优先/策略关闭 deadline 模拟、`one_request` deadline 错误回填、档位与报告 deadline 指标、gate deadline 率通过/超限/缺字段/零尝试/CLI、mock 端到端 deadline（含 gate）；全部 schema 断言更新至 2.20 / gate 1.7；README 新增 v0.25.0 章节并更新参数、环境变量、文件表、验证与已知限制。

## v0.24.0 — 2026-12-28

- `bench.py` 工具重试新增固定 / 指数退避与上限：CLI 新增 `--tool-retry-backoff-mode {fixed,exponential}`（默认 `fixed`）与 `--tool-retry-backoff-max-ms`（默认 2000，指数模式要求 max >= base）；JSONL `tool_policies` 新增可选 `retry_backoff_mode`（fixed/exponential）与 `retry_backoff_max_ms`（>=0）按工具覆盖，未知/非法值带行号报错。指数模式第 k 次失败后的等待为 `min(max, base × 2^(k-1))`；业务失败与超时共用生效策略；固定模式行为与旧版一致。
- `_simulate_tool_round` 新增 `retry_backoff_mode` / `retry_backoff_max_ms` 参数与 outcome 字段；`one_request` 与三个压测循环透传；顶层输出新增 `tool_retry_backoff_mode` / `tool_retry_backoff_max_ms`；`prompt_file.tool_policy_keys` 增加两个字段计数；bench schema 升至 `2.19`，User-Agent 升至 `llm-serving-bench/2.19`（gate schema 保持 `1.6`）。
- `analyze.py` 在指数模式时把 `Tool policy` 行显示为 `retry_backoff=X ms (exponential, max=Y ms)`，summary 保留两个新字段；`run_all.sh` 新增 `TOOL_RETRY_BACKOFF_MODE` / `TOOL_RETRY_BACKOFF_MAX_MS` 透传。
- 新增示例 `examples/tool_exp_backoff_sample.jsonl`；Makefile 新增 `mock-tool-exp-backoff`（PORT 18024）与 `gate-tool-exp-backoff`；CI 新增 tool-exp-backoff 冒烟（PORT 18015）及门禁检查。mock 下 4 请求合计 14 次尝试、10 次重试、4 个失败调用、`tool_retry_rate=71.43%`、`tool_failure_rate=100%`、`avg_tool_wait_ms=67.5ms`。
- 测试增至 89 项（Linux 89 passed）：新增退避模式/上限字段加载与非法值校验、指数递增与上限截断/按工具固定覆盖/超时复用模拟、`one_request` 指数与按工具覆盖、报告指数说明与 summary、mock 端到端指数退避（含 gate）；全部 schema 断言更新至 2.19；README 新增 v0.24.0 章节并更新参数、环境变量、文件表与已知限制。

## v0.23.0 — 2026-12-28

- `bench.py` `tool_policies` 新增按工具重试策略：每条工具规则可选 `max_retries`（>=0 整数）与 `retry_backoff_ms`（>=0 数值），可与已有 `fail_rate`、`timeout_ms` 组合；未知键、负值、布尔、非整数等非法输入在加载 JSONL 时带行号报错。`max_retries=0` 为单个工具关闭重试（覆盖全局 `--max-tool-retries`），`retry_backoff_ms=0` 关闭该工具退避；未设置字段回退全局 CLI。
- `_simulate_tool_round` 每个调用按工具名解析生效重试次数与退避；业务失败和超时失败共用该调用的生效策略，outcome 新增 `max_retries` / `retry_backoff_ms`；等待、尝试数、重试数、失败调用/尝试与超时统计口径不变。
- `prompt_file` 元数据新增 `tool_policy_rules`（策略规则总数）与 `tool_policy_keys`（各字段命中规则数）；`analyze.py` notes 追加 `Per-tool policies (tag): N rule(s) across M record(s) (...)`，summary 保留 prompt_file 元数据；bench schema 升至 `2.18`，User-Agent 升至 `llm-serving-bench/2.18`（gate schema 保持 `1.6`）。
- 新增示例 `examples/tool_retry_policy_sample.jsonl`（`get_weather` fail_rate=1、max_retries=2、backoff=25ms、延迟 10ms；`lookup_order` fail_rate=1、max_retries=0、延迟 20ms）；Makefile 新增 `mock-tool-retry-policy`（PORT 18023）与 `gate-tool-retry-policy`；CI 新增 tool-retry-policy 冒烟（PORT 18014）及门禁检查。mock 下 4 请求合计 8 次尝试、4 次重试、4 个失败调用、`tool_retry_rate=50%`、`tool_failure_rate=100%`、`avg_tool_wait_ms=50ms`。
- 测试增至 84 项（Linux 84 passed）：新增 `tool_policies` 重试字段加载与非法值校验、按工具 max_retries/退避（含超时与并行/串行）模拟、`one_request` 策略透传、报告 `Per-tool policies` 说明，以及 mock 端到端重试策略（含 gate 检查）；全部 schema 断言更新至 2.18；README 新增 v0.23.0 章节并更新参数、环境变量、文件表与已知限制。

## v0.22.0 — 2026-12-28

- `bench.py` 新增工具超时与按工具故障策略：JSONL 记录可选 `tool_policies`（工具名 → `{"fail_rate": 0–1, "timeout_ms": >=0}`，需先有 `tools`；未知键、越界值、非法类型带行号报错），按工具覆盖全局失败率与超时预算，`timeout_ms=0` 关闭该工具超时；新增 CLI `--tool-timeout-ms`（默认 0 关闭）作为全局每次工具尝试超时预算。采样延迟超过预算即判 `timeout` 失败且只计预算等待，重试耗尽后回填 `{"error":"tool_timeout"}`；每工具 `fail_rate` 可独立于全局 `--tool-fail-rate` 生效，超时与业务失败共用 `--max-tool-retries` 与退避。
- 请求新增 `tool_timeout_attempts` / `tool_timeout_calls`，档位新增同名汇总与 `tool_timeout_rate`（超时尝试 ÷ 工具尝试）；顶层新增 `tool_timeout_ms`，`prompt_file` 元数据新增 `tool_policy_records`；bench schema 升至 `2.17`，User-Agent 升至 `llm-serving-bench/2.17`。
- `gate.py` 新增可选 `--max-tool-timeout-rate`（0–1）：候选 `tool_timeout_rate` 超限、字段缺失（提示需 v0.22+）或 `tool_attempts=0` 直接判失败；Markdown/JSON 阈值、表格、失败明细同步输出；gate schema 升至 `1.6`。
- `analyze.py` 在工具故障列与说明中追加超时（`N failed (M timeout) / R retry`、`timeout X%`），`Tool policy` 追加 `timeout_ms`，summary 保留 `tool_timeout_ms`；`run_all.sh` 新增 `TOOL_TIMEOUT_MS` 透传；示例新增 `examples/tool_timeout_policy_sample.jsonl`；Makefile 新增 `mock-tool-timeout` / `gate-tool-timeout`；CI 新增工具超时策略冒烟（PORT 18013）与门禁检查。
- 测试增至 79 项（Linux 79 passed）：新增 `tool_policies` 加载与非法输入校验、`_simulate_tool_round` 超时/按工具 fail_rate/覆盖全局超时、`one_request` 超时错误回填、档位与报告超时指标、gate 超时阈值通过/超限/缺字段/零尝试/CLI、mock 端到端超时策略（6 次尝试、2 次超时调用、超时率 66.7%、等待 65 ms）；全部 schema 断言更新至 2.17 / gate 1.6；README 新增 v0.22.0 章节并更新参数、环境变量、文件表与已知限制。

## v0.21.0 — 2026-12-28

- `bench.py` 新增 `--slo-max-tool-failed-calls` 与 `--slo-max-tool-retries`（默认 -1 关闭，0 允许零失败/零重试）：单请求 `tool_failed_calls` 或 `tool_retries` 超过预算即判 SLO 未达标；任一预算启用即开启 SLO/goodput 统计，与 TTFT/TPOT/ITL p95 阈值同时生效。
- `slo_attainment`、`goodput_rps`、时间桶 `slo_attainment` 与 soak `stability.slo_attainment_min` 同步按工具预算收紧；档位与顶层新增 `slo_max_tool_failed_calls` / `slo_max_tool_retries`；bench schema 升至 `2.16`，User-Agent 升至 `llm-serving-bench/2.16`（gate schema 保持 `1.5`）。
- `analyze.py` 第 5 节 `SLO limits` 追加 `tool failed calls <= N`、`tool retries <= N`，summary run 保留两个预算字段；`run_all.sh` 新增 `SLO_MAX_TOOL_FAILED_CALLS` / `SLO_MAX_TOOL_RETRIES` 透传；Makefile 新增 `mock-tool-slo`；CI 新增工具预算 SLO 冒烟（PORT 18012）。
- 测试增至 73 项（Linux 73 passed）：新增 `test_slo_tool_budgets_goodput_and_timeseries`（预算 SLO、仅重试预算、goodput 与时间桶）、扩展报告 limits 检查与工具失败 mock 端到端预算断言；全部 schema 断言更新至 2.16；README 新增 v0.21.0 章节并更新参数/环境变量/文件表/已知限制。

## v0.20.0 — 2026-12-28

- `gate.py` 新增可选工具故障门禁：`--max-tool-failure-rate`（候选档位 `tool_failure_rate` 上限，0–1）、`--max-tool-retry-rate`（候选档位 `tool_retry_rate` 上限，0–1）与 `--max-tool-wait-increase-pct`（候选 `avg_tool_wait_ms` 相对基线涨幅上限，%）。启用工具故障率阈值时候选缺少对应字段或 `tool_attempts` 为 0 直接判失败；启用工具等待阈值时任一侧缺 `avg_tool_wait_ms` 判失败，基线 0 ms 且候选 0 ms 通过、候选 >0 ms 判失败。
- gate Markdown 阈值行与表格追加 `tool failure rate` / `tool retry rate` / `avg tool wait ms`；JSON `thresholds` 记录三项新阈值，gate schema 升至 `1.5`（bench schema 仍为 `2.15`）。
- Makefile 新增 `gate-tool-fail`（基于 `make mock-tool-fail` 产物自比）；CI 回归门禁冒烟追加工具失败 mock 的 `--max-tool-failure-rate 1.0 --max-tool-retry-rate 0.5 --max-tool-wait-increase-pct 100` 检查；README 新增 v0.20.0 章节并更新文件表/验证/已知限制。
- 测试增至 72 项（Linux 72 passed）：新增 `test_gate_tool_fault_checks`，覆盖三项阈值通过、超限失败、旧结果缺字段失败、无工具尝试保护、零基线处理与 CLI 透传；gate schema 断言更新至 1.5。

## v0.19.0 — 2026-12-28

- `bench.py` 多轮工具回路新增工具失败与重试模拟：`--tool-fail-rate`（每次工具尝试失败概率 0–1）、`--max-tool-retries`（每个失败调用最多重试次数）、`--tool-retry-backoff-ms`（重试前固定等待，默认 50 ms）。每次尝试重新采样延迟（含 `--tool-delay-jitter-ms`），重试次数与退避计入 `tool_wait_ms`；重试耗尽后把 `{"error":"tool_failed"}` 作为 `role=tool` 结果回填并继续下一轮模型请求；并行/串行语义仍按每轮全部调用总等待取 max/sum。
- 请求新增 `tool_attempts` / `tool_retries` / `tool_failed_calls` / `tool_failed_attempts`；档位新增同名汇总与 `tool_retry_rate`、`tool_failure_rate`；顶层新增 `tool_fail_rate`、`max_tool_retries`、`tool_retry_backoff_ms`；schema 升至 `2.15`，User-Agent 升至 `llm-serving-bench/2.15`（gate schema 保持 `1.4`）。
- `analyze.py` 在存在工具故障/重试时追加 `tool faults @peak` 列（`N failed / M retry`）与 `Tool faults`、`Tool policy` 说明，summary 保留新配置与统计字段。
- `run_all.sh` 新增 `TOOL_FAIL_RATE` / `MAX_TOOL_RETRIES` / `TOOL_RETRY_BACKOFF_MS` 透传；Makefile 新增 `mock-tool-fail`；CI 新增工具失败重试冒烟步骤（PORT 18011）。
- 测试增至 71 项（Linux 71 passed）：新增 `_simulate_tool_round` 全失败/无失败/无重试/部分失败确定性、档位工具故障汇总、`one_request` 耗尽后错误回填、报告故障列与 notes、mock 端到端；schema 断言更新至 2.15；README 更新 v0.19.0 章节与已知限制。

## v0.18.0 — 2026-12-28

- `bench.py` 新增 `--slo-itl-p95-ms`：成功请求新增 `itl_p95_ms`（跨轮 ITL 列表的最近秩 p95）；`summarize_level` 与 `summarize_timeseries` 通过共用 `_meets_slo` 同时检查 TTFT、TPOT 与单请求 ITL p95，任一已启用指标超限即不算达标。启用该 SLO 时，没有 ITL 样本（如只有 1 个输出 token）的成功请求判未达标；未启用时行为不变。档位与顶层新增 `slo_itl_p95_ms`，`slo_attainment`/`goodput_rps`、时间桶 `slo_attainment`、soak `stability.slo_attainment_min` 同步生效；schema 升至 `2.14`，User-Agent 升至 `llm-serving-bench/2.14`（gate schema 保持 `1.4`）。
- `analyze.py`：summary 保留 `slo_itl_p95_ms`，第 5 节 `SLO limits` 追加 `ITL p95 <= X ms`。
- `run_all.sh` 新增 `SLO_ITL_P95_MS` 透传；Makefile 新增 `mock-soak-itl`；CI soak 冒烟启用 `SLO_ITL_P95_MS=100000`。
- 测试增至 66 项（Linux 66 passed）：新增 ITL p95 SLO 达标/超限/无样本失败、`itl_ms` 回退、时间桶与稳定性最小达标率、报告 SLO limits 及 mock 端到端；全部 schema 断言更新至 2.14。
- README 更新顶部版本（补齐 v0.17 遗漏的版本号）、ITL SLO 章节、环境变量/参数/文件表与已知限制。

## v0.17.0 — 2026-12-27

- `gate.py` 新增可选 ITL 绝对阈值 `--max-itl-p95-ms` 与 `--max-itl-max-ms`：按共有档位检查候选 `itl_p95_ms` / `itl_max_ms` 是否超过上限；未启用时行为不变；启用时旧候选缺少对应字段或为 null（旧结果或每个成功请求只有 1 个输出 token）直接判失败，detail 提示需要 bench.py v0.16+。阈值、检查行（`ITL p95 ms` / `ITL max ms`，阈值格式 `<= X.XX ms`）、Markdown 报告与 JSON `thresholds`/`failures` 同步输出；gate JSON schema 升至 `1.4`（bench schema 仍为 `2.13`）。
- `tests/test_bench.py` 增至 65 项（Linux 65 passed）：新增 ITL p95/max 通过、超限失败、旧结果缺字段失败及 CLI 透传；现有 gate schema 断言更新为 1.4。
- CI 回归门禁冒烟追加 `--max-itl-p95-ms 100000 --max-itl-max-ms 100000` 兼容性检查；README 新增 v0.17.0 说明并更新已知限制。

## v0.16.0 — 2026-12-27

- `bench.py` 新增流式 token 间隔（ITL）采样：`_stream_round` 记录每个 content/tool_call delta 的到达时刻，同一 HTTP 轮内相邻样本差值写入 `itl_ms`；`one_request` 跨轮累计 `itl_ms`（不包含轮间工具等待），成功请求保留该列表。档位汇总新增 `itl_sample_count`、`itl_p50_ms`、`itl_p95_ms`、`itl_p99_ms`、`itl_max_ms`、`avg_itl_ms`（无样本时 null/0，兼容旧结果）；schema 升至 `2.13`，User-Agent 升至 `llm-serving-bench/2.13`。
- `analyze.py`：任一档有 ITL 样本时运行汇总表追加 `ITL p95 @peak` 列，summary `peak` 保留全部 ITL 指标。
- 测试增至 64 项（Linux 64 passed）：新增 ITL 档位汇总与旧结果兼容、报告 `ITL p95 @peak` 列、`one_request` 跨工具轮累计 ITL，以及 `MOCK_TOKEN_MS=12` 的 mock 端到端（2 请求 × 5 token → 8 个间隔样本，schema 2.13）。

## v0.15.0 — 2026-12-27

- `gate.py` 新增可选质量阈值 `--max-retry-rate` 与 `--max-truncated-rate`（0–1）：按共有档位检查候选 `retry_rate` / `truncated_rate` 是否超限；默认不启用，不影响旧行为；启用时旧候选项缺少对应字段直接失败并提示需要 bench.py v0.13+/v0.14+。阈值、检查行、Markdown 报告与 JSON `thresholds`/`failures` 同步输出；gate JSON schema 升至 `1.3`（bench schema 仍为 `2.12`）。
- `tests/test_bench.py` 增至 60 项（Linux 60 passed）：新增 gate 重试率/截断率通过、超限失败、旧结果缺字段失败及 CLI 透传；现有 gate schema 断言更新为 1.3。
- CI 回归门禁冒烟追加对 `results/mock-ci-truncated/mock_tp1_cache_on.json` 的检查：`--max-error-rate 0.5 --max-retry-rate 0.5 --max-truncated-rate 0.5`。

## v0.14.0 — 2026-12-27

- `bench.py` 流完整性跟踪：`_stream_round` 记录 `[DONE]` 与 `finish_reason`，仅两者同时出现时 `stream_complete=true`；成功请求保留该字段，多轮工具回路任一轮不完整即整请求不完整。新增 `--strict-stream`：已流出 token 但缺少 `[DONE]` 或 `finish_reason` 时记为失败 `error_kind="truncated"`（不重试）；默认宽松模式保持原成功口径。档位新增 `truncated_requests`/`truncated_rate`；顶层新增 `strict_stream`；schema 升至 `2.12`，User-Agent 升至 `llm-serving-bench/2.12`。
- `analyze.py`：存在截断流时运行汇总追加 `truncated @peak` 列，表后输出 `Truncated streams (...)`；summary runs 保留 `strict_stream` 与 `truncated_breakdown`。
- `tools/mock_server.py`（v2.4）新增 `MOCK_TRUNCATE_COUNT`，对前 N 个流式请求在输出 token 后省略最终 finish 帧与 `[DONE]`；`run_all.sh` 新增 `STRICT_STREAM`/`MOCK_TRUNCATE_COUNT`；Makefile 新增 `make mock-truncated`（PORT 18018）；CI 新增 strict-stream 截断冒烟步骤（PORT 18009）。
- 测试增至 59 项（Linux 59 passed）：新增截断流汇总与旧结果兼容、报告 `truncated @peak`/说明/summary、`one_request` 宽松/严格流完成判定，以及 mock 严格截断与宽松截断双端到端。

## v0.13.0 — 2026-12-27

### Added

- `bench.py` 瞬态失败重试：新增 `--max-retries N`（默认 0，>=0 校验）、`--retry-backoff-ms`（默认 100）、`--retry-backoff-max-ms`（默认 2000，且 >= base）。仅当 HTTP 轮次在尚未收到任何 token 前失败且可重试时重试：HTTP 408/429/500/502/503/504 或连接/传输异常；HTTP 4xx（非 408/429）、无 token 流、已流出 token 后的断流不重试，避免重复执行或掩盖协议错误。退避为指数 `min(max, base × 2^(k-1))`，多轮工具回路按每轮分别重试。
- `bench.py` 失败分类与重试计数：`_failure_kind_for_status` 输出 `http_429`/`http_timeout`/`http_5xx`/`http_4xx`/`http_other`，`_classify_stream_exception` 输出 `timeout`/`connect`/`stream`/`transport`/`other`，无 token 流为 `no_tokens`。每个请求新增 `attempts`/`retries`；档位汇总新增 `error_kinds`、`retried_requests`、`total_retries`、`retry_rate`、`avg_retries`。顶层新增 `max_retries`/`retry_backoff_ms`/`retry_backoff_max_ms`；schema 升至 `2.11`，User-Agent 升至 `llm-serving-bench/2.11`。
- `analyze.py`：有重试活动时运行汇总表追加 `retries @peak` 列（如 `1 req / 2 retry`），表后输出 `Failure kinds (...)` 与 `Retry policy (...)`；summary runs 保留 `max_retries`/`retry_backoff_ms`/`retry_backoff_max_ms` 与 `error_breakdown`。
- `tools/mock_server.py`（v2.3）支持 `MOCK_FAIL_COUNT` / `MOCK_FAIL_STATUS`，对前 N 个聊天请求注入指定 HTTP 错误；`run_all.sh` 增加 `MAX_RETRIES`/`RETRY_BACKOFF_MS`/`RETRY_BACKOFF_MAX_MS` 与 mock 故障注入透传；Makefile 新增 `make mock-retry`（PORT 18017）；CI 新增 transient-failure retry mock 冒烟步骤（PORT 18008，2 次 429 后恢复）。
- 测试增至 55 项（Linux 55 passed）：新增失败分类与指数退避辅助、档位失败分类/重试汇总、报告 `retries @peak` 与失败分类/重试策略说明、`one_request` 通过/非重试/耗尽三条路径（monkeypatch `_stream_round`），以及 mock 429 重试恢复与 503 重试耗尽端到端（schema 2.11、`error_kinds`、`total_retries`）。

## v0.12.0 — 2026-12-27

### Added

- `bench.py` 工具延迟抖动：新增 `--tool-delay-jitter-ms`（默认 0，>=0 校验）；每个 tool call 的模拟延迟变为 `max(0, base + Uniform(-jitter, +jitter))`（base 仍按记录 `tool_delays` 优先，否则 `--tool-delay-ms`）。抖动由每请求独立 RNG 生成，种子 `seed * 1_000_003 + request_index * 7919 + 17`，同一 `--seed` 与请求序号复跑得到相同等待；warmup 仍不启用工具延迟/抖动。
- `bench.py` 新增 `--tool-exec-mode parallel|sequential`（默认 `parallel`）：`parallel` 同一 assistant 消息内多个 tool call 取最大等待，`sequential` 取所有调用等待之和；多调用同时抖动时先逐调用采样抖动再取 max/sum。`_tool_round_wait_ms` 新增 `jitter_ms`/`rng`/`exec_mode` 参数并校验非法执行模式。顶层输出新增 `tool_delay_jitter_ms`（0 → null）与 `tool_exec_mode`；schema 升至 `2.10`，User-Agent 升至 `llm-serving-bench/2.10`。
- `analyze.py`：summary 的 run 同步保留 `tool_delay_jitter_ms` 与 `tool_exec_mode`；`tool wait @peak` 列与模型/工具耗时统计口径不变。
- `run_all.sh` 新增 `TOOL_DELAY_JITTER_MS` / `TOOL_EXEC_MODE` / `SEED`（`--seed` 透传）；Makefile 新增 `make mock-tool-jitter`（PORT 18016）；CI 新增 tool-delay jitter sequential mock 冒烟步骤（PORT 18007，`SEED=7`）。
- 测试增至 49 项（Linux 49 passed）：新增串行求和、非法执行模式报错、抖动同种子确定性/区间/非负裁剪断言，报告 summary 元数据断言，以及 jitter+sequential mock 端到端（schema 2.10、按同一 RNG 公式核对 `avg_tool_wait_ms`，`make mock-tool-jitter` 实测 55.1 ms）。

## v0.11.0 — 2026-12-27

### Added

- `bench.py` 工具执行耗时模拟：JSONL 记录级可选 `tool_delays`（对象：工具名 → 非负毫秒数，必须与 `tools` 同用，否则带行号报错）；新增 `--tool-delay-ms` 默认延迟（默认 0，>=0 校验）；`prompt_file` 元数据新增 `tool_delay_records`，顶层输出新增 `tool_delay_ms`。仅当本轮返回 `tool_calls` 且还要继续下一轮时按配置 sleep：同一 assistant 消息内的并行调用取最大延迟，命中 `tool_delays` 优先，否则用 `--tool-delay-ms`；到轮数上限或 `--max-tool-rounds 1` 不等待。新增 `_tool_round_wait_ms` 计算单轮等待。
- `bench.py` 请求级新增 `tool_wait_ms`（模拟工具耗时之和）、`model_latency_ms`（端到端减去工具耗时）与 `model_tpot_ms = (model_latency_ms − TTFT) / (tokens − 1)`；原有 `latency_ms` / `tpot_ms` 保持端到端口径（含工具等待）兼容旧结果。档位汇总新增 `avg_tool_wait_ms`、`avg_model_latency_ms`、`avg_model_tpot_ms`。schema 升至 `2.9`。
- `analyze.py`：存在工具等待（`avg_tool_wait_ms > 0`）时运行汇总表追加 `tool wait @peak` 列（毫秒）；summary 顶层 run 增加 `tool_delay_ms`，`peak` 保留工具等待与模型耗时字段。
- `examples/tool_loop_delay_sample.jsonl`（2 条带 `tool_delays` 的多轮工具回路示例：`get_weather` 80ms、`lookup_order` 30ms）；`run_all.sh` 新增 `TOOL_DELAY_MS`；Makefile 新增 `make mock-tool-delay`（PORT 18015）；CI 新增 tool-delay tool-loop mock 冒烟步骤（PORT 18006）。
- 测试 48 项（Linux 48 passed）：新增 `tool_delays` 加载与非法值校验、`_tool_round_wait_ms` 并行取最大/默认回退/空调用、档位工具等待与模型耗时汇总、报告 `tool wait @peak` 列与 `tool_delay_ms` 元数据，以及 tool-delay mock 端到端（schema 2.9、`avg_rounds=2.0`、`avg_tool_wait_ms=55.0`、`avg_model_latency_ms > 0`、报告列与 summary 校验）。

## v0.10.0 — 2026-12-27

### Added

- `bench.py` 多轮工具调用回路：新增 `--max-tool-rounds N`（默认 1，等于 v0.9 单请求行为）。N>1 且本轮响应流式返回 `tool_calls` 时，客户端把分片合并为完整调用（`id` / `function.name` / `function.arguments`），追加 assistant `tool_calls` 消息和每个调用一条 `role="tool"` 消息（`tool_call_id` 对应，内容按工具名取记录级 `tool_results`，缺省 `{"ok":true}`），带原 `tools`/`tool_choice` 继续下一轮，直到拿到非工具响应或用尽轮数。JSONL 记录新增可选 `tool_results`（对象：工具名 → 字符串，必须与 `tools` 同用，否则带行号报错），`prompt_file` 元数据新增 `tool_result_records`。顶层输出新增 `max_tool_rounds`；每个成功请求新增 `rounds`，`tool_calls` 改为所有轮次 tool call 总数。TTFT 取第一轮首个 token，`latency_ms` 为回路端到端，`tokens` 为各轮 tokens 之和，`tpot_ms` 按端到端均摊（含轮间往返）。schema 升至 `2.8`，旧结果保持兼容。
- `bench.py` 档位汇总新增 `tool_loop_requests`（`rounds > 1` 的成功请求数）与 `avg_rounds`（成功请求平均 HTTP 轮数，旧结果缺 `rounds` 时按 1 计）；`tool_call_requests` / `tool_call_rate` / `avg_tool_calls` 按全部轮次累计。
- `analyze.py`：存在多轮回路（`avg_rounds > 1`）时运行汇总表追加 `rounds @peak` 列（两位小数）；summary runs 保留 `max_tool_rounds`，`peak` 含 `avg_rounds`、`tool_loop_requests`。
- `tools/mock_server.py`（v2.2）：请求消息里已含 `role="tool"` 时改为流式返回普通文本（`finish_reason="length"`），模拟消费工具结果后的最终回答，使 tool loop 可在 CPU 冒烟。
- `examples/tool_loop_sample.jsonl`（2 条：单轮 + 多轮 messages，均带 `tools`、`tool_results`、`max_tokens` 覆盖）；`run_all.sh` 新增 `MAX_TOOL_ROUNDS`；Makefile 新增 `make mock-tool-loop`（PORT 18014）；CI 新增 tool-loop replay mock 冒烟步骤（PORT 18005）。
- 新增确定性门禁夹具 `examples/gate_soak_base.json` / `examples/gate_soak_candidate.json`（带 `stability` 与 `server_metrics`，候选轻微退化且在所有阈值内）；`Makefile` 新增 `make gate-example`。CI 门禁冒烟改用夹具验证稳定性/服务端阈值（`PASS`），live soak 产物仅做宽松阈值的 schema/CLI 兼容冒烟，避免共享 runner 的桶级计时抖动误报失败（修复 v0.10.0 首轮 CI Python 3.12 门禁 `exit 2`）。
- 测试 44 项（Linux 44 passed）：新增 `tool_results` 加载校验、`_merge_tool_call_delta` 分片拼接、档位 `avg_rounds`/`tool_loop_requests` 汇总、报告 `rounds @peak` 列，以及 tool-loop mock 端到端（`rounds=2`、`avg_rounds=2.0`、`tool_loop_requests=4`、`avg_tool_calls=1.0`、`avg_output_tokens=40.0`）。

## v0.9.0 — 2026-12-27

### Added

- `bench.py` 工具调用（tool / function calling）回放：`--prompt-file` 的 JSONL 记录新增可选 `tools`（非空对象数组）与 `tool_choice`（字符串或对象，必须与 `tools` 同用）；`prompt_file` 元数据新增 `tool_records`。`one_request` 将 `tools`/`tool_choice` 原样放入 `/v1/chat/completions` 请求体，并解析流式 `delta.tool_calls`（function name 或非空 arguments 片段）：TTFT 在首个 tool_call 片段到达时计时，缺少 `usage` 时按 content + tool_call 片段近似 token；每个成功请求记录 `tool_calls`（不同 index 计数）与 `finish_reason`。schema 升至 `2.7`，旧结果保持兼容。
- `bench.py` 档位汇总新增 `tool_call_requests`、`tool_call_rate`（返回 ≥1 个 tool call 的成功请求 ÷ 总请求数）与 `avg_tool_calls`（成功请求平均 tool call 数）；纯文本负载恒为 0。
- `tools/mock_server.py`：当请求带非空 `tools` 且 `tool_choice != "none"` 时，按 `max_tokens` 分片流式返回 `delta.tool_calls`（首个分片带 id + functions.name，末片 `finish_reason="tool_calls"`，usage 与 token 计数口径不变），用于 CPU 冒烟。
- `analyze.py`：运行汇总表在存在 tool call 活动时追加 `tool calls @peak` 列（百分比），数据集 prompt 描述追加 `, N with tools`；summary 的 `peak` 保留相关字段。
- `examples/tool_replay_sample.jsonl`（1 条单轮 + 1 条多轮，均带 `tools`，含 `tool_choice` 对象与 `max_tokens` 覆盖）；Makefile 新增 `make mock-tools`；CI 新增 tool-calling replay mock 冒烟步骤（PORT 18004）。
- 测试增至 39 项（Linux 39 passed）：新增 JSONL `tools`/`tool_choice` 加载与校验、`_delta_token_signal` 文本/工具调用/空分片解析、档位 tool call 指标汇总、报告 `tool calls @peak` 列与数据集 tools 标注、tool-calling mock 端到端（`tool_call_rate == 1.0`、`avg_tool_calls == 1.0`、报告与 summary 校验）。

## v0.8.0 — 2026-12-27

### Added

- `bench.py` 服务端指标逐桶对齐：`--metrics-url` 与 `--bucket-seconds` 同时开启时新增 `levels[].server_series`（`bucket_seconds`、`samples_total`、`buckets[]`）。Prometheus 快照按 `t_s` 归入 `[k*B, (k+1)*B)`，结束快照夹入末尾桶；每桶含 `bucket`/`start_s`/`end_s`/`duration_s`/`partial`/`samples`/`counters`/`rates`/`prefix_cache_hit_rate`/`gauges`。Counter 差值以“上一桶最后一个快照”为基线（首桶用桶内首样本），空桶不跨桶累计；`rates` 按参与差值的快照实际时间跨度归一化（partial 桶不因桶宽短而虚高）。schema 升至 `2.6`，旧结果保持兼容。
- `analyze.py`：追加第 8 节 `Server metrics time series (vLLM Prometheus)`（每档一行概览 + 每桶明细：prompt/gen tok/s、req/s、cache hit、preemptions、KV cache/running/waiting max；超过 60 桶省略 Markdown 明细），summary runs 增加 `server_time_series`。
- `gate.py`：新增可选服务端阈值 `--min-prefix-cache-hit-rate`、`--max-kv-cache-usage`（0–1）、`--max-preemptions`，默认 `None` 不影响旧行为；启用任一阈值而候选缺 `server_metrics` 记 `server_metrics` 失败，指标为 null 亦判失败；gate JSON schema 升至 `1.2`，Markdown 报告与 `thresholds` 同步展示。
- CI 门禁冒烟追加 `--min-prefix-cache-hit-rate 0 --max-kv-cache-usage 0.5`。
- 测试增至 34 项（Linux 34 passed）：新增服务端分桶对齐（首桶 / 跨桶基线 / 空桶 / partial 桶）、报告第 8 节与 summary、gate 服务端通过 / 失败 / 缺指标，soak mock 端到端校验 `server_series`（`samples_total` 与桶内样本总数一致）。

## v0.7.0 — 2026-12-27

### Added

- `bench.py` 可选 Prometheus 服务端指标采样：`--metrics-url` 与 `--metrics-interval`（默认 1.0s）在每档开始前、运行中与结束后抓取 vLLM `/metrics`；只保留识别到的 vLLM 指标并按标签求和，输出 `levels[].server_metrics`（`samples`、`elapsed_s`、`counters`、`rates`、`prefix_cache_hit_rate`、`gauges`、`warnings`）。抓取失败不中断压测；计数器重置时差值置 null 并告警。schema 升至 `2.5`，顶层记录 `metrics_url` / `metrics_interval`。
- `analyze.py`：存在服务端指标时追加第 7 节 `Server metrics (vLLM Prometheus)`（samples、prompt tok/s、gen tok/s、req/s、cache hit、KV cache max、running max、waiting max、preemptions），summary runs 增加 `metrics_url`、`metrics_interval`、`server_metrics`。
- `gate.py`：候选档带 `stability` 时追加 soak 稳定性检查——`output_tps_drift_pct` 不低于 `-max_output_tps_drift_pct`（默认 15%）、`ttft_p95_drift_pct` 不高于 `--max-ttft-p95-drift-pct`（默认 25%）、可选 `--max-output-tps-cv-pct`、`--max-stability-error-rate`（默认 0.01）与可选 `--min-stability-slo-attainment`；无 stability 的短测/旧结果自动跳过。gate JSON schema 升至 `1.1`。
- `tools/mock_server.py` 暴露 vLLM 风格 `/metrics`（running/waiting、gpu cache usage、prompt/generation tokens、success、prefix cache queries/hits），用于 CPU 冒烟。
- `run_all.sh` 支持 `METRICS_URL` / `METRICS_INTERVAL`；`make mock-soak` 与 CI soak 步骤启用 mock metrics；CI 门禁冒烟增加 soak 稳定性门禁校验。
- 测试增至 31 项（Linux 31 passed）：新增 Prometheus 解析与服务端指标汇总（含计数器重置）、报告第 7 节与 summary、gate 稳定性通过/失败检查，soak mock 端到端加入 metrics 采样与断言。

## v0.6.0 — 2026-12-27

### Added

- `bench.py` 闭环持续压测：`--soak-seconds N` 让每个 `--concurrency` 档位持续运行 N 秒（替代 `--num-prompts`，到期停止发新请求并排空在途请求），档位输出 `soak=true`、`duration_s`、`target_concurrency`；`load_mode` 仍为 `closed`。
- `--bucket-seconds B`（closed/open 通用）：按请求完成时间分桶，输出 `series`（每桶 `start_s`/`end_s`/`duration_s`/`partial`/`n`/`ok`/`fail`/`error_rate`/`output_tps`/`rps`/`ttft_p95_ms`/`tpot_p95_ms`/`latency_p95_ms`/可选 `slo_attainment`）与 `stability`（`mean_output_tps`、`output_tps_cv_pct`、`output_tps_drift_pct`、`ttft_p95_drift_pct`、`max_error_rate`、`slo_attainment_min` 等）；末尾未满桶按实际宽度归一化、标记 `partial` 并从 CV/漂移中排除。schema 升至 `2.4`，旧结果保持兼容。
- `analyze.py`：存在系列数据时追加第 6 节 `Time-series stability (soak)`（稳定性汇总 + 每桶明细，超过 60 桶时明细省略但完整系列进入 `summary.json` 的 `time_series`）；summary runs 增加 `soak_seconds`、`bucket_seconds`。
- `run_all.sh` 支持 `SOAK_SECONDS` / `BUCKET_SECONDS`；Makefile 新增 `make mock-soak`；CI 新增 closed-loop soak mock 冒烟步骤。
- 测试增至 28 项（Linux 28 passed）：新增时间序列分桶/漂移/部分桶、报告第 6 节与 summary、closed soak mock 端到端（含分桶与报告校验），open mock 端到端增加分桶断言。

## v0.5.0 — 2026-12-27

### Added

- `bench.py --prompt-file PATH`：JSONL 自定义流量回放，每行支持 `prompt`（单轮字符串）或 `messages`（OpenAI 多轮对话数组），可选 `max_tokens` 按记录覆盖 `--output-tokens`、可选 `id` 追溯；请求按记录顺序循环，闭环与开环共用同一选取逻辑。
- 启动时严格校验 JSONL（带行号报错），输出 `prompt_mode="dataset"` 与 `prompt_file` 元数据（`name`、`sha256`、`records`、`multi_turn_records`、`max_tokens_overrides`）；schema 升至 `2.3`，旧结果保持兼容。
- `analyze.py`：运行汇总表对数据集回放显示 `dataset(N rec, M multi-turn)`，summary runs 保留 `prompt_file`。
- `examples/replay_sample.jsonl`（2 条单轮 + 2 条多轮、含 `max_tokens` 覆盖）；`run_all.sh` 支持 `PROMPT_FILE`；Makefile 新增 `make mock-replay`；CI 新增 dataset replay mock 冒烟步骤。
- 测试增至 25 项（Linux 25 passed；Windows 22 passed, 3 skipped）：新增 JSONL 加载与循环选取、数据集报告元数据、replay mock 端到端（含按记录 `max_tokens` 覆盖验证）。

## v0.4.0 — 2026-12-27

### Added

- `bench.py` 新增开环到达率模式：`--load-mode open`、`--request-rate`（逗号分隔多个目标 req/s）、`--duration`、`--arrival-process constant|poisson`；输出 `request_rate_rps`、`duration_s`、`arrival_process`、`peak_in_flight`、`avg_in_flight`，并复用 TTFT/TPOT/吞吐/错误率/SLO/goodput 统计；schema 升至 `2.2`。
- `analyze.py`：第 4 节支持 closed-loop 并发曲线与 open-loop 请求率表并存，第 5 节 SLO 表按 `c=<n>` / `r=<n>rps` 显示档位；summary runs 增加 `load_mode`、`request_rates`、`duration_s`、`arrival_process`；旧结果保持兼容。
- `gate.py`：按档位类型（并发或目标请求率）匹配基线/候选，输出与 Markdown 使用 `c=<n>` / `r=<n>rps`，缺失档位与阈值检查对两种模式通用。
- `run_all.sh` 支持 `LOAD_MODE=closed|open`、`REQUEST_RATES`、`DURATION`、`ARRIVAL_PROCESS`；Makefile 新增 `make mock-open`；CI 增加 open-loop mock 冒烟步骤。
- 测试增至 22 项（Windows 19 passed, 3 skipped）：覆盖请求率解析、constant/Poisson 到达计划、open 汇总、报告请求率表、open 门禁、open mock 端到端。

## v0.3.0 — 2026-12-27

### Added

- `bench.py --slo-ttft-ms` / `--slo-tpot-ms`（0 关闭）：每个并发档新增 `slo_ok`、`slo_attainment`（达标请求 ÷ 全部请求，失败计入分母）与 `goodput_rps`（达标成功请求 ÷ 墙钟秒数）；原始 JSON schema 升至 `2.1`，旧结果仍可被 `analyze.py` 读取。
- `gate.py`：基线 vs 候选原始 JSON 回归门禁，逐并发档检查 output tok/s 跌幅、TTFT p95 涨幅、TPOT p95 涨幅、候选错误率上限，以及可选的 SLO 达成率跌幅（`--max-slo-drop-points`）；支持 `--allow-missing`、Markdown/JSON 输出，退出码 `0` 通过、`2` 回归/覆盖失败、`1` 输入错误。
- `analyze.py`：在检测到 SLO 字段时，运行汇总表增加 `SLO attain @peak`、`goodput rps @peak` 列，并生成第 5 节 `SLO attainment & goodput` 表。
- `run_all.sh`：支持 `SLO_TTFT_MS` / `SLO_TPOT_MS` 透传给 `bench.py`，以及 `GATE_BASELINE` / `GATE_CANDIDATE` 在矩阵与报告生成后自动运行门禁；Makefile 新增 `make gate BASELINE=... CANDIDATE=...`。
- GitHub Actions 在 mock 矩阵后新增 `gate.py` 冒烟步骤；测试增至 16 项（SLO/goodput、报告 SLO 表、gate 通过/回归/缺失并发档/CLI）。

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
