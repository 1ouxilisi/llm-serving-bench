#!/usr/bin/env python3
"""llm-serving-bench v2 -- streaming load tester for OpenAI-compatible servers.

Measures per concurrency level (closed-loop) or per target request rate
(open-loop): TTFT p50/p90/p95/p99 (ms), TPOT p50/p95/p99 (ms/token),
output tok/s, req/s, latency p50/p95/p99, failure rate.
Optional SLO mode (--slo-ttft-ms/--slo-tpot-ms/--slo-itl-p95-ms) also reports SLO
attainment and goodput (requests meeting all enabled SLOs per wall-clock second).

Usage:
  python bench.py --base-url http://127.0.0.1:8000 --model Qwen/Qwen2.5-7B-Instruct \
      --concurrency 1,4,16,64 --num-prompts 32 --input-tokens 512 --output-tokens 256 \
      --tag tp1_cache_on --out results/tp1_cache_on.json

  # Open-loop: constant/Poisson arrivals at 2, 4, 8 req/s for 10s per rate
  python bench.py --base-url http://127.0.0.1:8000 --model Qwen/Qwen2.5-7B-Instruct \
      --load-mode open --request-rate 2,4,8 --duration 10 --arrival-process poisson \
      --tag open_2_4_8 --out results/open_2_4_8.json

  # Replay a JSONL workload (single or multi-turn messages) instead of synthetic prompts
  python bench.py --base-url http://127.0.0.1:8000 --model Qwen/Qwen2.5-7B-Instruct \
      --prompt-file examples/replay_sample.jsonl --concurrency 1,4 --num-prompts 12 \
      --tag replay_tp1 --out results/replay_tp1.json

Notes:
  * --input-tokens is an approximation (1 English word ~= 1.3 tokens on most tokenizers).
  * Actual completion tokens come from the server usage block when present; otherwise
    streamed content chunks are counted (documented per request as token_source).
  * Prompt mode "shared" reuses one prompt for prefix-cache tests; "varied" gives each
    request a distinct prompt to reduce cache effects.
  * Prompt style "words" is the legacy random word list; "instruct" builds a realistic
    technical context + question so instruction-tuned models actually produce long replies.
  * --prompt-file reads JSONL records with either "prompt" (string) or "messages"
    (OpenAI chat messages array, covering multi-turn replay); optional "max_tokens"
    overrides --output-tokens per record; optional "tools" / "tool_choice" send a
    tool/function-calling workload (streamed tool_calls deltas count as first token);
    optional "tool_results" (tool name -> string content) feeds canned tool outputs
    back when --max-tool-rounds > 1, turning the request into a multi-round tool loop
    (assistant tool_calls -> role=tool message -> final answer); optional "tool_delays"
    (tool name -> milliseconds) plus --tool-delay-ms simulate tool execution time between
    rounds (parallel calls in one assistant turn take the max delay, or the sum with
    --tool-exec-mode sequential); --tool-delay-jitter-ms adds deterministic per-request
    uniform jitter around each configured delay. Requests cycle through the file in order.
  * --metrics-url optionally scrapes a Prometheus endpoint (e.g. vLLM /metrics)
    before, during and after each level to report server-side token rates,
    prefix-cache hit rate, queue depth and KV-cache usage.
  * --max-retries N optionally retries transient failures before any token is
    streamed (HTTP 408/429/5xx or transport errors) with exponential backoff
    (--retry-backoff-ms, capped by --retry-backoff-max-ms); failures are
    classified into error_kinds and each request records attempts/retries.
  * Stream completion is tracked from [DONE] plus finish_reason; successful
    requests missing either are reported as truncated. --strict-stream turns
    such incomplete streams into failures (error_kind=truncated).
  * Inter-token latency (ITL) is sampled from actual SSE token-chunk arrival
    times within each HTTP round; requests record itl_p95_ms and levels report
    itl_p50/p95/p99/max_ms and avg_itl_ms across successful requests.
  * Tool calls can simulate failures: --tool-fail-rate injects per-attempt
    failures, --max-tool-retries retries each call with --tool-retry-backoff-ms
    backoff, and exhausted calls feed DEFAULT_TOOL_ERROR back to the model.
    --tool-timeout-ms sets a global per-attempt delay budget that fails as a
    timeout (kind=timeout, waits only the budget) and feeds
    DEFAULT_TOOL_TIMEOUT_ERROR after retries; --tool-deadline-ms caps the total
    wait per tool call across attempts and backoffs (kind=deadline, feeds
    DEFAULT_TOOL_DEADLINE_ERROR); JSONL "tool_policies" maps a tool name to
    {"fail_rate", "timeout_ms", "deadline_ms", "max_retries",
    "retry_backoff_ms", "retry_backoff_mode", "retry_backoff_max_ms"} to
    override failure, timeout/deadline, retry count or backoff per tool.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import platform as platform_mod
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import aiohttp

SCHEMA_VERSION = "2.24"
TOOL_EXEC_MODES = ("parallel", "sequential")
TOOL_POLICY_KEYS = (
    "fail_rate", "timeout_ms", "deadline_ms", "max_retries", "retry_backoff_ms",
    "retry_backoff_mode", "retry_backoff_max_ms",
)
TOOL_RETRY_BACKOFF_MODES = ("fixed", "exponential")
SLO_TOOL_LIMIT_COUNT_METRICS = ("failed_calls", "retries", "timeout_calls", "deadline_calls")
SLO_TOOL_LIMIT_WAIT_METRICS = ("max_call_wait_ms",)
SLO_TOOL_LIMIT_METRICS = SLO_TOOL_LIMIT_COUNT_METRICS + SLO_TOOL_LIMIT_WAIT_METRICS
RETRYABLE_STATUSES = frozenset({408, 429, 500, 502, 503, 504})
DEFAULT_TOOL_RESULT = '{"ok":true}'
DEFAULT_TOOL_ERROR = '{"error":"tool_failed"}'
DEFAULT_TOOL_TIMEOUT_ERROR = '{"error":"tool_timeout"}'
DEFAULT_TOOL_DEADLINE_ERROR = '{"error":"tool_deadline_exceeded"}'
WORDS = (
    "system model token tensor router cache batch request latency throughput prompt "
    "context window kernel memory pipeline schedule inference paragraph answer evidence "
    "metric baseline experiment result number table server stream client timeout queue"
).split()

CONTEXT_SENTENCES = (
    "Modern large language model serving must balance throughput, latency, and GPU memory.",
    "A continuous batching scheduler admits new requests as soon as an earlier sequence finishes.",
    "Prefix caching stores reusable key value blocks so a shared prompt avoids recomputation.",
    "Tensor parallelism splits each layer across multiple GPUs and adds communication overhead.",
    "Streaming responses expose the first token early even when the full answer takes longer.",
    "A load test should report tail latency, completion throughput, and error rate together.",
    "Long prompts affect prefill time while long outputs affect inter token latency.",
    "Memory pressure can force preemption or smaller batches and hurt tail latency under load.",
    "Warmup requests usually load the model and compile kernels before measurements begin.",
    "Reproducible benchmarks pin the model, tokenizer, sampling settings, and prompt set.",
)

QUESTIONS = (
    "Explain how prefix caching reduces redundant computation in LLM inference.",
    "Compare tensor parallelism and data parallelism for serving large models.",
    "Describe what happens inside a server during the prefill and decode phases.",
    "Why do p95 tail latency and throughput need to be measured together?",
)


def make_prompt(
    n_tokens: int,
    *,
    seed: int = 1234,
    request_index: int = 0,
    mode: str = "shared",
    style: str = "words",
) -> str:
    """Build an approximate n-token prompt (1 English word ~= 1.3 tokens)."""
    n_words = max(1, int(round(n_tokens / 1.3)))
    rnd = random.Random(seed if mode == "shared" else seed * 1_000_003 + request_index)
    if style == "instruct":
        question = QUESTIONS[0] if mode == "shared" else QUESTIONS[request_index % len(QUESTIONS)]
        footer = "Write a detailed technical explanation in about 60 English words."
        header = f"Question: {question}"
        budget = max(8, n_words - len(header.split()) - len(footer.split()))
        context_words: list[str] = []
        offset = 0 if mode == "shared" else rnd.randrange(len(CONTEXT_SENTENCES))
        idx = offset
        while len(context_words) < budget:
            context_words.extend(CONTEXT_SENTENCES[idx % len(CONTEXT_SENTENCES)].split())
            idx += 1
        context = " ".join(context_words[:budget])
        return f"{header}\n\nContext: {context}\n\n{footer}"
    return " ".join(rnd.choice(WORDS) for _ in range(n_words))


def load_prompt_file(path: str | Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load a JSONL workload of chat requests for replay.

    Each non-empty line is a JSON object with either:
      * "prompt": non-empty string -> single user message, or
      * "messages": non-empty list of {"role": str, "content": str} (multi-turn).
    Optional "max_tokens" (positive int) overrides --output-tokens per record.
    Optional "tools" (non-empty list of OpenAI tool objects) and "tool_choice"
    (string or object; requires "tools") turn the record into a tool-calling request.
    Optional "tool_results" (object mapping tool name -> string content; requires
    "tools") supplies canned tool outputs for --max-tool-rounds > 1 loops.
    Optional "tool_delays" (object mapping tool name -> non-negative ms; requires
    "tools") simulates tool execution latency between tool-loop rounds.
    Optional "tool_policies" (object mapping tool name -> {"fail_rate": 0..1,
    "timeout_ms": >=0, "deadline_ms": >=0, "max_retries": >=0 int,
    "retry_backoff_ms": >=0, "retry_backoff_mode": "fixed"|"exponential",
    "retry_backoff_max_ms": >=0}; requires "tools") overrides failure
    probability, per-attempt timeout budget, total per-call deadline, retry
    count and/or retry backoff mode/base/cap for that tool. timeout_ms=0
    disables the global per-attempt timeout, deadline_ms=0 disables the global
    per-call deadline, and max_retries=0 disables retries for that tool.
    Optional "id" is kept for tracing only.

    Returns (records, metadata). Raises ValueError with line number on bad input.
    """
    p = Path(path)
    if not p.is_file():
        raise ValueError(f"prompt file not found: {p}")
    try:
        raw = p.read_bytes()
        text = raw.decode("utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"cannot read prompt file {p}: {exc}") from exc

    records: list[dict[str, Any]] = []
    for line_no, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{p.name}:{line_no}: invalid JSON ({exc.msg})") from exc
        if not isinstance(obj, dict):
            raise ValueError(f"{p.name}:{line_no}: each line must be a JSON object")

        raw_messages = obj.get("messages")
        if raw_messages is not None:
            if not isinstance(raw_messages, list) or not raw_messages:
                raise ValueError(f"{p.name}:{line_no}: 'messages' must be a non-empty list")
            messages: list[dict[str, str]] = []
            for mi, m in enumerate(raw_messages):
                if not isinstance(m, dict):
                    raise ValueError(f"{p.name}:{line_no}: messages[{mi}] must be an object")
                role = m.get("role")
                content = m.get("content")
                if not isinstance(role, str) or not role.strip():
                    raise ValueError(f"{p.name}:{line_no}: messages[{mi}].role must be a non-empty string")
                if not isinstance(content, str):
                    raise ValueError(f"{p.name}:{line_no}: messages[{mi}].content must be a string")
                item = {"role": role, "content": content}
                if isinstance(m.get("name"), str) and m["name"]:
                    item["name"] = m["name"]
                messages.append(item)
        elif isinstance(obj.get("prompt"), str) and obj["prompt"].strip():
            messages = [{"role": "user", "content": obj["prompt"]}]
        else:
            raise ValueError(
                f"{p.name}:{line_no}: need a non-empty 'prompt' string or a non-empty 'messages' list"
            )

        rec: dict[str, Any] = {"messages": messages}
        if obj.get("max_tokens") is not None:
            mt = obj["max_tokens"]
            if isinstance(mt, bool) or not isinstance(mt, int) or mt <= 0:
                raise ValueError(f"{p.name}:{line_no}: 'max_tokens' must be a positive integer")
            rec["max_tokens"] = mt
        raw_tools = obj.get("tools")
        if raw_tools is not None:
            if not isinstance(raw_tools, list) or not raw_tools:
                raise ValueError(f"{p.name}:{line_no}: 'tools' must be a non-empty list")
            for ti, tool in enumerate(raw_tools):
                if not isinstance(tool, dict):
                    raise ValueError(f"{p.name}:{line_no}: tools[{ti}] must be an object")
            rec["tools"] = raw_tools
        raw_choice = obj.get("tool_choice")
        if raw_choice is not None:
            if "tools" not in rec:
                raise ValueError(f"{p.name}:{line_no}: 'tool_choice' requires 'tools'")
            if isinstance(raw_choice, str):
                if not raw_choice.strip():
                    raise ValueError(f"{p.name}:{line_no}: 'tool_choice' string must be non-empty")
            elif not isinstance(raw_choice, dict):
                raise ValueError(f"{p.name}:{line_no}: 'tool_choice' must be a string or object")
            rec["tool_choice"] = raw_choice
        raw_results = obj.get("tool_results")
        if raw_results is not None:
            if "tools" not in rec:
                raise ValueError(f"{p.name}:{line_no}: 'tool_results' requires 'tools'")
            if not isinstance(raw_results, dict):
                raise ValueError(f"{p.name}:{line_no}: 'tool_results' must be an object mapping tool name to string content")
            for tool_name, tool_content in raw_results.items():
                if not isinstance(tool_name, str) or not tool_name.strip():
                    raise ValueError(f"{p.name}:{line_no}: 'tool_results' keys must be non-empty strings")
                if not isinstance(tool_content, str):
                    raise ValueError(f"{p.name}:{line_no}: 'tool_results[{tool_name!r}]' must be a string")
            rec["tool_results"] = raw_results
        raw_delays = obj.get("tool_delays")
        if raw_delays is not None:
            if "tools" not in rec:
                raise ValueError(f"{p.name}:{line_no}: 'tool_delays' requires 'tools'")
            if not isinstance(raw_delays, dict):
                raise ValueError(f"{p.name}:{line_no}: 'tool_delays' must be an object mapping tool name to milliseconds")
            for tool_name, delay_ms in raw_delays.items():
                if not isinstance(tool_name, str) or not tool_name.strip():
                    raise ValueError(f"{p.name}:{line_no}: 'tool_delays' keys must be non-empty strings")
                if isinstance(delay_ms, bool) or not isinstance(delay_ms, (int, float)) or delay_ms < 0:
                    raise ValueError(f"{p.name}:{line_no}: 'tool_delays[{tool_name!r}]' must be a non-negative number")
            rec["tool_delays"] = raw_delays
        raw_policies = obj.get("tool_policies")
        if raw_policies is not None:
            if "tools" not in rec:
                raise ValueError(f"{p.name}:{line_no}: 'tool_policies' requires 'tools'")
            if not isinstance(raw_policies, dict):
                raise ValueError(
                    f"{p.name}:{line_no}: 'tool_policies' must be an object mapping tool name to policy"
                )
            policies: dict[str, dict[str, Any]] = {}
            for tool_name, raw_policy in raw_policies.items():
                if not isinstance(tool_name, str) or not tool_name.strip():
                    raise ValueError(f"{p.name}:{line_no}: 'tool_policies' keys must be non-empty strings")
                if not isinstance(raw_policy, dict):
                    raise ValueError(f"{p.name}:{line_no}: 'tool_policies[{tool_name!r}]' must be an object")
                unknown = sorted(set(raw_policy) - set(TOOL_POLICY_KEYS))
                if unknown:
                    raise ValueError(
                        f"{p.name}:{line_no}: 'tool_policies[{tool_name!r}]' has unknown key(s) "
                        f"{', '.join(unknown)}; allowed: {', '.join(TOOL_POLICY_KEYS)}"
                    )
                policy: dict[str, Any] = {}
                if "fail_rate" in raw_policy:
                    fr = raw_policy["fail_rate"]
                    if isinstance(fr, bool) or not isinstance(fr, (int, float)) or not 0.0 <= float(fr) <= 1.0:
                        raise ValueError(
                            f"{p.name}:{line_no}: 'tool_policies[{tool_name!r}].fail_rate' must be between 0 and 1"
                        )
                    policy["fail_rate"] = float(fr)
                if "timeout_ms" in raw_policy:
                    tm = raw_policy["timeout_ms"]
                    if isinstance(tm, bool) or not isinstance(tm, (int, float)) or tm < 0:
                        raise ValueError(
                            f"{p.name}:{line_no}: 'tool_policies[{tool_name!r}].timeout_ms' must be a non-negative number"
                        )
                    policy["timeout_ms"] = float(tm)
                if "deadline_ms" in raw_policy:
                    dl = raw_policy["deadline_ms"]
                    if isinstance(dl, bool) or not isinstance(dl, (int, float)) or dl < 0:
                        raise ValueError(
                            f"{p.name}:{line_no}: 'tool_policies[{tool_name!r}].deadline_ms' must be a non-negative number"
                        )
                    policy["deadline_ms"] = float(dl)
                if "max_retries" in raw_policy:
                    mr = raw_policy["max_retries"]
                    if isinstance(mr, bool) or not isinstance(mr, int) or mr < 0:
                        raise ValueError(
                            f"{p.name}:{line_no}: 'tool_policies[{tool_name!r}].max_retries' must be a non-negative integer"
                        )
                    policy["max_retries"] = int(mr)
                if "retry_backoff_ms" in raw_policy:
                    rb = raw_policy["retry_backoff_ms"]
                    if isinstance(rb, bool) or not isinstance(rb, (int, float)) or rb < 0:
                        raise ValueError(
                            f"{p.name}:{line_no}: 'tool_policies[{tool_name!r}].retry_backoff_ms' must be a non-negative number"
                        )
                    policy["retry_backoff_ms"] = float(rb)
                if "retry_backoff_mode" in raw_policy:
                    bm = raw_policy["retry_backoff_mode"]
                    if not isinstance(bm, str) or bm not in TOOL_RETRY_BACKOFF_MODES:
                        raise ValueError(
                            f"{p.name}:{line_no}: 'tool_policies[{tool_name!r}].retry_backoff_mode' must be one of: {', '.join(TOOL_RETRY_BACKOFF_MODES)}"
                        )
                    policy["retry_backoff_mode"] = bm
                if "retry_backoff_max_ms" in raw_policy:
                    bmax = raw_policy["retry_backoff_max_ms"]
                    if isinstance(bmax, bool) or not isinstance(bmax, (int, float)) or bmax < 0:
                        raise ValueError(
                            f"{p.name}:{line_no}: 'tool_policies[{tool_name!r}].retry_backoff_max_ms' must be a non-negative number"
                        )
                    policy["retry_backoff_max_ms"] = float(bmax)
                policies[tool_name] = policy
            rec["tool_policies"] = policies
        if isinstance(obj.get("id"), (str, int)):
            rec["id"] = str(obj["id"])
        records.append(rec)

    if not records:
        raise ValueError(f"{p.name}: no requests found (file is empty)")

    meta = {
        "type": "jsonl",
        "name": p.name,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "records": len(records),
        "multi_turn_records": sum(1 for r in records if len(r["messages"]) > 1),
        "max_tokens_overrides": sum(1 for r in records if "max_tokens" in r),
        "tool_records": sum(1 for r in records if "tools" in r),
        "tool_result_records": sum(1 for r in records if "tool_results" in r),
        "tool_delay_records": sum(1 for r in records if "tool_delays" in r),
        "tool_policy_records": sum(1 for r in records if "tool_policies" in r),
        "tool_policy_rules": sum(len(r.get("tool_policies") or {}) for r in records),
        "tool_policy_keys": {
            key: sum(
                1
                for r in records
                for policy in (r.get("tool_policies") or {}).values()
                if key in policy
            )
            for key in TOOL_POLICY_KEYS
        },
    }
    return records, meta


def request_for_index(args: argparse.Namespace, request_index: int) -> dict[str, Any]:
    """Return the request spec for one request index.

    Keys: ``prompt``, ``messages``, ``max_tokens``, ``tools``, ``tool_choice``,
    ``tool_results``, ``tool_delays``, ``tool_policies``.
    Dataset replay (args.prompt_records) cycles through records in order, carrying
    that record's optional tools/tool_choice/tool_results/tool_delays/tool_policies;
    otherwise a synthetic single-turn prompt is generated with the existing prompt
    settings (no tools).
    """
    records = getattr(args, "prompt_records", None)
    if records:
        rec = records[request_index % len(records)]
        return {
            "prompt": None,
            "messages": rec["messages"],
            "max_tokens": int(rec.get("max_tokens") or args.output_tokens),
            "tools": rec.get("tools"),
            "tool_choice": rec.get("tool_choice"),
            "tool_results": rec.get("tool_results"),
            "tool_delays": rec.get("tool_delays"),
            "tool_policies": rec.get("tool_policies"),
        }
    prompt = make_prompt(
        args.input_tokens,
        seed=args.seed,
        request_index=request_index,
        mode=args.prompt_mode,
        style=args.prompt_style,
    )
    return {
        "prompt": prompt,
        "messages": None,
        "max_tokens": int(args.output_tokens),
        "tools": None,
        "tool_choice": None,
        "tool_results": None,
        "tool_delays": None,
        "tool_policies": None,
    }


def percentile(xs: list[float], p: float) -> float:
    """Nearest-rank percentile; returns 0.0 for an empty sample."""
    if not xs:
        return 0.0
    if p <= 0:
        return float(sorted(xs)[0])
    if p >= 100:
        return float(sorted(xs)[-1])
    ordered = sorted(xs)
    rank = max(1, math.ceil((p / 100.0) * len(ordered)))
    return float(ordered[min(rank - 1, len(ordered) - 1)])


def _request_itl_p95_ms(r: dict[str, Any]) -> float | None:
    """Per-request ITL p95, falling back to ``itl_ms`` for synthetic/old rows."""
    val = r.get("itl_p95_ms")
    if isinstance(val, (int, float)):
        return float(val)
    vals = r.get("itl_ms")
    if isinstance(vals, (list, tuple)):
        nums = [float(v) for v in vals if isinstance(v, (int, float))]
        if nums:
            return round(percentile(nums, 95), 2)
    return None


def parse_slo_tool_limits(specs: list[str] | None) -> list[dict[str, Any]]:
    """Parse repeatable TOOL:METRIC=VALUE per-tool SLO budgets."""
    parsed: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for raw in specs or []:
        text = str(raw).strip()
        if not text or "=" not in text:
            raise ValueError(f"invalid --slo-tool-limit {raw!r}: expected TOOL:METRIC=VALUE")
        left, _, right = text.partition("=")
        if ":" not in left:
            raise ValueError(f"invalid --slo-tool-limit {raw!r}: expected TOOL:METRIC=VALUE")
        tool_name, _, metric = left.rpartition(":")
        tool_name = tool_name.strip()
        metric = metric.strip()
        if not tool_name:
            raise ValueError(f"invalid --slo-tool-limit {raw!r}: tool name is empty")
        if metric not in SLO_TOOL_LIMIT_METRICS:
            raise ValueError(
                f"invalid --slo-tool-limit {raw!r}: metric must be one of "
                f"{', '.join(SLO_TOOL_LIMIT_METRICS)}"
            )
        try:
            value = float(right.strip())
        except ValueError as exc:
            raise ValueError(
                f"invalid --slo-tool-limit {raw!r}: value is not a number"
            ) from exc
        if not math.isfinite(value):
            raise ValueError(f"invalid --slo-tool-limit {raw!r}: value must be finite")
        if metric in SLO_TOOL_LIMIT_COUNT_METRICS:
            if value < 0 or not value.is_integer():
                raise ValueError(
                    f"invalid --slo-tool-limit {raw!r}: count limit must be a non-negative integer"
                )
            limit: int | float = int(value)
        else:
            if value < 0:
                raise ValueError(
                    f"invalid --slo-tool-limit {raw!r}: latency limit must be >= 0 milliseconds"
                )
            limit = value
        key = (tool_name, metric)
        if key in seen:
            raise ValueError(f"duplicate --slo-tool-limit for {tool_name}:{metric}")
        seen.add(key)
        parsed.append({"tool": tool_name, "metric": metric, "limit": limit})
    return parsed


def _slo_failure_reasons(
    r: dict[str, Any],
    ttft_limit: float | None,
    tpot_limit: float | None,
    itl_p95_limit: float | None,
    max_tool_failed_calls: int | None = None,
    max_tool_retries: int | None = None,
    tool_limits: list[dict[str, Any]] | None = None,
) -> list[str]:
    reasons: list[str] = []

    def add(reason: str) -> None:
        if reason not in reasons:
            reasons.append(reason)

    if ttft_limit is not None and float(r.get("ttft_ms", 0.0)) > ttft_limit:
        add("ttft_ms")
    if tpot_limit is not None and float(r.get("tpot_ms", 0.0)) > tpot_limit:
        add("tpot_ms")
    if itl_p95_limit is not None:
        itl_p95 = _request_itl_p95_ms(r)
        if itl_p95 is None or itl_p95 > itl_p95_limit:
            add("itl_p95_ms")
    if max_tool_failed_calls is not None and int(r.get("tool_failed_calls", 0) or 0) > max_tool_failed_calls:
        add("tool_failed_calls")
    if max_tool_retries is not None and int(r.get("tool_retries", 0) or 0) > max_tool_retries:
        add("tool_retries")
    if tool_limits:
        raw_stats = r.get("tool_stats")
        if not isinstance(raw_stats, dict):
            add("tool_stats")
        else:
            for item in tool_limits:
                tool_name = str(item["tool"])
                stat = raw_stats.get(tool_name)
                if stat is None:
                    # The tool was not called by this request, so its per-call budget is unused.
                    continue
                metric = str(item["metric"])
                key = f"tool[{tool_name}].{metric}"
                if not isinstance(stat, dict):
                    add(key)
                    continue
                limit = float(item["limit"])
                raw_value = stat.get(metric)
                if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)):
                    add(key)
                    continue
                value = float(raw_value)
                if not math.isfinite(value):
                    add(key)
                    continue
                if metric in SLO_TOOL_LIMIT_COUNT_METRICS:
                    if int(raw_value) > int(limit):
                        add(key)
                elif value > limit:
                    add(key)
    return reasons


def _meets_slo(
    r: dict[str, Any],
    ttft_limit: float | None,
    tpot_limit: float | None,
    itl_p95_limit: float | None,
    max_tool_failed_calls: int | None = None,
    max_tool_retries: int | None = None,
    tool_limits: list[dict[str, Any]] | None = None,
) -> bool:
    return not _slo_failure_reasons(
        r, ttft_limit, tpot_limit, itl_p95_limit,
        max_tool_failed_calls, max_tool_retries, tool_limits,
    )

def chat_completions_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/v1"):
        return base + "/chat/completions"
    return base + "/v1/chat/completions"


def _delta_token_signal(delta: dict[str, Any]) -> tuple[bool, int, list[int]]:
    """Inspect one streamed chat delta.

    Returns ``(first_token_signal, chunk_increment, tool_call_indices)``. Text
    content and streamed ``tool_calls`` fragments (function name or non-empty
    argument fragment) both count as generated tokens, so tool-calling workloads
    measure TTFT at the first tool-call delta instead of failing with
    "no content streamed". Empty deltas (role-only, finish_reason-only) do not
    count.
    """
    content = delta.get("content")
    signal = bool(content)
    inc = 1 if content else 0
    indices: list[int] = []
    raw_calls = delta.get("tool_calls")
    if isinstance(raw_calls, list):
        for tc in raw_calls:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
            name = fn.get("name")
            args = fn.get("arguments")
            if name or (isinstance(args, str) and args):
                signal = True
                inc += 1
            try:
                indices.append(int(tc.get("index", 0)))
            except (TypeError, ValueError):
                indices.append(0)
    return signal, inc, indices


def _merge_tool_call_delta(acc: dict[int, dict[str, Any]], delta: dict[str, Any]) -> None:
    """Merge one streamed ``delta.tool_calls`` list into an index-keyed accumulator.

    ``id`` is kept from whichever chunk carries it (normally the first), while
    ``function.name`` and ``function.arguments`` fragments are concatenated in
    arrival order so the full call can be echoed back in the next round.
    """
    raw_calls = delta.get("tool_calls")
    if not isinstance(raw_calls, list):
        return
    for tc in raw_calls:
        if not isinstance(tc, dict):
            continue
        try:
            idx = int(tc.get("index", 0))
        except (TypeError, ValueError):
            idx = 0
        entry = acc.setdefault(idx, {"id": "", "name": "", "arguments": ""})
        tc_id = tc.get("id")
        if isinstance(tc_id, str) and tc_id:
            entry["id"] = tc_id
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
        name = fn.get("name")
        if isinstance(name, str) and name:
            entry["name"] += name
        args = fn.get("arguments")
        if isinstance(args, str) and args:
            entry["arguments"] += args


def _failure_kind_for_status(status: int) -> str:
    """Classify a non-200 HTTP response for error breakdown statistics."""
    if status == 429:
        return "http_429"
    if status == 408:
        return "http_timeout"
    if 500 <= status <= 599:
        return "http_5xx"
    if 400 <= status <= 499:
        return "http_4xx"
    return "http_other"


def _classify_stream_exception(exc: BaseException) -> str:
    """Map a client-side exception to a stable failure kind."""
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
        return "timeout"
    if isinstance(exc, aiohttp.ClientConnectorError):
        return "connect"
    if isinstance(exc, aiohttp.ClientPayloadError):
        return "stream"
    if isinstance(exc, aiohttp.ClientError):
        return "transport"
    return "other"


def _retry_delay_ms(attempt: int, base_ms: float, max_ms: float) -> float:
    """Exponential backoff for retry number ``attempt`` (1-based), capped."""
    if attempt < 1 or base_ms <= 0:
        return 0.0
    delay = float(base_ms) * (2 ** (attempt - 1))
    return float(min(max(0.0, float(max_ms)), delay))


async def _stream_round(
    session: aiohttp.ClientSession,
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout_s: float,
    t0: float,
    round_idx: int,
) -> dict[str, Any]:
    """Send one chat-completions request and parse its SSE stream.

    ``t0`` is the start of the whole interaction, so the returned ``ttft_ms`` is
    measured from the first round. On failure returns ``{"ok": False, ...}``
    with a ``round N:`` prefix for follow-up rounds.
    """
    prefix = f"round {round_idx}: " if round_idx > 1 else ""
    ttft: float | None = None
    n_chunks = 0
    usage_tokens: int | None = None
    usage_prompt_tokens: int | None = None
    content_parts: list[str] = []
    tool_acc: dict[int, dict[str, Any]] = {}
    finish_reason: str | None = None
    done_seen = False
    itl_samples: list[float] = []
    last_signal_t: float | None = None
    try:
        timeout = aiohttp.ClientTimeout(total=timeout_s, sock_connect=min(15.0, timeout_s))
        async with session.post(url, json=payload, headers=headers, timeout=timeout) as resp:
            if resp.status != 200:
                body = (await resp.text())[:300]
                status = int(resp.status)
                return {
                    "ok": False,
                    "err": f"{prefix}HTTP {status}: {body}",
                    "latency_ms": (time.perf_counter() - t0) * 1000.0,
                    "error_kind": _failure_kind_for_status(status),
                    "http_status": status,
                    "retryable": status in RETRYABLE_STATUSES,
                }
            async for raw in resp.content:
                line = raw.decode("utf-8", "ignore").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    done_seen = True
                    break
                try:
                    obj = json.loads(data)
                except json.JSONDecodeError:
                    continue
                usage = obj.get("usage") or {}
                if usage.get("completion_tokens") is not None:
                    usage_tokens = int(usage["completion_tokens"])
                if usage.get("prompt_tokens") is not None:
                    usage_prompt_tokens = int(usage["prompt_tokens"])
                for ch in obj.get("choices") or []:
                    if not isinstance(ch, dict):
                        continue
                    if ch.get("finish_reason"):
                        finish_reason = str(ch["finish_reason"])
                    delta = ch.get("delta")
                    if not isinstance(delta, dict):
                        continue
                    signal, inc, _ = _delta_token_signal(delta)
                    if signal:
                        now = time.perf_counter() - t0
                        if last_signal_t is not None:
                            itl_samples.append((now - last_signal_t) * 1000.0)
                        last_signal_t = now
                        if ttft is None:
                            ttft = now
                    n_chunks += inc
                    text = delta.get("content")
                    if isinstance(text, str) and text:
                        content_parts.append(text)
                    _merge_tool_call_delta(tool_acc, delta)
        if ttft is None:
            return {
                "ok": False,
                "err": f"{prefix}no content or tool calls streamed",
                "latency_ms": (time.perf_counter() - t0) * 1000.0,
                "error_kind": "no_tokens",
                "retryable": False,
            }
        return {
            "ok": True,
            "ttft_ms": ttft * 1000.0,
            "chunks": n_chunks,
            "usage_tokens": usage_tokens,
            "usage_prompt_tokens": usage_prompt_tokens,
            "content": "".join(content_parts),
            "tool_calls": tool_acc,
            "finish_reason": finish_reason,
            "done_seen": done_seen,
            "stream_complete": bool(done_seen and finish_reason is not None),
            "itl_ms": itl_samples,
        }
    except Exception as exc:  # noqa: BLE001 - collect per-request failure, do not abort the level
        return {
            "ok": False,
            "err": f"{prefix}{type(exc).__name__}: {exc}",
            "latency_ms": (time.perf_counter() - t0) * 1000.0,
            "error_kind": _classify_stream_exception(exc),
            # A stream that already produced a token cannot be replayed safely.
            "retryable": ttft is None,
        }


TOOL_STAT_INT_FIELDS = (
    "calls", "attempts", "retries", "failed_calls", "failed_attempts",
    "timeout_calls", "timeout_attempts", "deadline_calls", "deadline_attempts",
)


def _empty_tool_stat() -> dict[str, Any]:
    stat: dict[str, Any] = {field: 0 for field in TOOL_STAT_INT_FIELDS}
    stat["total_wait_ms"] = 0.0
    stat["max_call_wait_ms"] = 0.0
    return stat


def _add_tool_stat(acc: dict[str, dict[str, Any]], name: str, outcome: dict[str, Any]) -> None:
    stat = acc.setdefault(name, _empty_tool_stat())
    stat["calls"] += 1
    stat["attempts"] += int(outcome.get("attempts", 0) or 0)
    stat["retries"] += int(outcome.get("retries", 0) or 0)
    stat["failed_calls"] += 1 if outcome.get("failed") else 0
    stat["failed_attempts"] += int(outcome.get("failed_attempts", 0) or 0)
    stat["timeout_calls"] += 1 if outcome.get("timed_out") else 0
    stat["timeout_attempts"] += int(outcome.get("timeout_attempts", 0) or 0)
    stat["deadline_calls"] += 1 if outcome.get("deadline_exceeded") else 0
    stat["deadline_attempts"] += int(outcome.get("deadline_attempts", 0) or 0)
    wait_ms = float(outcome.get("wait_ms", 0.0) or 0.0)
    stat["total_wait_ms"] += wait_ms
    stat["max_call_wait_ms"] = max(float(stat.get("max_call_wait_ms", 0.0) or 0.0), wait_ms)


def _finalize_tool_stats(acc: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for name in sorted(acc):
        raw = acc[name]
        stat: dict[str, Any] = {
            field: int(raw.get(field, 0) or 0) for field in TOOL_STAT_INT_FIELDS
        }
        calls = stat["calls"]
        total_wait = round(float(raw.get("total_wait_ms", 0.0) or 0.0), 1)
        stat["avg_wait_ms"] = round(total_wait / calls, 1) if calls > 0 else 0.0
        stat["max_call_wait_ms"] = round(float(raw.get("max_call_wait_ms", 0.0) or 0.0), 1)
        stat["total_wait_ms"] = total_wait
        out[name] = stat
    return out


def _simulate_tool_round(
    tool_calls: dict[int, dict[str, Any]],
    tool_delays: dict[str, float] | None,
    default_delay_ms: float,
    *,
    jitter_ms: float = 0.0,
    rng: random.Random | None = None,
    failure_rng: random.Random | None = None,
    exec_mode: str = "parallel",
    fail_rate: float = 0.0,
    max_retries: int = 0,
    retry_backoff_ms: float = 0.0,
    retry_backoff_mode: str = "fixed",
    retry_backoff_max_ms: float = 2000.0,
    tool_policies: dict[str, dict[str, Any]] | None = None,
    timeout_ms: float = 0.0,
    deadline_ms: float = 0.0,
) -> dict[str, Any]:
    """Simulate one assistant turn's tool calls, failures, timeouts and retries.

    Each call's configured delay is sampled on every attempt (with optional
    uniform ``+/- jitter_ms``). Per-tool ``tool_policies`` may override
    ``fail_rate``, ``timeout_ms``, ``deadline_ms``, ``max_retries``,
    ``retry_backoff_ms``, ``retry_backoff_mode`` and ``retry_backoff_max_ms``
    for a named tool; otherwise the global values apply. A positive timeout
    budget makes an attempt fail with kind ``timeout`` when its sampled delay
    exceeds the budget, charging only the timeout budget as wait (the real
    call would be abandoned at that point). A positive deadline budget caps
    the total wait for the whole call across attempts and retry backoffs: an
    attempt cut by the remaining deadline or a backoff that exhausts it fails
    the call with kind ``deadline``; deadline-cut attempts count in both
    ``failed_attempts`` and ``deadline_attempts`` (not in timeout_attempts),
    and deadline calls do not count as ``timed_out``. Non-timeout failures are
    random with the effective failure probability, using ``failure_rng``.
    Failed calls are retried up to the effective retry cap with the effective
    backoff between attempts: fixed waits ``retry_backoff_ms``; exponential
    waits ``min(retry_backoff_max_ms, retry_backoff_ms * 2^(attempt-1))`` for
    failed attempt 1, 2, ... The wait includes all attempt delays/timeout
    budgets and retry backoffs; ``parallel`` takes the max over calls and
    ``sequential`` sums them.
    """
    if exec_mode not in TOOL_EXEC_MODES:
        raise ValueError(f"unknown tool exec mode: {exec_mode}")
    if retry_backoff_mode not in TOOL_RETRY_BACKOFF_MODES:
        raise ValueError(f"unknown tool retry backoff mode: {retry_backoff_mode}")
    delays_map = tool_delays if isinstance(tool_delays, dict) else {}
    policies_map = tool_policies if isinstance(tool_policies, dict) else {}
    default_delay = max(0.0, float(default_delay_ms or 0.0))
    jitter = max(0.0, float(jitter_ms or 0.0))
    fail_prob = min(1.0, max(0.0, float(fail_rate or 0.0)))
    retry_cap = max(0, int(max_retries or 0))
    backoff = max(0.0, float(retry_backoff_ms or 0.0))
    backoff_mode = retry_backoff_mode
    backoff_max = max(0.0, float(retry_backoff_max_ms or 0.0))
    global_timeout = max(0.0, float(timeout_ms or 0.0))
    global_deadline = max(0.0, float(deadline_ms or 0.0))
    if jitter > 0 and rng is None:
        rng = random.Random(0)
    if fail_prob > 0 and failure_rng is None:
        failure_rng = random.Random(0)

    call_waits: list[float] = []
    outcomes: dict[int, dict[str, Any]] = {}
    for idx, call in sorted(tool_calls.items(), key=lambda kv: kv[0]):
        call_name = (call or {}).get("name") or "tool"
        raw_delay = delays_map.get(call_name)
        if isinstance(raw_delay, (int, float)) and not isinstance(raw_delay, bool):
            base = max(0.0, float(raw_delay))
        else:
            base = default_delay
        raw_policy = policies_map.get(call_name)
        policy = raw_policy if isinstance(raw_policy, dict) else {}
        call_fail_prob = fail_prob
        raw_fr = policy.get("fail_rate")
        if isinstance(raw_fr, (int, float)) and not isinstance(raw_fr, bool):
            call_fail_prob = min(1.0, max(0.0, float(raw_fr)))
        raw_tm = policy.get("timeout_ms")
        if isinstance(raw_tm, (int, float)) and not isinstance(raw_tm, bool):
            tool_timeout = max(0.0, float(raw_tm))
        else:
            tool_timeout = global_timeout
        raw_dl = policy.get("deadline_ms")
        if isinstance(raw_dl, (int, float)) and not isinstance(raw_dl, bool):
            tool_deadline = max(0.0, float(raw_dl))
        else:
            tool_deadline = global_deadline
        raw_mr = policy.get("max_retries")
        if isinstance(raw_mr, int) and not isinstance(raw_mr, bool) and raw_mr >= 0:
            call_retry_cap = int(raw_mr)
        else:
            call_retry_cap = retry_cap
        raw_rb = policy.get("retry_backoff_ms")
        if isinstance(raw_rb, (int, float)) and not isinstance(raw_rb, bool):
            call_backoff = max(0.0, float(raw_rb))
        else:
            call_backoff = backoff
        raw_bm = policy.get("retry_backoff_mode")
        if isinstance(raw_bm, str) and raw_bm in TOOL_RETRY_BACKOFF_MODES:
            call_backoff_mode = raw_bm
        else:
            call_backoff_mode = backoff_mode
        raw_bmax = policy.get("retry_backoff_max_ms")
        if isinstance(raw_bmax, (int, float)) and not isinstance(raw_bmax, bool):
            call_backoff_max = max(0.0, float(raw_bmax))
        else:
            call_backoff_max = backoff_max
        timeout_limit = tool_timeout if tool_timeout > 0 else None
        deadline_limit = tool_deadline if tool_deadline > 0 else None
        if call_fail_prob > 0 and failure_rng is None:
            failure_rng = random.Random(0)
        attempts = 0
        failed_attempts = 0
        timeout_attempts = 0
        deadline_attempts = 0
        call_wait = 0.0
        failed = False
        deadline_exceeded = False
        last_kind: str | None = None
        while True:
            if deadline_limit is not None and call_wait >= deadline_limit - 1e-9:
                failed = True
                deadline_exceeded = True
                last_kind = "deadline"
                break
            attempts += 1
            delay = base
            if jitter > 0 and rng is not None:
                delay = max(0.0, delay + rng.uniform(-jitter, jitter))
            remaining = (
                max(0.0, deadline_limit - call_wait)
                if deadline_limit is not None else None
            )
            allowed = timeout_limit
            deadline_binding = False
            if remaining is not None and (allowed is None or remaining <= allowed):
                allowed = remaining
                deadline_binding = True
            timed_out = allowed is not None and delay > allowed
            if timed_out:
                call_wait += float(allowed or 0.0)
                failed = True
                failed_attempts += 1
                if deadline_binding:
                    deadline_exceeded = True
                    deadline_attempts += 1
                    last_kind = "deadline"
                else:
                    timeout_attempts += 1
                    last_kind = "timeout"
            else:
                call_wait += delay
                failed = bool(
                    call_fail_prob > 0 and failure_rng is not None
                    and failure_rng.random() < call_fail_prob
                )
                if failed:
                    failed_attempts += 1
                    last_kind = "failed"
            if not failed:
                break
            if deadline_exceeded:
                break
            if attempts <= call_retry_cap:
                if call_backoff_mode == "exponential":
                    backoff_delay = _retry_delay_ms(attempts, call_backoff, call_backoff_max)
                else:
                    backoff_delay = call_backoff
                if deadline_limit is not None:
                    remaining_after = deadline_limit - call_wait
                    if remaining_after <= 1e-9:
                        deadline_exceeded = True
                        last_kind = "deadline"
                        break
                    if backoff_delay >= remaining_after - 1e-9:
                        call_wait += max(0.0, remaining_after)
                        deadline_exceeded = True
                        last_kind = "deadline"
                        break
                call_wait += backoff_delay
                continue
            break
        final_kind = "deadline" if deadline_exceeded else (last_kind if failed else None)
        outcomes[idx] = {
            "name": call_name,
            "failed": failed,
            "kind": final_kind,
            "timed_out": bool(failed and final_kind == "timeout"),
            "deadline_exceeded": bool(failed and deadline_exceeded),
            "attempts": attempts,
            "retries": attempts - 1,
            "failed_attempts": failed_attempts,
            "timeout_attempts": timeout_attempts,
            "deadline_attempts": deadline_attempts,
            "max_retries": call_retry_cap,
            "retry_backoff_ms": call_backoff,
            "retry_backoff_mode": call_backoff_mode,
            "retry_backoff_max_ms": call_backoff_max,
            "wait_ms": call_wait,
        }
        call_waits.append(call_wait)

    if not call_waits:
        round_wait = 0.0
    elif exec_mode == "sequential":
        round_wait = float(sum(call_waits))
    else:
        round_wait = float(max(call_waits))
    return {
        "wait_ms": round_wait,
        "attempts": sum(o["attempts"] for o in outcomes.values()),
        "retries": sum(o["retries"] for o in outcomes.values()),
        "failed_attempts": sum(o["failed_attempts"] for o in outcomes.values()),
        "failed_calls": sum(1 for o in outcomes.values() if o["failed"]),
        "timeout_attempts": sum(o["timeout_attempts"] for o in outcomes.values()),
        "timeout_calls": sum(1 for o in outcomes.values() if o.get("timed_out")),
        "deadline_attempts": sum(o["deadline_attempts"] for o in outcomes.values()),
        "deadline_calls": sum(1 for o in outcomes.values() if o.get("deadline_exceeded")),
        "outcomes": outcomes,
    }


def _tool_round_wait_ms(
    tool_calls: dict[int, dict[str, Any]],
    tool_delays: dict[str, float] | None,
    default_delay_ms: float,
    *,
    jitter_ms: float = 0.0,
    rng: random.Random | None = None,
    exec_mode: str = "parallel",
) -> float:
    """Return the simulated wait for one assistant turn's tool calls.

    Compatibility wrapper around ``_simulate_tool_round`` with failures disabled.
    """
    return float(_simulate_tool_round(
        tool_calls,
        tool_delays,
        default_delay_ms,
        jitter_ms=jitter_ms,
        rng=rng,
        exec_mode=exec_mode,
        fail_rate=0.0,
        max_retries=0,
        retry_backoff_ms=0.0,
    )["wait_ms"])


async def one_request(
    session: aiohttp.ClientSession,
    base_url: str,
    model: str,
    prompt: str | None,
    max_tokens: int,
    timeout_s: float,
    api_key: str = "",
    *,
    messages: list[dict[str, str]] | None = None,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: str | dict[str, Any] | None = None,
    tool_results: dict[str, str] | None = None,
    tool_delays: dict[str, float] | None = None,
    tool_delay_ms: float = 0.0,
    tool_delay_jitter_ms: float = 0.0,
    tool_fail_rate: float = 0.0,
    max_tool_retries: int = 0,
    tool_retry_backoff_ms: float = 0.0,
    tool_retry_backoff_mode: str = "fixed",
    tool_retry_backoff_max_ms: float = 2000.0,
    tool_timeout_ms: float = 0.0,
    tool_deadline_ms: float = 0.0,
    tool_policies: dict[str, dict[str, Any]] | None = None,
    tool_exec_mode: str = "parallel",
    seed: int = 1234,
    request_index: int = 0,
    max_tool_rounds: int = 1,
    max_retries: int = 0,
    retry_backoff_ms: float = 100.0,
    retry_backoff_max_ms: float = 2000.0,
    strict_stream: bool = False,
) -> dict[str, Any]:
    """Run one prompt, optionally following a multi-round tool-calling loop.

    With ``max_tool_rounds > 1`` a response that streamed tool calls is fed back
    as an assistant ``tool_calls`` message plus one ``role="tool"`` message per
    call (content from ``tool_results`` by tool name, else DEFAULT_TOOL_RESULT),
    then the request is resent until a non-tool response or the round cap.
    ``ttft_ms`` stays the first token across rounds, ``latency_ms`` is end to end,
    ``tokens`` sums completion tokens across rounds and ``rounds`` counts HTTP
    requests sent. Between rounds, each tool call sleeps for its configured delay
    (record-level ``tool_delays[name]`` else ``tool_delay_ms``); parallel calls in
    one assistant turn take the max delay, or the sum under
    ``tool_exec_mode="sequential"``. ``tool_delay_jitter_ms`` perturbs every call
    delay by uniform ``+/- jitter`` clipped at 0, using a per-request RNG seeded
    from ``seed`` and ``request_index`` so re-runs reproduce identical waits.
    ``tool_wait_ms`` accumulates those simulated tool waits and
    ``model_latency_ms`` / ``model_tpot_ms`` exclude them.

    ``max_retries`` retries a failed HTTP round only when the failure happened
    before any token was streamed and is retryable (HTTP 408/429/5xx or a
    transport error); retry waits use exponential backoff capped at
    ``retry_backoff_max_ms``. ``attempts`` counts HTTP sends and ``retries``
    counts extra attempts across all rounds. ``strict_stream`` turns a stream
    missing [DONE] or finish_reason into a ``truncated`` failure; otherwise the
    request succeeds and ``stream_complete`` stays false for aggregation.
    ``itl_ms`` collects token-chunk inter-arrival intervals within each HTTP
    round (tool-loop waits between rounds are excluded). ``tool_fail_rate``
    injects per-attempt tool failures, ``max_tool_retries`` retries each failed
    call with ``tool_retry_backoff_ms`` between attempts, and an exhausted call
    feeds ``DEFAULT_TOOL_ERROR`` back as the tool result. ``tool_timeout_ms``
    sets a global per-attempt timeout budget: a sampled delay above the budget
    fails with kind ``timeout`` after waiting only the budget; per-tool
    ``tool_deadline_ms`` caps the total simulated wait per tool call across
    attempts and retry backoffs (0 disables); a call cut by that deadline feeds
    ``DEFAULT_TOOL_DEADLINE_ERROR`` with kind=deadline. ``tool_policies`` may
    override ``fail_rate``, ``timeout_ms`` (0 disables timeout), ``deadline_ms``
    (0 disables deadline), ``max_retries`` (0 disables retries),
    ``retry_backoff_ms``, ``retry_backoff_mode`` and/or
    ``retry_backoff_max_ms`` for that tool; exhausted timeouts feed
    ``DEFAULT_TOOL_TIMEOUT_ERROR``.
    """
    url = chat_completions_url(base_url)
    chat_messages: list[dict[str, Any]] = [
        dict(m) for m in (messages if messages is not None else [{"role": "user", "content": prompt or ""}])
    ]
    headers = {"Accept": "text/event-stream", "User-Agent": "llm-serving-bench/2.24"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    max_rounds = max(1, int(max_tool_rounds or 1))
    results_map = tool_results if isinstance(tool_results, dict) else {}
    delays_map = tool_delays if isinstance(tool_delays, dict) else {}
    default_delay_ms = max(0.0, float(tool_delay_ms or 0.0))
    jitter_ms = max(0.0, float(tool_delay_jitter_ms or 0.0))
    jitter_rng = random.Random(int(seed) * 1_000_003 + int(request_index) * 7919 + 17)
    failure_rng = random.Random(int(seed) * 1_000_003 + int(request_index) * 7919 + 29)
    tool_fail_prob = min(1.0, max(0.0, float(tool_fail_rate or 0.0)))
    max_tool_retries_n = max(0, int(max_tool_retries or 0))
    tool_retry_backoff = max(0.0, float(tool_retry_backoff_ms or 0.0))
    tool_retry_mode = tool_retry_backoff_mode if tool_retry_backoff_mode in TOOL_RETRY_BACKOFF_MODES else "fixed"
    tool_retry_backoff_max = max(0.0, float(tool_retry_backoff_max_ms or 0.0))
    tool_timeout = max(0.0, float(tool_timeout_ms or 0.0))
    tool_deadline = max(0.0, float(tool_deadline_ms or 0.0))
    tool_policies_map = tool_policies if isinstance(tool_policies, dict) else {}
    max_retries_n = max(0, int(max_retries or 0))
    backoff_base_ms = max(0.0, float(retry_backoff_ms or 0.0))
    backoff_max_ms = max(0.0, float(retry_backoff_max_ms or 0.0))
    attempts_total = 0
    retries_total = 0
    all_streams_complete = True
    itl_samples: list[float] = []
    t0 = time.perf_counter()
    ttft_ms: float | None = None
    total_tokens = 0
    all_usage = True
    prompt_tokens: int | None = None
    total_tool_calls = 0
    finish_reason: str | None = None
    rounds = 0
    tool_wait_ms = 0.0
    tool_attempts_total = 0
    tool_retries_total = 0
    tool_failed_attempts_total = 0
    tool_failed_calls_total = 0
    tool_timeout_attempts_total = 0
    tool_timeout_calls_total = 0
    tool_deadline_attempts_total = 0
    tool_deadline_calls_total = 0
    tool_stats: dict[str, dict[str, Any]] = {}
    for round_idx in range(1, max_rounds + 1):
        payload: dict[str, Any] = {
            "model": model,
            "messages": chat_messages,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if tools:
            payload["tools"] = tools
            if tool_choice is not None:
                payload["tool_choice"] = tool_choice
        rounds = round_idx
        res: dict[str, Any] = {}
        for attempt_idx in range(max_retries_n + 1):
            attempts_total += 1
            res = await _stream_round(session, url, payload, headers, timeout_s, t0, round_idx)
            if res.get("ok"):
                break
            can_retry = bool(res.get("retryable")) and attempt_idx < max_retries_n
            if not can_retry:
                return {
                    "ok": False,
                    "err": res.get("err", "request failed"),
                    "error_kind": res.get("error_kind", "other"),
                    "latency_ms": res.get("latency_ms", (time.perf_counter() - t0) * 1000.0),
                    "rounds": rounds,
                    "attempts": attempts_total,
                    "retries": retries_total,
                    "tool_wait_ms": round(tool_wait_ms, 1),
                }
            retries_total += 1
            retry_wait_ms = _retry_delay_ms(attempt_idx + 1, backoff_base_ms, backoff_max_ms)
            if retry_wait_ms > 0:
                await asyncio.sleep(retry_wait_ms / 1000.0)
        if strict_stream and not bool(res.get("stream_complete", True)):
            prefix = f"round {round_idx}: " if round_idx > 1 else ""
            return {
                "ok": False,
                "err": (
                    f"{prefix}incomplete stream: done_seen={bool(res.get('done_seen', False))}, "
                    f"finish_reason={res.get('finish_reason')}"
                ),
                "error_kind": "truncated",
                "latency_ms": (time.perf_counter() - t0) * 1000.0,
                "rounds": rounds,
                "attempts": attempts_total,
                "retries": retries_total,
                "tool_wait_ms": round(tool_wait_ms, 1),
                "stream_complete": False,
            }
        if not bool(res.get("stream_complete", True)):
            all_streams_complete = False
        if res["usage_tokens"] is not None:
            total_tokens += int(res["usage_tokens"])
        else:
            all_usage = False
            total_tokens += int(res["chunks"])
        if res["usage_prompt_tokens"] is not None:
            prompt_tokens = res["usage_prompt_tokens"]
        if ttft_ms is None:
            ttft_ms = res["ttft_ms"]
        finish_reason = res["finish_reason"]
        itl_samples.extend(float(v) for v in (res.get("itl_ms") or []))
        tool_acc = res["tool_calls"]
        total_tool_calls += len(tool_acc)
        if not tool_acc or round_idx >= max_rounds:
            break
        tool_plan = _simulate_tool_round(
            tool_acc,
            delays_map,
            default_delay_ms,
            jitter_ms=jitter_ms,
            rng=jitter_rng if jitter_ms > 0 else None,
            failure_rng=failure_rng,
            exec_mode=tool_exec_mode,
            fail_rate=tool_fail_prob,
            max_retries=max_tool_retries_n,
            retry_backoff_ms=tool_retry_backoff,
            retry_backoff_mode=tool_retry_mode,
            retry_backoff_max_ms=tool_retry_backoff_max,
            tool_policies=tool_policies_map,
            timeout_ms=tool_timeout,
            deadline_ms=tool_deadline,
        )
        round_wait_ms = tool_plan["wait_ms"]
        tool_attempts_total += tool_plan["attempts"]
        tool_retries_total += tool_plan["retries"]
        tool_failed_attempts_total += tool_plan["failed_attempts"]
        tool_failed_calls_total += tool_plan["failed_calls"]
        tool_timeout_attempts_total += tool_plan["timeout_attempts"]
        tool_timeout_calls_total += tool_plan["timeout_calls"]
        tool_deadline_attempts_total += tool_plan["deadline_attempts"]
        tool_deadline_calls_total += tool_plan["deadline_calls"]
        for outcome in tool_plan["outcomes"].values():
            stat_name = str(outcome.get("name") or "tool")
            _add_tool_stat(tool_stats, stat_name, outcome)
        if round_wait_ms > 0:
            await asyncio.sleep(round_wait_ms / 1000.0)
            tool_wait_ms += round_wait_ms
        assistant_calls: list[dict[str, Any]] = []
        tool_messages: list[dict[str, Any]] = []
        for idx, call in sorted(tool_acc.items()):
            call_id = call["id"] or f"call_{round_idx}_{idx}"
            call_name = call["name"] or "tool"
            assistant_calls.append({
                "id": call_id,
                "type": "function",
                "function": {"name": call_name, "arguments": call["arguments"]},
            })
            outcome = tool_plan["outcomes"].get(idx) or {}
            if outcome.get("failed"):
                if outcome.get("kind") == "deadline":
                    content = DEFAULT_TOOL_DEADLINE_ERROR
                elif outcome.get("kind") == "timeout":
                    content = DEFAULT_TOOL_TIMEOUT_ERROR
                else:
                    content = DEFAULT_TOOL_ERROR
            else:
                content = results_map.get(call_name)
                if not isinstance(content, str):
                    content = DEFAULT_TOOL_RESULT
            tool_messages.append({"role": "tool", "tool_call_id": call_id, "content": content})
        chat_messages.append({
            "role": "assistant",
            "content": res["content"] or None,
            "tool_calls": assistant_calls,
        })
        chat_messages.extend(tool_messages)

    total = time.perf_counter() - t0
    if ttft_ms is None:  # defensive: successful rounds always set ttft_ms
        return {"ok": False, "err": "no content or tool calls streamed",
                "error_kind": "no_tokens",
                "latency_ms": total * 1000.0, "rounds": rounds,
                "attempts": attempts_total, "retries": retries_total,
                "stream_complete": False,
                "tool_wait_ms": round(tool_wait_ms, 1)}
    toks = total_tokens
    latency_ms = total * 1000.0
    tpot = (total - ttft_ms / 1000.0) / max(1, toks - 1) if toks > 1 else 0.0
    model_latency_s = max(0.0, total - tool_wait_ms / 1000.0)
    model_tpot = (model_latency_s - ttft_ms / 1000.0) / max(1, toks - 1) if toks > 1 else 0.0
    return {
        "ok": True,
        "ttft_ms": ttft_ms,
        "tpot_ms": tpot * 1000.0,
        "model_tpot_ms": model_tpot * 1000.0,
        "latency_ms": latency_ms,
        "model_latency_ms": max(0.0, latency_ms - tool_wait_ms),
        "tool_wait_ms": round(tool_wait_ms, 1),
        "tokens": toks,
        "prompt_tokens": prompt_tokens,
        "token_source": "usage" if all_usage else "chunks",
        "tool_calls": total_tool_calls,
        "tool_attempts": tool_attempts_total,
        "tool_retries": tool_retries_total,
        "tool_failed_calls": tool_failed_calls_total,
        "tool_failed_attempts": tool_failed_attempts_total,
        "tool_timeout_attempts": tool_timeout_attempts_total,
        "tool_timeout_calls": tool_timeout_calls_total,
        "tool_deadline_attempts": tool_deadline_attempts_total,
        "tool_deadline_calls": tool_deadline_calls_total,
        "tool_stats": _finalize_tool_stats(tool_stats),
        "rounds": rounds,
        "attempts": attempts_total,
        "retries": retries_total,
        "finish_reason": finish_reason,
        "stream_complete": all_streams_complete,
        "itl_ms": itl_samples,
        "itl_p95_ms": round(percentile(itl_samples, 95), 2) if itl_samples else None,
    }


_PROM_LINE_RE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+(\S+)")
_SERVER_METRIC_NEEDLES = (
    "prompt_tokens_total",
    "generation_tokens_total",
    "request_success_total",
    "prefix_cache_queries_total",
    "prefix_cache_hits_total",
    "num_requests_running",
    "num_requests_waiting",
    "gpu_cache_usage_perc",
    "kv_cache_usage_perc",
    "cpu_cache_usage_perc",
    "preemption",
)


def parse_prometheus_metrics(text: str) -> dict[str, float]:
    """Parse Prometheus text exposition and sum selected vLLM metrics over labels.

    Histogram buckets (``_bucket``) and ``_created`` lines are ignored. Only
    recognized vLLM serving metrics are retained so raw snapshots stay small.
    """
    values: dict[str, float] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        m = _PROM_LINE_RE.match(line)
        if not m:
            continue
        name, raw_val = m.group(1), m.group(2)
        if name.endswith("_bucket") or name.endswith("_created"):
            continue
        if not any(needle in name for needle in _SERVER_METRIC_NEEDLES):
            continue
        try:
            val = float(raw_val)
        except ValueError:
            continue
        if math.isnan(val):
            continue
        values[name] = values.get(name, 0.0) + val
    return values


def _pick_metric(values: dict[str, float], needles: tuple[str, ...]) -> tuple[str | None, float | None]:
    for needle in needles:
        for name, val in values.items():
            if needle in name:
                return name, val
    return None, None


_SERVER_COUNTER_SPECS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("prompt_tokens", ("prompt_tokens_total",)),
    ("generation_tokens", ("generation_tokens_total",)),
    ("request_success", ("request_success_total",)),
    ("prefix_cache_queries", ("prefix_cache_queries_total",)),
    ("prefix_cache_hits", ("prefix_cache_hits_total",)),
    ("preemptions", ("num_preemptions_total", "preemptions_total", "preemption")),
)

_SERVER_GAUGE_SPECS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("num_requests_running", ("num_requests_running",)),
    ("num_requests_waiting", ("num_requests_waiting",)),
    ("kv_cache_usage_perc", ("kv_cache_usage_perc", "gpu_cache_usage_perc")),
    ("cpu_cache_usage_perc", ("cpu_cache_usage_perc",)),
)


def summarize_server_metrics(
    snapshots: list[dict[str, Any]],
    warnings: list[str] | None = None,
) -> dict[str, Any]:
    """Summarize Prometheus snapshots taken during one load level."""
    warnings = list(warnings or [])
    if not snapshots:
        return {
            "enabled": True,
            "samples": 0,
            "elapsed_s": None,
            "counters": {},
            "rates": {},
            "prefix_cache_hit_rate": None,
            "gauges": {},
            "warnings": warnings,
        }
    snaps = sorted(snapshots, key=lambda s: float(s.get("t_s", 0.0)))
    first, last = snaps[0], snaps[-1]
    elapsed = max(0.0, float(last.get("t_s", 0.0)) - float(first.get("t_s", 0.0)))
    first_vals = first.get("values") or {}
    last_vals = last.get("values") or {}

    counters: dict[str, float | None] = {}
    for key, needles in _SERVER_COUNTER_SPECS:
        _, v0 = _pick_metric(first_vals, needles)
        _, v1 = _pick_metric(last_vals, needles)
        if v0 is None or v1 is None:
            counters[key] = None
        elif v1 < v0:
            counters[key] = None
            warnings.append(f"counter reset detected for {key} ({v0:g} -> {v1:g})")
        else:
            counters[key] = round(v1 - v0, 4)

    rates: dict[str, float | None] = {}
    for key in ("prompt_tokens", "generation_tokens", "request_success"):
        delta = counters.get(key)
        rates[f"{key}_per_s"] = (
            round(float(delta) / elapsed, 3)
            if delta is not None and elapsed > 0
            else None
        )

    cache_rate: float | None = None
    queries = counters.get("prefix_cache_queries")
    hits = counters.get("prefix_cache_hits")
    if queries is not None and hits is not None and queries > 0:
        cache_rate = round(float(hits) / float(queries), 4)

    gauges: dict[str, dict[str, Any]] = {}
    for key, needles in _SERVER_GAUGE_SPECS:
        series: list[float] = []
        metric_name: str | None = None
        for snap in snaps:
            name, val = _pick_metric(snap.get("values") or {}, needles)
            if val is not None:
                metric_name = metric_name or name
                series.append(float(val))
        if series:
            gauges[key] = {
                "metric": metric_name,
                "samples": len(series),
                "min": round(min(series), 4),
                "mean": round(sum(series) / len(series), 4),
                "max": round(max(series), 4),
                "last": round(series[-1], 4),
            }

    return {
        "enabled": True,
        "samples": len(snaps),
        "elapsed_s": round(elapsed, 3),
        "counters": counters,
        "rates": rates,
        "prefix_cache_hit_rate": cache_rate,
        "gauges": gauges,
        "warnings": warnings,
    }


def bucketize_server_metrics(
    snapshots: list[dict[str, Any]],
    bucket_seconds: float,
    wall_s: float,
) -> dict[str, Any]:
    """Align Prometheus snapshots with the --bucket-seconds request buckets.

    Samples are assigned to ``[k*B, (k+1)*B)`` by timestamp (the final sample at
    ``wall_s`` is clamped into the last bucket). Counter deltas use the last
    sample of the immediately preceding bucket as baseline (the first in-bucket
    sample for bucket 0), so each bucket reports server-side activity inside
    that bucket without double counting. Rates divide the delta by the actual
    timestamp span between the two snapshots used, so a short trailing partial
    bucket does not inflate rates. Gauges aggregate only the samples inside the
    bucket.
    """
    if bucket_seconds <= 0:
        raise ValueError("bucket_seconds must be > 0")
    snaps = sorted(snapshots or [], key=lambda s: float(s.get("t_s", 0.0)))
    n_buckets = max(1, int(math.ceil(wall_s / bucket_seconds))) if wall_s > 0 else 1
    assigned: list[list[int]] = [[] for _ in range(n_buckets)]
    for i, snap in enumerate(snaps):
        t = float(snap.get("t_s", 0.0))
        idx = min(n_buckets - 1, max(0, int(t // bucket_seconds)))
        assigned[idx].append(i)

    buckets: list[dict[str, Any]] = []
    prev_last: int | None = None
    for idx in range(n_buckets):
        start_s = idx * bucket_seconds
        width_s = min(bucket_seconds, max(0.0, wall_s - start_s))
        partial = width_s < bucket_seconds - 1e-9
        idxs = assigned[idx]
        in_bucket = [snaps[i] for i in idxs]

        counters: dict[str, float | None] = {key: None for key, _ in _SERVER_COUNTER_SPECS}
        rates: dict[str, float | None] = {
            "prompt_tokens_per_s": None,
            "generation_tokens_per_s": None,
            "request_success_per_s": None,
        }
        cache_rate: float | None = None
        if idxs and (prev_last is not None or len(idxs) >= 2):
            base_idx = prev_last if prev_last is not None else idxs[0]
            end_vals = snaps[idxs[-1]].get("values") or {}
            start_vals = snaps[base_idx].get("values") or {}
            span_s = float(snaps[idxs[-1]].get("t_s", 0.0)) - float(snaps[base_idx].get("t_s", 0.0))
            for key, needles in _SERVER_COUNTER_SPECS:
                _, v0 = _pick_metric(start_vals, needles)
                _, v1 = _pick_metric(end_vals, needles)
                if v0 is not None and v1 is not None and v1 >= v0:
                    counters[key] = round(v1 - v0, 4)
            for key in ("prompt_tokens", "generation_tokens", "request_success"):
                delta = counters.get(key)
                if delta is not None and span_s > 0:
                    rates[f"{key}_per_s"] = round(float(delta) / span_s, 3)
            queries = counters.get("prefix_cache_queries")
            hits = counters.get("prefix_cache_hits")
            if queries is not None and hits is not None and queries > 0:
                cache_rate = round(float(hits) / float(queries), 4)

        gauges: dict[str, dict[str, Any]] = {}
        if in_bucket:
            for key, needles in _SERVER_GAUGE_SPECS:
                values: list[float] = []
                metric_name: str | None = None
                for snap in in_bucket:
                    name, val = _pick_metric(snap.get("values") or {}, needles)
                    if val is not None:
                        metric_name = metric_name or name
                        values.append(float(val))
                if values:
                    gauges[key] = {
                        "metric": metric_name,
                        "samples": len(values),
                        "min": round(min(values), 4),
                        "mean": round(sum(values) / len(values), 4),
                        "max": round(max(values), 4),
                        "last": round(values[-1], 4),
                    }

        buckets.append({
            "bucket": idx,
            "start_s": round(start_s, 3),
            "end_s": round(min(wall_s, (idx + 1) * bucket_seconds), 3),
            "duration_s": round(width_s, 3),
            "partial": partial,
            "samples": len(idxs),
            "counters": counters,
            "rates": rates,
            "prefix_cache_hit_rate": cache_rate,
            "gauges": gauges,
        })
        prev_last = idxs[-1] if idxs else None
    return {
        "bucket_seconds": bucket_seconds,
        "samples_total": len(snaps),
        "buckets": buckets,
    }


class ServerMetricsSampler:
    """Scrape a Prometheus /metrics endpoint before, during and after a level."""

    def __init__(self, url: str, interval: float = 1.0, timeout: float = 2.0) -> None:
        self.url = url
        self.interval = max(0.05, float(interval))
        self.timeout = max(0.1, float(timeout))
        self.snapshots: list[dict[str, Any]] = []
        self.warnings: list[str] = []
        self._session: aiohttp.ClientSession | None = None
        self._task: asyncio.Task[None] | None = None
        self._t0 = 0.0

    def _warn(self, message: str) -> None:
        if len(self.warnings) < 8 and message not in self.warnings:
            self.warnings.append(message)

    async def _scrape(self, t_s: float) -> dict[str, Any] | None:
        assert self._session is not None
        try:
            async with self._session.get(
                self.url, timeout=aiohttp.ClientTimeout(total=self.timeout)
            ) as resp:
                if resp.status != 200:
                    self._warn(f"metrics scrape HTTP {resp.status}")
                    return None
                text = await resp.text()
        except Exception as exc:  # noqa: BLE001 - sampling must not break the benchmark
            self._warn(f"metrics scrape failed: {type(exc).__name__}: {exc}")
            return None
        values = parse_prometheus_metrics(text)
        if not values:
            self._warn("no recognized vLLM metrics in scrape")
            return None
        return {"t_s": round(float(t_s), 3), "values": values}

    async def begin(self) -> None:
        self._session = aiohttp.ClientSession()
        snap = await self._scrape(0.0)
        if snap is not None:
            self.snapshots.append(snap)

    def start_loop(self, t0: float) -> None:
        self._t0 = t0
        self._task = asyncio.create_task(self._loop())

    async def _loop(self) -> None:
        try:
            while True:
                await asyncio.sleep(self.interval)
                snap = await self._scrape(time.perf_counter() - self._t0)
                if snap is not None:
                    self.snapshots.append(snap)
        except asyncio.CancelledError:
            raise

    async def finish(self, wall_s: float) -> dict[str, Any]:
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        snap = await self._scrape(wall_s)
        if snap is not None:
            self.snapshots.append(snap)
        if self._session is not None:
            await self._session.close()
            self._session = None
        return summarize_server_metrics(self.snapshots, self.warnings)


async def _begin_metrics(args: argparse.Namespace) -> ServerMetricsSampler | None:
    url = getattr(args, "metrics_url", "") or ""
    if not url:
        return None
    sampler = ServerMetricsSampler(url, getattr(args, "metrics_interval", 1.0) or 1.0)
    await sampler.begin()
    return sampler


def summarize_level(
    concurrency: int | None,
    results: list[dict[str, Any]],
    wall_s: float,
    output_tokens_requested: int,
    *,
    slo_ttft_ms: float | None = None,
    slo_tpot_ms: float | None = None,
    slo_itl_p95_ms: float | None = None,
    slo_max_tool_failed_calls: int | None = None,
    slo_max_tool_retries: int | None = None,
    slo_tool_limits: list[dict[str, Any]] | None = None,
    load_mode: str = "closed",
    request_rate_rps: float | None = None,
    duration_s: float | None = None,
    arrival_process: str | None = None,
    peak_in_flight: int | None = None,
    avg_in_flight: float | None = None,
) -> dict[str, Any]:
    ok = [r for r in results if r.get("ok")]
    fails = [r for r in results if not r.get("ok")]
    ttfts = [r["ttft_ms"] for r in ok]
    tpots = [r["tpot_ms"] for r in ok]
    lats = [r["latency_ms"] for r in ok]
    toks = sum(int(r.get("tokens", 0)) for r in ok)
    prompt_tokens = [r["prompt_tokens"] for r in ok if r.get("prompt_tokens") is not None]
    n = len(results)
    tool_calls_total = sum(int(r.get("tool_calls", 0) or 0) for r in ok)
    tool_requests = sum(1 for r in ok if int(r.get("tool_calls", 0) or 0) > 0)
    tool_attempts = sum(int(r.get("tool_attempts", 0) or 0) for r in ok)
    tool_retries = sum(int(r.get("tool_retries", 0) or 0) for r in ok)
    tool_failed_calls = sum(int(r.get("tool_failed_calls", 0) or 0) for r in ok)
    tool_failed_attempts = sum(int(r.get("tool_failed_attempts", 0) or 0) for r in ok)
    tool_timeout_attempts = sum(int(r.get("tool_timeout_attempts", 0) or 0) for r in ok)
    tool_timeout_calls = sum(int(r.get("tool_timeout_calls", 0) or 0) for r in ok)
    tool_deadline_attempts = sum(int(r.get("tool_deadline_attempts", 0) or 0) for r in ok)
    tool_deadline_calls = sum(int(r.get("tool_deadline_calls", 0) or 0) for r in ok)
    tool_breakdown_acc: dict[str, dict[str, Any]] = {}
    for r in ok:
        raw_stats = r.get("tool_stats")
        if not isinstance(raw_stats, dict):
            continue
        for tool_name, raw_stat in raw_stats.items():
            if not isinstance(tool_name, str) or not isinstance(raw_stat, dict):
                continue
            stat = tool_breakdown_acc.setdefault(tool_name, _empty_tool_stat())
            for field in TOOL_STAT_INT_FIELDS:
                stat[field] += int(raw_stat.get(field, 0) or 0)
            stat["total_wait_ms"] += float(raw_stat.get("total_wait_ms", 0.0) or 0.0)
            stat["max_call_wait_ms"] = max(
                float(stat.get("max_call_wait_ms", 0.0) or 0.0),
                float(raw_stat.get("max_call_wait_ms", 0.0) or 0.0),
            )
    tool_breakdown = _finalize_tool_stats(tool_breakdown_acc)
    rounds_vals = [max(1, int(r.get("rounds", 1) or 1)) for r in ok]
    tool_waits = [float(r.get("tool_wait_ms", 0.0) or 0.0) for r in ok]
    model_lats = [float(r.get("model_latency_ms", r.get("latency_ms", 0.0)) or 0.0) for r in ok]
    model_tpots = [float(r["model_tpot_ms"]) for r in ok if r.get("model_tpot_ms") is not None]
    itl_samples: list[float] = []
    for r in ok:
        vals = r.get("itl_ms")
        if isinstance(vals, (list, tuple)):
            itl_samples.extend(float(v) for v in vals if isinstance(v, (int, float)))
    loop_requests = sum(1 for v in rounds_vals if v > 1)
    error_kinds: dict[str, int] = {}
    for f in fails:
        kind = str(f.get("error_kind") or "other")
        error_kinds[kind] = error_kinds.get(kind, 0) + 1
    retry_vals = [max(0, int(r.get("retries", 0) or 0)) for r in results]
    retried_requests = sum(1 for v in retry_vals if v > 0)
    total_retries = sum(retry_vals)
    truncated_requests = sum(
        1 for r in results
        if r.get("error_kind") == "truncated"
        or (r.get("ok") and r.get("stream_complete") is False)
    )
    ttft_limit = float(slo_ttft_ms) if slo_ttft_ms and slo_ttft_ms > 0 else None
    tpot_limit = float(slo_tpot_ms) if slo_tpot_ms and slo_tpot_ms > 0 else None
    itl_p95_limit = float(slo_itl_p95_ms) if slo_itl_p95_ms and slo_itl_p95_ms > 0 else None
    tool_failed_limit = (
        int(slo_max_tool_failed_calls)
        if slo_max_tool_failed_calls is not None and slo_max_tool_failed_calls >= 0
        else None
    )
    tool_retry_limit = (
        int(slo_max_tool_retries)
        if slo_max_tool_retries is not None and slo_max_tool_retries >= 0
        else None
    )
    active_tool_limits = list(slo_tool_limits) if slo_tool_limits else None
    slo_enabled = (
        ttft_limit is not None or tpot_limit is not None or itl_p95_limit is not None
        or tool_failed_limit is not None or tool_retry_limit is not None
        or active_tool_limits is not None
    )
    slo_ok: int | None = None
    slo_attainment: float | None = None
    slo_fail_counts: dict[str, int] | None = None
    goodput_rps: float | None = None
    if slo_enabled:
        fail_counts: dict[str, int] = {}
        slo_ok = 0
        for r in ok:
            reasons = _slo_failure_reasons(
                r, ttft_limit, tpot_limit, itl_p95_limit,
                tool_failed_limit, tool_retry_limit, active_tool_limits,
            )
            if not reasons:
                slo_ok += 1
            for reason in reasons:
                fail_counts[reason] = fail_counts.get(reason, 0) + 1
        if fails:
            fail_counts["request_failed"] = len(fails)
        slo_fail_counts = dict(sorted(fail_counts.items()))
        slo_attainment = round(slo_ok / n, 4) if n else 0.0
        goodput_rps = round(slo_ok / wall_s, 2) if wall_s > 0 else 0.0
    level = {
        "load_mode": load_mode,
        "concurrency": concurrency,
        "n": n,
        "ok": len(ok),
        "fail": len(fails),
        "error_rate": round(len(fails) / n, 4) if n else 0.0,
        "errors_sample": [str(f.get("err"))[:300] for f in fails[:3]],
        "error_kinds": dict(sorted(error_kinds.items())),
        "retried_requests": retried_requests,
        "total_retries": total_retries,
        "retry_rate": round(retried_requests / n, 4) if n else 0.0,
        "avg_retries": round(total_retries / n, 2) if n else 0.0,
        "truncated_requests": truncated_requests,
        "truncated_rate": round(truncated_requests / n, 4) if n else 0.0,
        "wall_s": round(wall_s, 3),
        "ttft_p50_ms": round(percentile(ttfts, 50), 1),
        "ttft_p90_ms": round(percentile(ttfts, 90), 1),
        "ttft_p95_ms": round(percentile(ttfts, 95), 1),
        "ttft_p99_ms": round(percentile(ttfts, 99), 1),
        "tpot_p50_ms": round(percentile(tpots, 50), 2),
        "tpot_p95_ms": round(percentile(tpots, 95), 2),
        "tpot_p99_ms": round(percentile(tpots, 99), 2),
        "itl_sample_count": len(itl_samples),
        "itl_p50_ms": round(percentile(itl_samples, 50), 2) if itl_samples else None,
        "itl_p95_ms": round(percentile(itl_samples, 95), 2) if itl_samples else None,
        "itl_p99_ms": round(percentile(itl_samples, 99), 2) if itl_samples else None,
        "itl_max_ms": round(max(itl_samples), 2) if itl_samples else None,
        "avg_itl_ms": round(sum(itl_samples) / len(itl_samples), 2) if itl_samples else None,
        "latency_p50_ms": round(percentile(lats, 50), 1),
        "latency_p95_ms": round(percentile(lats, 95), 1),
        "latency_p99_ms": round(percentile(lats, 99), 1),
        "output_tps": round(toks / wall_s, 1) if wall_s > 0 else 0.0,
        "rps": round(len(ok) / wall_s, 2) if wall_s > 0 else 0.0,
        "avg_output_tokens": round(toks / len(ok), 1) if ok else 0.0,
        "requested_output_tokens": output_tokens_requested,
        "avg_prompt_tokens_server": round(sum(prompt_tokens) / len(prompt_tokens), 1) if prompt_tokens else None,
        "slo_ttft_ms": ttft_limit,
        "slo_tpot_ms": tpot_limit,
        "slo_itl_p95_ms": itl_p95_limit,
        "slo_max_tool_failed_calls": tool_failed_limit,
        "slo_max_tool_retries": tool_retry_limit,
        "slo_tool_limits": active_tool_limits,
        "slo_ok": slo_ok,
        "slo_attainment": slo_attainment,
        "slo_fail_counts": slo_fail_counts,
        "goodput_rps": goodput_rps,
        "tool_call_requests": tool_requests,
        "tool_call_rate": round(tool_requests / n, 4) if n else 0.0,
        "avg_tool_calls": round(tool_calls_total / len(ok), 2) if ok else 0.0,
        "tool_loop_requests": loop_requests,
        "avg_rounds": round(sum(rounds_vals) / len(rounds_vals), 2) if rounds_vals else 0.0,
        "avg_tool_wait_ms": round(sum(tool_waits) / len(ok), 1) if ok else 0.0,
        "avg_model_latency_ms": round(sum(model_lats) / len(ok), 1) if ok else 0.0,
        "avg_model_tpot_ms": round(sum(model_tpots) / len(model_tpots), 2) if model_tpots else None,
        "tool_attempts": tool_attempts,
        "tool_retries": tool_retries,
        "tool_failed_calls": tool_failed_calls,
        "tool_failed_attempts": tool_failed_attempts,
        "tool_timeout_attempts": tool_timeout_attempts,
        "tool_timeout_calls": tool_timeout_calls,
        "tool_deadline_attempts": tool_deadline_attempts,
        "tool_deadline_calls": tool_deadline_calls,
        "tool_breakdown": tool_breakdown,
        "tool_retry_rate": round(tool_retries / tool_attempts, 4) if tool_attempts else 0.0,
        "tool_failure_rate": round(tool_failed_attempts / tool_attempts, 4) if tool_attempts else 0.0,
        "tool_timeout_rate": round(tool_timeout_attempts / tool_attempts, 4) if tool_attempts else 0.0,
        "tool_deadline_rate": round(tool_deadline_calls / tool_attempts, 4) if tool_attempts else 0.0,
    }
    if load_mode == "open":
        level.update({
            "request_rate_rps": float(request_rate_rps) if request_rate_rps is not None else None,
            "duration_s": float(duration_s) if duration_s is not None else None,
            "arrival_process": arrival_process,
            "peak_in_flight": peak_in_flight if peak_in_flight is not None else 0,
            "avg_in_flight": round(float(avg_in_flight), 2) if avg_in_flight is not None else 0.0,
        })
    return level


def summarize_timeseries(
    results: list[dict[str, Any]],
    bucket_seconds: float,
    wall_s: float,
    *,
    slo_ttft_ms: float | None = None,
    slo_tpot_ms: float | None = None,
    slo_itl_p95_ms: float | None = None,
    slo_max_tool_failed_calls: int | None = None,
    slo_max_tool_retries: int | None = None,
    slo_tool_limits: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Bucket requests by finish time and compute per-bucket throughput/latency.

    Requests are attributed to the bucket containing their completion time, so
    slow requests do not distort earlier buckets. Empty buckets are kept in the
    series (metrics null) so gaps remain visible; stability statistics use only
    non-empty buckets.
    """
    if bucket_seconds <= 0:
        raise ValueError("bucket_seconds must be > 0")
    n_buckets = max(1, int(math.ceil(wall_s / bucket_seconds))) if wall_s > 0 else 1
    buckets: list[list[dict[str, Any]]] = [[] for _ in range(n_buckets)]
    for r in results:
        finished = r.get("finished_s")
        if finished is None:
            finished = float(r.get("latency_ms", 0.0) or 0.0) / 1000.0
        idx = min(n_buckets - 1, max(0, int(float(finished) // bucket_seconds)))
        buckets[idx].append(r)

    ttft_limit = float(slo_ttft_ms) if slo_ttft_ms and slo_ttft_ms > 0 else None
    tpot_limit = float(slo_tpot_ms) if slo_tpot_ms and slo_tpot_ms > 0 else None
    itl_p95_limit = float(slo_itl_p95_ms) if slo_itl_p95_ms and slo_itl_p95_ms > 0 else None
    tool_failed_limit = (
        int(slo_max_tool_failed_calls)
        if slo_max_tool_failed_calls is not None and slo_max_tool_failed_calls >= 0
        else None
    )
    tool_retry_limit = (
        int(slo_max_tool_retries)
        if slo_max_tool_retries is not None and slo_max_tool_retries >= 0
        else None
    )
    active_tool_limits = list(slo_tool_limits) if slo_tool_limits else None
    slo_enabled = (
        ttft_limit is not None or tpot_limit is not None or itl_p95_limit is not None
        or tool_failed_limit is not None or tool_retry_limit is not None
        or active_tool_limits is not None
    )
    series: list[dict[str, Any]] = []
    for idx, rs in enumerate(buckets):
        ok = [r for r in rs if r.get("ok")]
        fails = [r for r in rs if not r.get("ok")]
        ttfts = [r["ttft_ms"] for r in ok]
        tpots = [r["tpot_ms"] for r in ok]
        lats = [r["latency_ms"] for r in ok]
        toks = sum(int(r.get("tokens", 0)) for r in ok)
        start_s = idx * bucket_seconds
        width_s = min(bucket_seconds, max(0.0, wall_s - start_s))
        partial = width_s < bucket_seconds - 1e-9
        slo_ok: int | None = None
        slo_attainment: float | None = None
        if slo_enabled:
            slo_ok = sum(
                1 for r in ok
                if _meets_slo(r, ttft_limit, tpot_limit, itl_p95_limit,
                              tool_failed_limit, tool_retry_limit, active_tool_limits)
            )
            slo_attainment = round(slo_ok / len(rs), 4) if rs else None
        series.append({
            "bucket": idx,
            "start_s": round(start_s, 3),
            "end_s": round(min(wall_s, (idx + 1) * bucket_seconds), 3),
            "duration_s": round(width_s, 3),
            "partial": partial,
            "n": len(rs),
            "ok": len(ok),
            "fail": len(fails),
            "error_rate": round(len(fails) / len(rs), 4) if rs else 0.0,
            "output_tps": round(toks / width_s, 1) if width_s > 0 else 0.0,
            "rps": round(len(ok) / width_s, 2) if width_s > 0 else 0.0,
            "ttft_p50_ms": round(percentile(ttfts, 50), 1) if ttfts else None,
            "ttft_p95_ms": round(percentile(ttfts, 95), 1) if ttfts else None,
            "ttft_p99_ms": round(percentile(ttfts, 99), 1) if ttfts else None,
            "tpot_p95_ms": round(percentile(tpots, 95), 2) if tpots else None,
            "latency_p95_ms": round(percentile(lats, 95), 1) if lats else None,
            "slo_ok": slo_ok,
            "slo_attainment": slo_attainment,
        })

    nonempty = [b for b in series if b["n"] > 0]
    # Stability statistics exclude the trailing partial bucket (short soak drain).
    stable = [b for b in nonempty if not b.get("partial")]
    if not stable:
        stable = nonempty
    tps_values = [float(b["output_tps"]) for b in stable]
    ttft_values = [float(b["ttft_p95_ms"]) for b in stable if b["ttft_p95_ms"] is not None]

    def _mean(xs: list[float]) -> float | None:
        return sum(xs) / len(xs) if xs else None

    def _half_drift(values: list[float]) -> float | None:
        if len(values) < 2:
            return None
        mid = len(values) // 2
        first = _mean(values[:mid])
        second = _mean(values[mid:])
        if first is None or second is None or first == 0:
            return None
        return round((second - first) / first * 100.0, 2)

    mean_tps = _mean(tps_values)
    if mean_tps and len(tps_values) > 1:
        variance = sum((v - mean_tps) ** 2 for v in tps_values) / len(tps_values)
        cv = round(math.sqrt(variance) / mean_tps * 100.0, 2)
    else:
        cv = 0.0 if len(tps_values) <= 1 else None
    slo_values = [float(b["slo_attainment"]) for b in nonempty if b.get("slo_attainment") is not None]
    stability = {
        "bucket_seconds": bucket_seconds,
        "total_buckets": len(series),
        "non_empty_buckets": len(nonempty),
        "partial_buckets": sum(1 for b in series if b.get("partial")),
        "stability_buckets": len(stable),
        "mean_output_tps": round(mean_tps, 1) if mean_tps is not None else None,
        "output_tps_cv_pct": cv,
        "output_tps_drift_pct": _half_drift(tps_values),
        "ttft_p95_drift_pct": _half_drift(ttft_values),
        "error_buckets": sum(1 for b in series if b["fail"] > 0),
        "max_error_rate": round(max((float(b["error_rate"]) for b in series), default=0.0), 4),
        "slo_attainment_min": round(min(slo_values), 4) if slo_values else None,
    }
    return series, stability


def _attach_timeseries(
    level: dict[str, Any],
    results: list[dict[str, Any]],
    wall_s: float,
    bucket_seconds: float,
    slo_ttft_ms: float,
    slo_tpot_ms: float,
    slo_itl_p95_ms: float = 0.0,
    slo_max_tool_failed_calls: int = -1,
    slo_max_tool_retries: int = -1,
    slo_tool_limits: list[dict[str, Any]] | None = None,
) -> None:
    if bucket_seconds <= 0:
        return
    series, stability = summarize_timeseries(
        results,
        bucket_seconds,
        wall_s,
        slo_ttft_ms=slo_ttft_ms,
        slo_tpot_ms=slo_tpot_ms,
        slo_itl_p95_ms=slo_itl_p95_ms,
        slo_max_tool_failed_calls=slo_max_tool_failed_calls,
        slo_max_tool_retries=slo_max_tool_retries,
        slo_tool_limits=slo_tool_limits,
    )
    level["series"] = series
    level["stability"] = stability


def _attach_server_series(
    level: dict[str, Any],
    sampler: ServerMetricsSampler | None,
    bucket_seconds: float,
    wall_s: float,
) -> None:
    if sampler is None or bucket_seconds <= 0:
        return
    level["server_series"] = bucketize_server_metrics(sampler.snapshots, bucket_seconds, wall_s)


async def run_level(args: argparse.Namespace, concurrency: int) -> dict[str, Any]:
    sem = asyncio.Semaphore(concurrency)
    connector = aiohttp.TCPConnector(limit=0)
    results: list[dict[str, Any]] = []
    sampler = await _begin_metrics(args)

    async with aiohttp.ClientSession(connector=connector) as session:
        t0 = time.perf_counter()
        if sampler is not None:
            sampler.start_loop(t0)

        async def worker(i: int) -> None:
            spec = request_for_index(args, i)
            async with sem:
                start_rel = time.perf_counter() - t0
                r = await one_request(
                    session,
                    args.base_url,
                    args.model,
                    spec["prompt"],
                    spec["max_tokens"],
                    args.timeout,
                    args.api_key,
                    messages=spec["messages"],
                    tools=spec["tools"],
                    tool_choice=spec["tool_choice"],
                    tool_results=spec["tool_results"],
                    tool_delays=spec.get("tool_delays"),
                    tool_policies=spec.get("tool_policies"),
                    tool_delay_ms=getattr(args, "tool_delay_ms", 0.0),
                    tool_delay_jitter_ms=getattr(args, "tool_delay_jitter_ms", 0.0),
                    tool_fail_rate=getattr(args, "tool_fail_rate", 0.0),
                    max_tool_retries=getattr(args, "max_tool_retries", 0),
                    tool_retry_backoff_ms=getattr(args, "tool_retry_backoff_ms", 50.0),
                    tool_retry_backoff_mode=getattr(args, "tool_retry_backoff_mode", "fixed"),
                    tool_retry_backoff_max_ms=getattr(args, "tool_retry_backoff_max_ms", 2000.0),
                    tool_timeout_ms=getattr(args, "tool_timeout_ms", 0.0),
                    tool_deadline_ms=getattr(args, "tool_deadline_ms", 0.0),
                    tool_exec_mode=getattr(args, "tool_exec_mode", "parallel"),
                    seed=getattr(args, "seed", 1234),
                    request_index=i,
                    max_tool_rounds=getattr(args, "max_tool_rounds", 1),
                    max_retries=getattr(args, "max_retries", 0),
                    retry_backoff_ms=getattr(args, "retry_backoff_ms", 100.0),
                    retry_backoff_max_ms=getattr(args, "retry_backoff_max_ms", 2000.0),
                    strict_stream=bool(getattr(args, "strict_stream", False)),
                )
                r["started_s"] = round(start_rel, 4)
                r["finished_s"] = round(time.perf_counter() - t0, 4)
                results.append(r)

        await asyncio.gather(*(worker(i) for i in range(args.num_prompts)))
        wall = time.perf_counter() - t0

    level = summarize_level(
        concurrency,
        results,
        wall,
        args.output_tokens,
        slo_ttft_ms=getattr(args, "slo_ttft_ms", 0.0),
        slo_tpot_ms=getattr(args, "slo_tpot_ms", 0.0),
        slo_itl_p95_ms=getattr(args, "slo_itl_p95_ms", 0.0),
        slo_max_tool_failed_calls=getattr(args, "slo_max_tool_failed_calls", -1),
        slo_max_tool_retries=getattr(args, "slo_max_tool_retries", -1),
        slo_tool_limits=getattr(args, "slo_tool_limits", None),
    )
    _attach_timeseries(
        level, results, wall,
        getattr(args, "bucket_seconds", 0.0) or 0.0,
        getattr(args, "slo_ttft_ms", 0.0) or 0.0,
        getattr(args, "slo_tpot_ms", 0.0) or 0.0,
        getattr(args, "slo_itl_p95_ms", 0.0) or 0.0,
        getattr(args, "slo_max_tool_failed_calls", -1),
        getattr(args, "slo_max_tool_retries", -1),
        getattr(args, "slo_tool_limits", None),
    )
    if sampler is not None:
        level["server_metrics"] = await sampler.finish(wall)
        _attach_server_series(
            level, sampler, getattr(args, "bucket_seconds", 0.0) or 0.0, wall
        )
    return level


async def run_soak_level(args: argparse.Namespace, concurrency: int) -> dict[str, Any]:
    """Closed-loop soak: keep ``concurrency`` workers busy for --soak-seconds."""
    connector = aiohttp.TCPConnector(limit=0)
    results: list[dict[str, Any]] = []
    sampler = await _begin_metrics(args)
    t0 = time.perf_counter()
    deadline = t0 + args.soak_seconds
    next_index = 0
    if sampler is not None:
        sampler.start_loop(t0)

    async with aiohttp.ClientSession(connector=connector) as session:
        async def worker() -> None:
            nonlocal next_index
            while time.perf_counter() < deadline:
                i = next_index
                next_index += 1
                spec = request_for_index(args, i)
                start_rel = time.perf_counter() - t0
                r = await one_request(
                    session,
                    args.base_url,
                    args.model,
                    spec["prompt"],
                    spec["max_tokens"],
                    args.timeout,
                    args.api_key,
                    messages=spec["messages"],
                    tools=spec["tools"],
                    tool_choice=spec["tool_choice"],
                    tool_results=spec["tool_results"],
                    tool_delays=spec.get("tool_delays"),
                    tool_policies=spec.get("tool_policies"),
                    tool_delay_ms=getattr(args, "tool_delay_ms", 0.0),
                    tool_delay_jitter_ms=getattr(args, "tool_delay_jitter_ms", 0.0),
                    tool_fail_rate=getattr(args, "tool_fail_rate", 0.0),
                    max_tool_retries=getattr(args, "max_tool_retries", 0),
                    tool_retry_backoff_ms=getattr(args, "tool_retry_backoff_ms", 50.0),
                    tool_retry_backoff_mode=getattr(args, "tool_retry_backoff_mode", "fixed"),
                    tool_retry_backoff_max_ms=getattr(args, "tool_retry_backoff_max_ms", 2000.0),
                    tool_timeout_ms=getattr(args, "tool_timeout_ms", 0.0),
                    tool_deadline_ms=getattr(args, "tool_deadline_ms", 0.0),
                    tool_exec_mode=getattr(args, "tool_exec_mode", "parallel"),
                    seed=getattr(args, "seed", 1234),
                    request_index=i,
                    max_tool_rounds=getattr(args, "max_tool_rounds", 1),
                    max_retries=getattr(args, "max_retries", 0),
                    retry_backoff_ms=getattr(args, "retry_backoff_ms", 100.0),
                    retry_backoff_max_ms=getattr(args, "retry_backoff_max_ms", 2000.0),
                    strict_stream=bool(getattr(args, "strict_stream", False)),
                )
                r["started_s"] = round(start_rel, 4)
                r["finished_s"] = round(time.perf_counter() - t0, 4)
                results.append(r)

        await asyncio.gather(*(worker() for _ in range(concurrency)))
        wall = time.perf_counter() - t0

    level = summarize_level(
        concurrency,
        results,
        wall,
        args.output_tokens,
        slo_ttft_ms=getattr(args, "slo_ttft_ms", 0.0),
        slo_tpot_ms=getattr(args, "slo_tpot_ms", 0.0),
        slo_itl_p95_ms=getattr(args, "slo_itl_p95_ms", 0.0),
        slo_max_tool_failed_calls=getattr(args, "slo_max_tool_failed_calls", -1),
        slo_max_tool_retries=getattr(args, "slo_max_tool_retries", -1),
        slo_tool_limits=getattr(args, "slo_tool_limits", None),
    )
    level.update({
        "soak": True,
        "duration_s": float(args.soak_seconds),
        "target_concurrency": concurrency,
    })
    _attach_timeseries(
        level, results, wall,
        getattr(args, "bucket_seconds", 0.0) or 0.0,
        getattr(args, "slo_ttft_ms", 0.0) or 0.0,
        getattr(args, "slo_tpot_ms", 0.0) or 0.0,
        getattr(args, "slo_itl_p95_ms", 0.0) or 0.0,
        getattr(args, "slo_max_tool_failed_calls", -1),
        getattr(args, "slo_max_tool_retries", -1),
        getattr(args, "slo_tool_limits", None),
    )
    if sampler is not None:
        level["server_metrics"] = await sampler.finish(wall)
        _attach_server_series(
            level, sampler, getattr(args, "bucket_seconds", 0.0) or 0.0, wall
        )
    return level


def build_arrival_offsets(rate_rps: float, duration_s: float, process: str, rng: random.Random) -> list[float]:
    """Return relative arrival times (seconds) for an open-loop level."""
    if rate_rps <= 0 or duration_s <= 0:
        raise ValueError("request rate and duration must be > 0")
    if process == "constant":
        n = max(1, int(rate_rps * duration_s + 1e-9))
        return [i / rate_rps for i in range(n)]
    if process == "poisson":
        offsets = [0.0]
        t = 0.0
        while True:
            t += rng.expovariate(rate_rps)
            if t >= duration_s:
                break
            offsets.append(t)
        return offsets
    raise ValueError(f"unknown arrival process: {process}")


async def run_open_level(args: argparse.Namespace, rate_rps: float, level_index: int = 0) -> dict[str, Any]:
    rng = random.Random(args.seed * 1_000_003 + level_index * 7919 + int(round(rate_rps * 1000)))
    offsets = build_arrival_offsets(rate_rps, args.duration, args.arrival_process, rng)
    connector = aiohttp.TCPConnector(limit=0)
    results: list[dict[str, Any]] = []
    active = 0
    peak_in_flight = 0
    tasks: set[asyncio.Task[None]] = set()
    sampler = await _begin_metrics(args)

    async with aiohttp.ClientSession(connector=connector) as session:
        async def worker(i: int) -> None:
            nonlocal active
            spec = request_for_index(args, i)
            start_rel = time.perf_counter() - t0
            try:
                r = await one_request(
                    session,
                    args.base_url,
                    args.model,
                    spec["prompt"],
                    spec["max_tokens"],
                    args.timeout,
                    args.api_key,
                    messages=spec["messages"],
                    tools=spec["tools"],
                    tool_choice=spec["tool_choice"],
                    tool_results=spec["tool_results"],
                    tool_delays=spec.get("tool_delays"),
                    tool_policies=spec.get("tool_policies"),
                    tool_delay_ms=getattr(args, "tool_delay_ms", 0.0),
                    tool_delay_jitter_ms=getattr(args, "tool_delay_jitter_ms", 0.0),
                    tool_fail_rate=getattr(args, "tool_fail_rate", 0.0),
                    max_tool_retries=getattr(args, "max_tool_retries", 0),
                    tool_retry_backoff_ms=getattr(args, "tool_retry_backoff_ms", 50.0),
                    tool_retry_backoff_mode=getattr(args, "tool_retry_backoff_mode", "fixed"),
                    tool_retry_backoff_max_ms=getattr(args, "tool_retry_backoff_max_ms", 2000.0),
                    tool_timeout_ms=getattr(args, "tool_timeout_ms", 0.0),
                    tool_deadline_ms=getattr(args, "tool_deadline_ms", 0.0),
                    tool_exec_mode=getattr(args, "tool_exec_mode", "parallel"),
                    seed=getattr(args, "seed", 1234),
                    request_index=i,
                    max_tool_rounds=getattr(args, "max_tool_rounds", 1),
                    max_retries=getattr(args, "max_retries", 0),
                    retry_backoff_ms=getattr(args, "retry_backoff_ms", 100.0),
                    retry_backoff_max_ms=getattr(args, "retry_backoff_max_ms", 2000.0),
                    strict_stream=bool(getattr(args, "strict_stream", False)),
                )
                r["started_s"] = round(start_rel, 4)
                r["finished_s"] = round(time.perf_counter() - t0, 4)
                results.append(r)
            finally:
                active -= 1

        t0 = time.perf_counter()
        if sampler is not None:
            sampler.start_loop(t0)
        for i, at in enumerate(offsets):
            delay = t0 + at - time.perf_counter()
            if delay > 0:
                await asyncio.sleep(delay)
            active += 1
            peak_in_flight = max(peak_in_flight, active)
            task = asyncio.create_task(worker(i))
            tasks.add(task)
            task.add_done_callback(tasks.discard)
        if tasks:
            await asyncio.gather(*list(tasks))
        wall = time.perf_counter() - t0

    busy_s = sum(float(r.get("latency_ms", 0.0) or 0.0) for r in results) / 1000.0
    avg_in_flight = busy_s / wall if wall > 0 else 0.0
    level = summarize_level(
        None,
        results,
        wall,
        args.output_tokens,
        slo_ttft_ms=getattr(args, "slo_ttft_ms", 0.0),
        slo_tpot_ms=getattr(args, "slo_tpot_ms", 0.0),
        slo_itl_p95_ms=getattr(args, "slo_itl_p95_ms", 0.0),
        slo_max_tool_failed_calls=getattr(args, "slo_max_tool_failed_calls", -1),
        slo_max_tool_retries=getattr(args, "slo_max_tool_retries", -1),
        slo_tool_limits=getattr(args, "slo_tool_limits", None),
        load_mode="open",
        request_rate_rps=rate_rps,
        duration_s=args.duration,
        arrival_process=args.arrival_process,
        peak_in_flight=peak_in_flight,
        avg_in_flight=avg_in_flight,
    )
    _attach_timeseries(
        level, results, wall,
        getattr(args, "bucket_seconds", 0.0) or 0.0,
        getattr(args, "slo_ttft_ms", 0.0) or 0.0,
        getattr(args, "slo_tpot_ms", 0.0) or 0.0,
        getattr(args, "slo_itl_p95_ms", 0.0) or 0.0,
        getattr(args, "slo_max_tool_failed_calls", -1),
        getattr(args, "slo_max_tool_retries", -1),
        getattr(args, "slo_tool_limits", None),
    )
    if sampler is not None:
        level["server_metrics"] = await sampler.finish(wall)
        _attach_server_series(
            level, sampler, getattr(args, "bucket_seconds", 0.0) or 0.0, wall
        )
    return level


def parse_concurrency(raw: str) -> list[int]:
    values = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        value = int(part)
        if value <= 0:
            raise argparse.ArgumentTypeError("concurrency values must be > 0")
        values.append(value)
    if not values:
        raise argparse.ArgumentTypeError("--concurrency needs at least one value")
    return values


def parse_request_rates(raw: str) -> list[float]:
    values: list[float] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            value = float(part)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"invalid request rate: {part!r}") from exc
        if not math.isfinite(value) or value <= 0:
            raise argparse.ArgumentTypeError("request rates must be finite and > 0")
        values.append(value)
    if not values:
        raise argparse.ArgumentTypeError("--request-rate needs at least one value")
    return values


def write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


async def run(args: argparse.Namespace) -> int:
    load_mode = getattr(args, "load_mode", "closed")
    soak_seconds = getattr(args, "soak_seconds", 0.0) or 0.0
    bucket_seconds = getattr(args, "bucket_seconds", 0.0) or 0.0
    if load_mode == "open":
        args.request_rate_values = parse_request_rates(args.request_rate)
        args.concurrency_values = []
    else:
        args.concurrency_values = parse_concurrency(args.concurrency)
        args.request_rate_values = []

    prompt_records = getattr(args, "prompt_records", None)
    prompt_meta = getattr(args, "prompt_meta", None)
    effective_prompt_mode = "dataset" if prompt_records else args.prompt_mode

    if args.warmup > 0:
        if prompt_records:
            warm_spec = request_for_index(args, 0)
            warm_prompt: str | None = warm_spec["prompt"]
            warm_messages: list[dict[str, str]] | None = warm_spec["messages"]
            warm_tools = warm_spec["tools"]
            warm_tool_choice = warm_spec["tool_choice"]
            warm_tool_results = warm_spec["tool_results"]
            warm_tool_delays = warm_spec.get("tool_delays")
        else:
            warm_prompt = make_prompt(64, seed=args.seed, mode="shared", style=args.prompt_style)
            warm_messages = None
            warm_tools = None
            warm_tool_choice = None
            warm_tool_results = None
            warm_tool_delays = None
        async with aiohttp.ClientSession() as session:
            for _ in range(args.warmup):
                await one_request(
                    session,
                    args.base_url,
                    args.model,
                    warm_prompt,
                    16,
                    args.timeout,
                    args.api_key,
                    messages=warm_messages,
                    tools=warm_tools,
                    tool_choice=warm_tool_choice,
                    tool_results=warm_tool_results,
                    tool_delays=warm_tool_delays,
                    tool_delay_ms=0.0,
                    tool_delay_jitter_ms=0.0,
                    tool_exec_mode=getattr(args, "tool_exec_mode", "parallel"),
                    seed=getattr(args, "seed", 1234),
                    request_index=0,
                    max_tool_rounds=getattr(args, "max_tool_rounds", 1),
                    max_retries=getattr(args, "max_retries", 0),
                    retry_backoff_ms=getattr(args, "retry_backoff_ms", 100.0),
                    retry_backoff_max_ms=getattr(args, "retry_backoff_max_ms", 2000.0),
                    strict_stream=bool(getattr(args, "strict_stream", False)),
                )

    out: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "tag": args.tag,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "base_url": args.base_url,
        "prompt_mode": effective_prompt_mode,
        "prompt_style": args.prompt_style,
        "prompt_file": prompt_meta,
        "max_tool_rounds": int(getattr(args, "max_tool_rounds", 1)),
        "max_retries": int(getattr(args, "max_retries", 0)),
        "retry_backoff_ms": float(getattr(args, "retry_backoff_ms", 100.0)),
        "retry_backoff_max_ms": float(getattr(args, "retry_backoff_max_ms", 2000.0)),
        "strict_stream": bool(getattr(args, "strict_stream", False)),
        "tool_delay_ms": float(getattr(args, "tool_delay_ms", 0.0) or 0.0) or None,
        "tool_delay_jitter_ms": float(getattr(args, "tool_delay_jitter_ms", 0.0) or 0.0) or None,
        "tool_fail_rate": float(getattr(args, "tool_fail_rate", 0.0) or 0.0),
        "max_tool_retries": int(getattr(args, "max_tool_retries", 0) or 0),
        "tool_retry_backoff_ms": float(getattr(args, "tool_retry_backoff_ms", 50.0) or 0.0),
        "tool_retry_backoff_mode": getattr(args, "tool_retry_backoff_mode", "fixed"),
        "tool_retry_backoff_max_ms": float(getattr(args, "tool_retry_backoff_max_ms", 2000.0) or 0.0),
        "tool_timeout_ms": float(getattr(args, "tool_timeout_ms", 0.0) or 0.0) or None,
        "tool_deadline_ms": float(getattr(args, "tool_deadline_ms", 0.0) or 0.0) or None,
        "tool_exec_mode": getattr(args, "tool_exec_mode", "parallel"),
        "input_tokens_approx": args.input_tokens,
        "output_tokens": args.output_tokens,
        "num_prompts": args.num_prompts if load_mode == "closed" and soak_seconds <= 0 else None,
        "load_mode": load_mode,
        "request_rates": args.request_rate_values,
        "duration_s": args.duration if load_mode == "open" else None,
        "soak_seconds": soak_seconds if load_mode == "closed" and soak_seconds > 0 else None,
        "bucket_seconds": bucket_seconds if bucket_seconds > 0 else None,
        "metrics_url": args.metrics_url or None,
        "metrics_interval": args.metrics_interval if args.metrics_url else None,
        "arrival_process": args.arrival_process if load_mode == "open" else None,
        "seed": args.seed,
        "warmup": args.warmup,
        "slo_ttft_ms": args.slo_ttft_ms if args.slo_ttft_ms > 0 else None,
        "slo_tpot_ms": args.slo_tpot_ms if args.slo_tpot_ms > 0 else None,
        "slo_itl_p95_ms": args.slo_itl_p95_ms if args.slo_itl_p95_ms > 0 else None,
        "slo_max_tool_failed_calls": (
            args.slo_max_tool_failed_calls if args.slo_max_tool_failed_calls >= 0 else None
        ),
        "slo_max_tool_retries": (
            args.slo_max_tool_retries if args.slo_max_tool_retries >= 0 else None
        ),
        "slo_tool_limits": args.slo_tool_limits or None,
        "client": {
            "python": platform_mod.python_version(),
            "platform": platform_mod.platform(),
            "aiohttp": aiohttp.__version__,
        },
        "levels": [],
    }

    total_ok = 0
    if load_mode == "open":
        for idx, rate in enumerate(args.request_rate_values):
            if idx > 0 and args.cooldown > 0:
                await asyncio.sleep(args.cooldown)
            level = await run_open_level(args, rate, idx)
            out["levels"].append(level)
            total_ok += level["ok"]
            print(
                f"[{args.tag}] r={rate:<6g} tps={level['output_tps']:<8} rps={level['rps']:<6} "
                f"inflight_peak={level.get('peak_in_flight', 0):<3} "
                f"ttft_p50={level['ttft_p50_ms']:<7} ttft_p95={level['ttft_p95_ms']:<8} "
                f"ttft_p99={level['ttft_p99_ms']:<8} tpot={level['tpot_p50_ms']:<6} "
                f"ok={level['ok']}/{level['n']} fail={level['fail']}",
                flush=True,
            )
    else:
        for idx, concurrency in enumerate(args.concurrency_values):
            if idx > 0 and args.cooldown > 0:
                await asyncio.sleep(args.cooldown)
            if soak_seconds > 0:
                level = await run_soak_level(args, concurrency)
            else:
                level = await run_level(args, concurrency)
            out["levels"].append(level)
            total_ok += level["ok"]
            print(
                f"[{args.tag}] c={concurrency:<3} tps={level['output_tps']:<8} rps={level['rps']:<6} "
                f"ttft_p50={level['ttft_p50_ms']:<7} ttft_p95={level['ttft_p95_ms']:<8} "
                f"ttft_p99={level['ttft_p99_ms']:<8} tpot={level['tpot_p50_ms']:<6} "
                f"ok={level['ok']}/{level['n']} fail={level['fail']}",
                flush=True,
            )

    if args.out:
        write_json_atomic(Path(args.out), out)
        print(f"saved -> {args.out}")
    if total_ok == 0:
        print("all requests failed; see errors_sample in the output", file=sys.stderr)
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Streaming load tester for OpenAI-compatible LLM servers")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY", ""))
    ap.add_argument("--load-mode", choices=("closed", "open"), default="closed",
                    help="closed-loop concurrency (default) or open-loop arrival rate")
    ap.add_argument("--concurrency", default="1,4,16,64",
                    help="closed-loop concurrency list, e.g. 1,4,16,64")
    ap.add_argument("--request-rate", default="",
                    help="open-loop target arrival rate(s) in req/s, comma-separated (e.g. 2,4,8)")
    ap.add_argument("--duration", type=float, default=10.0,
                    help="open-loop arrival window in seconds per rate level")
    ap.add_argument("--arrival-process", choices=("constant", "poisson"), default="constant",
                    help="open-loop arrival process")
    ap.add_argument("--num-prompts", type=int, default=32)
    ap.add_argument("--soak-seconds", type=float, default=0.0,
                    help="closed-loop soak duration in seconds; when > 0, keeps --concurrency workers busy for this long instead of --num-prompts")
    ap.add_argument("--bucket-seconds", type=float, default=0.0,
                    help="time-series bucket size in seconds (closed or open); 0 disables series/stability output")
    ap.add_argument("--metrics-url", default="",
                    help="optional Prometheus /metrics URL (e.g. http://127.0.0.1:8000/metrics) for server-side vLLM telemetry")
    ap.add_argument("--metrics-interval", type=float, default=1.0,
                    help="seconds between Prometheus scrapes while a level is running (default 1.0)")
    ap.add_argument("--input-tokens", type=int, default=512)
    ap.add_argument("--output-tokens", type=int, default=256)
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--max-retries", type=int, default=0,
                    help="retry transient failures per HTTP round before any token streams (HTTP 408/429/5xx or transport errors); default 0")
    ap.add_argument("--retry-backoff-ms", type=float, default=100.0,
                    help="base exponential backoff in ms before the first retry (default 100)")
    ap.add_argument("--retry-backoff-max-ms", type=float, default=2000.0,
                    help="cap for exponential retry backoff in ms (default 2000)")
    ap.add_argument("--strict-stream", action="store_true",
                    help="treat streams missing [DONE] or finish_reason as truncated failures instead of successful responses")
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--cooldown", type=float, default=0.0)
    ap.add_argument("--prompt-mode", choices=("shared", "varied"), default="shared")
    ap.add_argument("--prompt-style", choices=("words", "instruct"), default="words")
    ap.add_argument("--prompt-file", default="",
                    help="JSONL workload to replay (single-turn 'prompt', multi-turn 'messages', optional 'tools'/'tool_choice'/'tool_results')")
    ap.add_argument("--max-tool-rounds", type=int, default=1,
                    help="max chat-completion rounds per prompt when the server returns tool_calls; >1 feeds canned tool results back and continues (default 1: single request)")
    ap.add_argument("--tool-delay-ms", type=float, default=0.0,
                    help="simulated tool execution delay in ms between tool-loop rounds when record has no tool_delays entry (default 0)")
    ap.add_argument("--tool-delay-jitter-ms", type=float, default=0.0,
                    help="uniform per-call jitter (+/- ms) applied to simulated tool delays, clipped at 0 and deterministic per request from --seed (default 0)")
    ap.add_argument("--tool-exec-mode", choices=TOOL_EXEC_MODES, default="parallel",
                    help="how multiple tool calls in one assistant turn are simulated: parallel=max delay (default), sequential=sum of delays")
    ap.add_argument("--tool-fail-rate", type=float, default=0.0,
                    help="simulated per-attempt tool failure probability in [0, 1] (default 0: never fail)")
    ap.add_argument("--max-tool-retries", type=int, default=0,
                    help="retries per failed simulated tool call (default 0: no tool retry); exhausted calls return an error result")
    ap.add_argument("--tool-retry-backoff-ms", type=float, default=50.0,
                    help="simulated base backoff between tool retries in ms (default 50; 0 disables wait)")
    ap.add_argument("--tool-retry-backoff-mode", choices=TOOL_RETRY_BACKOFF_MODES, default="fixed",
                    help="tool retry backoff mode: fixed (default) or exponential (base * 2^(attempt-1), capped)")
    ap.add_argument("--tool-retry-backoff-max-ms", type=float, default=2000.0,
                    help="cap for exponential tool retry backoff in ms (default 2000; ignored in fixed mode)")
    ap.add_argument("--tool-timeout-ms", type=float, default=0.0,
                    help="global per-attempt tool timeout budget in ms; sampled delay above it fails as timeout and waits only the budget; 0 disables (per-tool policies may override)")
    ap.add_argument("--tool-deadline-ms", type=float, default=0.0,
                    help="global total per-call tool deadline in ms across attempts and retry backoffs; 0 disables (per-tool policies may override)")
    ap.add_argument("--slo-ttft-ms", type=float, default=0.0,
                    help="optional TTFT SLO in ms; 0 disables SLO/goodput reporting")
    ap.add_argument("--slo-tpot-ms", type=float, default=0.0,
                    help="optional TPOT SLO in ms/token; 0 disables TPOT SLO check")
    ap.add_argument("--slo-itl-p95-ms", type=float, default=0.0,
                    help="optional per-request ITL p95 SLO in ms; requests without ITL samples fail this SLO; 0 disables")
    ap.add_argument("--slo-max-tool-failed-calls", type=int, default=-1,
                    help="optional max exhausted tool-failed calls (tool_failed_calls) per request for SLO; -1 disables, 0 requires none")
    ap.add_argument("--slo-max-tool-retries", type=int, default=-1,
                    help="optional max tool retries (tool_retries) per request for SLO; -1 disables, 0 requires no retries")
    ap.add_argument("--slo-tool-limit", action="append", default=[], metavar="TOOL:METRIC=VALUE",
                    help="repeatable per-tool per-request SLO budget; METRIC is failed_calls, retries, timeout_calls, deadline_calls (non-negative int) or max_call_wait_ms (>=0 ms)")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--out", default="")
    return ap


def main() -> int:
    args = build_parser().parse_args()
    if args.input_tokens <= 0 or args.output_tokens <= 0:
        raise SystemExit("--input-tokens and --output-tokens must be > 0")
    if args.soak_seconds < 0:
        raise SystemExit("--soak-seconds must be >= 0")
    if args.bucket_seconds < 0:
        raise SystemExit("--bucket-seconds must be >= 0")
    if args.metrics_interval <= 0:
        raise SystemExit("--metrics-interval must be > 0")
    if args.load_mode == "closed" and args.soak_seconds <= 0 and args.num_prompts <= 0:
        raise SystemExit("--num-prompts must be > 0")
    if args.load_mode == "open":
        if args.soak_seconds > 0:
            raise SystemExit("--soak-seconds is only for closed mode; use --duration with --load-mode open")
        if not args.request_rate.strip():
            raise SystemExit("--load-mode open requires --request-rate, e.g. --request-rate 2,4,8")
        try:
            parse_request_rates(args.request_rate)
        except argparse.ArgumentTypeError as exc:
            raise SystemExit(str(exc)) from exc
        if args.duration <= 0:
            raise SystemExit("--duration must be > 0 in open mode")
    if args.timeout <= 0:
        raise SystemExit("--timeout must be > 0")
    if args.max_retries < 0:
        raise SystemExit("--max-retries must be >= 0")
    if args.retry_backoff_ms < 0:
        raise SystemExit("--retry-backoff-ms must be >= 0")
    if args.retry_backoff_max_ms < args.retry_backoff_ms:
        raise SystemExit("--retry-backoff-max-ms must be >= --retry-backoff-ms")
    if args.max_tool_rounds < 1:
        raise SystemExit("--max-tool-rounds must be >= 1")
    if args.tool_delay_ms < 0:
        raise SystemExit("--tool-delay-ms must be >= 0")
    if args.tool_delay_jitter_ms < 0:
        raise SystemExit("--tool-delay-jitter-ms must be >= 0")
    if not 0.0 <= args.tool_fail_rate <= 1.0:
        raise SystemExit("--tool-fail-rate must be between 0 and 1")
    if args.max_tool_retries < 0:
        raise SystemExit("--max-tool-retries must be >= 0")
    if args.tool_retry_backoff_ms < 0:
        raise SystemExit("--tool-retry-backoff-ms must be >= 0")
    if args.tool_retry_backoff_max_ms < 0:
        raise SystemExit("--tool-retry-backoff-max-ms must be >= 0")
    if args.tool_retry_backoff_mode == "exponential" and args.tool_retry_backoff_max_ms < args.tool_retry_backoff_ms:
        raise SystemExit("--tool-retry-backoff-max-ms must be >= --tool-retry-backoff-ms in exponential mode")
    if args.tool_timeout_ms < 0:
        raise SystemExit("--tool-timeout-ms must be >= 0")
    if args.tool_deadline_ms < 0:
        raise SystemExit("--tool-deadline-ms must be >= 0")
    if args.slo_ttft_ms < 0 or args.slo_tpot_ms < 0 or args.slo_itl_p95_ms < 0:
        raise SystemExit("--slo-ttft-ms, --slo-tpot-ms and --slo-itl-p95-ms must be >= 0 (0 disables)")
    if args.slo_max_tool_failed_calls < -1 or args.slo_max_tool_retries < -1:
        raise SystemExit("--slo-max-tool-failed-calls and --slo-max-tool-retries must be >= -1 (-1 disables)")
    try:
        args.slo_tool_limits = parse_slo_tool_limits(args.slo_tool_limit)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    args.prompt_records = None
    args.prompt_meta = None
    if args.prompt_file:
        try:
            args.prompt_records, args.prompt_meta = load_prompt_file(args.prompt_file)
        except ValueError as exc:
            raise SystemExit(f"--prompt-file: {exc}") from exc
    return asyncio.run(run(args))


if __name__ == "__main__":
    raise SystemExit(main())
