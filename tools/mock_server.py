#!/usr/bin/env python3
"""Deterministic mock OpenAI-compatible streaming server for CPU-only dry runs.

This validates the benchmark plumbing (streaming, usage parsing, percentiles, report
generation). It does NOT measure real model or GPU performance.

Run:
  python tools/mock_server.py --port 18000
  # or: uvicorn tools.mock_server:app --host 127.0.0.1 --port 18000

Then:
  python bench.py --base-url http://127.0.0.1:18000 --model mock \
      --concurrency 1,4 --num-prompts 8 --input-tokens 128 --output-tokens 32 --tag mock

Env:
  MOCK_PREFILL_MS=50   simulated time-to-first-token per request
  MOCK_TOKEN_MS=4      simulated inter-token delay
  MOCK_FAIL_COUNT=0    return an HTTP error for the first N chat requests
  MOCK_FAIL_STATUS=429 status code used for injected transient failures
  MOCK_TRUNCATE_COUNT=0  omit final chunk and [DONE] for first N streaming requests
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse

app = FastAPI(title="llm-serving-bench mock server", version="2.4")

_METRICS: dict[str, int] = {
    "prompt_tokens": 0,
    "generation_tokens": 0,
    "success": 0,
    "cache_queries": 0,
}
_IN_FLIGHT = 0
_FAIL_REMAINING = max(0, int(os.getenv("MOCK_FAIL_COUNT", "0") or 0))
_FAIL_STATUS = int(os.getenv("MOCK_FAIL_STATUS", "429") or 429)
_TRUNCATE_REMAINING = max(0, int(os.getenv("MOCK_TRUNCATE_COUNT", "0") or 0))


def _prefill_s() -> float:
    return max(0.0, float(os.getenv("MOCK_PREFILL_MS", "50")) / 1000.0)


def _token_s() -> float:
    return max(0.0, float(os.getenv("MOCK_TOKEN_MS", "4")) / 1000.0)


@app.get("/health")
async def health() -> dict[str, Any]:
    return {"status": "ok", "mock": True, "prefill_ms": _prefill_s() * 1000, "token_ms": _token_s() * 1000}


@app.get("/v1/models")
async def models() -> dict[str, Any]:
    return {"object": "list", "data": [{"id": "mock", "object": "model", "owned_by": "mock"}]}


@app.get("/metrics")
async def metrics() -> PlainTextResponse:
    """Expose vLLM-style Prometheus metrics for server-telemetry smoke tests."""
    lines = [
        "# TYPE vllm:num_requests_running gauge",
        f'vllm:num_requests_running{{model_name="mock"}} {float(_IN_FLIGHT)}',
        "# TYPE vllm:num_requests_waiting gauge",
        'vllm:num_requests_waiting{model_name="mock"} 0.0',
        "# TYPE vllm:gpu_cache_usage_perc gauge",
        'vllm:gpu_cache_usage_perc{model_name="mock"} 0.25',
        "# TYPE vllm:prompt_tokens_total counter",
        f'vllm:prompt_tokens_total{{model_name="mock"}} {_METRICS["prompt_tokens"]}',
        "# TYPE vllm:generation_tokens_total counter",
        f'vllm:generation_tokens_total{{model_name="mock"}} {_METRICS["generation_tokens"]}',
        "# TYPE vllm:request_success_total counter",
        f'vllm:request_success_total{{finished_reason="length",model_name="mock"}} {_METRICS["success"]}',
        "# TYPE vllm:prefix_cache_queries_total counter",
        f'vllm:prefix_cache_queries_total{{model_name="mock"}} {_METRICS["cache_queries"]}',
        "# TYPE vllm:prefix_cache_hits_total counter",
        'vllm:prefix_cache_hits_total{model_name="mock"} 0',
    ]
    return PlainTextResponse("\n".join(lines) + "\n", media_type="text/plain; version=0.0.4; charset=utf-8")


def _split_args(args: str, n: int) -> list[str]:
    """Split a tool-call arguments string into ``n`` streamed fragments."""
    if n <= 0:
        return []
    if n >= len(args):
        return [ch for ch in args] + [""] * (n - len(args))
    cuts = [round(i * len(args) / n) for i in range(n + 1)]
    return [args[cuts[i]:cuts[i + 1]] for i in range(n)]


def _tool_name(tools: list[Any]) -> str:
    for tool in tools:
        fn = tool.get("function") if isinstance(tool, dict) else None
        if isinstance(fn, dict) and isinstance(fn.get("name"), str) and fn["name"]:
            return fn["name"]
    return "mock_tool"


@app.post("/v1/chat/completions")
async def chat(req: Request):
    global _FAIL_REMAINING, _TRUNCATE_REMAINING
    try:
        body: dict[str, Any] = await req.json()
    except Exception:
        return JSONResponse({"error": "invalid JSON body"}, status_code=400)

    if _FAIL_REMAINING > 0:
        _FAIL_REMAINING -= 1
        status = _FAIL_STATUS if 400 <= _FAIL_STATUS <= 599 else 500
        return JSONResponse(
            {"error": {"message": "mock injected transient failure", "type": "mock_error"}},
            status_code=status,
        )

    messages = body.get("messages") or []
    prompt_text = " ".join(str(m.get("content", "")) for m in messages if isinstance(m, dict))
    prompt_tokens = max(1, len(prompt_text.split()))
    n = max(1, int(body.get("max_tokens") or 32))
    model = str(body.get("model") or "mock")
    stream = bool(body.get("stream", False))
    truncate = False
    if stream and _TRUNCATE_REMAINING > 0:
        _TRUNCATE_REMAINING -= 1
        truncate = True
    created = int(time.time())
    tools = body.get("tools") if isinstance(body.get("tools"), list) else []
    # A request that already carries a role="tool" result is the follow-up round
    # of a tool loop: answer with normal text instead of requesting another tool.
    has_tool_result = any(isinstance(m, dict) and m.get("role") == "tool" for m in messages)
    use_tools = bool(tools) and body.get("tool_choice") != "none" and not has_tool_result
    fn_name = _tool_name(tools) if use_tools else ""
    args_parts = _split_args(json.dumps({"query": "mock", "limit": n}, separators=(",", ":")), n) if use_tools else []
    global _IN_FLIGHT
    _IN_FLIGHT += 1
    _METRICS["prompt_tokens"] += prompt_tokens
    _METRICS["cache_queries"] += prompt_tokens

    if not stream:
        await asyncio.sleep(_prefill_s() + n * _token_s())
        _METRICS["generation_tokens"] += n
        _METRICS["success"] += 1
        _IN_FLIGHT = max(0, _IN_FLIGHT - 1)
        if use_tools:
            message: dict[str, Any] = {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": "call_mock_0",
                    "type": "function",
                    "function": {"name": fn_name, "arguments": "".join(args_parts)},
                }],
            }
            finish = "tool_calls"
        else:
            message = {"role": "assistant", "content": "x" * n}
            finish = "length"
        return {
            "id": "mock-chatcmpl",
            "object": "chat.completion",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": n, "total_tokens": prompt_tokens + n},
        }

    async def gen():
        global _IN_FLIGHT
        try:
            await asyncio.sleep(_prefill_s())
            for i in range(n):
                if use_tools:
                    fn: dict[str, Any] = {"arguments": args_parts[i]}
                    tc: dict[str, Any] = {"index": 0, "type": "function", "function": fn}
                    if i == 0:
                        tc["id"] = "call_mock_0"
                        fn["name"] = fn_name
                    delta: dict[str, Any] = {"tool_calls": [tc]}
                else:
                    delta = {"content": "x"}
                chunk = {
                    "id": "mock-chatcmpl",
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                }
                yield f"data: {json.dumps(chunk)}\n\n"
                await asyncio.sleep(_token_s())
            if truncate:
                _METRICS["generation_tokens"] += n
                return
            last = {
                "id": "mock-chatcmpl",
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls" if use_tools else "length"}],
                "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": n, "total_tokens": prompt_tokens + n},
            }
            yield f"data: {json.dumps(last)}\n\n"
            yield "data: [DONE]\n\n"
            _METRICS["generation_tokens"] += n
            _METRICS["success"] += 1
        finally:
            _IN_FLIGHT = max(0, _IN_FLIGHT - 1)

    return StreamingResponse(gen(), media_type="text/event-stream")


def main() -> None:
    import uvicorn

    ap = argparse.ArgumentParser(description="Mock OpenAI-compatible server for llm-serving-bench")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18000)
    ap.add_argument("--log-level", default="warning")
    args = ap.parse_args()
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)


if __name__ == "__main__":
    main()
