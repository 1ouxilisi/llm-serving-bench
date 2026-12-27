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
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

app = FastAPI(title="llm-serving-bench mock server", version="2.0")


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


@app.post("/v1/chat/completions")
async def chat(req: Request):
    try:
        body: dict[str, Any] = await req.json()
    except Exception:
        return JSONResponse({"error": "invalid JSON body"}, status_code=400)

    messages = body.get("messages") or []
    prompt_text = " ".join(str(m.get("content", "")) for m in messages if isinstance(m, dict))
    prompt_tokens = max(1, len(prompt_text.split()))
    n = max(1, int(body.get("max_tokens") or 32))
    model = str(body.get("model") or "mock")
    stream = bool(body.get("stream", False))
    created = int(time.time())

    if not stream:
        await asyncio.sleep(_prefill_s() + n * _token_s())
        return {
            "id": "mock-chatcmpl",
            "object": "chat.completion",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "x" * n}, "finish_reason": "length"}],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": n, "total_tokens": prompt_tokens + n},
        }

    async def gen():
        await asyncio.sleep(_prefill_s())
        for _ in range(n):
            chunk = {
                "id": "mock-chatcmpl",
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": {"content": "x"}, "finish_reason": None}],
            }
            yield f"data: {json.dumps(chunk)}\n\n"
            await asyncio.sleep(_token_s())
        last = {
            "id": "mock-chatcmpl",
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": n, "total_tokens": prompt_tokens + n},
        }
        yield f"data: {json.dumps(last)}\n\n"
        yield "data: [DONE]\n\n"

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
