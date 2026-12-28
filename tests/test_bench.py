#!/usr/bin/env python3
"""Tests for llm-serving-bench v2.

Run: python3 -m pytest -q tests
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import analyze  # noqa: E402
import bench  # noqa: E402
import gate  # noqa: E402

# The shell scripts are POSIX bash. On Windows the Python tests still run, while
# these two bash-only checks are skipped (validate them manually via WSL/Git Bash).
HAS_POSIX_BASH = os.name != "nt" and bool(shutil.which("bash"))


def _fake_run(tag: str, levels: list[dict]) -> dict:
    return {
        "schema_version": "2.0",
        "tag": tag,
        "created_at": "2026-12-25T00:00:00+00:00",
        "model": "mock" if tag.startswith("mock_") else "Qwen/Qwen2.5-7B-Instruct",
        "prompt_mode": "shared",
        "input_tokens_approx": 128,
        "output_tokens": 32,
        "num_prompts": 8,
        "levels": levels,
    }


def _level(c: int, tps: float, ttft: float, n: int = 8, fail: int = 0,
           *, tpot: float = 1.0, slo_attainment: float | None = None) -> dict:
    d = {
        "concurrency": c, "n": n, "ok": n - fail, "fail": fail,
        "error_rate": round(fail / n, 4), "errors_sample": [],
        "wall_s": 1.0, "ttft_p50_ms": ttft, "ttft_p90_ms": ttft, "ttft_p95_ms": ttft,
        "ttft_p99_ms": ttft, "tpot_p50_ms": tpot, "tpot_p95_ms": tpot, "tpot_p99_ms": tpot,
        "latency_p50_ms": ttft + 100, "latency_p95_ms": ttft + 100, "latency_p99_ms": ttft + 100,
        "output_tps": tps, "rps": 1.0, "avg_output_tokens": 32.0, "requested_output_tokens": 32,
        "avg_prompt_tokens_server": 128.0,
    }
    if slo_attainment is not None:
        d["slo_attainment"] = slo_attainment
        d["slo_ok"] = round(slo_attainment * n)
        d["goodput_rps"] = round(slo_attainment * 1.0, 2)
        d["slo_ttft_ms"] = 500.0
        d["slo_tpot_ms"] = 5.0
    return d


def _open_level(rate: float, tps: float, ttft: float, n: int = 8, fail: int = 0,
                *, peak_in_flight: int = 3, tpot: float = 1.0,
                slo_attainment: float | None = None) -> dict:
    d = _level(None, tps, ttft, n, fail, tpot=tpot, slo_attainment=slo_attainment)  # type: ignore[arg-type]
    d.update({
        "load_mode": "open", "concurrency": None, "request_rate_rps": rate,
        "duration_s": 2.0, "arrival_process": "constant",
        "peak_in_flight": peak_in_flight, "avg_in_flight": round(peak_in_flight / 2.0, 2),
    })
    return d


def _fake_open_run(tag: str, levels: list[dict]) -> dict:
    d = _fake_run(tag, levels)
    d.update({
        "schema_version": "2.8", "load_mode": "open", "num_prompts": None,
        "request_rates": [float(lv["request_rate_rps"]) for lv in levels],
        "duration_s": 2.0, "arrival_process": "constant",
    })
    return d


def test_make_prompt_modes():
    a = bench.make_prompt(130, seed=7, request_index=0, mode="shared")
    b = bench.make_prompt(130, seed=7, request_index=1, mode="shared")
    c = bench.make_prompt(130, seed=7, request_index=1, mode="varied")
    d = bench.make_prompt(130, seed=7, request_index=2, mode="varied")
    assert a == b
    assert c != d
    assert len(a.split()) == 100


def test_make_prompt_instruct_style():
    a = bench.make_prompt(256, seed=7, request_index=0, mode="shared", style="instruct")
    b = bench.make_prompt(256, seed=7, request_index=1, mode="shared", style="instruct")
    c = bench.make_prompt(256, seed=7, request_index=1, mode="varied", style="instruct")
    assert a == b
    assert c != a
    assert "Question:" in a and "Context:" in a and "about 60 English words" in a
    assert 170 <= len(a.split()) <= 215


def test_percentile():
    xs = [10.0, 20.0, 30.0, 40.0, 50.0]
    assert bench.percentile([], 95) == 0.0
    assert bench.percentile(xs, 50) == 30.0
    assert bench.percentile(xs, 95) == 50.0
    assert bench.percentile(xs, 100) == 50.0


def test_parse_tag():
    assert analyze.parse_tag("tp2_cache_off") == {"mock": False, "tp": 2, "cache": "off"}
    assert analyze.parse_tag("mock_tp1_cache_on") == {"mock": True, "tp": 1, "cache": "on"}
    assert analyze.parse_tag("custom_run") is None


def test_parse_request_rates():
    assert bench.parse_request_rates("2, 4.5,8") == [2.0, 4.5, 8.0]
    for bad in ("", "0", "-1", "abc", "nan", "inf"):
        with pytest.raises(argparse.ArgumentTypeError):
            bench.parse_request_rates(bad)


def test_load_prompt_file_and_request_selection(tmp_path):
    path = tmp_path / "workload.jsonl"
    records = [
        {"id": "p1", "prompt": "hello world"},
        {"messages": [{"role": "system", "content": "be brief"}, {"role": "user", "content": "question"}], "max_tokens": 7},
    ]
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    loaded, meta = bench.load_prompt_file(path)
    assert len(loaded) == 2
    assert meta["records"] == 2 and meta["multi_turn_records"] == 1
    assert meta["max_tokens_overrides"] == 1 and len(meta["sha256"]) == 64
    assert loaded[0]["messages"] == [{"role": "user", "content": "hello world"}]
    assert loaded[1]["messages"][0]["role"] == "system"

    ns = argparse.Namespace(prompt_records=loaded, output_tokens=32)
    spec0 = bench.request_for_index(ns, 0)
    assert spec0["prompt"] is None and spec0["messages"] == loaded[0]["messages"] and spec0["max_tokens"] == 32
    assert spec0["tools"] is None and spec0["tool_choice"] is None
    spec1 = bench.request_for_index(ns, 1)
    assert spec1["messages"][0]["content"] == "be brief" and spec1["max_tokens"] == 7
    spec2 = bench.request_for_index(ns, 2)
    assert spec2["messages"] == loaded[0]["messages"]  # cycles through records

    for bad_line in ("not json", '{"prompt": ""}', '{"messages": []}', '{"messages": [{"role": "user"}]}',
                     '{"prompt": "ok", "max_tokens": 0}'):
        bad = tmp_path / "bad.jsonl"
        bad.write_text(bad_line + "\n", encoding="utf-8")
        with pytest.raises(ValueError):
            bench.load_prompt_file(bad)
    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n\n", encoding="utf-8")
    with pytest.raises(ValueError):
        bench.load_prompt_file(empty)
    with pytest.raises(ValueError):
        bench.load_prompt_file(tmp_path / "missing.jsonl")


def test_load_prompt_file_tool_records_and_validation(tmp_path):
    tool = {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}
    path = tmp_path / "tools.jsonl"
    records = [
        {"id": "t1", "prompt": "weather in Kunming?", "tools": [tool], "tool_choice": "auto"},
        {"id": "t2", "prompt": "plain"},
        {"messages": [{"role": "user", "content": "look it up"}], "tools": [tool, tool],
         "tool_choice": {"type": "function", "function": {"name": "get_weather"}}, "max_tokens": 12},
    ]
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    loaded, meta = bench.load_prompt_file(path)
    assert meta["records"] == 3 and meta["tool_records"] == 2
    assert meta["multi_turn_records"] == 0 and meta["max_tokens_overrides"] == 1
    assert loaded[0]["tools"] == [tool] and loaded[0]["tool_choice"] == "auto"
    assert "tools" not in loaded[1] and "tool_choice" not in loaded[1]
    assert loaded[2]["tool_choice"]["function"]["name"] == "get_weather"

    ns = argparse.Namespace(prompt_records=loaded, output_tokens=32)
    spec0 = bench.request_for_index(ns, 0)
    assert spec0["tools"] == [tool] and spec0["tool_choice"] == "auto" and spec0["max_tokens"] == 32
    spec1 = bench.request_for_index(ns, 1)
    assert spec1["tools"] is None and spec1["tool_choice"] is None
    spec3 = bench.request_for_index(ns, 3)  # cycles back to record 0
    assert spec3["tools"] == [tool]
    synthetic = bench.request_for_index(argparse.Namespace(
        output_tokens=16, input_tokens=64, seed=1234, prompt_mode="shared", prompt_style="words",
    ), 0)
    assert synthetic["tools"] is None and synthetic["tool_choice"] is None and synthetic["max_tokens"] == 16
    assert isinstance(synthetic["prompt"], str) and synthetic["messages"] is None

    for bad_line in (
        '{"prompt": "x", "tools": []}',
        '{"prompt": "x", "tools": "get_weather"}',
        '{"prompt": "x", "tools": ["get_weather"]}',
        '{"prompt": "x", "tool_choice": "auto"}',
        '{"prompt": "x", "tools": [{"type": "function"}], "tool_choice": ""}',
        '{"prompt": "x", "tools": [{"type": "function"}], "tool_choice": ["auto"]}',
    ):
        bad = tmp_path / "bad_tools.jsonl"
        bad.write_text(bad_line + "\n", encoding="utf-8")
        with pytest.raises(ValueError):
            bench.load_prompt_file(bad)


def test_delta_token_signal_text_tool_calls_and_empty():
    # plain text delta
    assert bench._delta_token_signal({"content": "hi"}) == (True, 1, [])
    # role-only / finish-only delta carries no token
    assert bench._delta_token_signal({"role": "assistant"}) == (False, 0, [])
    assert bench._delta_token_signal({}) == (False, 0, [])
    # first tool-call chunk: id + function name, empty arguments
    first = {"tool_calls": [{"index": 0, "id": "call_1", "type": "function",
                              "function": {"name": "get_weather", "arguments": ""}}]}
    assert bench._delta_token_signal(first) == (True, 1, [0])
    # arguments-only fragment
    frag = {"tool_calls": [{"index": 0, "function": {"arguments": "{\"city\":"}}]}
    assert bench._delta_token_signal(frag) == (True, 1, [0])
    # empty arguments fragment does not count as a token
    empty = {"tool_calls": [{"index": 0, "function": {"arguments": ""}}]}
    assert bench._delta_token_signal(empty) == (False, 0, [0])
    # two parallel tool calls in one delta
    two = {"tool_calls": [
        {"index": 0, "function": {"name": "a", "arguments": ""}},
        {"index": 1, "function": {"name": "b", "arguments": "{}"}},
    ]}
    assert bench._delta_token_signal(two) == (True, 2, [0, 1])
    # missing index defaults to 0
    assert bench._delta_token_signal({"tool_calls": [{"function": {"name": "a"}}]}) == (True, 1, [0])


def test_summarize_level_tool_call_metrics():
    results = [
        {"ok": True, "ttft_ms": 100.0, "tpot_ms": 2.0, "latency_ms": 300.0, "tokens": 20, "prompt_tokens": 64,
         "tool_calls": 1, "finish_reason": "tool_calls"},
        {"ok": True, "ttft_ms": 120.0, "tpot_ms": 2.0, "latency_ms": 320.0, "tokens": 20, "prompt_tokens": 64,
         "tool_calls": 2, "finish_reason": "tool_calls"},
        {"ok": True, "ttft_ms": 80.0, "tpot_ms": 1.0, "latency_ms": 200.0, "tokens": 10, "prompt_tokens": 64,
         "tool_calls": 0, "finish_reason": "stop"},
        {"ok": False, "err": "boom", "latency_ms": 50.0},
    ]
    s = bench.summarize_level(2, results, 2.0, 32)
    assert s["tool_call_requests"] == 2 and s["tool_call_rate"] == 0.5
    assert s["avg_tool_calls"] == 1.0  # (1 + 2 + 0) / 3 ok requests
    plain = bench.summarize_level(1, [{"ok": True, "ttft_ms": 1.0, "tpot_ms": 1.0, "latency_ms": 2.0, "tokens": 1}], 1.0, 8)
    assert plain["tool_call_requests"] == 0 and plain["tool_call_rate"] == 0.0 and plain["avg_tool_calls"] == 0.0


def test_report_tool_call_column_and_dataset_meta():
    run = _fake_run("tool_tp1_cache_on", [_level(1, 100.0, 200.0)])
    run.update({
        "schema_version": "2.8", "prompt_mode": "dataset",
        "prompt_file": {"type": "jsonl", "name": "tools.jsonl", "sha256": "0" * 64,
                        "records": 2, "multi_turn_records": 1, "max_tokens_overrides": 1,
                        "tool_records": 2},
    })
    run["levels"][0].update({"tool_call_requests": 8, "tool_call_rate": 1.0, "avg_tool_calls": 1.0})
    report, summary = analyze.build_report([run])
    assert "dataset(2 rec, 1 multi-turn, 2 with tools)" in report
    assert "tool calls @peak" in report
    assert "| tool_tp1_cache_on |" in report and " 100.0% |" in report
    assert summary["runs"][0]["prompt_file"]["tool_records"] == 2
    assert summary["runs"][0]["peak"]["tool_call_rate"] == 1.0

    # Runs without tool-call activity keep the legacy summary table (no extra column).
    plain = _fake_run("plain_tp1_cache_on", [_level(1, 100.0, 200.0)])
    plain_report, _ = analyze.build_report([plain])
    assert "tool calls @peak" not in plain_report


def test_report_dataset_replay_metadata():
    run = _fake_run("replay_tp1_cache_on", [_level(1, 100.0, 200.0)])
    run.update({
        "schema_version": "2.8", "prompt_mode": "dataset",
        "prompt_file": {"type": "jsonl", "name": "w.jsonl", "sha256": "0" * 64,
                        "records": 4, "multi_turn_records": 2, "max_tokens_overrides": 2},
    })
    report, summary = analyze.build_report([run])
    assert "dataset(4 rec, 2 multi-turn)" in report
    assert summary["runs"][0]["prompt_file"]["records"] == 4
    assert summary["runs"][0]["prompt_mode"] == "dataset"


def test_summarize_timeseries_buckets_and_drift():
    results = [
        {"ok": True, "ttft_ms": 100.0, "tpot_ms": 10.0, "latency_ms": 300.0, "tokens": 50, "finished_s": 0.9},
        {"ok": True, "ttft_ms": 100.0, "tpot_ms": 10.0, "latency_ms": 300.0, "tokens": 50, "finished_s": 1.5},
        {"ok": False, "err": "HTTP 500", "latency_ms": 50.0, "finished_s": 1.8},
        {"ok": True, "ttft_ms": 120.0, "tpot_ms": 10.0, "latency_ms": 300.0, "tokens": 60, "finished_s": 2.4},
        {"ok": True, "ttft_ms": 100.0, "tpot_ms": 10.0, "latency_ms": 300.0, "tokens": 70, "finished_s": 3.2},
    ]
    series, stability = bench.summarize_timeseries(
        results, 1.0, 4.0, slo_ttft_ms=150.0, slo_tpot_ms=20.0
    )
    assert len(series) == 4
    assert [b["n"] for b in series] == [1, 2, 1, 1]
    assert series[0]["output_tps"] == 50.0
    assert series[1]["error_rate"] == 0.5 and series[1]["slo_attainment"] == 0.5
    assert series[2]["ttft_p95_ms"] == 120.0
    assert series[3]["slo_attainment"] == 1.0
    assert stability["mean_output_tps"] == 57.5
    assert stability["output_tps_drift_pct"] == 30.0
    assert stability["ttft_p95_drift_pct"] == 10.0
    assert stability["output_tps_cv_pct"] is not None and stability["output_tps_cv_pct"] > 0
    assert stability["error_buckets"] == 1
    assert stability["max_error_rate"] == 0.5
    assert stability["slo_attainment_min"] == 0.5
    assert stability["non_empty_buckets"] == 4 and stability["total_buckets"] == 4

    # Empty buckets are preserved and excluded from stability stats.
    series2, stability2 = bench.summarize_timeseries(
        [{"ok": True, "ttft_ms": 10.0, "tpot_ms": 1.0, "latency_ms": 20.0, "tokens": 8, "finished_s": 0.5}],
        1.0, 3.0,
    )
    assert [b["n"] for b in series2] == [1, 0, 0]
    assert series2[1]["ttft_p95_ms"] is None
    assert stability2["non_empty_buckets"] == 1 and stability2["total_buckets"] == 3
    assert stability2["output_tps_drift_pct"] is None

    series3, stability3 = bench.summarize_timeseries(
        [{"ok": True, "ttft_ms": 10.0, "tpot_ms": 1.0, "latency_ms": 20.0, "tokens": 10, "finished_s": 2.2}],
        1.0, 2.5,
    )
    assert [b["n"] for b in series3] == [0, 0, 1]
    assert series3[2]["partial"] is True and series3[2]["duration_s"] == 0.5
    assert series3[2]["output_tps"] == 20.0
    assert stability3["partial_buckets"] == 1 and stability3["stability_buckets"] == 1
    with pytest.raises(ValueError):
        bench.summarize_timeseries([], 0.0, 1.0)


def test_report_timeseries_section_and_summary():
    run = _fake_run("soak_tp1_cache_on", [_level(1, 100.0, 200.0)])
    lv = run["levels"][0]
    lv.update({
        "soak": True, "duration_s": 2.0,
        "series": [
            {"bucket": 0, "start_s": 0.0, "end_s": 1.0, "n": 4, "ok": 4, "fail": 0,
             "error_rate": 0.0, "output_tps": 100.0, "rps": 1.0, "ttft_p50_ms": 100.0,
             "ttft_p95_ms": 200.0, "ttft_p99_ms": 200.0, "tpot_p95_ms": 2.0,
             "latency_p95_ms": 400.0, "slo_ok": 4, "slo_attainment": 1.0},
            {"bucket": 1, "start_s": 1.0, "end_s": 2.0, "n": 4, "ok": 3, "fail": 1,
             "error_rate": 0.25, "output_tps": 80.0, "rps": 0.75, "ttft_p50_ms": 110.0,
             "ttft_p95_ms": 220.0, "ttft_p99_ms": 220.0, "tpot_p95_ms": 2.5,
             "latency_p95_ms": 450.0, "slo_ok": 3, "slo_attainment": 0.75},
        ],
        "stability": {
            "bucket_seconds": 1.0, "total_buckets": 2, "non_empty_buckets": 2,
            "mean_output_tps": 90.0, "output_tps_cv_pct": 11.1,
            "output_tps_drift_pct": -20.0, "ttft_p95_drift_pct": 10.0,
            "error_buckets": 1, "max_error_rate": 0.25, "slo_attainment_min": 0.75,
        },
    })
    run.update({"schema_version": "2.8", "soak_seconds": 2.0, "bucket_seconds": 1.0})
    report, summary = analyze.build_report([run])
    assert "## 6. Time-series stability (soak)" in report
    assert "### Time series: soak_tp1_cache_on c=1" in report
    assert "25.0%" in report and "-20.0%" in report
    run_summary = summary["runs"][0]
    assert run_summary["soak_seconds"] == 2.0
    assert run_summary["bucket_seconds"] == 1.0
    assert run_summary["time_series"][0]["stability"]["bucket_seconds"] == 1.0
    assert len(run_summary["time_series"][0]["series"]) == 2


def test_parse_and_summarize_server_metrics():
    text = """
# HELP vllm:num_requests_running Number of running requests
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{model_name="m"} 1.0
vllm:num_requests_waiting{model_name="m"} 2.0
vllm:gpu_cache_usage_perc{model_name="m"} 0.2
vllm:prompt_tokens_total{model_name="m"} 100
vllm:prompt_tokens_total{model_name="m",extra="x"} 0
vllm:generation_tokens_total{model_name="m"} 0
vllm:request_success_total{finished_reason="stop",model_name="m"} 0
vllm:prefix_cache_queries_total{model_name="m"} 50
vllm:prefix_cache_hits_total{model_name="m"} 10
vllm:num_preemptions_total{model_name="m"} 0
vllm:time_to_first_token_seconds_bucket{le="0.1",model_name="m"} 7
unrelated_metric_total 999
"""
    parsed = bench.parse_prometheus_metrics(text)
    assert parsed["vllm:num_requests_running"] == 1.0
    assert parsed["vllm:prompt_tokens_total"] == 100.0
    assert "vllm:time_to_first_token_seconds_bucket" not in parsed
    assert "unrelated_metric_total" not in parsed

    first = {"t_s": 0.0, "values": parsed}
    second = {"t_s": 2.0, "values": {
        "vllm:num_requests_running": 0.0,
        "vllm:num_requests_waiting": 0.0,
        "vllm:gpu_cache_usage_perc": 0.5,
        "vllm:prompt_tokens_total": 200.0,
        "vllm:generation_tokens_total": 100.0,
        "vllm:request_success_total": 4.0,
        "vllm:prefix_cache_queries_total": 100.0,
        "vllm:prefix_cache_hits_total": 60.0,
        "vllm:num_preemptions_total": 3.0,
    }}
    sm = bench.summarize_server_metrics([second, first])
    assert sm["enabled"] is True and sm["samples"] == 2 and sm["elapsed_s"] == 2.0
    assert sm["counters"]["prompt_tokens"] == 100.0
    assert sm["counters"]["generation_tokens"] == 100.0
    assert sm["counters"]["request_success"] == 4.0
    assert sm["counters"]["prefix_cache_queries"] == 50.0
    assert sm["counters"]["prefix_cache_hits"] == 50.0
    assert sm["counters"]["preemptions"] == 3.0
    assert sm["rates"]["prompt_tokens_per_s"] == 50.0
    assert sm["rates"]["generation_tokens_per_s"] == 50.0
    assert sm["rates"]["request_success_per_s"] == 2.0
    assert sm["prefix_cache_hit_rate"] == 1.0
    assert sm["gauges"]["kv_cache_usage_perc"]["max"] == 0.5
    assert sm["gauges"]["kv_cache_usage_perc"]["mean"] == 0.35
    assert sm["gauges"]["num_requests_running"]["max"] == 1.0
    assert sm["warnings"] == []

    reset = bench.summarize_server_metrics([
        {"t_s": 0.0, "values": {"vllm:prompt_tokens_total": 100.0}},
        {"t_s": 1.0, "values": {"vllm:prompt_tokens_total": 5.0}},
    ])
    assert reset["counters"]["prompt_tokens"] is None
    assert any("counter reset" in w for w in reset["warnings"])

    empty = bench.summarize_server_metrics([])
    assert empty["samples"] == 0 and empty["gauges"] == {}


def test_report_server_metrics_section_and_summary():
    run = _fake_run("soak_tp1_cache_on", [_level(1, 100.0, 200.0)])
    run.update({"schema_version": "2.8", "soak_seconds": 2.0, "bucket_seconds": 1.0,
                "metrics_url": "http://127.0.0.1:8000/metrics", "metrics_interval": 0.5})
    run["levels"][0]["server_metrics"] = {
        "enabled": True,
        "samples": 5,
        "elapsed_s": 2.0,
        "counters": {"prompt_tokens": 100.0, "generation_tokens": 200.0,
                     "request_success": 4.0, "prefix_cache_queries": 50.0,
                     "prefix_cache_hits": 25.0, "preemptions": 0.0},
        "rates": {"prompt_tokens_per_s": 50.0, "generation_tokens_per_s": 100.0,
                  "request_success_per_s": 2.0},
        "prefix_cache_hit_rate": 0.5,
        "gauges": {
            "num_requests_running": {"metric": "vllm:num_requests_running", "samples": 5,
                                     "min": 0.0, "mean": 1.0, "max": 2.0, "last": 0.0},
            "num_requests_waiting": {"metric": "vllm:num_requests_waiting", "samples": 5,
                                     "min": 0.0, "mean": 0.0, "max": 0.0, "last": 0.0},
            "kv_cache_usage_perc": {"metric": "vllm:gpu_cache_usage_perc", "samples": 5,
                                    "min": 0.2, "mean": 0.3, "max": 0.4, "last": 0.2},
        },
        "warnings": ["sample warning"],
    }
    report, summary = analyze.build_report([run])
    assert "## 7. Server metrics (vLLM Prometheus)" in report
    assert "| soak_tp1_cache_on | c=1 | 5 | 50.0 | 100.0 | 2.00 | 50.0% | 40.0% | 2.0 | 0.0 | 0 |" in report
    assert "sample warning" in report
    rs = summary["runs"][0]
    assert rs["metrics_url"] == "http://127.0.0.1:8000/metrics"
    assert rs["server_metrics"][0]["level"] == "c=1"
    assert rs["server_metrics"][0]["prefix_cache_hit_rate"] == 0.5


def test_bucketize_server_metrics_aligns_snapshots_to_buckets():
    def _snap(t, prompt, gen, success, queries, hits, preempt, running, kv):
        return {"t_s": t, "values": {
            "vllm:prompt_tokens_total": prompt, "vllm:generation_tokens_total": gen,
            "vllm:request_success_total": success,
            "vllm:prefix_cache_queries_total": queries,
            "vllm:prefix_cache_hits_total": hits,
            "vllm:num_preemptions_total": preempt,
            "vllm:num_requests_running": running, "vllm:gpu_cache_usage_perc": kv,
        }}

    snaps = [
        _snap(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.2),
        _snap(0.25, 25.0, 20.0, 1.0, 10.0, 5.0, 0.0, 2.0, 0.4),
        _snap(0.5, 50.0, 40.0, 2.0, 20.0, 10.0, 0.0, 1.0, 0.3),
        _snap(0.75, 75.0, 60.0, 3.0, 30.0, 15.0, 0.0, 3.0, 0.3),
        _snap(1.0, 100.0, 80.0, 4.0, 40.0, 20.0, 2.0, 0.0, 0.1),
        _snap(1.2, 120.0, 96.0, 4.8, 48.0, 24.0, 2.0, 0.0, 0.1),
    ]
    ss = bench.bucketize_server_metrics(snaps, 0.5, 1.2)
    assert ss["bucket_seconds"] == 0.5 and ss["samples_total"] == 6
    assert len(ss["buckets"]) == 3
    b0, b1, b2 = ss["buckets"]
    # Bucket 0 has no previous bucket, so its baseline is the first in-bucket
    # snapshot (t=0.0) and the delta ends at the last one (t=0.25); rates are
    # normalized by that 0.25 s snapshot span (100 tok/s linear counter).
    assert b0["samples"] == 2 and b0["duration_s"] == 0.5 and b0["partial"] is False
    assert b0["counters"]["prompt_tokens"] == 25.0
    assert b0["rates"]["prompt_tokens_per_s"] == 100.0
    assert b0["rates"]["generation_tokens_per_s"] == 80.0
    assert b0["rates"]["request_success_per_s"] == 4.0
    assert b0["prefix_cache_hit_rate"] == 0.5
    assert b0["gauges"]["kv_cache_usage_perc"]["max"] == 0.4
    assert b0["gauges"]["kv_cache_usage_perc"]["mean"] == 0.3
    assert b0["gauges"]["num_requests_running"]["max"] == 2.0
    # Bucket 1 uses the last snapshot of bucket 0 (t=0.25) as baseline.
    assert b1["samples"] == 2
    assert b1["counters"]["prompt_tokens"] == 50.0
    assert b1["rates"]["prompt_tokens_per_s"] == 100.0
    assert b1["rates"]["generation_tokens_per_s"] == 80.0
    assert b1["rates"]["request_success_per_s"] == 4.0
    assert b1["prefix_cache_hit_rate"] == 0.5
    assert b1["gauges"]["num_requests_running"]["max"] == 3.0
    # Trailing partial bucket: width 0.2 s and the final sample at wall_s is
    # clamped into it.
    assert b2["partial"] is True and b2["duration_s"] == pytest.approx(0.2)
    assert b2["samples"] == 2
    assert b2["counters"]["prompt_tokens"] == 45.0
    assert b2["rates"]["prompt_tokens_per_s"] == 100.0
    assert b2["rates"]["generation_tokens_per_s"] == 80.0
    assert b2["counters"]["preemptions"] == 2.0
    assert b2["gauges"]["num_requests_running"]["max"] == 0.0

    # An empty bucket breaks the baseline chain: the next non-empty bucket
    # compares its own first and last samples instead of spanning the gap.
    gap = bench.bucketize_server_metrics([
        {"t_s": 0.1, "values": {"vllm:prompt_tokens_total": 10.0}},
        {"t_s": 2.2, "values": {"vllm:prompt_tokens_total": 12.0}},
        {"t_s": 2.8, "values": {"vllm:prompt_tokens_total": 32.0}},
    ], 1.0, 3.0)
    assert [b["samples"] for b in gap["buckets"]] == [1, 0, 2]
    assert gap["buckets"][0]["counters"]["prompt_tokens"] is None
    assert gap["buckets"][1]["counters"]["prompt_tokens"] is None
    assert gap["buckets"][2]["counters"]["prompt_tokens"] == 20.0
    assert gap["buckets"][2]["rates"]["prompt_tokens_per_s"] == pytest.approx(33.333, abs=1e-3)

    with pytest.raises(ValueError):
        bench.bucketize_server_metrics([], 0.0, 1.0)


def test_report_server_series_section_and_summary():
    run = _fake_run("soak_tp1_cache_on", [_level(1, 100.0, 200.0)])
    run.update({"schema_version": "2.8", "soak_seconds": 2.0, "bucket_seconds": 1.0,
                "metrics_url": "http://127.0.0.1:8000/metrics", "metrics_interval": 0.5})
    run["levels"][0]["server_series"] = {
        "bucket_seconds": 1.0,
        "samples_total": 2,
        "buckets": [
            {
                "bucket": 0, "start_s": 0.0, "end_s": 1.0, "duration_s": 1.0,
                "partial": False, "samples": 1,
                "counters": {"prompt_tokens": 40.0, "generation_tokens": 80.0,
                             "request_success": 2.0, "prefix_cache_queries": 20.0,
                             "prefix_cache_hits": 10.0, "preemptions": 0.0},
                "rates": {"prompt_tokens_per_s": 40.0, "generation_tokens_per_s": 80.0,
                          "request_success_per_s": 2.0},
                "prefix_cache_hit_rate": 0.5,
                "gauges": {
                    "num_requests_running": {"max": 2.0},
                    "num_requests_waiting": {"max": 0.0},
                    "kv_cache_usage_perc": {"max": 0.4},
                },
            },
            {
                "bucket": 1, "start_s": 1.0, "end_s": 1.2, "duration_s": 0.2,
                "partial": True, "samples": 1,
                "counters": {"preemptions": 1.0},
                "rates": {"request_success_per_s": 0.0},
                "prefix_cache_hit_rate": None,
                "gauges": {},
            },
        ],
    }
    report, summary = analyze.build_report([run])
    assert "## 8. Server metrics time series (vLLM Prometheus)" in report
    assert "### Server time series: soak_tp1_cache_on c=1" in report
    assert "| soak_tp1_cache_on | c=1 | 1.0 | 2 | 2 |" in report
    assert "| 0 | 0.0 | 1 | 40.0 | 80.0 | 2.00 | 50.0% | 0 | 40.0% | 2.0 | 0.0 |" in report
    assert "| 1 | 1.0 | 1 | n/a | n/a | 0.00 | n/a | 1 | n/a | n/a | n/a |" in report
    rs = summary["runs"][0]
    assert rs["server_time_series"][0]["level"] == "c=1"
    assert rs["server_time_series"][0]["bucket_seconds"] == 1.0
    assert len(rs["server_time_series"][0]["buckets"]) == 2


def test_gate_server_side_checks():
    def _with_sm(rate, kv, pre):
        run = _fake_run("soak_tp1_cache_on", [_level(1, 100.0, 200.0)])
        run["levels"][0]["server_metrics"] = {
            "enabled": True, "samples": 2,
            "counters": {"preemptions": pre},
            "prefix_cache_hit_rate": rate,
            "gauges": {"kv_cache_usage_perc": {"max": kv}},
        }
        return run

    base = _with_sm(0.6, 0.4, 0.0)
    cand = _with_sm(0.5, 0.3, 1.0)
    ok = gate.evaluate_gate(
        base, cand, min_prefix_cache_hit_rate=0.5, max_kv_cache_usage=0.35, max_preemptions=2.0,
    )
    assert ok["passed"] is True
    metrics = {ch["metric"] for ch in ok["levels"][0]["checks"]}
    assert {"server_prefix_cache_hit_rate", "server_kv_cache_usage_max", "server_preemptions"} <= metrics
    assert ok["schema_version"] == "1.10"
    md = gate.render_markdown(ok)
    assert "server prefix cache hit rate" in md and "50.0%" in md

    bad = _with_sm(0.2, 0.8, 5.0)
    res = gate.evaluate_gate(
        base, bad, min_prefix_cache_hit_rate=0.5, max_kv_cache_usage=0.35, max_preemptions=2.0,
    )
    assert res["passed"] is False
    failed = {f["metric"] for f in res["failures"]}
    assert {"server_prefix_cache_hit_rate", "server_kv_cache_usage_max", "server_preemptions"} <= failed

    # Defaults (no server thresholds) leave the old behaviour untouched.
    no_sm = _fake_run("soak_tp1_cache_on", [_level(1, 100.0, 200.0)])
    assert gate.evaluate_gate(base, no_sm)["passed"] is True

    # Setting a server threshold on a candidate without server_metrics fails loudly.
    missing = gate.evaluate_gate(base, no_sm, max_kv_cache_usage=0.5)
    assert missing["passed"] is False
    assert any(f["metric"] == "server_metrics" for f in missing["failures"])


def test_gate_retry_and_truncated_rate_checks(tmp_path):
    base = _fake_run("tp1_cache_on", [_level(1, 100.0, 200.0)])
    base["levels"][0].update({"retry_rate": 0.0, "truncated_rate": 0.0})
    cand = _fake_run("tp1_cache_on", [_level(1, 100.0, 200.0)])
    cand["levels"][0].update({"retry_rate": 0.25, "truncated_rate": 0.05})
    ok = gate.evaluate_gate(base, cand, max_retry_rate=0.5, max_truncated_rate=0.1)
    assert ok["passed"] is True
    assert ok["schema_version"] == "1.10"
    assert ok["thresholds"]["max_retry_rate"] == 0.5
    assert ok["thresholds"]["max_truncated_rate"] == 0.1
    metrics = {ch["metric"] for ch in ok["levels"][0]["checks"]}
    assert {"retry_rate", "truncated_rate"} <= metrics
    md = gate.render_markdown(ok)
    assert "candidate retry rate <= 50.00%" in md
    assert "candidate truncated rate <= 10.00%" in md
    assert "| c=1 | retry rate | 0.00% | 25.00% | +25.00pp | 50.00% max | PASS |" in md
    assert "| c=1 | truncated rate | 0.00% | 5.00% | +5.00pp | 10.00% max | PASS |" in md

    bad = _fake_run("tp1_cache_on", [_level(1, 100.0, 200.0)])
    bad["levels"][0].update({"retry_rate": 0.75, "truncated_rate": 0.25})
    res = gate.evaluate_gate(base, bad, max_retry_rate=0.5, max_truncated_rate=0.1)
    assert res["passed"] is False
    failed = {f["metric"] for f in res["failures"]}
    assert {"retry_rate", "truncated_rate"} <= failed
    md_bad = gate.render_markdown(res)
    assert "retry rate: 75.00% > allowed 50.00%" in md_bad
    assert "truncated rate: 25.00% > allowed 10.00%" in md_bad

    legacy = _fake_run("tp1_cache_on", [_level(1, 100.0, 200.0)])
    missing = gate.evaluate_gate(base, legacy, max_retry_rate=0.1, max_truncated_rate=0.1)
    assert missing["passed"] is False
    failed = {f["metric"] for f in missing["failures"]}
    assert {"retry_rate", "truncated_rate"} <= failed
    assert any("candidate retry_rate is missing" in f["detail"] for f in missing["failures"])
    assert any("candidate truncated_rate is missing" in f["detail"] for f in missing["failures"])

    base_path = tmp_path / "base.json"
    cand_path = tmp_path / "cand.json"
    base_path.write_text(json.dumps(base), encoding="utf-8")
    cand_path.write_text(json.dumps(cand), encoding="utf-8")
    out_json = tmp_path / "gate.json"
    rc = gate.main([
        "--baseline", str(base_path), "--candidate", str(cand_path),
        "--max-retry-rate", "0.5", "--max-truncated-rate", "0.1",
        "--json-out", str(out_json),
    ])
    assert rc == 0
    saved = json.loads(out_json.read_text(encoding="utf-8"))
    assert saved["thresholds"]["max_retry_rate"] == 0.5
    assert saved["thresholds"]["max_truncated_rate"] == 0.1


def test_gate_itl_checks(tmp_path):
    def _with_itl(p95, mx):
        run = _fake_run("tp1_cache_on", [_level(1, 100.0, 200.0)])
        run["levels"][0].update({
            "itl_sample_count": 8, "itl_p95_ms": p95, "itl_max_ms": mx,
        })
        return run

    base = _with_itl(5.0, 8.0)
    cand = _with_itl(6.0, 9.0)
    ok = gate.evaluate_gate(base, cand, max_itl_p95_ms=10.0, max_itl_max_ms=12.0)
    assert ok["passed"] is True
    assert ok["schema_version"] == "1.10"
    assert ok["thresholds"]["max_itl_p95_ms"] == 10.0
    assert ok["thresholds"]["max_itl_max_ms"] == 12.0
    metrics = {ch["metric"] for ch in ok["levels"][0]["checks"]}
    assert {"itl_p95_ms", "itl_max_ms"} <= metrics
    md = gate.render_markdown(ok)
    assert "candidate ITL p95 <= 10.00 ms" in md
    assert "candidate ITL max <= 12.00 ms" in md
    assert "| c=1 | ITL p95 ms | 5.00 | 6.00 | +20.0% | <= 10.00 ms | PASS |" in md
    assert "| c=1 | ITL max ms | 8.00 | 9.00 | +12.5% | <= 12.00 ms | PASS |" in md

    bad = _with_itl(15.0, 20.0)
    res = gate.evaluate_gate(base, bad, max_itl_p95_ms=10.0, max_itl_max_ms=12.0)
    assert res["passed"] is False
    failed = {f["metric"] for f in res["failures"]}
    assert {"itl_p95_ms", "itl_max_ms"} <= failed
    md_bad = gate.render_markdown(res)
    assert "ITL p95 ms: 15.00 ms > allowed 10.00 ms" in md_bad
    assert "ITL max ms: 20.00 ms > allowed 12.00 ms" in md_bad

    legacy = _fake_run("tp1_cache_on", [_level(1, 100.0, 200.0)])
    missing = gate.evaluate_gate(base, legacy, max_itl_p95_ms=10.0, max_itl_max_ms=12.0)
    assert missing["passed"] is False
    failed = {f["metric"] for f in missing["failures"]}
    assert {"itl_p95_ms", "itl_max_ms"} <= failed
    assert any("candidate itl_p95_ms is missing or null" in f["detail"] for f in missing["failures"])
    assert any("candidate itl_max_ms is missing or null" in f["detail"] for f in missing["failures"])

    base_path = tmp_path / "base.json"
    cand_path = tmp_path / "cand.json"
    base_path.write_text(json.dumps(base), encoding="utf-8")
    cand_path.write_text(json.dumps(cand), encoding="utf-8")
    out_json = tmp_path / "gate.json"
    rc = gate.main([
        "--baseline", str(base_path), "--candidate", str(cand_path),
        "--max-itl-p95-ms", "10", "--max-itl-max-ms", "12",
        "--json-out", str(out_json),
    ])
    assert rc == 0
    saved = json.loads(out_json.read_text(encoding="utf-8"))
    assert saved["schema_version"] == "1.10"
    assert saved["thresholds"]["max_itl_p95_ms"] == 10.0
    assert saved["thresholds"]["max_itl_max_ms"] == 12.0


def test_gate_tool_fault_checks(tmp_path):
    def _with_tools(failure, retry, wait, attempts=16):
        run = _fake_run("tool_fail", [_level(1, 100.0, 200.0)])
        run["levels"][0].update({
            "tool_attempts": attempts,
            "tool_retries": int(round(attempts * retry)),
            "tool_failed_calls": 0,
            "tool_failed_attempts": int(round(attempts * failure)),
            "tool_failure_rate": failure,
            "tool_retry_rate": retry,
            "avg_tool_wait_ms": wait,
        })
        return run

    base = _with_tools(0.125, 0.0625, 100.0)
    cand = _with_tools(0.25, 0.125, 120.0)
    ok = gate.evaluate_gate(
        base, cand,
        max_tool_failure_rate=0.3, max_tool_retry_rate=0.2,
        max_tool_wait_increase_pct=25.0,
    )
    assert ok["passed"] is True
    assert ok["schema_version"] == "1.10"
    assert ok["thresholds"]["max_tool_failure_rate"] == 0.3
    assert ok["thresholds"]["max_tool_retry_rate"] == 0.2
    assert ok["thresholds"]["max_tool_wait_increase_pct"] == 25.0
    metrics = {ch["metric"] for ch in ok["levels"][0]["checks"]}
    assert {"tool_failure_rate", "tool_retry_rate", "avg_tool_wait_ms"} <= metrics
    md = gate.render_markdown(ok)
    assert "candidate tool failure rate <= 30.00%" in md
    assert "candidate tool retry rate <= 20.00%" in md
    assert "avg tool wait increase <= 25.0%" in md
    assert "| c=1 | tool failure rate | 12.50% | 25.00% | +12.50pp | 30.00% max | PASS |" in md
    assert "| c=1 | tool retry rate | 6.25% | 12.50% | +6.25pp | 20.00% max | PASS |" in md
    assert "| c=1 | avg tool wait ms | 100.00 | 120.00 | +20.0% | increase <= 25.0% | PASS |" in md

    bad = _with_tools(0.6, 0.5, 200.0)
    res = gate.evaluate_gate(
        base, bad,
        max_tool_failure_rate=0.3, max_tool_retry_rate=0.2,
        max_tool_wait_increase_pct=25.0,
    )
    assert res["passed"] is False
    failed = {f["metric"] for f in res["failures"]}
    assert {"tool_failure_rate", "tool_retry_rate", "avg_tool_wait_ms"} <= failed
    md_bad = gate.render_markdown(res)
    assert "tool failure rate: 60.00% > allowed 30.00%" in md_bad
    assert "tool retry rate: 50.00% > allowed 20.00%" in md_bad
    assert "avg tool wait ms: increase 100.0% > allowed 25.0%" in md_bad

    legacy = _fake_run("tool_fail", [_level(1, 100.0, 200.0)])
    missing = gate.evaluate_gate(
        legacy, legacy,
        max_tool_failure_rate=0.3, max_tool_retry_rate=0.2,
        max_tool_wait_increase_pct=25.0,
    )
    assert missing["passed"] is False
    assert any("candidate tool_failure_rate is missing" in f["detail"] for f in missing["failures"])
    assert any("candidate tool_retry_rate is missing" in f["detail"] for f in missing["failures"])
    assert any("candidate avg_tool_wait_ms is missing" in f["detail"] for f in missing["failures"])

    no_tools = _with_tools(0.0, 0.0, 0.0, attempts=0)
    zero = gate.evaluate_gate(base, no_tools, max_tool_failure_rate=0.3, max_tool_retry_rate=0.2)
    assert zero["passed"] is False
    zero_failed = {f["metric"]: f["detail"] for f in zero["failures"]}
    assert "tool_attempts is 0" in zero_failed["tool_failure_rate"]
    assert "tool_attempts is 0" in zero_failed["tool_retry_rate"]

    zero_base = _with_tools(0.0, 0.0, 0.0, attempts=0)
    zero_pass = gate.evaluate_gate(zero_base, no_tools, max_tool_wait_increase_pct=25.0)
    assert zero_pass["passed"] is True
    zero_bad = gate.evaluate_gate(zero_base, cand, max_tool_wait_increase_pct=25.0)
    assert zero_bad["passed"] is False
    assert any("baseline avg_tool_wait_ms is 0" in f["detail"] for f in zero_bad["failures"])

    base_path = tmp_path / "base.json"
    cand_path = tmp_path / "cand.json"
    base_path.write_text(json.dumps(base), encoding="utf-8")
    cand_path.write_text(json.dumps(cand), encoding="utf-8")
    out_json = tmp_path / "gate.json"
    rc = gate.main([
        "--baseline", str(base_path), "--candidate", str(cand_path),
        "--max-tool-failure-rate", "0.3", "--max-tool-retry-rate", "0.2",
        "--max-tool-wait-increase-pct", "25",
        "--json-out", str(out_json),
    ])
    assert rc == 0
    saved = json.loads(out_json.read_text(encoding="utf-8"))
    assert saved["schema_version"] == "1.10"
    assert saved["thresholds"]["max_tool_failure_rate"] == 0.3
    assert saved["thresholds"]["max_tool_retry_rate"] == 0.2
    assert saved["thresholds"]["max_tool_wait_increase_pct"] == 25.0


def test_gate_stability_checks():
    base = _fake_run("soak_tp1_cache_on", [_level(1, 100.0, 200.0)])
    base.update({"schema_version": "2.8", "soak_seconds": 2.0, "bucket_seconds": 1.0})
    base["levels"][0].update({
        "soak": True, "duration_s": 2.0,
        "stability": {
            "bucket_seconds": 1.0, "total_buckets": 2, "non_empty_buckets": 2,
            "mean_output_tps": 100.0, "output_tps_cv_pct": 5.0,
            "output_tps_drift_pct": -5.0, "ttft_p95_drift_pct": 5.0,
            "error_buckets": 0, "max_error_rate": 0.0, "slo_attainment_min": 1.0,
        },
    })
    cand = _fake_run("soak_tp1_cache_on", [_level(1, 100.0, 200.0)])
    cand.update({"schema_version": "2.8", "soak_seconds": 2.0, "bucket_seconds": 1.0})
    stable = {
        "bucket_seconds": 1.0, "total_buckets": 2, "non_empty_buckets": 2,
        "mean_output_tps": 98.0, "output_tps_cv_pct": 7.0,
        "output_tps_drift_pct": -8.0, "ttft_p95_drift_pct": 10.0,
        "error_buckets": 0, "max_error_rate": 0.0, "slo_attainment_min": 0.98,
    }
    cand["levels"][0].update({"soak": True, "duration_s": 2.0, "stability": stable})
    ok = gate.evaluate_gate(
        base, cand, max_output_tps_cv_pct=10.0, min_stability_slo_attainment=0.95,
    )
    assert ok["passed"] is True
    metrics = {ch["metric"] for ch in ok["levels"][0]["checks"]}
    assert {"output_tps_drift_pct", "ttft_p95_drift_pct", "output_tps_cv_pct",
            "stability_max_error_rate", "stability_slo_attainment_min"} <= metrics
    assert ok["thresholds"]["max_output_tps_drift_pct"] == 15.0
    md_ok = gate.render_markdown(ok)
    assert "Result: PASS" in md_ok and "stability throughput drift" in md_ok

    bad_stable = dict(stable)
    bad_stable.update({
        "output_tps_drift_pct": -30.0, "ttft_p95_drift_pct": 40.0,
        "output_tps_cv_pct": 25.0, "max_error_rate": 0.05, "slo_attainment_min": 0.80,
    })
    bad = _fake_run("soak_tp1_cache_on", [_level(1, 100.0, 200.0)])
    bad.update({"schema_version": "2.8", "soak_seconds": 2.0, "bucket_seconds": 1.0})
    bad["levels"][0].update({"soak": True, "duration_s": 2.0, "stability": bad_stable})
    res = gate.evaluate_gate(
        base, bad, max_output_tps_cv_pct=10.0, min_stability_slo_attainment=0.95,
    )
    assert res["passed"] is False
    failed = {f["metric"] for f in res["failures"]}
    assert {"output_tps_drift_pct", "ttft_p95_drift_pct", "output_tps_cv_pct",
            "stability_max_error_rate", "stability_slo_attainment_min"} <= failed
    md = gate.render_markdown(res)
    assert "Result: FAIL" in md and "stability min SLO attainment" in md


def test_arrival_offsets_constant_and_poisson():
    const = bench.build_arrival_offsets(5.0, 2.0, "constant", random.Random(1))
    assert len(const) == 10
    assert const[0] == 0.0 and const[1] == pytest.approx(0.2)
    assert all(at < 2.0 for at in const)

    poisson = bench.build_arrival_offsets(5.0, 2.0, "poisson", random.Random(1))
    assert len(poisson) >= 1 and poisson[0] == 0.0
    assert all(a < b for a, b in zip(poisson, poisson[1:]))
    assert all(at < 2.0 for at in poisson)
    with pytest.raises(ValueError):
        bench.build_arrival_offsets(0.0, 2.0, "constant", random.Random(1))


def test_summarize_open_level_fields():
    results = [
        {"ok": True, "ttft_ms": 100.0, "tpot_ms": 2.0, "latency_ms": 300.0, "tokens": 50, "prompt_tokens": 128},
        {"ok": False, "err": "boom", "latency_ms": 50.0},
    ]
    s = bench.summarize_level(
        None, results, 2.0, 32,
        slo_ttft_ms=500.0, slo_tpot_ms=5.0, load_mode="open",
        request_rate_rps=4.0, duration_s=2.0, arrival_process="poisson",
        peak_in_flight=3, avg_in_flight=1.234,
    )
    assert s["load_mode"] == "open" and s["concurrency"] is None
    assert s["request_rate_rps"] == 4.0 and s["duration_s"] == 2.0
    assert s["peak_in_flight"] == 3 and s["avg_in_flight"] == 1.23
    assert s["error_rate"] == 0.5 and s["slo_attainment"] == 0.5
    assert s["output_tps"] == 25.0 and s["rps"] == 0.5


def test_report_open_loop_section_and_summary():
    run = _fake_open_run("open_2_4", [
        _open_level(2.0, 100.0, 200.0, slo_attainment=1.0),
        _open_level(4.0, 180.0, 320.0, peak_in_flight=4, slo_attainment=0.75),
    ])
    run["slo_ttft_ms"] = 500.0
    report, summary = analyze.build_report([run])
    assert "### Open-loop request rate" in report
    assert "r=2rps" in report and "r=4rps" in report
    assert "### Closed-loop concurrency" in report
    assert "No closed-loop runs." in report
    assert summary["runs"][0]["load_mode"] == "open"
    assert summary["runs"][0]["request_rates"] == [2.0, 4.0]
    assert summary["runs"][0]["peak"]["request_rate_rps"] == 4.0
    assert "| open_2_4 | 4 | 4 | 180.0 |" in report


def test_gate_open_loop_levels():
    base = _fake_open_run("open_base", [
        _open_level(2.0, 100.0, 200.0, tpot=2.0, slo_attainment=1.0),
        _open_level(4.0, 300.0, 500.0, tpot=2.0, slo_attainment=0.9),
    ])
    cand = _fake_open_run("open_cand", [
        _open_level(2.0, 100.0, 200.0, tpot=2.0, slo_attainment=1.0),
        _open_level(4.0, 250.0, 700.0, fail=1, tpot=3.0, slo_attainment=0.5),
    ])
    result = gate.evaluate_gate(base, cand, max_slo_drop_points=5.0)
    assert result["passed"] is False
    assert result["levels"][0]["load_mode"] == "open"
    assert result["levels"][1]["request_rate_rps"] == 4.0
    assert {"output_tps", "ttft_p95_ms", "tpot_p95_ms", "error_rate", "slo_attainment"} <= {
        f["metric"] for f in result["failures"]
    }
    md = gate.render_markdown(result)
    assert "Result: FAIL" in md and "r=4rps" in md

    missing = gate.evaluate_gate(base, _fake_open_run("open_one", [_open_level(2.0, 100.0, 200.0)]))
    assert missing["passed"] is False and missing["missing_in_candidate"] == [4.0]


def test_end_to_end_mock_open_loop_and_analyze(tmp_path):
    port = _free_port()
    env = os.environ.copy()
    env["MOCK_PREFILL_MS"] = "1"
    env["MOCK_TOKEN_MS"] = "0"
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "tools.mock_server:app",
         "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"],
        cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    try:
        _wait_health(port)
        out = tmp_path / "open_10_20.json"
        proc = subprocess.run(
            [sys.executable, str(ROOT / "bench.py"),
             "--base-url", f"http://127.0.0.1:{port}", "--model", "mock",
             "--load-mode", "open", "--request-rate", "10,20", "--duration", "0.2",
             "--arrival-process", "constant", "--bucket-seconds", "0.1", "--input-tokens", "64",
             "--output-tokens", "16", "--warmup", "0",
             "--slo-ttft-ms", "1000", "--slo-tpot-ms", "10",
             "--tag", "open_10_20", "--out", str(out)],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=60,
        )
        assert proc.returncode == 0, proc.stderr + proc.stdout
        data = json.loads(out.read_text(encoding="utf-8"))
        assert data["schema_version"] == "2.24"
        assert data["load_mode"] == "open"
        assert data["request_rates"] == [10.0, 20.0]
        assert data["duration_s"] == 0.2
        assert [lv["request_rate_rps"] for lv in data["levels"]] == [10.0, 20.0]
        for lv in data["levels"]:
            assert lv["load_mode"] == "open" and lv["concurrency"] is None
            assert lv["peak_in_flight"] >= 1 and lv["avg_in_flight"] >= 0
            assert lv["n"] == int(round(lv["request_rate_rps"] * 0.2))
            assert lv["ok"] == lv["n"]
            assert lv["slo_attainment"] == 1.0
            assert len(lv["series"]) >= 2 and lv["stability"]["non_empty_buckets"] >= 1

        report_path = tmp_path / "report.md"
        proc2 = subprocess.run(
            [sys.executable, str(ROOT / "analyze.py"), str(tmp_path),
             "--out", str(report_path), "--json-out", str(tmp_path / "summary.json")],
            cwd=ROOT, capture_output=True, text=True, timeout=30,
        )
        assert proc2.returncode == 0, proc2.stderr + proc2.stdout
        report = report_path.read_text(encoding="utf-8")
        assert "### Open-loop request rate" in report
        assert "r=10rps" in report and "r=20rps" in report
        summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
        assert summary["runs"][0]["load_mode"] == "open"
    finally:
        server.terminate()
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()


def test_summarize_level_handles_failures():
    results = [
        {"ok": True, "ttft_ms": 100.0, "tpot_ms": 2.0, "latency_ms": 300.0, "tokens": 100, "prompt_tokens": 128},
        {"ok": True, "ttft_ms": 200.0, "tpot_ms": 4.0, "latency_ms": 500.0, "tokens": 100, "prompt_tokens": 128},
        {"ok": False, "err": "HTTP 500", "latency_ms": 50.0},
    ]
    s = bench.summarize_level(2, results, 2.0, 100)
    assert s["n"] == 3 and s["ok"] == 2 and s["fail"] == 1
    assert s["error_rate"] == 0.3333
    assert s["output_tps"] == 100.0
    assert s["rps"] == 1.0
    assert s["ttft_p50_ms"] == 100.0
    assert s["ttft_p95_ms"] == 200.0
    assert s["avg_prompt_tokens_server"] == 128.0
    assert s["slo_attainment"] is None and s["goodput_rps"] is None


def test_failure_classification_and_retry_helpers():
    assert bench._failure_kind_for_status(429) == "http_429"
    assert bench._failure_kind_for_status(408) == "http_timeout"
    assert bench._failure_kind_for_status(502) == "http_5xx"
    assert bench._failure_kind_for_status(404) == "http_4xx"
    assert bench._failure_kind_for_status(302) == "http_other"
    assert bench._classify_stream_exception(asyncio.TimeoutError()) == "timeout"
    assert bench._classify_stream_exception(bench.aiohttp.ClientPayloadError("x")) == "stream"
    assert bench._classify_stream_exception(bench.aiohttp.ClientError("x")) == "transport"
    assert bench._classify_stream_exception(RuntimeError("x")) == "other"
    assert bench._retry_delay_ms(0, 100, 250) == 0.0
    assert bench._retry_delay_ms(1, 100, 250) == 100.0
    assert bench._retry_delay_ms(2, 100, 250) == 200.0
    assert bench._retry_delay_ms(3, 100, 250) == 250.0
    assert bench._retry_delay_ms(1, 0, 250) == 0.0


def test_summarize_level_error_kinds_and_retries():
    results = [
        {"ok": False, "err": "HTTP 429", "error_kind": "http_429", "retries": 2, "latency_ms": 10.0},
        {"ok": True, "ttft_ms": 1.0, "tpot_ms": 1.0, "latency_ms": 2.0, "tokens": 1, "retries": 1},
        {"ok": True, "ttft_ms": 1.0, "tpot_ms": 1.0, "latency_ms": 2.0, "tokens": 1, "retries": 0},
        {"ok": False, "err": "HTTP 500", "error_kind": "http_5xx", "retries": 0, "latency_ms": 5.0},
    ]
    s = bench.summarize_level(2, results, 1.0, 8)
    assert s["error_kinds"] == {"http_429": 1, "http_5xx": 1}
    assert s["retried_requests"] == 2
    assert s["total_retries"] == 3
    assert s["retry_rate"] == 0.5
    assert s["avg_retries"] == 0.75
    legacy = bench.summarize_level(1, [{"ok": False, "err": "boom", "latency_ms": 1.0}], 1.0, 8)
    assert legacy["error_kinds"] == {"other": 1}
    assert legacy["retried_requests"] == 0 and legacy["total_retries"] == 0


def test_report_retry_column_and_failure_breakdown():
    lv = _level(1, 100.0, 200.0, n=4, fail=1)
    lv.update({
        "error_kinds": {"http_429": 1},
        "retried_requests": 1,
        "total_retries": 2,
        "retry_rate": 0.25,
        "avg_retries": 0.5,
    })
    run = _fake_run("tp1_cache_on", [lv])
    run.update({"max_retries": 2, "retry_backoff_ms": 100.0, "retry_backoff_max_ms": 2000.0})
    report, summary = analyze.build_report([run])
    assert "retries @peak" in report
    assert "1 req / 2 retry" in report
    assert "Failure kinds (tp1_cache_on c=1): http_429=1" in report
    assert "Retry policy (tp1_cache_on): max_retries=2" in report
    row = summary["runs"][0]
    assert row["max_retries"] == 2 and row["retry_backoff_ms"] == 100.0
    assert row["error_breakdown"] == [{"level": "c=1", "error_kinds": {"http_429": 1}}]


def test_summarize_level_truncated_streams():
    results = [
        {"ok": False, "err": "incomplete stream", "error_kind": "truncated",
         "stream_complete": False, "retries": 0, "latency_ms": 10.0},
        {"ok": True, "ttft_ms": 1.0, "tpot_ms": 1.0, "latency_ms": 2.0, "tokens": 1,
         "stream_complete": False, "retries": 0},
        {"ok": True, "ttft_ms": 1.0, "tpot_ms": 1.0, "latency_ms": 2.0, "tokens": 1,
         "stream_complete": True, "retries": 0},
    ]
    s = bench.summarize_level(2, results, 1.0, 8)
    assert s["truncated_requests"] == 2
    assert s["truncated_rate"] == 0.6667
    assert s["error_kinds"] == {"truncated": 1}
    legacy = bench.summarize_level(1, [
        {"ok": True, "ttft_ms": 1.0, "tpot_ms": 1.0, "latency_ms": 2.0, "tokens": 1},
    ], 1.0, 8)
    assert legacy["truncated_requests"] == 0 and legacy["truncated_rate"] == 0.0


def test_report_truncated_column_and_breakdown():
    lv = _level(1, 100.0, 200.0, n=4, fail=1)
    lv.update({
        "error_kinds": {"truncated": 1},
        "truncated_requests": 1,
        "truncated_rate": 0.25,
    })
    run = _fake_run("tp1_cache_on", [lv])
    run.update({"strict_stream": True})
    report, summary = analyze.build_report([run])
    assert "truncated @peak" in report
    assert "25.0%" in report
    assert "Truncated streams (tp1_cache_on c=1): 1/4 (25.0%)" in report
    row = summary["runs"][0]
    assert row["strict_stream"] is True
    assert row["truncated_breakdown"] == [
        {"level": "c=1", "truncated_requests": 1, "n": 4, "truncated_rate": 0.25}
    ]


def test_one_request_strict_stream_completion(monkeypatch):
    async def fake_incomplete(session, url, payload, headers, timeout_s, t0, round_idx):
        return {"ok": True, "ttft_ms": 3.0, "chunks": 1, "usage_tokens": 1,
                "usage_prompt_tokens": 2, "content": "x", "tool_calls": {},
                "finish_reason": None, "done_seen": False, "stream_complete": False}

    monkeypatch.setattr(bench, "_stream_round", fake_incomplete)
    lenient = asyncio.run(bench.one_request(None, "http://example", "m", "hi", 4, 5.0))
    assert lenient["ok"] is True and lenient["stream_complete"] is False
    strict = asyncio.run(bench.one_request(
        None, "http://example", "m", "hi", 4, 5.0, strict_stream=True,
    ))
    assert strict["ok"] is False and strict["error_kind"] == "truncated"
    assert strict["stream_complete"] is False
    assert strict["attempts"] == 1 and strict["retries"] == 0
    assert "incomplete stream" in strict["err"]

    async def fake_complete(session, url, payload, headers, timeout_s, t0, round_idx):
        return {"ok": True, "ttft_ms": 3.0, "chunks": 1, "usage_tokens": 1,
                "usage_prompt_tokens": 2, "content": "x", "tool_calls": {},
                "finish_reason": "stop", "done_seen": True, "stream_complete": True}

    monkeypatch.setattr(bench, "_stream_round", fake_complete)
    ok = asyncio.run(bench.one_request(
        None, "http://example", "m", "hi", 4, 5.0, strict_stream=True,
    ))
    assert ok["ok"] is True and ok["stream_complete"] is True


def test_summarize_level_itl_metrics():
    results = [
        {"ok": True, "ttft_ms": 10.0, "tpot_ms": 2.0, "latency_ms": 30.0,
         "tokens": 4, "itl_ms": [10.0, 20.0]},
        {"ok": True, "ttft_ms": 10.0, "tpot_ms": 2.0, "latency_ms": 40.0,
         "tokens": 2, "itl_ms": [30.0]},
        {"ok": True, "ttft_ms": 10.0, "tpot_ms": 2.0, "latency_ms": 10.0,
         "tokens": 1, "itl_ms": []},
        {"ok": False, "err": "HTTP 500", "latency_ms": 5.0, "itl_ms": [999.0]},
    ]
    s = bench.summarize_level(2, results, 1.0, 8)
    assert s["itl_sample_count"] == 3
    assert s["itl_p50_ms"] == 20.0
    assert s["itl_p95_ms"] == 30.0
    assert s["itl_p99_ms"] == 30.0
    assert s["itl_max_ms"] == 30.0
    assert s["avg_itl_ms"] == 20.0
    legacy = bench.summarize_level(1, [
        {"ok": True, "ttft_ms": 10.0, "tpot_ms": 2.0, "latency_ms": 10.0, "tokens": 1},
    ], 1.0, 8)
    assert legacy["itl_sample_count"] == 0
    assert legacy["itl_p50_ms"] is None and legacy["itl_p95_ms"] is None
    assert legacy["itl_p99_ms"] is None and legacy["itl_max_ms"] is None
    assert legacy["avg_itl_ms"] is None


def test_report_itl_column():
    lv = _level(1, 100.0, 200.0)
    lv.update({
        "itl_sample_count": 4,
        "itl_p50_ms": 8.0,
        "itl_p95_ms": 12.5,
        "itl_p99_ms": 14.0,
        "itl_max_ms": 15.0,
        "avg_itl_ms": 9.0,
    })
    run = _fake_run("tp1_cache_on", [lv])
    report, summary = analyze.build_report([run])
    assert "ITL p95 @peak" in report
    assert "12.50 ms" in report
    peak = summary["runs"][0]["peak"]
    assert peak["itl_sample_count"] == 4
    assert peak["itl_p95_ms"] == 12.5 and peak["itl_max_ms"] == 15.0
    no_itl_report, _ = analyze.build_report([_fake_run("tp1_cache_off", [_level(1, 100.0, 200.0)])])
    assert "ITL p95 @peak" not in no_itl_report


def test_one_request_collects_itl_across_rounds(monkeypatch):
    calls: list[int] = []

    async def fake_stream(session, url, payload, headers, timeout_s, t0, round_idx):
        calls.append(round_idx)
        if round_idx == 1:
            return {
                "ok": True, "ttft_ms": 5.0, "chunks": 3, "usage_tokens": 3,
                "usage_prompt_tokens": 4, "content": "", "finish_reason": "tool_calls",
                "tool_calls": {0: {"id": "call_1", "name": "echo", "arguments": "{}"}},
                "stream_complete": True, "itl_ms": [10.0, 20.0],
            }
        return {
            "ok": True, "ttft_ms": 12.0, "chunks": 2, "usage_tokens": 2,
            "usage_prompt_tokens": 4, "content": "ok", "finish_reason": "stop",
            "tool_calls": {}, "stream_complete": True, "itl_ms": [30.0],
        }

    monkeypatch.setattr(bench, "_stream_round", fake_stream)
    res = asyncio.run(bench.one_request(
        None, "http://example", "m", "hi", 4, 5.0,
        tools=[{"type": "function", "function": {"name": "echo", "parameters": {}}}],
        max_tool_rounds=2, tool_delay_ms=0,
    ))
    assert res["ok"] is True and res["rounds"] == 2 and calls == [1, 2]
    assert res["itl_ms"] == [10.0, 20.0, 30.0]
    assert res["itl_p95_ms"] == 30.0


def test_one_request_tool_failure_exhaustion_feeds_error(monkeypatch):
    tool_messages: list[tuple[str, str]] = []

    async def fake_stream(session, url, payload, headers, timeout_s, t0, round_idx):
        if round_idx == 1:
            return {
                "ok": True, "ttft_ms": 5.0, "chunks": 3, "usage_tokens": 3,
                "usage_prompt_tokens": 4, "content": "", "finish_reason": "tool_calls",
                "tool_calls": {0: {"id": "call_1", "name": "echo", "arguments": "{}"}},
                "stream_complete": True, "itl_ms": [10.0, 20.0],
            }
        last = payload["messages"][-1]
        tool_messages.append((str(last.get("role")), str(last.get("content"))))
        return {
            "ok": True, "ttft_ms": 12.0, "chunks": 2, "usage_tokens": 2,
            "usage_prompt_tokens": 4, "content": "ok", "finish_reason": "stop",
            "tool_calls": {}, "stream_complete": True, "itl_ms": [30.0],
        }

    monkeypatch.setattr(bench, "_stream_round", fake_stream)
    res = asyncio.run(bench.one_request(
        None, "http://example", "m", "hi", 4, 5.0,
        tools=[{"type": "function", "function": {"name": "echo", "parameters": {}}}],
        tool_results={"echo": '{"ok":true}'},
        max_tool_rounds=2, tool_delay_ms=5.0, tool_fail_rate=1.0,
        max_tool_retries=1, tool_retry_backoff_ms=0.0,
    ))
    assert res["ok"] is True and res["rounds"] == 2
    assert tool_messages == [("tool", bench.DEFAULT_TOOL_ERROR)]
    assert res["tool_attempts"] == 2 and res["tool_retries"] == 1
    assert res["tool_failed_calls"] == 1 and res["tool_failed_attempts"] == 2
    assert res["tool_wait_ms"] == 10.0


def test_one_request_retry_loop_with_fake_stream(monkeypatch):
    calls: list[int] = []

    async def fake_stream(session, url, payload, headers, timeout_s, t0, round_idx):
        calls.append(round_idx)
        if len(calls) == 1:
            return {"ok": False, "err": "HTTP 429", "error_kind": "http_429",
                    "retryable": True, "latency_ms": 5.0}
        if len(calls) == 2:
            return {"ok": False, "err": "HTTP 503", "error_kind": "http_5xx",
                    "retryable": True, "latency_ms": 6.0}
        return {"ok": True, "ttft_ms": 12.0, "chunks": 2, "usage_tokens": 2,
                "usage_prompt_tokens": 4, "content": "hi", "tool_calls": {},
                "finish_reason": "stop"}

    monkeypatch.setattr(bench, "_stream_round", fake_stream)
    res = asyncio.run(bench.one_request(
        None, "http://example", "m", "hi", 4, 5.0,
        max_retries=2, retry_backoff_ms=0, retry_backoff_max_ms=0,
    ))
    assert res["ok"] is True
    assert res["attempts"] == 3 and res["retries"] == 2 and res["rounds"] == 1
    assert calls == [1, 1, 1]

    calls.clear()

    async def fake_400(session, url, payload, headers, timeout_s, t0, round_idx):
        calls.append(round_idx)
        return {"ok": False, "err": "HTTP 400", "error_kind": "http_4xx",
                "retryable": False, "latency_ms": 3.0}

    monkeypatch.setattr(bench, "_stream_round", fake_400)
    res = asyncio.run(bench.one_request(
        None, "http://example", "m", "hi", 4, 5.0,
        max_retries=3, retry_backoff_ms=0, retry_backoff_max_ms=0,
    ))
    assert res["ok"] is False and res["error_kind"] == "http_4xx"
    assert res["attempts"] == 1 and res["retries"] == 0 and calls == [1]

    calls.clear()

    async def fake_503(session, url, payload, headers, timeout_s, t0, round_idx):
        calls.append(round_idx)
        return {"ok": False, "err": "HTTP 503", "error_kind": "http_5xx",
                "retryable": True, "latency_ms": 3.0}

    monkeypatch.setattr(bench, "_stream_round", fake_503)
    res = asyncio.run(bench.one_request(
        None, "http://example", "m", "hi", 4, 5.0,
        max_retries=1, retry_backoff_ms=0, retry_backoff_max_ms=0,
    ))
    assert res["ok"] is False and res["error_kind"] == "http_5xx"
    assert res["attempts"] == 2 and res["retries"] == 1 and calls == [1, 1]


def test_slo_attainment_and_goodput():
    results = [
        {"ok": True, "ttft_ms": 100.0, "tpot_ms": 2.0, "latency_ms": 300.0, "tokens": 100, "prompt_tokens": 128},
        {"ok": True, "ttft_ms": 300.0, "tpot_ms": 2.0, "latency_ms": 500.0, "tokens": 100, "prompt_tokens": 128},
        {"ok": False, "err": "HTTP 500", "latency_ms": 50.0},
    ]
    s = bench.summarize_level(2, results, 2.0, 100, slo_ttft_ms=200.0, slo_tpot_ms=5.0)
    assert s["slo_ttft_ms"] == 200.0 and s["slo_tpot_ms"] == 5.0
    assert s["slo_ok"] == 1
    assert s["slo_attainment"] == 0.3333
    assert s["goodput_rps"] == 0.5
    # TPOT SLO stricter than every request -> zero attainment.
    s2 = bench.summarize_level(2, results, 2.0, 100, slo_tpot_ms=1.0)
    assert s2["slo_ok"] == 0 and s2["slo_attainment"] == 0.0 and s2["goodput_rps"] == 0.0


def test_slo_itl_p95_goodput_and_timeseries():
    results = [
        {"ok": True, "ttft_ms": 100.0, "tpot_ms": 2.0, "latency_ms": 300.0, "tokens": 10,
         "itl_ms": [10.0, 12.0, 50.0], "itl_p95_ms": 50.0, "finished_s": 0.4},
        {"ok": True, "ttft_ms": 100.0, "tpot_ms": 2.0, "latency_ms": 300.0, "tokens": 10,
         "itl_ms": [8.0, 9.0, 10.0], "itl_p95_ms": 10.0, "finished_s": 1.2},
        {"ok": True, "ttft_ms": 100.0, "tpot_ms": 2.0, "latency_ms": 300.0, "tokens": 1,
         "itl_ms": [], "itl_p95_ms": None, "finished_s": 1.4},
        {"ok": False, "err": "HTTP 500", "latency_ms": 50.0, "finished_s": 1.5},
    ]
    s = bench.summarize_level(
        2, results, 2.0, 100,
        slo_ttft_ms=500.0, slo_tpot_ms=5.0, slo_itl_p95_ms=20.0,
    )
    assert s["slo_itl_p95_ms"] == 20.0
    assert s["slo_ok"] == 1 and s["slo_attainment"] == 0.25 and s["goodput_rps"] == 0.5
    # Fallback to raw itl_ms when a synthetic/old row lacks the precomputed p95.
    results[1].pop("itl_p95_ms")
    s_fallback = bench.summarize_level(2, results, 2.0, 100, slo_itl_p95_ms=20.0)
    assert s_fallback["slo_ok"] == 1 and s_fallback["slo_attainment"] == 0.25
    # ITL-only SLO still counts requests with no ITL samples as failing.
    s_itl_only = bench.summarize_level(2, results, 2.0, 100, slo_itl_p95_ms=20.0)
    assert s_itl_only["slo_ok"] == 1 and s_itl_only["slo_attainment"] == 0.25

    series, stability = bench.summarize_timeseries(
        results, 1.0, 2.0, slo_ttft_ms=500.0, slo_tpot_ms=5.0, slo_itl_p95_ms=20.0,
    )
    assert series[0]["n"] == 1 and series[0]["slo_attainment"] == 0.0
    assert series[1]["n"] == 3 and series[1]["slo_attainment"] == 0.3333
    assert stability["slo_attainment_min"] == 0.0


def test_slo_tool_budgets_goodput_and_timeseries():
    results = [
        {"ok": True, "ttft_ms": 10.0, "tpot_ms": 1.0, "latency_ms": 200.0, "tokens": 10,
         "tool_failed_calls": 0, "tool_retries": 1, "finished_s": 0.2},
        {"ok": True, "ttft_ms": 10.0, "tpot_ms": 1.0, "latency_ms": 300.0, "tokens": 10,
         "tool_failed_calls": 1, "tool_retries": 2, "finished_s": 1.2},
        {"ok": True, "ttft_ms": 10.0, "tpot_ms": 1.0, "latency_ms": 300.0, "tokens": 10,
         "tool_failed_calls": 0, "tool_retries": 0, "finished_s": 1.3},
        {"ok": False, "err": "HTTP 500", "latency_ms": 50.0, "finished_s": 1.5},
    ]
    assert bench.summarize_level(2, results, 2.0, 10)["slo_attainment"] is None
    s = bench.summarize_level(
        2, results, 2.0, 10,
        slo_max_tool_failed_calls=0, slo_max_tool_retries=1,
    )
    assert s["slo_max_tool_failed_calls"] == 0 and s["slo_max_tool_retries"] == 1
    assert s["slo_ok"] == 2 and s["slo_attainment"] == 0.5 and s["goodput_rps"] == 1.0
    s_retry = bench.summarize_level(2, results, 2.0, 10, slo_max_tool_retries=1)
    assert s_retry["slo_max_tool_failed_calls"] is None
    assert s_retry["slo_ok"] == 2 and s_retry["slo_attainment"] == 0.5
    s_strict = bench.summarize_level(
        2, results, 2.0, 10, slo_ttft_ms=100.0,
        slo_max_tool_failed_calls=0, slo_max_tool_retries=1,
    )
    assert s_strict["slo_ok"] == 2

    series, stability = bench.summarize_timeseries(
        results, 1.0, 2.0, slo_max_tool_failed_calls=0, slo_max_tool_retries=1,
    )
    assert series[0]["n"] == 1 and series[0]["slo_attainment"] == 1.0
    assert series[1]["n"] == 3 and series[1]["slo_attainment"] == 0.3333
    assert stability["slo_attainment_min"] == 0.3333


def test_slo_per_tool_limits_and_validation():
    parsed = bench.parse_slo_tool_limits([
        "get_weather:failed_calls=0",
        "get_weather:max_call_wait_ms=30.5",
        "lookup_order:deadline_calls=1",
    ])
    assert parsed == [
        {"tool": "get_weather", "metric": "failed_calls", "limit": 0},
        {"tool": "get_weather", "metric": "max_call_wait_ms", "limit": 30.5},
        {"tool": "lookup_order", "metric": "deadline_calls", "limit": 1},
    ]
    for bad in [
        "",
        "get_weather",
        "get_weather:failed_calls",
        ":failed_calls=0",
        "get_weather:bogus=1",
        "get_weather:failed_calls=-1",
        "get_weather:failed_calls=1.5",
        "get_weather:max_call_wait_ms=-1",
        "get_weather:max_call_wait_ms=nan",
    ]:
        try:
            bench.parse_slo_tool_limits([bad])
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {bad!r}")
    try:
        bench.parse_slo_tool_limits([
            "get_weather:failed_calls=0",
            "get_weather:failed_calls=1",
        ])
    except ValueError:
        pass
    else:
        raise AssertionError("duplicate per-tool SLO limit accepted")

    def weather_stat(wait_ms, failed=0, retries=0, timeout=0, deadline=0):
        return {"calls": 1, "attempts": 1, "retries": retries,
                "failed_calls": failed, "failed_attempts": failed,
                "timeout_calls": timeout, "timeout_attempts": timeout,
                "deadline_calls": deadline, "deadline_attempts": deadline,
                "avg_wait_ms": wait_ms, "max_call_wait_ms": wait_ms,
                "total_wait_ms": wait_ms}

    base = {"ok": True, "ttft_ms": 10.0, "tpot_ms": 1.0, "latency_ms": 100.0, "tokens": 10}
    results = [
        {**base, "finished_s": 0.2, "tool_stats": {"get_weather": weather_stat(30.0)}},
        {**base, "finished_s": 0.3, "tool_stats": {"get_weather": weather_stat(40.0)}},
        {**base, "finished_s": 1.2,
         "tool_stats": {"get_weather": weather_stat(20.0, failed=1, retries=1, timeout=1, deadline=1)}},
        {**base, "finished_s": 1.3, "tool_stats": {}},
    ]
    limits_wait = [{"tool": "get_weather", "metric": "max_call_wait_ms", "limit": 30.0}]
    s = bench.summarize_level(1, results, 2.0, 10, slo_tool_limits=limits_wait)
    assert s["slo_tool_limits"] == limits_wait
    assert s["slo_ok"] == 3 and s["slo_attainment"] == 0.75

    limits_fail = [{"tool": "get_weather", "metric": "failed_calls", "limit": 0}]
    s2 = bench.summarize_level(1, results, 2.0, 10, slo_tool_limits=limits_fail)
    assert s2["slo_ok"] == 3 and s2["slo_attainment"] == 0.75

    combined = limits_wait + limits_fail
    s3 = bench.summarize_level(1, results, 2.0, 10, slo_tool_limits=combined)
    assert s3["slo_ok"] == 2 and s3["slo_attainment"] == 0.5

    limits_timeout = [{"tool": "get_weather", "metric": "timeout_calls", "limit": 0}]
    s4 = bench.summarize_level(1, results, 2.0, 10, slo_tool_limits=limits_timeout)
    assert s4["slo_ok"] == 3

    unknown_tool = [{"tool": "other_tool", "metric": "failed_calls", "limit": 0}]
    s5 = bench.summarize_level(1, results, 2.0, 10, slo_tool_limits=unknown_tool)
    assert s5["slo_ok"] == 4 and s5["slo_attainment"] == 1.0

    legacy = {**base, "finished_s": 0.4}
    s6 = bench.summarize_level(1, [results[0], legacy], 2.0, 10, slo_tool_limits=limits_wait)
    assert s6["slo_ok"] == 1 and s6["slo_attainment"] == 0.5

    series, stability = bench.summarize_timeseries(
        results, 1.0, 2.0, slo_tool_limits=limits_wait,
    )
    assert series[0]["slo_attainment"] == 0.5
    assert series[1]["slo_attainment"] == 1.0
    assert stability["slo_attainment_min"] == 0.5


def test_slo_failure_attribution():
    base = {"ok": True, "ttft_ms": 10.0, "tpot_ms": 1.0, "latency_ms": 100.0,
            "tokens": 10, "finished_s": 0.1}
    r_ok = {**base, "tool_stats": {"get_weather": {"failed_calls": 0, "max_call_wait_ms": 10.0}}}
    r_multi = {**base, "ttft_ms": 50.0, "tpot_ms": 5.0,
               "tool_failed_calls": 2, "tool_retries": 3,
               "tool_stats": {"get_weather": {"failed_calls": 2, "max_call_wait_ms": 80.0}}}
    r_missing = {**base, "ttft_ms": 60.0}
    r_legacy = {**base, "tpot_ms": 6.0}
    limits = [
        {"tool": "get_weather", "metric": "failed_calls", "limit": 0},
        {"tool": "get_weather", "metric": "max_call_wait_ms", "limit": 50.0},
    ]
    s = bench.summarize_level(
        1, [r_ok, r_multi, r_missing, r_legacy], 1.0, 10,
        slo_ttft_ms=20.0, slo_tpot_ms=2.0,
        slo_max_tool_failed_calls=0, slo_max_tool_retries=0,
        slo_tool_limits=limits,
    )
    assert s["slo_ok"] == 1 and s["slo_attainment"] == 0.25
    assert s["slo_fail_counts"] == {
        "tpot_ms": 2,
        "ttft_ms": 2,
        "tool[get_weather].failed_calls": 1,
        "tool[get_weather].max_call_wait_ms": 1,
        "tool_failed_calls": 1,
        "tool_retries": 1,
        "tool_stats": 2,
    }
    assert bench._slo_failure_reasons(
        {"ok": True, "ttft_ms": 1.0, "tpot_ms": 1.0}, None, None, 10.0,
    ) == ["itl_p95_ms"]

    r_fail = {"ok": False, "err": "boom"}
    s2 = bench.summarize_level(1, [r_ok, r_fail], 1.0, 10, slo_ttft_ms=20.0)
    assert s2["slo_ok"] == 1 and s2["slo_attainment"] == 0.5
    assert s2["slo_fail_counts"] == {"request_failed": 1}

    s_off = bench.summarize_level(1, [r_ok], 1.0, 10)
    assert s_off["slo_fail_counts"] is None


def test_report_slo_section():
    lv1 = _level(1, 100.0, 200.0, slo_attainment=1.0)
    lv4 = _level(4, 300.0, 500.0, slo_attainment=0.75)
    lv1["slo_itl_p95_ms"] = 25.0
    lv4["slo_itl_p95_ms"] = 25.0
    lv1["slo_max_tool_failed_calls"] = 0
    lv4["slo_max_tool_failed_calls"] = 0
    lv1["slo_max_tool_retries"] = 1
    lv4["slo_max_tool_retries"] = 1
    per_tool_slo = [
        {"tool": "get_weather", "metric": "max_call_wait_ms", "limit": 100.0},
        {"tool": "lookup_order", "metric": "failed_calls", "limit": 0},
    ]
    lv1["slo_tool_limits"] = per_tool_slo
    lv4["slo_tool_limits"] = per_tool_slo
    lv1["slo_fail_counts"] = {
        "tool[get_weather].max_call_wait_ms": 2,
        "request_failed": 1,
    }
    lv4["slo_fail_counts"] = {}
    run = _fake_run("tp1_cache_on", [lv1, lv4])
    run["slo_ttft_ms"] = 500.0
    run["slo_tpot_ms"] = 5.0
    run["slo_itl_p95_ms"] = 25.0
    run["slo_max_tool_failed_calls"] = 0
    run["slo_max_tool_retries"] = 1
    run["slo_tool_limits"] = per_tool_slo
    report, summary = analyze.build_report([run])
    assert "SLO attain @peak" in report
    assert "## 5. SLO attainment & goodput" in report
    assert "ITL p95 <= 25 ms" in report
    assert "tool failed calls <= 0" in report
    assert "tool retries <= 1" in report
    assert "tool[get_weather].max_call_wait_ms <= 100 ms" in report
    assert "tool[lookup_order].failed_calls <= 0" in report
    assert "| Failure attribution |" in report
    assert "tool[get_weather].max_call_wait_ms=2, request_failed=1" in report
    assert summary["runs"][0]["slo_ttft_ms"] == 500.0
    assert summary["runs"][0]["slo_itl_p95_ms"] == 25.0
    assert summary["runs"][0]["slo_max_tool_failed_calls"] == 0
    assert summary["runs"][0]["slo_max_tool_retries"] == 1
    assert summary["runs"][0]["peak"]["slo_attainment"] == 0.75


def test_gate_pass():
    base = _fake_run("tp1_cache_on", [
        _level(1, 100.0, 200.0, slo_attainment=1.0),
        _level(4, 300.0, 500.0, slo_attainment=0.9),
    ])
    cand = _fake_run("tp1_cache_on", [
        _level(1, 98.0, 210.0, slo_attainment=0.99),
        _level(4, 290.0, 520.0, slo_attainment=0.87),
    ])
    result = gate.evaluate_gate(base, cand, max_slo_drop_points=5.0)
    assert result["passed"] is True
    assert result["failures"] == []
    md = gate.render_markdown(result)
    assert "Result: PASS" in md and "All checks passed." in md
    assert "SLO attainment" in md


def test_gate_detects_regressions():
    base = _fake_run("tp1_cache_on", [
        _level(1, 100.0, 200.0, slo_attainment=1.0),
        _level(4, 300.0, 500.0, tpot=2.0, slo_attainment=1.0),
    ])
    cand = _fake_run("tp1_cache_on", [
        _level(1, 100.0, 200.0, slo_attainment=1.0),
        _level(4, 250.0, 700.0, fail=1, tpot=3.0, slo_attainment=0.5),
    ])
    result = gate.evaluate_gate(base, cand, max_slo_drop_points=5.0)
    assert result["passed"] is False
    metrics = {f["metric"] for f in result["failures"]}
    assert {"output_tps", "ttft_p95_ms", "tpot_p95_ms", "error_rate", "slo_attainment"} <= metrics
    md = gate.render_markdown(result)
    assert "Result: FAIL" in md and "## Failures" in md
    assert "c=4" in md


def test_gate_missing_concurrency_and_cli(tmp_path):
    base = _fake_run("tp1_cache_on", [_level(1, 100.0, 200.0), _level(4, 300.0, 500.0)])
    cand = _fake_run("tp1_cache_on", [_level(1, 100.0, 200.0)])
    result = gate.evaluate_gate(base, cand)
    assert result["passed"] is False
    assert result["missing_in_candidate"] == [4]
    assert any(f["metric"] == "coverage" for f in result["failures"])
    allowed = gate.evaluate_gate(base, cand, allow_missing=True)
    assert allowed["passed"] is True and allowed["missing_in_candidate"] == [4]

    base_path = tmp_path / "base.json"
    cand_path = tmp_path / "cand.json"
    base_path.write_text(json.dumps(base), encoding="utf-8")
    cand_path.write_text(json.dumps(cand), encoding="utf-8")
    out_md = tmp_path / "gate.md"
    out_json = tmp_path / "gate.json"
    rc = gate.main(["--baseline", str(base_path), "--candidate", str(cand_path),
                    "--out", str(out_md), "--json-out", str(out_json)])
    assert rc == 2
    assert "Result: FAIL" in out_md.read_text(encoding="utf-8")
    saved = json.loads(out_json.read_text(encoding="utf-8"))
    assert saved["passed"] is False and saved["missing_in_candidate"] == [4]
    rc_allow = gate.main(["--baseline", str(base_path), "--candidate", str(cand_path), "--allow-missing"])
    assert rc_allow == 0


def test_report_tables_and_cache_delta():
    runs = [
        _fake_run("tp1_cache_off", [_level(1, 100.0, 400.0), _level(4, 300.0, 900.0)]),
        _fake_run("tp1_cache_on", [_level(1, 100.0, 200.0), _level(4, 320.0, 500.0)]),
        _fake_run("tp2_cache_on", [_level(1, 150.0, 220.0), _level(4, 500.0, 520.0)]),
    ]
    report, summary = analyze.build_report(runs)
    assert "## 2. TP scaling" in report
    assert "1.56x" in report  # tp2 peak 500 / tp1 peak 320 at cache=on
    assert "## 3. Prefix caching" in report
    assert "-50.0%" in report
    assert "tok/s/stream @peak" in report
    pair = summary["cache_pairs"][0]
    assert pair["tp"] == 1
    assert pair["ttft_change_pct"] == -50.0
    assert pair["peak_tps_change_pct"] == 6.67
    assert [c["concurrency"] for c in pair["by_concurrency"]] == [1, 4]
    assert "各共同并发档 TTFT p95" in report


def test_report_mock_warning():
    runs = [_fake_run("mock_tp1_cache_on", [_level(1, 50.0, 100.0)])]
    report, summary = analyze.build_report(runs)
    assert summary["mock_detected"] is True
    assert "Mock data detected" in report


@pytest.mark.skipif(not HAS_POSIX_BASH, reason="bash scripts are validated on Linux/WSL/Git Bash")
def test_serve_dry_run():
    proc = subprocess.run(
        ["bash", str(ROOT / "serve.sh"), "--tp", "2", "--cache", "off", "--dry-run"],
        cwd=ROOT, capture_output=True, text=True, timeout=20,
    )
    assert proc.returncode == 0, proc.stderr
    line = proc.stdout.strip()
    assert "docker run -d" in line
    assert "--tensor-parallel-size 2" in line
    assert "--disable-prefix-caching" in line
    assert "Qwen/Qwen2.5-7B-Instruct" in line


@pytest.mark.skipif(not HAS_POSIX_BASH, reason="bash scripts are validated on Linux/WSL/Git Bash")
def test_serve_dry_run_tp4_cache_on():
    proc = subprocess.run(
        ["bash", str(ROOT / "serve.sh"), "--tp", "4", "--cache", "on", "--dry-run"],
        cwd=ROOT, capture_output=True, text=True, timeout=20,
    )
    assert proc.returncode == 0, proc.stderr
    line = proc.stdout.strip()
    assert "--tensor-parallel-size 4" in line
    assert "--enable-prefix-caching" in line


@pytest.mark.skipif(not HAS_POSIX_BASH, reason="bash scripts are validated on Linux/WSL/Git Bash")
def test_shell_syntax():
    for name in ("run_all.sh", "serve.sh"):
        proc = subprocess.run(["bash", "-n", str(ROOT / name)], capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_health(port: int, timeout: float = 20.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.2)
    raise AssertionError("mock server did not become healthy")


def test_end_to_end_mock_bench_and_analyze(tmp_path):
    port = _free_port()
    env = os.environ.copy()
    env["MOCK_PREFILL_MS"] = "1"
    env["MOCK_TOKEN_MS"] = "0"
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "tools.mock_server:app",
         "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"],
        cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    try:
        _wait_health(port)
        out = tmp_path / "mock_tp1_cache_on.json"
        proc = subprocess.run(
            [sys.executable, str(ROOT / "bench.py"),
             "--base-url", f"http://127.0.0.1:{port}", "--model", "mock",
             "--concurrency", "1,2", "--num-prompts", "4", "--input-tokens", "64",
             "--output-tokens", "16", "--warmup", "0", "--slo-ttft-ms", "1000",
             "--slo-tpot-ms", "10", "--tag", "mock_tp1_cache_on",
             "--out", str(out)],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=60,
        )
        assert proc.returncode == 0, proc.stderr + proc.stdout
        data = json.loads(out.read_text(encoding="utf-8"))
        assert data["schema_version"] == "2.24"
        assert data["slo_ttft_ms"] == 1000.0 and data["slo_tpot_ms"] == 10.0
        assert data["tag"] == "mock_tp1_cache_on"
        assert [lv["concurrency"] for lv in data["levels"]] == [1, 2]
        for lv in data["levels"]:
            assert lv["ok"] == 4 and lv["fail"] == 0
            assert lv["ttft_p95_ms"] > 0
            assert lv["avg_output_tokens"] == 16.0
            assert lv["output_tps"] > 0
            assert lv["slo_attainment"] == 1.0
            assert lv["goodput_rps"] > 0

        report_path = tmp_path / "report.md"
        proc2 = subprocess.run(
            [sys.executable, str(ROOT / "analyze.py"), str(tmp_path),
             "--out", str(report_path), "--json-out", str(tmp_path / "summary.json")],
            cwd=ROOT, capture_output=True, text=True, timeout=30,
        )
        assert proc2.returncode == 0, proc2.stderr + proc2.stdout
        report = report_path.read_text(encoding="utf-8")
        assert "## 1. Run summary" in report
        assert "mock_tp1_cache_on" in report
        assert "Mock data detected" in report
        summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
        assert summary["runs"][0]["tag"] == "mock_tp1_cache_on"
    finally:
        server.terminate()
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()


def test_end_to_end_mock_dataset_replay(tmp_path):
    port = _free_port()
    env = os.environ.copy()
    env["MOCK_PREFILL_MS"] = "1"
    env["MOCK_TOKEN_MS"] = "0"
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "tools.mock_server:app",
         "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"],
        cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    try:
        _wait_health(port)
        out = tmp_path / "replay.json"
        proc = subprocess.run(
            [sys.executable, str(ROOT / "bench.py"),
             "--base-url", f"http://127.0.0.1:{port}", "--model", "mock",
             "--prompt-file", str(ROOT / "examples" / "replay_sample.jsonl"),
             "--concurrency", "1", "--num-prompts", "4", "--output-tokens", "16",
             "--warmup", "0", "--tag", "replay_tp1_cache_off", "--out", str(out)],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=60,
        )
        assert proc.returncode == 0, proc.stderr + proc.stdout
        data = json.loads(out.read_text(encoding="utf-8"))
        assert data["schema_version"] == "2.24"
        assert data["prompt_mode"] == "dataset"
        pf = data["prompt_file"]
        assert pf["type"] == "jsonl" and pf["name"] == "replay_sample.jsonl"
        assert pf["records"] == 4 and pf["multi_turn_records"] == 2 and pf["max_tokens_overrides"] == 2
        assert len(pf["sha256"]) == 64
        level = data["levels"][0]
        assert level["ok"] == 4 and level["fail"] == 0
        # record max_tokens: default 16, override 24, default 16, override 32 -> mean 22.0
        assert level["avg_output_tokens"] == 22.0
        assert level["avg_prompt_tokens_server"] > 0

        report_path = tmp_path / "report.md"
        proc2 = subprocess.run(
            [sys.executable, str(ROOT / "analyze.py"), str(tmp_path),
             "--out", str(report_path), "--json-out", str(tmp_path / "summary.json")],
            cwd=ROOT, capture_output=True, text=True, timeout=30,
        )
        assert proc2.returncode == 0, proc2.stderr + proc2.stdout
        report = report_path.read_text(encoding="utf-8")
        assert "dataset(4 rec, 2 multi-turn)" in report
    finally:
        server.terminate()
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()


def test_end_to_end_mock_soak_timeseries(tmp_path):
    port = _free_port()
    env = os.environ.copy()
    env["MOCK_PREFILL_MS"] = "10"
    env["MOCK_TOKEN_MS"] = "1"
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "tools.mock_server:app",
         "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"],
        cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    try:
        _wait_health(port)
        out = tmp_path / "soak.json"
        proc = subprocess.run(
            [sys.executable, str(ROOT / "bench.py"),
             "--base-url", f"http://127.0.0.1:{port}", "--model", "mock",
             "--concurrency", "2", "--soak-seconds", "0.4", "--bucket-seconds", "0.1",
             "--metrics-url", f"http://127.0.0.1:{port}/metrics", "--metrics-interval", "0.1",
             "--input-tokens", "64", "--output-tokens", "16", "--warmup", "0",
             "--slo-ttft-ms", "1000", "--slo-tpot-ms", "20",
             "--tag", "mock_soak_tp1_cache_on", "--out", str(out)],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=60,
        )
        assert proc.returncode == 0, proc.stderr + proc.stdout
        data = json.loads(out.read_text(encoding="utf-8"))
        assert data["schema_version"] == "2.24"
        assert data["load_mode"] == "closed"
        assert data["soak_seconds"] == 0.4 and data["bucket_seconds"] == 0.1
        assert data["num_prompts"] is None
        assert data["metrics_url"] == f"http://127.0.0.1:{port}/metrics"
        assert data["metrics_interval"] == 0.1
        assert len(data["levels"]) == 1
        level = data["levels"][0]
        assert level["soak"] is True and level["duration_s"] == 0.4
        assert level["target_concurrency"] == 2
        assert level["n"] >= 2 and level["ok"] == level["n"] and level["fail"] == 0
        assert len(level["series"]) >= 2
        assert level["stability"]["bucket_seconds"] == 0.1
        assert level["stability"]["non_empty_buckets"] >= 1
        assert level["stability"]["max_error_rate"] == 0.0
        assert level["stability"]["slo_attainment_min"] == 1.0
        for b in level["series"]:
            if b["n"] > 0:
                assert b["ttft_p95_ms"] is not None and b["output_tps"] >= 0
        sm = level["server_metrics"]
        assert sm["enabled"] is True and sm["samples"] >= 2
        assert sm["counters"]["request_success"] == level["ok"]
        assert sm["counters"]["prompt_tokens"] > 0
        assert sm["counters"]["generation_tokens"] == level["ok"] * 16
        assert sm["rates"]["generation_tokens_per_s"] > 0
        assert sm["prefix_cache_hit_rate"] == 0.0
        assert sm["gauges"]["kv_cache_usage_perc"]["max"] == 0.25
        ss = level["server_series"]
        assert ss["bucket_seconds"] == 0.1
        assert len(ss["buckets"]) == len(level["series"])
        assert ss["samples_total"] == sm["samples"]
        assert sum(b["samples"] for b in ss["buckets"]) == sm["samples"]
        bucket_tokens = sum((b["counters"]["prompt_tokens"] or 0.0) for b in ss["buckets"])
        assert 0 < bucket_tokens <= sm["counters"]["prompt_tokens"]

        report_path = tmp_path / "report.md"
        proc2 = subprocess.run(
            [sys.executable, str(ROOT / "analyze.py"), str(tmp_path),
             "--out", str(report_path), "--json-out", str(tmp_path / "summary.json")],
            cwd=ROOT, capture_output=True, text=True, timeout=30,
        )
        assert proc2.returncode == 0, proc2.stderr + proc2.stdout
        report = report_path.read_text(encoding="utf-8")
        assert "## 6. Time-series stability (soak)" in report
        assert "### Time series: mock_soak_tp1_cache_on c=2" in report
        assert "## 7. Server metrics (vLLM Prometheus)" in report
        assert "## 8. Server metrics time series (vLLM Prometheus)" in report
        assert "### Server time series: mock_soak_tp1_cache_on c=2" in report
        summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
        assert summary["runs"][0]["soak_seconds"] == 0.4
        assert summary["runs"][0]["time_series"][0]["stability"]["total_buckets"] >= 2
        assert summary["runs"][0]["server_metrics"][0]["samples"] >= 2
        assert summary["runs"][0]["server_metrics"][0]["counters"]["request_success"] == level["ok"]
        assert summary["runs"][0]["server_time_series"][0]["level"] == "c=2"
        assert len(summary["runs"][0]["server_time_series"][0]["buckets"]) == len(level["series"])
    finally:
        server.terminate()
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()


def test_end_to_end_mock_tool_calling_replay(tmp_path):
    port = _free_port()
    env = os.environ.copy()
    env["MOCK_PREFILL_MS"] = "1"
    env["MOCK_TOKEN_MS"] = "0"
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "tools.mock_server:app",
         "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"],
        cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    try:
        _wait_health(port)
        out = tmp_path / "tools.json"
        proc = subprocess.run(
            [sys.executable, str(ROOT / "bench.py"),
             "--base-url", f"http://127.0.0.1:{port}", "--model", "mock",
             "--prompt-file", str(ROOT / "examples" / "tool_replay_sample.jsonl"),
             "--concurrency", "1", "--num-prompts", "4", "--output-tokens", "16",
             "--warmup", "0", "--tag", "mock_tools_tp1_cache_on", "--out", str(out)],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=60,
        )
        assert proc.returncode == 0, proc.stderr + proc.stdout
        data = json.loads(out.read_text(encoding="utf-8"))
        assert data["schema_version"] == "2.24"
        assert data["prompt_mode"] == "dataset"
        pf = data["prompt_file"]
        assert pf["type"] == "jsonl" and pf["name"] == "tool_replay_sample.jsonl"
        assert pf["records"] == 2 and pf["multi_turn_records"] == 1
        assert pf["max_tokens_overrides"] == 1 and pf["tool_records"] == 2
        level = data["levels"][0]
        assert level["ok"] == 4 and level["fail"] == 0
        # Records cycle 0,1,0,1 -> max_tokens 16, 24, 16, 24 -> mean 20.0
        assert level["avg_output_tokens"] == 20.0
        assert level["ttft_p95_ms"] > 0 and level["output_tps"] > 0
        assert level["tool_call_requests"] == 4 and level["tool_call_rate"] == 1.0
        assert level["avg_tool_calls"] == 1.0
        assert level["errors_sample"] == []

        report_path = tmp_path / "report.md"
        proc2 = subprocess.run(
            [sys.executable, str(ROOT / "analyze.py"), str(tmp_path),
             "--out", str(report_path), "--json-out", str(tmp_path / "summary.json")],
            cwd=ROOT, capture_output=True, text=True, timeout=30,
        )
        assert proc2.returncode == 0, proc2.stderr + proc2.stdout
        report = report_path.read_text(encoding="utf-8")
        assert "dataset(2 rec, 1 multi-turn, 2 with tools)" in report
        assert "tool calls @peak" in report
        assert "100.0%" in report
        summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
        assert summary["runs"][0]["prompt_file"]["tool_records"] == 2
        assert summary["runs"][0]["peak"]["tool_call_requests"] == 4
    finally:
        server.terminate()
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()


def test_load_prompt_file_tool_results_validation(tmp_path):
    tool = {"type": "function", "function": {"name": "get_weather"}}
    path = tmp_path / "tool_results.jsonl"
    row = {"prompt": "weather?", "tools": [tool], "tool_results": {"get_weather": '{"temp_c": 18}'}}
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    loaded, meta = bench.load_prompt_file(path)
    assert meta["tool_records"] == 1 and meta["tool_result_records"] == 1
    assert loaded[0]["tool_results"] == {"get_weather": '{"temp_c": 18}'}
    ns = argparse.Namespace(prompt_records=loaded, output_tokens=32)
    spec = bench.request_for_index(ns, 0)
    assert spec["tool_results"] == {"get_weather": '{"temp_c": 18}'}
    plain = bench.request_for_index(argparse.Namespace(
        output_tokens=8, input_tokens=16, seed=1, prompt_mode="shared", prompt_style="words"), 0)
    assert plain["tool_results"] is None

    bad_lines = (
        '{"prompt": "x", "tool_results": {"get_weather": "ok"}}',
        '{"prompt": "x", "tools": [{"type": "function"}], "tool_results": []}',
        '{"prompt": "x", "tools": [{"type": "function"}], "tool_results": {"get_weather": 1}}',
        '{"prompt": "x", "tools": [{"type": "function"}], "tool_results": {"": "ok"}}',
    )
    for bad_line in bad_lines:
        bad = tmp_path / "bad_results.jsonl"
        bad.write_text(bad_line + "\n", encoding="utf-8")
        with pytest.raises(ValueError):
            bench.load_prompt_file(bad)


def test_load_prompt_file_tool_delays_validation(tmp_path):
    tool = {"type": "function", "function": {"name": "get_weather"}}
    path = tmp_path / "tool_delays.jsonl"
    row = {"prompt": "weather?", "tools": [tool], "tool_results": {"get_weather": "ok"},
           "tool_delays": {"get_weather": 25.5}}
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    loaded, meta = bench.load_prompt_file(path)
    assert meta["tool_records"] == 1 and meta["tool_result_records"] == 1
    assert meta["tool_delay_records"] == 1
    assert loaded[0]["tool_delays"] == {"get_weather": 25.5}
    ns = argparse.Namespace(prompt_records=loaded, output_tokens=32)
    spec = bench.request_for_index(ns, 0)
    assert spec["tool_delays"] == {"get_weather": 25.5}
    plain = bench.request_for_index(argparse.Namespace(
        output_tokens=8, input_tokens=16, seed=1, prompt_mode="shared", prompt_style="words"), 0)
    assert plain["tool_delays"] is None

    bad_lines = (
        '{"prompt": "x", "tool_delays": {"get_weather": 10}}',
        '{"prompt": "x", "tools": [{"type": "function"}], "tool_delays": []}',
        '{"prompt": "x", "tools": [{"type": "function"}], "tool_delays": {"get_weather": -1}}',
        '{"prompt": "x", "tools": [{"type": "function"}], "tool_delays": {"get_weather": true}}',
        '{"prompt": "x", "tools": [{"type": "function"}], "tool_delays": {"get_weather": "10"}}',
        '{"prompt": "x", "tools": [{"type": "function"}], "tool_delays": {"": 5}}',
    )
    for bad_line in bad_lines:
        bad = tmp_path / "bad_delays.jsonl"
        bad.write_text(bad_line + "\n", encoding="utf-8")
        with pytest.raises(ValueError):
            bench.load_prompt_file(bad)


def test_tool_round_wait_helper_and_delay_summary():
    calls = {0: {"name": "a", "arguments": "{}"}, 1: {"name": "b", "arguments": "{}"}}
    assert bench._tool_round_wait_ms(calls, {"a": 50, "b": 120}, 0) == 120.0
    assert bench._tool_round_wait_ms(calls, {"a": 50}, 25) == 50.0
    assert bench._tool_round_wait_ms({0: {"name": "unknown"}}, {"a": 50}, 25) == 25.0
    assert bench._tool_round_wait_ms(calls, None, 15) == 15.0
    assert bench._tool_round_wait_ms({}, {"a": 10}, 5) == 0.0
    assert bench._tool_round_wait_ms(calls, {"a": 50, "b": 120}, 0, exec_mode="sequential") == 170.0
    assert bench._tool_round_wait_ms({0: {"name": "a"}}, {"a": 50}, 0, exec_mode="sequential") == 50.0
    with pytest.raises(ValueError):
        bench._tool_round_wait_ms(calls, {}, 10, exec_mode="bogus")
    j1 = bench._tool_round_wait_ms(calls, {"a": 100, "b": 100}, 0,
                                   jitter_ms=20, rng=random.Random(7))
    j2 = bench._tool_round_wait_ms(calls, {"a": 100, "b": 100}, 0,
                                   jitter_ms=20, rng=random.Random(7))
    assert j1 == j2 and 80.0 <= j1 <= 120.0
    j3 = bench._tool_round_wait_ms(calls, {"a": 100, "b": 100}, 0,
                                   jitter_ms=20, rng=random.Random(11))
    assert 80.0 <= j3 <= 120.0 and j1 != j3
    assert bench._tool_round_wait_ms({0: {"name": "a"}}, {"a": 0}, 0,
                                     jitter_ms=20, rng=random.Random(3)) >= 0.0

    def _ok(wait: float, model_lat: float, model_tpot: float) -> dict:
        return {"ok": True, "ttft_ms": 100.0, "tpot_ms": 2.0, "latency_ms": wait + model_lat,
                "model_latency_ms": model_lat, "tool_wait_ms": wait, "model_tpot_ms": model_tpot,
                "tokens": 30, "rounds": 2, "tool_calls": 1}

    s = bench.summarize_level(1, [_ok(80.0, 220.0, 5.0), _ok(30.0, 180.0, 4.0)], 1.0, 16)
    assert s["avg_tool_wait_ms"] == 55.0
    assert s["avg_model_latency_ms"] == 200.0
    assert s["avg_model_tpot_ms"] == 4.5
    legacy = bench.summarize_level(1, [{"ok": True, "ttft_ms": 1.0, "tpot_ms": 1.0,
                                        "latency_ms": 2.0, "tokens": 1}], 1.0, 8)
    assert legacy["avg_tool_wait_ms"] == 0.0 and legacy["avg_model_latency_ms"] == 2.0
    assert legacy["avg_model_tpot_ms"] is None


def test_simulate_tool_round_failures_retries_and_backoff():
    calls = {0: {"name": "a", "arguments": "{}"}, 1: {"name": "b", "arguments": "{}"}}
    # 100% failures with 2 retries: 3 attempts per call, 2 backoffs per call.
    plan = bench._simulate_tool_round(
        calls, {"a": 10, "b": 20}, 0,
        fail_rate=1.0, max_retries=2, retry_backoff_ms=5,
    )
    assert plan["outcomes"][0]["attempts"] == 3 and plan["outcomes"][0]["wait_ms"] == 40.0
    assert plan["outcomes"][1]["attempts"] == 3 and plan["outcomes"][1]["wait_ms"] == 70.0
    assert plan["attempts"] == 6 and plan["retries"] == 4
    assert plan["failed_attempts"] == 6 and plan["failed_calls"] == 2
    assert plan["wait_ms"] == 70.0
    assert all(o["failed"] for o in plan["outcomes"].values())
    sequential = bench._simulate_tool_round(
        calls, {"a": 10, "b": 20}, 0, exec_mode="sequential",
        fail_rate=1.0, max_retries=2, retry_backoff_ms=5,
    )
    assert sequential["wait_ms"] == 110.0

    # No failure means one attempt per call even when retries are configured.
    clean = bench._simulate_tool_round(
        calls, {"a": 10, "b": 20}, 0, fail_rate=0.0, max_retries=3, retry_backoff_ms=5,
    )
    assert clean["attempts"] == 2 and clean["retries"] == 0
    assert clean["failed_calls"] == 0 and clean["wait_ms"] == 20.0

    # No retries: one failed attempt per call and no backoff.
    one_shot = bench._simulate_tool_round(calls, {"a": 10}, 0, fail_rate=1.0, max_retries=0)
    assert one_shot["attempts"] == 2 and one_shot["retries"] == 0
    assert one_shot["failed_calls"] == 2 and one_shot["wait_ms"] == 10.0

    # Partial failure rate is deterministic with the same failure RNG.
    p1 = bench._simulate_tool_round(
        calls, {"a": 10, "b": 20}, 0, fail_rate=0.5, max_retries=1,
        retry_backoff_ms=3, failure_rng=random.Random(11),
    )
    p2 = bench._simulate_tool_round(
        calls, {"a": 10, "b": 20}, 0, fail_rate=0.5, max_retries=1,
        retry_backoff_ms=3, failure_rng=random.Random(11),
    )
    assert p1 == p2
    assert p1["attempts"] - p1["retries"] == 2
    assert 0 <= p1["failed_calls"] <= 2 and p1["failed_attempts"] >= p1["failed_calls"]


def test_merge_tool_call_delta_accumulates_fragments():
    acc: dict[int, dict[str, str]] = {}
    bench._merge_tool_call_delta(acc, {})
    bench._merge_tool_call_delta(acc, {"content": "hi"})
    assert acc == {}
    bench._merge_tool_call_delta(acc, {"tool_calls": [
        {"index": 0, "id": "call_a", "type": "function", "function": {"name": "get_weather", "arguments": ""}},
        {"index": 1, "id": "call_b", "type": "function", "function": {"name": "lookup", "arguments": '{"id":'}},
    ]})
    bench._merge_tool_call_delta(acc, {"tool_calls": [
        {"index": 0, "function": {"arguments": '{"city":"Kunming"}'}},
        {"index": 1, "function": {"arguments": '"A1"}'}},
    ]})
    bench._merge_tool_call_delta(acc, {"tool_calls": [
        {"index": 0, "function": {"arguments": ""}},
        "ignored",
    ]})
    assert acc[0] == {"id": "call_a", "name": "get_weather", "arguments": '{"city":"Kunming"}'}
    assert acc[1] == {"id": "call_b", "name": "lookup", "arguments": '{"id":"A1"}'}


def test_summarize_level_tool_failure_metrics():
    results = [
        {"ok": True, "ttft_ms": 10.0, "tpot_ms": 1.0, "latency_ms": 50.0, "tokens": 5,
         "tool_calls": 1, "tool_attempts": 3, "tool_retries": 2,
         "tool_failed_calls": 1, "tool_failed_attempts": 3},
        {"ok": True, "ttft_ms": 10.0, "tpot_ms": 1.0, "latency_ms": 40.0, "tokens": 5,
         "tool_calls": 1, "tool_attempts": 1, "tool_retries": 0,
         "tool_failed_calls": 0, "tool_failed_attempts": 0},
        {"ok": False, "err": "boom", "latency_ms": 5.0, "tool_attempts": 99,
         "tool_retries": 99, "tool_failed_calls": 99, "tool_failed_attempts": 99},
    ]
    s = bench.summarize_level(2, results, 1.0, 8)
    assert s["tool_attempts"] == 4 and s["tool_retries"] == 2
    assert s["tool_failed_calls"] == 1 and s["tool_failed_attempts"] == 3
    assert s["tool_retry_rate"] == 0.5 and s["tool_failure_rate"] == 0.75
    legacy = bench.summarize_level(1, [{"ok": True, "ttft_ms": 1.0, "tpot_ms": 1.0,
                                        "latency_ms": 2.0, "tokens": 1}], 1.0, 8)
    assert legacy["tool_attempts"] == 0 and legacy["tool_retries"] == 0
    assert legacy["tool_failed_calls"] == 0 and legacy["tool_failure_rate"] == 0.0


def test_summarize_level_tool_loop_metrics():
    def _ok(rounds: int, calls: int) -> dict:
        return {"ok": True, "ttft_ms": 100.0, "tpot_ms": 2.0, "latency_ms": 400.0,
                "tokens": 30, "rounds": rounds, "tool_calls": calls}

    results = [_ok(2, 1), _ok(3, 2), _ok(1, 0),
               {"ok": False, "err": "boom", "latency_ms": 10.0, "rounds": 2}]
    s = bench.summarize_level(2, results, 1.0, 16)
    assert s["tool_loop_requests"] == 2
    assert s["avg_rounds"] == 2.0
    assert s["avg_tool_calls"] == 1.0 and s["tool_call_requests"] == 2
    legacy = bench.summarize_level(1, [{"ok": True, "ttft_ms": 1.0, "tpot_ms": 1.0,
                                        "latency_ms": 2.0, "tokens": 1}], 1.0, 8)
    assert legacy["avg_rounds"] == 1.0 and legacy["tool_loop_requests"] == 0


def test_report_rounds_column_for_tool_loop():
    run = _fake_run("loop_tp1_cache_on", [_level(1, 100.0, 200.0)])
    run["levels"][0].update({"tool_call_requests": 8, "tool_call_rate": 1.0, "avg_tool_calls": 1.0,
                             "tool_loop_requests": 8, "avg_rounds": 2.0})
    report, summary = analyze.build_report([run])
    header = [ln for ln in report.splitlines() if ln.startswith("| tag |")][0]
    assert header.endswith("| tool calls @peak | rounds @peak |")
    row = [ln for ln in report.splitlines() if ln.startswith("| loop_tp1_cache_on |")][0]
    assert row.endswith("| 100.0% | 2.00 |")
    assert summary["runs"][0]["peak"]["avg_rounds"] == 2.0
    assert summary["runs"][0]["peak"]["tool_loop_requests"] == 8
    plain = _fake_run("plain_tp1_cache_on", [_level(1, 100.0, 200.0)])
    plain_report, _ = analyze.build_report([plain])
    assert "rounds @peak" not in plain_report


def test_report_tool_wait_column_and_delay_metadata():
    run = _fake_run("delay_tp1_cache_on", [_level(1, 100.0, 200.0)])
    run["tool_delay_ms"] = 10.0
    run["tool_delay_jitter_ms"] = 5.0
    run["tool_exec_mode"] = "sequential"
    run["levels"][0].update({"tool_call_requests": 8, "tool_call_rate": 1.0, "avg_tool_calls": 1.0,
                             "tool_loop_requests": 8, "avg_rounds": 2.0, "avg_tool_wait_ms": 55.0,
                             "avg_model_latency_ms": 200.0})
    report, summary = analyze.build_report([run])
    header = [ln for ln in report.splitlines() if ln.startswith("| tag |")][0]
    assert header.endswith("| tool calls @peak | rounds @peak | tool wait @peak |")
    row = [ln for ln in report.splitlines() if ln.startswith("| delay_tp1_cache_on |")][0]
    assert row.endswith("| 100.0% | 2.00 | 55.0 ms |")
    assert summary["runs"][0]["tool_delay_ms"] == 10.0
    assert summary["runs"][0]["tool_delay_jitter_ms"] == 5.0
    assert summary["runs"][0]["tool_exec_mode"] == "sequential"
    assert summary["runs"][0]["peak"]["avg_tool_wait_ms"] == 55.0
    plain = _fake_run("plain_tp1_cache_on", [_level(1, 100.0, 200.0)])
    plain_report, _ = analyze.build_report([plain])
    assert "tool wait @peak" not in plain_report


def test_report_tool_faults_column_and_notes():
    run = _fake_run("fault_tp1_cache_on", [_level(1, 100.0, 200.0)])
    run["tool_fail_rate"] = 0.5
    run["max_tool_retries"] = 1
    run["tool_retry_backoff_ms"] = 5.0
    run["levels"][0].update({
        "tool_call_requests": 8, "tool_call_rate": 1.0, "avg_tool_calls": 1.0,
        "tool_loop_requests": 8, "avg_rounds": 2.0,
        "tool_attempts": 8, "tool_retries": 2, "tool_failed_calls": 1,
        "tool_failed_attempts": 3, "tool_retry_rate": 0.25, "tool_failure_rate": 0.375,
    })
    report, summary = analyze.build_report([run])
    header = [ln for ln in report.splitlines() if ln.startswith("| tag |")][0]
    assert "tool faults @peak" in header
    row = [ln for ln in report.splitlines() if ln.startswith("| fault_tp1_cache_on |")][0]
    assert "1 failed / 2 retry" in row
    assert "Tool faults (fault_tp1_cache_on c=1): 1 final failed / 2 retry / 8 attempts (attempt failure 37.5%)" in report
    assert "Tool policy (fault_tp1_cache_on): fail_rate=0.5, max_tool_retries=1, retry_backoff=5.0 ms" in report
    assert summary["runs"][0]["tool_fail_rate"] == 0.5
    assert summary["runs"][0]["max_tool_retries"] == 1
    assert summary["runs"][0]["tool_retry_backoff_ms"] == 5.0
    assert summary["runs"][0]["peak"]["tool_failed_calls"] == 1
    plain = _fake_run("plain_tp1_cache_on", [_level(1, 100.0, 200.0)])
    plain_report, _ = analyze.build_report([plain])
    assert "tool faults @peak" not in plain_report and "Tool policy" not in plain_report


def test_end_to_end_mock_tool_delay_replay(tmp_path):
    port = _free_port()
    env = os.environ.copy()
    env["MOCK_PREFILL_MS"] = "1"
    env["MOCK_TOKEN_MS"] = "0"
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "tools.mock_server:app",
         "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"],
        cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    try:
        _wait_health(port)
        out = tmp_path / "tool_delay.json"
        proc = subprocess.run(
            [sys.executable, str(ROOT / "bench.py"),
             "--base-url", f"http://127.0.0.1:{port}", "--model", "mock",
             "--prompt-file", str(ROOT / "examples" / "tool_loop_delay_sample.jsonl"),
             "--max-tool-rounds", "2", "--tool-delay-ms", "10",
             "--concurrency", "1", "--num-prompts", "4", "--output-tokens", "16",
             "--warmup", "0", "--tag", "mock_tool_delay_tp1_cache_on", "--out", str(out)],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=60,
        )
        assert proc.returncode == 0, proc.stderr + proc.stdout
        data = json.loads(out.read_text(encoding="utf-8"))
        assert data["schema_version"] == "2.24"
        assert data["max_tool_rounds"] == 2 and data["tool_delay_ms"] == 10.0
        pf = data["prompt_file"]
        assert pf["records"] == 2 and pf["tool_records"] == 2
        assert pf["tool_result_records"] == 2 and pf["tool_delay_records"] == 2
        level = data["levels"][0]
        assert level["ok"] == 4 and level["fail"] == 0
        assert level["avg_rounds"] == 2.0 and level["tool_loop_requests"] == 4
        assert level["avg_tool_wait_ms"] == 55.0
        assert level["avg_model_latency_ms"] > 0
        assert level["avg_model_latency_ms"] < level["avg_tool_wait_ms"] + level["avg_model_latency_ms"]
        assert level["wall_s"] >= 0.2
        assert level["errors_sample"] == []

        report_path = tmp_path / "report.md"
        proc2 = subprocess.run(
            [sys.executable, str(ROOT / "analyze.py"), str(tmp_path),
             "--out", str(report_path), "--json-out", str(tmp_path / "summary.json")],
            cwd=ROOT, capture_output=True, text=True, timeout=30,
        )
        assert proc2.returncode == 0, proc2.stderr + proc2.stdout
        report = report_path.read_text(encoding="utf-8")
        assert "tool wait @peak" in report and "55.0 ms" in report
        summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
        assert summary["runs"][0]["tool_delay_ms"] == 10.0
        assert summary["runs"][0]["peak"]["avg_tool_wait_ms"] == 55.0
    finally:
        server.terminate()
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()


def test_end_to_end_mock_tool_delay_jitter_sequential(tmp_path):
    port = _free_port()
    env = os.environ.copy()
    env["MOCK_PREFILL_MS"] = "1"
    env["MOCK_TOKEN_MS"] = "0"
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "tools.mock_server:app",
         "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"],
        cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    try:
        _wait_health(port)
        out = tmp_path / "tool_delay_jitter.json"
        proc = subprocess.run(
            [sys.executable, str(ROOT / "bench.py"),
             "--base-url", f"http://127.0.0.1:{port}", "--model", "mock",
             "--prompt-file", str(ROOT / "examples" / "tool_loop_delay_sample.jsonl"),
             "--max-tool-rounds", "2", "--tool-delay-jitter-ms", "5",
             "--tool-exec-mode", "sequential", "--seed", "42",
             "--concurrency", "1", "--num-prompts", "4", "--output-tokens", "16",
             "--warmup", "0", "--tag", "mock_tool_jitter_tp1_cache_on", "--out", str(out)],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=60,
        )
        assert proc.returncode == 0, proc.stderr + proc.stdout
        data = json.loads(out.read_text(encoding="utf-8"))
        assert data["schema_version"] == "2.24"
        assert data["tool_delay_jitter_ms"] == 5.0
        assert data["tool_exec_mode"] == "sequential"
        assert data["tool_delay_ms"] is None
        level = data["levels"][0]
        assert level["ok"] == 4 and level["fail"] == 0
        expected = []
        for i in range(4):
            rng = random.Random(42 * 1_000_003 + i * 7919 + 17)
            expected.append(bench._tool_round_wait_ms(
                {0: {"name": "x"}}, {"x": [80, 30][i % 2]}, 0,
                jitter_ms=5, rng=rng, exec_mode="sequential"))
        assert level["avg_tool_wait_ms"] == round(sum(round(w, 1) for w in expected) / 4, 1)
        assert 25.0 <= level["avg_tool_wait_ms"] <= 85.0
        assert level["avg_model_latency_ms"] > 0
    finally:
        server.terminate()
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()


def test_end_to_end_mock_tool_failure_retry(tmp_path):
    port = _free_port()
    env = os.environ.copy()
    env["MOCK_PREFILL_MS"] = "1"
    env["MOCK_TOKEN_MS"] = "0"
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "tools.mock_server:app",
         "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"],
        cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    try:
        _wait_health(port)
        out = tmp_path / "tool_fail.json"
        proc = subprocess.run(
            [sys.executable, str(ROOT / "bench.py"),
             "--base-url", f"http://127.0.0.1:{port}", "--model", "mock",
             "--prompt-file", str(ROOT / "examples" / "tool_loop_delay_sample.jsonl"),
             "--max-tool-rounds", "2", "--tool-fail-rate", "1.0",
             "--max-tool-retries", "1", "--tool-retry-backoff-ms", "0",
             "--slo-max-tool-failed-calls", "1", "--slo-max-tool-retries", "1",
             "--slo-tool-limit", "get_weather:max_call_wait_ms=160",
             "--slo-tool-limit", "lookup_order:max_call_wait_ms=60",
             "--concurrency", "1", "--num-prompts", "4", "--output-tokens", "16",
             "--warmup", "0", "--tag", "mock_tool_fail_tp1_cache_on", "--out", str(out)],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=60,
        )
        assert proc.returncode == 0, proc.stderr + proc.stdout
        data = json.loads(out.read_text(encoding="utf-8"))
        assert data["schema_version"] == "2.24"
        assert data["tool_fail_rate"] == 1.0
        assert data["max_tool_retries"] == 1
        assert data["tool_retry_backoff_ms"] == 0.0
        assert data["slo_max_tool_failed_calls"] == 1
        assert data["slo_max_tool_retries"] == 1
        expected_tool_limits = [
            {"tool": "get_weather", "metric": "max_call_wait_ms", "limit": 160.0},
            {"tool": "lookup_order", "metric": "max_call_wait_ms", "limit": 60.0},
        ]
        assert data["slo_tool_limits"] == expected_tool_limits
        level = data["levels"][0]
        assert level["ok"] == 4 and level["fail"] == 0
        assert level["avg_rounds"] == 2.0 and level["tool_loop_requests"] == 4
        assert level["tool_attempts"] == 8 and level["tool_retries"] == 4
        assert level["tool_failed_calls"] == 4 and level["tool_failed_attempts"] == 8
        assert level["tool_failure_rate"] == 1.0 and level["tool_retry_rate"] == 0.5
        # Each call retried once with zero backoff: 2 x record delay (80/30 ms).
        assert level["avg_tool_wait_ms"] == 110.0
        assert level["slo_max_tool_failed_calls"] == 1 and level["slo_max_tool_retries"] == 1
        assert level["slo_tool_limits"] == expected_tool_limits
        assert level["slo_fail_counts"] == {}
        assert level["slo_attainment"] == 1.0 and level["goodput_rps"] > 0

        report_path = tmp_path / "report.md"
        proc2 = subprocess.run(
            [sys.executable, str(ROOT / "analyze.py"), str(tmp_path),
             "--out", str(report_path), "--json-out", str(tmp_path / "summary.json")],
            cwd=ROOT, capture_output=True, text=True, timeout=30,
        )
        assert proc2.returncode == 0, proc2.stderr + proc2.stdout
        report = report_path.read_text(encoding="utf-8")
        assert "tool faults @peak" in report
        assert "4 failed / 4 retry" in report
        assert "Tool faults (mock_tool_fail_tp1_cache_on c=1)" in report
        assert "attempt failure 100.0%" in report
        assert "Tool policy (mock_tool_fail_tp1_cache_on)" in report
        assert "tool failed calls <= 1, tool retries <= 1" in report
        assert "tool[get_weather].max_call_wait_ms <= 160 ms" in report
        assert "tool[lookup_order].max_call_wait_ms <= 60 ms" in report
        assert "Failure attribution" in report
        summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
        assert summary["runs"][0]["tool_fail_rate"] == 1.0
        assert summary["runs"][0]["max_tool_retries"] == 1
        assert summary["runs"][0]["slo_max_tool_failed_calls"] == 1
        assert summary["runs"][0]["slo_max_tool_retries"] == 1
        assert summary["runs"][0]["slo_tool_limits"] == expected_tool_limits
        assert summary["runs"][0]["peak"]["tool_failed_calls"] == 4
    finally:
        server.terminate()
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()


def test_end_to_end_mock_tool_loop_replay(tmp_path):
    port = _free_port()
    env = os.environ.copy()
    env["MOCK_PREFILL_MS"] = "1"
    env["MOCK_TOKEN_MS"] = "0"
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "tools.mock_server:app",
         "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"],
        cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    try:
        _wait_health(port)
        out = tmp_path / "tool_loop.json"
        proc = subprocess.run(
            [sys.executable, str(ROOT / "bench.py"),
             "--base-url", f"http://127.0.0.1:{port}", "--model", "mock",
             "--prompt-file", str(ROOT / "examples" / "tool_loop_sample.jsonl"),
             "--max-tool-rounds", "3",
             "--concurrency", "1", "--num-prompts", "4", "--output-tokens", "16",
             "--warmup", "0", "--tag", "mock_tool_loop_tp1_cache_on", "--out", str(out)],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=60,
        )
        assert proc.returncode == 0, proc.stderr + proc.stdout
        data = json.loads(out.read_text(encoding="utf-8"))
        assert data["schema_version"] == "2.24"
        assert data["max_tool_rounds"] == 3
        pf = data["prompt_file"]
        assert pf["records"] == 2 and pf["multi_turn_records"] == 1
        assert pf["max_tokens_overrides"] == 2 and pf["tool_records"] == 2
        assert pf["tool_result_records"] == 2
        level = data["levels"][0]
        assert level["ok"] == 4 and level["fail"] == 0
        assert level["avg_rounds"] == 2.0
        assert level["tool_loop_requests"] == 4
        assert level["tool_call_requests"] == 4 and level["tool_call_rate"] == 1.0
        assert level["avg_tool_calls"] == 1.0
        # 2 rounds per prompt: tool call round + final text round (16/24 tokens each) -> mean 40.0
        assert level["avg_output_tokens"] == 40.0
        assert level["errors_sample"] == []

        report_path = tmp_path / "report.md"
        proc2 = subprocess.run(
            [sys.executable, str(ROOT / "analyze.py"), str(tmp_path),
             "--out", str(report_path), "--json-out", str(tmp_path / "summary.json")],
            cwd=ROOT, capture_output=True, text=True, timeout=30,
        )
        assert proc2.returncode == 0, proc2.stderr + proc2.stdout
        report = report_path.read_text(encoding="utf-8")
        assert "rounds @peak" in report
        assert "| mock_tool_loop_tp1_cache_on |" in report
        summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
        assert summary["runs"][0]["max_tool_rounds"] == 3
        assert summary["runs"][0]["peak"]["avg_rounds"] == 2.0
        assert summary["runs"][0]["peak"]["tool_loop_requests"] == 4
    finally:
        server.terminate()
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()


def test_end_to_end_mock_retry_transient_failure(tmp_path):
    port = _free_port()
    env = os.environ.copy()
    env["MOCK_PREFILL_MS"] = "1"
    env["MOCK_TOKEN_MS"] = "0"
    env["MOCK_FAIL_COUNT"] = "2"
    env["MOCK_FAIL_STATUS"] = "429"
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "tools.mock_server:app",
         "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"],
        cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    try:
        _wait_health(port)
        out = tmp_path / "retry.json"
        proc = subprocess.run(
            [sys.executable, str(ROOT / "bench.py"),
             "--base-url", f"http://127.0.0.1:{port}", "--model", "mock",
             "--max-retries", "2", "--retry-backoff-ms", "1", "--retry-backoff-max-ms", "5",
             "--concurrency", "1", "--num-prompts", "4", "--output-tokens", "8",
             "--warmup", "0", "--tag", "mock_tp1_cache_on", "--out", str(out)],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=60,
        )
        assert proc.returncode == 0, proc.stderr + proc.stdout
        data = json.loads(out.read_text(encoding="utf-8"))
        assert data["schema_version"] == "2.24"
        assert data["max_retries"] == 2
        assert data["retry_backoff_ms"] == 1.0 and data["retry_backoff_max_ms"] == 5.0
        level = data["levels"][0]
        assert level["ok"] == 4 and level["fail"] == 0
        assert level["error_kinds"] == {}
        assert level["retried_requests"] == 1
        assert level["total_retries"] == 2
        assert level["retry_rate"] == 0.25 and level["avg_retries"] == 0.5

        report_path = tmp_path / "report.md"
        proc2 = subprocess.run(
            [sys.executable, str(ROOT / "analyze.py"), str(tmp_path),
             "--out", str(report_path), "--json-out", str(tmp_path / "summary.json")],
            cwd=ROOT, capture_output=True, text=True, timeout=30,
        )
        assert proc2.returncode == 0, proc2.stderr + proc2.stdout
        report = report_path.read_text(encoding="utf-8")
        assert "retries @peak" in report and "1 req / 2 retry" in report
        assert "Retry policy (mock_tp1_cache_on): max_retries=2" in report
        summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
        run = summary["runs"][0]
        assert run["max_retries"] == 2 and run["retry_backoff_ms"] == 1.0
        assert run["peak"]["total_retries"] == 2
    finally:
        server.terminate()
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()


def test_end_to_end_mock_retry_exhausted_error_kinds(tmp_path):
    port = _free_port()
    env = os.environ.copy()
    env["MOCK_PREFILL_MS"] = "1"
    env["MOCK_TOKEN_MS"] = "0"
    env["MOCK_FAIL_COUNT"] = "100"
    env["MOCK_FAIL_STATUS"] = "503"
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "tools.mock_server:app",
         "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"],
        cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    try:
        _wait_health(port)
        out = tmp_path / "retry_fail.json"
        proc = subprocess.run(
            [sys.executable, str(ROOT / "bench.py"),
             "--base-url", f"http://127.0.0.1:{port}", "--model", "mock",
             "--max-retries", "1", "--retry-backoff-ms", "1", "--retry-backoff-max-ms", "5",
             "--concurrency", "1", "--num-prompts", "2", "--output-tokens", "8",
             "--warmup", "0", "--tag", "mock_tp1_cache_on", "--out", str(out)],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=60,
        )
        assert proc.returncode == 1
        data = json.loads(out.read_text(encoding="utf-8"))
        level = data["levels"][0]
        assert level["ok"] == 0 and level["fail"] == 2
        assert level["error_kinds"] == {"http_5xx": 2}
        assert level["retried_requests"] == 2 and level["total_retries"] == 2
        assert all("HTTP 503" in e for e in level["errors_sample"])
    finally:
        server.terminate()
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()

def test_end_to_end_mock_strict_stream_truncation(tmp_path):
    def start_server(truncate_count: str):
        port = _free_port()
        env = os.environ.copy()
        env["MOCK_PREFILL_MS"] = "1"
        env["MOCK_TOKEN_MS"] = "0"
        env["MOCK_TRUNCATE_COUNT"] = truncate_count
        proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "tools.mock_server:app",
             "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"],
            cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        _wait_health(port)
        return proc, port, env

    def stop_server(proc):
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()

    server, port, env = start_server("1")
    try:
        strict_out = tmp_path / "strict.json"
        proc = subprocess.run(
            [sys.executable, str(ROOT / "bench.py"),
             "--base-url", f"http://127.0.0.1:{port}", "--model", "mock",
             "--strict-stream", "--concurrency", "1", "--num-prompts", "4",
             "--output-tokens", "8", "--warmup", "0",
             "--tag", "mock_tp1_cache_on", "--out", str(strict_out)],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=60,
        )
        assert proc.returncode == 0, proc.stderr + proc.stdout
        strict_data = json.loads(strict_out.read_text(encoding="utf-8"))
        assert strict_data["schema_version"] == "2.24"
        assert strict_data["strict_stream"] is True
        strict_level = strict_data["levels"][0]
        assert strict_level["ok"] == 3 and strict_level["fail"] == 1
        assert strict_level["error_kinds"] == {"truncated": 1}
        assert strict_level["truncated_requests"] == 1
        assert strict_level["truncated_rate"] == 0.25
    finally:
        stop_server(server)

    server, port, env = start_server("1")
    try:
        lenient_out = tmp_path / "lenient.json"
        proc2 = subprocess.run(
            [sys.executable, str(ROOT / "bench.py"),
             "--base-url", f"http://127.0.0.1:{port}", "--model", "mock",
             "--concurrency", "1", "--num-prompts", "4",
             "--output-tokens", "8", "--warmup", "0",
             "--tag", "mock_tp1_cache_off", "--out", str(lenient_out)],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=60,
        )
        assert proc2.returncode == 0, proc2.stderr + proc2.stdout
        lenient_data = json.loads(lenient_out.read_text(encoding="utf-8"))
        assert lenient_data["strict_stream"] is False
        lenient_level = lenient_data["levels"][0]
        assert lenient_level["ok"] == 4 and lenient_level["fail"] == 0
        assert lenient_level["error_kinds"] == {}
        assert lenient_level["truncated_requests"] == 1
        assert lenient_level["truncated_rate"] == 0.25
    finally:
        stop_server(server)

    report_path = tmp_path / "report.md"
    proc3 = subprocess.run(
        [sys.executable, str(ROOT / "analyze.py"), str(tmp_path),
         "--out", str(report_path), "--json-out", str(tmp_path / "summary.json")],
        cwd=ROOT, capture_output=True, text=True, timeout=30,
    )
    assert proc3.returncode == 0, proc3.stderr + proc3.stdout
    report = report_path.read_text(encoding="utf-8")
    assert "truncated @peak" in report
    assert "Failure kinds (mock_tp1_cache_on c=1): truncated=1" in report
    assert "Truncated streams (mock_tp1_cache_on c=1): 1/4 (25.0%)" in report
    assert "Truncated streams (mock_tp1_cache_off c=1): 1/4 (25.0%)" in report
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    by_tag = {row["tag"]: row for row in summary["runs"]}
    assert by_tag["mock_tp1_cache_on"]["strict_stream"] is True
    assert by_tag["mock_tp1_cache_on"]["truncated_breakdown"][0]["truncated_requests"] == 1
    assert by_tag["mock_tp1_cache_off"]["strict_stream"] is False

def test_end_to_end_mock_itl_samples(tmp_path):
    port = _free_port()
    env = os.environ.copy()
    env["MOCK_PREFILL_MS"] = "1"
    env["MOCK_TOKEN_MS"] = "12"
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "tools.mock_server:app",
         "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"],
        cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    try:
        _wait_health(port)
        out = tmp_path / "itl.json"
        proc = subprocess.run(
            [sys.executable, str(ROOT / "bench.py"),
             "--base-url", f"http://127.0.0.1:{port}", "--model", "mock",
             "--concurrency", "1", "--num-prompts", "2", "--output-tokens", "5",
             "--warmup", "0", "--slo-itl-p95-ms", "100000",
             "--tag", "mock_tp1_cache_on", "--out", str(out)],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=60,
        )
        assert proc.returncode == 0, proc.stderr + proc.stdout
        data = json.loads(out.read_text(encoding="utf-8"))
        assert data["schema_version"] == "2.24"
        level = data["levels"][0]
        assert level["ok"] == 2 and level["fail"] == 0
        assert level["itl_sample_count"] == 8
        assert level["itl_p50_ms"] > 0
        assert level["itl_p95_ms"] >= level["itl_p50_ms"]
        assert level["itl_max_ms"] >= level["itl_p95_ms"]
        assert level["avg_itl_ms"] > 0
        assert data["slo_itl_p95_ms"] == 100000.0
        assert level["slo_itl_p95_ms"] == 100000.0
        assert level["slo_attainment"] == 1.0 and level["goodput_rps"] > 0

        report_path = tmp_path / "report.md"
        proc2 = subprocess.run(
            [sys.executable, str(ROOT / "analyze.py"), str(tmp_path),
             "--out", str(report_path), "--json-out", str(tmp_path / "summary.json")],
            cwd=ROOT, capture_output=True, text=True, timeout=30,
        )
        assert proc2.returncode == 0, proc2.stderr + proc2.stdout
        report = report_path.read_text(encoding="utf-8")
        assert "ITL p95 @peak" in report
        assert "ITL p95 <= 100000 ms" in report
        summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
        assert summary["runs"][0]["slo_itl_p95_ms"] == 100000.0
        assert summary["runs"][0]["peak"]["itl_sample_count"] == 8
        assert summary["runs"][0]["peak"]["itl_p95_ms"] is not None
    finally:
        server.terminate()
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()


def test_load_prompt_file_tool_policies_validation(tmp_path):
    tool = {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}
    path = tmp_path / "policies.jsonl"
    rec = {
        "id": "p1", "prompt": "weather?", "tools": [tool],
        "tool_policies": {"get_weather": {"fail_rate": 0.25, "timeout_ms": 50}},
    }
    path.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    loaded, meta = bench.load_prompt_file(path)
    assert meta["tool_policy_records"] == 1
    assert loaded[0]["tool_policies"] == {"get_weather": {"fail_rate": 0.25, "timeout_ms": 50.0}}
    ns = argparse.Namespace(prompt_records=loaded, output_tokens=32)
    spec = bench.request_for_index(ns, 0)
    assert spec["tool_policies"] == loaded[0]["tool_policies"]
    synthetic = bench.request_for_index(argparse.Namespace(
        output_tokens=16, input_tokens=64, seed=1, prompt_mode="shared", prompt_style="words",
    ), 0)
    assert synthetic["tool_policies"] is None

    for bad in (
        {"prompt": "x", "tool_policies": {"a": {"timeout_ms": 10}}},
        {"prompt": "x", "tools": [tool], "tool_policies": "bad"},
        {"prompt": "x", "tools": [tool], "tool_policies": {"": {"timeout_ms": 10}}},
        {"prompt": "x", "tools": [tool], "tool_policies": {"a": []}},
        {"prompt": "x", "tools": [tool], "tool_policies": {"a": {"timeout": 10}}},
        {"prompt": "x", "tools": [tool], "tool_policies": {"a": {"fail_rate": 1.2}}},
        {"prompt": "x", "tools": [tool], "tool_policies": {"a": {"fail_rate": True}}},
        {"prompt": "x", "tools": [tool], "tool_policies": {"a": {"timeout_ms": -1}}},
        {"prompt": "x", "tools": [tool], "tool_policies": {"a": {"timeout_ms": "10"}}},
    ):
        badpath = tmp_path / "bad_policy.jsonl"
        badpath.write_text(json.dumps(bad) + "\n", encoding="utf-8")
        with pytest.raises(ValueError):
            bench.load_prompt_file(badpath)


def test_simulate_tool_round_timeout_and_per_tool_policy():
    calls = {0: {"name": "a", "arguments": "{}"},
             1: {"name": "b", "arguments": "{}"},
             2: {"name": "c", "arguments": "{}"}}
    plan = bench._simulate_tool_round(
        calls, {"a": 80, "b": 30, "c": 50}, 0,
        fail_rate=1.0, max_retries=1, retry_backoff_ms=0,
        timeout_ms=100, tool_policies={"a": {"timeout_ms": 50}, "b": {"fail_rate": 0.0}},
    )
    assert plan["outcomes"][0]["kind"] == "timeout" and plan["outcomes"][0]["timed_out"] is True
    assert plan["outcomes"][0]["attempts"] == 2 and plan["outcomes"][0]["wait_ms"] == 100.0
    assert plan["outcomes"][1]["kind"] is None and plan["outcomes"][1]["failed"] is False
    assert plan["outcomes"][1]["attempts"] == 1 and plan["outcomes"][1]["wait_ms"] == 30.0
    assert plan["outcomes"][2]["kind"] == "failed" and plan["outcomes"][2]["timed_out"] is False
    assert plan["outcomes"][2]["attempts"] == 2 and plan["outcomes"][2]["wait_ms"] == 100.0
    assert plan["attempts"] == 5 and plan["retries"] == 2
    assert plan["failed_attempts"] == 4 and plan["failed_calls"] == 2
    assert plan["timeout_attempts"] == 2 and plan["timeout_calls"] == 1
    assert plan["wait_ms"] == 100.0
    sequential = bench._simulate_tool_round(
        calls, {"a": 80, "b": 30, "c": 50}, 0, exec_mode="sequential",
        fail_rate=1.0, max_retries=1, retry_backoff_ms=0,
        timeout_ms=100, tool_policies={"a": {"timeout_ms": 50}, "b": {"fail_rate": 0.0}},
    )
    assert sequential["wait_ms"] == 230.0

    # timeout_ms=0 in a per-tool policy disables the global timeout for that tool.
    disabled = bench._simulate_tool_round(
        {0: {"name": "a", "arguments": "{}"}}, {"a": 80}, 0,
        fail_rate=0.0, timeout_ms=10, tool_policies={"a": {"timeout_ms": 0}},
    )
    assert disabled["attempts"] == 1 and disabled["failed_calls"] == 0
    assert disabled["timeout_attempts"] == 0 and disabled["wait_ms"] == 80.0

    # Per-tool fail_rate works even when the global fail_rate is 0.
    per_tool_fail = bench._simulate_tool_round(
        {0: {"name": "a", "arguments": "{}"}}, {"a": 10}, 0,
        fail_rate=0.0, max_retries=0, tool_policies={"a": {"fail_rate": 1.0}},
        failure_rng=random.Random(3),
    )
    assert per_tool_fail["failed_calls"] == 1 and per_tool_fail["timeout_calls"] == 0
    assert per_tool_fail["outcomes"][0]["kind"] == "failed"


def test_one_request_tool_timeout_feeds_timeout_error(monkeypatch):
    tool_messages: list[tuple[str, str]] = []

    async def fake_stream(session, url, payload, headers, timeout_s, t0, round_idx):
        if round_idx == 1:
            return {
                "ok": True, "ttft_ms": 5.0, "chunks": 3, "usage_tokens": 3,
                "usage_prompt_tokens": 4, "content": "", "finish_reason": "tool_calls",
                "tool_calls": {0: {"id": "call_1", "name": "echo", "arguments": "{}"}},
                "stream_complete": True, "itl_ms": [10.0, 20.0],
            }
        last = payload["messages"][-1]
        tool_messages.append((str(last.get("role")), str(last.get("content"))))
        return {
            "ok": True, "ttft_ms": 12.0, "chunks": 2, "usage_tokens": 2,
            "usage_prompt_tokens": 4, "content": "ok", "finish_reason": "stop",
            "tool_calls": {}, "stream_complete": True, "itl_ms": [30.0],
        }

    monkeypatch.setattr(bench, "_stream_round", fake_stream)
    res = asyncio.run(bench.one_request(
        None, "http://example", "m", "hi", 4, 5.0,
        tools=[{"type": "function", "function": {"name": "echo", "parameters": {}}}],
        tool_results={"echo": '{"ok":true}'},
        max_tool_rounds=2, tool_delay_ms=80.0, tool_timeout_ms=50.0,
        max_tool_retries=1, tool_retry_backoff_ms=0.0,
    ))
    assert res["ok"] is True and res["rounds"] == 2
    assert tool_messages == [("tool", bench.DEFAULT_TOOL_TIMEOUT_ERROR)]
    assert bench.DEFAULT_TOOL_TIMEOUT_ERROR == '{"error":"tool_timeout"}'
    assert res["tool_attempts"] == 2 and res["tool_retries"] == 1
    assert res["tool_failed_calls"] == 1 and res["tool_failed_attempts"] == 2
    assert res["tool_timeout_attempts"] == 2 and res["tool_timeout_calls"] == 1
    assert res["tool_wait_ms"] == 100.0


def test_summarize_and_report_tool_timeout_metrics():
    results = [
        {"ok": True, "ttft_ms": 10.0, "tpot_ms": 1.0, "latency_ms": 150.0, "tokens": 5,
         "tool_calls": 1, "tool_attempts": 3, "tool_retries": 1,
         "tool_failed_calls": 1, "tool_failed_attempts": 1,
         "tool_timeout_attempts": 1, "tool_timeout_calls": 1},
        {"ok": True, "ttft_ms": 10.0, "tpot_ms": 1.0, "latency_ms": 140.0, "tokens": 5,
         "tool_calls": 1, "tool_attempts": 0, "tool_retries": 0,
         "tool_failed_calls": 0, "tool_failed_attempts": 0,
         "tool_timeout_attempts": 0, "tool_timeout_calls": 0},
    ]
    s = bench.summarize_level(1, results, 1.0, 8)
    assert s["tool_timeout_attempts"] == 1 and s["tool_timeout_calls"] == 1
    assert s["tool_timeout_rate"] == 0.3333
    legacy = bench.summarize_level(1, [{"ok": True, "ttft_ms": 1.0, "tpot_ms": 1.0,
                                        "latency_ms": 2.0, "tokens": 1}], 1.0, 8)
    assert legacy["tool_timeout_attempts"] == 0 and legacy["tool_timeout_rate"] == 0.0

    run = _fake_run("timeout_tp1_cache_on", [s])
    run["tool_timeout_ms"] = 50.0
    run["max_tool_retries"] = 1
    report, summary = analyze.build_report([run])
    assert "1 failed (1 timeout) / 1 retry" in report
    assert "Tool faults (timeout_tp1_cache_on c=1): 1 final failed / 1 retry / 3 attempts" in report
    assert "1 timeout calls, timeout 33.3%" in report
    assert "timeout_ms=50" in report
    assert summary["runs"][0]["tool_timeout_ms"] == 50.0
    assert summary["runs"][0]["peak"]["tool_timeout_rate"] == 0.3333


def test_gate_tool_timeout_rate_check(tmp_path):
    def _with_timeout(failure, retry, timeout, attempts=12):
        run = _fake_run("tool_timeout", [_level(1, 100.0, 200.0)])
        run["levels"][0].update({
            "tool_attempts": attempts,
            "tool_retries": int(round(attempts * retry)),
            "tool_failed_calls": 0,
            "tool_failed_attempts": int(round(attempts * failure)),
            "tool_failure_rate": failure,
            "tool_retry_rate": retry,
            "tool_timeout_rate": timeout,
            "avg_tool_wait_ms": 50.0,
        })
        return run

    base = _with_timeout(0.125, 0.0625, 0.125)
    cand = _with_timeout(0.25, 0.125, 0.25)
    ok = gate.evaluate_gate(base, cand, max_tool_timeout_rate=0.3)
    assert ok["passed"] is True and ok["schema_version"] == "1.10"
    assert ok["thresholds"]["max_tool_timeout_rate"] == 0.3
    md = gate.render_markdown(ok)
    assert "candidate tool timeout rate <= 30.00%" in md
    assert "| c=1 | tool timeout rate | 12.50% | 25.00% | +12.50pp | 30.00% max | PASS |" in md

    bad = _with_timeout(0.5, 0.25, 0.6)
    res = gate.evaluate_gate(base, bad, max_tool_timeout_rate=0.3)
    assert res["passed"] is False
    assert {f["metric"] for f in res["failures"]} == {"tool_timeout_rate"}
    assert "tool timeout rate: 60.00% > allowed 30.00%" in gate.render_markdown(res)

    legacy = _fake_run("tool_fail", [_level(1, 100.0, 200.0)])
    legacy["levels"][0].update({"tool_attempts": 8, "tool_failure_rate": 0.0, "tool_retry_rate": 0.0})
    missing = gate.evaluate_gate(legacy, legacy, max_tool_timeout_rate=0.3)
    assert missing["passed"] is False
    assert any("candidate tool_timeout_rate is missing (run bench.py v0.22+" in f["detail"] for f in missing["failures"])

    no_tools = _with_timeout(0.0, 0.0, 0.0, attempts=0)
    zero = gate.evaluate_gate(base, no_tools, max_tool_timeout_rate=0.3)
    assert zero["passed"] is False
    assert any("tool_attempts is 0" in f["detail"] for f in zero["failures"])

    base_path = tmp_path / "base.json"
    cand_path = tmp_path / "cand.json"
    base_path.write_text(json.dumps(base), encoding="utf-8")
    cand_path.write_text(json.dumps(cand), encoding="utf-8")
    out_json = tmp_path / "gate.json"
    rc = gate.main([
        "--baseline", str(base_path), "--candidate", str(cand_path),
        "--max-tool-timeout-rate", "0.3", "--json-out", str(out_json),
    ])
    assert rc == 0
    saved = json.loads(out_json.read_text(encoding="utf-8"))
    assert saved["schema_version"] == "1.10"
    assert saved["thresholds"]["max_tool_timeout_rate"] == 0.3


def test_end_to_end_mock_tool_timeout_policy(tmp_path):
    port = _free_port()
    env = os.environ.copy()
    env["MOCK_PREFILL_MS"] = "1"
    env["MOCK_TOKEN_MS"] = "0"
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "tools.mock_server:app",
         "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"],
        cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    try:
        _wait_health(port)
        out = tmp_path / "tool_timeout.json"
        proc = subprocess.run(
            [sys.executable, str(ROOT / "bench.py"),
             "--base-url", f"http://127.0.0.1:{port}", "--model", "mock",
             "--prompt-file", str(ROOT / "examples" / "tool_timeout_policy_sample.jsonl"),
             "--max-tool-rounds", "2", "--tool-timeout-ms", "100",
             "--max-tool-retries", "1", "--tool-retry-backoff-ms", "0",
             "--concurrency", "1", "--num-prompts", "4", "--output-tokens", "16",
             "--warmup", "0", "--tag", "mock_tool_timeout_tp1_cache_on", "--out", str(out)],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=60,
        )
        assert proc.returncode == 0, proc.stderr + proc.stdout
        data = json.loads(out.read_text(encoding="utf-8"))
        assert data["schema_version"] == "2.24"
        assert data["tool_timeout_ms"] == 100.0
        assert data["tool_fail_rate"] == 0.0 and data["max_tool_retries"] == 1
        assert data["prompt_file"]["tool_policy_records"] == 2
        level = data["levels"][0]
        assert level["ok"] == 4 and level["fail"] == 0
        assert level["tool_attempts"] == 6 and level["tool_retries"] == 2
        assert level["tool_failed_calls"] == 2 and level["tool_failed_attempts"] == 4
        assert level["tool_timeout_attempts"] == 4 and level["tool_timeout_calls"] == 2
        assert level["tool_retry_rate"] == 0.3333
        assert level["tool_failure_rate"] == 0.6667
        assert level["tool_timeout_rate"] == 0.6667
        assert level["avg_tool_wait_ms"] == 65.0

        report_path = tmp_path / "report.md"
        proc2 = subprocess.run(
            [sys.executable, str(ROOT / "analyze.py"), str(tmp_path),
             "--out", str(report_path), "--json-out", str(tmp_path / "summary.json")],
            cwd=ROOT, capture_output=True, text=True, timeout=30,
        )
        assert proc2.returncode == 0, proc2.stderr + proc2.stdout
        report = report_path.read_text(encoding="utf-8")
        assert "2 failed (2 timeout) / 2 retry" in report
        assert "Tool faults (mock_tool_timeout_tp1_cache_on c=1): 2 final failed / 2 retry / 6 attempts (attempt failure 66.7%, 2 timeout calls, timeout 66.7%)" in report
        assert "2 timeout calls, timeout 66.7%" in report
        assert "Tool policy (mock_tool_timeout_tp1_cache_on): fail_rate=0, max_tool_retries=1, retry_backoff=0.0 ms, timeout_ms=100" in report
        summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
        assert summary["runs"][0]["tool_timeout_ms"] == 100.0
        assert summary["runs"][0]["peak"]["tool_timeout_rate"] == 0.6667

        gate_json = tmp_path / "gate.json"
        proc3 = subprocess.run(
            [sys.executable, str(ROOT / "gate.py"),
             "--baseline", str(out), "--candidate", str(out),
             "--max-tool-timeout-rate", "0.7", "--max-tool-failure-rate", "0.7",
             "--max-tool-retry-rate", "0.5", "--max-tool-wait-increase-pct", "0",
             "--json-out", str(gate_json)],
            cwd=ROOT, capture_output=True, text=True, timeout=30,
        )
        assert proc3.returncode == 0, proc3.stderr + proc3.stdout
        saved = json.loads(gate_json.read_text(encoding="utf-8"))
        assert saved["schema_version"] == "1.10"
        assert saved["thresholds"]["max_tool_timeout_rate"] == 0.7
        assert saved["passed"] is True
    finally:
        server.terminate()
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()

def test_load_prompt_file_tool_retry_policy_validation(tmp_path):
    tool = {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}
    path = tmp_path / "retry_policies.jsonl"
    rec = {
        "id": "p1", "prompt": "weather?", "tools": [tool],
        "tool_policies": {"get_weather": {"max_retries": 2, "retry_backoff_ms": 25}},
    }
    path.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    loaded, meta = bench.load_prompt_file(path)
    assert meta["tool_policy_records"] == 1 and meta["tool_policy_rules"] == 1
    assert meta["tool_policy_keys"] == {
        "fail_rate": 0, "timeout_ms": 0, "deadline_ms": 0, "max_retries": 1, "retry_backoff_ms": 1,
        "retry_backoff_mode": 0, "retry_backoff_max_ms": 0,
    }
    assert loaded[0]["tool_policies"] == {"get_weather": {"max_retries": 2, "retry_backoff_ms": 25.0}}
    assert isinstance(loaded[0]["tool_policies"]["get_weather"]["max_retries"], int)

    for bad in (
        {"prompt": "x", "tools": [tool], "tool_policies": {"a": {"max_retries": -1}}},
        {"prompt": "x", "tools": [tool], "tool_policies": {"a": {"max_retries": True}}},
        {"prompt": "x", "tools": [tool], "tool_policies": {"a": {"max_retries": 1.5}}},
        {"prompt": "x", "tools": [tool], "tool_policies": {"a": {"max_retries": "2"}}},
        {"prompt": "x", "tools": [tool], "tool_policies": {"a": {"retry_backoff_ms": -1}}},
        {"prompt": "x", "tools": [tool], "tool_policies": {"a": {"retry_backoff_ms": True}}},
        {"prompt": "x", "tools": [tool], "tool_policies": {"a": {"retry_backoff_ms": "5"}}},
    ):
        badpath = tmp_path / "bad_retry_policy.jsonl"
        badpath.write_text(json.dumps(bad) + "\n", encoding="utf-8")
        with pytest.raises(ValueError):
            bench.load_prompt_file(badpath)


def test_simulate_tool_round_per_tool_retry_policy():
    calls = {0: {"name": "a", "arguments": "{}"},
             1: {"name": "b", "arguments": "{}"},
             2: {"name": "c", "arguments": "{}"}}
    plan = bench._simulate_tool_round(
        calls, {"a": 10, "b": 20, "c": 30}, 0,
        fail_rate=1.0, max_retries=2, retry_backoff_ms=5,
        tool_policies={
            "a": {"max_retries": 0, "retry_backoff_ms": 0},
            "b": {"max_retries": 2, "retry_backoff_ms": 25},
            "c": {"max_retries": 1},
        },
    )
    assert plan["outcomes"][0]["attempts"] == 1 and plan["outcomes"][0]["wait_ms"] == 10.0
    assert plan["outcomes"][0]["max_retries"] == 0 and plan["outcomes"][0]["retry_backoff_ms"] == 0.0
    assert plan["outcomes"][1]["attempts"] == 3 and plan["outcomes"][1]["wait_ms"] == 110.0
    assert plan["outcomes"][1]["max_retries"] == 2 and plan["outcomes"][1]["retry_backoff_ms"] == 25.0
    assert plan["outcomes"][2]["attempts"] == 2 and plan["outcomes"][2]["wait_ms"] == 65.0
    assert plan["outcomes"][2]["max_retries"] == 1 and plan["outcomes"][2]["retry_backoff_ms"] == 5.0
    assert plan["attempts"] == 6 and plan["retries"] == 3
    assert plan["failed_attempts"] == 6 and plan["failed_calls"] == 3
    assert plan["wait_ms"] == 110.0
    sequential = bench._simulate_tool_round(
        calls, {"a": 10, "b": 20, "c": 30}, 0, exec_mode="sequential",
        fail_rate=1.0, max_retries=2, retry_backoff_ms=5,
        tool_policies={
            "a": {"max_retries": 0, "retry_backoff_ms": 0},
            "b": {"max_retries": 2, "retry_backoff_ms": 25},
            "c": {"max_retries": 1},
        },
    )
    assert sequential["wait_ms"] == 185.0

    # Per-tool retry and backoff also apply to timeout failures.
    timeout_retry = bench._simulate_tool_round(
        {0: {"name": "a", "arguments": "{}"}}, {"a": 80}, 0,
        fail_rate=0.0, timeout_ms=50, max_retries=0, retry_backoff_ms=0,
        tool_policies={"a": {"max_retries": 2, "retry_backoff_ms": 10}},
    )
    assert timeout_retry["outcomes"][0]["kind"] == "timeout"
    assert timeout_retry["outcomes"][0]["attempts"] == 3
    assert timeout_retry["outcomes"][0]["wait_ms"] == 170.0
    assert timeout_retry["timeout_attempts"] == 3 and timeout_retry["timeout_calls"] == 1


def test_one_request_per_tool_retry_policy(monkeypatch):
    async def fake_stream(session, url, payload, headers, timeout_s, t0, round_idx):
        if round_idx == 1:
            return {
                "ok": True, "ttft_ms": 5.0, "chunks": 3, "usage_tokens": 3,
                "usage_prompt_tokens": 4, "content": "", "finish_reason": "tool_calls",
                "tool_calls": {0: {"id": "call_1", "name": "get_weather", "arguments": "{}"}},
                "stream_complete": True, "itl_ms": [10.0, 20.0],
            }
        return {
            "ok": True, "ttft_ms": 12.0, "chunks": 2, "usage_tokens": 2,
            "usage_prompt_tokens": 4, "content": "ok", "finish_reason": "stop",
            "tool_calls": {}, "stream_complete": True, "itl_ms": [30.0],
        }

    monkeypatch.setattr(bench, "_stream_round", fake_stream)
    res = asyncio.run(bench.one_request(
        None, "http://example", "m", "hi", 4, 5.0,
        tools=[{"type": "function", "function": {"name": "get_weather", "parameters": {}}}],
        max_tool_rounds=2, tool_fail_rate=1.0, max_tool_retries=3,
        tool_retry_backoff_ms=0.0,
        tool_policies={"get_weather": {"max_retries": 1, "retry_backoff_ms": 0}},
    ))
    assert res["ok"] is True and res["rounds"] == 2
    assert res["tool_attempts"] == 2 and res["tool_retries"] == 1
    assert res["tool_failed_calls"] == 1 and res["tool_failed_attempts"] == 2

    disabled = asyncio.run(bench.one_request(
        None, "http://example", "m", "hi", 4, 5.0,
        tools=[{"type": "function", "function": {"name": "get_weather", "parameters": {}}}],
        max_tool_rounds=2, tool_fail_rate=1.0, max_tool_retries=3,
        tool_retry_backoff_ms=0.0, tool_policies={"get_weather": {"max_retries": 0}},
    ))
    assert disabled["tool_attempts"] == 1 and disabled["tool_retries"] == 0
    assert disabled["tool_failed_calls"] == 1


def test_report_per_tool_policy_summary_note():
    run = _fake_run("retry_policy_tp1_cache_on", [_level(1, 100.0, 200.0)])
    run["prompt_file"] = {
        "type": "jsonl", "name": "tool_retry_policy_sample.jsonl", "records": 2,
        "tool_records": 2, "tool_policy_records": 2, "tool_policy_rules": 2,
        "tool_policy_keys": {
            "fail_rate": 2, "timeout_ms": 0, "deadline_ms": 0, "max_retries": 2, "retry_backoff_ms": 1,
            "retry_backoff_mode": 0, "retry_backoff_max_ms": 0,
        },
    }
    report, summary = analyze.build_report([run])
    assert (
        "- Per-tool policies (retry_policy_tp1_cache_on): 2 rule(s) across 2 record(s) "
        "(fail_rate=2, max_retries=2, retry_backoff_ms=1)"
    ) in report
    assert summary["runs"][0]["prompt_file"]["tool_policy_rules"] == 2


def test_end_to_end_mock_tool_retry_policy(tmp_path):
    port = _free_port()
    env = os.environ.copy()
    env["MOCK_PREFILL_MS"] = "1"
    env["MOCK_TOKEN_MS"] = "0"
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "tools.mock_server:app",
         "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"],
        cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    try:
        _wait_health(port)
        out = tmp_path / "tool_retry_policy.json"
        proc = subprocess.run(
            [sys.executable, str(ROOT / "bench.py"),
             "--base-url", f"http://127.0.0.1:{port}", "--model", "mock",
             "--prompt-file", str(ROOT / "examples" / "tool_retry_policy_sample.jsonl"),
             "--max-tool-rounds", "2", "--max-tool-retries", "2",
             "--tool-retry-backoff-ms", "5",
             "--concurrency", "1", "--num-prompts", "4", "--output-tokens", "16",
             "--warmup", "0", "--tag", "mock_tool_retry_policy_tp1_cache_on", "--out", str(out)],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=60,
        )
        assert proc.returncode == 0, proc.stderr + proc.stdout
        data = json.loads(out.read_text(encoding="utf-8"))
        assert data["schema_version"] == "2.24"
        assert data["max_tool_retries"] == 2 and data["tool_retry_backoff_ms"] == 5.0
        assert data["prompt_file"]["tool_policy_records"] == 2
        assert data["prompt_file"]["tool_policy_rules"] == 2
        assert data["prompt_file"]["tool_policy_keys"] == {
            "fail_rate": 2, "timeout_ms": 0, "deadline_ms": 0, "max_retries": 2, "retry_backoff_ms": 1,
            "retry_backoff_mode": 0, "retry_backoff_max_ms": 0,
        }
        level = data["levels"][0]
        assert level["ok"] == 4 and level["fail"] == 0
        assert level["tool_attempts"] == 8 and level["tool_retries"] == 4
        assert level["tool_failed_calls"] == 4 and level["tool_failed_attempts"] == 8
        assert level["tool_retry_rate"] == 0.5 and level["tool_failure_rate"] == 1.0
        assert level["avg_tool_wait_ms"] == 50.0

        report_path = tmp_path / "report.md"
        proc2 = subprocess.run(
            [sys.executable, str(ROOT / "analyze.py"), str(tmp_path),
             "--out", str(report_path), "--json-out", str(tmp_path / "summary.json")],
            cwd=ROOT, capture_output=True, text=True, timeout=30,
        )
        assert proc2.returncode == 0, proc2.stderr + proc2.stdout
        report = report_path.read_text(encoding="utf-8")
        assert "4 failed / 4 retry" in report
        assert "Tool faults (mock_tool_retry_policy_tp1_cache_on c=1): 4 final failed / 4 retry / 8 attempts" in report
        assert "Per-tool policies (mock_tool_retry_policy_tp1_cache_on): 2 rule(s) across 2 record(s) (fail_rate=2, max_retries=2, retry_backoff_ms=1)" in report
        summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
        assert summary["runs"][0]["peak"]["tool_retry_rate"] == 0.5
        assert summary["runs"][0]["peak"]["avg_tool_wait_ms"] == 50.0

        gate_json = tmp_path / "gate.json"
        proc3 = subprocess.run(
            [sys.executable, str(ROOT / "gate.py"),
             "--baseline", str(out), "--candidate", str(out),
             "--max-tool-failure-rate", "1.0", "--max-tool-retry-rate", "0.5",
             "--max-tool-wait-increase-pct", "0",
             "--json-out", str(gate_json)],
            cwd=ROOT, capture_output=True, text=True, timeout=30,
        )
        assert proc3.returncode == 0, proc3.stderr + proc3.stdout
        saved = json.loads(gate_json.read_text(encoding="utf-8"))
        assert saved["schema_version"] == "1.10" and saved["passed"] is True
    finally:
        server.terminate()
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()

def test_load_prompt_file_tool_backoff_mode_validation(tmp_path):
    tool = {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}
    path = tmp_path / "backoff_policies.jsonl"
    rec = {
        "id": "p1", "prompt": "weather?", "tools": [tool],
        "tool_policies": {"get_weather": {
            "retry_backoff_mode": "exponential", "retry_backoff_max_ms": 25,
        }},
    }
    path.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    loaded, meta = bench.load_prompt_file(path)
    assert meta["tool_policy_records"] == 1 and meta["tool_policy_rules"] == 1
    assert meta["tool_policy_keys"] == {
        "fail_rate": 0, "timeout_ms": 0, "deadline_ms": 0, "max_retries": 0, "retry_backoff_ms": 0,
        "retry_backoff_mode": 1, "retry_backoff_max_ms": 1,
    }
    assert loaded[0]["tool_policies"] == {
        "get_weather": {"retry_backoff_mode": "exponential", "retry_backoff_max_ms": 25.0},
    }

    for bad in (
        {"prompt": "x", "tools": [tool], "tool_policies": {"a": {"retry_backoff_mode": "linear"}}},
        {"prompt": "x", "tools": [tool], "tool_policies": {"a": {"retry_backoff_mode": ""}}},
        {"prompt": "x", "tools": [tool], "tool_policies": {"a": {"retry_backoff_mode": 1}}},
        {"prompt": "x", "tools": [tool], "tool_policies": {"a": {"retry_backoff_max_ms": -1}}},
        {"prompt": "x", "tools": [tool], "tool_policies": {"a": {"retry_backoff_max_ms": True}}},
        {"prompt": "x", "tools": [tool], "tool_policies": {"a": {"retry_backoff_max_ms": "25"}}},
    ):
        badpath = tmp_path / "bad_backoff_policy.jsonl"
        badpath.write_text(json.dumps(bad) + "\n", encoding="utf-8")
        with pytest.raises(ValueError):
            bench.load_prompt_file(badpath)


def test_simulate_tool_round_exponential_backoff_and_override():
    calls = {0: {"name": "a", "arguments": "{}"},
             1: {"name": "b", "arguments": "{}"},
             2: {"name": "c", "arguments": "{}"}}
    policies = {
        "b": {"max_retries": 2, "retry_backoff_mode": "fixed",
              "retry_backoff_ms": 15, "retry_backoff_max_ms": 0},
        "c": {"max_retries": 2, "retry_backoff_mode": "exponential",
              "retry_backoff_ms": 10, "retry_backoff_max_ms": 15},
    }
    plan = bench._simulate_tool_round(
        calls, {"a": 5, "b": 10, "c": 20}, 0,
        fail_rate=1.0, max_retries=3, retry_backoff_ms=10,
        retry_backoff_mode="exponential", retry_backoff_max_ms=25,
        tool_policies=policies,
    )
    # a: 4 attempts, 4*5 delay + (10 + 20 + 25 capped) backoff = 75
    assert plan["outcomes"][0]["attempts"] == 4 and plan["outcomes"][0]["wait_ms"] == 75.0
    assert plan["outcomes"][0]["retry_backoff_mode"] == "exponential"
    assert plan["outcomes"][0]["retry_backoff_max_ms"] == 25.0
    # b: 3 attempts, 3*10 delay + 2 fixed 15 backoffs = 60
    assert plan["outcomes"][1]["attempts"] == 3 and plan["outcomes"][1]["wait_ms"] == 60.0
    assert plan["outcomes"][1]["retry_backoff_mode"] == "fixed"
    # c: 3 attempts, 3*20 delay + (10 + 15 capped) backoff = 85
    assert plan["outcomes"][2]["attempts"] == 3 and plan["outcomes"][2]["wait_ms"] == 85.0
    assert plan["outcomes"][2]["retry_backoff_max_ms"] == 15.0
    assert plan["attempts"] == 10 and plan["retries"] == 7
    assert plan["failed_attempts"] == 10 and plan["failed_calls"] == 3
    assert plan["wait_ms"] == 85.0
    sequential = bench._simulate_tool_round(
        calls, {"a": 5, "b": 10, "c": 20}, 0, exec_mode="sequential",
        fail_rate=1.0, max_retries=3, retry_backoff_ms=10,
        retry_backoff_mode="exponential", retry_backoff_max_ms=25,
        tool_policies=policies,
    )
    assert sequential["wait_ms"] == 220.0

    # Timeouts also use the effective exponential backoff and cap.
    timeout_retry = bench._simulate_tool_round(
        {0: {"name": "a", "arguments": "{}"}}, {"a": 80}, 0,
        fail_rate=0.0, timeout_ms=50, max_retries=2, retry_backoff_ms=10,
        retry_backoff_mode="exponential", retry_backoff_max_ms=15,
    )
    assert timeout_retry["outcomes"][0]["kind"] == "timeout"
    assert timeout_retry["outcomes"][0]["attempts"] == 3
    assert timeout_retry["outcomes"][0]["wait_ms"] == 175.0
    assert timeout_retry["timeout_attempts"] == 3 and timeout_retry["timeout_calls"] == 1

    with pytest.raises(ValueError):
        bench._simulate_tool_round(
            calls, {"a": 5}, 0, fail_rate=0.0, retry_backoff_mode="linear",
        )


def test_one_request_exponential_tool_backoff(monkeypatch):
    async def fake_stream(session, url, payload, headers, timeout_s, t0, round_idx):
        if round_idx == 1:
            return {
                "ok": True, "ttft_ms": 5.0, "chunks": 3, "usage_tokens": 3,
                "usage_prompt_tokens": 4, "content": "", "finish_reason": "tool_calls",
                "tool_calls": {0: {"id": "call_1", "name": "get_weather", "arguments": "{}"}},
                "stream_complete": True, "itl_ms": [10.0, 20.0],
            }
        return {
            "ok": True, "ttft_ms": 12.0, "chunks": 2, "usage_tokens": 2,
            "usage_prompt_tokens": 4, "content": "ok", "finish_reason": "stop",
            "tool_calls": {}, "stream_complete": True, "itl_ms": [30.0],
        }

    monkeypatch.setattr(bench, "_stream_round", fake_stream)
    res = asyncio.run(bench.one_request(
        None, "http://example", "m", "hi", 4, 5.0,
        tools=[{"type": "function", "function": {"name": "get_weather", "parameters": {}}}],
        max_tool_rounds=2, tool_fail_rate=1.0, max_tool_retries=2,
        tool_retry_backoff_ms=1.0, tool_retry_backoff_mode="exponential",
        tool_retry_backoff_max_ms=3.0, tool_delay_ms=0.0,
    ))
    assert res["ok"] is True and res["rounds"] == 2
    assert res["tool_attempts"] == 3 and res["tool_retries"] == 2
    assert res["tool_wait_ms"] == 3.0

    fixed = asyncio.run(bench.one_request(
        None, "http://example", "m", "hi", 4, 5.0,
        tools=[{"type": "function", "function": {"name": "get_weather", "parameters": {}}}],
        max_tool_rounds=2, tool_fail_rate=1.0, max_tool_retries=2,
        tool_retry_backoff_ms=1.0, tool_retry_backoff_mode="exponential",
        tool_retry_backoff_max_ms=3.0, tool_delay_ms=0.0,
        tool_policies={"get_weather": {
            "max_retries": 1, "retry_backoff_ms": 2.0, "retry_backoff_mode": "fixed",
        }},
    ))
    assert fixed["tool_attempts"] == 2 and fixed["tool_retries"] == 1
    assert fixed["tool_wait_ms"] == 2.0


def test_report_tool_exponential_backoff_notes():
    run = _fake_run("exp_backoff_tp1_cache_on", [_level(1, 100.0, 200.0)])
    run.update({
        "tool_fail_rate": 0.0, "max_tool_retries": 3,
        "tool_retry_backoff_ms": 10.0, "tool_retry_backoff_mode": "exponential",
        "tool_retry_backoff_max_ms": 25.0,
    })
    run["prompt_file"] = {
        "type": "jsonl", "name": "tool_exp_backoff_sample.jsonl", "records": 2,
        "tool_records": 2, "tool_policy_records": 2, "tool_policy_rules": 2,
        "tool_policy_keys": {
            "fail_rate": 2, "timeout_ms": 0, "deadline_ms": 0, "max_retries": 1, "retry_backoff_ms": 1,
            "retry_backoff_mode": 1, "retry_backoff_max_ms": 0,
        },
    }
    report, summary = analyze.build_report([run])
    assert (
        "- Tool policy (exp_backoff_tp1_cache_on): fail_rate=0, max_tool_retries=3, "
        "retry_backoff=10.0 ms (exponential, max=25.0 ms)"
    ) in report
    assert (
        "- Per-tool policies (exp_backoff_tp1_cache_on): 2 rule(s) across 2 record(s) "
        "(fail_rate=2, max_retries=1, retry_backoff_ms=1, retry_backoff_mode=1)"
    ) in report
    assert summary["runs"][0]["tool_retry_backoff_mode"] == "exponential"
    assert summary["runs"][0]["tool_retry_backoff_max_ms"] == 25.0


def test_end_to_end_mock_tool_exponential_backoff(tmp_path):
    port = _free_port()
    env = os.environ.copy()
    env["MOCK_PREFILL_MS"] = "1"
    env["MOCK_TOKEN_MS"] = "0"
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "tools.mock_server:app",
         "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"],
        cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    try:
        _wait_health(port)
        out = tmp_path / "tool_exp_backoff.json"
        proc = subprocess.run(
            [sys.executable, str(ROOT / "bench.py"),
             "--base-url", f"http://127.0.0.1:{port}", "--model", "mock",
             "--prompt-file", str(ROOT / "examples" / "tool_exp_backoff_sample.jsonl"),
             "--max-tool-rounds", "2", "--max-tool-retries", "3",
             "--tool-retry-backoff-ms", "10", "--tool-retry-backoff-mode", "exponential",
             "--tool-retry-backoff-max-ms", "25",
             "--concurrency", "1", "--num-prompts", "4", "--output-tokens", "16",
             "--warmup", "0", "--tag", "mock_tool_exp_backoff_tp1_cache_on", "--out", str(out)],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=60,
        )
        assert proc.returncode == 0, proc.stderr + proc.stdout
        data = json.loads(out.read_text(encoding="utf-8"))
        assert data["schema_version"] == "2.24"
        assert data["max_tool_retries"] == 3
        assert data["tool_retry_backoff_ms"] == 10.0
        assert data["tool_retry_backoff_mode"] == "exponential"
        assert data["tool_retry_backoff_max_ms"] == 25.0
        assert data["prompt_file"]["tool_policy_records"] == 2
        assert data["prompt_file"]["tool_policy_rules"] == 2
        assert data["prompt_file"]["tool_policy_keys"] == {
            "fail_rate": 2, "timeout_ms": 0, "deadline_ms": 0, "max_retries": 1, "retry_backoff_ms": 1,
            "retry_backoff_mode": 1, "retry_backoff_max_ms": 0,
        }
        level = data["levels"][0]
        assert level["ok"] == 4 and level["fail"] == 0
        assert level["tool_attempts"] == 14 and level["tool_retries"] == 10
        assert level["tool_failed_calls"] == 4 and level["tool_failed_attempts"] == 14
        assert level["tool_retry_rate"] == 0.7143 and level["tool_failure_rate"] == 1.0
        assert level["avg_tool_wait_ms"] == 67.5

        report_path = tmp_path / "report.md"
        proc2 = subprocess.run(
            [sys.executable, str(ROOT / "analyze.py"), str(tmp_path),
             "--out", str(report_path), "--json-out", str(tmp_path / "summary.json")],
            cwd=ROOT, capture_output=True, text=True, timeout=30,
        )
        assert proc2.returncode == 0, proc2.stderr + proc2.stdout
        report = report_path.read_text(encoding="utf-8")
        assert "4 failed / 10 retry" in report
        assert "Tool faults (mock_tool_exp_backoff_tp1_cache_on c=1): 4 final failed / 10 retry / 14 attempts" in report
        assert "fail_rate=0, max_tool_retries=3, retry_backoff=10.0 ms (exponential, max=25.0 ms)" in report
        assert "2 rule(s) across 2 record(s) (fail_rate=2, max_retries=1, retry_backoff_ms=1, retry_backoff_mode=1)" in report
        summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
        assert summary["runs"][0]["tool_retry_backoff_mode"] == "exponential"
        assert summary["runs"][0]["peak"]["tool_retry_rate"] == 0.7143
        assert summary["runs"][0]["peak"]["avg_tool_wait_ms"] == 67.5

        gate_json = tmp_path / "gate.json"
        proc3 = subprocess.run(
            [sys.executable, str(ROOT / "gate.py"),
             "--baseline", str(out), "--candidate", str(out),
             "--max-tool-failure-rate", "1.0", "--max-tool-retry-rate", "0.75",
             "--max-tool-wait-increase-pct", "0",
             "--json-out", str(gate_json)],
            cwd=ROOT, capture_output=True, text=True, timeout=30,
        )
        assert proc3.returncode == 0, proc3.stderr + proc3.stdout
        saved = json.loads(gate_json.read_text(encoding="utf-8"))
        assert saved["schema_version"] == "1.10" and saved["passed"] is True
    finally:
        server.terminate()
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()




def test_load_prompt_file_tool_deadline_validation(tmp_path):
    tool = {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}
    path = tmp_path / "deadline_policy.jsonl"
    rec = {
        "id": "p1", "prompt": "weather?", "tools": [tool],
        "tool_policies": {"get_weather": {"deadline_ms": 25}},
    }
    path.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    loaded, meta = bench.load_prompt_file(path)
    assert meta["tool_policy_records"] == 1 and meta["tool_policy_rules"] == 1
    assert meta["tool_policy_keys"] == {
        "fail_rate": 0, "timeout_ms": 0, "deadline_ms": 1, "max_retries": 0,
        "retry_backoff_ms": 0, "retry_backoff_mode": 0, "retry_backoff_max_ms": 0,
    }
    assert loaded[0]["tool_policies"] == {"get_weather": {"deadline_ms": 25.0}}

    for bad in (
        {"prompt": "x", "tools": [tool], "tool_policies": {"a": {"deadline_ms": -1}}},
        {"prompt": "x", "tools": [tool], "tool_policies": {"a": {"deadline_ms": True}}},
        {"prompt": "x", "tools": [tool], "tool_policies": {"a": {"deadline_ms": "25"}}},
        {"prompt": "x", "tools": [tool], "tool_policies": {"a": {"deadline_ms": None}}},
    ):
        badpath = tmp_path / "bad_deadline_policy.jsonl"
        badpath.write_text(json.dumps(bad) + "\n", encoding="utf-8")
        with pytest.raises(ValueError):
            bench.load_prompt_file(badpath)


def test_simulate_tool_round_deadline_cut_and_override():
    calls = {0: {"name": "get_weather", "arguments": "{}"},
             1: {"name": "lookup_order", "arguments": "{}"}}
    policies = {"lookup_order": {
        "deadline_ms": 40, "max_retries": 2, "retry_backoff_ms": 15,
        "retry_backoff_mode": "fixed",
    }}
    plan = bench._simulate_tool_round(
        calls, {"get_weather": 15, "lookup_order": 10}, 0,
        fail_rate=1.0, max_retries=3, retry_backoff_ms=10, deadline_ms=30,
        tool_policies=policies,
    )
    # weather: 15 fail + 10 backoff + remaining 5 deadline cut = 30.
    w = plan["outcomes"][0]
    assert w["kind"] == "deadline" and w["deadline_exceeded"] is True
    assert w["timed_out"] is False and w["attempts"] == 2 and w["retries"] == 1
    assert w["failed_attempts"] == 2 and w["timeout_attempts"] == 0
    assert w["deadline_attempts"] == 1 and w["wait_ms"] == 30.0
    # order: 10 fail + 15 + 10 fail = 35, then backoff 15 exhausts remaining 5.
    o = plan["outcomes"][1]
    assert o["kind"] == "deadline" and o["deadline_exceeded"] is True
    assert o["timed_out"] is False and o["attempts"] == 2 and o["retries"] == 1
    assert o["failed_attempts"] == 2 and o["deadline_attempts"] == 0
    assert o["wait_ms"] == 40.0
    assert plan["attempts"] == 4 and plan["retries"] == 2
    assert plan["failed_attempts"] == 4 and plan["failed_calls"] == 2
    assert plan["deadline_attempts"] == 1 and plan["deadline_calls"] == 2
    assert plan["timeout_attempts"] == 0 and plan["timeout_calls"] == 0
    assert plan["wait_ms"] == 40.0
    sequential = bench._simulate_tool_round(
        calls, {"get_weather": 15, "lookup_order": 10}, 0, exec_mode="sequential",
        fail_rate=1.0, max_retries=3, retry_backoff_ms=10, deadline_ms=30,
        tool_policies=policies,
    )
    assert sequential["wait_ms"] == 70.0

    # Per-attempt timeout smaller than the remaining deadline stays a timeout.
    timeout_only = bench._simulate_tool_round(
        {0: {"name": "a", "arguments": "{}"}}, {"a": 80}, 0,
        fail_rate=0.0, timeout_ms=50, deadline_ms=200, max_retries=0,
    )
    t = timeout_only["outcomes"][0]
    assert t["kind"] == "timeout" and t["timed_out"] is True
    assert t["deadline_exceeded"] is False and t["wait_ms"] == 50.0
    assert timeout_only["timeout_calls"] == 1 and timeout_only["deadline_calls"] == 0

    # Plenty of deadline and policy deadline_ms=0 disabling the global cap.
    fast = bench._simulate_tool_round(
        {0: {"name": "a", "arguments": "{}"}}, {"a": 5}, 0,
        fail_rate=0.0, deadline_ms=10,
    )
    assert fast["outcomes"][0]["kind"] is None and fast["outcomes"][0]["wait_ms"] == 5.0
    disabled = bench._simulate_tool_round(
        {0: {"name": "a", "arguments": "{}"}}, {"a": 15}, 0,
        fail_rate=0.0, deadline_ms=10,
        tool_policies={"a": {"deadline_ms": 0}},
    )
    assert disabled["outcomes"][0]["kind"] is None and disabled["outcomes"][0]["wait_ms"] == 15.0


def test_one_request_deadline_feeds_deadline_error(monkeypatch):
    tool_messages: list[tuple[str, str]] = []

    async def fake_stream(session, url, payload, headers, timeout_s, t0, round_idx):
        if round_idx == 1:
            return {
                "ok": True, "ttft_ms": 5.0, "chunks": 3, "usage_tokens": 3,
                "usage_prompt_tokens": 4, "content": "", "finish_reason": "tool_calls",
                "tool_calls": {0: {"id": "call_1", "name": "echo", "arguments": "{}"}},
                "stream_complete": True, "itl_ms": [10.0, 20.0],
            }
        last = payload["messages"][-1]
        tool_messages.append((str(last.get("role")), str(last.get("content"))))
        return {
            "ok": True, "ttft_ms": 12.0, "chunks": 2, "usage_tokens": 2,
            "usage_prompt_tokens": 4, "content": "ok", "finish_reason": "stop",
            "tool_calls": {}, "stream_complete": True, "itl_ms": [30.0],
        }

    monkeypatch.setattr(bench, "_stream_round", fake_stream)
    res = asyncio.run(bench.one_request(
        None, "http://example", "m", "hi", 4, 5.0,
        tools=[{"type": "function", "function": {"name": "echo", "parameters": {}}}],
        tool_results={"echo": '{"ok":true}'},
        max_tool_rounds=2, tool_delay_ms=15.0, tool_deadline_ms=30.0,
        tool_fail_rate=1.0, max_tool_retries=3, tool_retry_backoff_ms=10.0,
    ))
    assert res["ok"] is True and res["rounds"] == 2
    assert tool_messages == [("tool", bench.DEFAULT_TOOL_DEADLINE_ERROR)]
    assert bench.DEFAULT_TOOL_DEADLINE_ERROR == '{"error":"tool_deadline_exceeded"}'
    assert res["tool_attempts"] == 2 and res["tool_retries"] == 1
    assert res["tool_failed_calls"] == 1 and res["tool_failed_attempts"] == 2
    assert res["tool_deadline_attempts"] == 1 and res["tool_deadline_calls"] == 1
    assert res["tool_timeout_attempts"] == 0 and res["tool_timeout_calls"] == 0
    assert res["tool_wait_ms"] == 30.0
    assert res["tool_stats"] == {
        "echo": {
            "calls": 1, "attempts": 2, "retries": 1, "failed_calls": 1,
            "failed_attempts": 2, "timeout_calls": 0, "timeout_attempts": 0,
            "deadline_calls": 1, "deadline_attempts": 1,
            "avg_wait_ms": 30.0, "max_call_wait_ms": 30.0, "total_wait_ms": 30.0,
        },
    }


def test_summarize_and_report_tool_deadline_metrics():
    results = [
        {"ok": True, "ttft_ms": 10.0, "tpot_ms": 1.0, "latency_ms": 150.0, "tokens": 5,
         "tool_calls": 1, "tool_attempts": 2, "tool_retries": 1,
         "tool_failed_calls": 1, "tool_failed_attempts": 2,
         "tool_timeout_attempts": 0, "tool_timeout_calls": 0,
         "tool_deadline_attempts": 1, "tool_deadline_calls": 1},
        {"ok": True, "ttft_ms": 10.0, "tpot_ms": 1.0, "latency_ms": 140.0, "tokens": 5,
         "tool_calls": 0, "tool_attempts": 0, "tool_retries": 0,
         "tool_failed_calls": 0, "tool_failed_attempts": 0,
         "tool_timeout_attempts": 0, "tool_timeout_calls": 0,
         "tool_deadline_attempts": 0, "tool_deadline_calls": 0},
    ]
    s = bench.summarize_level(1, results, 1.0, 8)
    assert s["tool_deadline_attempts"] == 1 and s["tool_deadline_calls"] == 1
    assert s["tool_deadline_rate"] == 0.5
    legacy = bench.summarize_level(1, [{"ok": True, "ttft_ms": 1.0, "tpot_ms": 1.0,
                                        "latency_ms": 2.0, "tokens": 1}], 1.0, 8)
    assert legacy["tool_deadline_attempts"] == 0 and legacy["tool_deadline_rate"] == 0.0

    run = _fake_run("deadline_tp1_cache_on", [s])
    run["tool_deadline_ms"] = 30.0
    run["max_tool_retries"] = 3
    run["tool_retry_backoff_ms"] = 10.0
    report, summary = analyze.build_report([run])
    assert "1 failed (1 deadline) / 1 retry" in report
    assert "Tool faults (deadline_tp1_cache_on c=1): 1 final failed / 1 retry / 2 attempts" in report
    assert "1 deadline calls, deadline 50.0%" in report
    assert "deadline_ms=30" in report
    assert summary["runs"][0]["tool_deadline_ms"] == 30.0
    assert summary["runs"][0]["peak"]["tool_deadline_rate"] == 0.5


def test_gate_tool_deadline_rate_check(tmp_path):
    def _with_deadline(failure, retry, deadline, attempts=12):
        run = _fake_run("tool_deadline", [_level(1, 100.0, 200.0)])
        run["levels"][0].update({
            "tool_attempts": attempts,
            "tool_retries": int(round(attempts * retry)),
            "tool_failed_calls": 0,
            "tool_failed_attempts": int(round(attempts * failure)),
            "tool_failure_rate": failure,
            "tool_retry_rate": retry,
            "tool_deadline_rate": deadline,
            "avg_tool_wait_ms": 50.0,
        })
        return run

    base = _with_deadline(0.125, 0.0625, 0.25)
    cand = _with_deadline(0.25, 0.125, 0.5)
    ok = gate.evaluate_gate(base, cand, max_tool_deadline_rate=0.6)
    assert ok["passed"] is True and ok["schema_version"] == "1.10"
    assert ok["thresholds"]["max_tool_deadline_rate"] == 0.6
    md = gate.render_markdown(ok)
    assert "candidate tool deadline rate <= 60.00%" in md
    assert "| c=1 | tool deadline rate | 25.00% | 50.00% | +25.00pp | 60.00% max | PASS |" in md

    bad = _with_deadline(0.5, 0.25, 0.8)
    res = gate.evaluate_gate(base, bad, max_tool_deadline_rate=0.6)
    assert res["passed"] is False
    assert {f["metric"] for f in res["failures"]} == {"tool_deadline_rate"}
    assert "tool deadline rate: 80.00% > allowed 60.00%" in gate.render_markdown(res)

    legacy = _fake_run("tool_fail", [_level(1, 100.0, 200.0)])
    legacy["levels"][0].update({"tool_attempts": 8, "tool_failure_rate": 0.0, "tool_retry_rate": 0.0})
    missing = gate.evaluate_gate(legacy, legacy, max_tool_deadline_rate=0.6)
    assert missing["passed"] is False
    assert any("candidate tool_deadline_rate is missing (run bench.py v0.25+" in f["detail"] for f in missing["failures"])

    no_tools = _with_deadline(0.0, 0.0, 0.0, attempts=0)
    zero = gate.evaluate_gate(base, no_tools, max_tool_deadline_rate=0.6)
    assert zero["passed"] is False
    assert any("tool_attempts is 0" in f["detail"] for f in zero["failures"])

    base_path = tmp_path / "base.json"
    cand_path = tmp_path / "cand.json"
    base_path.write_text(json.dumps(base), encoding="utf-8")
    cand_path.write_text(json.dumps(cand), encoding="utf-8")
    out_json = tmp_path / "gate.json"
    rc = gate.main([
        "--baseline", str(base_path), "--candidate", str(cand_path),
        "--max-tool-deadline-rate", "0.6", "--json-out", str(out_json),
    ])
    assert rc == 0
    saved = json.loads(out_json.read_text(encoding="utf-8"))
    assert saved["schema_version"] == "1.10"
    assert saved["thresholds"]["max_tool_deadline_rate"] == 0.6


def test_gate_per_tool_limits(tmp_path):
    def _run_with_breakdown(tool_breakdown=None, include=True):
        run = _fake_run("per_tool_gate", [_level(1, 100.0, 200.0)])
        if include:
            run["levels"][0]["tool_breakdown"] = tool_breakdown or {}
        return run

    base_bd = {
        "get_weather": {
            "calls": 4, "attempts": 4, "retries": 0, "failed_calls": 1,
            "failed_attempts": 1, "timeout_calls": 0, "timeout_attempts": 0,
            "deadline_calls": 1, "deadline_attempts": 1, "total_wait_ms": 20.0,
        },
        "lookup_order": {
            "calls": 4, "attempts": 4, "retries": 0, "failed_calls": 1,
            "failed_attempts": 1, "timeout_calls": 0, "timeout_attempts": 0,
            "deadline_calls": 0, "deadline_attempts": 0,
            "avg_wait_ms": 1.25, "max_call_wait_ms": 5.0, "total_wait_ms": 5.0,
        },
    }
    cand_bd = {
        "get_weather": {
            "calls": 4, "attempts": 4, "retries": 1, "failed_calls": 2,
            "failed_attempts": 2, "timeout_calls": 0, "timeout_attempts": 0,
            "deadline_calls": 2, "deadline_attempts": 2, "total_wait_ms": 60.0,
        },
        "lookup_order": {
            "calls": 4, "attempts": 4, "retries": 1, "failed_calls": 1,
            "failed_attempts": 1, "timeout_calls": 0, "timeout_attempts": 0,
            "deadline_calls": 0, "deadline_attempts": 0, "total_wait_ms": 15.0,
        },
    }
    base = _run_with_breakdown(base_bd)
    cand = _run_with_breakdown(cand_bd)

    ok = gate.evaluate_gate(base, cand, tool_limits=[
        "get_weather:deadline_rate=0.5",
        "lookup_order:failure_rate=0.25",
        "get_weather:retry_rate=0.25",
        "lookup_order:timeout_rate=0.0",
    ])
    assert ok["passed"] is True and ok["schema_version"] == "1.10"
    assert ok["thresholds"]["tool_limits"] == [
        {"tool": "get_weather", "metric": "deadline_rate", "threshold": 0.5},
        {"tool": "lookup_order", "metric": "failure_rate", "threshold": 0.25},
        {"tool": "get_weather", "metric": "retry_rate", "threshold": 0.25},
        {"tool": "lookup_order", "metric": "timeout_rate", "threshold": 0.0},
    ]
    md = gate.render_markdown(ok)
    assert (
        "per-tool limits: get_weather.deadline_rate <= 50.00%, "
        "lookup_order.failure_rate <= 25.00%, get_weather.retry_rate <= 25.00%, "
        "lookup_order.timeout_rate <= 0.00%"
    ) in md
    assert "| c=1 | tool[get_weather].deadline_rate | 25.00% | 50.00% | +25.00pp | 50.00% max | PASS |" in md
    assert "| c=1 | tool[lookup_order].timeout_rate | 0.00% | 0.00% | +0.00pp | 0.00% max | PASS |" in md

    bad_cand = _run_with_breakdown({
        "get_weather": {
            "calls": 4, "attempts": 4, "retries": 1, "failed_calls": 3,
            "failed_attempts": 3, "timeout_calls": 0, "timeout_attempts": 0,
            "deadline_calls": 3, "deadline_attempts": 3, "total_wait_ms": 90.0,
        },
        "lookup_order": cand_bd["lookup_order"],
    })
    bad = gate.evaluate_gate(base, bad_cand, tool_limits=["get_weather:deadline_rate=0.5"])
    assert bad["passed"] is False
    assert {f["metric"] for f in bad["failures"]} == {"tool[get_weather].deadline_rate"}
    assert "tool[get_weather].deadline_rate: 75.00% > allowed 50.00%" in gate.render_markdown(bad)

    missing_tool = gate.evaluate_gate(base, cand, tool_limits=["unknown_tool:timeout_rate=0.5"])
    assert missing_tool["passed"] is False
    assert any("candidate tool_breakdown has no tool 'unknown_tool'" in f["detail"]
               for f in missing_tool["failures"])

    legacy = _run_with_breakdown(include=False)
    missing_bd = gate.evaluate_gate(legacy, legacy, tool_limits=["get_weather:deadline_rate=0.5"])
    assert missing_bd["passed"] is False
    assert any("candidate tool_breakdown is missing (run bench.py v0.26+" in f["detail"]
               for f in missing_bd["failures"])

    zero_bd = {
        "get_weather": {
            "calls": 0, "attempts": 0, "retries": 0, "failed_calls": 0,
            "failed_attempts": 0, "timeout_calls": 0, "timeout_attempts": 0,
            "deadline_calls": 0, "deadline_attempts": 0, "total_wait_ms": 0.0,
        },
    }
    zero = gate.evaluate_gate(base, _run_with_breakdown(zero_bd),
                              tool_limits=["get_weather:deadline_rate=0.5"])
    assert zero["passed"] is False
    assert any("attempts is 0" in f["detail"] for f in zero["failures"])

    for bad_spec in [
        "get_weather_deadline_rate=0.5",
        "get_weather:bogus=0.5",
        "get_weather:deadline_rate=1.5",
        "get_weather:deadline_rate=nan",
        ":deadline_rate=0.5",
        "get_weather:deadline_rate=abc",
    ]:
        with pytest.raises(ValueError):
            gate.evaluate_gate(base, cand, tool_limits=[bad_spec])
    with pytest.raises(ValueError, match="duplicate --tool-limit"):
        gate.evaluate_gate(base, cand, tool_limits=[
            "get_weather:deadline_rate=0.5", "get_weather:deadline_rate=0.4",
        ])

    base_path = tmp_path / "base.json"
    cand_path = tmp_path / "cand.json"
    base_path.write_text(json.dumps(base), encoding="utf-8")
    cand_path.write_text(json.dumps(cand), encoding="utf-8")
    out_json = tmp_path / "gate.json"
    rc = gate.main([
        "--baseline", str(base_path), "--candidate", str(cand_path),
        "--tool-limit", "get_weather:deadline_rate=0.5",
        "--tool-limit", "lookup_order:failure_rate=0.25",
        "--json-out", str(out_json),
    ])
    assert rc == 0
    saved = json.loads(out_json.read_text(encoding="utf-8"))
    assert saved["schema_version"] == "1.10" and saved["passed"] is True
    assert saved["thresholds"]["tool_limits"][0] == {
        "tool": "get_weather", "metric": "deadline_rate", "threshold": 0.5,
    }

    bad_rc = gate.main([
        "--baseline", str(base_path), "--candidate", str(cand_path),
        "--tool-limit", "get_weather:bogus=0.5",
    ])
    assert bad_rc == 1


def test_end_to_end_mock_tool_deadline(tmp_path):
    port = _free_port()
    env = os.environ.copy()
    env["MOCK_PREFILL_MS"] = "1"
    env["MOCK_TOKEN_MS"] = "0"
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "tools.mock_server:app",
         "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"],
        cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    try:
        _wait_health(port)
        out = tmp_path / "tool_deadline.json"
        proc = subprocess.run(
            [sys.executable, str(ROOT / "bench.py"),
             "--base-url", f"http://127.0.0.1:{port}", "--model", "mock",
             "--prompt-file", str(ROOT / "examples" / "tool_deadline_sample.jsonl"),
             "--max-tool-rounds", "2", "--max-tool-retries", "3",
             "--tool-retry-backoff-ms", "10", "--tool-deadline-ms", "30",
             "--concurrency", "1", "--num-prompts", "4", "--output-tokens", "16",
             "--warmup", "0", "--tag", "mock_tool_deadline_tp1_cache_on", "--out", str(out)],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=60,
        )
        assert proc.returncode == 0, proc.stderr + proc.stdout
        data = json.loads(out.read_text(encoding="utf-8"))
        assert data["schema_version"] == "2.24"
        assert data["tool_deadline_ms"] == 30.0
        assert data["max_tool_retries"] == 3
        assert data["tool_retry_backoff_ms"] == 10.0
        assert data["prompt_file"]["tool_policy_records"] == 2
        assert data["prompt_file"]["tool_policy_rules"] == 2
        assert data["prompt_file"]["tool_policy_keys"] == {
            "fail_rate": 2, "timeout_ms": 0, "deadline_ms": 1, "max_retries": 1,
            "retry_backoff_ms": 1, "retry_backoff_mode": 1, "retry_backoff_max_ms": 0,
        }
        level = data["levels"][0]
        assert level["ok"] == 4 and level["fail"] == 0
        assert level["tool_attempts"] == 8 and level["tool_retries"] == 4
        assert level["tool_failed_calls"] == 4 and level["tool_failed_attempts"] == 8
        assert level["tool_deadline_attempts"] == 2 and level["tool_deadline_calls"] == 4
        assert level["tool_timeout_attempts"] == 0 and level["tool_timeout_calls"] == 0
        assert level["tool_retry_rate"] == 0.5 and level["tool_failure_rate"] == 1.0
        assert level["tool_deadline_rate"] == 0.5
        assert level["avg_tool_wait_ms"] == 35.0
        assert level["tool_breakdown"] == {
            "get_weather": {
                "calls": 2, "attempts": 4, "retries": 2, "failed_calls": 2,
                "failed_attempts": 4, "timeout_calls": 0, "timeout_attempts": 0,
                "deadline_calls": 2, "deadline_attempts": 2,
                "avg_wait_ms": 30.0, "max_call_wait_ms": 30.0, "total_wait_ms": 60.0,
            },
            "lookup_order": {
                "calls": 2, "attempts": 4, "retries": 2, "failed_calls": 2,
                "failed_attempts": 4, "timeout_calls": 0, "timeout_attempts": 0,
                "deadline_calls": 2, "deadline_attempts": 0,
                "avg_wait_ms": 40.0, "max_call_wait_ms": 40.0, "total_wait_ms": 80.0,
            },
        }

        report_path = tmp_path / "report.md"
        proc2 = subprocess.run(
            [sys.executable, str(ROOT / "analyze.py"), str(tmp_path),
             "--out", str(report_path), "--json-out", str(tmp_path / "summary.json")],
            cwd=ROOT, capture_output=True, text=True, timeout=30,
        )
        assert proc2.returncode == 0, proc2.stderr + proc2.stdout
        report = report_path.read_text(encoding="utf-8")
        assert "4 failed (4 deadline) / 4 retry" in report
        assert "Tool faults (mock_tool_deadline_tp1_cache_on c=1): 4 final failed / 4 retry / 8 attempts" in report
        assert "4 deadline calls, deadline 50.0%" in report
        assert "max_tool_retries=3, retry_backoff=10.0 ms, deadline_ms=30" in report
        assert "2 rule(s) across 2 record(s) (fail_rate=2, deadline_ms=1, max_retries=1, retry_backoff_ms=1, retry_backoff_mode=1)" in report
        assert (
            "- Per-tool stats (mock_tool_deadline_tp1_cache_on c=1): get_weather: 2 calls / "
            "4 attempts / 2 retry / 2 failed (2 deadline) / 60.0 ms wait "
            "(avg 30.0 ms, max 30.0 ms); lookup_order: 2 calls / 4 attempts / 2 retry / "
            "2 failed (2 deadline) / 80.0 ms wait (avg 40.0 ms, max 40.0 ms)"
        ) in report
        summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
        assert summary["runs"][0]["tool_deadline_ms"] == 30.0
        assert summary["runs"][0]["peak"]["tool_deadline_rate"] == 0.5
        assert summary["runs"][0]["peak"]["avg_tool_wait_ms"] == 35.0

        gate_json = tmp_path / "gate.json"
        proc3 = subprocess.run(
            [sys.executable, str(ROOT / "gate.py"),
             "--baseline", str(out), "--candidate", str(out),
             "--max-tool-failure-rate", "1.0", "--max-tool-retry-rate", "0.5",
             "--max-tool-deadline-rate", "0.5", "--max-tool-wait-increase-pct", "0",
             "--tool-limit", "get_weather:deadline_rate=0.5",
             "--tool-limit", "lookup_order:deadline_rate=0.5",
             "--json-out", str(gate_json)],
            cwd=ROOT, capture_output=True, text=True, timeout=30,
        )
        assert proc3.returncode == 0, proc3.stderr + proc3.stdout
        saved = json.loads(gate_json.read_text(encoding="utf-8"))
        assert saved["schema_version"] == "1.10" and saved["passed"] is True
    finally:
        server.terminate()
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()



def test_tool_wait_avg_and_max_stats():
    acc = {}
    bench._add_tool_stat(acc, "get_weather", {"wait_ms": 10.0, "attempts": 1})
    bench._add_tool_stat(acc, "get_weather", {"wait_ms": 50.0, "attempts": 2, "retries": 1})
    bench._add_tool_stat(acc, "lookup_order", {"wait_ms": 0.0, "attempts": 1})
    stats = bench._finalize_tool_stats(acc)
    assert stats["get_weather"]["calls"] == 2
    assert stats["get_weather"]["total_wait_ms"] == 60.0
    assert stats["get_weather"]["avg_wait_ms"] == 30.0
    assert stats["get_weather"]["max_call_wait_ms"] == 50.0
    assert stats["lookup_order"]["avg_wait_ms"] == 0.0
    assert stats["lookup_order"]["max_call_wait_ms"] == 0.0


def test_gate_per_tool_wait_limits(tmp_path):
    def _breakdown(avg, max_wait, *, include_new=True):
        stat = {
            "calls": 2, "attempts": 2, "retries": 0, "failed_calls": 0,
            "failed_attempts": 0, "timeout_calls": 0, "timeout_attempts": 0,
            "deadline_calls": 0, "deadline_attempts": 0,
            "total_wait_ms": round(avg * 2, 1),
        }
        if include_new:
            stat["avg_wait_ms"] = avg
            stat["max_call_wait_ms"] = max_wait
        return {
            "get_weather": stat,
            "lookup_order": {
                "calls": 2, "attempts": 2, "retries": 0, "failed_calls": 0,
                "failed_attempts": 0, "timeout_calls": 0, "timeout_attempts": 0,
                "deadline_calls": 0, "deadline_attempts": 0,
                "avg_wait_ms": 10.0, "max_call_wait_ms": 12.0, "total_wait_ms": 20.0,
            },
        }

    def _run(bd):
        run = _fake_run("wait_gate", [_level(1, 100.0, 200.0)])
        run["levels"][0]["tool_breakdown"] = bd
        return run

    base = _run(_breakdown(30.0, 40.0))
    cand = _run(_breakdown(50.0, 70.0))
    ok = gate.evaluate_gate(base, cand, tool_limits=[
        "get_weather:avg_wait_ms=50",
        "get_weather:max_call_wait_ms=70",
        "lookup_order:max_call_wait_ms=12",
    ])
    assert ok["passed"] is True and ok["schema_version"] == "1.10"
    assert ok["thresholds"]["tool_limits"] == [
        {"tool": "get_weather", "metric": "avg_wait_ms", "threshold": 50.0},
        {"tool": "get_weather", "metric": "max_call_wait_ms", "threshold": 70.0},
        {"tool": "lookup_order", "metric": "max_call_wait_ms", "threshold": 12.0},
    ]
    md = gate.render_markdown(ok)
    assert (
        "per-tool limits: get_weather.avg_wait_ms <= 50.0 ms, "
        "get_weather.max_call_wait_ms <= 70.0 ms, lookup_order.max_call_wait_ms <= 12.0 ms"
    ) in md
    assert (
        "| c=1 | tool[get_weather].avg_wait_ms | 30.0 ms | 50.0 ms | +66.7% | <= 50.0 ms | PASS |"
    ) in md

    bad = _run(_breakdown(50.0, 90.0))
    res = gate.evaluate_gate(base, bad, tool_limits=["get_weather:max_call_wait_ms=70"])
    assert res["passed"] is False
    assert {f["metric"] for f in res["failures"]} == {"tool[get_weather].max_call_wait_ms"}
    assert "tool[get_weather].max_call_wait_ms: 90.0 ms > allowed 70.0 ms" in gate.render_markdown(res)

    # v0.26/v0.27 breakdown can still compute avg_wait from total/calls, but
    # lacks max_call_wait_ms and must fail loudly when that limit is enabled.
    legacy = _run(_breakdown(30.0, 40.0, include_new=False))
    legacy_avg = gate.evaluate_gate(legacy, legacy, tool_limits=["get_weather:avg_wait_ms=30"])
    assert legacy_avg["passed"] is True
    legacy_max = gate.evaluate_gate(legacy, legacy, tool_limits=["get_weather:max_call_wait_ms=40"])
    assert legacy_max["passed"] is False
    assert any(
        "is missing max_call_wait_ms (run bench.py v0.28+" in f["detail"]
        for f in legacy_max["failures"]
    )

    zero = _breakdown(10.0, 10.0)
    zero["get_weather"]["calls"] = 0
    zero["get_weather"]["attempts"] = 0
    zero_res = gate.evaluate_gate(base, _run(zero), tool_limits=["get_weather:avg_wait_ms=50"])
    assert zero_res["passed"] is False
    assert any(".calls is 0" in f["detail"] for f in zero_res["failures"])
    with pytest.raises(ValueError, match="latency limit must be >= 0"):
        gate.evaluate_gate(base, cand, tool_limits=["get_weather:avg_wait_ms=-1"])


def test_gate_slo_failure_limits(tmp_path):
    def _run(counts, n=10):
        run = _fake_run("slo_fail_gate", [_level(1, 100.0, 200.0, n=n, slo_attainment=1.0)])
        if counts is not None:
            run["levels"][0]["slo_fail_counts"] = counts
        return run

    base = _run({"ttft_ms": 1, "request_failed": 2})
    cand = _run({"ttft_ms": 2, "request_failed": 0})
    specs = [
        "ttft_ms=0.2",
        "request_failed=0.05",
        "tool[get_weather].max_call_wait_ms=0",
        "tool_stats=0",
    ]
    ok = gate.evaluate_gate(base, cand, slo_failure_limits=specs)
    assert ok["passed"] is True and ok["schema_version"] == "1.10"
    assert ok["thresholds"]["slo_failure_limits"] == [
        {"reason": "ttft_ms", "threshold": 0.2},
        {"reason": "request_failed", "threshold": 0.05},
        {"reason": "tool[get_weather].max_call_wait_ms", "threshold": 0.0},
        {"reason": "tool_stats", "threshold": 0.0},
    ]
    md = gate.render_markdown(ok)
    assert "SLO failure rates: ttft_ms <= 20.00%, request_failed <= 5.00%" in md
    assert "tool[get_weather].max_call_wait_ms <= 0.00%, tool_stats <= 0.00%" in md
    assert "| c=1 | SLO failure ttft_ms | 10.00% | 20.00% | +10.00pp | 20.00% max | PASS |" in md
    assert "| c=1 | SLO failure request_failed | 20.00% | 0.00% | -20.00pp | 5.00% max | PASS |" in md
    assert "| c=1 | SLO failure tool[get_weather].max_call_wait_ms | 0.00% | 0.00% | +0.00pp | 0.00% max | PASS |" in md

    bad = _run({"ttft_ms": 5, "request_failed": 3})
    res = gate.evaluate_gate(base, bad, slo_failure_limits=["ttft_ms=0.2", "request_failed=0.05"])
    assert res["passed"] is False
    assert {f["metric"] for f in res["failures"]} == {
        "slo_fail[ttft_ms]", "slo_fail[request_failed]",
    }
    assert "SLO failure ttft_ms: 50.00% > allowed 20.00%" in gate.render_markdown(res)

    # Pre-v0.30 levels have no slo_fail_counts; enabled limits fail loudly.
    legacy = _run(None)
    legacy_res = gate.evaluate_gate(legacy, legacy, slo_failure_limits=["ttft_ms=0.2"])
    assert legacy_res["passed"] is False
    assert any(
        "candidate slo_fail_counts is missing (run bench.py v0.30+" in f["detail"]
        for f in legacy_res["failures"]
    )

    # Zero requests in the candidate level cannot produce a failure rate.
    zero = _run({"ttft_ms": 0})
    zero["levels"][0]["n"] = 0
    zero_res = gate.evaluate_gate(base, zero, slo_failure_limits=["ttft_ms=0.2"])
    assert zero_res["passed"] is False
    assert any("candidate n is missing or 0" in f["detail"] for f in zero_res["failures"])

    for spec, msg in [
        ("bogus=0.1", "reason must be one of"),
        ("ttft_ms", "expected REASON=RATE"),
        ("tool[].failed_calls=0", r"expected tool\[TOOL\].METRIC"),
        ("tool[get_weather].foo=0", "tool metric must be one of"),
        ("ttft_ms=1.5", "rate must be between 0 and 1"),
        ("ttft_ms=nan", "rate must be between 0 and 1"),
        ("ttft_ms=abc", "rate is not a number"),
    ]:
        with pytest.raises(ValueError, match=msg):
            gate.parse_slo_failure_limits([spec])
    with pytest.raises(ValueError, match="duplicate --slo-fail-limit for ttft_ms"):
        gate.parse_slo_failure_limits(["ttft_ms=0.1", "ttft_ms=0.2"])

    base_path = tmp_path / "base.json"
    cand_path = tmp_path / "cand.json"
    base_path.write_text(json.dumps(base), encoding="utf-8")
    cand_path.write_text(json.dumps(cand), encoding="utf-8")
    out_json = tmp_path / "gate.json"
    rc = gate.main([
        "--baseline", str(base_path), "--candidate", str(cand_path),
        "--slo-fail-limit", "ttft_ms=0.2", "--json-out", str(out_json),
    ])
    assert rc == 0
    saved = json.loads(out_json.read_text(encoding="utf-8"))
    assert saved["passed"] is True and saved["schema_version"] == "1.10"
    assert saved["thresholds"]["slo_failure_limits"] == [{"reason": "ttft_ms", "threshold": 0.2}]
    bad_path = tmp_path / "bad.json"
    bad_path.write_text(json.dumps(bad), encoding="utf-8")
    rc_bad = gate.main([
        "--baseline", str(base_path), "--candidate", str(bad_path),
        "--slo-fail-limit", "ttft_ms=0.2",
    ])
    assert rc_bad == 2
    rc_invalid = gate.main([
        "--baseline", str(base_path), "--candidate", str(cand_path),
        "--slo-fail-limit", "bogus=0.2",
    ])
    assert rc_invalid == 1


def test_one_request_tool_stats_and_breakdown(monkeypatch):
    async def fake_stream(session, url, payload, headers, timeout_s, t0, round_idx):
        if round_idx == 1:
            return {
                "ok": True, "ttft_ms": 5.0, "chunks": 3, "usage_tokens": 3,
                "usage_prompt_tokens": 4, "content": "", "finish_reason": "tool_calls",
                "tool_calls": {
                    0: {"id": "call_1", "name": "get_weather", "arguments": "{}"},
                    1: {"id": "call_2", "name": "lookup_order", "arguments": "{}"},
                },
                "stream_complete": True, "itl_ms": [10.0, 20.0],
            }
        return {
            "ok": True, "ttft_ms": 12.0, "chunks": 2, "usage_tokens": 2,
            "usage_prompt_tokens": 4, "content": "ok", "finish_reason": "stop",
            "tool_calls": {}, "stream_complete": True, "itl_ms": [30.0],
        }

    monkeypatch.setattr(bench, "_stream_round", fake_stream)
    tools = [
        {"type": "function", "function": {"name": "get_weather", "parameters": {}}},
        {"type": "function", "function": {"name": "lookup_order", "parameters": {}}},
    ]
    res = asyncio.run(bench.one_request(
        None, "http://example", "m", "hi", 4, 5.0,
        tools=tools, tool_results={"lookup_order": '{"ok":true}'},
        tool_delays={"get_weather": 15.0, "lookup_order": 5.0},
        tool_policies={"get_weather": {
            "fail_rate": 1.0, "max_retries": 1, "retry_backoff_ms": 10.0,
        }},
        max_tool_rounds=2,
    ))
    assert res["ok"] is True
    assert res["tool_attempts"] == 3 and res["tool_retries"] == 1
    assert res["tool_failed_calls"] == 1 and res["tool_failed_attempts"] == 2
    assert res["tool_wait_ms"] == 40.0
    assert res["tool_stats"] == {
        "get_weather": {
            "calls": 1, "attempts": 2, "retries": 1, "failed_calls": 1,
            "failed_attempts": 2, "timeout_calls": 0, "timeout_attempts": 0,
            "deadline_calls": 0, "deadline_attempts": 0,
            "avg_wait_ms": 40.0, "max_call_wait_ms": 40.0, "total_wait_ms": 40.0,
        },
        "lookup_order": {
            "calls": 1, "attempts": 1, "retries": 0, "failed_calls": 0,
            "failed_attempts": 0, "timeout_calls": 0, "timeout_attempts": 0,
            "deadline_calls": 0, "deadline_attempts": 0,
            "avg_wait_ms": 5.0, "max_call_wait_ms": 5.0, "total_wait_ms": 5.0,
        },
    }

    s = bench.summarize_level(1, [res, json.loads(json.dumps(res))], 1.0, 8)
    assert s["tool_breakdown"] == {
        "get_weather": {
            "calls": 2, "attempts": 4, "retries": 2, "failed_calls": 2,
            "failed_attempts": 4, "timeout_calls": 0, "timeout_attempts": 0,
            "deadline_calls": 0, "deadline_attempts": 0,
            "avg_wait_ms": 40.0, "max_call_wait_ms": 40.0, "total_wait_ms": 80.0,
        },
        "lookup_order": {
            "calls": 2, "attempts": 2, "retries": 0, "failed_calls": 0,
            "failed_attempts": 0, "timeout_calls": 0, "timeout_attempts": 0,
            "deadline_calls": 0, "deadline_attempts": 0,
            "avg_wait_ms": 5.0, "max_call_wait_ms": 5.0, "total_wait_ms": 10.0,
        },
    }
    legacy = bench.summarize_level(1, [{"ok": True, "ttft_ms": 1.0, "tpot_ms": 1.0,
                                        "latency_ms": 2.0, "tokens": 1}], 1.0, 8)
    assert legacy["tool_breakdown"] == {}

    run = _fake_run("tool_stats", [s])
    report, summary = analyze.build_report([run])
    assert (
        "- Per-tool stats (tool_stats c=1): get_weather: 2 calls / 4 attempts / 2 retry / "
        "2 failed / 80.0 ms wait (avg 40.0 ms, max 40.0 ms); lookup_order: "
        "2 calls / 2 attempts / 10.0 ms wait (avg 5.0 ms, max 5.0 ms)"
    ) in report
    assert summary["runs"][0]["peak"]["tool_breakdown"] == s["tool_breakdown"]
