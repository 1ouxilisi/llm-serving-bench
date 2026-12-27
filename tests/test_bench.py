#!/usr/bin/env python3
"""Tests for llm-serving-bench v2.

Run: python3 -m pytest -q tests
"""
from __future__ import annotations

import json
import os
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


def test_report_slo_section():
    run = _fake_run("tp1_cache_on", [
        _level(1, 100.0, 200.0, slo_attainment=1.0),
        _level(4, 300.0, 500.0, slo_attainment=0.75),
    ])
    run["slo_ttft_ms"] = 500.0
    run["slo_tpot_ms"] = 5.0
    report, summary = analyze.build_report([run])
    assert "SLO attain @peak" in report
    assert "## 5. SLO attainment & goodput" in report
    assert summary["runs"][0]["slo_ttft_ms"] == 500.0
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
        assert data["schema_version"] == "2.1"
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
