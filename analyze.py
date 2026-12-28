#!/usr/bin/env python3
"""Turn results/*.json from bench.py into a Markdown benchmark report.

Usage:
  python analyze.py results/
  python analyze.py results/ --out results/report.md --json-out results/summary.json

Tables:
  1. Run summary       : peak output tok/s, TTFT p95, error rate
  2. TP scaling        : speedup vs TP=1 within the same cache setting
  3. Prefix caching    : cache on vs off at the lowest common concurrency + peak tok/s
  4. Load curves       : closed-loop concurrency and open-loop request-rate curves
  5. SLO attainment    : optional, when bench.py ran with --slo-ttft-ms/--slo-tpot-ms
  6. Time-series       : optional, when bench.py ran with --bucket-seconds
  7. Server metrics    : optional, when bench.py ran with --metrics-url
  8. Server time-series: optional, when bench.py ran with --metrics-url and --bucket-seconds
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

POLICY_KEY_ORDER = (
    "fail_rate", "timeout_ms", "deadline_ms", "max_retries", "retry_backoff_ms",
    "retry_backoff_mode", "retry_backoff_max_ms",
)

TAG_RE = re.compile(r"^(?P<mock>mock_)?tp(?P<tp>\d+)_cache_(?P<cache>on|off)$")


def parse_tag(tag: str) -> dict[str, Any] | None:
    m = TAG_RE.match(tag or "")
    if not m:
        return None
    return {
        "mock": bool(m.group("mock")),
        "tp": int(m.group("tp")),
        "cache": m.group("cache"),
    }


def load(folder: str | Path) -> list[dict[str, Any]]:
    path = Path(folder)
    files = sorted(path.rglob("*.json")) if path.is_dir() else [path]
    by_tag: dict[str, dict[str, Any]] = {}
    for p in files:
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(d, dict) or "levels" not in d or not d.get("levels"):
            continue
        tag = str(d.get("tag") or p.stem)
        d["_source"] = str(p)
        prev = by_tag.get(tag)
        if prev is None or str(d.get("created_at", "")) >= str(prev.get("created_at", "")):
            by_tag[tag] = d
    runs = list(by_tag.values())

    def sort_key(r: dict[str, Any]):
        info = parse_tag(str(r.get("tag", "")))
        if info:
            return (0, info["mock"], info["tp"], info["cache"] != "on", str(r.get("tag", "")))
        return (1, False, 0, True, str(r.get("tag", "")))

    return sorted(runs, key=sort_key)


def level_key(lv: dict[str, Any]) -> tuple[str, float]:
    if lv.get("load_mode") == "open" or (
        lv.get("concurrency") is None and lv.get("request_rate_rps") is not None
    ):
        return ("open", float(lv.get("request_rate_rps", 0.0) or 0.0))
    try:
        return ("closed", float(int(lv.get("concurrency", 0) or 0)))
    except (TypeError, ValueError):
        return ("closed", 0.0)


def level_sort_key(key: tuple[str, float]) -> tuple[int, float]:
    return (0 if key[0] == "closed" else 1, key[1])


def level_label(key: tuple[str, float]) -> str:
    if key[0] == "open":
        return f"r={key[1]:g}rps"
    return f"c={int(key[1])}"


def level_map(run: dict[str, Any]) -> dict[tuple[str, float], dict[str, Any]]:
    return {level_key(lv): lv for lv in run.get("levels", [])}


def peak_level(run: dict[str, Any]) -> dict[str, Any]:
    levels = run.get("levels") or [{}]
    return max(levels, key=lambda lv: float(lv.get("output_tps", 0.0) or 0.0))


def pct_change(old: float, new: float) -> float | None:
    if old == 0:
        return None
    return (new - old) / old * 100.0


def fmt_pct(delta: float | None, *, lower_is_better: bool = False) -> str:
    if delta is None:
        return "n/a"
    if abs(delta) < 0.05:
        return "0.0%"
    arrow = "↑" if delta > 0 else "↓"
    return f"{'+' if delta > 0 else '-'}{abs(delta):.1f}% {arrow}"


def build_report(runs: list[dict[str, Any]]) -> tuple[str, dict[str, Any]]:
    generated = datetime.now(timezone.utc).isoformat()
    mock_detected = any(
        str(r.get("tag", "")).startswith("mock_") or str(r.get("model", "")).lower() == "mock"
        for r in runs
    )
    lines: list[str] = [
        "# LLM Serving Benchmark Report",
        "",
        f"- Generated: {generated}",
        f"- Runs: {len(runs)}",
    ]
    if mock_detected:
        lines.append("- **Mock data detected**: mock runs validate the harness only; they are NOT GPU serving performance.")
    lines.append("")

    if not runs:
        lines.extend(["No valid bench.py JSON results found.", ""])
        return "\n".join(lines), {"generated_at": generated, "runs": []}

    # 1. Run summary
    has_slo = any(peak_level(r).get("slo_attainment") is not None for r in runs)
    has_tool_calls = any(int(peak_level(r).get("tool_call_requests", 0) or 0) > 0 for r in runs)
    has_tool_loop = any(float(peak_level(r).get("avg_rounds", 1) or 1) > 1 for r in runs)
    has_tool_wait = any(float(peak_level(r).get("avg_tool_wait_ms", 0) or 0) > 0 for r in runs)
    has_retries = any(
        any(int(lv.get("total_retries", 0) or 0) > 0 or int(lv.get("retried_requests", 0) or 0) > 0
            for lv in r.get("levels", []))
        for r in runs
    )
    has_truncated = any(
        any(int(lv.get("truncated_requests", 0) or 0) > 0
            for lv in r.get("levels", []))
        for r in runs
    )
    has_itl = any(
        any(int(lv.get("itl_sample_count", 0) or 0) > 0
            for lv in r.get("levels", []))
        for r in runs
    )
    has_tool_faults = any(
        any(
            int(lv.get("tool_failed_calls", 0) or 0) > 0
            or int(lv.get("tool_retries", 0) or 0) > 0
            or int(lv.get("tool_failed_attempts", 0) or 0) > 0
            or int(lv.get("tool_timeout_attempts", 0) or 0) > 0
            or int(lv.get("tool_timeout_calls", 0) or 0) > 0
            or int(lv.get("tool_deadline_attempts", 0) or 0) > 0
            or int(lv.get("tool_deadline_calls", 0) or 0) > 0
            for lv in r.get("levels", [])
        )
        for r in runs
    )
    header = "| tag | model | prompt mode/style | peak output tok/s | tok/s/stream @peak | avg out tok @peak | peak at | TTFT p95 @peak | TPOT p50 @peak | error rate @peak |"
    divider = "|---|---|---|---|---|---|---|---|---|---|"
    if has_slo:
        header += " SLO attain @peak | goodput rps @peak |"
        divider += "---|---|"
    if has_tool_calls:
        header += " tool calls @peak |"
        divider += "---|"
    if has_tool_loop:
        header += " rounds @peak |"
        divider += "---|"
    if has_tool_wait:
        header += " tool wait @peak |"
        divider += "---|"
    if has_retries:
        header += " retries @peak |"
        divider += "---|"
    if has_truncated:
        header += " truncated @peak |"
        divider += "---|"
    if has_itl:
        header += " ITL p95 @peak |"
        divider += "---|"
    if has_tool_faults:
        header += " tool faults @peak |"
        divider += "---|"
    lines.extend(["## 1. Run summary", "", header, divider])
    run_summaries = []
    for r in runs:
        peak = peak_level(r)
        peak_key = level_key(peak)
        tag = str(r.get("tag", ""))
        info = parse_tag(tag) or {}
        summary = {
            "tag": tag,
            "model": r.get("model"),
            "tp": info.get("tp"),
            "cache": info.get("cache"),
            "mock_tag": bool(info.get("mock")),
            "prompt_mode": r.get("prompt_mode", "shared"),
            "prompt_style": r.get("prompt_style", "words"),
            "prompt_file": r.get("prompt_file"),
            "load_mode": r.get("load_mode", "closed"),
            "request_rates": r.get("request_rates"),
            "duration_s": r.get("duration_s"),
            "arrival_process": r.get("arrival_process"),
            "input_tokens": r.get("input_tokens_approx"),
            "output_tokens": r.get("output_tokens"),
            "num_prompts": r.get("num_prompts"),
            "soak_seconds": r.get("soak_seconds"),
            "bucket_seconds": r.get("bucket_seconds"),
            "metrics_url": r.get("metrics_url"),
            "metrics_interval": r.get("metrics_interval"),
            "max_tool_rounds": r.get("max_tool_rounds"),
            "max_retries": r.get("max_retries"),
            "retry_backoff_ms": r.get("retry_backoff_ms"),
            "retry_backoff_max_ms": r.get("retry_backoff_max_ms"),
            "strict_stream": r.get("strict_stream"),
            "tool_delay_ms": r.get("tool_delay_ms"),
            "tool_delay_jitter_ms": r.get("tool_delay_jitter_ms"),
            "tool_fail_rate": r.get("tool_fail_rate"),
            "max_tool_retries": r.get("max_tool_retries"),
            "tool_retry_backoff_ms": r.get("tool_retry_backoff_ms"),
            "tool_retry_backoff_mode": r.get("tool_retry_backoff_mode"),
            "tool_retry_backoff_max_ms": r.get("tool_retry_backoff_max_ms"),
            "tool_timeout_ms": r.get("tool_timeout_ms"),
            "tool_deadline_ms": r.get("tool_deadline_ms"),
            "tool_exec_mode": r.get("tool_exec_mode"),
            "slo_ttft_ms": r.get("slo_ttft_ms"),
            "slo_tpot_ms": r.get("slo_tpot_ms"),
            "slo_itl_p95_ms": r.get("slo_itl_p95_ms"),
            "slo_max_tool_failed_calls": r.get("slo_max_tool_failed_calls"),
            "slo_max_tool_retries": r.get("slo_max_tool_retries"),
            "slo_tool_limits": r.get("slo_tool_limits"),
            "peak": peak,
            "error_breakdown": [
                {"level": level_label(level_key(lv)), "error_kinds": lv.get("error_kinds")}
                for lv in r.get("levels", [])
                if lv.get("error_kinds")
            ],
            "truncated_breakdown": [
                {
                    "level": level_label(level_key(lv)),
                    "truncated_requests": lv.get("truncated_requests", 0),
                    "n": lv.get("n", 0),
                    "truncated_rate": lv.get("truncated_rate", 0.0),
                }
                for lv in r.get("levels", [])
                if int(lv.get("truncated_requests", 0) or 0) > 0
            ],
        }
        run_summaries.append(summary)
        err = peak.get("error_rate")
        if err is None:
            n = peak.get("n") or 0
            err = (peak.get("fail", 0) / n) if n else None
        err_txt = f"{err * 100:.1f}%" if isinstance(err, (int, float)) else "n/a"
        if peak_key[0] == "closed":
            denom = peak_key[1]
            peak_at = str(int(peak_key[1]))
        else:
            denom = float(peak.get("peak_in_flight") or 0)
            peak_at = f"{peak_key[1]:g} rps"
        per_stream = round(float(peak.get("output_tps", 0) or 0) / denom, 1) if denom else 0.0
        if r.get("prompt_mode") == "dataset":
            pf = r.get("prompt_file") or {}
            records = pf.get("records", "?")
            multi = pf.get("multi_turn_records", 0)
            prompt_desc = f"dataset({records} rec, {multi} multi-turn)"
            tool_records = pf.get("tool_records", 0)
            if tool_records:
                prompt_desc = f"dataset({records} rec, {multi} multi-turn, {tool_records} with tools)"
        else:
            prompt_desc = f"{r.get('prompt_mode', 'shared')}/{r.get('prompt_style', 'words')}"
        row = (
            f"| {tag} | {r.get('model', '-')} | {prompt_desc} | "
            f"{peak.get('output_tps', 0)} | {per_stream} | {peak.get('avg_output_tokens', '-')} | {peak_at} | "
            f"{peak.get('ttft_p95_ms', 0)} ms | {peak.get('tpot_p50_ms', 0)} ms | {err_txt} |"
        )
        if has_slo:
            slo_val = peak.get("slo_attainment")
            goodput_val = peak.get("goodput_rps")
            slo_txt = f"{float(slo_val) * 100:.1f}%" if isinstance(slo_val, (int, float)) else "n/a"
            goodput_txt = f"{float(goodput_val):.2f}" if isinstance(goodput_val, (int, float)) else "n/a"
            row += f" {slo_txt} | {goodput_txt} |"
        if has_tool_calls:
            tc_val = peak.get("tool_call_rate")
            tc_txt = f"{float(tc_val) * 100:.1f}%" if isinstance(tc_val, (int, float)) else "n/a"
            row += f" {tc_txt} |"
        if has_tool_loop:
            rounds_val = peak.get("avg_rounds")
            rounds_txt = f"{float(rounds_val):.2f}" if isinstance(rounds_val, (int, float)) else "n/a"
            row += f" {rounds_txt} |"
        if has_tool_wait:
            wait_val = peak.get("avg_tool_wait_ms")
            wait_txt = f"{float(wait_val):.1f} ms" if isinstance(wait_val, (int, float)) else "n/a"
            row += f" {wait_txt} |"
        if has_retries:
            retried_req = int(peak.get("retried_requests", 0) or 0)
            retry_total = int(peak.get("total_retries", 0) or 0)
            row += f" {retried_req} req / {retry_total} retry |"
        if has_truncated:
            trunc_rate = float(peak.get("truncated_rate", 0.0) or 0.0)
            row += f" {trunc_rate * 100:.1f}% |"
        if has_itl:
            itl_val = peak.get("itl_p95_ms")
            itl_txt = f"{float(itl_val):.2f} ms" if isinstance(itl_val, (int, float)) else "n/a"
            row += f" {itl_txt} |"
        if has_tool_faults:
            failed_calls = int(peak.get("tool_failed_calls", 0) or 0)
            tool_retries = int(peak.get("tool_retries", 0) or 0)
            timeout_calls = int(peak.get("tool_timeout_calls", 0) or 0)
            deadline_calls = int(peak.get("tool_deadline_calls", 0) or 0)
            failed_txt = f"{failed_calls} failed"
            details = []
            if timeout_calls > 0:
                details.append(f"{timeout_calls} timeout")
            if deadline_calls > 0:
                details.append(f"{deadline_calls} deadline")
            if details:
                failed_txt += f" ({', '.join(details)})"
            row += f" {failed_txt} / {tool_retries} retry |"
        lines.append(row)
    lines.append("")
    notes: list[str] = []
    for r in runs:
        tag = str(r.get("tag", "-"))
        for key, lv in sorted(level_map(r).items(), key=lambda kv: level_sort_key(kv[0])):
            ek = lv.get("error_kinds") or {}
            if ek:
                detail = ", ".join(f"{name}={int(count)}" for name, count in sorted(ek.items()))
                notes.append(f"- Failure kinds ({tag} {level_label(key)}): {detail}")
            trunc = int(lv.get("truncated_requests", 0) or 0)
            if trunc > 0:
                total = int(lv.get("n", 0) or 0)
                rate = float(lv.get("truncated_rate", 0.0) or 0.0)
                notes.append(
                    f"- Truncated streams ({tag} {level_label(key)}): {trunc}/{total} ({rate * 100:.1f}%)"
                )
            tool_attempts = int(lv.get("tool_attempts", 0) or 0)
            tool_retries = int(lv.get("tool_retries", 0) or 0)
            tool_failed_calls = int(lv.get("tool_failed_calls", 0) or 0)
            tool_failed_attempts = int(lv.get("tool_failed_attempts", 0) or 0)
            tool_timeout_attempts = int(lv.get("tool_timeout_attempts", 0) or 0)
            tool_timeout_calls = int(lv.get("tool_timeout_calls", 0) or 0)
            tool_deadline_attempts = int(lv.get("tool_deadline_attempts", 0) or 0)
            tool_deadline_calls = int(lv.get("tool_deadline_calls", 0) or 0)
            if tool_attempts > 0 and (
                tool_retries > 0 or tool_failed_attempts > 0 or tool_failed_calls > 0
                or tool_timeout_attempts > 0 or tool_timeout_calls > 0
                or tool_deadline_attempts > 0 or tool_deadline_calls > 0
            ):
                rate = float(lv.get("tool_failure_rate", 0.0) or 0.0)
                timeout_txt = ""
                if tool_timeout_attempts > 0:
                    timeout_rate = float(lv.get("tool_timeout_rate", 0.0) or 0.0)
                    timeout_txt += f", {tool_timeout_calls} timeout calls, timeout {timeout_rate * 100:.1f}%"
                if tool_deadline_attempts > 0 or tool_deadline_calls > 0:
                    deadline_rate = float(lv.get("tool_deadline_rate", 0.0) or 0.0)
                    timeout_txt += (
                        f", {tool_deadline_calls} deadline calls, "
                        f"deadline {deadline_rate * 100:.1f}%"
                    )
                notes.append(
                    f"- Tool faults ({tag} {level_label(key)}): {tool_failed_calls} final failed / "
                    f"{tool_retries} retry / {tool_attempts} attempts "
                    f"(attempt failure {rate * 100:.1f}%{timeout_txt})"
                )
            breakdown = lv.get("tool_breakdown")
            if isinstance(breakdown, dict) and breakdown:
                parts: list[str] = []
                for tool_name in sorted(breakdown):
                    raw_stat = breakdown[tool_name]
                    if not isinstance(raw_stat, dict):
                        continue
                    calls = int(raw_stat.get("calls", 0) or 0)
                    attempts = int(raw_stat.get("attempts", 0) or 0)
                    retries = int(raw_stat.get("retries", 0) or 0)
                    failed_calls = int(raw_stat.get("failed_calls", 0) or 0)
                    timeout_calls = int(raw_stat.get("timeout_calls", 0) or 0)
                    deadline_calls = int(raw_stat.get("deadline_calls", 0) or 0)
                    total_wait = float(raw_stat.get("total_wait_ms", 0.0) or 0.0)
                    raw_avg_wait = raw_stat.get("avg_wait_ms")
                    if isinstance(raw_avg_wait, (int, float)):
                        avg_wait = float(raw_avg_wait)
                    else:
                        avg_wait = total_wait / calls if calls > 0 else 0.0
                    raw_max_wait = raw_stat.get("max_call_wait_ms")
                    max_wait = float(raw_max_wait) if isinstance(raw_max_wait, (int, float)) else None
                    detail = f"{tool_name}: {calls} calls"
                    if attempts > 0:
                        detail += f" / {attempts} attempts"
                    if retries > 0:
                        detail += f" / {retries} retry"
                    if failed_calls > 0:
                        detail += f" / {failed_calls} failed"
                        sub: list[str] = []
                        if timeout_calls > 0:
                            sub.append(f"{timeout_calls} timeout")
                        if deadline_calls > 0:
                            sub.append(f"{deadline_calls} deadline")
                        if sub:
                            detail += f" ({', '.join(sub)})"
                    if total_wait > 0:
                        detail += f" / {total_wait:.1f} ms wait"
                        wait_bits = [f"avg {avg_wait:.1f} ms"]
                        if max_wait is not None:
                            wait_bits.append(f"max {max_wait:.1f} ms")
                        detail += f" ({', '.join(wait_bits)})"
                    parts.append(detail)
                if parts:
                    notes.append(
                        f"- Per-tool stats ({tag} {level_label(key)}): " + "; ".join(parts)
                    )
        max_retries = r.get("max_retries")
        if isinstance(max_retries, int) and max_retries > 0:
            base = r.get("retry_backoff_ms")
            cap = r.get("retry_backoff_max_ms")
            notes.append(
                f"- Retry policy ({tag}): max_retries={max_retries}, "
                f"backoff={base}–{cap} ms (exponential, capped)"
            )
        tool_fail_rate = r.get("tool_fail_rate")
        tool_retry_cap = r.get("max_tool_retries")
        tool_timeout_ms = r.get("tool_timeout_ms")
        tool_deadline_ms = r.get("tool_deadline_ms")
        if (
            (isinstance(tool_fail_rate, (int, float)) and tool_fail_rate > 0)
            or (isinstance(tool_retry_cap, int) and tool_retry_cap > 0)
            or (isinstance(tool_timeout_ms, (int, float)) and tool_timeout_ms > 0)
            or (isinstance(tool_deadline_ms, (int, float)) and tool_deadline_ms > 0)
        ):
            policy_note = (
                f"- Tool policy ({tag}): fail_rate={tool_fail_rate or 0}, "
                f"max_tool_retries={tool_retry_cap or 0}, "
                f"retry_backoff={r.get('tool_retry_backoff_ms', 0)} ms"
            )
            if r.get("tool_retry_backoff_mode") == "exponential":
                policy_note += (
                    f" (exponential, max={r.get('tool_retry_backoff_max_ms', 0)} ms)"
                )
            if isinstance(tool_timeout_ms, (int, float)) and tool_timeout_ms > 0:
                policy_note += f", timeout_ms={tool_timeout_ms:g}"
            if isinstance(tool_deadline_ms, (int, float)) and tool_deadline_ms > 0:
                policy_note += f", deadline_ms={tool_deadline_ms:g}"
            notes.append(policy_note)
        prompt_file = r.get("prompt_file")
        if isinstance(prompt_file, dict):
            policy_rules = int(prompt_file.get("tool_policy_rules", 0) or 0)
            if policy_rules > 0:
                policy_keys = prompt_file.get("tool_policy_keys")
                detail = ""
                if isinstance(policy_keys, dict):
                    parts = [
                        f"{key}={int(policy_keys.get(key, 0) or 0)}"
                        for key in POLICY_KEY_ORDER
                        if int(policy_keys.get(key, 0) or 0) > 0
                    ]
                    if parts:
                        detail = f" ({', '.join(parts)})"
                notes.append(
                    f"- Per-tool policies ({tag}): {policy_rules} rule(s) across "
                    f"{int(prompt_file.get('tool_policy_records', 0) or 0)} record(s){detail}"
                )
    if notes:
        lines.extend(notes)
        lines.append("")

    # 2. TP scaling
    parsed = [(r, parse_tag(str(r.get("tag", "")))) for r in runs]
    parsed = [(r, info) for r, info in parsed if info]
    lines.extend(["## 2. TP scaling", ""])
    if not parsed:
        lines.extend(["No tags matching `tp<N>_cache_<on|off>` (or `mock_` prefix).", ""])
    else:
        lines.extend([
            "| tag | TP | cache | peak output tok/s | speedup vs TP=1 (same cache) | TTFT p95 @peak |",
            "|---|---|---|---|---|---|",
        ])
        baselines: dict[str, float] = {}
        for r, info in sorted(parsed, key=lambda x: (x[1]["tp"], x[1]["cache"] != "on")):
            tag = str(r.get("tag", ""))
            peak_tps = float(peak_level(r).get("output_tps", 0.0) or 0.0)
            base = baselines.get(info["cache"])
            if base is None:
                base = peak_tps if peak_tps > 0 else 0.0
                baselines[info["cache"]] = base
            speedup = f"{peak_tps / base:.2f}x" if base > 0 else "n/a"
            lines.append(
                f"| {tag} | {info['tp']} | {info['cache']} | {peak_tps} | {speedup} | "
                f"{peak_level(r).get('ttft_p95_ms', 0)} ms |"
            )
        lines.append("")

    # 3. Prefix caching
    lines.extend(["## 3. Prefix caching (on vs off)", ""])
    pairs: list[dict[str, Any]] = []
    by_key = {(info["tp"], info["cache"]): r for r, info in parsed}
    tps = sorted({info["tp"] for _, info in parsed})
    if not tps:
        lines.extend(["No paired cache on/off runs.", ""])
    else:
        lines.extend([
            "| TP | 对比档位 | TTFT p95 关 | TTFT p95 开 | TTFT 变化 | 峰值 tok/s 关 | 峰值 tok/s 开 | 吞吐变化 |",
            "|---|---|---|---|---|---|---|---|",
        ])
        for tp in tps:
            r_on = by_key.get((tp, "on"))
            r_off = by_key.get((tp, "off"))
            if not r_on or not r_off:
                lines.append(f"| {tp} | - | - | - | - | - | - | 缺少同 TP 的 on/off 成对结果 |")
                continue
            m_on, m_off = level_map(r_on), level_map(r_off)
            common = sorted(set(m_on) & set(m_off), key=level_sort_key)
            compare_key = common[0] if common else None
            on_peak, off_peak = peak_level(r_on), peak_level(r_off)
            on_ttft = float(m_on[compare_key].get("ttft_p95_ms", 0)) if compare_key is not None else 0.0
            off_ttft = float(m_off[compare_key].get("ttft_p95_ms", 0)) if compare_key is not None else 0.0
            ttft_delta = pct_change(off_ttft, on_ttft)
            tps_delta = pct_change(float(off_peak.get("output_tps", 0) or 0), float(on_peak.get("output_tps", 0) or 0))
            lines.append(
                f"| {tp} | {level_label(compare_key) if compare_key is not None else '-'} | {off_ttft} ms | {on_ttft} ms | "
                f"{fmt_pct(ttft_delta, lower_is_better=True)} | {off_peak.get('output_tps', 0)} | "
                f"{on_peak.get('output_tps', 0)} | {fmt_pct(tps_delta)} |"
            )
            by_conc = []
            for key in common:
                on_c = float(m_on[key].get("ttft_p95_ms", 0))
                off_c = float(m_off[key].get("ttft_p95_ms", 0))
                item = {
                    "level": level_label(key),
                    "ttft_p95_off_ms": off_c,
                    "ttft_p95_on_ms": on_c,
                    "ttft_change_pct": None if pct_change(off_c, on_c) is None else round(pct_change(off_c, on_c), 2),
                }
                if key[0] == "closed":
                    item["concurrency"] = int(key[1])
                else:
                    item["request_rate_rps"] = float(key[1])
                by_conc.append(item)
            pairs.append({
                "tp": tp,
                "compare_level": level_label(compare_key) if compare_key is not None else None,
                "compare_concurrency": int(compare_key[1]) if compare_key is not None and compare_key[0] == "closed" else None,
                "compare_request_rate_rps": float(compare_key[1]) if compare_key is not None and compare_key[0] == "open" else None,
                "ttft_p95_off_ms": off_ttft,
                "ttft_p95_on_ms": on_ttft,
                "ttft_change_pct": None if ttft_delta is None else round(ttft_delta, 2),
                "peak_tps_off": off_peak.get("output_tps", 0),
                "peak_tps_on": on_peak.get("output_tps", 0),
                "peak_tps_change_pct": None if tps_delta is None else round(tps_delta, 2),
                "by_concurrency": by_conc,
            })
        lines.append("")
        lines.append("> TTFT 对比取该 TP 下 on/off 共有的最低档位；负值表示开启缓存后更好。")
        lines.append("")
        lines.append("各共同并发档 TTFT p95：")
        lines.append("")
        lines.append("| TP | 档位 | TTFT p95 关 | TTFT p95 开 | TTFT 变化 |")
        lines.append("|---|---|---|---|---|")
        for pair in pairs:
            for item in pair.get("by_concurrency", []):
                lines.append(
                    f"| {pair['tp']} | {item.get('level', item.get('concurrency'))} | {item['ttft_p95_off_ms']} ms | "
                    f"{item['ttft_p95_on_ms']} ms | {fmt_pct(item['ttft_change_pct'], lower_is_better=True)} |"
                )
        lines.append("")

    # 4. Load curves
    lines.extend(["## 4. Load curves (output tok/s / TTFT p95 ms)", ""])
    maps = {id(r): level_map(r) for r in runs}
    closed_keys = sorted(
        {key for m in maps.values() for key in m if key[0] == "closed"},
        key=level_sort_key,
    )
    open_keys = sorted(
        {key for m in maps.values() for key in m if key[0] == "open"},
        key=level_sort_key,
    )
    lines.append("### Closed-loop concurrency")
    if not closed_keys:
        lines.append("No closed-loop runs.")
    else:
        lines.append("| tag | " + " | ".join(level_label(k) for k in closed_keys) + " |")
        lines.append("|---|" + "---|" * len(closed_keys))
        for r in runs:
            m = maps[id(r)]
            if not any(k in m for k in closed_keys):
                continue
            cells = []
            for key in closed_keys:
                lv = m.get(key)
                if not lv:
                    cells.append("-")
                else:
                    fail = lv.get("fail", 0)
                    suffix = f" / fail {fail}" if fail else ""
                    cells.append(f"{lv.get('output_tps', 0)} / {lv.get('ttft_p95_ms', 0)} ms{suffix}")
            lines.append(f"| {r.get('tag', '-')} | " + " | ".join(cells) + " |")
    lines.append("")
    if open_keys:
        lines.extend([
            "### Open-loop request rate",
            "",
            "| tag | target rps | peak in-flight | output tok/s | TTFT p95 ms | TTFT p99 ms | error rate @level |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for r in runs:
            m = maps[id(r)]
            for key in open_keys:
                lv = m.get(key)
                if not lv:
                    continue
                err = float(lv.get("error_rate", 0.0) or 0.0)
                lines.append(
                    f"| {r.get('tag', '-')} | {key[1]:g} | {lv.get('peak_in_flight', '-')} | "
                    f"{lv.get('output_tps', 0)} | {lv.get('ttft_p95_ms', 0)} ms | "
                    f"{lv.get('ttft_p99_ms', 0)} ms | {err * 100:.1f}% |"
                )
        lines.append("")

    # 5. SLO attainment (optional)
    slo_runs = [
        r for r in runs
        if any(lv.get("slo_attainment") is not None for lv in r.get("levels", []))
    ]
    if slo_runs:
        lines.extend([
            "## 5. SLO attainment & goodput",
            "",
            "> SLO attainment = SLO-meeting requests / all requests; goodput = SLO-meeting successful requests per wall-clock second.",
            "",
            "| tag | level | SLO limits | goodput rps | SLO attainment | Failure attribution |",
            "|---|---|---|---|---|---|",
        ])
        for r in slo_runs:
            for key, lv in sorted(level_map(r).items(), key=lambda kv: level_sort_key(kv[0])):
                if lv.get("slo_attainment") is None:
                    continue
                limits = []
                if lv.get("slo_ttft_ms") is not None:
                    limits.append(f"TTFT <= {lv['slo_ttft_ms']:g} ms")
                if lv.get("slo_tpot_ms") is not None:
                    limits.append(f"TPOT <= {lv['slo_tpot_ms']:g} ms")
                if lv.get("slo_itl_p95_ms") is not None:
                    limits.append(f"ITL p95 <= {lv['slo_itl_p95_ms']:g} ms")
                if lv.get("slo_max_tool_failed_calls") is not None:
                    limits.append(f"tool failed calls <= {lv['slo_max_tool_failed_calls']}")
                if lv.get("slo_max_tool_retries") is not None:
                    limits.append(f"tool retries <= {lv['slo_max_tool_retries']}")
                for item in lv.get("slo_tool_limits") or []:
                    if not isinstance(item, dict):
                        continue
                    tool_name = item.get("tool", "-")
                    metric = item.get("metric", "-")
                    limit = item.get("limit")
                    if not isinstance(limit, (int, float)):
                        continue
                    suffix = " ms" if metric == "max_call_wait_ms" else ""
                    limits.append(f"tool[{tool_name}].{metric} <= {limit:g}{suffix}")
                fail_counts = lv.get("slo_fail_counts")
                fail_items: list[tuple[str, int]] = []
                if isinstance(fail_counts, dict):
                    for reason, count in fail_counts.items():
                        if isinstance(count, (int, float)) and int(count) > 0:
                            fail_items.append((str(reason), int(count)))
                fail_items.sort(key=lambda kv: (-kv[1], kv[0]))
                fail_text = ", ".join(f"{k}={v}" for k, v in fail_items) or "-"
                lines.append(
                    f"| {r.get('tag', '-')} | {level_label(key)} | {', '.join(limits) or '-'} | "
                    f"{lv.get('goodput_rps', 0)} | {float(lv.get('slo_attainment', 0)) * 100:.1f}% | "
                    f"{fail_text} |"
                )
        lines.append("")

    # 6. Time-series stability (optional, when --bucket-seconds was enabled)
    series_entries: list[dict[str, Any]] = []
    for r in runs:
        for key, lv in sorted(level_map(r).items(), key=lambda kv: level_sort_key(kv[0])):
            if lv.get("series"):
                series_entries.append({
                    "tag": str(r.get("tag", "-")),
                    "level": level_label(key),
                    "level_key": key,
                    "series": lv.get("series") or [],
                    "stability": lv.get("stability") or {},
                })
    if series_entries:
        lines.extend([
            "## 6. Time-series stability (soak)",
            "",
            "> Requests are bucketed by completion time. Throughput uses each bucket's actual width; drift/CV use full buckets only (trailing partial bucket excluded). Drift compares the mean of the second half vs the first half; CV = std/mean of per-bucket output tok/s.",
            "",
            "| tag | level | bucket_s | buckets | mean output tok/s | CV% | tok/s drift | TTFT p95 drift | error buckets | max error rate | min SLO attain |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for entry in series_entries:
            st = entry["stability"]
            cv = st.get("output_tps_cv_pct")
            tps_drift = st.get("output_tps_drift_pct")
            ttft_drift = st.get("ttft_p95_drift_pct")
            slo_min = st.get("slo_attainment_min")
            lines.append(
                f"| {entry['tag']} | {entry['level']} | {st.get('bucket_seconds', '-')} | "
                f"{st.get('non_empty_buckets', 0)}/{st.get('total_buckets', 0)} | "
                f"{st.get('mean_output_tps', '-')} | "
                f"{f'{cv:.1f}%' if isinstance(cv, (int, float)) else 'n/a'} | "
                f"{fmt_pct(tps_drift)} | {fmt_pct(ttft_drift, lower_is_better=True)} | "
                f"{st.get('error_buckets', 0)} | "
                f"{float(st.get('max_error_rate', 0.0)) * 100:.1f}% | "
                f"{f'{float(slo_min) * 100:.1f}%' if isinstance(slo_min, (int, float)) else 'n/a'} |"
            )
        lines.append("")
        for entry in series_entries:
            series = entry["series"]
            if len(series) > 60:
                lines.append(f"> {entry['tag']} {entry['level']}: {len(series)} buckets omitted from Markdown; full series is in summary.json.")
                lines.append("")
                continue
            lines.extend([
                f"### Time series: {entry['tag']} {entry['level']}",
                "",
                "| bucket | start_s | n | ok | fail | output tok/s | rps | TTFT p95 ms | TPOT p95 ms | error rate | SLO attain |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ])
            for b in series:
                ttft = b.get("ttft_p95_ms")
                tpot = b.get("tpot_p95_ms")
                slo = b.get("slo_attainment")
                lines.append(
                    f"| {b.get('bucket', '-')} | {b.get('start_s', '-')} | {b.get('n', 0)} | "
                    f"{b.get('ok', 0)} | {b.get('fail', 0)} | {b.get('output_tps', 0)} | "
                    f"{b.get('rps', 0)} | {f'{ttft} ms' if ttft is not None else '-'} | "
                    f"{f'{tpot} ms' if tpot is not None else '-'} | "
                    f"{float(b.get('error_rate', 0.0)) * 100:.1f}% | "
                    f"{f'{float(slo) * 100:.1f}%' if isinstance(slo, (int, float)) else '-'} |"
                )
            lines.append("")

    # 7. Server metrics (optional, when --metrics-url was used)
    server_entries: list[dict[str, Any]] = []
    for r in runs:
        for key, lv in sorted(level_map(r).items(), key=lambda kv: level_sort_key(kv[0])):
            sm = lv.get("server_metrics")
            if isinstance(sm, dict) and sm.get("enabled"):
                server_entries.append({
                    "tag": str(r.get("tag", "-")),
                    "level": level_label(key),
                    "server_metrics": sm,
                })
    if server_entries:
        def _num(val: Any, fmt: str = "{:.1f}") -> str:
            return fmt.format(val) if isinstance(val, (int, float)) else "n/a"

        lines.extend([
            "## 7. Server metrics (vLLM Prometheus)",
            "",
            "> Scraped from `--metrics-url` at level start, every `--metrics-interval` seconds, and level end. Counters are deltas over the level; cache hit = prefix_cache_hits / prefix_cache_queries; KV cache usage is the peak raw gauge (vLLM reports 0-1).",
            "",
            "| tag | level | samples | prompt tok/s | gen tok/s | req/s | cache hit | KV cache max | running max | waiting max | preemptions |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for entry in server_entries:
            sm = entry["server_metrics"]
            rates = sm.get("rates") or {}
            gauges = sm.get("gauges") or {}
            counters = sm.get("counters") or {}

            def _gauge_max(name: str) -> Any:
                return ((gauges.get(name) or {}).get("max"))

            cache_rate = sm.get("prefix_cache_hit_rate")
            cache_txt = f"{float(cache_rate) * 100:.1f}%" if isinstance(cache_rate, (int, float)) else "n/a"
            kv_max = _gauge_max("kv_cache_usage_perc")
            kv_txt = f"{float(kv_max) * 100:.1f}%" if isinstance(kv_max, (int, float)) else "n/a"
            lines.append(
                f"| {entry['tag']} | {entry['level']} | {sm.get('samples', 0)} | "
                f"{_num(rates.get('prompt_tokens_per_s'))} | "
                f"{_num(rates.get('generation_tokens_per_s'))} | "
                f"{_num(rates.get('request_success_per_s'), '{:.2f}')} | "
                f"{cache_txt} | {kv_txt} | "
                f"{_num(_gauge_max('num_requests_running'))} | "
                f"{_num(_gauge_max('num_requests_waiting'))} | "
                f"{_num(counters.get('preemptions'), '{:.0f}')} |"
            )
        lines.append("")
        for entry in server_entries:
            warns = (entry["server_metrics"].get("warnings") or [])
            if warns:
                lines.append(f"> Server metrics warnings for {entry['tag']} {entry['level']}: {'; '.join(map(str, warns))}")
                lines.append("")

    # 8. Server metrics time series (optional, when both --metrics-url and --bucket-seconds)
    server_series_entries: list[dict[str, Any]] = []
    for r in runs:
        for key, lv in sorted(level_map(r).items(), key=lambda kv: level_sort_key(kv[0])):
            ss = lv.get("server_series")
            if isinstance(ss, dict) and ss.get("buckets"):
                server_series_entries.append({
                    "tag": str(r.get("tag", "-")),
                    "level": level_label(key),
                    "server_series": ss,
                })
    if server_series_entries:
        lines.extend([
            "## 8. Server metrics time series (vLLM Prometheus)",
            "",
            "> Prometheus snapshots aligned to the same `--bucket-seconds` buckets as section 6. Counter deltas use the last snapshot of the previous bucket as baseline; rates divide the delta by the actual snapshot time span; gauge columns show the bucket max.",
            "",
            "| tag | level | bucket_s | buckets | samples |",
            "|---|---|---:|---:|---:|",
        ])
        for entry in server_series_entries:
            ss = entry["server_series"]
            lines.append(
                f"| {entry['tag']} | {entry['level']} | {ss.get('bucket_seconds', '-')} | "
                f"{len(ss.get('buckets') or [])} | {ss.get('samples_total', 0)} |"
            )
        lines.append("")
        for entry in server_series_entries:
            buckets = entry["server_series"].get("buckets") or []
            if len(buckets) > 60:
                lines.append(
                    f"> {entry['tag']} {entry['level']}: {len(buckets)} server buckets omitted from Markdown; "
                    "full series is in summary.json."
                )
                lines.append("")
                continue
            lines.extend([
                f"### Server time series: {entry['tag']} {entry['level']}",
                "",
                "| bucket | start_s | samples | prompt tok/s | gen tok/s | req/s | cache hit | preemptions | KV cache max | running max | waiting max |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ])

            def _srv_num(val: Any, fmt: str = "{:.1f}") -> str:
                return fmt.format(val) if isinstance(val, (int, float)) else "n/a"

            for b in buckets:
                rates = b.get("rates") or {}
                gauges = b.get("gauges") or {}
                counters = b.get("counters") or {}

                def _srv_max(name: str) -> Any:
                    return ((gauges.get(name) or {}).get("max"))

                cache_rate = b.get("prefix_cache_hit_rate")
                cache_txt = f"{float(cache_rate) * 100:.1f}%" if isinstance(cache_rate, (int, float)) else "n/a"
                kv_max = _srv_max("kv_cache_usage_perc")
                kv_txt = f"{float(kv_max) * 100:.1f}%" if isinstance(kv_max, (int, float)) else "n/a"
                lines.append(
                    f"| {b.get('bucket', '-')} | {b.get('start_s', '-')} | {b.get('samples', 0)} | "
                    f"{_srv_num(rates.get('prompt_tokens_per_s'))} | "
                    f"{_srv_num(rates.get('generation_tokens_per_s'))} | "
                    f"{_srv_num(rates.get('request_success_per_s'), '{:.2f}')} | "
                    f"{cache_txt} | {_srv_num(counters.get('preemptions'), '{:.0f}')} | "
                    f"{kv_txt} | {_srv_num(_srv_max('num_requests_running'))} | "
                    f"{_srv_num(_srv_max('num_requests_waiting'))} |"
                )
            lines.append("")

    summary = {
        "generated_at": generated,
        "mock_detected": mock_detected,
        "runs": run_summaries,
        "cache_pairs": pairs,
    }
    if series_entries:
        by_run_tag: dict[str, list[dict[str, Any]]] = {}
        for entry in series_entries:
            by_run_tag.setdefault(entry["tag"], []).append({
                "level": entry["level"],
                "stability": entry["stability"],
                "series": entry["series"],
            })
        for run_summary in run_summaries:
            entries = by_run_tag.get(run_summary["tag"])
            if entries:
                run_summary["time_series"] = entries
    if server_entries:
        by_server_tag: dict[str, list[dict[str, Any]]] = {}
        for entry in server_entries:
            by_server_tag.setdefault(entry["tag"], []).append({
                "level": entry["level"],
                **entry["server_metrics"],
            })
        for run_summary in run_summaries:
            entries = by_server_tag.get(run_summary["tag"])
            if entries:
                run_summary["server_metrics"] = entries
    if server_series_entries:
        by_ss_tag: dict[str, list[dict[str, Any]]] = {}
        for entry in server_series_entries:
            by_ss_tag.setdefault(entry["tag"], []).append({
                "level": entry["level"],
                "bucket_seconds": entry["server_series"].get("bucket_seconds"),
                "buckets": entry["server_series"].get("buckets") or [],
            })
        for run_summary in run_summaries:
            entries = by_ss_tag.get(run_summary["tag"])
            if entries:
                run_summary["server_time_series"] = entries
    return "\n".join(lines), summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Analyze llm-serving-bench JSON results into a Markdown report")
    ap.add_argument("folder", nargs="?", default="results")
    ap.add_argument("--out", default="", help="write Markdown report to this file (also printed)")
    ap.add_argument("--json-out", default="", help="write machine-readable summary JSON to this file")
    args = ap.parse_args(argv)

    runs = load(args.folder)
    report, summary = build_report(runs)
    print(report)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report + "\n", encoding="utf-8")
        print(f"report -> {args.out}", file=sys.stderr)
    if args.json_out:
        json_path = Path(args.json_out)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"summary -> {args.json_out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
