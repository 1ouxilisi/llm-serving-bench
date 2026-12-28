#!/usr/bin/env python3
"""Regression gate for raw llm-serving-bench JSON results.

Compares a candidate run against a baseline at each common load level
(closed-loop concurrency c=<n> or open-loop request rate r=<n>rps):
  * throughput drop (output tok/s)
  * TTFT p95 increase
  * TPOT p95 increase
  * candidate error rate ceiling
  * optional candidate retry-rate and truncated-stream-rate ceilings
  * optional candidate tool failure/retry-rate ceilings and tool-wait increase check
    when benchmarks carried simulated tool failures (v0.19+ tool-loop runs)
  * optional candidate ITL p95 / max ceilings when benchmarks carried ITL samples
  * optional SLO attainment drop when both runs used --slo-ttft-ms/--slo-tpot-ms
  * optional soak stability checks when levels carry --bucket-seconds data:
    throughput drift, TTFT p95 drift, throughput CV, max bucket error rate,
    and optional minimum bucket SLO attainment
  * optional server-side health checks when thresholds are given and the
    candidate carries vLLM Prometheus server_metrics (--metrics-url):
    minimum prefix cache hit rate, maximum KV cache usage, maximum preemptions

Exit codes:
  0 = pass
  2 = regression or missing concurrency coverage
  1 = invalid input

Usage:
  python gate.py --baseline results/base/tp1_cache_on.json \
      --candidate results/cand/tp1_cache_on.json \
      --max-tps-drop-pct 10 --max-ttft-increase-pct 20 --max-tpot-increase-pct 20 \
      --max-error-rate 0.01 --out gate.md --json-out gate.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

TOOL_LIMIT_RATE_METRICS = ("failure_rate", "retry_rate", "timeout_rate", "deadline_rate")
TOOL_LIMIT_WAIT_METRICS = ("avg_wait_ms", "max_call_wait_ms")
TOOL_LIMIT_METRICS = TOOL_LIMIT_RATE_METRICS + TOOL_LIMIT_WAIT_METRICS


def parse_tool_limits(specs: list[str] | None) -> list[dict[str, Any]]:
    """Parse repeatable TOOL:METRIC=VALUE per-tool gate limits."""
    parsed: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for raw in specs or []:
        text = str(raw).strip()
        if not text or "=" not in text:
            raise ValueError(
                f"invalid --tool-limit {raw!r}: expected TOOL:METRIC=VALUE"
            )
        left, _, right = text.partition("=")
        if ":" not in left:
            raise ValueError(
                f"invalid --tool-limit {raw!r}: expected TOOL:METRIC=VALUE"
            )
        tool_name, _, metric = left.rpartition(":")
        tool_name = tool_name.strip()
        metric = metric.strip()
        if not tool_name:
            raise ValueError(f"invalid --tool-limit {raw!r}: tool name is empty")
        if metric not in TOOL_LIMIT_METRICS:
            raise ValueError(
                f"invalid --tool-limit {raw!r}: metric must be one of "
                f"{', '.join(TOOL_LIMIT_METRICS)}"
            )
        try:
            value = float(right.strip())
        except ValueError as exc:
            raise ValueError(f"invalid --tool-limit {raw!r}: value is not a number") from exc
        if metric in TOOL_LIMIT_RATE_METRICS:
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"invalid --tool-limit {raw!r}: rate must be between 0 and 1")
        else:
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"invalid --tool-limit {raw!r}: latency limit must be >= 0 milliseconds")
        key = (tool_name, metric)
        if key in seen:
            raise ValueError(f"duplicate --tool-limit for {tool_name}:{metric}")
        seen.add(key)
        parsed.append({"tool": tool_name, "metric": metric, "threshold": value})
    return parsed


SLO_FAILURE_REASONS = (
    "ttft_ms", "tpot_ms", "itl_p95_ms",
    "tool_failed_calls", "tool_retries", "tool_stats", "request_failed",
)
SLO_TOOL_FAILURE_METRICS = (
    "failed_calls", "retries", "timeout_calls", "deadline_calls", "max_call_wait_ms",
)


def parse_slo_failure_limits(specs: list[str] | None) -> list[dict[str, Any]]:
    """Parse repeatable REASON=RATE ceilings for slo_fail_counts rates."""
    parsed: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw in specs or []:
        text = str(raw).strip()
        if not text or "=" not in text:
            raise ValueError(
                f"invalid --slo-fail-limit {raw!r}: expected REASON=RATE"
            )
        reason, _, right = text.partition("=")
        reason = reason.strip()
        if not reason:
            raise ValueError(f"invalid --slo-fail-limit {raw!r}: reason is empty")
        if reason not in SLO_FAILURE_REASONS:
            if not reason.startswith("tool[") or "]." not in reason:
                raise ValueError(
                    f"invalid --slo-fail-limit {raw!r}: reason must be one of "
                    f"{', '.join(SLO_FAILURE_REASONS)} or tool[TOOL].METRIC"
                )
            rest = reason[len("tool["):]
            tool_name, _, metric = rest.partition("].")
            if not tool_name or not metric:
                raise ValueError(
                    f"invalid --slo-fail-limit {raw!r}: expected tool[TOOL].METRIC"
                )
            if metric not in SLO_TOOL_FAILURE_METRICS:
                raise ValueError(
                    f"invalid --slo-fail-limit {raw!r}: tool metric must be one of "
                    f"{', '.join(SLO_TOOL_FAILURE_METRICS)}"
                )
        try:
            value = float(right.strip())
        except ValueError as exc:
            raise ValueError(f"invalid --slo-fail-limit {raw!r}: rate is not a number") from exc
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(f"invalid --slo-fail-limit {raw!r}: rate must be between 0 and 1")
        if reason in seen:
            raise ValueError(f"duplicate --slo-fail-limit for {reason}")
        seen.add(reason)
        parsed.append({"reason": reason, "threshold": value})
    return parsed


def _tool_limit_metric_name(tool_name: str, metric: str) -> str:
    return f"tool[{tool_name}].{metric}"


def _is_tool_limit_rate_metric(metric: str) -> bool:
    return metric.startswith("tool[") and metric.endswith("_rate")


def _is_tool_limit_wait_metric(metric: str) -> bool:
    return metric.startswith("tool[") and metric.endswith("_ms")


def _is_slo_fail_metric(metric: str) -> bool:
    return metric.startswith("slo_fail[") and metric.endswith("]")


def _is_rate_metric(metric: str) -> bool:
    return metric in (
        "error_rate", "retry_rate", "truncated_rate",
        "tool_failure_rate", "tool_retry_rate", "tool_timeout_rate",
        "tool_deadline_rate", "slo_attainment",
        "stability_max_error_rate", "stability_slo_attainment_min",
    ) or _is_tool_limit_rate_metric(metric) or _is_slo_fail_metric(metric)


METRIC_LABELS = {
    "output_tps": "output tok/s",
    "ttft_p95_ms": "TTFT p95 ms",
    "tpot_p95_ms": "TPOT p95 ms",
    "error_rate": "error rate",
    "retry_rate": "retry rate",
    "truncated_rate": "truncated rate",
    "tool_failure_rate": "tool failure rate",
    "tool_retry_rate": "tool retry rate",
    "tool_timeout_rate": "tool timeout rate",
    "tool_deadline_rate": "tool deadline rate",
    "avg_tool_wait_ms": "avg tool wait ms",
    "itl_p95_ms": "ITL p95 ms",
    "itl_max_ms": "ITL max ms",
    "slo_attainment": "SLO attainment",
    "output_tps_drift_pct": "stability throughput drift",
    "ttft_p95_drift_pct": "stability TTFT p95 drift",
    "output_tps_cv_pct": "stability throughput CV",
    "stability_max_error_rate": "stability max bucket error rate",
    "stability_slo_attainment_min": "stability min SLO attainment",
    "server_prefix_cache_hit_rate": "server prefix cache hit rate",
    "server_kv_cache_usage_max": "server KV cache usage max",
    "server_preemptions": "server preemptions",
    "server_metrics": "server metrics",
}


def level_key(lv: dict[str, Any]) -> tuple[str, float] | None:
    if lv.get("load_mode") == "open" or (
        lv.get("concurrency") is None and lv.get("request_rate_rps") is not None
    ):
        try:
            return ("open", float(lv.get("request_rate_rps")))
        except (TypeError, ValueError):
            return None
    try:
        return ("closed", float(int(lv.get("concurrency", 0))))
    except (TypeError, ValueError):
        return None


def level_sort_key(key: tuple[str, float]) -> tuple[int, float]:
    return (0 if key[0] == "closed" else 1, key[1])


def key_fields(key: tuple[str, float]) -> dict[str, Any]:
    if key[0] == "open":
        return {"load_mode": "open", "concurrency": None, "request_rate_rps": key[1]}
    return {"load_mode": "closed", "concurrency": int(key[1]), "request_rate_rps": None}


def fields_label(fields: dict[str, Any]) -> str:
    if fields.get("load_mode") == "open" or (
        fields.get("concurrency") is None and fields.get("request_rate_rps") is not None
    ):
        return f"r={float(fields.get('request_rate_rps', 0.0) or 0.0):g}rps"
    return f"c={fields.get('concurrency')}"


def key_label(key: tuple[str, float]) -> str:
    if key[0] == "open":
        return f"r={key[1]:g}rps"
    return f"c={int(key[1])}"


def level_value(key: tuple[str, float]) -> int | float:
    return int(key[1]) if key[0] == "closed" else float(key[1])


def level_map(run: dict[str, Any]) -> dict[tuple[str, float], dict[str, Any]]:
    out: dict[tuple[str, float], dict[str, Any]] = {}
    for lv in run.get("levels") or []:
        key = level_key(lv)
        if key is not None:
            out[key] = lv
    return out


def load_run(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("levels"), list) or not data["levels"]:
        raise ValueError(f"{p} is not a raw bench.py result (missing non-empty 'levels')")
    return data


def pct_change(base: float, cand: float) -> float | None:
    if base == 0:
        return None
    return (cand - base) / base * 100.0


def _round_opt(value: Any) -> float | None:
    if isinstance(value, (int, float)):
        return round(float(value), 4)
    return None


def _check(
    metric: str,
    baseline: float | None,
    candidate: float | None,
    *,
    passed: bool,
    detail: str,
    delta_pct: float | None = None,
    delta_pp: float | None = None,
    threshold: float | None = None,
) -> dict[str, Any]:
    return {
        "metric": metric,
        "baseline": _round_opt(baseline),
        "candidate": _round_opt(candidate),
        "delta_pct": None if delta_pct is None else round(delta_pct, 2),
        "delta_pp": None if delta_pp is None else round(delta_pp, 2),
        "threshold": threshold,
        "passed": bool(passed),
        "detail": detail,
    }


def evaluate_gate(
    base_run: dict[str, Any],
    cand_run: dict[str, Any],
    *,
    max_tps_drop_pct: float = 10.0,
    max_ttft_increase_pct: float = 20.0,
    max_tpot_increase_pct: float = 20.0,
    max_error_rate: float = 0.01,
    max_retry_rate: float | None = None,
    max_truncated_rate: float | None = None,
    max_tool_failure_rate: float | None = None,
    max_tool_retry_rate: float | None = None,
    max_tool_timeout_rate: float | None = None,
    max_tool_deadline_rate: float | None = None,
    tool_limits: list[str] | None = None,
    max_tool_wait_increase_pct: float | None = None,
    max_itl_p95_ms: float | None = None,
    max_itl_max_ms: float | None = None,
    max_slo_drop_points: float | None = None,
    slo_failure_limits: list[str] | None = None,
    max_output_tps_drift_pct: float | None = 15.0,
    max_ttft_p95_drift_pct: float | None = 25.0,
    max_output_tps_cv_pct: float | None = None,
    max_stability_error_rate: float = 0.01,
    min_stability_slo_attainment: float | None = None,
    min_prefix_cache_hit_rate: float | None = None,
    max_kv_cache_usage: float | None = None,
    max_preemptions: float | None = None,
    allow_missing: bool = False,
    baseline_path: str = "",
    candidate_path: str = "",
) -> dict[str, Any]:
    parsed_tool_limits = parse_tool_limits(tool_limits)
    parsed_slo_failure_limits = parse_slo_failure_limits(slo_failure_limits)
    base_map = level_map(base_run)
    cand_map = level_map(cand_run)
    common = sorted(set(base_map) & set(cand_map), key=level_sort_key)
    missing_keys_candidate = sorted(set(base_map) - set(cand_map), key=level_sort_key)
    missing_keys_baseline = sorted(set(cand_map) - set(base_map), key=level_sort_key)
    missing_in_candidate = [level_value(k) for k in missing_keys_candidate]
    missing_in_baseline = [level_value(k) for k in missing_keys_baseline]

    levels: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for c in common:
        b = base_map[c]
        k = cand_map[c]
        checks: list[dict[str, Any]] = []

        # Throughput: lower is worse.
        b_tps = float(b.get("output_tps", 0.0) or 0.0)
        k_tps = float(k.get("output_tps", 0.0) or 0.0)
        d_tps = pct_change(b_tps, k_tps)
        if d_tps is None:
            tps_check = _check(
                "output_tps", b_tps, k_tps, passed=False,
                detail="baseline output_tps is 0; cannot compute throughput regression",
                threshold=max_tps_drop_pct,
            )
        else:
            drop_pct = -d_tps
            tps_pass = drop_pct <= max_tps_drop_pct
            detail = (
                f"drop {drop_pct:.1f}% > allowed {max_tps_drop_pct:.1f}%"
                if not tps_pass
                else f"drop {max(drop_pct, 0.0):.1f}% <= allowed {max_tps_drop_pct:.1f}%"
            )
            tps_check = _check(
                "output_tps", b_tps, k_tps, passed=tps_pass, detail=detail,
                delta_pct=d_tps, threshold=max_tps_drop_pct,
            )
        checks.append(tps_check)

        # TTFT p95: higher is worse.
        b_ttft = float(b.get("ttft_p95_ms", 0.0) or 0.0)
        k_ttft = float(k.get("ttft_p95_ms", 0.0) or 0.0)
        d_ttft = pct_change(b_ttft, k_ttft)
        if d_ttft is None:
            ttft_check = _check(
                "ttft_p95_ms", b_ttft, k_ttft, passed=False,
                detail="baseline TTFT p95 is 0; cannot compute latency regression",
                threshold=max_ttft_increase_pct,
            )
        else:
            ttft_pass = d_ttft <= max_ttft_increase_pct
            detail = (
                f"increase {d_ttft:.1f}% > allowed {max_ttft_increase_pct:.1f}%"
                if not ttft_pass
                else f"increase {d_ttft:.1f}% <= allowed {max_ttft_increase_pct:.1f}%"
            )
            ttft_check = _check(
                "ttft_p95_ms", b_ttft, k_ttft, passed=ttft_pass, detail=detail,
                delta_pct=d_ttft, threshold=max_ttft_increase_pct,
            )
        checks.append(ttft_check)

        # TPOT p95: higher is worse.
        b_tpot = float(b.get("tpot_p95_ms", 0.0) or 0.0)
        k_tpot = float(k.get("tpot_p95_ms", 0.0) or 0.0)
        d_tpot = pct_change(b_tpot, k_tpot)
        if d_tpot is None:
            tpot_check = _check(
                "tpot_p95_ms", b_tpot, k_tpot, passed=False,
                detail="baseline TPOT p95 is 0; cannot compute latency regression",
                threshold=max_tpot_increase_pct,
            )
        else:
            tpot_pass = d_tpot <= max_tpot_increase_pct
            detail = (
                f"increase {d_tpot:.1f}% > allowed {max_tpot_increase_pct:.1f}%"
                if not tpot_pass
                else f"increase {d_tpot:.1f}% <= allowed {max_tpot_increase_pct:.1f}%"
            )
            tpot_check = _check(
                "tpot_p95_ms", b_tpot, k_tpot, passed=tpot_pass, detail=detail,
                delta_pct=d_tpot, threshold=max_tpot_increase_pct,
            )
        checks.append(tpot_check)

        # Error rate: candidate absolute ceiling.
        b_err = float(b.get("error_rate", 0.0) or 0.0)
        k_err = float(k.get("error_rate", 0.0) or 0.0)
        err_pass = k_err <= max_error_rate
        err_detail = (
            f"{k_err * 100:.2f}% > allowed {max_error_rate * 100:.2f}%"
            if not err_pass
            else f"{k_err * 100:.2f}% <= allowed {max_error_rate * 100:.2f}%"
        )
        checks.append(_check(
            "error_rate", b_err, k_err, passed=err_pass, detail=err_detail,
            delta_pp=(k_err - b_err) * 100.0, threshold=max_error_rate,
        ))

        # Retry rate: candidate absolute ceiling (optional). Missing field on
        # an old candidate fails loudly when the threshold is enabled.
        if max_retry_rate is not None:
            b_retry_raw = b.get("retry_rate")
            k_retry_raw = k.get("retry_rate")
            b_retry = float(b_retry_raw) if isinstance(b_retry_raw, (int, float)) else None
            if isinstance(k_retry_raw, (int, float)):
                k_retry = float(k_retry_raw)
                retry_pass = k_retry <= float(max_retry_rate)
                retry_detail = (
                    f"{k_retry * 100:.2f}% > allowed {max_retry_rate * 100:.2f}%"
                    if not retry_pass
                    else f"{k_retry * 100:.2f}% <= allowed {max_retry_rate * 100:.2f}%"
                )
                checks.append(_check(
                    "retry_rate", b_retry, k_retry, passed=retry_pass, detail=retry_detail,
                    delta_pp=(k_retry - b_retry) * 100.0 if b_retry is not None else None,
                    threshold=max_retry_rate,
                ))
            else:
                checks.append(_check(
                    "retry_rate", b_retry, None, passed=False,
                    detail="candidate retry_rate is missing (run bench.py v0.13+ to record retry metadata)",
                    threshold=max_retry_rate,
                ))

        # Truncated-stream rate: candidate absolute ceiling (optional). Missing
        # field on a pre-v0.14 candidate fails when the threshold is enabled.
        if max_truncated_rate is not None:
            b_trunc_raw = b.get("truncated_rate")
            k_trunc_raw = k.get("truncated_rate")
            b_trunc = float(b_trunc_raw) if isinstance(b_trunc_raw, (int, float)) else None
            if isinstance(k_trunc_raw, (int, float)):
                k_trunc = float(k_trunc_raw)
                trunc_pass = k_trunc <= float(max_truncated_rate)
                trunc_detail = (
                    f"{k_trunc * 100:.2f}% > allowed {max_truncated_rate * 100:.2f}%"
                    if not trunc_pass
                    else f"{k_trunc * 100:.2f}% <= allowed {max_truncated_rate * 100:.2f}%"
                )
                checks.append(_check(
                    "truncated_rate", b_trunc, k_trunc, passed=trunc_pass, detail=trunc_detail,
                    delta_pp=(k_trunc - b_trunc) * 100.0 if b_trunc is not None else None,
                    threshold=max_truncated_rate,
                ))
            else:
                checks.append(_check(
                    "truncated_rate", b_trunc, None, passed=False,
                    detail="candidate truncated_rate is missing (run bench.py v0.14+ to track stream completion)",
                    threshold=max_truncated_rate,
                ))

        # Tool failure/retry rates: candidate absolute ceilings (optional).
        # Missing fields on pre-v0.19 results, or a workload with zero tool
        # attempts, fails loudly when the threshold is enabled.
        if (
            max_tool_failure_rate is not None
            or max_tool_retry_rate is not None
            or max_tool_timeout_rate is not None
            or max_tool_deadline_rate is not None
        ):
            b_attempts_raw = b.get("tool_attempts")
            k_attempts_raw = k.get("tool_attempts")
            k_attempts = float(k_attempts_raw) if isinstance(k_attempts_raw, (int, float)) else None
            for metric, threshold in (
                ("tool_failure_rate", max_tool_failure_rate),
                ("tool_retry_rate", max_tool_retry_rate),
                ("tool_timeout_rate", max_tool_timeout_rate),
                ("tool_deadline_rate", max_tool_deadline_rate),
            ):
                if threshold is None:
                    continue
                b_raw = b.get(metric)
                k_raw = k.get(metric)
                b_val = float(b_raw) if isinstance(b_raw, (int, float)) else None
                if not isinstance(k_raw, (int, float)):
                    since = (
                        "v0.22+" if metric == "tool_timeout_rate"
                        else "v0.25+" if metric == "tool_deadline_rate"
                        else "v0.19+"
                    )
                    checks.append(_check(
                        metric, b_val, None, passed=False,
                        detail=f"candidate {metric} is missing (run bench.py {since} with a tool-loop workload)",
                        threshold=threshold,
                    ))
                elif k_attempts is None:
                    checks.append(_check(
                        metric, b_val, float(k_raw), passed=False,
                        detail="candidate tool_attempts is missing (run bench.py v0.19+ with a tool-loop workload)",
                        threshold=threshold,
                    ))
                elif k_attempts <= 0:
                    checks.append(_check(
                        metric, b_val, float(k_raw), passed=False,
                        detail="candidate tool_attempts is 0 (tool thresholds require a tool-loop workload with simulated tool calls)",
                        threshold=threshold,
                    ))
                else:
                    k_val = float(k_raw)
                    rate_pass = k_val <= float(threshold)
                    rate_detail = (
                        f"{k_val * 100:.2f}% > allowed {threshold * 100:.2f}%"
                        if not rate_pass
                        else f"{k_val * 100:.2f}% <= allowed {threshold * 100:.2f}%"
                    )
                    checks.append(_check(
                        metric, b_val, k_val, passed=rate_pass, detail=rate_detail,
                        delta_pp=(k_val - b_val) * 100.0 if b_val is not None else None,
                        threshold=threshold,
                    ))

        # Per-tool candidate ceilings (optional, repeatable
        # --tool-limit TOOL:METRIC=VALUE). Rate metrics use 0-1 ceilings;
        # avg_wait_ms / max_call_wait_ms use millisecond ceilings.
        # Missing tool_breakdown on a pre-v0.26 candidate, a missing tool name,
        # zero denominator or a missing latency field fails loudly.
        for limit in parsed_tool_limits:
            tool_name = limit["tool"]
            metric = limit["metric"]
            threshold = limit["threshold"]
            is_rate_metric = metric in TOOL_LIMIT_RATE_METRICS
            denom_field = "attempts" if is_rate_metric else "calls"
            check_metric = _tool_limit_metric_name(tool_name, metric)
            k_bd = k.get("tool_breakdown")
            b_bd = b.get("tool_breakdown")
            k_stat = (
                k_bd.get(tool_name)
                if isinstance(k_bd, dict) and isinstance(k_bd.get(tool_name), dict)
                else None
            )
            b_stat = (
                b_bd.get(tool_name)
                if isinstance(b_bd, dict) and isinstance(b_bd.get(tool_name), dict)
                else None
            )

            def _tool_value(stat: dict[str, Any] | None) -> float | None:
                if not isinstance(stat, dict):
                    return None
                if is_rate_metric:
                    attempts = stat.get("attempts")
                    if (
                        not isinstance(attempts, (int, float))
                        or isinstance(attempts, bool)
                        or attempts <= 0
                    ):
                        return None
                    if metric == "failure_rate":
                        num = stat.get("failed_attempts")
                    elif metric == "retry_rate":
                        num = stat.get("retries")
                    elif metric == "timeout_rate":
                        num = stat.get("timeout_attempts")
                    else:
                        num = stat.get("deadline_calls")
                    if not isinstance(num, (int, float)) or isinstance(num, bool):
                        return None
                    return float(num) / float(attempts)
                if metric == "avg_wait_ms":
                    calls = stat.get("calls")
                    if (
                        not isinstance(calls, (int, float))
                        or isinstance(calls, bool)
                        or calls <= 0
                    ):
                        return None
                    direct = stat.get("avg_wait_ms")
                    if isinstance(direct, (int, float)) and not isinstance(direct, bool):
                        return float(direct)
                    total = stat.get("total_wait_ms")
                    if isinstance(total, (int, float)) and not isinstance(total, bool):
                        return float(total) / float(calls)
                    return None
                # max_call_wait_ms requires the v0.28+ breakdown field.
                direct = stat.get("max_call_wait_ms")
                if isinstance(direct, (int, float)) and not isinstance(direct, bool):
                    return float(direct)
                return None

            b_val = _tool_value(b_stat)
            if not isinstance(k_bd, dict):
                checks.append(_check(
                    check_metric, b_val, None, passed=False,
                    detail="candidate tool_breakdown is missing (run bench.py v0.26+ with a tool-loop workload)",
                    threshold=threshold,
                ))
            elif k_stat is None:
                checks.append(_check(
                    check_metric, b_val, None, passed=False,
                    detail=f"candidate tool_breakdown has no tool {tool_name!r}",
                    threshold=threshold,
                ))
            else:
                k_denom = k_stat.get(denom_field)
                if (
                    not isinstance(k_denom, (int, float))
                    or isinstance(k_denom, bool)
                    or k_denom <= 0
                ):
                    checks.append(_check(
                        check_metric, b_val, None, passed=False,
                        detail=f"candidate tool_breakdown[{tool_name!r}].{denom_field} is 0",
                        threshold=threshold,
                    ))
                    continue
                k_val = _tool_value(k_stat)
                if k_val is None:
                    if metric == "max_call_wait_ms":
                        missing_detail = (
                            f"candidate tool_breakdown[{tool_name!r}] is missing max_call_wait_ms "
                            "(run bench.py v0.28+ to record per-call wait peak)"
                        )
                    else:
                        missing_detail = (
                            f"candidate tool_breakdown[{tool_name!r}] is missing {metric} fields"
                        )
                    checks.append(_check(
                        check_metric, b_val, None, passed=False,
                        detail=missing_detail, threshold=threshold,
                    ))
                    continue
                limit_pass = k_val <= threshold
                if is_rate_metric:
                    limit_detail = (
                        f"{k_val * 100:.2f}% > allowed {threshold * 100:.2f}%"
                        if not limit_pass
                        else f"{k_val * 100:.2f}% <= allowed {threshold * 100:.2f}%"
                    )
                    check_kwargs: dict[str, Any] = {
                        "delta_pp": (k_val - b_val) * 100.0 if b_val is not None else None
                    }
                else:
                    limit_detail = (
                        f"{k_val:.1f} ms > allowed {threshold:.1f} ms"
                        if not limit_pass
                        else f"{k_val:.1f} ms <= allowed {threshold:.1f} ms"
                    )
                    check_kwargs = {
                        "delta_pct": pct_change(b_val, k_val) if b_val is not None else None
                    }
                checks.append(_check(
                    check_metric, b_val, k_val, passed=limit_pass, detail=limit_detail,
                    threshold=threshold, **check_kwargs,
                ))

        # Tool wait increase: relative latency regression on tool-loop levels
        # (optional). Missing values fail loudly; 0 ms baselines cannot use %.
        if max_tool_wait_increase_pct is not None:
            b_wait_raw = b.get("avg_tool_wait_ms")
            k_wait_raw = k.get("avg_tool_wait_ms")
            b_wait = float(b_wait_raw) if isinstance(b_wait_raw, (int, float)) else None
            k_wait = float(k_wait_raw) if isinstance(k_wait_raw, (int, float)) else None
            if k_wait is None:
                checks.append(_check(
                    "avg_tool_wait_ms", b_wait, None, passed=False,
                    detail="candidate avg_tool_wait_ms is missing (run bench.py with a tool-loop/tool-delay workload)",
                    threshold=max_tool_wait_increase_pct,
                ))
            elif b_wait is None:
                checks.append(_check(
                    "avg_tool_wait_ms", None, k_wait, passed=False,
                    detail="baseline avg_tool_wait_ms is missing; cannot compute tool wait regression",
                    threshold=max_tool_wait_increase_pct,
                ))
            elif b_wait == 0:
                if k_wait == 0:
                    checks.append(_check(
                        "avg_tool_wait_ms", b_wait, k_wait, passed=True,
                        detail="both baseline and candidate avg_tool_wait_ms are 0.0 ms",
                        threshold=max_tool_wait_increase_pct,
                    ))
                else:
                    checks.append(_check(
                        "avg_tool_wait_ms", b_wait, k_wait, passed=False,
                        detail=f"baseline avg_tool_wait_ms is 0; candidate {k_wait:.1f} ms cannot be compared as a percentage",
                        threshold=max_tool_wait_increase_pct,
                    ))
            else:
                d_wait = pct_change(b_wait, k_wait)
                wait_pass = d_wait <= float(max_tool_wait_increase_pct)
                wait_detail = (
                    f"increase {d_wait:.1f}% > allowed {max_tool_wait_increase_pct:.1f}%"
                    if not wait_pass
                    else f"increase {d_wait:.1f}% <= allowed {max_tool_wait_increase_pct:.1f}%"
                )
                checks.append(_check(
                    "avg_tool_wait_ms", b_wait, k_wait, passed=wait_pass,
                    detail=wait_detail, delta_pct=d_wait,
                    threshold=max_tool_wait_increase_pct,
                ))

        # ITL ceilings: candidate absolute health (optional). Missing ITL
        # metrics on an old candidate or a one-token workload fails loudly.
        if max_itl_p95_ms is not None:
            b_itl_raw = b.get("itl_p95_ms")
            k_itl_raw = k.get("itl_p95_ms")
            b_itl = float(b_itl_raw) if isinstance(b_itl_raw, (int, float)) else None
            if isinstance(k_itl_raw, (int, float)):
                k_itl = float(k_itl_raw)
                itl_pass = k_itl <= float(max_itl_p95_ms)
                itl_detail = (
                    f"{k_itl:.2f} ms > allowed {max_itl_p95_ms:.2f} ms"
                    if not itl_pass
                    else f"{k_itl:.2f} ms <= allowed {max_itl_p95_ms:.2f} ms"
                )
                checks.append(_check(
                    "itl_p95_ms", b_itl, k_itl, passed=itl_pass, detail=itl_detail,
                    delta_pct=pct_change(b_itl, k_itl) if b_itl else None,
                    threshold=max_itl_p95_ms,
                ))
            else:
                checks.append(_check(
                    "itl_p95_ms", b_itl, None, passed=False,
                    detail="candidate itl_p95_ms is missing or null (need bench.py v0.16+ with >1 output token per successful request)",
                    threshold=max_itl_p95_ms,
                ))
        if max_itl_max_ms is not None:
            b_itl_raw = b.get("itl_max_ms")
            k_itl_raw = k.get("itl_max_ms")
            b_itl = float(b_itl_raw) if isinstance(b_itl_raw, (int, float)) else None
            if isinstance(k_itl_raw, (int, float)):
                k_itl = float(k_itl_raw)
                itl_pass = k_itl <= float(max_itl_max_ms)
                itl_detail = (
                    f"{k_itl:.2f} ms > allowed {max_itl_max_ms:.2f} ms"
                    if not itl_pass
                    else f"{k_itl:.2f} ms <= allowed {max_itl_max_ms:.2f} ms"
                )
                checks.append(_check(
                    "itl_max_ms", b_itl, k_itl, passed=itl_pass, detail=itl_detail,
                    delta_pct=pct_change(b_itl, k_itl) if b_itl else None,
                    threshold=max_itl_max_ms,
                ))
            else:
                checks.append(_check(
                    "itl_max_ms", b_itl, None, passed=False,
                    detail="candidate itl_max_ms is missing or null (need bench.py v0.16+ with >1 output token per successful request)",
                    threshold=max_itl_max_ms,
                ))

        # SLO attainment: lower is worse (only if both runs reported SLO metrics).
        b_slo = b.get("slo_attainment")
        k_slo = k.get("slo_attainment")
        if max_slo_drop_points is not None and isinstance(b_slo, (int, float)) and isinstance(k_slo, (int, float)):
            slo_drop_pp = (float(b_slo) - float(k_slo)) * 100.0
            slo_pass = slo_drop_pp <= max_slo_drop_points
            slo_detail = (
                f"drop {slo_drop_pp:.1f}pp > allowed {max_slo_drop_points:.1f}pp"
                if not slo_pass
                else f"drop {max(slo_drop_pp, 0.0):.1f}pp <= allowed {max_slo_drop_points:.1f}pp"
            )
            checks.append(_check(
                "slo_attainment", float(b_slo), float(k_slo), passed=slo_pass,
                detail=slo_detail, delta_pp=(float(k_slo) - float(b_slo)) * 100.0,
                threshold=max_slo_drop_points,
            ))

        # SLO failure attribution ceilings (optional, repeatable REASON=RATE).
        # Rates are slo_fail_counts[reason] / n on the candidate level; a
        # missing slo_fail_counts field or n == 0 fails loudly.
        if parsed_slo_failure_limits:
            b_counts = b.get("slo_fail_counts")
            k_counts = k.get("slo_fail_counts")
            b_n = b.get("n")
            k_n = k.get("n")
            for item in parsed_slo_failure_limits:
                reason = item["reason"]
                threshold = item["threshold"]
                check_metric = f"slo_fail[{reason}]"
                b_rate: float | None = None
                if (
                    isinstance(b_counts, dict)
                    and isinstance(b_n, (int, float))
                    and not isinstance(b_n, bool)
                    and b_n > 0
                ):
                    b_count = b_counts.get(reason, 0)
                    if (
                        isinstance(b_count, (int, float))
                        and not isinstance(b_count, bool)
                        and b_count >= 0
                    ):
                        b_rate = float(b_count) / float(b_n)
                if not isinstance(k_counts, dict):
                    checks.append(_check(
                        check_metric, b_rate, None, passed=False,
                        detail="candidate slo_fail_counts is missing (run bench.py v0.30+ with SLO enabled)",
                        threshold=threshold,
                    ))
                    continue
                if (
                    not isinstance(k_n, (int, float))
                    or isinstance(k_n, bool)
                    or k_n <= 0
                ):
                    checks.append(_check(
                        check_metric, b_rate, None, passed=False,
                        detail="candidate n is missing or 0; cannot compute SLO failure rate",
                        threshold=threshold,
                    ))
                    continue
                k_count = k_counts.get(reason, 0)
                if (
                    isinstance(k_count, bool)
                    or not isinstance(k_count, (int, float))
                    or k_count < 0
                ):
                    checks.append(_check(
                        check_metric, b_rate, None, passed=False,
                        detail=f"candidate slo_fail_counts[{reason!r}] is invalid",
                        threshold=threshold,
                    ))
                    continue
                k_rate = float(k_count) / float(k_n)
                rate_pass = k_rate <= float(threshold)
                rate_detail = (
                    f"{k_rate * 100:.2f}% > allowed {threshold * 100:.2f}%"
                    if not rate_pass
                    else f"{k_rate * 100:.2f}% <= allowed {threshold * 100:.2f}%"
                )
                checks.append(_check(
                    check_metric, b_rate, k_rate, passed=rate_pass,
                    detail=rate_detail,
                    delta_pp=(k_rate - b_rate) * 100.0 if b_rate is not None else None,
                    threshold=threshold,
                ))

        # Soak stability: candidate absolute health during the level (only when
        # the candidate level carries --bucket-seconds stability data).
        b_stab = b.get("stability") if isinstance(b.get("stability"), dict) else {}
        k_stab = k.get("stability") if isinstance(k.get("stability"), dict) else {}
        if k_stab:
            b_drift = b_stab.get("output_tps_drift_pct")
            k_drift = k_stab.get("output_tps_drift_pct")
            if max_output_tps_drift_pct is not None and isinstance(k_drift, (int, float)):
                drift_pass = float(k_drift) >= -float(max_output_tps_drift_pct)
                drift_detail = (
                    f"drift {float(k_drift):+.1f}% < allowed -{max_output_tps_drift_pct:.1f}%"
                    if not drift_pass
                    else f"drift {float(k_drift):+.1f}% >= allowed -{max_output_tps_drift_pct:.1f}%"
                )
                checks.append(_check(
                    "output_tps_drift_pct", b_drift, float(k_drift), passed=drift_pass,
                    detail=drift_detail,
                    delta_pp=(float(k_drift) - float(b_drift)) if isinstance(b_drift, (int, float)) else None,
                    threshold=max_output_tps_drift_pct,
                ))

            b_ttft_drift = b_stab.get("ttft_p95_drift_pct")
            k_ttft_drift = k_stab.get("ttft_p95_drift_pct")
            if max_ttft_p95_drift_pct is not None and isinstance(k_ttft_drift, (int, float)):
                ttft_drift_pass = float(k_ttft_drift) <= float(max_ttft_p95_drift_pct)
                ttft_drift_detail = (
                    f"drift {float(k_ttft_drift):+.1f}% > allowed {max_ttft_p95_drift_pct:.1f}%"
                    if not ttft_drift_pass
                    else f"drift {float(k_ttft_drift):+.1f}% <= allowed {max_ttft_p95_drift_pct:.1f}%"
                )
                checks.append(_check(
                    "ttft_p95_drift_pct", b_ttft_drift, float(k_ttft_drift),
                    passed=ttft_drift_pass, detail=ttft_drift_detail,
                    delta_pp=(float(k_ttft_drift) - float(b_ttft_drift)) if isinstance(b_ttft_drift, (int, float)) else None,
                    threshold=max_ttft_p95_drift_pct,
                ))

            b_cv = b_stab.get("output_tps_cv_pct")
            k_cv = k_stab.get("output_tps_cv_pct")
            if max_output_tps_cv_pct is not None and isinstance(k_cv, (int, float)):
                cv_pass = float(k_cv) <= float(max_output_tps_cv_pct)
                cv_detail = (
                    f"CV {float(k_cv):.1f}% > allowed {max_output_tps_cv_pct:.1f}%"
                    if not cv_pass
                    else f"CV {float(k_cv):.1f}% <= allowed {max_output_tps_cv_pct:.1f}%"
                )
                checks.append(_check(
                    "output_tps_cv_pct", b_cv, float(k_cv), passed=cv_pass,
                    detail=cv_detail,
                    delta_pp=(float(k_cv) - float(b_cv)) if isinstance(b_cv, (int, float)) else None,
                    threshold=max_output_tps_cv_pct,
                ))

            b_max_err = b_stab.get("max_error_rate")
            k_max_err = k_stab.get("max_error_rate")
            if isinstance(k_max_err, (int, float)):
                max_err_pass = float(k_max_err) <= float(max_stability_error_rate)
                max_err_detail = (
                    f"{float(k_max_err) * 100:.2f}% > allowed {max_stability_error_rate * 100:.2f}%"
                    if not max_err_pass
                    else f"{float(k_max_err) * 100:.2f}% <= allowed {max_stability_error_rate * 100:.2f}%"
                )
                checks.append(_check(
                    "stability_max_error_rate", b_max_err, float(k_max_err),
                    passed=max_err_pass, detail=max_err_detail,
                    delta_pp=(float(k_max_err) - float(b_max_err)) * 100.0 if isinstance(b_max_err, (int, float)) else None,
                    threshold=max_stability_error_rate,
                ))

            b_slo_min = b_stab.get("slo_attainment_min")
            k_slo_min = k_stab.get("slo_attainment_min")
            if min_stability_slo_attainment is not None and isinstance(k_slo_min, (int, float)):
                min_slo_pass = float(k_slo_min) >= float(min_stability_slo_attainment)
                min_slo_detail = (
                    f"{float(k_slo_min) * 100:.1f}% < allowed {min_stability_slo_attainment * 100:.1f}%"
                    if not min_slo_pass
                    else f"{float(k_slo_min) * 100:.1f}% >= allowed {min_stability_slo_attainment * 100:.1f}%"
                )
                checks.append(_check(
                    "stability_slo_attainment_min", b_slo_min, float(k_slo_min),
                    passed=min_slo_pass, detail=min_slo_detail,
                    delta_pp=(float(k_slo_min) - float(b_slo_min)) * 100.0 if isinstance(b_slo_min, (int, float)) else None,
                    threshold=min_stability_slo_attainment,
                ))

        # Server-side health (optional, when thresholds are given and the
        # candidate has vLLM Prometheus server_metrics from --metrics-url).
        if (
            min_prefix_cache_hit_rate is not None
            or max_kv_cache_usage is not None
            or max_preemptions is not None
        ):
            b_sm = b.get("server_metrics") if isinstance(b.get("server_metrics"), dict) else {}
            k_sm = k.get("server_metrics") if isinstance(k.get("server_metrics"), dict) else {}
            b_enabled = bool(b_sm.get("enabled"))
            if not k_sm.get("enabled"):
                checks.append(_check(
                    "server_metrics", None, None, passed=False,
                    detail="candidate has no server_metrics (run bench.py with --metrics-url)",
                ))
            else:
                if min_prefix_cache_hit_rate is not None:
                    b_rate = b_sm.get("prefix_cache_hit_rate") if b_enabled else None
                    k_rate = k_sm.get("prefix_cache_hit_rate")
                    if isinstance(k_rate, (int, float)):
                        rate_pass = float(k_rate) >= float(min_prefix_cache_hit_rate)
                        rate_detail = (
                            f"{float(k_rate) * 100:.1f}% < allowed {min_prefix_cache_hit_rate * 100:.1f}%"
                            if not rate_pass
                            else f"{float(k_rate) * 100:.1f}% >= allowed {min_prefix_cache_hit_rate * 100:.1f}%"
                        )
                        checks.append(_check(
                            "server_prefix_cache_hit_rate", b_rate, float(k_rate), passed=rate_pass,
                            detail=rate_detail,
                            delta_pp=(float(k_rate) - float(b_rate)) * 100.0 if isinstance(b_rate, (int, float)) else None,
                            threshold=min_prefix_cache_hit_rate,
                        ))
                    else:
                        checks.append(_check(
                            "server_prefix_cache_hit_rate", b_rate, None, passed=False,
                            detail="candidate prefix_cache_hit_rate is null (no prefix cache counters in scrape)",
                            threshold=min_prefix_cache_hit_rate,
                        ))
                if max_kv_cache_usage is not None:
                    b_kv = ((b_sm.get("gauges") or {}).get("kv_cache_usage_perc") or {}).get("max") if b_enabled else None
                    k_kv = ((k_sm.get("gauges") or {}).get("kv_cache_usage_perc") or {}).get("max")
                    if isinstance(k_kv, (int, float)):
                        kv_pass = float(k_kv) <= float(max_kv_cache_usage)
                        kv_detail = (
                            f"{float(k_kv) * 100:.1f}% > allowed {max_kv_cache_usage * 100:.1f}%"
                            if not kv_pass
                            else f"{float(k_kv) * 100:.1f}% <= allowed {max_kv_cache_usage * 100:.1f}%"
                        )
                        checks.append(_check(
                            "server_kv_cache_usage_max", b_kv, float(k_kv), passed=kv_pass,
                            detail=kv_detail,
                            delta_pp=(float(k_kv) - float(b_kv)) * 100.0 if isinstance(b_kv, (int, float)) else None,
                            threshold=max_kv_cache_usage,
                        ))
                    else:
                        checks.append(_check(
                            "server_kv_cache_usage_max", b_kv, None, passed=False,
                            detail="candidate kv_cache_usage_perc gauge is missing from server_metrics",
                            threshold=max_kv_cache_usage,
                        ))
                if max_preemptions is not None:
                    b_pre = (b_sm.get("counters") or {}).get("preemptions") if b_enabled else None
                    k_pre = (k_sm.get("counters") or {}).get("preemptions")
                    if isinstance(k_pre, (int, float)):
                        pre_pass = float(k_pre) <= float(max_preemptions)
                        pre_detail = (
                            f"{float(k_pre):.0f} > allowed {max_preemptions:.0f}"
                            if not pre_pass
                            else f"{float(k_pre):.0f} <= allowed {max_preemptions:.0f}"
                        )
                        checks.append(_check(
                            "server_preemptions", b_pre, float(k_pre), passed=pre_pass,
                            detail=pre_detail,
                            threshold=max_preemptions,
                        ))
                    else:
                        checks.append(_check(
                            "server_preemptions", b_pre, None, passed=False,
                            detail="candidate preemptions counter missing (no preemption metric in scrape)",
                            threshold=max_preemptions,
                        ))

        level_pass = all(ch["passed"] for ch in checks)
        levels.append({**key_fields(c), "passed": level_pass, "checks": checks})
        for ch in checks:
            if not ch["passed"]:
                failures.append({
                    **key_fields(c),
                    "metric": ch["metric"],
                    "detail": ch["detail"],
                })

    if not common:
        failures.append({"load_mode": None, "concurrency": None, "request_rate_rps": None,
                         "metric": "coverage", "detail": "no common load levels"})
    if missing_keys_candidate and not allow_missing:
        for key in missing_keys_candidate:
            label = "concurrency" if key[0] == "closed" else "request rate"
            failures.append({
                **key_fields(key),
                "metric": "coverage",
                "detail": f"{label} level missing in candidate",
            })
    if missing_keys_baseline:
        for key in missing_keys_baseline:
            label = "concurrency" if key[0] == "closed" else "request rate"
            failures.append({
                **key_fields(key),
                "metric": "coverage",
                "detail": f"{label} level missing in baseline",
            })

    thresholds = {
        "max_tps_drop_pct": max_tps_drop_pct,
        "max_ttft_increase_pct": max_ttft_increase_pct,
        "max_tpot_increase_pct": max_tpot_increase_pct,
        "max_error_rate": max_error_rate,
        "max_retry_rate": max_retry_rate,
        "max_truncated_rate": max_truncated_rate,
        "max_tool_failure_rate": max_tool_failure_rate,
        "max_tool_retry_rate": max_tool_retry_rate,
        "max_tool_timeout_rate": max_tool_timeout_rate,
        "max_tool_deadline_rate": max_tool_deadline_rate,
        "tool_limits": parsed_tool_limits,
        "max_tool_wait_increase_pct": max_tool_wait_increase_pct,
        "max_itl_p95_ms": max_itl_p95_ms,
        "max_itl_max_ms": max_itl_max_ms,
        "max_slo_drop_points": max_slo_drop_points,
        "slo_failure_limits": parsed_slo_failure_limits,
        "max_output_tps_drift_pct": max_output_tps_drift_pct,
        "max_ttft_p95_drift_pct": max_ttft_p95_drift_pct,
        "max_output_tps_cv_pct": max_output_tps_cv_pct,
        "max_stability_error_rate": max_stability_error_rate,
        "min_stability_slo_attainment": min_stability_slo_attainment,
        "min_prefix_cache_hit_rate": min_prefix_cache_hit_rate,
        "max_kv_cache_usage": max_kv_cache_usage,
        "max_preemptions": max_preemptions,
        "allow_missing": allow_missing,
    }
    return {
        "schema_version": "1.10",
        "baseline": {
            "path": baseline_path,
            "tag": base_run.get("tag"),
            "model": base_run.get("model"),
            "load_mode": base_run.get("load_mode", "closed"),
            "created_at": base_run.get("created_at"),
        },
        "candidate": {
            "path": candidate_path,
            "tag": cand_run.get("tag"),
            "model": cand_run.get("model"),
            "load_mode": cand_run.get("load_mode", "closed"),
            "created_at": cand_run.get("created_at"),
        },
        "thresholds": thresholds,
        "passed": not failures,
        "levels": levels,
        "missing_in_candidate": missing_in_candidate,
        "missing_in_baseline": missing_in_baseline,
        "failures": failures,
    }


def _fmt_value(metric: str, value: Any) -> str:
    if not isinstance(value, (int, float)):
        return "n/a"
    if _is_rate_metric(metric):
        return f"{value * 100:.2f}%"
    if _is_tool_limit_wait_metric(metric):
        return f"{value:.1f} ms"
    if metric in ("server_prefix_cache_hit_rate", "server_kv_cache_usage_max"):
        return f"{value * 100:.1f}%"
    if metric == "server_preemptions":
        return f"{value:.0f}"
    if metric in ("output_tps_drift_pct", "ttft_p95_drift_pct", "output_tps_cv_pct"):
        return f"{value:+.1f}%"
    if metric == "output_tps":
        return f"{value:.1f}"
    return f"{value:.2f}"


def _fmt_delta(metric: str, ch: dict[str, Any]) -> str:
    if _is_rate_metric(metric) or metric in (
        "output_tps_drift_pct", "ttft_p95_drift_pct",
        "output_tps_cv_pct",
        "server_prefix_cache_hit_rate", "server_kv_cache_usage_max",
    ):
        d = ch.get("delta_pp")
        if d is None:
            return "-"
        return f"{d:+.2f}pp"
    d = ch.get("delta_pct")
    if d is None:
        return "-"
    return f"{d:+.1f}%"


def _fmt_threshold(metric: str, threshold: Any) -> str:
    if not isinstance(threshold, (int, float)):
        return "n/a"
    if metric == "output_tps":
        return f"drop <= {threshold:.1f}%"
    if metric in ("ttft_p95_ms", "tpot_p95_ms"):
        return f"increase <= {threshold:.1f}%"
    if metric in ("itl_p95_ms", "itl_max_ms"):
        return f"<= {threshold:.2f} ms"
    if metric in (
        "error_rate", "retry_rate", "truncated_rate",
        "tool_failure_rate", "tool_retry_rate", "tool_timeout_rate",
        "tool_deadline_rate",
    ) or _is_tool_limit_rate_metric(metric) or _is_slo_fail_metric(metric):
        return f"{threshold * 100:.2f}% max"
    if _is_tool_limit_wait_metric(metric):
        return f"<= {threshold:.1f} ms"
    if metric == "avg_tool_wait_ms":
        return f"increase <= {threshold:.1f}%"
    if metric == "slo_attainment":
        return f"drop <= {threshold:.1f}pp"
    if metric == "output_tps_drift_pct":
        return f"drift >= -{threshold:.1f}%"
    if metric == "ttft_p95_drift_pct":
        return f"drift <= {threshold:.1f}%"
    if metric == "output_tps_cv_pct":
        return f"CV <= {threshold:.1f}%"
    if metric == "stability_max_error_rate":
        return f"{threshold * 100:.2f}% max"
    if metric == "stability_slo_attainment_min":
        return f">= {threshold * 100:.1f}%"
    if metric == "server_prefix_cache_hit_rate":
        return f">= {threshold * 100:.1f}%"
    if metric == "server_kv_cache_usage_max":
        return f"<= {threshold * 100:.1f}%"
    if metric == "server_preemptions":
        return f"<= {threshold:.0f}"
    return str(threshold)


def _metric_label(metric: str) -> str:
    if _is_slo_fail_metric(metric):
        return "SLO failure " + metric[len("slo_fail["):-1]
    return METRIC_LABELS.get(metric, metric)


def render_markdown(result: dict[str, Any]) -> str:
    b = result["baseline"]
    c = result["candidate"]
    th = result["thresholds"]
    status = "PASS" if result["passed"] else "FAIL"
    lines = [
        "# LLM Serving Regression Gate",
        "",
        f"- **Result: {status}**",
        f"- Baseline: `{b.get('tag') or '-'}` · model `{b.get('model') or '-'}` · `{b.get('path') or '-'}`",
        f"- Candidate: `{c.get('tag') or '-'}` · model `{c.get('model') or '-'}` · `{c.get('path') or '-'}`",
        (
            f"- Thresholds: throughput drop <= {th['max_tps_drop_pct']:.1f}%; "
            f"TTFT p95 increase <= {th['max_ttft_increase_pct']:.1f}%; "
            f"TPOT p95 increase <= {th['max_tpot_increase_pct']:.1f}%; "
            f"candidate error rate <= {th['max_error_rate'] * 100:.2f}%"
        ),
    ]
    if th.get("max_retry_rate") is not None:
        lines[-1] += f"; candidate retry rate <= {th['max_retry_rate'] * 100:.2f}%"
    if th.get("max_truncated_rate") is not None:
        lines[-1] += f"; candidate truncated rate <= {th['max_truncated_rate'] * 100:.2f}%"
    if th.get("max_tool_failure_rate") is not None:
        lines[-1] += f"; candidate tool failure rate <= {th['max_tool_failure_rate'] * 100:.2f}%"
    if th.get("max_tool_retry_rate") is not None:
        lines[-1] += f"; candidate tool retry rate <= {th['max_tool_retry_rate'] * 100:.2f}%"
    if th.get("max_tool_timeout_rate") is not None:
        lines[-1] += f"; candidate tool timeout rate <= {th['max_tool_timeout_rate'] * 100:.2f}%"
    if th.get("max_tool_deadline_rate") is not None:
        lines[-1] += f"; candidate tool deadline rate <= {th['max_tool_deadline_rate'] * 100:.2f}%"
    per_tool_limits = th.get("tool_limits") or []
    if per_tool_limits:
        parts = []
        for item in per_tool_limits:
            if item["metric"] in TOOL_LIMIT_RATE_METRICS:
                limit_txt = f"{item['threshold'] * 100:.2f}%"
            else:
                limit_txt = f"{item['threshold']:.1f} ms"
            parts.append(f"{item['tool']}.{item['metric']} <= {limit_txt}")
        lines[-1] += "; per-tool limits: " + ", ".join(parts)
    if th.get("max_tool_wait_increase_pct") is not None:
        lines[-1] += f"; avg tool wait increase <= {th['max_tool_wait_increase_pct']:.1f}%"
    if th.get("max_itl_p95_ms") is not None:
        lines[-1] += f"; candidate ITL p95 <= {th['max_itl_p95_ms']:.2f} ms"
    if th.get("max_itl_max_ms") is not None:
        lines[-1] += f"; candidate ITL max <= {th['max_itl_max_ms']:.2f} ms"
    if th.get("max_slo_drop_points") is not None:
        lines[-1] += f"; SLO attainment drop <= {th['max_slo_drop_points']:.1f}pp"
    slo_fail_limits = th.get("slo_failure_limits") or []
    if slo_fail_limits:
        parts = [
            f"{item['reason']} <= {item['threshold'] * 100:.2f}%"
            for item in slo_fail_limits
        ]
        lines[-1] += "; SLO failure rates: " + ", ".join(parts)
    if th.get("max_output_tps_drift_pct") is not None:
        lines[-1] += f"; stability throughput drift >= -{th['max_output_tps_drift_pct']:.1f}%"
    if th.get("max_ttft_p95_drift_pct") is not None:
        lines[-1] += f"; stability TTFT p95 drift <= {th['max_ttft_p95_drift_pct']:.1f}%"
    if th.get("max_output_tps_cv_pct") is not None:
        lines[-1] += f"; stability throughput CV <= {th['max_output_tps_cv_pct']:.1f}%"
    if th.get("max_stability_error_rate") is not None:
        lines[-1] += f"; stability max bucket error rate <= {th['max_stability_error_rate'] * 100:.2f}%"
    if th.get("min_stability_slo_attainment") is not None:
        lines[-1] += f"; stability min SLO attainment >= {th['min_stability_slo_attainment'] * 100:.1f}%"
    if th.get("min_prefix_cache_hit_rate") is not None:
        lines[-1] += f"; server prefix cache hit rate >= {th['min_prefix_cache_hit_rate'] * 100:.1f}%"
    if th.get("max_kv_cache_usage") is not None:
        lines[-1] += f"; server KV cache usage max <= {th['max_kv_cache_usage'] * 100:.1f}%"
    if th.get("max_preemptions") is not None:
        lines[-1] += f"; server preemptions <= {th['max_preemptions']:.0f}"
    lines.append("")

    if result["levels"]:
        lines.extend([
            "| level | metric | baseline | candidate | delta | threshold | result |",
            "|---|---|---|---|---|---|---|",
        ])
        for lv in result["levels"]:
            label = fields_label(lv)
            for ch in lv["checks"]:
                metric = ch["metric"]
                lines.append(
                    f"| {label} | {_metric_label(metric)} | "
                    f"{_fmt_value(metric, ch['baseline'])} | {_fmt_value(metric, ch['candidate'])} | "
                    f"{_fmt_delta(metric, ch)} | {_fmt_threshold(metric, ch['threshold'])} | "
                    f"{'PASS' if ch['passed'] else 'FAIL'} |"
                )
        lines.append("")
    else:
        lines.extend(["No common load levels to compare.", ""])

    if result["failures"]:
        lines.extend(["## Failures", ""])
        for f in result["failures"]:
            prefix = f"{fields_label(f)} " if f.get("concurrency") is not None or f.get("request_rate_rps") is not None else ""
            lines.append(f"- {prefix}{_metric_label(f['metric'])}: {f['detail']}")
        lines.append("")
    else:
        lines.extend(["All checks passed.", ""])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Regression gate comparing two raw bench.py JSON runs")
    ap.add_argument("--baseline", required=True, help="baseline raw bench.py JSON")
    ap.add_argument("--candidate", required=True, help="candidate raw bench.py JSON")
    ap.add_argument("--max-tps-drop-pct", type=float, default=10.0)
    ap.add_argument("--max-ttft-increase-pct", type=float, default=20.0)
    ap.add_argument("--max-tpot-increase-pct", type=float, default=20.0)
    ap.add_argument("--max-error-rate", type=float, default=0.01)
    ap.add_argument("--max-retry-rate", type=float, default=None,
                    help="optional max fraction of candidate requests that retried (0-1)")
    ap.add_argument("--max-truncated-rate", type=float, default=None,
                    help="optional max fraction of candidate requests with truncated streams (0-1)")
    ap.add_argument("--max-tool-failure-rate", type=float, default=None,
                    help="optional max candidate tool-attempt failure rate (0-1; requires v0.19+ tool-loop run with tool attempts)")
    ap.add_argument("--max-tool-retry-rate", type=float, default=None,
                    help="optional max candidate tool-attempt retry rate (0-1; requires v0.19+ tool-loop run with tool attempts)")
    ap.add_argument("--max-tool-timeout-rate", type=float, default=None,
                    help="optional max candidate tool-attempt timeout rate (0-1; requires v0.22+ tool-loop run with timeout stats)")
    ap.add_argument("--max-tool-deadline-rate", type=float, default=None,
                    help="optional max candidate tool deadline-call rate per tool attempt (0-1; requires v0.25+ tool-loop run with deadline stats)")
    ap.add_argument("--tool-limit", action="append", default=[], metavar="TOOL:METRIC=VALUE",
                    help="repeatable per-tool candidate ceiling; METRIC is failure_rate, retry_rate, timeout_rate, deadline_rate (0-1) or avg_wait_ms, max_call_wait_ms (>=0 ms); requires tool_breakdown (max_call_wait_ms needs v0.28+)")
    ap.add_argument("--max-tool-wait-increase-pct", type=float, default=None,
                    help="optional max candidate avg_tool_wait_ms increase vs baseline in %%")
    ap.add_argument("--max-itl-p95-ms", type=float, default=None,
                    help="optional max candidate inter-token latency p95 in ms")
    ap.add_argument("--max-itl-max-ms", type=float, default=None,
                    help="optional max candidate inter-token latency max in ms")
    ap.add_argument("--max-slo-drop-points", type=float, default=None,
                    help="optional max SLO attainment drop in percentage points (requires SLO-enabled runs)")
    ap.add_argument("--slo-fail-limit", action="append", default=[], metavar="REASON=RATE",
                    help="repeatable candidate ceiling for SLO failure rate (0-1); REASON is ttft_ms, tpot_ms, itl_p95_ms, tool_failed_calls, tool_retries, tool_stats, request_failed, or tool[TOOL].METRIC (failed_calls, retries, timeout_calls, deadline_calls, max_call_wait_ms); requires bench.py v0.30+ slo_fail_counts")
    ap.add_argument("--max-output-tps-drift-pct", type=float, default=15.0,
                    help="stability: allowed downward throughput drift in %% across a level (default 15)")
    ap.add_argument("--max-ttft-p95-drift-pct", type=float, default=25.0,
                    help="stability: allowed upward TTFT p95 drift in %% across a level (default 25)")
    ap.add_argument("--max-output-tps-cv-pct", type=float, default=None,
                    help="stability: optional max per-bucket throughput coefficient of variation (%%)")
    ap.add_argument("--max-stability-error-rate", type=float, default=0.01,
                    help="stability: max error rate in any bucket (default 0.01)")
    ap.add_argument("--min-stability-slo-attainment", type=float, default=None,
                    help="stability: optional minimum per-bucket SLO attainment (0-1)")
    ap.add_argument("--min-prefix-cache-hit-rate", type=float, default=None,
                    help="server: optional minimum prefix cache hit rate in the candidate (0-1)")
    ap.add_argument("--max-kv-cache-usage", type=float, default=None,
                    help="server: optional maximum peak KV cache usage in the candidate (0-1)")
    ap.add_argument("--max-preemptions", type=float, default=None,
                    help="server: optional maximum preemption count delta in the candidate")
    ap.add_argument("--allow-missing", action="store_true",
                    help="do not fail when one side lacks a concurrency level present in the other")
    ap.add_argument("--out", default="", help="write Markdown gate report to this file")
    ap.add_argument("--json-out", default="", help="write machine-readable gate result JSON")
    args = ap.parse_args(argv)

    try:
        base_run = load_run(args.baseline)
        cand_run = load_run(args.candidate)
        parse_tool_limits(args.tool_limit)
        parse_slo_failure_limits(args.slo_fail_limit)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        print(f"gate input error: {exc}", file=sys.stderr)
        return 1

    result = evaluate_gate(
        base_run,
        cand_run,
        max_tps_drop_pct=args.max_tps_drop_pct,
        max_ttft_increase_pct=args.max_ttft_increase_pct,
        max_tpot_increase_pct=args.max_tpot_increase_pct,
        max_error_rate=args.max_error_rate,
        max_retry_rate=args.max_retry_rate,
        max_truncated_rate=args.max_truncated_rate,
        max_tool_failure_rate=args.max_tool_failure_rate,
        max_tool_retry_rate=args.max_tool_retry_rate,
        max_tool_timeout_rate=args.max_tool_timeout_rate,
        max_tool_deadline_rate=args.max_tool_deadline_rate,
        tool_limits=args.tool_limit,
        max_tool_wait_increase_pct=args.max_tool_wait_increase_pct,
        max_itl_p95_ms=args.max_itl_p95_ms,
        max_itl_max_ms=args.max_itl_max_ms,
        max_slo_drop_points=args.max_slo_drop_points,
        slo_failure_limits=args.slo_fail_limit,
        max_output_tps_drift_pct=args.max_output_tps_drift_pct,
        max_ttft_p95_drift_pct=args.max_ttft_p95_drift_pct,
        max_output_tps_cv_pct=args.max_output_tps_cv_pct,
        max_stability_error_rate=args.max_stability_error_rate,
        min_stability_slo_attainment=args.min_stability_slo_attainment,
        min_prefix_cache_hit_rate=args.min_prefix_cache_hit_rate,
        max_kv_cache_usage=args.max_kv_cache_usage,
        max_preemptions=args.max_preemptions,
        allow_missing=args.allow_missing,
        baseline_path=args.baseline,
        candidate_path=args.candidate,
    )
    report = render_markdown(result)
    print(report)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report + "\n", encoding="utf-8")
        print(f"gate report -> {args.out}", file=sys.stderr)
    if args.json_out:
        json_path = Path(args.json_out)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"gate summary -> {args.json_out}", file=sys.stderr)
    return 0 if result["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
