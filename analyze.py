#!/usr/bin/env python3
"""Turn results/*.json from bench.py into a Markdown benchmark report.

Usage:
  python analyze.py results/
  python analyze.py results/ --out results/report.md --json-out results/summary.json

Tables:
  1. Run summary       : peak output tok/s, TTFT p95, error rate
  2. TP scaling        : speedup vs TP=1 within the same cache setting
  3. Prefix caching    : cache on vs off at the lowest common concurrency + peak tok/s
  4. Concurrency curve : every tag x concurrency (tok/s / TTFT p95)
  5. SLO attainment    : optional, when bench.py ran with --slo-ttft-ms/--slo-tpot-ms
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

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


def level_map(run: dict[str, Any]) -> dict[int, dict[str, Any]]:
    return {int(lv.get("concurrency", 0)): lv for lv in run.get("levels", [])}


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
    header = "| tag | model | prompt mode/style | peak output tok/s | tok/s/stream @peak | avg out tok @peak | at c | TTFT p95 @peak | TPOT p50 @peak | error rate @peak |"
    divider = "|---|---|---|---|---|---|---|---|---|---|"
    if has_slo:
        header += " SLO attain @peak | goodput rps @peak |"
        divider += "---|---|"
    lines.extend(["## 1. Run summary", "", header, divider])
    run_summaries = []
    for r in runs:
        peak = peak_level(r)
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
            "input_tokens": r.get("input_tokens_approx"),
            "output_tokens": r.get("output_tokens"),
            "num_prompts": r.get("num_prompts"),
            "slo_ttft_ms": r.get("slo_ttft_ms"),
            "slo_tpot_ms": r.get("slo_tpot_ms"),
            "peak": peak,
        }
        run_summaries.append(summary)
        err = peak.get("error_rate")
        if err is None:
            n = peak.get("n") or 0
            err = (peak.get("fail", 0) / n) if n else None
        err_txt = f"{err * 100:.1f}%" if isinstance(err, (int, float)) else "n/a"
        peak_c = peak.get("concurrency") or 0
        per_stream = round(float(peak.get("output_tps", 0) or 0) / peak_c, 1) if peak_c else 0.0
        row = (
            f"| {tag} | {r.get('model', '-')} | {r.get('prompt_mode', 'shared')}/{r.get('prompt_style', 'words')} | "
            f"{peak.get('output_tps', 0)} | {per_stream} | {peak.get('avg_output_tokens', '-')} | {peak.get('concurrency', '-')} | "
            f"{peak.get('ttft_p95_ms', 0)} ms | {peak.get('tpot_p50_ms', 0)} ms | {err_txt} |"
        )
        if has_slo:
            slo_val = peak.get("slo_attainment")
            goodput_val = peak.get("goodput_rps")
            slo_txt = f"{float(slo_val) * 100:.1f}%" if isinstance(slo_val, (int, float)) else "n/a"
            goodput_txt = f"{float(goodput_val):.2f}" if isinstance(goodput_val, (int, float)) else "n/a"
            row += f" {slo_txt} | {goodput_txt} |"
        lines.append(row)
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
            "| TP | 对比并发 | TTFT p95 关 | TTFT p95 开 | TTFT 变化 | 峰值 tok/s 关 | 峰值 tok/s 开 | 吞吐变化 |",
            "|---|---|---|---|---|---|---|---|",
        ])
        for tp in tps:
            r_on = by_key.get((tp, "on"))
            r_off = by_key.get((tp, "off"))
            if not r_on or not r_off:
                lines.append(f"| {tp} | - | - | - | - | - | - | 缺少同 TP 的 on/off 成对结果 |")
                continue
            m_on, m_off = level_map(r_on), level_map(r_off)
            common = sorted(set(m_on) & set(m_off))
            compare_c = common[0] if common else None
            on_peak, off_peak = peak_level(r_on), peak_level(r_off)
            on_ttft = float(m_on[compare_c].get("ttft_p95_ms", 0)) if compare_c is not None else 0.0
            off_ttft = float(m_off[compare_c].get("ttft_p95_ms", 0)) if compare_c is not None else 0.0
            ttft_delta = pct_change(off_ttft, on_ttft)
            tps_delta = pct_change(float(off_peak.get("output_tps", 0) or 0), float(on_peak.get("output_tps", 0) or 0))
            lines.append(
                f"| {tp} | {compare_c if compare_c is not None else '-'} | {off_ttft} ms | {on_ttft} ms | "
                f"{fmt_pct(ttft_delta, lower_is_better=True)} | {off_peak.get('output_tps', 0)} | "
                f"{on_peak.get('output_tps', 0)} | {fmt_pct(tps_delta)} |"
            )
            by_conc = []
            for c in common:
                on_c = float(m_on[c].get("ttft_p95_ms", 0))
                off_c = float(m_off[c].get("ttft_p95_ms", 0))
                by_conc.append({
                    "concurrency": c,
                    "ttft_p95_off_ms": off_c,
                    "ttft_p95_on_ms": on_c,
                    "ttft_change_pct": None if pct_change(off_c, on_c) is None else round(pct_change(off_c, on_c), 2),
                })
            pairs.append({
                "tp": tp,
                "compare_concurrency": compare_c,
                "ttft_p95_off_ms": off_ttft,
                "ttft_p95_on_ms": on_ttft,
                "ttft_change_pct": None if ttft_delta is None else round(ttft_delta, 2),
                "peak_tps_off": off_peak.get("output_tps", 0),
                "peak_tps_on": on_peak.get("output_tps", 0),
                "peak_tps_change_pct": None if tps_delta is None else round(tps_delta, 2),
                "by_concurrency": by_conc,
            })
        lines.append("")
        lines.append("> TTFT 对比取该 TP 下 on/off 共有的最低并发档；负值表示开启缓存后更好。")
        lines.append("")
        lines.append("各共同并发档 TTFT p95：")
        lines.append("")
        lines.append("| TP | 并发 | TTFT p95 关 | TTFT p95 开 | TTFT 变化 |")
        lines.append("|---|---|---|---|---|")
        for pair in pairs:
            for item in pair.get("by_concurrency", []):
                lines.append(
                    f"| {pair['tp']} | {item['concurrency']} | {item['ttft_p95_off_ms']} ms | "
                    f"{item['ttft_p95_on_ms']} ms | {fmt_pct(item['ttft_change_pct'], lower_is_better=True)} |"
                )
        lines.append("")

    # 4. Concurrency curve
    lines.extend(["## 4. Concurrency curve (output tok/s / TTFT p95 ms)", ""])
    cs = sorted({int(lv.get("concurrency", 0)) for r in runs for lv in r.get("levels", [])})
    lines.append("| tag | " + " | ".join(f"c={c}" for c in cs) + " |")
    lines.append("|---|" + "---|" * len(cs))
    for r in runs:
        m = level_map(r)
        cells = []
        for c in cs:
            lv = m.get(c)
            if not lv:
                cells.append("-")
            else:
                fail = lv.get("fail", 0)
                suffix = f" / fail {fail}" if fail else ""
                cells.append(f"{lv.get('output_tps', 0)} / {lv.get('ttft_p95_ms', 0)} ms{suffix}")
        lines.append(f"| {r.get('tag', '-')} | " + " | ".join(cells) + " |")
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
            "| tag | concurrency | SLO limits | goodput rps | SLO attainment |",
            "|---|---|---|---|---|",
        ])
        for r in slo_runs:
            for lv in sorted(r.get("levels", []), key=lambda x: int(x.get("concurrency", 0))):
                if lv.get("slo_attainment") is None:
                    continue
                limits = []
                if lv.get("slo_ttft_ms") is not None:
                    limits.append(f"TTFT <= {lv['slo_ttft_ms']:g} ms")
                if lv.get("slo_tpot_ms") is not None:
                    limits.append(f"TPOT <= {lv['slo_tpot_ms']:g} ms")
                lines.append(
                    f"| {r.get('tag', '-')} | {lv.get('concurrency', '-')} | {', '.join(limits) or '-'} | "
                    f"{lv.get('goodput_rps', 0)} | {float(lv.get('slo_attainment', 0)) * 100:.1f}% |"
                )
        lines.append("")

    summary = {
        "generated_at": generated,
        "mock_detected": mock_detected,
        "runs": run_summaries,
        "cache_pairs": pairs,
    }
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
