#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv


@dataclass
class EvalRow:
    id: str
    question: str
    answer: str
    correct_contains: bool
    expected_tool_hit: bool
    tools_called: list[str]
    latency_s: float
    estimated_cost_usd: float


def load_benchmark(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def make_provider(model: str | None):
    # If no API key is present, use a tiny deterministic provider that exercises the tool loop.
    if os.getenv("ANTHROPIC_API_KEY"):
        from src.llm.claude import ClaudeProvider
        return ClaudeProvider(model=model or os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6"))
    from src.llm.base import LLMProvider, LLMResponse, ToolCall

    class HeuristicEvalProvider(LLMProvider):
        @property
        def name(self):
            return "heuristic-eval"

        def chat(self, system, messages, tools=None, max_tokens=2048):
            last_user = ""
            tool_results = []
            for m in messages:
                if m["role"] == "user" and isinstance(m.get("content"), str):
                    last_user = m["content"]
                if m["role"] == "tool":
                    tool_results.append(m["content"])
            if tool_results:
                return LLMResponse(text="Answer based on tool output: " + tool_results[-1][:900], tool_calls=[], stop_reason="end_turn", usage={"input_tokens":0,"output_tokens":0})
            q = last_user.lower()
            if "compare" in q:
                return LLMResponse(None, [ToolCall("c1", "compare_peers", {"tickers":["NVDA","AMD"],"fiscal_year":2024})], "tool_use", {"input_tokens":0,"output_tokens":0})
            if "roe" in q or "dupont" in q:
                return LLMResponse(None, [ToolCall("c1", "analyze_dupont", {"ticker":"NVDA"})], "tool_use", {"input_tokens":0,"output_tokens":0})
            return LLMResponse(None, [ToolCall("c1", "get_financial_snapshot", {"ticker":"NVDA","fiscal_year":2024})], "tool_use", {"input_tokens":0,"output_tokens":0})
    return HeuristicEvalProvider()


def run_eval(benchmark_path: Path, model: str | None = None) -> tuple[list[EvalRow], dict]:
    from src.agent.financial_agent import FinancialAgent
    provider = make_provider(model)
    agent = FinancialAgent(provider=provider)
    cases = load_benchmark(benchmark_path)
    results = []
    for case in cases:
        t0 = time.perf_counter()
        result = agent.ask(case["question"])
        latency = time.perf_counter() - t0
        answer_l = result.answer.lower()
        expected_contains = [s.lower() for s in case.get("expected_answer_contains", [])]
        correct_contains = all(s in answer_l for s in expected_contains) if expected_contains else True
        tools_called = [t["tool"] for t in result.trace.tool_calls]
        expected_tools = case.get("expected_tools", [])
        expected_tool_hit = all(t in tools_called for t in expected_tools) if expected_tools else True
        results.append(EvalRow(
            id=case["id"],
            question=case["question"],
            answer=result.answer,
            correct_contains=correct_contains,
            expected_tool_hit=expected_tool_hit,
            tools_called=tools_called,
            latency_s=latency,
            estimated_cost_usd=result.trace.estimated_cost_usd(),
        ))
    summary = {
        "model": provider.name,
        "n": len(results),
        "contains_accuracy": sum(r.correct_contains for r in results) / max(1, len(results)),
        "tool_routing_accuracy": sum(r.expected_tool_hit for r in results) / max(1, len(results)),
        "mean_latency_s": sum(r.latency_s for r in results) / max(1, len(results)),
        "mean_cost_usd": sum(r.estimated_cost_usd for r in results) / max(1, len(results)),
    }
    return results, summary


def write_report(results: list[EvalRow], summary: dict, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"results_{datetime.now().strftime('%Y-%m-%d_%H%M%S')}.md"
    lines = ["# Evaluation Results", "", "## Summary", ""]
    for k, v in summary.items():
        if isinstance(v, float):
            lines.append(f"- **{k}:** {v:.4f}")
        else:
            lines.append(f"- **{k}:** {v}")
    lines += ["", "## Per-question Results", "", "| ID | Contains OK | Tool OK | Latency | Tools |", "|---|---:|---:|---:|---|"]
    for r in results:
        lines.append(f"| {r.id} | {r.correct_contains} | {r.expected_tool_hit} | {r.latency_s:.2f}s | {', '.join(r.tools_called)} |")
    lines += ["", "## Raw JSON", "", "```json", json.dumps([asdict(r) for r in results], indent=2), "```", ""]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main():
    load_dotenv()
    parser = argparse.ArgumentParser(description="Run the project benchmark.")
    parser.add_argument("--benchmark", default="evals/benchmark.jsonl")
    parser.add_argument("--model", default=None)
    parser.add_argument("--out-dir", default="evals")
    args = parser.parse_args()
    results, summary = run_eval(Path(args.benchmark), model=args.model)
    path = write_report(results, summary, Path(args.out_dir))
    print(json.dumps(summary, indent=2))
    print(f"Report written to {path}")


if __name__ == "__main__":
    main()
