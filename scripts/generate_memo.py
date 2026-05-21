#!/usr/bin/env python
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
from rich.console import Console

from src.memo.generator import MemoGenerator
from src.memo.renderer import render_markdown, write_memo_files

console = Console()


def make_provider(model: str | None):
    if not os.getenv("ANTHROPIC_API_KEY"):
        return None
    try:
        from src.llm.claude import ClaudeProvider
        return ClaudeProvider(model=model or os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6"))
    except Exception as e:
        console.print(f"[yellow]Could not initialize Claude provider: {e}. Falling back to deterministic memo.[/yellow]")
        return None


def main():
    load_dotenv()
    parser = argparse.ArgumentParser(description="Generate a structured 10-K analyst memo.")
    parser.add_argument("ticker", help="Ticker symbol, e.g. JPM")
    parser.add_argument("--year", type=int, default=None, help="Fiscal year. Defaults to latest available.")
    parser.add_argument("--output-dir", default="memos")
    parser.add_argument("--no-llm", action="store_true", help="Do not call an LLM; use deterministic grounded memo.")
    parser.add_argument("--model", default=None, help="Anthropic model name if using Claude.")
    parser.add_argument("--print", action="store_true", help="Print markdown to stdout.")
    args = parser.parse_args()

    provider = None if args.no_llm else make_provider(args.model)
    gen = MemoGenerator(llm_client=provider, output_dir=args.output_dir)
    memo = gen.generate(args.ticker, fiscal_year=args.year, use_llm=not args.no_llm)
    md_path, json_path = write_memo_files(memo, args.output_dir)

    console.print(f"[bold green]Memo generated[/bold green]")
    console.print(f"Markdown: [cyan]{md_path}[/cyan]")
    console.print(f"JSON:     [cyan]{json_path}[/cyan]")
    problems = memo.verify_citations()
    if problems:
        console.print(f"[yellow]Citation warnings: {len(problems)}[/yellow]")
        for p in problems[:5]:
            console.print(f"  - {p}")
    else:
        console.print("[green]Citations verified.[/green]")

    if args.print:
        print("\n" + render_markdown(memo))


if __name__ == "__main__":
    main()
