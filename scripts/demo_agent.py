"""
Agent demo — runs a real Claude-powered agent on financial questions.

REQUIREMENTS:
  1. Get an API key at https://console.anthropic.com
  2. Add to .env:  ANTHROPIC_API_KEY=sk-ant-...
  3. pip install anthropic python-dotenv

USAGE:
  python scripts/demo_agent.py                   # runs all example questions
  python scripts/demo_agent.py "your question"   # ask your own

Each query costs roughly $0.005 - $0.02 with claude-sonnet-4-6.
Switch to claude-haiku-4-5 for ~5x cheaper (set MODEL env var).
"""
import os
import sys
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

load_dotenv()
logging.basicConfig(level=logging.WARNING)

# Sanity-check the API key BEFORE importing the provider (better error message)
if not os.getenv("ANTHROPIC_API_KEY"):
    print("\n✗ Missing ANTHROPIC_API_KEY in .env")
    print("  1. Get a key at https://console.anthropic.com")
    print("  2. Add to .env:  ANTHROPIC_API_KEY=sk-ant-...")
    print("  3. Try again.")
    sys.exit(1)

from src.llm.claude import ClaudeProvider
from src.agent.financial_agent import FinancialAgent

console = Console()


EXAMPLE_QUESTIONS = [
    "What companies do you have data on, and what years?",
    "Compare JPMorgan and Bank of America on efficiency ratio and ROTCE for the most recent year. Which is the better-run bank?",
    "What's JPMorgan's net interest margin trend? Is it improving or compressing?",
    "Looking across all big US banks, who has the strongest profitability? Use the most recent fiscal year.",
    "Did Wells Fargo's provision rate spike in any year? What might that signal?",
    # Text-search questions (require build_search_index.py to have run)
    "What does JPMorgan say about cybersecurity risks in their most recent 10-K?",
    "How does Wells Fargo describe its commercial real estate exposure?",
    "What regulatory concerns does Citigroup highlight in their risk factors?",
]


def run_one(agent: FinancialAgent, question: str):
    console.print(Panel(f"[bold cyan]Q:[/bold cyan] {question}", border_style="cyan"))

    with console.status("[yellow]Agent thinking...[/yellow]"):
        result = agent.ask(question)

    # Show the answer
    console.print(Panel(result.answer, title="[bold green]Answer[/bold green]",
                        border_style="green"))

    # Show the trace — what tools the agent decided to call
    if result.trace.tool_calls:
        t = Table(title="Tool calls (the agent's reasoning)", show_header=True,
                  header_style="bold yellow")
        t.add_column("#", width=3)
        t.add_column("Tool")
        t.add_column("Arguments")
        for i, tc in enumerate(result.trace.tool_calls, 1):
            t.add_row(str(i), tc["tool"], str(tc["arguments"]))
        console.print(t)

    # Show cost/usage
    cost = result.trace.estimated_cost_usd()
    console.print(
        f"[dim]→ {result.trace.llm_turns} LLM turn(s) · "
        f"{result.trace.total_input_tokens} in / {result.trace.total_output_tokens} out tokens · "
        f"≈ ${cost:.4f}[/dim]\n"
    )


def main():
    model = os.getenv("MODEL", "claude-sonnet-4-6")
    console.print(f"[bold]Using model:[/bold] {model}\n")

    provider = ClaudeProvider(model=model)
    agent = FinancialAgent(provider=provider)

    # Custom question from CLI?
    if len(sys.argv) > 1:
        run_one(agent, " ".join(sys.argv[1:]))
        return

    # Otherwise run all examples
    for q in EXAMPLE_QUESTIONS:
        run_one(agent, q)
        console.print("─" * 80)

    console.print("\n[bold green]✓ Demo complete.[/bold green]")
    console.print("[dim]Try your own: python scripts/demo_agent.py \"your question here\"[/dim]\n")


if __name__ == "__main__":
    main()
