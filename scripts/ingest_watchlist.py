"""
Batch ingestion: download XBRL company facts + 10-K filings for every
company in the watchlist.

USAGE:
    python scripts/ingest_watchlist.py
    python scripts/ingest_watchlist.py --skip-filings   # XBRL only (faster)
    python scripts/ingest_watchlist.py --years 5

REQUIREMENTS:
    SEC_USER_AGENT in .env (a real name + email — SEC requires this)
"""
import sys
import argparse
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import yaml
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn

from src.ingestion.edgar_client import EdgarClient
from src.ingestion.xbrl_loader import load_annual_facts

console = Console()
logging.basicConfig(level=logging.WARNING)

WATCHLIST_PATH = Path(__file__).parent.parent / "config" / "watchlist.yaml"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--watchlist", default=str(WATCHLIST_PATH))
    parser.add_argument("--years", type=int, default=None, help="override years in watchlist")
    parser.add_argument("--skip-filings", action="store_true", help="only fetch XBRL, skip 10-K downloads")
    args = parser.parse_args()

    with open(args.watchlist) as f:
        config = yaml.safe_load(f)

    years = args.years or config.get("years", 3)
    companies = config["companies"]

    console.print(f"\n[bold cyan]Ingesting {config['sector']} watchlist[/bold cyan]")
    console.print(f"[dim]{len(companies)} companies × {years} years[/dim]\n")

    client = EdgarClient()

    successes = []
    failures = []

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Companies", total=len(companies))

        for company in companies:
            ticker = company["ticker"]
            name = company.get("name", ticker)
            progress.update(task, description=f"[bold]{ticker}[/bold] — {name}")

            try:
                # 1. XBRL company facts (the structured numbers)
                facts = client.get_company_facts(ticker)
                annual = load_annual_facts(facts)
                years_loaded = len(annual)

                # 2. 10-K filings (the text)
                filings_count = 0
                if not args.skip_filings:
                    filings = client.list_filings(ticker, form_type="10-K", limit=years)
                    for f in filings:
                        client.download_filing(f)
                        filings_count += 1

                successes.append({
                    "ticker": ticker,
                    "name": name,
                    "years_xbrl": years_loaded,
                    "filings_downloaded": filings_count,
                })
            except Exception as e:
                failures.append({"ticker": ticker, "error": f"{type(e).__name__}: {e}"})

            progress.advance(task)

    # Summary
    console.print(f"\n[bold green]✓ {len(successes)} succeeded[/bold green]")
    for s in successes:
        console.print(
            f"  [green]●[/green] {s['ticker']:6} {s['name']:30}  "
            f"XBRL: {s['years_xbrl']} years   Filings: {s['filings_downloaded']}"
        )

    if failures:
        console.print(f"\n[bold red]✗ {len(failures)} failed[/bold red]")
        for f in failures:
            console.print(f"  [red]●[/red] {f['ticker']:6} {f['error']}")

    console.print(f"\n[dim]XBRL cached in data/cache/ — filings in data/raw/<TICKER>/10-K/[/dim]")
    console.print(f"[dim]Next: python scripts/demo_agent.py \"Compare JPM and BAC profitability\"[/dim]\n")


if __name__ == "__main__":
    main()
