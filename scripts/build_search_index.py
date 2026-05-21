"""
Build the search index from downloaded 10-K filings.

Reads everything under data/raw/<TICKER>/10-K/, parses each into sections,
chunks them, embeds them, builds BM25, and saves to data/search_index/.

USAGE:
    python scripts/build_search_index.py

First run downloads ~500MB of embedding models to your HuggingFace cache.
Subsequent runs are fast — just re-embedding any new filings you've ingested.

REQUIREMENTS:
- You must have already run: python scripts/ingest_watchlist.py
- sentence-transformers, rank-bm25 (in requirements.txt)
"""
import sys
import logging
from pathlib import Path
import re

sys.path.insert(0, str(Path(__file__).parent.parent))

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn

from src.ingestion.filing_parser import parse_filing
from src.retrieval.chunker import chunk_sections
from src.retrieval.search import build_index, INDEX_DIR

console = Console()
logging.basicConfig(level=logging.WARNING)

RAW_DIR = Path("data/raw")

# Filename format: 2024-04-15_jpm-20240331.htm  → fiscal_year 2024
DATE_RE = re.compile(r"^(\d{4})-\d{2}-\d{2}_")


def discover_filings() -> list[dict]:
    """Walk data/raw/ and find all downloaded 10-K filings."""
    out = []
    if not RAW_DIR.exists():
        return out
    for ticker_dir in sorted(RAW_DIR.iterdir()):
        if not ticker_dir.is_dir():
            continue
        ticker = ticker_dir.name
        for form_dir in ticker_dir.iterdir():
            if not form_dir.is_dir():
                continue
            form_type = form_dir.name
            for filing_file in sorted(form_dir.glob("*.htm*")):
                m = DATE_RE.match(filing_file.name)
                if not m:
                    continue
                out.append({
                    "ticker": ticker,
                    "form_type": form_type,
                    "fiscal_year": int(m.group(1)),
                    "path": filing_file,
                })
    return out


def main():
    filings = discover_filings()
    if not filings:
        console.print("[red]No filings found in data/raw/[/red]")
        console.print("[dim]Run: python scripts/ingest_watchlist.py first.[/dim]")
        sys.exit(1)

    console.print(f"\n[bold cyan]Building search index[/bold cyan]")
    console.print(f"[dim]Found {len(filings)} filings across "
                  f"{len({f['ticker'] for f in filings})} companies[/dim]\n")

    all_chunks = []

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Parsing + chunking", total=len(filings))

        for f in filings:
            progress.update(task, description=f"[bold]{f['ticker']}[/bold] FY{f['fiscal_year']}")
            try:
                sections = parse_filing(
                    f["path"],
                    ticker=f["ticker"],
                    fiscal_year=f["fiscal_year"],
                    form_type=f["form_type"],
                )
                chunks = chunk_sections(sections)
                all_chunks.extend(chunks)
            except Exception as e:
                console.print(f"  [red]✗ {f['ticker']} FY{f['fiscal_year']}: {e}[/red]")
            progress.advance(task)

    console.print(f"\n[green]✓ Parsed {len(all_chunks)} chunks[/green]")

    # Show distribution
    by_ticker = {}
    by_section = {}
    for c in all_chunks:
        by_ticker[c.ticker] = by_ticker.get(c.ticker, 0) + 1
        by_section[c.section_id] = by_section.get(c.section_id, 0) + 1

    console.print(f"\n[bold]Chunks per ticker:[/bold]")
    for t, n in sorted(by_ticker.items()):
        console.print(f"  {t:6} {n:5} chunks")

    console.print(f"\n[bold]Chunks per section:[/bold]")
    for s, n in sorted(by_section.items(), key=lambda x: -x[1]):
        console.print(f"  {s:30} {n:5} chunks")

    console.print(f"\n[yellow]Building embeddings and BM25 index...[/yellow]")
    console.print(f"[dim]First run downloads ~500MB of models. Be patient.[/dim]\n")

    build_index(all_chunks)

    console.print(f"\n[bold green]✓ Index built at {INDEX_DIR}/[/bold green]")
    console.print(f"[dim]Try: python scripts/demo_agent.py "
                  f"\"What does JPMorgan say about regulatory risks?\"[/dim]\n")


if __name__ == "__main__":
    main()
