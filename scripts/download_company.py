"""
Download SEC filings and XBRL facts for a company.

Usage:
    python scripts/download_company.py AAPL              # default: 3 latest 10-Ks
    python scripts/download_company.py AAPL --years 5
    python scripts/download_company.py AAPL --form 10-Q

Requires SEC_USER_AGENT in .env (a name + email; SEC requires this).
"""
import sys
import argparse
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ingestion.edgar_client import EdgarClient
from src.ingestion.xbrl_loader import load_annual_facts, get_latest_n_years

logging.basicConfig(level=logging.INFO, format="%(message)s")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("ticker", help="e.g. AAPL, NVDA, MSFT")
    parser.add_argument("--years", type=int, default=3, help="how many years of filings")
    parser.add_argument("--form", default="10-K", help="form type (10-K, 10-Q)")
    args = parser.parse_args()

    client = EdgarClient()
    ticker = args.ticker.upper()

    print(f"\n→ Resolving CIK for {ticker}...")
    cik = client.ticker_to_cik(ticker)
    print(f"  CIK: {cik}")

    # 1) Pull XBRL company facts (the structured numbers)
    print(f"\n→ Fetching XBRL company facts...")
    facts = client.get_company_facts(ticker)
    print(f"  Entity: {facts.get('entityName')}")

    annual = load_annual_facts(facts)
    if not annual.empty:
        recent = get_latest_n_years(annual, args.years)
        print(f"\n  Annual facts (last {args.years} years):")
        print(recent[["revenue", "net_income", "total_assets", "stockholders_equity"]])

    # 2) Download the actual filings
    print(f"\n→ Downloading {args.years} most recent {args.form} filings...")
    filings = client.list_filings(ticker, form_type=args.form, limit=args.years)
    for f in filings:
        path = client.download_filing(f)
        size_kb = path.stat().st_size / 1024
        print(f"  ✓ {f['report_date']} → {path.name} ({size_kb:.0f} KB)")

    print(f"\n✓ Done. Filings in data/raw/{ticker}/{args.form}/")
    print(f"  XBRL facts cached in data/cache/facts_{cik}.json")


if __name__ == "__main__":
    main()
