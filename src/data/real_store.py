"""
Real data store — loads company financials from cached SEC XBRL data.

INTERFACE-COMPATIBLE with sample_companies.py:
    get_company_df(ticker) → pd.DataFrame
    list_companies()       → list[dict]

So nothing in the agent or tool layer has to change. We swap stores via
src/data/__init__.py without touching anything downstream. This is what
makes the LLMProvider pattern + clean data interface so powerful.
"""
from __future__ import annotations
import json
from pathlib import Path
import logging

import pandas as pd
import yaml

from src.ingestion.edgar_client import EdgarClient
from src.ingestion.xbrl_loader import load_annual_facts

logger = logging.getLogger(__name__)

WATCHLIST_PATH = Path(__file__).parent.parent.parent / "config" / "watchlist.yaml"
CACHE_DIR = Path("data/cache")


class RealDataStore:
    """Loads from local XBRL cache, with on-demand fetch as fallback."""

    def __init__(self, watchlist_path: Path | str = WATCHLIST_PATH, auto_fetch: bool = True):
        self.watchlist_path = Path(watchlist_path)
        self.auto_fetch = auto_fetch
        self._loaded: dict[str, pd.DataFrame] = {}
        self._watchlist = self._load_watchlist()
        self._edgar_client = None  # lazy

    def _load_watchlist(self) -> dict:
        if not self.watchlist_path.exists():
            return {"companies": []}
        with open(self.watchlist_path) as f:
            return yaml.safe_load(f)

    def _get_client(self) -> EdgarClient:
        if self._edgar_client is None:
            self._edgar_client = EdgarClient()
        return self._edgar_client

    def _cik_for(self, ticker: str) -> str:
        """Find CIK from ticker map cache."""
        ticker = ticker.upper()
        ticker_map_file = CACHE_DIR / "ticker_map.json"
        if not ticker_map_file.exists():
            client = self._get_client()
            return client.ticker_to_cik(ticker)
        with open(ticker_map_file) as f:
            mapping = json.load(f)
        if ticker in mapping:
            return mapping[ticker]
        # Fallback to fetch
        return self._get_client().ticker_to_cik(ticker)

    def _load_from_cache(self, ticker: str) -> pd.DataFrame | None:
        """Try to load a ticker's XBRL data from the local cache."""
        try:
            cik = self._cik_for(ticker)
        except Exception as e:
            logger.warning(f"Could not resolve CIK for {ticker}: {e}")
            return None

        facts_file = CACHE_DIR / f"facts_{cik}.json"
        if not facts_file.exists():
            return None

        with open(facts_file) as f:
            facts = json.load(f)
        df = load_annual_facts(facts)
        if df.empty:
            return None
        return df

    def get_company_df(self, ticker: str) -> pd.DataFrame:
        """Load financial data for a company."""
        ticker = ticker.upper()
        if ticker in self._loaded:
            return self._loaded[ticker]

        df = self._load_from_cache(ticker)

        if df is None and self.auto_fetch:
            # Try to fetch fresh from SEC
            logger.info(f"{ticker} not in cache — fetching from SEC...")
            try:
                client = self._get_client()
                facts = client.get_company_facts(ticker)
                df = load_annual_facts(facts)
            except Exception as e:
                raise KeyError(
                    f"{ticker} not in cache and auto-fetch failed: {e}. "
                    f"Run: python scripts/ingest_watchlist.py"
                )

        if df is None or df.empty:
            available = [c["ticker"] for c in self._watchlist.get("companies", [])]
            raise KeyError(
                f"No data for {ticker}. Available in watchlist: {available}. "
                f"Run: python scripts/ingest_watchlist.py"
            )

        self._loaded[ticker] = df
        return df

    def list_companies(self) -> list[dict]:
        """Return all watchlist companies that have data in the cache."""
        out = []
        for entry in self._watchlist.get("companies", []):
            ticker = entry["ticker"]
            df = self._load_from_cache(ticker)
            if df is None:
                continue
            out.append({
                "ticker": ticker,
                "name": entry.get("name", df.attrs.get("company_name", ticker)),
                "years_available": [int(y) for y in df.index.tolist()],
            })
        return out
