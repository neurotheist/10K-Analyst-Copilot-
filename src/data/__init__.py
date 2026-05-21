"""
Data store factory.

Decides between RealDataStore (loads from SEC cache) and the sample
NVDA/AMD store based on what's available. The agent always calls
`get_data_store()` — never instantiates a specific store directly.

This means:
- Before ingestion: agent uses sample data (NVDA, AMD)
- After ingestion: agent uses real data (whatever's in your watchlist)
- No code changes needed to flip
"""
from __future__ import annotations
import os
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

CACHE_DIR = Path("data/cache")

_cached_store = None


def _has_real_data() -> bool:
    """Check if any XBRL facts have been cached."""
    if not CACHE_DIR.exists():
        return False
    return any(CACHE_DIR.glob("facts_*.json"))


def get_data_store(force: str | None = None):
    """
    Get the active data store. Cached for the process.

    Args:
        force: 'sample' or 'real' to override autodetection.
               Defaults to env var DATA_STORE, else autodetect.
    """
    global _cached_store
    if _cached_store is not None and force is None:
        return _cached_store

    choice = force or os.getenv("DATA_STORE", "auto")

    if choice == "sample":
        store = _SampleStoreWrapper()
    elif choice == "real":
        from src.data.real_store import RealDataStore
        store = RealDataStore()
    else:  # auto
        if _has_real_data():
            from src.data.real_store import RealDataStore
            store = RealDataStore()
            logger.info("Using real SEC data store")
        else:
            store = _SampleStoreWrapper()
            logger.info("Using sample data store (no cached SEC data found)")

    _cached_store = store
    return store


class _SampleStoreWrapper:
    """Adapts the sample_companies functions into the store interface."""
    def get_company_df(self, ticker: str):
        from src.data.sample_companies import get_company_df
        return get_company_df(ticker)

    def list_companies(self):
        from src.data.sample_companies import list_companies
        return list_companies()
