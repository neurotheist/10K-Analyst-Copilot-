"""
SEC EDGAR API client.

The SEC provides free, public APIs at data.sec.gov. No API key needed,
but every request MUST include a User-Agent header with your contact info,
or you get blocked with a 403.

Key endpoints we use:
- /submissions/CIK{10-digit}.json — list of all filings for a company
- /api/xbrl/companyfacts/CIK{10-digit}.json — all structured financial facts
- /Archives/edgar/data/{cik}/{accession}/... — the actual filing documents

Rate limit: 10 requests/second. We add a small delay to stay polite.
"""
import os
import time
import json
import logging
from pathlib import Path
from typing import Optional

import requests
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

BASE_DATA = "https://data.sec.gov"
BASE_ARCHIVES = "https://www.sec.gov/Archives/edgar/data"
TICKER_MAP_URL = "https://www.sec.gov/files/company_tickers.json"


class EdgarClient:
    """Lightweight client for the SEC EDGAR public APIs."""

    def __init__(self, user_agent: Optional[str] = None, cache_dir: str = "data/cache"):
        self.user_agent = user_agent or os.getenv("SEC_USER_AGENT")
        if not self.user_agent or "your.email" in self.user_agent.lower():
            raise ValueError(
                "Set SEC_USER_AGENT in .env to a real name and email. "
                "Example: 'Jane Doe jane@example.com'"
            )
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": self.user_agent,
            "Accept-Encoding": "gzip, deflate",
        })
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._ticker_map = None

    def _get(self, url: str, sleep: float = 0.12) -> requests.Response:
        """GET with polite rate limiting (≈8 req/s, under the 10/s limit)."""
        time.sleep(sleep)
        resp = self.session.get(url, timeout=30)
        resp.raise_for_status()
        return resp

    # ------------------------------------------------------------------
    # Ticker to CIK lookup
    # ------------------------------------------------------------------
    def _load_ticker_map(self) -> dict:
        """Load the SEC's ticker → CIK mapping (cached locally)."""
        cache_file = self.cache_dir / "ticker_map.json"
        if cache_file.exists():
            with open(cache_file) as f:
                return json.load(f)
        logger.info("Downloading ticker → CIK mapping from SEC...")
        data = self._get(TICKER_MAP_URL).json()
        # The SEC returns {"0": {"cik_str": ..., "ticker": ..., "title": ...}, ...}
        # Reshape to {TICKER: cik_str}
        mapping = {v["ticker"].upper(): str(v["cik_str"]).zfill(10) for v in data.values()}
        with open(cache_file, "w") as f:
            json.dump(mapping, f)
        return mapping

    def ticker_to_cik(self, ticker: str) -> str:
        """Convert a ticker symbol (e.g. 'AAPL') to a 10-digit CIK."""
        if self._ticker_map is None:
            self._ticker_map = self._load_ticker_map()
        ticker = ticker.upper()
        if ticker not in self._ticker_map:
            raise ValueError(f"Ticker '{ticker}' not found in SEC mapping.")
        return self._ticker_map[ticker]

    # ------------------------------------------------------------------
    # Submissions: list of filings for a company
    # ------------------------------------------------------------------
    def get_submissions(self, cik: str) -> dict:
        """Get all filing metadata for a company. Returns a big JSON blob."""
        cik = cik.zfill(10)
        url = f"{BASE_DATA}/submissions/CIK{cik}.json"
        return self._get(url).json()

    def list_filings(self, ticker: str, form_type: str = "10-K", limit: int = 5) -> list[dict]:
        """
        List recent filings of a given form type for a ticker.
        Returns a list of dicts with: accession_number, filing_date, primary_doc, form.
        """
        cik = self.ticker_to_cik(ticker)
        subs = self.get_submissions(cik)
        recent = subs["filings"]["recent"]

        results = []
        for i in range(len(recent["accessionNumber"])):
            if recent["form"][i] == form_type:
                results.append({
                    "cik": cik,
                    "ticker": ticker.upper(),
                    "accession_number": recent["accessionNumber"][i],
                    "filing_date": recent["filingDate"][i],
                    "report_date": recent["reportDate"][i],
                    "primary_doc": recent["primaryDocument"][i],
                    "form": recent["form"][i],
                })
                if len(results) >= limit:
                    break
        return results

    # ------------------------------------------------------------------
    # XBRL company facts: structured financial data
    # ------------------------------------------------------------------
    def get_company_facts(self, ticker: str) -> dict:
        """
        Get all XBRL facts ever filed by a company. This is the gold mine:
        every line item (Revenues, NetIncomeLoss, Assets, etc.) with full
        history. Returns a big JSON. Cached locally.
        """
        cik = self.ticker_to_cik(ticker)
        cache_file = self.cache_dir / f"facts_{cik}.json"
        if cache_file.exists():
            with open(cache_file) as f:
                return json.load(f)

        url = f"{BASE_DATA}/api/xbrl/companyfacts/CIK{cik}.json"
        logger.info(f"Fetching company facts for {ticker} (CIK {cik})...")
        data = self._get(url).json()
        with open(cache_file, "w") as f:
            json.dump(data, f)
        return data

    # ------------------------------------------------------------------
    # Download an actual filing document
    # ------------------------------------------------------------------
    def download_filing(self, filing: dict, output_dir: str = "data/raw") -> Path:
        """
        Download the primary document of a filing (usually the 10-K HTML).
        `filing` is a dict from list_filings().
        """
        out = Path(output_dir) / filing["ticker"] / filing["form"]
        out.mkdir(parents=True, exist_ok=True)

        # SEC URLs need the accession number with dashes removed in the path
        accession_clean = filing["accession_number"].replace("-", "")
        cik_int = int(filing["cik"])
        url = f"{BASE_ARCHIVES}/{cik_int}/{accession_clean}/{filing['primary_doc']}"

        filename = f"{filing['report_date']}_{filing['primary_doc']}"
        filepath = out / filename
        if filepath.exists():
            logger.info(f"Already downloaded: {filepath}")
            return filepath

        logger.info(f"Downloading {url}")
        resp = self._get(url)
        filepath.write_bytes(resp.content)
        return filepath
