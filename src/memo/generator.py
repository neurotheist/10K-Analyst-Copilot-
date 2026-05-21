"""
Structured analyst memo generator.

This module deliberately uses a fixed workflow instead of a free-form agent:
1. Load structured XBRL data and compute deterministic financial metrics.
2. Retrieve qualitative evidence from the 10-K search index.
3. Optionally ask an LLM to draft a structured memo.
4. Validate citations and fall back to a deterministic memo if the LLM output
   is missing, malformed, or insufficiently grounded.
"""
from __future__ import annotations

from datetime import date
import json
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from src.data import get_data_store
from src.memo.schema import Citation, Claim, DuPontInsight, FinancialSnapshot, Memo
from src.memo.risk_diff import diff_risk_factors
from src.memo.utils import clean_sentence, fmt_number, fmt_pct, safe_float
from src.tools import ratios, dupont


MAJOR_SECTIONS = {
    "business": ("item_1_business", "business model, strategy, products, customers"),
    "risks": ("item_1a_risk_factors", "risk factors, cybersecurity, regulatory, market, operations"),
    "mdna": ("item_7_mdna", "management discussion, revenue drivers, profitability, liquidity"),
}


class MemoGenerationError(RuntimeError):
    pass


class MemoGenerator:
    def __init__(self, llm_client=None, output_dir: str | Path = "memos"):
        self.llm_client = llm_client
        self.output_dir = Path(output_dir)
        self.store = get_data_store()

    def generate(
        self,
        ticker: str,
        fiscal_year: int | None = None,
        use_llm: bool = True,
        stream: bool = False,
    ) -> Memo:
        ticker = ticker.upper()
        df = self.store.get_company_df(ticker)
        if df.empty:
            raise MemoGenerationError(f"No financial data available for {ticker}.")
        years = [int(y) for y in sorted(df.index)]
        fiscal_year = fiscal_year or years[-1]
        if fiscal_year not in df.index:
            raise MemoGenerationError(f"FY{fiscal_year} unavailable for {ticker}. Available: {years}")

        context = self._build_context(ticker, fiscal_year)
        if use_llm and self.llm_client is not None:
            memo = self._try_llm_memo(context, stream=stream)
            if memo is not None and not memo.verify_citations():
                return memo
        return self._deterministic_memo(context)

    # ------------------------------------------------------------------
    # Context construction
    # ------------------------------------------------------------------
    def _build_context(self, ticker: str, fiscal_year: int) -> dict[str, Any]:
        df = self.store.get_company_df(ticker)
        company_name = ticker
        for c in self.store.list_companies():
            if c.get("ticker", "").upper() == ticker.upper():
                company_name = c.get("name") or ticker

        ratios_df = ratios.compute_all_ratios(df)
        available_years = [int(y) for y in sorted(df.index)]
        snapshot_years = [y for y in available_years if y <= fiscal_year][-3:]

        snapshots = []
        citations: list[Citation] = []
        for year in snapshot_years:
            row = df.loc[year]
            r = ratios_df.loc[year]
            snap = FinancialSnapshot(
                fiscal_year=int(year),
                revenue_usd=safe_float(row.get("revenue")),
                net_income_usd=safe_float(row.get("net_income")),
                gross_margin=safe_float(r.get("gross_margin")),
                operating_margin=safe_float(r.get("operating_margin")),
                roe=safe_float(r.get("roe")),
                cash_conversion=safe_float(r.get("cash_conversion")),
                debt_to_equity=safe_float(r.get("debt_to_equity")),
            )
            snapshots.append(snap)
            citations.append(Citation(
                source_id=f"{ticker}_FY{year}_xbrl_snapshot",
                ticker=ticker,
                fiscal_year=int(year),
                section="xbrl/computed",
                excerpt=(
                    f"Revenue={snap.revenue_usd}; Net income={snap.net_income_usd}; "
                    f"Gross margin={snap.gross_margin}; Operating margin={snap.operating_margin}; "
                    f"ROE={snap.roe}; Cash conversion={snap.cash_conversion}; Debt/equity={snap.debt_to_equity}."
                ),
            ))

        dupont_insights: list[DuPontInsight] = []
        try:
            dp = dupont.dupont_series(df)
            attr = dupont.attribute_roe_change(df)
            for year in snapshot_years:
                if year in dp.index:
                    primary = "unknown"
                    if not attr.empty and year in attr.index:
                        primary = str(attr.loc[year].get("primary_driver", "unknown"))
                    roe = safe_float(dp.loc[year].get("roe_reported")) or safe_float(dp.loc[year].get("roe_decomposed")) or 0.0
                    dupont_insights.append(DuPontInsight(
                        fiscal_year=int(year),
                        roe=roe,
                        primary_driver=primary if primary in {"margin", "turnover", "leverage", "unknown"} else "unknown",
                        commentary=f"ROE driver classified as {primary} using DuPont decomposition."
                    ))
                    citations.append(Citation(
                        source_id=f"{ticker}_FY{year}_dupont",
                        ticker=ticker,
                        fiscal_year=int(year),
                        section="computed/dupont",
                        excerpt=json.dumps(dp.loc[year].dropna().to_dict(), default=str)[:700],
                    ))
        except Exception:
            pass

        retrieved = self._retrieve_evidence(ticker, fiscal_year)
        citations.extend(retrieved["citations"])
        yoy = diff_risk_factors(ticker, fiscal_year=fiscal_year)

        return {
            "ticker": ticker,
            "company_name": company_name,
            "fiscal_year": fiscal_year,
            "available_years": available_years,
            "snapshot": snapshots,
            "dupont": dupont_insights,
            "citations": citations,
            "retrieved": retrieved,
            "risk_diff": yoy,
        }

    def _retrieve_evidence(self, ticker: str, fiscal_year: int) -> dict[str, Any]:
        citations: list[Citation] = []
        sections: dict[str, list[dict[str, Any]]] = {k: [] for k in MAJOR_SECTIONS}
        try:
            from src.retrieval.search import HybridSearcher
            searcher = HybridSearcher(use_reranker=False)
        except Exception:
            return {"sections": sections, "citations": citations, "index_available": False}

        for label, (section_id, query) in MAJOR_SECTIONS.items():
            try:
                results = searcher.search(query=query, ticker=ticker, fiscal_year=fiscal_year, section_id=section_id, top_k=3)
            except Exception:
                results = []
            for r in results:
                obj = {
                    "chunk_id": r.chunk.chunk_id,
                    "ticker": r.chunk.ticker,
                    "fiscal_year": r.chunk.fiscal_year,
                    "section_id": r.chunk.section_id,
                    "text": r.chunk.text,
                    "score": r.score,
                }
                sections[label].append(obj)
                citations.append(Citation(
                    source_id=r.chunk.chunk_id,
                    ticker=r.chunk.ticker,
                    fiscal_year=int(r.chunk.fiscal_year),
                    section=r.chunk.section_id,
                    excerpt=clean_sentence(r.chunk.text, max_len=650),
                ))
        return {"sections": sections, "citations": citations, "index_available": True}

    # ------------------------------------------------------------------
    # Optional LLM drafting
    # ------------------------------------------------------------------
    def _try_llm_memo(self, context: dict[str, Any], stream: bool = False) -> Memo | None:
        if not hasattr(self.llm_client, "chat"):
            return None
        schema_hint = Memo.model_json_schema()
        prompt = self._llm_prompt(context, schema_hint)
        try:
            response = self.llm_client.chat(
                system=(
                    "You are an equity research analyst. Return ONLY valid JSON matching the supplied schema. "
                    "Every claim must cite only source_ids provided in the context. Do not invent citations."
                ),
                messages=[{"role": "user", "content": prompt}],
                tools=None,
                max_tokens=4096,
            )
            raw_text = response.text or ""
            raw_text = raw_text.strip()
            if raw_text.startswith("```"):
                raw_text = raw_text.strip("`")
                raw_text = raw_text.replace("json\n", "", 1)
            return Memo.model_validate_json(raw_text)
        except (ValidationError, json.JSONDecodeError, Exception):
            return None

    def _llm_prompt(self, context: dict[str, Any], schema_hint: dict[str, Any]) -> str:
        slim_context = {
            "ticker": context["ticker"],
            "company_name": context["company_name"],
            "fiscal_year": context["fiscal_year"],
            "snapshot": [s.model_dump() for s in context["snapshot"]],
            "dupont": [d.model_dump() for d in context["dupont"]],
            "citations": [c.model_dump() for c in context["citations"]],
            "risk_diff": context["risk_diff"].__dict__,
        }
        return (
            "Create a concise investment memo from this grounded context.\n\n"
            f"SCHEMA:\n{json.dumps(schema_hint)[:6000]}\n\n"
            f"CONTEXT:\n{json.dumps(slim_context, default=str)[:18000]}"
        )

    # ------------------------------------------------------------------
    # Deterministic fallback
    # ------------------------------------------------------------------
    def _deterministic_memo(self, context: dict[str, Any]) -> Memo:
        ticker = context["ticker"]
        fiscal_year = context["fiscal_year"]
        snapshot: list[FinancialSnapshot] = context["snapshot"]
        latest = snapshot[-1]
        citations: list[Citation] = list(context["citations"])

        xbrl_id = f"{ticker}_FY{fiscal_year}_xbrl_snapshot"
        dupont_id = f"{ticker}_FY{fiscal_year}_dupont"
        business_ids = [c.source_id for c in citations if c.section == "item_1_business"] or [xbrl_id]
        risk_ids = [c.source_id for c in citations if c.section == "item_1a_risk_factors"] or [xbrl_id]
        mdna_ids = [c.source_id for c in citations if c.section == "item_7_mdna"] or [xbrl_id]

        business_summary = [
            Claim(statement=f"{context['company_name']} is analyzed using FY{fiscal_year} structured financials and filing text where available.", source_ids=[business_ids[0]]),
            Claim(statement="The memo combines XBRL-derived financial metrics with retrieved 10-K evidence rather than relying on unsupported model knowledge.", source_ids=[business_ids[0]]),
        ]

        financial_health = [
            Claim(statement=f"FY{fiscal_year} revenue was {fmt_number(latest.revenue_usd)} and net income was {fmt_number(latest.net_income_usd)}.", source_ids=[xbrl_id]),
            Claim(statement=f"Profitability indicators include gross margin of {fmt_pct(latest.gross_margin)}, operating margin of {fmt_pct(latest.operating_margin)}, and ROE of {fmt_pct(latest.roe)}.", source_ids=[xbrl_id]),
            Claim(statement=f"Cash conversion was {latest.cash_conversion:.2f}x." if latest.cash_conversion is not None else "Cash conversion could not be computed from available facts.", source_ids=[xbrl_id]),
        ]
        if context["dupont"]:
            financial_health.append(Claim(statement="DuPont decomposition is included to separate profitability, asset efficiency, and leverage effects on ROE.", source_ids=[dupont_id if any(c.source_id == dupont_id for c in citations) else xbrl_id]))

        key_risks = [
            Claim(statement="Risk-factor evidence was retrieved from Item 1A where the search index was available; otherwise the memo flags the need to build the search index before qualitative analysis.", source_ids=[risk_ids[0]]),
            Claim(statement="Qualitative risk conclusions should be reviewed against the cited chunks before investment use.", source_ids=[risk_ids[min(1, len(risk_ids)-1)]]),
        ]

        rd = context["risk_diff"]
        what_changed = []
        if rd.previous_year:
            if rd.added:
                diff_id = f"{ticker}_FY{fiscal_year}_risk_yoy_added"
                citations.append(Citation(
                    source_id=diff_id,
                    ticker=ticker,
                    fiscal_year=fiscal_year,
                    section="computed/risk_diff",
                    excerpt="Added risk-factor sentences: " + " | ".join(rd.added[:3]),
                ))
                what_changed.append(Claim(statement=f"Compared with FY{rd.previous_year}, the risk-factor diff surfaced newly added language in the FY{rd.current_year} filing.", source_ids=[diff_id]))
            if rd.removed:
                diff_id = f"{ticker}_FY{fiscal_year}_risk_yoy_removed"
                citations.append(Citation(
                    source_id=diff_id,
                    ticker=ticker,
                    fiscal_year=fiscal_year,
                    section="computed/risk_diff",
                    excerpt="Removed risk-factor sentences: " + " | ".join(rd.removed[:3]),
                ))
                what_changed.append(Claim(statement=f"The YoY comparison also identified risk-factor language present in FY{rd.previous_year} but removed from FY{rd.current_year}.", source_ids=[diff_id]))
        if not what_changed:
            what_changed.append(Claim(statement="YoY risk-factor diffing needs at least two indexed filings for the same ticker; no material diff was produced from the currently available index.", source_ids=[risk_ids[0]]))

        rec = "HOLD"
        conviction = "low"
        if latest.roe is not None and latest.roe > 0.15 and latest.cash_conversion is not None and latest.cash_conversion > 0.8:
            rec = "BUY"
            conviction = "medium"
        elif latest.roe is not None and latest.roe < 0:
            rec = "SELL"
            conviction = "medium"

        return Memo(
            ticker=ticker,
            company_name=context["company_name"],
            as_of_date=date.today().isoformat(),
            recommendation=rec,
            conviction=conviction,
            business_summary=business_summary,
            financial_health=financial_health,
            key_risks=key_risks,
            what_changed_yoy=what_changed,
            open_questions=[
                "Review the most recent 10-Q and earnings call for post-10-K developments.",
                "Validate whether cited risk-factor changes are boilerplate or economically material.",
                "Compare valuation and growth against peers before treating this memo as an investment conclusion.",
            ],
            snapshot=snapshot,
            dupont=context["dupont"],
            citations=citations,
        )
