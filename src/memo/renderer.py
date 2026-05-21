from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from src.memo.schema import Memo, Claim, FinancialSnapshot, DuPontInsight
from src.memo.utils import fmt_number, fmt_pct


def _claims(title: str, claims: Iterable[Claim]) -> str:
    lines = [f"## {title}", ""]
    for c in claims:
        citations = ", ".join(f"`{sid}`" for sid in c.source_ids)
        lines.append(f"- {c.statement} [{citations}]")
    lines.append("")
    return "\n".join(lines)


def _snapshot_table(snapshot: list[FinancialSnapshot]) -> str:
    if not snapshot:
        return ""
    lines = [
        "## Financial Snapshot",
        "",
        "| FY | Revenue | Net Income | Gross Margin | Operating Margin | ROE | Cash Conversion | Debt/Equity |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in snapshot:
        cash_conv = f"{s.cash_conversion:.2f}x" if s.cash_conversion is not None else "n/a"
        debt_eq = f"{s.debt_to_equity:.2f}x" if s.debt_to_equity is not None else "n/a"
        lines.append(
            f"| {s.fiscal_year} | {fmt_number(s.revenue_usd)} | {fmt_number(s.net_income_usd)} | "
            f"{fmt_pct(s.gross_margin)} | {fmt_pct(s.operating_margin)} | {fmt_pct(s.roe)} | "
            f"{cash_conv} | {debt_eq} |"
        )
    lines.append("")
    return "\n".join(lines)

def _dupont_table(dupont: list[DuPontInsight]) -> str:
    if not dupont:
        return ""
    lines = ["## DuPont / ROE Driver", "", "| FY | ROE | Primary Driver | Commentary |", "|---:|---:|---|---|"]
    for d in dupont:
        lines.append(f"| {d.fiscal_year} | {fmt_pct(d.roe)} | {d.primary_driver} | {d.commentary} |")
    lines.append("")
    return "\n".join(lines)


def render_markdown(memo: Memo) -> str:
    """Render a validated Memo object to a clean Markdown analyst memo."""
    problems = memo.verify_citations()
    status = "✅ citations verified" if not problems else f"⚠️ citation issues: {len(problems)}"
    parts = [
        f"# {memo.company_name} ({memo.ticker}) — Analyst Memo",
        "",
        f"**As of:** {memo.as_of_date}  ",
        f"**Recommendation:** {memo.recommendation}  ",
        f"**Conviction:** {memo.conviction}  ",
        f"**Grounding:** {status}",
        "",
        _snapshot_table(memo.snapshot),
        _dupont_table(memo.dupont),
        _claims("Business Summary", memo.business_summary),
        _claims("Financial Health", memo.financial_health),
        _claims("Key Risks", memo.key_risks),
        _claims("What Changed YoY", memo.what_changed_yoy),
        "## Open Questions",
        "",
    ]
    parts.extend([f"- {q}" for q in memo.open_questions] or ["- None."])
    parts.extend(["", "## Sources", ""])
    for c in memo.citations:
        excerpt = " ".join(c.excerpt.split())[:650]
        parts.append(f"- `{c.source_id}` — {c.ticker} FY{c.fiscal_year}, {c.section}: {excerpt}")
    parts.append("")
    return "\n".join(p for p in parts if p is not None)


def write_memo_files(memo: Memo, output_dir: Path | str = "memos") -> tuple[Path, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{memo.ticker}_{memo.snapshot[-1].fiscal_year if memo.snapshot else 'latest'}_memo"
    json_path = output_dir / f"{stem}.json"
    md_path = output_dir / f"{stem}.md"
    json_path.write_text(json.dumps(memo.model_dump(), indent=2), encoding="utf-8")
    md_path.write_text(render_markdown(memo), encoding="utf-8")
    return md_path, json_path
