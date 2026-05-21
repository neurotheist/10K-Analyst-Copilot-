from __future__ import annotations

from pathlib import Path

from src.memo.schema import Citation, Claim, FinancialSnapshot, Memo
from src.memo.renderer import render_markdown
from src.memo.risk_diff import split_sentences


def test_memo_citation_verification_passes():
    memo = Memo(
        ticker="TST",
        company_name="Test Co",
        as_of_date="2026-01-01",
        recommendation="HOLD",
        conviction="low",
        business_summary=[Claim(statement="Test claim", source_ids=["s1"]), Claim(statement="Second claim", source_ids=["s1"])],
        financial_health=[Claim(statement="A", source_ids=["s1"]), Claim(statement="B", source_ids=["s1"]), Claim(statement="C", source_ids=["s1"])],
        key_risks=[Claim(statement="Risk A", source_ids=["s1"]), Claim(statement="Risk B", source_ids=["s1"])],
        what_changed_yoy=[Claim(statement="No change", source_ids=["s1"])],
        open_questions=["Question?"],
        snapshot=[FinancialSnapshot(fiscal_year=2024, revenue_usd=100, net_income_usd=10)],
        dupont=[],
        citations=[Citation(source_id="s1", ticker="TST", fiscal_year=2024, section="xbrl", excerpt="example")],
    )
    assert memo.verify_citations() == []
    md = render_markdown(memo)
    assert "Analyst Memo" in md
    assert "s1" in md


def test_sentence_split_for_risk_diff():
    text = "Short. This is a long enough sentence about regulatory risk and operations. This is another long enough sentence about cyber risk and controls."
    sentences = split_sentences(text)
    assert len(sentences) == 2
