from __future__ import annotations

import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from src.agent.financial_agent import FinancialAgent
from src.memo.generator import MemoGenerator
from src.memo.renderer import render_markdown, write_memo_files
from src.data import get_data_store


st.set_page_config(page_title="10-K Analyst Copilot", page_icon="📊", layout="wide")
st.title("📊 10-K Analyst Copilot")
st.caption("Tool-augmented RAG over SEC 10-K filings and XBRL financial facts.")


def provider_from_settings(model: str):
    if not os.getenv("ANTHROPIC_API_KEY"):
        return None
    from src.llm.claude import ClaudeProvider
    return ClaudeProvider(model=model)


@st.cache_data(show_spinner=False)
def list_companies_cached():
    try:
        return get_data_store().list_companies()
    except Exception:
        return []


with st.sidebar:
    st.header("Settings")
    model = st.selectbox("Model", ["claude-sonnet-4-6", "claude-haiku-4-5"], index=0)
    use_llm = st.toggle("Use Claude if API key is available", value=True)
    companies = list_companies_cached()
    tickers = [c["ticker"] for c in companies] or ["NVDA", "AMD", "JPM"]
    ticker = st.selectbox("Ticker", tickers)
    st.info("Run ingestion and search build locally before relying on qualitative filing citations.")

provider = provider_from_settings(model) if use_llm else None

question_tab, memo_tab, compare_tab = st.tabs(["Ask a question", "Generate memo", "Peer comparison"])

with question_tab:
    st.subheader("Ask an analyst-style question")
    default_q = f"What is {ticker}'s financial health in the latest year?"
    question = st.text_input("Question", default_q)
    if st.button("Ask", type="primary"):
        if provider is None:
            st.warning("No ANTHROPIC_API_KEY found or LLM disabled. The CLI eval has a heuristic provider, but the interactive Q&A needs Claude for natural-language answers.")
        else:
            with st.spinner("Agent is calling tools..."):
                result = FinancialAgent(provider).ask(question)
            st.markdown(result.answer)
            with st.expander("Trace"):
                st.json({"turns": result.trace.llm_turns, "tools": result.trace.tool_calls, "cost_estimate": result.trace.estimated_cost_usd()})

with memo_tab:
    st.subheader("Generate a structured analyst memo")
    year = st.number_input("Fiscal year (0 = latest)", value=0, step=1)
    if st.button("Generate memo", type="primary"):
        with st.spinner("Building memo context and verifying citations..."):
            memo = MemoGenerator(llm_client=provider).generate(ticker, fiscal_year=(None if year == 0 else int(year)), use_llm=provider is not None)
            md_path, json_path = write_memo_files(memo)
        st.success(f"Memo written to {md_path} and {json_path}")
        st.markdown(render_markdown(memo))

with compare_tab:
    st.subheader("Quick peer table")
    peers = st.multiselect("Tickers", tickers, default=tickers[: min(3, len(tickers))])
    fiscal_year = st.number_input("Fiscal year", value=2024, step=1, key="peer_year")
    if st.button("Compare peers"):
        from src.agent.tools_registry import _tool_compare_peers
        try:
            st.dataframe(_tool_compare_peers(peers, int(fiscal_year))["comparison"], use_container_width=True)
        except Exception as e:
            st.error(str(e))
