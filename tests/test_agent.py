"""Test the agent loop end-to-end using a mock LLM provider."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import json
import pytest

from src.llm.base import LLMResponse, ToolCall
from src.llm.mock import MockProvider
from src.agent.financial_agent import FinancialAgent
from src.agent.tools_registry import run_tool


# ---------------------------------------------------------------------------
# Test the registry directly first
# ---------------------------------------------------------------------------
def test_run_tool_list_companies():
    result = json.loads(run_tool("list_companies", {}))
    tickers = [c["ticker"] for c in result["companies"]]
    assert "NVDA" in tickers
    assert "AMD" in tickers


def test_run_tool_snapshot():
    result = json.loads(run_tool("get_financial_snapshot", {"ticker": "NVDA", "fiscal_year": 2024}))
    assert result["ticker"] == "NVDA"
    assert result["fiscal_year"] == 2024
    assert "ratios" in result
    assert result["ratios"]["gross_margin"] > 0.6  # NVDA had ~73%


def test_run_tool_dupont():
    result = json.loads(run_tool("analyze_dupont", {"ticker": "NVDA"}))
    assert "by_year" in result
    assert "yoy_attribution" in result
    assert len(result["by_year"]) == 4


def test_run_tool_unknown_returns_error():
    result = json.loads(run_tool("nonexistent_tool", {}))
    assert "error" in result


def test_run_tool_unknown_ticker():
    result = json.loads(run_tool("get_financial_snapshot", {"ticker": "FAKE", "fiscal_year": 2024}))
    assert "error" in result


def test_run_tool_compare_peers():
    result = json.loads(run_tool("compare_peers", {"tickers": ["NVDA", "AMD"], "fiscal_year": 2024}))
    assert result["fiscal_year"] == 2024
    assert len(result["comparison"]) == 2


# ---------------------------------------------------------------------------
# Test the agent loop with mock LLM
# ---------------------------------------------------------------------------
def _resp(text=None, tool_calls=None, stop_reason="end_turn"):
    """Helper to build LLMResponse objects for the mock."""
    return LLMResponse(
        text=text,
        tool_calls=tool_calls or [],
        stop_reason=stop_reason,
        usage={"input_tokens": 100, "output_tokens": 50},
        raw=None,
    )


def test_agent_no_tool_calls_returns_text():
    """If the LLM returns text with no tool calls, agent returns immediately."""
    provider = MockProvider([_resp(text="Hello, world.")])
    agent = FinancialAgent(provider=provider)
    result = agent.ask("Hi")
    assert result.answer == "Hello, world."
    assert provider.call_count == 1
    assert result.trace.llm_turns == 1
    assert len(result.trace.tool_calls) == 0


def test_agent_executes_tool_call_and_returns():
    """
    Two-turn flow: LLM asks for a tool, gets result, returns final answer.
    The agent uses response.raw.content to forward back to the LLM, so for the
    mock test we patch that with a minimal stand-in.
    """
    class FakeAssistantBlock:
        """Minimal stand-in for an Anthropic content block."""
        def __init__(self, **kw):
            self.__dict__.update(kw)

    class FakeRaw:
        def __init__(self, content):
            self.content = content

    tool_call = ToolCall(id="call_1", name="list_companies", arguments={})

    turn1 = _resp(
        tool_calls=[tool_call],
        stop_reason="tool_use",
    )
    turn1.raw = FakeRaw(content=[
        FakeAssistantBlock(type="tool_use", id="call_1", name="list_companies", input={})
    ])

    turn2 = _resp(text="We cover NVDA and AMD.")

    provider = MockProvider([turn1, turn2])
    agent = FinancialAgent(provider=provider)
    result = agent.ask("What companies do you have?")

    assert result.answer == "We cover NVDA and AMD."
    assert provider.call_count == 2
    assert len(result.trace.tool_calls) == 1
    assert result.trace.tool_calls[0]["tool"] == "list_companies"


def test_agent_respects_max_iterations():
    """If the LLM keeps calling tools forever, we stop at max_iterations."""
    class FakeAssistantBlock:
        def __init__(self, **kw): self.__dict__.update(kw)
    class FakeRaw:
        def __init__(self, content): self.content = content

    forever_tool = _resp(
        tool_calls=[ToolCall(id="x", name="list_companies", arguments={})],
        stop_reason="tool_use",
    )
    forever_tool.raw = FakeRaw(content=[FakeAssistantBlock(type="tool_use", id="x", name="list_companies", input={})])

    provider = MockProvider([forever_tool] * 10)
    agent = FinancialAgent(provider=provider, max_iterations=3)
    result = agent.ask("loop forever")
    assert "max iterations" in result.answer.lower()
    assert provider.call_count == 3
