"""
Financial agent — the tool-use loop.

THE AGENT LOOP:
  1. Send user question + tool definitions to LLM
  2. LLM responds with either text (done) or tool calls (keep going)
  3. If tool calls: execute each one, send results back, loop
  4. Track every tool call so we can show citations and trace

This is the classic ReAct pattern. Boring and reliable, which is what you
want. We deliberately do NOT use LangGraph here yet — that comes later, when
we need conditional branching across more complex workflows. For Q&A like
this, a simple loop is the right tool.

USAGE:
    from src.llm.claude import ClaudeProvider
    from src.agent.financial_agent import FinancialAgent

    agent = FinancialAgent(provider=ClaudeProvider())
    result = agent.ask("What's NVIDIA's profit margin trend?")
    print(result.answer)
    print(result.trace)  # full tool-call history
"""
from __future__ import annotations
from dataclasses import dataclass, field
import logging

from src.llm.base import LLMProvider, LLMResponse
from src.agent.tools_registry import TOOL_SCHEMAS, run_tool

logger = logging.getLogger(__name__)


SYSTEM_PROMPT = """You are a senior equity research analyst with deep finance expertise.
You answer questions about public companies using ONLY data returned by your tools.
You never invent numbers, estimates, or facts. Every numeric claim must come from a tool call.

WORKFLOW:
1. Decide which tool(s) you need. You can call multiple tools across multiple turns.
2. When you have the data, give a clear, analyst-quality answer.
3. Cite the tool calls that backed your claims by referencing them
   (e.g. "FY2024 net margin of 48.8% per get_financial_snapshot",
    or "per JPM 10-K Risk Factors: chunk_id JPM_10K_2024_item_1a_risk_factors_chunk_3").
4. If asked WHY a metric changed, use analyze_dupont — it attributes ROE
   moves to margins / turnover / leverage.
5. If asked about earnings quality, use assess_earnings_quality.
6. For comparisons, use compare_peers.
7. For QUALITATIVE questions about what a company SAYS — risk factors, MD&A,
   regulatory commentary, business strategy, competitive positioning — use
   search_filings. Always pass `ticker` to scope. Then cite the chunk_ids
   you used.
8. If the user asks about a company you have no data for, say so plainly —
   do not improvise from general knowledge.

BANKS ARE DIFFERENT. JPM, BAC, WFC, C, GS, MS, USB, PNC, TFC, COF and other
banks have a fundamentally different P&L structure than industrials/tech.
For banks:
- Use get_bank_metrics for Net Interest Margin, Efficiency Ratio, Loan-to-Deposit, etc.
- Don't expect "gross margin" or "inventory days" to be meaningful.
- The standard ROE/ROA tools still work, but interpret bank ROA as 1-1.5% being
  good (banks are leveraged 10:1+; that's structural, not a red flag).
- get_financial_snapshot will automatically include bank_metrics for banks.

Keep answers concise and substantive. No filler."""


@dataclass
class AgentTrace:
    """Records every step the agent took."""
    tool_calls: list[dict] = field(default_factory=list)
    llm_turns: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0

    def add_tool_call(self, name: str, arguments: dict, result: str):
        self.tool_calls.append({"tool": name, "arguments": arguments, "result_preview": result[:200]})

    def add_usage(self, usage: dict):
        self.total_input_tokens += usage.get("input_tokens", 0)
        self.total_output_tokens += usage.get("output_tokens", 0)

    def estimated_cost_usd(self, input_rate=3.0, output_rate=15.0) -> float:
        """Default rates are claude-sonnet-4-6 per million tokens."""
        return (self.total_input_tokens * input_rate +
                self.total_output_tokens * output_rate) / 1_000_000


@dataclass
class AgentResult:
    question: str
    answer: str
    trace: AgentTrace


class FinancialAgent:

    def __init__(self, provider: LLMProvider, max_iterations: int = 8):
        self.provider = provider
        self.max_iterations = max_iterations  # safety bound to prevent infinite loops

    def ask(self, question: str) -> AgentResult:
        trace = AgentTrace()
        messages = [{"role": "user", "content": question}]

        for iteration in range(self.max_iterations):
            response: LLMResponse = self.provider.chat(
                system=SYSTEM_PROMPT,
                messages=messages,
                tools=TOOL_SCHEMAS,
            )
            trace.llm_turns += 1
            trace.add_usage(response.usage)

            # If no tool calls, we have the final answer
            if not response.tool_calls:
                return AgentResult(
                    question=question,
                    answer=response.text or "(empty)",
                    trace=trace,
                )

            # Otherwise: record the assistant's turn (text + tool_use blocks)
            # Use raw content so Anthropic gets the exact original blocks back
            assistant_content = response.raw.content if response.raw else []
            messages.append({"role": "assistant", "content": assistant_content})

            # Execute each tool call and send results back
            for call in response.tool_calls:
                logger.info(f"Tool call: {call.name}({call.arguments})")
                result = run_tool(call.name, call.arguments)
                trace.add_tool_call(call.name, call.arguments, result)
                messages.append({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": result,
                })

        # Hit iteration cap
        return AgentResult(
            question=question,
            answer="(Agent hit max iterations without producing a final answer.)",
            trace=trace,
        )
