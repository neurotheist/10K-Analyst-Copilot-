"""
Mock provider for testing.

Plays back a scripted sequence of responses. Lets us unit-test the agent
loop (tool dispatch, message threading, citation handling) without burning
API credits or needing internet.

Usage:
    provider = MockProvider([
        LLMResponse(text=None, tool_calls=[ToolCall("c1", "get_snapshot", {"ticker": "NVDA"})], ...),
        LLMResponse(text="Final answer: ...", tool_calls=[], ...),
    ])
"""
from __future__ import annotations
from .base import LLMProvider, LLMResponse


class MockProvider(LLMProvider):

    def __init__(self, scripted_responses: list[LLMResponse]):
        self._responses = list(scripted_responses)
        self.call_count = 0

    @property
    def name(self) -> str:
        return "mock"

    def chat(self, system, messages, tools=None, max_tokens=2048) -> LLMResponse:
        if not self._responses:
            raise RuntimeError("MockProvider: ran out of scripted responses")
        self.call_count += 1
        return self._responses.pop(0)
