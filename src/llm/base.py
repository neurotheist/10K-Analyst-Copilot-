"""
Provider-agnostic LLM interface.

Any LLM backend (Claude, OpenAI, Ollama, etc.) implements this.
The agent code only talks to LLMProvider, never to a specific vendor SDK.

WHY THIS MATTERS:
- Swap providers via .env, no code changes
- Adding a new provider = ~50 lines (one new file)
- Test the agent with a MockProvider, no API calls needed
- On your resume: "Designed a provider-agnostic LLM layer..."
"""
from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass
class ToolCall:
    """A request from the LLM to call a tool."""
    id: str              # opaque ID — used to match the result back
    name: str            # tool name, e.g. "get_financial_snapshot"
    arguments: dict      # parsed arguments, e.g. {"ticker": "NVDA"}


@dataclass
class ToolResult:
    """The result of executing a tool call, sent back to the LLM."""
    tool_call_id: str
    content: str         # JSON-stringified result


@dataclass
class LLMResponse:
    """Unified response shape across providers."""
    text: str | None              # free text the model wrote (None if pure tool call)
    tool_calls: list[ToolCall]    # tool calls the model wants to make
    stop_reason: str              # 'end_turn' | 'tool_use' | 'max_tokens'
    usage: dict[str, int]         # {input_tokens, output_tokens}
    raw: Any = None               # provider-specific raw response, for debugging


class LLMProvider(ABC):
    """Every backend implements these two methods."""

    @abstractmethod
    def chat(
        self,
        system: str,
        messages: list[dict],
        tools: list[dict] | None = None,
        max_tokens: int = 2048,
    ) -> LLMResponse:
        """Send a chat completion request.

        Args:
            system: system prompt
            messages: list of {role, content} dicts in a provider-neutral format
            tools: list of tool schemas (JSON Schema for input)
            max_tokens: max output tokens
        """

    @property
    @abstractmethod
    def name(self) -> str:
        """Friendly provider name, e.g. 'claude-sonnet-4-6'."""
