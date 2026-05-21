"""
Claude provider (Anthropic API).

Uses the official `anthropic` Python SDK. Requires ANTHROPIC_API_KEY in .env.

Default model: claude-sonnet-4-6 (balanced — $3 input / $15 output per M tokens)
Cheaper option: claude-haiku-4-5 ($1 input / $5 output per M tokens)

The expensive token in tool-use loops is usually OUTPUT (the model is generating
tool-call JSON). For this project's typical query you'll spend < $0.02.
"""
from __future__ import annotations
import os
import json

from anthropic import Anthropic

from .base import LLMProvider, LLMResponse, ToolCall


class ClaudeProvider(LLMProvider):

    def __init__(self, model: str = "claude-sonnet-4-6", api_key: str | None = None):
        self.model = model
        self.client = Anthropic(api_key=api_key or os.getenv("ANTHROPIC_API_KEY"))

    @property
    def name(self) -> str:
        return self.model

    def chat(self, system, messages, tools=None, max_tokens=2048) -> LLMResponse:
        # Convert our provider-neutral messages into the Anthropic format.
        # Our format: {role: "user"|"assistant"|"tool", content: str OR list of blocks}
        # Anthropic format: {role: "user"|"assistant", content: str OR list of blocks}
        # Tool results in Anthropic are sent as a user message with tool_result blocks.
        api_messages = []
        for m in messages:
            if m["role"] == "tool":
                # Convert tool results to Anthropic's expected shape
                api_messages.append({
                    "role": "user",
                    "content": [{
                        "type": "tool_result",
                        "tool_use_id": m["tool_call_id"],
                        "content": m["content"],
                    }],
                })
            else:
                api_messages.append({"role": m["role"], "content": m["content"]})

        kwargs = {
            "model": self.model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": api_messages,
        }
        if tools:
            kwargs["tools"] = tools

        resp = self.client.messages.create(**kwargs)

        # Parse the response into our unified shape
        text_parts = []
        tool_calls = []
        for block in resp.content:
            if block.type == "text":
                text_parts.append(block.text)
            elif block.type == "tool_use":
                tool_calls.append(ToolCall(
                    id=block.id,
                    name=block.name,
                    arguments=dict(block.input),
                ))

        return LLMResponse(
            text="\n".join(text_parts) if text_parts else None,
            tool_calls=tool_calls,
            stop_reason=resp.stop_reason,
            usage={
                "input_tokens": resp.usage.input_tokens,
                "output_tokens": resp.usage.output_tokens,
            },
            raw=resp,
        )
