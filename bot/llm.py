from __future__ import annotations

import json
import os
import re
import uuid
from dataclasses import dataclass, field

import httpx

from .knowledge import KnowledgeBase


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict

@dataclass
class LLMReply:
    text: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)

class OpenAICompatible:
    def __init__(self, model: str, base_url: str, api_key: str):
        self.model, self.base_url, self.api_key = model, base_url.rstrip("/"), api_key

    def chat(self, system: str, history: list[dict], tools: list[dict]) -> LLMReply:
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, *history],
            "tools": [{"type": "function", "function": t} for t in tools],
            "temperature": 0.3,  # low = more predictable answers, good for support bots
        }
        r = httpx.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json=body,
            timeout=60,
        )
        r.raise_for_status()
        msg = r.json()["choices"][0]["message"]
        calls = [
            ToolCall(
                id=tc.get("id") or "call_" + uuid.uuid4().hex[:8],
                name=tc["function"]["name"],
                arguments=_parse_args(tc["function"]["arguments"]),
            )
            for tc in msg.get("tool_calls") or []
        ]
        return LLMReply(text=msg.get("content"), tool_calls=calls)


class Anthropic:
    def __init__(self, model: str, api_key: str):
        self.model, self.api_key = model, api_key

    def chat(self, system: str, history: list[dict], tools: list[dict]) -> LLMReply:
        body = {
            "model": self.model,
            "max_tokens": 1024,
            "system": system,
            "messages": to_anthropic_messages(history),
            "tools": [
                {"name": t["name"], "description": t["description"], "input_schema": t["parameters"]}
                for t in tools
            ],
        }
        r = httpx.post(
            "https://api.anthropic.com/v1/messages",
            headers={"x-api-key": self.api_key, "anthropic-version": "2023-06-01"},
            json=body,
            timeout=60,
        )
        r.raise_for_status()
        blocks = r.json()["content"]
        text = "".join(b["text"] for b in blocks if b["type"] == "text") or None
        calls = [ToolCall(b["id"], b["name"], b["input"]) for b in blocks if b["type"] == "tool_use"]
        return LLMReply(text=text, tool_calls=calls)


def to_anthropic_messages(history: list[dict]) -> list[dict]:
    """OpenAI-style history -> Anthropic-style. Tool results become 'user' blocks."""
    out: list[dict] = []
    for m in history:
        if m["role"] == "user":
            out.append({"role": "user", "content": m["content"]})
        elif m["role"] == "assistant":
            blocks = []
            if m.get("content"):
                blocks.append({"type": "text", "text": m["content"]})
            for tc in m.get("tool_calls") or []:
                blocks.append({
                    "type": "tool_use",
                    "id": tc["id"],
                    "name": tc["function"]["name"],
                    "input": _parse_args(tc["function"]["arguments"]),
                })
            out.append({"role": "assistant", "content": blocks})
        elif m["role"] == "tool":
            block = {"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m["content"]}
            if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list):
                out[-1]["content"].append(block)  # several tool results -> one user message
            else:
                out.append({"role": "user", "content": [block]})
    return out


class Offline:
    """A rule-based bot: regexes + keyword search. No AI involved.

    Compare its answers with a real LLM to see what the LLM adds:
    it understands rephrasing, combines facts, asks follow-up questions,
    and decides by itself when to call a tool.
    """

    ORDER_RE = re.compile(r"\bTN[- ]?\d{4}\b", re.IGNORECASE)

    def __init__(self, kb: KnowledgeBase):
        self.kb = kb

    def chat(self, system: str, history: list[dict], tools: list[dict]) -> LLMReply:
        last = history[-1]

        # We just ran a tool -> turn its JSON result into a sentence.
        if last["role"] == "tool":
            data = json.loads(last["content"])
            if not data.get("found", True):
                return LLMReply(f"I couldn't find order {data['order_id']}. Please check the number.")
            if "status" in data:
                eta = f" Expected: {data['eta']}." if data.get("eta") else ""
                return LLMReply(f"Order {data['order_id']} is **{data['status']}**.{eta}")
            return LLMReply(f"Done: {json.dumps(data)}")

        text = last["content"]
        # Rule 1: the message contains an order number -> call the tool.
        if m := self.ORDER_RE.search(text):
            return LLMReply(None, [ToolCall("call_" + uuid.uuid4().hex[:8], "get_order_status", {"order_id": m.group(0)})])

        # Rule 2: otherwise return the best matching knowledge-base section as-is.
        hits = self.kb.search(text, k=1)
        if not hits:
            return LLMReply("Sorry, I don't know that. (offline mode — set LLM_PROVIDER to use a real model)")
        chunk, _ = hits[0]
        return LLMReply(f"[{chunk.source}]\n{chunk.text}")


def _parse_args(raw) -> dict:
    if isinstance(raw, dict):
        return raw
    try:
        return json.loads(raw or "{}")
    except json.JSONDecodeError:
        return {}


def make_llm(kb: KnowledgeBase):
    """Pick the backend from environment variables."""
    provider = os.getenv("LLM_PROVIDER", "offline").lower()
    if provider == "openai":
        return OpenAICompatible(
            model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
            base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            api_key=os.environ["OPENAI_API_KEY"],
        )
    if provider == "ollama":
        return OpenAICompatible(
            model=os.getenv("LLM_MODEL", "llama3.2"),
            base_url=os.getenv("OLLAMA_URL", "http://localhost:11434") + "/v1",
            api_key="ollama",
        )
    if provider == "anthropic":
        return Anthropic(model=os.getenv("LLM_MODEL", "claude-haiku-5-5"), api_key=os.environ["ANTHROPIC_API_KEY"])
    return Offline(kb)
