from __future__ import annotations

import json
from dataclasses import dataclass, field

from .knowledge import KnowledgeBase
from .tools import TOOLS, run_tool

SYSTEM_PROMPT = """You are the customer support assistant of TechNest, an online electronics shop.

Rules:
- Answer ONLY using the information in KNOWLEDGE below and the results of your tools.
- If the answer is not there, say you don't know and offer a callback from a human agent.
- Keep answers short and friendly (2-4 sentences). This text may also be read out by a voicebot.
- Reply in the same language the customer writes in (e.g. Bulgarian or English).
- To check an order, use get_order_status. To book a callback, collect name, phone and reason, then use request_callback.

KNOWLEDGE:
{knowledge}
"""

MAX_TOOL_ROUNDS = 4
MAX_HISTORY = 20


@dataclass
class BotAnswer:
    text: str
    sources: list[str] = field(default_factory=list)
    tool_events: list[dict] = field(default_factory=list)   # for showing "what happened" in the UI


class ChatBot:
    def __init__(self, kb: KnowledgeBase, llm):
        self.kb = kb
        self.llm = llm
        self.history: list[dict] = []

    def ask(self, user_text: str) -> BotAnswer:
        self.history.append({"role": "user", "content": user_text})
        self._trim_history()

        hits = self.kb.search(user_text, k=3)
        knowledge = "\n\n".join(f"[{c.source}]\n{c.text}" for c, _ in hits) or "(nothing relevant found)"
        system = SYSTEM_PROMPT.format(knowledge=knowledge)

        tool_events = []
        for _ in range(MAX_TOOL_ROUNDS):
            reply = self.llm.chat(system, self.history, TOOLS)

            if not reply.tool_calls:
                text = reply.text or "(empty reply)"
                self.history.append({"role": "assistant", "content": text})
                return BotAnswer(text, [c.source for c, _ in hits], tool_events)

            # The model wants to call tools. Record its request in the history...
            self.history.append({
                "role": "assistant",
                "content": reply.text,
                "tool_calls": [
                    {"id": c.id, "type": "function",
                     "function": {"name": c.name, "arguments": json.dumps(c.arguments, ensure_ascii=False)}}
                    for c in reply.tool_calls
                ],
            })
            # ...run each tool, and add the results so the model can read them next round.
            for call in reply.tool_calls:
                result = run_tool(call.name, call.arguments)
                tool_events.append({"tool": call.name, "arguments": call.arguments, "result": result})
                self.history.append({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": json.dumps(result, ensure_ascii=False),
                })

        return BotAnswer("Sorry, something went wrong. Let me connect you with a colleague.", [], tool_events)

    def _trim_history(self) -> None:
        """Keep the last messages, but always start at a user message so a tool
        result is never separated from the tool call that produced it."""
        if len(self.history) <= MAX_HISTORY:
            return
        cut = len(self.history) - MAX_HISTORY
        while cut < len(self.history) and self.history[cut]["role"] != "user":
            cut += 1
        self.history = self.history[cut:]
