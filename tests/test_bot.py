import json

from bot import KNOWLEDGE_DIR
from bot.engine import ChatBot
from bot.knowledge import KnowledgeBase
from bot.llm import LLMReply, Offline, ToolCall, to_anthropic_messages

kb = KnowledgeBase.from_folder(KNOWLEDGE_DIR)


def test_search_finds_relevant_section():
    top, _ = kb.search("how many days does delivery take to Germany")[0]
    assert "Delivery times" in top.source


def test_offline_bot_answers_from_knowledge():
    bot = ChatBot(kb, Offline(kb))
    assert "14 days" in bot.ask("Can I return a product?").text


def test_offline_bot_calls_order_tool():
    bot = ChatBot(kb, Offline(kb))
    answer = bot.ask("where is my order tn-1042?")
    assert answer.tool_events[0]["tool"] == "get_order_status"
    assert "shipped" in answer.text


class ScriptedLLM:
    """A fake LLM that first asks for a tool, then answers using its result."""

    def __init__(self):
        self.calls = 0

    def chat(self, system, history, tools):
        self.calls += 1
        if self.calls == 1:
            return LLMReply(None, [ToolCall("call_1", "get_order_status", {"order_id": "TN-1043"})])
        result = json.loads(history[-1]["content"])
        return LLMReply(f"Your order is {result['status']}.")


def test_engine_tool_loop_and_history():
    bot = ChatBot(kb, ScriptedLLM())
    assert bot.ask("status of TN-1043?").text == "Your order is processing."
    roles = [m["role"] for m in bot.history]
    assert roles == ["user", "assistant", "tool", "assistant"]
    # The same history converts cleanly to Anthropic's format.
    converted = to_anthropic_messages(bot.history)
    assert converted[1]["content"][0]["type"] == "tool_use"
    assert converted[2]["content"][0]["type"] == "tool_result"
