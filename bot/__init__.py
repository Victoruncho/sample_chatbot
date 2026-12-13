from pathlib import Path

from .engine import ChatBot
from .knowledge import KnowledgeBase
from .llm import make_llm

KNOWLEDGE_DIR = Path(__file__).resolve().parent.parent / "knowledge"


def create_bot() -> ChatBot:
    kb = KnowledgeBase.from_folder(KNOWLEDGE_DIR)
    return ChatBot(kb, make_llm(kb))
