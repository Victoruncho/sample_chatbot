"""
Web chat over WebSockets — the same idea as the chat widget on a shop's website.

Each browser tab opens one WebSocket = one conversation = one ChatBot with its
own history. Run:   uvicorn server:app --reload   then open http://localhost:8000
"""

from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse

from bot import create_bot

app = FastAPI(title="TechNest chatbot demo")
STATIC = Path(__file__).resolve().parent / "static"


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.websocket("/ws")
async def chat(ws: WebSocket):
    await ws.accept()
    bot = create_bot()
    await ws.send_json({"type": "answer", "text": "Hi! I'm the TechNest assistant. How can I help?",
                        "sources": [], "tool_events": []})
    try:
        while True:
            text = (await ws.receive_text()).strip()
            if not text:
                continue
            await ws.send_json({"type": "typing"})
            try:
                answer = await run_in_threadpool(bot.ask, text)
                await ws.send_json({"type": "answer", **asdict(answer)})
            except Exception as e:  # e.g. wrong API key, model not found
                await ws.send_json({"type": "error", "text": f"{type(e).__name__}: {e}"})
    except WebSocketDisconnect:
        pass
