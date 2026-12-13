# TechNest chatbot — a small demo of how AI support bots work

A customer-support chatbot for a made-up electronics shop. It's small on purpose,
so you can read all of it in one sitting. Every file explains its own step.

## How one message flows

```
"Where is my order TN-1042?"
        │
        ▼
1. knowledge.py  search the shop's docs for relevant sections   (Retrieval / RAG)
        │
        ▼
2. engine.py     build the prompt: rules + found sections + chat history
        │
        ▼
3. llm.py        POST it to the LLM API ──► LLM replies with text
        │                                  OR "call get_order_status(TN-1042)"
        ▼
4. tools.py      run the function, send the result back to the LLM  (automation)
        │
        ▼
   final answer  ──► saved to history (= the bot's memory) ──► sent to the user
```

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt  #creatiin a virtual environment and downloading all dependencies, needed for booting the bot

python cli.py --debug              # for terminal interacions
uvicorn server:app --reload        # booting the UI for a web chat
pytest                             # for running the tests
```

```bash
docker build -t technest-bot . && docker run -p 8000:8000 --env-file .env technest-bot # running it via DOCKERFILE
```

## Choosing the LLM

Set `LLM_PROVIDER` (via `.env.example`):

- `offline` (default): no AI, just regexes and keyword search.
- `ollama`: free, runs on your machine. Install Ollama, run `ollama pull llama3.2`, then set `LLM_PROVIDER=ollama` and `python cli.py`.
- `openai`: needs `OPENAI_API_KEY`. Also works with Groq or OpenRouter through `OPENAI_BASE_URL`.
- `anthropic`: needs `ANTHROPIC_API_KEY`, which needs additional payment
