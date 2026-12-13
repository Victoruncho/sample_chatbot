"""Chat with the bot in the terminal.   python cli.py   (add --debug to see sources and tool calls)"""

import sys

from bot import create_bot


def main() -> None:
    debug = "--debug" in sys.argv
    bot = create_bot()
    print(f"TechNest assistant ({type(bot.llm).__name__}). Type 'quit' to exit.\n")
    while True:
        try:
            text = input("you > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text.lower() in {"quit", "exit"}:
            break
        if not text:
            continue
        answer = bot.ask(text)
        if debug:
            for ev in answer.tool_events:
                print(f"  [tool] {ev['tool']}({ev['arguments']}) -> {ev['result']}")
            print(f"  [sources] {', '.join(answer.sources) or '-'}")
        print(f"bot > {answer.text}\n")


if __name__ == "__main__":
    main()
